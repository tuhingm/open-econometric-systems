"""Nine-stage workflows, batch 4 of the 2026-12 workflow set: instruments with doubts, heterogeneous effects, trade,
decompositions and limited dependent variables.

pexo_iv     plausibly exogenous instruments (Conley, Hansen and Rossi) and omitted-variable sensitivity (Oster; Cinelli and Hazlett)
mte         marginal treatment effects by local IV (Heckman and Vytlacil), with policy-relevant treatment effects
ascm        augmented synthetic control with several treated units and staggered adoption (Ben-Michael, Feller and Rothstein)
dose_gps    dose-response functions for a continuous treatment with the generalized propensity score (Hirano and Imbens)
gravity     structural gravity estimated by PPML with high-dimensional fixed effects (Santos Silva and Tenreyro; Yotov et al.)
decomp      Oaxaca-Blinder, reweighting and RIF quantile decompositions of a gap between two groups
ivqr        instrumental-variable quantile regression (Chernozhukov and Hansen) and complier quantile effects
biprobit    recursive bivariate probit for a binary outcome with a binary endogenous regressor
dhurdle     Cragg and Jones double-hurdle models for a corner-solution outcome
inequality  inequality and poverty measurement with decompositions and dominance tests
"""
import numpy as np
import pandas as pd
from scipy import optimize, stats

from . import wf9 as N
from .core import OESError, as_list, chart, distinct, f, need, result, stat, table
from .wf9_causal import EST_COLS, _cols, _logit_p, _ols, _row, _tsls


# ---------------------------------------------------------------------------------------------------- shared helpers
def _probit(y, X, w=None, iters=60):
    """Probit by Newton-Raphson. Returns b, V (inverse information), log likelihood."""
    n, k = X.shape
    w = np.ones(n) if w is None else w
    b = np.zeros(k)
    for _ in range(iters):
        xb = np.clip(X @ b, -30, 30)
        q = 2 * y - 1
        lam = q * stats.norm.pdf(xb) / np.clip(stats.norm.cdf(q * xb), 1e-300, None)
        g = X.T @ (w * lam)
        H = -(X * (w * lam * (lam + xb))[:, None]).T @ X
        step = np.linalg.solve(H - 1e-10 * np.eye(k), g)
        b = b - step
        if np.max(np.abs(step)) < 1e-9:
            break
    xb = X @ b
    ll = float(np.sum(w * stats.norm.logcdf((2 * y - 1) * xb)))
    lam = (2 * y - 1) * stats.norm.pdf(xb) / np.clip(stats.norm.cdf((2 * y - 1) * xb), 1e-300, None)
    H = (X * (w * lam * (lam + xb))[:, None]).T @ X
    return b, np.linalg.pinv(H), ll


def _gl(m=20):
    x, w = np.polynomial.legendre.leggauss(m)
    return x, w


_GLX, _GLW = _gl(20)


def bvn_cdf(h, k, r):
    """Bivariate standard normal CDF P(X < h, Y < k) with correlation r (vectorised), by the integral
    Phi2 = Phi(h)Phi(k) + 1/(2 pi) int_0^asin(r) exp(-(h^2 - 2hk sin t + k^2) / (2 cos^2 t)) dt with 20-point Gauss-Legendre."""
    h, k, r = np.broadcast_arrays(np.asarray(h, float), np.asarray(k, float), np.asarray(r, float))
    a = np.arcsin(np.clip(r, -0.9999, 0.9999))
    t = 0.5 * a[..., None] * (_GLX + 1)
    st, ct2 = np.sin(t), np.cos(t) ** 2
    ex = np.exp(-(h[..., None] ** 2 - 2 * h[..., None] * k[..., None] * st + k[..., None] ** 2) / (2 * ct2))
    integ = 0.5 * a * np.sum(_GLW * ex, axis=-1)
    return np.clip(stats.norm.cdf(h) * stats.norm.cdf(k) + integ / (2 * np.pi), 1e-300, 1.0)


def _numhess(fun, x, eps=1e-4):
    k = len(x)
    H = np.zeros((k, k))
    f0 = fun(x)
    for i in range(k):
        ei = np.zeros(k); ei[i] = eps * max(1.0, abs(x[i]))
        for j in range(i, k):
            ej = np.zeros(k); ej[j] = eps * max(1.0, abs(x[j]))
            H[i, j] = H[j, i] = (fun(x + ei + ej) - fun(x + ei) - fun(x + ej) + f0) / (ei[i] * ej[j])
    return H


def _dummies(d, cats):
    """Expand categorical columns into dummies (first level dropped). Returns array and names."""
    out, names = [], []
    for c_ in cats:
        v = d[c_].astype(str)
        lv = sorted(v.unique())
        for l_ in lv[1:]:
            out.append((v == l_).to_numpy(float)); names.append(f"{c_}={l_}")
    return (np.column_stack(out) if out else np.zeros((len(d), 0))), names


def _wald(b, V, idx):
    R = np.eye(len(b))[idx]
    W = float((R @ b) @ np.linalg.solve(R @ V @ R.T, R @ b))
    return W, float(stats.chi2.sf(W, len(idx)))


# ==================================================================================================== 31 plausibly exogenous IV and OVB sensitivity
def _oster(b0, r0, b1, r1, rmax, delta=1.0):
    """Oster (2019) bias-adjusted coefficient (approximation of her eq. 3) and the delta that sets the coefficient to zero."""
    den = (r1 - r0)
    if abs(den) < 1e-12 or abs(b0 - b1) < 1e-14:
        return b1, np.inf
    bstar = b1 - delta * (b0 - b1) * (rmax - r1) / den
    dzero = b1 * den / ((b0 - b1) * (rmax - r1)) if rmax > r1 else np.inf
    return bstar, dzero


def _rv(t, dof, q=1.0, alpha=None):
    """Cinelli and Hazlett (2020) robustness value, following sensemakr::robustness_value (including the extreme case)."""
    fq = q * abs(t / np.sqrt(dof))
    if alpha is None:
        return 0.5 * (np.sqrt(fq ** 4 + 4 * fq ** 2) - fq ** 2)
    fc = abs(stats.t.ppf(alpha / 2, dof - 1)) / np.sqrt(dof - 1)
    fqa = fq - fc
    if fqa <= 0:
        return 0.0
    if fq > 1 / fc:
        return (fq ** 2 - fc ** 2) / (1 + fq ** 2)
    return 2 / (1 + np.sqrt(1 + 4 / fqa ** 2))


def _ch_bound(est, se, dof, r2dxj, r2yxj, kd, ky=None):
    """Bounds on confounding k times as strong as a covariate (sensemakr::ovb_partial_r2_bound, adjusted_estimate, adjusted_se)."""
    ky = kd if ky is None else ky
    r2dz = kd * r2dxj / (1 - r2dxj)
    if r2dz >= 1:
        return None
    r2zxj = kd * r2dxj ** 2 / ((1 - kd * r2dxj) * (1 - r2dxj))
    if r2zxj >= 1:
        return None
    r2yz = min(((np.sqrt(ky) + np.sqrt(r2zxj)) / np.sqrt(1 - r2zxj)) ** 2 * (r2yxj / (1 - r2yxj)), 1.0)
    bias = np.sqrt(r2yz * r2dz / (1 - r2dz)) * se * np.sqrt(dof)
    adj = np.sign(est) * (abs(est) - bias)
    adj_se = np.sqrt(1 - r2yz) / np.sqrt(1 - r2dz) * se * np.sqrt(dof / (dof - 1))
    return r2dz, r2yz, adj, adj_se


def _tsls_full(y, X, Z):
    """2SLS returning b, HC1 V and the matrix A = (X'PzX)^-1 X'Pz used for the LTZ shift."""
    n, k = X.shape
    ZZ = np.linalg.pinv(Z.T @ Z)
    PX = Z @ (ZZ @ (Z.T @ X))
    Q = np.linalg.pinv(PX.T @ X)
    b = Q @ (PX.T @ y)
    e = y - X @ b
    V = Q @ ((PX * e[:, None] ** 2).T @ PX) @ Q * n / (n - k)
    A = Q @ PX.T
    return b, V, A, e


def pexo_iv(df, spec):
    yn = need(spec, "y", "outcome")
    dn = need(spec, "treatment", "treatment")
    zn = need(spec, "instrument", "instrument")
    xs = as_list(spec.get("x"))
    bench = spec.get("benchmark") or (xs[0] if xs else "")
    distinct([yn, dn, zn], xs)
    if bench and bench not in xs:
        raise OESError("The benchmark covariate must be one of the controls.")
    d = _cols(df, list(dict.fromkeys([yn, dn, zn] + xs))).dropna()
    scale = float(spec.get("scale", 1) or 1)
    y, D, Z = d[yn].to_numpy(float) / scale, d[dn].to_numpy(float), d[zn].to_numpy(float)
    n = len(d)
    X = d[xs].to_numpy(float) if xs else np.zeros((n, 0))
    one = np.ones(n)
    gmax_in = spec.get("gamma_max", "")
    rmax_f = float(spec.get("rmax_factor", 1.3) or 1.3)
    seed = N.seed_of(spec, 2012)
    tabs, charts = [], []
    ylab = yn + (f" (in units of {N.num(scale, 0)})" if scale != 1 else "")
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"What is the effect of {dn} on {yn}, and how far does the answer survive a failure of the exclusion restriction or omitted confounders?",
        [("Design", f"{n} units; treatment {dn}, instrument {zn}, outcome {ylab}", "The instrument is credible only if it moves the outcome through the treatment alone; the OLS answer is credible only if the controls remove confounding."),
         ("Controls", ", ".join(xs) if xs else "none", "The same controls enter OLS, the first stage and the reduced form."),
         ("Doubt about the instrument", "a direct effect gamma of the instrument on the outcome", "Conley, Hansen and Rossi (2012): replace gamma = 0 by a range or a prior and see what the treatment effect can be."),
         ("Doubt about the controls", "an omitted confounder", "Oster (2019) scales selection on unobservables by selection on observables; Cinelli and Hazlett (2020) express it in partial R2 and benchmark it against an observed covariate.")])))
    # ---------------------------------------------------------------- stage 2
    Xs = np.column_stack([one, D])
    Xl = np.column_stack([one, D, X])
    bs, Vs, es = _ols(y, Xs)
    bl, Vl, el = _ols(y, Xl)
    bl_c, Vl_c, _ = _ols(y, Xl, hc=False)
    tss = float(((y - y.mean()) ** 2).sum())
    r0 = 1 - float(es @ es) / tss
    r1 = 1 - float(el @ el) / tss
    Zf = np.column_stack([one, Z, X])
    bF, VF, _ = _ols(D, Zf)
    Ffs = float((bF[1] / np.sqrt(VF[1, 1])) ** 2)
    bR, VR, _ = _ols(y, Zf)
    Xiv = np.column_stack([D, one, X])
    b2, V2, A, e2 = _tsls_full(y, Xiv, Zf)
    hz = (b2[0] - bl[1]) ** 2 / max(V2[0, 0] - Vl[1, 1], 1e-12)
    pre = [N.vrow(f"First stage: {zn} on {dn} (robust F)", Ffs, float(stats.chi2.sf(Ffs, 1)), "10", "strong" if Ffs > 10 else "weak",
                  "2SLS is well behaved; sensitivity analysis is about exclusion, not strength." if Ffs > 10 else "Weak: interval methods below are unreliable; report weak-IV-robust sets.",
                  dist="F", df=[1, n - Zf.shape[1]]),
           N.vrow(f"Reduced form: {zn} on {yn}", float(bR[1] / np.sqrt(VR[1, 1])), float(2 * stats.norm.sf(abs(bR[1] / np.sqrt(VR[1, 1])))), "1.96",
                  "significant" if abs(bR[1] / np.sqrt(VR[1, 1])) > 1.96 else "not significant", "A direct effect gamma moves the reduced form one for one; compare gamma with this number.", dist="z"),
           N.vrow("Hausman test: 2SLS = OLS", hz, float(stats.chi2.sf(hz, 1)), "3.841", "differ" if stats.chi2.sf(hz, 1) < 0.05 else "do not differ",
                  "OLS and IV point to different answers: decide which assumption is weaker." if stats.chi2.sf(hz, 1) < 0.05 else "OLS and IV agree; sensitivity bounds speak to both.", dist="chi2", df=[1]),
           N.vrow("Coefficient movement when the controls are added", f"{N.num(bs[1], 3)} to {N.num(bl[1], 3)}", None, None,
                  f"R2 {N.num(r0, 3)} to {N.num(r1, 3)}", "Oster's adjustment extrapolates this movement to a model with R2 = Rmax.")]
    if xs:
        Xb = np.column_stack([one, X])
        bz, Vz, _ = _ols(Z, Xb)
        Wb, pb = _wald(bz, Vz, list(range(1, len(bz))))
        pre.append(N.vrow(f"Is {zn} related to the controls? (joint Wald)", Wb, pb, f(stats.chi2.ppf(0.95, len(xs)), 3), "related" if pb < 0.05 else "not related",
                          "The instrument is not as good as random: it is valid at best conditional on the controls, so exclusion deserves a sensitivity analysis." if pb < 0.05 else "Supports conditional independence.",
                          dist="chi2", df=[len(xs)]))
    tabs.append(N.stage(2, N.vtable("Pre-estimation tests", pre)))
    # ---------------------------------------------------------------- stage 3
    tabs.append(N.stage(3, N.tree_table([
        ("Is the instrument strong?", f"F = {N.num(Ffs, 1)}", "yes" if Ffs > 10 else "no", "2SLS with Conley-Hansen-Rossi intervals" if Ffs > 10 else "weak-IV-robust inference first"),
        ("Is the instrument plausibly but not surely excludable?", "Stage 2 relation to controls and reduced form", "yes", "report the union-of-intervals (UCI) and the local-to-zero (LTZ) sets over a range of direct effects"),
        ("Could OLS be the better estimand?", "Hausman test", "differ" if stats.chi2.sf(hz, 1) < 0.05 else "agree", "bound OLS against omitted confounders as well"),
        ("How strong would confounding have to be?", "observed covariates as benchmarks", "measure", f"Oster delta and Cinelli-Hazlett robustness values, benchmark {bench or 'none'}")])))
    # ---------------------------------------------------------------- stage 4
    se2 = float(np.sqrt(V2[0, 0]))
    a_z = float((A @ Z)[0])                        # effect of a unit direct effect on the 2SLS coefficient
    gmax = float(gmax_in) / scale if str(gmax_in).strip() not in ("", "None") else abs(float(bR[1])) * 0.5
    grid = np.linspace(0, gmax, 41)
    uci = []
    for g_ in grid:
        bg, Vg, _, _ = _tsls_full(y - g_ * Z, Xiv, Zf)
        sg = np.sqrt(Vg[0, 0])
        uci.append((g_, bg[0], bg[0] - 1.96 * sg, bg[0] + 1.96 * sg))
    uci = np.array(uci)
    lo_u, hi_u = float(uci[:, 2].min()), float(uci[:, 3].max())
    mu, sd = gmax / 2, gmax / np.sqrt(12)          # uniform prior on [0, gmax]
    b_ltz = float(b2[0] - a_z * mu)
    se_ltz = float(np.sqrt(V2[0, 0] + a_z ** 2 * sd ** 2))

    def _lo(g_):
        bg, Vg, _, _ = _tsls_full(y - g_ * Z, Xiv, Zf)
        return float(bg[0] - np.sign(b2[0]) * 1.96 * np.sqrt(Vg[0, 0])) * np.sign(b2[0])
    gbreak = np.nan
    if _lo(0.0) > 0:
        hi_g = abs(b2[0] / a_z) * 2 if a_z else 0
        if a_z and np.sign(a_z) == np.sign(b2[0]) and _lo(hi_g) < 0:
            gbreak = float(optimize.brentq(_lo, 0.0, hi_g, xtol=1e-8))
    rows = [_row("OLS without controls", bs[1], np.sqrt(Vs[1, 1])), _row("OLS with controls", bl[1], np.sqrt(Vl[1, 1])),
            _row("2SLS, exclusion imposed (gamma = 0)", b2[0], se2),
            ["Conley-Hansen-Rossi UCI, gamma in [0, " + N.num(gmax, 3) + "]", "", None, None, None, f"{N.num(lo_u, 4)} to {N.num(hi_u, 4)}"],
            _row(f"Local-to-zero, gamma ~ U[0, {N.num(gmax, 3)}]", b_ltz, se_ltz)]
    tabs.append(N.stage(4, table(f"Effect of {dn} on {ylab}", EST_COLS, rows,
                                 f"A direct effect gamma of {zn} on {yn} shifts the 2SLS coefficient by {N.num(-a_z, 3)} x gamma. The default range is half the reduced form ({N.num(abs(bR[1]), 3)})."
                                 f" UCI: union of 95% intervals over the range; LTZ: normal approximation with the prior's mean and variance (Conley, Hansen and Rossi 2012).")))
    # ---------------------------------------------------------------- stage 5: OVB sensitivity of OLS
    dof = n - Xl.shape[1]
    t_d = float(bl_c[1] / np.sqrt(Vl_c[1, 1]))
    r2yd = t_d ** 2 / (t_d ** 2 + dof)
    rv1, rva = _rv(t_d, dof), _rv(t_d, dof, alpha=0.05)
    rmax = min(rmax_f * r1, 1.0)
    bstar, dzero = _oster(bs[1], r0, bl[1], r1, rmax)
    diag = [N.vrow("Partial R2 of the treatment with the outcome, R2(Y~D|X)", r2yd, None, None, N.pct(r2yd), "An extreme confounder that explains all residual variance of the outcome would need at least this partial R2 with the treatment."),
            N.vrow("Robustness value RV (estimate driven to zero)", rv1, None, None, N.pct(rv1),
                   f"Confounders explaining {N.pct(rv1)} of the residual variance of both {dn} and {yn} would remove the estimate (Cinelli and Hazlett 2020)."),
            N.vrow("Robustness value RV, alpha = 0.05 (significance lost)", rva, None, None, N.pct(rva), "Confounding of this strength makes the estimate insignificant at 5%."),
            N.vrow(f"Oster bias-adjusted coefficient (delta = 1, Rmax = {N.num(rmax, 3)})", bstar, None, None, N.num(bstar, 4),
                   "Keeps its sign: robust to equal selection." if np.sign(bstar) == np.sign(bl[1]) else "Changes sign: equal selection on unobservables would overturn the result."),
            N.vrow("Oster delta that sets the coefficient to zero", dzero if np.isfinite(dzero) else "infinite", None, "1", "robust" if (not np.isfinite(dzero) or abs(dzero) > 1) else "fragile",
                   "Unobservables would have to be more important than the observables to explain the result away." if (not np.isfinite(dzero) or abs(dzero) > 1) else "Selection on unobservables smaller than on observables would explain it away.")]
    bnd_rows = []
    if bench:
        j = xs.index(bench)
        others = [k for k in range(len(xs)) if k != j]
        Xo = np.column_stack([one] + [X[:, k] for k in others]) if others else one[:, None]
        bjd, Vjd, _ = _ols(D, np.column_stack([Xo, X[:, j]]), hc=False)
        tj_d = float(bjd[-1] / np.sqrt(Vjd[-1, -1]))
        r2dxj = tj_d ** 2 / (tj_d ** 2 + (n - Xo.shape[1] - 1))
        idx = 2 + j
        tj_y = float(bl_c[idx] / np.sqrt(Vl_c[idx, idx]))
        r2yxj = tj_y ** 2 / (tj_y ** 2 + dof)
        se_c = float(np.sqrt(Vl_c[1, 1]))
        for kd in (1, 2, 3):
            bd = _ch_bound(float(bl_c[1]), se_c, dof, r2dxj, r2yxj, kd)
            if bd is None:
                bnd_rows.append([f"{kd} x {bench}", None, None, "not possible", None, None]); continue
            r2dz, r2yz, adj, adj_se = bd
            bnd_rows.append([f"{kd} x {bench}", f(r2dz, 4), f(r2yz, 4), f(adj, 4), f(adj_se, 4), f(adj / adj_se, 3)])
        diag.append(N.vrow(f"Benchmark: partial R2 of {bench} with treatment / outcome", f"{N.num(r2dxj, 4)} / {N.num(r2yxj, 4)}", None, None, "", "The bounds below scale these."))
    tabs.append(N.stage(5, N.vtable("Sensitivity of the OLS estimate to omitted confounders", diag,
                                    "Robustness values and bounds use the classical OLS standard error, as in sensemakr; Oster's coefficient uses her approximation with Rmax = " + N.num(rmax_f, 1) + " x R2.")))
    if bnd_rows:
        tabs.append(N.stage(5, table(f"Confounders as strong as {bench} (Cinelli and Hazlett 2020)", ["Strength", "R2(D~Z|X)", "R2(Y~Z|D,X)", "Adjusted estimate", "Adjusted s.e.", "Adjusted t"], bnd_rows)))
    # ---------------------------------------------------------------- stage 6
    rob = []
    for g_ in (0.25, 0.5, 1.0):
        gm = g_ * abs(float(bR[1]))
        sel = uci[:, 0] <= gm + 1e-12
        if sel.sum() == 0:
            continue
        lo_, hi_ = uci[sel, 2].min(), uci[sel, 3].max()
        if gm > gmax + 1e-12:
            gg = np.linspace(0, gm, 41)
            ci = []
            for x_ in gg:
                bg, Vg, _, _ = _tsls_full(y - x_ * Z, Xiv, Zf)
                ci.append((bg[0] - 1.96 * np.sqrt(Vg[0, 0]), bg[0] + 1.96 * np.sqrt(Vg[0, 0])))
            lo_, hi_ = min(c[0] for c in ci), max(c[1] for c in ci)
        rob.append([f"UCI with gamma up to {N.num(g_ * 100, 0)}% of the reduced form ({N.num(gm, 3)})", f"{N.num(lo_, 4)} to {N.num(hi_, 4)}", "excludes 0" if lo_ > 0 or hi_ < 0 else "includes 0"])
    for s_ in (0.5, 2.0):
        sd2 = sd * s_
        rob.append([f"LTZ with prior s.d. x {s_} (mean {N.num(mu, 3)})", f"{N.num(b_ltz, 4)} (s.e. {N.num(np.sqrt(V2[0, 0] + a_z ** 2 * sd2 ** 2), 4)})", ""])
    for rf_ in (1.0 / max(r1, 1e-9) if r1 > 0 else 1.0, 1.5, 2.0):
        rm = min(rf_ * r1, 1.0)
        bs_, dz_ = _oster(bs[1], r0, bl[1], r1, rm)
        rob.append([f"Oster with Rmax = {N.num(rm, 3)}", f"beta* = {N.num(bs_, 4)}", f"delta for zero = {N.num(dz_, 3) if np.isfinite(dz_) else 'infinite'}"])
    rob.append(["Breakdown direct effect (95% interval first includes 0)", N.num(gbreak, 4) if np.isfinite(gbreak) else "none in the direction of the effect", f"{N.pct(gbreak / abs(bR[1])) if np.isfinite(gbreak) and bR[1] else ''} of the reduced form"])
    gstar = float(b2[0] / a_z) if a_z else np.nan
    rob.append(["Direct effect that sets the 2SLS point estimate to zero", N.num(gstar, 4), f"{N.pct(gstar / bR[1]) if bR[1] else ''} of the reduced form"])
    tabs.append(N.stage(6, table("Robustness", ["Variant", "Result", "Note"], rob)))
    # ---------------------------------------------------------------- stage 7
    charts.append(chart(f"2SLS estimate and 95% interval as the direct effect of {zn} grows", list(uci[:, 0]), [("2SLS estimate", list(uci[:, 1]))],
                        f"direct effect gamma of {zn} on {yn}", f"effect of {dn}", band=(list(uci[:, 2]), list(uci[:, 3]))))
    interp = [["2SLS effect", N.num(b2[0], 4), f"per unit of {dn}, in units of {ylab}"],
              ["Direct effect that makes the 2SLS interval include zero", N.num(gbreak, 4) if np.isfinite(gbreak) else "none", f"{N.pct(gbreak / abs(bR[1])) if np.isfinite(gbreak) and bR[1] else ''} of the reduced form; large shares mean the IV result is robust"],
              ["OLS robustness value", N.pct(rv1), "confounding needed to remove the OLS estimate"],
              ["Oster delta for zero", N.num(dzero, 3) if np.isfinite(dzero) else "infinite", "values above 1 are the usual reading of robustness"]]
    tabs.append(N.stage(7, table("Interpretation", ["Quantity", "Value", "Reading"], interp)))
    # ---------------------------------------------------------------- stage 8
    method = (f"We estimate the effect of {dn} on {yn} by OLS with controls and by 2SLS with {zn} as instrument. Because the exclusion restriction may fail, we follow Conley, Hansen and Rossi (2012) "
              f"and allow a direct effect gamma of {zn} on {yn}: we report the union of confidence intervals over gamma in [0, {N.num(gmax, 3)}] and a local-to-zero interval with a uniform prior. "
              f"We assess the OLS estimate against omitted confounders with Oster's (2019) bias adjustment and the robustness values of Cinelli and Hazlett (2020), benchmarked against {bench or 'the controls'}.")
    results = (f"2SLS gives {N.num(b2[0], 3)} (s.e. {N.num(se2, 3)}) against OLS {N.num(bl[1], 3)}. Allowing a direct effect up to {N.num(gmax, 3)} the union interval is {N.num(lo_u, 3)} to {N.num(hi_u, 3)}. "
               f"The OLS robustness value is {N.pct(rv1)} ({N.pct(rva)} for significance) and Oster's delta for a zero effect is {N.num(dzero, 2) if np.isfinite(dzero) else 'infinite'}.")
    limits = ("The range of the direct effect is a judgement; the default (half the reduced form) is a convention of this workflow, not of the method. Oster's adjustment uses an approximation and assumes "
              "a value for Rmax. Robustness values bound a single linear confounder and use the classical standard error.")
    referee = [("Why should the instrument be excludable?", "Stage 2 relation to controls; Stage 6 breakdown direct effect."), ("How strong would a confounder need to be?", "Stage 5 robustness values and benchmark bounds."),
               ("Is the result driven by the prior on gamma?", "Stage 6 LTZ with smaller and larger prior spread."), ("Does Rmax matter?", "Stage 6 Oster rows.")]
    exhibits = [("Table 1", "First stage, reduced form and Hausman test", "Stage 2"), ("Table 2", "OLS, 2SLS, UCI and LTZ", "Stage 4"), ("Table 3", "Robustness values and benchmark bounds", "Stage 5"),
                ("Figure 1", "2SLS estimate against the direct effect", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("pexo_iv", spec, seed)
    summary = [stat("Units", n), stat("2SLS", float(b2[0]), 4), stat("OLS", float(bl[1]), 4), stat("UCI low", lo_u, 4), stat("UCI high", hi_u, 4), stat("Robustness value", rv1, 3)]
    notes = ["Nine stages: design, first stage and Hausman test, choice of sensitivity tools, OLS/2SLS/UCI/LTZ, omitted-variable sensitivity, robustness to the prior and Rmax, interpretation, paper kit, reproducibility.",
             "References: Conley, Hansen and Rossi (2012), Review of Economics and Statistics 94, 260-272; Oster (2019), Journal of Business and Economic Statistics 37, 187-204; Cinelli and Hazlett (2020), "
             "Journal of the Royal Statistical Society B 82, 39-67; Altonji, Elder and Taber (2005), Journal of Political Economy 113, 151-184."]
    return result("pexo_iv", f"Plausibly exogenous IV and sensitivity: {dn} on {yn}", n, summary, tabs, charts, notes)


# ==================================================================================================== 32 marginal treatment effects
def _mte_fit(y, D, X, P, K, model):
    """Separable MTE model. Returns a dict with coefficients and functions k(p), k'(u) and the X-part delta."""
    n, kx = X.shape
    if model == "poly":
        R = np.column_stack([X, P[:, None] * X] + [P ** j for j in range(2, K + 1)])
        b, V, e = _ols(y, R)
        delta = b[kx:2 * kx]
        phi = b[2 * kx:]
        kf = lambda p: sum(phi[j - 2] * np.asarray(p) ** j for j in range(2, K + 1))
        kd = lambda u: sum(j * phi[j - 2] * np.asarray(u) ** (j - 1) for j in range(2, K + 1))
        hidx = list(range(2 * kx, 2 * kx + K - 1))
        return dict(b=b, V=V, delta=delta, kf=kf, kd=kd, hidx=hidx, rho=None)
    c = stats.norm.ppf(np.clip(P, 1e-6, 1 - 1e-6))
    l1 = -stats.norm.pdf(c) / np.clip(P, 1e-6, None)
    l0 = stats.norm.pdf(c) / np.clip(1 - P, 1e-6, None)
    b1, V1, _ = _ols(y[D == 1], np.column_stack([X[D == 1], l1[D == 1]]))
    b0, V0, _ = _ols(y[D == 0], np.column_stack([X[D == 0], l0[D == 0]]))
    delta = b1[:kx] - b0[:kx]
    dr = b1[kx] - b0[kx]
    kf = lambda p: -dr * stats.norm.pdf(stats.norm.ppf(np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)))
    kd = lambda u: dr * stats.norm.ppf(np.clip(np.asarray(u, float), 1e-9, 1 - 1e-9))
    zt = dr / np.sqrt(V1[kx, kx] + V0[kx, kx])
    return dict(b=np.r_[b1, b0], V=None, delta=delta, kf=kf, kd=kd, hidx=None, rho=(b1[kx], b0[kx], float(zt)))


def _mte_params(fit, X, D, P, alpha):
    xd = X @ fit["delta"]
    kf = fit["kf"]
    ate = float(xd.mean() + kf(1.0) - kf(0.0))
    att = float(np.mean(xd[D == 1] + (kf(P[D == 1]) - kf(0.0)) / P[D == 1]))
    atu = float(np.mean(xd[D == 0] + (kf(1.0) - kf(P[D == 0])) / (1 - P[D == 0])))
    mprte = float(np.mean(xd + fit["kd"](P)))
    P2 = np.minimum(P + alpha, 1.0)
    dp = P2 - P
    prte = float(np.sum(xd * dp + kf(P2) - kf(P)) / np.sum(dp))
    return dict(ATE=ate, ATT=att, ATU=atu, MPRTE=mprte, PRTE=prte)


def mte(df, spec):
    yn = need(spec, "y", "outcome")
    dn = need(spec, "treatment", "treatment")
    zs = as_list(spec.get("instruments"))
    if not zs:
        raise OESError("Choose at least one instrument.")
    xs = as_list(spec.get("x"))
    cats = as_list(spec.get("categorical"))
    distinct([yn, dn], zs + xs + cats)
    thr = spec.get("threshold", "")
    d = df[list(dict.fromkeys([yn, dn] + zs + xs + cats))].copy()
    for c_ in [yn, dn] + zs + xs:
        d[c_] = pd.to_numeric(d[c_], errors="coerce")
    d = d.dropna()
    y = d[yn].to_numpy(float)
    traw = d[dn].to_numpy(float)
    if str(thr).strip() not in ("", "None"):
        D = (traw >= float(thr)).astype(float); dlab = f"{dn} >= {N.num(float(thr), 0)}"
    else:
        if not set(np.unique(traw)) <= {0.0, 1.0}:
            raise OESError("The treatment must be 0/1, or give a threshold that turns it into 0/1.")
        D = traw; dlab = dn
    n0 = len(d)
    Xc, cnames = _dummies(d, cats)
    X = np.column_stack([np.ones(n0)] + ([d[xs].to_numpy(float)] if xs else []) + ([Xc] if Xc.shape[1] else []))

    Zm = d[zs].to_numpy(float)
    K = int(spec.get("degree", 3) or 3)
    trim = float(spec.get("trim", 0.01) or 0.0)
    alpha = float(spec.get("shift", 0.05) or 0.05)
    B = int(spec.get("boot", 100) or 100)
    seed = N.seed_of(spec, 2011)
    rng = np.random.default_rng(seed)
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"How does the return to {dlab} vary with the unobserved resistance to taking it, and what would a policy that expands it achieve?",
        [("Design", f"{n0} units; treatment {dlab} ({N.pct(D.mean())} treated); instruments {', '.join(zs)}", "The MTE is the effect for people at the margin of indifference at each value u of unobserved resistance U_D (Heckman and Vytlacil 2005)."),
         ("Controls", ", ".join(xs + cats) if xs or cats else "none", "Enter the choice equation and, linearly, both potential outcomes (separable MTE)."),
         ("Identification", "variation in the propensity score P(Z, X)", "The MTE is the derivative of E[Y | X, P] in P; only u inside the support of P is identified without extrapolation."),
         ("Parameters", "ATE, ATT, ATU, MPRTE and the PRTE of raising P by " + N.num(alpha, 2), "All are weighted averages of the same MTE curve.")])))
    # ---------------------------------------------------------------- stage 2
    W = np.column_stack([X, Zm])
    gam, Vg, ll1 = _probit(D, W)
    _, _, ll0 = _probit(D, X)
    LR = 2 * (ll1 - ll0)
    P = stats.norm.cdf(W @ gam)
    lo_s, hi_s = max(P[D == 1].min(), P[D == 0].min()), min(P[D == 1].max(), P[D == 0].max())
    if trim > 0:
        lo_s, hi_s = max(lo_s, np.quantile(P, trim)), min(hi_s, np.quantile(P, 1 - trim))
    keep = (P >= lo_s) & (P <= hi_s)
    Wz, pz = _wald(gam, Vg, list(range(X.shape[1], W.shape[1])))
    pre = [N.vrow(f"Instruments in the choice probit: {', '.join(zs)} (LR)", LR, float(stats.chi2.sf(LR, len(zs))), f(stats.chi2.ppf(0.95, len(zs)), 3),
                  "relevant" if stats.chi2.sf(LR, len(zs)) < 0.05 else "irrelevant", "The instruments shift the propensity score." if stats.chi2.sf(LR, len(zs)) < 0.05 else "No exogenous variation in P: the MTE is not identified.",
                  dist="chi2", df=[len(zs)]),
           N.vrow("Wald test of the instruments in the probit", Wz, pz, None, "", "", dist="chi2", df=[len(zs)]),
           N.vrow("Common support of P for treated and untreated", f"{N.num(lo_s, 3)} to {N.num(hi_s, 3)}", None, None, f"{int(keep.sum())} of {n0} units kept",
                  "Wide support: the MTE is identified over most of [0, 1]." if hi_s - lo_s > 0.7 else "Narrow support: ATE, ATT and ATU rely on extrapolating the MTE outside the support.")]
    # variation of P due to instruments alone (holding X)
    Pz0 = stats.norm.cdf(X @ gam[:X.shape[1]] + Zm.mean(0) @ gam[X.shape[1]:])
    sh = float(np.var(P - Pz0) / np.var(P)) if np.var(P) > 0 else 0.0
    pre.append(N.vrow("Share of the variance of P that comes from the instruments", sh, None, None, N.pct(sh),
                      "Most identifying variation comes from the controls: the separability assumption carries much of the weight." if sh < 0.2 else "The instruments supply a good part of the variation in P."))
    tabs.append(N.stage(2, N.vtable("Pre-estimation tests", pre, "Propensity score from a probit of the treatment on the controls and instruments; support trimmed at the " + N.pct(trim, 0) + " tails.")))
    y, D, X, P = y[keep], D[keep], X[keep], P[keep]
    n = len(y)
    # ---------------------------------------------------------------- stage 4 estimates (needed for stage 3 evidence)
    fp = _mte_fit(y, D, X, P, K, "poly")
    fn_ = _mte_fit(y, D, X, P, K, "normal")
    Wh, ph = _wald(fp["b"], fp["V"], fp["hidx"])
    # ---------------------------------------------------------------- stage 3
    tabs.append(N.stage(3, N.tree_table([
        ("Do the instruments move P?", f"LR {N.num(LR, 1)}, {N.pv(float(stats.chi2.sf(LR, len(zs))))}", "yes" if stats.chi2.sf(LR, len(zs)) < 0.05 else "no", "local IV is possible" if stats.chi2.sf(LR, len(zs)) < 0.05 else "stop: no identification"),
        ("Is the support wide?", f"{N.num(lo_s, 2)} to {N.num(hi_s, 2)}", "yes" if hi_s - lo_s > 0.7 else "partly", f"polynomial MTE of degree {K}" + ("" if hi_s - lo_s > 0.7 else "; treat ATE/ATT/ATU as extrapolations")),
        ("Is there essential heterogeneity?", f"Wald on the nonlinear terms of K(P): {N.pv(ph)}", "yes" if ph < 0.05 else "not detected", "the MTE slopes in u: IV, ATE and ATT differ" if ph < 0.05 else "a flat MTE: IV estimates the ATE"),
        ("Parametric check", "normal selection model", "compare", "joint normal MTE in Stage 6")])))
    iv_b, iv_V, _ = _tsls(y, np.column_stack([D, X]), np.column_stack([P, X]))
    ols_b, ols_V, _ = _ols(y, np.column_stack([D, X]))
    par = _mte_params(fp, X, D, P, alpha)
    parn = _mte_params(fn_, X, D, P, alpha)
    bt = {k: [] for k in par}
    ug = np.linspace(max(lo_s, 0.01), min(hi_s, 0.99), 25)
    xbar = X.mean(0)
    curve = xbar @ fp["delta"] + fp["kd"](ug)
    cb = []
    Wfull = np.column_stack([X, np.zeros((n, 0))])
    for _ in range(B):
        ix = rng.integers(0, n, n)
        try:
            fb = _mte_fit(y[ix], D[ix], Wfull[ix], P[ix], K, "poly")
            pb = _mte_params(fb, X[ix], D[ix], P[ix], alpha)
        except np.linalg.LinAlgError:
            continue
        for k in pb:
            bt[k].append(pb[k])
        cb.append(X[ix].mean(0) @ fb["delta"] + fb["kd"](ug))
    se = {k: float(np.std(v, ddof=1)) if len(v) > 2 else np.nan for k, v in bt.items()}
    cb = np.array(cb)
    rows = [_row("OLS with controls", ols_b[0], np.sqrt(ols_V[0, 0])), _row("IV with the propensity score as instrument (LATE-type)", iv_b[0], np.sqrt(iv_V[0, 0]))]
    lab = {"ATE": "ATE (average treatment effect)", "ATT": "ATT (effect on the treated)", "ATU": "ATU (effect on the untreated)", "MPRTE": "MPRTE (marginal policy-relevant effect)",
           "PRTE": f"PRTE of raising everyone's P by {N.num(alpha, 2)}"}
    for k in par:
        rows.append(_row(f"{lab[k]}, polynomial MTE (bootstrap s.e.)", par[k], se[k]))
    tabs.append(N.stage(4, table(f"Effect of {dlab} on {yn}", EST_COLS, rows,
                                 f"Polynomial MTE: E[Y | X, P] = X b0 + P X (b1 - b0) + sum of P^j, j = 2..{K}; MTE(x, u) = x (b1 - b0) + K'(u). {B} bootstrap draws hold the propensity score fixed.")))
    # ---------------------------------------------------------------- stage 5
    diag = [N.vrow(f"Essential heterogeneity: nonlinear terms of K(P) = 0 (degree {K})", Wh, ph, f(stats.chi2.ppf(0.95, len(fp['hidx'])), 3), "MTE varies with u" if ph < 0.05 else "MTE flat in u",
                   "Selection on gains: people with low resistance gain differently from those at the margin." if ph < 0.05 else "No evidence that gains drive selection (Heckman, Schmierer and Urzua 2010).",
                   dist="chi2", df=[len(fp["hidx"])]),
            N.vrow("Normal model: rho1 = rho0 (z test)", fn_["rho"][2], float(2 * stats.norm.sf(abs(fn_["rho"][2]))), "1.96",
                   "slope in u" if abs(fn_["rho"][2]) > 1.96 else "no slope", f"Normal MTE slope rho1 - rho0 = {N.num(fn_['rho'][0] - fn_['rho'][1], 3)}.", dist="z")]
    sl = float(curve[-1] - curve[0])
    diag.append(N.vrow("Slope of the MTE over the support (last minus first point)", sl, None, None, "falling" if sl < 0 else "rising",
                       "Those most eager to take the treatment gain most (positive selection on gains)." if sl < 0 else "Those most eager gain least (reverse selection on gains)."))
    tabs.append(N.stage(5, N.vtable("Diagnostics", diag)))
    # ---------------------------------------------------------------- stage 6
    rob = [["Normal selection model (Heckman two-step)", N.num(parn["ATE"], 4), N.num(parn["ATT"], 4), N.num(parn["ATU"], 4), N.num(parn["MPRTE"], 4)]]
    for K2 in sorted({2, 3, 4} - {K}):
        f2 = _mte_fit(y, D, X, P, K2, "poly")
        p2 = _mte_params(f2, X, D, P, alpha)
        rob.append([f"Polynomial of degree {K2}", N.num(p2["ATE"], 4), N.num(p2["ATT"], 4), N.num(p2["ATU"], 4), N.num(p2["MPRTE"], 4)])
    for t2 in (0.05,):
        lo2, hi2 = np.quantile(P, t2), np.quantile(P, 1 - t2)
        k2 = (P >= lo2) & (P <= hi2)
        f2 = _mte_fit(y[k2], D[k2], X[k2], P[k2], K, "poly")
        p2 = _mte_params(f2, X[k2], D[k2], P[k2], alpha)
        rob.append([f"Support trimmed at {N.pct(t2, 0)} tails", N.num(p2["ATE"], 4), N.num(p2["ATT"], 4), N.num(p2["ATU"], 4), N.num(p2["MPRTE"], 4)])
    tabs.append(N.stage(6, table("Robustness of the treatment parameters", ["Variant", "ATE", "ATT", "ATU", "MPRTE"], rob)))
    # ---------------------------------------------------------------- stage 7
    band = (list(np.quantile(cb, 0.025, axis=0)), list(np.quantile(cb, 0.975, axis=0))) if len(cb) > 10 else None
    charts.append(chart("Marginal treatment effect at mean characteristics", list(ug), [("polynomial MTE", list(curve)), ("normal MTE", list(xbar @ fn_["delta"] + fn_["kd"](ug)))],
                        "unobserved resistance u", f"effect on {yn}", band=band))
    hist_t, edges = np.histogram(P[D == 1], bins=20, range=(0, 1))
    hist_u, _ = np.histogram(P[D == 0], bins=20, range=(0, 1))
    charts.append(chart("Propensity score by treatment status (support)", list(0.5 * (edges[1:] + edges[:-1])), [("treated", list(hist_t)), ("untreated", list(hist_u))], "propensity score", "units", kind="bar"))
    wt = [["u = " + N.num(u_, 2), N.num(xbar @ fp["delta"] + float(fp["kd"](u_)), 4), N.num(float(np.mean(P > u_) / P.mean()), 3), N.num(float(np.mean(P <= u_) / (1 - P).mean()), 3)] for u_ in ug[::4]]
    tabs.append(N.stage(7, table("MTE and the weights that turn it into ATT and ATU", ["Resistance", "MTE at mean X", "ATT weight", "ATU weight"], wt,
                                 "ATT puts weight on low u (people eager to take the treatment), ATU on high u. A falling MTE therefore gives ATT > ATE > ATU.")))
    # ---------------------------------------------------------------- stage 8
    method = (f"We estimate marginal treatment effects of {dlab} on {yn} by local instrumental variables (Heckman and Vytlacil 2005). A probit of the treatment on the controls and {', '.join(zs)} gives the "
              f"propensity score; on its common support we fit a separable model E[Y | X, P] = X b0 + P X (b1 - b0) + K(P) with a polynomial K of degree {K} and derive the ATE, ATT, ATU and policy-relevant "
              f"effects as weighted averages of the MTE (Carneiro, Heckman and Vytlacil 2011). We test for essential heterogeneity and compare with a joint-normal selection model.")
    results = (f"The ATE is {N.num(par['ATE'], 3)} (s.e. {N.num(se['ATE'], 3)}), the ATT {N.num(par['ATT'], 3)} and the ATU {N.num(par['ATU'], 3)}; the marginal policy-relevant effect is {N.num(par['MPRTE'], 3)}. "
               f"The test of essential heterogeneity gives {N.pv(ph)}. The IV estimate with the propensity score is {N.num(iv_b[0], 3)}.")
    limits = (f"The propensity score has support {N.num(lo_s, 2)} to {N.num(hi_s, 2)}, so parameters that need the MTE outside it are extrapolations from the polynomial. Separability (the same "
              f"MTE shape for every x) lets variation in the controls identify the curve, which is an assumption, not a result. Bootstrap draws hold the first-stage propensity score fixed.")
    referee = [("Where does the variation in P come from?", "Stage 2 share from the instruments."), ("Is the MTE identified where it is reported?", "Stage 2 support and Stage 7 chart."),
               ("Does the shape depend on the polynomial?", "Stage 6 other degrees and the normal model."), ("Why do ATE, ATT and ATU differ?", "Stage 7 weights.")]
    exhibits = [("Table 1", "Choice equation and support", "Stage 2"), ("Table 2", "OLS, IV and MTE-based parameters", "Stage 4"), ("Table 3", "Heterogeneity tests", "Stage 5"),
                ("Figure 1", "MTE curve with bootstrap band", "Stage 7 chart"), ("Figure 2", "Support of the propensity score", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("mte", spec, seed)
    summary = [stat("Units on support", n), stat("ATE", par["ATE"], 4), stat("ATT", par["ATT"], 4), stat("ATU", par["ATU"], 4), stat("MPRTE", par["MPRTE"], 4), stat("Heterogeneity p", ph, 3)]
    notes = ["Nine stages: design, choice equation and support, specification tree, local IV estimates of ATE/ATT/ATU/PRTE, heterogeneity tests, robustness to the polynomial and the normal model, MTE and weights, paper kit, reproducibility.",
             "References: Heckman and Vytlacil (2005), Econometrica 73, 669-738; Heckman, Urzua and Vytlacil (2006), Review of Economics and Statistics 88, 389-432; Carneiro, Heckman and Vytlacil (2011), "
             "American Economic Review 101, 2754-2781; Heckman, Schmierer and Urzua (2010), Journal of Econometrics 158, 177-203; Brinch, Mogstad and Wiswall (2017), Journal of Political Economy 125, 985-1039."]
    return result("mte", f"Marginal treatment effects: {dlab} on {yn}", n, summary, tabs, charts, notes)


# ==================================================================================================== 33 augmented synthetic control, several treated units
def _proj_simplex(v):
    """Euclidean projection of each row of v onto the probability simplex (Duchi et al. 2008)."""
    v = np.atleast_2d(v)
    u = -np.sort(-v, axis=1)
    css = np.cumsum(u, axis=1) - 1
    ind = np.arange(1, v.shape[1] + 1)
    cond = u - css / ind > 0
    r = cond.shape[1] - 1 - np.argmax(cond[:, ::-1], axis=1)
    th = css[np.arange(v.shape[0]), r] / (r + 1)
    return np.maximum(v - th[:, None], 0)


def _msynth(pre, nu, iters=600):
    """Partially pooled synthetic control weights (Ben-Michael, Feller and Rothstein 2022).
    pre: list over treated units of (y_j pre vector, donor matrix pre x donors, event-time index of each pre period).
    Minimises (1 - nu) mean_j ||y_j - Y_j w_j||^2 / T_j + nu ||mean_j (y_j - Y_j w_j) aligned by event time||^2 / L over simplex weights (FISTA)."""
    J = len(pre)
    nd = pre[0][1].shape[1]
    L = min(len(p[0]) for p in pre)
    Wt = np.full((J, nd), 1.0 / nd)
    lip = 0.0
    for yj, Yj, _ in pre:
        lip = max(lip, np.linalg.norm(Yj, 2) ** 2 / len(yj))
    step = 1.0 / (2 * lip * (1 + nu * J) + 1e-12)
    Z, tk = Wt.copy(), 1.0

    def grad(W):
        G = np.zeros_like(W)
        pooled = np.zeros(L)
        res = []
        for j, (yj, Yj, _) in enumerate(pre):
            r = yj - Yj @ W[j]
            res.append(r)
            pooled += r[-L:] / J
        for j, (yj, Yj, _) in enumerate(pre):
            G[j] = -2 * (1 - nu) / J * (Yj.T @ res[j]) / len(yj) - 2 * nu / J * (Yj[-L:].T @ pooled) / L
        return G
    for _ in range(iters):
        Wn = _proj_simplex(Z - step * grad(Z))
        tn = (1 + np.sqrt(1 + 4 * tk ** 2)) / 2
        Z = Wn + (tk - 1) / tn * (Wn - Wt)
        Wt, tk = Wn, tn
    return Wt


def _imbalance(pre, W):
    J = len(pre)
    L = min(len(p[0]) for p in pre)
    pooled = np.zeros(L)
    qsep = 0.0
    for j, (yj, Yj, _) in enumerate(pre):
        r = yj - Yj @ W[j]
        qsep += (r @ r) / len(yj) / J
        pooled += r[-L:] / J
    return float(np.sqrt(qsep)), float(np.sqrt(pooled @ pooled / L)), pooled


def _ridge_loo(Xd, yd, grid):
    """Ridge of yd on Xd (donors) with intercept; lambda by leave-one-out CV. Returns coefficients (no intercept) and lambda."""
    xm, ym = Xd.mean(0), yd.mean()
    Xc, yc = Xd - xm, yd - ym
    best = (np.inf, None, None)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    for lam in grid:
        dg = s ** 2 / (s ** 2 + lam)
        H = (U * dg) @ U.T
        fit = H @ yc
        h = np.diag(H) + 1.0 / len(yd)
        cv = np.mean(((yc - fit) / np.clip(1 - h, 1e-6, None)) ** 2)
        if cv < best[0]:
            beta = Vt.T @ ((s / (s ** 2 + lam)) * (U.T @ yc))
            best = (cv, beta, lam)
    return best[1], best[2]


def _ascm_core(Y, adopt, units_t, donors, E, nu, augment, lmax=None):
    """Event-time effects for each treated unit. Y: units x T (row order as given), adopt: column index of adoption.
    Returns dict: tau (J x (E+1) with NaN), pre gaps (J x L), weights, nu used, lambdas."""
    Ymat = Y
    pre = []
    for j in units_t:
        a = adopt[j]
        lo = 0 if lmax is None else max(0, a - lmax)
        yj = Ymat[j, lo:a]
        YD = Ymat[donors, lo:a].T
        mj, mD = yj.mean(), YD.mean(0)
        pre.append((yj - mj, YD - mD, np.arange(lo - a, 0)))
    if nu is None:
        W0 = _msynth(pre, 0.0)
        qs, qp, _ = _imbalance(pre, W0)
        nu = float(min(1.0, qp / qs)) if qs > 0 else 0.0
    W = _msynth(pre, nu)
    T = Ymat.shape[1]
    tau = np.full((len(units_t), E + 1), np.nan)
    lam_used = []
    for jj, j in enumerate(units_t):
        a = adopt[j]
        lo = 0 if lmax is None else max(0, a - lmax)
        mj = Ymat[j, lo:a].mean(); mD = Ymat[donors, lo:a].mean(1)
        yjp, YDp = pre[jj][0], pre[jj][1]
        for e in range(E + 1):
            t = a + e
            if t >= T:
                break
            yt = Ymat[j, t] - mj
            YDt = Ymat[donors, t] - mD
            g = yt - W[jj] @ YDt
            if augment:
                beta, lam = _ridge_loo(YDp.T, YDt, np.logspace(-3, 3, 13) * max(np.var(YDp), 1e-9) * len(yjp))
                g -= beta @ (yjp - YDp @ W[jj])
                lam_used.append(lam)
            tau[jj, e] = g
    qs, qp, pooled = _imbalance(pre, W)
    return dict(tau=tau, W=W, nu=nu, qsep=qs, qpool=qp, pooled=pooled, lam=lam_used)


def _att(tau):
    by_e = np.nanmean(tau, axis=0)
    return by_e, float(np.nanmean(tau))


def ascm(df, spec):
    yn = need(spec, "y", "outcome")
    un = need(spec, "unit", "unit")
    tn = need(spec, "time", "time")
    dn = need(spec, "treatment", "treatment indicator (0/1, stays on)")
    distinct([yn, un, tn, dn], [])
    E = int(spec.get("horizon", 10) or 10)
    nu_in = spec.get("nu", "")
    nu_fix = None if str(nu_in).strip() in ("", "None", "auto") else float(nu_in)
    aug = str(spec.get("augment", "ridge")) != "none"
    seed = N.seed_of(spec, 2022)
    d = df[[un, tn, yn, dn]].copy()
    d[yn] = pd.to_numeric(d[yn], errors="coerce"); d[dn] = pd.to_numeric(d[dn], errors="coerce"); d[tn] = pd.to_numeric(d[tn], errors="coerce")
    d = d.dropna()
    Yw = d.pivot_table(index=un, columns=tn, values=yn)
    Dw = d.pivot_table(index=un, columns=tn, values=dn)
    if Yw.isna().any().any():
        raise OESError("The panel must be balanced (every unit observed in every period).")
    times = np.array(Yw.columns, float)
    T = len(times)
    Dv = Dw.to_numpy(float)
    first = np.array([np.argmax(r > 0) if (r > 0).any() else -1 for r in Dv])
    always = first == 0
    keepu = ~always
    Yv = Yw.to_numpy(float)[keepu]
    first = first[keepu]
    names = np.array(Yw.index)[keepu]
    donors = np.where(first < 0)[0]
    treated = np.where(first > 0)[0]
    if len(donors) < 3 or len(treated) < 1:
        raise OESError("Need at least one treated unit and three never-treated units.")
    nU = len(names)
    cohorts = sorted(set(first[treated]))
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"What did adopting {dn} do to {yn}, unit by unit and on average, when units adopt at different dates?",
        [("Design", f"{nU} units over {T} periods ({N.num(times[0], 0)} to {N.num(times[-1], 0)}); {len(treated)} adopt at {len(cohorts)} dates, {len(donors)} never adopt", "Never-adopters are the donor pool; units treated from the first period are dropped (" + str(int(always.sum())) + ")."),
         ("Estimand", f"average effect at 0 to {E} periods after adoption", "Averages unit-level synthetic-control gaps by event time."),
         ("Method", "partially pooled SCM with intercept, augmented by a ridge outcome model", "Ben-Michael, Feller and Rothstein (2021, 2022): pooling trades unit-level fit for fit of the average; ridge augmentation removes the bias left by imperfect fit."),
         ("Benchmarks", "two-way fixed effects and a never-treated DiD", "TWFE can be biased with staggered adoption and heterogeneous effects (Goodman-Bacon 2021).")])))
    # ---------------------------------------------------------------- stage 2: TWFE event study pre-trends, hull check
    ev = np.full((nU, T), np.nan)
    for i in treated:
        ev[i] = np.arange(T) - first[i]
    lead_bins = [-5, -4, -3, -2]
    lag_bins = list(range(0, E + 1))
    rows_ = []
    yv, Xev, cl = [], [], []
    for i in range(nU):
        for t in range(T):
            r = []
            e = ev[i, t]
            for lb in lead_bins:
                r.append(1.0 if np.isfinite(e) and ((e <= lb) if lb == -5 else (e == lb)) else 0.0)
            for lg in lag_bins:
                r.append(1.0 if np.isfinite(e) and ((e >= lg) if lg == E else (e == lg)) else 0.0)
            Xev.append(r); yv.append(Yv[i, t]); cl.append(i); rows_.append((i, t))
    Xev = np.array(Xev); yv = np.array(yv); cl = np.array(cl)
    ui = np.array([r[0] for r in rows_]); ti = np.array([r[1] for r in rows_])

    def _within(M, w=None):
        M = M.astype(float).copy()
        for _ in range(50):
            M0 = M.copy()
            for g_ in (ui, ti):
                s_ = np.zeros((g_.max() + 1,) + M.shape[1:]); np.add.at(s_, g_, M)
                M -= (s_ / np.bincount(g_)[:, None] if M.ndim > 1 else s_ / np.bincount(g_))[g_]
            if np.max(np.abs(M - M0)) < 1e-10:
                break
        return M
    ytil = _within(yv)
    Xtil = _within(Xev)
    bE, VE, _ = _ols(ytil, Xtil, cluster=cl)
    Wpre, ppre = _wald(bE, VE, [0, 1, 2, 3])
    dstat = np.array([1.0 if np.isfinite(ev[ui[k], ti[k]]) and ev[ui[k], ti[k]] >= 0 else 0.0 for k in range(len(yv))])
    bS, VS, _ = _ols(ytil, _within(dstat)[:, None], cluster=cl)
    outside = []
    for i in treated:
        a = first[i]
        yj = Yv[i, :a] - Yv[i, :a].mean()
        YD = Yv[donors, :a] - Yv[donors, :a].mean(1, keepdims=True)
        outside.append(np.mean((yj > YD.max(0)) | (yj < YD.min(0))))
    pre = [N.vrow("Event-study pre-trends: four leads jointly zero (TWFE, clustered)", Wpre, ppre, f(stats.chi2.ppf(0.95, 4), 3), "pre-trends" if ppre < 0.05 else "no pre-trends",
                  "Parallel trends is doubtful: a method that matches pre-treatment paths is preferable." if ppre < 0.05 else "No evidence against parallel trends in the TWFE event study.", dist="chi2", df=[4]),
           N.vrow("Pre-treatment periods by adoption date", ", ".join(f"{N.num(times[c], 0)}: {int(c)}" for c in cohorts), None, None, f"shortest {min(cohorts)}",
                  "Few pre-periods make unit-level fits noisy; pooling helps."),
           N.vrow("Share of treated pre-periods outside the donors' range (demeaned)", float(np.mean(outside)), None, None, N.pct(float(np.mean(outside))),
                  "Some treated paths lie outside the donors' convex hull: plain SCM cannot fit them and augmentation is needed." if np.mean(outside) > 0.05 else "Treated paths are inside the donors' range.")]
    tabs.append(N.stage(2, N.vtable("Pre-estimation checks", pre)))
    # ---------------------------------------------------------------- estimation
    adopt = first
    core = _ascm_core(Yv, adopt, treated, donors, E, nu_fix, aug)
    by_e, att = _att(core["tau"])
    core_sep = _ascm_core(Yv, adopt, treated, donors, E, 0.0, False)
    core_sepA = _ascm_core(Yv, adopt, treated, donors, E, 0.0, aug)
    core_pool = _ascm_core(Yv, adopt, treated, donors, E, 1.0, aug)
    nu = core["nu"]
    # ---------------------------------------------------------------- stage 3
    tabs.append(N.stage(3, N.tree_table([
        ("Do TWFE pre-trends hold?", f"{N.pv(ppre)}", "yes" if ppre >= 0.05 else "no", "TWFE as a benchmark only (staggered adoption)"),
        ("Can unit-level SCM fit each treated unit?", f"unit RMS imbalance {N.num(core_sep['qsep'], 4)}", "partly", "pool to balance the average path"),
        ("How much pooling?", f"pooled imbalance {N.num(core_sep['qpool'], 4)} under separate SCM", f"nu = {N.num(nu, 3)}", "nu = pooled / unit imbalance of the separate fit (Ben-Michael et al. 2022)"),
        ("Is the fit good enough to skip augmentation?", f"{N.pct(float(np.mean(outside)))} of pre-periods outside the hull", "no" if aug else "user choice", "ridge-augmented partially pooled SCM" if aug else "partially pooled SCM without augmentation")])))
    # jackknife over units
    G = nU
    jk = []
    for g_ in range(G):
        keep_ = np.array([i for i in range(nU) if i != g_])
        d2 = np.array([np.where(keep_ == i)[0][0] for i in donors if i != g_])
        t2 = np.array([np.where(keep_ == i)[0][0] for i in treated if i != g_])
        if len(t2) == 0 or len(d2) < 3:
            continue
        c2 = _ascm_core(Yv[keep_], adopt[keep_], t2, d2, E, nu, aug)
        b2_, a2_ = _att(c2["tau"])
        jk.append(np.r_[b2_, a2_])
    jk = np.array(jk)
    Gj = len(jk)
    se_jk = np.sqrt((Gj - 1) / Gj * np.sum((jk - jk.mean(0)) ** 2, axis=0))
    se_e, se_att = se_jk[:-1], se_jk[-1]
    # never-treated DiD (base period a-1)
    tau_dd = np.full((len(treated), E + 1), np.nan)
    for jj, j in enumerate(treated):
        a = adopt[j]
        for e in range(E + 1):
            if a + e < T:
                tau_dd[jj, e] = (Yv[j, a + e] - Yv[j, a - 1]) - np.mean(Yv[donors, a + e] - Yv[donors, a - 1])
    dd_e, dd_att = _att(tau_dd)
    rows = [_row("TWFE static DiD (clustered by unit)", bS[0], np.sqrt(VS[0, 0])),
            [f"Never-treated DiD, average of 0 to {E} periods", f(dd_att, 4), None, None, None, None],
            ["Separate SCM with intercept (nu = 0)", f(_att(core_sep["tau"])[1], 4), None, None, None, None],
            _row(f"Augmented partially pooled SCM (nu = {N.num(nu, 2)}), jackknife s.e.", att, se_att)]
    tabs.append(N.stage(4, table(f"Average effect of {dn} on {yn}, 0 to {E} periods after adoption", EST_COLS, rows,
                                 f"Event-time effects are averaged over all treated unit-periods up to {E} periods after adoption. Jackknife over all {Gj} units.")))
    evrows = [[f"{e}", f(by_e[e], 4), f(se_e[e], 4), f(by_e[e] - 1.96 * se_e[e], 4), f(by_e[e] + 1.96 * se_e[e], 4), f(dd_e[e], 4), f(bE[4 + e], 4),
               int(np.sum(np.isfinite(core["tau"][:, e])))] for e in range(E + 1)]
    tabs.append(N.stage(4, table("Effects by period since adoption", ["Event time", "ASCM", "Jackknife s.e.", "Low 95%", "High 95%", "Never-treated DiD", "TWFE event study", "Treated units"], evrows)))
    # ---------------------------------------------------------------- stage 5
    ne = 1.0 / np.sum(core["W"] ** 2, axis=1)
    diag = [N.vrow("Unit-level RMS pre-treatment imbalance: separate / pooled fit", f"{N.num(core_sep['qsep'], 4)} / {N.num(core['qsep'], 4)}", None, None, "", "Pooling worsens unit fit a little to improve the average."),
            N.vrow("RMS imbalance of the average path: separate / pooled fit", f"{N.num(core_sep['qpool'], 4)} / {N.num(core['qpool'], 4)}", None, None,
                   "improved" if core["qpool"] < core_sep["qpool"] else "not improved", "The pre-treatment average gap should be close to zero."),
            N.vrow("Effective number of donors per treated unit (median)", float(np.median(ne)), None, None, N.num(float(np.median(ne)), 1),
                   "Few donors per unit: results lean on a handful of states." if np.median(ne) < 3 else "Weights are spread over several donors."),
            N.vrow("Largest donor weight", float(core["W"].max()), None, None, N.num(float(core["W"].max()), 3), "")]
    if core["lam"]:
        diag.append(N.vrow("Ridge penalty chosen by leave-one-out CV (median)", float(np.median(core["lam"])), None, None, "", "Smaller values mean more augmentation."))
    tabs.append(N.stage(5, N.vtable("Diagnostics of fit and weights", diag)))
    # ---------------------------------------------------------------- stage 6
    rob = [["Baseline", f(att, 4), N.num(nu, 2)],
           ["Separate SCM, augmented (nu = 0)", f(_att(core_sepA["tau"])[1], 4), "0"],
           ["Fully pooled, augmented (nu = 1)", f(_att(core_pool["tau"])[1], 4), "1"],
           ["Partially pooled, no augmentation", f(_att(_ascm_core(Yv, adopt, treated, donors, E, nu, False)["tau"])[1], 4), N.num(nu, 2)],
           ["Last 5 pre-periods only", f(_att(_ascm_core(Yv, adopt, treated, donors, E, nu, aug, lmax=5)["tau"])[1], 4), N.num(nu, 2)]]
    early = [j for j in treated if adopt[j] == min(cohorts)]
    if len(early) < len(treated):
        t3 = np.array([j for j in treated if adopt[j] != min(cohorts)])
        rob.append([f"Drop the earliest adopters ({N.num(times[min(cohorts)], 0)})", f(_att(_ascm_core(Yv, adopt, t3, donors, E, nu, aug)["tau"])[1], 4), N.num(nu, 2)])
    late = [j for j in treated if adopt[j] == max(cohorts)]
    if len(late) < len(treated):
        t3 = np.array([j for j in treated if adopt[j] != max(cohorts)])
        rob.append([f"Drop the latest adopters ({N.num(times[max(cohorts)], 0)})", f(_att(_ascm_core(Yv, adopt, t3, donors, E, nu, aug)["tau"])[1], 4), N.num(nu, 2)])
    # in-time placebo: pretend adoption 3 periods earlier, use only pre-treatment data
    t_pl = np.array([j for j in treated if adopt[j] - 3 >= 3])
    if len(t_pl):
        adopt_pl = adopt.copy(); adopt_pl[t_pl] = adopt[t_pl] - 3
        cp = _ascm_core(Yv, adopt_pl, t_pl, donors, 2, nu, aug)
        rob.append(["In-time placebo: adoption moved 3 periods earlier (effects at 0 to 2, before the real date)", f(_att(cp["tau"])[1], 4), "should be close to 0"])
    tabs.append(N.stage(6, table("Robustness", ["Variant", "Average effect", "nu"], rob)))
    # ---------------------------------------------------------------- stage 7
    charts.append(chart(f"Effect of {dn} on {yn} by period since adoption", list(range(E + 1)),
                        [("augmented pooled SCM", list(by_e)), ("never-treated DiD", list(dd_e)), ("TWFE event study", list(bE[4:4 + E + 1]))],
                        "periods since adoption", f"effect on {yn}", band=(list(by_e - 1.96 * se_e), list(by_e + 1.96 * se_e))))
    L = len(core["pooled"])
    charts.append(chart("Average pre-treatment gap (treated minus synthetic, demeaned)", list(range(-L, 0)), [("pooled fit", list(core["pooled"])), ("separate fit", list(core_sep["pooled"]))],
                        "periods before adoption", "gap"))
    coh = []
    for c_ in cohorts:
        ix = [jj for jj, j in enumerate(treated) if adopt[j] == c_]
        coh.append([N.num(times[c_], 0), len(ix), f(np.nanmean(core["tau"][ix]), 4)])
    tabs.append(N.stage(7, table("Average effect by adoption date", ["Adoption", "Units", "Average effect 0 to " + str(E)], coh, "Cohort effects differ in length of follow-up; read them as heterogeneity, not as separate estimates of one number.")))
    # ---------------------------------------------------------------- stage 8
    method = (f"We estimate the effect of {dn} on {yn} with the augmented synthetic control method for staggered adoption (Ben-Michael, Feller and Rothstein 2022). Each adopting unit gets synthetic-control "
              f"weights over the {len(donors)} never-adopting units, fitted to demeaned pre-adoption outcomes, with partial pooling (nu = {N.num(nu, 2)}) that also balances the average pre-adoption path; "
              f"a ridge regression of post-adoption outcomes on pre-adoption outcomes removes the remaining imbalance. Standard errors are jackknife over units.")
    results = (f"Averaged over 0 to {E} periods after adoption the effect is {N.num(att, 4)} (s.e. {N.num(se_att, 4)}), against {N.num(bS[0], 4)} from two-way fixed effects and {N.num(dd_att, 4)} from a never-treated DiD. "
               f"The TWFE event study shows {N.pv(ppre)} for joint pre-trends.")
    limits = ("The donor pool is the never-adopting units only. The jackknife over units is conservative with few treated units of a cohort. Cohorts with late adoption contribute few post-periods, so later "
              "event times rest on fewer units.")
    referee = [("Do the synthetic units track the treated units before adoption?", "Stage 5 imbalance and Stage 7 pre-treatment chart."), ("Is the result driven by pooling or augmentation?", "Stage 6 nu = 0, nu = 1 and no augmentation."),
               ("Why not TWFE?", "Stage 4 comparison and the staggered-adoption bias of TWFE."), ("Any effect before adoption?", "Stage 6 in-time placebo.")]
    exhibits = [("Table 1", "Pre-trend and hull checks", "Stage 2"), ("Table 2", "Average effects by method", "Stage 4"), ("Table 3", "Effects by event time", "Stage 4"),
                ("Figure 1", "Event-time effects with jackknife band", "Stage 7 chart"), ("Figure 2", "Pre-treatment fit", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("ascm", spec, seed)
    summary = [stat("Treated units", len(treated)), stat("Donors", len(donors)), stat("Average effect", att, 4), stat("Jackknife s.e.", float(se_att), 4), stat("TWFE", float(bS[0]), 4), stat("nu", nu, 3)]
    notes = ["Nine stages: design, pre-trend and hull checks, pooling and augmentation choices, ASCM against TWFE and DiD, fit and weight diagnostics, robustness, event-time and cohort effects, paper kit, reproducibility.",
             "References: Abadie, Diamond and Hainmueller (2010), Journal of the American Statistical Association 105, 493-505; Ben-Michael, Feller and Rothstein (2021), Journal of the American Statistical "
             "Association 116, 1789-1803; Ben-Michael, Feller and Rothstein (2022), Journal of the Royal Statistical Society B 84, 351-381; Goodman-Bacon (2021), Journal of Econometrics 225, 254-277; "
             "Stevenson and Wolfers (2006), Quarterly Journal of Economics 121, 267-288."]
    return result("ascm", f"Augmented synthetic control, staggered adoption: {dn} on {yn}", int(nU * T), summary, tabs, charts, notes)


# ==================================================================================================== 34 dose-response with the generalized propensity score
def _gps_fit(t, X):
    g, _, e = _ols(t, X, hc=False)
    s = float(np.sqrt(e @ e / (len(t) - X.shape[1])))
    return g, s, e


def _gps_dr(y, t, X, grid, deg=2):
    """Hirano-Imbens GPS regression and dose-response at grid points; also stabilised-IPW MSM and OLS-adjusted curves."""
    g, s, e = _gps_fit(t, X)
    mu_x = X @ g
    r = stats.norm.pdf(t, mu_x, s)

    def design(tt, rr):
        cols = [np.ones_like(tt)] + [tt ** k for k in range(1, deg + 1)] + [rr, rr ** 2, tt * rr]
        return np.column_stack(cols)
    a, _, _ = _ols(y, design(t, r), hc=False)
    hi = np.array([np.mean(design(np.full_like(t, tg), stats.norm.pdf(tg, mu_x, s)) @ a) for tg in grid])
    # stabilised weights
    sw = stats.norm.pdf(t, t.mean(), t.std(ddof=1)) / np.clip(r, 1e-300, None)
    cap = np.quantile(sw, 0.99)
    swt = np.minimum(sw, cap)
    Xm = np.column_stack([np.ones_like(t)] + [t ** k for k in range(1, deg + 1)])
    bw = np.linalg.lstsq(Xm * np.sqrt(swt)[:, None], y * np.sqrt(swt), rcond=None)[0]
    ipw = np.column_stack([np.ones_like(grid)] + [grid ** k for k in range(1, deg + 1)]) @ bw
    Xo = np.column_stack([Xm, X[:, 1:]])
    bo, _, _ = _ols(y, Xo, hc=False)
    ols = np.array([np.mean(np.column_stack([np.ones_like(t)] + [np.full_like(t, tg) ** k for k in range(1, deg + 1)] + [X[:, 1:]]) @ bo) for tg in grid])
    return dict(hi=hi, ipw=ipw, ols=ols, g=g, s=s, r=r, e=e, sw=sw, swt=swt, a=a)


def _wcorr(x, t, w):
    w = w / w.sum()
    mx, mt = np.sum(w * x), np.sum(w * t)
    c = np.sum(w * (x - mx) * (t - mt))
    return float(c / np.sqrt(np.sum(w * (x - mx) ** 2) * np.sum(w * (t - mt) ** 2) + 1e-300))


def dose_gps(df, spec):
    yn = need(spec, "y", "outcome")
    tn = need(spec, "treatment", "continuous treatment")
    xs = as_list(spec.get("x"))
    cats = as_list(spec.get("categorical"))
    distinct([yn, tn], xs + cats)
    ty = str(spec.get("transform_y", "none"))
    tt = str(spec.get("transform_t", "log"))
    B = int(spec.get("boot", 100) or 100)
    seed = N.seed_of(spec, 2004)
    rng = np.random.default_rng(seed)
    d = df[list(dict.fromkeys([yn, tn] + xs + cats))].copy()
    for c_ in [yn, tn] + xs:
        d[c_] = pd.to_numeric(d[c_], errors="coerce")
    d = d.dropna()
    n_all = len(d)
    if tt == "log":
        d = d[d[tn] > 0]
    if ty == "log":
        nz = int((d[yn] <= 0).sum())
        d = d[d[yn] > 0]
    else:
        nz = 0
    y = np.log(d[yn].to_numpy(float)) if ty == "log" else d[yn].to_numpy(float)
    t = np.log(d[tn].to_numpy(float)) if tt == "log" else d[tn].to_numpy(float)
    Xc, cn = _dummies(d, cats)
    Xraw = np.column_stack(([d[xs].to_numpy(float)] if xs else []) + ([Xc] if Xc.shape[1] else []))

    n = len(y)
    X = np.column_stack([np.ones(n), Xraw])
    tl = f"log {tn}" if tt == "log" else tn
    yl = f"log {yn}" if ty == "log" else yn
    grid = np.quantile(t, np.linspace(0.05, 0.95, 19))
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"How does {yn} change with the dose of {tn}, holding the observed confounders fixed?",
        [("Design", f"{n} units with a positive dose" + (f" and positive {yn}" if ty == "log" else "") + f" (of {n_all})", "A continuous treatment: the target is the whole dose-response curve E[Y(t)], not a single effect."),
         ("Treatment scale", tl, "The generalized propensity score assumes a normal treatment given X; the log usually brings a skewed dose closer to normal."),
         ("Outcome scale", yl, f"{nz} units with a zero outcome are dropped on the log scale; Stage 6 reports the level outcome." if ty == "log" else "Levels."),
         ("Confounders", ", ".join(xs + cats), "Weak unconfoundedness: Y(t) independent of the dose given X, for every t (Hirano and Imbens 2004)."),
         ("Estimators", "GPS regression, stabilised IPW, subclassification, OLS", "Each uses the same X; agreement across them is the robustness check.")])))
    # ---------------------------------------------------------------- stage 2
    fit = _gps_dr(y, t, X, grid)
    e = fit["e"]
    jb = stats.jarque_bera(e)
    sk, ku = float(stats.skew(e)), float(stats.kurtosis(e) + 3)
    Rg2 = 1 - float(e @ e) / float(((t - t.mean()) ** 2).sum())
    corr0 = [abs(float(np.corrcoef(Xraw[:, j], t)[0, 1])) for j in range(Xraw.shape[1])]
    corr1 = [abs(_wcorr(Xraw[:, j], t, fit["swt"])) for j in range(Xraw.shape[1])]
    # Hirano-Imbens blocking balance: terciles of the dose, quintiles of the GPS at the group median
    qs_ = np.quantile(t, [1 / 3, 2 / 3])
    grp = np.digitize(t, qs_)
    tb0, tb1 = [], []
    for gi in range(3):
        ing = grp == gi
        tg = np.median(t[ing])
        rg = stats.norm.pdf(tg, X @ fit["g"], fit["s"])
        cuts = np.quantile(rg[ing], [0.2, 0.4, 0.6, 0.8])
        blk = np.digitize(rg, cuts)
        for j in range(Xraw.shape[1]):
            x_ = Xraw[:, j]
            s0 = np.sqrt(x_[ing].var() / ing.sum() + x_[~ing].var() / (~ing).sum())
            tb0.append(abs((x_[ing].mean() - x_[~ing].mean()) / s0) if s0 > 0 else 0)
            num_, var_ = 0.0, 0.0
            for b_ in range(5):
                a1, a0 = ing & (blk == b_), (~ing) & (blk == b_)
                if a1.sum() > 1 and a0.sum() > 1:
                    wb = a1.sum() / ing.sum()
                    num_ += wb * (x_[a1].mean() - x_[a0].mean())
                    var_ += wb ** 2 * (x_[a1].var() / a1.sum() + x_[a0].var() / a0.sum())
            tb1.append(abs(num_ / np.sqrt(var_)) if var_ > 0 else 0)
    ess = float(fit["swt"].sum() ** 2 / (fit["swt"] ** 2).sum())
    pre = [N.vrow(f"Normality of the treatment given X (Jarque-Bera on residuals of {tl})", float(jb[0]), float(jb[1]), "5.991",
                  "not normal" if jb[1] < 0.05 else "normal", f"Skewness {N.num(sk, 2)}, kurtosis {N.num(ku, 2)}: " + ("the normal GPS is an approximation; Stage 6 tries another scale." if jb[1] < 0.05 else "the normal GPS is adequate."), dist="chi2", df=[2]),
           N.vrow("R2 of the treatment model", Rg2, None, None, N.num(Rg2, 3), "The confounders predict the dose: unadjusted comparisons would be biased." if Rg2 > 0.05 else "The confounders predict the dose only weakly."),
           N.vrow("Largest |correlation| of a covariate with the dose: raw", max(corr0), None, "0.1", "imbalanced" if max(corr0) > 0.1 else "balanced", "Doses are not as good as random."),
           N.vrow("Largest |weighted correlation| after stabilised weights", max(corr1), None, "0.1", "balanced" if max(corr1) <= 0.1 else "imbalanced",
                  "Weighting removes the association between covariates and dose (Zhu, Coffman and Ghosh 2015)." if max(corr1) <= 0.1 else "Weighting leaves some imbalance."),
           N.vrow("Blocking balance (Hirano-Imbens): largest |t| before / after conditioning on the GPS", f"{N.num(max(tb0), 2)} / {N.num(max(tb1), 2)}", None, "1.96",
                  "improved" if max(tb1) < max(tb0) else "not improved", f"Covariates × dose terciles: {sum(1 for v in tb1 if v > 1.96)} of {len(tb1)} cells above 1.96 after conditioning, {sum(1 for v in tb0 if v > 1.96)} before."),
           N.vrow("Effective sample size of the stabilised weights (99% capped)", ess, None, None, f"{N.pct(ess / n)} of n", "Large losses mean extreme weights: prefer the GPS regression." if ess / n < 0.5 else "Weights are well behaved.")]
    tabs.append(N.stage(2, N.vtable("Pre-estimation tests", pre)))
    # ---------------------------------------------------------------- stage 3
    tabs.append(N.stage(3, N.tree_table([
        ("Is a normal treatment model adequate?", f"JB {N.pv(float(jb[1]))}", "approximately" if jb[1] < 0.05 else "yes", f"normal GPS on {tl}"),
        ("Do the confounders predict the dose?", f"R2 {N.num(Rg2, 3)}", "yes" if Rg2 > 0.05 else "weakly", "adjust: GPS regression and IPW"),
        ("Does the GPS balance the covariates?", f"largest |t| after {N.num(max(tb1), 2)}", "mostly" if max(tb1) < 3 else "no", "GPS regression is the headline; IPW and subclassification check it" if max(tb1) < 3 else "balance is incomplete: report every estimator and treat their range as the answer"),
        ("Are the weights extreme?", f"ESS {N.pct(ess / n)}", "no" if ess / n >= 0.5 else "yes", "IPW with 99% capped weights" if ess / n >= 0.5 else "lean on the GPS regression")])))
    # ---------------------------------------------------------------- stage 4: bootstrap and subclassification
    bt = {"hi": [], "ipw": [], "ols": []}
    for _ in range(B):
        ix = rng.integers(0, n, n)
        fb = _gps_dr(y[ix], t[ix], X[ix], grid)
        for k in bt:
            bt[k].append(fb[k])
    bt = {k: np.array(v) for k, v in bt.items()}
    # Imai-van Dyk subclassification on the linear predictor
    th = X @ fit["g"]
    sc = np.digitize(th, np.quantile(th, [0.2, 0.4, 0.6, 0.8]))
    sub_b, sub_v = 0.0, 0.0
    for s_ in range(5):
        m_ = sc == s_
        bs_, Vs_, _ = _ols(y[m_], np.column_stack([np.ones(m_.sum()), t[m_]]))
        sub_b += m_.mean() * bs_[1]; sub_v += m_.mean() ** 2 * Vs_[1, 1]
    slope = {k: float(np.polyfit(grid, fit[k], 1)[0]) for k in ("hi", "ipw", "ols")}
    slope_se = {k: float(np.std([np.polyfit(grid, v, 1)[0] for v in bt[k]], ddof=1)) for k in bt}
    i25, i75 = 4, 14
    rows = []
    for k, lab in (("ols", "OLS with covariates, quadratic in dose"), ("hi", "GPS regression (Hirano-Imbens)"), ("ipw", "Stabilised IPW, marginal structural model")):
        dif = fit[k][i75] - fit[k][i25]
        dse = float(np.std(bt[k][:, i75] - bt[k][:, i25], ddof=1))
        rows.append(_row(f"{lab}: 25th to 75th percentile dose", dif, dse))
        rows.append(_row(f"{lab}: average slope per unit of {tl}", slope[k], slope_se[k]))
    rows.append(_row(f"Subclassification on the GPS index (Imai and van Dyk 2004): slope per unit of {tl}", sub_b, np.sqrt(sub_v)))
    tabs.append(N.stage(4, table(f"Effect of the dose of {tn} on {yl}", EST_COLS, rows,
                                 f"Doses at the 25th and 75th percentiles: {N.num(grid[i25], 3)} and {N.num(grid[i75], 3)} on the {tl} scale. Bootstrap s.e. from {B} draws (treatment model refitted).")))
    drows = [[N.num(grid[k], 3), f(fit["hi"][k], 4), f(np.quantile(bt["hi"][:, k], 0.025), 4), f(np.quantile(bt["hi"][:, k], 0.975), 4), f(fit["ipw"][k], 4), f(fit["ols"][k], 4)] for k in range(0, 19, 2)]
    tabs.append(N.stage(4, table("Dose-response function", [f"Dose ({tl})", "GPS regression", "Low 95%", "High 95%", "IPW", "OLS"], drows)))
    # ---------------------------------------------------------------- stage 5
    t_r = fit["a"][3:6]
    _, Va, _ = _ols(y, np.column_stack([np.ones(n), t, t ** 2, fit["r"], fit["r"] ** 2, t * fit["r"]]))
    Wr, pr = _wald(fit["a"], Va, [3, 4, 5])
    fit3 = _gps_dr(y, t, X, grid, deg=3)
    diag = [N.vrow("Do the GPS terms matter in the outcome model? (joint Wald, robust)", Wr, pr, f(stats.chi2.ppf(0.95, 3), 3), "yes" if pr < 0.05 else "no",
                   "Confounding through the GPS is present: unadjusted curves would be biased." if pr < 0.05 else "The GPS adds little: confounding of the outcome is weak given the dose.", dist="chi2", df=[3]),
            N.vrow("Largest difference between the quadratic and cubic GPS curves", float(np.max(np.abs(fit3["hi"] - fit["hi"]))), None, None, "",
                   "The quadratic in dose is enough if this is small relative to the curve's range."),
            N.vrow("Largest stabilised weight before capping", float(fit["sw"].max()), None, None, N.num(float(fit["sw"].max()), 1), "Capped at the 99th percentile in IPW.")]
    del t_r
    tabs.append(N.stage(5, N.vtable("Diagnostics", diag)))
    # ---------------------------------------------------------------- stage 6
    rob = [["Baseline GPS regression", f(fit["hi"][i75] - fit["hi"][i25], 4), f(slope["hi"], 4)],
           ["Cubic in dose", f(fit3["hi"][i75] - fit3["hi"][i25], 4), f(float(np.polyfit(grid, fit3["hi"], 1)[0]), 4)]]
    for cap_q in (0.95,):
        sw2 = np.minimum(fit["sw"], np.quantile(fit["sw"], cap_q))
        Xm = np.column_stack([np.ones(n), t, t ** 2])
        bw = np.linalg.lstsq(Xm * np.sqrt(sw2)[:, None], y * np.sqrt(sw2), rcond=None)[0]
        cur = np.column_stack([np.ones_like(grid), grid, grid ** 2]) @ bw
        rob.append([f"IPW with weights capped at the {N.pct(cap_q, 0)} quantile", f(cur[i75] - cur[i25], 4), f(float(np.polyfit(grid, cur, 1)[0]), 4)])
    q01 = (t > np.quantile(t, 0.01)) & (t < np.quantile(t, 0.99))
    fq = _gps_dr(y[q01], t[q01], X[q01], grid)
    rob.append(["Trim 1% of extreme doses at each end", f(fq["hi"][i75] - fq["hi"][i25], 4), f(float(np.polyfit(grid, fq["hi"], 1)[0]), 4)])
    if tt == "log":
        tr_ = np.exp(t)
        gl = np.quantile(tr_, np.linspace(0.05, 0.95, 19))
        fl = _gps_dr(y, tr_, X, gl)
        rob.append([f"Dose in levels ({tn}), not logs", f(fl["hi"][i75] - fl["hi"][i25], 4), f"per unit of {tn}: {N.num(float(np.polyfit(gl, fl['hi'], 1)[0]), 5)}"])
    if ty == "log":
        d2 = df[list(dict.fromkeys([yn, tn] + xs + cats))].copy()
        for c_ in [yn, tn] + xs:
            d2[c_] = pd.to_numeric(d2[c_], errors="coerce")
        d2 = d2.dropna()
        d2 = d2[d2[tn] > 0] if tt == "log" else d2
        y2 = d2[yn].to_numpy(float)
        t2 = np.log(d2[tn].to_numpy(float)) if tt == "log" else d2[tn].to_numpy(float)
        X2c, _ = _dummies(d2, cats)
        X2 = np.column_stack([np.ones(len(d2))] + ([d2[xs].to_numpy(float)] if xs else []) + ([X2c] if X2c.shape[1] else []))
        f2 = _gps_dr(y2, t2, X2, grid)
        rob.append([f"{yn} in levels, zeros kept ({len(d2)} units)", f(f2["hi"][i75] - f2["hi"][i25], 4), f(float(np.polyfit(grid, f2["hi"], 1)[0]), 4)])
    tabs.append(N.stage(6, table("Robustness", ["Variant", "25th to 75th percentile", "Average slope"], rob)))
    # ---------------------------------------------------------------- stage 7
    charts.append(chart(f"Dose-response of {yl} to {tl}", list(grid), [("GPS regression", list(fit["hi"])), ("stabilised IPW", list(fit["ipw"])), ("OLS", list(fit["ols"]))],
                        tl, yl, band=(list(np.quantile(bt["hi"], 0.025, axis=0)), list(np.quantile(bt["hi"], 0.975, axis=0)))))
    md = np.gradient(fit["hi"], grid)
    charts.append(chart("Marginal effect of the dose (derivative of the GPS curve)", list(grid), [("dE[Y(t)]/dt", list(md))], tl, f"change in {yl} per unit"))
    interp = [["Change from the 25th to the 75th percentile dose", N.num(fit["hi"][i75] - fit["hi"][i25], 4), f"in {yl}" + ("; about " + N.pct(np.exp(fit['hi'][i75] - fit['hi'][i25]) - 1) + " higher" if ty == "log" else "")],
              ["Marginal effect at the median dose", N.num(float(md[9]), 4), f"per unit of {tl}"],
              ["Marginal effect at the 10th / 90th percentile", f"{N.num(float(md[1]), 4)} / {N.num(float(md[17]), 4)}", "a non-constant slope is what a single coefficient hides"]]
    tabs.append(N.stage(7, table("Interpretation", ["Quantity", "Value", "Reading"], interp)))
    # ---------------------------------------------------------------- stage 8
    method = (f"We estimate the dose-response function of {yl} in {tl} under weak unconfoundedness given {', '.join(xs + cats)}. Following Hirano and Imbens (2004) we model the dose given the covariates "
              f"as normal, compute the generalized propensity score and regress the outcome on a quadratic in the dose, the score and their interaction, then average over the sample at each dose. "
              f"We compare with a marginal structural model fitted with stabilised inverse-probability weights (Robins, Hernán and Brumback 2000), subclassification on the propensity index (Imai and van Dyk 2004) "
              f"and OLS. Intervals come from {B} bootstrap draws.")
    results = (f"Moving from the 25th to the 75th percentile dose changes {yl} by {N.num(fit['hi'][i75] - fit['hi'][i25], 3)} (GPS regression) and {N.num(fit['ipw'][i75] - fit['ipw'][i25], 3)} (IPW); "
               f"OLS gives {N.num(fit['ols'][i75] - fit['ols'][i25], 3)}. Conditioning on the GPS lowers the largest blocking-balance t-statistic from {N.num(max(tb0), 1)} to {N.num(max(tb1), 1)}."
               + (" The estimators disagree by more than their bootstrap uncertainty, so the curve depends on how the confounders are modelled; we report the range rather than one number."
                  if abs((fit['hi'][i75] - fit['hi'][i25]) - (fit['ipw'][i75] - fit['ipw'][i25])) > 2 * max(float(np.std(bt['hi'][:, i75] - bt['hi'][:, i25], ddof=1)), 1e-12) else ""))
    limits = ("Weak unconfoundedness is untestable; the normal treatment model is an approximation (Stage 2). The curve is identified only where doses are observed for similar covariates; the grid runs from the "
              "5th to the 95th percentile of the dose.")
    referee = [("Is the treatment model adequate?", "Stage 2 normality and Stage 6 dose in levels."), ("Does the GPS balance the covariates?", "Stage 2 blocking and weighted correlations."),
               ("Do the estimators agree?", "Stage 4 and Stage 7 chart."), ("Are extreme weights driving IPW?", "Stage 2 effective sample size and Stage 6 capping.")]
    exhibits = [("Table 1", "Treatment model and balance", "Stage 2"), ("Table 2", "Effects by estimator", "Stage 4"), ("Table 3", "Dose-response function", "Stage 4"),
                ("Figure 1", "Dose-response with bootstrap band", "Stage 7 chart"), ("Figure 2", "Marginal effect", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("dose_gps", spec, seed)
    summary = [stat("Units", n), stat("Effect 25th to 75th (GPS)", float(fit["hi"][i75] - fit["hi"][i25]), 4), stat("Effect 25th to 75th (IPW)", float(fit["ipw"][i75] - fit["ipw"][i25]), 4),
               stat("Average slope (GPS)", slope["hi"], 4), stat("Balance |t| after", max(tb1), 3)]
    notes = ["Nine stages: design, treatment model and balance, estimator choice, GPS/IPW/subclassification/OLS curves, outcome-model diagnostics, robustness, marginal effects, paper kit, reproducibility.",
             "References: Hirano and Imbens (2004), in Gelman and Meng (eds.), Applied Bayesian Modeling and Causal Inference from Incomplete-Data Perspectives, Wiley, 73-84; Imai and van Dyk (2004), Journal of "
             "the American Statistical Association 99, 854-866; Robins, Hernán and Brumback (2000), Epidemiology 11, 550-560; Zhu, Coffman and Ghosh (2015), Journal of Causal Inference 3, 25-40."]
    return result("dose_gps", f"Dose-response (GPS): {tn} on {yn}", n, summary, tabs, charts, notes)


# ==================================================================================================== 35 structural gravity by PPML
def _demean(M, fes, w, tol=1e-9, maxit=5000, start=None):
    """Weighted alternating projections: remove every set of fixed effects from the columns of M.
    start: an earlier demeaned version (the fixed-effect part of M is then taken from it as a warm start)."""
    M = np.array(M, float, copy=True)
    one = M.ndim == 1
    if one:
        M = M[:, None]
    if start is not None:
        M = M - start[0].reshape(M.shape) + start[1].reshape(M.shape)
    wsum = [np.bincount(g, w) for g in fes]
    scale = 1 + np.max(np.abs(M))

    def sweep(A):
        A = A.copy()
        for g, ws in zip(fes, wsum):
            for j in range(A.shape[1]):
                A[:, j] -= (np.bincount(g, w * A[:, j], minlength=len(ws)) / np.clip(ws, 1e-300, None))[g]
        return A
    for _ in range(maxit):
        T1 = sweep(M)
        d1 = T1 - M
        if np.max(np.abs(d1)) < tol * scale:
            M = T1
            break
        T2 = sweep(T1)
        d2 = T2 - T1
        if np.max(np.abs(d2)) < tol * scale:
            M = T2
            break
        # Irons-Tuck acceleration, column by column
        dd = d2 - d1
        num = np.sum(d2 * dd, axis=0)
        den = np.sum(dd * dd, axis=0)
        a = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
        M = T2 - a * d2
    return M[:, 0] if one else M


def _drop_separated(y, fes):
    keep = np.ones(len(y), bool)
    while True:
        ch = False
        for g in fes:
            s_ = np.bincount(g[keep], y[keep], minlength=g.max() + 1)
            bad = keep & (s_[g] <= 0)
            if bad.any():
                keep &= ~bad; ch = True
        if not ch:
            return keep


def _codes(*arrs):
    k = pd.Series(list(zip(*arrs))) if len(arrs) > 1 else pd.Series(arrs[0])
    return pd.factorize(k)[0]


def _ppml(y, X, fes, cluster, tol=1e-9, maxit=200):
    """PPML with high-dimensional fixed effects by IRLS with alternating projections (as in ppmlhdfe). Returns b, V (cluster-robust), mu, eta."""
    keep = _drop_separated(y, fes)
    y, X, cluster = y[keep], X[keep], cluster[keep]
    fes = [pd.factorize(g[keep])[0] for g in fes]
    mu = (y + y.mean()) / 2
    eta = np.log(mu)
    dev0 = np.inf
    b = np.zeros(X.shape[1])
    wz = wx = None
    for it in range(maxit):
        z = eta + (y - mu) / mu
        zt = _demean(z, fes, mu, start=wz)
        Xt = _demean(X, fes, mu, start=wx)
        wz, wx = (z, zt), (X, Xt)
        H = (Xt * mu[:, None]).T @ Xt
        b = np.linalg.solve(H, (Xt * mu[:, None]).T @ zt)
        e = zt - Xt @ b
        eta = z - e
        mu = np.exp(np.clip(eta, -700, 700))
        dev = 2 * np.sum(np.where(y > 0, y * np.log(np.clip(y, 1e-300, None) / mu), 0) - (y - mu))
        if abs(dev - dev0) / (abs(dev) + 0.1) < tol:
            break
        dev0 = dev
    Xt = _demean(X, fes, mu, start=wx)
    H = (Xt * mu[:, None]).T @ Xt
    sc = Xt * (y - mu)[:, None]
    cl = pd.factorize(cluster)[0]
    S = np.zeros((X.shape[1], X.shape[1]))
    G = cl.max() + 1
    agg = np.zeros((G, X.shape[1]))
    np.add.at(agg, cl, sc)
    S = agg.T @ agg * G / (G - 1)
    Hi = np.linalg.inv(H)
    return b, Hi @ S @ Hi, mu, eta, keep, y, (sc, Hi)


def _ols_fe(y, X, fes, cluster):
    w = np.ones(len(y))
    yt, Xt = _demean(y, fes, w), _demean(X, fes, w)
    b = np.linalg.lstsq(Xt, yt, rcond=None)[0]
    e = yt - Xt @ b
    cl = pd.factorize(cluster)[0]
    G = cl.max() + 1
    agg = np.zeros((G, X.shape[1]))
    np.add.at(agg, cl, Xt * e[:, None])
    Hi = np.linalg.inv(Xt.T @ Xt)
    return b, Hi @ (agg.T @ agg) @ Hi * G / (G - 1), y - e - (yt - e - Xt @ b) * 0


def gravity(df, spec):
    en = need(spec, "exporter", "exporter")
    im = need(spec, "importer", "importer")
    tn = need(spec, "time", "year")
    yn = need(spec, "trade", "trade flow")
    dn = need(spec, "distance", "distance")
    gv = as_list(spec.get("gravity"))
    pn = need(spec, "policy", "policy dummy")
    leads = as_list(spec.get("leads"))
    lags = as_list(spec.get("lags"))
    distinct([en, im, tn, yn, dn, pn], gv + leads + lags)
    d = df[list(dict.fromkeys([en, im, tn, yn, dn, pn] + gv + leads + lags))].copy()
    for c_ in [tn, yn, dn, pn] + gv + leads + lags:
        d[c_] = pd.to_numeric(d[c_], errors="coerce")
    d = d.dropna().reset_index(drop=True)
    seed = N.seed_of(spec, 2016)
    intra = (d[en].astype(str) == d[im].astype(str)).to_numpy()
    has_intra = bool(intra.any())
    y = d[yn].to_numpy(float)
    ld = np.log(d[dn].to_numpy(float))
    yrs = np.sort(d[tn].unique())
    ext = _codes(d[en].astype(str), d[tn]); imt = _codes(d[im].astype(str), d[tn])
    pair = _codes(d[en].astype(str), d[im].astype(str))
    border = (~intra).astype(float)
    tabs, charts = [], []
    n = len(d)
    intl = ~intra
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"How much does {pn} raise trade, and how strongly does distance deter it, once multilateral resistance and the endogeneity of the policy are handled?",
        [("Design", f"{n} exporter-importer-year flows; {d[en].nunique()} exporters, {d[im].nunique()} importers, years {', '.join(str(int(v)) for v in yrs)}", "Structural gravity: trade depends on bilateral costs relative to each country's multilateral resistance (Anderson and van Wincoop 2003)."),
         ("Intra-national flows", f"{int(intra.sum())} rows" if has_intra else "none", "Including domestic sales identifies the effect of non-discriminatory policies and the border (Yotov 2012)."),
         ("Gravity variables", ", ".join([f"log {dn}"] + gv), "Time-invariant bilateral costs; absorbed by pair fixed effects in the panel specifications."),
         ("Policy", ", ".join(leads + [pn] + lags), "Leads test strict exogeneity; lags capture phasing-in (Yotov, Piermartini, Monteiro and Larch 2016).")])))
    # ---------------------------------------------------------------- stage 2
    pos = intl & (y > 0)
    zero_sh = float(np.mean(y[intl] == 0))
    Xg = np.column_stack([ld] + [d[c_].to_numpy(float) for c_ in gv] + [d[pn].to_numpy(float)])
    gnames = [f"log {dn}"] + gv + [pn]
    bO, VO, _ = _ols_fe(np.log(y[pos]), Xg[pos], [ext[pos], imt[pos]], pair[pos])
    # Park-type test (Santos Silva and Tenreyro 2006): ln(u^2) on ln(yhat), slope 2 under the log-linear model
    w1 = np.ones(pos.sum())
    lfit = np.log(y[pos]) - (_demean(np.log(y[pos]), [ext[pos], imt[pos]], w1) - _demean(Xg[pos], [ext[pos], imt[pos]], w1) @ bO)
    yhat = np.exp(lfit)
    u2 = (y[pos] - yhat) ** 2
    okp = u2 > 0
    bP, VP, _ = _ols(np.log(u2[okp]), np.column_stack([np.ones(okp.sum()), np.log(yhat[okp])]))
    tP = float((bP[1] - 2) / np.sqrt(VP[1, 1]))
    bpp, Vpp, mu2, eta2, kp2, y2, _ = _ppml(y[intl], Xg[intl], [ext[intl], imt[intl]], pair[intl])
    # RESET: add squared linear index
    Xr = np.column_stack([Xg[intl][kp2], eta2 ** 2 / np.std(eta2) ** 2])
    br, Vr, *_ = _ppml(y2, Xr, [ext[intl][kp2], imt[intl][kp2]], pair[intl][kp2])
    tR = float(br[-1] / np.sqrt(Vr[-1, -1]))
    pre = [N.vrow("Share of zero international flows", zero_sh, None, None, N.pct(zero_sh), "Zeros are dropped by OLS on logs; PPML keeps them (Santos Silva and Tenreyro 2006)."),
           N.vrow("Park-type test: slope of ln(u^2) on ln(fitted) = 2 (log-linear OLS valid)", tP, float(2 * stats.norm.sf(abs(tP))), "1.96",
                  "rejected" if abs(tP) > 1.96 else "not rejected", f"Slope {N.num(bP[1], 3)}: " + ("heteroskedasticity makes OLS on logs inconsistent; use PPML." if abs(tP) > 1.96 else "OLS on logs is not rejected, but PPML remains consistent."), dist="z"),
           N.vrow("RESET test of the PPML specification (squared index)", tR, float(2 * stats.norm.sf(abs(tR))), "1.96", "misspecified" if abs(tR) > 1.96 else "adequate",
                  "The exponential mean is adequate." if abs(tR) <= 1.96 else "Consider more fixed effects or nonlinear distance.", dist="z")]
    tabs.append(N.stage(2, N.vtable("Pre-estimation tests", pre)))
    # ---------------------------------------------------------------- stage 3
    tabs.append(N.stage(3, N.tree_table([
        ("Zeros or heteroskedasticity?", f"{N.pct(zero_sh)} zeros; Park slope {N.num(bP[1], 2)}", "yes" if zero_sh > 0 or abs(tP) > 1.96 else "no", "PPML rather than OLS on logs"),
        ("Multilateral resistance?", "panel of countries", "yes", "exporter-year and importer-year fixed effects"),
        ("Is the policy endogenous to unobserved pair costs?", "countries sign agreements with natural partners", "likely", "pair fixed effects (Baier and Bergstrand 2007)"),
        ("Intra-national flows available?", f"{int(intra.sum())} rows", "yes" if has_intra else "no", "estimate with domestic flows and an international-border dummy" if has_intra else "international flows only"),
        ("Anticipation or phasing-in?", ", ".join(leads + lags) or "not given", "test", "add the leads and lags; the lead tests strict exogeneity")])))
    # ---------------------------------------------------------------- stage 4
    specs = []
    specs.append(("(1) OLS, international, positive", bO, VO, gnames, int(pos.sum())))
    specs.append(("(2) PPML, international", bpp, Vpp, gnames, int(kp2.sum())))
    if has_intra:
        X3 = np.column_stack([Xg, border])
        b3, V3, _, _, k3, *_ = _ppml(y, X3, [ext, imt], pair)
        specs.append(("(3) PPML with domestic flows", b3, V3, gnames + ["international border"], int(k3.sum())))
    X4 = d[[pn]].to_numpy(float)
    samp = np.ones(n, bool) if has_intra else intl
    b4, V4, _, _, k4, _, xs4 = _ppml(y[samp], X4[samp], [ext[samp], imt[samp], pair[samp]], pair[samp])
    specs.append(("(4) PPML, pair fixed effects", b4, V4, [pn], int(k4.sum())))
    pol = leads + [pn] + lags
    X5 = d[pol].to_numpy(float)
    b5, V5, _, _, k5, *_ = _ppml(y[samp], X5[samp], [ext[samp], imt[samp], pair[samp]], pair[samp])
    specs.append(("(5) + leads and lags", b5, V5, pol, int(k5.sum())))
    if has_intra:
        yd = [(border * (d[tn].to_numpy() == yv)).astype(float) for yv in yrs[:-1]]
        X6 = np.column_stack([X5] + yd)
        b6, V6, _, _, k6, *_ = _ppml(y, X6, [ext, imt, pair], pair)
        specs.append(("(6) + international border x year", b6, V6, pol + [f"border x {int(v)}" for v in yrs[:-1]], int(k6.sum())))
    allv = list(dict.fromkeys(gnames + ["international border"] + pol))
    rows = []
    for v in allv:
        r = [v]
        for lab, b_, V_, nm, nn in specs:
            if v in nm:
                k = nm.index(v)
                r.append(f"{N.num(b_[k], 3)} ({N.num(np.sqrt(V_[k, k]), 3)})")
            else:
                r.append("")
        rows.append(r)
    rows.append(["Observations"] + [str(nn) for *_, nn in specs])
    rows.append(["Fixed effects"] + ["exp-yr, imp-yr" if i < 3 else "exp-yr, imp-yr, pair" for i in range(len(specs))])
    tabs.append(N.stage(4, table("Gravity estimates (standard errors clustered by pair)", ["Variable"] + [s_[0] for s_ in specs], rows,
                                 "PPML by IRLS with alternating projections; observations in fixed-effect groups with only zero flows are dropped (they carry no information).")))
    # ---------------------------------------------------------------- stage 5
    ip = pol.index(pn)
    lag_ix = [pol.index(l_) for l_ in lags]
    tot_ix = [ip] + lag_ix
    gsum = np.zeros(len(pol)); gsum[tot_ix] = 1
    tot = float(gsum @ b5); tse = float(np.sqrt(gsum @ V5 @ gsum))
    diag = []
    for l_ in leads:
        k = pol.index(l_)
        tl_ = float(b5[k] / np.sqrt(V5[k, k]))
        diag.append(N.vrow(f"Strict exogeneity: lead {l_} = 0", tl_, float(2 * stats.norm.sf(abs(tl_))), "1.96", "violated" if abs(tl_) > 1.96 else "holds",
                           "Trade responds before the policy: reverse causality or anticipation." if abs(tl_) > 1.96 else "No anticipation effect (Wooldridge 2010, section 10.7).", dist="z"))
    if lags:
        Wl, pl = _wald(b5, V5, lag_ix)
        diag.append(N.vrow(f"Phasing-in: lags {', '.join(lags)} jointly zero", Wl, pl, f(stats.chi2.ppf(0.95, len(lags)), 3), "phasing-in" if pl < 0.05 else "no phasing-in",
                           "The effect builds over time; report the total." if pl < 0.05 else "The effect is immediate.", dist="chi2", df=[len(lags)]))
    diag.append(N.vrow(f"Total effect of {pn} (current plus lags)", tot, float(2 * stats.norm.sf(abs(tot / tse))), None, f"s.e. {N.num(tse, 3)}", f"Trade between members rises by {N.pct(np.exp(tot) - 1)}."))
    # adding-up property check on spec 2
    fes2 = [ext[intl][kp2], imt[intl][kp2]]
    ex_sum = np.bincount(pd.factorize(fes2[0])[0], y2); fit_sum = np.bincount(pd.factorize(fes2[0])[0], mu2)
    dev_ = float(np.max(np.abs(fit_sum - ex_sum) / np.clip(ex_sum, 1e-12, None)))
    diag.append(N.vrow("PPML adding-up: largest relative gap between fitted and actual exports by exporter-year", dev_, None, None, "satisfied" if dev_ < 1e-4 else "check convergence",
                       "With exporter-year effects PPML reproduces each exporter's total exports exactly (Fally 2015)."))
    tabs.append(N.stage(5, N.vtable("Diagnostics", diag)))
    # ---------------------------------------------------------------- stage 6
    rob = []
    bo4, Vo4, _ = _ols_fe(np.log(y[samp & (y > 0)]), X4[samp & (y > 0)], [ext[samp & (y > 0)], imt[samp & (y > 0)], pair[samp & (y > 0)]], pair[samp & (y > 0)])
    rob.append(["OLS on logs with pair fixed effects (positive flows)", f"{N.num(bo4[0], 3)} ({N.num(np.sqrt(Vo4[0, 0]), 3)})"])
    if has_intra:
        bi4, Vi4, *_ = _ppml(y[intl], X4[intl], [ext[intl], imt[intl], pair[intl]], pair[intl])
        rob.append(["PPML with pair fixed effects, international flows only", f"{N.num(bi4[0], 3)} ({N.num(np.sqrt(Vi4[0, 0]), 3)})"])
    ecl = d[en].astype(str).to_numpy()
    sc4, Hi4 = xs4
    cle = pd.factorize(ecl[samp][k4])[0]
    Ge = cle.max() + 1
    agg = np.zeros((Ge, sc4.shape[1])); np.add.at(agg, cle, sc4)
    b4e, V4e = b4, Hi4 @ (agg.T @ agg) @ Hi4 * Ge / (Ge - 1)
    rob.append(["PPML with pair fixed effects, s.e. clustered by exporter", f"{N.num(b4e[0], 3)} ({N.num(np.sqrt(V4e[0, 0]), 3)})"])
    late = d[tn].to_numpy() >= yrs[1]
    b4l, V4l, *_ = _ppml(y[samp & late], X4[samp & late], [ext[samp & late], imt[samp & late], pair[samp & late]], pair[samp & late])
    rob.append([f"PPML with pair fixed effects, from {int(yrs[1])}", f"{N.num(b4l[0], 3)} ({N.num(np.sqrt(V4l[0, 0]), 3)})"])
    tabs.append(N.stage(6, table(f"Robustness of the {pn} effect", ["Variant", "Estimate (s.e.)"], rob)))
    # ---------------------------------------------------------------- stage 7: distance puzzle
    dy = [(ld * (d[tn].to_numpy() == yv)).astype(float) for yv in yrs]
    Xd = np.column_stack(dy + [d[c_].to_numpy(float) for c_ in gv])
    bdi, Vdi, *_ = _ppml(y[intl], Xd[intl], [ext[intl], imt[intl]], pair[intl])
    series = [("international flows only", list(bdi[:len(yrs)]))]
    prow = []
    if has_intra:
        Xdd = np.column_stack(dy + [d[c_].to_numpy(float) for c_ in gv] + [border])
        bdd, Vdd, *_ = _ppml(y, Xdd, [ext, imt], pair)
        series.append(("with domestic flows and border", list(bdd[:len(yrs)])))
    for k, yv in enumerate(yrs):
        prow.append([str(int(yv)), f"{N.num(bdi[k], 3)} ({N.num(np.sqrt(Vdi[k, k]), 3)})"] + ([f"{N.num(bdd[k], 3)} ({N.num(np.sqrt(Vdd[k, k]), 3)})"] if has_intra else []))
    chg = float(bdi[len(yrs) - 1] - bdi[0])
    tabs.append(N.stage(7, table("Distance elasticity by year (the distance puzzle)", ["Year", "International only"] + (["With domestic flows"] if has_intra else []), prow,
                                 f"Change in the international-only elasticity, first to last year: {N.num(chg, 3)}. Yotov (2012) shows that adding domestic flows removes the puzzle of a non-falling distance effect.")))
    charts.append(chart("Distance elasticity by year", [str(int(v)) for v in yrs], series, "year", "elasticity of trade to distance"))
    charts.append(chart(f"Effect of {pn} by timing (PPML, pair fixed effects)", pol, [("coefficient", list(b5))], "", "log points", kind="bar"))
    # ---------------------------------------------------------------- stage 8
    b4v = float(b4[0])
    method = (f"We estimate structural gravity by Poisson pseudo-maximum likelihood (Santos Silva and Tenreyro 2006), keeping zero flows, with exporter-year and importer-year fixed effects for multilateral "
              f"resistance and pair fixed effects for the endogeneity of {pn} (Baier and Bergstrand 2007). Following Yotov, Piermartini, Monteiro and Larch (2016) we include intra-national flows, test strict "
              f"exogeneity with a lead and allow phasing-in with lags. Standard errors are clustered by country pair.")
    results = (f"With pair fixed effects the {pn} coefficient is {N.num(b4v, 3)} (s.e. {N.num(np.sqrt(V4[0, 0]), 3)}), a {N.pct(np.exp(b4v) - 1)} increase in trade between members; the total effect including lags is "
               f"{N.num(tot, 3)}. Without pair fixed effects the PPML distance elasticity is {N.num(bpp[0], 3)} against {N.num(bO[0], 3)} by OLS on logs.")
    limits = ("The estimates are partial effects: the general-equilibrium effect on members' and non-members' trade requires re-solving multilateral resistance. Four-year intervals are used to let trade adjust; "
              "the policy dummy treats all agreements alike.")
    referee = [("Why PPML and not OLS on logs?", "Stage 2 zeros and the Park-type test."), ("Is the policy endogenous?", "Stage 4 column 4 and Stage 5 lead test."),
               ("How large is the total effect?", "Stage 5 total effect."), ("Is there a distance puzzle?", "Stage 7.")]
    exhibits = [("Table 1", "Zeros, Park test and RESET", "Stage 2"), ("Table 2", "Gravity estimates (columns 1 to 6)", "Stage 4"), ("Table 3", "Lead, phasing-in and total effect", "Stage 5"),
                ("Figure 1", "Distance elasticity by year", "Stage 7 chart"), ("Figure 2", "Policy effect by timing", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("gravity", spec, seed)
    summary = [stat("Flows", n), stat(f"{pn} (pair FE)", b4v, 4), stat("Total with lags", tot, 4), stat("Distance (PPML)", float(bpp[0]), 4), stat("Distance (OLS)", float(bO[0]), 4), stat("Zero share", zero_sh, 3)]
    notes = ["Nine stages: design, zeros and specification tests, gravity specification tree, six-column gravity table, exogeneity and phasing-in, robustness, the distance puzzle, paper kit, reproducibility.",
             "References: Anderson and van Wincoop (2003), American Economic Review 93, 170-192; Santos Silva and Tenreyro (2006), Review of Economics and Statistics 88, 641-658; Baier and Bergstrand (2007), "
             "Journal of International Economics 71, 72-95; Yotov (2012), Economics Letters 117, 794-798; Yotov, Piermartini, Monteiro and Larch (2016), An Advanced Guide to Trade Policy Analysis, WTO and UNCTAD; "
             "Fally (2015), Journal of International Economics 97, 76-85; Correia, Guimarães and Zylkin (2020), Stata Journal 20, 95-115."]
    return result("gravity", f"Structural gravity (PPML): {pn} and trade", n, summary, tabs, charts, notes)


# ==================================================================================================== 36 gap decompositions
def _yun_design(d, xs, cats):
    """Regressors with every level of each categorical variable (for Yun's normalisation). Returns X (no constant), names, blocks."""
    cols, names, blocks = [], [], {}
    for x_ in xs:
        cols.append(d[x_].to_numpy(float)); names.append(x_); blocks[x_] = [len(names) - 1]
    for c_ in cats:
        v = d[c_].astype(str)
        lv = sorted(v.unique())
        ix = []
        for l_ in lv:
            cols.append((v == l_).to_numpy(float)); names.append(f"{c_}={l_}"); ix.append(len(names) - 1)
        blocks[c_] = ix
    return np.column_stack(cols), names, blocks


def _ob_fit(y, X, blocks, cats):
    """OLS with the first level of each categorical dropped, then Yun-normalised coefficients for all levels. Returns (const, beta over all columns)."""
    drop = [blocks[c_][0] for c_ in cats]
    keep = [j for j in range(X.shape[1]) if j not in drop]
    b, _, _ = _ols(y, np.column_stack([np.ones(len(y)), X[:, keep]]), hc=False)
    beta = np.zeros(X.shape[1]); beta[keep] = b[1:]
    c0 = b[0]
    for c_ in cats:
        ix = blocks[c_]
        m = beta[ix].mean()
        beta[ix] -= m; c0 += m
    return c0, beta


def _ob(yA, XA, yB, XB, blocks, cats, ref="A", pooled=None):
    cA, bA = _ob_fit(yA, XA, blocks, cats)
    cB, bB = _ob_fit(yB, XB, blocks, cats)
    mA, mB = XA.mean(0), XB.mean(0)
    if ref == "A":
        cR, bR = cA, bA
    elif ref == "B":
        cR, bR = cB, bB
    else:
        cR, bR = pooled
    expl = (mA - mB) * bR
    unex = mA * (bA - bR) + mB * (bR - bB)
    return dict(gap=yA.mean() - yB.mean(), expl=expl, unex_x=unex, unex_c=(cA - cR) + (cR - cB), bA=bA, bB=bB, mA=mA, mB=mB, cA=cA, cB=cB)


def _rif_q(y, tau, w=None):
    w = np.ones(len(y)) if w is None else w
    o = np.argsort(y); cw = np.cumsum(w[o]) / w.sum()
    q = y[o][np.searchsorted(cw, tau)]
    sd = np.sqrt(np.cov(y, aweights=w))
    h = 1.06 * min(sd, (np.quantile(y, 0.75) - np.quantile(y, 0.25)) / 1.349) * len(y) ** -0.2
    fq = np.sum(w * stats.norm.pdf((y - q) / h)) / (w.sum() * h)
    return q + (tau - (y <= q)) / fq, q


def decomp(df, spec):
    yn = need(spec, "y", "outcome")
    gn = need(spec, "group", "group indicator (0/1)")
    xs = as_list(spec.get("x"))
    cats = as_list(spec.get("categorical"))
    distinct([yn, gn], xs + cats)
    taus = [float(v) for v in str(spec.get("taus", "0.1,0.25,0.5,0.75,0.9")).split(",") if v.strip()]
    B = int(spec.get("boot", 100) or 100)
    seed = N.seed_of(spec, 1973)
    rng = np.random.default_rng(seed)
    d = df[list(dict.fromkeys([yn, gn] + xs + cats))].copy()
    for c_ in [yn, gn] + xs:
        d[c_] = pd.to_numeric(d[c_], errors="coerce")
    d = d.dropna().reset_index(drop=True)
    g = d[gn].to_numpy(float)
    if not set(np.unique(g)) <= {0.0, 1.0}:
        raise OESError("The group indicator must be 0/1.")
    X, names, blocks = _yun_design(d, xs, cats)
    y = d[yn].to_numpy(float)
    A, Bm = g == 0, g == 1
    yA, yB, XA, XB = y[A], y[Bm], X[A], X[Bm]
    nA, nB = int(A.sum()), int(Bm.sum())
    tabs, charts = [], []
    # pooled coefficients with a group dummy (Fortin 2008; Jann 2008)
    drop = [blocks[c_][0] for c_ in cats]
    keep = [j for j in range(X.shape[1]) if j not in drop]
    bP, _, _ = _ols(y, np.column_stack([np.ones(len(y)), X[:, keep], g]), hc=False)
    betaP = np.zeros(X.shape[1]); betaP[keep] = bP[1:-1]; cP = bP[0]
    for c_ in cats:
        ix = blocks[c_]; m = betaP[ix].mean(); betaP[ix] -= m; cP += m
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"How much of the gap in {yn} between {gn} = 0 and {gn} = 1 reflects differences in characteristics, and how much differences in returns?",
        [("Design", f"{nA} units with {gn} = 0 (group A), {nB} with {gn} = 1 (group B)", "The gap is split into an explained part (characteristics) and an unexplained part (coefficients), at the mean and along the distribution."),
         ("Characteristics", ", ".join(xs + cats), "Categorical variables use Yun's (2005) normalisation, so the detailed unexplained part does not depend on the omitted category."),
         ("Reference coefficients", "group A, group B and pooled with a group dummy", "The split depends on the non-discriminatory structure assumed; we report all three."),
         ("Distribution", "quantiles " + ", ".join(N.num(t_, 2) for t_ in taus), "Reweighting (DiNardo, Fortin and Lemieux 1996) and RIF regressions (Firpo, Fortin and Lemieux 2009, 2018).")])))
    # ---------------------------------------------------------------- stage 2
    tg = (yA.mean() - yB.mean()) / np.sqrt(yA.var(ddof=1) / nA + yB.var(ddof=1) / nB)
    Xi = np.column_stack([np.ones(len(y)), X[:, keep], g[:, None] * np.column_stack([np.ones(len(y)), X[:, keep]])])
    bc, Vc, _ = _ols(y, Xi)
    k_ = len(keep) + 1
    Wc, pc = _wald(bc, Vc, list(range(k_, 2 * k_)))
    Wsl, psl = _wald(bc, Vc, list(range(k_ + 1, 2 * k_)))
    gl, _ = _logit_p(g, np.column_stack([np.ones(len(y)), X[:, keep]]))
    lo_, hi_ = gl[A].min(), gl[A].max()
    cover = float(np.mean((gl[Bm] >= lo_) & (gl[Bm] <= hi_)))
    pre = [N.vrow(f"Raw gap in {yn} (A minus B, Welch t)", float(tg), float(2 * stats.norm.sf(abs(tg))), "1.96", N.num(yA.mean() - yB.mean(), 4),
                  "There is a gap to explain." if abs(tg) > 1.96 else "The groups do not differ on average; the decomposition is of little interest at the mean.", dist="z"),
           N.vrow("Equal coefficients in both groups (Chow-type Wald, robust)", Wc, pc, f(stats.chi2.ppf(0.95, k_), 3), "differ" if pc < 0.05 else "equal",
                  "Returns differ: the unexplained part is not zero by construction." if pc < 0.05 else "No evidence that returns differ.", dist="chi2", df=[k_]),
           N.vrow("Equal slopes (intercept free)", Wsl, psl, f(stats.chi2.ppf(0.95, k_ - 1), 3), "differ" if psl < 0.05 else "equal",
                  "The choice of reference coefficients matters." if psl < 0.05 else "Slopes are similar: the reference matters little.", dist="chi2", df=[k_ - 1]),
           N.vrow("Common support: share of group B inside group A's range of P(B | X)", cover, None, "0.95", "good" if cover >= 0.95 else "limited",
                  "The counterfactual for group B is supported by group A." if cover >= 0.95 else "Part of group B has no comparable group A members: the explained part extrapolates (Ñopo 2008).")]
    for j, nm in enumerate(names):
        if nm in xs:
            sdp = np.sqrt(XA[:, j].var(ddof=1) / nA + XB[:, j].var(ddof=1) / nB)
            tj = (XA[:, j].mean() - XB[:, j].mean()) / sdp if sdp > 0 else 0
            pre.append(N.vrow(f"Mean difference in {nm}", float(tj), float(2 * stats.norm.sf(abs(tj))), "1.96", f"{N.num(XA[:, j].mean(), 3)} vs {N.num(XB[:, j].mean(), 3)}", "", dist="z"))
    tabs.append(N.stage(2, N.vtable("Pre-estimation tests", pre)))
    # ---------------------------------------------------------------- stage 3
    tabs.append(N.stage(3, N.tree_table([
        ("Is there a gap?", f"t = {N.num(tg, 1)}", "yes" if abs(tg) > 1.96 else "no", "decompose it"),
        ("Do returns differ?", f"Chow {N.pv(pc)}", "yes" if pc < 0.05 else "no", "twofold decomposition with an unexplained part"),
        ("Which reference?", f"slopes {N.pv(psl)}", "report three", "pooled with a group dummy as the headline (Fortin 2008); A and B as bounds"),
        ("Categorical regressors?", ", ".join(cats) or "none", "Yun normalisation" if cats else "not needed", "detailed unexplained parts invariant to the omitted category"),
        ("Only the mean?", "the gap may differ along the distribution", "no", "reweighting and RIF quantile decompositions in Stage 7")])))
    # ---------------------------------------------------------------- stage 4
    res = {r: _ob(yA, XA, yB, XB, blocks, cats, ref=r, pooled=(cP, betaP)) for r in ("P", "A", "B")}
    boot = {r: [] for r in res}
    detB = []
    for _ in range(B):
        ia = rng.choice(np.where(A)[0], nA); ib = rng.choice(np.where(Bm)[0], nB)
        ii = np.r_[ia, ib]
        bPb, _, _ = _ols(y[ii], np.column_stack([np.ones(len(ii)), X[ii][:, keep], g[ii]]), hc=False)
        bpb = np.zeros(X.shape[1]); bpb[keep] = bPb[1:-1]; cpb = bPb[0]
        for c_ in cats:
            ix = blocks[c_]; m = bpb[ix].mean(); bpb[ix] -= m; cpb += m
        for r in res:
            o = _ob(y[ia], X[ia], y[ib], X[ib], blocks, cats, ref=r, pooled=(cpb, bpb))
            boot[r].append((o["expl"].sum(), o["unex_x"].sum() + o["unex_c"]))
            if r == "P":
                detB.append(np.r_[[o["expl"][blocks[k]].sum() for k in xs + cats], [o["unex_x"][blocks[k]].sum() for k in xs + cats], o["unex_c"]])
    rows = []
    for r, lab in (("P", "Pooled with group dummy"), ("A", f"Group A ({gn} = 0) coefficients"), ("B", f"Group B ({gn} = 1) coefficients")):
        o = res[r]; bb = np.array(boot[r])
        ex, un = o["expl"].sum(), o["unex_x"].sum() + o["unex_c"]
        rows.append([lab, f(o["gap"], 4), f(ex, 4), f(bb[:, 0].std(ddof=1), 4), N.pct(ex / o["gap"]), f(un, 4), f(bb[:, 1].std(ddof=1), 4), N.pct(un / o["gap"])])
    tabs.append(N.stage(4, table(f"Twofold Oaxaca-Blinder decomposition of the gap in {yn}", ["Reference", "Gap", "Explained", "s.e.", "Share", "Unexplained", "s.e.", "Share"], rows,
                                 f"Bootstrap s.e. ({B} draws, resampling within groups).")))
    oB = res["B"]
    endow = float(((oB["mA"] - oB["mB"]) * oB["bB"]).sum()); coef = float((oB["mB"] * (oB["bA"] - oB["bB"])).sum() + oB["cA"] - oB["cB"]); inter = float(((oB["mA"] - oB["mB"]) * (oB["bA"] - oB["bB"])).sum())
    tabs.append(N.stage(4, table("Threefold decomposition (group B coefficients as reference)", ["Component", "Value", "Share of gap"],
                                 [["Endowments", f(endow, 4), N.pct(endow / oB["gap"])], ["Coefficients", f(coef, 4), N.pct(coef / oB["gap"])], ["Interaction", f(inter, 4), N.pct(inter / oB["gap"])]])))
    detB = np.array(detB); oP = res["P"]
    drows = []
    for i_, k in enumerate(xs + cats):
        e_, u_ = oP["expl"][blocks[k]].sum(), oP["unex_x"][blocks[k]].sum()
        drows.append([k, f(e_, 4), f(detB[:, i_].std(ddof=1), 4), f(u_, 4), f(detB[:, len(xs + cats) + i_].std(ddof=1), 4)])
    drows.append(["Constant", "", None, f(oP["unex_c"], 4), f(detB[:, -1].std(ddof=1), 4)])
    tabs.append(N.stage(4, table("Detailed decomposition (pooled reference)", ["Variable", "Explained", "s.e.", "Unexplained", "s.e."], drows,
                                 "Categorical variables are summed over their levels after Yun's normalisation.")))
    # ---------------------------------------------------------------- reweighting
    p = np.clip(gl, 1e-4, 1 - 1e-4)
    om = p / (1 - p) * (nA / nB)
    wA = om[A]
    XC = (XA * wA[:, None]).sum(0) / wA.sum()
    sdB = XB.std(0); rw_err = float(np.max(np.abs(XC - XB.mean(0))[sdB > 0] / sdB[sdB > 0]))
    # ---------------------------------------------------------------- stage 5
    diag = [N.vrow("Reweighting check: largest standardised gap between reweighted group A and group B means", rw_err, None, "0.1", "small" if rw_err < 0.1 else "large",
                   "The logit reweighting reproduces group B's characteristics; the reweighting error in Stage 7 should be small."),
            N.vrow("Range of explained shares across references", f"{N.pct(min(res[r]['expl'].sum() / res[r]['gap'] for r in res))} to {N.pct(max(res[r]['expl'].sum() / res[r]['gap'] for r in res))}",
                   None, None, "", "This is the index-number problem: the explained share depends on the reference coefficients."),
            N.vrow("Largest weight in the reweighting", float(wA.max()), None, None, N.num(float(wA.max()), 2), "Extreme weights signal thin support.")]
    tabs.append(N.stage(5, N.vtable("Diagnostics", diag)))
    # ---------------------------------------------------------------- stage 6
    rob = []
    for r, lab in (("P", "Pooled reference"), ("A", "Group A reference"), ("B", "Group B reference")):
        rob.append([lab, f(res[r]["expl"].sum(), 4), f(res[r]["unex_x"].sum() + res[r]["unex_c"], 4)])
    q1, q99 = np.quantile(y, [0.01, 0.99])
    tm = (y > q1) & (y < q99)
    oT = _ob(y[tm & A], X[tm & A], y[tm & Bm], X[tm & Bm], blocks, cats, ref="A")
    rob.append(["Trim 1% at each end of the outcome (group A reference)", f(oT["expl"].sum(), 4), f(oT["unex_x"].sum() + oT["unex_c"], 4)])
    for x_ in xs:
        v = d[x_].to_numpy(float)
        if set(np.unique(v)) <= {0.0, 1.0} and v.mean() < 0.5:
            m0 = v == 0
            o0 = _ob(y[m0 & A], np.delete(X[m0 & A], blocks[x_], axis=1), y[m0 & Bm], np.delete(X[m0 & Bm], blocks[x_], axis=1),
                     {k: [j - (j > blocks[x_][0]) for j in ix] for k, ix in blocks.items() if k != x_}, cats, ref="A")
            rob.append([f"Only {x_} = 0 ({int(m0.sum())} units, group A reference)", f(o0["expl"].sum(), 4), f(o0["unex_x"].sum() + o0["unex_c"], 4)])
            break
    tabs.append(N.stage(6, table("Robustness", ["Variant", "Explained", "Unexplained"], rob)))
    # ---------------------------------------------------------------- stage 7: distribution
    qrows, comp_s, str_s, gap_s = [], [], [], []
    for tau in taus:
        qa = np.quantile(yA, tau); qb = np.quantile(yB, tau)
        o_ = np.argsort(yA); cw = np.cumsum(wA[o_]) / wA.sum()
        qc = yA[o_][np.searchsorted(cw, tau)]
        rA, _ = _rif_q(yA, tau); rB, _ = _rif_q(yB, tau)
        cA_, bA_ = _ob_fit(rA, XA, blocks, cats)
        rif_ex = float(((XA.mean(0) - XB.mean(0)) * bA_).sum())
        qrows.append([N.num(tau, 2), f(qa - qb, 4), f(qa - qc, 4), f(qc - qb, 4), f(rif_ex, 4), f(qa - qb - rif_ex, 4)])
        comp_s.append(qa - qc); str_s.append(qc - qb); gap_s.append(qa - qb)
    rv_ = (yA - yA.mean()) ** 2
    _, bvA = _ob_fit(rv_, XA, blocks, cats)
    vex = float(((XA.mean(0) - XB.mean(0)) * bvA).sum())
    qrows.append(["variance", f(yA.var() - yB.var(), 4), "", "", f(vex, 4), f(yA.var() - yB.var() - vex, 4)])
    tabs.append(N.stage(7, table("Decomposition along the distribution", ["Quantile", "Gap", "Composition (DFL)", "Structure (DFL)", "Explained (RIF, A coefficients)", "Unexplained (RIF)"], qrows,
                                 "DFL: group A reweighted to group B's characteristics. RIF: recentred influence-function regressions with a Gaussian-kernel density (Firpo, Fortin and Lemieux 2009).")))
    charts.append(chart(f"Gap in {yn} by quantile and its composition", [N.num(t_, 2) for t_ in taus], [("total gap", gap_s), ("composition", comp_s), ("wage structure", str_s)], "quantile", f"gap in {yn}"))
    # ---------------------------------------------------------------- stage 8
    oP = res["P"]; exP = oP["expl"].sum()
    method = (f"We decompose the mean gap in {yn} between {gn} = 0 and {gn} = 1 with the Oaxaca (1973) and Blinder (1973) method, using pooled coefficients from a regression with a group dummy as the "
              f"non-discriminatory structure (Fortin 2008; Jann 2008) and the two group-specific structures as alternatives. Categorical regressors are normalised following Yun (2005). Along the distribution "
              f"we reweight group A to group B's characteristics (DiNardo, Fortin and Lemieux 1996) and use RIF regressions (Firpo, Fortin and Lemieux 2009). Standard errors are bootstrapped.")
    results = (f"The gap is {N.num(oP['gap'], 3)}. With the pooled reference {N.pct(exP / oP['gap'])} is explained by characteristics and {N.pct(1 - exP / oP['gap'])} is unexplained. "
               f"At the 10th and 90th percentiles the gaps are {N.num(gap_s[0], 3)} and {N.num(gap_s[-1], 3)}, of which composition accounts for {N.num(comp_s[0], 3)} and {N.num(comp_s[-1], 3)}.")
    limits = ("The unexplained part measures differences in returns plus the effect of omitted characteristics; it is not a measure of discrimination alone. The decomposition is an accounting exercise and "
              "carries a causal reading only under ignorability (Fortin, Lemieux and Firpo 2011).")
    referee = [("Does the reference structure drive the split?", "Stage 4 three references and Stage 5 range."), ("Are the groups comparable?", "Stage 2 common support."),
               ("Does the categorical normalisation matter?", "Stage 4 detailed table uses Yun's normalisation."), ("Is the gap the same at all wage levels?", "Stage 7.")]
    exhibits = [("Table 1", "Gap, Chow test and support", "Stage 2"), ("Table 2", "Twofold and threefold decompositions", "Stage 4"), ("Table 3", "Detailed decomposition", "Stage 4"),
                ("Table 4", "Quantile decomposition", "Stage 7"), ("Figure 1", "Gap and its parts by quantile", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("decomp", spec, seed)
    summary = [stat("Group A", nA), stat("Group B", nB), stat("Gap", float(oP["gap"]), 4), stat("Explained (pooled)", float(exP), 4), stat("Unexplained (pooled)", float(oP["gap"] - exP), 4),
               stat("Chow p", pc, 3)]
    notes = ["Nine stages: design, gap, Chow and support tests, reference choice, twofold/threefold/detailed decompositions, reweighting diagnostics, robustness, quantile and variance decompositions, paper kit, reproducibility.",
             "References: Oaxaca (1973), International Economic Review 14, 693-709; Blinder (1973), Journal of Human Resources 8, 436-455; Neumark (1988), Journal of Human Resources 23, 279-295; Yun (2005), "
             "Economic Inquiry 43, 766-772; Jann (2008), Stata Journal 8, 453-479; DiNardo, Fortin and Lemieux (1996), Econometrica 64, 1001-1044; Firpo, Fortin and Lemieux (2009), Econometrica 77, 953-973; "
             "Fortin, Lemieux and Firpo (2011), Handbook of Labor Economics 4A, 1-102."]
    return result("decomp", f"Decomposition of the gap in {yn} by {gn}", int(len(y)), summary, tabs, charts, notes)


# ==================================================================================================== 37 IV quantile regression
def _qreg(y, X, tau, b0=None, iters=500, tol=1e-5):
    """Linear quantile regression by iteratively reweighted least squares (as statsmodels QuantReg), with a warm start."""
    n, k = X.shape
    b = np.linalg.lstsq(X, y, rcond=None)[0] if b0 is None else b0.copy()
    for _ in range(iters):
        r = y - X @ b
        w = np.where(r >= 0, tau, 1 - tau) / np.maximum(np.abs(r), 1e-6)
        Xw = X * w[:, None]
        bn = np.linalg.solve(X.T @ Xw + 1e-10 * np.eye(k), Xw.T @ y)
        if np.max(np.abs(bn - b)) < tol * (1 + np.max(np.abs(b))):
            b = bn
            break
        b = bn
    return b


def _qr_se(y, X, b, tau):
    """Powell kernel sandwich covariance with the Hall-Sheather bandwidth."""
    n, k = X.shape
    r = y - X @ b
    z = stats.norm.ppf(tau)
    hs = n ** (-1 / 3) * stats.norm.ppf(0.975) ** (2 / 3) * ((1.5 * stats.norm.pdf(z) ** 2) / (2 * z ** 2 + 1)) ** (1 / 3)
    h = (stats.norm.ppf(min(tau + hs, 0.999)) - stats.norm.ppf(max(tau - hs, 0.001))) * min(np.std(r), (np.quantile(r, .75) - np.quantile(r, .25)) / 1.34)
    fh = (np.abs(r) <= h) / (2 * h)
    H = (X * fh[:, None]).T @ X / n
    Om = X.T @ X / n
    Hi = np.linalg.pinv(H)
    return tau * (1 - tau) * Hi @ Om @ Hi / n


def _ivqr_tau(y, D, Z, X, tau, center, width, ngrid=15):
    """Inverse quantile regression (Chernozhukov and Hansen 2006) at one quantile: grid plus golden-section refinement.
    Returns estimate, robust (dual) confidence set, profile."""
    Wm = np.column_stack([Z, X])
    prof = []
    bw = None

    def W(a):
        nonlocal bw
        b = _qreg(y - a * D, Wm, tau, bw)
        bw = b
        V = _qr_se(y - a * D, Wm, b, tau)
        return float(b[0] ** 2 / V[0, 0])
    grid = np.linspace(center - width, center + width, ngrid)
    for a in grid:
        prof.append((a, W(a)))
    gprof = list(prof)
    k = int(np.argmin([p_[1] for p_ in prof]))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, ngrid - 1)]
    gr = (np.sqrt(5) - 1) / 2
    c_, d_ = hi - gr * (hi - lo), lo + gr * (hi - lo)
    fc, fd = W(c_), W(d_)
    for _ in range(8):
        if fc < fd:
            hi, d_, fd = d_, c_, fc; c_ = hi - gr * (hi - lo); fc = W(c_)
        else:
            lo, c_, fc = c_, d_, fd; d_ = lo + gr * (hi - lo); fd = W(d_)
    est = (lo + hi) / 2
    w_est = W(est)
    prof.append((est, w_est))
    ends = []
    step0 = 2 * width / (ngrid - 1)
    for sgn in (-1, 1):
        if w_est >= 3.8415:
            ends.append(np.nan); continue
        a_in, a_out = est, est + sgn * step0 / 4
        for _ in range(12):
            wv = W(a_out); prof.append((a_out, wv))
            if wv >= 3.8415:
                break
            a_in, a_out = a_out, est + 2 * (a_out - est)
        for _ in range(7):
            mid = (a_in + a_out) / 2
            wv = W(mid); prof.append((mid, wv))
            a_in, a_out = (mid, a_out) if wv < 3.8415 else (a_in, mid)
        ends.append((a_in + a_out) / 2)
    prof.sort()
    return est, (ends[0], ends[1]), prof, gprof


def _fm_lqte(y, D, Z, pz, taus):
    """Unconditional quantile treatment effects for compliers (Abadie 2002; Frolich and Melly 2013), with weights 1/P(Z|X)."""
    w1, w0 = Z / pz, (1 - Z) / (1 - pz)
    p1, p0 = np.sum(w1 * D) / w1.sum(), np.sum(w0 * D) / w0.sum()
    ys = np.sort(np.unique(y))
    def F(sel, w):
        o = np.argsort(y)
        c = np.cumsum((w * sel)[o]) / w.sum()
        return np.interp(ys, y[o], c)
    F1 = (F(D, w1) - F(D, w0)) / (p1 - p0)
    F0 = (F(1 - D, w0) - F(1 - D, w1)) / (p1 - p0)
    F1, F0 = np.maximum.accumulate(np.clip(F1, 0, 1)), np.maximum.accumulate(np.clip(F0, 0, 1))
    q1 = np.array([ys[min(np.searchsorted(F1, t_), len(ys) - 1)] for t_ in taus])
    q0 = np.array([ys[min(np.searchsorted(F0, t_), len(ys) - 1)] for t_ in taus])
    return q1 - q0, p1 - p0


def ivqr(df, spec):
    yn = need(spec, "y", "outcome")
    dn = need(spec, "treatment", "binary treatment")
    zn = need(spec, "instrument", "binary instrument")
    xs = as_list(spec.get("x"))
    distinct([yn, dn, zn], xs)
    taus = [float(v) for v in str(spec.get("taus", "0.1,0.25,0.5,0.75,0.9")).split(",") if v.strip()]
    scale = float(spec.get("scale", 1) or 1)
    B = int(spec.get("boot", 100) or 100)
    seed = N.seed_of(spec, 2004)
    rng = np.random.default_rng(seed)
    d = _cols(df, list(dict.fromkeys([yn, dn, zn] + xs))).dropna()
    y = d[yn].to_numpy(float) / scale
    D, Z = d[dn].to_numpy(float), d[zn].to_numpy(float)
    if not (set(np.unique(D)) <= {0.0, 1.0} and set(np.unique(Z)) <= {0.0, 1.0}):
        raise OESError("Treatment and instrument must both be 0/1.")
    n = len(y)
    Xs = d[xs].to_numpy(float) if xs else np.zeros((n, 0))
    X = np.column_stack([np.ones(n), Xs])
    ylab = yn + (f" (in {N.num(scale, 0)}s)" if scale != 1 else "")
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"Does {dn} shift the whole distribution of {yn}, and where is the effect largest?",
        [("Design", f"{n} units; treatment {dn}, instrument {zn}, controls {', '.join(xs) or 'none'}", "Quantile effects show who gains: a mean effect can hide gains concentrated at the top."),
         ("IV quantile regression", "Chernozhukov and Hansen (2005, 2006)", "Identifies structural quantile effects under rank similarity: treatment does not reshuffle people's ranks systematically."),
         ("Complier quantile effects", "Abadie (2002); Frölich and Melly (2013)", "Unconditional quantile effects for compliers under monotonicity, without rank similarity."),
         ("Outcome scale", ylab, "Quantile effects are in the units of the outcome.")])))
    # ---------------------------------------------------------------- stage 2
    bF, VF, _ = _ols(D, np.column_stack([Z, X]))
    Ffs = float((bF[0] / np.sqrt(VF[0, 0])) ** 2)
    nc0 = float(D[Z == 0].mean())
    pz, _ = _logit_p(Z, X)
    if xs:
        bz, Vz, _ = _ols(Z, X)
        Wb, pb = _wald(bz, Vz, list(range(1, X.shape[1])))
    neg = float(np.mean(y < 0)); sk = float(stats.skew(y))
    pre = [N.vrow(f"First stage: {zn} on {dn} (robust F)", Ffs, float(stats.chi2.sf(Ffs, 1)), "10", "strong" if Ffs > 10 else "weak", "", dist="F", df=[1, n - X.shape[1] - 1]),
           N.vrow(f"Share treated among {zn} = 0", nc0, None, None, "one-sided non-compliance" if nc0 == 0 else N.pct(nc0),
                  "Nobody without the instrument is treated: monotonicity holds by design and compliers are the treated." if nc0 == 0 else "Two-sided non-compliance: monotonicity is an assumption.")]
    if xs:
        pre.append(N.vrow(f"Is {zn} related to the controls? (joint Wald)", Wb, pb, f(stats.chi2.ppf(0.95, len(xs)), 3), "related" if pb < 0.05 else "not related",
                          "The instrument is valid only conditional on the controls." if pb < 0.05 else "As good as random.", dist="chi2", df=[len(xs)]))
    pre.append(N.vrow(f"Shape of {yn}: skewness and share below zero", f"{N.num(sk, 2)} / {N.pct(neg)}", None, None, "skewed" if abs(sk) > 1 else "", "A skewed outcome makes the mean a poor summary; quantiles are informative."))
    tabs.append(N.stage(2, N.vtable("Pre-estimation tests", pre)))
    # ---------------------------------------------------------------- stage 3
    tabs.append(N.stage(3, N.tree_table([
        ("Is the instrument strong?", f"F = {N.num(Ffs, 0)}", "yes" if Ffs > 10 else "no", "IV quantile methods are usable" if Ffs > 10 else "use the weak-IV-robust dual sets"),
        ("Is the distribution of interest?", f"skewness {N.num(sk, 1)}", "yes", "estimate at quantiles " + ", ".join(N.num(t_, 2) for t_ in taus)),
        ("Is rank similarity plausible?", "untestable directly", "assume, then check", "IVQR as headline; complier quantile effects as a check that does not need it"),
        ("Is the instrument conditionally random?", "Stage 2 relation to controls", "conditional", "condition on the controls in both estimators")])))
    # ---------------------------------------------------------------- stage 4
    b2, V2, _ = _tsls(y, np.column_stack([D, X]), np.column_stack([Z, X]))
    se2 = float(np.sqrt(V2[0, 0]))
    qr, qrse, iv, ivci, profs, gprofs = [], [], [], [], {}, {}
    for t_ in taus:
        bq = _qreg(y, np.column_stack([D, X]), t_)
        Vq = _qr_se(y, np.column_stack([D, X]), bq, t_)
        qr.append(bq[0]); qrse.append(float(np.sqrt(Vq[0, 0])))
        width = max(4 * se2, 3 * abs(b2[0] - bq[0]), 4 * qrse[-1])
        est, ci, prof, gp = _ivqr_tau(y, D, Z, X, t_, (bq[0] + b2[0]) / 2, width)
        iv.append(est); ivci.append(ci); profs[t_] = prof; gprofs[t_] = gp
    fm, share_c = _fm_lqte(y, D, Z, pz, taus)
    fmb = []
    for _ in range(B):
        ix = rng.integers(0, n, n)
        pzb, _ = _logit_p(Z[ix], X[ix])
        fmb.append(_fm_lqte(y[ix], D[ix], Z[ix], pzb, taus)[0])
    fmse = np.std(np.array(fmb), axis=0, ddof=1)
    rows = [[N.num(t_, 2), f"{N.num(qr[i], 3)} ({N.num(qrse[i], 3)})", N.num(iv[i], 3), f"{N.num(ivci[i][0], 3)} to {N.num(ivci[i][1], 3)}", f"{N.num(fm[i], 3)} ({N.num(fmse[i], 3)})"]
            for i, t_ in enumerate(taus)]
    rows.append(["mean", "", f"2SLS {N.num(b2[0], 3)} ({N.num(se2, 3)})", "", ""])
    tabs.append(N.stage(4, table(f"Effect of {dn} on the distribution of {ylab}", ["Quantile", "QR, exogenous (s.e.)", "IVQR", "IVQR 95% set (dual)", "Complier QTE (bootstrap s.e.)"], rows,
                                 "IVQR: the value of the treatment coefficient at which the instrument drops out of the quantile regression of y - alpha D on (Z, X); the 95% set inverts that test, "
                                 "so it is robust to weak instruments. Complier QTE: unconditional, weighting by 1/P(Z|X).")))
    # ---------------------------------------------------------------- stage 5
    diag = []
    for t_ in taus:
        pf = gprofs[t_]
        w_ = [p_[1] for p_ in pf]
        locmin = sum(1 for i in range(1, len(w_) - 1) if w_[i] < w_[i - 1] and w_[i] < w_[i + 1])
        diag.append(N.vrow(f"IVQR objective at tau = {N.num(t_, 2)}: smallest Wald statistic and local minima on the {len(w_)}-point grid", float(min(p_[1] for p_ in profs[t_])), None, "3.841", f"{locmin} local minima",
                           "A single clear minimum: the estimate is well identified." if locmin <= 1 else "Several minima: report the confidence set, not only the point."))
    ov = ivci[0][1] < ivci[-1][0] or ivci[-1][1] < ivci[0][0]
    diag.append(N.vrow(f"Heterogeneity: IVQR sets at tau = {N.num(taus[0], 2)} and {N.num(taus[-1], 2)} overlap?", f"{N.num(ivci[0][0], 2)} to {N.num(ivci[0][1], 2)} vs {N.num(ivci[-1][0], 2)} to {N.num(ivci[-1][1], 2)}",
                       None, None, "do not overlap" if ov else "overlap", "The effect differs across the distribution." if ov else "No clear evidence that the effect differs across quantiles (informal check)."))
    tabs.append(N.stage(5, N.vtable("Diagnostics", diag)))
    # ---------------------------------------------------------------- stage 6
    rob = []
    q1, q99 = np.quantile(y, [0.01, 0.99])
    tm = (y > q1) & (y < q99)
    ti = taus.index(0.5) if 0.5 in taus else len(taus) // 2
    tmed = taus[ti]
    e_t, ci_t, _, _ = _ivqr_tau(y[tm], D[tm], Z[tm], X[tm], tmed, iv[ti], 4 * se2)
    rob.append([f"IVQR at tau = {N.num(tmed, 2)}, outcome trimmed at 1% each end", N.num(e_t, 3), f"{N.num(ci_t[0], 3)} to {N.num(ci_t[1], 3)}"])
    if len(xs) > 2:
        X2 = np.column_stack([np.ones(n), Xs[:, :2]])
        e_s, ci_s, _, _ = _ivqr_tau(y, D, Z, X2, tmed, iv[ti], 4 * se2)
        rob.append([f"IVQR at tau = {N.num(tmed, 2)}, only {', '.join(xs[:2])} as controls", N.num(e_s, 3), f"{N.num(ci_s[0], 3)} to {N.num(ci_s[1], 3)}"])
    fm_u, _ = _fm_lqte(y, D, Z, np.full(n, Z.mean()), [tmed])
    rob.append([f"Complier QTE at tau = {N.num(tmed, 2)} ignoring the controls", N.num(fm_u[0], 3), "unconditional instrument"])
    tabs.append(N.stage(6, table("Robustness", ["Variant", "Estimate", "95% set / note"], rob)))
    # ---------------------------------------------------------------- stage 7
    charts.append(chart(f"Quantile effects of {dn} on {ylab}", [N.num(t_, 2) for t_ in taus],
                        [("IVQR", iv), ("complier QTE", list(fm)), ("QR (exogenous)", qr), ("2SLS (mean)", [b2[0]] * len(taus))], "quantile", f"effect on {ylab}",
                        band=([c[0] for c in ivci], [c[1] for c in ivci])))
    pm = profs[tmed]
    charts.append(chart(f"IVQR profile at tau = {N.num(tmed, 2)}: Wald statistic for the instrument", [p_[0] for p_ in pm], [("Wald", [p_[1] for p_ in pm]), ("5% critical value", [3.8415] * len(pm))],
                        "candidate treatment effect alpha", "Wald statistic"))
    interp = [["Effect at the bottom (tau = " + N.num(taus[0], 2) + ")", N.num(iv[0], 3), ylab], ["Effect at the median", N.num(iv[ti], 3), ylab],
              ["Effect at the top (tau = " + N.num(taus[-1], 2) + ")", N.num(iv[-1], 3), ylab], ["Compliers", N.pct(share_c), "share of the population whose treatment the instrument moves"]]
    tabs.append(N.stage(7, table("Interpretation", ["Quantity", "Value", "Unit"], interp)))
    # ---------------------------------------------------------------- stage 8
    method = (f"We estimate quantile treatment effects of {dn} on {yn} with instrumental-variable quantile regression (Chernozhukov and Hansen 2005, 2006), using {zn} as instrument and controlling for "
              f"{', '.join(xs) or 'nothing'}. At each quantile the estimate is the treatment coefficient at which the instrument's coefficient in the quantile regression of the adjusted outcome is zero; confidence "
              f"sets invert this test. As a check that does not rely on rank similarity we report unconditional quantile effects for compliers (Abadie 2002; Frölich and Melly 2013).")
    results = (f"The IVQR effect is {N.num(iv[0], 3)} at the {N.num(taus[0] * 100, 0)}th percentile, {N.num(iv[ti], 3)} at the median and {N.num(iv[-1], 3)} at the {N.num(taus[-1] * 100, 0)}th, against a mean effect of "
               f"{N.num(b2[0], 3)} from 2SLS. Exogenous quantile regression gives {N.num(qr[ti], 3)} at the median.")
    limits = ("IVQR needs rank similarity, which cannot be tested directly. The quantile-regression standard errors use a kernel estimate of the conditional density, and the IVQR sets come from a grid, "
              "so their ends are accurate to the grid step.")
    referee = [("Is rank similarity plausible?", "Stage 3 and the complier QTE in Stage 4."), ("Are the IVQR sets robust to weak instruments?", "Stage 4 dual sets."),
               ("Is the objective well behaved?", "Stage 5 profile and Stage 7 chart."), ("Do outliers drive the top quantiles?", "Stage 6 trimmed outcome.")]
    exhibits = [("Table 1", "First stage and non-compliance", "Stage 2"), ("Table 2", "QR, IVQR and complier QTE", "Stage 4"), ("Figure 1", "Quantile effects", "Stage 7 chart"),
                ("Figure 2", "IVQR profile", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("ivqr", spec, seed)
    summary = [stat("Units", n), stat("2SLS mean", float(b2[0]), 4), stat(f"IVQR tau={taus[0]}", float(iv[0]), 4), stat("IVQR median", float(iv[ti]), 4), stat(f"IVQR tau={taus[-1]}", float(iv[-1]), 4),
               stat("Compliers", float(share_c), 3)]
    notes = ["Nine stages: design, first stage and non-compliance, estimator choice, QR/IVQR/complier QTE, objective diagnostics, robustness, quantile profile, paper kit, reproducibility.",
             "References: Chernozhukov and Hansen (2004), Review of Economics and Statistics 86, 735-751; Chernozhukov and Hansen (2005), Econometrica 73, 245-261; Chernozhukov and Hansen (2006), Journal of "
             "Econometrics 132, 491-525; Abadie (2002), Journal of the American Statistical Association 97, 284-292; Frölich and Melly (2013), Journal of Business and Economic Statistics 31, 346-357."]
    return result("ivqr", f"IV quantile regression: {dn} on {yn}", n, summary, tabs, charts, notes)


# ==================================================================================================== 38 recursive bivariate probit
def _bvn_pdf(h, k, r):
    return np.exp(-(h ** 2 - 2 * r * h * k + k ** 2) / (2 * (1 - r ** 2))) / (2 * np.pi * np.sqrt(1 - r ** 2))


def _biprobit_ll(th, y, d, X1, X2, grad=False):
    k1, k2 = X1.shape[1], X2.shape[1]
    b, g, at = th[:k1], th[k1:k1 + k2], th[-1]
    r = np.tanh(at)
    q1, q2 = 2 * y - 1, 2 * d - 1
    w1, w2 = q1 * (X1 @ b), q2 * (X2 @ g)
    rs = q1 * q2 * r
    P = bvn_cdf(w1, w2, rs)
    ll = float(np.sum(np.log(P)))
    if not grad:
        return ll
    s = np.sqrt(1 - rs ** 2)
    g1 = stats.norm.pdf(w1) * stats.norm.cdf((w2 - rs * w1) / s) / P
    g2 = stats.norm.pdf(w2) * stats.norm.cdf((w1 - rs * w2) / s) / P
    gr = _bvn_pdf(w1, w2, rs) / P
    G = np.r_[X1.T @ (g1 * q1), X2.T @ (g2 * q2), np.sum(gr * q1 * q2) * (1 - r ** 2)]
    return ll, G


def _biprobit(y, d, X1, X2, th0=None):

    if th0 is None:
        b, _, _ = _probit(y, X1); g, _, _ = _probit(d, X2)
        th0 = np.r_[b, g, 0.0]
    fun = lambda th: tuple(-v for v in _biprobit_ll(th, y, d, X1, X2, True))
    res = optimize.minimize(lambda th: fun(th)[0], th0, jac=lambda th: fun(th)[1], method="BFGS", options={"gtol": 1e-6, "maxiter": 500})
    th = res.x
    # Hessian by differencing the analytic gradient
    K = len(th); H = np.zeros((K, K))
    for i in range(K):
        e = np.zeros(K); e[i] = 1e-5 * max(1, abs(th[i]))
        H[:, i] = (fun(th + e)[1] - fun(th - e)[1]) / (2 * e[i])
    H = (H + H.T) / 2
    V = np.linalg.pinv(H)
    return th, V, -res.fun


def _bp_effects(th, X1, X2, di, k1, k2):
    b, g, r = th[:k1], th[k1:k1 + k2], np.tanh(th[-1])
    X1a, X1b = X1.copy(), X1.copy()
    X1a[:, di] = 1; X1b[:, di] = 0
    ate = float(np.mean(stats.norm.cdf(X1a @ b) - stats.norm.cdf(X1b @ b)))
    tr = X1[:, di] == 1
    xg = X2[tr] @ g
    att = float(np.mean((bvn_cdf(X1a[tr] @ b, xg, r) - bvn_cdf(X1b[tr] @ b, xg, r)) / stats.norm.cdf(xg)))
    return ate, att


def biprobit(df, spec):
    yn = need(spec, "y", "binary outcome")
    dn = need(spec, "treatment", "binary endogenous regressor")
    zs = as_list(spec.get("instruments"))
    xs = as_list(spec.get("x"))
    zalt = as_list(spec.get("alt_instruments"))
    distinct([yn, dn], zs + xs + zalt)
    seed = N.seed_of(spec, 1998)
    d = _cols(df, list(dict.fromkeys([yn, dn] + zs + xs + zalt))).dropna(subset=[yn, dn] + zs + xs)
    y, D = d[yn].to_numpy(float), d[dn].to_numpy(float)
    if not (set(np.unique(y)) <= {0.0, 1.0} and set(np.unique(D)) <= {0.0, 1.0}):
        raise OESError("Outcome and endogenous regressor must both be 0/1.")
    n = len(y)
    X = np.column_stack([np.ones(n)] + ([d[xs].to_numpy(float)] if xs else []))
    Zm = d[zs].to_numpy(float) if zs else np.zeros((n, 0))
    X1 = np.column_stack([D, X]); X2 = np.column_stack([X, Zm])
    k1, k2 = X1.shape[1], X2.shape[1]
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"What is the effect of {dn} on the probability that {yn} = 1, when {dn} is itself chosen?",
        [("Design", f"{n} units; {N.pct(y.mean())} with {yn} = 1, {N.pct(D.mean())} with {dn} = 1", "Both outcome and endogenous regressor are binary."),
         ("Model", f"{yn}* = x b + delta {dn} + e1, {dn}* = x g + pi z + e2, (e1, e2) bivariate normal with correlation rho", "The recursive bivariate probit (Heckman 1978; Maddala 1983); rho measures selection on unobservables."),
         ("Exclusion restriction", ", ".join(zs) or "none", "With an excluded instrument identification does not rest on normality alone (Wilde 2000; Mourifié and Méango 2014)."),
         ("Controls", ", ".join(xs) or "none", "Enter both equations.")])))
    # ---------------------------------------------------------------- stage 2
    g0, Vg0, llg1 = _probit(D, X2)
    _, _, llg0 = _probit(D, X)
    LRz = 2 * (llg1 - llg0)
    bo, Vo, llo = _probit(y, X1)
    bl, Vl, _ = _ols(y, X1)
    b2, V2, _ = _tsls(y, X1, np.column_stack([Zm, X]))
    pre = [N.vrow(f"Instruments in the {dn} probit: {', '.join(zs)} (LR)", LRz, float(stats.chi2.sf(LRz, len(zs))), f(stats.chi2.ppf(0.95, len(zs)), 3),
                  "relevant" if stats.chi2.sf(LRz, len(zs)) < 0.05 else "weak", "The exclusion restriction has power." if stats.chi2.sf(LRz, len(zs)) < 0.05 else "Identification leans on normality.", dist="chi2", df=[len(zs)]),
           N.vrow(f"Probit of {yn} treating {dn} as exogenous: coefficient", float(bo[0]), float(2 * stats.norm.sf(abs(bo[0] / np.sqrt(Vo[0, 0])))), None, N.num(bo[0], 3), "", dist="z"),
           N.vrow(f"Linear 2SLS effect of {dn} (benchmark)", float(b2[0]), float(2 * stats.norm.sf(abs(b2[0] / np.sqrt(V2[0, 0])))), None, f"OLS {N.num(bl[0], 3)}",
                  "The bivariate-probit average effect should be close to 2SLS if the model is right and effects are not too heterogeneous.", dist="z"),
           N.vrow(f"Share with {yn} = 1 in each {dn} group", f"{N.pct(y[D == 0].mean())} / {N.pct(y[D == 1].mean())}", None, None, "", "No cell is rare, so the probit tails matter little." if min(y.mean(), D.mean(), 1 - y.mean(), 1 - D.mean()) > 0.05 else "Rare outcomes make the normal tails decisive.")]
    tabs.append(N.stage(2, N.vtable("Pre-estimation tests", pre)))
    # ---------------------------------------------------------------- stage 4
    th, V, ll = _biprobit(y, D, X1, X2)
    rho = float(np.tanh(th[-1])); se_at = float(np.sqrt(V[-1, -1]))
    LRr = 2 * (ll - (llo + llg1))
    ate, att = _bp_effects(th, X1, X2, 0, k1, k2)
    J = np.zeros((2, len(th)))
    for i in range(len(th)):
        e = np.zeros(len(th)); e[i] = 1e-5 * max(1, abs(th[i]))
        J[:, i] = (np.array(_bp_effects(th + e, X1, X2, 0, k1, k2)) - np.array(_bp_effects(th - e, X1, X2, 0, k1, k2))) / (2 * e[i])
    Ve = J @ V @ J.T
    ate0 = float(np.mean(stats.norm.cdf(np.column_stack([np.ones(n), X]) @ np.r_[bo[0], bo[1:]]) - stats.norm.cdf(X @ bo[1:])))
    # ---------------------------------------------------------------- stage 3
    tabs.append(N.stage(3, N.tree_table([
        ("Binary outcome and binary endogenous regressor?", f"{yn}, {dn}", "yes", "recursive bivariate probit; linear 2SLS as benchmark"),
        ("Excluded instrument available?", f"LR {N.num(LRz, 1)}", "yes" if stats.chi2.sf(LRz, len(zs)) < 0.05 else "weak", "identified by the instrument, not only by normality"),
        ("Is the regressor endogenous?", f"LR test rho = 0: {N.pv(float(stats.chi2.sf(max(LRr, 0), 1)))}", "yes" if stats.chi2.sf(max(LRr, 0), 1) < 0.05 else "no",
         "use the bivariate probit" if stats.chi2.sf(max(LRr, 0), 1) < 0.05 else "the single probit is consistent and more efficient; report both"),
        ("Which effect?", "ATE and ATT in probability points", "both", "Stage 4")])))
    rows = [_row(f"Probit, {dn} exogenous: average effect", ate0, np.nan), _row("Linear probability model (OLS)", bl[0], np.sqrt(Vl[0, 0])),
            _row(f"Linear 2SLS with {', '.join(zs)}", b2[0], np.sqrt(V2[0, 0])), _row("Bivariate probit: ATE", ate, np.sqrt(Ve[0, 0])),
            _row("Bivariate probit: ATT", att, np.sqrt(Ve[1, 1])), _row(f"Bivariate probit: coefficient on {dn}", th[0], np.sqrt(V[0, 0])),
            _row("rho (correlation of the errors)", rho, se_at * (1 - rho ** 2))]
    rows[0][2] = None
    tabs.append(N.stage(4, table(f"Effect of {dn} on Pr({yn} = 1)", EST_COLS, rows, "Average effects in probability points; delta-method s.e. for the bivariate probit (Hessian by differencing the analytic gradient).")))
    names1 = [dn, "constant"] + xs; names2 = ["constant"] + xs + zs
    crow = [[nm, f"{N.num(th[i], 4)} ({N.num(np.sqrt(V[i, i]), 4)})", ""] for i, nm in enumerate(names1)] + [[nm, "", f"{N.num(th[k1 + i], 4)} ({N.num(np.sqrt(V[k1 + i, k1 + i]), 4)})"] for i, nm in enumerate(names2)]
    tabs.append(N.stage(4, table("Bivariate probit coefficients (s.e.)", ["Variable", f"{yn} equation", f"{dn} equation"], crow, f"Log likelihood {N.num(ll, 2)}.")))
    # ---------------------------------------------------------------- stage 5
    b_, g_ = th[:k1], th[k1:k1 + k2]
    xb0 = np.column_stack([np.zeros(n), X]) @ b_; xb1 = xb0 + b_[0]; zg = X2 @ g_
    cells = {"(1,1)": bvn_cdf(xb1, zg, rho), "(1,0)": bvn_cdf(xb0, -zg, -rho), "(0,1)": bvn_cdf(-xb1, zg, -rho), "(0,0)": bvn_cdf(-xb0, -zg, rho)}
    obs = {"(1,1)": (y == 1) & (D == 1), "(1,0)": (y == 1) & (D == 0), "(0,1)": (y == 0) & (D == 1), "(0,0)": (y == 0) & (D == 0)}
    qg = np.digitize(zg, np.quantile(zg, [0.2, 0.4, 0.6, 0.8]))
    chi = float(sum((obs[k][qg == g].sum() - cells[k][qg == g].sum()) ** 2 / cells[k][qg == g].sum() for k in cells for g in range(5)))
    pdx = stats.norm.cdf(zg)
    py1 = np.where(D == 1, cells["(1,1)"] / pdx, cells["(1,0)"] / (1 - pdx))
    dec = np.digitize(py1, np.quantile(py1, np.linspace(0.1, 0.9, 9)))
    hl = 0.0
    for g in range(10):
        m_ = dec == g
        if m_.sum():
            e1 = py1[m_].sum(); o1 = y[m_].sum()
            hl += (o1 - e1) ** 2 / (e1 * (1 - e1 / m_.sum()))
    diag = [N.vrow("Exogeneity: LR test of rho = 0", float(max(LRr, 0)), float(stats.chi2.sf(max(LRr, 0), 1)), "3.841", "endogenous" if stats.chi2.sf(max(LRr, 0), 1) < 0.05 else "exogenous",
                   "Unobservables that raise " + dn + (" lower " if rho < 0 else " raise ") + yn + "." if stats.chi2.sf(max(LRr, 0), 1) < 0.05 else "No evidence of selection on unobservables.", dist="chi2", df=[1]),
            N.vrow("Joint cells (y, d) within quintiles of the treatment index: Pearson fit", chi, float(stats.chi2.sf(chi, 12)), f(stats.chi2.ppf(0.95, 12), 3), "fits" if stats.chi2.sf(chi, 12) >= 0.05 else "misfit",
                   "Predicted cell counts match the data." if stats.chi2.sf(chi, 12) >= 0.05 else "The bivariate normal model misses the joint distribution: check the specification.", dist="chi2", df=[12]),
            N.vrow(f"Hosmer-Lemeshow test for the {yn} margin (10 groups)", hl, float(stats.chi2.sf(hl, 8)), f(stats.chi2.ppf(0.95, 8), 3), "fits" if stats.chi2.sf(hl, 8) >= 0.05 else "misfit", "", dist="chi2", df=[8]),
            N.vrow("Bivariate probit ATE against 2SLS", float(ate - b2[0]), None, None, f"{N.num(ate, 3)} vs {N.num(b2[0], 3)}", "Close values support the model; large gaps point to misspecification or heterogeneous effects.")]
    tabs.append(N.stage(5, N.vtable("Diagnostics", diag, "The grouped cell test is descriptive: 20 cells, 12 degrees of freedom by the Hosmer-Lemeshow convention (groups minus two for each free margin).")))
    # ---------------------------------------------------------------- stage 6
    rob = []
    thf, Vf, _ = _biprobit(y, D, X1, X)
    atef, _ = _bp_effects(thf, X1, X, 0, k1, X.shape[1])
    rob.append(["Without the exclusion restriction (identified by normality only)", N.num(atef, 4), N.num(float(np.tanh(thf[-1])), 3)])
    if zalt:
        Za = d[zalt].to_numpy(float)
        ma = np.isfinite(Za).all(1)
        Xa2 = np.column_stack([X, Za])[ma]
        tha, Va, _ = _biprobit(y[ma], D[ma], X1[ma], Xa2)
        atea, _ = _bp_effects(tha, X1[ma], Xa2, 0, k1, Xa2.shape[1])
        rob.append([f"Instruments {', '.join(zalt)}", N.num(atea, 4), N.num(float(np.tanh(tha[-1])), 3)])
    for x_ in xs:
        v = d[x_].to_numpy(float)
        if set(np.unique(v)) <= {0.0, 1.0} and 0.05 < v.mean() < 0.5:
            m0 = v == 0
            Xs0 = [c for c in range(X.shape[1]) if c != 1 + xs.index(x_)]
            th0, _, _ = _biprobit(y[m0], D[m0], X1[m0][:, [0] + [1 + c for c in Xs0]], X2[m0][:, Xs0 + list(range(X.shape[1], X2.shape[1]))])
            ate0s, _ = _bp_effects(th0, X1[m0][:, [0] + [1 + c for c in Xs0]], X2[m0][:, Xs0 + list(range(X.shape[1], X2.shape[1]))], 0, 1 + len(Xs0), len(Xs0) + len(zs))
            rob.append([f"Only {x_} = 0 ({int(m0.sum())} units)", N.num(ate0s, 4), N.num(float(np.tanh(th0[-1])), 3)])
            break
    tabs.append(N.stage(6, table("Robustness", ["Variant", "ATE", "rho"], rob)))
    # ---------------------------------------------------------------- stage 7
    me = []
    for j, x_ in enumerate(xs):
        c = 2 + j
        me.append([x_, f(float(np.mean(stats.norm.pdf(X1 @ b_) * b_[c])), 4)])
    tabs.append(N.stage(7, table(f"Average marginal effects on Pr({yn} = 1)", ["Variable", "Average marginal effect"], me, "Derivative of the outcome probability, holding the endogenous regressor at its observed value.")))
    pr0 = stats.norm.cdf(np.column_stack([np.zeros(n), X]) @ b_); pr1 = stats.norm.cdf(np.column_stack([np.ones(n), X]) @ b_)
    charts.append(chart(f"Pr({yn} = 1) with and without {dn}", ["without", "with"], [("average predicted probability", [float(pr0.mean()), float(pr1.mean())])], dn, f"Pr({yn} = 1)", kind="bar"))
    charts.append(chart(f"Effect of {dn} by estimator", ["OLS", "2SLS", "probit (exog.)", "biprobit ATE", "biprobit ATT"], [("effect", [float(bl[0]), float(b2[0]), ate0, ate, att])], "", "probability points", kind="bar"))
    # ---------------------------------------------------------------- stage 8
    method = (f"We estimate the effect of {dn} on {yn} with a recursive bivariate probit, in which {dn} enters the equation for {yn} and is determined by a second probit that includes "
              f"{', '.join(zs)} as excluded instruments; the two errors are bivariate normal with correlation rho. We report average treatment effects in probability points with delta-method standard errors and "
              f"compare them with linear 2SLS (Angrist 2001).")
    results = (f"The bivariate probit gives an average effect of {N.num(ate, 3)} (s.e. {N.num(np.sqrt(Ve[0, 0]), 3)}) and an effect on the treated of {N.num(att, 3)}, against {N.num(b2[0], 3)} from 2SLS and "
               f"{N.num(ate0, 3)} from a probit that treats {dn} as exogenous. The error correlation is {N.num(rho, 3)} (LR test {N.pv(float(stats.chi2.sf(max(LRr, 0), 1)))}).")
    limits = ("The model assumes bivariate normal errors and a common effect index; misspecification of the distribution biases the effect (Chiburis, Das and Lokshin 2012). Without the exclusion restriction "
              "(Stage 6) identification rests on functional form alone.")
    referee = [("Is the instrument strong?", "Stage 2 LR test."), ("Is the regressor endogenous?", "Stage 5 LR test of rho = 0."), ("Does normality drive the result?", "Stage 6 without the exclusion restriction and Stage 5 fit tests."),
               ("Why not linear 2SLS?", "Stage 4 comparison: both are reported.")]
    exhibits = [("Table 1", "First stage and benchmarks", "Stage 2"), ("Table 2", "Average effects by estimator", "Stage 4"), ("Table 3", "Bivariate probit coefficients", "Stage 4"),
                ("Table 4", "Exogeneity and fit tests", "Stage 5"), ("Figure 1", "Effects by estimator", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("biprobit", spec, seed)
    summary = [stat("Units", n), stat("ATE (biprobit)", ate, 4), stat("ATT (biprobit)", att, 4), stat("2SLS", float(b2[0]), 4), stat("rho", rho, 3), stat("LR rho=0 p", float(stats.chi2.sf(max(LRr, 0), 1)), 3)]
    notes = ["Nine stages: design, instrument and benchmarks, specification tree, bivariate probit and average effects, exogeneity and fit tests, robustness to the exclusion restriction, marginal effects, paper kit, reproducibility.",
             "References: Heckman (1978), Econometrica 46, 931-959; Maddala (1983), Limited-Dependent and Qualitative Variables in Econometrics, Cambridge University Press; Wilde (2000), Economics Letters 69, "
             "309-312; Angrist (2001), Journal of Business and Economic Statistics 19, 2-16; Chiburis, Das and Lokshin (2012), Economics Letters 117, 762-766; Angrist and Evans (1998), American Economic Review 88, 450-477."]
    return result("biprobit", f"Recursive bivariate probit: {dn} on {yn}", n, summary, tabs, charts, notes)


# ==================================================================================================== 39 double-hurdle models
def _dh_ll(th, y, Z, X, model, per_obs=False):
    kz, kx = Z.shape[1], X.shape[1]
    pos = y > 0
    if model == "tobit":
        b, s = th[:kx], np.exp(th[kx])
        xb = X @ b
        ll = np.where(pos, stats.norm.logpdf((y - xb) / s) - np.log(s), stats.norm.logcdf(-xb / s))
    else:
        g = th[:kz]
        zg = Z @ g
        b, s = th[kz:kz + kx], np.exp(th[kz + kx])
        xb = X @ b
        if model == "tn":
            ll = np.where(pos, stats.norm.logcdf(zg) + stats.norm.logpdf((y - xb) / s) - np.log(s) - stats.norm.logcdf(xb / s), stats.norm.logcdf(-zg))
        elif model == "lh":
            ly = np.log(np.where(pos, y, 1.0))
            ll = np.where(pos, stats.norm.logcdf(zg) + stats.norm.logpdf((ly - xb) / s) - np.log(s) - ly, stats.norm.logcdf(-zg))
        elif model == "dh":
            p0 = 1 - stats.norm.cdf(zg) * stats.norm.cdf(xb / s)
            ll = np.where(pos, stats.norm.logcdf(zg) + stats.norm.logpdf((y - xb) / s) - np.log(s), np.log(np.clip(p0, 1e-300, None)))
        else:   # dependent double hurdle (Jones 1992)
            r = np.tanh(th[-1])
            e = (y - xb) / s
            p0 = 1 - bvn_cdf(zg, xb / s, r)
            ll = np.where(pos, stats.norm.logcdf((zg + r * e) / np.sqrt(1 - r ** 2)) + stats.norm.logpdf(e) - np.log(s), np.log(np.clip(p0, 1e-300, None)))
    return ll if per_obs else float(np.sum(ll))


def _dh_fit(y, Z, X, model, th0):
    obj = lambda th: -_dh_ll(th, y, Z, X, model)
    res = optimize.minimize(obj, th0, method="BFGS", options={"gtol": 1e-6, "maxiter": 3000})
    res = optimize.minimize(obj, res.x, method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-7, "fatol": 1e-9}) if len(th0) <= 12 and not res.success else res
    H = _numhess(obj, res.x)
    V = np.linalg.pinv(H)
    return res.x, V, -res.fun


def _dh_means(th, Z, X, model):
    """P(y>0), E[y|y>0] and E[y] for each observation."""
    kz, kx = Z.shape[1], X.shape[1]
    if model == "tobit":
        b, s = th[:kx], np.exp(th[kx]); xb = X @ b
        P = stats.norm.cdf(xb / s); Ec = xb + s * stats.norm.pdf(xb / s) / np.clip(P, 1e-300, None)
        return P, Ec, P * Ec
    g = th[:kz]; b, s = th[kz:kz + kx], np.exp(th[kz + kx]); zg, xb = Z @ g, X @ b
    if model == "tn":
        P = stats.norm.cdf(zg); Ec = xb + s * stats.norm.pdf(xb / s) / np.clip(stats.norm.cdf(xb / s), 1e-300, None)
    elif model == "lh":
        P = stats.norm.cdf(zg); Ec = np.exp(xb + s ** 2 / 2)
    else:
        r = 0.0 if model == "dh" else np.tanh(th[-1])
        P = bvn_cdf(zg, xb / s, r) if model == "ddh" else stats.norm.cdf(zg) * stats.norm.cdf(xb / s)
        # E[y | y > 0] = xb + s E[e | e > -xb/s, v > -zg]
        a1, a2 = -xb / s, -zg
        num = stats.norm.pdf(a1) * stats.norm.cdf((-a2 + r * a1) / np.sqrt(1 - r ** 2)) + r * stats.norm.pdf(a2) * stats.norm.cdf((-a1 + r * a2) / np.sqrt(1 - r ** 2))
        Ec = xb + s * num / np.clip(P, 1e-300, None)
    return P, Ec, P * Ec


def dhurdle(df, spec):
    yn = need(spec, "y", "outcome with zeros")
    zs = as_list(spec.get("participation"))
    xs = as_list(spec.get("amount")) or zs
    if not zs:
        raise OESError("Choose the participation regressors.")
    distinct([yn], list(dict.fromkeys(zs + xs)))
    seed = N.seed_of(spec, 1971)
    d = _cols(df, list(dict.fromkeys([yn] + zs + xs))).dropna()
    y = d[yn].to_numpy(float)
    if (y < 0).any():
        raise OESError("The outcome must be zero or positive.")
    n = len(y)
    pos = y > 0
    Z = np.column_stack([np.ones(n), d[zs].to_numpy(float)]); X = np.column_stack([np.ones(n), d[xs].to_numpy(float)])
    allv = list(dict.fromkeys(zs + xs))
    XT = np.column_stack([np.ones(n), d[allv].to_numpy(float)])
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"What drives whether people have any {yn}, and how much they have when they do?",
        [("Design", f"{n} units; {N.pct(1 - pos.mean())} zeros, {int(pos.sum())} positive values", "A corner solution: many zeros and a continuous positive part."),
         ("Participation regressors", ", ".join(zs), "First hurdle: whether y is positive."),
         ("Amount regressors", ", ".join(xs), "Second hurdle: how much, given participation." + ("" if set(zs) == set(xs) else " Variables in only one equation help identification.")),
         ("Models", "Tobit; Cragg truncated-normal and lognormal hurdles; independent and dependent double hurdles", "Tobit forces one index to drive both decisions; hurdle models free them (Cragg 1971; Jones 1989).")])))
    # ---------------------------------------------------------------- stage 2
    bP, _, _ = _probit(pos.astype(float), Z)
    bt, Vt, _ = _ols(y[pos], X[pos], hc=False)
    jb1 = stats.jarque_bera(y[pos]); jb2 = stats.jarque_bera(np.log(y[pos]))
    pre = [N.vrow(f"Share of zeros in {yn}", float(1 - pos.mean()), None, None, N.pct(1 - pos.mean()), "Many zeros: OLS on the whole sample or on positives only is biased."),
           N.vrow("Normality of the positive amounts (Jarque-Bera)", float(jb1[0]), float(jb1[1]), "5.991", "not normal" if jb1[1] < 0.05 else "normal", "A truncated normal for amounts may fit poorly." if jb1[1] < 0.05 else "", dist="chi2", df=[2]),
           N.vrow("Normality of log positive amounts (Jarque-Bera)", float(jb2[0]), float(jb2[1]), "5.991", "not normal" if jb2[1] < 0.05 else "normal", "Supports a lognormal hurdle." if jb2[1] >= 0.05 else "", dist="chi2", df=[2])]
    tabs.append(N.stage(2, N.vtable("Pre-estimation tests", pre)))
    # ---------------------------------------------------------------- stage 4: fit all models
    s0 = float(np.log(np.std(y[pos])))
    bt_all, _, _ = _ols(y, XT, hc=False)
    th_t, V_t, ll_t = _dh_fit(y, Z, XT, "tobit", np.r_[bt_all, s0])
    th_tn, V_tn, ll_tn = _dh_fit(y, Z, X, "tn", np.r_[bP, bt, s0])
    bl, _, el = _ols(np.log(y[pos]), X[pos], hc=False)
    th_lh, V_lh, ll_lh = _dh_fit(y, Z, X, "lh", np.r_[bP, bl, np.log(np.std(el))])
    th_dh, V_dh, ll_dh = _dh_fit(y, Z, X, "dh", np.r_[bP + 0.3 * (np.arange(len(bP)) == 0), th_tn[Z.shape[1]:]])
    th_dd, V_dd, ll_dd = _dh_fit(y, Z, X, "ddh", np.r_[th_dh, 0.0])
    kt, ktn, klh, kdh, kdd = len(th_t), len(th_tn), len(th_lh), len(th_dh), len(th_dd)
    degen = bool(np.max(np.abs(th_dd[:Z.shape[1]])) > 30 or np.max(np.abs(th_dh[:Z.shape[1]])) > 30)
    # ---------------------------------------------------------------- stage 3
    nested = set(zs) == set(xs)
    LRc = 2 * (ll_tn - ll_t)
    dfc = ktn - kt
    mi = (_dh_ll(th_tn, y, Z, X, "tn", True) - _dh_ll(th_lh, y, Z, X, "lh", True))
    vu = float(np.sqrt(n) * mi.mean() / mi.std(ddof=1))
    LRr = 2 * (ll_dd - ll_dh)
    choice_amt = "lognormal" if vu < -1.96 else ("truncated normal" if vu > 1.96 else "either (indistinguishable)")
    tabs.append(N.stage(3, N.tree_table([
        ("Does one index drive both decisions?", f"Cragg LR tobit vs truncated-normal hurdle: {N.num(LRc, 1)}, {N.pv(float(stats.chi2.sf(max(LRc, 0), dfc)))}" + ("" if nested else " (tobit uses all regressors)"),
         "no" if stats.chi2.sf(max(LRc, 0), dfc) < 0.05 else "yes", "hurdle model" if stats.chi2.sf(max(LRc, 0), dfc) < 0.05 else "tobit is acceptable"),
        ("Which distribution for the amount?", f"Vuong truncated-normal vs lognormal: z = {N.num(vu, 2)}", choice_amt, "Vuong (1989): positive favours the first model"),
        ("Can a zero come from either decision?", "independent double hurdle", "allowed", "zeros from non-participation or a corner amount (Cragg 1971)"),
        ("Are the two decisions correlated?", f"LR rho = 0: {N.pv(float(stats.chi2.sf(max(LRr, 0), 1)))}" if not degen else "double hurdle degenerate",
         ("yes" if stats.chi2.sf(max(LRr, 0), 1) < 0.05 else "no") if not degen else "not identified",
         ("dependent double hurdle (Jones 1992)" if stats.chi2.sf(max(LRr, 0), 1) < 0.05 else "independent hurdles suffice") if not degen else
         "the participation index diverges: every unit clears the first hurdle and the double hurdle collapses to a tobit; use the Cragg hurdles")])))
    ics = []
    for lab, ll_, k_ in (("Tobit", ll_t, kt), ("Truncated-normal hurdle", ll_tn, ktn), ("Lognormal hurdle", ll_lh, klh), ("Independent double hurdle", ll_dh, kdh), ("Dependent double hurdle", ll_dd, kdd)):
        ics.append([lab, f(ll_, 2), k_, f(-2 * ll_ + 2 * k_, 2), f(-2 * ll_ + np.log(n) * k_, 2)])
    best = min(ics, key=lambda r: r[4])[0]
    tabs.append(N.stage(4, table("Fit of the five models", ["Model", "Log likelihood", "Parameters", "AIC", "BIC"], ics, f"Lowest BIC: {best}.")))
    crow = []
    kz = Z.shape[1]
    for i, nm in enumerate(["constant"] + zs):
        crow.append([f"participation: {nm}", "", f"{N.num(th_tn[i], 3)} ({N.num(np.sqrt(V_tn[i, i]), 3)})", f"{N.num(th_lh[i], 3)} ({N.num(np.sqrt(V_lh[i, i]), 3)})",
                     "diverged" if degen else f"{N.num(th_dd[i], 3)} ({N.num(np.sqrt(V_dd[i, i]), 3)})"])
    for i, nm in enumerate(["constant"] + xs):
        tix = (["constant"] + allv).index(nm)
        crow.append([f"amount: {nm}", f"{N.num(th_t[tix], 3)} ({N.num(np.sqrt(V_t[tix, tix]), 3)})", f"{N.num(th_tn[kz + i], 3)} ({N.num(np.sqrt(V_tn[kz + i, kz + i]), 3)})",
                     f"{N.num(th_lh[kz + i], 3)} ({N.num(np.sqrt(V_lh[kz + i, kz + i]), 3)})", f"{N.num(th_dd[kz + i], 3)} ({N.num(np.sqrt(V_dd[kz + i, kz + i]), 3)})"])
    crow.append(["sigma", N.num(np.exp(th_t[-1]), 3), N.num(np.exp(th_tn[-1]), 3), N.num(np.exp(th_lh[-1]), 3), N.num(np.exp(th_dd[-2]), 3)])
    crow.append(["rho", "", "", "", "not identified" if degen else f"{N.num(np.tanh(th_dd[-1]), 3)}"])
    tabs.append(N.stage(4, table("Coefficients (s.e.)", ["Parameter", "Tobit", "Truncated-normal hurdle", "Lognormal hurdle", "Dependent double hurdle"], crow,
                                 "The lognormal hurdle's amount coefficients are on log(y). Tobit has a single index on all regressors.")))
    # APEs
    models = {"tobit": (th_t, Z, XT), "tn": (th_tn, Z, X), "lh": (th_lh, Z, X), "ddh": (th_dd, Z, X)}
    ape = []
    for v_ in allv:
        r = [v_]
        for m_, (th_, Zm_, Xm_) in models.items():
            h = 1e-4 * max(1.0, float(np.std(d[v_])))
            Zp, Xp = Zm_.copy(), Xm_.copy()
            if v_ in zs:
                Zp[:, 1 + zs.index(v_)] += h
            if m_ == "tobit":
                Xp[:, 1 + allv.index(v_)] += h
            elif v_ in xs:
                Xp[:, 1 + xs.index(v_)] += h
            P0, E0, U0 = _dh_means(th_, Zm_, Xm_, m_); P1, E1, U1 = _dh_means(th_, Zp, Xp, m_)
            r.append(f"{N.num(np.mean(P1 - P0) / h, 4)} / {N.num(np.mean(U1 - U0) / h, 4)}")
        ape.append(r)
    tabs.append(N.stage(4, table(f"Average partial effects on Pr({yn} > 0) / E[{yn}]", ["Variable", "Tobit", "Truncated-normal hurdle", "Lognormal hurdle", "Dependent double hurdle"], ape,
                                 "Numerical derivatives averaged over the sample.")))
    # ---------------------------------------------------------------- stage 5
    diag = [N.vrow(f"Cragg LR: tobit against the truncated-normal hurdle ({dfc} df)", float(max(LRc, 0)), float(stats.chi2.sf(max(LRc, 0), dfc)), f(stats.chi2.ppf(0.95, dfc), 3),
                   "tobit rejected" if stats.chi2.sf(max(LRc, 0), dfc) < 0.05 else "tobit not rejected", "" if nested else "Nested only when both equations use the same regressors; here the tobit uses their union.", dist="chi2", df=[dfc]),
            N.vrow("Vuong test: truncated-normal against lognormal hurdle", vu, float(2 * stats.norm.sf(abs(vu))), "1.96", choice_amt, "", dist="z"),
            N.vrow("LR test of rho = 0 in the double hurdle", float(max(LRr, 0)), float(stats.chi2.sf(max(LRr, 0), 1)), "3.841", "dependent" if stats.chi2.sf(max(LRr, 0), 1) < 0.05 else "independent",
                   ("rho is weakly identified without an exclusion restriction (Smith 2002)." if set(zs) == set(xs) else "") if not degen else
                   "Not informative: the participation index diverged, so the double hurdle is a tobit in disguise.", dist="chi2", df=[1])]
    for lab, m_ in (("Tobit", "tobit"), ("Truncated-normal hurdle", "tn"), ("Dependent double hurdle", "ddh")):
        P_, _, _ = _dh_means(models[m_][0], models[m_][1], models[m_][2], m_)
        diag.append(N.vrow(f"Predicted share of zeros: {lab}", float(1 - P_.mean()), None, None, f"actual {N.pct(1 - pos.mean())}", ""))
    tabs.append(N.stage(5, N.vtable("Diagnostics", diag)))
    # ---------------------------------------------------------------- stage 6
    rob = []
    q99 = np.quantile(y[pos], 0.99)
    mt = y <= q99
    th_r, _, ll_r = _dh_fit(y[mt], Z[mt], X[mt], "tn", th_tn)
    rob.append(["Truncated-normal hurdle, top 1% of positive amounts dropped", f"{N.num(th_r[kz + 1], 4)}", f"first amount coefficient ({xs[0]})"])
    if len(xs) > 1:
        X2 = X[:, :-1]
        th_e, _, _ = _dh_fit(y, Z, X2, "tn", np.r_[th_tn[:kz], th_tn[kz:-2], th_tn[-1]])
        rob.append([f"Truncated-normal hurdle without {xs[-1]} in the amount equation", f"{N.num(th_e[kz + 1], 4)}", f"first amount coefficient ({xs[0]})"])
    ihs = np.arcsinh(y)
    th_i, _, _ = _dh_fit(ihs, Z, XT, "tobit", th_t)
    rob.append(["Tobit on the inverse hyperbolic sine of the outcome", f"{N.num(th_i[1], 4)}", f"coefficient on {allv[0]}"])
    tabs.append(N.stage(6, table("Robustness", ["Variant", "Estimate", "Note"], rob)))
    # ---------------------------------------------------------------- stage 7: decomposition of the effect of the first regressor
    v0 = allv[0]
    dec_rows = []
    for lab, m_ in (("Truncated-normal hurdle", "tn"), ("Dependent double hurdle", "ddh")):
        th_, Zm_, Xm_ = models[m_]
        h = 1e-4 * max(1.0, float(np.std(d[v0])))
        Zp, Xp = Zm_.copy(), Xm_.copy()
        if v0 in zs:
            Zp[:, 1 + zs.index(v0)] += h
        if v0 in xs:
            Xp[:, 1 + xs.index(v0)] += h
        P0, E0, U0 = _dh_means(th_, Zm_, Xm_, m_); P1, E1, U1 = _dh_means(th_, Zp, Xp, m_)
        part = float(np.mean((P1 - P0) / h * E0)); amt = float(np.mean(P0 * (E1 - E0) / h)); tot = float(np.mean((U1 - U0) / h))
        dec_rows.append([lab, f(tot, 4), f(part, 4), N.pct(part / tot) if tot else "", f(amt, 4), N.pct(amt / tot) if tot else ""])
    tabs.append(N.stage(7, table(f"Where does the effect of {v0} on E[{yn}] come from?", ["Model", "Total", "Participation part", "Share", "Amount part", "Share"], dec_rows,
                                 "dE[y]/dx = dP/dx * E[y | y > 0] + P * dE[y | y > 0]/dx (a McDonald-Moffitt split for hurdle models).")))
    P_, E_, _ = _dh_means(th_tn, Z, X, "tn")
    charts.append(chart(f"Observed and predicted distribution of positive {yn}", [N.num(v, 2) for v in np.quantile(y[pos], np.linspace(0.1, 0.9, 9))],
                        [("observed quantiles", list(np.quantile(y[pos], np.linspace(0.1, 0.9, 9))))], "decile of the positive amounts", yn, kind="bar"))
    charts.append(chart("Information criteria", [r[0] for r in ics], [("BIC", [float(r[4]) for r in ics])], "", "BIC", kind="bar"))
    # ---------------------------------------------------------------- stage 8
    method = (f"We model {yn}, which is zero for {N.pct(1 - pos.mean())} of units, with a tobit and with hurdle models that separate participation from the amount: Cragg's (1971) truncated-normal and "
              f"lognormal hurdles and the independent and dependent double hurdles (Jones 1989, 1992). We test the tobit restriction with Cragg's likelihood-ratio test, choose the amount distribution "
              f"with Vuong's (1989) test and test the correlation of the two hurdles.")
    results = (f"The tobit is {'rejected' if stats.chi2.sf(max(LRc, 0), dfc) < 0.05 else 'not rejected'} against the truncated-normal hurdle (LR {N.num(LRc, 1)}, {N.pv(float(stats.chi2.sf(max(LRc, 0), dfc)))}). "
               f"Vuong's statistic is {N.num(vu, 2)}" + (f" and the hurdle correlation is {N.num(np.tanh(th_dd[-1]), 2)} ({N.pv(float(stats.chi2.sf(max(LRr, 0), 1)))})" if not degen else
               "; the double-hurdle models collapse to a tobit because their participation index diverges") + f". The model with the lowest BIC is the {best.lower()}.")
    limits = ("All models assume normal errors on their scale and homoskedasticity; the correlation of the hurdles is weakly identified unless one equation has a variable the other lacks. Average partial "
              "effects use numerical derivatives.")
    referee = [("Why not a tobit?", "Stage 3 Cragg test."), ("Why this amount distribution?", "Stage 3 Vuong test and Stage 4 information criteria."),
               ("Is the double hurdle identified?", "Stage 5 rho test and the exclusion restriction."), ("Which decision does income move?", "Stage 7 split.")]
    exhibits = [("Table 1", "Zeros and normality", "Stage 2"), ("Table 2", "Fit of five models", "Stage 4"), ("Table 3", "Coefficients", "Stage 4"), ("Table 4", "Average partial effects", "Stage 4"),
                ("Table 5", "Participation and amount split", "Stage 7")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("dhurdle", spec, seed)
    summary = [stat("Units", n), stat("Zero share", float(1 - pos.mean()), 3), stat("Cragg LR", float(max(LRc, 0)), 3), stat("Vuong z", vu, 3)] + ([] if degen else [stat("rho", float(np.tanh(th_dd[-1])), 3)])
    notes = ["Nine stages: design, zeros and normality, model tree (Cragg, Vuong, rho), five models with partial effects, diagnostics, robustness, participation-amount split, paper kit, reproducibility.",
             "References: Cragg (1971), Econometrica 39, 829-844; Jones (1989), Journal of Applied Econometrics 4, 23-39; Jones (1992), Bulletin of Economic Research 44, 67-74; Smith (2002), in Ullah, Wan and "
             "Chaturvedi (eds.), Handbook of Applied Econometrics and Statistical Inference, 535-552; Vuong (1989), Econometrica 57, 307-333; Wooldridge (2010), Econometric Analysis of Cross Section and Panel Data, ch. 17; Croissant, Carlevaro and Hoareau (2016), mhurdle vignette."]
    return result("dhurdle", f"Double-hurdle models for {yn}", n, summary, tabs, charts, notes)


# ==================================================================================================== 40 inequality and poverty
def _wq(x, w, q):
    o = np.argsort(x); cw = np.cumsum(w[o]) / w.sum()
    return float(np.interp(q, cw, x[o]))


def _gini(x, w):
    o = np.argsort(x); x, w = x[o], w[o]
    cw = np.cumsum(w); W = cw[-1]
    cx = np.cumsum(w * x); X = cx[-1]
    # area under the Lorenz curve by trapezoids
    L = np.r_[0, cx / X]; P = np.r_[0, cw / W]
    return float(1 - np.sum((P[1:] - P[:-1]) * (L[1:] + L[:-1])))


def _ge(x, w, a):
    m = np.average(x, weights=w)
    r = x / m
    if a == 0:
        return float(-np.average(np.log(r), weights=w))
    if a == 1:
        return float(np.average(r * np.log(r), weights=w))
    return float(np.average(r ** a - 1, weights=w) / (a * (a - 1)))


def _atk(x, w, e):
    m = np.average(x, weights=w)
    if e == 1:
        return float(1 - np.exp(np.average(np.log(x), weights=w)) / m)
    return float(1 - np.average(x ** (1 - e), weights=w) ** (1 / (1 - e)) / m)


def _share(x, w, lo, hi):
    o = np.argsort(x); x, w = x[o], w[o]
    cw = np.cumsum(w) / w.sum(); tot = np.sum(w * x)
    def cum(p):
        k = np.searchsorted(cw, p)
        prev = cw[k - 1] if k > 0 else 0.0
        part = (p - prev) * w.sum() * x[min(k, len(x) - 1)]
        return (np.sum(w[:k] * x[:k]) + part) / tot
    return float(cum(hi) - cum(lo))


def _fgt(x, w, z, a):
    g = np.maximum(0, (z - x) / z)
    return float(np.average((x < z) * g ** a, weights=w)) if a > 0 else float(np.average(x < z, weights=w))


def _ineq_all(x, w, z):
    return dict(mean=float(np.average(x, weights=w)), median=_wq(x, w, 0.5), gini=_gini(x, w), theil=_ge(x, w, 1), mld=_ge(x, w, 0), ge2=_ge(x, w, 2),
                atk05=_atk(x, w, 0.5), atk1=_atk(x, w, 1), atk2=_atk(x, w, 2), p90p10=_wq(x, w, 0.9) / _wq(x, w, 0.1), top10=_share(x, w, 0.9, 1.0),
                palma=_share(x, w, 0.9, 1.0) / _share(x, w, 0.0, 0.4), fgt0=_fgt(x, w, z, 0), fgt1=_fgt(x, w, z, 1), fgt2=_fgt(x, w, z, 2),
                watts=float(np.average((x < z) * np.log(z / np.minimum(x, z)), weights=w)))


_IN_LAB = dict(mean="Mean", median="Median", gini="Gini", theil="Theil T (GE(1))", mld="Mean log deviation (GE(0))", ge2="GE(2), half the squared CV", atk05="Atkinson, e = 0.5",
               atk1="Atkinson, e = 1", atk2="Atkinson, e = 2", p90p10="P90/P10", top10="Top 10% share", palma="Palma ratio (top 10% / bottom 40%)", fgt0="Poverty headcount FGT(0)",
               fgt1="Poverty gap FGT(1)", fgt2="Squared poverty gap FGT(2)", watts="Watts index")


def _lorenz(x, w, ps):
    return np.array([_share(x, w, 0.0, p) for p in ps])


def inequality(df, spec):
    yn = need(spec, "income", "household income")
    sn = spec.get("size") or ""
    gn = spec.get("group") or ""
    rn = spec.get("region") or ""
    theta = float(spec.get("theta", 1) or 0) if sn else 0.0
    line = str(spec.get("line", "0.6"))
    B = int(spec.get("boot", 200) or 200)
    seed = N.seed_of(spec, 1984)
    rng = np.random.default_rng(seed)
    cols = [c_ for c_ in [yn, sn, gn, rn] if c_]
    distinct([yn], [c_ for c_ in [sn, gn, rn] if c_])
    d = df[cols].copy()
    d[yn] = pd.to_numeric(d[yn], errors="coerce")
    if sn:
        d[sn] = pd.to_numeric(d[sn], errors="coerce")
    d = d.dropna()
    nonpos = int((d[yn] <= 0).sum())
    d = d[d[yn] > 0].reset_index(drop=True)
    hs = d[sn].to_numpy(float) if sn else np.ones(len(d))
    x = d[yn].to_numpy(float) / hs ** theta
    w = hs.copy() if (sn and str(spec.get("person_weights", "yes")) == "yes") else np.ones(len(d))
    n = len(x)
    rel = float(line) if float(line) < 5 else None
    z = rel * _wq(x, w, 0.5) if rel is not None else float(line)
    zlab = f"{N.pct(rel, 0)} of the median ({N.num(z, 0)})" if rel is not None else f"{N.num(z, 0)}"
    welfare = f"{yn} per person" if theta == 1 else (f"{yn} per adult equivalent (size^{N.num(theta, 2)})" if theta else yn)
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"How unequal is {welfare}, how much poverty is there, and which groups account for them?",
        [("Design", f"{n} households" + (f", {int(hs.sum())} people" if sn else "") + (f"; {nonpos} non-positive incomes dropped" if nonpos else ""), "Survey micro data."),
         ("Welfare measure", welfare, "Per-person income treats every member alike; an equivalence scale with exponent below 1 allows economies of scale (Buhmann et al. 1988)."),
         ("Weights", "persons (household size)" if sn and str(spec.get('person_weights', 'yes')) == 'yes' else "households", "With person weights the measures describe people, not households."),
         ("Poverty line", zlab, "A relative line moves with the median; an absolute line keeps purchasing power fixed."),
         ("Groups", ", ".join(c_ for c_ in [gn, rn] if c_) or "none", "Decomposable measures (GE, FGT) split inequality and poverty by group (Shorrocks 1980; Foster, Greer and Thorbecke 1984).")])))
    # ---------------------------------------------------------------- stage 2
    sk = float(stats.skew(x)); lx = np.log(x)
    sw_ = stats.shapiro(lx[:5000]) if n >= 3 else (np.nan, np.nan)
    top1 = _share(x, w, 0.99, 1.0)
    pre = [N.vrow(f"Skewness of {welfare}", sk, None, None, "right-skewed" if sk > 1 else "", "Typical of incomes: report medians and shares, not only means."),
           N.vrow("Normality of log welfare (Shapiro-Wilk)", float(sw_[0]), float(sw_[1]), None, "lognormal" if sw_[1] >= 0.05 else "not lognormal",
                  "Inequality is measured non-parametrically, so this only tells how well a lognormal summary would do."),
           N.vrow("Share of the top 1%", top1, None, None, N.pct(top1), "A few very rich households move the Theil index and GE(2) much more than the Gini; Stage 6 trims them.")]
    if gn:
        gv = d[gn].astype(str).to_numpy()
        for g_ in sorted(set(gv)):
            ng_ = int((gv == g_).sum())
            pre.append(N.vrow(f"Sample size, {gn} = {g_}", f"{ng_}", None, None, "small" if ng_ < 100 else "", "Group estimates will be noisy." if ng_ < 100 else "Enough households for group estimates."))
    tabs.append(N.stage(2, N.vtable("Pre-estimation checks", pre)))
    # ---------------------------------------------------------------- stage 3
    tabs.append(N.stage(3, N.tree_table([
        ("Summary of inequality?", "", "Gini plus a family of GE and Atkinson indices", "different measures weight different parts of the distribution"),
        ("Decompose by group?", ", ".join(c_ for c_ in [gn, rn] if c_) or "no groups", "GE indices" if gn or rn else "not needed", "Theil T and MLD split exactly into within and between parts; the Gini does not"),
        ("Poverty?", zlab, "FGT family", "headcount, depth and severity; FGT is additively decomposable"),
        ("Robust ranking of groups?", "Lorenz and poverty-incidence curves", "dominance tests", "a ranking that holds for every measure in a class, not just one index"),
        ("Inference", "survey without design information", "bootstrap", f"{B} household resamples")])))
    # ---------------------------------------------------------------- stage 4
    base = _ineq_all(x, w, z)
    bt = []
    for _ in range(B):
        ix = rng.integers(0, n, n)
        zb = rel * _wq(x[ix], w[ix], 0.5) if rel is not None else z
        bt.append(_ineq_all(x[ix], w[ix], zb))
    se = {k: float(np.std([b_[k] for b_ in bt], ddof=1)) for k in base}
    groups = {}
    if gn:
        gv = d[gn].astype(str).to_numpy()
        for g_ in sorted(set(gv)):
            m_ = gv == g_
            groups[g_] = _ineq_all(x[m_], w[m_], z)
    rows = [[_IN_LAB[k], f(base[k], 4), f(se[k], 4)] + [f(groups[g_][k], 4) for g_ in groups] for k in base]
    tabs.append(N.stage(4, table(f"Inequality and poverty of {welfare}", ["Measure", "All", "Bootstrap s.e."] + [f"{gn} = {g_}" for g_ in groups], rows,
                                 f"Poverty line {zlab}, the same for all groups. Weighted by " + ("persons." if (sn and str(spec.get('person_weights', 'yes')) == 'yes') else "households."))))
    # ---------------------------------------------------------------- stage 5: dominance tests
    ps = np.linspace(0.1, 0.9, 9)
    diag = []
    if gn and len(groups) == 2:
        g1, g2 = list(groups)
        m1, m2 = gv == g1, gv == g2
        L1, L2 = _lorenz(x[m1], w[m1], ps), _lorenz(x[m2], w[m2], ps)
        lb = []
        zs_ = np.linspace(0.5, 1.5, 11) * z
        H1 = np.array([_fgt(x[m1], w[m1], zz, 0) for zz in zs_]); H2 = np.array([_fgt(x[m2], w[m2], zz, 0) for zz in zs_])
        hb = []
        for _ in range(B):
            i1 = rng.choice(np.where(m1)[0], m1.sum()); i2 = rng.choice(np.where(m2)[0], m2.sum())
            lb.append(_lorenz(x[i1], w[i1], ps) - _lorenz(x[i2], w[i2], ps))
            hb.append(np.array([_fgt(x[i1], w[i1], zz, 0) for zz in zs_]) - np.array([_fgt(x[i2], w[i2], zz, 0) for zz in zs_]))
        lse = np.std(np.array(lb), axis=0, ddof=1); hse = np.std(np.array(hb), axis=0, ddof=1)
        tL = (L1 - L2) / np.where(lse > 0, lse, np.inf); tH = (H1 - H2) / np.where(hse > 0, hse, np.inf)
        cvL = float(stats.norm.ppf(1 - (1 - 0.95 ** (1 / len(ps))) / 2))     # Sidak-adjusted two-sided 5% critical value
        cvH = float(stats.norm.ppf(1 - (1 - 0.95 ** (1 / len(zs_))) / 2))

        def verdict(t_, a, b, cvm):
            if np.all(t_ > -cvm) and np.any(t_ > cvm):
                return f"{a} dominates"
            if np.all(t_ < cvm) and np.any(t_ < -cvm):
                return f"{b} dominates"
            if np.any(t_ > cvm) and np.any(t_ < -cvm):
                return "curves cross"
            return "no significant difference"
        vL = verdict(tL, f"{gn} = {g1} (less unequal)", f"{gn} = {g2} (less unequal)", cvL)
        vH = verdict(-tH, f"{gn} = {g1} (less poverty)", f"{gn} = {g2} (less poverty)", cvH)
        diag.append(N.vrow(f"Lorenz dominance, {gn} = {g1} against {g2} (max |t| over 9 deciles)", float(np.max(np.abs(tL))), None, f"{N.num(cvL, 3)} (Sidak)", vL,
                           "A Lorenz-dominant distribution is less unequal by every inequality measure that respects transfers from rich to poor (Atkinson 1970)."))
        diag.append(N.vrow(f"Poverty dominance, lines from 50% to 150% of z (max |t| over {len(zs_)} lines)", float(np.max(np.abs(tH))), None, f"{N.num(cvH, 3)} (Sidak)", vH,
                           "First-order dominance of headcounts over a range of lines ranks poverty for every line in the range (Atkinson 1987; Foster and Shorrocks 1988)."))
        charts.append(chart(f"Lorenz curves by {gn}", [N.num(p, 1) for p in np.r_[0, ps, 1]], [(f"{gn} = {g1}", list(np.r_[0, L1, 1])), (f"{gn} = {g2}", list(np.r_[0, L2, 1])),
                            ("equality", list(np.r_[0, ps, 1]))], "population share", "income share"))
        charts.append(chart(f"Poverty incidence curves by {gn}", [N.num(v, 0) for v in zs_], [(f"{gn} = {g1}", list(H1)), (f"{gn} = {g2}", list(H2))], "poverty line", "headcount"))

    diag.append(N.vrow("Gini against Theil T: do they rank the groups the same way?", "", None, None,
                       "same ranking" if not groups or (np.sign(np.diff([groups[g_]['gini'] for g_ in groups])) == np.sign(np.diff([groups[g_]['theil'] for g_ in groups]))).all() else "rankings differ",
                       "Different measures weight different parts of the distribution."))
    tabs.append(N.stage(5, N.vtable("Dominance and consistency checks", diag, "Critical values adjust for testing several ordinates at once (Sidak), in the spirit of the multiple-comparison rule of Bishop, Formby and Thistle (1992); bootstrap standard errors resample within groups.")))
    # ---------------------------------------------------------------- stage 6
    rob = [["Baseline", f(base["gini"], 4), f(base["theil"], 4), f(base["fgt0"], 4)]]
    if sn:
        for th2 in (0.5, 0.0):
            x2 = d[yn].to_numpy(float) / hs ** th2
            z2 = rel * _wq(x2, w, 0.5) if rel is not None else z
            r2 = _ineq_all(x2, w, z2)
            rob.append([f"Equivalence exponent {N.num(th2, 1)}" + (" (household income)" if th2 == 0 else ""), f(r2["gini"], 4), f(r2["theil"], 4), f(r2["fgt0"], 4)])
        r3 = _ineq_all(x, np.ones(n), rel * _wq(x, np.ones(n), 0.5) if rel is not None else z)
        rob.append(["Household weights instead of person weights", f(r3["gini"], 4), f(r3["theil"], 4), f(r3["fgt0"], 4)])
    for zf in (0.5, 0.7) if rel is not None else (0.8, 1.2):
        zz = (zf * _wq(x, w, 0.5)) if rel is not None else zf * z
        rob.append([f"Poverty line {N.pct(zf, 0)} of the median" if rel is not None else f"Poverty line x {zf}", f(base["gini"], 4), f(base["theil"], 4), f(_fgt(x, w, zz, 0), 4)])
    q99 = _wq(x, w, 0.99)
    mt = x <= q99
    r4 = _ineq_all(x[mt], w[mt], z)
    rob.append(["Top 1% removed", f(r4["gini"], 4), f(r4["theil"], 4), f(r4["fgt0"], 4)])
    tabs.append(N.stage(6, table("Robustness", ["Variant", "Gini", "Theil T", "Headcount"], rob)))
    # ---------------------------------------------------------------- stage 7: decompositions
    drows = []
    for gcol in [c_ for c_ in [gn, rn] if c_]:
        gv2 = d[gcol].astype(str).to_numpy()
        for a, lab in ((1, "Theil T"), (0, "MLD")):
            tot = _ge(x, w, a)
            mu = np.average(x, weights=w)
            within, between_x = 0.0, np.zeros(n)
            for g_ in sorted(set(gv2)):
                m_ = gv2 == g_
                sh_w = w[m_].sum() / w.sum(); mg = np.average(x[m_], weights=w[m_])
                within += (sh_w * mg / mu if a == 1 else sh_w) * _ge(x[m_], w[m_], a)
                between_x[m_] = mg
            btw = _ge(between_x, w, a)
            drows.append([gcol, lab, f(tot, 4), f(within, 4), f(btw, 4), N.pct(btw / tot)])
    if drows:
        tabs.append(N.stage(7, table("Within- and between-group inequality", ["Grouping", "Index", "Total", "Within", "Between", "Between share"], drows,
                                     "Exact additive decomposition of the generalized entropy indices (Shorrocks 1980).")))
    prow = []
    for gcol in [c_ for c_ in [gn, rn] if c_]:
        gv2 = d[gcol].astype(str).to_numpy()
        for g_ in sorted(set(gv2)):
            m_ = gv2 == g_
            ps_ = w[m_].sum() / w.sum()
            f0, f1 = _fgt(x[m_], w[m_], z, 0), _fgt(x[m_], w[m_], z, 1)
            prow.append([f"{gcol} = {g_}", N.pct(ps_), f(f0, 4), N.pct(ps_ * f0 / base["fgt0"]) if base["fgt0"] else "", f(f1, 4), N.pct(ps_ * f1 / base["fgt1"]) if base["fgt1"] else ""])
    if prow:
        tabs.append(N.stage(7, table("Who are the poor? FGT subgroup decomposition", ["Group", "Population share", "Headcount", "Share of the poor", "Poverty gap", "Share of the gap"], prow)))
    # ---------------------------------------------------------------- stage 8
    method = (f"We measure inequality and poverty of {welfare} with the Gini coefficient, the generalized entropy family and Atkinson indices, and poverty with the Foster-Greer-Thorbecke family and the "
              f"Watts index at a line of {zlab}. Standard errors come from {B} bootstrap resamples of households. We decompose GE inequality into within- and between-group parts (Shorrocks 1980), "
              f"decompose poverty by subgroup, and test Lorenz and poverty dominance between groups.")
    gtxt = "; ".join(f"{gn} = {g_}: Gini {N.num(groups[g_]['gini'], 3)}, headcount {N.pct(groups[g_]['fgt0'])}" for g_ in groups) if groups else ""
    results = (f"The Gini is {N.num(base['gini'], 3)} (s.e. {N.num(se['gini'], 3)}) and the top 10% hold {N.pct(base['top10'])} of income. {N.pct(base['fgt0'])} of people are below the poverty line, with a poverty gap of "
               f"{N.num(base['fgt1'], 3)}. " + (gtxt + "." if gtxt else "") + (f" Between-group differences account for {drows[0][5]} of the Theil index." if drows else ""))
    limits = ("The data carry no survey design (strata, clusters, sampling weights), so the bootstrap treats households as a simple random sample. Income is measured before any adjustment for prices "
              "across provinces; a relative line moves with the median.")
    referee = [("Is the welfare measure right?", "Stage 6 equivalence scales."), ("Do the results depend on the poverty line?", "Stage 5 poverty dominance and Stage 6 lines."),
               ("Do a few rich households drive the indices?", "Stage 6 top 1% removed."), ("Where is inequality: within or between groups?", "Stage 7 decomposition.")]
    exhibits = [("Table 1", "Inequality and poverty measures", "Stage 4"), ("Table 2", "Dominance tests", "Stage 5"), ("Table 3", "Within and between decomposition", "Stage 7"),
                ("Table 4", "Poverty by subgroup", "Stage 7"), ("Figure 1", "Lorenz curves", "Stage 5 chart"), ("Figure 2", "Poverty incidence curves", "Stage 5 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("inequality", spec, seed)
    summary = [stat("Households", n), stat("Gini", base["gini"], 4), stat("Theil T", base["theil"], 4), stat("Headcount", base["fgt0"], 4), stat("Poverty gap", base["fgt1"], 4), stat("Poverty line", z, 2)]
    notes = ["Nine stages: design, distribution checks, choice of measures, inequality and poverty with bootstrap errors, dominance tests, robustness to scales, weights and lines, decompositions, paper kit, reproducibility.",
             "References: Atkinson (1970), Journal of Economic Theory 2, 244-263; Shorrocks (1980), Econometrica 48, 613-625; Foster, Greer and Thorbecke (1984), Econometrica 52, 761-766; Atkinson (1987), "
             "Econometrica 55, 749-764; Foster and Shorrocks (1988), Econometrica 56, 173-177; Bishop, Formby and Thistle (1992), American Economic Review 82, 262-272; "
             "Cowell (2011), Measuring Inequality, 3rd ed., Oxford University Press."]
    return result("inequality", f"Inequality and poverty of {welfare}", n, summary, tabs, charts, notes)
