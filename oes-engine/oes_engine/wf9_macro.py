"""Nine-stage macro and monetary workflows (batch 2 of the 2026-12 workflow set).

nkpc            hybrid New Keynesian Phillips curve by GMM: instrument strength, weak-identification-robust sets, stability
"""
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats

from . import wf_core as W
from . import wf9 as N
from .core import OESError, as_list, chart, distinct, f, int_option, need, result, stat, table
from .timeseries import _series_frame
from .wf9_ts import _hac_ols


# ---------------------------------------------------------------------------------------------------- GMM tools
def _nw(U, L):
    """Newey-West long-run covariance of the rows of U (T x m)."""
    T = len(U)
    U = U - U.mean(0)
    S = U.T @ U / T
    for j in range(1, L + 1):
        G = U[j:].T @ U[:-j] / T
        S += (1 - j / (L + 1)) * (G + G.T)
    return S


def _gmm(y, X, Z, L=4, steps=2, W0=None):
    """Linear GMM: first step 2SLS (or W0), second step with a Newey-West weight. Returns b, se, J, p(J), V, residuals."""
    T = len(y)
    Wm = np.linalg.pinv(Z.T @ Z / T) if W0 is None else W0
    ZX, Zy = Z.T @ X / T, Z.T @ y / T
    b = np.linalg.solve(ZX.T @ Wm @ ZX, ZX.T @ Wm @ Zy)
    for _ in range(steps - 1):
        u = y - X @ b
        S = _nw(Z * u[:, None], L)
        Wm = np.linalg.pinv(S)
        b = np.linalg.solve(ZX.T @ Wm @ ZX, ZX.T @ Wm @ Zy)
    u = y - X @ b
    S = _nw(Z * u[:, None], L)
    Wf = np.linalg.pinv(S)
    V = np.linalg.pinv(ZX.T @ Wf @ ZX) / T
    gbar = Z.T @ u / T
    J = float(T * gbar @ Wf @ gbar)
    df = Z.shape[1] - X.shape[1]
    return b, np.sqrt(np.diag(V)), J, (float(stats.chi2.sf(J, df)) if df > 0 else None), V, u


def _cue(y, X, Z, L, b0):
    """Continuously updated GMM (Hansen, Heaton and Yaron 1996)."""
    T = len(y)

    def obj(b):
        u = y - X @ b
        g = Z * u[:, None]
        S = _nw(g, L)
        gb = g.mean(0)
        return float(T * gb @ np.linalg.pinv(S) @ gb)
    r = optimize.minimize(obj, b0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-7, fatol=1e-9))
    b = r.x
    u = y - X @ b
    S = _nw(Z * u[:, None], L)
    ZX = Z.T @ X / T
    V = np.linalg.pinv(ZX.T @ np.linalg.pinv(S) @ ZX) / T
    return b, np.sqrt(np.diag(V)), r.fun


def _first_stage(xe, Z, Zex, L):
    """Partial F of the excluded instruments for one endogenous regressor (HAC Wald / q)."""
    b, se, e, V = _hac_ols(xe, Z, L)
    idx = [i for i in range(Z.shape[1]) if i not in Zex]
    w, p = W.hac_wald(b[idx], V[np.ix_(idx, idx)], np.eye(len(idx)))
    r2 = 1 - np.var(e) / np.var(xe)
    return w / len(idx), p, r2


def _sw_f(Xen, Z, Zex, L):
    """Sanderson-Windmeijer conditional first-stage F for each endogenous regressor (residualise on the others' fitted values)."""
    out = []
    P = Z @ np.linalg.pinv(Z)
    for j in range(Xen.shape[1]):
        others = [k for k in range(Xen.shape[1]) if k != j]
        if not others:
            out.append(_first_stage(Xen[:, j], Z, Zex, L)[0]); continue
        fo = P @ Xen[:, others]
        bj = np.linalg.lstsq(fo, Xen[:, j], rcond=None)[0]
        resid = Xen[:, j] - Xen[:, others] @ bj
        out.append(_first_stage(resid, Z, Zex, L)[0] * len(Zex and [1]) if False else _first_stage(resid, Z, Zex, L)[0])
    return out


def _ar_test(y, X_en, X_ex, Z, b_en, L):
    """Anderson-Rubin (HAC) test of H0: coefficients of the endogenous regressors = b_en."""
    yt = y - X_en @ b_en
    Zf = np.column_stack([X_ex, Z])
    b, se, e, V = _hac_ols(yt, Zf, L)
    idx = list(range(X_ex.shape[1], Zf.shape[1]))
    w, p = W.hac_wald(b[idx], V[np.ix_(idx, idx)], np.eye(len(idx)))
    return w, p


def _lags(x, k):
    out = np.full(len(x), np.nan)
    out[k:] = x[:-k] if k else x
    return out


# ==================================================================================================== 11 hybrid NKPC
def nkpc(df, spec):
    yname = need(spec, "inflation", "inflation (annualised, %)")
    sname = need(spec, "driver", "driving variable (labour share or output gap)")
    extra = as_list(spec.get("instruments"))
    alt = as_list(spec.get("alt_drivers"))
    distinct([yname], [sname], extra, alt)
    d, labels = _series_frame(df, spec, list(dict.fromkeys([yname, sname] + extra + alt)))
    T0 = len(d)
    nl = int_option(spec, "lags", 4, 1, 8, "Instrument lags")
    L = int_option(spec, "hac", 4, 0, 12, "Newey-West lags")
    split = str(spec.get("break_date", "") or "")
    detr = str(spec.get("detrend", "auto"))
    if T0 < 80:
        raise OESError("The NKPC workflow needs at least 80 quarters.")
    pi = d[yname].to_numpy(float)
    s_raw = d[sname].to_numpy(float)
    tt = np.arange(T0, dtype=float)
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    freq, ppy = N.frequency_of(labels)
    tabs.append(N.stage(1, N.ts_design(
        f"How strongly does {yname} respond to {sname} (the slope of the Phillips curve), how forward-looking is it, and is the slope stable?",
        labels, T0, 3 + len(extra), 120,
        extra=[("Model", f"{yname}(t) = gamma_f E[{yname}(t+1)] + gamma_b {yname}(t-1) + lambda {sname}(t) + e(t)", "Gali and Gertler (1999) hybrid form; E[pi(t+1)] is replaced by realised pi(t+1) and instrumented."),
               ("Instruments", f"{nl} lags of {yname}, {sname}" + (", " + ", ".join(extra) if extra else ""), "Variables dated t-1 and earlier are valid under rational expectations; their strength is tested in Stage 2."),
               ("Standard errors", f"Newey-West with {L} lags", "The expectational error makes the residual MA(1), so HAC weights are needed.")])))
    # ---------------------------------------------------------------- stage 2
    from statsmodels.tsa.stattools import adfuller, kpss
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a_pi, a_s = adfuller(pi, autolag="AIC"), adfuller(s_raw, autolag="AIC")
        a_st = adfuller(s_raw, regression="ct", autolag="AIC")
        k_s = kpss(s_raw, regression="c", nlags="auto")
    trend_needed = (a_s[1] >= 0.05 and a_st[1] < 0.10) or (k_s[1] < 0.05 and a_st[1] < a_s[1])
    use_detr = trend_needed if detr == "auto" else detr == "yes"
    s = s_raw - np.polyval(np.polyfit(tt, s_raw, 1), tt) if use_detr else s_raw - s_raw.mean()

    def build(drv, nlag, ex_names, sl=None):
        cols = {"pi": pi, "pi_f": np.r_[pi[1:], np.nan], "pi_b": _lags(pi, 1), "s": drv}
        Zc = [np.ones(T0)]
        for k in range(1, nlag + 1):
            Zc += [_lags(pi, k), _lags(drv, k)]
            for e_ in ex_names:
                Zc.append(_lags(d[e_].to_numpy(float), k))
        Zm = np.column_stack(Zc)
        M = np.column_stack([cols["pi"], cols["pi_f"], cols["pi_b"], cols["s"], Zm])
        ok = ~np.isnan(M).any(1)
        if sl is not None:
            ok &= sl
        y_ = cols["pi"][ok]
        X_ = np.column_stack([np.ones(ok.sum()), cols["pi_f"][ok], cols["pi_b"][ok], cols["s"][ok]])
        return y_, X_, Zm[ok], ok
    y, X, Z, ok = build(s, nl, extra)
    # Z includes the constant and pi(t-1) (which is a regressor): exogenous columns are constant (0) and pi lag 1 (1)
    Zex = [0, 1]
    T = len(y)
    f_pf, p_pf, r2_pf = _first_stage(X[:, 1], Z, Zex, L)
    f_s, p_s, r2_s = _first_stage(X[:, 3], Z, Zex, L)
    sw = _sw_f(X[:, [1, 3]], Z, Zex, L)
    b_ols, se_ols, e_ols, _ = _hac_ols(y, X, L)
    b2, se2, J, pJ, V2, u2 = _gmm(y, X, Z, L)
    # Durbin-Wu-Hausman style: difference of OLS and GMM on lambda and gamma_f
    dv = (b2 - b_ols)[[1, 3]]
    Vd = V2[np.ix_([1, 3], [1, 3])]
    try:
        dwh = float(dv @ np.linalg.pinv(Vd) @ dv); p_dwh = float(stats.chi2.sf(dwh, 2))
    except Exception:
        dwh, p_dwh = None, None
    path, up, cross = W.cusum(e_ols, X)
    weak = min(sw) < 10
    pre = [N.vrow(f"ADF on {yname}", float(a_pi[0]), float(a_pi[1]), f(a_pi[4]["5%"], 3), "stationary" if a_pi[1] < 0.05 else "persistent (unit root not rejected)",
                  "Standard GMM asymptotics apply." if a_pi[1] < 0.05 else "Persistent inflation: the backward term will be large; weak-identification-robust sets matter more."),
           N.vrow(f"ADF on {sname} (constant)", float(a_s[0]), float(a_s[1]), f(a_s[4]["5%"], 3), "stationary" if a_s[1] < 0.05 else "unit root not rejected",
                  "Use it in deviations from its mean." if a_s[1] < 0.05 else "Check for a trend (next row)."),
           N.vrow(f"ADF on {sname} (constant and trend)", float(a_st[0]), float(a_st[1]), f(a_st[4]["5%"], 3), "trend-stationary" if a_st[1] < 0.05 else "unit root not rejected",
                  "Remove a linear trend before estimation." if use_detr else "Deviations from the mean are used."),
           N.vrow(f"First stage of {yname}(t+1): partial F of the excluded instruments (HAC)", f_pf, p_pf, "10 (rule of thumb)", "strong" if f_pf >= 10 else "weak",
                  "Point estimates and t tests are reliable for gamma_f." if f_pf >= 10 else "Weak: rely on the Anderson-Rubin set in Stage 6."),
           N.vrow(f"First stage of {sname}: partial F (HAC)", f_s, p_s, "10 (rule of thumb)", "strong" if f_s >= 10 else "weak", "Reliable for lambda." if f_s >= 10 else "Weak: rely on the Anderson-Rubin set."),
           N.vrow("Sanderson-Windmeijer conditional F (pi(t+1), driver)", f"{N.num(sw[0], 2)}, {N.num(sw[1], 2)}", None, "10", "both strong" if not weak else "at least one weak",
                  "Two-step GMM is the estimator." if not weak else "Weak identification of one of the two: Stage 3 adds CUE (less biased with weak instruments) and robust sets."),
           N.vrow("Hansen J of over-identifying restrictions", J, pJ, f(stats.chi2.ppf(0.95, Z.shape[1] - X.shape[1]), 3), "instruments valid" if pJ is None or pJ >= 0.05 else "rejected",
                  "Keep the instrument set." if pJ is None or pJ >= 0.05 else "Some instruments violate the orthogonality condition: use fewer lags (Stage 6).", dist="chi2", df=Z.shape[1] - X.shape[1]),
           N.vrow("Endogeneity: OLS against GMM (gamma_f, lambda)", dwh, p_dwh, f(stats.chi2.ppf(0.95, 2), 3), "OLS biased" if p_dwh is not None and p_dwh < 0.05 else "difference not significant",
                  "Use GMM." if p_dwh is not None and p_dwh < 0.05 else "OLS and GMM agree; GMM is still the consistent estimator.", dist="chi2", df=2),
           N.vrow("CUSUM of the OLS equation", float(np.max(np.abs(path) / up)), None, "1.000 (path / bound)", "unstable" if cross else "stable",
                  "Test the slope before and after the break (Stage 6)." if cross else "No instability detected.")]
    tabs.append(N.stage(2, W.descriptives(pd.DataFrame({yname: pi, f"{sname} (as used)": s}), [yname, f"{sname} (as used)"], labels)))
    tabs.append(N.stage(2, N.vtable("Pre-tests: persistence, instrument strength, validity, endogeneity, stability", pre,
                                    "First-stage F statistics are HAC Wald statistics divided by the number of excluded instruments; the rule of thumb of 10 is Staiger and Stock (1997).")))
    # ---------------------------------------------------------------- stage 3
    tabs.append(N.stage(3, N.tree_table([
        ("Is the driving variable trending?", f"ADF with trend p = {N.num(a_st[1], 3)}", "yes" if use_detr else "no", "detrended driver" if use_detr else "driver in deviations from its mean"),
        ("Is pi(t+1) endogenous?", f"OLS vs GMM {N.pv(p_dwh) if p_dwh is not None else 'n.a.'}", "treated as endogenous", "GMM with lagged instruments (expectational error is correlated with pi(t+1))"),
        ("Are the instruments strong?", f"conditional F {N.num(min(sw), 2)}", "yes" if not weak else "no", "two-step GMM" if not weak else "two-step GMM and CUE, with Anderson-Rubin sets as the inference"),
        ("Are the over-identifying restrictions accepted?", f"J {N.pv(pJ) if pJ is not None else 'n.a.'}", "yes" if pJ is None or pJ >= 0.05 else "no", "keep" if pJ is None or pJ >= 0.05 else "reduce the instrument set (Stage 6)"),
        ("Estimator", "", "two-step efficient GMM (Hansen 1982)" + ("; CUE as the weak-instrument check" if weak else ""), "OLS as the (biased) baseline")])))
    # ---------------------------------------------------------------- stage 4
    bc, sec, Jc = _cue(y, X, Z, L, b2)
    names = ["constant", f"gamma_f ({yname}(t+1))", f"gamma_b ({yname}(t-1))", f"lambda ({sname})"]
    rows = [[nm, f(b_ols[i], 4), f(se_ols[i], 4), f(b2[i], 4), f(se2[i], 4), f(bc[i], 4), f(sec[i], 4)] for i, nm in enumerate(names)]
    rows.append(["gamma_f + gamma_b", f(b_ols[1] + b_ols[2], 4), None, f(b2[1] + b2[2], 4), None, f(bc[1] + bc[2], 4), None])
    rows.append(["Hansen J (p-value)", None, None, f(pJ, 4) if pJ is not None else None, None, f(float(stats.chi2.sf(Jc, Z.shape[1] - X.shape[1])), 4), None])
    tabs.append(N.stage(4, table(f"Hybrid NKPC estimates ({T} quarters)", ["Parameter", "OLS", "HAC s.e.", "Two-step GMM", "s.e.", "CUE", "s.e."], rows,
                                 "OLS treats realised pi(t+1) as exogenous and is biased; GMM and CUE use the instruments. CUE is less biased than two-step GMM when instruments are weak (Stock, Wright and Yogo 2002).")))
    # ---------------------------------------------------------------- stage 5
    from statsmodels.stats.diagnostic import acorr_ljungbox
    rho1 = float(np.corrcoef(u2[1:], u2[:-1])[0, 1])
    rho2 = float(np.corrcoef(u2[2:], u2[:-2])[0, 1])
    lb = acorr_ljungbox(u2, lags=[2, 6], return_df=True)
    # sup-Wald test of a break in lambda (trimmed 15%)
    sw_stats = []
    for k in range(int(0.15 * T), int(0.85 * T)):
        Dk = (np.arange(T) >= k).astype(float)
        Xk = np.column_stack([X, X[:, 3] * Dk])
        Zk = np.column_stack([Z, Z[:, 1:] * Dk[:, None]])
        try:
            bk, sek, _, _, _, _ = _gmm(y, Xk, Zk, L, steps=1)
            sw_stats.append(((bk[-1] / sek[-1]) ** 2, k))
        except Exception:
            pass
    supw, kb = max(sw_stats) if sw_stats else (np.nan, 0)
    lab_ok = [labels[i] for i in np.flatnonzero(ok)]
    diag = [N.vrow("Residual autocorrelation at lag 1 and 2", f"{N.num(rho1, 3)}, {N.num(rho2, 3)}", None, "MA(1) allowed", "MA(1) pattern" if abs(rho2) < 0.2 else "higher-order correlation",
                   "Consistent with a one-period expectational error; HAC errors cover it." if abs(rho2) < 0.2 else "Correlation beyond lag 1 suggests omitted dynamics: add a second lag of inflation."),
            N.vrow("Ljung-Box of GMM residuals, 6 lags", float(lb["lb_stat"].iloc[1]), float(lb["lb_pvalue"].iloc[1]), f(stats.chi2.ppf(0.95, 6), 3), "autocorrelated" if lb["lb_pvalue"].iloc[1] < 0.05 else "no autocorrelation",
                   "Expected partly from the MA(1); see the row above." if lb["lb_pvalue"].iloc[1] < 0.05 else "Nothing to change.", dist="chi2", df=6),
            N.vrow("Sup-Wald test of a break in lambda (Andrews 1993, 15% trimming)", float(supw), None, "8.85 (Andrews 1993, one parameter, 5%)", f"largest at {lab_ok[kb]}" + ("; break" if supw > 8.85 else "; no break"),
                   "Report the slope before and after the break (Stage 6)." if supw > 8.85 else "The slope is stable.")]
    tabs.append(N.stage(5, N.vtable("Post-estimation diagnostics of the GMM equation", diag,
                                    "The 5% critical value of Andrews' sup-Wald test with one parameter and 15% trimming is 8.85 (Andrews 1993, Table 1; Andrews 2003 corrigendum).")))
    # ---------------------------------------------------------------- stage 6
    rob = []

    def addrow(lab, yy, XX, ZZ):
        try:
            bb, ss, JJ, pJJ, _, _ = _gmm(yy, XX, ZZ, L)
            rob.append([lab, len(yy), f(bb[1], 3), f(bb[2], 3), f(bb[3], 4), f(ss[3], 4), f(pJJ, 4) if pJJ is not None else None])
        except Exception as ex:
            rob.append([lab, len(yy), None, None, None, None, None])
    for k in sorted({2, 3, 6} - {nl}):
        yy, XX, ZZ, _ = build(s, k, extra)
        addrow(f"{k} instrument lags", yy, XX, ZZ)
    for a_ in alt:
        v = d[a_].to_numpy(float)
        v = v - v.mean()
        yy, XX, ZZ, _ = build(v, nl, extra)
        addrow(f"Driver: {a_}", yy, XX, ZZ)
    s_other = s_raw - s_raw.mean() if use_detr else s_raw - np.polyval(np.polyfit(tt, s_raw, 1), tt)
    yy, XX, ZZ, _ = build(s_other, nl, extra)
    addrow("Driver " + ("in deviations from its mean" if use_detr else "detrended"), yy, XX, ZZ)
    if split and split in labels:
        kk = labels.index(split)
        for lab, m_ in ((f"Before {split}", np.arange(T0) < kk), (f"From {split}", np.arange(T0) >= kk)):
            yy, XX, ZZ, _ = build(s, nl, extra, m_)
            addrow(lab, yy, XX, ZZ)
    else:
        h = T0 // 2
        for lab, m_ in ((f"First half (to {labels[h - 1]})", np.arange(T0) < h), (f"Second half (from {labels[h]})", np.arange(T0) >= h)):
            yy, XX, ZZ, _ = build(s, nl, extra, m_)
            addrow(lab, yy, XX, ZZ)
    # restricted gamma_f + gamma_b = 1: pi(t) - pi(t-1) = gamma_f (pi(t+1) - pi(t-1)) + lambda s
    yR = y - X[:, 2]
    XR = np.column_stack([X[:, 0], X[:, 1] - X[:, 2], X[:, 3]])
    bR, seR, JR, pJR, _, _ = _gmm(yR, XR, Z, L)
    rob.append(["Restricted gamma_f + gamma_b = 1", T, f(bR[1], 3), f(1 - bR[1], 3), f(bR[2], 4), f(seR[2], 4), f(pJR, 4) if pJR is not None else None])
    tabs.append(N.stage(6, table("Robustness of the slope", ["Variation", "N", "gamma_f", "gamma_b", "lambda", "s.e.", "Hansen J p"], rob,
                                 "A slope that keeps its sign and size across instrument sets, driving variables and subsamples is robust; Mavroeidis, Plagborg-Moller and Stock (2014) show it often does not.")))
    # Anderson-Rubin projected set on a grid of (gamma_f, lambda)
    gf_grid = np.linspace(-0.2, 1.4, 41)
    lam_lo, lam_hi = b2[3] - 8 * max(se2[3], 1e-3), b2[3] + 8 * max(se2[3], 1e-3)
    lam_grid = np.linspace(lam_lo, lam_hi, 41)
    acc = []
    Xex = X[:, [0, 2]]
    Zexcl = Z[:, [i for i in range(Z.shape[1]) if i not in Zex]]
    for g_ in gf_grid:
        for l_ in lam_grid:
            w_, p_ = _ar_test(y, X[:, [1, 3]], Xex, Zexcl, np.array([g_, l_]), L)
            if p_ >= 0.05:
                acc.append((g_, l_))
    if acc:
        A = np.array(acc)
        ar_g, ar_l = (A[:, 0].min(), A[:, 0].max()), (A[:, 1].min(), A[:, 1].max())
        unb = A[:, 1].min() <= lam_grid[0] + 1e-12 or A[:, 1].max() >= lam_grid[-1] - 1e-12
    else:
        ar_g, ar_l, unb = None, None, False
    tabs.append(N.stage(6, table("Weak-identification-robust inference: Anderson-Rubin 95% set (projected)", ["Parameter", "GMM 95% interval", "Anderson-Rubin projected range"],
                                 [["gamma_f", f"[{N.num(b2[1] - 1.96 * se2[1], 3)}, {N.num(b2[1] + 1.96 * se2[1], 3)}]", f"[{N.num(ar_g[0], 3)}, {N.num(ar_g[1], 3)}]" if ar_g else "empty"],
                                  ["lambda", f"[{N.num(b2[3] - 1.96 * se2[3], 4)}, {N.num(b2[3] + 1.96 * se2[3], 4)}]", (f"[{N.num(ar_l[0], 4)}, {N.num(ar_l[1], 4)}]" + (" (reaches the grid edge)" if unb else "")) if ar_l else "empty"]],
                                 f"HAC Anderson-Rubin test (Anderson and Rubin 1949) over a 41 x 41 grid of (gamma_f, lambda); a pair is in the set when its p-value is at least 0.05. The test is valid however weak the instruments. "
                                 "An empty set means the model is rejected for every pair (over-identifying restrictions fail); a set reaching the grid edge means the parameter is not identified.")))
    # ---------------------------------------------------------------- stage 7
    # rolling slope (window 80) and the inflation response to a persistent driver shock
    win = min(80, T - 20)
    roll = []
    for st in range(0, T - win + 1, 2):
        try:
            bb, ss, _, _, _, _ = _gmm(y[st:st + win], X[st:st + win], Z[st:st + win], L, steps=1)
            roll.append((lab_ok[st + win - 1], bb[3], ss[3]))
        except Exception:
            pass
    if roll:
        charts.append(chart(f"Rolling {win}-quarter slope lambda with 95% band (one-step GMM)", [r_[0] for r_ in roll],
                            [("lambda", [r_[1] for r_ in roll]), ("lower", [r_[1] - 1.96 * r_[2] for r_ in roll]), ("upper", [r_[1] + 1.96 * r_[2] for r_ in roll])], "", "slope"))
    gf, gb, lam = b2[1], b2[2], b2[3]
    # solve gf*x^2 - x + gb = 0 for the stable root; with an AR(1) driver (rho estimated) the response of inflation
    rho_s = float(np.corrcoef(s[1:], s[:-1])[0, 1])
    disc = 1 - 4 * gf * gb
    resp_rows = []
    if gf > 0 and disc > 0:
        r1, r2 = (1 - np.sqrt(disc)) / (2 * gf), (1 + np.sqrt(disc)) / (2 * gf)
        mu1, mu2 = min(abs(r1), abs(r2)), max(abs(r1), abs(r2))
        if mu2 > 1:
            # pi(t) = mu1 pi(t-1) + lam / (gf * mu2) * sum_k (1/mu2)^k E s(t+k) = mu1 pi(t-1) + c s(t), c = lam / (gf * mu2 * (1 - rho/mu2))
            c = lam / (gf * mu2 * (1 - rho_s / mu2))
            irf, p_ = [], 0.0
            sh = 1.0
            for h_ in range(13):
                p_ = mu1 * p_ + c * sh
                irf.append(p_)
                sh *= rho_s
            charts.append(chart(f"Response of {yname} to a one-unit shock to {sname} (AR(1) driver, rho = {N.num(rho_s, 2)})", [str(h_) for h_ in range(13)], [(yname, irf)], "quarters", "pp"))
            resp_rows = [["Stable root (inflation persistence)", f(mu1, 3), "the share of last quarter's inflation carried into this quarter"],
                         ["Impact response to a one-unit driver shock", f(irf[0], 4), "pp of annualised inflation"],
                         ["Cumulative response over 3 years", f(float(np.sum(irf)), 4), "pp-quarters"],
                         ["Persistence of the driver (AR(1))", f(rho_s, 3), "decides how long the driver keeps pushing inflation"]]
    if not resp_rows:
        why = ("gamma_f + gamma_b >= 1, so both roots of the inflation equation lie inside the unit circle and there is no unique forward-looking solution"
               if gf > 0 and disc > 0 else "gamma_f <= 0 or complex roots")
        resp_rows = [["Unique stable solution", "none at these point estimates", why + "; use the restricted model in Stage 6 (gamma_f + gamma_b = 1) or the driver-only effect lambda"]]
    if 1 - gf - gb > 0.02:
        resp_rows.append(["Long-run slope lambda / (1 - gamma_f - gamma_b)", f(lam / (1 - gf - gb), 4), "effect of a permanent change in the driver on inflation"])
    else:
        resp_rows.append(["Long-run slope", "not defined", f"gamma_f + gamma_b = {N.num(gf + gb, 3)} is at or above one: a permanent change in the driver shifts the change in inflation, not its level"])
    tabs.append(N.stage(7, table("Interpretation of the estimates", ["Quantity", "Value", "Meaning"], resp_rows)))
    # ---------------------------------------------------------------- stage 8
    method = (f"We estimate the hybrid New Keynesian Phillips curve of Gali and Gertler (1999) on quarterly data ({lab_ok[0]} to {lab_ok[-1]}), with {sname} as the driving variable"
              + (" after removing a linear trend" if use_detr else "") + f". Expected inflation is replaced by realised inflation and instrumented with {nl} lags of inflation and the driver"
              + (f" and {', '.join(extra)}" if extra else "") + ". We estimate by two-step efficient GMM with Newey-West weights, report CUE and OLS for comparison, "
              "test instrument strength with Sanderson-Windmeijer conditional F statistics and over-identification with Hansen's J, and report Anderson-Rubin sets that remain valid with weak instruments.")
    results = (f"The two-step GMM estimates are gamma_f = {N.num(gf, 3)} (s.e. {N.num(se2[1], 3)}), gamma_b = {N.num(gb, 3)} (s.e. {N.num(se2[2], 3)}) and lambda = {N.num(lam, 4)} (s.e. {N.num(se2[3], 4)}). "
               f"The conditional first-stage F statistics are {N.num(sw[0], 1)} for future inflation and {N.num(sw[1], 1)} for the driver"
               + (", so identification of at least one parameter is weak" if weak else "") + f"; Hansen's J {'does not reject' if pJ is None or pJ >= 0.05 else 'rejects'} the instruments"
               + (f" ({N.pv(pJ)})" if pJ is not None else "") + ". "
               + (f"The Anderson-Rubin set for lambda runs from {N.num(ar_l[0], 4)} to {N.num(ar_l[1], 4)}" + (", reaching the edge of the grid" if unb else "") + ". " if ar_l else "The Anderson-Rubin set is empty. ")
               + f"The sup-Wald test {'finds' if supw > 8.85 else 'does not find'} a break in the slope (largest at {lab_ok[kb]}).")
    limits = ("The slope is estimated in reduced form and depends on the driving variable; labour-share and output-gap versions often disagree. Realised future inflation adds an expectational "
              "error that makes instruments essential, and lagged macro variables are known to be weak instruments for it (Mavroeidis, Plagborg-Moller and Stock 2014). Measurement of the labour share "
              "and its trend matters for the level of the slope.")
    referee = [("Are your instruments strong enough?", "Stage 2 conditional F statistics and the Stage 6 Anderson-Rubin set."),
               ("Does the result depend on the driving variable?", "Stage 6 rows with other drivers and with the trend treatment switched."),
               ("Has the Phillips curve flattened?", "Stage 5 sup-Wald test, Stage 6 subsamples and the Stage 7 rolling slope."),
               ("Are the over-identifying restrictions valid?", "Stage 2 Hansen J and the Stage 6 instrument-lag rows."),
               ("Why not OLS?", "Stage 2 endogeneity test and the Stage 4 comparison.")]
    exhibits = [("Table 1", "Pre-tests and instrument strength", "Stage 2"), ("Table 2", "OLS, GMM and CUE estimates", "Stage 4"), ("Table 3", "Robustness", "Stage 6"),
                ("Table 4", "Anderson-Rubin sets", "Stage 6"), ("Figure 1", "Rolling slope", "Stage 7 chart"), ("Figure 2", "Response of inflation to the driver", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("nkpc", spec, None)
    summary = [stat("Quarters", T), stat("gamma_f", float(gf), 3), stat("gamma_b", float(gb), 3), stat("lambda", float(lam), 4), stat("lambda s.e.", float(se2[3]), 4),
               stat("Min conditional F", float(min(sw)), 2), stat("Hansen J p", pJ, 4)]
    notes = ["Nine stages: design, persistence and instrument tests, estimator tree, OLS/GMM/CUE, residual and stability diagnostics, robustness and Anderson-Rubin sets, interpretation, paper kit, reproducibility.",
             "References: Gali and Gertler (1999), Journal of Monetary Economics 44, 195-222; Hansen (1982), Econometrica 50, 1029-1054; Stock, Wright and Yogo (2002), Journal of Business and Economic Statistics 20, 518-529; "
             "Sanderson and Windmeijer (2016), Journal of Econometrics 190, 212-221; Anderson and Rubin (1949), Annals of Mathematical Statistics 20, 46-63; Andrews (1993), Econometrica 61, 821-856; "
             "Mavroeidis, Plagborg-Moller and Stock (2014), Journal of Economic Literature 52, 124-188."]
    return result("nkpc", f"Hybrid New Keynesian Phillips curve: {yname} on {sname}", T, summary, tabs, charts, notes)


# ==================================================================================================== 12 Taylor rule
def _delta_rule(b, V):
    """Long-run coefficients of i = c + rho i(-1) + b_pi pi + b_x x: alpha = c/(1-rho), beta = b_pi/(1-rho), gamma = b_x/(1-rho), with delta-method s.e."""
    c, rho, bp, bx = b
    g = 1 - rho
    est = np.array([c / g, bp / g, bx / g])
    Jm = np.array([[1 / g, c / g ** 2, 0, 0], [0, bp / g ** 2, 1 / g, 0], [0, bx / g ** 2, 0, 1 / g]])
    Vl = Jm @ V @ Jm.T
    return est, np.sqrt(np.diag(Vl)), Vl


def taylor(df, spec):
    iname = need(spec, "rate", "policy rate")
    pname = need(spec, "inflation", "inflation (4-quarter, %)")
    xname = need(spec, "gap", "output gap (%)")
    rtg = spec.get("gap_realtime") or None
    cols = [iname, pname, xname] + ([rtg] if rtg else [])
    distinct([iname], [pname], [xname], [rtg] if rtg else [])
    tcol = spec.get("time")
    d0 = df.copy()
    if tcol:
        from .core import time_order
        d0 = time_order(d0, tcol).reset_index(drop=True)
    for c in cols:
        d0[c] = pd.to_numeric(d0[c], errors="coerce")
    d = d0.dropna(subset=[iname, pname, xname]).reset_index(drop=True)
    labels = d[tcol].astype(str).tolist() if tcol else [str(i + 1) for i in range(len(d))]
    zlb = float(spec.get("zlb", 0.25) or 0.25)
    nl = int_option(spec, "lags", 4, 1, 8, "Instrument lags")
    L = int_option(spec, "hac", 4, 0, 12, "Newey-West lags")
    split = str(spec.get("break_date", "") or "")
    T0 = len(d)
    if T0 < 80:
        raise OESError("The Taylor-rule workflow needs at least 80 quarters.")
    i_ = d[iname].to_numpy(float); p_ = d[pname].to_numpy(float); x_ = d[xname].to_numpy(float)
    zl = i_ <= zlb
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.ts_design(
        f"How does {iname} respond to {pname} and {xname}, does the response satisfy the Taylor principle, and how much does the answer depend on real-time data and on the policy regime?",
        labels, T0, 3, 120,
        extra=[("Rule", f"{iname}(t) = rho {iname}(t-1) + (1 - rho)[alpha + beta {pname}(t) + gamma {xname}(t)] + e(t)", "Clarida, Gali and Gertler (2000) partial adjustment; beta > 1 is the Taylor principle."),
               ("Effective lower bound", f"{int(zl.sum())} quarters with {iname} at or below {zlb}", "At the lower bound the rule is censored: those quarters are dropped from the baseline and checked in Stage 6."),
               ("Real-time output gap", (f"{rtg}: {int(d[rtg].notna().sum())} quarters" if rtg else "not given"), "Orphanides (2001): policy reacts to the gap as measured at the time, not to today's revised estimate.")],
        warnings=[(zl.sum() > 0.2 * T0, "More than a fifth of the sample is at the lower bound: a linear rule fits poorly there.")])))
    # ---------------------------------------------------------------- stage 2
    from statsmodels.tsa.stattools import adfuller
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf = {n: adfuller(v, autolag="AIC") for n, v in ((iname, i_), (pname, p_), (xname, x_))}
    keep = ~zl
    Xs = np.column_stack([np.ones(keep.sum()), p_[keep], x_[keep]])
    bs, ses, es, Vs = _hac_ols(i_[keep], Xs, L)
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    lb_s = acorr_ljungbox(es, lags=[4], return_df=True)
    # instruments: lags 1..nl of i, pi, x
    def zmat(mask, nlag):
        Zc = [np.ones(T0)]
        for k in range(1, nlag + 1):
            Zc += [_lags(i_, k), _lags(p_, k), _lags(x_, k)]
        return np.column_stack(Zc)
    Zall = zmat(None, nl)
    base = ~zl & ~np.isnan(Zall).any(1) & ~np.isnan(_lags(i_, 1))
    if split and split in labels:
        pass
    yv = i_[base]
    Xv = np.column_stack([np.ones(base.sum()), _lags(i_, 1)[base], p_[base], x_[base]])
    Zv = Zall[base]
    Zex = [0, 1]                      # constant and i(t-1)
    fp, pp_, _ = _first_stage(Xv[:, 2], Zv, Zex, L)
    fx, px, _ = _first_stage(Xv[:, 3], Zv, Zex, L)
    sw = _sw_f(Xv[:, [2, 3]], Zv, Zex, L)
    # sup-F break test in the static rule (intercept and slopes), 15% trimming
    Tk = keep.sum()
    lab_k = [labels[j] for j in np.flatnonzero(keep)]
    ssr0 = float(es @ es)
    supf, kb = 0.0, 0
    for k in range(int(0.15 * Tk), int(0.85 * Tk)):
        D = (np.arange(Tk) >= k).astype(float)[:, None]
        Xk = np.column_stack([Xs, Xs * D])
        ek = i_[keep] - Xk @ np.linalg.lstsq(Xk, i_[keep], rcond=None)[0]
        Fk = ((ssr0 - ek @ ek) / 3) / (ek @ ek / (Tk - 6))
        if Fk > supf:
            supf, kb = float(Fk), k
    rtrow = []
    if rtg:
        o = d[rtg].notna().to_numpy()
        gr, ge = d[rtg].to_numpy(float)[o], x_[o]
        dm = gr - ge
        t_dm = dm.mean() / (dm.std(ddof=1) / np.sqrt(len(dm)))
        rtrow = [N.vrow(f"Real-time minus final gap: mean ({int(o.sum())} quarters)", float(dm.mean()), float(2 * stats.norm.sf(abs(t_dm))), "1.960", "biased" if abs(t_dm) > 1.96 else "no systematic difference",
                        "Revisions move the gap: estimate the rule with the real-time gap (Stage 6)." if abs(t_dm) > 1.96 else "Revisions are noisy but unbiased; still compare the two rules (Stage 6)."),
                 N.vrow("Correlation of the real-time and the final gap", float(np.corrcoef(gr, ge)[0, 1]), None, None, "low" if np.corrcoef(gr, ge)[0, 1] < 0.7 else "high",
                        "Large measurement error in real time: an ex-post rule overstates how precisely policy could react." if np.corrcoef(gr, ge)[0, 1] < 0.7 else "The gap was well measured in real time.")]
    pre = [N.vrow(f"ADF on {n}", float(a[0]), float(a[1]), f(a[4]["5%"], 3), "stationary" if a[1] < 0.05 else "persistent", "Treat as stationary (the rule is a levels relation)." if a[1] < 0.05 else
                  "Highly persistent: the lagged rate absorbs the persistence; check residual autocorrelation.") for n, a in adf.items()]
    pre += [N.vrow("Static Taylor rule: Ljung-Box of residuals, 4 lags", float(lb_s["lb_stat"].iloc[0]), float(lb_s["lb_pvalue"].iloc[0]), f(stats.chi2.ppf(0.95, 4), 3),
                   "strong autocorrelation" if lb_s["lb_pvalue"].iloc[0] < 0.05 else "white noise", "Add interest-rate smoothing (the lagged rate)." if lb_s["lb_pvalue"].iloc[0] < 0.05 else "A static rule may suffice.", dist="chi2", df=4),
            N.vrow(f"First stage of {pname}: partial F of lagged instruments (HAC)", fp, pp_, "10", "strong" if fp >= 10 else "weak", "GMM identifies beta." if fp >= 10 else "Weak: interpret beta with care."),
            N.vrow(f"First stage of {xname}: partial F (HAC)", fx, px, "10", "strong" if fx >= 10 else "weak", "GMM identifies gamma." if fx >= 10 else "Weak: interpret gamma with care."),
            N.vrow("Sanderson-Windmeijer conditional F (inflation, gap)", f"{N.num(sw[0], 1)}, {N.num(sw[1], 1)}", None, "10", "both strong" if min(sw) >= 10 else "at least one weak", "Two-step GMM is reliable." if min(sw) >= 10 else "Compare GMM with OLS; weak instruments bias GMM toward OLS."),
            N.vrow("Sup-F break test in the static rule (all coefficients, 15% trimming)", supf, None, "4.71 (Andrews 1993, 3 parameters, 5%; F scale)", f"largest at {lab_k[kb]}" + (": break" if supf > 4.71 else ": no break"),
                   "Estimate the rule before and after the break (Stage 6)." if supf > 4.71 else "A single rule for the whole sample.")] + rtrow
    tabs.append(N.stage(2, W.descriptives(d[[iname, pname, xname] + ([rtg] if rtg else [])], [iname, pname, xname] + ([rtg] if rtg else []), labels)))
    tabs.append(N.stage(2, N.vtable("Pre-tests: persistence, smoothing, instrument strength, breaks, real-time measurement", pre,
                                    "The sup-F critical value is Andrews' (1993) sup-Wald value for three parameters (14.15) divided by three; it is a guide for an F with estimated break date.")))
    smooth = lb_s["lb_pvalue"].iloc[0] < 0.05
    brk = supf > 4.71
    bdate = split if (split and split in labels) else (lab_k[kb] if brk else None)
    tabs.append(N.stage(3, N.tree_table([
        ("Are the static-rule residuals autocorrelated?", f"Ljung-Box {N.pv(float(lb_s['lb_pvalue'].iloc[0]))}", "yes" if smooth else "no", "partial adjustment with rho" if smooth else "static rule"),
        ("Are inflation and the gap endogenous to the policy shock?", "contemporaneous feedback is likely", "treated as endogenous", "GMM with lagged instruments"),
        ("Are the instruments strong?", f"conditional F {N.num(min(sw), 1)}", "yes" if min(sw) >= 10 else "no", "two-step GMM" if min(sw) >= 10 else "GMM with OLS beside it"),
        ("Is there a regime change?", f"sup-F {N.num(supf, 2)} at {lab_k[kb]}", "yes" if brk else "no", (f"report the rule before and after {bdate}" + (" (the date you gave)" if split and split in labels else "")) if bdate else "one rule"),
        ("Lower bound", f"{int(zl.sum())} quarters", "dropped", "the linear rule applies away from the bound"),
        ("Estimator", "", "smoothed rule by two-step GMM", "static OLS (Taylor 1993) as the baseline")])))
    # ---------------------------------------------------------------- stage 4
    b2, se2, J, pJ, V2, u2 = _gmm(yv, Xv, Zv, L)
    lr2, lrse2, _ = _delta_rule(b2, V2)
    bo, seo, eo, Vo = _hac_ols(yv, Xv, L)
    lro, lrseo, _ = _delta_rule(bo, Vo)
    tp_t = (lr2[1] - 1) / lrse2[1]
    rows = [["alpha (intercept)", f(bs[0], 3), f(ses[0], 3), f(lro[0], 3), f(lrseo[0], 3), f(lr2[0], 3), f(lrse2[0], 3)],
            [f"beta (response to {pname})", f(bs[1], 3), f(ses[1], 3), f(lro[1], 3), f(lrseo[1], 3), f(lr2[1], 3), f(lrse2[1], 3)],
            [f"gamma (response to {xname})", f(bs[2], 3), f(ses[2], 3), f(lro[2], 3), f(lrseo[2], 3), f(lr2[2], 3), f(lrse2[2], 3)],
            ["rho (smoothing)", None, None, f(bo[1], 3), f(seo[1], 3), f(b2[1], 3), f(se2[1], 3)],
            ["Taylor principle: t of beta - 1", f((bs[1] - 1) / ses[1], 2), None, f((lro[1] - 1) / lrseo[1], 2), None, f(tp_t, 2), None],
            ["Hansen J (p-value)", None, None, None, None, f(pJ, 4) if pJ is not None else None, None],
            ["Observations", int(keep.sum()), None, len(yv), None, len(yv), None]]
    tabs.append(N.stage(4, table("Taylor-rule estimates (long-run responses)", ["Parameter", "Static OLS (Taylor 1993)", "s.e.", "Smoothed OLS", "s.e.", "Smoothed GMM", "s.e."], rows,
                                 "Long-run responses beta = b_pi / (1 - rho) and gamma = b_x / (1 - rho), with delta-method standard errors (Newey-West). Quarters at the lower bound are excluded.")))
    # ---------------------------------------------------------------- stage 5
    lb2 = acorr_ljungbox(u2, lags=[4], return_df=True)
    ar2 = het_arch(u2, nlags=4)
    path, up, cross = W.cusum(u2, Xv)
    tabs.append(N.stage(5, N.vtable("Diagnostics of the smoothed GMM rule", [
        N.vrow("Ljung-Box of residuals, 4 lags", float(lb2["lb_stat"].iloc[0]), float(lb2["lb_pvalue"].iloc[0]), f(stats.chi2.ppf(0.95, 4), 3), "autocorrelated" if lb2["lb_pvalue"].iloc[0] < 0.05 else "white noise",
               "Serially correlated shocks can mimic smoothing (Rudebusch 2002): add a second lag of the rate (Stage 6)." if lb2["lb_pvalue"].iloc[0] < 0.05 else "Smoothing captures the dynamics.", dist="chi2", df=4),
        N.vrow("ARCH LM, 4 lags", float(ar2[0]), float(ar2[1]), f(stats.chi2.ppf(0.95, 4), 3), "heteroskedastic" if ar2[1] < 0.05 else "homoskedastic", "HAC errors are used." if ar2[1] < 0.05 else "Nothing to change.", dist="chi2", df=4),
        N.vrow("Hansen J", J, pJ, f(stats.chi2.ppf(0.95, Zv.shape[1] - Xv.shape[1]), 3), "valid" if pJ is None or pJ >= 0.05 else "rejected", "Instruments accepted." if pJ is None or pJ >= 0.05 else "Use fewer lags (Stage 6).", dist="chi2", df=Zv.shape[1] - Xv.shape[1]),
        N.vrow("CUSUM of the GMM residuals", float(np.max(np.abs(path) / up)), None, "1.000", "unstable" if cross else "stable", "See the regime rows in Stage 6." if cross else "Nothing to change.")])))
    # ---------------------------------------------------------------- stage 6
    rob = []

    def fit(lab, mask, nlag=nl, gap=None, rho2=False):
        g_ = x_ if gap is None else gap
        Zc = [np.ones(T0)]
        for k in range(1, nlag + 1):
            Zc += [_lags(i_, k), _lags(p_, k), _lags(g_, k)]
        Zm = np.column_stack(Zc)
        Xc = [np.ones(T0), _lags(i_, 1)] + ([_lags(i_, 2)] if rho2 else []) + [p_, g_]
        Xm = np.column_stack(Xc)
        m = mask & ~np.isnan(Zm).any(1) & ~np.isnan(Xm).any(1)
        if m.sum() < 30:
            rob.append([lab, int(m.sum()), None, None, None, None, None]); return None
        try:
            bb, ss, JJ, pJJ, VV, _ = _gmm(i_[m], Xm[m], Zm[m], L)
            if rho2:
                rr = bb[1] + bb[2]
                bb4 = np.array([bb[0], rr, bb[3], bb[4]])
                idx = [0, 1, 3, 4]
                VV4 = VV[np.ix_(idx, idx)].copy()
                VV4[1, :] = VV[1, idx] + VV[2, idx]; VV4[:, 1] = VV[idx, 1] + VV[idx, 2]; VV4[1, 1] = VV[1, 1] + VV[2, 2] + 2 * VV[1, 2]
                lr, lrs, _ = _delta_rule(bb4, VV4)
            else:
                rr = bb[1]
                lr, lrs, _ = _delta_rule(bb, VV)
            rob.append([lab, int(m.sum()), f(lr[1], 3), f(lrs[1], 3), f(lr[2], 3), f(rr, 3), f(pJJ, 4) if pJJ is not None else None])
            return lr
        except Exception:
            rob.append([lab, int(m.sum()), None, None, None, None, None]); return None
    base_m = ~zl
    if bdate:
        kk = labels.index(bdate)
        fit(f"Before {bdate}", base_m & (np.arange(T0) < kk))
        fit(f"From {bdate}", base_m & (np.arange(T0) >= kk))
    if rtg:
        o = d[rtg].notna().to_numpy()
        g_rt = d[rtg].to_numpy(float)
        fit("Real-time gap, real-time sample", base_m & o, gap=np.where(o, g_rt, np.nan))
        fit("Final gap, same sample", base_m & o, gap=np.where(o, x_, np.nan))
    fit("Two lags of the rate (rho = sum)", base_m, rho2=True)
    for k in sorted({2, 6} - {nl}):
        fit(f"{k} instrument lags", base_m, nlag=k)
    fit("Including lower-bound quarters", np.ones(T0, bool))
    tabs.append(N.stage(6, table("Robustness of the rule", ["Variation", "N", "beta", "s.e.", "gamma", "rho", "Hansen J p"], rob,
                                 "Clarida, Gali and Gertler (2000) find beta below one before 1979 and above one after; Orphanides (2001) shows the conclusion can change with real-time data.")))
    # ---------------------------------------------------------------- stage 7: threshold (nonlinear) rule and the implied path
    mth = base & ~np.isnan(Zall).any(1)
    yy, XX = i_[mth], np.column_stack([np.ones(mth.sum()), _lags(i_, 1)[mth], p_[mth], x_[mth]])
    q = p_[mth]
    grid = np.quantile(q, np.linspace(0.15, 0.85, 36))
    e0 = yy - XX @ np.linalg.lstsq(XX, yy, rcond=None)[0]
    s0 = float(e0 @ e0)

    def thr_fit(yv_, XX_, q_, g_):
        D = (q_ > g_).astype(float)[:, None]
        Xg = np.column_stack([XX_, XX_[:, 2:] * D])
        eg = yv_ - Xg @ np.linalg.lstsq(Xg, yv_, rcond=None)[0]
        return float(eg @ eg), Xg
    fs = []
    for g_ in grid:
        sg, _ = thr_fit(yy, XX, q, g_)
        fs.append(len(yy) * (s0 - sg) / sg)
    fmax = max(fs); gstar = grid[int(np.argmax(fs))]
    rng = np.random.default_rng(int(spec.get("seed", 2000) or 2000))
    _, Xg = thr_fit(yy, XX, q, gstar)
    bg = np.linalg.lstsq(Xg, yy, rcond=None)[0]
    eg = yy - Xg @ bg
    boot = []
    for _ in range(199):                                     # Hansen (1996) heteroskedastic fixed-regressor bootstrap
        yb = eg * rng.standard_normal(len(yy))
        eb0 = yb - XX @ np.linalg.lstsq(XX, yb, rcond=None)[0]
        sb0 = float(eb0 @ eb0)
        boot.append(max(len(yy) * (sb0 - thr_fit(yb, XX, q, g_)[0]) / thr_fit(yb, XX, q, g_)[0] for g_ in grid))
    p_thr = float(np.mean(np.array(boot) >= fmax))
    rho_g = bg[1]
    lo = (bg[2] / (1 - rho_g), bg[3] / (1 - rho_g))
    hi = ((bg[2] + bg[4]) / (1 - rho_g), (bg[3] + bg[5]) / (1 - rho_g))
    tabs.append(N.stage(7, N.vtable("Nonlinear rule: does the response change when inflation is high?", [
        N.vrow(f"Threshold in {pname} (sup-LM, Hansen 1996 bootstrap, 199 draws)", fmax, p_thr, None, f"threshold {N.num(gstar, 2)}%" + (": significant" if p_thr < 0.05 else ": not significant"),
               "Report the two regimes below." if p_thr < 0.05 else "A linear rule is not rejected.")],
        f"OLS threshold rule with smoothing; long-run responses below the threshold: beta {N.num(lo[0], 2)}, gamma {N.num(lo[1], 2)}; above: beta {N.num(hi[0], 2)}, gamma {N.num(hi[1], 2)}. Seed {int(spec.get('seed', 2000) or 2000)}.")))
    lr_path = lr2[0] + lr2[1] * p_ + lr2[2] * x_
    charts.append(chart(f"{iname} and the rule-implied rate (long-run GMM coefficients)", labels, [(iname, i_), ("rule-implied", lr_path)], "", "%"))
    # ---------------------------------------------------------------- stage 8
    method = (f"We estimate a Taylor rule with interest-rate smoothing, {iname}(t) = rho {iname}(t-1) + (1-rho)(alpha + beta {pname}(t) + gamma {xname}(t)), by two-step GMM with {nl} lags of the rate, "
              f"inflation and the gap as instruments and Newey-West weights, excluding quarters at the effective lower bound. We test the Taylor principle (beta > 1), "
              "breaks in the rule, the effect of using the output gap as measured in real time, and a threshold version in which the responses change with the level of inflation.")
    results = (f"The smoothed GMM rule gives beta = {N.num(lr2[1], 2)} (s.e. {N.num(lrse2[1], 2)}), gamma = {N.num(lr2[2], 2)} (s.e. {N.num(lrse2[2], 2)}) and rho = {N.num(b2[1], 2)}; "
               f"the Taylor principle {'holds' if tp_t > 1.645 else 'is not supported at 5%'} (t of beta - 1 = {N.num(tp_t, 2)}). The static rule has strongly autocorrelated residuals, which is why smoothing enters. "
               + (f"The sup-F test locates a break at {lab_k[kb]}. " if brk else "") + (f"The threshold rule is {'significant' if p_thr < 0.05 else 'not significant'} (bootstrap p = {N.num(p_thr, 3)}).") )
    limits = ("Inflation and the gap are measured with error and revised; the real-time gap covers only the period of available vintages. The rule describes average behaviour and ignores the lower bound, "
              "forward guidance and balance-sheet policy. Smoothing and serially correlated policy shocks are hard to tell apart (Rudebusch 2002).")
    referee = [("Is the Taylor principle satisfied, and in which period?", "Stage 4 t statistic and the Stage 6 regime rows."),
               ("Would the result hold with real-time data?", "Stage 2 real-time gap rows and the Stage 6 real-time rule."),
               ("Is the smoothing real or serially correlated shocks?", "Stage 5 Ljung-Box and the two-lag row in Stage 6."),
               ("How do you handle the lower bound?", "Stage 1 count and the Stage 6 row that includes those quarters."),
               ("Is the rule linear?", "Stage 7 threshold test.")]
    exhibits = [("Table 1", "Pre-tests", "Stage 2"), ("Table 2", "Static and smoothed rules", "Stage 4"), ("Table 3", "Regimes, real-time gap and other robustness", "Stage 6"),
                ("Table 4", "Threshold rule", "Stage 7"), ("Figure 1", "Actual and rule-implied rate", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("taylor", spec, int(spec.get("seed", 2000) or 2000))
    summary = [stat("Quarters (away from the bound)", len(yv)), stat("beta (GMM)", float(lr2[1]), 3), stat("gamma (GMM)", float(lr2[2]), 3), stat("rho", float(b2[1]), 3),
               stat("t of beta - 1", float(tp_t), 2), stat("Threshold p (bootstrap)", p_thr, 3)]
    notes = ["Nine stages: design, persistence, smoothing, instrument, break and real-time tests, estimator tree, static and smoothed rules, diagnostics, regime/real-time/lag robustness, threshold rule, paper kit, reproducibility.",
             "References: Taylor (1993), Carnegie-Rochester Conference Series on Public Policy 39, 195-214; Clarida, Gali and Gertler (2000), Quarterly Journal of Economics 115, 147-180; Orphanides (2001), "
             "American Economic Review 91, 964-985; Rudebusch (2002), Journal of Monetary Economics 49, 1161-1187; Hansen (1996), Econometrica 64, 413-430; Andrews (1993), Econometrica 61, 821-856."]
    return result("taylor", f"Taylor rule: {iname} on {pname} and {xname}", len(yv), summary, tabs, charts, notes)


# ==================================================================================================== 13 fiscal multipliers
def _aligned(df, spec, labels, name):
    """A column that may have missing values, aligned with the labels of the complete core sample."""
    tcol = spec.get("time")
    if not name:
        return None
    if name not in df.columns:
        raise OESError(f"Column {name} is not in the data.")
    v = pd.to_numeric(df[name], errors="coerce")
    if tcol:
        m = dict(zip(df[tcol].astype(str), v))
        return np.array([m.get(l, np.nan) for l in labels], float)
    return v.to_numpy(float)[:len(labels)]


def _lp_iv_path(lhs_fn, endog_fn, inst, C, H, L, sl=None):
    """Cumulative LP-IV for h = 0..H. lhs_fn(h), endog_fn(h) give the cumulated outcome and policy; inst is one instrument;
    C the controls (with constant). Returns rows (h, m, se, first-stage F, nobs)."""
    out = []
    T = len(inst)
    for h in range(H + 1):
        yh, gh = lhs_fn(h), endog_fn(h)
        M = np.column_stack([yh, gh, inst, C])
        ok = ~np.isnan(M).any(1)
        if sl is not None:
            ok &= sl
        if ok.sum() < 30:
            break
        Z = np.column_stack([C[ok], inst[ok]])
        X = np.column_stack([C[ok], gh[ok]])
        b, se, _, _, V, _ = _gmm(yh[ok], X, Z, L, steps=1)
        Fz = _first_stage(gh[ok], Z, list(range(C.shape[1])), L)[0]
        out.append((h, float(b[-1]), float(se[-1]), float(Fz), int(ok.sum())))
    return out


def fiscal_mult(df, spec):
    gname = need(spec, "gov", "log real government purchases")
    yname = need(spec, "gdp", "log real GDP")
    tname = spec.get("tax") or None
    shname = spec.get("shock") or None
    stname = spec.get("state") or None
    distinct([gname], [yname], [tname] if tname else [], [shname] if shname else [], [stname] if stname else [])
    core = [gname, yname] + ([tname] if tname else [])
    d, labels = _series_frame(df, spec, core)
    T0 = len(d)
    p = int_option(spec, "lags", 4, 1, 8, "Lags of the controls")
    H = int_option(spec, "horizon", 20, 4, 32, "Horizon (quarters)")
    deg = int_option(spec, "poly", 6, 1, 8, "Degree of the potential-output polynomial")
    gam = float(spec.get("gamma", 1.5) or 1.5)
    L = int_option(spec, "hac", 8, 0, 24, "Newey-West lags")
    seed = N.seed_of(spec, 1947)
    B = int_option(spec, "boot", 300, 50, 2000, "Bootstrap replications")
    if T0 < 100:
        raise OESError("The fiscal multiplier workflow needs at least 100 quarters.")
    shock = _aligned(df, spec, labels, shname)
    lg, ly = d[gname].to_numpy(float), d[yname].to_numpy(float)
    lt = d[tname].to_numpy(float) if tname else None
    tt = np.linspace(-1, 1, T0)
    pot = np.polyval(np.polyfit(tt, ly, deg), tt)
    Yp = np.exp(pot)
    g, y = np.exp(lg) / Yp, np.exp(ly) / Yp
    tx = np.exp(lt) / Yp if tname else None
    gy = float(np.mean(np.exp(lg - ly)))
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.ts_design(
        f"How much does output rise when government purchases rise by one dollar (the cumulative multiplier), does the answer depend on whether the shock was anticipated, and is it larger in slack times?",
        labels, T0, len(core) + bool(shname), 160,
        extra=[("Scaling", f"Gordon and Krenn: every series divided by potential output (degree-{deg} polynomial in log {yname})",
                "Multipliers come out in dollars of output per dollar of purchases with no ex-post conversion by the average Y/G ratio (Ramey and Zubairy 2018)."),
               ("Identification", "Blanchard and Perotti (purchases ordered first)" + (f" and the anticipated-spending shock {shname}" if shname else ""),
                "Purchases do not respond to output within the quarter; a forecast-error or news shock removes the anticipated part."),
               ("Multiplier", f"cumulative: sum of output responses / sum of purchase responses, h = 0 to {H}", "Estimated in one step by LP-IV (Ramey and Zubairy 2018), with an SVAR as the baseline."),
               ("Average G/Y in the sample", N.num(gy, 3), "Only used by the robustness row that converts log responses into dollars.")],
        warnings=[(shname is not None and np.isfinite(shock).sum() < 120, (f"{shname} has only {int(np.isfinite(shock).sum()) if shname else 0} observations", "Instrument strength will be the binding constraint."))])))
    # ---------------------------------------------------------------- stage 2
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.stats.diagnostic import acorr_ljungbox
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a_ly = adfuller(ly, regression="ct", autolag="AIC")
        a_y = adfuller(y, regression="c", autolag="AIC")
        a_g = adfuller(g, regression="c", autolag="AIC")
    # VAR in (g, tax, y) scaled by potential, constant, p lags; Cholesky with g first = Blanchard-Perotti
    sysv = [g] + ([tx] if tname else []) + [y]
    Yv = np.column_stack(sysv)
    k = Yv.shape[1]

    def var_fit(Yv, p):
        Tn = len(Yv)
        Xr = np.column_stack([np.ones(Tn - p)] + [Yv[p - j:Tn - j] for j in range(1, p + 1)])
        Bc = np.linalg.lstsq(Xr, Yv[p:], rcond=None)[0]
        U = Yv[p:] - Xr @ Bc
        return Bc, U, Xr

    def var_irf(Bc, U, p, H):
        S = U.T @ U / (len(U) - Bc.shape[0])
        P = np.linalg.cholesky(S)
        A = [Bc[1 + j * k:1 + (j + 1) * k].T for j in range(p)]
        Phi = [np.eye(k)]
        for h in range(1, H + 1):
            Phi.append(sum(A[j] @ Phi[h - 1 - j] for j in range(min(p, h))))
        return np.array([Ph @ P[:, 0] for Ph in Phi])
    Bc, U, Xr = var_fit(Yv, p)
    irf = var_irf(Bc, U, p, H)
    comp = np.zeros((k * p, k * p))
    comp[:k] = np.hstack([Bc[1 + j * k:1 + (j + 1) * k].T for j in range(p)])
    if p > 1:
        comp[k:, :-k] = np.eye(k * (p - 1))
    maxroot = float(np.max(np.abs(np.linalg.eigvals(comp))))
    bp_shock = np.full(T0, np.nan)
    bp_shock[p:] = U[:, 0]
    pre = [N.vrow(f"ADF on {yname} (constant and trend)", float(a_ly[0]), float(a_ly[1]), f(a_ly[4]["5%"], 3), "unit root not rejected" if a_ly[1] >= 0.05 else "trend-stationary",
                  "Do not run the projections in log levels without a trend treatment: divide by potential output (Gordon-Krenn), as below."),
           N.vrow(f"ADF on {yname} / potential", float(a_y[0]), float(a_y[1]), f(a_y[4]["5%"], 3), "stationary" if a_y[1] < 0.05 else "persistent",
                  "The scaled series is usable in levels." if a_y[1] < 0.05 else "Persistent: lagged controls absorb it; check the lag robustness in Stage 6."),
           N.vrow(f"ADF on {gname} / potential", float(a_g[0]), float(a_g[1]), f(a_g[4]["5%"], 3), "stationary" if a_g[1] < 0.05 else "persistent (wars)",
                  "Fine." if a_g[1] < 0.05 else "War build-ups make purchases persistent; the robustness rows drop the Korean War.")]
    ramey = None
    if shname:
        sh = shock
        # predictability of the shock from lagged macro variables
        Cl = np.column_stack([np.ones(T0)] + [_lags(v, j) for v in sysv for j in range(1, p + 1)])
        M = np.column_stack([sh, Cl])
        ok = ~np.isnan(M).any(1)
        bpr, sepr, epr, Vpr = _hac_ols(sh[ok], Cl[ok], L)
        wpr, ppr = W.hac_wald(bpr[1:], Vpr[1:, 1:], np.eye(Cl.shape[1] - 1))
        lbq = acorr_ljungbox(sh[np.isfinite(sh)], lags=[4], return_df=True)
        # Ramey (2011): does the anticipated shock Granger-cause the Blanchard-Perotti shock?
        Cr = np.column_stack([np.ones(T0)] + [_lags(sh, j) for j in range(1, p + 1)])
        M2 = np.column_stack([bp_shock, Cr])
        ok2 = ~np.isnan(M2).any(1)
        brm, _, _, Vrm = _hac_ols(bp_shock[ok2], Cr[ok2], L)
        wrm, prm = W.hac_wald(brm[1:], Vrm[1:, 1:], np.eye(p))
        ramey = prm
        pre += [N.vrow(f"Predictability of {shname} from {p} lags of the system (HAC Wald)", wpr, ppr, f(stats.chi2.ppf(0.95, Cl.shape[1] - 1), 3),
                       "unpredictable" if ppr >= 0.05 else "predictable",
                       "The shock is a valid surprise." if ppr >= 0.05 else "Lagged macro variables predict it: keep them as controls (done) and read the shock as a surprise conditional on them.",
                       dist="chi2", df=Cl.shape[1] - 1),
                N.vrow(f"Ljung-Box Q(4) on {shname}", float(lbq["lb_stat"].iloc[0]), float(lbq["lb_pvalue"].iloc[0]), f(stats.chi2.ppf(0.95, 4), 3),
                       "serially uncorrelated" if lbq["lb_pvalue"].iloc[0] >= 0.05 else "autocorrelated", "No action." if lbq["lb_pvalue"].iloc[0] >= 0.05 else "Add lags of the shock to the controls (Stage 6).",
                       dist="chi2", df=4),
                N.vrow(f"Ramey test: lags of {shname} predict the Blanchard-Perotti shock", wrm, prm, f(stats.chi2.ppf(0.95, p), 3),
                       "BP shock anticipated" if prm < 0.05 else "no evidence of anticipation",
                       "The VAR shock is partly anticipated, so its multiplier is biased; lead with the anticipated-spending shock." if prm < 0.05 else
                       "The recursive VAR shock is not foreseeable from the news shock; both identifications are admissible.", dist="chi2", df=p)]
    pre.append(N.vrow("Stability of the VAR (largest root of the companion matrix)", maxroot, None, "< 1", "stable" if maxroot < 1 else "explosive",
                      "Impulse responses converge." if maxroot < 1 else "Responses do not die out: use the local projections."))
    tabs.append(N.stage(2, W.descriptives(pd.DataFrame({f"{gname} / potential": g, f"{yname} / potential": y}), [f"{gname} / potential", f"{yname} / potential"], labels)))
    tabs.append(N.stage(2, N.vtable("Pre-tests: trends, scaling, shock validity and anticipation", pre)))
    # ---------------------------------------------------------------- LP machinery
    ctrl = [np.ones(T0)] + [_lags(v, j) for v in sysv for j in range(1, p + 1)]
    if shname:
        ctrl += [_lags(shock, j) for j in range(1, p + 1)]
    C = np.column_stack(ctrl)

    def cum(x, h):
        out = np.full(T0, np.nan)
        for t in range(T0 - h):
            out[t] = x[t:t + h + 1].sum()
        return out
    cy = {h: cum(y, h) for h in range(H + 1)}
    cg = {h: cum(g, h) for h in range(H + 1)}
    # Blanchard-Perotti in LP-IV form: instrument g(t) given lagged controls (no news lags in the BP controls)
    Cbp = np.column_stack(ctrl[:1 + len(sysv) * p])
    bp_path = _lp_iv_path(lambda h: cy[h], lambda h: cg[h], g, Cbp, H, L)
    news_path = _lp_iv_path(lambda h: cy[h], lambda h: cg[h], shock, C, H, L) if shname else []
    # SVAR cumulative multiplier with residual bootstrap
    svar_m = np.cumsum(irf[:, -1]) / np.cumsum(irf[:, 0])
    rng = np.random.default_rng(seed)
    bm = []
    Tn = len(Yv)
    for _ in range(B):
        Ub = U[rng.integers(0, len(U), len(U))]
        Yb = np.zeros_like(Yv)
        Yb[:p] = Yv[:p]
        for t in range(p, Tn):
            xr = np.r_[1.0, np.concatenate([Yb[t - j] for j in range(1, p + 1)])]
            Yb[t] = xr @ Bc + Ub[t - p]
        try:
            Bb, Ubb, _ = var_fit(Yb, p)
            ib = var_irf(Bb, Ubb, p, H)
            bm.append(np.cumsum(ib[:, -1]) / np.cumsum(ib[:, 0]))
        except Exception:
            pass
    bm = np.array(bm)
    lo, hi = np.percentile(bm, 5, 0), np.percentile(bm, 95, 0)
    min_news_F = min(r_[3] for r_ in news_path) if news_path else None
    bpF = [r_[3] for r_ in bp_path if r_[0] > 0]
    # ---------------------------------------------------------------- stage 3
    anticip = ramey is not None and ramey < 0.05
    news_ok = min_news_F is not None and min_news_F >= 10
    lead = "anticipated-spending shock (LP-IV)" if (shname and (anticip or news_ok) and min_news_F is not None and min_news_F >= 4) else "Blanchard-Perotti (LP-IV and SVAR)"
    tabs.append(N.stage(3, N.tree_table([
        ("Are the series trending?", f"ADF on {yname} p = {N.num(a_ly[1], 3)}", "yes", "Gordon-Krenn scaling by potential output; no logs-to-dollars conversion"),
        ("Is the VAR shock anticipated?", f"Ramey test {N.pv(ramey)}" if ramey is not None else "no anticipated-spending shock supplied", "yes" if anticip else ("no" if ramey is not None else "not tested"),
         "the Blanchard-Perotti multiplier is a lower-quality benchmark" if anticip else "Blanchard-Perotti is admissible"),
        ("Is the anticipated-spending shock a strong instrument for cumulative purchases?", f"smallest first-stage F over h = 0..{H}: {N.num(min_news_F, 1)}" if min_news_F is not None else "not supplied",
         "yes" if news_ok else ("weak at some horizons" if min_news_F is not None else "n.a."), "report LP-IV with robust sets at the weak horizons" if min_news_F is not None and not news_ok else "standard LP-IV inference"),
        ("Do impulse responses need to be iterated?", f"VAR largest root {N.num(maxroot, 3)}", "no", "local projections give the cumulative multiplier in one regression; the SVAR is the efficient baseline"),
        ("Lead specification", "", lead, "the other identification is reported side by side")])))
    # ---------------------------------------------------------------- stage 4
    show = [h for h in (0, 4, 8, 12, 16, 20, 24, 28, 32) if h <= H]

    def row_of(path, h):
        for r_ in path:
            if r_[0] == h:
                return r_
        return None
    rows = []
    for h in show:
        rb, rn = row_of(bp_path, h), row_of(news_path, h)
        rows.append([f"{h} ({h / 4:.0f} yr)" if h % 4 == 0 and h else str(h), f(svar_m[h], 3), f"[{N.num(lo[h], 2)}, {N.num(hi[h], 2)}]",
                     f(rb[1], 3) if rb else None, f(rb[2], 3) if rb else None, (("identity at h = 0" if h == 0 else f(rb[3], 1)) if rb else None),
                     f(rn[1], 3) if rn else None, f(rn[2], 3) if rn else None, f(rn[3], 1) if rn else None])
    tabs.append(N.stage(4, table("Cumulative government-purchases multipliers", ["Horizon (quarters)", "SVAR (BP)", "90% bootstrap band", "LP-IV (BP)", "s.e.", "First-stage F",
                                                                             "LP-IV (anticipated shock)", "s.e.", "First-stage F"], rows,
                                 f"Multiplier m(h) = sum of output responses / sum of purchase responses up to h, both scaled by potential output. SVAR: VAR({p}) with constant, purchases ordered first, {B} residual-bootstrap draws (seed {seed}). "
                                 "LP-IV: cumulative output on cumulative purchases instrumented by the shock, with lags of every variable as controls and Newey-West standard errors.")))
    hs = [r_[0] for r_ in bp_path]
    ser = [("SVAR (BP)", list(svar_m[:len(hs)])), ("LP-IV (BP)", [r_[1] for r_ in bp_path])]
    if news_path:
        ser.append(("LP-IV (anticipated shock)", [r_[1] for r_ in news_path][:len(hs)]))
    charts.append(chart("Cumulative multiplier by horizon", [str(h) for h in hs], ser, "quarters", "dollars of output per dollar of purchases"))
    charts.append(chart("SVAR responses to a Blanchard-Perotti purchases shock (share of potential output)", [str(h) for h in range(H + 1)],
                        [(f"{gname}", list(irf[:, 0])), (f"{yname}", list(irf[:, -1]))], "quarters", "share of potential output"))
    # ---------------------------------------------------------------- stage 5
    lbv = [acorr_ljungbox(U[:, j], lags=[8], return_df=True) for j in range(k)]
    lbp = [float(x["lb_pvalue"].iloc[0]) for x in lbv]
    jb = [float(stats.jarque_bera(U[:, j]).pvalue) for j in range(k)]
    diag = [N.vrow("VAR residual autocorrelation, Ljung-Box Q(8), smallest p over equations", min(float(x["lb_stat"].iloc[0]) for x in lbv), min(lbp), None,
                   "white" if min(lbp) >= 0.05 else "autocorrelated", "Lag length adequate." if min(lbp) >= 0.05 else "Add lags (Stage 6 row with 8 lags)."),
            N.vrow("VAR residual normality, Jarque-Bera, smallest p", None, min(jb), None, "normal" if min(jb) >= 0.05 else "fat tails (war quarters)",
                   "Bootstrap bands, not Gaussian bands, are reported (done)."),
            N.vrow("Blanchard-Perotti first stage, smallest F over horizons 1 and above", min(bpF), None, "10", "strong" if min(bpF) >= 10 else "weak at long horizons",
                   "Standard inference." if min(bpF) >= 10 else "Report long-horizon BP multipliers with care.")]
    ar_rows = []
    if news_path:
        diag.append(N.vrow(f"Anticipated shock first stage, smallest F over horizons", min_news_F, None, "10", "strong" if news_ok else "weak at some horizons",
                           "Standard inference." if news_ok else "Use the Anderson-Rubin intervals below for those horizons."))
        # Anderson-Rubin interval for the anticipated-shock multiplier at selected horizons
        for h in [x for x in (4, 8, 16) if x <= H]:
            M = np.column_stack([cy[h], cg[h], shock, C])
            ok = ~np.isnan(M).any(1)
            grid = np.linspace(-2, 5, 281)
            acc = []
            for m0 in grid:
                yy = cy[h][ok] - m0 * cg[h][ok]
                bb, ss, ee, VV = _hac_ols(yy, np.column_stack([C[ok], shock[ok]]), L)
                acc.append((bb[-1] / ss[-1]) ** 2 < 3.8415)
            acc = np.array(acc)
            if acc.any():
                inn = grid[acc]
                edge = acc[0] or acc[-1]
                ar_rows.append([str(h), f"[{N.num(inn.min(), 2)}, {N.num(inn.max(), 2)}]" + (" (reaches the grid edge)" if edge else ""), "valid whatever the instrument strength"])
            else:
                ar_rows.append([str(h), "empty", "no multiplier in [-2, 5] is consistent with the data"])
    tabs.append(N.stage(5, N.vtable("Diagnostics: VAR residuals and instrument strength by horizon", diag)))
    if ar_rows:
        tabs.append(N.stage(5, table("Anderson-Rubin 95% intervals for the anticipated-shock multiplier", ["Horizon", "Interval", "Note"], ar_rows,
                                     "HAC Anderson-Rubin test inverted over a grid of multipliers from -2 to 5 (Anderson and Rubin 1949)." )))
    charts.append(chart("First-stage F by horizon", [str(h) for h in hs], [("Blanchard-Perotti", [None] + bpF)] + ([("Anticipated shock", [r_[3] for r_ in news_path][:len(hs)])] if news_path else []), "quarters", "F"))
    # ---------------------------------------------------------------- stage 6
    hr = 8 if H >= 8 else H

    def m_at(path, h):
        r_ = row_of(path, h)
        return (r_[1], r_[2], r_[3]) if r_ else (None, None, None)
    rob = []

    def add(name, sl=None, p_=p, deg_=deg, notax=False, startlab=None):
        if deg_ != deg:
            pot2 = np.polyval(np.polyfit(tt, ly, deg_), tt)
            g2, y2 = np.exp(lg - pot2), np.exp(ly - pot2)
            t2 = np.exp(lt - pot2) if tname else None
        else:
            g2, y2, t2 = g, y, tx
        sv = [g2] + ([t2] if (tname and not notax) else []) + [y2]
        cc = [np.ones(T0)] + [_lags(v, j) for v in sv for j in range(1, p_ + 1)]
        cbp = np.column_stack(cc)
        b1 = _lp_iv_path(lambda h: cum(y2, h), lambda h: cum(g2, h), g2, cbp, hr, L, sl)
        out = [name, *[f(v, 3) for v in m_at(b1, hr)[:2]]]
        if shname:
            cn = np.column_stack(cc + [_lags(shock, j) for j in range(1, p_ + 1)])
            b2_ = _lp_iv_path(lambda h: cum(y2, h), lambda h: cum(g2, h), shock, cn, hr, L, sl)
            mm = m_at(b2_, hr)
            out += [f(mm[0], 3), f(mm[1], 3), f(mm[2], 1)]
        rob.append(out)
    add("Baseline")
    idx = np.arange(T0)
    for cut, nm in (("1955Q1", "Drop the Korean War (start 1955Q1)"), ):
        if cut in labels:
            add(nm, sl=idx >= labels.index(cut))
    if "2007Q4" in labels and labels.index("2007Q4") < T0 - hr - 2:
        add("End in 2007Q4 (before the financial crisis)", sl=idx <= labels.index("2007Q4"))
    add(f"{max(1, p // 2)} lags", p_=max(1, p // 2))
    add(f"{min(8, 2 * p)} lags", p_=min(8, 2 * p))
    add(f"Potential output: degree-{max(1, deg - 2)} polynomial", deg_=max(1, deg - 2))
    if tname:
        add("Without taxes in the system", notax=True)
    # BP traditional conversion: log responses times average Y/G (the Ramey-Zubairy critique)
    cols = ["Specification", f"LP-IV (BP), m({hr})", "s.e."] + ([f"LP-IV (anticipated), m({hr})", "s.e.", "First-stage F"] if shname else [])
    tabs.append(N.stage(6, table(f"Robustness of the {hr}-quarter cumulative multiplier", cols, rob,
                                 "Each row changes one choice. The Korean War build-up drives much of the identifying variation in early samples (Ramey 2011).")))
    # ---------------------------------------------------------------- stage 7 state dependence
    st_raw = _aligned(df, spec, labels, stname) if stname else None
    if st_raw is None:
        dy = np.r_[np.nan, np.diff(ly)] * 100
        st_raw = pd.Series(dy).rolling(7).mean().to_numpy()
        st_lab = f"7-quarter moving average of the growth of {yname} (computed)"
    else:
        st_lab = stname
    z = (st_raw - np.nanmean(st_raw)) / np.nanstd(st_raw)
    Fz = np.exp(-gam * z) / (1 + np.exp(-gam * z))
    Fl = _lags(Fz, 1)
    rec_share = float(np.nanmean(Fz[np.isfinite(Fz)] > 0.8))
    state_rows, srec, sexp = [], [], []
    inst_s = shock if (shname and lead.startswith("anticipated")) else g
    Cst = C if inst_s is shock else Cbp
    for h in range(H + 1):
        M = np.column_stack([cy[h], cg[h], inst_s, Fl, Cst])
        ok = ~np.isnan(M).any(1)
        if ok.sum() < 40:
            break
        Fo = Fl[ok]
        Cc = np.column_stack([Cst[ok] * Fo[:, None], Cst[ok] * (1 - Fo)[:, None]])
        X = np.column_stack([Cc, cg[h][ok] * Fo, cg[h][ok] * (1 - Fo)])
        Z = np.column_stack([Cc, inst_s[ok] * Fo, inst_s[ok] * (1 - Fo)])
        try:
            b, se, _, _, V, _ = _gmm(cy[h][ok], X, Z, L, steps=1)
        except Exception:
            break
        wq, pq = W.hac_wald(b[-2:], V[-2:, -2:], np.array([[1.0, -1.0]]))
        srec.append(b[-2]); sexp.append(b[-1])
        if h in show:
            state_rows.append([str(h), f(b[-2], 3), f(se[-2], 3), f(b[-1], 3), f(se[-1], 3), f(pq, 4)])
    tabs.append(N.stage(7, table(f"State-dependent cumulative multipliers ({'anticipated shock' if inst_s is shock else 'Blanchard-Perotti'})",
                                 ["Horizon", "Slack (recession) state", "s.e.", "Expansion state", "s.e.", "p-value, equal multipliers"], state_rows,
                                 f"States: F(z) = exp(-{gam} z) / (1 + exp(-{gam} z)) with z the standardised {st_lab}, lagged one quarter (Auerbach and Gorodnichenko 2012); "
                                 f"F > 0.8 (their recession definition) in {N.pct(rec_share, 0)} of quarters. Every control is interacted with the state, as in Ramey and Zubairy (2018).")))
    charts.append(chart("State-dependent cumulative multipliers", [str(h) for h in range(len(srec))], [("Slack state", srec), ("Expansion state", sexp)], "quarters", "multiplier"))
    # ---------------------------------------------------------------- stage 8
    mb, sb, Fb = m_at(bp_path, hr)
    mn, sn, Fn = m_at(news_path, hr) if news_path else (None, None, None)
    st8 = [r_ for r_ in state_rows if r_[0] == str(hr)]
    method = (f"We estimate cumulative government-purchases multipliers on quarterly data ({labels[p]} to {labels[-1]}). Following Ramey and Zubairy (2018), output and purchases are divided by potential output "
              f"(a degree-{deg} polynomial trend in log real GDP; Gordon and Krenn 2010), and the multiplier at horizon h is the coefficient from regressing cumulative output on cumulative purchases, "
              "instrumented by the fiscal shock, with " + f"{p} lags of every variable as controls and Newey-West standard errors. We identify shocks recursively (Blanchard and Perotti 2002)"
              + (f" and with the anticipated-spending shock {shname}" if shname else "") + f", report a VAR({p}) with bootstrap bands as a benchmark, and allow the multiplier to differ between slack and expansion states "
              "defined by a logistic function of lagged output growth (Auerbach and Gorodnichenko 2012).")
    results = (f"The {hr}-quarter cumulative multiplier is {N.num(mb, 2)} (s.e. {N.num(sb, 2)}) under the recursive identification"
               + (f" and {N.num(mn, 2)} (s.e. {N.num(sn, 2)}, first-stage F {N.num(Fn, 1)}) with the anticipated-spending shock" if mn is not None else "")
               + f"; the SVAR gives {N.num(svar_m[hr], 2)} with a 90% band of [{N.num(lo[hr], 2)}, {N.num(hi[hr], 2)}]. "
               + (f"The Ramey test {'finds' if anticip else 'does not find'} that the recursive shock is anticipated ({N.pv(ramey)}). " if ramey is not None else "")
               + (f"In the slack state the multiplier is {st8[0][1]} against {st8[0][3]} in expansions; the test of equality gives p = {st8[0][5]}." if st8 else ""))
    limits = ("The multiplier is an average over the episodes that drive the identifying variation, mostly military build-ups, and may not apply to transfers or to spending at the zero lower bound. "
              "State dependence rests on a smooth-transition index whose curvature is fixed, and the slack state contains few quarters. Potential output from a polynomial is a modelling choice; "
              "Stage 6 shows how much it matters.")
    referee = [("Is the shock anticipated?", "Stage 2 Ramey test; Stage 4 compares the two identifications."),
               ("Did you convert log responses with an average Y/G ratio?", "No: Gordon-Krenn scaling (Stage 1); Ramey and Zubairy (2018) show the conversion biases multipliers upwards."),
               ("Are the instruments strong at every horizon?", "Stage 5 first-stage F by horizon and the Anderson-Rubin intervals."),
               ("Is it driven by the Korean War?", "Stage 6 row that starts in 1955Q1."),
               ("Are multipliers larger in recessions?", "Stage 7 state-dependent table and its equality test.")]
    exhibits = [("Table 1", "Pre-tests and the Ramey anticipation test", "Stage 2"), ("Table 2", "Cumulative multipliers by identification and horizon", "Stage 4"),
                ("Table 3", "Robustness", "Stage 6"), ("Table 4", "State-dependent multipliers", "Stage 7"), ("Figure 1", "Multiplier paths", "Stage 4 chart"),
                ("Figure 2", "First-stage F by horizon", "Stage 5 chart"), ("Figure 3", "Slack against expansion", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("fiscal_mult", spec, seed)
    summary = [stat("Quarters", T0), stat(f"Multiplier at {hr}q (BP, LP-IV)", mb, 3), stat(f"Multiplier at {hr}q (anticipated)", mn, 3), stat(f"SVAR multiplier at {hr}q", float(svar_m[hr]), 3),
               stat("Ramey anticipation p", ramey, 4), stat("Min first-stage F (anticipated)", min_news_F, 2)]
    notes = ["Nine stages: design and Gordon-Krenn scaling, trend and shock-validity tests with the Ramey anticipation test, identification tree, SVAR and LP-IV multipliers, diagnostics and Anderson-Rubin intervals, "
             "robustness, state dependence, paper kit, reproducibility.",
             "References: Blanchard and Perotti (2002), Quarterly Journal of Economics 117, 1329-1368; Ramey (2011), Quarterly Journal of Economics 126, 1-50; Auerbach and Gorodnichenko (2012), "
             "American Economic Journal: Economic Policy 4(2), 1-27; Ramey and Zubairy (2018), Journal of Political Economy 126, 850-901; Gordon and Krenn (2010), NBER Working Paper 16380; "
             "Jorda (2005), American Economic Review 95, 161-182."]
    return result("fiscal_mult", f"Fiscal multipliers: {yname} and {gname}", T0, summary, tabs, charts, notes)


# ==================================================================================================== 14 fiscal reaction and debt sustainability
def _thresh_sup_f(y, X, q, trim=0.15):
    """Hansen (2000) threshold sup-F: split every coefficient at q <= gamma. Returns (supF, gamma, ssr0)."""
    n = len(y)
    b0 = np.linalg.lstsq(X, y, rcond=None)[0]
    ssr0 = float(np.sum((y - X @ b0) ** 2))
    qs = np.sort(q)
    lo, hi = int(np.floor(trim * n)), int(np.ceil((1 - trim) * n))
    best = (-np.inf, None)
    for gmm_ in np.unique(qs[lo:hi]):
        D = (q <= gmm_).astype(float)
        Xg = np.column_stack([X * D[:, None], X * (1 - D)[:, None]])
        b = np.linalg.lstsq(Xg, y, rcond=None)[0]
        ssr = float(np.sum((y - Xg @ b) ** 2))
        Fv = n * (ssr0 - ssr) / ssr
        if Fv > best[0]:
            best = (Fv, float(gmm_))
    return best[0], best[1], ssr0


def fiscal_react(df, spec):
    pbn = need(spec, "primary_balance", "primary balance (% of GDP)")
    dn = need(spec, "debt", "debt (% of GDP)")
    rn = need(spec, "interest", "effective nominal interest rate (%)")
    gn = need(spec, "growth", "nominal GDP growth (%)")
    gapn = spec.get("gap") or None
    gvn = spec.get("gvar") or None
    revn, outn = spec.get("revenue") or None, spec.get("outlays") or None
    distinct([pbn], [dn], [rn], [gn], [gapn] if gapn else [], [gvn] if gvn else [], [revn] if revn else [], [outn] if outn else [])
    tcol = spec.get("time")
    H = int_option(spec, "horizon", 10, 3, 30, "Projection horizon (periods)")
    S = int_option(spec, "sims", 2000, 200, 20000, "Simulated debt paths")
    seed = N.seed_of(spec, 1998)
    B = int_option(spec, "boot", 499, 99, 4999, "Bootstrap replications (threshold test)")
    base = df.copy()
    if tcol:
        base = base.sort_values(tcol).reset_index(drop=True)
    labs_all = base[tcol].astype(str).tolist() if tcol else [str(i + 1) for i in range(len(base))]
    col = lambda c: pd.to_numeric(base[c], errors="coerce").to_numpy(float) if c else None
    pb, debt, ir, gr = col(pbn), col(dn), col(rn), col(gn)
    gap, gv, rev, outl = col(gapn), col(gvn), col(revn), col(outn)
    dlag = _lags(debt, 1)
    pbl = _lags(pb, 1)
    regs = [dlag] + ([gap] if gapn else []) + ([gv] if gvn else [])
    M = np.column_stack([pb] + regs + [pbl])
    ok = ~np.isnan(M).any(1)
    T = int(ok.sum())
    if T < 25:
        raise OESError("The fiscal reaction workflow needs at least 25 periods with the primary balance, lagged debt and the controls.")
    labs = [l for l, o in zip(labs_all, ok) if o]
    rnames = [f"{dn}(t-1)"] + ([gapn] if gapn else []) + ([gvn] if gvn else [])
    y = pb[ok]
    X = np.column_stack([np.ones(T)] + [r_[ok] for r_ in regs])
    L = int_option(spec, "hac", 2, 0, 8, "Newey-West lags")
    freq, ppy = N.frequency_of(labs)
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.ts_design(
        f"Does the primary balance respond to debt strongly enough to keep {dn} from exploding (Bohn's test), does the response fade at high debt (fiscal fatigue), and how much fiscal space is left?",
        labs, T, X.shape[1], 50,
        extra=[("Reaction function", f"{pbn}(t) = c + rho {dn}(t-1)" + (f" + alpha {gapn}(t)" if gapn else "") + (f" + beta {gvn}(t)" if gvn else "") + " + e(t)",
                "rho > 0 is a sufficient condition for solvency (Bohn 1998); the controls remove the cycle and temporary spending."),
               ("Debt dynamics", f"d(t) = (1 + i) / (1 + g) d(t-1) - pb(t) + stock-flow adjustment", f"i = {rn}, g = {gn}; used for the decomposition, the debt limit and the projections in Stage 7."),
               ("Latest debt ratio", f"{N.num(debt[np.isfinite(debt)][-1], 1)} ({labs_all[int(np.where(np.isfinite(debt))[0][-1])]})", "Starting point of the projections.")],
        warnings=[(T < 60, (f"Only {T} periods for the reaction function", "Nonlinear and threshold versions have little power; read their tests as indicative and rely on the linear coefficient and its robustness."))])))
    # ---------------------------------------------------------------- stage 2
    from statsmodels.tsa.stattools import adfuller, kpss, coint
    from statsmodels.stats.diagnostic import acorr_breusch_godfrey, linear_reset
    import statsmodels.api as sm
    dd = debt[np.isfinite(debt)]
    pp = pb[np.isfinite(pb)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a_d = adfuller(dd, regression="c", autolag="AIC", maxlag=min(4, len(dd) // 5))
        k_d = kpss(dd, regression="c", nlags="auto")
        a_dd = adfuller(np.diff(dd), regression="c", autolag="AIC", maxlag=min(4, len(dd) // 5))
        a_p = adfuller(pp, regression="c", autolag="AIC", maxlag=min(4, len(pp) // 5))
    ols = sm.OLS(y, X).fit()
    try:
        rs = linear_reset(ols, power=3, use_f=True)
        reset_f, reset_p = float(rs.fvalue), float(rs.pvalue)
    except Exception:
        reset_f = reset_p = None
    # threshold in lagged debt, residual-bootstrap p-value (Hansen 1996)
    q = dlag[ok]
    supF, gstar, _ = _thresh_sup_f(y, X, q)
    rng = np.random.default_rng(seed)
    e0 = ols.resid
    cnt = 0
    for _ in range(B):
        yb = ols.fittedvalues + rng.choice(e0, T, replace=True)
        Fb, _, _ = _thresh_sup_f(yb, X, q)
        cnt += Fb >= supF
    p_thr = (cnt + 1) / (B + 1)
    pre = [N.vrow(f"ADF on {dn}", float(a_d[0]), float(a_d[1]), f(a_d[4]["5%"], 3), "stationary" if a_d[1] < 0.05 else "unit root not rejected",
                  "Stationary debt satisfies the no-Ponzi condition in the Hamilton-Flavin sense." if a_d[1] < 0.05 else
                  "Non-stationary debt does not by itself prove insolvency; Bohn's test (Stage 4) is the sufficient condition."),
           N.vrow(f"KPSS on {dn} (H0: stationary)", float(k_d[0]), float(k_d[1]), f(k_d[3]["5%"], 3), "stationary" if k_d[1] >= 0.05 else "not stationary",
                  "Agrees with the ADF." if (k_d[1] >= 0.05) == (a_d[1] < 0.05) else "ADF and KPSS disagree: short samples have little power; lean on the reaction function."),
           N.vrow(f"ADF on the change in {dn}", float(a_dd[0]), float(a_dd[1]), f(a_dd[4]["5%"], 3), "stationary" if a_dd[1] < 0.05 else "unit root not rejected",
                  "Debt is at most I(1)." if a_dd[1] < 0.05 else "Debt may be I(2): explosive dynamics; treat the sustainability verdict with caution."),
           N.vrow(f"ADF on {pbn}", float(a_p[0]), float(a_p[1]), f(a_p[4]["5%"], 3), "stationary" if a_p[1] < 0.05 else "persistent",
                  "OLS levels regression is standard." if a_p[1] < 0.05 else "Persistent primary balance: Stage 4 adds its lag and reports the long-run response.")]
    if revn and outn:
        mk = np.isfinite(rev) & np.isfinite(outl)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            eg = coint(rev[mk], outl[mk], trend="c", maxlag=2, autolag=None)
        bh, seh, _, _ = _hac_ols(rev[mk], np.column_stack([np.ones(mk.sum()), outl[mk]]), L)
        tb1 = (bh[1] - 1) / seh[1]
        pre += [N.vrow(f"Engle-Granger cointegration of {revn} and {outn} (Hakkio and Rush 1991)", float(eg[0]), float(eg[1]), f(eg[2][1], 3),
                       "cointegrated" if eg[1] < 0.05 else "no cointegration", "Revenue and spending share a long-run path: a weak form of sustainability holds." if eg[1] < 0.05 else
                       "No long-run link between revenue and spending in this sample: a warning sign the reaction function must offset."),
                N.vrow(f"Slope of {revn} on {outn} equals one (HAC t)", float(tb1), float(2 * stats.norm.sf(abs(tb1))), "1.960", f"slope = {N.num(bh[1], 3)}" + (", differs from 1" if abs(tb1) > 1.96 else ", not different from 1"),
                       "Strong-form sustainability needs a slope of one when spending includes interest." if abs(tb1) > 1.96 else "Consistent with strong-form sustainability.")]
    pre += [N.vrow("Ramsey RESET on the linear reaction function (powers 2 and 3)", reset_f, reset_p, None, "nonlinear" if reset_p is not None and reset_p < 0.05 else "linear adequate",
                   "Estimate the cubic fiscal-fatigue model (Stage 4)." if reset_p is not None and reset_p < 0.05 else "Linear model adequate; the cubic and threshold versions stay as checks."),
            N.vrow(f"Hansen threshold sup-F in {dn}(t-1)", supF, p_thr, None, f"threshold at {N.num(gstar, 1)}" if p_thr < 0.05 else "no threshold",
                   "Report the two regimes." if p_thr < 0.05 else "One regime is enough.", nd=3)]
    tabs.append(N.stage(2, W.descriptives(pd.DataFrame({pbn: y, f"{dn}(t-1)": q}), [pbn, f"{dn}(t-1)"], labs)))
    tabs.append(N.stage(2, N.vtable("Pre-tests: stationarity of debt, long-run budget balance, nonlinearity", pre,
                                    f"Threshold p-value from {B} residual-bootstrap replications (seed {seed}), 15% trimming; Hansen (1996, 2000).")))
    # ---------------------------------------------------------------- stage 3
    pers = a_p[1] >= 0.05
    nonlin = (reset_p is not None and reset_p < 0.05)
    thr = p_thr < 0.05
    tabs.append(N.stage(3, N.tree_table([
        ("Is the primary balance persistent?", f"ADF p = {N.num(a_p[1], 3)}", "yes" if pers else "no", "add its lag; report rho / (1 - phi)" if pers else "static Bohn regression"),
        ("Is the response nonlinear in debt?", f"RESET {N.pv(reset_p)}" if reset_p is not None else "n.a.", "yes" if nonlin else "no", "cubic fiscal-fatigue model (Ghosh et al. 2013)" if nonlin else "linear"),
        ("Is there a debt threshold?", f"sup-F bootstrap p = {N.num(p_thr, 3)}", "yes" if thr else "no", f"split at {N.num(gstar, 1)}" if thr else "one regime"),
        ("Inference", f"{T} periods, serially correlated errors likely", "HAC", f"Newey-West with {L} lags"),
        ("Lead model", "", "dynamic Bohn regression" if pers else "static Bohn regression", "cubic and threshold versions reported for the debt limit")])))
    # ---------------------------------------------------------------- stage 4
    b1, se1, e1, V1 = _hac_ols(y, X, L)
    Xd = np.column_stack([X, pbl[ok]])
    b2_, se2_, e2, V2_ = _hac_ols(y, Xd, L)
    phi = b2_[-1]
    lr = b2_[1] / (1 - phi) if phi < 0.98 else np.nan
    gl = np.array([0, 1 / (1 - phi), 0] + [0] * (Xd.shape[1] - 3), float)
    gl[-1] = b2_[1] / (1 - phi) ** 2
    se_lr = float(np.sqrt(gl @ V2_ @ gl)) if phi < 0.98 else np.nan
    dc = q
    Xc = np.column_stack([X, dc ** 2 / 100, dc ** 3 / 10000])
    b3, se3, e3, V3 = _hac_ols(y, Xc, L)
    wcub, pcub = W.hac_wald(b3[-2:], V3[-2:, -2:], np.eye(2))
    names = ["constant"] + rnames
    rows = []
    for i, nm in enumerate(names):
        rows.append([nm, f(b1[i], 4), f(se1[i], 4), f(b2_[i], 4), f(se2_[i], 4), f(b3[i], 4), f(se3[i], 4)])
    rows.append([f"{pbn}(t-1)", None, None, f(phi, 4), f(se2_[-1], 4), None, None])
    rows.append([f"{dn}(t-1)^2 / 100", None, None, None, None, f(b3[-2], 4), f(se3[-2], 4)])
    rows.append([f"{dn}(t-1)^3 / 10000", None, None, None, None, f(b3[-1], 4), f(se3[-1], 4)])
    rows.append(["Long-run debt response rho / (1 - phi)", None, None, f(lr, 4), f(se_lr, 4), None, None])
    rows.append(["R-squared", f(1 - np.var(e1) / np.var(y), 3), None, f(1 - np.var(e2) / np.var(y), 3), None, f(1 - np.var(e3) / np.var(y), 3), None])
    tabs.append(N.stage(4, table(f"Fiscal reaction functions ({T} periods, {labs[0]} to {labs[-1]})", ["Term", "Static Bohn", "HAC s.e.", "Dynamic", "HAC s.e.", "Cubic (fiscal fatigue)", "HAC s.e."], rows,
                                 f"Bohn (1998) static model; dynamic model with the lagged balance (Ghosh et al. 2013); cubic terms jointly: Wald = {N.num(wcub, 2)}, {N.pv(pcub)}.")))
    reg_rows = []
    for nm_, m_ in ((f"{dn}(t-1) <= {N.num(gstar, 1)}", q <= gstar), (f"{dn}(t-1) > {N.num(gstar, 1)}", q > gstar)):
        if m_.sum() >= X.shape[1] + 4:
            bq_, sq_, _, _ = _hac_ols(y[m_], X[m_], L)
            reg_rows.append([nm_, int(m_.sum()), f(bq_[1], 4), f(sq_[1], 4), f(float(stats.norm.sf(bq_[1] / sq_[1])), 4)])
    if reg_rows:
        tabs.append(N.stage(4, table(f"Threshold regimes in lagged debt (split at {N.num(gstar, 1)}, Stage 2)", ["Regime", "Periods", "rho", "HAC s.e.", "p-value (rho > 0)"], reg_rows,
                                     "Each regime re-estimates the static model; with few periods per regime read the signs, not the significance.")))
    rho, t_rho = b1[1], b1[1] / se1[1]
    p_rho = float(stats.norm.sf(t_rho))
    tabs.append(N.stage(4, N.vtable("Bohn's sustainability test", [
        N.vrow("H0: rho <= 0 against rho > 0 (static model, one-sided HAC t)", float(t_rho), p_rho, "1.645", "sustainable response" if p_rho < 0.05 else ("debt-increasing response (rho significantly below zero)" if t_rho < -1.645 else "no significant response"),
               "The primary balance rises with debt: the sufficient condition for solvency holds in-sample." if p_rho < 0.05 else
               ("The balance fell as debt rose: deficits fed debt in this sample, the opposite of Bohn's condition; see the trend and subsample rows in Stage 6." if t_rho < -1.645 else
                "No evidence that the balance corrects debt; check the dynamic model, the robustness rows and the projections.")),
        N.vrow("H0: long-run response <= 0 (dynamic model)", float(lr / se_lr) if np.isfinite(lr) and se_lr > 0 else None,
               float(stats.norm.sf(lr / se_lr)) if np.isfinite(lr) and se_lr > 0 else None, "1.645",
               "sustainable in the long run" if np.isfinite(lr) and se_lr > 0 and lr / se_lr > 1.645 else "not significant", "Same reading for the persistent balance.")])))
    # ---------------------------------------------------------------- stage 5
    bg = acorr_breusch_godfrey(ols, nlags=2)
    jbp = float(stats.jarque_bera(e1).pvalue)
    path, up, cross = W.cusum(e1, X)
    infl = ols.get_influence()
    cook = infl.cooks_distance[0]
    top = int(np.argmax(cook))
    diag = [N.vrow("Breusch-Godfrey LM, 2 lags", float(bg[0]), float(bg[1]), f(stats.chi2.ppf(0.95, 2), 3), "autocorrelated" if bg[1] < 0.05 else "no autocorrelation",
                   "HAC standard errors (used) or the dynamic model." if bg[1] < 0.05 else "No action.", dist="chi2", df=2),
            N.vrow("Jarque-Bera normality", float(stats.jarque_bera(e1).statistic), jbp, f(stats.chi2.ppf(0.95, 2), 3), "normal" if jbp >= 0.05 else "non-normal (crisis years)",
                   "Fine." if jbp >= 0.05 else "Check the robustness row that drops the outlying years."),
            N.vrow("CUSUM (path / 5% bound, maximum)", float(np.max(np.abs(path) / up)), None, "1.000", "unstable" if cross else "stable", "Split the sample." if cross else "No instability detected."),
            N.vrow("Largest Cook's distance", float(cook[top]), None, f"{N.num(4 / T, 3)} (4/T)", f"{labs[top]} is influential" if cook[top] > 4 / T else "no influential year",
                   f"Re-estimate without {labs[top]} (Stage 6)." if cook[top] > 4 / T else "No action.")]
    tabs.append(N.stage(5, N.vtable("Diagnostics of the static reaction function", diag)))
    charts.append(chart(f"{pbn} and the static reaction-function fit", labs, [(pbn, list(y)), ("fitted", list(X @ b1))], "", "% of GDP"))
    # ---------------------------------------------------------------- stage 6
    rob = []

    def rrow(nm, sel=None, Xalt=None):
        Xa = X if Xalt is None else Xalt
        s_ = np.ones(T, bool) if sel is None else sel
        if s_.sum() < Xa.shape[1] + 8:
            return
        bb, ss, _, _ = _hac_ols(y[s_], Xa[s_], L)
        rob.append([nm, int(s_.sum()), f(bb[1], 4), f(ss[1], 4), f(float(stats.norm.sf(bb[1] / ss[1])), 4)])
    rrow("Baseline (static)")
    rrow(f"Without {labs[top]} (most influential)", np.arange(T) != top)
    big = np.abs(e1) > 2.5 * np.std(e1)
    if big.any() and big.sum() < T // 5:
        rrow("Without residual outliers (|e| > 2.5 s.d.): " + ", ".join(np.array(labs)[big]), ~big)
    if gvn:
        rrow(f"Without {gvn}", Xalt=np.column_stack([X[:, :1], X[:, 1:2]] + ([X[:, 2:3]] if gapn else [])))
    if gapn:
        rrow(f"Without {gapn}", Xalt=np.column_stack([X[:, :2]] + ([X[:, 3:4]] if gvn and X.shape[1] > 3 else [])))
    rrow("With a linear trend", Xalt=np.column_stack([X, np.arange(T)]))
    half = T // 2
    rrow(f"First half ({labs[0]} to {labs[half - 1]})", np.arange(T) < half)
    rrow(f"Second half ({labs[half]} to {labs[-1]})", np.arange(T) >= half)
    tabs.append(N.stage(6, table("Robustness of the debt response rho", ["Specification", "Periods", "rho", "HAC s.e.", "p-value (rho > 0)"], rob)))
    # ---------------------------------------------------------------- stage 7
    # (a) historical decomposition of the change in debt
    mk = np.isfinite(debt) & np.isfinite(_lags(debt, 1)) & np.isfinite(ir) & np.isfinite(gr) & np.isfinite(pb)
    dl_ = _lags(debt, 1)
    ig = ((ir - gr) / 100) / (1 + gr / 100) * dl_
    sfa = (debt - dl_) - ig + pb
    dec = []
    idx = np.where(mk)[0]
    for chunk in np.array_split(idx, min(4, max(1, len(idx) // 8))):
        if len(chunk) == 0:
            continue
        dec.append([f"{labs_all[chunk[0]]} to {labs_all[chunk[-1]]}", f(np.sum(debt[chunk] - dl_[chunk]), 2), f(np.sum(ig[chunk]), 2), f(np.sum(-pb[chunk]), 2), f(np.sum(sfa[chunk]), 2)])
    tabs.append(N.stage(7, table("Decomposition of the change in debt", ["Period", "Change in debt", "Interest-growth effect", "Primary deficit", "Stock-flow adjustment"], dec,
                                 "Change = (i - g) / (1 + g) d(t-1) - pb(t) + SFA; points of GDP, summed over each period. The SFA is the residual.")))
    # (b) debt limit and fiscal space (Ghosh et al. 2013): largest debt where the cubic response meets the interest-growth line
    last = int(np.where(np.isfinite(debt))[0][-1])
    d0 = float(debt[last])
    recent = [i for i in range(max(0, last - 4), last + 1) if np.isfinite(ir[i]) and np.isfinite(gr[i])]
    ibar, gbar = float(np.mean(ir[recent])), float(np.mean(gr[recent]))
    rgap = (ibar - gbar) / 100 / (1 + gbar / 100)
    grid = np.linspace(0, 250, 2501)
    resp = b3[0] + b3[1] * grid + b3[-2] * grid ** 2 / 100 + b3[-1] * grid ** 3 / 10000
    diff = resp - rgap * grid
    cross_up = [grid[i] for i in range(1, len(grid)) if diff[i - 1] >= 0 > diff[i]]
    lim = cross_up[-1] if cross_up else None
    lim_rows = [["Interest-growth differential used (average of the last 5 periods)", f"i = {N.num(ibar, 2)}%, g = {N.num(gbar, 2)}%", f"(i - g)/(1 + g) = {N.num(rgap * 100, 2)} points per 100 of debt"],
                ["Debt limit (cubic response meets the interest-growth line from above)", f(lim, 1) if lim is not None else "none in 0 to 250",
                 "beyond it the primary balance can no longer keep pace with interest" if lim is not None else ("the response stays above the line: no limit within the range" if diff[-1] > 0 else "the response is below the line everywhere: no stable debt level")],
                *([["Reading when i is below g", "negative differential", "any primary balance above (i - g)/(1 + g) d, even a deficit, stabilises debt; the limit is where the estimated response falls below that line"]] if rgap < 0 else []),
                ["Fiscal space (limit minus latest debt)", f(lim - d0, 1) if lim is not None else "not defined", f"latest debt {N.num(d0, 1)}"]]
    tabs.append(N.stage(7, table("Debt limit and fiscal space (Ghosh, Kim, Mendoza, Ostry and Qureshi 2013)", ["Quantity", "Value", "Meaning"], lim_rows,
                                 "Uses the cubic reaction function of Stage 4 with the cyclical controls at zero; a point estimate without sampling uncertainty.")))
    charts.append(chart("Primary-balance response against the interest-growth line", [f(v, 0) for v in grid[::50]],
                        [("cubic reaction function", list(resp[::50])), ("(i - g)/(1 + g) d", list(rgap * grid[::50]))], f"{dn} (% of GDP)", "% of GDP"))
    # (c) stochastic projections with the linear (static) reaction function
    hist = np.where(np.isfinite(ir) & np.isfinite(gr))[0]
    di = np.diff(ir[hist])
    dg = gr[hist] - np.mean(gr[hist])
    eres = e1
    paths = np.zeros((S, H + 1))
    paths[:, 0] = d0
    m = min(len(dg) - 1, len(eres), len(di))
    for s_ in range(S):
        dcur = d0
        icur = ibar
        for h in range(1, H + 1):
            j = rng.integers(0, m)
            icur = icur + di[-m:][j] * 0.5
            gcur = gbar + dg[-m:][j]
            pbh = b1[0] + b1[1] * dcur + eres[-m:][j]
            dcur = (1 + icur / 100) / (1 + gcur / 100) * dcur - pbh
            paths[s_, h] = dcur
    pct_ = {k_: np.percentile(paths, k_, 0) for k_ in (10, 50, 90)}
    p_up = float(np.mean(paths[:, -1] > d0))
    det = [d0]
    for h in range(1, H + 1):
        det.append((1 + ibar / 100) / (1 + gbar / 100) * det[-1] - (b1[0] + b1[1] * det[-1]))
    hz = [str(h) for h in range(H + 1)]
    charts.append(chart(f"Debt projections: baseline and stochastic fan ({S} paths)", hz,
                        [("baseline", det), ("10th percentile", list(pct_[10])), ("median", list(pct_[50])), ("90th percentile", list(pct_[90]))], "periods ahead", f"{dn} (% of GDP)"))
    tabs.append(N.stage(7, table("Debt projections", ["Horizon", "Baseline", "10th percentile", "Median", "90th percentile"],
                                 [[str(h), f(det[h], 1), f(pct_[10][h], 1), f(pct_[50][h], 1), f(pct_[90][h], 1)] for h in sorted({0, H // 2, H})],
                                 f"Baseline: i and g at their recent averages, primary balance from the static reaction function with the controls at zero. Fan: {S} paths drawing jointly "
                                 f"the reaction-function residual, the growth deviation and half the historical change in the interest rate (seed {seed}). "
                                 f"Probability that debt is higher after {H} periods: {N.pct(p_up, 0)}.")))
    # ---------------------------------------------------------------- stage 8
    method = (f"We estimate fiscal reaction functions in the spirit of Bohn (1998) on {freq} data from {labs[0]} to {labs[-1]}: the primary balance in percent of GDP on lagged debt"
              + (f", the output gap ({gapn})" if gapn else "") + (f" and temporary spending ({gvn})" if gvn else "") + ", with Newey-West standard errors. We add the lagged balance to capture persistence and "
              "a cubic in debt to test for fiscal fatigue (Ghosh et al. 2013), test for a debt threshold with Hansen's bootstrap sup-F, and use the debt-dynamics identity to decompose past changes, "
              "compute the debt limit and project debt deterministically and stochastically.")
    results = (f"The primary balance responds to lagged debt with rho = {N.num(rho, 3)} (HAC s.e. {N.num(se1[1], 3)}; one-sided {N.pv(p_rho)}), "
               + ("so Bohn's sufficient condition for sustainability holds in-sample. " if p_rho < 0.05 else ("so the balance moved against debt and Bohn's condition is rejected in this sample. " if t_rho < -1.645 else "so Bohn's condition is not supported in this sample. "))
               + (f"With the lagged balance (phi = {N.num(phi, 2)}) the long-run response is {N.num(lr, 3)}. " if np.isfinite(lr) else "")
               + f"The cubic terms are {'jointly significant' if pcub < 0.05 else 'not jointly significant'} ({N.pv(pcub)}) and the threshold test gives p = {N.num(p_thr, 3)}. "
               + (f"The implied debt limit is {N.num(lim, 0)} percent of GDP, leaving fiscal space of {N.num(lim - d0, 0)} points. " if lim is not None else "The cubic response gives no finite debt limit in the range considered. ")
               + f"Over {H} periods the median projected debt ratio is {N.num(pct_[50][-1], 1)} (80% band {N.num(pct_[10][-1], 1)} to {N.num(pct_[90][-1], 1)}).")
    limits = ("Bohn's test is a sufficient, not a necessary, condition and is backward-looking: it says the past response was stabilising, not that it will continue. The sample is short, so "
              "the nonlinear terms and the threshold are imprecise, and the debt limit carries no confidence band. The fan chart resamples history and ignores the feedback from debt to interest rates.")
    referee = [("Is the positive response driven by the cycle?", "Stage 4 controls and the Stage 6 rows without them."),
               ("Is debt stationary?", "Stage 2 ADF and KPSS; Bohn's test does not need it."),
               ("Is there fiscal fatigue?", "Stage 2 RESET and threshold tests; Stage 4 cubic model; Stage 7 debt limit."),
               ("Are crisis years driving the result?", "Stage 5 influence diagnostics and the Stage 6 rows that drop them."),
               ("What happens if interest rates rise?", "Stage 7 debt limit uses the recent interest-growth differential; the fan chart draws interest-rate changes.")]
    exhibits = [("Table 1", "Stationarity and long-run budget tests", "Stage 2"), ("Table 2", "Reaction functions and Bohn's test", "Stage 4"), ("Table 3", "Robustness of rho", "Stage 6"),
                ("Table 4", "Decomposition of debt changes", "Stage 7"), ("Table 5", "Debt limit and fiscal space", "Stage 7"), ("Figure 1", "Response against the interest-growth line", "Stage 7 chart"),
                ("Figure 2", "Debt fan chart", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("fiscal_react", spec, seed)
    summary = [stat("Periods", T), stat("rho (debt response)", float(rho), 4), stat("Bohn p (one-sided)", p_rho, 4), stat("Long-run response", lr, 4),
               stat("Debt limit", lim, 1), stat(f"Median debt in {H} periods", float(pct_[50][-1]), 1)]
    notes = ["Nine stages: design, stationarity and long-run budget tests, model tree, Bohn regressions, diagnostics, robustness, decomposition, debt limit and projections, paper kit, reproducibility.",
             "References: Bohn (1998), Quarterly Journal of Economics 113, 949-963; Hamilton and Flavin (1986), American Economic Review 76, 808-819; Hakkio and Rush (1991), Economic Inquiry 29, 429-445; "
             "Ghosh, Kim, Mendoza, Ostry and Qureshi (2013), Economic Journal 123, F4-F30; Hansen (1996), Econometrica 64, 413-430; Hansen (2000), Econometrica 68, 575-603."]
    return result("fiscal_react", f"Fiscal reaction function and debt sustainability: {pbn} on {dn}", T, summary, tabs, charts, notes)


# ==================================================================================================== 15 high-frequency monetary surprises
def _pc1(R):
    """First principal component of standardised columns, sign set so that loadings sum positive. Returns score, loadings, share."""
    Z = (R - R.mean(0)) / R.std(0, ddof=1)
    w, v = np.linalg.eigh(np.cov(Z.T))
    o = np.argsort(w)[::-1]
    w, v = w[o], v[:, o]
    l1 = v[:, 0] * np.sign(v[:, 0].sum())
    return Z @ l1, l1, w / w.sum(), Z, v


def _jk_rotation(pc, sp):
    """Jarocinski-Karadi decompositions. Poor man's: a surprise is monetary policy if pc and sp move in opposite directions.
    Median rotation: rotations of the Cholesky factor of cov(pc, sp) whose first shock raises pc and lowers sp and whose second raises both."""
    mp_pm = np.where(pc * sp < 0, pc, 0.0)
    cbi_pm = pc - mp_pm
    X = np.column_stack([pc, sp])
    S = np.cov(X.T)
    P = np.linalg.cholesky(S)
    ok = []
    for th in np.linspace(0, 2 * np.pi, 3601)[:-1]:
        Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        A = P @ Q
        if A[0, 0] > 0 and A[1, 0] < 0 and A[0, 1] > 0 and A[1, 1] > 0:
            ok.append(th)
    if not ok:
        return mp_pm, cbi_pm, None, None, 0
    th = float(np.median(ok))
    Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    A = P @ Q
    E = np.linalg.solve(A, (X - 0).T).T             # structural shocks (unit variance)
    mp_med = A[0, 0] * E[:, 0]
    cbi_med = A[0, 1] * E[:, 1]
    return mp_pm, cbi_pm, mp_med, cbi_med, len(ok)


def hf_surprises(df, spec):
    tname = need(spec, "time", "date-time of the announcement")
    rates = as_list(need(spec, "rates", "interest-rate surprises (near-term futures)"))
    sname = need(spec, "stock", "stock-price surprise")
    outc = as_list(spec.get("outcomes"))
    preds = as_list(spec.get("predictors"))
    schn = spec.get("scheduled") or None
    scale_to = spec.get("scale_to") or rates[-1]
    distinct(rates, [sname], outc, preds, [schn] if schn else [])
    if len(rates) < 2:
        raise OESError("Give at least two interest-rate surprises (for example MP1, FF4, ED2, ED3, ED4).")
    d0 = df.copy()
    d0["_t"] = pd.to_datetime(d0[tname], errors="coerce")
    d0 = d0.sort_values("_t").reset_index(drop=True)
    for c in rates + [sname] + outc + preds + ([schn] if schn else []):
        if c not in d0.columns:
            raise OESError(f"Column {c} is not in the data.")
        d0[c] = pd.to_numeric(d0[c], errors="coerce")
    d = d0.dropna(subset=rates + [sname]).reset_index(drop=True)
    n = len(d)
    if n < 60:
        raise OESError("The high-frequency workflow needs at least 60 announcements with every rate surprise and the stock surprise.")
    labs = d["_t"].dt.strftime("%Y-%m-%d").tolist()
    R = d[rates].to_numpy(float)
    sp = d[sname].to_numpy(float)
    seed = N.seed_of(spec, 2020)
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    rows = [("Data structure", f"event study: {n} announcements with complete surprises", "Each row is one announcement; surprises are price changes in a narrow window around it."),
            ("Sample", f"{labs[0]} to {labs[-1]}", f"{len(d0)} announcements in the file, {len(d0) - n} dropped for missing surprises"),
            ("Rate surprises", ", ".join(rates), "Their common component is the policy surprise; near-term contracts capture the current and expected path of the policy rate."),
            ("Stock surprise", sname, "Its co-movement with the rate surprise separates policy news from information about the economy (Jarocinski and Karadi 2020)."),
            ("Scale", f"policy factor scaled to the standard deviation of {scale_to}", "So a unit is one percentage point of the scaled contract, as in Jarocinski and Karadi.")]
    if schn:
        rows.append(("Scheduled announcements", f"{int(np.nansum(d[schn]))} of {n}", "Unscheduled moves are often larger and reactive; Stage 6 drops them."))
    tabs.append(N.stage(1, N.design_table("How large are monetary policy surprises, how much of them is information about the economy rather than policy, and how do the two parts move the yield curve?",
                                          rows, [(n < 150, (f"{n} announcements", "Few events: the sign-restriction split and the factor count are imprecise."))])))
    # ---------------------------------------------------------------- stage 2
    pc_raw, load, share, Zr, V = _pc1(R)
    sd_t = float(np.std(d[scale_to].to_numpy(float), ddof=1))
    pc = pc_raw / np.std(pc_raw, ddof=1) * sd_t
    # Horn's parallel analysis: keep factors whose eigenvalue beats the 95th percentile of eigenvalues from uncorrelated data
    rng = np.random.default_rng(seed)
    eig = np.sort(np.linalg.eigvalsh(np.corrcoef(Zr.T)))[::-1]
    sim = np.array([np.sort(np.linalg.eigvalsh(np.corrcoef(rng.standard_normal(Zr.shape).T)))[::-1] for _ in range(500)])
    thr95 = np.percentile(sim, 95, 0)
    kbn = int(np.argmax(eig <= thr95)) if (eig <= thr95).any() else len(eig)
    kbn = max(kbn, 1)
    same = float(np.mean(pc * sp > 0))
    big_ = np.abs(pc) >= np.quantile(np.abs(pc), 0.75)
    same_big = float(np.mean(pc[big_] * sp[big_] > 0))
    r_ps = float(np.corrcoef(pc, sp)[0, 1])
    t_r = r_ps * np.sqrt((n - 2) / (1 - r_ps ** 2))
    k_same = int(np.sum(pc * sp > 0))
    from statsmodels.stats.diagnostic import acorr_ljungbox
    lb = acorr_ljungbox(pc, lags=[4], return_df=True)
    pre = [N.vrow("Variance explained by the first principal component", float(share[0]), None, None, f"{N.pct(share[0])} of the standardised variance",
                  "One factor summarises the rate surprises." if share[0] > 0.7 else "A second factor carries real information: Stage 4 adds the target/path rotation."),
           N.vrow("Horn parallel analysis: eigenvalues above the 95th percentile of 500 uncorrelated draws", ", ".join(N.num(e_, 2) for e_ in eig[:3]), None, ", ".join(N.num(t_, 2) for t_ in thr95[:3]),
                  f"{kbn} factor(s)", "Use the policy factor." if kbn == 1 else "Report target and path factors (Gurkaynak, Sack and Swanson 2005)."),
           N.vrow(f"Correlation of the policy factor with {sname}", r_ps, float(2 * stats.t.sf(abs(t_r), n - 2)), None, "negative" if r_ps < 0 else "non-negative",
                  "Tightenings lower stock prices on average." if r_ps < 0 else "Stocks rise with rates on average: information effects dominate."),
           N.vrow("Positive co-movement share (rates and stocks move in the same direction)", float(same), None, "0.25 (rule of thumb)",
                  f"{k_same} of {n} announcements", "A pure policy shock moves them in opposite directions; this many same-sign events call for the information split (Stage 4)." if same > 0.25 else "Few information events."),
           N.vrow("Positive co-movement share among the largest quarter of surprises", float(same_big), None, "0.25", f"{int(np.sum(pc[big_] * sp[big_] > 0))} of {int(big_.sum())}",
                  "Same-sign events are not only small, noisy surprises: information effects are real." if same_big > 0.25 else "Same-sign events are mostly small surprises, where noise can flip the sign."),
           N.vrow("Ljung-Box Q(4) of the policy factor across announcements", float(lb["lb_stat"].iloc[0]), float(lb["lb_pvalue"].iloc[0]), f(stats.chi2.ppf(0.95, 4), 3),
                  "serially uncorrelated" if lb["lb_pvalue"].iloc[0] >= 0.05 else "autocorrelated", "Surprises behave like news." if lb["lb_pvalue"].iloc[0] >= 0.05 else
                  "Surprises are predictable from past surprises: markets learn slowly about the reaction function (Bauer and Swanson 2023).", dist="chi2", df=4)]
    pred_p = None
    if preds:
        Pm = d[preds].to_numpy(float)
        okp = ~np.isnan(Pm).any(1)
        if okp.sum() > len(preds) + 20:
            import statsmodels.api as sm
            mo = sm.OLS(pc[okp], sm.add_constant(Pm[okp])).fit(cov_type="HC1")
            wv = mo.wald_test(np.eye(len(preds) + 1)[1:], scalar=True)
            pred_p = float(wv.pvalue)
            pre.append(N.vrow(f"Predictability from pre-announcement data ({', '.join(preds)}), HC1 Wald", float(wv.statistic), pred_p, None,
                              "predictable" if pred_p < 0.05 else "not predictable", f"Surprises correlate with public data ({okp.sum()} announcements): orthogonalise them (Stage 6)." if pred_p < 0.05 else
                              "Surprises are not explained by the public data used.", dist="F", df=len(preds)))
    if schn:
        sc = d[schn].to_numpy(float) == 1
        if sc.sum() > 10 and (~sc).sum() > 10:
            lv = stats.levene(pc[sc], pc[~sc])
            pre.append(N.vrow("Levene test: scheduled and unscheduled surprises have equal variance", float(lv.statistic), float(lv.pvalue), None,
                              "different variance" if lv.pvalue < 0.05 else "equal variance", "Report the scheduled-only sample (Stage 6)." if lv.pvalue < 0.05 else "Pool them."))
    tabs.append(N.stage(2, table("Rate-surprise loadings on the first two principal components", ["Contract", "Loading, PC1", "Loading, PC2", "Std. dev. (pp)"],
                                 [[r_, f(load[i], 3), f(V[i, 1], 3), f(np.std(R[:, i], ddof=1), 4)] for i, r_ in enumerate(rates)])))
    tabs.append(N.stage(2, N.vtable("Pre-tests: factor structure, information effects, predictability", pre)))
    # ---------------------------------------------------------------- stage 3
    info = same > 0.25
    tabs.append(N.stage(3, N.tree_table([
        ("How many factors in the rate surprises?", f"PC1 share {N.pct(share[0])}, parallel analysis {kbn}", "one" if kbn == 1 else "two", "policy factor" + ("" if kbn == 1 else " plus target/path rotation")),
        ("Do rate and stock surprises often move together?", f"{N.pct(same)} same sign ({N.pct(same_big)} among the largest quarter)", "yes" if info else "no",
         "split policy from information with sign restrictions (Jarocinski and Karadi 2020)" if info else "the policy factor is the shock"),
        ("Are the surprises predictable?", f"{N.pv(pred_p)}" if pred_p is not None else "no predictors supplied", "yes" if pred_p is not None and pred_p < 0.05 else "no",
         "orthogonalise on the predictors (Bauer and Swanson 2023) as a robustness row" if pred_p is not None and pred_p < 0.05 else "use the raw surprises"),
        ("Decomposition", "", "median rotation (lead) and poor man's rule (check)", "both satisfy MP + CBI = policy factor")])))
    # ---------------------------------------------------------------- stage 4
    mp_pm, cbi_pm, mp_med, cbi_med, nadm = _jk_rotation(pc, sp)
    # target / path factors: rotate the first two PCs so that the path factor does not load on the first contract (current-meeting surprise)
    F2 = Zr @ V[:, :2]
    F2 = F2 / F2.std(0, ddof=1)
    g0 = np.linalg.lstsq(np.column_stack([np.ones(n), F2]), Zr[:, 0], rcond=None)[0][1:]
    a = np.array([g0[0], g0[1]]) / np.linalg.norm(g0)
    target = F2 @ a
    path = F2 @ np.array([-a[1], a[0]])
    bp_ = np.linalg.lstsq(np.column_stack([np.ones(n), target, path]), Zr[:, -1], rcond=None)[0]
    if bp_[2] < 0:
        path = -path
    tabs.append(N.stage(4, table("Policy factor and its decomposition", ["Series", "Mean", "Std. dev.", "Share of announcements non-zero", "Correlation with the policy factor"],
                                 [["Policy factor (scaled)", f(pc.mean(), 4), f(pc.std(ddof=1), 4), "100%", "1.000"],
                                  ["Monetary policy shock, poor man's", f(mp_pm.mean(), 4), f(mp_pm.std(ddof=1), 4), N.pct(np.mean(mp_pm != 0)), f(np.corrcoef(pc, mp_pm)[0, 1], 3)],
                                  ["Information shock, poor man's", f(cbi_pm.mean(), 4), f(cbi_pm.std(ddof=1), 4), N.pct(np.mean(cbi_pm != 0)), f(np.corrcoef(pc, cbi_pm)[0, 1], 3)]]
                                 + ([["Monetary policy shock, median rotation", f(mp_med.mean(), 4), f(mp_med.std(ddof=1), 4), "100%", f(np.corrcoef(pc, mp_med)[0, 1], 3)],
                                     ["Information shock, median rotation", f(cbi_med.mean(), 4), f(cbi_med.std(ddof=1), 4), "100%", f(np.corrcoef(pc, cbi_med)[0, 1], 3)]] if mp_med is not None else [])
                                 + [["Target factor (Gurkaynak, Sack and Swanson rotation)", f(target.mean(), 4), f(target.std(ddof=1), 4), "100%", f(np.corrcoef(pc, target)[0, 1], 3)],
                                    ["Path factor", f(path.mean(), 4), f(path.std(ddof=1), 4), "100%", f(np.corrcoef(pc, path)[0, 1], 3)]],
                                 f"Median rotation: {nadm} admissible rotations out of 3,600 on a grid; the median angle is used. The path factor is rotated to be orthogonal to the current-meeting surprise ({rates[0]}).")))
    show = mp_med if mp_med is not None else mp_pm
    showc = cbi_med if cbi_med is not None else cbi_pm
    charts.append(chart("Policy factor and stock surprise by announcement", labs, [("policy factor", list(pc)), (sname, list(sp / max(1e-9, np.std(sp)) * np.std(pc)))], "", "pp (stock rescaled)", kind="bar"))
    charts.append(chart("Monetary policy and information shocks (median rotation)", labs, [("monetary policy", list(show)), ("central bank information", list(showc))], "", "pp", kind="bar"))
    # ---------------------------------------------------------------- stage 5
    fit = []
    for i, r_ in enumerate(rates):
        X1 = np.column_stack([np.ones(n), pc])
        b = np.linalg.lstsq(X1, R[:, i], rcond=None)[0]
        e = R[:, i] - X1 @ b
        fit.append([r_, f(b[1], 3), f(1 - np.var(e) / np.var(R[:, i]), 3)])
    tabs.append(N.stage(5, table("How well the policy factor fits each contract", ["Contract", "Loading (pp per pp of factor)", "R-squared"], fit)))
    big = np.argsort(-np.abs(pc))[:5]
    dg = [N.vrow("Adding-up: MP + CBI equals the policy factor (largest absolute gap)", float(np.max(np.abs(show + showc - pc))), None, "0", "holds" if np.max(np.abs(show + showc - pc)) < 1e-8 else "fails", "Decomposition is exact."),
          N.vrow("Correlation of the two median-rotation shocks", float(np.corrcoef(show, showc)[0, 1]), None, None, "close to zero" if abs(np.corrcoef(show, showc)[0, 1]) < 0.3 else "correlated",
                 "The shocks are separate." if abs(np.corrcoef(show, showc)[0, 1]) < 0.3 else "They overlap: report both decompositions."),
          N.vrow("Five largest surprises", ", ".join(f"{labs[i]} ({N.num(pc[i], 3)})" for i in big), None, None, "inspect", "Stage 6 drops the largest 1% of surprises.")]
    tabs.append(N.stage(5, N.vtable("Diagnostics of the decomposition", dg)))
    # ---------------------------------------------------------------- stage 6
    def share_cbi(mask, Rm=None, spm=None):
        Rm = R[mask] if Rm is None else Rm
        spm = sp[mask] if spm is None else spm
        p_, l_, s_, _, _ = _pc1(Rm)
        p_ = p_ / np.std(p_, ddof=1) * sd_t
        a1, b1_, a2, b2__, _ = _jk_rotation(p_, spm)
        base_c = np.corrcoef(p_, pc[mask])[0, 1] if Rm.shape[0] == mask.sum() else np.nan
        return [int(mask.sum()), f(s_[0], 3), N.pct(np.mean(p_ * spm > 0)), f(np.var(b2__ if b2__ is not None else b1_) / np.var(p_), 3), f(base_c, 3)]
    rob = [["Baseline"] + share_cbi(np.ones(n, bool))]
    if schn:
        sc = d[schn].to_numpy(float) == 1
        rob.append(["Scheduled announcements only"] + share_cbi(sc))
    q99 = np.quantile(np.abs(pc), 0.99)
    rob.append(["Drop the largest 1% of policy surprises"] + share_cbi(np.abs(pc) < q99))
    yrs = d["_t"].dt.year.to_numpy()
    if (yrs < 2008).sum() > 40:
        rob.append(["Before 2008"] + share_cbi(yrs < 2008))
    if ((yrs >= 2009) & (yrs <= 2015)).sum() > 0:
        rob.append(["Exclude the zero-lower-bound years 2009 to 2015"] + share_cbi(~((yrs >= 2009) & (yrs <= 2015))))
    if len(rates) > 3:
        rob.append([f"Drop the first contract ({rates[0]})"] + share_cbi(np.ones(n, bool), Rm=R[:, 1:]))
    if pred_p is not None:
        Pm = d[preds].to_numpy(float)
        okp = ~np.isnan(Pm).any(1)
        import statsmodels.api as sm
        res = sm.OLS(pc[okp], sm.add_constant(Pm[okp])).fit().resid
        corr_o = float(np.corrcoef(res, pc[okp])[0, 1])
        rob.append([f"Orthogonalised on {', '.join(preds)} (Bauer and Swanson 2023)", int(okp.sum()), None, N.pct(np.mean(res * sp[okp] > 0)), None, f(corr_o, 3)])
    tabs.append(N.stage(6, table("Robustness of the factor and the information share", ["Sample or construction", "Announcements", "PC1 share", "Same-sign share", "Information share of factor variance", "Correlation with baseline factor"], rob)))
    # ---------------------------------------------------------------- stage 7: yield-curve and asset responses
    import statsmodels.api as sm
    er = []
    for oc in outc:
        yv = d[oc].to_numpy(float)
        okk = np.isfinite(yv)
        if okk.sum() < 40:
            continue
        mo = sm.OLS(yv[okk], sm.add_constant(np.column_stack([show[okk], showc[okk]]))).fit(cov_type="HC1")
        mo1 = sm.OLS(yv[okk], sm.add_constant(pc[okk])).fit(cov_type="HC1")
        er.append([oc, int(okk.sum()), f(mo1.params[1], 3), f(mo1.bse[1], 3), f(mo.params[1], 3), f(mo.bse[1], 3), f(mo.params[2], 3), f(mo.bse[2], 3)])
    if er:
        tabs.append(N.stage(7, table("Announcement responses of other assets", ["Outcome surprise", "Announcements", "On policy factor", "HC1 s.e.", "On MP shock", "s.e.", "On CBI shock", "s.e."], er,
                                     "Event regressions with HC1 standard errors: each outcome's surprise on the shocks of the same announcement. Under the information view, the two shocks move other assets differently.")))
        charts.append(chart("Response by outcome: monetary policy against information shock", [r_[0] for r_ in er], [("MP shock", [r_[4] for r_ in er]), ("CBI shock", [r_[6] for r_ in er])], "", "pp per pp", kind="bar"))
    # monthly aggregation (zero in months without an announcement)
    mo_ = d["_t"].dt.to_period("M").astype(str)
    agg = pd.DataFrame({"month": mo_, "pc1": pc, "mp": show, "cbi": showc}).groupby("month").sum()
    full = pd.period_range(agg.index.min(), agg.index.max(), freq="M").astype(str)
    agg = agg.reindex(full, fill_value=0.0)
    tabs.append(N.stage(7, table("Monthly shock series (first and last 6 months)", ["Month", "Policy factor", "MP shock", "CBI shock"],
                                 [[m_, f(r_.pc1, 4), f(r_.mp, 4), f(r_.cbi, 4)] for m_, r_ in list(agg.head(6).iterrows()) + list(agg.tail(6).iterrows())],
                                 f"{len(agg)} months; sums over the announcements of each month, zero otherwise, ready for a proxy SVAR or local projections (OES models proxy_svar and lp_iv).")))
    # ---------------------------------------------------------------- stage 8
    mo2 = [r_ for r_ in er if r_[0] == outc[-1]] if er else []
    method = (f"We measure monetary policy surprises as the first principal component of {len(rates)} interest-rate futures surprises ({', '.join(rates)}) in a narrow window around {n} announcements "
              f"({labs[0]} to {labs[-1]}), scaled to the standard deviation of {scale_to}. Following Jarocinski and Karadi (2020), we use the co-movement of the rate factor with the {sname} surprise "
              "to separate monetary policy shocks (rates up, stocks down) from central bank information shocks (both up), by a simple sign rule and by the median of the admissible rotations. "
              "We count factors with Horn's parallel analysis, test the predictability of surprises from public data, and report target and path factors (Gurkaynak, Sack and Swanson 2005).")
    results = (f"The first principal component explains {N.pct(share[0])} of the standardised variance. Rates and stocks move in the same direction in {N.pct(same)} of announcements "
               f"({N.pct(same_big)} among the largest quarter of surprises), and the information shock accounts for {N.num(np.var(showc) / np.var(pc), 2)} of the factor variance in the median rotation. "
               + (f"Surprises are {'predictable' if pred_p < 0.05 else 'not predictable'} from pre-announcement data ({N.pv(pred_p)}). " if pred_p is not None else "")
               + (f"A one-point policy shock moves the {mo2[0][0]} surprise by {mo2[0][4]} points, against {mo2[0][6]} for an information shock." if mo2 else ""))
    limits = ("Narrow-window surprises measure only the unexpected part of announcements and depend on the futures contracts available; the sign restrictions identify a set, and the median rotation is "
              "one choice within it. Predictability from public data means part of the surprise is a reaction-function effect. Results for the zero-lower-bound years rest on longer contracts.")
    referee = [("Why not use the raw rate surprise?", "Stage 2 co-movement tests and the Stage 4 decomposition."),
               ("Are the surprises predictable?", "Stage 2 predictability test and the Stage 6 orthogonalised row."),
               ("Does the decomposition depend on the rotation?", "Stage 4 poor man's against median rotation; Stage 5 correlation of the shocks."),
               ("Are a few announcements driving it?", "Stage 5 largest surprises and the Stage 6 row that drops them."),
               ("Do the shocks move asset prices differently?", "Stage 7 event regressions.")]
    exhibits = [("Table 1", "Loadings and factor tests", "Stage 2"), ("Table 2", "Decomposition of the policy factor", "Stage 4"), ("Table 3", "Robustness", "Stage 6"),
                ("Table 4", "Asset-price responses", "Stage 7"), ("Figure 1", "Policy factor against stock surprise", "Stage 4 chart"), ("Figure 2", "MP and CBI shocks", "Stage 4 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("hf_surprises", spec, None)
    summary = [stat("Announcements", n), stat("PC1 variance share", float(share[0]), 3), stat("Same-sign share", same, 3), stat("Information share of variance", float(np.var(showc) / np.var(pc)), 3),
               stat("Predictability p", pred_p, 4)]
    notes = ["Nine stages: design, factor and information-effect tests, decomposition tree, policy factor with sign-restricted split and target/path factors, diagnostics, robustness, asset responses and the monthly series, paper kit, reproducibility.",
             "References: Gurkaynak, Sack and Swanson (2005), International Journal of Central Banking 1(1), 55-93; Jarocinski and Karadi (2020), American Economic Journal: Macroeconomics 12(2), 1-43; "
             "Bauer and Swanson (2023), NBER Macroeconomics Annual 37, 87-155; Horn (1965), Psychometrika 30, 179-185; Nakamura and Steinsson (2018), Quarterly Journal of Economics 133, 1283-1330."]
    return result("hf_surprises", "High-frequency monetary policy surprises", n, summary, tabs, charts, notes)


# ==================================================================================================== 16 oil-market SVAR
def _var_ols(Y, p, const=True):
    T, k = Y.shape
    X = np.column_stack(([np.ones(T - p)] if const else []) + [Y[p - j:T - j] for j in range(1, p + 1)])
    B = np.linalg.lstsq(X, Y[p:], rcond=None)[0]
    U = Y[p:] - X @ B
    return B, U, X


def _ma(B, p, k, H, const=True):
    A = [B[int(const) + j * k:int(const) + (j + 1) * k].T for j in range(p)]
    Phi = [np.eye(k)]
    for h in range(1, H + 1):
        Phi.append(sum(A[j] @ Phi[h - 1 - j] for j in range(min(p, h))))
    return np.array(Phi)


def _oil_restr(c, rk, eta, elastic=True):
    """Vectorised sign and elasticity restrictions on impact matrices c (R x k x k); columns: supply, aggregate demand, oil-specific demand, risk."""
    ok = (c[:, 0, 0] < 0) & (c[:, 1, 0] < 0) & (c[:, 2, 0] > 0)
    ok &= (c[:, 0, 1] > 0) & (c[:, 1, 1] > 0) & (c[:, 2, 1] > 0)
    ok &= (c[:, 0, 2] > 0) & (c[:, 1, 2] < 0) & (c[:, 2, 2] > 0)
    if elastic:
        ok &= (np.abs(c[:, 0, 1] / c[:, 2, 1]) <= eta) & (np.abs(c[:, 0, 2] / c[:, 2, 2]) <= eta)
    if rk:
        ok &= (c[:, 3, 3] > 0) & (c[:, 2, 3] > 0) & (c[:, 3, 2] <= 0)
    return ok


def _oil_draw(P, rng, R, k, rk, eta, elastic=True):
    """R random rotations of P; returns the admissible impact matrices (columns ordered as the shocks)."""
    import itertools
    G = rng.standard_normal((R, k, k))
    Q, Rr = np.linalg.qr(G)
    Q = Q * np.sign(np.diagonal(Rr, axis1=1, axis2=2))[:, None, :]
    A = P[None] @ Q
    A = A * np.sign(A[:, 2, :])[:, None, :]
    out, taken = [], np.zeros(R, bool)
    for perm in itertools.permutations(range(k)):
        Ap = A[:, :, perm]
        ok = _oil_restr(Ap, rk, eta, elastic) & ~taken
        if ok.any():
            out.extend(list(Ap[ok]))
            taken |= ok
    return out


def oil_svar(df, spec):
    qn = need(spec, "production", "oil production")
    an = need(spec, "activity", "global real activity")
    pn = need(spec, "price", "oil price")
    defl = spec.get("deflator") or None
    rk = spec.get("risk") or None
    distinct([qn], [an], [pn], [defl] if defl else [], [rk] if rk else [])
    d, labels = _series_frame(df, spec, [qn, an, pn] + ([defl] if defl else []) + ([rk] if rk else []))
    p = int_option(spec, "lags", 12, 1, 24, "VAR lags")
    H = int_option(spec, "horizon", 24, 6, 60, "Impulse-response horizon")
    ndraw = int_option(spec, "draws", 500, 100, 5000, "Accepted draws")
    eta = float(spec.get("elasticity", 0.0258) or 0.0258)
    seed = N.seed_of(spec, 2009)
    rng = np.random.default_rng(seed)
    q = 100 * np.diff(np.log(d[qn].to_numpy(float)))
    a = d[an].to_numpy(float)[1:]
    rp = np.log(d[pn].to_numpy(float) / (d[defl].to_numpy(float) if defl else 1.0)) * 100
    rp = rp[1:] - rp[1:].mean()
    cols = [q, a, rp] + ([np.log(d[rk].to_numpy(float))[1:] * 100] if rk else [])
    names = [f"{qn} growth", an, ("real " if defl else "") + f"{pn} (log x100)"] + ([f"log {rk} x100"] if rk else [])
    Y = np.column_stack(cols)
    labs = labels[1:]
    T, k = Y.shape
    if T < 10 * k + p * k:
        raise OESError("Too few observations for this VAR.")
    shocks = ["Oil supply (negative)", "Aggregate demand", "Oil-specific demand"] + (["Geopolitical risk"] if rk else [])
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.ts_design("Which shocks drive the real price of oil: supply disruptions, global demand, oil-specific (precautionary) demand" + (" or geopolitical risk" if rk else "") + ", and how did they shape past episodes?",
                                       labs, T, k, 240,
                                       extra=[("Variables", "; ".join(names), "Kilian (2009) ordering of the oil-market VAR, extended with a risk index when given."),
                                              ("Identification", f"sign restrictions on impact, plus a bound of {eta} on the impact price elasticity of oil supply (Kilian and Murphy 2012)",
                                               "Set identification: report the median, the 68% band and the single model closest to the median (Fry and Pagan 2011)."),
                                              ("Lags", f"{p} months", "Kilian uses 24 lags of monthly data; Stage 2 reports the information criteria.")])))
    # ---------------------------------------------------------------- stage 2
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.tsa.api import VAR as smVAR
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf = [adfuller(Y[:, j], regression="c", autolag="AIC") for j in range(k)]
        sel = smVAR(Y).select_order(min(24, max(2, (T - 30) // (k * 3))))
    ic = {kk: int(v) for kk, v in sel.selected_orders.items()}
    B, U, X = _var_ols(Y, p)
    comp = np.zeros((k * p, k * p))
    comp[:k] = np.hstack([B[1 + j * k:1 + (j + 1) * k].T for j in range(p)])
    if p > 1:
        comp[k:, :-k] = np.eye(k * (p - 1))
    mr = float(np.max(np.abs(np.linalg.eigvals(comp))))
    pre = [N.vrow(f"ADF on {nm}", float(r_[0]), float(r_[1]), f(r_[4]["5%"], 3), "stationary" if r_[1] < 0.05 else "persistent",
                  "Enters in levels." if r_[1] < 0.05 else "Kept in levels: a VAR in levels with enough lags gives consistent impulse responses (Sims, Stock and Watson 1990).") for nm, r_ in zip(names, adf)]
    pre += [N.vrow("Lag order by AIC / BIC / HQ", f"{ic.get('aic')} / {ic.get('bic')} / {ic.get('hqic')}", None, None, f"{p} used",
                   "Monthly oil VARs need long lags to capture slow production adjustment; Stage 6 checks a shorter lag."),
            N.vrow("Largest root of the companion matrix", mr, None, "< 1", "stable" if mr < 1 else "explosive", "Responses converge." if mr < 1 else "Use fewer lags or differences.")]
    tabs.append(N.stage(2, W.descriptives(pd.DataFrame(Y, columns=names), names, labs)))
    tabs.append(N.stage(2, N.vtable("Pre-tests: persistence, lag order, stability", pre)))
    # ---------------------------------------------------------------- stage 3
    tabs.append(N.stage(3, N.tree_table([
        ("Recursive (Cholesky) ordering credible?", "production ordered first assumes no supply response within the month", "only as a benchmark", "Kilian (2009) recursive model in Stage 6"),
        ("Sign restrictions", "supply: q-, a-, p+; aggregate demand: q+, a+, p+; oil-specific demand: q+, a-, p+" + ("; risk: risk index +, p+, and the oil-specific shock does not raise the risk index" if rk else ""),
         "imposed on impact", "set of admissible structural models"),
        ("Bound on the supply elasticity", f"impact |dq/dp| <= {eta} for the demand shocks", "imposed", "rules out implausibly elastic short-run supply (Kilian and Murphy 2012)"),
        ("Estimator", "", f"Bayesian VAR({p}) with a flat Normal-inverse-Wishart prior; rotations by the QR algorithm of Rubio-Ramirez, Waggoner and Zha (2010)", f"{ndraw} accepted models")])))
    # ---------------------------------------------------------------- stage 4: draws
    Tn = len(U)
    XtXi = np.linalg.inv(X.T @ X)
    S = U.T @ U
    kx = X.shape[1]
    acc, tries = [], 0
    from scipy.stats import invwishart

    nrot = 2000
    maxtries = 3000 * ndraw
    while len(acc) < ndraw and tries < maxtries:
        Sig = invwishart.rvs(df=Tn - kx, scale=S, random_state=rng)
        Bd = B + np.linalg.cholesky(XtXi) @ rng.standard_normal(B.shape) @ np.linalg.cholesky(Sig).T
        hits = _oil_draw(np.linalg.cholesky(Sig), rng, nrot, k, rk, eta)
        tries += nrot
        for hA in hits[:5]:
            acc.append((Bd, hA))
    if len(acc) < 20:
        raise OESError(f"Only {len(acc)} admissible models in {tries} draws: the restrictions are too tight for these data (loosen the elasticity bound or check the variable order).")
    irfs = np.array([np.einsum("hij,jk->hik", _ma(Bd, p, k, H), A0) for Bd, A0 in acc])   # draws x H+1 x k x k
    med = np.median(irfs, 0)
    lo16, hi84 = np.percentile(irfs, 16, 0), np.percentile(irfs, 84, 0)
    # Fry-Pagan median target: the draw closest to the pointwise median (standardised)
    sdv = irfs.std(0) + 1e-12
    dist_ = ((irfs - med) / sdv).reshape(len(acc), -1)
    mt = int(np.argmin((dist_ ** 2).sum(1)))
    Bmt, A0mt = acc[mt]
    rows = []
    for i, nm in enumerate(names):
        rows.append([nm] + [f"{N.num(med[0, i, j], 3)} [{N.num(lo16[0, i, j], 2)}, {N.num(hi84[0, i, j], 2)}]" for j in range(k)])
    tabs.append(N.stage(4, table("Impact responses: median and 68% band over admissible models", ["Variable"] + shocks, rows,
                                 f"{len(acc)} admissible models from {tries:,} rotations ({nrot:,} per draw of the reduced form, at most 5 kept per draw; acceptance rate {N.pct(len(acc) / tries, 2)}); one-standard-deviation shocks; seed {seed}.")))
    for j, sh in enumerate(shocks):
        charts.append(chart(f"Response of {names[2]} to a {sh.lower()} shock (median, 68% band)", [str(h) for h in range(H + 1)],
                            [("median", list(med[:, 2, j])), ("16th", list(lo16[:, 2, j])), ("84th", list(hi84[:, 2, j])), ("median-target model", list(irfs[mt, :, 2, j]))], "months", "percent"))
    cum = [[nm] + [f(np.median(irfs[:, :, i, j].sum(1) if i == 0 else irfs[:, H, i, j]), 3) for j in range(k)] for i, nm in enumerate(names)]
    tabs.append(N.stage(4, table(f"Responses after {H} months (production: cumulative growth)", ["Variable"] + shocks, cum)))
    # ---------------------------------------------------------------- stage 5
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    lbp = [float(acorr_ljungbox(U[:, j], lags=[12], return_df=True)["lb_pvalue"].iloc[0]) for j in range(k)]
    archp = [float(het_arch(U[:, j], nlags=6)[1]) for j in range(k)]
    jbp = [float(stats.jarque_bera(U[:, j]).pvalue) for j in range(k)]
    diag = [N.vrow("Ljung-Box Q(12) of VAR residuals, smallest p", None, min(lbp), None, "white" if min(lbp) >= 0.05 else "autocorrelated", "Lag length adequate." if min(lbp) >= 0.05 else "Add lags."),
            N.vrow("ARCH LM (6 lags), smallest p", None, min(archp), None, "homoskedastic" if min(archp) >= 0.05 else "conditional heteroskedasticity",
                   "Fine." if min(archp) >= 0.05 else "Bands assume constant variance; volatility clusters (2008, 2020) widen true uncertainty."),
            N.vrow("Jarque-Bera, smallest p", None, min(jbp), None, "normal" if min(jbp) >= 0.05 else "fat tails", "Fine." if min(jbp) >= 0.05 else "Outliers from crisis months; Stage 6 drops 2020."),
            N.vrow("Acceptance rate of the sign and elasticity restrictions", len(acc) / tries, None, None, N.pct(len(acc) / tries, 2),
                   "Very low rates mean the restrictions barely fit the data; read the bands as wide." if len(acc) / tries < 0.01 else "Restrictions are compatible with the data.")]
    tabs.append(N.stage(5, N.vtable("Diagnostics", diag)))
    # ---------------------------------------------------------------- stage 6
    def fevd_price(irf_draws, h=H):
        out = []
        for ir in irf_draws:
            c2 = (ir[:h + 1, 2, :] ** 2).sum(0)
            out.append(c2 / c2.sum())
        return np.median(np.array(out), 0)
    base_fevd = fevd_price(irfs)
    rob = [["Baseline"] + [f(v, 3) for v in base_fevd]]

    def rerun(Yr, pr, elastic=True, nd=100):
        Br, Ur, Xr = _var_ols(Yr, pr)
        Sr, XtXr = Ur.T @ Ur, np.linalg.inv(Xr.T @ Xr)
        got, tr = [], 0
        while len(got) < nd and tr < 3000 * nd:
            Sg = invwishart.rvs(df=len(Ur) - Xr.shape[1], scale=Sr, random_state=rng)
            Bd = Br + np.linalg.cholesky(XtXr) @ rng.standard_normal(Br.shape) @ np.linalg.cholesky(Sg).T
            hits = _oil_draw(np.linalg.cholesky(Sg), rng, 2000, k, rk, eta, elastic)
            tr += 2000
            if hits:
                M_ = _ma(Bd, pr, k, H)
                for hA in hits[:5]:
                    got.append(np.einsum("hij,jk->hik", M_, hA))
        return got
    for nm, Yr, pr, el in (("Without the elasticity bound", Y, p, False), (f"{max(2, p // 2)} lags", Y, max(2, p // 2), True)):
        g_ = rerun(Yr, pr, el)
        if len(g_) >= 20:
            rob.append([nm] + [f(v, 3) for v in fevd_price(g_)])
    cut = [i for i, l in enumerate(labs) if l.startswith("2020")]
    if cut:
        g_ = rerun(Y[:cut[0]], p, True)
        if len(g_) >= 20:
            rob.append([f"End before 2020 ({labs[cut[0] - 1]})"] + [f(v, 3) for v in fevd_price(g_)])
    # recursive benchmark (Kilian 2009)
    Pc = np.linalg.cholesky(U.T @ U / (len(U) - X.shape[1]))
    irc = np.einsum("hij,jk->hik", _ma(B, p, k, H), Pc)
    c2 = (irc[:H + 1, 2, :] ** 2).sum(0)
    rob.append(["Recursive ordering (Kilian 2009), shocks in variable order"] + [f(v, 3) for v in c2 / c2.sum()])
    tabs.append(N.stage(6, table(f"Robustness: share of the {H}-month forecast-error variance of {names[2]}", ["Specification"] + shocks, rob,
                                 "Median over admissible models (100 per row); the recursive row labels the shocks by the ordering (production, activity, price" + (", risk)" if rk else ")") + ".")))
    # ---------------------------------------------------------------- stage 7: FEVD and historical decomposition with the median-target model
    fe_rows = []
    for h in [x for x in (1, 6, 12, 24, 48) if x <= H]:
        c2h = (irfs[mt, :h, 2, :] ** 2).sum(0)
        fe_rows.append([str(h)] + [f(v, 3) for v in c2h / c2h.sum()])
    tabs.append(N.stage(7, table(f"Forecast-error variance decomposition of {names[2]} (median-target model)", ["Horizon (months)"] + shocks, fe_rows)))
    Ut = Y[p:] - X @ Bmt
    E = np.linalg.solve(A0mt, Ut.T).T
    Phi = np.einsum("hij,jk->hik", _ma(Bmt, p, k, len(E)), A0mt)
    hd = np.zeros((len(E), k))
    for t in range(len(E)):
        for j in range(k):
            hd[t, j] = float(np.sum(Phi[:t + 1, 2, j][::-1] * E[:t + 1, j]))
    lh = labs[p:]
    charts.append(chart(f"Historical decomposition of {names[2]} (contribution of each shock)", lh, [(s_, list(hd[:, j])) for j, s_ in enumerate(shocks)], "", "log points x100", kind="bar"))
    epi = []
    for a_, b_, nm in (("2007-07", "2008-06", "2007-08 run-up"), ("2008-07", "2009-02", "2008 collapse"), ("2014-06", "2016-01", "2014-16 fall"), ("2020-01", "2020-04", "2020 pandemic"), ("2021-06", "2022-06", "2021-22 surge")):
        if a_ in lh and b_ in lh:
            i0, i1 = lh.index(a_), lh.index(b_)
            epi.append([f"{nm} ({a_} to {b_})", f(Y[p + i1, 2] - Y[p + i0, 2], 1)] + [f(hd[i1, j] - hd[i0, j], 1) for j in range(k)])
    if epi:
        tabs.append(N.stage(7, table("Episodes: change in the real oil price and the part due to each shock", ["Episode", "Actual change"] + shocks, epi,
                                     "Log points x100. The part not shown is the deterministic component (initial conditions).")))
    # ---------------------------------------------------------------- stage 8
    dom = shocks[int(np.argmax(base_fevd))]
    method = (f"We estimate a Bayesian VAR({p}) on monthly data ({labs[p]} to {labs[-1]}) in {', '.join(names)}, with a flat Normal-inverse-Wishart prior. Structural shocks are identified by sign "
              f"restrictions on impact (Kilian and Murphy 2012) and a bound of {eta} on the impact price elasticity of oil supply, using the rotation algorithm of Rubio-Ramirez, Waggoner and Zha (2010). "
              "We report the median and 68% band over admissible models, the model closest to the median (Fry and Pagan 2011), forecast-error variance and historical decompositions.")
    results = (f"Of {tries} draws, {len(acc)} satisfy the restrictions. On impact, a one-standard-deviation oil-specific demand shock raises the real price by {N.num(med[0, 2, 2], 2)} percent, "
               f"against {N.num(med[0, 2, 0], 2)} for a supply shock and {N.num(med[0, 2, 1], 2)} for an aggregate-demand shock. At {H} months, {dom.lower()} shocks account for the largest share "
               f"({N.pct(base_fevd.max(), 0)}) of the forecast-error variance of the real price" + (f"; geopolitical-risk shocks account for {N.pct(base_fevd[3], 0)}." if rk else "."))
    limits = ("Sign restrictions identify a set of models, and the median is not a model; the bands mix sampling and identification uncertainty and depend on the uniform prior over rotations "
              "(Baumeister and Hamilton 2015). Production here may be a national series, while the price responds to world supply; the elasticity bound is a modelling choice.")
    referee = [("Why not a recursive VAR?", "Stage 3 and the Stage 6 recursive row."),
               ("How sensitive is the result to the elasticity bound?", "Stage 6 row without it."),
               ("Do the 2020 months drive the result?", "Stage 6 row that ends before 2020."),
               ("Which shocks explain the episodes?", "Stage 7 historical decomposition and episode table."),
               ("Is the median a valid model?", "Stage 4 reports the median-target model as well (Fry and Pagan 2011).")]
    exhibits = [("Table 1", "Pre-tests and lag selection", "Stage 2"), ("Table 2", "Impact responses", "Stage 4"), ("Table 3", "Variance decomposition", "Stage 7"),
                ("Table 4", "Robustness", "Stage 6"), ("Figure 1", "Responses of the real price", "Stage 4 charts"), ("Figure 2", "Historical decomposition", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("oil_svar", spec, seed)
    summary = [stat("Months", T), stat("Accepted models", len(acc)), stat("Acceptance rate", len(acc) / tries, 4)] + \
              [stat(f"FEVD share at {H}m: {s_}", float(base_fevd[j]), 3) for j, s_ in enumerate(shocks)]
    notes = ["Nine stages: design, persistence and lag tests, identification tree, sign-restricted Bayesian SVAR, diagnostics, robustness, variance and historical decompositions, paper kit, reproducibility.",
             "References: Kilian (2009), American Economic Review 99, 1053-1069; Kilian and Murphy (2012), Journal of the European Economic Association 10, 1166-1188; "
             "Rubio-Ramirez, Waggoner and Zha (2010), Review of Economic Studies 77, 665-696; Fry and Pagan (2011), Journal of Economic Literature 49, 938-960; "
             "Baumeister and Hamilton (2015), Econometrica 83, 1963-1999; Caldara and Iacoviello (2022), American Economic Review 112, 1194-1225."]
    return result("oil_svar", "Oil-market SVAR with sign and elasticity restrictions", T, summary, tabs, charts, notes)


# ==================================================================================================== 17 early-warning system for crises
def _auc_delong(y, s):
    """AUROC with the DeLong, DeLong and Clarke-Pearson (1988) standard error."""
    y = np.asarray(y).astype(bool)
    pos, neg = s[y], s[~y]
    m, n_ = len(pos), len(neg)
    if m < 2 or n_ < 2:
        return np.nan, np.nan
    allr = stats.rankdata(np.r_[pos, neg])
    rp, rn = stats.rankdata(pos), stats.rankdata(neg)
    auc = (allr[:m].sum() - m * (m + 1) / 2) / (m * n_)
    v10 = (allr[:m] - rp) / n_
    v01 = 1 - (allr[m:] - rn) / m
    se = np.sqrt(np.var(v10, ddof=1) / m + np.var(v01, ddof=1) / n_)
    return float(auc), float(se)


def _signal_threshold(x, y, theta, direction):
    """Signals approach: threshold on x that minimises the policymaker loss theta*T1 + (1-theta)*T2 (Alessi and Detken 2011).
    direction +1: a high value signals; -1: a low value signals. Returns threshold, noise-to-signal, T1, T2, usefulness."""
    xs = x * direction
    best = None
    for c in np.unique(np.quantile(xs, np.linspace(0.5, 0.98, 49))):
        sig = xs >= c
        A, B_ = np.sum(sig & y), np.sum(sig & ~y)
        C, D = np.sum(~sig & y), np.sum(~sig & ~y)
        T1 = C / max(1, A + C)
        T2 = B_ / max(1, B_ + D)
        L = theta * T1 + (1 - theta) * T2
        ns = (T2 / max(1e-9, 1 - T1)) if A > 0 else np.inf
        if best is None or L < best[4]:
            best = (c * direction, ns, T1, T2, L)
    c, ns, T1, T2, L = best
    U = min(theta, 1 - theta) - L
    return c, ns, T1, T2, U


def ews(df, spec):
    import statsmodels.api as sm
    un = need(spec, "unit", "country")
    tn = need(spec, "time", "year")
    cn = need(spec, "crisis", "crisis-start indicator (1 in the first year of a crisis)")
    xs = as_list(need(spec, "x", "early-warning indicators"))
    distinct([un], [tn], [cn], xs)
    h = int_option(spec, "horizon", 2, 1, 5, "Warning horizon (periods ahead)")
    excl = int_option(spec, "exclude_after", 2, 0, 6, "Periods excluded after each crisis start")
    theta = float(spec.get("theta", 0.5) or 0.5)
    if not 0 < theta < 1:
        raise OESError("theta (the weight on missed crises) must lie between 0 and 1.")
    oos_from = spec.get("oos_from")
    for c_ in [un, tn, cn] + xs:
        if c_ not in df.columns:
            raise OESError(f"Column {c_} is not in the data.")
    d = df[[un, tn, cn] + xs].copy()
    for c_ in [tn, cn] + xs:
        d[c_] = pd.to_numeric(d[c_], errors="coerce")
    d = d.dropna(subset=[tn, cn]).sort_values([un, tn]).reset_index(drop=True)
    # target: a crisis starts within the next h periods; drop crisis years and the post-crisis window (Bussiere and Fratzscher 2006)
    g = d.groupby(un)[cn]
    fut = sum(g.shift(-j).fillna(0) for j in range(1, h + 1))
    known = g.shift(-h).notna()
    d["_y"] = (fut > 0).astype(int)
    since = pd.Series(np.nan, index=d.index)
    for u_, idx in d.groupby(un).groups.items():
        last = None
        for i_ in idx:
            if d.at[i_, cn] == 1:
                last = d.at[i_, tn]
            since[i_] = d.at[i_, tn] - last if last is not None else np.nan
    d["_post"] = (since >= 0) & (since <= excl)
    s = d[known & ~d["_post"]].dropna(subset=xs).reset_index(drop=True)
    n, ev = len(s), int(s["_y"].sum())
    if ev < 15:
        raise OESError(f"Only {ev} pre-crisis observations; the early-warning workflow needs at least 15.")
    y = s["_y"].to_numpy().astype(bool)
    Xr = s[xs].to_numpy(float)
    mu, sd = Xr.mean(0), Xr.std(0)
    Z = (Xr - mu) / sd
    seed = N.seed_of(spec, 2006)
    tabs, charts = [], []
    yrs = s[tn].to_numpy()
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"Which indicators signal a crisis in the next {h} periods, how well do they discriminate, and where should the alarm threshold be set?",
        [("Data structure", f"panel of {s[un].nunique()} units, {int(yrs.min())} to {int(yrs.max())}", "Pooled across units: crises are rare, so identification comes from many units."),
         ("Crisis starts", f"{int(d[cn].sum())} in the data", f"{ev} observations fall in the {h}-period pre-crisis window used as the target"),
         ("Target", f"1 if a crisis starts in t+1 to t+{h}", "Warnings must come early enough to act on."),
         ("Exclusions", f"crisis years and the {excl} periods after each start are dropped", "Avoids post-crisis bias (Bussiere and Fratzscher 2006)."),
         ("Indicators", ", ".join(xs), "Measured at t; standardised for the composite and the logit."),
         ("Loss weight theta", N.num(theta, 2), "Weight on missed crises relative to false alarms in the policymaker's loss (Alessi and Detken 2011).")],
        [(ev / len(xs) < 10, (f"{ev / len(xs):.1f} events per indicator", "Below 10: the logit is prone to overfitting; Stage 3 adds a penalised logit."))])))
    # ---------------------------------------------------------------- stage 2: univariate signals
    uni = []
    dirs = []
    for j, x_ in enumerate(xs):
        auc, se = _auc_delong(y, Xr[:, j])
        dr = 1 if auc >= 0.5 else -1
        dirs.append(dr)
        auc_d = auc if dr == 1 else 1 - auc
        c, ns, T1, T2, U = _signal_threshold(Xr[:, j], y, theta, dr)
        tt = stats.ttest_ind(Xr[y, j], Xr[~y, j], equal_var=False)
        uni.append([x_, "high" if dr == 1 else "low", f(Xr[y, j].mean(), 3), f(Xr[~y, j].mean(), 3), f(tt.pvalue, 4), f(auc_d, 3),
                    f"[{N.num(auc_d - 1.96 * se, 3)}, {N.num(auc_d + 1.96 * se, 3)}]", f(c, 3), f(ns, 3), f(U, 4)])
        N.vrow(f"AUROC of {x_}", auc_d, float(2 * stats.norm.sf(abs(auc_d - 0.5) / se)) if se > 0 else None)
    tabs.append(N.stage(2, table("Univariate signals: discrimination and the loss-minimising threshold",
                                 ["Indicator", "Signal when", "Mean, pre-crisis", "Mean, tranquil", "Welch p", "AUROC", "95% CI (DeLong)", "Threshold", "Noise-to-signal", "Usefulness"], uni,
                                 f"Threshold minimises theta x missed-crisis rate + (1 - theta) x false-alarm rate with theta = {theta}; usefulness = min(theta, 1 - theta) - loss (positive is better than ignoring the indicator). "
                                 "Noise-to-signal below 1 means the indicator is informative (Kaminsky and Reinhart 1999).")))
    C = np.corrcoef(Z.T)
    vif = np.diag(np.linalg.inv(C)) if len(xs) > 1 else np.ones(1)
    pre = [N.vrow("Largest variance inflation factor", float(vif.max()), None, "10", "collinearity" if vif.max() > 10 else "acceptable", "Drop or combine indicators." if vif.max() > 10 else "Use all indicators jointly."),
           N.vrow("Events per indicator", ev / len(xs), None, "10", "enough" if ev / len(xs) >= 10 else "few", "Plain logit." if ev / len(xs) >= 10 else "Penalised logit as the lead model."),
           N.vrow("Share of target observations", ev / n, None, None, N.pct(ev / n, 1), "Rare events: report AUROC and the loss, not the hit rate at 0.5.")]
    tabs.append(N.stage(2, N.vtable("Pre-tests: collinearity and event counts", pre)))
    # ---------------------------------------------------------------- stage 3
    few = ev / len(xs) < 10
    tabs.append(N.stage(3, N.tree_table([
        ("Do the indicators discriminate one by one?", f"best univariate AUROC {N.num(max(float(r_[5]) for r_ in uni), 3)}", "yes" if max(float(r_[5]) for r_ in uni) > 0.6 else "weakly",
         "combine them: a signal composite and a multivariate logit"),
        ("Enough events for an unpenalised logit?", f"{ev / len(xs):.1f} events per indicator", "no" if few else "yes", "ridge-penalised logit as lead" if few else "pooled logit as lead; ridge as a check"),
        ("Unit fixed effects?", "units with no crisis drop out of a conditional logit", "no", "pooled logit with standard errors clustered by unit; conditional logit in Stage 6"),
        ("Threshold", f"policymaker loss with theta = {theta}", "chosen on the in-sample loss", "evaluated out of sample in Stage 7")])))
    # ---------------------------------------------------------------- stage 4
    w_ = np.array([1 / max(1e-6, float(r_[8])) if np.isfinite(float(r_[8])) and float(r_[8]) < 1 else 0.0 for r_ in uni])
    sig_mat = np.column_stack([(Xr[:, j] * dirs[j] >= float(uni[j][7]) * dirs[j]).astype(float) for j in range(len(xs))])
    comp = sig_mat @ w_ / max(1e-9, w_.sum())
    Xc = sm.add_constant(Z)
    groups = pd.factorize(s[un])[0]
    try:
        lg = sm.Logit(y.astype(float), Xc).fit(disp=0, cov_type="cluster", cov_kwds={"groups": groups}, maxiter=200)
    except Exception as e_:
        raise OESError(f"The logit did not converge ({e_}).")
    ph = lg.predict(Xc)
    # ridge-penalised logit (L2), penalty chosen by 5-fold CV on the log-likelihood
    rng = np.random.default_rng(seed)
    folds = rng.integers(0, 5, n)

    def ridge(Xm, yv, lam):
        def nll(b):
            eta_ = Xm @ b
            return float(np.sum(np.logaddexp(0, eta_) - yv * eta_) + lam * np.sum(b[1:] ** 2))
        def gr(b):
            pr_ = 1 / (1 + np.exp(-(Xm @ b)))
            gg = Xm.T @ (pr_ - yv)
            gg[1:] += 2 * lam * b[1:]
            return gg
        return optimize.minimize(nll, np.zeros(Xm.shape[1]), jac=gr, method="L-BFGS-B").x
    lams = [0.1, 1, 3, 10, 30, 100]
    cvl = []
    for lam in lams:
        ll = 0
        for k_ in range(5):
            tr = folds != k_
            b_ = ridge(Xc[tr], y[tr].astype(float), lam)
            pr_ = 1 / (1 + np.exp(-(Xc[~tr] @ b_)))
            ll += np.sum(y[~tr] * np.log(pr_ + 1e-12) + (1 - y[~tr]) * np.log(1 - pr_ + 1e-12))
        cvl.append(ll)
    lam_ = lams[int(np.argmax(cvl))]
    br = ridge(Xc, y.astype(float), lam_)
    pr_r = 1 / (1 + np.exp(-(Xc @ br)))
    me = lg.get_margeff(at="overall")
    rows = []
    for j, x_ in enumerate(xs):
        rows.append([x_ + " (standardised)", f(lg.params[j + 1], 3), f(lg.bse[j + 1], 3), f(lg.pvalues[j + 1], 4), f(me.margeff[j], 4), f(br[j + 1], 3), f(w_[j] / max(1e-9, w_.sum()), 3)])
    rows.append(["constant", f(lg.params[0], 3), f(lg.bse[0], 3), f(lg.pvalues[0], 4), None, f(br[0], 3), None])
    rows.append(["McFadden pseudo R-squared", f(lg.prsquared, 3), None, None, None, None, None])
    tabs.append(N.stage(4, table(f"Early-warning models ({n} observations, {ev} pre-crisis)", ["Term", "Pooled logit", "Clustered s.e.", "p-value", "Average marginal effect", f"Ridge logit (lambda = {lam_})", "Signal-composite weight"], rows,
                                 "Logit standard errors clustered by unit. Ridge penalty chosen by 5-fold cross-validated log-likelihood. Composite: indicators that signal, weighted by the inverse noise-to-signal ratio.")))
    # ---------------------------------------------------------------- stage 5
    a_l, s_l = _auc_delong(y, ph)
    a_r, s_r = _auc_delong(y, pr_r)
    a_c, s_c = _auc_delong(y, comp)
    # Hosmer-Lemeshow
    dec_ = pd.qcut(ph, 10, labels=False, duplicates="drop")
    hl = 0.0
    for g_ in np.unique(dec_):
        m_ = dec_ == g_
        o1, e1 = y[m_].sum(), ph[m_].sum()
        nn = m_.sum()
        hl += (o1 - e1) ** 2 / max(1e-9, e1 * (1 - e1 / nn))
    p_hl = float(stats.chi2.sf(hl, max(1, len(np.unique(dec_)) - 2)))
    diag = [N.vrow("AUROC, pooled logit (in sample)", a_l, float(2 * stats.norm.sf(abs(a_l - 0.5) / s_l)), "0.5", f"[{N.num(a_l - 1.96 * s_l, 3)}, {N.num(a_l + 1.96 * s_l, 3)}]",
                   "Better than a coin flip." if (a_l - 1.96 * s_l) > 0.5 else "Not distinguishable from 0.5."),
            N.vrow("AUROC, ridge logit (in sample)", a_r, None, None, f"[{N.num(a_r - 1.96 * s_r, 3)}, {N.num(a_r + 1.96 * s_r, 3)}]", "Compare with the logit; shrinkage costs little in-sample fit."),
            N.vrow("AUROC, signal composite", a_c, None, None, f"[{N.num(a_c - 1.96 * s_c, 3)}, {N.num(a_c + 1.96 * s_c, 3)}]", "Signals approach benchmark."),
            N.vrow("Hosmer-Lemeshow calibration (deciles)", hl, p_hl, f(stats.chi2.ppf(0.95, 8), 3), "calibrated" if p_hl >= 0.05 else "miscalibrated",
                   "Probabilities can be read as frequencies." if p_hl >= 0.05 else "Use the ranking (AUROC), not the level of the probabilities.", dist="chi2", df=8)]
    tabs.append(N.stage(5, N.vtable("Diagnostics: discrimination and calibration", diag)))
    # ROC chart
    def roc(sc):
        thr = np.unique(np.quantile(sc, np.linspace(0, 1, 41)))[::-1]
        return [float(np.mean(sc[~y] >= t_)) for t_ in thr], [float(np.mean(sc[y] >= t_)) for t_ in thr]
    fl, tl = roc(ph)
    charts.append(chart("ROC curve of the pooled logit (in sample)", [f(v, 3) for v in fl], [("true-positive rate", tl), ("45-degree line", fl)], "false-positive rate", "true-positive rate"))
    # ---------------------------------------------------------------- stage 6
    rob = []

    def refit(nm, ss, cols_=None):
        cols_ = cols_ or xs
        yy = ss["_y"].to_numpy().astype(float)
        if yy.sum() < 10:
            return
        XX = sm.add_constant((ss[cols_].to_numpy(float) - ss[cols_].to_numpy(float).mean(0)) / ss[cols_].to_numpy(float).std(0))
        try:
            m_ = sm.Logit(yy, XX).fit(disp=0, maxiter=200)
            a_, se_ = _auc_delong(yy.astype(bool), m_.predict(XX))
            rob.append([nm, len(ss), int(yy.sum()), f(a_, 3), f(se_, 3)])
        except Exception:
            pass
    rob.append(["Baseline pooled logit", n, ev, f(a_l, 3), f(s_l, 3)])
    for hh in sorted({1, 3} - {h}):
        fut2 = sum(g.shift(-j).fillna(0) for j in range(1, hh + 1))
        d2 = d.assign(_y=(fut2 > 0).astype(int))
        refit(f"Horizon {hh}", d2[g.shift(-hh).notna() & ~d2["_post"]].dropna(subset=xs))
    d3 = d.copy()
    refit("Keep post-crisis years", d3[known].dropna(subset=xs))
    med_yr = int(np.median(yrs))
    refit(f"Before {med_yr}", s[s[tn] < med_yr])
    refit(f"From {med_yr}", s[s[tn] >= med_yr])
    for drop in xs:
        if len(xs) > 2:
            refit(f"Without {drop}", s, [c_ for c_ in xs if c_ != drop])
    try:
        from statsmodels.discrete.conditional_models import ConditionalLogit
        cl = ConditionalLogit(y.astype(float), Z, groups=groups).fit(disp=0)
        rob.append([f"Conditional (fixed-effects) logit: coefficient signs {', '.join('+' if v > 0 else '-' for v in cl.params)}", n, ev, None, None])
    except Exception:
        pass
    tabs.append(N.stage(6, table("Robustness of discrimination (in-sample AUROC)", ["Specification", "Observations", "Pre-crisis", "AUROC", "s.e."], rob)))
    # ---------------------------------------------------------------- stage 7: threshold choice and out-of-sample evaluation
    thr_rows = []
    for th_ in (0.3, 0.5, 0.7, 0.9):
        best = None
        for c in np.quantile(ph, np.linspace(0.3, 0.99, 70)):
            sig = ph >= c
            T1 = np.sum(~sig & y) / max(1, y.sum())
            T2 = np.sum(sig & ~y) / max(1, (~y).sum())
            L = th_ * T1 + (1 - th_) * T2
            if best is None or L < best[3]:
                best = (c, T1, T2, L)
        c, T1, T2, L = best
        thr_rows.append([N.num(th_, 1), f(c, 4), N.pct(1 - T1, 0), N.pct(T2, 0), f(min(th_, 1 - th_) - L, 4), f((min(th_, 1 - th_) - L) / min(th_, 1 - th_), 3)])
    tabs.append(N.stage(7, table("Alarm threshold by policymaker preference", ["theta (weight on missed crises)", "Probability threshold", "Crises signalled", "False-alarm rate", "Absolute usefulness", "Relative usefulness"], thr_rows,
                                 "Usefulness as in Alessi and Detken (2011) and Sarlin (2013): the loss saved relative to ignoring the model; relative usefulness divides by the best achievable.")))
    start = int(oos_from) if oos_from not in (None, "") else int(np.quantile(yrs, 0.6))
    po, yo, lo = [], [], []
    for t_ in sorted(set(yrs[yrs >= start])):
        tr = yrs <= t_ - h
        te = yrs == t_
        if y[tr].sum() < 10 or te.sum() == 0:
            continue
        mu_t, sd_t = Xr[tr].mean(0), Xr[tr].std(0)
        Xt = sm.add_constant((Xr[tr] - mu_t) / sd_t, has_constant="add")
        try:
            m_ = sm.Logit(y[tr].astype(float), Xt).fit(disp=0, maxiter=200)
        except Exception:
            continue
        Xe = sm.add_constant((Xr[te] - mu_t) / sd_t, has_constant="add")
        po.extend(m_.predict(Xe)); yo.extend(y[te]); lo.extend([t_] * int(te.sum()))
    po, yo = np.array(po), np.array(yo).astype(bool)
    oos = []
    if len(po) and yo.sum() >= 3:
        a_o, s_o = _auc_delong(yo, po)
        oos = [N.vrow(f"Out-of-sample AUROC, recursive logit from {start}", a_o, float(2 * stats.norm.sf(abs(a_o - 0.5) / s_o)) if s_o > 0 else None, "0.5",
                      f"[{N.num(a_o - 1.96 * s_o, 3)}, {N.num(a_o + 1.96 * s_o, 3)}]; {int(yo.sum())} pre-crisis of {len(yo)}",
                      "The model would have helped in real time." if a_o - 1.96 * s_o > 0.5 else ("Out of sample the ranking is worse than chance: the in-sample relations did not hold after the split; do not use the model for real-time warnings." if a_o + 1.96 * s_o < 0.5 else "Out-of-sample signal is weak: in-sample fit overstates usefulness."))]
        tabs.append(N.stage(7, N.vtable("Out-of-sample evaluation", oos, f"Each year t from {start} is predicted with a logit estimated on years up to t - {h}, so only realised targets are used.")))
    # latest warnings
    last = d[d[tn] == d[tn].max()].dropna(subset=xs)
    if len(last):
        pl = lg.predict(sm.add_constant((last[xs].to_numpy(float) - mu) / sd, has_constant="add"))
        top = np.argsort(-pl)[:8]
        tabs.append(N.stage(7, table(f"Highest predicted probabilities in the latest period ({int(d[tn].max())})", ["Unit", "Probability"], [[str(last[un].iloc[i]), f(pl[i], 3)] for i in top])))
    # ---------------------------------------------------------------- stage 8
    best_ind = max(uni, key=lambda r_: float(r_[5]))
    method = (f"We build an early-warning system on an annual panel of {s[un].nunique()} countries ({int(yrs.min())} to {int(yrs.max())}). The target equals one if a crisis starts within {h} years; crisis years and the "
              f"{excl} years after each start are excluded to avoid post-crisis bias (Bussiere and Fratzscher 2006). We evaluate each indicator with the signals approach (Kaminsky and Reinhart 1999) and AUROC, "
              "combine them in a noise-to-signal-weighted composite, a pooled logit with country-clustered errors and a ridge-penalised logit, choose alarm thresholds by the policymaker loss of Alessi and Detken (2011), "
              "and evaluate the logit out of sample with recursive estimation.")
    results = (f"The best single indicator is {best_ind[0]} (AUROC {best_ind[5]}). The pooled logit reaches an in-sample AUROC of {N.num(a_l, 3)} (95% CI {N.num(a_l - 1.96 * s_l, 3)} to {N.num(a_l + 1.96 * s_l, 3)}), "
               f"against {N.num(a_c, 3)} for the signal composite. " + (f"Out of sample, the recursive logit attains {N.num(a_o, 3)}. " if oos else "")
               + f"With equal weights on missed crises and false alarms, the model signals {thr_rows[1][2]} of crises at a false-alarm rate of {thr_rows[1][3]}.")
    limits = ("Crisis dates come from one chronology and starting years are uncertain. The indicators here are broad macro aggregates; credit and asset-price gaps, which the literature finds most useful, "
              "may be unavailable for many countries. Pooled models assume the same warning signs in every country, and out-of-sample performance depends on the split year.")
    referee = [("Is there post-crisis bias?", "Stage 1 exclusion and the Stage 6 row that keeps post-crisis years."),
               ("Why logit and not signals?", "Stage 4 and Stage 5 compare both."),
               ("Is the model overfitted?", "Stage 3 events per indicator, the ridge logit and the Stage 7 out-of-sample AUROC."),
               ("How was the threshold chosen?", "Stage 7 loss-based thresholds for several policymaker preferences."),
               ("Does it work in real time?", "Stage 7 recursive out-of-sample evaluation.")]
    exhibits = [("Table 1", "Univariate signals", "Stage 2"), ("Table 2", "Logit, ridge and composite", "Stage 4"), ("Table 3", "Discrimination and calibration", "Stage 5"),
                ("Table 4", "Robustness", "Stage 6"), ("Table 5", "Thresholds and usefulness", "Stage 7"), ("Figure 1", "ROC curve", "Stage 5 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("ews", spec, seed)
    summary = [stat("Observations", n), stat("Pre-crisis observations", ev), stat("AUROC (logit, in sample)", a_l, 3), stat("AUROC (composite)", a_c, 3),
               stat("AUROC (out of sample)", a_o if oos else None, 3)]
    notes = ["Nine stages: design with post-crisis exclusion, univariate signals and event counts, model tree, signal composite and logits, discrimination and calibration, robustness, thresholds and out-of-sample evaluation, paper kit, reproducibility.",
             "References: Kaminsky and Reinhart (1999), American Economic Review 89, 473-500; Bussiere and Fratzscher (2006), Journal of International Money and Finance 25, 953-973; "
             "Alessi and Detken (2011), European Journal of Political Economy 27, 520-533; Sarlin (2013), Economics Letters 119, 1-7; DeLong, DeLong and Clarke-Pearson (1988), Biometrics 44, 837-845; "
             "Laeven and Valencia (2020), IMF Economic Review 68, 307-361."]
    return result("ews", "Early-warning system for crises", n, summary, tabs, charts, notes)


# ==================================================================================================== 18 growth and development accounting
def growth_acc(df, spec):
    un = need(spec, "unit", "country")
    tn = need(spec, "time", "year")
    yn = need(spec, "output", "real GDP (constant prices)")
    kn = need(spec, "capital", "real capital stock (constant prices)")
    ln_ = need(spec, "labor", "employment")
    hn = spec.get("human_capital") or None
    sn = spec.get("labor_share") or None
    hrs = spec.get("hours") or None
    yl, kl = spec.get("output_level") or None, spec.get("capital_level") or None
    bench = spec.get("benchmark") or None
    year_lv = spec.get("level_year")
    alpha0 = float(spec.get("alpha", 1 / 3) or 1 / 3)
    tfp_chk = spec.get("tfp_check") or None
    cols = [c_ for c_ in [yn, kn, ln_, hn, sn, hrs, yl, kl, tfp_chk] if c_]
    distinct([un], [tn], [yn], [kn], [ln_], [hn] if hn else [], [sn] if sn else [], [hrs] if hrs else [])
    for c_ in [un, tn] + cols:
        if c_ not in df.columns:
            raise OESError(f"Column {c_} is not in the data.")
    d = df[[un, tn] + cols].copy()
    for c_ in [tn] + cols:
        d[c_] = pd.to_numeric(d[c_], errors="coerce")
    d = d.dropna(subset=[tn, yn, kn, ln_]).sort_values([un, tn]).reset_index(drop=True)
    d[un] = d[un].astype(str)
    if d[un].nunique() < 5:
        raise OESError("Growth and development accounting needs at least five units.")
    tabs, charts = [], []
    g = d.groupby(un)
    # ---------------------------------------------------------------- stage 1
    yrs = d[tn]
    tabs.append(N.stage(1, N.design_table("How much of output growth comes from capital, labour quality and productivity, and how much of the income gap between countries is productivity rather than factors?",
        [("Data structure", f"panel of {d[un].nunique()} units, {int(yrs.min())} to {int(yrs.max())}", f"{len(d)} unit-years"),
         ("Production function", "Y = A K^alpha (h L)^(1 - alpha); growth accounting recovers Hicks-neutral A as the residual, level accounting writes y = (K/Y)^(alpha/(1-alpha)) h A^(1/(1-alpha))", "Cobb-Douglas (Solow 1957; Hall and Jones 1999)."),
         ("Factor shares", f"time-varying 1 - {sn} (Tornqvist)" if sn else f"constant alpha = {N.num(alpha0, 3)}", "Shares measure output elasticities only under competitive factor markets."),
         ("Human capital", hn or "not used (raw labour)", "Labour quality index; without it, schooling gains end up in TFP."),
         ("Hours", hrs or "not used", "With hours, labour input is total hours; coverage is usually partial (Stage 6)."),
         ("Levels", f"{yl} and {kl} for cross-country comparisons" if yl and kl else "growth accounting only", "Levels need output and capital at common (PPP) prices.")],
        [(d[un].nunique() < 30, ("Few units", "Development-accounting variance shares are imprecise with few countries."))])))
    # ---------------------------------------------------------------- stage 2
    a_t = (1 - d[sn]) if sn else pd.Series(alpha0, index=d.index)
    a_bar = (a_t + g[sn].shift(1).rsub(1)) / 2 if sn else a_t
    gy = g[yn].transform(lambda x: np.log(x).diff())
    gk = g[kn].transform(lambda x: np.log(x).diff())
    gl = g[ln_].transform(lambda x: np.log(x).diff())
    gh = g[hn].transform(lambda x: np.log(x).diff()) if hn else pd.Series(0.0, index=d.index)
    gpw = gy - gl
    ck = a_bar * (gk - gl)
    chh = (1 - a_bar) * gh
    gA = gpw - ck - chh
    d["_gpw"], d["_ck"], d["_ch"], d["_gA"] = gpw * 100, ck * 100, chh * 100, gA * 100
    d["_ky"] = np.log(d[kn] / d[yn])
    share_rng = (float((1 - a_t).min()), float((1 - a_t).max())) if sn else None
    from statsmodels.tsa.stattools import adfuller
    rej, rejs, nky = 0, 0, 0
    trend_sig = 0
    for u_, gg in d.groupby(un):
        v = gg["_ky"].dropna().to_numpy()
        if len(v) >= 25:
            nky += 1
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if adfuller(v, regression="c", autolag="AIC")[1] < 0.05:
                    rej += 1
            if sn:
                sv = (gg[sn]).dropna().to_numpy()
                if len(sv) >= 25:
                    tt_ = np.arange(len(sv))
                    b_, se_, _, _ = _hac_ols(sv, np.column_stack([np.ones(len(sv)), tt_]), 3)
                    rejs += abs(b_[1] / se_[1]) > 1.96
                    trend_sig += 1
    corr_kA = float(np.corrcoef(d["_ck"].dropna(), d.loc[d["_ck"].notna(), "_gA"])[0, 1])
    pre = []
    if sn:
        pre.append(N.vrow("Range of the labour share", f"{N.num(share_rng[0], 2)} to {N.num(share_rng[1], 2)}", None, "0.2 to 0.9 plausible",
                          "plausible" if share_rng[0] > 0.2 and share_rng[1] < 0.9 else "extreme values", "Fine." if share_rng[0] > 0.2 and share_rng[1] < 0.9 else
                          "Extreme shares (self-employment, resource rents) distort the accounting: Stage 6 uses alpha = 1/3."))
        pre.append(N.vrow("Labour share has a significant trend (HAC t on a time trend), share of units", rejs / max(1, trend_sig), None, None, f"{rejs} of {trend_sig}",
                          "Time-varying shares (Tornqvist) are needed." if rejs / max(1, trend_sig) > 0.25 else "Shares are roughly constant; results will not depend much on the share choice."))
    pre += [N.vrow("ADF rejects a unit root in log K/Y, share of units (Kaldor fact)", rej / max(1, nky), None, None, f"{rej} of {nky}",
                   "Capital deepening is a transition, not a permanent trend, in most units." if rej / max(1, nky) > 0.5 else "K/Y trends in most units: capital deepening is persistent; read long-run TFP shares with care."),
            N.vrow("Correlation of capital-deepening and TFP contributions", corr_kA, None, None, "near zero" if abs(corr_kA) < 0.1 else ("positive" if corr_kA > 0 else "negative"),
                   "TFP growth and investment move together: TFP partly drives capital (Stage 7 reports the Klenow and Rodriguez-Clare variant)." if corr_kA > 0.2 else "Weak link; the standard split is informative."),
            N.vrow("Coverage of hours", float(d[hrs].notna().mean()) if hrs else 0.0, None, None, N.pct(float(d[hrs].notna().mean())) if hrs else "not supplied",
                   "Hours-adjusted accounting is a robustness row on the covered subsample." if hrs else "Workers only.")]
    tabs.append(N.stage(2, N.vtable("Pre-tests: factor shares, balanced-growth facts and data coverage", pre)))
    # ---------------------------------------------------------------- stage 3
    tabs.append(N.stage(3, N.tree_table([
        ("Are factor shares constant?", f"trend in {rejs} of {trend_sig} units" if sn else "no share series", "no" if sn and rejs / max(1, trend_sig) > 0.25 else "approximately",
         "Tornqvist shares from the data" if sn else f"alpha = {N.num(alpha0, 3)}"),
        ("Is labour quality available?", hn or "no", "yes" if hn else "no", "h enters the accounting" if hn else "schooling ends up in TFP"),
        ("Do capital and TFP co-move?", f"correlation {N.num(corr_kA, 2)}", "yes" if corr_kA > 0.2 else "no", "also report the K/Y form, where induced capital is credited to TFP"),
        ("Levels comparison", "PPP output and capital supplied" if yl and kl else "not supplied", "development accounting" if yl and kl else "growth accounting only",
         "Caselli (2005) success measures and Hall and Jones (1999) ratios")])))
    # ---------------------------------------------------------------- stage 4
    ok = d[["_gpw", "_ck", "_ch", "_gA"]].notna().all(1)
    dd = d[ok]
    periods = []
    edges = list(range(int(dd[tn].min()) // 10 * 10, int(dd[tn].max()) + 10, 10))
    for a_, b_ in zip(edges[:-1], edges[1:]):
        m_ = (dd[tn] > a_) & (dd[tn] <= b_)
        if m_.sum() < 20:
            continue
        sub = dd[m_].groupby(un)[["_gpw", "_ck", "_ch", "_gA"]].mean()
        periods.append([f"{a_ + 1} to {min(b_, int(dd[tn].max()))}", len(sub), f(sub["_gpw"].median(), 2), f(sub["_ck"].median(), 2), f(sub["_ch"].median(), 2), f(sub["_gA"].median(), 2),
                        N.pct(float(sub["_gA"].median() / sub["_gpw"].median()), 0)])
    tabs.append(N.stage(4, table("Growth accounting by decade (median over units of average annual contributions, percent)", ["Period", "Units", "Output per worker", "Capital deepening", "Human capital", "TFP", "TFP share (ratio of medians)"], periods,
                                 "Contributions: alpha (g_k - g_l), (1 - alpha) g_h and the residual g_A; growth rates are log differences x 100.")))
    full = dd.groupby(un)[["_gpw", "_ck", "_ch", "_gA"]].mean().sort_values("_gpw", ascending=False)
    pick = list(full.index[:5]) + list(full.index[-3:])
    if bench and bench in full.index and bench not in pick:
        pick.append(bench)
    tabs.append(N.stage(4, table("Growth accounting: fastest and slowest growing units over the whole sample", ["Unit", "Output per worker", "Capital deepening", "Human capital", "TFP"],
                                 [[u_, f(full.loc[u_, "_gpw"], 2), f(full.loc[u_, "_ck"], 2), f(full.loc[u_, "_ch"], 2), f(full.loc[u_, "_gA"], 2)] for u_ in pick])))
    lev_rows, succ = [], None
    if yl and kl:
        ly_year = int(year_lv) if year_lv not in (None, "") else int(d.dropna(subset=[yl, kl])[tn].max())
        cs = d[(d[tn] == ly_year)].dropna(subset=[yl, kl, ln_]).copy()
        if len(cs) >= 10:
            hpc = cs[hn] if hn else 1.0
            yw = cs[yl] / cs[ln_]
            kw = cs[kl] / cs[ln_]
            ykh = kw ** alpha0 * hpc ** (1 - alpha0)
            Al = yw / ykh
            vy = np.var(np.log(yw))
            succ = float(np.var(np.log(ykh)) / vy)
            succ2 = float(np.var(np.log(ykh)) / (np.var(np.log(ykh)) + np.var(np.log(Al))))
            p90 = np.percentile(yw, 90) / np.percentile(yw, 10)
            p90kh = np.percentile(ykh, 90) / np.percentile(ykh, 10)
            # Hall-Jones form: y = (K/Y)^(a/(1-a)) h A^
            KYc = (cs[kl] / cs[yl]) ** (alpha0 / (1 - alpha0))
            Ahj = yw / (KYc * hpc)
            ref = bench if bench and bench in set(cs[un]) else cs.loc[yw.idxmax(), un]
            ir = cs[un] == ref
            rel = pd.DataFrame({un: cs[un], "y": yw / float(yw[ir].iloc[0]), "ky": KYc / float(KYc[ir].iloc[0]),
                                "h": (hpc / float(hpc[ir].iloc[0])) if hn else 1.0, "A": Ahj / float(Ahj[ir].iloc[0])}).sort_values("y")
            sel_ = list(rel.index[:4]) + list(rel.index[len(rel) // 2 - 1:len(rel) // 2 + 1]) + list(rel.index[-3:])
            lev_rows = [[rel.loc[i, un], f(rel.loc[i, "y"], 3), f(rel.loc[i, "ky"], 3), f(rel.loc[i, "h"], 3) if hn else None, f(rel.loc[i, "A"], 3)] for i in dict.fromkeys(sel_)]
            tabs.append(N.stage(4, table(f"Development accounting in {ly_year}: Hall-Jones ratios relative to {ref}", ["Unit", "Output per worker", "(K/Y)^(a/(1-a))", "Human capital", "Productivity"], lev_rows,
                                         f"y = (K/Y)^(a/(1-a)) h A with a = {N.num(alpha0, 3)}; every column is relative to {ref}, and the product of the last three equals the first.")))
            tabs.append(N.stage(4, table(f"How much of the income dispersion do factors explain? ({ly_year}, {len(cs)} units)", ["Measure", "Value", "Meaning"],
                                         [["success1 = var(log y_KH) / var(log y)", f(succ, 3), "share of the variance of log output per worker explained by factors (Caselli 2005)"],
                                          ["success2 = var(log y_KH) / [var(log y_KH) + var(log A)]", f(succ2, 3), "the same, ignoring the covariance term"],
                                          ["90/10 ratio of output per worker", f(p90, 1), ""], ["90/10 ratio of y_KH", f(p90kh, 1), "if factors were all that differed"]])))
    # ---------------------------------------------------------------- stage 5
    diag = []
    if tfp_chk:
        gchk = g[tfp_chk].transform(lambda x: np.log(x).diff()) * 100
        m_ = d["_gA"].notna() & gchk.notna()
        if m_.sum() > 30:
            rr = float(np.corrcoef(d.loc[m_, "_gA"], gchk[m_])[0, 1])
            diag.append(N.vrow(f"Correlation of own TFP growth with {tfp_chk} growth", rr, None, "> 0.8", "consistent" if rr > 0.8 else "differs",
                               "The residual reproduces the published series." if rr > 0.8 else "Differences in shares or labour input explain the gap; check the definitions."))
    acf1 = dd.groupby(un)["_gA"].apply(lambda x: x.autocorr(1) if len(x) > 10 else np.nan).median()
    extreme = dd.loc[dd["_gA"].abs() > 15, [un, tn]]
    diag += [N.vrow("Median first-order autocorrelation of TFP growth", float(acf1), None, None, "little persistence" if abs(acf1) < 0.3 else "persistent", "TFP growth behaves like shocks around a trend." if abs(acf1) < 0.3 else "Persistent swings: report decade averages, not years."),
             N.vrow("Unit-years with |TFP growth| above 15%", int(len(extreme)), None, None, ", ".join(f"{a} {int(b)}" for a, b in extreme.head(6).to_numpy()) if len(extreme) else "none",
                    "Check these for data breaks (wars, revisions, oil exporters)." if len(extreme) else "No extreme years.")]
    tabs.append(N.stage(5, N.vtable("Diagnostics of the residual", diag)))
    # ---------------------------------------------------------------- stage 6
    rob = []

    def summ(gA_series, nm):
        x_ = gA_series[ok]
        sub = pd.DataFrame({un: d.loc[ok, un], "a": x_, "y": d.loc[ok, "_gpw"]}).groupby(un).mean()
        rob.append([nm, f(sub["a"].median(), 2), N.pct(float(sub["a"].median() / sub["y"].median()), 0)])
    summ(d["_gA"], "Baseline")
    gA_c = (gpw - alpha0 * (gk - gl) - (1 - alpha0) * gh) * 100
    summ(gA_c, f"Constant alpha = {N.num(alpha0, 3)}")
    if hn:
        summ((gpw - a_bar * (gk - gl)) * 100, "Without human capital")
    if hrs:
        gl2 = g[ln_].transform(lambda x: np.log(x).diff()) + pd.Series(np.log(d[hrs])).groupby(d[un]).diff()
        mh = gl2.notna()
        x_ = ((gy - gl2) - a_bar * (gk - gl2) - (1 - a_bar) * gh) * 100
        sub = pd.DataFrame({un: d.loc[mh & ok, un], "a": x_[mh & ok]}).groupby(un).mean()
        rob.append([f"Hours-adjusted labour ({sub.shape[0]} units with hours)", f(sub["a"].median(), 2), None])
    ky_form = (gpw - a_bar / (1 - a_bar) * (gk - gy) - gh) * 100
    summ(ky_form, "K/Y form: capital deepening induced by TFP is credited to TFP (labour-augmenting units)")
    tabs.append(N.stage(6, table("Robustness of the TFP contribution (median over units, percent a year)", ["Specification", "TFP growth", "TFP share of output-per-worker growth (ratio of medians)"], rob)))
    # ---------------------------------------------------------------- stage 7
    ext = []
    if yl and kl and succ is not None:
        for yy_ in sorted(set(d.dropna(subset=[yl, kl])[tn].astype(int)))[::10]:
            cs2 = d[d[tn] == yy_].dropna(subset=[yl, kl, ln_])
            if len(cs2) < 10:
                continue
            hp_ = cs2[hn] if hn else 1.0
            yw2 = cs2[yl] / cs2[ln_]
            ykh2 = (cs2[kl] / cs2[ln_]) ** alpha0 * hp_ ** (1 - alpha0)
            ext.append([str(yy_), len(cs2), f(np.var(np.log(ykh2)) / np.var(np.log(yw2)), 3), f(np.std(np.log(yw2)), 3)])
        if ext:
            tabs.append(N.stage(7, table("Development accounting over time", ["Year", "Units", "success1 (factor share of variance)", "Std. dev. of log output per worker"], ext)))
            charts.append(chart("Share of cross-country income variance explained by factors", [r_[0] for r_ in ext], [("success1", [r_[2] for r_ in ext])], "year", "share"))
    # convergence: does TFP growth depend on the initial TFP gap? (level vs growth)
    first = d.dropna(subset=["_gA"]).groupby(un).agg(t0=(tn, "min"), gA=("_gA", "mean"), gy=("_gpw", "mean"))
    if yl and kl:
        y0 = d.dropna(subset=[yl]).groupby(un).first()
        lw0 = np.log(y0[yl] / y0[ln_])
        z_ = first.join(lw0.rename("ly0")).dropna()
        if len(z_) > 10:
            bb, ss, _, _ = _hac_ols(z_["gy"].to_numpy(), np.column_stack([np.ones(len(z_)), z_["ly0"].to_numpy()]), 0)
            ba, sa, _, _ = _hac_ols(z_["gA"].to_numpy(), np.column_stack([np.ones(len(z_)), z_["ly0"].to_numpy()]), 0)
            tabs.append(N.stage(7, table("Levels against growth: do poorer units grow faster?", ["Regression on initial log output per worker", "Slope", "s.e.", "Implied speed"],
                                         [["Output-per-worker growth (beta convergence)", f(bb[1], 3), f(ss[1], 3), f(-np.log(1 + bb[1] / 100), 4) if bb[1] > -100 else None],
                                          ["TFP growth", f(ba[1], 3), f(sa[1], 3), None]],
                                         "Cross-section of unit averages; a negative slope means catch-up. Level differences in productivity can persist even when growth rates converge.")))
    charts.append(chart("Median contributions by decade", [r_[0] for r_ in periods], [("capital deepening", [r_[3] for r_ in periods]), ("human capital", [r_[4] for r_ in periods]), ("TFP", [r_[5] for r_ in periods])], "", "percent a year", kind="bar"))
    # ---------------------------------------------------------------- stage 8
    med = dd.groupby(un)[["_gpw", "_ck", "_ch", "_gA"]].mean().median()
    method = (f"We decompose growth in output per worker for {d[un].nunique()} countries ({int(yrs.min())} to {int(yrs.max())}) into capital deepening, human capital and total factor productivity, "
              + ("using time-varying Tornqvist labour shares" if sn else f"with a capital share of {N.num(alpha0, 2)}") + (" and the human capital index" if hn else "")
              + ". " + ("For levels, we compare output per worker at PPP across countries in the Hall and Jones (1999) form and report the success measures of Caselli (2005). " if yl and kl else "")
              + "We check the residual against a published TFP series and report results with constant shares, without human capital, with hours and in the K/Y form.")
    results = (f"For the median country, output per worker grew {N.num(med['_gpw'], 2)} percent a year, of which capital deepening contributed {N.num(med['_ck'], 2)}, human capital {N.num(med['_ch'], 2)} "
               f"and TFP {N.num(med['_gA'], 2)} points. " + (f"In the cross-section, factors explain {N.pct(succ, 0)} of the variance of log output per worker (success1), so productivity accounts for most of the income gap." if succ is not None and succ < 0.5
               else (f"In the cross-section, factors explain {N.pct(succ, 0)} of the variance of log output per worker." if succ is not None else "")))
    limits = ("TFP is a residual and absorbs measurement error in capital, human capital and shares, as well as markups and capacity utilisation. Capital stocks are built from investment with assumed depreciation; "
              "human capital indices map schooling into productivity with common returns. Level comparisons depend on PPP prices for capital, which are imprecise for poor countries.")
    referee = [("Why these factor shares?", "Stage 2 share tests and the Stage 6 constant-share row."),
               ("Is TFP just mismeasured inputs?", "Stage 5 comparison with a published series and the Stage 6 rows."),
               ("Should induced capital count as TFP?", "Stage 6 K/Y form (Klenow and Rodriguez-Clare 1997)."),
               ("Do factors or productivity explain income gaps?", "Stage 4 Hall-Jones ratios and success measures; Stage 7 over time."),
               ("Are the results driven by outliers?", "Stage 5 extreme TFP years and decade medians in Stage 4.")]
    exhibits = [("Table 1", "Pre-tests", "Stage 2"), ("Table 2", "Growth accounting by decade", "Stage 4"), ("Table 3", "Development accounting", "Stage 4"),
                ("Table 4", "Robustness", "Stage 6"), ("Figure 1", "Contributions by decade", "Stage 7 chart"), ("Figure 2", "Success measure over time", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("growth_acc", spec, None)
    summary = [stat("Units", d[un].nunique()), stat("Unit-years", len(dd)), stat("Median growth of output per worker", float(med["_gpw"]), 2), stat("Median TFP contribution", float(med["_gA"]), 2),
               stat("success1 (levels)", succ, 3)]
    notes = ["Nine stages: design, share and balanced-growth tests, accounting choices, growth and development accounting, diagnostics of the residual, robustness, levels against growth, paper kit, reproducibility.",
             "References: Solow (1957), Review of Economics and Statistics 39, 312-320; Hall and Jones (1999), Quarterly Journal of Economics 114, 83-116; Caselli (2005), Handbook of Economic Growth 1A, 679-741; "
             "Klenow and Rodriguez-Clare (1997), NBER Macroeconomics Annual 12, 73-103; Feenstra, Inklaar and Timmer (2015), American Economic Review 105, 3150-3182."]
    return result("growth_acc", "Growth and development accounting", len(dd), summary, tabs, charts, notes)
