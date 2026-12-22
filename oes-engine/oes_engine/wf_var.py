"""Paper workflows for structural macro models: proxy SVAR, long-run and max-share SVAR, LP-IV with smooth local
projections, quantile VAR and quantile local projections, asymmetric causality (Hatemi-J) and frequency-domain and
time-varying Granger causality. Each workflow runs pre-tests, specification, estimation, diagnostics and robustness
checks on one dataset (see wf_core.py)."""
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from .core import OESError, as_list, chart, distinct, f, int_option, need, result, stat, table, test_row, tests_table
from .diagnostics import resid_tests
from .timeseries import _series_frame
from . import wf_core as W


def _band_level(spec):
    level = float(spec.get("level", 90) or 90)
    if level not in (68.0, 90.0, 95.0):
        raise OESError("The band level must be 68, 90 or 95.")
    return level


def _bands(draws, level):
    lo_q, hi_q = (100 - level) / 2, 100 - (100 - level) / 2
    return np.percentile(draws, lo_q, axis=0), np.percentile(draws, hi_q, axis=0)


def _prep_var(df, spec, names, extra=()):
    d, labels = _series_frame(df, spec, list(names) + list(extra))
    if spec.get("transform", "levels") == "diff":
        dd = d[list(names)].diff()
        for c in extra:
            dd[c] = d[c]
        keep = dd[list(names)].notna().all(axis=1).to_numpy()
        d = dd[keep].reset_index(drop=True)
        labels = [l for l, k in zip(labels, keep) if k]
    return d, labels


# ================================================================================================ proxy SVAR
def _proxy_impact(U, z, s, unit=False, Sigma=None):
    """Relative impact b = cov(z, u) / cov(z, u_s). With unit=True the column is scaled so the structural shock has
    unit variance: b / sqrt(b' Sigma^-1 b) (Stock and Watson 2018, eq. 18)."""
    ok = ~np.isnan(z)
    zc = z[ok] - z[ok].mean()
    uc = U[ok] - U[ok].mean(axis=0)
    c = zc @ uc / len(zc)
    b = c / c[s]
    if unit:
        b = b / np.sqrt(b @ np.linalg.solve(Sigma, b))
    return b


def _first_stage(U, z, s, X=None):
    """Regression of the shock variable's residual on the instrument: robust F, R-squared and the slope."""
    ok = ~np.isnan(z)
    zv, uv = z[ok], U[ok, s]
    zc, uc = zv - zv.mean(), uv - uv.mean()
    slope = (zc @ uc) / (zc @ zc)
    e = uc - slope * zc
    se = np.sqrt((zc ** 2 * e ** 2).sum()) / (zc @ zc)
    Fr = (slope / se) ** 2
    se0 = np.sqrt((e @ e) / (len(e) - 2) / (zc @ zc))
    F0 = (slope / se0) ** 2
    r2 = (zc @ uc) ** 2 / ((zc @ zc) * (uc @ uc))
    return Fr, F0, r2, int(ok.sum())


def _ar_set(U, z, s, i, level):
    """Weak-instrument-robust Anderson-Rubin confidence set for the impact b_i = cov(z, u_i) / cov(z, u_s)
    (Montiel Olea, Stock and Watson 2021): the values beta with cov(z, u_i - beta u_s) = 0 not rejected by a
    heteroskedasticity-robust test. Solves the quadratic inequality in closed form."""
    ok = ~np.isnan(z)
    zc = z[ok] - z[ok].mean()
    g = zc * (U[ok, i] - U[ok, i].mean())
    h = zc * (U[ok, s] - U[ok, s].mean())
    m = len(zc)
    a, c = g.mean(), h.mean()
    Vaa, Vcc, Vac = g.var() / m, h.var() / m, np.cov(g, h, bias=True)[0, 1] / m
    k = stats.chi2.ppf(level / 100, 1)
    qa, qb, qc = c * c - k * Vcc, -2 * (a * c - k * Vac), a * a - k * Vaa
    disc = qb * qb - 4 * qa * qc
    if qa > 0:
        if disc < 0:
            return "empty"
        r = np.sqrt(disc)
        return f"[{f((-qb - r) / (2 * qa), 4)}, {f((-qb + r) / (2 * qa), 4)}]"
    if disc <= 0:
        return "unbounded (all values)"
    r = np.sqrt(disc)
    lo, hi = sorted(((-qb - r) / (2 * qa), (-qb + r) / (2 * qa)))
    return f"unbounded: below {f(lo, 4)} or above {f(hi, 4)}"


def _proxy_irf(Y, p, s, z_full, H, size):
    Bc, A, U, X = W.var_fit(Y, p)
    zr = z_full[p:]
    Psi = W.ma_coefs(A, H)
    b = _proxy_impact(U, zr, s) * size
    return Psi @ b, Bc, A, U, X, zr


def proxy_svar(df, spec):
    names = as_list(need(spec, "vars", "VAR variables"))
    inst = need(spec, "instrument", "instrument (external shock series)")
    alt = spec.get("alt_instrument") or None
    shock = spec.get("shock") or names[0]
    if len(names) < 2:
        raise OESError("The proxy SVAR needs at least two variables.")
    if shock not in names:
        raise OESError("The policy (shock) variable must be one of the VAR variables.")
    distinct(names, [inst] + ([alt] if alt else []))
    d, labels = _prep_var(df, spec, names, [inst] + ([alt] if alt else []))
    n, s = len(names), names.index(shock)
    maxl = int_option(spec, "max_lags", 12, 1, 24, "Maximum lag")
    ic = spec.get("ic", "aic") or "aic"
    H = int_option(spec, "horizon", 36, 4, 60, "Horizon")
    B = int_option(spec, "boot", 200, 50, 2000, "Bootstrap replications")
    level = _band_level(spec)
    size = float(spec.get("size", 1) or 1)
    Y = d[names].to_numpy(float)
    z = d[inst].to_numpy(float)
    if np.isnan(Y).any():
        raise OESError("The VAR variables have missing values inside the sample. Fill them or shorten the sample.")
    T = len(Y)
    maxl = min(maxl, max(1, (T - 20) // (n + 1)))
    tabs, charts, notes = [], [], []
    # ---- step 1: pre-tests
    tabs.append(W.step(1, W.descriptives(d, names + [inst], labels)))
    ur, orders = W.unit_root_table(d, names, note="A VAR in levels stays valid with I(1) or cointegrated variables when the goal is impulse responses (Sims, Stock and Watson 1990), which is why proxy SVARs are usually estimated in levels.")
    tabs.append(W.step(1, ur))
    # ---- step 2: lag order and the reduced-form VAR
    lagtab, p0, ch = W.var_lag_table(Y, maxl, ic)
    p = int_option(spec, "lags", p0, 1, 24, "VAR lag order") if spec.get("lags") not in (None, "", "auto") else p0
    tabs.append(W.step(2, W.used_lags(lagtab, p, spec, ic)))
    if T < 30 + p * n:
        raise OESError("Too few observations for the chosen number of variables and lags.")
    irf, Bc, A, U, X, zr = _proxy_irf(Y, p, s, z, H, size)
    k = X.shape[1]
    Sigma = U.T @ U / (len(U) - k)
    if (~np.isnan(zr)).sum() < 30:
        raise OESError("The instrument needs at least 30 non-missing observations inside the estimation sample.")
    # instrument relevance and exogeneity checks
    Fr, F0, r2, nz = _first_stage(U, zr, s)
    inst_rows = [test_row("First stage: robust F (instrument on the policy residual)", Fr, stats.chi2.sf(Fr, 1), "relevance; above 10 is the usual rule (Montiel Olea, Stock and Watson 2021)", dist="chi2", df=1),
                 test_row("First stage: conventional F", F0, stats.f.sf(F0, 1, nz - 2), f"{nz} observations with the instrument", dist="F", df=(1, nz - 2)),
                 ["First stage: R-squared", f(r2, 4), None, "share of the policy residual explained by the instrument"]]
    import statsmodels.api as sm
    ok = ~np.isnan(zr)
    Xl = X[ok]
    fit = sm.OLS(zr[ok], Xl).fit(cov_type="HC1")
    R = np.eye(Xl.shape[1])[1:]
    wt = fit.wald_test(R, scalar=True, use_f=True)
    inst_rows.append(test_row("Instrument predictable from lagged data (F)", float(wt.statistic), float(wt.pvalue),
                              "H0: lags of the VAR variables do not predict the instrument; a rejection casts doubt on exogeneity", dist="F", df=(R.shape[0], int(ok.sum()) - Xl.shape[1])))
    from statsmodels.stats.diagnostic import acorr_ljungbox
    lb = acorr_ljungbox(zr[ok], lags=[min(12, nz // 5)], return_df=True)
    inst_rows.append(test_row("Instrument serial correlation (Ljung-Box)", float(lb["lb_stat"].iloc[0]), float(lb["lb_pvalue"].iloc[0]),
                              "H0: no autocorrelation; a true shock series should be close to white noise"))
    tabs.append(W.step(2, tests_table(inst_rows, "Instrument relevance and exogeneity checks"), "Instrument"))
    # ---- step 3: proxy SVAR impulse responses with wild bootstrap bands
    rng = np.random.default_rng(int(spec.get("seed", 12345) or 12345))
    draws = np.empty((B, H + 1, n))
    fsd = np.empty(B)
    good = 0
    for b in range(B):
        w = rng.choice([-1.0, 1.0], size=len(U))
        Ys = W.var_simulate(Y, Bc, p, U * w[:, None])
        zb = np.full(T, np.nan)
        zb[p:] = zr * w
        try:
            r, _, _, Ub, _, _ = _proxy_irf(Ys, p, s, zb, H, size)
            fsd[good] = _first_stage(Ub, zb[p:], s)[0]
        except (np.linalg.LinAlgError, FloatingPointError, ZeroDivisionError):
            continue
        draws[good] = r
        good += 1
    if good < 30:
        raise OESError("The bootstrap failed too often. Reduce the number of lags.")
    draws = draws[:good]
    lo, hi = _bands(draws, level)
    hx = list(range(H + 1))
    for i, nm in enumerate(names):
        charts.append(chart(f"Response of {nm} to the {shock} shock (proxy SVAR)", hx, [("response", irf[:, i])], "horizon", nm, band=(lo[:, i], hi[:, i])))
    hs = sorted({0, 1, 3, 6, 12, 24, H} & set(range(H + 1)))
    rows = [[nm, h, f(irf[h, i]), f(lo[h, i]), f(hi[h, i]), "yes" if lo[h, i] > 0 or hi[h, i] < 0 else "no"] for i, nm in enumerate(names) for h in hs]
    tabs.append(W.step(3, table(f"Impulse responses to the {shock} shock", ["Variable", "Horizon", "Response", f"{level:g}% low", f"{level:g}% high", "Band excludes 0"], rows,
                                f"Shock scaled to raise {shock} by {f(size, 4)} on impact. Wild (Rademacher) residual bootstrap, {good} draws; the instrument is resampled with the same signs as the residuals (Mertens and Ravn 2013).")))
    ar_rows = [[nm, f(irf[0, i]), _ar_set(U, zr, s, i, level)] for i, nm in enumerate(names) if i != s]
    tabs.append(W.step(3, table(f"Weak-instrument-robust {level:g}% confidence sets for the impact responses", ["Variable", "Impact (h = 0)", "Anderson-Rubin set"],
                                [[r[0], r[1], r[2]] for r in ar_rows],
                                f"Impact of a shock that raises {shock} by one unit. The Anderson-Rubin set stays valid however weak the instrument is (Montiel Olea, Stock and Watson 2021); "
                                "it is unbounded when the instrument cannot reject a zero first stage at this level. Multiply by the shock size for a scaled shock.")))
    # variance share of the identified shock (unit-variance normalisation)
    Psi = W.ma_coefs(A, H)
    bu = _proxy_impact(U, zr, s, unit=True, Sigma=Sigma)
    contrib = np.cumsum((Psi @ bu) ** 2, axis=0)
    tot = np.cumsum(np.einsum("hij,jk,hik->hi", Psi, Sigma, Psi), axis=0)
    fh = sorted({1, 6, 12, 24, H} & set(range(1, H + 1)))
    tabs.append(W.step(3, table(f"Share of forecast-error variance due to the {shock} shock (%)", ["Variable"] + [f"h = {h}" for h in fh],
                                [[nm] + [f(100 * contrib[h - 1, i] / tot[h - 1, i], 2) for h in fh] for i, nm in enumerate(names)],
                                "The shock is normalised to unit variance, b / sqrt(b' Sigma^-1 b), which the proxy identifies without the other shocks (Stock and Watson 2018). Point estimates.")))
    eps = U @ np.linalg.solve(Sigma, bu)
    charts.append(chart(f"Estimated {shock} shock (unit variance)", labels[p:], [("shock", eps)], "", "standard deviations", kind="bar"))
    # ---- step 4: diagnostics
    tabs.append(W.step(4, resid_tests(U, names, title="Residual diagnostics of the reduced-form VAR")))
    stab = [W.stability_row(A)]
    weak = float(np.mean(fsd[:good] < 10))
    stab.append(["Bootstrap draws with a first-stage F below 10", f"{100 * weak:.1f}%", None, "a large share means the bands understate the uncertainty from a weak instrument"])
    tabs.append(W.step(4, tests_table(stab, "Stability and instrument strength across bootstrap draws")))
    # ---- step 5: robustness
    rb_rows = []
    def _row(label, r):
        return [label] + [f(r[0, i]) for i in range(n)] + [f(r[min(12, H), i]) for i in range(n)]
    rb_rows.append(_row(f"Baseline: proxy, {p} lag(s)", irf))
    for alt_p, lab in ((ch["bic"], "BIC"), (ch["aic"], "AIC"), (min(p + 6, maxl), "longer")):
        alt_p = max(1, int(alt_p))
        if alt_p == p:
            continue
        try:
            r, *_ = _proxy_irf(Y, alt_p, s, z, H, size)
            rb_rows.append(_row(f"Proxy, {alt_p} lag(s) ({lab})", r))
        except np.linalg.LinAlgError:
            pass
    if alt:
        za = d[alt].to_numpy(float)
        if (~np.isnan(za[p:])).sum() >= 30:
            r, *_ = _proxy_irf(Y, p, s, za, H, size)
            Fa = _first_stage(U, za[p:], s)[0]
            rb_rows.append(_row(f"Alternative instrument {alt} (F = {Fa:.1f})", r))
    # recursive identification with the policy variable ordered last among slow variables: Cholesky, unit shock
    Cc = np.linalg.cholesky(Sigma)
    rc = Psi @ (Cc[:, s] / Cc[s, s] * size)
    rb_rows.append(_row(f"Recursive (Cholesky), {shock} in position {s + 1}", rc))
    half = T // 2
    if half > 40 + p * n:
        zh = z.copy()
        zh[half:] = np.nan
        try:
            r, *_ = _proxy_irf(Y[:], p, s, zh, H, size)
            rb_rows.append(_row(f"Instrument sample to {labels[half - 1]} only", r))
        except (np.linalg.LinAlgError, ZeroDivisionError):
            pass
    cols = ["Specification"] + [f"{nm}, h = 0" for nm in names] + [f"{nm}, h = {min(12, H)}" for nm in names]
    tabs.append(W.step(5, table("Responses under alternative specifications", cols, rb_rows,
                                "Point responses to a shock that raises the policy variable by the chosen size on impact. Similar numbers across rows support the baseline.")))
    summary = [stat("Observations", len(U)), stat("Lags", p), stat("Variables", n), stat("Policy variable", shock), stat("Instrument", inst),
               stat("First-stage robust F", Fr, 2), stat("Bootstrap draws", good)]
    notes = ["Workflow: unit-root pre-tests and lag choice, a reduced-form VAR in levels, a check that the instrument is relevant and not predictable from past data, "
             "proxy-identified responses with bootstrap bands and variance shares, residual and stability diagnostics, and robustness to the lag order, recursive identification and the instrument sample.",
             "Identification: the instrument must be correlated with the policy shock and uncorrelated with all other structural shocks (Stock and Watson 2012; Mertens and Ravn 2013; Gertler and Karadi 2015). Only relevance can be tested."]
    if Fr < 10:
        notes.append("The first-stage F is below 10: the instrument is weak and the bands are unreliable. Report weak-instrument-robust intervals (Montiel Olea, Stock and Watson 2021) or a stronger instrument.")
    if spec.get("transform", "levels") == "diff":
        notes.append("The variables were first-differenced, so the responses are of the changes.")
    return result("proxy_svar", f"Proxy SVAR workflow: {shock} shock", len(U), summary, tabs, charts, notes)


# ================================================================================================ long-run and max-share SVAR
SVAR_ID = {"longrun": "Long-run restriction (Blanchard-Quah 1989)", "maxshare": "Maximum forecast-error-variance share (Uhlig 2004; Francis et al. 2014)",
           "news": "Maximum share with no impact effect (news shock; Barsky and Sims 2011)"}


def _target_ma(Psi, cum):
    """Moving-average coefficients for the target variable's row: of the level when the target enters in differences."""
    return np.cumsum(Psi, axis=0) if cum else Psi


def _identify(method, A, Sigma, H, kshare, cum):
    """Impact vector of the shock of interest for the target, which is ordered first. Returns (impact column, gamma)."""
    n = Sigma.shape[0]
    C = np.linalg.cholesky(Sigma)
    if method == "longrun":
        Ainf = np.eye(n) - sum(A)
        Lr = np.linalg.cholesky(np.linalg.inv(Ainf) @ Sigma @ np.linalg.inv(Ainf).T)
        Bm = Ainf @ Lr
        g = np.linalg.solve(C, Bm[:, 0])
        return Bm[:, 0], g / np.linalg.norm(g)
    Psi = W.ma_coefs(A, max(H, kshare))
    P = _target_ma(Psi, cum)[:kshare + 1, 0, :] @ C        # (k+1) x n: responses of the target to the Cholesky shocks
    S = P.T @ P
    lo = 1 if method == "news" else 0
    w, V = np.linalg.eigh(S[lo:, lo:])
    g = np.zeros(n)
    g[lo:] = V[:, -1]
    b = C @ g
    resp = _target_ma(Psi, cum)[kshare, 0, :] @ b
    if resp < 0:
        g, b = -g, -b
    return b, g


def _fev_share(Psi, b, Sigma, i, k, cum):
    Pt = _target_ma(Psi, cum)[:k + 1, i, :]
    num = float(((Pt @ b) ** 2).sum())
    den = float(np.einsum("hj,jk,hk->", Pt, Sigma, Pt))
    return num / den


def maxshare_svar(df, spec):
    names = as_list(need(spec, "vars", "VAR variables (the target first)"))
    target = spec.get("target") or names[0]
    if len(names) < 2:
        raise OESError("This SVAR needs at least two variables.")
    if target not in names:
        raise OESError("The target variable must be one of the VAR variables.")
    names = [target] + [v for v in names if v != target]
    method = spec.get("identification", "maxshare") or "maxshare"
    if method not in SVAR_ID:
        raise OESError("Identification must be longrun, maxshare or news.")
    cum = (spec.get("cumulate", "yes") or "yes") == "yes"
    d, labels = _prep_var(df, spec, names)
    n = len(names)
    maxl = int_option(spec, "max_lags", 8, 1, 24, "Maximum lag")
    ic = spec.get("ic", "aic") or "aic"
    H = int_option(spec, "horizon", 40, 4, 80, "Horizon")
    kshare = int_option(spec, "share_horizon", 40, 1, 200, "Horizon of the maximized variance share")
    B = int_option(spec, "boot", 200, 50, 2000, "Bootstrap replications")
    level = _band_level(spec)
    Y = d[names].to_numpy(float)
    if np.isnan(Y).any():
        raise OESError("The variables have missing values inside the sample.")
    T = len(Y)
    maxl = min(maxl, max(1, (T - 20) // (n + 1)))
    tabs, charts = [], []
    tabs.append(W.step(1, W.descriptives(d, names, labels)))
    ur, orders = W.unit_root_table(d, names, note="Long-run restrictions need a stationary VAR: enter trending variables in growth rates or differences.")
    tabs.append(W.step(1, ur))
    i1 = [v for v in names if orders[v] == 1]
    if len(i1) >= 2:
        from statsmodels.tsa.vector_ar.vecm import coint_johansen
        jo = coint_johansen(d[i1].to_numpy(float), 0, 1)
        jrows = [[r, f(jo.lr1[r], 3), f(jo.cvt[r, 1], 3), "reject" if jo.lr1[r] > jo.cvt[r, 1] else "do not reject"] for r in range(len(i1))]
        tabs.append(W.step(1, table("Johansen trace test among the I(1) variables", ["Rank under H0 (at most)", "Trace", "5% critical value", "Decision"], jrows,
                                    "Constant in the cointegrating relation, one lagged difference. Cointegrated I(1) variables can enter the VAR in levels; "
                                    "variables that are I(1) without cointegration should enter in differences before long-run identification."), "Cointegration"))
    lagtab, p0, ch = W.var_lag_table(Y, maxl, ic)
    p = int_option(spec, "lags", p0, 1, 24, "VAR lag order") if spec.get("lags") not in (None, "", "auto") else p0
    tabs.append(W.step(2, W.used_lags(lagtab, p, spec, ic)))
    if T < 30 + p * n:
        raise OESError("Too few observations for the chosen number of variables and lags.")
    Bc, A, U, X = W.var_fit(Y, p)
    k = X.shape[1]
    Sigma = U.T @ U / (len(U) - k)
    roots = np.abs(np.linalg.eigvals(W.companion(A))).max()
    if method == "longrun" and roots >= 0.9999:
        raise OESError("Long-run identification needs a stationary VAR. Enter the trending variables in growth rates.")
    b, g = _identify(method, A, Sigma, H, kshare, cum)
    Hm = max(H, kshare)
    Psi = W.ma_coefs(A, Hm)
    irf = Psi[:H + 1] @ b
    irf_t = _target_ma(Psi, cum)[:H + 1, 0, :] @ b
    # bootstrap
    rng = np.random.default_rng(int(spec.get("seed", 12345) or 12345))
    draws = np.empty((B, H + 1, n))
    tdraw = np.empty((B, H + 1))
    good = 0
    for r in range(B):
        w = rng.choice([-1.0, 1.0], size=len(U))
        Ys = W.var_simulate(Y, Bc, p, U * w[:, None])
        try:
            _, Ab, Ub, _ = W.var_fit(Ys, p)
            Sb = Ub.T @ Ub / (len(Ub) - k)
            if method == "longrun" and np.abs(np.linalg.eigvals(W.companion(Ab))).max() >= 0.9999:
                continue
            bb, _ = _identify(method, Ab, Sb, H, kshare, cum)
            Pb = W.ma_coefs(Ab, Hm)
            if method == "longrun":
                lr = (np.linalg.inv(np.eye(n) - sum(Ab)) @ bb)[0]
                if lr < 0:
                    bb = -bb
        except np.linalg.LinAlgError:
            continue
        draws[good] = Pb[:H + 1] @ bb
        tdraw[good] = _target_ma(Pb, cum)[:H + 1, 0, :] @ bb
        good += 1
    if good < 30:
        raise OESError("The bootstrap failed too often. Reduce the number of lags.")
    lo, hi = _bands(draws[:good], level)
    tlo, thi = _bands(tdraw[:good], level)
    hx = list(range(H + 1))
    tname = f"{target} (level)" if cum else target
    charts.append(chart(f"Response of {tname}", hx, [("response", irf_t)], "horizon", tname, band=(tlo, thi)))
    for i, nm in enumerate(names[1:], 1):
        charts.append(chart(f"Response of {nm}", hx, [("response", irf[:, i])], "horizon", nm, band=(lo[:, i], hi[:, i])))
    hs = sorted({0, 1, 4, 8, 12, 20, H} & set(range(H + 1)))
    rows = [[tname, h, f(irf_t[h]), f(tlo[h]), f(thi[h])] for h in hs]
    rows += [[nm, h, f(irf[h, i]), f(lo[h, i]), f(hi[h, i])] for i, nm in enumerate(names[1:], 1) for h in hs]
    tabs.append(W.step(3, table("Impulse responses to a one-standard-deviation identified shock", ["Variable", "Horizon", "Response", f"{level:g}% low", f"{level:g}% high"], rows,
                                f"{SVAR_ID[method]}. Wild residual bootstrap with {good} draws; the shock is re-identified in every draw.")))
    fh = sorted({1, 4, 8, 20, 40, H} & set(range(1, H + 1)))
    srows = []
    for i, nm in enumerate(names):
        c = cum and i == 0
        srows.append([f"{nm} (level)" if c else nm] + [f(100 * _fev_share(Psi, b, Sigma, i, h, c), 2) for h in fh])
    tabs.append(W.step(3, table("Share of forecast-error variance explained by the identified shock (%)", ["Variable"] + [f"h = {h}" for h in fh], srows,
                                "Point estimates. " + (f"The share of {target} at horizon {kshare} is the quantity the max-share method maximizes." if method != "longrun" else ""))))
    if method == "longrun":
        LR = np.linalg.inv(np.eye(n) - sum(A)) @ b
        tabs.append(W.step(3, table("Long-run effect of the identified shock", ["Variable", "Long-run effect"], [[nm, f(LR[i])] for i, nm in enumerate(names)],
                                    f"Only this shock moves {target} permanently; the other shocks' long-run effect on it is zero by construction.")))
    eps = U @ np.linalg.solve(np.linalg.cholesky(Sigma), np.eye(n)).T @ g
    charts.append(chart("Estimated identified shock", labels[p:], [("shock", eps)], "", "standard deviations", kind="bar"))
    # diagnostics
    tabs.append(W.step(4, resid_tests(U, names, title="Residual diagnostics of the reduced-form VAR")))
    tabs.append(W.step(4, tests_table([W.stability_row(A)], "Stability")))
    # robustness
    rb = []
    def _rowb(label, Ax, Sx, bx, kk=kshare):
        Px = W.ma_coefs(Ax, max(H, kk))
        it = _target_ma(Px, cum)[:H + 1, 0, :] @ bx
        ii = Px[:H + 1] @ bx
        return [label, f(it[0]), f(it[min(8, H)]), f(it[H])] + [f(ii[min(4, H), j]) for j in range(1, n)] + [f(100 * _fev_share(Px, bx, Sx, 0, min(kk, H), cum), 1)]
    rb.append(_rowb(f"Baseline: {method}, {p} lag(s)", A, Sigma, b))
    alt_methods = [m for m in ("longrun", "maxshare", "news") if m != method]
    for m in alt_methods:
        if m == "longrun" and roots >= 0.9999:
            continue
        try:
            bm, _ = _identify(m, A, Sigma, H, kshare, cum)
            if m == "longrun" and (np.linalg.inv(np.eye(n) - sum(A)) @ bm)[0] < 0:
                bm = -bm
            rb.append(_rowb(f"Identification: {m}", A, Sigma, bm))
        except np.linalg.LinAlgError:
            pass
    if method != "longrun":
        for kk in sorted({max(1, kshare // 2), 2 * kshare} - {kshare}):
            bm, _ = _identify(method, A, Sigma, H, kk, cum)
            rb.append(_rowb(f"Share horizon {kk}", A, Sigma, bm, kk))
    for alt_p in sorted({max(1, ch["bic"]), min(p + 4, maxl)} - {p}):
        _, Ax, Ux, Xx = W.var_fit(Y, alt_p)
        Sx = Ux.T @ Ux / (len(Ux) - Xx.shape[1])
        try:
            bm, _ = _identify(method, Ax, Sx, H, kshare, cum)
            if method == "longrun" and (np.linalg.inv(np.eye(n) - sum(Ax)) @ bm)[0] < 0:
                bm = -bm
            rb.append(_rowb(f"{alt_p} lag(s)", Ax, Sx, bm))
        except np.linalg.LinAlgError:
            pass
    half = T // 2
    for lab, Ysub in ((f"First half ({labels[0]} to {labels[half - 1]})", Y[:half]), (f"Second half ({labels[half]} to {labels[-1]})", Y[half:])):
        if len(Ysub) < 30 + p * n:
            continue
        _, Ax, Ux, Xx = W.var_fit(Ysub, p)
        Sx = Ux.T @ Ux / (len(Ux) - Xx.shape[1])
        try:
            if method == "longrun" and np.abs(np.linalg.eigvals(W.companion(Ax))).max() >= 0.9999:
                continue
            bm, _ = _identify(method, Ax, Sx, H, kshare, cum)
            if method == "longrun" and (np.linalg.inv(np.eye(n) - sum(Ax)) @ bm)[0] < 0:
                bm = -bm
            rb.append(_rowb(lab, Ax, Sx, bm))
        except np.linalg.LinAlgError:
            pass
    cols = ["Specification", f"{tname}, h = 0", f"{tname}, h = {min(8, H)}", f"{tname}, h = {H}"] + [f"{nm}, h = {min(4, H)}" for nm in names[1:]] + [f"Variance share of {target} at h = {min(kshare, H)} (%)"]
    tabs.append(W.step(5, table("Responses under alternative identifications, lags and subsamples", cols, rb,
                                "Point estimates for a one-standard-deviation shock. Francis et al. (2014) show the max-share shock at a long horizon approximates the long-run (Blanchard-Quah) shock; agreement between the two rows supports either.")))
    summary = [stat("Observations", len(U)), stat("Lags", p), stat("Variables", n), stat("Identification", SVAR_ID[method]), stat("Target", target),
               stat(f"Variance share of {target} at h = {min(kshare, H)} (%)", 100 * _fev_share(Psi, b, Sigma, 0, min(kshare, H), cum), 2), stat("Bootstrap draws", good)]
    notes = ["Workflow: unit-root and cointegration pre-tests, lag choice, the identified shock with bootstrap bands and variance shares, residual and stability diagnostics, "
             "and robustness to the identification scheme, the share horizon, the lag order and the subsample."]
    if method == "longrun":
        notes.append(f"Blanchard-Quah: the identified shock is the only one with a permanent effect on {target}. The VAR must be stationary, so {target} usually enters in growth rates; its level response is the cumulated response.")
    else:
        notes.append(f"Max share: the shock explains as much as possible of the forecast-error variance of {target}{' (level)' if cum else ''} over horizons 0 to {kshare}. "
                     "It is the eigenvector with the largest eigenvalue of the sum of squared Cholesky responses (Uhlig 2004; Francis, Owyang, Roush and DiCecio 2014).")
        if method == "news":
            notes.append(f"News shock: the shock is also restricted to have no effect on {target} on impact (Barsky and Sims 2011), so it moves {target} only with a delay.")
    if cum:
        notes.append(f"{target} is treated as a growth rate; its responses and variance shares are for its level (the cumulated growth rate).")
    return result("maxshare_svar", f"Long-run and max-share SVAR workflow: {target}", len(U), summary, tabs, charts, notes)


# ================================================================================================ LP-IV and smooth local projections
def _lp_design(d, y, shock, inst, contemp, controls, p, kind, aug=False):
    """Base regressors at date t (shock, contemporaneous controls, lags) and the outcome at each horizon."""
    from .lp import _outcome
    plag = p + (1 if aug else 0)
    base = pd.DataFrame({shock: d[shock]})
    for c in contemp:
        base[c] = d[c]
    for k in range(1, plag + 1):
        for c in [y, shock] + contemp + controls:
            base[f"{c}_l{k}"] = d[c].shift(k)
    return base, (lambda h: _outcome(d[y], h, kind))


def _lp_path(d, y, shock, inst, contemp, controls, p, H, kind, cov="hac", aug=False):
    """Horizon-by-horizon LP (OLS) or LP-IV (2SLS): response, standard error and observations at each horizon, and the
    first-stage F (robust) at each horizon for LP-IV."""
    import statsmodels.api as sm
    from .timeseries import iv_fit
    base, outc = _lp_design(d, y, shock, inst, contemp, controls, p, kind, aug)
    Zexo = [c for c in base.columns if c != shock]
    out = []
    for h in range(H + 1):
        fr = pd.concat([outc(h).rename("_y"), base] + ([d[[inst]]] if inst else []), axis=1).dropna()
        if len(fr) < len(base.columns) + 12:
            break
        L = h + 1
        yv = fr["_y"].to_numpy(float)
        Wx = np.column_stack([np.ones(len(fr)), fr[Zexo].to_numpy(float)])
        if inst:
            X = np.column_stack([Wx, fr[shock].to_numpy(float)])
            Z = np.column_stack([Wx, fr[inst].to_numpy(float)])
            b, V, e, _ = iv_fit(yv, X, Z, "2sls", "kernel" if cov == "hac" else "robust", L)
            fs = sm.OLS(fr[shock].to_numpy(float), Z).fit(cov_type="HAC", cov_kwds=dict(maxlags=L)) if cov == "hac" else sm.OLS(fr[shock].to_numpy(float), Z).fit(cov_type="HC1")
            F = float(fs.params[-1] / fs.bse[-1]) ** 2
            out.append((h, float(b[-1]), float(np.sqrt(V[-1, -1])), len(fr), F))
        else:
            X = np.column_stack([fr[shock].to_numpy(float), Wx])
            fit = sm.OLS(yv, X).fit(cov_type="HAC", cov_kwds=dict(maxlags=L, use_correction=True)) if cov == "hac" else sm.OLS(yv, X).fit(cov_type="HC1")
            out.append((h, float(fit.params[0]), float(fit.bse[0]), len(fr), np.nan))
    return out


def _bspline_basis(H, degree=3):
    """B-spline basis on 0..H with a knot at every horizon (Barnichon and Brownlees 2019)."""
    from scipy.interpolate import BSpline
    x = np.arange(H + 1, dtype=float)
    inner = np.arange(0, H + 1, dtype=float)
    t = np.concatenate([[0.0] * degree, inner, [float(H)] * degree])
    K = len(t) - degree - 1
    Bm = np.zeros((H + 1, K))
    for j in range(K):
        c = np.zeros(K)
        c[j] = 1.0
        Bm[:, j] = BSpline(t, c, degree, extrapolate=False)(x)
    Bm[-1, -1] = 1.0
    return np.nan_to_num(Bm)


def _slp_blocks(d, y, shock, inst, contemp, controls, p, H, kind):
    """Per-horizon pieces of the smooth LP: outcome, shock (or its first-stage fit with an instrument), the actual
    shock, the horizon-specific controls (with a constant) and the time index of each row."""
    base, outc = _lp_design(d, y, shock, inst, contemp, controls, p, kind)
    Zexo = [c for c in base.columns if c != shock]
    full = pd.concat([base] + ([d[[inst]]] if inst else []), axis=1)
    keep = full.notna().all(axis=1)
    sx = d[shock].to_numpy(float).copy()
    if inst:
        fr = full[keep]
        Z = np.column_stack([np.ones(len(fr)), fr[Zexo].to_numpy(float), fr[inst].to_numpy(float)])
        g = np.linalg.lstsq(Z, fr[shock].to_numpy(float), rcond=None)[0]
        sx = np.full(len(d), np.nan)
        sx[keep.to_numpy()] = Z @ g
    out = []
    for h in range(H + 1):
        yh = outc(h)
        idx = np.where((keep & yh.notna()).to_numpy())[0]
        Wh = np.column_stack([np.ones(len(idx)), base.iloc[idx][Zexo].to_numpy(float)])
        out.append(dict(y=yh.to_numpy(float)[idx], s=sx[idx], sa=d[shock].to_numpy(float)[idx], W=Wh, t=idx))
    return out


def _penalty(K, r):
    D = np.diff(np.eye(K), n=r, axis=0)
    return D.T @ D


def smooth_lp(d, y, shock, inst, contemp, controls, p, H, kind, lams=None, folds=5, r=2):
    """Smooth local projection (Barnichon and Brownlees 2019): the response beta(h) = B(h) b is a cubic B-spline in the
    horizon with a penalty lambda |D^r b|^2; the horizon-specific controls are partialled out (Frisch-Waugh, exact
    because they are not penalised). lambda is chosen by blocked k-fold cross-validation over time, dropping training
    rows whose outcome window overlaps the test block. Returns the response, its HAC standard errors and the CV curve."""
    blocks_h = _slp_blocks(d, y, shock, inst, contemp, controls, p, H, kind)
    Bm = _bspline_basis(H)
    K = Bm.shape[1]
    P = _penalty(K, r)

    def partial(bl, rows):
        Wt = bl["W"][rows]
        gy = np.linalg.lstsq(Wt, bl["y"][rows], rcond=None)[0]
        gs = np.linalg.lstsq(Wt, bl["s"][rows], rcond=None)[0]
        ga = np.linalg.lstsq(Wt, bl["sa"][rows], rcond=None)[0]
        return gy, gs, ga
    # full-sample normal equations
    XtX = np.zeros((K, K)); Xty = np.zeros(K)
    full = []
    for h, bl in enumerate(blocks_h):
        allr = np.arange(len(bl["y"]))
        gy, gs, ga = partial(bl, allr)
        ry = bl["y"] - bl["W"] @ gy
        rs = bl["s"] - bl["W"] @ gs
        ra = bl["sa"] - bl["W"] @ ga
        Xh = np.outer(rs, Bm[h])
        XtX += Xh.T @ Xh; Xty += Xh.T @ ry
        full.append((ry, rs, ra, bl["t"], h))
    scale = np.trace(XtX) / K
    lams = lams if lams is not None else scale * np.logspace(-4, 3, 15)
    ts = np.unique(np.concatenate([bl["t"] for bl in blocks_h]))
    cv_blocks = np.array_split(ts, folds)
    # per fold: training normal equations and test residual pieces (independent of lambda)
    fold_parts = []
    for cb in cv_blocks:
        lo_, hi_ = cb.min(), cb.max()
        A_ = np.zeros((K, K)); c_ = np.zeros(K); test = []
        for h, bl in enumerate(blocks_h):
            t = bl["t"]
            te = (t >= lo_) & (t <= hi_)
            tr = ~te & ~((t + h >= lo_) & (t <= hi_))
            if tr.sum() <= bl["W"].shape[1] + 2 or te.sum() == 0:
                continue
            gy, gs, ga = partial(bl, np.where(tr)[0])
            ry = bl["y"][tr] - bl["W"][tr] @ gy
            rs = bl["s"][tr] - bl["W"][tr] @ gs
            Xh = np.outer(rs, Bm[h])
            A_ += Xh.T @ Xh; c_ += Xh.T @ ry
            test.append((bl["y"][te] - bl["W"][te] @ gy, bl["sa"][te] - bl["W"][te] @ ga, h))
        fold_parts.append((A_, c_, test))
    cv = []
    nobs = sum(len(f_[0]) for f_ in full)
    for lam in lams:
        err = 0.0
        for A_, c_, test in fold_parts:
            bb = np.linalg.solve(A_ + lam * P, c_)
            for ry_te, ra_te, h in test:
                err += float(((ry_te - ra_te * (Bm[h] @ bb)) ** 2).sum())
        cv.append(err / nobs)
    lam = lams[int(np.argmin(cv))]
    A = XtX + lam * P
    bhat = np.linalg.solve(A, Xty)
    # HAC (Newey-West, bandwidth H + 1) of the scores summed over horizons at each date
    pos = {t: i for i, t in enumerate(ts)}
    S = np.zeros((len(ts), K))
    for ry, rs, ra, t, h in full:
        e = ry - ra * (Bm[h] @ bhat)
        np.add.at(S, np.array([pos[v] for v in t]), np.outer(rs * e, Bm[h]))
    L = H + 1
    M = S.T @ S
    for l in range(1, L + 1):
        G = S[l:].T @ S[:-l]
        M += (1 - l / (L + 1)) * (G + G.T)
    Ai = np.linalg.inv(A)
    V = Ai @ M @ Ai
    beta = Bm @ bhat
    se = np.sqrt(np.einsum("hk,kl,hl->h", Bm, V, Bm))
    return beta, se, lams, np.array(cv), lam


def _var_internal(d, order, scale_var, p, H, resp, shock_var=None):
    """Recursive VAR on the given order; response of resp to the shock of shock_var (default: the first variable),
    scaled so scale_var moves one unit on impact (an internal-instrument VAR when the first variable is the instrument;
    Plagborg-Moller and Wolf 2021). Variables ordered before shock_var do not respond to it on impact."""
    Y = d[order].dropna().to_numpy(float)
    _, A, U, X = W.var_fit(Y, p)
    Sg = U.T @ U / (len(U) - X.shape[1])
    C = np.linalg.cholesky(Sg)
    Psi = W.ma_coefs(A, H)
    r = Psi @ C[:, order.index(shock_var) if shock_var is not None else 0]
    j, i = order.index(scale_var), order.index(resp)
    return r[:, i] / r[0, j]


def lp_iv(df, spec):
    y = need(spec, "y", "response variable")
    shock = need(spec, "shock", "shock or policy variable")
    inst = spec.get("instrument") or None
    contemp = as_list(spec.get("contemp"))
    controls = as_list(spec.get("controls"))
    distinct([y], [shock], contemp, controls, [inst] if inst else [])
    p = int_option(spec, "lags", 4, 1, 24, "Number of lags")
    H = int_option(spec, "horizon", 24, 2, 60, "Horizon")
    from .lp import _check_outcome, OUTCOMES
    kind = _check_outcome(spec)
    r = int_option(spec, "penalty_order", 2, 1, 4, "Order of the smoothness penalty")
    d, labels = _series_frame(df, spec, [y, shock] + contemp + controls + ([inst] if inst else []))
    if len(d) < 40 + p:
        raise OESError("A local projection needs at least 40 observations after the lags.")
    tabs, charts = [], []
    allv = [y, shock] + contemp + controls + ([inst] if inst else [])
    tabs.append(W.step(1, W.descriptives(d, allv, labels)))
    ur, orders = W.unit_root_table(d, [v for v in allv if d[v].notna().sum() > 30],
                                   note="Local projections in levels are robust to unit roots when one extra lag is added (lag augmentation; Montiel Olea and Plagborg-Moller 2021), which the robustness step reports.")
    tabs.append(W.step(1, ur))
    # specification: lag choice from the VAR of the same variables
    sysv = ([inst] if inst else []) + contemp + [shock, y] + [c for c in controls if c not in contemp]
    Ys = d[sysv].dropna().to_numpy(float)
    maxl = min(int_option(spec, "max_lags", 12, 1, 24, "Maximum lag"), max(1, (len(Ys) - 20) // (len(sysv) + 1)))
    lagtab, pv, ch = W.var_lag_table(Ys, maxl, spec.get("ic", "aic") or "aic", note=f"The local projections use {p} lag(s) of every variable.")
    tabs.append(W.step(2, lagtab))
    path = _lp_path(d, y, shock, inst, contemp, controls, p, H, kind)
    if len(path) < 3:
        raise OESError("Too few observations for the chosen lags and horizon.")
    hs = [q[0] for q in path]
    bb = np.array([q[1] for q in path]); se = np.array([q[2] for q in path]); nn = [q[3] for q in path]
    Hc = hs[-1]
    if inst:
        Fs = [q[4] for q in path]
        tabs.append(W.step(2, table("First-stage strength by horizon (instrument on the policy variable)", ["Horizon", "Robust F", "Obs.", "Weak (F < 10)"],
                                    [[h, f(F, 3), n_, "yes" if F < 10 else "no"] for h, F, n_ in zip(hs, Fs, nn) if h in (0, 1, 2, 4, 8, 12, 16, 24, 36, 48, Hc)],
                                    "HAC (Newey-West) F with bandwidth h + 1. With one instrument the robust F is the effective F of Montiel Olea and Pflueger (2013); above 10 is the usual threshold."), "Instrument"))
    unit = f"a one-unit increase in {shock}"
    est = "LP-IV (2SLS)" if inst else "OLS local projection"
    rows = [[h, f(b_), f(s_), f(2 * stats.norm.sf(abs(b_ / s_)), 4), f(b_ - 1.96 * s_), f(b_ + 1.96 * s_), n_] for h, b_, s_, n_ in zip(hs, bb, se, nn)]
    tabs.append(W.step(3, table(f"{est}: response of {y}", ["Horizon", "Response", "Std. err.", "p-value", "95% CI low", "95% CI high", "Obs."], rows,
                                f"Response to {unit}{' instrumented by ' + inst if inst else ''}. Outcome: {OUTCOMES[kind].replace('y', y)}. Newey-West standard errors with bandwidth h + 1.")))
    charts.append(chart(f"{est}: response of {y}", hs, [("response", bb)], "horizon", y, band=(bb - 1.96 * se, bb + 1.96 * se)))
    # smooth LP
    sb, sse, lams, cv, lam = smooth_lp(d, y, shock, inst, contemp, controls, p, Hc, kind, r=r)
    srows = [[h, f(sb[h]), f(sse[h]), f(sb[h] - 1.96 * sse[h]), f(sb[h] + 1.96 * sse[h]), f(bb[h])] for h in range(Hc + 1)]
    tabs.append(W.step(3, table(f"Smooth local projection: response of {y}", ["Horizon", "Smooth response", "Std. err.", "95% CI low", "95% CI high", "Unsmoothed response"], srows,
                                f"Barnichon and Brownlees (2019): the response is a cubic B-spline in the horizon, penalised towards a polynomial of degree {r - 1}; "
                                "lambda chosen by blocked 5-fold cross-validation over time. Newey-West standard errors of the penalised estimator."
                                + (" With an instrument the shock is replaced by its first-stage fit (penalised 2SLS)." if inst else ""))))
    charts.append(chart(f"Smooth local projection: response of {y}", list(range(Hc + 1)), [("smooth", sb), ("unsmoothed", bb)], "horizon", y,
                        band=(sb - 1.96 * sse, sb + 1.96 * sse)))
    tabs.append(W.step(3, table("Cross-validation of the smoothing parameter", ["lambda", "CV mean squared error"],
                                [[f(l_, 6), f(c_, 6)] for l_, c_ in zip(lams, cv)], f"Chosen lambda = {f(lam, 6)} (smallest CV error).")))
    # diagnostics
    diag = []
    width_lp = float(np.mean(2 * 1.96 * se))
    width_s = float(np.mean(2 * 1.96 * sse))
    diag.append(["Average 95% band width: LP", f(width_lp, 4), None, "across horizons"])
    diag.append(["Average 95% band width: smooth LP", f(width_s, 4), None, f"{100 * (1 - width_s / width_lp):.0f}% narrower than the LP band"])
    sig = [h for h, b_, s_ in zip(hs, bb, se) if abs(b_ / s_) > 1.96]
    diag.append(["Horizons significant at 5% (LP)", len(sig), None, ", ".join(map(str, sig)) if sig else "none"])
    k = int(np.argmax(np.abs(sb)))
    diag.append(["Peak smooth response", f(sb[k]), None, f"at horizon {k}"])
    # residual autocorrelation at h = 0
    import statsmodels.api as sm
    base, outc = _lp_design(d, y, shock, inst, contemp, controls, p, kind)
    fr = pd.concat([outc(0).rename("_y"), base], axis=1).dropna()
    e0 = sm.OLS(fr["_y"].to_numpy(float), sm.add_constant(fr.drop(columns="_y").to_numpy(float))).fit().resid
    from statsmodels.stats.diagnostic import acorr_ljungbox
    lb = acorr_ljungbox(e0, lags=[min(12, len(e0) // 5)], return_df=True)
    diag.append(test_row("Ljung-Box on the horizon-0 residuals", float(lb["lb_stat"].iloc[0]), float(lb["lb_pvalue"].iloc[0]),
                         "H0: no autocorrelation; autocorrelation at h = 0 suggests adding lags"))
    tabs.append(W.step(4, tests_table(diag, "Precision and residual checks")))
    # robustness
    rob = []
    show = [h for h in (0, 1, 2, 4, 8, 12, 16, 24, 36, 48) if h <= Hc]
    def _r(label, vals):
        return [label] + [f(vals[h]) if h < len(vals) else None for h in show]
    rob.append(_r(f"Baseline {est}, {p} lag(s)", bb))
    rob.append(_r("Smooth LP", sb))
    aug = _lp_path(d, y, shock, inst, contemp, controls, p, Hc, kind, cov="robust", aug=True)
    rob.append(_r("Lag-augmented LP, robust standard errors", [q[1] for q in aug]))
    for pp in sorted({max(1, ch["bic"]), p + 4} - {p}):
        alt = _lp_path(d, y, shock, inst, contemp, controls, pp, Hc, kind)
        rob.append(_r(f"{pp} lag(s)", [q[1] for q in alt]))
    if inst:
        rf = _lp_path(d, y, inst, None, contemp, controls + [shock], p, Hc, kind)
        rob.append(_r(f"Reduced form: response of {y} to the instrument", [q[1] for q in rf]))
    try:
        order = ([inst] if inst else []) + contemp + [shock, y] + [c for c in controls if c not in contemp]
        if inst:
            vr = _var_internal(d, order, shock, pv, Hc, y)
            rob.append(_r(f"VAR, internal instrument ordered first ({pv} lags)", vr))
        else:
            vr = _var_internal(d, order, shock, pv, Hc, y, shock_var=shock)     # contemporaneous controls ordered before the shock
            rob.append(_r(f"Recursive VAR ({pv} lags)", vr))
        charts.append(chart(f"Local projection and VAR: response of {y}", list(range(Hc + 1)), [("LP", bb), ("smooth LP", sb), ("VAR", vr[:Hc + 1])], "horizon", y))
    except (np.linalg.LinAlgError, ValueError):
        pass
    tabs.append(W.step(5, table(f"Response of {y} under alternative estimators", ["Estimator"] + [f"h = {h}" for h in show], rob,
                                "LP and VAR estimate the same response in population (Plagborg-Moller and Wolf 2021); in samples the VAR is smoother and may be biased, the LP noisier.")))
    summary = [stat("Observations (h = 0)", nn[0]), stat("Horizons", Hc), stat("Lags", p), stat("Estimator", est), stat("Smoothing lambda", lam, 6),
               stat("Peak smooth response", sb[k], 4), stat("Peak horizon", k)]
    if inst:
        summary.append(stat("First-stage robust F (h = 0)", path[0][4], 2))
    notes = ["Workflow: unit-root pre-tests and lag choice, instrument strength at every horizon, LP or LP-IV responses, the smooth local projection with cross-validated smoothing, "
             "precision and residual checks, and robustness to lag augmentation, the lag order, the reduced form and a VAR."]
    if inst:
        notes.append(f"LP-IV (Stock and Watson 2018; Ramey 2016): {shock} is instrumented by {inst}. The instrument must be relevant (tested) and uncorrelated with other shocks at all leads and lags given the controls (not testable).")
        if path[0][4] < 10:
            notes.append("The first-stage F at horizon 0 is below 10, so the instrument is weak and LP-IV bands are unreliable.")
    return result("lp_iv", f"LP-IV and smooth local projection workflow: {y}", nn[0], summary, tabs, charts, notes)


# ================================================================================================ quantile VAR and quantile local projections
def _qfit(y, X, tau):
    import statsmodels.api as sm
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sm.QuantReg(y, X).fit(q=tau, max_iter=5000)


def _taus(spec):
    raw = spec.get("quantiles") or "0.1, 0.5, 0.9"
    try:
        q = sorted({round(float(v), 4) for v in str(raw).replace(";", ",").split(",") if str(v).strip()})
    except ValueError:
        raise OESError("Quantiles must be numbers between 0 and 1, separated by commas.")
    if not q or q[0] <= 0 or q[-1] >= 1 or len(q) > 9:
        raise OESError("Give between one and nine quantiles strictly between 0 and 1.")
    return q


def _sparsity_H(y, X, b, tau):
    """Powell kernel estimate of E[f(0|x) x x'] with the Hall-Sheather bandwidth."""
    from statsmodels.regression.quantile_regression import hall_sheather
    e = y - X @ b
    n = len(y)
    h = hall_sheather(n, tau, alpha=0.05)
    h = (stats.norm.ppf(min(tau + h, 0.999)) - stats.norm.ppf(max(tau - h, 0.001)))
    h = h * min(np.std(e), stats.iqr(e) / 1.34)
    k = (np.abs(e) < h).astype(float) / (2 * h)
    return (X * k[:, None]).T @ X / n


def kb_slope_test(y, X, taus, j):
    """Koenker-Bassett (1982) Wald test that coefficient j is equal across quantiles, with the joint asymptotic
    covariance (min(ti, tj) - ti tj) H_i^-1 J H_j^-1 / n."""
    n = len(y)
    J = X.T @ X / n
    bs, Hi = [], []
    for t in taus:
        b = _qfit(y, X, t).params
        bs.append(b[j])
        Hi.append(np.linalg.inv(_sparsity_H(y, X, b, t)))
    K = len(taus)
    V = np.zeros((K, K))
    for a in range(K):
        for c in range(K):
            V[a, c] = (min(taus[a], taus[c]) - taus[a] * taus[c]) * (Hi[a] @ J @ Hi[c])[j, j] / n
    R = np.zeros((K - 1, K))
    for a in range(K - 1):
        R[a, a], R[a, a + 1] = 1, -1
    dlt = R @ np.array(bs)
    Wd = float(dlt @ np.linalg.solve(R @ V @ R.T, dlt))
    return Wd, float(stats.chi2.sf(Wd, K - 1)), bs


def _qvar_design(Y, p, j, s_contemp):
    """Regressors of equation j of the recursive QVAR: constant, contemporaneous values of the variables ordered before
    j, and p lags of all variables."""
    T, n = Y.shape
    cols = [np.ones(T - p)] + [Y[p:, i] for i in range(j) if s_contemp] + [Y[p - l:T - l, i] for l in range(1, p + 1) for i in range(n)]
    return Y[p:, j], np.column_stack(cols)


def _qvar_irf(Y, p, s, H, tau, rq=True, resp=None, idx=None):
    """Response of every variable to a one-unit innovation in variable s in a recursive quantile VAR. The equation of
    the response variable is evaluated at quantile tau and the other equations at the median, so the path traces the
    tau-quantile of the response while the rest of the system follows its central dynamics (a quantile VAR in the
    spirit of White, Kim and Manganelli 2015 and Chavleishvili and Manganelli 2024). With resp None every equation is
    at tau. rq=False gives the OLS (mean) VAR. idx resamples the rows of the regressions (block bootstrap)."""
    T, n = Y.shape
    A0 = np.zeros((n, n))
    A = [np.zeros((n, n)) for _ in range(p)]
    for j in range(n):
        yj, Xj = _qvar_design(Y, p, j, True)
        if idx is not None:
            yj, Xj = yj[idx], Xj[idx]
        tj = tau if (resp is None or j == resp) else 0.5
        b = _qfit(yj, Xj, tj).params if rq else np.linalg.lstsq(Xj, yj, rcond=None)[0]
        A0[j, :j] = b[1:1 + j]
        lag = b[1 + j:]
        for l in range(p):
            A[l][j] = lag[l * n:(l + 1) * n]
    Bi = np.linalg.inv(np.eye(n) - A0)
    Ar = [Bi @ Al for Al in A]
    Psi = W.ma_coefs(Ar, H)
    return Psi @ Bi[:, s]


def _qlp(d, y, shock, before, names, p, H, tau):
    """Quantile local projection: quantile regression of y(t+h) on the shock at t, the variables ordered before the
    shock at t, and p lags of every variable."""
    base = pd.DataFrame({shock: d[shock]})
    for c in before:
        base[c] = d[c]
    for k in range(1, p + 1):
        for c in names:
            base[f"{c}_l{k}"] = d[c].shift(k)
    out = []
    for h in range(H + 1):
        fr = pd.concat([d[y].shift(-h).rename("_y"), base], axis=1).dropna()
        if len(fr) < base.shape[1] + 20:
            break
        X = np.column_stack([np.ones(len(fr)), fr[base.columns].to_numpy(float)])
        res = _qfit(fr["_y"].to_numpy(float), X, tau)
        out.append((h, float(res.params[1]), float(res.bse[1]), len(fr)))
    return out


def qvar(df, spec):
    names = as_list(need(spec, "vars", "variables (in the recursive order)"))
    if len(names) < 2:
        raise OESError("A quantile VAR needs at least two variables.")
    shock = spec.get("shock") or names[0]
    resp = spec.get("response") or names[-1]
    if shock not in names or resp not in names:
        raise OESError("The shock and response variables must be among the VAR variables.")
    taus = _taus(spec)
    p = int_option(spec, "lags", 2, 1, 12, "Lags")
    H = int_option(spec, "horizon", 12, 2, 40, "Horizon")
    B = int_option(spec, "boot", 100, 0, 1000, "Bootstrap replications (quantile VAR bands)")
    d, labels = _series_frame(df, spec, names)
    Y = d[names].to_numpy(float)
    if np.isnan(Y).any():
        raise OESError("The variables have missing values inside the sample.")
    T, n = Y.shape
    if T < 60 + p * n:
        raise OESError("A quantile VAR needs at least 60 observations beyond the lags.")
    s, ir = names.index(shock), names.index(resp)
    before = names[:s]
    tabs, charts = [], []
    tabs.append(W.step(1, W.descriptives(d, names, labels)))
    ur, _ = W.unit_root_table(d, names, note="Quantile regressions need stationary variables for standard inference; enter trending variables in growth rates.")
    tabs.append(W.step(1, ur))
    maxl = min(int_option(spec, "max_lags", 8, 1, 24, "Maximum lag"), max(1, (T - 20) // (n + 1)))
    lagtab, _, ch = W.var_lag_table(Y, maxl, spec.get("ic", "bic") or "bic", note=f"The quantile models use {p} lag(s).")
    tabs.append(W.step(2, lagtab))
    # Koenker-Bassett: does the shock's effect differ across quantiles?
    yj, Xj = _qvar_design(Y, p, ir, True)
    ktaus = taus if len(taus) >= 2 else [0.1, 0.5, 0.9]
    jcol = (1 + s) if s < ir else (1 + ir + s)   # lag-1 coefficient of the shock if it is ordered after the response
    lab = f"{shock} at t" if s < ir else f"{shock} at t-1"
    Wd, pw, bs = kb_slope_test(yj, Xj, ktaus, jcol)
    kb_rows = [test_row(f"Koenker-Bassett: coefficient on {lab} equal across quantiles", Wd, pw, f"chi2({len(ktaus) - 1}); quantiles {', '.join(map(str, ktaus))}", dist="chi2", df=len(ktaus) - 1)]
    for t_, b_ in zip(ktaus, bs):
        kb_rows.append([f"  coefficient at tau = {t_}", f(b_, 4), None, f"equation of {resp}"])
    tabs.append(W.step(2, tests_table(kb_rows, "Quantile slope equality test"), "Specification"))
    # quantile local projections and quantile VAR responses
    hx = list(range(H + 1))
    qlp_all, qvar_all = {}, {}
    rng = np.random.default_rng(int(spec.get("seed", 12345) or 12345))
    rows = []
    for t_ in taus:
        ql = _qlp(d, resp, shock, before, names, p, H, t_)
        qlp_all[t_] = ql
        qv = _qvar_irf(Y, p, s, H, t_, resp=ir)
        qvar_all[t_] = qv[:, ir]
        lo = hi = None
        if B > 0:
            # moving-block bootstrap of the regression rows (block length about T^(1/3)), the same rows in every equation
            m = T - p
            Lb = max(2, int(round(m ** (1 / 3))))
            dr = []
            for _ in range(B):
                starts = rng.integers(0, m - Lb + 1, size=int(np.ceil(m / Lb)))
                idx = np.concatenate([np.arange(a, a + Lb) for a in starts])[:m]
                try:
                    dr.append(_qvar_irf(Y, p, s, H, t_, resp=ir, idx=idx)[:, ir])
                except np.linalg.LinAlgError:
                    pass
            if len(dr) >= 20:
                lo, hi = np.percentile(dr, 5, axis=0), np.percentile(dr, 95, axis=0)
        charts.append(chart(f"Quantile VAR: response of {resp} at tau = {t_}", hx, [("response", qv[:, ir])], "horizon", resp,
                            band=(lo, hi) if lo is not None else None))
        for h in sorted({0, 1, 2, 4, 8, H} & set(hx)):
            qh = next((q for q in ql if q[0] == h), None)
            rows.append([t_, h, f(qv[h, ir]), f(lo[h]) if lo is not None else None, f(hi[h]) if lo is not None else None,
                         f(qh[1]) if qh else None, f(qh[2]) if qh else None])
    tabs.append(W.step(3, table(f"Responses of {resp} to a one-unit {shock} innovation, by quantile",
                                ["Quantile", "Horizon", "Quantile VAR", "90% low", "90% high", "Quantile LP", "Quantile LP std. err."], rows,
                                f"Quantile VAR: the equation of {resp} is evaluated at the quantile and the other equations at the median, so the path traces the tau-quantile of {resp}. Bands from a moving-block bootstrap ({B} draws). Quantile LP: quantile regression of {resp}(t+h) on the shock at t, "
                                "the variables ordered before it and the lags; standard errors assume independent errors and are too small at longer horizons.")))
    charts.append(chart(f"Quantile local projections: response of {resp}", hx,
                        [(f"tau = {t_}", [q[1] for q in qlp_all[t_]] + [np.nan] * (H + 1 - len(qlp_all[t_]))) for t_ in taus], "horizon", resp))
    # mean comparison
    ols_v = _qvar_irf(Y, p, s, H, 0.5, rq=False)[:, ir]
    from .lp import _outcome
    import statsmodels.api as sm
    base = pd.DataFrame({shock: d[shock]})
    for c in before:
        base[c] = d[c]
    for k in range(1, p + 1):
        for c in names:
            base[f"{c}_l{k}"] = d[c].shift(k)
    ols_lp = []
    for h in range(H + 1):
        fr = pd.concat([d[resp].shift(-h).rename("_y"), base], axis=1).dropna()
        ols_lp.append(float(sm.OLS(fr["_y"].to_numpy(float), sm.add_constant(fr[base.columns].to_numpy(float))).fit().params[1]))
    cmp_rows = [["Mean (OLS VAR)"] + [f(ols_v[h]) for h in sorted({0, 1, 2, 4, 8, H} & set(hx))],
                ["Mean (OLS LP)"] + [f(ols_lp[h]) for h in sorted({0, 1, 2, 4, 8, H} & set(hx))]]
    for t_ in taus:
        cmp_rows.append([f"Quantile VAR, tau = {t_}"] + [f(qvar_all[t_][h]) for h in sorted({0, 1, 2, 4, 8, H} & set(hx))])
    tabs.append(W.step(3, table("Tail responses against the mean response", ["Estimator"] + [f"h = {h}" for h in sorted({0, 1, 2, 4, 8, H} & set(hx))], cmp_rows,
                                "If the lower-quantile response is larger in size than the mean response, the shock mainly raises downside risk (Adrian, Boyarchenko and Giannone 2019).")))
    charts.append(chart(f"Quantile and mean responses of {resp} (quantile VAR)", hx, [("mean (OLS)", ols_v)] + [(f"tau = {t_}", qvar_all[t_]) for t_ in taus], "horizon", resp))
    # diagnostics: crossing and fit
    yj, Xj = _qvar_design(Y, p, ir, True)
    fits = {t_: _qfit(yj, Xj, t_) for t_ in taus}
    diag = []
    if len(taus) >= 2:
        q_lo, q_hi = Xj @ fits[taus[0]].params, Xj @ fits[taus[-1]].params
        diag.append(["Quantile crossing in the fitted equation of " + resp, f"{100 * np.mean(q_lo > q_hi):.1f}%", None,
                     f"share of observations with the tau = {taus[0]} fit above the tau = {taus[-1]} fit; should be near 0"])
    y0 = yj
    for t_ in taus:
        r_ = y0 - Xj @ fits[t_].params
        r0 = y0 - np.quantile(y0, t_)
        rho = lambda u: np.sum(u * (t_ - (u < 0)))
        diag.append([f"Pseudo R-squared (Koenker-Machado), tau = {t_}", f(1 - rho(r_) / rho(r0), 4), None, f"equation of {resp}"])
    tabs.append(W.step(4, tests_table(diag, "Fit and quantile crossing")))
    # robustness
    rob = []
    show = sorted({0, 1, 2, 4, 8, H} & set(hx))
    for pp in sorted({max(1, ch["bic"]), max(1, ch["aic"]), p + 2} - {p}):
        if T < 60 + pp * n:
            continue
        for t_ in (taus[0], taus[-1]):
            rr = _qvar_irf(Y, pp, s, H, t_, resp=ir)[:, ir]
            rob.append([f"{pp} lag(s), tau = {t_}"] + [f(rr[h]) for h in show])
    if len(names) > 2 or s != 0:
        order2 = [shock] + [v for v in names if v != shock]
        Y2 = d[order2].to_numpy(float)
        for t_ in (taus[0], taus[-1]):
            rr = _qvar_irf(Y2, p, 0, H, t_, resp=order2.index(resp))[:, order2.index(resp)]
            rob.append([f"{shock} ordered first, tau = {t_}"] + [f(rr[h]) for h in show])
    for t_ in (0.05, 0.95):
        if t_ not in taus:
            rr = _qvar_irf(Y, p, s, H, t_, resp=ir)[:, ir]
            rob.append([f"More extreme quantile, tau = {t_}"] + [f(rr[h]) for h in show])
    tabs.append(W.step(5, table(f"Quantile VAR responses of {resp} under alternative specifications", ["Specification"] + [f"h = {h}" for h in show], rob,
                                "Point responses to a one-unit innovation.")))
    summary = [stat("Observations", T - p), stat("Lags", p), stat("Variables", n), stat("Shock", shock), stat("Response", resp),
               stat("Quantiles", ", ".join(map(str, taus))), stat("Koenker-Bassett p-value", pw, 4)]
    notes = ["Workflow: unit-root pre-tests and lag choice, a Koenker-Bassett test of whether the shock's effect differs across quantiles, quantile VAR and quantile local-projection responses "
             "with bootstrap bands, a comparison with the mean (OLS) responses, fit and crossing checks, and robustness to the lags, the ordering and the quantiles.",
             f"Identification is recursive in the order {', '.join(names)}: a variable responds within the period only to the variables ordered before it."]
    return result("qvar", f"Quantile VAR and quantile LP workflow: {resp}", T - p, summary, tabs, charts, notes)


# ================================================================================================ asymmetric causality (Hatemi-J 2012)
def _components(x):
    """Cumulative sums of the positive and negative changes (Granger and Yoon 2002; Hatemi-J 2012)."""
    dx = np.diff(x)
    pos = np.concatenate([[0.0], np.cumsum(np.maximum(dx, 0))])
    neg = np.concatenate([[0.0], np.cumsum(np.minimum(dx, 0))])
    return pos, neg


def _lagmat(Y, L):
    T, n = Y.shape
    return np.column_stack([np.ones(T - L)] + [Y[L - l:T - l, j] for l in range(1, L + 1) for j in range(n)])


def _hjc_select(Y, maxl, crit):
    """Lag order by HJC (Hatemi-J 2003), AIC or BIC on a common sample."""
    T0, n = Y.shape
    best, vals = None, []
    for p in range(1, maxl + 1):
        Yp = Y[maxl - p:]
        X = _lagmat(Yp, p)
        Yt = Yp[p:]
        B = np.linalg.lstsq(X, Yt, rcond=None)[0]
        E = Yt - X @ B
        T = len(E)
        ld = np.linalg.slogdet(E.T @ E / T)[1]
        if crit == "hjc":
            v = ld + p * (n * n * np.log(T) + 2 * n * n * np.log(np.log(T))) / (2 * T)
        elif crit == "aic":
            v = ld + 2 * p * n * n / T
        else:
            v = ld + p * n * n * np.log(T) / T
        vals.append(v)
        if best is None or v < best[1]:
            best = (p, v)
    return best[0], vals


def _mwald(Y, p, dmax, eff, cause):
    """Toda-Yamamoto (modified) Wald test that the first p lags of `cause` are zero in the equation of `eff` of a
    VAR(p + dmax) in levels, with the residual variance estimated as e'e / T (Hatemi-J 2012)."""
    L = p + dmax
    X = _lagmat(Y, L)
    n = Y.shape[1]
    yv = Y[L:, eff]
    beta = np.linalg.lstsq(X, yv, rcond=None)[0]
    e = yv - X @ beta
    s2 = e @ e / len(yv)
    idx = [1 + l * n + cause for l in range(p)]
    V = s2 * np.linalg.inv(X.T @ X)
    r = beta[idx]
    return float(r @ np.linalg.solve(V[np.ix_(idx, idx)], r)), X, idx


def _leveraged_boot(Y, p, dmax, eff, cause, B, rng):
    """Leveraged bootstrap of the MWALD statistic under H0 (Hacker and Hatemi-J 2006): the system is estimated with
    the null imposed, residuals are leverage-adjusted and mean-centred, and data are rebuilt recursively. All
    replications are simulated and tested at once (vectorised over the bootstrap draws)."""
    L = p + dmax
    T, n = Y.shape
    X = _lagmat(Y, L)
    drop = [1 + l * n + cause for l in range(p)]
    keep = [c for c in range(X.shape[1]) if c not in drop]
    Bfull = np.zeros((X.shape[1], n))
    resid = []
    for j in range(n):
        Xj = X[:, keep] if j == eff else X
        bj = np.linalg.lstsq(Xj, Y[L:, j], rcond=None)[0]
        if j == eff:
            Bfull[keep, j] = bj
        else:
            Bfull[:, j] = bj
        ej = Y[L:, j] - Xj @ bj
        hlev = np.einsum("ij,jk,ik->i", Xj, np.linalg.pinv(Xj.T @ Xj), Xj)
        ej = ej / np.sqrt(np.clip(1 - hlev, 1e-6, None))
        resid.append(ej - ej.mean())
    E = np.column_stack(resid)
    m = len(E)
    idx = rng.integers(0, m, size=(B, m))
    Es = E[idx]                                        # B x m x n
    Ys = np.repeat(Y[None, :, :], B, axis=0)
    c = Bfull[0]
    Al = [Bfull[1 + l * n:1 + (l + 1) * n] for l in range(L)]   # n x n blocks, rows = lagged variables
    for t in range(L, T):
        nxt = c + Es[:, t - L]
        for l in range(L):
            nxt = nxt + Ys[:, t - 1 - l] @ Al[l]
        Ys[:, t] = nxt
    # batched MWALD
    Xs = np.concatenate([np.ones((B, m, 1))] + [Ys[:, L - l:T - l, :] for l in range(1, L + 1)], axis=2)
    ys = Ys[:, L:, eff]
    XtX = np.einsum("bti,btj->bij", Xs, Xs)
    Xty = np.einsum("bti,bt->bi", Xs, ys)
    try:
        beta = np.linalg.solve(XtX, Xty[..., None])[..., 0]
    except np.linalg.LinAlgError:
        return np.array([])
    e = ys - np.einsum("bti,bi->bt", Xs, beta)
    s2 = (e ** 2).sum(1) / m
    XtXi = np.linalg.inv(XtX)
    Vr = XtXi[:, drop][:, :, drop] * s2[:, None, None]
    r = beta[:, drop]
    W_ = np.einsum("bi,bi->b", r, np.linalg.solve(Vr, r[..., None])[..., 0])
    return W_[np.isfinite(W_)]


def asym_causality(df, spec):
    y = need(spec, "y", "effect variable")
    x = need(spec, "x", "causing variable")
    distinct([y], [x])
    d, labels = _series_frame(df, spec, [y, x])
    if d[[y, x]].isna().any().any():
        raise OESError("The two series have missing values inside the sample.")
    T = len(d)
    if T < 60:
        raise OESError("The asymmetric causality test needs at least 60 observations.")
    maxl = int_option(spec, "max_lags", 8, 1, 24, "Maximum lag")
    crit = spec.get("ic", "hjc") or "hjc"
    if crit not in ("hjc", "aic", "bic"):
        raise OESError("The lag criterion must be hjc, aic or bic.")
    B = int_option(spec, "boot", 500, 99, 5000, "Bootstrap replications")
    rng = np.random.default_rng(int(spec.get("seed", 12345) or 12345))
    tabs, charts = [], []
    tabs.append(W.step(1, W.descriptives(d, [y, x], labels)))
    ur, orders = W.unit_root_table(d, [y, x], note="dmax, the number of extra lags of the Toda-Yamamoto test, is the highest order of integration found here.")
    tabs.append(W.step(1, ur))
    dm = spec.get("dmax")
    dmax = int_option(spec, "dmax", 1, 0, 2, "dmax") if dm not in (None, "", "auto") else min(2, max(orders.values()))
    yv, xv = d[y].to_numpy(float), d[x].to_numpy(float)
    yp, yn = _components(yv)
    xp, xn = _components(xv)
    comp = {f"{y}+": yp, f"{y}-": yn, f"{x}+": xp, f"{x}-": xn, y: yv, x: xv}
    charts.append(chart(f"Cumulative positive and negative changes of {x}", labels, [(f"{x}+", xp), (f"{x}-", xn)], "", x))
    charts.append(chart(f"Cumulative positive and negative changes of {y}", labels, [(f"{y}+", yp), (f"{y}-", yn)], "", y))
    def _lab(c, e, rev=False):
        sg = lambda v: "positive" if v.endswith("+") else ("negative" if v.endswith("-") else None)
        base = "symmetric (linear)" if sg(c) is None else f"{sg(c)} to {sg(e)}"
        return base + (", reverse direction" if rev else "")
    pairs = [(x, y, _lab(x, y)), (f"{x}+", f"{y}+", _lab(f"{x}+", f"{y}+")), (f"{x}-", f"{y}-", _lab(f"{x}-", f"{y}-")),
             (f"{x}+", f"{y}-", _lab(f"{x}+", f"{y}-")), (f"{x}-", f"{y}+", _lab(f"{x}-", f"{y}+"))]
    rev = [(c2, c1, _lab(c2, c1, True)) for c1, c2, lab in pairs]
    lag_rows, test_rows, res_cache = [], [], {}
    for cause, eff, lab in pairs + rev:
        Yp = np.column_stack([comp[eff], comp[cause]])
        key = tuple(sorted((cause, eff)))
        if key not in res_cache:
            pl, _ = _hjc_select(Yp, maxl, crit)
            ph, _ = _hjc_select(Yp, maxl, "hjc")
            pa, _ = _hjc_select(Yp, maxl, "aic")
            pb, _ = _hjc_select(Yp, maxl, "bic")
            res_cache[key] = pl
            lag_rows.append([f"{key[0]} and {key[1]}", ph, pa, pb, pl])
        p = res_cache[key]
        Wd, X, idx = _mwald(Yp, p, dmax, 0, 1)
        bs = _leveraged_boot(Yp, p, dmax, 0, 1, B, rng)
        pb_ = float((1 + np.sum(bs >= Wd)) / (1 + len(bs)))
        cvs = np.percentile(bs, [99, 95, 90]) if len(bs) else [np.nan] * 3
        test_rows.append([f"{cause} does not cause {eff}", lab, p, f(Wd, 3), f(pb_, 4), f(cvs[0], 3), f(cvs[1], 3), f(cvs[2], 3),
                          f(stats.chi2.sf(Wd, p), 4), "reject" if Wd > cvs[1] else "do not reject"])
        test_row(f"Asymmetric causality: {cause} -> {eff}", Wd, pb_, lab)
    tabs.append(W.step(2, table("Lag order of each pair's VAR", ["Pair", "HJC", "AIC", "BIC", f"Used ({crit.upper()})"], lag_rows,
                                "HJC is the information criterion of Hatemi-J (2003), which performs well in VARs with unit roots and ARCH effects.")))
    tabs.append(W.step(3, table("Asymmetric causality tests (Hatemi-J 2012)", ["H0", "Shocks", "Lags p", "MWALD", "Bootstrap p", "1% bootstrap cv", "5% bootstrap cv", "10% bootstrap cv",
                                                                            "Asymptotic chi2 p", "At 5% (bootstrap)"], test_rows,
                                f"VAR(p + {dmax}) in levels of the cumulative components; the first p lags of the cause are tested and the {dmax} extra lag(s) are left free (Toda and Yamamoto 1995). "
                                f"Critical values from the leveraged bootstrap of Hacker and Hatemi-J (2006), {B} replications.")))
    # diagnostics: residuals of the main asymmetric pairs
    diag = []
    from statsmodels.stats.stattools import jarque_bera
    from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox
    for cause, eff, lab in pairs[:3]:
        Yp = np.column_stack([comp[eff], comp[cause]])
        p = res_cache[tuple(sorted((cause, eff)))]
        X = _lagmat(Yp, p + dmax)
        e = Yp[p + dmax:, 0] - X @ np.linalg.lstsq(X, Yp[p + dmax:, 0], rcond=None)[0]
        jb = jarque_bera(e)
        diag.append(test_row(f"Jarque-Bera, equation of {eff} ({lab})", jb[0], jb[1], "H0: normal residuals; rejection is why the bootstrap is used"))
        ar = het_arch(e, nlags=4)
        diag.append(test_row(f"ARCH LM(4), equation of {eff} ({lab})", ar[0], ar[1], "H0: no ARCH; the leveraged bootstrap is robust to ARCH"))
        lb = acorr_ljungbox(e, lags=[min(12, len(e) // 5)], return_df=True)
        diag.append(test_row(f"Ljung-Box, equation of {eff} ({lab})", float(lb["lb_stat"].iloc[0]), float(lb["lb_pvalue"].iloc[0]), "H0: no autocorrelation; rejection suggests more lags"))
    tabs.append(W.step(4, tests_table(diag, "Residual diagnostics of the test equations")))
    # robustness: other lag criteria and dmax
    rob = []
    for cause, eff, lab in pairs:
        Yp = np.column_stack([comp[eff], comp[cause]])
        row = [f"{cause} -> {eff}"]
        for c in ("hjc", "aic", "bic"):
            pc, _ = _hjc_select(Yp, maxl, c)
            Wd, _, _ = _mwald(Yp, pc, dmax, 0, 1)
            row.append(f"{f(stats.chi2.sf(Wd, pc), 3)} (p = {pc})")
        p = res_cache[tuple(sorted((cause, eff)))]
        Wd2, _, _ = _mwald(Yp, p, dmax + 1, 0, 1)
        row.append(f(stats.chi2.sf(Wd2, p), 3))
        rob.append(row)
    tabs.append(W.step(5, table("Asymptotic p-values under other lag criteria and one more extra lag", ["Direction", "HJC lags", "AIC lags", "BIC lags", f"dmax = {dmax + 1}"], rob,
                                "Asymptotic chi-squared p-values, for comparison only; with non-normal or ARCH residuals the bootstrap p-values of step 3 are more reliable.")))
    sig = [r[0].replace(" does not cause ", " -> ") for r in test_rows if r[-1] == "reject"]
    summary = [stat("Observations", T), stat("dmax", dmax), stat("Lag criterion", crit.upper()), stat("Bootstrap replications", B),
               stat("Causal links at 5%", ", ".join(sig) if sig else "none")]
    notes = ["Workflow: unit-root pre-tests that fix dmax, the cumulative positive and negative shocks, lag choice by HJC, AIC and BIC, Toda-Yamamoto Wald tests with leveraged bootstrap critical values "
             "for the symmetric and the four asymmetric links in both directions, residual diagnostics, and robustness to the lag criterion and dmax.",
             "Positive (negative) components are the cumulative sums of the increases (decreases) of each variable (Granger and Yoon 2002). A causal link from the positive component of x to the positive component of y "
             "means that past increases of x help predict increases of y. Granger causality is predictive content, not structural causality."]
    return result("asym_causality", f"Asymmetric causality workflow: {x} and {y}", T, summary, tabs, charts, notes)


# ================================================================================================ frequency-domain and time-varying Granger causality
def _bc_test(yv, xv, p, omegas):
    """Breitung and Candelon (2006): in y_t = c + sum a_j y_{t-j} + sum b_j x_{t-j} + e_t, test
    sum b_j cos(j w) = 0 and sum b_j sin(j w) = 0 (one restriction at w = 0 or pi). F statistics with their p-values."""
    Y = np.column_stack([yv, xv])
    X = _lagmat(Y, p)
    yy = yv[p:]
    beta = np.linalg.lstsq(X, yy, rcond=None)[0]
    e = yy - X @ beta
    T, k = X.shape
    s2 = e @ e / (T - k)
    V = s2 * np.linalg.inv(X.T @ X)
    bidx = [1 + l * 2 + 1 for l in range(p)]
    out = []
    for w in omegas:
        j = np.arange(1, p + 1)
        R = [np.cos(j * w)]
        if abs(np.sin(w)) > 1e-8 and p > 1:
            R.append(np.sin(j * w))
        Rm = np.zeros((len(R), k))
        Rm[:, bidx] = np.array(R)
        dlt = Rm @ beta
        F = float(dlt @ np.linalg.solve(Rm @ V @ Rm.T, dlt)) / len(R)
        out.append((w, F, float(stats.f.sf(F, len(R), T - k)), len(R)))
    return out, T - k


def _hc_wald(Y, p, dmax, eff, cause, a, b):
    """Heteroskedasticity-consistent lag-augmented Wald statistic for the sample rows a..b-1 of the regression."""
    L = p + dmax
    X = _lagmat(Y, L)[a:b]
    yv = Y[L:, eff][a:b]
    n = Y.shape[1]
    XtXi = np.linalg.inv(X.T @ X)
    beta = XtXi @ X.T @ yv
    e = yv - X @ beta
    V = XtXi @ ((X * (e ** 2)[:, None]).T @ X) @ XtXi
    idx = [1 + l * n + cause for l in range(p)]
    r = beta[idx]
    return float(r @ np.linalg.solve(V[np.ix_(idx, idx)], r))


def _tv_sequences(Y, p, dmax, eff, cause, w0, step=1):
    """Forward expanding, rolling and recursive evolving Wald sequences (Shi, Phillips and Hurn 2018)."""
    L = p + dmax
    m = len(Y) - L
    ends = list(range(w0, m + 1))
    fe, ro, re = [], [], []
    for e_ in ends:
        try:
            fe.append(_hc_wald(Y, p, dmax, eff, cause, 0, e_))
            ro.append(_hc_wald(Y, p, dmax, eff, cause, e_ - w0, e_))
            best = -np.inf
            for s_ in range(0, e_ - w0 + 1, step):
                best = max(best, _hc_wald(Y, p, dmax, eff, cause, s_, e_))
            re.append(best)
        except np.linalg.LinAlgError:
            fe.append(np.nan); ro.append(np.nan); re.append(np.nan)
    return np.array(ends), np.array(fe), np.array(ro), np.array(re)


def _tv_critical(q, m, w0, sims, rng, step=1):
    """95th percentiles of the sup over the sample of the limit forward, rolling and recursive Wald processes,
    W(r1, r2) = |B(r2) - B(r1)|^2 / (r2 - r1) with B a q-dimensional Brownian motion (Shi, Phillips and Hurn 2018)."""
    sups = np.empty((sims, 3))
    for i in range(sims):
        Bm = np.vstack([np.zeros(q), np.cumsum(rng.standard_normal((m, q)), axis=0)]) / np.sqrt(m)
        ends = np.arange(w0, m + 1)
        fe = (Bm[ends] ** 2).sum(1) / (ends / m)
        ro = ((Bm[ends] - Bm[ends - w0]) ** 2).sum(1) / (w0 / m)
        re = np.empty(len(ends))
        for k_, e_ in enumerate(ends):
            st = np.arange(0, e_ - w0 + 1, step)
            re[k_] = (((Bm[e_] - Bm[st]) ** 2).sum(1) / ((e_ - st) / m)).max()
        sups[i] = fe.max(), ro.max(), re.max()
    return np.percentile(sups, 95, axis=0)


def freq_causality(df, spec):
    y = need(spec, "y", "effect variable")
    x = need(spec, "x", "causing variable")
    distinct([y], [x])
    d0, labels0 = _series_frame(df, spec, [y, x])
    if d0[[y, x]].isna().any().any():
        raise OESError("The two series have missing values inside the sample.")
    if len(d0) < 60:
        raise OESError("These tests need at least 60 observations.")
    tabs, charts = [], []
    tabs.append(W.step(1, W.descriptives(d0, [y, x], labels0)))
    ur, orders = W.unit_root_table(d0, [y, x], note="The frequency-domain test needs stationary data; with 'automatic' the I(1) series are first-differenced.")
    tabs.append(W.step(1, ur))
    tr = spec.get("transform", "auto") or "auto"
    d = d0.copy()
    diffed = []
    for v in (y, x):
        if tr == "diff" or (tr == "auto" and orders[v] >= 1):
            d[v] = d[v].diff()
            diffed.append(v)
    keep = d[[y, x]].notna().all(axis=1).to_numpy()
    d = d[keep].reset_index(drop=True)
    labels = [l for l, k_ in zip(labels0, keep) if k_]
    Y = d[[y, x]].to_numpy(float)
    T = len(Y)
    maxl = min(int_option(spec, "max_lags", 8, 1, 24, "Maximum lag"), (T - 20) // 3)
    lagtab, p0, ch = W.var_lag_table(Y, maxl, spec.get("ic", "aic") or "aic")
    p = int_option(spec, "lags", p0, 1, 24, "Lags") if spec.get("lags") not in (None, "", "auto") else p0
    p = max(p, 2)
    tabs.append(W.step(2, W.used_lags(lagtab, p, spec, spec.get("ic", "aic") or "aic")))
    dmax = 1 if (spec.get("augment", "yes") or "yes") == "yes" else 0
    # full-sample Granger tests (both directions)
    import statsmodels.api as sm
    fs = []
    for eff, cause, ename, cname in ((0, 1, y, x), (1, 0, x, y)):
        X = _lagmat(Y, p)
        yy = Y[p:, eff]
        r0 = sm.OLS(yy, X).fit()
        idx = [1 + l * 2 + cause for l in range(p)]
        R = np.zeros((p, X.shape[1])); R[np.arange(p), idx] = 1
        Ft = r0.f_test(R)
        Wr = _hc_wald(Y, p, dmax, eff, cause, 0, len(Y) - p - dmax)
        fs.append(test_row(f"Granger: {cname} does not cause {ename} (F)", float(Ft.fvalue), float(Ft.pvalue), f"VAR({p}); F({p}, {int(Ft.df_denom)})", dist="F", df=(p, int(Ft.df_denom))))
        fs.append(test_row(f"Granger: {cname} does not cause {ename} (robust, lag-augmented Wald)", Wr, stats.chi2.sf(Wr, p),
                           f"VAR({p} + {dmax}); heteroskedasticity-consistent; chi2({p})", dist="chi2", df=p))
    tabs.append(W.step(2, tests_table(fs, "Full-sample Granger causality tests"), "Specification"))
    # Breitung-Candelon
    omegas = np.linspace(0.01, np.pi - 0.01, 100)
    freq_rows, frq = [], {}
    for eff, cause, ename, cname in ((0, 1, y, x), (1, 0, x, y)):
        out, dfd = _bc_test(Y[:, eff], Y[:, cause], p, omegas)
        frq[(cname, ename)] = out
        crit = stats.f.ppf(0.95, 2, dfd)
        charts.append(chart(f"Frequency-domain causality: {cname} to {ename} (Breitung-Candelon)", [f(w, 3) for w in omegas],
                            [("F statistic", [o[1] for o in out]), ("5% critical value", [crit] * len(out))], "frequency (radians)", "F"))
        sig = [o[0] for o in out if o[2] < 0.05]
        def band(lo, hi):
            sel = [o for o in out if lo <= o[0] < hi]
            return (min(o[2] for o in sel) if sel else np.nan)
        freq_rows.append([f"{cname} -> {ename}", f(band(0, 2 * np.pi / 32), 4), f(band(2 * np.pi / 32, 2 * np.pi / 6), 4), f(band(2 * np.pi / 6, np.pi + 0.1), 4),
                          (f"{f(min(sig), 3)} to {f(max(sig), 3)}" if sig else "none")])
    per = spec.get("periods_per_year") or ""
    tabs.append(W.step(3, table("Frequency-domain causality (Breitung and Candelon 2006): smallest p-value by frequency band",
                                ["Direction", "Long run (period > 32)", "Business cycle (6 to 32 periods)", "Short run (period < 6)", "Frequencies significant at 5%"], freq_rows,
                                f"VAR({p}) of the (transformed) series. At frequency w the test asks whether x helps predict y at cycles of length 2 pi / w periods. "
                                "Bands are in periods of the data: for quarterly data, 6 to 32 quarters is the business-cycle band.")))
    # Shi-Phillips-Hurn time-varying causality
    w0 = int_option(spec, "window", max(24, int(0.2 * T)), 12, T - 10, "Minimum window (observations)")
    m = T - p - dmax
    w0 = min(w0, m - 5)
    step = max(1, int(np.ceil(m / 200)))
    rng = np.random.default_rng(int(spec.get("seed", 12345) or 12345))
    cv = _tv_critical(p, m, w0, int_option(spec, "sims", 500, 100, 5000, "Simulations for critical values"), rng, step)
    tv_rows = []
    for eff, cause, ename, cname in ((0, 1, y, x), (1, 0, x, y)):
        ends, fe, ro, re = _tv_sequences(Y, p, dmax, eff, cause, w0, step)
        lab_end = [labels[p + dmax + e_ - 1] for e_ in ends]
        for nm_, seq, c_ in (("forward expanding", fe, cv[0]), ("rolling", ro, cv[1]), ("recursive evolving", re, cv[2])):
            charts.append(chart(f"Time-varying causality, {nm_}: {cname} to {ename}", lab_end, [("Wald", seq), ("5% critical value", [c_] * len(seq))], "", "Wald"))
            above = np.where(seq > c_)[0]
            eps_ = []
            if len(above):
                start = prev = above[0]
                for a_ in above[1:]:
                    if a_ != prev + 1:
                        eps_.append((start, prev)); start = a_
                    prev = a_
                eps_.append((start, prev))
            tv_rows.append([f"{cname} -> {ename}", nm_, f(np.nanmax(seq), 3), f(c_, 3), "; ".join(f"{lab_end[a_]} to {lab_end[b_]}" for a_, b_ in eps_[:6]) or "none"])
    tabs.append(W.step(3, table("Time-varying Granger causality (Shi, Phillips and Hurn 2018)", ["Direction", "Algorithm", "Largest Wald", "5% critical value", "Periods with significant causality"], tv_rows,
                                f"Heteroskedasticity-consistent lag-augmented Wald statistics, VAR({p} + {dmax}). Minimum window {w0} observations. Critical values are the 95th percentiles of the sup of the "
                                "limit Wald process over the sample (simulated Brownian functionals), so they control the size over the whole path.")))
    # diagnostics
    _, A, U, _ = W.var_fit(Y, p)
    tabs.append(W.step(4, resid_tests(U, [y, x], title="Residual diagnostics of the VAR")))
    tabs.append(W.step(4, tests_table([W.stability_row(A)], "Stability")))
    # robustness
    rob = []
    for pp in sorted({max(2, ch["bic"]), max(2, ch["aic"]), p + 2} - {p}):
        if T < 30 + 3 * pp:
            continue
        row = [f"{pp} lags"]
        for eff, cause in ((0, 1), (1, 0)):
            X = _lagmat(Y, pp)
            idx = [1 + l * 2 + cause for l in range(pp)]
            R = np.zeros((pp, X.shape[1])); R[np.arange(pp), idx] = 1
            row.append(f(float(sm.OLS(Y[pp:, eff], X).fit().f_test(R).pvalue), 4))
            out, _ = _bc_test(Y[:, eff], Y[:, cause], pp, omegas)
            row.append(f(min(o[2] for o in out if o[0] < 2 * np.pi / 6 and o[0] >= 2 * np.pi / 32), 4))
        rob.append(row)
    for wf in (0.15, 0.3):
        ww = max(12, int(wf * T))
        if ww == w0 or ww >= m - 5:
            continue
        cvw = _tv_critical(p, m, ww, 200, rng, step)
        row = [f"Minimum window {ww}"]
        for eff, cause in ((0, 1), (1, 0)):
            _, fe, ro, re = _tv_sequences(Y, p, dmax, eff, cause, ww, step)
            row += [f"{int(np.sum(re > cvw[2]))} periods", f"{int(np.sum(ro > cvw[1]))} periods"]
        rob.append(row)
    tabs.append(W.step(5, table("Alternative lags and windows", ["Specification", f"{x} -> {y}: full-sample p", f"{x} -> {y}: best business-cycle p", f"{y} -> {x}: full-sample p",
                                                              f"{y} -> {x}: best business-cycle p"], rob,
                                "For the window rows the columns give the number of periods where the recursive evolving and rolling statistics exceed their critical values.")))
    summary = [stat("Observations", T), stat("Lags", p), stat("Transformation", ("first differences of " + ", ".join(diffed)) if diffed else "levels"),
               stat("Minimum window", w0)]
    notes = ["Workflow: unit-root pre-tests and the transformation, lag choice, full-sample Granger tests, the Breitung-Candelon test across frequencies, "
             "forward, rolling and recursive evolving Granger tests over time, VAR diagnostics, and robustness to the lags and the window.",
             "A frequency-domain rejection at low frequencies means x predicts the slow-moving (long-run) part of y; at high frequencies, its short-run fluctuations. "
             "The time-varying tests date the periods in which the predictive link holds (Shi, Phillips and Hurn 2018; Shi, Hurn and Phillips 2020)."]
    return result("freq_causality", f"Frequency-domain and time-varying causality workflow: {x} and {y}", T, summary, tabs, charts, notes)
