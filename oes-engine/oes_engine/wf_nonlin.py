"""Paper workflows for nonlinear adjustment and asymmetry (batch 3): KSS nonlinear unit-root tests with a Fourier
version, threshold cointegration (Enders-Siklos and Hansen-Seo), bootstrap ARDL bounds tests with dynamic
simulations, panel NARDL by pooled mean group, panel smooth transition regression, and Bohn's fiscal reaction test.
Each workflow runs the chain of steps a paper reports: pre-tests, specification, estimation, diagnostics and
robustness. Table titles start with their step, as in wf_var and wf_trend."""
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from .core import OESError, as_list, chart, distinct, f, int_option, need, result, stat, table, test_row, tests_table
from .diagnostics import resid_tests
from .timeseries import _series_frame
from . import wf_core as W


def _ols(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    return b, e


def _lagmat(v, p, start):
    """Columns v[t-1..t-p] for rows t = start..T-1 of the differenced series v."""
    T = len(v)
    return np.column_stack([v[start - j:T - j] for j in range(1, p + 1)]) if p else np.zeros((T - start, 0))


# ================================================================================================ KSS nonlinear unit root
KSS_CV = {"raw": (-2.82, -2.22, -1.92), "demeaned": (-3.48, -2.93, -2.66), "detrended": (-3.93, -3.40, -3.13)}


def _fourier_terms(T, k):
    t = np.arange(1, T + 1, dtype=float)
    return np.column_stack([np.sin(2 * np.pi * k * t / T), np.cos(2 * np.pi * k * t / T)])


def _deterministic(y, case, k=0):
    """Residual of y on the deterministic terms of the case (demeaned / detrended) plus Fourier terms at frequency k."""
    T = len(y)
    cols = [] if case == "raw" else [np.ones(T)]
    if case == "detrended":
        cols.append(np.arange(1, T + 1, dtype=float))
    if k:
        cols += list(_fourier_terms(T, k).T)
    if not cols:
        return y.copy(), float(y @ y)
    b, e = _ols(y, np.column_stack(cols))
    return e, float(e @ e)


def kss_stat(x, p):
    """KSS (2003) t_NL: Delta x_t = delta x_{t-1}^3 + sum_j rho_j Delta x_{t-j} + e_t (no intercept, x already adjusted)."""
    dx = np.diff(x)
    s = p
    Y = dx[s:]
    X = np.column_stack([x[s:-1] ** 3, _lagmat(dx, p, s)])
    b, e = _ols(Y, X)
    n, m = X.shape
    s2 = e @ e / (n - m)
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[0, 0])
    return float(b[0] / se), b, e, n


def kss_lag(x, pmax, ic="bic"):
    dx = np.diff(x)
    best = None
    for p in range(pmax + 1):
        Y = dx[pmax:]
        X = np.column_stack([x[pmax:-1] ** 3, _lagmat(dx, p, pmax)]) if p else x[pmax:-1, None] ** 3
        b, e = _ols(Y, X)
        n = len(Y)
        crit = n * np.log(e @ e / n) + X.shape[1] * (np.log(n) if ic == "bic" else 2)
        if best is None or crit < best[0]:
            best = (crit, p)
    return best[1]


def kss_null(T, case, k, sims, rng, p=0):
    """Null distribution of t_NL from Gaussian random walks of length T, with the same deterministic terms and lags."""
    out = np.empty(sims)
    for i in range(sims):
        y = np.cumsum(rng.standard_normal(T))
        x, _ = _deterministic(y, case, k)
        out[i] = kss_stat(x, p)[0]
    return out


def _estar_fit(x, p, d, s):
    """KSS ESTAR with an inner unit root: Delta x_t = phi x_{t-1} [1 - exp(-gamma (x_{t-d}/s)^2)] + lags + e.
    gamma is scale-free because x is divided by its standard deviation s. Grid then Nelder-Mead on log gamma."""
    from scipy.optimize import minimize
    dx = np.diff(x)
    st = max(p, d)
    Y = dx[st:]
    xl = x[st:-1]
    xd = x[st + 1 - d:len(x) - d]
    L = _lagmat(dx, p, st)

    def ssr(lg, full=False):
        g = np.exp(lg)
        G = 1 - np.exp(-g * (xd / s) ** 2)
        X = np.column_stack([xl * G, L])
        b, e = _ols(Y, X)
        return (e @ e, b, e, X) if full else e @ e
    lo, hi = np.log(0.05), np.log(50.0)
    grid = np.linspace(lo, hi, 60)
    g0 = grid[int(np.argmin([ssr(v) for v in grid]))]
    r = minimize(lambda v: ssr(min(max(v[0], lo), hi)), [g0], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-10))
    lg = float(min(max(r.x[0], lo), hi))
    at_bound = "lower" if lg <= lo + 1e-6 else ("upper" if lg >= hi - 1e-6 else None)
    sse, b, e, X = ssr(lg, True)
    # covariance of (phi, lags, log gamma) from the numerical Jacobian
    def fitted(th):
        G = 1 - np.exp(-np.exp(th[-1]) * (xd / s) ** 2)
        return np.column_stack([xl * G, L]) @ th[:-1]
    th = np.concatenate([b, [lg]])
    J = np.empty((len(Y), len(th)))
    for j in range(len(th)):
        h = 1e-5 * max(1, abs(th[j]))
        tp, tm = th.copy(), th.copy()
        tp[j] += h
        tm[j] -= h
        J[:, j] = (fitted(tp) - fitted(tm)) / (2 * h)
    s2 = sse / (len(Y) - len(th))
    try:
        V = s2 * np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        V = np.full((len(th), len(th)), np.nan)
    return dict(phi=float(b[0]), b=b, gamma=float(np.exp(lg)), lg=lg, V=V, e=e, ssr=float(sse), n=len(Y), d=d, p=p, bound=at_bound)


def _estar_linearity(x, p, d):
    """Teräsvirta-type test of linearity against ESTAR in the autoregression for Delta x: adds x_{t-1} x_{t-d}^2 and
    x_{t-1} x_{t-d}^3 to the linear ADF regression (with an intercept)."""
    dx = np.diff(x)
    st = max(p, d)
    Y = dx[st:]
    xl = x[st:-1]
    xd = x[st + 1 - d:len(x) - d]
    L = _lagmat(dx, p, st)
    X0 = np.column_stack([np.ones(len(Y)), xl, L])
    X1 = np.column_stack([X0, xl * xd ** 2, xl * xd ** 3])
    _, e0 = _ols(Y, X0)
    _, e1 = _ols(Y, X1)
    q, n, k = 2, len(Y), X1.shape[1]
    F = ((e0 @ e0 - e1 @ e1) / q) / (e1 @ e1 / (n - k))
    return float(F), float(stats.f.sf(F, q, n - k)), q, n - k


def _kss_robust_lags(p, pmax):
    """Alternative lag counts for the robustness table, all within the user's maximum."""
    return sorted({max(0, p - 2), min(p + 2, pmax), min(pmax, 12)} - {p})


def kss_ur(df, spec):
    y = need(spec, "y", "series")
    d, labels = _series_frame(df, spec, [y])
    yv = d[y].to_numpy(float)
    T = len(yv)
    if T < 50:
        raise OESError("The KSS workflow needs at least 50 observations.")
    case = spec.get("deterministic", "demeaned") or "demeaned"
    if case not in KSS_CV:
        raise OESError("The case must be raw, demeaned or detrended.")
    pmax = int_option(spec, "max_lags", 12, 0, 36, "Maximum lag")
    ic = spec.get("ic", "bic") or "bic"
    kmax = int_option(spec, "kmax", 3, 1, 5, "Largest Fourier frequency")
    sims = int_option(spec, "sims", 1000, 100, 20000, "Simulations for p-values")
    rng = np.random.default_rng(int(spec.get("seed", 2024) or 2024))
    tabs, charts = [], []
    # step 1: pre-tests
    tabs.append(W.step(1, W.descriptives(d, [y], labels)))
    ur, _ = W.unit_root_table(d, [y], note="Linear tests have low power when adjustment is nonlinear: a series that is stationary but adjusts "
                                          "slowly near its mean and fast far from it can look like a unit root to ADF and Phillips-Perron.")
    tabs.append(W.step(1, ur))
    x, _ = _deterministic(yv, case)
    s = float(np.std(x, ddof=1))
    p = kss_lag(x, pmax, ic)
    lin = []
    best_d = (None, 2.0)
    for dd in range(1, 5):
        F, pv, q, df2 = _estar_linearity(x, p, dd)
        lin.append(test_row(f"Linearity against ESTAR, delay d = {dd}", F, pv, "H0: linear autoregression", dist="F", df=(q, df2)))
        if pv < best_d[1]:
            best_d = (dd, pv)
    dsel = best_d[0]
    tabs.append(W.step(1, tests_table(lin, "Is the adjustment nonlinear?",
                                      f"Auxiliary regression of the change on the lagged level times powers of the delayed level (Teräsvirta 1994). "
                                      f"The delay with the smallest p-value, d = {dsel}, is used in the ESTAR model.")))
    # step 2: KSS and Fourier KSS tests
    t_nl, bk, ek, nk = kss_stat(x, p)
    null = kss_null(T, case, 0, sims, rng, p=p)
    p_sim = float((null <= t_nl).mean())
    cv_sim = np.percentile(null, [1, 5, 10])
    ssr_k = {k: _deterministic(yv, case, k)[1] for k in range(1, kmax + 1)}
    ksel = min(ssr_k, key=ssr_k.get)
    xf, _ = _deterministic(yv, case, ksel)
    pf = kss_lag(xf, pmax, ic)
    t_f = kss_stat(xf, pf)[0]
    nullf = kss_null(T, case, ksel, sims, rng, p=pf)
    cvf = np.percentile(nullf, [1, 5, 10])
    adf = W.unit_root_table(pd.DataFrame({y: yv}), [y])[0]["rows"][0]
    rows = [[f"KSS t_NL ({case})", p, f(t_nl, 4), f(KSS_CV[case][0], 3), f(KSS_CV[case][1], 3), f(KSS_CV[case][2], 3), f(cv_sim[1], 3), f(p_sim, 4),
             "unit root rejected at 5%" if t_nl < cv_sim[1] else "unit root not rejected at 5%"],
            [f"Fourier KSS t_NL ({case}, k = {ksel})", pf, f(t_f, 4), None, None, None, f(cvf[1], 3), f(float((nullf <= t_f).mean()), 4),
             "unit root rejected at 5%" if t_f < cvf[1] else "unit root not rejected at 5%"]]
    tabs.append(W.step(2, table("Nonlinear unit-root tests", ["Test", "Lags", "t_NL", "1% (KSS table)", "5% (KSS table)", "10% (KSS table)", "5% (simulated, this T)", "p-value (simulated)", "Decision"], rows,
                                f"H0: unit root; H1: globally stationary ESTAR (Kapetanios, Shin and Snell 2003). Lags by {ic.upper()} up to {pmax}. "
                                f"The Fourier version first removes a smooth break with one sine and cosine pair (Christopoulos and León-Ledesma 2010); "
                                f"k = {ksel} has the smallest residual sum of squares among 1 to {kmax}, and its critical values are simulated with k fixed. "
                                f"Simulated values use {sims} random walks of length {T} with the same lags. For comparison, the linear ADF p-value (constant) is {adf[1]}.")))
    sel = sorted(set(list(range(0, T, max(1, T // 8)))))
    trend_f = yv - xf
    charts.append(chart(f"{y} and the smooth Fourier mean (k = {ksel})", labels, [(y, yv), ("Fourier mean", trend_f)], "", y))
    # step 3: ESTAR estimation
    est = _estar_fit(x, p, dsel, s)
    se = np.sqrt(np.clip(np.diag(est["V"]), 0, None))
    g_se = est["gamma"] * se[-1]
    prow = [["phi (outer adjustment)", f(est["phi"], 5), f(se[0], 5), f(est["phi"] / se[0], 3) if se[0] > 0 else None],
            ["gamma (speed of transition, scale-free)", f(est["gamma"], 5), f(g_se, 5), None]]
    prow += [[f"Delta {y} lag {j}", f(est["b"][j], 5), f(se[j], 5), f(est["b"][j] / se[j], 3) if se[j] > 0 else None] for j in range(1, p + 1)]
    tabs.append(W.step(3, table(f"ESTAR model (inner unit root, delay d = {dsel})", ["Parameter", "Estimate", "s.e.", "t"], prow,
                                "Delta x_t = phi x_{t-1} [1 - exp(-gamma (x_{t-d}/s)^2)] + lags, where x is the "
                                f"{case} series and s = {f(s, 4)} its standard deviation. Nonlinear least squares; standard errors from the numerical Jacobian. "
                                "gamma is weakly identified when it is large or small, so its t ratio is not reported. gamma is kept between 0.05 and 50."
                                + (f" Here gamma sits at its {est['bound']} bound: the data cannot separate phi and gamma, so read only their product, "
                                   f"phi x gamma = {f(est['phi'] * est['gamma'], 5)}, which is the KSS slope on x^3 / s^2." if est["bound"] else ""))))
    # half-lives by size of the deviation
    rho_lin = None
    Xl = np.column_stack([np.ones(len(x) - 1 - p), x[p:-1], _lagmat(np.diff(x), p, p)])
    bl, _ = _ols(np.diff(x)[p:], Xl)
    rho_lin = 1 + bl[1]
    hl = []
    for u in (0.5, 1, 2, 3):
        a = 1 + est["phi"] * (1 - np.exp(-est["gamma"] * u ** 2))
        hl.append([f"{u} standard deviation(s) ({f(u * s, 3)} in {y} units)", f(a, 4), f(np.log(0.5) / np.log(a), 1) if 0 < a < 1 else "no mean reversion"])
    hl.append(["Linear AR (any size)", f(rho_lin, 4), f(np.log(0.5) / np.log(rho_lin), 1) if 0 < rho_lin < 1 else "no mean reversion"])
    tabs.append(W.step(3, table("Speed of mean reversion by the size of the deviation", ["Deviation from the mean", "Implied AR coefficient", "Half-life (periods)"], hl,
                                "Half-lives ignore the short-run lag terms and treat the deviation as constant while it decays, a common approximation. "
                                "In the ESTAR model small deviations decay slowly and large ones fast; the linear AR gives one speed for all sizes.")))
    gg = np.linspace(-3, 3, 61)
    charts.append(chart("ESTAR transition function", list(np.round(gg * s, 3)), [("1 - exp(-gamma (x/s)^2)", 1 - np.exp(-est["gamma"] * gg ** 2))], f"deviation of {y} from its mean", "weight"))
    # step 4: diagnostics
    tabs.append(W.step(4, resid_tests(est["e"][:, None], ["ESTAR residual"], lags=12, title="Residual diagnostics of the ESTAR model")))
    _, e_lin = _ols(np.diff(x)[max(p, dsel):], np.column_stack([np.ones(len(x) - 1 - max(p, dsel)), x[max(p, dsel):-1], _lagmat(np.diff(x), p, max(p, dsel))]))
    n_ = est["n"]
    aic_l = n_ * np.log(e_lin @ e_lin / n_) + 2 * (p + 2)
    aic_n = n_ * np.log(est["ssr"] / n_) + 2 * (p + 2)
    tabs.append(W.step(4, table("Fit of the ESTAR model against the linear AR", ["Model", "Residual s.d.", "AIC", "Parameters"],
                                [["Linear AR with intercept", f(np.sqrt(e_lin @ e_lin / n_), 5), f(aic_l, 2), p + 2],
                                 ["ESTAR (inner unit root)", f(np.sqrt(est["ssr"] / n_), 5), f(aic_n, 2), p + 2]], "Same sample and lags.")))
    # step 5: robustness
    rb = []
    def addrow(lab, yy, cs, k, pp=None):
        xx, _ = _deterministic(yy, cs, k)
        pq = kss_lag(xx, pmax, ic) if pp is None else pp
        tt = kss_stat(xx, pq)[0]
        nl = kss_null(len(yy), cs, k, max(300, sims // 3), rng, p=pq)
        cv5 = float(np.percentile(nl, 5))
        rb.append([lab, len(yy), pq, f(tt, 3), f(cv5, 3), f(float((nl <= tt).mean()), 3), "reject" if tt < cv5 else "do not reject"])
    addrow(f"Baseline ({case})", yv, case, 0)
    for cs in KSS_CV:
        if cs != case:
            addrow(f"{cs.capitalize()} series", yv, cs, 0)
    for pp in _kss_robust_lags(p, pmax):
        addrow(f"{pp} lags", yv, case, 0, pp)
    for k in range(1, kmax + 1):
        addrow(f"Fourier KSS, k = {k}", yv, case, k)
    h = T // 2
    addrow(f"First half ({labels[0]} to {labels[h - 1]})", yv[:h], case, 0)
    addrow(f"Second half ({labels[h]} to {labels[-1]})", yv[h:], case, 0)
    tabs.append(W.step(5, table("Robustness of the nonlinear unit-root test", ["Specification", "Observations", "Lags", "t_NL", "5% critical value (simulated)", "p-value", "Unit root at 5%"], rb,
                                "Each row simulates its own critical value for its sample length and deterministic terms.")))
    summary = [stat("Observations", T), stat("Case", case), stat("KSS t_NL", t_nl, 3), stat("KSS p-value (simulated)", p_sim, 4),
               stat("Fourier KSS t_NL", t_f, 3), stat("Fourier frequency", ksel), stat("ESTAR gamma", est["gamma"], 4)]
    notes = ["Workflow: linear unit-root tests and a linearity test, the KSS and Fourier KSS nonlinear unit-root tests with tabulated and simulated critical values, "
             "the ESTAR model and the half-lives it implies, residual diagnostics and a comparison with the linear AR, and robustness to the deterministic terms, lags, "
             "Fourier frequency and sample.",
             "References: Kapetanios, Shin and Snell (2003), Journal of Econometrics 112; Christopoulos and León-Ledesma (2010), Journal of International Money and Finance 29."]
    return result("kss_ur", f"Nonlinear unit-root workflow (KSS): {y}", T, summary, tabs, charts, notes)


# ================================================================================================ threshold cointegration
def _es_reg(e, p, kind, tau, start):
    """Enders-Siklos regression Delta e_t = rho1 I_t e_{t-1} + rho2 (1 - I_t) e_{t-1} + lags; I_t = 1 when the
    indicator variable (e_{t-1} for TAR, Delta e_{t-1} for M-TAR) is at least tau."""
    de = np.diff(e)
    Y = de[start:]
    el = e[start:-1]
    ind_var = e[start:-1] if kind == "TAR" else np.concatenate([[0.0], de])[start:-1]
    I = (ind_var >= tau).astype(float)
    X = np.column_stack([I * el, (1 - I) * el, _lagmat(de, p, start)])
    b, u = _ols(Y, X)
    n, m = X.shape
    s2 = u @ u / (n - m)
    V = s2 * np.linalg.inv(X.T @ X)
    _, u0 = _ols(Y, X[:, 2:]) if m > 2 else (None, Y)
    Phi = ((u0 @ u0 - u @ u) / 2) / s2
    R = np.zeros(m)
    R[0], R[1] = 1, -1
    Fs = float((R @ b) ** 2 / (R @ V @ R))
    t = b[:2] / np.sqrt(np.diag(V)[:2])
    aic = n * np.log(u @ u / n) + 2 * m
    return dict(rho=b[:2], t=t, Phi=float(Phi), Fsym=Fs, aic=float(aic), n=n, m=m, u=u, share=float(I.mean()), tau=tau)


def _es_fit(e, p, kind, consistent, trim=0.15):
    start = p + 1
    if not consistent:
        return _es_reg(e, p, kind, 0.0, start)
    iv = e[start:-1] if kind == "TAR" else np.diff(e)[start - 1:-1]
    cands = np.sort(iv)[int(trim * len(iv)):int((1 - trim) * len(iv))]
    best = None
    for tau in cands[:: max(1, len(cands) // 150)]:
        r = _es_reg(e, p, kind, float(tau), start)
        if best is None or r["u"] @ r["u"] < best["u"] @ best["u"]:
            best = r
    return best


def _eg_resid(y, X):
    Z = np.column_stack([np.ones(len(y)), X])
    b, e = _ols(y, Z)
    return b, e


def _es_null(T, k, p, kind, consistent, sims, rng):
    out = np.empty(sims)
    for i in range(sims):
        y = np.cumsum(rng.standard_normal(T))
        X = np.cumsum(rng.standard_normal((T, k)), axis=0)
        out[i] = _es_fit(_eg_resid(y, X)[1], p, kind, consistent)["Phi"]
    return out


def _tvecm_design(Yl, ect, p):
    """Rows t = p+1..T-1: dependent Delta Y_t, regressors [1, ect_{t-1}, Delta Y_{t-1..t-p}] and ect_{t-1}."""
    dY = np.diff(Yl, axis=0)
    st = p
    D = dY[st:]
    Z = [np.ones(len(D)), ect[st:-1]]
    for j in range(1, p + 1):
        Z += list(dY[st - j:len(dY) - j].T)
    return D, np.column_stack(Z), ect[st:-1]


def _sup_lm(D, Z, w, gammas):
    """Hansen-Seo (2002) heteroskedasticity-robust LM statistic of equal coefficients in the two regimes, maximised over gamma."""
    best = (-np.inf, None)
    k = Z.shape[1]
    for g in gammas:
        d1 = (w <= g).astype(float)
        X = np.column_stack([Z * d1[:, None], Z * (1 - d1)[:, None]])
        try:
            XtXi = np.linalg.inv(X.T @ X)
        except np.linalg.LinAlgError:
            continue
        B = XtXi @ X.T @ D
        E = D - X @ B
        lm = 0.0
        # equation by equation robust Wald of A1 = A2, summed over equations (HS use the system version; this is its block-diagonal form)
        R = np.hstack([np.eye(k), -np.eye(k)])
        for j in range(D.shape[1]):
            meat = (X * E[:, [j]]).T @ (X * E[:, [j]])
            Vb = XtXi @ meat @ XtXi
            dlt = R @ B[:, j]
            lm += float(dlt @ np.linalg.pinv(R @ Vb @ R.T) @ dlt)
        if lm > best[0]:
            best = (lm, g)
    return best


def _tvecm_fit(D, Z, w, g):
    d1 = (w <= g).astype(float)
    X = np.column_stack([Z * d1[:, None], Z * (1 - d1)[:, None]])
    B, E = np.linalg.lstsq(X, D, rcond=None)[0], None
    E = D - X @ B
    XtXi = np.linalg.pinv(X.T @ X)
    SE = np.column_stack([np.sqrt(np.diag(XtXi @ ((X * E[:, [j]]).T @ (X * E[:, [j]])) @ XtXi)) for j in range(D.shape[1])])
    S = E.T @ E / len(E)
    return B, SE, E, d1, float(np.log(np.linalg.det(S)))


def tar_coint(df, spec):
    from statsmodels.tsa.stattools import coint
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    y = need(spec, "y", "dependent variable")
    x = need(spec, "x", "cointegrating partner")
    distinct([y], [x])
    d, labels = _series_frame(df, spec, [y, x])
    T = len(d)
    if T < 80:
        raise OESError("The threshold cointegration workflow needs at least 80 observations.")
    p = int_option(spec, "lags", 2, 0, 12, "Lags")
    trim = float(spec.get("trim", 0.10) or 0.10)
    if not 0.05 <= trim <= 0.3:
        raise OESError("Trimming must be between 0.05 and 0.3.")
    boot = int_option(spec, "boot", 200, 0, 5000, "Bootstrap replications")
    sims = int_option(spec, "sims", 500, 100, 5000, "Simulations for the Enders-Siklos critical values")
    rng = np.random.default_rng(int(spec.get("seed", 7) or 7))
    Yv, Xv = d[y].to_numpy(float), d[x].to_numpy(float)
    tabs, charts = [], []
    # step 1
    tabs.append(W.step(1, W.descriptives(d, [y, x], labels)))
    ur, orders = W.unit_root_table(d, [y, x], note="Both series should be I(1) for a cointegration analysis.")
    tabs.append(W.step(1, ur))
    # step 2: linear cointegration
    lagtab, pv, ch = W.var_lag_table(np.column_stack([Yv, Xv]), 12, "aic", note=f"The workflow uses {p} lag(s) of the differences (a VAR({p + 1}) in levels).")
    tabs.append(W.step(2, lagtab))
    eg = coint(Yv, Xv, trend="c", maxlag=p, autolag=None)
    jo = coint_johansen(np.column_stack([Yv, Xv]), 0, p)
    lin = [test_row(f"Engle-Granger ADF on the residual of {y} on {x}", float(eg[0]), float(eg[1]), "H0: no cointegration (MacKinnon p-value)"),
           [f"Johansen trace, r = 0", f(float(jo.lr1[0]), 4), None, f"5% critical value {f(float(jo.cvt[0, 1]), 3)}; H0: no cointegration"],
           [f"Johansen trace, r <= 1", f(float(jo.lr1[1]), 4), None, f"5% critical value {f(float(jo.cvt[1, 1]), 3)}; H0: at most one relation"]]
    tabs.append(W.step(2, tests_table(lin, "Linear cointegration tests",
                                      "Linear tests assume the same adjustment speed above and below the equilibrium; with threshold adjustment they can lose power (Enders and Siklos 2001).")))
    b_eg, e = _eg_resid(Yv, Xv[:, None])
    # step 3a: Enders-Siklos
    es_rows, es_all = [], {}
    for kind in ("TAR", "M-TAR"):
        for cons in (False, True):
            r = _es_fit(e, p, kind, cons)
            nl = _es_null(T, 1, p, kind, cons, sims if not cons else max(150, sims // 3), rng)
            cv = np.percentile(nl, [90, 95, 99])
            lab = f"{kind}{' consistent' if cons else ''}"
            es_all[lab] = (r, cv, float((nl >= r["Phi"]).mean()))
            es_rows.append([lab, f(r["tau"], 4), f(r["rho"][0], 4), f(r["t"][0], 3), f(r["rho"][1], 4), f(r["t"][1], 3), f(r["Phi"], 3),
                            f(cv[1], 3), f(es_all[lab][2], 3), f(r["Fsym"], 3), f(stats.f.sf(r["Fsym"], 1, r["n"] - r["m"]), 4), f(r["aic"], 2)])
    tabs.append(W.step(3, table(f"Enders-Siklos threshold cointegration tests on the residual of {y} on {x}",
                                ["Model", "Threshold", "rho1 (above)", "t", "rho2 (below)", "t", "Phi", "Phi 5% (simulated)", "Phi p-value", "F symmetry", "p-value", "AIC"], es_rows,
                                f"Long-run regression {y} = {f(b_eg[0], 4)} + {f(b_eg[1], 4)} {x}. Phi tests rho1 = rho2 = 0 (no cointegration) against threshold "
                                f"cointegration; its critical values are simulated from independent random walks ({sims} draws; a third as many for the consistent "
                                "versions, which search the threshold in each draw). The symmetry F test of rho1 = rho2 has a standard F distribution once cointegration "
                                "holds. Consistent thresholds follow Chan (1993), searching the middle 70% of the indicator.")))
    best_lab = min(es_all, key=lambda k_: es_all[k_][0]["aic"])
    # step 3b: Hansen-Seo TVECM
    beta = jo.evec[:, 0] / jo.evec[0, 0]
    ect = np.column_stack([Yv, Xv]) @ beta
    ect = ect - ect.mean() + 0.0
    D, Z, w = _tvecm_design(np.column_stack([Yv, Xv]), ect, p)
    srt = np.sort(w)
    gammas = np.unique(srt[int(trim * len(w)):int((1 - trim) * len(w))])
    gammas = gammas[:: max(1, len(gammas) // 300)]
    lm, g_hat = _sup_lm(D, Z, w, gammas)
    Bl, El = np.linalg.lstsq(Z, D, rcond=None)[0], None
    El = D - Z @ Bl
    bl = []
    for _ in range(boot):
        Ds = El * rng.standard_normal((len(El), 1))
        bl.append(_sup_lm(Ds, Z, w, gammas[:: max(1, len(gammas) // 60)])[0])
    p_lm = float((np.array(bl) >= lm).mean()) if boot else None
    B, SE, E, d1, ldet = _tvecm_fit(D, Z, w, g_hat)
    k = Z.shape[1]
    names = ["constant", "error correction (t-1)"] + [f"Delta {v} lag {j}" for j in range(1, p + 1) for v in (y, x)]
    trow = []
    for i, nm in enumerate(names):
        trow.append([nm] + [f(B[i, 0], 4), f(SE[i, 0], 4), f(B[k + i, 0], 4), f(SE[k + i, 0], 4), f(B[i, 1], 4), f(SE[i, 1], 4), f(B[k + i, 1], 4), f(SE[k + i, 1], 4)])
    tabs.append(W.step(3, tests_table([test_row("Hansen-Seo SupLM: linear VECM against two-regime threshold VECM", lm, p_lm,
                                                f"threshold gamma = {f(g_hat, 4)}; {boot} fixed-regressor bootstrap replications; trimming {trim}")],
                                      "Threshold VECM test",
                                      f"Cointegrating vector from Johansen: {y} - ({f(-beta[1], 4)}) {x}, normalised and demeaned. The statistic is the heteroskedasticity-robust "
                                      "LM test of equal coefficients in the two regimes, maximised over gamma, with the p-value from Hansen and Seo's fixed-regressor bootstrap. "
                                      "The vector is held at the linear estimate, a common simplification of their joint grid over beta and gamma.")))
    tabs.append(W.step(3, table(f"Threshold VECM: regime 1 (error correction <= {f(g_hat, 3)}, {f(100 * d1.mean(), 1)}% of periods) and regime 2",
                                ["Regressor", f"Delta {y}: regime 1", "s.e.", f"Delta {y}: regime 2", "s.e.", f"Delta {x}: regime 1", "s.e.", f"Delta {x}: regime 2", "s.e."], trow,
                                "White standard errors. The error-correction rows show how fast each rate adjusts to the spread from equilibrium in each regime.")))
    ectl = ect.copy()
    charts.append(chart("Error-correction term and the estimated threshold", labels, [("error correction", ectl), ("threshold", np.full(T, g_hat))], "", "deviation"))
    # step 4: diagnostics
    tabs.append(W.step(4, resid_tests(E, [f"Delta {y}", f"Delta {x}"], lags=12, title="Residual diagnostics of the threshold VECM")))
    r_es, cv_es, pp_es = es_all[best_lab]
    tabs.append(W.step(4, resid_tests(r_es["u"][:, None], [f"{best_lab} residual"], lags=12, title=f"Residual diagnostics of the {best_lab} model (lowest AIC)")))
    # step 5: robustness
    rb = []
    for pp in sorted({max(0, p - 1), p + 1, 4} - {p}):
        D2, Z2, w2 = _tvecm_design(np.column_stack([Yv, Xv]), ect, pp)
        g2 = np.unique(np.sort(w2)[int(trim * len(w2)):int((1 - trim) * len(w2))])
        lm2, gg2 = _sup_lm(D2, Z2, w2, g2[:: max(1, len(g2) // 300)])
        r2 = _es_fit(e, pp, best_lab.split()[0], "consistent" in best_lab)
        rb.append([f"{pp} lag(s)", f(lm2, 3), f(gg2, 3), f(r2["rho"][0], 4), f(r2["rho"][1], 4), f(r2["Phi"], 3)])
    for tr in sorted({0.05, 0.15} - {trim}):
        g3 = np.unique(np.sort(w)[int(tr * len(w)):int((1 - tr) * len(w))])
        lm3, gg3 = _sup_lm(D, Z, w, g3[:: max(1, len(g3) // 300)])
        rb.append([f"Trimming {tr}", f(lm3, 3), f(gg3, 3), None, None, None])
    h = T // 2
    for lab, sl in ((f"First half ({labels[0]} to {labels[h - 1]})", slice(0, h)), (f"Second half ({labels[h]} to {labels[-1]})", slice(h, T))):
        Yh, Xh = Yv[sl], Xv[sl]
        jo2 = coint_johansen(np.column_stack([Yh, Xh]), 0, p)
        be2 = jo2.evec[:, 0] / jo2.evec[0, 0]
        ec2 = np.column_stack([Yh, Xh]) @ be2
        ec2 = ec2 - ec2.mean()
        D4, Z4, w4 = _tvecm_design(np.column_stack([Yh, Xh]), ec2, p)
        g4 = np.unique(np.sort(w4)[int(trim * len(w4)):int((1 - trim) * len(w4))])
        lm4, gg4 = _sup_lm(D4, Z4, w4, g4[:: max(1, len(g4) // 300)])
        r4 = _es_fit(_eg_resid(Yh, Xh[:, None])[1], p, best_lab.split()[0], "consistent" in best_lab)
        rb.append([lab, f(lm4, 3), f(gg4, 3), f(r4["rho"][0], 4), f(r4["rho"][1], 4), f(r4["Phi"], 3)])
    tabs.append(W.step(5, table("Robustness", ["Specification", "SupLM", "Threshold", f"{best_lab} rho1", f"{best_lab} rho2", f"{best_lab} Phi"], rb,
                                "Bootstrap p-values are not recomputed for the alternatives; compare the SupLM statistics with the baseline and its bootstrap distribution.")))
    summary = [stat("Observations", T), stat("Lags", p), stat("Best Enders-Siklos model (AIC)", best_lab), stat("Phi", r_es["Phi"], 3),
               stat("Phi p-value (simulated)", pp_es, 3), stat("SupLM", lm, 3), stat("SupLM p-value (bootstrap)", p_lm, 3), stat("Threshold gamma", g_hat, 4)]
    notes = ["Workflow: unit roots, lag choice and linear cointegration tests, Enders-Siklos TAR and M-TAR tests with simulated critical values, the Hansen-Seo "
             "threshold VECM test and estimates, residual diagnostics, and robustness to lags, trimming and the sample.",
             "References: Enders and Siklos (2001), Journal of Business and Economic Statistics 19; Hansen and Seo (2002), Journal of Econometrics 110; Chan (1993), Annals of Statistics 21."]
    return result("tar_coint", f"Threshold cointegration workflow: {y} and {x}", T, summary, tabs, charts, notes)


# ================================================================================================ bootstrap ARDL and dynamic simulations
def _uecm_design(Y, X, p, q, start, trend=False):
    """Unrestricted ECM rows t = start..T-1: Delta y_t on [1, (t), y_{t-1}, x_{t-1}, Delta y_{t-1..t-p+1}, Delta x_{t..t-q_j+1}]."""
    T = len(Y)
    dY, dX = np.diff(Y), np.diff(X, axis=0)
    rows = np.arange(start, T)
    cols = [np.ones(len(rows))] + ([rows.astype(float)] if trend else []) + [Y[rows - 1]] + [X[rows - 1, j] for j in range(X.shape[1])]
    names = ["constant"] + (["trend"] if trend else []) + ["y(t-1)"] + [f"x{j}(t-1)" for j in range(X.shape[1])]
    for i in range(1, p):
        cols.append(dY[rows - 1 - i])
        names.append(f"dy(t-{i})")
    for j in range(X.shape[1]):
        for i in range(q[j]):
            cols.append(dX[rows - 1 - i, j])
            names.append(f"dx{j}(t-{i})")
    return dY[rows - 1], np.column_stack(cols), names


def _uecm_fit(Y, X, p, q, start, trend=False):
    D, Z, names = _uecm_design(Y, X, p, q, start, trend)
    b, e = _ols(D, Z)
    n, m = Z.shape
    s2 = e @ e / (n - m)
    V = s2 * np.linalg.inv(Z.T @ Z)
    return dict(b=b, V=V, e=e, Z=Z, D=D, names=names, n=n, m=m, s2=s2, trend=trend, p=p, q=q, start=start)


def _bounds_stats(fit, k):
    """F on all lagged levels, t on y(t-1), F on the lagged x levels (McNown, Goh and Sam 2018)."""
    b, V = fit["b"], fit["V"]
    o = 2 if fit["trend"] else 1
    iy, ix = o, list(range(o + 1, o + 1 + k))
    def wald(idx):
        bb = b[idx]
        return float(bb @ np.linalg.solve(V[np.ix_(idx, idx)], bb) / len(idx))
    return wald([iy] + ix), float(b[iy] / np.sqrt(V[iy, iy])), wald(ix)


def _uecm_restricted(fit, drop):
    """Restricted fit with the columns in drop set to zero."""
    keep = [j for j in range(fit["m"]) if j not in drop]
    b, e = _ols(fit["D"], fit["Z"][:, keep])
    full = np.zeros(fit["m"])
    full[keep] = b
    return full, e


def _simulate_y(Y, X, fit, b, eps):
    """Generate y recursively from the ECM with coefficients b, holding X fixed (conditional bootstrap)."""
    Ys = Y.copy()
    start = fit["start"]
    for t in range(start, len(Y)):
        Ys_t = Ys[:t + 1]
        D, Z, _ = _uecm_design(np.concatenate([Ys_t[:t], [0.0]]), X[:t + 1], fit["p"], fit["q"], t, fit["trend"])
        Ys[t] = Ys[t - 1] + float(Z[-1] @ b) + eps[t - start]
    return Ys


def _boot_bounds(Y, X, fit, k, B, rng):
    o = 2 if fit["trend"] else 1
    iy, ix = o, list(range(o + 1, o + 1 + k))
    nulls = {"F (all lagged levels)": [iy] + ix, "t (lagged dependent)": [iy], "F (lagged regressors)": ix}
    out = {}
    obs = _bounds_stats(fit, k)
    for jj, (lab, drop) in enumerate(nulls.items()):
        br, er = _uecm_restricted(fit, drop)
        er = er - er.mean()
        draws = []
        for _ in range(B):
            eps = rng.choice(er, size=len(er), replace=True)
            Ys = _simulate_y(Y, X, fit, br, eps)
            fs = _uecm_fit(Ys, X, fit["p"], fit["q"], fit["start"], fit["trend"])
            draws.append(_bounds_stats(fs, k)[jj])
        draws = np.array(draws)
        if jj == 1:
            cv = np.percentile(draws, [1, 5, 10])
            pv = float((draws <= obs[1]).mean())
        else:
            cv = np.percentile(draws, [99, 95, 90])
            pv = float((draws >= obs[jj]).mean())
        out[lab] = (obs[jj], cv, pv)
    return out


def _ardl_select(Y, X, pmax, qmax, ic, trend=False):
    import itertools
    start = max(pmax, qmax) + 1
    best = None
    for p in range(1, pmax + 1):
        for q in itertools.product(range(0, qmax + 1), repeat=X.shape[1]):
            r = _uecm_fit(Y, X, p, list(q), start, trend)
            n = r["n"]
            crit = n * np.log(r["e"] @ r["e"] / n) + r["m"] * (np.log(n) if ic == "bic" else 2)
            if best is None or crit < best[0]:
                best = (crit, p, list(q))
    return best[1], best[2], start


def _long_run(fit, k):
    o = 2 if fit["trend"] else 1
    b, V = fit["b"], fit["V"]
    py = b[o]
    th, se = [], []
    for j in range(k):
        px = b[o + 1 + j]
        t = -px / py
        g = np.zeros(len(b))
        g[o], g[o + 1 + j] = px / py ** 2, -1 / py
        th.append(t)
        se.append(float(np.sqrt(g @ V @ g)))
    return np.array(th), np.array(se)


def _dynsim(Y, X, fit, shock_j, size, H, sims, rng, t0=5):
    """Jordan and Philips (2018) dynamic simulation: a permanent change of size in regressor j at t0, other regressors held
    at their last values, coefficients drawn from N(b, V). Returns simulated level paths (sims x H)."""
    k = X.shape[1]
    o = 2 if fit["trend"] else 1
    L = np.linalg.cholesky(fit["V"] + 1e-12 * np.eye(fit["m"]))
    pad = max(fit["p"], max(fit["q"]) if fit["q"] else 0) + 2
    Xb = np.repeat(X[-1:], pad + H, axis=0)
    Xb[pad + t0:, shock_j] += size
    X0 = np.repeat(X[-1:], pad + H, axis=0)

    def path(b, Xp):
        Yb = np.full(pad + H, Y[-1])
        for t in range(pad, pad + H):
            _, Z, _ = _uecm_design(np.concatenate([Yb[:t], [0.0]]), Xp[:t + 1], fit["p"], fit["q"], t, fit["trend"])
            Yb[t] = Yb[t - 1] + float(Z[-1] @ b)
        return Yb[pad:]
    out = np.empty((sims, H))
    for s in range(sims):
        b = fit["b"] + L @ rng.standard_normal(fit["m"])
        out[s] = path(b, Xb) - path(b, X0)          # shocked minus baseline with the same coefficients
    return out


def ardl_boot(df, spec):
    from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_breuschpagan
    y = need(spec, "y", "dependent variable")
    x = as_list(need(spec, "x", "regressors"))
    distinct([y], x)
    d, labels = _series_frame(df, spec, [y] + x)
    T, k = len(d), len(x)
    if T < 50:
        raise OESError("The bootstrap ARDL workflow needs at least 50 observations.")
    pmax = int_option(spec, "max_lags", 4, 1, 8, "Maximum lag of the dependent variable")
    qmax = int_option(spec, "max_order", 4, 0, 8, "Maximum lag of the regressors")
    ic = spec.get("ic", "bic") or "bic"
    trend = (spec.get("trend") or "no") == "yes"
    B = int_option(spec, "boot", 499, 99, 5000, "Bootstrap replications")
    H = int_option(spec, "horizon", 40, 10, 120, "Simulation horizon")
    shock = spec.get("shock") or x[0]
    if shock not in x:
        raise OESError("The shocked variable must be one of the regressors.")
    rng = np.random.default_rng(int(spec.get("seed", 11) or 11))
    Y = d[y].to_numpy(float)
    X = d[x].to_numpy(float)
    tabs, charts = [], []
    tabs.append(W.step(1, W.descriptives(d, [y] + x, labels)))
    ur, orders = W.unit_root_table(d, [y] + x, note="The bounds test allows any mix of I(0) and I(1) variables but not I(2): the ADF test on the first difference must reject.")
    tabs.append(W.step(1, ur))
    p, q, _ = _ardl_select(Y, X, pmax, qmax, ic, trend)
    start = max(p, max(q) if q else 0) + 1                    # re-estimate on the longest sample the chosen lags allow
    fit = _uecm_fit(Y, X, p, q, start, trend)
    spec_txt = f"ARDL({p}, " + ", ".join(str(v) for v in q) + ")"
    tabs.append(W.step(2, table("Lag selection", ["Selected model", "Criterion", "Search", "Deterministic terms"],
                                [[spec_txt, ic.upper(), f"up to {pmax} lags of {y} and {qmax} of each regressor, common sample", "constant and trend" if trend else "unrestricted constant (PSS case 3)"]],
                                "In ARDL(p, q) the dependent variable enters with p lags and each regressor with q lags in levels.")))
    rename = {"y(t-1)": f"{y}(t-1)"}
    for j, v in enumerate(x):
        rename[f"x{j}(t-1)"] = f"{v}(t-1)"
        for i in range(10):
            rename[f"dx{j}(t-{i})"] = f"Delta {v}(t-{i})" if i else f"Delta {v}(t)"
    for i in range(1, 10):
        rename[f"dy(t-{i})"] = f"Delta {y}(t-{i})"
    se = np.sqrt(np.diag(fit["V"]))
    tabs.append(W.step(3, table(f"Unrestricted error-correction model, {spec_txt}", ["Regressor", "Coef.", "Std. err.", "t", "p-value"],
                                [[rename.get(nm, nm), f(b_, 5), f(s_, 5), f(b_ / s_, 3), f(2 * stats.t.sf(abs(b_ / s_), fit["n"] - fit["m"]), 4)] for nm, b_, s_ in zip(fit["names"], fit["b"], se)],
                                f"Dependent variable Delta {y}; {fit['n']} observations.")))
    # bounds tests: PSS asymptotic and bootstrap
    from statsmodels.tsa.ardl import UECM
    o = 2 if trend else 1
    rho = float(fit["b"][o])
    bt = _boot_bounds(Y, X, fit, k, B, rng)
    try:
        uecm = UECM(pd.Series(Y), lags=p, exog=pd.DataFrame(X, columns=x), order={v: max(q[j], 1) for j, v in enumerate(x)}, trend="ct" if trend else "c").fit()
        pss = uecm.bounds_test(case=5 if trend else 3)
        pss_F = pss.crit_vals.loc[5.0] if 5.0 in pss.crit_vals.index else None
    except Exception:
        pss_F = None
    rows = []
    for lab, (st, cv, pv) in bt.items():
        rows.append([lab, f(st, 3), f(cv[0], 3), f(cv[1], 3), f(cv[2], 3), f(pv, 4), "reject" if pv < 0.05 else "do not reject"])
    note = (f"McNown, Goh and Sam (2018) bootstrap: each null is imposed, y is regenerated recursively from the restricted model with resampled residuals "
            f"and the regressors held fixed, and the unrestricted model is re-estimated ({B} replications). Cointegration needs all three rejections; "
            "the third (lagged regressors) rules out the degenerate case where only the dependent variable reverts.")
    if pss_F is not None:
        note += f" Pesaran-Shin-Smith asymptotic 5% bounds for the F test: I(0) {f(float(pss_F.iloc[0]), 3)}, I(1) {f(float(pss_F.iloc[1]), 3)}."
    tabs.append(W.step(3, table("Bounds tests with bootstrap critical values", ["Test", "Statistic", "1%", "5%", "10%", "Bootstrap p-value", "At 5%"], rows, note)))
    th, ths = _long_run(fit, k)
    half = np.log(0.5) / np.log(1 + rho) if -1 < rho < 0 else None
    lr = [[v, f(th[j], 4), f(ths[j], 4), f(th[j] / ths[j], 3), f(2 * stats.norm.sf(abs(th[j] / ths[j])), 4)] for j, v in enumerate(x)]
    lr.append(["Speed of adjustment (coefficient on y(t-1))", f(rho, 4), f(se[o], 4), f(rho / se[o], 3), None])
    tabs.append(W.step(3, table("Long-run coefficients and speed of adjustment", ["Variable", "Long-run coefficient", "Std. err. (delta method)", "z", "p-value"], lr,
                                f"Half-life of a deviation from the long run: {f(half, 1) if half else 'not defined'} periods.")))
    # dynamic simulation
    j = x.index(shock)
    size = float(spec.get("size") or np.std(np.diff(X[:, j]), ddof=1))      # default: one standard deviation of its change
    sims_ = _dynsim(Y, X, fit, j, size, H, 500, rng)
    m_, lo_, hi_ = sims_.mean(0), np.percentile(sims_, 2.5, 0), np.percentile(sims_, 97.5, 0)
    show = [h for h in (0, 4, 5, 6, 8, 12, 20, 30, H - 1) if h < H]
    tabs.append(W.step(3, table(f"Dynamic simulation: permanent change of {f(size, 4)} in {shock} at period 5", ["Period", f"Change in {y}", "95% low", "95% high"],
                                [[h_, f(m_[h_], 4), f(lo_[h_], 4), f(hi_[h_], 4)] for h_ in show],
                                f"Jordan and Philips (2018): 500 coefficient draws from their estimated distribution; other regressors held at their last values. "
                                f"The long-run effect implied by the point estimates is {f(th[j] * size, 4)}.")))
    charts.append(chart(f"Dynamic simulation: response of {y} to a permanent change in {shock}", list(range(H)), [("mean", m_), ("long-run target", np.where(np.arange(H) >= 5, th[j] * size, 0.0))],
                        "period", y, band=(lo_, hi_)))
    # step 4 diagnostics
    import statsmodels.api as sm
    ols_ = sm.OLS(fit["D"], fit["Z"]).fit()
    bg = acorr_breusch_godfrey(ols_, nlags=4)
    bp = het_breuschpagan(ols_.resid, fit["Z"])
    fv = ols_.fittedvalues
    Zr = np.column_stack([fit["Z"], fv ** 2, fv ** 3])
    rr = sm.OLS(fit["D"], Zr).fit()
    Fr = float(((ols_.ssr - rr.ssr) / 2) / (rr.ssr / rr.df_resid))
    path, up, cross = W.cusum(fit["D"], fit["Z"])
    dg = [test_row("Breusch-Godfrey LM, 4 lags", float(bg[0]), float(bg[1]), "H0: no serial correlation"),
          test_row("Breusch-Pagan", float(bp[0]), float(bp[1]), "H0: homoskedastic errors"),
          test_row("Ramsey RESET (squares and cubes)", Fr, float(stats.f.sf(Fr, 2, rr.df_resid)), "H0: correct functional form", dist="F", df=(2, int(rr.df_resid))),
          test_row("Jarque-Bera", *stats.jarque_bera(ols_.resid)[:2], "H0: normal errors"),
          ["CUSUM of recursive residuals", "crosses the 5% bounds" if cross else "stays inside the 5% bounds", None, "Brown, Durbin and Evans (1975); parameter stability"]]
    tabs.append(W.step(4, tests_table(dg, "Diagnostics of the error-correction model")))
    lab_c = labels[len(labels) - len(path):]
    charts.append(chart("CUSUM of recursive residuals with 5% bounds", lab_c, [("CUSUM", path), ("upper bound", up), ("lower bound", -up)], "", ""))
    # step 5 robustness
    rb = []
    def add(lab, Yr, Xr, pp, qq, tr):
        st_ = max(pp, max(qq) if qq else 0) + 1
        fr = _uecm_fit(Yr, Xr, pp, qq, st_, tr)
        Fo, to, Fx = _bounds_stats(fr, k)
        lr_ = _long_run(fr, k)[0]
        rb.append([lab, f"ARDL({pp}, " + ", ".join(map(str, qq)) + ")", fr["n"], f(Fo, 3), f(to, 3), f(Fx, 3)] + [f(v, 4) for v in lr_] + [f(fr["b"][2 if tr else 1], 4)])
    add("Baseline", Y, X, p, q, trend)
    p2, q2, _ = _ardl_select(Y, X, pmax, qmax, "aic" if ic == "bic" else "bic", trend)
    add(f"Lags by {'AIC' if ic == 'bic' else 'BIC'}", Y, X, p2, q2, trend)
    add("One lag more of everything", Y, X, p + 1, [v + 1 for v in q], trend)
    add("With a linear trend" if not trend else "Without a trend", Y, X, p, q, not trend)
    h = T // 2
    add(f"Second half ({labels[h]} to {labels[-1]})", Y[h:], X[h:], p, q, trend)
    add(f"First half ({labels[0]} to {labels[h - 1]})", Y[:h], X[:h], p, q, trend)
    tabs.append(W.step(5, table("Robustness: bounds statistics and long-run coefficients", ["Specification", "Model", "Obs.", "F (levels)", "t (y lag)", "F (x lags)"] + [f"Long run: {v}" for v in x] + ["Speed"], rb,
                                "Compare the statistics with the bootstrap critical values of the baseline in step 3; the bootstrap is not repeated for each row.")))
    summary = [stat("Observations", fit["n"]), stat("Model", spec_txt)] + [stat(k_, v_[0], 3) for k_, v_ in bt.items()] + \
              [stat("Speed of adjustment", rho, 4)] + [stat(f"Long run: {v}", float(th[j_]), 4) for j_, v in enumerate(x)]
    notes = ["Workflow: unit roots with an I(2) check, lag selection, the unrestricted ECM, bounds tests with bootstrap critical values for all three nulls, "
             "long-run coefficients, a dynamic simulation of a permanent change in a regressor, diagnostics with CUSUM, and robustness to lags, trend and sample.",
             "References: Pesaran, Shin and Smith (2001), Journal of Applied Econometrics 16; McNown, Goh and Sam (2018), Applied Economics 50; Jordan and Philips (2018), Stata Journal 18."]
    return result("ardl_boot", f"Bootstrap ARDL workflow: {y}", fit["n"], summary, tabs, charts, notes)


# ================================================================================================ panel NARDL (pooled mean group)
def _panel_frame(df, spec, cols):
    from .panel import _panel
    return _panel(df, spec, cols)


def _partial_sums(d, v):
    dv = d.groupby("_u")[v].diff().fillna(0.0)
    pos = dv.clip(lower=0).groupby(d["_u"]).cumsum()
    neg = dv.clip(upper=0).groupby(d["_u"]).cumsum()
    return pos.to_numpy(), neg.to_numpy()


def _units_given_theta(dd, y, x, theta):
    """Per unit, given the pooled long run theta: OLS of Delta y on [ec(t-1), 1, Delta x] -> phi_i, short-run gamma_i, residuals."""
    from . import _panel_core as PC
    U = PC._ec_data(dd, "_u", "_tt", y, x)
    out = []
    for u, dy, yl, Xl, Wm in U:
        ec = yl - Xl @ theta
        Z = np.column_stack([ec, Wm])
        b, e = _ols(dy, Z)
        n, m = Z.shape
        s2 = e @ e / (n - m)
        se = np.sqrt(np.diag(s2 * np.linalg.pinv(Z.T @ Z)))
        out.append(dict(u=u, phi=b[0], phi_t=b[0] / se[0], sr=b[2:], e=e, n=n))
    return out


def _mg_diff(A, i, j):
    dlt = A[:, i] - A[:, j]
    m, s = dlt.mean(), dlt.std(ddof=1) / np.sqrt(len(dlt))
    return float(m), float(s), float((m / s) ** 2)


def _multiplier(phi, theta, gamma, H):
    """Cumulative response of y to a permanent unit change in one regressor in an ARDL(1,1) ECM."""
    yv = np.zeros(H + 1)
    yv[0] = gamma
    for h in range(1, H + 1):
        yv[h] = yv[h - 1] + phi * (yv[h - 1] - theta)
    return yv


def panel_nardl(df, spec):
    from . import _panel_core as PC, _panel_tests as PT
    y = need(spec, "y", "dependent variable")
    xa = need(spec, "x", "asymmetric regressor")
    ctrl = as_list(spec.get("controls"))
    distinct([y], [xa], ctrl)
    d, unit, time, N, T = _panel_frame(df, spec, [y, xa] + ctrl)
    if T < 12:
        raise OESError("Panel NARDL needs at least 12 periods per unit.")
    H = int_option(spec, "horizon", 10, 2, 40, "Multiplier horizon")
    d[xa + "_pos"], d[xa + "_neg"] = _partial_sums(d, xa)
    pos, neg = xa + "_pos", xa + "_neg"
    xs = [pos, neg] + ctrl
    dd = d.assign(_tt=d["_ti"])
    tabs, charts = [], []
    # step 1: pre-tests
    names = [y, xa] + ctrl
    lab_t = sorted(d[time].astype(str).unique())
    tabs.append(W.step(1, W.descriptives(d, names, None)))
    rows = []
    for v in names:
        wide = d.pivot(index="_ti", columns="_u", values=v).to_numpy(float)
        lv, df1 = PT._cips(wide, 1), PT._cips(np.diff(wide, axis=0), 1)
        rows.append([v, lv["stat"] if lv else None, lv["p"] if lv else None, df1["stat"] if df1 else None, df1["p"] if df1 else None])
    tabs.append(W.step(1, table("Panel unit-root tests (Pesaran CIPS, intercept, 1 lag)", ["Variable", "CIPS level", "p-value", "CIPS first difference", "p-value"], rows,
                                "H0: every unit has a unit root. The panel ARDL needs variables that are I(0) or I(1), not I(2). With short panels the p-values are approximate.")))
    from .panel import _long_panel_tests
    tabs.append(W.step(1, tests_table(_long_panel_tests(d, unit, y, [xa] + ctrl), "Cross-sectional dependence and slope heterogeneity",
                                      "Strong cross-sectional dependence would bias PMG; step 5 adds a CS-ARDL check.")))
    # step 2: specification
    res = {m: PC.ardl_ec(dd, "_u", "_tt", y, xs, method=m) for m in ("pmg", "mg", "dfe")}
    sym = PC.ardl_ec(dd, "_u", "_tt", y, [xa] + ctrl, method="pmg")
    Hs, kh, ph = PC.hausman(res["pmg"]["theta"], res["pmg"]["V"], res["mg"]["theta"], res["mg"]["V"])
    tabs.append(W.step(2, tests_table([test_row(f"Hausman PMG vs MG ({kh} df)", Hs, ph, "H0: the long run is the same in every unit, so PMG is consistent and efficient")],
                                      "Pooling the long run",
                                      f"Panel ARDL(1,1) in error-correction form on {N} units and {T} periods. A large p-value supports pooling the long run (PMG) over mean group (MG).")))
    # step 3: PMG estimates and asymmetry
    th, V = res["pmg"]["theta"], res["pmg"]["V"]
    se = np.sqrt(np.diag(V))
    lr = [[v, f(th[i], 4), f(se[i], 4), f(th[i] / se[i], 3), f(2 * stats.norm.sf(abs(th[i] / se[i])), 4)] for i, v in enumerate(xs)]
    tabs.append(W.step(3, table("PMG long-run coefficients", ["Variable", "Coef.", "Std. err.", "z", "p-value"], lr,
                                f"{pos} accumulates increases of {xa} and {neg} its decreases (Shin, Yu and Greenwood-Nimmo 2014), unit by unit.")))
    units = _units_given_theta(dd, y, xs, th)
    phis = np.array([u_["phi"] for u_ in units])
    SR = np.array([u_["sr"] for u_ in units])
    srow = [["Speed of adjustment (ec)", f(phis.mean(), 4), f(phis.std(ddof=1) / np.sqrt(len(phis)), 4)]]
    srow += [[f"Delta {v}", f(SR[:, i].mean(), 4), f(SR[:, i].std(ddof=1) / np.sqrt(len(SR)), 4)] for i, v in enumerate(xs)]
    tabs.append(W.step(3, table("Short run and speed of adjustment (mean group over units)", ["Coefficient", "Mean", "Std. err."], srow,
                                f"Unit-specific values given the pooled long run; {int((phis < 0).sum())} of {len(phis)} units adjust towards the long run (negative ec).")))
    R = np.zeros(len(xs))
    R[0], R[1] = 1, -1
    dlr = float(R @ th)
    Wlr = float(dlr ** 2 / (R @ V @ R))
    msr, ssr_, Wsr = _mg_diff(SR, 0, 1)
    tabs.append(W.step(3, tests_table([test_row(f"Long-run symmetry of {xa} (PMG)", Wlr, float(stats.chi2.sf(Wlr, 1)), f"H0: theta+ = theta-; difference {f(dlr, 4)}", dist="chi2", df=1),
                                       test_row(f"Short-run symmetry of {xa} (mean group)", Wsr, float(stats.chi2.sf(Wsr, 1)), f"H0: gamma+ = gamma-; difference {f(msr, 4)}", dist="chi2", df=1)],
                                      "Asymmetry tests")))
    pm = _multiplier(phis.mean(), th[0], SR[:, 0].mean(), H)
    nm = _multiplier(phis.mean(), th[1], SR[:, 1].mean(), H)
    tabs.append(W.step(3, table(f"Cumulative dynamic multipliers of a permanent one-unit change in {xa}", ["Horizon", "Increase", "Decrease", "Difference"],
                                [[h, f(pm[h], 4), f(nm[h], 4), f(pm[h] - nm[h], 4)] for h in sorted(set([0, 1, 2, 3, 5, H]))],
                                "Built from the mean speed of adjustment, the mean short-run coefficients and the pooled long run. The decrease column is the response "
                                f"to a unit fall, entered through {neg}; both converge to their long-run coefficients.")))
    charts.append(chart(f"Cumulative multipliers: {y} after a permanent unit change in {xa}", list(range(H + 1)), [("increase", pm), ("decrease", nm), ("difference", pm - nm)], "horizon", y))
    # step 4: diagnostics
    T_ = max(len(u_["e"]) for u_ in units)
    E = np.full((T_, len(units)), np.nan)
    for j, u_ in enumerate(units):
        E[T_ - len(u_["e"]):, j] = u_["e"]
    cd = PT._cd(E)
    dg = []
    if cd[0] is not None:
        dg.append(test_row("Pesaran CD on PMG residuals", cd[0], cd[1], f"H0: no cross-sectional dependence; mean |rho| = {f(cd[2], 3)}"))
    dg.append([f"Units with a negative and significant (t < -1.96) speed of adjustment", f"{int(sum(u_['phi_t'] < -1.96 for u_ in units))} of {len(units)}", None, "evidence of a long-run relation unit by unit"])
    dg.append(["Units with speed of adjustment below -2 (overshooting, unstable)", int((phis < -2).sum()), None, "should be zero"])
    lb = []
    for u_ in units:
        try:
            from statsmodels.stats.diagnostic import acorr_ljungbox
            lb.append(float(acorr_ljungbox(u_["e"], lags=[2], return_df=True)["lb_pvalue"].iloc[0]))
        except Exception:
            pass
    dg.append(["Units with residual autocorrelation (Ljung-Box(2) p < 0.05)", f"{int(sum(v < 0.05 for v in lb))} of {len(lb)}", None, "ARDL(1,1) may be too short for those units"])
    tabs.append(W.step(4, tests_table(dg, "Diagnostics")))
    # step 5: robustness
    rb = []
    def add(lab, r_, xs_):
        t_ = np.asarray(r_["theta"], float)
        V_ = np.asarray(r_["V"], float)
        if pos in xs_:
            i0, i1 = xs_.index(pos), xs_.index(neg)
            dd_ = t_[i0] - t_[i1]
            vv = V_[i0, i0] + V_[i1, i1] - 2 * V_[i0, i1]
            rb.append([lab, f(t_[i0], 4), f(t_[i1], 4), f(dd_ ** 2 / vv, 3) if vv > 0 else None, f(stats.chi2.sf(dd_ ** 2 / vv, 1), 4) if vv > 0 else None, f(float(r_["phi"]["coef"].iloc[0]), 4)])
        else:
            rb.append([lab, f(t_[0], 4), f(t_[0], 4), None, None, f(float(r_["phi"]["coef"].iloc[0]), 4)])
    add("PMG (baseline)", res["pmg"], xs)
    add("Mean group", res["mg"], xs)
    add("Dynamic fixed effects", res["dfe"], xs)
    add(f"PMG, symmetric {xa}", sym, [xa] + ctrl)
    if ctrl:
        add(f"PMG without {', '.join(ctrl)}", PC.ardl_ec(dd, "_u", "_tt", y, [pos, neg], method="pmg"), [pos, neg])
    try:
        cs = PC.cs_ardl(dd, "_u", "_tt", y, xs)
        tcs = cs["long_run"]["coef"].to_numpy()
        rb.append(["CS-ARDL (mean group, cross-sectional averages)", f(tcs[0], 4), f(tcs[1], 4), None, None, f(float(cs["phi"]["coef"].iloc[0]), 4)])
    except Exception:
        pass
    tabs.append(W.step(5, table(f"Robustness: long-run effects of increases and decreases in {xa}", ["Estimator", "theta+ (increase)", "theta- (decrease)", "Symmetry Wald", "p-value", "Speed of adjustment"], rb,
                                "MG and CS-ARDL let every unit have its own long run; DFE pools everything but the intercepts.")))
    summary = [stat("Units", N), stat("Periods", T), stat("theta+ (PMG)", float(th[0]), 4), stat("theta- (PMG)", float(th[1]), 4),
               stat("Long-run symmetry p-value", float(stats.chi2.sf(Wlr, 1)), 4), stat("Speed of adjustment", float(phis.mean()), 4), stat("Hausman p-value", ph, 4)]
    notes = ["Workflow: panel unit-root, cross-sectional dependence and slope tests, the Hausman choice between PMG and MG, PMG estimates of the asymmetric long run, "
             "mean-group short run, asymmetry tests and cumulative multipliers, residual and unit-level diagnostics, and robustness across MG, DFE, symmetric PMG and CS-ARDL.",
             "References: Pesaran, Shin and Smith (1999), JASA 94; Shin, Yu and Greenwood-Nimmo (2014), Festschrift in Honor of Peter Schmidt; Chudik et al. (2016)."]
    return result("panel_nardl", f"Panel NARDL workflow (PMG): {y}", len(d), summary, tabs, charts, notes)


# ================================================================================================ panel smooth transition regression
def _demean(A, u):
    A = np.asarray(A, float)
    out = A - pd.DataFrame(A).groupby(u).transform("mean").to_numpy().reshape(A.shape)
    return out


def _logistic(q, gamma, c, sq):
    z = np.clip(-gamma / sq * (q - c), -500, 500)
    return 1.0 / (1.0 + np.exp(z))


def _pstr_ssr(Y, X, q, u, gamma, c, sq):
    g = _logistic(q, gamma, c, sq)
    Z = _demean(np.column_stack([X, X * g[:, None]]), u)
    b, e = _ols(_demean(Y, u), Z)                    # within transformation of both sides
    return float(e @ e), b, e, Z, g


def _cluster_V(Z, e, u):
    ZtZi = np.linalg.pinv(Z.T @ Z)
    meat = np.zeros((Z.shape[1], Z.shape[1]))
    for g_ in np.unique(u):
        s = Z[u == g_].T @ e[u == g_]
        meat += np.outer(s, s)
    G, n, k = len(np.unique(u)), len(e), Z.shape[1]
    return ZtZi @ meat @ ZtZi * G / (G - 1) * (n - 1) / (n - k)


def _pstr_lm(Yd, Xd_base, Xaux, u, N):
    """González, Teräsvirta and van Dijk (2005) LM tests: Yd and the regressors are within-transformed. Returns LM (chi2), LM_F and a cluster-robust Wald.

    LM_F follows the published definition, [(SSR0 - SSR1)/mK] / [SSR0/(TN - N - df)], with the restricted SSR0 in the
    denominator (González et al. 2005; Colletaz and Hurlin 2006; the R package PSTR). It is the LM statistic rescaled,
    not the textbook nested-regression F, so it is slightly smaller than that F when the alternative fits better."""
    b0, e0 = _ols(Yd, Xd_base)
    Z = np.column_stack([Xd_base, Xaux])
    b1, e1 = _ols(Yd, Z)
    k = Xaux.shape[1]
    TN = len(Yd)
    ssr0, ssr1 = e0 @ e0, e1 @ e1
    LM = TN * (ssr0 - ssr1) / ssr0
    LMF = ((ssr0 - ssr1) / k) / (ssr0 / (TN - N - Z.shape[1]))
    V = _cluster_V(Z, e1, u)
    idx = list(range(Xd_base.shape[1], Z.shape[1]))
    bb = b1[idx]
    Wc = float(bb @ np.linalg.pinv(V[np.ix_(idx, idx)]) @ bb)
    return float(LM), float(stats.chi2.sf(LM, k)), float(LMF), float(stats.f.sf(LMF, k, TN - N - Z.shape[1])), Wc, float(stats.chi2.sf(Wc, k)), k


def _pstr_fit(Y, X, q, u, sq, grid_g=20, grid_c=30, trim=0.1):
    from scipy.optimize import minimize
    qs = np.quantile(q, np.linspace(trim, 1 - trim, grid_c))
    gs = np.exp(np.linspace(np.log(0.5), np.log(200), grid_g))
    best = None
    for gm in gs:
        for cc in qs:
            s_ = _pstr_ssr(Y, X, q, u, gm, cc, sq)[0]
            if best is None or s_ < best[0]:
                best = (s_, gm, cc)
    lo_c, hi_c = np.quantile(q, trim), np.quantile(q, 1 - trim)

    def obj(v):
        gm, cc = np.exp(min(v[0], np.log(500))), min(max(v[1], lo_c), hi_c)
        return _pstr_ssr(Y, X, q, u, gm, cc, sq)[0]
    r = minimize(obj, [np.log(best[1]), best[2]], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-10, maxiter=2000))
    gm, cc = float(np.exp(min(r.x[0], np.log(500)))), float(min(max(r.x[1], lo_c), hi_c))
    ssr, b, e, Z, g = _pstr_ssr(Y, X, q, u, gm, cc, sq)
    return dict(gamma=gm, c=cc, b=b, e=e, Z=Z, g=g, ssr=ssr, V=_cluster_V(Z, e, u))


def pstr(df, spec):
    from . import _panel_tests as PT
    y = need(spec, "y", "dependent variable")
    x = as_list(need(spec, "x", "regressors"))
    qv = need(spec, "transition", "transition variable")
    alt = [v for v in as_list(spec.get("alt_transition")) if v != qv]
    extra = [v for v in [qv] + alt if v not in [y] + x]
    distinct([y], x)
    d, unit, time, N, T = _panel_frame(df, spec, [y] + x + extra)
    u = d["_u"].to_numpy()
    Y = d[y].to_numpy(float)
    X = d[x].to_numpy(float)
    q = d[qv].to_numpy(float)
    sq = float(np.std(q, ddof=1))
    k = len(x)
    tabs, charts = [], []
    # step 1
    tabs.append(W.step(1, W.descriptives(d, [y] + x + extra, None)))
    from .panel import _long_panel_tests
    tabs.append(W.step(1, tests_table(_long_panel_tests(d, unit, y, x), "Cross-sectional dependence and slope heterogeneity",
                                      "Slope heterogeneity is what a PSTR model makes systematic: slopes that change with an observed variable.")))
    # step 2: linearity tests for each candidate transition variable, then number of regimes
    Yd = _demean(Y, u)
    Xd = _demean(X, u)
    lin = []
    best = (None, 2.0)
    for v in [qv] + alt:
        qq = d[v].to_numpy(float)
        Xa = _demean(np.column_stack([X * qq[:, None], X * qq[:, None] ** 2, X * qq[:, None] ** 3]), u)
        Xa1 = _demean(X * qq[:, None], u)
        LM, pLM, LMF, pF, Wc, pW, kk = _pstr_lm(Yd, Xd, Xa1, u, N)
        lin.append([f"{v}: first-order (m = 1)", f(LM, 3), f(pLM, 4), f(LMF, 3), f(pF, 4), f(Wc, 3), f(pW, 4)])
        LM3, pLM3, LMF3, pF3, Wc3, pW3, _ = _pstr_lm(Yd, Xd, Xa, u, N)
        lin.append([f"{v}: third-order", f(LM3, 3), f(pLM3, 4), f(LMF3, 3), f(pF3, 4), f(Wc3, 3), f(pW3, 4)])
        if v == qv:
            p_main = pF
    tabs.append(W.step(2, table("Linearity (homogeneity) tests", ["Transition variable and test", "LM (chi2)", "p-value", "LM_F", "p-value", "Cluster-robust Wald", "p-value"], lin,
                                "H0: linear fixed-effects model. González, Teräsvirta and van Dijk (2005): the within residuals are regressed on the regressors interacted with "
                                "powers of the candidate transition variable. The cluster-robust Wald guards against heteroskedasticity and serial correlation within units. "
                                "The transition variable with the strongest rejection is the natural choice.")))
    # step 3: estimation
    fit = _pstr_fit(Y, X, q, u, sq)
    se = np.sqrt(np.diag(fit["V"]))
    rows = []
    for i, v in enumerate(x):
        rows.append([f"{v}: beta0 (regime g = 0)", f(fit["b"][i], 4), f(se[i], 4), f(fit["b"][i] / se[i], 3), f(2 * stats.norm.sf(abs(fit["b"][i] / se[i])), 4)])
    for i, v in enumerate(x):
        j = k + i
        rows.append([f"{v}: beta1 (change at g = 1)", f(fit["b"][j], 4), f(se[j], 4), f(fit["b"][j] / se[j], 3), f(2 * stats.norm.sf(abs(fit["b"][j] / se[j])), 4)])
    rows += [["gamma (slope, scaled by the s.d. of the transition variable)", f(fit["gamma"], 4), None, None, None], [f"c (location, in units of {qv})", f(fit["c"], 4), None, None, None]]
    lin_ssr = float(_ols(Yd, Xd)[1] @ _ols(Yd, Xd)[1])
    tabs.append(W.step(3, table(f"Panel smooth transition regression, transition variable {qv}", ["Parameter", "Estimate", "Cluster s.e.", "z", "p-value"], rows,
                                f"y_it = mu_i + beta0' x_it + beta1' x_it g(q_it; gamma, c) + u_it with a logistic g (one transition). Nonlinear least squares after the "
                                f"within transformation, by grid search then Nelder-Mead; standard errors are clustered by unit and condition on gamma and c. "
                                f"Residual sum of squares {f(fit['ssr'], 4)} against {f(lin_ssr, 4)} for the linear fixed-effects model; "
                                f"{f(100 * (fit['g'] > 0.5).mean(), 1)}% of observations have g above 0.5.")))
    me_rows = []
    qq_ = np.quantile(q, [0.05, 0.25, 0.5, 0.75, 0.95])
    for qv_ in qq_:
        gq = float(_logistic(np.array([qv_]), fit["gamma"], fit["c"], sq)[0])
        r_ = [f"{f(qv_, 3)} (g = {f(gq, 3)})"]
        for i in range(k):
            gvec = np.zeros(2 * k)
            gvec[i], gvec[k + i] = 1, gq
            me = float(gvec @ fit["b"])
            s_ = float(np.sqrt(gvec @ fit["V"] @ gvec))
            r_ += [f(me, 4), f(s_, 4)]
        me_rows.append(r_)
    tabs.append(W.step(3, table(f"Marginal effects at quantiles of {qv} (5th, 25th, 50th, 75th, 95th)", [qv] + sum([[f"Effect of {v}", "s.e."] for v in x], []), me_rows,
                                "The effect of each regressor is beta0 + beta1 g(q); standard errors by the delta method, holding gamma and c fixed.")))
    qg = np.linspace(np.quantile(q, 0.01), np.quantile(q, 0.99), 60)
    gg = _logistic(qg, fit["gamma"], fit["c"], sq)
    charts.append(chart(f"Estimated transition function g({qv})", list(np.round(qg, 3)), [("g", gg)], qv, "g"))
    charts.append(chart(f"Marginal effects along {qv}", list(np.round(qg, 3)), [(f"effect of {v}", fit["b"][i] + fit["b"][k + i] * gg) for i, v in enumerate(x)], qv, "effect"))
    # step 4: diagnostics: no remaining nonlinearity, parameter constancy, residual CD
    Zg = fit["Z"]
    Xa_r = _demean(np.column_stack([X * fit["g"][:, None] * q[:, None]]), u)
    LMr = _pstr_lm(Yd, Zg, Xa_r, u, N)
    tt = d["_ti"].to_numpy(float) / max(1, T - 1)
    Xa_t = _demean(np.column_stack([X * tt[:, None], (X * fit["g"][:, None]) * tt[:, None]]), u)
    LMt = _pstr_lm(Yd, Zg, Xa_t, u, N)
    wide = pd.DataFrame({"u": u, "t": d["_ti"].values, "e": fit["e"]}).pivot(index="t", columns="u", values="e").to_numpy(float)
    cd = PT._cd(wide)
    dg = [test_row("No remaining nonlinearity (LM_F, second transition)", LMr[2], LMr[3], "H0: one transition is enough", dist="F"),
          test_row("No remaining nonlinearity (cluster-robust Wald)", LMr[4], LMr[5], "same H0, robust to within-unit correlation", dist="chi2", df=LMr[6]),
          test_row("Parameter constancy over time (LM_F)", LMt[2], LMt[3], "H0: the coefficients do not drift with time", dist="F"),
          test_row("Parameter constancy over time (cluster-robust Wald)", LMt[4], LMt[5], "same H0", dist="chi2", df=LMt[6])]
    if cd[0] is not None:
        dg.append(test_row("Pesaran CD on residuals", cd[0], cd[1], f"H0: no cross-sectional dependence; mean |rho| = {f(cd[2], 3)}"))
    tabs.append(W.step(4, tests_table(dg, "Misspecification tests of the PSTR model (Eitrheim-Teräsvirta type, as in González et al. 2005)")))
    # step 5: robustness
    rb = []
    bfe, efe = _ols(Yd, Xd)
    Vfe = _cluster_V(Xd, efe, u)
    rb.append(["Linear fixed effects"] + sum([[f(bfe[i], 4), f(bfe[i], 4)] for i in range(k)], []) + [None, None, f(float(efe @ efe), 4)])
    rb.append([f"PSTR on {qv} (baseline)"] + sum([[f(fit["b"][i], 4), f(fit["b"][i] + fit["b"][k + i], 4)] for i in range(k)], []) + [f(fit["gamma"], 3), f(fit["c"], 3), f(fit["ssr"], 4)])
    # panel threshold limit (gamma large): Hansen (1999) PTR
    best_c = None
    for cc in np.quantile(q, np.linspace(0.1, 0.9, 60)):
        s_ = _pstr_ssr(Y, X, q, u, 1e4, cc, sq)
        if best_c is None or s_[0] < best_c[0]:
            best_c = (s_[0], cc, s_[1])
    rb.append([f"Panel threshold regression on {qv} (Hansen 1999; gamma very large)"] + sum([[f(best_c[2][i], 4), f(best_c[2][i] + best_c[2][k + i], 4)] for i in range(k)], []) +
              ["very large", f(best_c[1], 3), f(best_c[0], 4)])
    for v in alt:
        qq = d[v].to_numpy(float)
        fa = _pstr_fit(Y, X, qq, u, float(np.std(qq, ddof=1)), grid_g=12, grid_c=20)
        rb.append([f"PSTR on {v}"] + sum([[f(fa["b"][i], 4), f(fa["b"][i] + fa["b"][k + i], 4)] for i in range(k)], []) + [f(fa["gamma"], 3), f(fa["c"], 3), f(fa["ssr"], 4)])
    h = int(np.median(d["_ti"]))
    for lab, msk in ((f"Periods up to the median year", d["_ti"].to_numpy() <= h), (f"Periods after the median year", d["_ti"].to_numpy() > h)):
        try:
            fs = _pstr_fit(Y[msk], X[msk], q[msk], u[msk], sq, grid_g=12, grid_c=20)
            rb.append([lab] + sum([[f(fs["b"][i], 4), f(fs["b"][i] + fs["b"][k + i], 4)] for i in range(k)], []) + [f(fs["gamma"], 3), f(fs["c"], 3), f(fs["ssr"], 4)])
        except Exception:
            pass
    tabs.append(W.step(5, table("Robustness: effects in the two extreme regimes", ["Specification"] + sum([[f"{v}: g = 0", f"{v}: g = 1"] for v in x], []) + ["gamma", "c", "SSR"], rb,
                                "For each regressor the first column is the effect when g = 0 (beta0) and the second when g = 1 (beta0 + beta1). "
                                "A very large gamma turns the smooth transition into Hansen's (1999) sharp threshold.")))
    summary = [stat("Units", N), stat("Periods", T), stat("Transition variable", qv), stat("Linearity LM_F p-value", p_main, 4),
               stat("gamma", fit["gamma"], 4), stat("c", fit["c"], 4)]
    notes = ["Workflow: descriptives, cross-sectional dependence and slope heterogeneity, linearity tests for each candidate transition variable, "
             "the PSTR estimates and marginal effects, tests of remaining nonlinearity and parameter constancy, and robustness against linear fixed effects, "
             "a sharp panel threshold, other transition variables and subperiods.",
             "References: González, Teräsvirta and van Dijk (2005), SSE/EFI Working Paper 604 (and Colletaz and Hurlin 2006); Hansen (1999), Journal of Econometrics 93."]
    return result("pstr", f"Panel smooth transition regression workflow: {y}", len(d), summary, tabs, charts, notes)
