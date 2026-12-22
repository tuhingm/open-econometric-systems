"""Ten time-series paper workflows: identification of SVARs, volatility, and core macro relations."""
import numpy as np
import pandas as pd
from scipy import optimize, stats

from .core import OESError, chart, coef_table, f, float_option, int_option, stat, table, test_row, tests_table
from .wf_core import descriptives, ma_coefs, stability_row, unit_root_table, var_fit, var_lag_table, var_simulate
from .wf_kit import F, Fit, add_const, boot_se, data, paper, pz, register, robust_table

MODELS = []
TS = "Time series"
TIME = F("time", "Time / date column", required=False)


def _series(df, s, keys, min_n=60):
    return data(df, s, keys, keep=("time",), time="time", min_n=min_n)


def _resid_tests(U, names, lags=8):
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    rows = []
    for j, nm in enumerate(names):
        u = U[:, j]
        lb = acorr_ljungbox(u, lags=[lags])
        jb = stats.jarque_bera(u)
        ar = het_arch(u, nlags=4)
        rows += [test_row(f"{nm}: Ljung-Box Q({lags})", lb["lb_stat"].iloc[0], lb["lb_pvalue"].iloc[0], "H0: no autocorrelation"),
                 test_row(f"{nm}: Jarque-Bera", jb.statistic, jb.pvalue, "H0: normal"),
                 test_row(f"{nm}: ARCH(4)", ar[0], ar[1], "H0: no ARCH")]
    return rows


def _irf_setup(df, s, min_n=80):
    d = _series(df, s, ["vars"], min_n)
    names = list(s["vars"])
    if len(names) < 2:
        raise OESError("Choose at least two variables.")
    Y = d[names].to_numpy(float)
    maxl = int_option(s, "max_lags", 8, 1, 24, "Maximum lag")
    tab, p, _ = var_lag_table(Y, maxl)
    if s.get("lags") not in (None, ""):
        p = int_option(s, "lags", p, 1, 24, "Lags")
    H = int_option(s, "horizon", 16, 1, 60, "Horizon")
    return d, names, Y, p, H, tab


VARF = [F("vars", "Variables", "cols"), TIME, F("lags", "VAR lags (blank = AIC)", "num"), F("max_lags", "Maximum lag", "num", 8),
        F("horizon", "Horizon", "num", 16), F("boot", "Bootstrap replications", "num", 199)]


def _irf_tables(names, irf, lo, hi, shocks, title):
    n = len(names)
    hs = [h for h in (0, 1, 2, 4, 8, 12, 16, 24) if h < len(irf)]
    out, charts = [], []
    for j, sh in enumerate(shocks):
        rows = [[h] + sum([[f(irf[h, i, j], 4), f"[{lo[h,i,j]:.3f}, {hi[h,i,j]:.3f}]"] for i in range(n)], []) for h in hs]
        out.append(table(f"{title}: {sh}", ["Horizon"] + sum([[v, "90% band"] for v in names], []), rows))
        charts.append(chart(f"Responses of {names[j]} to {sh}", list(range(len(irf))), [(names[j], irf[:, j, j])], "Horizon", "Response", band=(lo[:, j, j], hi[:, j, j])))
    return out, charts


def _svar_boot(Y, p, H, identify, Bref, reps, seed=0):
    """Recursive-design residual bootstrap of structural impulse responses; columns are matched to the point estimate."""
    Bc, A, U, _ = var_fit(Y, p)
    rng = np.random.default_rng(seed)
    out = []
    ref = Bref / np.linalg.norm(Bref, axis=0)
    for _ in range(reps):
        E = U[rng.integers(0, len(U), len(U))]
        E = E - E.mean(0)
        Ys = var_simulate(Y, Bc, p, E)
        _, As, Us, _ = var_fit(Ys, p)
        try:
            B = identify(Us)
        except (np.linalg.LinAlgError, OESError, ValueError):
            continue
        C = ref.T @ (B / np.linalg.norm(B, axis=0))
        rows, cols = optimize.linear_sum_assignment(-np.abs(C))
        order = cols[np.argsort(rows)]
        B = B[:, order] * np.sign(C[np.arange(len(order)), order])
        out.append(ma_coefs(As, H) @ B)
    if len(out) < reps // 2:
        raise OESError("Identification failed in most bootstrap draws.")
    out = np.array(out)
    return np.quantile(out, 0.05, 0), np.quantile(out, 0.95, 0)


def _normalise(B):
    """Order and sign the shocks so each has its largest (standardised) positive effect on one variable."""
    sc = B / np.linalg.norm(B, axis=1, keepdims=True)
    rows, cols = optimize.linear_sum_assignment(-np.abs(sc))
    B = B[:, cols[np.argsort(rows)]]
    return B * np.sign(np.diag(B))


def _chol(U):
    return np.linalg.cholesky(U.T @ U / len(U))


# ------------------------------------------------------------------ 11. heteroskedasticity-identified SVAR
def _rigobon(U, regime):
    S1 = U[regime == 0].T @ U[regime == 0] / (regime == 0).sum()
    S2 = U[regime == 1].T @ U[regime == 1] / (regime == 1).sum()
    L = np.linalg.cholesky(S1)
    Li = np.linalg.inv(L)
    lam, Q = np.linalg.eigh(Li @ S2 @ Li.T)
    B = L @ Q
    sc = B / np.linalg.norm(B, axis=1, keepdims=True)
    rows, cols = optimize.linear_sum_assignment(-np.abs(sc))
    order = cols[np.argsort(rows)]
    B, lam = B[:, order], lam[order]
    return B * np.sign(np.diag(B)), lam


def _boxm(U, regime):
    k = U.shape[1]
    n = np.array([(regime == r).sum() for r in (0, 1)])
    S = [np.cov(U[regime == r].T) for r in (0, 1)]
    Sp = ((n[0] - 1) * S[0] + (n[1] - 1) * S[1]) / (n.sum() - 2)
    M = (n.sum() - 2) * np.linalg.slogdet(Sp)[1] - sum((n[r] - 1) * np.linalg.slogdet(S[r])[1] for r in (0, 1))
    c = (2 * k * k + 3 * k - 1) / (6 * (k + 1)) * (sum(1 / (n - 1)) - 1 / (n.sum() - 2))
    x = M * (1 - c)
    return float(x), float(stats.chi2.sf(x, k * (k + 1) / 2))


@register(MODELS, "svar_het", TS, "SVAR identified through heteroskedasticity (Rigobon; Lanne-Lutkepohl)",
          VARF + [F("regime", "High-volatility dummy (0/1)")])
def svar_het(df, s):
    d, names, Y, p, H, lagtab = _irf_setup(df, dict(s, vars=s["vars"]))
    d = _series(df, s, ["vars", "regime"], 80)
    reg = d[s["regime"]].to_numpy(int)
    if set(np.unique(reg)) != {0, 1}:
        raise OESError("The regime column must be a 0/1 dummy with both values.")
    reps = int_option(s, "boot", 199, 20, 999, "Replications")
    Bc, A, U, _ = var_fit(Y, p)
    r = reg[p:]
    B, lam = _rigobon(U, r)
    irf = ma_coefs(A, H) @ B

    def ident(Us, rr=r):
        return _rigobon(Us, rr)[0]

    lo, hi = _svar_boot(Y, p, H, ident, B, reps)
    ut, _ = unit_root_table(d, names)
    pre = [descriptives(d, names), ut]
    spec = [lagtab, tests_table([test_row("Box's M: equal covariance in the two regimes", *_boxm(U, r), "rejection is needed for identification")], "Is there a change in volatility?")]
    se_l = lam * np.sqrt(2 / (r == 0).sum() + 2 / (r == 1).sum())
    main = [table("Impact matrix B (one standard deviation shocks of the calm regime)", ["Variable"] + [f"Shock {i+1}" for i in range(len(names))],
                  [[v] + [f(x, 4) for x in B[i]] for i, v in enumerate(names)], "Shock i is labelled by the variable it moves most. The economic label is the researcher's to justify."),
            table("Relative shock variances in the volatile regime", ["Shock", "Variance ratio", "Std. err. (Gaussian)"], [[i + 1, f(l, 4), f(e, 4)] for i, (l, e) in enumerate(zip(lam, se_l))])]
    irfs, ch = _irf_tables(names, irf, lo, hi, [f"shock {i+1}" for i in range(len(names))], "Impulse responses")
    main += irfs
    n = len(names)
    gaps = [test_row(f"Variance ratios of shocks {i+1} and {j+1} differ", (lam[i] - lam[j]) / np.hypot(se_l[i], se_l[j]), pz(lam[i] - lam[j], np.hypot(se_l[i], se_l[j])),
                     "identification needs distinct ratios") for i in range(n) for j in range(i + 1, n)]
    diag = tests_table(gaps + [stability_row(A)] + _resid_tests(U, names), "Identification and residual diagnostics")

    def v(pp=p, rr=None, B0=None):
        def go():
            _, _, Uu, _ = var_fit(Y, pp)
            rg = reg[pp:] if rr is None else rr
            return _rigobon(Uu, rg)[0][1, 0], None
        return go

    vol = pd.Series(U[:, 0] ** 2).rolling(12, min_periods=1).mean()
    auto = (vol > vol.median()).to_numpy(int)
    rob = [("Baseline: impact of shock 1 on " + names[1], lambda: (B[1, 0], None)), (f"VAR({p+1})", v(p + 1)), (f"VAR({max(p-1,1)})", v(max(p - 1, 1))),
           ("Regimes from rolling residual variance", v(rr=auto)), ("Cholesky identification", lambda: (_chol(U)[1, 0], None))]
    return paper("svar_het", "SVAR through heteroskedasticity", len(U), [stat("Lags", p), stat(f"Impact of shock 1 on {names[1]}", B[1, 0]), stat("Smallest variance ratio", lam.min())],
                 pre, spec, main, diag, robust_table(rob), ch)


# ------------------------------------------------------------------ 12. non-Gaussian SVAR
def _ica(U, starts=8, seed=0, nu=None):
    """Independent-component SVAR: rotate the whitened residuals to maximize a Student-t pseudo likelihood."""
    n = U.shape[1]
    L = _chol(U)
    W = U @ np.linalg.inv(L).T
    nu = 5.0 if nu is None else nu

    def rot(a):
        S = np.zeros((n, n))
        S[np.triu_indices(n, 1)] = a
        S = S - S.T
        I = np.eye(n)
        return np.linalg.solve(I + S, I - S)

    def nll(a):
        E = W @ rot(a)
        return float(np.sum(np.log1p(E ** 2 / (nu - 2))) * (nu + 1) / 2) / len(U)

    rng = np.random.default_rng(seed)
    best = None
    for i in range(starts):
        a0 = np.zeros(n * (n - 1) // 2) if i == 0 else rng.normal(0, 1, n * (n - 1) // 2)
        res = optimize.minimize(nll, a0, method="BFGS")
        if best is None or res.fun < best.fun:
            best = res
    B = L @ rot(best.x)
    return _normalise(B)


@register(MODELS, "svar_ica", TS, "Non-Gaussian SVAR (independent component identification)", VARF)
def svar_ica(df, s):
    d, names, Y, p, H, lagtab = _irf_setup(df, s)
    reps = int_option(s, "boot", 199, 20, 999, "Replications")
    Bc, A, U, _ = var_fit(Y, p)
    B = _ica(U)
    irf = ma_coefs(A, H) @ B
    lo, hi = _svar_boot(Y, p, H, lambda Us: _ica(Us, starts=2), B, min(reps, 199))
    E = U @ np.linalg.inv(B).T
    ut, _ = unit_root_table(d, names)
    ng = []
    for j, nm in enumerate(names):
        jb = stats.jarque_bera(U[:, j])
        ng.append(test_row(f"{nm} residual: Jarque-Bera", jb.statistic, jb.pvalue, f"excess kurtosis {stats.kurtosis(U[:, j]):.2f}"))
    pre = [descriptives(d, names), ut]
    spec = [lagtab, tests_table(ng, "Non-Gaussianity needed for identification", "At most one structural shock may be Gaussian.")]
    main = [table("Impact matrix B", ["Variable"] + [f"Shock {i+1}" for i in range(len(names))], [[v] + [f(x, 4) for x in B[i]] for i, v in enumerate(names)],
                  "Student-t(5) pseudo maximum likelihood over rotations of the Cholesky factor. Shocks are labelled by the variable each moves most.")]
    irfs, ch = _irf_tables(names, irf, lo, hi, [f"shock {i+1}" for i in range(len(names))], "Impulse responses")
    main += irfs
    rows = []
    for i in range(len(names)):
        jb = stats.jarque_bera(E[:, i])
        rows.append(test_row(f"Shock {i+1} is Gaussian", jb.statistic, jb.pvalue, f"excess kurtosis {stats.kurtosis(E[:, i]):.2f}"))
        for j in range(i + 1, len(names)):
            r, pv = stats.pearsonr(E[:, i] ** 2, E[:, j] ** 2)
            rows.append(test_row(f"Shocks {i+1} and {j+1}: squared shocks uncorrelated", r, pv, "a rejection questions independence"))
    diag = tests_table(rows + [stability_row(A)] + _resid_tests(U, names), "Shock independence and residual diagnostics")

    def v(pp=p, **kw):
        def go():
            _, _, Uu, _ = var_fit(Y, pp)
            return _ica(Uu, **kw)[1, 0], None
        return go

    half = len(U) // 2
    rob = [("Baseline: impact of shock 1 on " + names[1], lambda: (B[1, 0], None)), (f"VAR({p+1})", v(p + 1)), ("t(4) pseudo likelihood", v(nu=4.0)), ("t(8) pseudo likelihood", v(nu=8.0)),
           ("First half of residuals", lambda: (_ica(U[:half])[1, 0], None)), ("Second half of residuals", lambda: (_ica(U[half:])[1, 0], None)), ("Cholesky identification", lambda: (_chol(U)[1, 0], None))]
    return paper("svar_ica", "Non-Gaussian SVAR", len(U), [stat("Lags", p), stat(f"Impact of shock 1 on {names[1]}", B[1, 0])], pre, spec, main, diag, robust_table(rob), ch)


# ------------------------------------------------------------------ 13. historical decomposition and counterfactual
def _hist(Y, p):
    Bc, A, U, X = var_fit(Y, p)
    B = _chol(U)
    E = U @ np.linalg.inv(B).T
    T, n = U.shape
    Psi = ma_coefs(A, T - 1) @ B
    H = np.zeros((T, n, n))
    for t in range(T):
        H[t] = np.einsum("hij,hj->ij", Psi[:t + 1], E[t::-1])
    return Bc, A, U, E, H, B


@register(MODELS, "svar_hist", TS, "SVAR historical decomposition and counterfactual", VARF + [F("shock", "Shock to switch off (variable name)", required=False)])
def svar_hist(df, s):
    d, names, Y, p, H, lagtab = _irf_setup(df, s)
    reps = int_option(s, "boot", 199, 20, 999, "Replications")
    j = names.index(s["shock"]) if s.get("shock") in names else 0
    Bc, A, U, E, HD, B = _hist(Y, p)
    irf = ma_coefs(A, H) @ B
    lo, hi = _svar_boot(Y, p, H, _chol, B, reps)
    base = Y[p:] - HD.sum(2)
    cf = Y[p:] - HD[:, :, j]
    ut, _ = unit_root_table(d, names)
    ev = (ma_coefs(A, H) @ B) ** 2
    cum = ev.cumsum(0)
    fevd = cum / cum.sum(2, keepdims=True)
    main = [table("Share of historical fluctuations (variance of each shock's contribution)", ["Variable"] + [f"{v} shock" for v in names],
                  [[v] + [f(x, 4) for x in HD[:, i].var(0) / HD[:, i].var(0).sum()] for i, v in enumerate(names)]),
            table("Forecast-error variance decomposition at the longest horizon", ["Variable"] + [f"{v} shock" for v in names], [[v] + [f(x, 4) for x in fevd[-1, i]] for i, v in enumerate(names)]),
            table(f"Counterfactual without {names[j]} shocks", ["Variable", "Actual mean", "Counterfactual mean", "Actual std. dev.", "Counterfactual std. dev."],
                  [[v, f(Y[p:, i].mean(), 4), f(cf[:, i].mean(), 4), f(Y[p:, i].std(), 4), f(cf[:, i].std(), 4)] for i, v in enumerate(names)],
                  "Holds the VAR coefficients fixed while the shock is set to zero, so it is subject to the Lucas critique.")]
    irfs, ch = _irf_tables(names, irf, lo, hi, [f"{v} shock" for v in names], "Impulse responses")
    main += irfs
    other = int(j == 0)
    ch += [chart(f"{names[other]}: actual and without {names[j]} shocks", list(range(len(cf))), [("Actual", Y[p:, other]), ("Counterfactual", cf[:, other])], "Period", names[other]),
           chart(f"Contribution of each shock to {names[other]}", list(range(len(cf))), [(f"{v} shock", HD[:, other, i]) for i, v in enumerate(names)], "Period", "Contribution")]
    diag = tests_table([stability_row(A)] + _resid_tests(U, names), "Residual diagnostics")
    share = lambda HDx, i=other: HDx[:, i, j].var() / HDx[:, i].var(0).sum()

    def v(Yv=Y, pp=p, order=None):
        def go():
            if order is None:
                return share(_hist(Yv, pp)[4]), None
            h = _hist(Yv[:, order], pp)[4]
            oi, oj = order.index(other), order.index(j)
            return h[:, oi, oj].var() / h[:, oi].var(0).sum(), None
        return go

    rob = [(f"Baseline share of {names[j]} shocks in {names[other]}", lambda: (share(HD), None)), (f"VAR({p+1})", v(pp=p + 1)), (f"VAR({max(p-1,1)})", v(pp=max(p - 1, 1))),
           ("Reversed Cholesky order", v(order=list(range(len(names)))[::-1])), ("First three quarters of the sample", v(Y[:3 * len(Y) // 4])), ("Last three quarters of the sample", v(Y[len(Y) // 4:]))]
    return paper("svar_hist", "Historical decomposition", len(U), [stat("Lags", p), stat("Share of switched-off shock", share(HD))], [descriptives(d, names), ut], lagtab, main, diag, robust_table(rob), ch)


# ------------------------------------------------------------------ 14. HAR realised volatility
def _har_X(x, lags=(1, 5, 22), h=1):
    T = len(x)
    L = max(lags)
    X = np.array([[1.0] + [x[t - l + 1:t + 1].mean() for l in lags] for t in range(L - 1, T - h)])
    y = np.array([x[t + 1:t + h + 1].mean() for t in range(L - 1, T - h)])
    return X, y


@register(MODELS, "har", TS, "HAR model of realised volatility", [F("rv", "Realised variance or volatility"), TIME, F("horizon", "Forecast horizon", "num", 1),
                                                                  F("logs", "Logs", "select", "yes", [["yes", "Yes"], ["no", "No"]])])
def har(df, s):
    d = _series(df, s, ["rv"], 250)
    x = d[s["rv"]].to_numpy(float)
    logs = s.get("logs", "yes") != "no"
    if logs:
        if (x <= 0).any():
            raise OESError("Logs need strictly positive values.")
        x = np.log(x)
    h = int_option(s, "horizon", 1, 1, 66, "Horizon")
    X, y = _har_X(x, h=h)
    fit = Fit(y, X, hac=max(5, 2 * h))
    d["_x"] = x
    ut, _ = unit_root_table(d, ["_x"])
    ut["rows"][0][0] = ("log " if logs else "") + s["rv"]
    ac = [[k, f(np.corrcoef(x[k:], x[:-k])[0, 1], 4)] for k in (1, 5, 10, 22, 66)]
    ar1 = Fit(y, X[:, :2], hac=max(5, 2 * h))
    spec = table("Information criteria", ["Model", "AIC", "R-squared"], [[n, f(len(y) * np.log(m.e @ m.e / len(y)) + 2 * m.k, 2), f(m.r2, 4)] for n, m in (("AR(1)", ar1), ("HAR (1, 5, 22)", fit))])
    main = coef_table(["Constant", "Daily", "Weekly", "Monthly"], fit.b, fit.se, "HAR estimates", dist="z", note=f"Newey-West standard errors. R-squared {fit.r2:.4f}.")
    start = len(y) // 2
    fc = {"HAR": [], "AR(1)": [], "Random walk": []}
    for t in range(start, len(y)):
        end = t - h + 1
        for nm, cols in (("HAR", 4), ("AR(1)", 2)):
            b = np.linalg.lstsq(X[:end, :cols], y[:end], rcond=None)[0]
            fc[nm].append(X[t, :cols] @ b)
        fc["Random walk"].append(X[t, 1])
    from .wf_core import forecast_table
    a = y[start:]
    diag = [tests_table(_resid_tests(fit.e[:, None], ["Residual"], 10)), forecast_table(a, fc, "Out-of-sample forecasts, expanding window (second half)", h=h)]

    def v(mask=None, lags=(1, 5, 22), hh=h):
        def go():
            Xv, yv = _har_X(x, lags, hh)
            m = slice(None) if mask is None else mask(len(yv))
            r = Fit(yv[m], Xv[m], hac=max(5, 2 * hh))
            pers = r.b[1:].sum()
            g = np.r_[0, np.ones(len(r.b) - 1)]
            return pers, float(np.sqrt(g @ r.V @ g))
        return go

    rob = [("Baseline persistence (sum of the three slopes)", v()), ("Lags 1, 5, 20", v(lags=(1, 5, 20))), ("Lags 1, 10, 44", v(lags=(1, 10, 44))), ("Horizon 5", v(hh=5)),
           ("First half", v(lambda n: slice(0, n // 2))), ("Second half", v(lambda n: slice(n // 2, n)))]
    return paper("har", "HAR realised volatility", len(y), [stat("Persistence", fit.b[1:].sum()), stat("R-squared", fit.r2)],
                 [descriptives(d, [s["rv"]]), ut, table("Autocorrelations (long memory)", ["Lag", "Autocorrelation"], ac)], spec, main, diag, robust_table(rob),
                 [chart("Actual and HAR forecasts", list(range(len(a))), [("Actual", a), ("HAR", fc["HAR"])], "Out-of-sample period", "Volatility")])


# ------------------------------------------------------------------ 15. GARCH-MIDAS
def _garch_midas(r, block, K, rv=None):
    """Variance = long-run tau (beta-weighted monthly realised variance) x short-run unit GARCH g."""
    ids = pd.factorize(block)[0]
    mrv = np.bincount(ids, r ** 2) if rv is None else rv
    M = len(mrv)
    if M <= K + 6:
        raise OESError("Not enough low-frequency periods for this number of MIDAS lags.")
    Z = np.array([mrv[m - K:m][::-1] for m in range(K, M)])
    use = ids >= K
    rr, mi = r[use], ids[use] - K

    def parts(th):
        mu, a, b, m, th_, w = th
        k = np.arange(1, K + 1) / (K + 1)
        phi = (1 - k) ** (w - 1)
        phi = phi / phi.sum()
        tau = m + th_ * (Z @ phi)
        tau = np.maximum(tau[mi], 1e-12)
        u2 = (rr - mu) ** 2 / tau
        g = np.empty(len(rr))
        g[0] = 1.0
        for t in range(1, len(rr)):
            g[t] = (1 - a - b) + a * u2[t - 1] + b * g[t - 1]
        return tau, np.maximum(g, 1e-12), phi

    def ll_t(th):
        tau, g, _ = parts(th)
        h = tau * g
        return 0.5 * (np.log(2 * np.pi) + np.log(h) + (rr - th[0]) ** 2 / h)

    s2 = rr.var()
    scale = Z.mean()
    x0 = np.array([rr.mean(), 0.07, 0.88, s2 * 0.5, s2 * 0.5 / scale, 3.0])
    bnds = [(-1, 1), (1e-4, 0.5), (0.3, 0.998), (1e-8, 10 * s2), (0, 10 * s2 / scale), (1.001, 50)]
    res = optimize.minimize(lambda th: ll_t(th).sum() + 1e6 * max(0, th[1] + th[2] - 0.999) ** 2, x0, bounds=bnds, method="L-BFGS-B", options={"maxiter": 500})
    th = res.x
    eps = np.maximum(np.abs(th) * 1e-4, 1e-7)
    G = np.column_stack([(ll_t(th + eps[i] * np.eye(6)[i]) - ll_t(th - eps[i] * np.eye(6)[i])) / (2 * eps[i]) for i in range(6)])
    se = np.sqrt(np.clip(np.diag(np.linalg.pinv(G.T @ G)), 0, None))
    tau, g, phi = parts(th)
    return th, se, float(res.fun), tau, g, phi, rr


@register(MODELS, "garch_midas", TS, "GARCH-MIDAS: short and long-run volatility",
          [F("y", "Daily return"), F("period", "Low-frequency period identifier (month)"), F("lags", "MIDAS lags (periods)", "num", 12), TIME])
def garch_midas(df, s):
    d = data(df, s, ["y"], keep=("period", "time"), time="time", min_n=750)
    r = d[s["y"]].to_numpy(float)
    block = d[s["period"]].astype(str).to_numpy()
    K = int_option(s, "lags", 12, 2, 48, "MIDAS lags")
    th, se, nll, tau, g, phi, rr = _garch_midas(r, block, K)
    names = ["mu", "alpha", "beta", "m (long-run constant)", "theta (realised variance)", "weight parameter"]
    ut, _ = unit_root_table(d, [s["y"]])
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    ar = het_arch(r - r.mean(), nlags=10)
    pre = [descriptives(d, [s["y"]]), ut, tests_table([test_row("ARCH(10) in returns", ar[0], ar[1], "H0: no volatility clustering")], "Is there volatility clustering?")]
    spec = table("MIDAS weights", ["Lag (periods back)", "Weight"], [[k + 1, f(w, 4)] for k, w in enumerate(phi)], "Restricted beta weights estimated from the data.")
    main = coef_table(names, th, se, "GARCH-MIDAS estimates", dist="z", note=f"Gaussian quasi likelihood with outer-product standard errors. Log likelihood {-nll:.2f}.")
    z = (rr - th[0]) / np.sqrt(tau * g)
    lb = acorr_ljungbox(z ** 2, lags=[10])
    jb = stats.jarque_bera(z)
    ratio = np.var(np.log(tau)) / np.var(np.log(tau * g))
    diag = [tests_table([test_row("Ljung-Box Q(10) of squared standardised residuals", lb["lb_stat"].iloc[0], lb["lb_pvalue"].iloc[0], "H0: no remaining clustering"),
                         test_row("Jarque-Bera of standardised residuals", jb.statistic, jb.pvalue, "")]),
            table("Variance ratio", ["Item", "Value"], [["Share of log-variance from the long-run component", f(ratio, 4)]])]

    def v(rv=r, bl=block, KK=K):
        def go():
            t2, s2, *_ = _garch_midas(rv, bl, KK)
            return t2[4], s2[4]
        return go

    n = len(r)
    wins = np.clip(r, np.quantile(r, 0.005), np.quantile(r, 0.995))
    rob = [("Baseline theta", lambda: (th[4], se[4])), (f"{max(K//2,2)} MIDAS lags", v(KK=max(K // 2, 2))), (f"{K+6} MIDAS lags", v(KK=K + 6)), ("Winsorised returns (0.5%)", v(wins)),
           ("First two thirds", v(r[:2 * n // 3], block[:2 * n // 3])), ("Last two thirds", v(r[n // 3:], block[n // 3:]))]
    x = list(range(len(rr)))
    return paper("garch_midas", "GARCH-MIDAS", len(rr), [stat("alpha + beta", th[1] + th[2]), stat("theta", th[4]), stat("Long-run share", ratio)], pre, spec, main, diag, robust_table(rob),
                 [chart("Total and long-run volatility", x, [("Total", np.sqrt(tau * g)), ("Long run", np.sqrt(tau))], "Day", "Volatility")])


# ------------------------------------------------------------------ 16. hybrid New Keynesian Phillips curve
def _gmm(y, X, Z, L):
    n = len(y)

    def S(e):
        m = Z * e[:, None]
        m = m - m.mean(0)
        V = m.T @ m / n
        for l in range(1, L + 1):
            c = m[l:].T @ m[:-l] / n
            V += (1 - l / (L + 1)) * (c + c.T)
        return V

    b = np.linalg.lstsq(Z @ np.linalg.lstsq(Z, X, rcond=None)[0], y, rcond=None)[0]
    for _ in range(2):
        Wi = np.linalg.pinv(S(y - X @ b))
        ZX = Z.T @ X / n
        b = np.linalg.solve(ZX.T @ Wi @ ZX, ZX.T @ Wi @ (Z.T @ y / n))
    e = y - X @ b
    Wi = np.linalg.pinv(S(e))
    ZX = Z.T @ X / n
    V = np.linalg.pinv(ZX.T @ Wi @ ZX) / n
    m = Z.T @ e / n
    return b, V, float(n * m @ Wi @ m), Z.shape[1] - X.shape[1], e


def _first_stage(x, Z, W):
    """F statistic of the excluded instruments Z after the included regressors W."""
    full, red = Fit(x, np.column_stack([W, Z])), Fit(x, W)
    q = Z.shape[1]
    return (red.e @ red.e - full.e @ full.e) / q / (full.e @ full.e / (len(x) - full.k))


def _lagmat(v, lags):
    return np.column_stack([pd.Series(v).shift(l).to_numpy() for l in lags])


def _nkpc(pi, x, K=4, forward=True, L=4, extra=None):
    P = pd.Series(pi)
    cols = [P.shift(-1).to_numpy(), P.shift(1).to_numpy(), x]
    Z = [np.ones(len(pi)), P.shift(1).to_numpy()] + list(_lagmat(pi, range(2, K + 1)).T) + list(_lagmat(x, range(1, K + 1)).T)
    if extra is not None:
        Z += list(_lagmat(extra, range(1, K + 1)).T)
    X = np.column_stack([np.ones(len(pi))] + (cols if forward else cols[1:]))
    Z = np.column_stack(Z)
    ok = np.isfinite(X).all(1) & np.isfinite(Z).all(1)
    return _gmm(pi[ok], X[ok], Z[ok], L), X[ok], Z[ok]


@register(MODELS, "nkpc", TS, "Hybrid New Keynesian Phillips curve (GMM)",
          [F("inflation", "Inflation"), F("gap", "Real activity (output gap or marginal cost)"), F("supply", "Supply-shock instrument", required=False), TIME, F("lags", "Instrument lags", "num", 4)])
def nkpc(df, s):
    keys = ["inflation", "gap"] + (["supply"] if s.get("supply") else [])
    d = _series(df, s, keys, 80)
    pi, x = d[s["inflation"]].to_numpy(float), d[s["gap"]].to_numpy(float)
    extra = d[s["supply"]].to_numpy(float) if s.get("supply") else None
    K = int_option(s, "lags", 4, 2, 8, "Instrument lags")
    (b, V, J, dfj, e), X, Z = _nkpc(pi, x, K, extra=extra)
    se = np.sqrt(np.diag(V))
    ut, _ = unit_root_table(d, [s["inflation"], s["gap"]])
    excl = Z[:, 2:]
    W = Z[:, :2]
    F1 = _first_stage(X[:, 1], excl, W)
    F3 = _first_stage(X[:, 3], excl, W)
    spec = tests_table([test_row("First-stage F: expected inflation", F1, float(stats.f.sf(F1, excl.shape[1], len(X) - Z.shape[1])), "below about 10 signals weak instruments"),
                        test_row("First-stage F: activity", F3, float(stats.f.sf(F3, excl.shape[1], len(X) - Z.shape[1])), "")], "Instrument strength")
    main = coef_table(["Constant", "Expected inflation (forward)", "Lagged inflation (backward)", "Real activity (slope)"], b, se, "Two-step GMM estimates", dist="z",
                      note="Newey-West weighting matrix. Expected inflation is replaced by the realised lead and instrumented.")
    r = np.array([0, 1, 1, 0.0])
    w = (r @ b - 1) / np.sqrt(r @ V @ r)
    from statsmodels.stats.diagnostic import acorr_ljungbox
    lb = acorr_ljungbox(e, lags=[8])
    diag = tests_table([test_row("Hansen J over-identification", J, float(stats.chi2.sf(J, dfj)), f"chi2({dfj}); H0: instruments valid"),
                        test_row("Forward + backward weights equal 1", w, float(2 * stats.norm.sf(abs(w))), f"sum {b[1]+b[2]:.3f}"),
                        test_row("Ljung-Box Q(8) of the residual", lb["lb_stat"].iloc[0], lb["lb_pvalue"].iloc[0], "an MA(1) error is expected from the lead")])

    def v(**kw):
        def go():
            a = dict(K=K, extra=extra)
            a.update(kw)
            p_, x_ = a.pop("pi", pi), a.pop("x", x)
            (bb, VV, *_), _, _ = _nkpc(p_, x_, **a)
            return bb[1], np.sqrt(VV[1, 1])
        return go

    n = len(pi)
    rob = [("Baseline forward weight", lambda: (b[1], se[1])), ("Two instrument lags", v(K=2)), ("Six instrument lags", v(K=6)), ("HAC lag 8", v(L=8)),
           ("First two thirds", v(pi=pi[:2 * n // 3], x=x[:2 * n // 3], extra=None)), ("Last two thirds", v(pi=pi[n // 3:], x=x[n // 3:], extra=None))]
    return paper("nkpc", "Hybrid Phillips curve", len(X), [stat("Forward weight", b[1]), stat("Backward weight", b[2]), stat("Slope", b[3])],
                 [descriptives(d, [s["inflation"], s["gap"]]), ut], spec, main, diag, robust_table(rob))


# ------------------------------------------------------------------ 17. monetary policy rule
def _taylor(i, pi, x, K=4, horizon=0, smooth=True):
    n = len(i)
    I, P = pd.Series(i), pd.Series(pi)
    cols = [np.ones(n), P.shift(-horizon).to_numpy(), x] + ([I.shift(1).to_numpy()] if smooth else [])
    X = np.column_stack(cols)
    Z = np.column_stack([np.ones(n)] + list(_lagmat(pi, range(1, K + 1)).T) + list(_lagmat(x, range(1, K + 1)).T) + list(_lagmat(i, range(1, 3)).T))
    ok = np.isfinite(X).all(1) & np.isfinite(Z).all(1)
    b, V, J, dfj, e = _gmm(i[ok], X[ok], Z[ok], 4)
    rho = b[3] if smooth else 0.0
    long = b[1:3] / (1 - rho)
    G = np.zeros((2, len(b)))
    G[0, 1] = G[1, 2] = 1 / (1 - rho)
    if smooth:
        G[:, 3] = b[1:3] / (1 - rho) ** 2
    lse = np.sqrt(np.diag(G @ V @ G.T))
    return b, V, J, dfj, e, long, lse, X[ok]


@register(MODELS, "policy_rule", TS, "Monetary policy reaction function (forward-looking Taylor rule)",
          [F("rate", "Policy rate"), F("inflation", "Inflation"), F("gap", "Output gap"), TIME, F("horizon", "Inflation lead (periods)", "num", 1)])
def policy_rule(df, s):
    d = _series(df, s, ["rate", "inflation", "gap"], 80)
    i, pi, x = (d[s[k]].to_numpy(float) for k in ("rate", "inflation", "gap"))
    h = int_option(s, "horizon", 1, 0, 8, "Inflation lead")
    b, V, J, dfj, e, long, lse, X = _taylor(i, pi, x, horizon=h)
    se = np.sqrt(np.diag(V))
    names3 = [s["rate"], s["inflation"], s["gap"]]
    ut, _ = unit_root_table(d, names3)
    ols = Fit(i[1:], add_const(pi[1:], x[1:], i[:-1]), hac=4)
    spec = coef_table(["Constant", "Inflation", "Output gap", "Lagged rate"], ols.b, ols.se, "OLS benchmark with smoothing", dist="z")
    main = [coef_table(["Constant", f"Inflation (t+{h})", "Output gap", "Lagged rate (smoothing)"], b, se, "GMM estimates of the partial-adjustment rule", dist="z"),
            coef_table(["Long-run response to inflation", "Long-run response to the gap"], long, lse, "Long-run responses (delta method)", dist="z")]
    w = (long[0] - 1) / lse[0]
    from statsmodels.stats.diagnostic import acorr_ljungbox
    lb = acorr_ljungbox(e, lags=[8])
    chow_mid = len(X) // 2
    D = (np.arange(len(X)) >= chow_mid).astype(float)
    yv = X @ b + e
    br = Fit(yv, np.column_stack([X, X * D[:, None]]), hac=4)
    W, pw = br.wald(range(X.shape[1], 2 * X.shape[1]))
    diag = tests_table([test_row("Taylor principle: long-run inflation response equals 1", w, float(2 * stats.norm.sf(abs(w))), f"estimate {long[0]:.3f}; above 1 stabilises inflation"),
                        test_row("Hansen J", J, float(stats.chi2.sf(J, dfj)), f"chi2({dfj})"), test_row("Ljung-Box Q(8)", lb["lb_stat"].iloc[0], lb["lb_pvalue"].iloc[0], "H0: no autocorrelation"),
                        test_row("Parameter break at mid-sample (Wald, OLS)", W, pw, "H0: stable rule")])

    def v(sl=slice(None), **kw):
        def go():
            a = dict(horizon=h)
            a.update(kw)
            r = _taylor(i[sl], pi[sl], x[sl], **a)
            return r[5][0], r[6][0]
        return go

    n = len(i)
    rob = [("Baseline long-run inflation response", lambda: (long[0], lse[0])), ("Contemporaneous inflation", v(horizon=0)), ("Four-period-ahead inflation", v(horizon=4)),
           ("Two instrument lags", v(K=2)), ("Without smoothing", v(smooth=False)), ("First half", v(slice(0, n // 2))), ("Second half", v(slice(n // 2, n)))]
    return paper("policy_rule", "Monetary policy rule", len(X), [stat("Long-run inflation response", long[0]), stat("Long-run gap response", long[1]), stat("Smoothing", b[3])],
                 [descriptives(d, names3), ut], spec, main, diag, robust_table(rob))


# ------------------------------------------------------------------ 18. fiscal reaction function
@register(MODELS, "fiscal_reaction", TS, "Debt sustainability: fiscal reaction function (Bohn)",
          [F("balance", "Primary balance (% of GDP)"), F("debt", "Debt (% of GDP)"), F("gap", "Output gap"), TIME])
def fiscal_reaction(df, s):
    d = _series(df, s, ["balance", "debt", "gap"], 40)
    pb, b_, x = (d[s[k]].to_numpy(float) for k in ("balance", "debt", "gap"))
    lag = b_[:-1]
    y, gap = pb[1:], x[1:]
    fit = Fit(y, add_const(lag, gap), hac=4)
    names3 = [s["balance"], s["debt"], s["gap"]]
    ut, _ = unit_root_table(d, names3)
    from statsmodels.tsa.stattools import coint
    c = coint(pb, b_)
    pre = [descriptives(d, names3), ut, tests_table([test_row("Engle-Granger cointegration of balance and debt", c[0], c[1], "H0: no cointegration")], "Long-run relation")]
    m = lag.mean()
    cub = Fit(y, add_const(lag - m, (lag - m) ** 2, (lag - m) ** 3, gap), hac=4)
    W, p = cub.wald([2, 3])
    spec = tests_table([test_row("Non-linearity in debt (squared and cubed terms)", W, p, "chi2(2); fiscal fatigue appears as a falling response")], "Functional form")
    sm = Fit(y, add_const(lag, gap, pb[:-1]), hac=4)
    rho = sm.b[1] / (1 - sm.b[3])
    G = np.array([0, 1 / (1 - sm.b[3]), 0, sm.b[1] / (1 - sm.b[3]) ** 2])
    main = [coef_table(["Constant", "Lagged debt", "Output gap"], fit.b, fit.se, "Bohn (1998) reaction function", dist="z", note="Newey-West standard errors."),
            coef_table(["Long-run response to debt"], [rho], [np.sqrt(G @ sm.V @ G)], "With fiscal inertia (lagged balance)", dist="z")]
    from .wf_core import cusum
    _, _, cross = cusum(y, add_const(lag, gap))
    t_one = fit.b[1] / fit.se[1]
    diag = [tests_table([test_row("No response to debt (one-sided)", t_one, float(stats.norm.sf(t_one)), "H1: positive response, sufficient for sustainability under Bohn's conditions")] + _resid_tests(fit.e[:, None], ["Residual"], 4)),
            table("Parameter stability", ["Test", "Result"], [["Recursive CUSUM at 5%", "crosses the band" if cross else "stays inside the band"]])]

    def v(sl=slice(None), X=None, yy=None, col=1):
        def go():
            yv = y if yy is None else yy
            Xv = add_const(lag, gap) if X is None else X
            r = Fit(yv[sl], Xv[sl], hac=4)
            return r.b[col], r.se[col]
        return go

    n = len(y)
    dd = Fit(np.diff(y), add_const(np.diff(lag), np.diff(gap)), hac=4)
    rob = [("Baseline response to debt", v()), ("Without the output gap", v(X=add_const(lag))), ("Linear trend added", v(X=add_const(lag, gap, np.arange(n)))),
           ("First differences", lambda: (dd.b[1], dd.se[1])), ("First half", v(slice(0, n // 2))), ("Second half", v(slice(n // 2, n))), ("With lagged balance (impact)", v(X=add_const(lag, gap, pb[:-1])))]
    return paper("fiscal_reaction", "Fiscal reaction function", n, [stat("Response to debt", fit.b[1]), stat("Long-run response", rho)], pre, spec, main, diag, robust_table(rob))


# ------------------------------------------------------------------ 19. persistence and half-life
def _ar_fit(x, p):
    X = add_const(*[x[p - j:len(x) - j] for j in range(1, p + 1)])
    r = Fit(x[p:], X)
    return r


def _halflife(phi):
    n = 2000
    y = np.zeros(n + len(phi))
    y[len(phi) - 1] = 1.0
    for t in range(len(phi), len(y)):
        y[t] = phi @ y[t - len(phi):t][::-1]
    irf = y[len(phi) - 1:]
    below = np.where(np.abs(irf) >= 0.5)[0]
    return float(below[-1] + 1) if len(below) and below[-1] < n - 2 else np.inf


def _bc_ar(x, p, reps, seed=0):
    """Kilian bootstrap bias correction and percentile draws of the AR coefficients."""
    r = _ar_fit(x, p)
    rng = np.random.default_rng(seed)

    def sim(b):
        e = r.e - r.e.mean()
        y = np.empty(len(x))
        y[:p] = x[:p]
        shock = e[rng.integers(0, len(e), len(x))]
        for t in range(p, len(x)):
            y[t] = b[0] + b[1:] @ y[t - p:t][::-1] + shock[t]
        return _ar_fit(y, p).b

    bias = np.mean([sim(r.b) for _ in range(reps)], 0) - r.b
    bc = r.b - bias
    s = bc[1:].sum()
    if s >= 0.999:
        bc[1:] *= 0.999 / s
    draws = np.array([sim(bc) - bias for _ in range(reps)])
    return r, bc, draws


@register(MODELS, "persistence", TS, "Persistence and half-life (PPP, inflation inertia)",
          [F("y", "Series (real exchange rate, inflation)"), TIME, F("max_lags", "Maximum AR order", "num", 8), F("boot", "Bootstrap replications", "num", 299)])
def persistence(df, s):
    d = _series(df, s, ["y"], 60)
    x = d[s["y"]].to_numpy(float)
    P = int_option(s, "max_lags", 8, 1, 16, "Maximum order")
    reps = int_option(s, "boot", 299, 50, 999, "Replications")
    ics = []
    for p in range(1, P + 1):
        r = _ar_fit(x[P - p:], p)
        ics.append((len(r.e) * np.log(r.e @ r.e / len(r.e)) + p * np.log(len(r.e)), p, r))
    p = min(ics)[1]
    r, bc, draws = _bc_ar(x, p, reps)
    ut, _ = unit_root_table(d, [s["y"]])
    sums, hls = draws[:, 1:].sum(1), np.array([_halflife(b[1:]) for b in draws])
    spec = table("AR order by BIC", ["Order", "BIC"], [[q, f(v, 3)] for v, q, _ in ics], f"Used: {p}.")
    q = lambda a, z: np.quantile(np.where(np.isfinite(a), a, 1e9), z)
    fm = lambda v: "unbounded" if v > 1e8 else f(v, 2)
    main = [coef_table(["Constant"] + [f"Lag {j}" for j in range(1, p + 1)], r.b, r.se, "AR estimates (OLS)", dist="z"),
            table("Persistence measures", ["Measure", "OLS", "Bias-corrected", "90% low", "90% high"],
                  [["Sum of AR coefficients", f(r.b[1:].sum(), 4), f(bc[1:].sum(), 4), f(np.quantile(sums, 0.05), 4), f(np.quantile(sums, 0.95), 4)],
                   ["Half-life (periods)", fm(_halflife(r.b[1:])), fm(_halflife(bc[1:])), fm(q(hls, 0.05)), fm(q(hls, 0.95))]],
                  "OLS understates persistence in small samples; the bias correction follows Kilian (1998). Half-life is the last period at which the impulse response is at least one half.")]
    diag = tests_table(_resid_tests(r.e[:, None], ["Residual"], 8))

    def v(z=x, pp=p):
        def go():
            fit = _ar_fit(z, pp)
            g = np.r_[0, np.ones(pp)]
            return fit.b[1:].sum(), float(np.sqrt(g @ fit.V @ g))
        return go

    n = len(x)
    t = np.arange(n)
    det = x - np.polyval(np.polyfit(t, x, 1), t)
    rob = [("Baseline sum of AR coefficients", v()), (f"AR({p+1})", v(pp=p + 1)), (f"AR({P})", v(pp=P)), ("Linearly detrended", v(det)), ("First half", v(x[:n // 2])), ("Second half", v(x[n // 2:])),
           ("Mean shift at mid-sample removed", v(x - np.where(t < n // 2, x[:n // 2].mean(), x[n // 2:].mean())))]
    return paper("persistence", "Persistence and half-life", len(r.e), [stat("Sum of AR coefficients", bc[1:].sum()), stat("Half-life", _halflife(bc[1:]) if np.isfinite(_halflife(bc[1:])) else "unbounded")],
                 [descriptives(d, [s["y"]]), ut], spec, main, diag, robust_table(rob))


# ------------------------------------------------------------------ 20. Okun's law
def _okun(du, g, lags=1):
    cols = [_lagmat(g, range(0, lags + 1))] + ([_lagmat(du, range(1, lags + 1))] if lags else [])
    X = np.column_stack([np.ones(len(g))] + cols)
    ok = np.isfinite(X).all(1)
    r = Fit(du[ok], X[ok], hac=4)
    num = np.r_[0, np.ones(lags + 1), np.zeros(lags)]
    den = 1 - r.b[2 + lags:].sum() if lags else 1.0
    est = num @ r.b / den
    G = num / den
    if lags:
        G = G + np.r_[np.zeros(lags + 2), np.ones(lags) * (num @ r.b) / den ** 2]
    return r, est, float(np.sqrt(G @ r.V @ G)), X[ok], du[ok]


@register(MODELS, "okun", TS, "Okun's law: unemployment and output",
          [F("unemp", "Unemployment rate"), F("growth", "Real GDP growth"), TIME, F("lags", "Lags", "num", 2)])
def okun(df, s):
    d = _series(df, s, ["unemp", "growth"], 60)
    u, g = d[s["unemp"]].to_numpy(float), d[s["growth"]].to_numpy(float)
    du = np.r_[np.nan, np.diff(u)]
    du2, g2 = du[1:], g[1:]
    L = int_option(s, "lags", 2, 0, 8, "Lags")
    r, est, se, X, y = _okun(du2, g2, L)
    d["_du"] = du
    ut, _ = unit_root_table(d, [s["unemp"], s["growth"]])
    spec = table("Lag length", ["Lags", "BIC", "Long-run coefficient"], [[l, f(len((m := _okun(du2, g2, l))[0].e) * np.log(m[0].e @ m[0].e / len(m[0].e)) + m[0].k * np.log(len(m[0].e)), 3), f(m[1], 4)] for l in range(0, 5)])
    main = [coef_table(["Constant"] + [f"Growth (t-{j})" for j in range(L + 1)] + [f"Change in unemployment (t-{j})" for j in range(1, L + 1)], r.b, r.se, "Difference version of Okun's law", dist="z"),
            coef_table(["Long-run Okun coefficient"], [est], [se], "Long-run effect of one point of growth on unemployment", dist="z")]
    gg = X[:, 1]
    cut = gg.mean()
    Xa = np.column_stack([X, (gg < cut), gg * (gg < cut)])
    asy = Fit(y, Xa, hac=4)
    from .wf_core import cusum
    _, _, cross = cusum(y, X)
    diag = [tests_table([test_row("Asymmetry: different slope when growth is below average", asy.b[-1] / asy.se[-1], pz(asy.b[-1], asy.se[-1]), f"extra slope {asy.b[-1]:.3f}")] + _resid_tests(r.e[:, None], ["Residual"], 4)),
            table("Parameter stability", ["Test", "Result"], [["Recursive CUSUM at 5%", "crosses the band" if cross else "stays inside the band"]])]

    def v(sl=slice(None), l=L, a=du2, b=g2):
        def go():
            m = _okun(a[sl], b[sl], l)
            return m[1], m[2]
        return go

    n = len(g2)
    k = np.abs(du2 - du2.mean()) < 3 * du2.std()
    rob = [("Baseline long-run coefficient", v()), ("No lags", v(l=0)), ("Four lags", v(l=4)), ("First half", v(slice(0, n // 2))), ("Second half", v(slice(n // 2, n))),
           ("Without extreme unemployment changes (3 s.d.)", v(a=np.where(k, du2, np.nan)[k], b=g2[k]))]
    return paper("okun", "Okun's law", len(y), [stat("Okun coefficient", est), stat("Std. error", se)], [descriptives(d, [s["unemp"], s["growth"]]), ut], spec, main, diag, robust_table(rob))
