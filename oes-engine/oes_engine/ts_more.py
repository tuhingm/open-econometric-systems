"""More time-series models: quantile ARDL (Cho, Kim and Shin 2015), quantile-on-quantile regression (Sim and Zhou 2015),
and Fourier unit-root and cointegration tests."""
import numpy as np
import pandas as pd
from scipy import stats

from .core import (OESError, as_list, chart, coef_table, distinct, f, float_option, int_option, need, result, stat, table,
                   test_row, tests_table)
from .timeseries import _series_frame


def _taus(spec, key, default):
    v = spec.get(key)
    if v in (None, ""):
        out = list(default)
    else:
        try:
            out = [float(s) for s in (v if isinstance(v, (list, tuple)) else str(v).replace(";", ",").split(",")) if str(s).strip()]
        except ValueError:
            raise OESError("Quantiles must be numbers between 0 and 1, separated by commas.")
    out = sorted(set(round(t, 4) for t in out))
    if not out or any(not 0 < t < 1 for t in out):
        raise OESError("Quantiles must lie strictly between 0 and 1.")
    return out


def _qr(y, X, tau):
    from statsmodels.regression.quantile_regression import QuantReg
    return np.asarray(QuantReg(y, X).fit(q=tau, max_iter=5000, p_tol=1e-8).params)


# ------------------------------------------------------------------------------------------------ quantile ARDL
def _ardl_design(yv, Xv, p, q):
    """ECM form of ARDL(p, q): dy(t) on 1, y(t-1), x(t-1), dy(t-1..t-p+1), dx(t..t-q+1). Rows from t = max(p, q)."""
    n, k = Xv.shape
    s = max(p, q)
    dy = np.diff(yv, prepend=np.nan)
    dX = np.vstack([np.full((1, k), np.nan), np.diff(Xv, axis=0)])
    rows = range(s, n)
    Y = np.array([dy[t] for t in rows])
    cols = [np.ones(len(Y)), np.array([yv[t - 1] for t in rows])]
    cols += [np.array([Xv[t - 1, j] for t in rows]) for j in range(k)]
    cols += [np.array([dy[t - i] for t in rows]) for i in range(1, p)]
    cols += [np.array([dX[t - i, j] for t in rows]) for j in range(k) for i in range(0, q)]
    return Y, np.column_stack(cols), list(rows)


def _ardl_names(y, xs, p, q):
    return (["const", f"{y}(-1)"] + [f"{x}(-1)" for x in xs] + [f"D.{y}(-{i})" for i in range(1, p)]
            + [f"D.{x}" + (f"(-{i})" if i else "") for x in xs for i in range(q)])


def _bic_lags(yv, Xv, pmax, qmax):
    best = None
    s = max(pmax, qmax)
    for p in range(1, pmax + 1):
        for q in range(1, qmax + 1):
            Y, X, rows = _ardl_design(yv, Xv, p, q)
            Y, X = Y[s - max(p, q):], X[s - max(p, q):]           # common sample
            b = np.linalg.lstsq(X, Y, rcond=None)[0]
            e = Y - X @ b
            n = len(Y)
            bic = n * np.log(e @ e / n) + X.shape[1] * np.log(n)
            if best is None or bic < best[0]:
                best = (bic, p, q)
    return best[1], best[2]


def qardl(df, spec):
    y = need(spec, "y", "dependent variable")
    xs = as_list(need(spec, "x", "long-run regressors"))
    distinct([y], xs)
    d, labels = _series_frame(df, spec, [y] + xs)
    yv, Xv = d[y].to_numpy(float), d[xs].to_numpy(float)
    n, k = Xv.shape
    taus = _taus(spec, "taus", [0.1, 0.25, 0.5, 0.75, 0.9])
    if str(spec.get("p", "auto")).lower() in ("auto", ""):
        p, q = _bic_lags(yv, Xv, 4, 4)
        how = "selected by BIC from OLS ARDL(p, q), p and q up to 4"
    else:
        p = int_option(spec, "p", 1, 1, 8, "Lags of y (p)")
        q = int_option(spec, "q", 1, 1, 8, "Lags of x (q)")
        how = "set by the user"
    Y, X, rows = _ardl_design(yv, Xv, p, q)
    names = _ardl_names(y, xs, p, q)
    m = len(Y)
    if m < 6 * X.shape[1]:
        raise OESError("Too few observations for this ARDL order; lower p or q.")
    R = int_option(spec, "boot", 200, 20, 2000, "Bootstrap replications")
    L = spec.get("block")
    L = max(1, int(round(m ** (1 / 3)))) if L in (None, "", "auto") else int_option(spec, "block", 4, 1, 50, "Block length")
    if L > m // 2:
        raise OESError(f"The bootstrap block length ({L}) must be at most half the usable sample ({m} observations); "
                       "use a shorter block or leave it blank for the automatic choice.")
    rng = np.random.default_rng(int(spec.get("seed") or 0))

    def derived(b):
        rho = b[1]
        lr = -b[2:2 + k] / rho if rho != 0 else np.full(k, np.nan)
        return np.concatenate([[rho], lr])

    est = {t: _qr(Y, X, t) for t in taus}
    ols = np.linalg.lstsq(X, Y, rcond=None)[0]
    D = {t: [] for t in taus}
    B = {t: [] for t in taus}
    nb = int(np.ceil(m / L))
    for _ in range(R):
        st = rng.integers(0, m - L + 1, nb)
        idx = np.concatenate([np.arange(s, s + L) for s in st])[:m]
        for t in taus:
            try:
                b = _qr(Y[idx], X[idx], t)
            except Exception:
                b = np.full(X.shape[1], np.nan)
            B[t].append(b)
            D[t].append(derived(b))
    B = {t: np.array(v) for t, v in B.items()}
    D = {t: np.array(v) for t, v in D.items()}
    der_names = ["ECM speed (rho)"] + [f"Long-run {x}" for x in xs]
    # table 1: long run and speed of adjustment by quantile
    lr_rows = []
    for j, nm in enumerate(der_names):
        for t in taus:
            v = derived(est[t])[j]
            draws = D[t][:, j]
            draws = draws[np.isfinite(draws)]
            # long-run ratios can have heavy-tailed bootstrap draws: a robust s.e. from the interquartile range
            iqr = np.subtract(*np.percentile(draws, [75, 25])) if len(draws) > 10 else np.nan
            se = iqr / 1.349
            lo, hi = np.percentile(draws, [2.5, 97.5]) if len(draws) > 10 else (np.nan, np.nan)
            lr_rows.append([nm, f"{t:g}", f(v), f(se), f(v / se, 3) if se and np.isfinite(se) and se > 0 else None, f(lo), f(hi)])
        ov = derived(ols)[j]
        lr_rows.append([nm, "OLS", f(ov), None, None, None, None])
    tabs = [table("Long-run coefficients and speed of adjustment by quantile",
                  ["Parameter", "Quantile", "Estimate", "Bootstrap s.e.", "z", "95% low", "95% high"], lr_rows,
                  f"Long run = -(coefficient on x(-1)) / rho. {R} moving-block bootstrap replications (block length {L}); "
                  "the s.e. is the bootstrap interquartile range / 1.349, robust to the heavy tails of a ratio; intervals are "
                  "bootstrap percentiles.")]
    # table 2: all short-run and level coefficients
    sr_rows = []
    for jj, nm in enumerate(names):
        for t in taus:
            sd = np.nanstd(B[t][:, jj], ddof=1)
            sr_rows.append([nm, f"{t:g}", f(est[t][jj]), f(sd), f(est[t][jj] / sd, 3) if sd > 0 else None])
        sr_rows.append([nm, "OLS", f(ols[jj]), None, None])
    tabs.append(table(f"Quantile ARDL({p}, {q}) in error-correction form", ["Variable", "Quantile", "Coef.", "Bootstrap s.e.", "z"], sr_rows,
                      f"Dependent variable D.{y}. Lags {how}."))
    # Wald tests of equality across quantiles (bootstrap covariance of the differences)
    trows = []
    if len(taus) > 1:
        for j, nm in enumerate(der_names):
            est_v = np.array([derived(est[t])[j] for t in taus])
            draws = np.column_stack([D[t][:, j] for t in taus])
            ok = np.all(np.isfinite(draws), axis=1)
            draws = draws[ok]
            if len(draws) < 20:
                continue
            C = np.diff(np.eye(len(taus)), axis=0)
            dv = C @ est_v
            V = np.cov((draws @ C.T).T, ddof=1)
            V = np.atleast_2d(V)
            try:
                W = float(dv @ np.linalg.pinv(V) @ dv)
            except np.linalg.LinAlgError:
                continue
            dfw = len(taus) - 1
            trows.append(test_row(f"Equality across quantiles: {nm} ({dfw} df)", W, float(stats.chi2.sf(W, dfw)),
                                  "H0: the same value at every quantile", dist="chi2", df=dfw))
        tabs.append(tests_table(trows, "Wald tests of parameter constancy across quantiles",
                                "Covariance of the differences between quantiles from the joint bootstrap draws."))
    # charts
    charts = [chart("Speed of adjustment across quantiles", [str(t) for t in taus], [("rho(tau)", [derived(est[t])[0] for t in taus]),
                                                                                   ("OLS", [derived(ols)[0]] * len(taus))], "quantile", "rho")]
    for j, x in enumerate(xs):
        lo = [np.nanpercentile(D[t][:, 1 + j], 2.5) for t in taus]
        hi = [np.nanpercentile(D[t][:, 1 + j], 97.5) for t in taus]
        charts.append(chart(f"Long-run effect of {x} across quantiles", [str(t) for t in taus],
                            [(f"beta(tau): {x}", [derived(est[t])[1 + j] for t in taus]), ("OLS", [derived(ols)[1 + j]] * len(taus))],
                            "quantile", "long-run coefficient", band=(lo, hi)))
    notes = [f"Quantile ARDL({p}, {q}) (Cho, Kim and Shin 2015) estimated by quantile regression in error-correction form: "
             f"D.{y} on a constant, {y}(-1), x(-1) and lagged differences. rho(tau) < 0 means that {y} returns to its long-run "
             "relation with x at that quantile; the long-run coefficient is -theta(tau) / rho(tau). The quantile regression "
             "estimates are the same as those of the ARDL in levels, which is a linear reparametrisation of this one.",
             "Bootstrap inference resamples blocks of consecutive rows of the regression, which keeps the serial dependence. "
             "Cho, Kim and Shin derive analytical standard errors under a cointegration assumption; the bootstrap avoids that "
             "assumption but is slower."]
    mid = taus[len(taus) // 2]
    summary = [stat("Observations", m), stat("ARDL order", f"({p}, {q})"), stat(f"rho at tau = {mid}", float(derived(est[mid])[0])),
               stat(f"Long-run {xs[0]} at tau = {mid}", float(derived(est[mid])[1]))]
    return result("qardl", f"Quantile ARDL: {y}", m, summary, tabs, charts, notes)


# ------------------------------------------------------------------------------------------------ quantile-on-quantile
def qq_estimate(yv, xv, thetas, taus, h=0.05, lag_y=True):
    """Sim and Zhou (2015): for every quantile theta of y and tau of x, a quantile regression at theta of y(t) on
    1, x(t) - x_tau and y(t-1), with Gaussian kernel weights K((F_n(x(t)) - tau) / h). Returns beta1 and alpha grids."""
    yv, xv = np.asarray(yv, float), np.asarray(xv, float)
    if lag_y:
        Y, x, yl = yv[1:], xv[1:], yv[:-1]
    else:
        Y, x, yl = yv, xv, None
    n = len(Y)
    F = stats.rankdata(x, method="average") / n                     # empirical distribution function of x
    B1 = np.full((len(thetas), len(taus)), np.nan)
    A = np.full((len(thetas), len(taus)), np.nan)
    for j, tau in enumerate(taus):
        w = stats.norm.pdf((F - tau) / h)
        xq = np.quantile(x, tau)
        cols = [np.ones(n), x - xq] + ([yl] if lag_y else [])
        X = np.column_stack(cols)
        # weighted check function: sum w * rho(y - X b) = sum rho(w y - w X b) because rho is positively homogeneous
        Yw, Xw = w * Y, X * w[:, None]
        for i, th in enumerate(thetas):
            b = _qr(Yw, Xw, th)
            B1[i, j] = b[1]
            if lag_y:
                A[i, j] = b[2]
    return B1, A


def qq(df, spec):
    y = need(spec, "y", "dependent variable")
    x = need(spec, "x", "explanatory variable")
    distinct([y], [x])
    d, labels = _series_frame(df, spec, [y, x])
    yv, xv = d[y].to_numpy(float), d[x].to_numpy(float)
    if len(d) < 60:
        raise OESError("Quantile-on-quantile regression needs at least 60 observations.")
    step = float_option(spec, "step", 0.1, "Grid step")
    if step not in (0.05, 0.1):
        raise OESError("The grid step must be 0.05 or 0.1.")
    grid = [round(v, 2) for v in np.arange(step, 1 - step / 2, step)]
    h = float_option(spec, "bandwidth", 0.05, "Bandwidth")
    if not 0.01 <= h <= 0.5:
        raise OESError("The bandwidth must lie between 0.01 and 0.5.")
    lag_y = str(spec.get("lag_y", "yes")).lower() in ("yes", "true", "1")
    B1, A = qq_estimate(yv, xv, grid, grid, h, lag_y)
    # standard quantile regression of y on x (and the lag) at each theta, to compare with the tau-average of the QQ slopes
    Y, X = (yv[1:], np.column_stack([np.ones(len(yv) - 1), xv[1:], yv[:-1]])) if lag_y else (yv, np.column_stack([np.ones(len(yv)), xv]))
    qr_b = [float(_qr(Y, X, th)[1]) for th in grid]
    hdr = ["y quantile (theta) / x quantile (tau)"] + [str(t) for t in grid]
    rows = [[str(th)] + [f(v, 4) for v in B1[i]] for i, th in enumerate(grid)]
    tabs = [table(f"Quantile-on-quantile slopes: effect of {x} on {y}", hdr, rows,
                  "Rows are quantiles theta of the dependent variable, columns quantiles tau of the explanatory variable. "
                  f"Gaussian kernel weights on the empirical distribution of {x}, bandwidth h = {h}.")]
    cmp_rows = [[str(th), f(qb), f(np.mean(B1[i])), f(np.mean(B1[i]) - qb)] for i, (th, qb) in enumerate(zip(grid, qr_b))]
    tabs.append(table("Check: quantile regression against the average of the quantile-on-quantile slopes",
                      ["y quantile (theta)", "Quantile regression slope", "Average QQ slope over tau", "Difference"], cmp_rows,
                      "Sim and Zhou (2015): averaging the QQ slopes over the quantiles of x should come close to the standard "
                      "quantile regression slope; a large gap is a warning about the bandwidth or the sample size."))
    if lag_y:
        tabs.append(table(f"Quantile-on-quantile coefficients on {y}(-1)", hdr, [[str(th)] + [f(v, 4) for v in A[i]] for i, th in enumerate(grid)]))
    pick = [t for t in grid if t in (0.1, 0.5, 0.9)] or [grid[0], grid[len(grid) // 2], grid[-1]]
    charts = [chart(f"QQ slope by quantile of {y}, for low, middle and high quantiles of {x}", [str(t) for t in grid],
                    [(f"tau = {t} of {x}", B1[:, grid.index(t)]) for t in pick] + [("Quantile regression", qr_b)], f"quantile of {y}", "slope"),
              chart(f"QQ slope by quantile of {x}, for low, middle and high quantiles of {y}", [str(t) for t in grid],
                    [(f"theta = {t} of {y}", B1[grid.index(t), :]) for t in pick], f"quantile of {x}", "slope")]
    notes = [f"Quantile-on-quantile regression (Sim and Zhou 2015): for each quantile theta of {y} and each quantile tau of {x}, "
             f"a quantile regression of {y}(t) on {x}(t) - {x}_tau" + (f" and {y}(t-1)" if lag_y else "") +
             f", weighting each period by how close {x}(t) is to its tau quantile. The slope beta1(theta, tau) says how {y} at "
             f"its theta quantile responds when {x} is near its tau quantile.",
             "The method is descriptive: it reports conditional associations and no standard errors; use it to show where in "
             "the two distributions the relation is strong, not as a causal estimate."]
    i_lo, i_hi = 0, len(grid) - 1
    summary = [stat("Observations", len(Y)), stat("Grid", f"{len(grid)} x {len(grid)}"),
               stat("Slope, low y and low x", float(B1[i_lo, i_lo])), stat("Slope, high y and high x", float(B1[i_hi, i_hi]))]
    return result("qq", f"Quantile-on-quantile: {y} on {x}", len(Y), summary, tabs, charts, notes)


# ------------------------------------------------------------------------------------------------ Fourier tests
def _fourier(T, k):
    t = np.arange(1, T + 1, dtype=float)
    return np.column_stack([np.sin(2 * np.pi * k * t / T), np.cos(2 * np.pi * k * t / T)])


def _ols(Y, X):
    b, *_ = np.linalg.lstsq(X, Y, rcond=None)
    e = Y - X @ b
    return b, e


def _fadf_reg(y, k, p, trend, start=None):
    """Fourier ADF regression: dy(t) on y(t-1), 1, [t], sin, cos, dy(t-1..t-p). Returns tau, F(sin, cos), ssr, nobs, k_regs."""
    T = len(y)
    dy = np.diff(y)
    S = _fourier(T, k)
    s = max(p, 0) if start is None else start
    idx = np.arange(s + 1, T)                     # equation dates t (dy[t-1] = y[t] - y[t-1])
    cols = [y[idx - 1], np.ones(len(idx))] + ([idx.astype(float) + 1] if trend else []) + [S[idx, 0], S[idx, 1]]
    cols += [dy[idx - 1 - j] for j in range(1, p + 1)]
    X = np.column_stack(cols)
    Y = dy[idx - 1]
    b, e = _ols(Y, X)
    n, m = X.shape
    ssr = float(e @ e)
    s2 = ssr / (n - m)
    XtXi = np.linalg.inv(X.T @ X)
    tau = b[0] / np.sqrt(s2 * XtXi[0, 0])
    j = 3 if trend else 2
    R = XtXi[j:j + 2, j:j + 2]
    F = float(b[j:j + 2] @ np.linalg.solve(R, b[j:j + 2]) / 2 / s2)
    return float(tau), F, ssr, n, m


def fadf_select(y, trend, kmax=5, pmax=8):
    """Lag p by BIC (at each k, on a common sample) and frequency k by the smallest SSR (Enders and Lee 2012)."""
    best = None
    for k in range(1, kmax + 1):
        bic_best = None
        for p in range(0, pmax + 1):
            _, _, ssr, n, m = _fadf_reg(y, k, p, trend, start=pmax)
            bic = n * np.log(ssr / n) + m * np.log(n)
            if bic_best is None or bic < bic_best[0]:
                bic_best = (bic, p, ssr)
        if best is None or bic_best[2] < best[2]:
            best = (k, bic_best[1], bic_best[2])
    return best[0], best[1]


def _kpss_stat(e, lags):
    T = len(e)
    S = np.cumsum(e)
    s2 = e @ e / T
    for j in range(1, lags + 1):
        s2 += 2 * (1 - j / (lags + 1)) * (e[j:] @ e[:-j]) / T
    return float(S @ S / (T ** 2 * s2))


def fkpss_stat(y, k, trend, lags):
    T = len(y)
    X = np.column_stack([np.ones(T)] + ([np.arange(1, T + 1, dtype=float)] if trend else []) + ([_fourier(T, k)] if k else []))
    _, e = _ols(y, X)
    return _kpss_stat(e, lags), float(e @ e)


def fkpss_select(y, trend, kmax=5):
    return min(range(1, kmax + 1), key=lambda k: fkpss_stat(y, k, trend, 0)[1])


def _cv(draws, lower=True):
    q = [1, 5, 10] if lower else [99, 95, 90]
    return [float(np.percentile(draws, v)) for v in q]


def sim_fadf(T, k, trend, sims, rng, kmax=5, p=0, fixed_k=False):
    """Null distributions of the Fourier ADF tau (at frequency k) and of the F test of the Fourier terms, from random
    walks, with the same lag order p as the observed regression. When the frequency was chosen by the smallest SSR
    (fixed_k False) the observed F is the largest F over 1..kmax, so each draw is that maximum as well; with a fixed
    frequency each draw is the F at k."""
    tau, F = np.empty(sims), np.empty(sims)
    for i in range(sims):
        y = np.cumsum(rng.standard_normal(T))
        tau[i], Fk = _fadf_reg(y, k, p, trend)[:2]
        F[i] = Fk if fixed_k else max([Fk] + [_fadf_reg(y, kk, p, trend)[1] for kk in range(1, kmax + 1) if kk != k])
    return tau, F


def sim_fkpss(T, k, trend, lags, sims, rng):
    return np.array([fkpss_stat(rng.standard_normal(T), k, trend, lags)[0] for _ in range(sims)])


def fourier_ur(df, spec):
    y = need(spec, "y", "series")
    d, labels = _series_frame(df, spec, [y])
    x = d[y].to_numpy(float)
    T = len(x)
    if T < 50:
        raise OESError("Fourier unit-root tests need at least 50 observations.")
    trend = str(spec.get("trend", "c")) == "ct"
    kmax = int_option(spec, "kmax", 5, 1, 5, "Largest frequency")
    pmax = int_option(spec, "maxlag", 8, 0, 24, "Maximum lag")
    sims = int_option(spec, "sims", 1000, 100, 10000, "Simulation replications")
    rng = np.random.default_rng(int(spec.get("seed") or 0))
    kf = spec.get("k")
    if kf in (None, "", "auto"):
        k, p = fadf_select(x, trend, kmax, pmax)
        kk = fkpss_select(x, trend, kmax)
    else:
        k = kk = int_option(spec, "k", 1, 1, 5, "Frequency k")
        p = min(range(0, pmax + 1), key=lambda pp: (lambda r: r[3] * np.log(r[2] / r[3]) + r[4] * np.log(r[3]))(_fadf_reg(x, k, pp, trend, start=pmax)))
    tau, F, ssr, n, m = _fadf_reg(x, k, p, trend)
    kF = k
    if kf in (None, "", "auto"):
        # the null draws are the largest F over k = 1..kmax at lag p, so the observed F is that same statistic,
        # reported with the frequency that gives it
        for kj in range(1, kmax + 1):
            Fj = _fadf_reg(x, kj, p, trend)[1] if kj != k else F
            if Fj > F:
                F, kF = Fj, kj
    lags = int(4 * (T / 100) ** 0.25)
    ks, _ = fkpss_stat(x, kk, trend, lags)
    tau_d, F_d = sim_fadf(T, k, trend, sims, rng, kmax, p=p, fixed_k=kf not in (None, "", "auto"))
    ks_d = sim_fkpss(T, kk, trend, lags, sims, rng)
    cv_t, cv_F, cv_k = _cv(tau_d), _cv(F_d, False), _cv(ks_d, False)
    p_t, p_F, p_k = float(np.mean(tau_d <= tau)), float(np.mean(F_d >= F)), float(np.mean(ks_d >= ks))
    # the linear counterparts, without the Fourier terms
    from statsmodels.tsa.stattools import adfuller, kpss
    a = adfuller(x, maxlag=pmax, regression="ct" if trend else "c", autolag="BIC")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kp = kpss(x, regression="ct" if trend else "c", nlags=lags)
    det = "constant and trend" if trend else "constant"
    rows = [["Fourier ADF (Enders-Lee 2012)", "unit root", k, p, f(tau, 4), f(cv_t[0], 3), f(cv_t[1], 3), f(cv_t[2], 3), f(p_t, 4),
             "reject" if tau < cv_t[1] else "do not reject"],
            ["F test of the Fourier terms (in the Fourier ADF)", "no Fourier terms (linear)", kF, p, f(F, 4), f(cv_F[0], 3), f(cv_F[1], 3), f(cv_F[2], 3), f(p_F, 4),
             "reject" if F > cv_F[1] else "do not reject"],
            ["Fourier KPSS (Becker-Enders-Lee 2006)", "stationary", kk, lags, f(ks, 4), f(cv_k[0], 4), f(cv_k[1], 4), f(cv_k[2], 4), f(p_k, 4),
             "reject" if ks > cv_k[1] else "do not reject"],
            ["ADF (no Fourier terms)", "unit root", "-", int(a[2]), f(a[0], 4), f(a[4]["1%"], 3), f(a[4]["5%"], 3), f(a[4]["10%"], 3), f(a[1], 4),
             "reject" if a[1] < .05 else "do not reject"],
            ["KPSS (no Fourier terms)", "stationary", "-", lags, f(kp[0], 4), f(kp[3]["1%"], 3), f(kp[3]["5%"], 3), f(kp[3]["10%"], 3), None,
             "reject" if kp[0] > kp[3]["5%"] else "do not reject"]]
    tabs = [table(f"Fourier unit-root and stationarity tests: {y} ({det})",
                  ["Test", "H0", "Frequency k", "Lags", "Statistic", "1% cv", "5% cv", "10% cv", "Simulated p", "At 5%"], rows,
                  f"Critical values and p-values of the Fourier tests are simulated for this sample size, frequency and lag order ({sims} replications). "
                  + ("The frequency was fixed, so the F test is compared with the F at that frequency."
                     if kf not in (None, "", "auto") else
                     "The F test uses the largest F over k = 1 to the maximum frequency, as k is chosen by the smallest SSR."))]
    for nm, st_, pv in (("Fourier ADF", tau, p_t), ("F test (Fourier terms)", F, p_F), ("Fourier KPSS", ks, p_k)):
        test_row(nm, st_, pv)
    # fitted Fourier component of the level (for the chart)
    X = np.column_stack([np.ones(T)] + ([np.arange(1, T + 1, dtype=float)] if trend else []) + [_fourier(T, k)])
    b, _ = _ols(x, X)
    charts = [chart(f"{y} and its Fourier deterministic component (k = {k})", labels, [(y, x), ("Fourier fit", X @ b)], spec.get("time") or "", y)]
    notes = ["A few low-frequency sine and cosine terms approximate smooth structural breaks of unknown number and form "
             "(Enders and Lee 2012; Becker, Enders and Lee 2006). The frequency k is chosen by the smallest residual sum of squares. "
             "If the F test does not reject, the Fourier terms are not needed and the ordinary ADF and KPSS tests are preferred.",
             "The Fourier ADF and KPSS have opposite null hypotheses: a series is clearly stationary around smooth breaks when the "
             "Fourier ADF rejects and the Fourier KPSS does not."]
    summary = [stat("Observations", T), stat("Fourier ADF statistic", tau), stat("Frequency k (ADF)", int(k)), stat("Fourier KPSS statistic", ks)]
    return result("fourier_ur", f"Fourier unit-root tests: {y}", T, summary, tabs, charts, notes)


def fshin_stat(y, X, k, trend, q, lags):
    """Tsong et al. (2016): KPSS-type statistic of the DOLS residuals of y on deterministic terms, Fourier terms (k > 0), x and
    leads and lags of dx. Returns the statistic, the coefficients on x, the SSR and the fitted deterministic part."""
    T = len(y)
    dX = np.vstack([np.full((1, X.shape[1]), np.nan), np.diff(X, axis=0)])
    idx = np.arange(q + 1, T - q)
    D = [np.ones(T)] + ([np.arange(1, T + 1, dtype=float)] if trend else [])
    if k:
        D.append(_fourier(T, k))
    D = np.column_stack(D)
    leads = [dX[idx + j] for j in range(-q, q + 1)]
    Z = np.column_stack([D[idx], X[idx]] + leads)
    b, e = _ols(y[idx], Z)
    nd = D.shape[1]
    return _kpss_stat(e, lags), b[nd:nd + X.shape[1]], float(e @ e), b[:nd], idx


def fourier_coint(df, spec):
    y = need(spec, "y", "dependent variable")
    xs = as_list(need(spec, "x", "regressors"))
    distinct([y], xs)
    d, labels = _series_frame(df, spec, [y] + xs)
    yv, Xv = d[y].to_numpy(float), d[xs].to_numpy(float)
    T = len(yv)
    if T < 50:
        raise OESError("The Fourier cointegration test needs at least 50 observations.")
    if len(xs) > 4:
        raise OESError("Use at most four regressors.")
    trend = str(spec.get("trend", "c")) == "ct"
    q = int_option(spec, "leads", 2, 0, 6, "Leads and lags of the differences")
    kmax = int_option(spec, "kmax", 3, 1, 5, "Largest frequency")
    sims = int_option(spec, "sims", 1000, 100, 10000, "Simulation replications")
    rng = np.random.default_rng(int(spec.get("seed") or 0))
    lags = int(4 * (T / 100) ** 0.25)
    k = min(range(1, kmax + 1), key=lambda kk: fshin_stat(yv, Xv, kk, trend, q, lags)[2])
    s, beta, ssr1, dcoef, idx = fshin_stat(yv, Xv, k, trend, q, lags)
    s0, beta0, ssr0, _, _ = fshin_stat(yv, Xv, 0, trend, q, lags)
    n = len(idx)
    npar = (2 if trend else 1) + 2 + Xv.shape[1] * (2 * q + 2)
    if n - npar < 10:
        raise OESError(f"The cointegrating regression has {npar} coefficients but only {n} usable observations; "
                       "use fewer regressors or fewer leads and lags.")
    Fst = ((ssr0 - ssr1) / 2) / (ssr1 / (n - npar))
    m = Xv.shape[1]
    draws, draws0 = np.empty(sims), np.empty(sims)
    for i in range(sims):
        Xs = np.cumsum(rng.standard_normal((T, m)), axis=0)
        ys = Xs.sum(1) + rng.standard_normal(T)
        draws[i] = fshin_stat(ys, Xs, k, trend, q, lags)[0]
        draws0[i] = fshin_stat(ys, Xs, 0, trend, q, lags)[0]
    cv, cv0 = _cv(draws, False), _cv(draws0, False)
    p1, p0 = float(np.mean(draws >= s)), float(np.mean(draws0 >= s0))
    det = "constant and trend" if trend else "constant"
    rows = [["Fourier Shin (Tsong et al. 2016)", k, f(s, 4), f(cv[0], 4), f(cv[1], 4), f(cv[2], 4), f(p1, 4), "reject" if s > cv[1] else "do not reject"],
            ["Shin (1994), no Fourier terms", "-", f(s0, 4), f(cv0[0], 4), f(cv0[1], 4), f(cv0[2], 4), f(p0, 4), "reject" if s0 > cv0[1] else "do not reject"]]
    test_row("Fourier Shin cointegration", s, p1)
    test_row("Shin cointegration", s0, p0)
    tabs = [table(f"Fourier cointegration test (H0: cointegration; {det})",
                  ["Test", "Frequency k", "Statistic", "1% cv", "5% cv", "10% cv", "Simulated p", "At 5%"], rows,
                  f"KPSS-type statistic of the dynamic OLS residuals ({q} leads and lags of the differenced regressors; Bartlett "
                  f"long-run variance with {lags} lags). Critical values simulated for this sample size, frequency and number of "
                  f"regressors ({sims} replications)."),
            tests_table([test_row(f"F test of the Fourier terms (2, {n - npar} df)", Fst, float(stats.f.sf(Fst, 2, n - npar)),
                                  "H0: no Fourier terms; the F distribution is approximate here", dist="F", df=(2, n - npar))],
                        "Are the Fourier terms needed?"),
            table("Dynamic OLS cointegrating coefficients", ["Variable", "With Fourier terms", "Without"],
                  [[x, f(b1), f(b0)] for x, b1, b0 in zip(xs, beta, beta0)])]
    Dfull = np.column_stack([np.ones(T)] + ([np.arange(1, T + 1, dtype=float)] if trend else []) + [_fourier(T, k)])
    resid_like = yv - Xv @ beta
    charts = [chart(f"{y} - x'beta and the fitted Fourier intercept (k = {k})", labels, [("y - x'beta", resid_like), ("Fourier intercept", Dfull @ dcoef)],
                    spec.get("time") or "", "level")]
    notes = ["The Fourier cointegration test of Tsong, Lee, Tsai and Hu (2016) lets the intercept of the cointegrating relation "
             "shift smoothly, approximated by sine and cosine terms at frequency k (chosen by the smallest SSR). Its null "
             "hypothesis is cointegration: a rejection is evidence against a stable long-run relation even with smooth breaks.",
             "The Fourier terms make the test robust to gradual breaks that would make the ordinary Shin test reject cointegration wrongly."]
    summary = [stat("Observations", n), stat("Frequency k", int(k)), stat("Fourier Shin statistic", s), stat("5% critical value", cv[1])]
    return result("fourier_coint", f"Fourier cointegration test: {y}", n, summary, tabs, charts, notes)
