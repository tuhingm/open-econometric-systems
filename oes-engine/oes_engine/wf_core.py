"""Shared steps of the paper workflows: each workflow runs the chain of tests a paper using the method needs
(pre-tests, specification, the main estimation, diagnostics and robustness) on one dataset, and labels every table
with its step so the output reads in the order a paper reports it."""
import warnings

import numpy as np
from scipy import stats

from .core import f, table, test_row, tests_table

STEPS = {1: "Pre-tests", 2: "Specification", 3: "Estimation", 4: "Diagnostics", 5: "Robustness"}


def step(n, tab, name=None):
    """Prefix a table title with its step in the workflow."""
    tab["title"] = f"Step {n}, {(name or STEPS[n]).lower()}: {tab['title']}"
    return tab


def descriptives(d, names, labels=None):
    rows = []
    for v in names:
        x = d[v].to_numpy(float)
        x = x[~np.isnan(x)]
        if len(x) == 0:
            rows.append([v, 0, None, None, None, None, None, None])
            continue
        rows.append([v, len(x), f(x.mean(), 4), f(x.std(ddof=1), 4) if len(x) > 1 else None, f(x.min(), 4), f(x.max(), 4),
                     f(stats.skew(x), 3) if len(x) > 2 else None, f(stats.kurtosis(x, fisher=False), 3) if len(x) > 3 else None])
    note = f"Sample {labels[0]} to {labels[-1]}." if labels else None
    return table("Descriptive statistics", ["Variable", "Obs.", "Mean", "Std. dev.", "Min", "Max", "Skewness", "Kurtosis"], rows, note)


def integration_order(x, maxlag=None):
    """ADF (constant, and constant + trend) on the level and ADF on the first difference, KPSS on the level and
    Phillips-Perron on the level. Returns the table row and the order d (0, 1 or 2) chosen by the ADF tests."""
    from statsmodels.tsa.stattools import adfuller, kpss
    from .ts_extra import _pp
    from statsmodels.tsa.adfvalues import mackinnonp
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ac = adfuller(x, maxlag=maxlag, autolag="AIC", regression="c")
        at = adfuller(x, maxlag=maxlag, autolag="AIC", regression="ct")
        a1 = adfuller(np.diff(x), maxlag=maxlag, autolag="AIC", regression="c")
        try:
            k = kpss(x, regression="c", nlags="auto")[1]
        except Exception:
            k = np.nan
    q = int(4 * (len(x) / 100) ** (2 / 9))
    zt, _ = _pp(x, "c", q)
    pp = float(mackinnonp(zt, regression="c", N=1))
    lvl = min(ac[1], at[1])
    d = 0 if lvl < 0.05 else (1 if a1[1] < 0.05 else 2)
    concl = {0: "I(0)", 1: "I(1)", 2: "I(2) or more"}[d]
    if d == 0 and k < 0.05:
        concl = "I(0) by ADF, but KPSS rejects stationarity"
    elif d == 1 and k >= 0.05 and pp < 0.05:
        concl = "I(1) by ADF; KPSS and PP point to I(0)"
    return [f(ac[1], 4), f(at[1], 4), f(pp, 4), f(k, 4), f(a1[1], 4), concl], d


def unit_root_table(d, names, maxlag=None, note=None):
    rows, orders = [], {}
    for v in names:
        r, o = integration_order(d[v].to_numpy(float), maxlag)
        rows.append([v] + r)
        orders[v] = o
    base = ("ADF and Phillips-Perron H0: unit root; KPSS H0: stationary (its p-values are truncated at 0.01 and 0.10). "
            "Lags of the ADF test by AIC. The order of integration is decided by the ADF tests at 5%.")
    return table("Unit-root tests", ["Variable", "ADF level, constant: p", "ADF level, trend: p", "PP level: p", "KPSS level: p",
                                     "ADF first difference: p", "Order of integration"], rows,
                 base + (" " + note if note else "")), orders


def var_lag_table(Y, maxl, ic="aic", note=None):
    """Lag-order selection of an OLS VAR on a common sample. Returns the table and the chosen lag (at least 1)."""
    import pandas as pd
    from statsmodels.tsa.api import VAR
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        so = VAR(pd.DataFrame(Y)).select_order(maxl)
    rows = [[lag] + [f(so.ics[c][lag], 4) for c in ("aic", "bic", "hqic", "fpe")] for lag in range(len(so.ics["aic"]))]
    p = max(1, int(getattr(so, ic)))
    ch = {c: int(getattr(so, c)) for c in ("aic", "bic", "hqic", "fpe")}
    raised = f" {ic.upper()} chooses 0 lags; the workflow uses at least 1." if ch.get(ic, p) == 0 else ""
    tab = table("Lag-order selection", ["Lags", "AIC", "BIC", "HQIC", "FPE"], rows,
                f"Common sample, up to {maxl} lags. Chosen: AIC {ch['aic']}, BIC {ch['bic']}, HQIC {ch['hqic']}, FPE {ch['fpe']}." + raised + (" " + note if note else ""))
    return tab, p, ch


def used_lags(tab, p, spec, ic):
    """Add the lag order actually used to a lag-selection table's note."""
    chosen = spec.get("lags") in (None, "", "auto")
    tab["note"] = tab.get("note", "") + (f" Used: {p} lag(s), chosen by {ic.upper()}." if chosen else f" Used: {p} lag(s), as specified.")
    return tab


def var_fit(Y, p, const=True):
    """OLS VAR(p): returns the stacked coefficients (constant first), the lag matrices A_1..A_p and the residuals."""
    T, n = Y.shape
    X = np.column_stack(([np.ones(T - p)] if const else []) + [Y[p - j:T - j] for j in range(1, p + 1)])
    Yt = Y[p:]
    Bc = np.linalg.lstsq(X, Yt, rcond=None)[0]
    U = Yt - X @ Bc
    o = 1 if const else 0
    A = [Bc[o + j * n:o + (j + 1) * n, :].T for j in range(p)]
    return Bc, A, U, X


def companion(A):
    n, p = A[0].shape[0], len(A)
    C = np.zeros((n * p, n * p))
    C[:n] = np.hstack(A)
    if p > 1:
        C[n:, :-n] = np.eye(n * (p - 1))
    return C


def ma_coefs(A, H):
    n = A[0].shape[0]
    Psi = [np.eye(n)]
    for h in range(1, H + 1):
        Psi.append(sum(Psi[h - j] @ A[j - 1] for j in range(1, min(h, len(A)) + 1)))
    return np.array(Psi)


def var_simulate(Y, Bc, p, E, const=True):
    T, n = Y.shape
    Ys = np.zeros_like(Y)
    Ys[:p] = Y[:p]
    for t in range(p, T):
        x = np.concatenate(([np.ones(1)] if const else []) + [Ys[t - j] for j in range(1, p + 1)])
        Ys[t] = x @ Bc + E[t - p]
    return Ys


def stability_row(A):
    m = float(np.abs(np.linalg.eigvals(companion(A))).max())
    return test_row("Stability: largest root modulus", m, np.nan, "stable if below 1; a VAR in levels of I(1) variables has roots near 1")


def cusum(e, X):
    """Recursive-residual CUSUM test (Brown, Durbin and Evans 1975). Returns the scaled CUSUM path, the upper 5%
    boundary at each point (the lower one is its negative) and whether the path crosses the boundary."""
    from statsmodels.stats.diagnostic import recursive_olsresiduals
    import statsmodels.api as sm
    res = sm.OLS(e, X).fit()
    rr = recursive_olsresiduals(res, skip=X.shape[1] + 1)
    cs, bound = rr[5], rr[6]
    up = np.asarray(bound[1], float)
    path = np.asarray(cs, float)[-len(up):]          # statsmodels returns one more CUSUM point than boundary points
    cross = bool(np.any(np.abs(path) > up))
    return path, up, cross


def hac_wald(b, V, R, r=None):
    R = np.atleast_2d(R)
    r = np.zeros(R.shape[0]) if r is None else r
    d = R @ b - r
    W = float(d @ np.linalg.solve(R @ V @ R.T, d))
    return W, float(stats.chi2.sf(W, R.shape[0]))


def bai_ng(X, kmax):
    """Bai and Ng (2002) information criteria on standardised data (balanced). Returns the table and the k chosen
    by IC_p2 (at least 1)."""
    T, N = X.shape
    Z = (X - X.mean(0)) / X.std(0)
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    ev = s ** 2 / T
    C1 = (N + T) / (N * T) * np.log(N * T / (N + T))
    C2 = (N + T) / (N * T) * np.log(min(N, T))
    C3 = np.log(min(N, T)) / min(N, T)
    rows, best = [], {1: (0, np.inf), 2: (0, np.inf), 3: (0, np.inf)}
    V0 = float((Z ** 2).sum() / (N * T))
    for k in range(0, kmax + 1):
        if k:
            F = np.sqrt(T) * U[:, :k]
            Lm = Z.T @ F / T
            Vk = float(((Z - F @ Lm.T) ** 2).sum() / (N * T))
        else:
            Vk = V0
        vals = [np.log(Vk) + k * C1, np.log(Vk) + k * C2, np.log(Vk) + k * C3]
        for i, v in enumerate(vals, 1):
            if v < best[i][1]:
                best[i] = (k, v)
        rows.append([k, f(Vk, 4)] + [f(v, 4) for v in vals] + [f(100 * float(ev[:k].sum() / ev.sum()), 1) if k else 0.0])
    tab = table("Number of factors (Bai and Ng 2002)", ["Factors k", "Residual variance", "IC_p1", "IC_p2", "IC_p3", "Cumulative % of variance"], rows,
                f"Balanced panel of standardised series. Chosen: IC_p1 {best[1][0]}, IC_p2 {best[2][0]}, IC_p3 {best[3][0]}. With fewer than 20 series the criteria are only a guide.")
    return tab, max(1, best[2][0])


def forecast_table(actual, fcs, title, note=None, h=1):
    """RMSE and MAE of competing forecasts and Diebold-Mariano tests against the first (the model)."""
    from .ts_extra import _dm
    a = np.asarray(actual, float)
    names = list(fcs)
    base = np.asarray(fcs[names[0]], float)
    rows = []
    for nm in names:
        fc = np.asarray(fcs[nm], float)
        e = a - fc
        rmse, mae = float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e)))
        if nm == names[0]:
            rows.append([nm, f(rmse, 4), f(mae, 4), 1.0, None, None])
        else:
            d = (a - base) ** 2 - e ** 2
            dm, p = _dm(d, h)
            rows.append([nm, f(rmse, 4), f(mae, 4), f(float(np.sqrt(np.mean((a - base) ** 2))) / rmse, 4), f(dm, 3), f(p, 4)])
    return table(title, ["Forecast", "RMSE", "MAE", f"RMSE of {names[0]} relative to this", "Diebold-Mariano", "p-value"], rows,
                 (note + " " if note else "") + f"Diebold-Mariano tests (Harvey-Leybourne-Newbold correction) of equal squared-error loss against {names[0]}; "
                 f"a negative statistic means {names[0]} is more accurate.")
