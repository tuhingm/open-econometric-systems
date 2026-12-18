"""Long-run estimators for heterogeneous panels, written out in plain NumPy.

  * lrcov: Bartlett (Newey-West) kernel long-run covariance with the automatic bandwidth of Newey and West (1994), coded to
    reproduce arch.covariance.kernel.Bartlett (center=False, force_int=True).
  * fmols / ccr: Fully Modified OLS (Phillips and Hansen 1990) and Canonical Cointegrating Regression (Park 1992) for one
    time series, coded to reproduce arch.unitroot.cointegration.FullyModifiedOLS and CanonicalCointegratingReg with their
    defaults (Bartlett kernel, automatic integer bandwidth, residuals of the x equation from the levels).
  * group_mean: Pedroni's (2001) group-mean panel FMOLS or CCR: the unit estimates are averaged and the panel t statistic is
    sum_i t_i / sqrt(N).
  * amg: the augmented mean group estimator (Eberhardt and Teal 2010; Bond and Eberhardt 2013). A pooled regression in first
    differences with first-differenced year dummies gives the common dynamic process mu_t (the dummy coefficients, a level
    series with mu = 0 in the first period); mu_t then enters every unit's levels regression as an extra regressor (or is
    subtracted from y, "imposed with a unit coefficient"), and the unit slopes are averaged as in the mean group estimator.
"""
import numpy as np
import pandas as pd


def lrcov(e, bandwidth=None):
    """Short-run, one-sided and long-run covariance of the columns of e (not demeaned) and the bandwidth used."""
    e = np.asarray(e, float)
    if e.ndim == 1:
        e = e[:, None]
    n, k = e.shape
    if bandwidth is None:
        v = e.sum(1)
        m = int(np.ceil(4 * (n / 100) ** (2 / 9)))
        f0 = fq = 0.0
        for j in range(m + 1):
            s = float(v[j:] @ v[:n - j]) / n
            sc = 2.0 if j else 1.0
            f0 += sc * s
            fq += sc * j * s
        alpha = (fq / f0) ** 2
        bw = min(float(np.ceil(1.1447 * (alpha * n) ** (1 / 3))), n - 1.0)
    else:
        bw = float(bandwidth)
    bw = float(int(np.ceil(bw)))
    w = (bw + 1 - np.arange(int(bw + 1))) / (bw + 1)
    sr = e.T @ e / n
    oss = np.zeros((k, k))
    for i in range(1, len(w)):
        oss += w[i] * (e[i:].T @ e[:-i]) / n
    return dict(short=sr, one_sided=sr + oss, long=sr + oss + oss.T, bandwidth=bw)


def _design(x, trend):
    cols = [x]
    if trend in ("c", "ct"):
        cols.append(np.ones((len(x), 1)))
    if trend == "ct":
        cols.append(np.arange(1, len(x) + 1, dtype=float)[:, None])
    return np.column_stack(cols)


def _first_step(y, x, trend, bandwidth):
    Z = _design(x, trend)
    b = np.linalg.lstsq(Z, y, rcond=None)[0]
    u = y - Z @ b
    tr = _design(np.zeros((len(x), 0)), trend)
    eps = x - tr @ np.linalg.lstsq(tr, x, rcond=None)[0] if tr.shape[1] else x
    eta = np.column_stack([u[1:], np.diff(eps, axis=0)])
    return lrcov(eta, bandwidth), eta, b[:x.shape[1]]


def fmols(y, x, trend="c", bandwidth=None):
    """FMOLS: coefficients (x first, then the deterministic terms), their covariance, the long-run residual variance and bandwidth."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    c, eta, _ = _first_step(y, x, trend, bandwidth)
    O, L = c["long"], c["one_sided"]
    O12, O22i = O[:1, 1:], np.linalg.inv(O[1:, 1:])
    ydot = y[1:] - eta[:, 1:] @ O22i @ O12.ravel()
    L12dot = L[:1, 1:] - O12 @ O22i @ L[1:, 1:]
    Z = _design(x, trend)[1:]
    n, p = Z.shape
    bias = np.zeros(p)
    bias[:x.shape[1]] = L12dot.ravel()
    ZZi = np.linalg.inv(Z.T @ Z)
    beta = ZZi @ (Z.T @ ydot - n * bias)
    o112 = float(O[0, 0] - (O12 @ O22i @ O12.T)[0, 0])
    return dict(beta=beta, V=o112 * ZZi, omega=o112, bandwidth=c["bandwidth"], nobs=n)


def ccr(y, x, trend="c", bandwidth=None):
    """CCR: same output as fmols."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    c, eta, b0 = _first_step(y, x, trend, bandwidth)
    O, L, S = c["long"], c["one_sided"], c["short"]
    L2 = L[:, 1:]
    Si = np.linalg.inv(S)
    xs = x[1:] - eta @ (Si @ L2)
    O12, O22i = O[:1, 1:], np.linalg.inv(O[1:, 1:])
    bias = np.zeros(1 + x.shape[1])
    bias[1:] = (O22i @ O12.T).ravel()
    ys = y[1:] - eta @ (Si @ L2 @ b0 + bias)
    Z = _design(xs, trend)
    beta = np.linalg.lstsq(Z, ys, rcond=None)[0]
    o112 = float(O[0, 0] - (O12 @ O22i @ O12.T)[0, 0])
    return dict(beta=beta, V=o112 * np.linalg.inv(Z.T @ Z), omega=o112, bandwidth=c["bandwidth"], nobs=len(ys))


def group_mean(d, unit, y, x, method="fmols", trend="c"):
    """Unit-by-unit FMOLS or CCR and Pedroni's group-mean averages. d is sorted by unit and time."""
    fn = fmols if method == "fmols" else ccr
    k = len(x)
    B, Tst, info = [], [], []
    for i, g in d.groupby(unit, sort=False):
        if len(g) < k + 6:
            continue
        r = fn(g[y].to_numpy(float), g[x].to_numpy(float), trend)
        se = np.sqrt(np.clip(np.diag(r["V"]), 0, None))
        B.append(r["beta"][:k])
        Tst.append(r["beta"][:k] / se[:k])
        info.append((i, r["nobs"], r["bandwidth"], r["omega"]))
    if len(B) < 2:
        raise ValueError("fewer than two units have enough periods")
    B, Tst = np.array(B), np.array(Tst)
    N = len(B)
    return dict(beta=B.mean(0), t=Tst.sum(0) / np.sqrt(N), unit_beta=B, unit_t=Tst, units=info, n=N,
                se_mg=B.std(0, ddof=1) / np.sqrt(N))


def common_process(d, unit, time, y, x):
    """First stage of AMG: pooled OLS of dy on dx and first-differenced year dummies; returns mu_t by time index (mu = 0 first)."""
    times = np.sort(d[time].unique())
    pos = {t: j for j, t in enumerate(times)}
    T = len(times)
    rows, Y = [], []
    for _, g in d.groupby(unit, sort=False):
        tt = g[time].to_numpy()
        yy, xx = g[y].to_numpy(float), g[x].to_numpy(float)
        for j in range(1, len(g)):
            if pos[tt[j]] - pos[tt[j - 1]] != 1:
                continue                    # first differences only between adjacent periods
            dd = np.zeros(T - 1)
            a, b = pos[tt[j]], pos[tt[j - 1]]
            if a >= 1:
                dd[a - 1] += 1.0
            if b >= 1:
                dd[b - 1] -= 1.0
            rows.append(np.concatenate([xx[j] - xx[j - 1], dd]))
            Y.append(yy[j] - yy[j - 1])
    X, Y = np.array(rows), np.array(Y)
    coef = np.linalg.lstsq(X, Y, rcond=None)[0]
    mu = np.concatenate([[0.0], coef[len(x):]])
    return pd.Series(mu, index=times), coef[:len(x)]


def amg(d, unit, time, y, x, imposed=False, trend=False):
    """AMG: dict with the mean-group coefficients and their nonparametric standard errors, the unit estimates and mu_t."""
    mu, pooled = common_process(d, unit, time, y, x)
    names = list(x) + ([] if imposed else ["cdp"]) + (["trend"] if trend else []) + ["_cons"]
    U, rm = [], []
    for i, g in d.groupby(unit, sort=False):
        m = mu.reindex(g[time]).to_numpy(float)
        yy = g[y].to_numpy(float) - (m if imposed else 0.0)
        cols = [g[x].to_numpy(float)]
        if not imposed:
            cols.append(m[:, None])
        if trend:
            cols.append(np.arange(len(g), dtype=float)[:, None])
        cols.append(np.ones((len(g), 1)))
        Z = np.column_stack(cols)
        if len(g) <= Z.shape[1] + 1:
            continue
        b = np.linalg.lstsq(Z, yy, rcond=None)[0]
        e = yy - Z @ b
        U.append(pd.Series(b, index=names, name=i))
        rm.append(np.sqrt(e @ e / len(e)))
    if len(U) < 2:
        raise ValueError("fewer than two units have enough periods")
    U = pd.DataFrame(U)
    coef = U.mean()
    se = U.std(ddof=1) / np.sqrt(len(U))
    return dict(coef=coef, se=se, units=U, mu=mu, pooled_fd=pooled, n=len(U), rmse=float(np.mean(rm)))
