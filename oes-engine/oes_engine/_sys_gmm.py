"""System GMM (Arellano and Bover 1995; Blundell and Bond 1998) for dynamic panel models, written out in plain NumPy.

    result = sys_gmm(df, unit="firm", time="t", y="n", lags_y=1, exog=["w", "k"], endog=[], gmm_lags=(2, None),
                     collapse=False, steps=2, level=True)

Model:  y(i,t) = a1*y(i,t-1) + ... + b'x(i,t) + c'w(i,t) + time effects + constant + fixed effect(i) + error(i,t)

Two sets of equations are stacked for every unit:
  * equations in first differences, which remove the fixed effect; the lagged dependent variable (and every regressor in
    endog) is instrumented with its own levels dated t-first ... t-last ("GMM-style", one column per period and lag, or one
    column per lag when collapse=True);
  * equations in levels, which keep the fixed effect; they are instrumented with the first difference dated t-first+1
    (Delta y(t-1) when first = 2), valid when changes in y are uncorrelated with the fixed effect (the Blundell-Bond
    initial-conditions assumption).
The exogenous regressors (and the time dummies) are "IV-style" instruments: one column holding their first difference in the
differenced equations and their level in the level equations. The constant enters the level equations only.
With level=False only the differenced equations are used (difference GMM).

The level equations start one period earlier than the differenced equations (they need one fewer lag); in that first
period the GMM-style level instrument is missing and only the IV-style instruments and the constant apply. This is the
convention of Stata's xtabond2 and of the Python package pydynpd.

One-step estimator: weighting matrix (sum_i Z_i' H Z_i)^-1 with H the covariance of the stacked errors under i.i.d.
errors (2 and -1 on the differenced block, the identity on the level block and the cross-covariances between them, as
xtabond2's default). Two-step estimator: weighting matrix (sum_i Z_i' u_i u_i' Z_i)^-1 from the one-step residuals and
standard errors with the Windmeijer (2005) finite-sample correction. One-step standard errors are robust to
heteroskedasticity and within-unit correlation.

Tests: Arellano-Bond AR(1) and AR(2) in the differenced residuals, the Hansen J test from the two-step estimator, the
Sargan test from the one-step estimator, and difference-in-Hansen tests for the level-equation instruments and for the
IV-style instruments (the full model against the model without that group).
"""
import numpy as np
import pandas as pd
from scipy import stats


def _build(df, unit, time, y, lags_y, exog, endog, first, last, collapse, level, dummies):
    """Stacked rows: for every unit the differenced equations, then (system GMM) the level equations."""
    gmm_vars = [y] + list(endog)
    regs = list(exog) + list(endog)
    units = []
    for i, g in df.groupby(unit, sort=False):
        val = {v: dict(zip(g[time].astype(int), g[v].astype(float))) for v in [y] + regs}
        periods = sorted(val[y])

        def ok(t, ky, kx):
            return (all(np.isfinite(val[y].get(t - k, np.nan)) for k in range(ky))
                    and all(np.isfinite(val[v].get(t - k, np.nan)) for v in regs for k in range(kx)))
        deqs = [t for t in periods if ok(t, lags_y + 2, 2)]
        leqs = [t for t in periods if ok(t, lags_y + 1, 1)] if level else []
        if deqs or leqs:
            units.append((i, deqs, leqs, val))
    if not units:
        raise ValueError("no unit has enough consecutive periods")
    periods_used = sorted({t for _, d, l, _ in units for t in (l if level else d)})
    dums = periods_used[1:] if dummies else []
    xnames = [f"L{k}.{y}" for k in range(1, lags_y + 1)] + regs + [f"t_{p}" for p in dums] + (["_cons"] if level else [])

    def lev(val, v, s):
        x = val[v].get(s, np.nan)
        return x if np.isfinite(x) else None

    def gmm_lags(val, v, t):
        out, k = [], first
        lo = min(val[v])
        while (last is None or k <= last) and t - k >= lo:
            if lev(val, v, t - k) is not None:
                out.append(k)
            k += 1
        return out

    def dlev(val, v, t):
        a, b = lev(val, v, t - first + 1), lev(val, v, t - first)
        return None if a is None or b is None else a - b

    # instrument columns, discovered from the data
    gcols, lcols = {}, {}
    for _, deqs, leqs, val in units:
        for t in deqs:
            for v in gmm_vars:
                for k in gmm_lags(val, v, t):
                    gcols.setdefault((v, k) if collapse else (v, t, k), len(gcols))
        for t in leqs:
            for v in gmm_vars:
                if dlev(val, v, t) is not None:
                    lcols.setdefault(v if collapse else (v, t), len(lcols))
    iv = list(exog) + [f"t_{p}" for p in dums]
    n_g, n_l, n_iv = len(gcols), len(lcols), len(iv)
    width = n_g + n_l + n_iv + (1 if level else 0)
    blocks = []
    for i, deqs, leqs, val in units:
        nd, nl = len(deqs), len(leqs)
        X = np.zeros((nd + nl, len(xnames))); Y = np.zeros(nd + nl); Z = np.zeros((nd + nl, width))
        kinds = np.array(["d"] * nd + ["l"] * nl)
        tt = np.array(deqs + leqs, dtype=int)
        for r, t in enumerate(deqs):
            Y[r] = val[y][t] - val[y][t - 1]
            row = [val[y][t - k] - val[y][t - k - 1] for k in range(1, lags_y + 1)] + [val[v][t] - val[v][t - 1] for v in regs]
            row += [(1.0 if t == p else 0.0) - (1.0 if t - 1 == p else 0.0) for p in dums]
            if level:
                row += [0.0]
            X[r] = row
            for v in gmm_vars:
                for k in gmm_lags(val, v, t):
                    Z[r, gcols[(v, k) if collapse else (v, t, k)]] = val[v][t - k]
            for j, w in enumerate(exog):
                Z[r, n_g + n_l + j] = val[w][t] - val[w][t - 1]
            for j, p in enumerate(dums):
                Z[r, n_g + n_l + len(exog) + j] = (1.0 if t == p else 0.0) - (1.0 if t - 1 == p else 0.0)
        for r, t in enumerate(leqs):
            q = nd + r
            Y[q] = val[y][t]
            X[q] = [val[y][t - k] for k in range(1, lags_y + 1)] + [val[v][t] for v in regs] + [1.0 if t == p else 0.0 for p in dums] + [1.0]
            for v in gmm_vars:
                dv = dlev(val, v, t)
                if dv is not None:
                    Z[q, n_g + lcols[v if collapse else (v, t)]] = dv
            for j, w in enumerate(exog):
                Z[q, n_g + n_l + j] = val[w][t]
            for j, p in enumerate(dums):
                Z[q, n_g + n_l + len(exog) + j] = 1.0 if t == p else 0.0
            Z[q, -1] = 1.0
        blocks.append(dict(unit=i, X=X, Y=Y, Z=Z, kind=kinds, t=tt))
    groups = dict(gmm_diff=list(range(n_g)), gmm_level=list(range(n_g, n_g + n_l)), iv=list(range(n_g + n_l, n_g + n_l + n_iv)),
                  cons=[width - 1] if level else [])
    return blocks, xnames, groups


def _H(b, level):
    """Covariance of the stacked errors of one unit under i.i.d. errors (unit variance)."""
    t, k = b["t"], b["kind"]
    n = len(t)
    H = np.zeros((n, n))
    for a in range(n):
        for c in range(n):
            if k[a] == "d" and k[c] == "d":
                H[a, c] = 2.0 if t[a] == t[c] else (-1.0 if abs(t[a] - t[c]) == 1 else 0.0)
            elif k[a] == "l" and k[c] == "l":
                H[a, c] = 1.0 if t[a] == t[c] else 0.0
            else:                               # E[(e_t - e_{t-1}) e_s] = 1 if s = t, -1 if s = t - 1
                td, tl = (t[a], t[c]) if k[a] == "d" else (t[c], t[a])
                H[a, c] = 1.0 if tl == td else (-1.0 if tl == td - 1 else 0.0)
    return H


def _gmm(blocks, cols, W):
    XZ = sum(b["X"].T @ b["Z"][:, cols] for b in blocks)
    ZY = sum(b["Z"][:, cols].T @ b["Y"] for b in blocks)
    A = np.linalg.pinv(XZ @ W @ XZ.T)
    beta = A @ XZ @ W @ ZY
    return beta, A, XZ


def _fit(blocks, cols, level):
    """One-step and two-step estimates on the instrument columns cols."""
    ZHZ = sum(b["Z"][:, cols].T @ _H(b, level) @ b["Z"][:, cols] for b in blocks)
    W1 = np.linalg.pinv(ZHZ)
    b1, A1, XZ = _gmm(blocks, cols, W1)
    u1 = [b["Y"] - b["X"] @ b1 for b in blocks]
    Zu1 = [b["Z"][:, cols].T @ u for b, u in zip(blocks, u1)]
    S1 = sum(np.outer(g, g) for g in Zu1)
    V1 = A1 @ XZ @ W1 @ S1 @ W1 @ XZ.T @ A1                         # robust one-step variance
    W2 = np.linalg.pinv(S1)
    b2, A2, _ = _gmm(blocks, cols, W2)
    u2 = [b["Y"] - b["X"] @ b2 for b in blocks]
    g2 = sum(b["Z"][:, cols].T @ u for b, u in zip(blocks, u2))
    # Windmeijer (2005): D_j = A2 X'Z W2 [sum_i Z_i'(x_ij u1_i' + u1_i x_ij')Z_i] W2 Z'u2
    k = len(b2)
    D = np.zeros((k, k))
    left = A2 @ XZ @ W2
    right = W2 @ g2
    for j in range(k):
        dS = sum(b["Z"][:, cols].T @ (np.outer(b["X"][:, j], u) + np.outer(u, b["X"][:, j])) @ b["Z"][:, cols] for b, u in zip(blocks, u1))
        D[:, j] = left @ dS @ right
    V2 = A2 + D @ A2 + A2 @ D.T + D @ V1 @ D.T
    hansen = float(g2 @ W2 @ g2)
    g1 = sum(Zu1)
    s2 = sum(float(u[b["kind"] == "d"] @ u[b["kind"] == "d"]) for b, u in zip(blocks, u1)) / (2 * sum((b["kind"] == "d").sum() for b in blocks))
    sargan = float(g1 @ W1 @ g1) / s2 if s2 > 0 else np.nan
    return dict(b1=b1, V1=V1, A1=A1, W1=W1, u1=u1, b2=b2, V2=V2, A2=A2, W2=W2, u2=u2, XZ=XZ, hansen=hansen, sargan=sargan)


def _ar(blocks, cols, beta, V, A, W, XZ, u, m):
    """Arellano-Bond test for order-m serial correlation in the residuals of the differenced equations."""
    num, s_ww, mid, wX = 0.0, 0.0, 0.0, 0.0
    parts = []
    for b, e in zip(blocks, u):
        d = b["kind"] == "d"
        ed, td, Xd = e[d], b["t"][d], b["X"][d]
        pos = {t: j for j, t in enumerate(td)}
        w = np.array([ed[pos[t - m]] if (t - m) in pos else 0.0 for t in td])
        num += w @ ed
        s_ww += (w @ ed) ** 2
        wX = wX + w @ Xd
        parts.append((b["Z"][:, cols].T @ e) * (ed @ w))
    var = s_ww - 2 * wX @ A @ XZ @ W @ sum(parts) + wX @ V @ wX
    z = num / np.sqrt(var) if var > 0 else np.nan
    return float(z), float(2 * stats.norm.sf(abs(z)))


def sys_gmm(df, unit, time, y, lags_y=1, exog=(), endog=(), gmm_lags=(2, None), collapse=False, steps=2, level=True, dummies=True):
    first, last = gmm_lags
    blocks, names, groups = _build(df, unit, time, y, lags_y, list(exog), list(endog), first, last, collapse, level, dummies)
    allc = [c for g in groups.values() for c in g]
    used = [c for c in allc if any(np.any(b["Z"][:, c] != 0) for b in blocks)]
    full = _fit(blocks, used, level)
    one = steps == 1
    beta = full["b1"] if one else full["b2"]
    V = full["V1"] if one else full["V2"]
    A = full["A1"] if one else full["A2"]
    W = full["W1"] if one else full["W2"]
    u = full["u1"] if one else full["u2"]
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    z = beta / se
    table = pd.DataFrame({"coef": beta, "std err": se, "z": z, "p-value": 2 * stats.norm.sf(np.abs(z))}, index=names)
    n_inst = len(used)
    k = len(beta)
    out = {"table": table, "names": names, "beta": beta, "V": V, "units": len(blocks),
           "nobs": int(sum((b["kind"] == "d").sum() for b in blocks)),
           "nobs_level": int(sum((b["kind"] == "l").sum() for b in blocks)), "instruments": n_inst,
           "ar1": _ar(blocks, used, beta, V, A, W, full["XZ"], u, 1), "ar2": _ar(blocks, used, beta, V, A, W, full["XZ"], u, 2),
           "hansen": (full["hansen"], n_inst - k, float(stats.chi2.sf(full["hansen"], n_inst - k))),
           "sargan": (full["sargan"], n_inst - k, float(stats.chi2.sf(full["sargan"], n_inst - k))),
           "periods": sorted({int(t) for b in blocks for t in b["t"]}), "diff_hansen": []}
    # difference-in-Hansen tests: drop one group of instruments, re-estimate, compare the two J statistics
    for label, grp in (("GMM instruments for the level equations", groups["gmm_level"]), ("IV-style instruments", groups["iv"])):
        g = [c for c in grp if c in used]
        rest = [c for c in used if c not in g]
        if not g:
            continue
        if len(rest) <= k:
            out["diff_hansen"].append((label, np.nan, len(rest) - k, np.nan, np.nan, len(g), np.nan))
            continue
        sub = _fit(blocks, rest, level)
        j_sub, df_sub = sub["hansen"], len(rest) - k
        dj = full["hansen"] - j_sub
        out["diff_hansen"].append((label, j_sub, df_sub, float(stats.chi2.sf(j_sub, df_sub)), dj, len(g), float(stats.chi2.sf(dj, len(g))) if dj >= 0 else np.nan))
    return out
