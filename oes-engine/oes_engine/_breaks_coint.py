"""Break machinery for cointegrating regressions: the Maki (2012) test and Kejriwal-Perron (2010) type sup-F tests.

Maki (2012): residual-based test of no cointegration against cointegration with up to m breaks, found one at a time;
the statistic is the smallest ADF t-statistic over the steps. This is a port of the 'GAUSS/tspdlib' rule as written in
the R package makicoint 2.0.0 (segment with the smallest ADF t, break at the ADF-regression SSR minimiser). Critical
values: Maki (2012, Table 1) as transcribed in makicoint 2.0.0.

Kejriwal and Perron (2010): sup-F tests of no break against k breaks, and the sequential test of l against l + 1
breaks, in a cointegrating regression estimated by dynamic OLS. Break dates minimise the sum of squared residuals
over all partitions (Bai and Perron 2003 dynamic programme); the leads and lags of the differenced regressors do not
change across regimes (partial structural change, estimated by iterating between the break dates and their
coefficients). The F statistics are scaled by a long-run variance of the no-break residuals. Critical values were
simulated for this engine (see KP_CV), not copied from the paper.
"""
import numpy as np

from .core import OESError

# ---------------------------------------------------------------------------------------------- Maki (2012)
MAKI_TABLE = {   # model -> k (1..4) -> m (1..5) -> (1%, 5%, 10%)
    0: [[(-5.709, -4.602, -4.354), (-5.416, -4.892, -4.610), (-5.563, -5.083, -4.784), (-5.776, -5.230, -4.982), (-5.959, -5.426, -5.131)],
        [(-5.541, -5.004, -4.733), (-5.717, -5.211, -4.957), (-5.943, -5.392, -5.125), (-6.075, -5.550, -5.297), (-6.296, -5.760, -5.491)],
        [(-5.820, -5.341, -5.101), (-5.984, -5.517, -5.272), (-6.229, -5.704, -5.427), (-6.406, -5.871, -5.603), (-6.555, -6.038, -5.773)],
        [(-6.139, -5.650, -5.386), (-6.303, -5.839, -5.575), (-6.501, -5.992, -5.714), (-6.640, -6.132, -5.892), (-6.856, -6.306, -6.039)]],
    1: [[(-5.524, -5.038, -4.784), (-5.708, -5.196, -4.938), (-5.833, -5.373, -5.106), (-6.059, -5.508, -5.245), (-6.193, -5.699, -5.449)],
        [(-5.840, -5.359, -5.117), (-6.011, -5.518, -5.247), (-6.169, -5.691, -5.408), (-6.329, -5.831, -5.558), (-6.530, -5.993, -5.722)],
        [(-6.144, -5.645, -5.398), (-6.271, -5.796, -5.538), (-6.472, -5.957, -5.682), (-6.575, -6.086, -5.820), (-6.784, -6.250, -5.976)],
        [(-6.361, -5.913, -5.686), (-6.556, -6.055, -5.805), (-6.741, -6.214, -5.974), (-6.845, -6.373, -6.096), (-7.053, -6.494, -6.220)]],
    2: [[(-5.457, -4.895, -4.626), (-5.863, -5.363, -5.070), (-6.251, -5.703, -5.402), (-6.596, -6.011, -5.723), (-6.915, -6.357, -6.057)],
        [(-6.020, -5.558, -5.287), (-6.628, -6.093, -5.833), (-7.031, -6.516, -6.210), (-7.470, -6.872, -6.563), (-7.839, -7.288, -6.976)],
        [(-6.565, -6.035, -5.773), (-7.232, -6.702, -6.411), (-7.767, -7.155, -6.868), (-8.236, -7.625, -7.329), (-8.673, -8.110, -7.796)],
        [(-7.021, -6.520, -6.242), (-7.756, -7.244, -6.964), (-8.336, -7.803, -7.481), (-8.895, -8.292, -8.004), (-9.441, -8.869, -8.541)]],
    3: [[(-6.048, -5.541, -5.281), (-6.620, -6.100, -5.845), (-7.082, -6.524, -6.267), (-7.553, -7.009, -6.712), (-8.004, -7.414, -7.110)],
        [(-6.523, -6.055, -5.795), (-7.153, -6.657, -6.397), (-7.673, -7.145, -6.873), (-8.217, -7.636, -7.341), (-8.713, -8.129, -7.811)],
        [(-6.964, -6.464, -6.220), (-7.737, -7.201, -6.926), (-8.331, -7.743, -7.449), (-8.851, -8.269, -7.960), (-9.428, -8.800, -8.508)],
        [(-7.400, -6.911, -6.649), (-8.167, -7.638, -7.381), (-8.865, -8.254, -7.977), (-9.433, -8.871, -8.574), (-10.08, -9.482, -9.151)]],
}
MAKI_MODELS = {0: "level shift", 1: "level shift with trend", 2: "regime shift", 3: "regime shift with trend"}


def maki_cv(k, m, model):
    if not (1 <= k <= 4 and 1 <= m <= 5):
        return None
    return MAKI_TABLE[model][k - 1][m - 1]


def _xfixed(Y, X, model, fixed):
    n = len(Y)
    t = np.arange(1, n + 1, dtype=float)
    cols = [np.ones(n)] + [(np.arange(n) >= b).astype(float) for b in fixed]
    if model in (1, 3):
        cols.append(t)
        if model == 3:
            cols += [np.where(np.arange(n) >= b, t, 0.0) for b in fixed]
    cols += [X[:, j] for j in range(X.shape[1])]
    if model in (2, 3):
        for b in fixed:
            mask = (np.arange(n) >= b).astype(float)
            cols += [X[:, j] * mask for j in range(X.shape[1])]
    return np.column_stack(cols)


def _xcand(X, model, i):
    n = X.shape[0]
    mask = (np.arange(n) >= i).astype(float)
    cols = [mask]
    if model == 3:
        cols.append(np.where(mask > 0, np.arange(1, n + 1, dtype=float), 0.0))
    if model in (2, 3):
        cols += [X[:, j] * mask for j in range(X.shape[1])]
    return np.column_stack(cols)


def _resid(y, Z):
    b = np.linalg.lstsq(Z, y, rcond=None)[0]
    return y - Z @ b


def _adf_lag(e, lagrule, maxlags):
    n = len(e)
    dy = np.diff(e)
    if lagrule == "zero":
        return 0
    if lagrule == "fixed":
        return maxlags
    if lagrule == "tsig":
        for p in range(maxlags, 0, -1):
            if n - 1 - p < 3:
                continue
            Z = np.column_stack([e[p:n - 1]] + [dy[p - i:n - 1 - i] for i in range(1, p + 1)])
            ly = dy[p:n - 1]
            ZtZi = np.linalg.inv(Z.T @ Z)
            b = ZtZi @ Z.T @ ly
            r = ly - Z @ b
            s2 = r @ r / (len(ly) - Z.shape[1])
            if abs(b[p] / np.sqrt(s2 * ZtZi[p, p])) > 1.654:
                return p
        return 0
    best, bic = 0, np.inf
    for p in range(0, maxlags + 1):
        if n - 1 - p < 3:
            continue
        Z = np.column_stack([e[p:n - 1]] + [dy[p - i:n - 1 - i] for i in range(1, p + 1)])
        ly = dy[p:n - 1]
        b = np.linalg.lstsq(Z, ly, rcond=None)[0]
        r = ly - Z @ b
        no, npar = len(ly), Z.shape[1]
        ic = np.log(r @ r / no) + (2 if lagrule == "aic" else np.log(no)) * npar / no
        if ic < bic:
            bic, best = ic, p
    return best


def adf_tau(e, lagrule="tsig", maxlags=8):
    """ADF t on a residual without deterministic terms; returns tau, the ADF-regression SSR and the lag."""
    lag = _adf_lag(e, lagrule, maxlags)
    n = len(e)
    dy = np.diff(e)
    r0 = 1 + lag
    Z = np.column_stack([e[r0 - 1:n - 1]] + [dy[r0 - 1 - q:n - 1 - q] for q in range(1, lag + 1)])
    ly = dy[r0 - 1:n - 1]
    ZtZi = np.linalg.inv(Z.T @ Z)
    b = ZtZi @ Z.T @ ly
    r = ly - Z @ b
    ssr = float(r @ r)
    s2 = ssr / (len(ly) - Z.shape[1])
    return float(b[0] / np.sqrt(s2 * ZtZi[0, 0])), ssr, lag


def maki_test(Y, X, m, model=2, trim=0.10, lagrule="tsig", maxlags=8):
    """Returns the statistic, the sorted break positions (first observation of each new regime) and the lag used."""
    n = len(Y)
    tb = max(1, int(round(trim * n)))
    if m > n // (tb + 1) - 1:
        raise OESError(f"{m} breaks are not feasible with {n} observations and trimming {trim}; lower the number of breaks or the trimming.")
    fixed, taus, lag_used, runmin = [], [], 0, np.inf
    for _ in range(m):
        Xf = _xfixed(Y, X, model, fixed)
        bounds = [0] + sorted(fixed) + [n]
        seg = []
        for s in range(len(bounds) - 1):
            lo, hi = bounds[s] + tb + 1, bounds[s + 1] - tb
            if lo > hi:
                continue
            btau, bssr, bpos, blag = np.inf, np.inf, 0, 0
            for i in range(lo, hi + 1):
                e = _resid(Y, np.column_stack([Xf, _xcand(X, model, i)]))
                tau, ssr, lag = adf_tau(e, lagrule, maxlags)
                if tau < btau:
                    btau, blag = tau, lag
                if ssr < bssr:
                    bssr, bpos = ssr, i
            seg.append((btau, bpos, blag))
        if not seg:
            break
        btau, bpos, blag = min(seg, key=lambda z: z[0])
        taus.append(btau)
        fixed = sorted(fixed + [bpos])
        if btau < runmin:
            runmin, lag_used = btau, blag
    return float(min(taus)), fixed, lag_used, taus


def maki_resid(Y, X, model, breaks):
    Z = _xfixed(Y, X, model, breaks)
    b = np.linalg.lstsq(Z, Y, rcond=None)[0]
    return Y - Z @ b, b


# ---------------------------------------------------------------------------------------------- Kejriwal-Perron type sup-F
def ssr_matrix(y, Z, h):
    """SSR of y on Z for every segment [i, j) with j - i >= h, from cumulative cross-products (batched solves).
    Returns an n+1 by n+1 array with inf for infeasible segments."""
    n, q = Z.shape
    Zs = Z - Z.mean(0) * (Z.std(0) > 1e-12)        # centring the slopes improves conditioning (the constant is kept)
    S_zz = np.concatenate([np.zeros((1, q, q)), np.cumsum(np.einsum("ti,tj->tij", Zs, Zs), 0)])
    S_zy = np.concatenate([np.zeros((1, q)), np.cumsum(Zs * y[:, None], 0)])
    S_yy = np.concatenate([[0.0], np.cumsum(y * y)])
    I, J = np.triu_indices(n + 1, k=h)
    A = S_zz[J] - S_zz[I]
    c = S_zy[J] - S_zy[I]
    try:
        b = np.linalg.solve(A + 1e-10 * np.eye(q), c[..., None])[..., 0]
    except np.linalg.LinAlgError:
        b = np.array([np.linalg.lstsq(a, cc, rcond=None)[0] for a, cc in zip(A, c)])
    out = np.full((n + 1, n + 1), np.inf)
    out[I, J] = np.maximum(S_yy[J] - S_yy[I] - np.einsum("ij,ij->i", b, c), 0.0)
    return out


def dp_breaks(S, m, h, n):
    """Global SSR minimum with exactly m breaks (Bai and Perron 2003). Returns SSR and break positions (regime starts)."""
    best = {1: S[0, :].copy()}                      # best[k][j]: min SSR of [0, j) with k segments
    arg = {}
    for k in range(2, m + 2):
        cur = np.full(n + 1, np.inf)
        a = np.zeros(n + 1, int)
        prev = best[k - 1]
        for j in range(k * h, n + 1):
            cand = prev[:j] + S[:j, j]
            i = int(np.argmin(cand))
            cur[j], a[j] = cand[i], i
        best[k], arg[k] = cur, a
    pos, j = [], n
    for k in range(m + 1, 1, -1):
        j = arg[k][j]
        pos.append(int(j))
    return float(best[m + 1][n]), sorted(pos)


def lrv(u, bw=None):
    """Bartlett (Newey-West) long-run variance with the Newey-West (1994) automatic bandwidth floor(4 (T/100)^(2/9))."""
    u = np.asarray(u, float) - np.mean(u)
    T = len(u)
    L = int(4 * (T / 100) ** (2 / 9)) if bw is None else int(bw)
    s = u @ u / T
    for j in range(1, L + 1):
        s += 2 * (1 - j / (L + 1)) * (u[j:] @ u[:-j]) / T
    return max(s, 1e-12)


def dols_design(Y, X, leads, lags):
    """Rows usable for dynamic OLS and the leads and lags of the differenced regressors."""
    n, k = X.shape
    dX = np.vstack([np.full((1, k), np.nan), np.diff(X, axis=0)])
    Z = []
    for s in range(-leads, lags + 1):
        Zs = np.full((n, k), np.nan)
        if s >= 0:
            Zs[s:] = dX[:n - s]
        else:
            Zs[:n + s] = dX[-s:]
        Z.append(Zs)
    Z = np.hstack(Z)
    ok = ~np.isnan(Z).any(1)
    return ok, Z


def partial_breaks(y, W, Z, m, h, iters=20):
    """Breaks in the coefficients of W with the coefficients of Z held common (iterate breaks and gamma)."""
    n = len(y)
    g = np.linalg.lstsq(np.column_stack([W, Z]), y, rcond=None)[0][W.shape[1]:] if Z.shape[1] else np.zeros(0)
    pos_old = None
    for _ in range(iters):
        ys = y - (Z @ g if Z.shape[1] else 0)
        S = ssr_matrix(ys, W, h)
        if m == 0:
            pos = []
        else:
            _, pos = dp_breaks(S, m, h, n)
        Wb = regime_design(W, pos)
        full = np.column_stack([Wb, Z]) if Z.shape[1] else Wb
        bb = np.linalg.lstsq(full, y, rcond=None)[0]
        g = bb[Wb.shape[1]:]
        if pos == pos_old:
            break
        pos_old = pos
    e = y - full @ bb
    return float(e @ e), pos, bb, e


def regime_design(W, pos):
    n = W.shape[0]
    edges = [0] + list(pos) + [n]
    blocks = []
    for a, b in zip(edges[:-1], edges[1:]):
        Wi = np.zeros_like(W)
        Wi[a:b] = W[a:b]
        blocks.append(Wi)
    return np.hstack(blocks)


def kp_tests(y, W, Z, M, h):
    """sup-F(k) for k = 1..M, UDmax and sequential F(l+1 | l) for l = 1..M-1. Returns a dict."""
    n, q = W.shape
    full0 = np.column_stack([W, Z]) if Z.shape[1] else W
    b0 = np.linalg.lstsq(full0, y, rcond=None)[0]
    e0 = y - full0 @ b0
    ssr0 = float(e0 @ e0)
    s2 = lrv(e0)
    out = {"supf": [], "breaks": {}, "ssr": {0: ssr0}, "s2": s2, "seq": []}
    for k in range(1, M + 1):
        ssr, pos, bb, e = partial_breaks(y, W, Z, k, h)
        out["breaks"][k], out["ssr"][k] = pos, ssr
        out["supf"].append((ssr0 - ssr) / (k * q) / (s2 * n / max(n - (k + 1) * q - Z.shape[1], 1)) * 1.0)
    out["udmax"] = max(out["supf"])
    for l in range(1, M):
        pos = out["breaks"][l]
        ssr_l, _, bb, e = partial_breaks(y, W, Z, l, h)
        g = bb[(l + 1) * q:]
        ys = y - (Z @ g if Z.shape[1] else 0)
        edges = [0] + pos + [n]
        best = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            if b - a < 2 * h:
                continue
            Sseg = ssr_matrix(ys[a:b], W[a:b], h)
            whole = Sseg[0, b - a]
            split = min(Sseg[0, j] + Sseg[j, b - a] for j in range(h, b - a - h + 1))
            best = max(best, (whole - split) / q / (s2 * n / max(n - (l + 2) * q - Z.shape[1], 1)))
        out["seq"].append(best)
    return out


def info_criteria(y, W, Z, M, h, ssr):
    """BIC (Yao 1988) and LWZ (Liu, Wu and Zidek 1997) for 0..M breaks, given the SSRs."""
    n, q = W.shape
    p = Z.shape[1]
    rows = []
    for k in range(0, M + 1):
        npar = (k + 1) * q + p + k
        bic = np.log(ssr[k] / n) + npar * np.log(n) / n
        lwz = np.log(ssr[k] / (n - npar)) + npar * 0.299 * np.log(n) ** 2.1 / n
        rows.append((k, bic, lwz))
    return rows


# Simulated 5% critical values of the sup-F tests above (tools/simulate_kp_cv.py in the website repository): exogenous
# random-walk regressors, iid errors, T = 400, 2,000 replications, trimming 0.15; q = number of coefficients that break
# (the constant plus the I(1) regressors).
KP_CV = {
    2: {'supf': [5.8528, 4.6941, 3.9894, 3.3564, 2.6864], 'udmax': 5.8755, 'seq': [4.5729, 3.3282, 2.37, 1.0432], 'supf10': [5.0972, 4.2659, 3.6569, 3.106, 2.4888], 'supf1': [7.4163, 5.6017, 4.5206, 3.8578, 3.1104], 'reps': 2000, 'T': 400},
    3: {'supf': [4.6967, 3.8269, 3.2721, 2.8404, 2.2933], 'udmax': 4.7182, 'seq': [3.6744, 2.8221, 2.0335, 1.058], 'supf10': [4.1651, 3.594, 3.0834, 2.6717, 2.1672], 'supf1': [6.0034, 4.3624, 3.6891, 3.0719, 2.5656], 'reps': 2000, 'T': 400},
    4: {'supf': [4.0529, 3.3756, 2.9148, 2.5062, 2.0752], 'udmax': 4.0594, 'seq': [3.1594, 2.5852, 1.9071, 1.024], 'supf10': [3.6392, 3.1095, 2.7173, 2.3764, 1.9627], 'supf1': [5.1563, 3.8703, 3.2654, 2.7792, 2.3055], 'reps': 2000, 'T': 400},
    5: {'supf': [3.6251, 3.0081, 2.6098, 2.2717, 1.9186], 'udmax': 3.6471, 'seq': [2.8371, 2.3365, 1.7978, 0.9929], 'supf10': [3.3759, 2.8372, 2.4945, 2.1782, 1.8344], 'supf1': [4.3757, 3.3222, 2.8414, 2.5023, 2.127], 'reps': 2000, 'T': 400},
}
