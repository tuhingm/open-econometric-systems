"""TVP-VAR connectedness (Antonakakis, Chatziantoniou and Gabauer 2020) and the cross-quantilogram (Han, Linton, Oka
and Whang 2016)."""
import numpy as np
import pandas as pd
from scipy import stats

from .core import OESError, as_list, chart, f, float_option, int_option, need, result, stat, table, test_row, tests_table
from .timeseries import _series_frame


# ---------------------------------------------------------------------------------------------------------------
# TVP-VAR connectedness: a VAR whose coefficients and error covariance move over time (Kalman filter with
# forgetting factors, Koop and Korobilis 2014), turned into a connectedness table at every date
# ---------------------------------------------------------------------------------------------------------------
def _ma_coefs(B, k, p, H):
    """MA coefficients A_0..A_{H-1} of a VAR(p) without intercept; B is k x (k p) = [Phi_1 ... Phi_p]."""
    Phi = [B[:, l * k:(l + 1) * k] for l in range(p)]
    A = [np.eye(k)]
    for h in range(1, H):
        A.append(sum(Phi[l] @ A[h - 1 - l] for l in range(min(p, h))))
    return A


def gfevd(A, S):
    """Row-normalised generalised FEVD (Pesaran and Shin 1998) from MA coefficients A and covariance S."""
    k = S.shape[0]
    num = np.zeros((k, k))
    den = np.zeros(k)
    for Ah in A:
        AS = Ah @ S
        num += AS ** 2 / np.diag(S)[None, :]
        den += np.einsum("ij,jk,ik->i", Ah, S, Ah)
    th = num / den[:, None]
    return th / th.sum(1, keepdims=True)


def connectedness_measures(th):
    k = th.shape[0]
    frm = 100 * (th.sum(1) - np.diag(th))
    to = 100 * (th.sum(0) - np.diag(th))
    return 100 * (th.sum() - np.trace(th)) / k, to, frm, to - frm


def tvp_var_filter(Y, p, kappa1=0.99, kappa2=0.99, prior_share=None):
    """Kalman filter for a TVP-VAR(p) with forgetting factors. Returns coefficient matrices B_t (k x kp) and
    covariance matrices S_t for t = p..T-1. The prior is the OLS VAR on the whole sample (as in Antonakakis et al.)
    or, with prior_share, on that first share of the sample."""
    T, k = Y.shape
    X = np.column_stack([Y[p - l:T - l] for l in range(1, p + 1)])          # (T-p) x kp, lags 1..p
    Yt = Y[p:]
    m = len(Yt) if prior_share is None else max(int(prior_share * len(Yt)), 3 * k * p)
    B0 = np.linalg.lstsq(X[:m], Yt[:m], rcond=None)[0].T                      # k x kp
    E0 = Yt[:m] - X[:m] @ B0.T
    S0 = E0.T @ E0 / max(m - k * p, 1)
    XtXi = np.linalg.pinv(X[:m].T @ X[:m])
    b = B0.reshape(-1)                                                       # row-major: equation i's coefficients together
    P = np.kron(S0, XtXi)
    S = S0.copy()
    Bs, Ss = [], []
    for t in range(len(Yt)):
        x = X[t]
        Z = np.kron(np.eye(k), x[None, :])                                   # k x k*kp
        P = P / kappa1
        e = Yt[t] - Z @ b
        S = kappa2 * S + (1 - kappa2) * np.outer(e, e)
        F = Z @ P @ Z.T + S
        K = P @ Z.T @ np.linalg.inv(F)
        b = b + K @ e
        P = P - K @ Z @ P
        P = (P + P.T) / 2
        Bs.append(b.reshape(k, k * p).copy())
        Ss.append(S.copy())
    return Bs, Ss


def tvp_connectedness(df, spec):
    from statsmodels.tsa.api import VAR
    xs = as_list(need(spec, "x", "variables"))
    if len(xs) < 2:
        raise OESError("Connectedness needs at least two variables.")
    d, labels = _series_frame(df, spec, xs)
    n = len(d)
    if n < 60:
        raise OESError("TVP-VAR connectedness needs at least 60 observations.")
    H = int_option(spec, "horizon", 10, 2, 40, "Forecast horizon")
    maxlag = int_option(spec, "maxlag", 4, 1, 12, "Maximum lag")
    k1 = float_option(spec, "kappa1", 0.99, "Forgetting factor for the coefficients")
    k2 = float_option(spec, "kappa2", 0.99, "Decay factor for the covariance")
    for v, lab in ((k1, "coefficients"), (k2, "covariance")):
        if not 0.9 <= v <= 1:
            raise OESError(f"The forgetting factor for the {lab} must be between 0.9 and 1.")
    Y = d[xs].to_numpy(float)
    Y = Y - Y.mean(0)
    k = len(xs)
    p = int(spec.get("lags") or 0) or max(1, int(VAR(Y).select_order(maxlag).selected_orders["bic"]))
    Bs, Ss = tvp_var_filter(Y, p, k1, k2)
    lab = labels[p:]
    tci, TO, FROM, NET, TH = [], [], [], [], []
    for B, S in zip(Bs, Ss):
        th = gfevd(_ma_coefs(B, k, p, H), S)
        c, to, frm, net = connectedness_measures(th)
        tci.append(c); TO.append(to); FROM.append(frm); NET.append(net); TH.append(th)
    tci, TO, FROM, NET, TH = map(np.asarray, (tci, TO, FROM, NET, TH))
    burn = min(max(2 * k * p, 10), len(tci) // 5)                              # the filter's first steps still reflect the prior
    thm = TH[burn:].mean(0)
    to_m, frm_m, net_m = TO[burn:].mean(0), FROM[burn:].mean(0), NET[burn:].mean(0)
    total = float(tci[burn:].mean())
    rows = [[xs[i]] + [f(100 * thm[i, j], 1) for j in range(k)] + [f(frm_m[i], 1)] for i in range(k)]
    rows.append(["To others"] + [f(to_m[j], 1) for j in range(k)] + [f(to_m.sum() / k, 1)])
    rows.append(["Net (to - from)"] + [f(net_m[j], 1) for j in range(k)] + [""])
    tabs = [table(f"Average dynamic connectedness table (TVP-VAR({p}), horizon {H}, % of forecast-error variance)", ["Variable i"] + [f"from {x}" for x in xs] + ["From others"], rows,
                  f"The average over dates of the connectedness table at each date. Row i, column j: the share of the H-step forecast-error variance of i due to shocks to j "
                  f"(generalised decomposition, rows normalised to 100). The first {burn} dates are dropped from the averages because the filter still reflects its prior there.")]
    roles = []
    for i in range(k):
        sh = float((NET[burn:, i] > 0).mean())
        roles.append([xs[i], f(to_m[i], 1), f(frm_m[i], 1), f(net_m[i], 1), f(sh, 3), "net transmitter" if net_m[i] > 0 else "net receiver"])
    tabs.append(table("Directional connectedness", ["Variable", "To others", "From others", "Net", "Share of dates as net transmitter", "Role on average"], roles,
                      "A variable can switch roles over time; the share of dates shows how stable its role is."))
    # pairwise net connectedness (average)
    pair = []
    for i in range(k):
        for j in range(i + 1, k):
            npdc = 100 * (TH[burn:, j, i] - TH[burn:, i, j])
            pair.append([f"{xs[i]} -> {xs[j]}", f(npdc.mean(), 2), f(float((npdc > 0).mean()), 3)])
    tabs.append(table("Net pairwise directional connectedness (average)", ["Pair", "Net spillover (%)", "Share of dates positive"], pair,
                      "Positive values mean the first variable transmits more to the second than it receives from it."))
    i_max = int(np.argmax(tci[burn:])) + burn
    i_min = int(np.argmin(tci[burn:])) + burn
    tabs.append(table("Total connectedness over time", ["Statistic", "Value"],
                      [["Average", f(total, 1)], ["Minimum", f(tci[i_min], 1)], ["Date of minimum", lab[i_min]], ["Maximum", f(tci[i_max], 1)], ["Date of maximum", lab[i_max]],
                       ["Forgetting factors (coefficients, covariance)", f"{k1:g}, {k2:g}"]]))
    # static (constant-parameter) benchmark
    res = VAR(Y).fit(p)
    th_s = gfevd(_ma_coefs(np.hstack([res.coefs[l] for l in range(p)]), k, p, H), np.asarray(res.sigma_u))
    cs, _, _, net_s = connectedness_measures(th_s)
    tabs.append(table("Comparison with the constant-parameter (Diebold-Yilmaz) table", ["Measure", "TVP-VAR average", "Constant VAR"],
                      [["Total connectedness", f(total, 1), f(cs, 1)]] + [[f"Net, {xs[i]}", f(net_m[i], 1), f(net_s[i], 1)] for i in range(k)],
                      "Large gaps mean the relations changed over the sample, which a single constant table averages away."))
    ch = [chart("Total connectedness index (TVP-VAR)", lab[burn:], [("total connectedness (%)", tci[burn:])]),
          chart("Net directional connectedness", lab[burn:], [(xs[i], NET[burn:, i]) for i in range(k)])]
    return result("tvp_connectedness", f"TVP-VAR connectedness: {', '.join(xs)}", len(Y) - p,
                  [stat("Observations", len(Y) - p), stat("VAR lags", p), stat("Average total connectedness (%)", total, 1),
                   stat("Largest net transmitter", xs[int(np.argmax(net_m))]), stat("Peak connectedness (%)", float(tci[i_max]), 1)], tabs, ch,
                  ["The TVP-VAR uses no rolling window, so no observations are lost and the result does not depend on a window length (Antonakakis, Chatziantoniou and Gabauer 2020).",
                   "The series should be stationary (returns, growth rates or changes); they are demeaned before estimation.",
                   "Connectedness is a statement about forecast-error variance, not about causality."])


# ---------------------------------------------------------------------------------------------------------------
# Cross-quantilogram (Han, Linton, Oka and Whang 2016): does y2 being in its alpha2 tail predict y1 being in its
# alpha1 tail k periods later? Stationary-bootstrap confidence intervals and portmanteau tests
# ---------------------------------------------------------------------------------------------------------------
def _hits(x, a):
    q = np.quantile(x, a)
    return (x < q).astype(float) - a


def cq_rho(y1, y2, a1, a2, k):
    """Sample cross-quantilogram at lag k (y2 leads y1 by k periods), with sample quantiles."""
    h1, h2 = _hits(y1, a1), _hits(y2, a2)
    T = len(y1)
    num = (h1[k:] * h2[:T - k]).sum()
    return float(num / np.sqrt((h1[k:] ** 2).sum() * (h2[:T - k] ** 2).sum()))


def _stationary_bootstrap_idx(T, b, rng):
    idx = np.empty(T, int)
    i = rng.integers(T)
    for t in range(T):
        if t > 0 and rng.random() < 1 / b:
            i = rng.integers(T)
        idx[t] = i
        i = (i + 1) % T
    return idx


def cross_quantilogram(df, spec):
    y1n, y2n = need(spec, "y", "series to predict"), need(spec, "x", "predicting series")
    d, labels = _series_frame(df, spec, list(dict.fromkeys([y1n, y2n])))
    y1, y2 = d[y1n].to_numpy(float), d[y2n].to_numpy(float)
    T = len(y1)
    if T < 100:
        raise OESError("The cross-quantilogram needs at least 100 observations.")
    K = int_option(spec, "lags", 10, 1, 60, "Number of lags")
    B = int_option(spec, "boot", 200, 50, 2000, "Bootstrap replications")
    taus = [float(v) for v in str(spec.get("quantiles") or "0.05,0.1,0.5,0.9,0.95").split(",") if v.strip()]
    if any(not 0 < a < 1 for a in taus):
        raise OESError("Quantiles must be between 0 and 1.")
    blk = float_option(spec, "block", 0, "Mean block length")
    blk = blk if blk and blk >= 1 else max(1.0, round(T ** (1 / 3), 1))
    rng = np.random.default_rng(int(spec.get("seed") or 0))
    lags = list(range(1, K + 1))
    est = {a: np.array([cq_rho(y1, y2, a, a, k) for k in lags]) for a in taus}
    draws = {a: np.zeros((B, K)) for a in taus}
    for bi in range(B):
        idx = _stationary_bootstrap_idx(T, blk, rng)
        b1, b2 = y1[idx], y2[idx]
        for a in taus:
            draws[a][bi] = [cq_rho(b1, b2, a, a, k) for k in lags]
    tabs, ch = [], []
    rows, qrows = [], []
    for a in taus:
        dev = draws[a] - est[a][None, :]
        lo = est[a] - np.quantile(dev, 0.975, axis=0)
        hi = est[a] - np.quantile(dev, 0.025, axis=0)
        for j, k in enumerate(lags[:min(K, 5)] if K > 5 else lags):
            sig = "yes" if (lo[j] > 0 or hi[j] < 0) else "no"
            rows.append([f(a, 3), k, f(est[a][j], 4), f(lo[j], 4), f(hi[j], 4), sig])
        # Ljung-Box-type portmanteau with bootstrap p-value (centred)
        w = np.array([T * (T + 2) / (T - k) for k in lags])
        for p in sorted(set([1, min(5, K), K])):
            Q = float((w[:p] * est[a][:p] ** 2).sum())
            Qb = (w[:p] * dev[:, :p] ** 2).sum(1)
            qrows.append(test_row(f"Q({p}) at quantile {a:g}", Q, float((Qb >= Q).mean()), f"H0: no predictability from {y2n} to {y1n} at lags 1 to {p}"))
        ch.append(chart(f"Cross-quantilogram at quantile {a:g} ({y2n} leading {y1n})", lags, [("rho", est[a]), ("95% low", lo), ("95% high", hi)], xlabel="lag k"))
    tabs.append(table(f"Cross-quantilogram: {y2n} in its tail, {y1n} in its tail k periods later", ["Quantile", "Lag k", "rho", "95% CI low (bootstrap)", "95% CI high", "Significant at 5%"], rows,
                      f"rho is the correlation of the quantile hits 1(y1 < q1) - a and 1(y2 < q2) - a, with y2 lagged k periods. Intervals come from the stationary bootstrap "
                      f"(mean block length {blk:g}, {B} replications; Han, Linton, Oka and Whang 2016). Lags 1 to {min(K, 5)} are shown; the charts show all {K}."))
    tabs.append(tests_table(qrows, "Portmanteau tests of no directional predictability (Ljung-Box form)",
                            "The bootstrap p-value is the share of centred bootstrap statistics at least as large as the sample one."))
    lower, upper = min(taus), max(taus)
    p_low = [r for r in qrows if r[0] == f"Q({K}) at quantile {lower:g}"][0][2]
    p_up = [r for r in qrows if r[0] == f"Q({K}) at quantile {upper:g}"][0][2]
    return result("cross_quantilogram", f"Cross-quantilogram: {y2n} -> {y1n}", T,
                  [stat("Observations", T), stat("Lags", K), stat(f"rho at lag 1, quantile {lower:g}", float(est[lower][0])), stat(f"Q({K}) p-value, quantile {lower:g}", p_low),
                   stat(f"rho at lag 1, quantile {upper:g}", float(est[upper][0])), stat(f"Q({K}) p-value, quantile {upper:g}", p_up)], tabs, ch,
                  ["The quantiles are the unconditional sample quantiles of each series; the same quantile is used for both series.",
                   "A significant rho at a low quantile means a loss in the predicting series is followed by a loss in the other: directional tail predictability, not causality."])
