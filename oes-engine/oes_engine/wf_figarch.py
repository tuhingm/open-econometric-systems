"""Long memory in volatility: GARCH, IGARCH and fractionally integrated GARCH (Baillie, Bollerslev and Mikkelsen 1996).

Conditional variance as an ARCH(infinity): s2(t) = w + sum over k of lam(k) e(t-k)^2, with
    FIGARCH(1,d,1)   lam(1) = phi - beta + d,   lam(k) = beta lam(k-1) + pi(k) - phi pi(k-1),   pi(1) = d, pi(k) = pi(k-1) (k-1-d)/k
GARCH(1,1) has d = 0 and IGARCH(1,1) has d = 1. Squared residuals before the sample equal their weighted average at the start of it.
"""
import math

import numpy as np
from scipy import optimize, signal, stats
from scipy.special import gammaln

from . import wf_core as W
from . import wf_kit as K
from .core import OESError, chart, f, int_option, need, stat, table, tests_table, test_row
from .timeseries import _series_frame

SPECS = {"garch": ("GARCH(1,1)", ["alpha", "beta"]), "igarch": ("IGARCH(1,1)", ["alpha"]), "fi0": ("FIGARCH(0,d,0)", ["d"]),
         "fib": ("FIGARCH(1,d,0)", ["d", "beta"]), "fi1": ("FIGARCH(1,d,1)", ["d", "phi", "beta"])}


def weights(v, kind, M):
    """ARCH(infinity) weights lam(1..M)."""
    if kind in ("garch", "igarch"):
        a, b = (v[0], v[1]) if kind == "garch" else (v[0], 1 - v[0])
        return a * b ** np.arange(M)
    d = v[0]
    phi = v[1] if kind == "fi1" else 0.0
    beta = v[2] if kind == "fi1" else v[1] if kind == "fib" else 0.0
    k = np.arange(1, M + 1)
    pi = d * np.cumprod(np.r_[1.0, (k[1:] - 1 - d) / k[1:]])
    x = pi - phi * np.r_[0.0, pi[:-1]]
    x[0] = d + phi
    x[0] -= beta
    return signal.lfilter([1.0], [1.0, -beta], x)


def variance(e2, w, lam, back):
    """Conditional variances of the sample plus one step ahead; the squares before the sample equal back."""
    n, M = len(e2), len(lam)
    conv = signal.fftconvolve(e2, lam)[:n]
    tail = np.r_[np.cumsum(lam[::-1])[::-1], 0.0]                 # weight that falls before the sample
    pre = tail[np.minimum(np.arange(n + 1), M)] * back
    return np.maximum(w + np.r_[0.0, conv] + pre, 1e-12)


def backcast(e):
    m = min(75, len(e))
    q = 0.94 ** np.arange(m)
    return float((q / q.sum()) @ (e[:m] ** 2))


def natural(u, kind):
    """Unrestricted numbers to parameters with a positive variance."""
    s = lambda z: 1 / (1 + math.exp(-min(max(z, -30), 30)))
    if kind == "garch":
        p = 0.9999 * s(u[0]); a = p * s(u[1]); return np.array([a, p - a])
    if kind == "igarch":
        return np.array([s(u[0])])
    d = s(u[0])
    if kind == "fi0":
        return np.array([d])
    if kind == "fib":
        return np.array([d, d * s(u[1])])
    phi = (1 - d) / 2 * s(u[1])
    return np.array([d, phi, (d + phi) * s(u[2])])


def omega_c(w, v, kind):
    """Constant of the ARCH(infinity) form: omega / (1 - beta)."""
    b = v[1] if kind == "garch" else 1 - v[0] if kind == "igarch" else v[1] if kind == "fib" else v[2] if kind == "fi1" else 0.0
    return w / max(1 - b, 1e-10)


class Fit:
    pass


def loglik(th, r, kind, dist, M, back=None):
    mu, w, nv = th[0], th[1], len(SPECS[kind][1])
    v = th[2:2 + nv]
    e = r - mu
    bc = backcast(e) if back is None else back
    s2 = variance(e ** 2, omega_c(w, v, kind), weights(v, kind, M), bc)[:-1]
    if dist == "t":
        nu = th[-1]
        return gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2) * s2) - (nu + 1) / 2 * np.log1p(e ** 2 / (s2 * (nu - 2))), s2, e
    return -0.5 * (np.log(2 * np.pi * s2) + e ** 2 / s2), s2, e


def fit(r, kind, dist="t", M=1000, se=True):
    """Maximum likelihood on the series divided by its standard deviation, with the sandwich covariance of Bollerslev and Wooldridge."""
    sc = float(r.std())
    x = r / sc
    back = backcast(x - x.mean())
    nv = len(SPECS[kind][1])

    def par(u):
        v = natural(u[2:2 + nv], kind)
        return np.r_[u[0], math.exp(min(u[1], 5)), v, ([2.05 + math.exp(min(u[-1], 6))] if dist == "t" else [])]

    def obj(u):
        l = loglik(par(u), x, kind, dist, M, back)[0].sum()
        return -l if np.isfinite(l) else 1e10
    t0 = [1.7] if dist == "t" else []
    starts = {"garch": [[3, -2.5], [2, -1]], "igarch": [[-2.5], [-1]], "fi0": [[-0.5], [0.8]], "fib": [[0.0, 0.5], [-0.8, -1], [1.5, 1.0], [6.0, 3.0]],
              "fi1": [[-0.2, 0.0, 0.8], [-0.9, -2, -1], [1.0, 1.5, 1.5], [6.0, -4, 3.5]]}[kind]
    best = None
    for s0 in starts:
        for w0 in (-3.0,):
            o = optimize.minimize(obj, np.r_[x.mean(), w0, s0, t0], method="L-BFGS-B", options={"maxiter": 400})
            o = optimize.minimize(obj, o.x, method="Nelder-Mead", options={"maxiter": 400 * len(o.x), "xatol": 1e-6, "fatol": 1e-8}) if best is None or o.fun < best.fun + 2 else o
            if best is None or o.fun < best.fun:
                best = o
    if best is None or best.fun >= 1e9:
        raise OESError(f"The likelihood of the {SPECS[kind][0]} model could not be maximized.")
    th = par(best.x)
    F = Fit()
    F.kind, F.dist, F.M, F.sc, F.back, F.n, F.k = kind, dist, M, sc, back, len(r), len(th)
    ll, s2, e = loglik(th, x, kind, dist, M, back)
    F.ll = float(ll.sum()) - len(r) * math.log(sc)
    F.names = ["mean", "omega"] + SPECS[kind][1] + (["df (nu)"] if dist == "t" else [])
    D = np.r_[sc, sc ** 2, np.ones(len(th) - 2)]
    F.th, F.b, F.z, F.s2, F.lam = th, th * D, e / np.sqrt(s2), s2 * sc ** 2, weights(th[2:2 + nv], kind, M)
    F.next = float(variance(e ** 2, omega_c(th[1], th[2:2 + nv], kind), F.lam, back)[-1]) * sc ** 2
    F.aic, F.bic = -2 * F.ll + 2 * F.k, -2 * F.ll + F.k * math.log(F.n)
    F.V = np.full((F.k, F.k), np.nan)
    if se:
        edge = {"d": lambda v: v < 1e-3 or v > 0.999, "phi": lambda v: v < 1e-3 or v > (1 - th[2]) / 2 - 1e-4, "beta": lambda v: v < 1e-3, "alpha": lambda v: v < 1e-4}
        free = [i for i, nm in enumerate(F.names) if not (nm in edge and edge[nm](th[i]))]      # an estimate on the edge has no standard error
        h = np.maximum(np.abs(th) * 1e-4, 1e-5)
        h[1] = max(th[1] * 1e-3, 1e-9)
        I = np.diag(h)
        g = lambda a: loglik(a, x, kind, dist, M, back)[0]
        G = np.column_stack([(g(th + I[i]) - g(th - I[i])) / (2 * h[i]) for i in free])
        H = np.empty((len(free),) * 2)
        for a, i in enumerate(free):
            for b, j in list(enumerate(free))[a:]:
                H[a, b] = H[b, a] = -((g(th + I[i] + I[j]) - g(th + I[i] - I[j]) - g(th - I[i] + I[j]) + g(th - I[i] - I[j])).sum()) / (4 * h[i] * h[j])
        try:
            Hi = np.linalg.inv(H)
            V = Hi @ (G.T @ G) @ Hi
            if (np.diag(V) > 0).all() and (np.linalg.eigvalsh(H) > 0).all():
                F.V[np.ix_(free, free)] = V * np.outer(D[free], D[free])
        except np.linalg.LinAlgError:
            pass
    F.se = np.sqrt(np.diag(F.V))
    return F


def path(F, r, H):
    """Variance forecasts 1..H steps ahead from the end of r."""
    e2 = (r - F.b[0]) ** 2
    v = F.th[2:2 + len(SPECS[F.kind][1])]
    c, M = omega_c(F.th[1], v, F.kind) * F.sc ** 2, F.M
    past = np.r_[np.full(max(0, M - len(e2)), F.back * F.sc ** 2), e2][-M:]
    out = []
    for _ in range(H):
        s = c + F.lam @ past[::-1][:M]
        out.append(s); past = np.r_[past[1:], s]
    return np.array(out)


def gph(x, power=0.5):
    """Log-periodogram estimate of the memory parameter with its asymptotic standard error."""
    n = len(x)
    m = int(n ** power)
    w = 2 * np.pi * np.arange(1, m + 1) / n
    I = np.abs(np.fft.fft(x - x.mean())[1:m + 1]) ** 2 / (2 * np.pi * n)
    X = -2 * np.log(2 * np.sin(w / 2))
    X = X - X.mean()
    return float(X @ np.log(I) / (X @ X)), math.pi / math.sqrt(24 * m) * math.sqrt(4 * m / (X @ X)) if X @ X else float("nan"), m


def figarch(df, spec):
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    y = need(spec, "y", "return series")
    d, labels = _series_frame(df, spec, [y])
    r = d[y].to_numpy(float)
    n = len(r)
    if n < 500:
        raise OESError(f"Long memory in volatility needs a long series: at least 500 observations, and this one has {n}. Use the GARCH model instead.")
    if r.std() < 1e-12:
        raise OESError(f"{y} is constant.")
    ac1 = np.corrcoef(r[1:], r[:-1])[0, 1]
    if ac1 > 0.9:
        raise OESError(f"{y} looks like a price or an index, not a return (first autocorrelation {ac1:.2f}). Create its growth rate or log difference first.")
    M, H = int_option(spec, "trunc", 1000, 50, 5000, "Lags in the variance"), int_option(spec, "ahead", 20, 1, 250, "Forecast horizon")
    dist = spec.get("dist") or "t"
    if dist not in ("t", "normal"):
        raise OESError("Unknown distribution.")
    F = {k: fit(r, k, dist, M) for k in SPECS}
    pick = spec.get("model") or "fi1"
    if pick == "best":
        pick = min(F, key=lambda k: F[k].bic)
    if pick not in F:
        raise OESError("Unknown model.")
    B = F[pick]

    # 1. pre-tests
    e0 = r - r.mean()
    lb = acorr_ljungbox(e0 ** 2, lags=[10, 50], return_df=True)
    pre = [W.descriptives(d, [y], labels if spec.get("time") else None),
           tests_table([test_row(f"ARCH LM test ({L} lags)", *het_arch(e0, nlags=L)[:2], "H0: no ARCH effects", dist="chi2", df=L) for L in (1, 5, 10)] +
                       [test_row(f"Ljung-Box test of squared returns ({L} lags)", float(lb.lb_stat.iloc[i]), float(lb.lb_pvalue.iloc[i]), "H0: no autocorrelation in the squares", dist="chi2", df=L) for i, L in enumerate((10, 50))],
                       "Tests for time-varying volatility")]
    a = np.abs(e0)
    rho = lambda x, k: float(np.corrcoef(x[k:], x[:-k])[0, 1])
    lags = [k for k in (1, 5, 10, 20, 50, 100, 200) if k < n // 4]
    pre.append(table("Autocorrelation of returns and of their size", ["Lag", "Returns", "Absolute returns", "Squared returns"], [[str(k), f(rho(r, k), 3), f(rho(a, k), 3), f(rho(e0 ** 2, k), 3)] for k in lags],
                     f"The approximate 95% band under no autocorrelation is +/- {1.96 / math.sqrt(n):.3f}."))
    mem = []
    for nm, x in (("Returns", r), ("Absolute returns", a), ("Squared returns", e0 ** 2)):
        g, s, m = gph(x)
        mem.append([nm, f(g, 3), f(s, 3), f(2 * stats.norm.sf(abs(g / s)), 4), m])
    pre.append(table("Long memory before modelling (log-periodogram regression)", ["Series", "d", "Std. err.", "P>|z|", "Frequencies"], mem, "Geweke and Porter-Hudak estimate with the square root of n as bandwidth. H0: d = 0 (short memory)."))

    # 2. specification
    dv = lambda k: F[k].b[2] if "d" in F[k].names else (0.0 if k == "garch" else 1.0)
    sp = [table("Models of the variance", ["Model", "d", "Parameters", "Log-likelihood", "AIC", "BIC", "Used"],
                [[SPECS[k][0], f(dv(k), 3), F[k].k, f(F[k].ll, 2), f(F[k].aic, 2), f(F[k].bic, 2), "yes" if k == pick else ""] for k in F],
                f"{'Student t' if dist == 't' else 'Normal'} errors. d is fixed at 0 in GARCH and at 1 in IGARCH.")]

    # 3. estimation
    rows = []
    for i, nm in enumerate(B.names):
        t = B.b[i] / B.se[i] if B.se[i] > 0 else float("nan")
        rows.append([nm, f(B.b[i], 6), f(B.se[i], 6), f(t, 3), f(2 * stats.norm.sf(abs(t)), 4) if nm != "df (nu)" else None])
    est = [table(f"Estimates: {SPECS[pick][0]}", ["Variable", "Coef.", "Std. err.", "z", "P>|z|"], rows,
                 f"Maximum likelihood with robust standard errors (Bollerslev and Wooldridge 1992). The variance uses {M} lags." + ("" if np.isfinite(B.se).all() else " An estimate on the edge of its allowed range has no standard error."))]
    J = [k for k in (1, 5, 10, 20, 50, 100, 250, 500) if k <= M]
    est.append(table("Weight of past shocks in the variance", ["Lag"] + [SPECS[k][0] for k in ("garch", pick if pick not in ("garch",) else "fi1")],
                     [[str(k)] + [f(F[q].lam[k - 1], 5) for q in ("garch", pick if pick != "garch" else "fi1")] for k in J], "Coefficient of the squared shock of that many periods ago. In GARCH it falls at a constant rate; in FIGARCH it falls as a power of the lag."))
    fc = {k: np.sqrt(path(F[k], r, H)) for k in {"garch", pick}}
    hs = sorted({h for h in (1, 5, 10, 20, 50, 100, H) if h <= H})
    est.append(table("Volatility forecasts", ["Steps ahead"] + [SPECS[k][0] for k in dict.fromkeys(["garch", pick])], [[str(h)] + [f(fc[k][h - 1], 5) for k in dict.fromkeys(["garch", pick])] for h in hs],
                     f"Standard deviation of the return, in the units of {y}, from the end of the sample."))

    # 4. diagnostics
    dg = []
    if "d" in B.names:
        s, q = B.se[2], B.b[2]
        if s > 0:
            for v0, tx in ((0, "H0: d = 0, shocks to volatility die out at a constant rate (GARCH)"), (1, "H0: d = 1, shocks to volatility never die out (IGARCH)")):
                z = (q - v0) / s
                dg.append(test_row(f"Wald test of d = {v0}", z ** 2, float(stats.chi2.sf(z ** 2, 1)), tx, dist="chi2", df=1))
    diag = [tests_table(dg, "Tests of the memory parameter", "d = 0 and d = 1 lie on the edge of the allowed range, so the p-values are approximate.")] if dg else []
    z = B.z
    lbz, lb2 = acorr_ljungbox(z, lags=[10, 20], return_df=True), acorr_ljungbox(z ** 2, lags=[10, 20, 50], return_df=True)
    dd = [test_row(f"Ljung-Box test of standardized residuals ({L} lags)", float(lbz.lb_stat.iloc[i]), float(lbz.lb_pvalue.iloc[i]), "H0: no autocorrelation", dist="chi2", df=L) for i, L in enumerate((10, 20))]
    dd += [test_row(f"Ljung-Box test of their squares ({L} lags)", float(lb2.lb_stat.iloc[i]), float(lb2.lb_pvalue.iloc[i]), "H0: no volatility clustering left", dist="chi2", df=L) for i, L in enumerate((10, 20, 50))]
    neg = (z[:-1] < 0).astype(float)
    X = np.column_stack([np.ones(n - 1), neg, neg * z[:-1], (1 - neg) * z[:-1]])
    b = np.linalg.lstsq(X, z[1:] ** 2, rcond=None)[0]
    u = z[1:] ** 2 - X @ b
    Vb = u @ u / (n - 5) * np.linalg.inv(X.T @ X)
    wd = float(b[1:] @ np.linalg.solve(Vb[1:, 1:], b[1:]))
    dd.append(test_row("Engle-Ng sign and size bias (joint)", wd, float(stats.chi2.sf(wd, 3)), "H0: good and bad news of the same size have the same effect", dist="chi2", df=3))
    diag.append(tests_table(dd, "Diagnostics of the standardized residuals"))
    vr = []
    for k in dict.fromkeys(["garch", pick]):
        for lv in (0.05, 0.01):
            G = F[k]
            q = stats.norm.ppf(lv) if dist == "normal" else stats.t.ppf(lv, G.b[-1]) * math.sqrt((G.b[-1] - 2) / G.b[-1])
            x = int((r < G.b[0] + q * np.sqrt(G.s2)).sum())
            L = lambda p: (n - x) * math.log(1 - p) + (x * math.log(p) if x else 0)
            lr = -2 * (L(lv) - L(x / n)) if 0 < x < n else -2 * n * math.log(1 - lv)
            vr.append([f"{SPECS[k][0]}, {lv:.0%}", x, f(100 * x / n, 2), f(lr, 3), f(float(stats.chi2.sf(lr, 1)), 4)])
    diag.append(table("Value at risk in the sample", ["Model and level", "Violations", "Share, %", "LR statistic", "P-value"], vr, "Kupiec test. H0: the share of returns below the value at risk equals the level."))

    # 5. robustness and out-of-sample forecasts
    def line(lb, G):
        di = G.names.index("d") if "d" in G.names else None
        return [lb, G.n, f(G.b[di], 3) if di is not None else None, f(G.se[di], 3) if di is not None else None, f(G.ll, 2)]
    alt = pick if "d" in B.names else "fi1"
    rb = [line("Baseline", F[alt]), line(f"{'Normal' if dist == 't' else 'Student t'} errors", fit(r, alt, "normal" if dist == "t" else "t", M))]
    if M > 250:
        rb.append(line("250 lags in the variance", fit(r, alt, dist, 250)))
    for lb, x in (("First half of the sample", r[: n // 2]), ("Second half of the sample", r[n // 2:])):
        if len(x) >= 250:
            rb.append(line(lb, fit(x, alt, dist, M)))
    lo, hi = np.quantile(r, [0.001, 0.999])
    rb.append(line("Extreme 0.2% of returns limited", fit(np.clip(r, lo, hi), alt, dist, M)))
    rob = [table("Robustness of the main results", ["Specification", "Observations", "d", "Std. err. of d", "Log-likelihood"], rb, f"Memory parameter d of the {SPECS[alt][0]} model.")]
    n1 = int(0.75 * n)
    if n - n1 >= 100:
        out, loss = [], {}
        for k in ("garch", "igarch", alt):
            G = fit(r[:n1], k, dist, M, se=False)
            e2 = (r - G.b[0]) ** 2
            v = G.th[2:2 + len(SPECS[k][1])]
            s2 = variance(e2, omega_c(G.th[1], v, k) * G.sc ** 2, G.lam, G.back * G.sc ** 2)[n1:n]
            loss[k] = np.log(s2) + e2[n1:] / s2
            out.append((k, float(loss[k].mean()), float(np.mean((e2[n1:] - s2) ** 2))))
        rows = []
        for k, q, m in out:
            if k == "garch":
                rows.append([SPECS[k][0], f(q, 4), f(m / out[0][2], 4), None, None]); continue
            g = loss[k] - loss["garch"]
            L = int(len(g) ** (1 / 3))
            c = g - g.mean()
            lv = (c @ c + 2 * sum((1 - j / (L + 1)) * (c[j:] @ c[:-j]) for j in range(1, L + 1))) / len(g)
            t = g.mean() / math.sqrt(lv / len(g)) if lv > 0 else float("nan")
            rows.append([SPECS[k][0], f(q, 4), f(m / out[0][2], 4), f(t, 3), f(2 * stats.norm.sf(abs(t)), 4)])
        rob.append(table("One-step forecasts outside the estimation sample", ["Model", "QLIKE loss", "Squared error relative to GARCH", "Diebold-Mariano", "P-value"], rows,
                         f"Estimated on the first {n1} observations, compared on the last {n - n1}. Smaller losses are better; a negative Diebold-Mariano statistic favours the model over GARCH(1,1) in QLIKE."))
    vol = np.sqrt(B.s2)
    ch = [chart(f"Conditional volatility: {SPECS[pick][0]}", labels, [("size of the return", np.abs(r - B.b[0])), ("volatility", vol)]),
          chart("Weight of past shocks by lag", [str(k) for k in range(1, min(M, 100) + 1)], [(SPECS[k][0], F[k].lam[:100]) for k in dict.fromkeys(["garch", alt])]),
          chart("Autocorrelation of absolute returns", [str(k) for k in range(1, min(100, n // 4) + 1)], [("absolute returns", [rho(a, k) for k in range(1, min(100, n // 4) + 1)])])]
    if H > 1:
        ch.append(chart("Volatility forecasts", [str(h) for h in range(1, H + 1)], [(SPECS[k][0], fc[k]) for k in dict.fromkeys(["garch", pick])]))
    sm = [stat("Observations", n), stat("Model", SPECS[pick][0]), stat("Memory parameter d", dv(pick), 3), stat("Log-likelihood", B.ll, 2), stat("BIC", B.bic, 2), stat("Volatility next period", math.sqrt(B.next), 5)]
    return K.paper("figarch", f"Long memory in volatility: {y}", n, sm, pre, sp, est, diag, rob, ch,
                   ["A shift in the average level of volatility can look like long memory. Compare the two halves of the sample in the robustness table."])
