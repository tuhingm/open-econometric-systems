"""Ten finance and macro paper workflows: systemic risk, asset-pricing tests, parity conditions and growth."""
import numpy as np
import pandas as pd
from scipy import optimize, stats

from .core import OESError, chart, coef_table, f, float_option, int_option, stat, table, test_row, tests_table, time_order
from .wf_core import descriptives, unit_root_table
from .wf_kit import F, Fit, add_const, boot_se, data, demean, paper, pz, register, robust_table

MODELS = []
TS, PD = "Time series", "Panel data"
TIME = F("time", "Time / date column", required=False)


def _qreg(y, X, q):
    """Quantile regression through the dual linear programme (k constraints, one bounded variable per observation)."""
    res = optimize.linprog(-y, A_eq=X.T, b_eq=(1 - q) * X.sum(0), bounds=(0, 1), method="highs")
    if not res.success:
        raise OESError("Quantile regression failed: " + res.message)
    return -res.eqlin.marginals


def _arch_row(x, name):
    from statsmodels.stats.diagnostic import het_arch
    a = het_arch(x - np.mean(x), nlags=5)
    return test_row(f"{name}: ARCH(5)", a[0], a[1], "H0: no volatility clustering")


# ------------------------------------------------------------------ 21. CoVaR
def _covar(sys_r, inst, S, q):
    Xi = add_const(inst, *([S] if S is not None else []))
    a = _qreg(inst, add_const(*([S] if S is not None else [np.zeros((len(inst), 0))])), q) if S is not None else np.array([np.quantile(inst, q)])
    m = _qreg(inst, add_const(*([S] if S is not None else [np.zeros((len(inst), 0))])), 0.5) if S is not None else np.array([np.median(inst)])
    B = add_const(S) if S is not None else np.ones((len(inst), 1))
    var_q, var_m = B @ a, B @ m
    b = _qreg(sys_r, Xi, q)
    base = add_const(*([S] if S is not None else [np.zeros((len(inst), 0))]))
    covar = base @ np.r_[b[0], b[2:]] + b[1] * var_q
    delta = b[1] * (var_q - var_m)
    return b, var_q, covar, delta


@register(MODELS, "covar", TS, "CoVaR: systemic risk contribution (Adrian-Brunnermeier)",
          [F("system", "System return"), F("institution", "Institution return"), F("state", "Lagged state variables", "cols", required=False), TIME,
           F("q", "Tail quantile", "num", 0.05), F("boot", "Bootstrap replications", "num", 99)])
def covar(df, s):
    keys = ["system", "institution"] + (["state"] if s.get("state") else [])
    d = data(df, s, keys, keep=("time",), time="time", min_n=250)
    x, z = d[s["system"]].to_numpy(float), d[s["institution"]].to_numpy(float)
    S = d[list(s["state"])].to_numpy(float) if s.get("state") else None
    q = float_option(s, "q", 0.05, "Quantile")
    if not 0.005 <= q <= 0.2:
        raise OESError("The tail quantile must be between 0.005 and 0.2.")
    reps = int_option(s, "boot", 99, 20, 499, "Replications")
    b, vq, cv, dc = _covar(x, z, S, q)

    def stats_of(i, qq=q, SS=S):
        r = _covar(x[i], z[i], None if SS is None else SS[i], qq)
        return np.array([r[0][1], r[3].mean()])

    se = boot_se(stats_of, len(x), reps, block=max(5, int(len(x) ** (1 / 3))))[0]
    ut, _ = unit_root_table(d, [s["system"], s["institution"]])
    pre = [descriptives(d, [s["system"], s["institution"]]), ut, tests_table([_arch_row(x, s["system"]), _arch_row(z, s["institution"])], "Volatility clustering")]
    ols = Fit(x, add_const(z, *([S] if S is not None else [])))
    spec = coef_table(["Constant", s["institution"]] + list(s.get("state") or []), ols.b, ols.se, "Mean regression benchmark", dist="z")
    qs = sorted({q, 0.1, 0.25, 0.5, 0.75, 0.9})
    paths = [[v, f(_qreg(x, add_const(z, *([S] if S is not None else [])), v)[1], 4)] for v in qs]
    main = [table("Slope of the system on the institution across quantiles", ["Quantile", "Slope"], paths),
            coef_table([f"Slope at the {q:g} quantile", f"Mean delta CoVaR at {q:g}"], [b[1], dc.mean()], se, "CoVaR estimates", dist="z", note="Moving-block bootstrap standard errors."),
            table("Average risk measures", ["Measure", "Value"], [["VaR of the institution", f(vq.mean(), 4)], ["CoVaR of the system", f(cv.mean(), 4)], ["Delta CoVaR", f(dc.mean(), 4)]])]
    hit = float((x < cv).mean())
    Vh = float((z < vq).mean())
    n1 = int((x < cv).sum())
    LR = -2 * (n1 * np.log(q / max(hit, 1e-9)) + (len(x) - n1) * np.log((1 - q) / max(1 - hit, 1e-9)))
    diag = tests_table([test_row("Unconditional coverage of the institution's VaR", Vh, float(stats.binomtest(int((z < vq).sum()), len(z), q).pvalue), f"nominal {q:g}"),
                        test_row("Share of system returns below CoVaR", hit, float(stats.chi2.sf(max(LR, 0), 1)), "CoVaR conditions on distress, so this need not equal the quantile")], "Coverage")

    def v(sl=slice(None), qq=q, SS=S):
        def go():
            r = _covar(x[sl], z[sl], None if SS is None else SS[sl], qq)
            idx = np.arange(len(x))[sl]
            sd = boot_se(lambda i: _covar(x[idx][i], z[idx][i], None if SS is None else SS[idx][i], qq)[3].mean(), len(idx), 49, block=10)[0][0]
            return r[3].mean(), sd
        return go

    n = len(x)
    rob = [("Baseline mean delta CoVaR", lambda: (dc.mean(), se[1])), ("1% quantile", v(qq=0.01)), ("10% quantile", v(qq=0.10)), ("Without state variables", v(SS=None)),
           ("First half", v(slice(0, n // 2))), ("Second half", v(slice(n // 2, n)))]
    return paper("covar", "CoVaR", n, [stat("Delta CoVaR", dc.mean()), stat("Std. error", se[1])], pre, spec, main, diag, robust_table(rob),
                 [chart("CoVaR and delta CoVaR over time", list(range(n)), [("CoVaR", cv), ("Delta CoVaR", dc)], "Observation", "Return")])


# ------------------------------------------------------------------ 22. MES and SRISK
def _mes(ri, rm, q, k, lev, debt_ratio):
    crisis = rm <= np.quantile(rm, q)
    mes = -float(ri[crisis].mean())
    beta = float(np.cov(ri, rm)[0, 1] / rm.var(ddof=1))
    lrmes = 1 - np.exp(np.log(1 - min(max(mes, 0), 0.5)) * 18 * beta / max(beta, 1e-9)) if lev else None
    return mes, beta, lrmes


@register(MODELS, "mes_srisk", TS, "Marginal expected shortfall and SRISK",
          [F("institution", "Institution return (decimal)"), F("market", "Market return (decimal)"), TIME, F("q", "Market tail share", "num", 0.05),
           F("leverage", "Debt to market equity of the institution", "num", 10), F("capital", "Prudential capital ratio", "num", 0.08)])
def mes_srisk(df, s):
    d = data(df, s, ["institution", "market"], keep=("time",), time="time", min_n=500)
    ri, rm = d[s["institution"]].to_numpy(float), d[s["market"]].to_numpy(float)
    q, lev, k = float_option(s, "q", 0.05, "Tail share"), float_option(s, "leverage", 10, "Leverage"), float_option(s, "capital", 0.08, "Capital ratio")
    if np.abs(ri).max() > 1:
        raise OESError("Returns must be in decimals (0.01 for 1%).")

    def calc(ri, rm, q=q):
        crisis = rm <= np.quantile(rm, q)
        mes = -ri[crisis].mean()
        beta = np.cov(ri, rm)[0, 1] / rm.var(ddof=1)
        lrmes = 1 - np.exp(-18 * max(mes, 0))           # Acharya-Engle-Richardson approximation from daily MES
        srisk = k * lev - (1 - k) * (1 - lrmes)         # per unit of market equity
        return np.array([mes, beta, lrmes, srisk])

    est = calc(ri, rm)
    se = boot_se(lambda i: calc(ri[i], rm[i]), len(ri), 199, block=max(5, int(len(ri) ** (1 / 3))))[0]
    ut, _ = unit_root_table(d, [s["institution"], s["market"]])
    pre = [descriptives(d, [s["institution"], s["market"]]), ut, tests_table([_arch_row(ri, s["institution"]), _arch_row(rm, s["market"])], "Volatility clustering")]
    fit = Fit(ri, add_const(rm), hac=5)
    spec = coef_table(["Alpha", "Market beta"], fit.b, fit.se, "Market model", dist="z")
    main = coef_table(["Marginal expected shortfall (one day)", "Tail-period beta basis: unconditional beta", "Long-run MES (6-month approximation)", "SRISK per unit of market equity"], est, se,
                      "Systemic risk measures", dist="z", note=f"SRISK = k*D/E - (1-k)(1-LRMES) with k = {k:g}, D/E = {lev:g}. Positive values are a capital shortfall. LRMES = 1 - exp(-18 MES).")
    var = 0.94
    h = np.zeros(len(rm))
    h[0] = rm.var()
    for t in range(1, len(rm)):
        h[t] = var * h[t - 1] + (1 - var) * rm[t - 1] ** 2
    z = rm / np.sqrt(h)
    std_i = np.zeros(len(ri))
    hi = np.zeros(len(ri))
    hi[0] = ri.var()
    for t in range(1, len(ri)):
        hi[t] = var * hi[t - 1] + (1 - var) * ri[t - 1] ** 2
    tail = z <= np.quantile(z, q)
    dyn = -np.sqrt(hi) * np.mean((ri / np.sqrt(hi))[tail])
    crisis = rm <= np.quantile(rm, q)
    lower = stats.ttest_ind(ri[crisis] - fit.b[1] * rm[crisis], ri[~crisis] - fit.b[1] * rm[~crisis], equal_var=False)
    diag = [tests_table([test_row("Residual mean differs in market-tail days (asymmetric dependence)", lower.statistic, lower.pvalue, "H0: the linear market model holds in the tail")], "Tail dependence"),
            table("Conditional MES (EWMA volatility)", ["Item", "Value"], [["Average", f(dyn.mean(), 5)], ["Latest", f(dyn[-1], 5)], ["Maximum", f(dyn.max(), 5)]])]

    def v(sl=slice(None), qq=q):
        def go():
            a, b = ri[sl], rm[sl]
            return calc(a, b, qq)[0], boot_se(lambda i: calc(a[i], b[i], qq)[0], len(a), 99, block=10)[0][0]
        return go

    n = len(ri)
    w = np.abs(rm) < np.quantile(np.abs(rm), 0.995)
    rob = [("Baseline MES", lambda: (est[0], se[0])), ("1% market tail", v(qq=0.01)), ("10% market tail", v(qq=0.10)), ("Without the most extreme market days", v(w)),
           ("First half", v(slice(0, n // 2))), ("Second half", v(slice(n // 2, n)))]
    return paper("mes_srisk", "MES and SRISK", n, [stat("MES", est[0]), stat("SRISK per unit equity", est[3])], pre, spec, main, diag, robust_table(rob),
                 [chart("Conditional MES", list(range(n)), [("MES", dyn)], "Day", "Expected loss")])


# ------------------------------------------------------------------ 23. predictive regressions
def _ivx(y, x, h=1, beta_exp=0.95):
    """IVX instrument (Kostakis, Magdalinos and Stamatogiannis 2015) for a persistent predictor."""
    xl, yr = x[:-1], y[1:]
    n = len(yr)
    Rz = 1 - 1.0 / n ** beta_exp
    dx = np.r_[0, np.diff(xl)]
    z = np.zeros(n)
    for t in range(1, n):
        z[t] = Rz * z[t - 1] + dx[t]
    zd, xd, yd = z - z.mean(), xl - xl.mean(), yr - yr.mean()
    b = float(z @ yd / (z @ xd))
    e = yd - b * xd
    se = float(np.sqrt(np.sum((zd * e) ** 2)) / abs(z @ xd))
    return b, se


@register(MODELS, "predictive", TS, "Return predictability with persistent predictors (Stambaugh bias and IVX)",
          [F("y", "Return"), F("x", "Predictor"), TIME])
def predictive(df, s):
    d = data(df, s, ["y", "x"], keep=("time",), time="time", min_n=100)
    y, x = d[s["y"]].to_numpy(float), d[s["x"]].to_numpy(float)
    ols = Fit(y[1:], add_const(x[:-1]))
    ar = Fit(x[1:], add_const(x[:-1]))
    n = len(ar.e)
    rho = ar.b[1]
    phi = float(ols.e @ ar.e / (ar.e @ ar.e))
    bias = phi * (-(1 + 3 * rho) / n)
    b_sb = ols.b[1] - bias
    biv, siv = _ivx(y, x)
    ut, _ = unit_root_table(d, [s["y"], s["x"]])
    corr = float(np.corrcoef(ols.e, ar.e)[0, 1])
    pre = [descriptives(d, [s["y"], s["x"]]), ut]
    spec = table("Is OLS inference reliable?", ["Item", "Value"], [["AR(1) coefficient of the predictor", f(rho, 4)], ["Correlation of the two innovations", f(corr, 4)], ["Stambaugh bias of the OLS slope", f(bias, 6)]],
                 "A persistent predictor whose innovations are correlated with returns biases the slope and distorts its t test.")
    main = coef_table(["OLS", "OLS corrected for Stambaugh bias", "IVX"], [ols.b[1], b_sb, biv], [ols.se[1], ols.se[1], siv], "Predictive slope", dist="z",
                      note="IVX inference stays valid across stationary, near-unit-root and unit-root predictors.")
    start = max(60, len(y) // 3)
    e_m, e_p = [], []
    for t in range(start, len(y)):
        b = np.linalg.lstsq(add_const(x[:t - 1]), y[1:t], rcond=None)[0]
        e_p.append(y[t] - b[0] - b[1] * x[t - 1])
        e_m.append(y[t] - y[1:t].mean())
    e_p, e_m = np.array(e_p), np.array(e_m)
    r2os = 1 - (e_p @ e_p) / (e_m @ e_m)
    cw = e_m ** 2 - (e_p ** 2 - (e_m - e_p) ** 2)
    cwt = cw.mean() / (cw.std(ddof=1) / np.sqrt(len(cw)))
    diag = [tests_table([test_row("Clark-West: predictor beats the historical mean", cwt, float(stats.norm.sf(cwt)), "one-sided, out of sample")]),
            table("Out-of-sample fit", ["Item", "Value"], [["Out-of-sample R-squared", f(r2os, 5)], ["Forecasts", len(e_p)]])]

    def v(sl=slice(None)):
        def go():
            return _ivx(y[sl], x[sl])
        return go

    m = len(y)
    rob = [("Baseline IVX slope", lambda: (biv, siv)), ("IVX persistence exponent 0.8", lambda: _ivx(y, x, beta_exp=0.8)), ("First half", v(slice(0, m // 2))), ("Second half", v(slice(m // 2, m))),
           ("Winsorised returns", lambda: _ivx(np.clip(y, np.quantile(y, 0.01), np.quantile(y, 0.99)), x))]
    return paper("predictive", "Predictive regression", n, [stat("IVX slope", biv), stat("Std. error", siv), stat("Out-of-sample R2", r2os, 5)], pre, spec, main, diag, robust_table(rob))


# ------------------------------------------------------------------ 24. event study on returns
def _car(z, firm, y, m, k, W, est_len, model="market"):
    cars, ars = [], []
    for _, g in z.groupby(firm, sort=False):
        t = g[k].to_numpy()
        ev = (t >= -W) & (t <= W)
        es = (t < -W - 5) & (t >= -W - 5 - est_len)
        if ev.sum() != 2 * W + 1 or es.sum() < 30:
            continue
        ry, rm = g[y].to_numpy(float), g[m].to_numpy(float)
        if model == "market":
            b = np.linalg.lstsq(add_const(rm[es]), ry[es], rcond=None)[0]
            a = ry - b[0] - b[1] * rm
        elif model == "adjusted":
            a = ry - rm
        else:
            a = ry - ry[es].mean()
        sd = a[es].std(ddof=2)
        order = np.argsort(t[ev])
        ars.append(a[ev][order] / 1.0)
        cars.append((a[ev].sum(), a[ev].sum() / (sd * np.sqrt(ev.sum()))))
    if len(cars) < 5:
        raise OESError("At least five events with a full window and 30 estimation days are needed.")
    return np.array(cars), np.array(ars)


@register(MODELS, "fin_event", TS, "Event study of abnormal returns",
          [F("y", "Stock return"), F("market", "Market return"), F("firm", "Event / firm identifier"), F("day", "Day relative to the event"),
           F("window", "Days each side of the event", "num", 5), F("estimation", "Estimation window length", "num", 120)])
def fin_event(df, s):
    d = data(df, s, ["y", "market", "day"], keep=("firm",), min_n=200)
    y, m, firm, k = s["y"], s["market"], s["firm"], s["day"]
    W, L = int_option(s, "window", 5, 0, 30, "Window"), int_option(s, "estimation", 120, 30, 500, "Estimation window")
    cars, ars = _car(d, firm, y, m, k, W, L)
    N = len(cars)
    car = cars[:, 0]
    mean, se = car.mean(), car.std(ddof=1) / np.sqrt(N)
    scar = cars[:, 1]
    bmp = scar.mean() / (scar.std(ddof=1) / np.sqrt(N))
    sign = stats.binomtest(int((car > 0).sum()), N, 0.5).pvalue
    wil = stats.wilcoxon(car)
    aar = ars.mean(0)
    aar_se = ars.std(0, ddof=1) / np.sqrt(N)
    days = list(range(-W, W + 1))
    pre = [descriptives(d, [y, m]), table("Sample", ["Item", "Value"], [["Events used", N], ["Events dropped (incomplete windows)", int(d[firm].nunique() - N)], ["Event window", f"[-{W}, +{W}]"], ["Estimation window", L]])]
    spec = table("Normal-return models", ["Model", "Mean CAR"], [[n, f(_car(d, firm, y, m, k, W, L, md)[0][:, 0].mean(), 5)] for n, md in (("Market model", "market"), ("Market-adjusted", "adjusted"), ("Constant mean", "mean"))])
    main = [coef_table([f"CAR [-{W}, +{W}]"], [mean], [se], "Cumulative average abnormal return", dist="z"),
            table("Average abnormal return by day", ["Day", "AAR", "t", "Cumulative AAR"], [[dd, f(a, 5), f(a / e, 3), f(c, 5)] for dd, a, e, c in zip(days, aar, aar_se, aar.cumsum())])]
    diag = tests_table([test_row("Cross-sectional t", mean / se, pz(mean, se), "H0: no abnormal return"), test_row("Standardised cross-sectional (BMP)", bmp, float(2 * stats.norm.sf(abs(bmp))), "robust to event-induced variance"),
                        test_row("Sign test", float((car > 0).mean()), float(sign), "share of positive CARs"), test_row("Wilcoxon signed rank", wil.statistic, wil.pvalue, "")], "Parametric and non-parametric tests")

    def v(ww=W, ll=L, md="market", trim=False, frame=d):
        def go():
            c = _car(frame, firm, y, m, k, ww, ll, md)[0][:, 0]
            if trim:
                c = c[(c >= np.quantile(c, 0.05)) & (c <= np.quantile(c, 0.95))]
            return c.mean(), c.std(ddof=1) / np.sqrt(len(c))
        return go

    rob = [("Baseline CAR", lambda: (mean, se)), ("Window of one day each side", v(ww=1)), ("Window twice as wide", v(ww=2 * W)), ("Shorter estimation window", v(ll=max(L // 2, 30))),
           ("Market-adjusted returns", v(md="adjusted")), ("Trim the 5% tails of CARs", v(trim=True)), ("Placebo event 40 days earlier", v(frame=d.assign(**{k: d[k] + 40})))]
    ch = [chart("Average and cumulative abnormal returns", days, [("AAR", aar), ("CAAR", aar.cumsum())], "Event day", "Return")]
    return paper("fin_event", "Event study of returns", N, [stat("CAR", mean), stat("Std. error", se), stat("Events", N)], pre, spec, main, diag, robust_table(rob), ch)


# ------------------------------------------------------------------ 25. Fama-MacBeth
def _fmb(z, y, xs, t, L=3):
    coefs, r2 = [], []
    for _, g in z.groupby(t, sort=True):
        if len(g) <= len(xs) + 2:
            continue
        r = Fit(g[y].to_numpy(float), add_const(g[xs].to_numpy(float)))
        coefs.append(r.b)
        r2.append(r.r2)
    C = np.array(coefs)
    if len(C) < 12:
        raise OESError("At least 12 periods with enough assets are needed.")
    m = C.mean(0)
    se = []
    for j in range(C.shape[1]):
        u = C[:, j] - m[j]
        v = u @ u / len(u)
        for l in range(1, L + 1):
            v += 2 * (1 - l / (L + 1)) * (u[l:] @ u[:-l]) / len(u)
        se.append(np.sqrt(max(v, 0) / len(u)))
    return m, np.array(se), C, float(np.mean(r2))


@register(MODELS, "fama_macbeth", PD, "Fama-MacBeth cross-sectional regressions", [F("y", "Return"), F("x", "Characteristics (known before the return)", "cols"), F("unit", "Asset"), F("time", "Period")])
def fama_macbeth(df, s):
    d = data(df, s, ["y", "x"], keep=("unit", "time"), time="time", min_n=200)
    y, xs, u, t = s["y"], list(s["x"]), s["unit"], s["time"]
    m, se, C, r2 = _fmb(d, y, xs, t)
    names = ["Constant"] + xs
    pre = [descriptives(d, [y] + xs), table("Panel dimensions", ["Item", "Value"], [["Assets", d[u].nunique()], ["Periods", d[t].nunique()], ["Observations", len(d)]])]
    corr = d[xs].corr().to_numpy()
    spec = table("Correlations of the characteristics", ["Variable"] + xs, [[v] + [f(c, 3) for c in corr[i]] for i, v in enumerate(xs)])
    pooled = Fit(d[y], add_const(d[xs].to_numpy(float)), cluster=d[t])
    main = [coef_table(names, m, se, "Fama-MacBeth average slopes", dist="t", df=len(C) - 1, note=f"Newey-West standard errors with 3 lags on the period-by-period slopes. Average cross-section R-squared {r2:.4f}."),
            coef_table(names, pooled.b, pooled.se, "Pooled OLS, clustered by period", dist="z")]
    rows = [test_row("All slopes are zero (Wald on the average slopes)", float(m[1:] @ np.linalg.pinv(np.cov(C[:, 1:].T).reshape(len(xs), len(xs)) / len(C)) @ m[1:]),
                     float(stats.chi2.sf(m[1:] @ np.linalg.pinv(np.cov(C[:, 1:].T).reshape(len(xs), len(xs)) / len(C)) @ m[1:], len(xs))), f"chi2({len(xs)})")]
    h = len(C) // 2
    for j, v_ in enumerate(xs, 1):
        tt = stats.ttest_ind(C[:h, j], C[h:, j], equal_var=False)
        rows.append(test_row(f"{v_}: same premium in both halves", tt.statistic, tt.pvalue, ""))
    diag = tests_table(rows, "Joint and stability tests")

    def v(frame=d, L=3):
        def go():
            r = _fmb(frame, y, xs, t, L)
            return r[0][1], r[1][1]
        return go

    per = sorted(d[t].unique())
    w = d.copy()
    for c in xs + [y]:
        w[c] = w.groupby(t)[c].transform(lambda a: a.clip(a.quantile(0.01), a.quantile(0.99)))
    rk = d.copy()
    for c in xs:
        rk[c] = rk.groupby(t)[c].rank(pct=True) - 0.5
    rob = [(f"Baseline premium on {xs[0]}", v()), ("No Newey-West lags", v(L=0)), ("Twelve lags", v(L=12)), ("Winsorised within period", v(w)), ("Ranks of characteristics (different units)", v(rk)),
           ("First half", v(d[d[t] <= per[len(per) // 2 - 1]])), ("Second half", v(d[d[t] > per[len(per) // 2 - 1]]))]
    return paper("fama_macbeth", "Fama-MacBeth regressions", len(d), [stat(f"Premium on {xs[0]}", m[1]), stat("Std. error", se[1])], pre, spec, main, diag, robust_table(rob),
                 [chart(f"Cumulative slope on {xs[0]}", list(range(len(C))), [("Cumulative premium", C[:, 1].cumsum())], "Period", "Sum of slopes")])


# ------------------------------------------------------------------ 26. portfolio sorts
def _sorts(d, ret, x, t, G, weight=None):
    out = []
    for _, g in d.groupby(t, sort=True):
        if len(g) < 3 * G:
            continue
        q = pd.qcut(g[x].rank(method="first"), G, labels=False)
        if weight:
            out.append([np.average(g[ret][q == j], weights=g[weight][q == j]) for j in range(G)])
        else:
            out.append([g[ret][q == j].mean() for j in range(G)])
    R = np.array(out)
    if len(R) < 12:
        raise OESError("At least 12 periods with enough assets are needed.")
    return R


def _nw_mean(u, L=3):
    m = u.mean()
    e = u - m
    v = e @ e / len(e)
    for l in range(1, L + 1):
        v += 2 * (1 - l / (L + 1)) * (e[l:] @ e[:-l]) / len(e)
    return m, float(np.sqrt(max(v, 0) / len(e)))


@register(MODELS, "portfolio_sorts", PD, "Characteristic-sorted portfolios", [F("y", "Return"), F("sort", "Sorting characteristic"), F("factor", "Market factor", required=False),
                                                                              F("unit", "Asset"), F("time", "Period"), F("groups", "Number of portfolios", "num", 5)])
def portfolio_sorts(df, s):
    keys = ["y", "sort"] + (["factor"] if s.get("factor") else [])
    d = data(df, s, keys, keep=("unit", "time"), time="time", min_n=200)
    y, x, t = s["y"], s["sort"], s["time"]
    G = int_option(s, "groups", 5, 2, 20, "Portfolios")
    R = _sorts(d, y, x, t, G)
    spread = R[:, -1] - R[:, 0]
    m, se = _nw_mean(spread)
    rows = [[f"Portfolio {j+1}", f(R[:, j].mean(), 5), f(_nw_mean(R[:, j])[1], 5), f(R[:, j].std(ddof=1), 5), f(R[:, j].mean() / R[:, j].std(ddof=1), 4)] for j in range(G)]
    rows.append(["High minus low", f(m, 5), f(se, 5), f(spread.std(ddof=1), 5), f(m / spread.std(ddof=1), 4)])
    pre = [descriptives(d, [y, x]), table("Panel dimensions", ["Item", "Value"], [["Assets", d[s["unit"]].nunique()], ["Periods used", len(R)]])]
    spec = table("Persistence of the characteristic", ["Item", "Value"], [["Average correlation with its previous value", f(d.sort_values([s["unit"], t]).groupby(s["unit"])[x].apply(lambda a: a.autocorr()).mean(), 4)]])
    main = table("Portfolio returns (equal weighted)", ["Portfolio", "Mean return", "NW std. err.", "Std. dev.", "Sharpe per period"], rows, "Portfolios are formed each period on the characteristic known at the start of the period.")
    mrs = np.diff(R.mean(0))
    rng = np.random.default_rng(0)
    T = len(R)
    stat_m = mrs.min() if m > 0 else (-mrs).min()
    sign = 1 if m > 0 else -1
    D = sign * np.diff(R, axis=1)
    boots = []
    for _ in range(499):
        st = rng.integers(0, T, int(np.ceil(T / 6)))
        i = np.concatenate([(np.arange(a, a + 6) % T) for a in st])[:T]
        boots.append((D[i].mean(0) - D.mean(0)).min())
    pm = float(np.mean(np.array(boots) > stat_m))
    rows_t = [test_row("High minus low is zero", m / se, pz(m, se), "Newey-West t"), test_row("Monotonic relation (Patton-Timmermann)", stat_m, pm, "H0: not strictly monotonic")]
    diag = [tests_table(rows_t)]
    if s.get("factor"):
        fm = d.groupby(t)[s["factor"]].first().to_numpy()[:len(R)]
        a = Fit(spread, add_const(fm), hac=3)
        diag.append(coef_table(["Alpha", "Market beta"], a.b, a.se, "Spread return against the market factor", dist="z"))

    def v(frame=d, gg=G, sl=slice(None)):
        def go():
            r = _sorts(frame, y, x, t, gg)
            return _nw_mean((r[:, -1] - r[:, 0])[sl])
        return go

    wz = d.assign(**{y: d.groupby(t)[y].transform(lambda a: a.clip(a.quantile(0.01), a.quantile(0.99)))})
    rob = [("Baseline high minus low", lambda: (m, se)), ("Three portfolios", v(gg=3)), ("Ten portfolios", v(gg=10)), ("Winsorised returns", v(wz)),
           ("First half", v(sl=slice(0, T // 2))), ("Second half", v(sl=slice(T // 2, T)))]
    return paper("portfolio_sorts", "Portfolio sorts", len(d), [stat("High minus low", m, 5), stat("Std. error", se, 5)], pre, spec, main, diag, robust_table(rob),
                 [chart("Cumulative high-minus-low return", list(range(T)), [("High minus low", spread.cumsum())], "Period", "Cumulative return")])


# ------------------------------------------------------------------ 27. uncovered interest parity
@register(MODELS, "uip", TS, "Uncovered interest parity and the forward premium puzzle",
          [F("spot", "Log spot exchange rate (home per foreign)"), F("diff", "Interest differential, home minus foreign, per period"), TIME, F("horizon", "Horizon (periods)", "num", 1)])
def uip(df, s):
    d = data(df, s, ["spot", "diff"], keep=("time",), time="time", min_n=80)
    e, i = d[s["spot"]].to_numpy(float), d[s["diff"]].to_numpy(float)
    h = int_option(s, "horizon", 1, 1, 24, "Horizon")

    def reg(e, i, h=h):
        dep = e[h:] - e[:-h]
        x = h * i[:-h]
        return Fit(dep, add_const(x), hac=max(h - 1, 0) + 2), dep, x

    r, dep, x = reg(e, i)
    d["_de"] = d[s["spot"]].diff()
    ut, _ = unit_root_table(d, [s["spot"], "_de", s["diff"]])
    pre = [descriptives(d, [s["spot"], s["diff"]]), ut]
    spec = table("Carry statistics", ["Item", "Value"], [["Persistence of the differential (AR1)", f(np.corrcoef(i[1:], i[:-1])[0, 1], 4)], ["Std. dev. of depreciation / of differential", f(dep.std() / x.std(), 2)]])
    main = coef_table(["Alpha", "Beta (UIP implies 1)"], r.b, r.se, "Fama regression", dist="z", note=f"Depreciation over {h} period(s) on the interest differential. Newey-West standard errors.")
    w = (r.b[1] - 1) / r.se[1]
    W, p = None, None
    R = r.b - np.array([0.0, 1.0])
    W = float(R @ np.linalg.pinv(r.V) @ R)
    ex = dep - x
    carry = -np.sign(x) * ex * -1
    carry = np.where(x > 0, -ex, ex)
    cm, cs = carry.mean(), carry.std(ddof=1)
    pos = Fit(dep, add_const(x * (x > 0), x * (x <= 0)), hac=2)
    diag = [tests_table([test_row("Beta equals 1", w, float(2 * stats.norm.sf(abs(w))), ""), test_row("Joint: alpha 0 and beta 1", W, float(stats.chi2.sf(W, 2)), "chi2(2)"),
                         test_row("Asymmetry: same beta for positive and negative differentials", (pos.b[1] - pos.b[2]) / np.sqrt(pos.V[1, 1] + pos.V[2, 2] - 2 * pos.V[1, 2]),
                                  pz(pos.b[1] - pos.b[2], np.sqrt(max(pos.V[1, 1] + pos.V[2, 2] - 2 * pos.V[1, 2], 1e-12))), "")]),
            table("Carry trade (borrow low, lend high)", ["Item", "Value"], [["Mean excess return per horizon", f(cm, 5)], ["Sharpe ratio", f(cm / cs, 4)], ["Skewness", f(stats.skew(carry), 3)]])]

    def v(sl=slice(None), hh=h):
        def go():
            rr = reg(e[sl], i[sl], hh)[0]
            return rr.b[1], rr.se[1]
        return go

    n = len(e)
    keep = np.abs(dep) < np.quantile(np.abs(dep), 0.99)
    tr = Fit(dep[keep], add_const(x[keep]), hac=2)
    rob = [("Baseline beta", v()), ("Horizon 3", v(hh=3)), ("Horizon 12", v(hh=12)), ("First half", v(slice(0, n // 2))), ("Second half", v(slice(n // 2, n))), ("Without the 1% largest moves", lambda: (tr.b[1], tr.se[1]))]
    return paper("uip", "Uncovered interest parity", len(dep), [stat("Beta", r.b[1]), stat("Std. error", r.se[1]), stat("Carry Sharpe", cm / cs)], pre, spec, main, diag, robust_table(rob),
                 [chart("Cumulative carry return", list(range(len(carry))), [("Carry", carry.cumsum())], "Period", "Log return")])


# ------------------------------------------------------------------ 28. convergence clubs
def _logt(P, r=0.3):
    """Phillips-Sul (2007) log t regression on a units x time matrix of positive levels."""
    h = P / P.mean(0)
    H = ((h - 1) ** 2).mean(0)
    T = P.shape[1]
    t = np.arange(1, T + 1)
    s = int(r * T)
    y = np.log(H[0] / H[s:]) - 2 * np.log(np.log(t[s:]))
    fit = Fit(y, add_const(np.log(t[s:])), hac=int(4 * (len(y) / 100) ** (2 / 9)))
    return fit.b[1], fit.se[1], fit.b[1] / fit.se[1], H


def _clubs(P, names):
    order = np.argsort(-P[:, -max(1, P.shape[1] // 4):].mean(1))
    rest = list(order)
    clubs = []
    while len(rest) >= 2:
        core = None
        for i in range(len(rest) - 1):
            if _logt(P[rest[i:i + 2]])[2] > -1.65:
                core = rest[i:i + 2]
                j = i + 2
                while j < len(rest) and _logt(P[core + [rest[j]]])[2] > -1.65:
                    core = core + [rest[j]]
                    j += 1
                break
        if core is None:
            break
        for u in [u for u in rest if u not in core]:
            if _logt(P[core + [u]])[2] > 0:
                if _logt(P[core + [u]])[2] > -1.65:
                    core = core + [u]
        clubs.append(core)
        rest = [u for u in rest if u not in core]
    return clubs, rest


@register(MODELS, "convergence_clubs", PD, "Convergence and convergence clubs (Phillips-Sul)", [F("y", "Level (positive, e.g. income per head)"), F("unit", "Unit"), F("time", "Period")])
def convergence_clubs(df, s):
    d = data(df, s, ["y"], keep=("unit", "time"), time="time", min_n=60)
    y, u, t = s["y"], s["unit"], s["time"]
    W = d.pivot_table(index=u, columns=t, values=y)
    if W.isna().any().any():
        raise OESError("The panel must be balanced.")
    P = W.to_numpy(float)
    if (P <= 0).any():
        raise OESError("The variable must be positive (use levels, not logs or growth rates).")
    N, T = P.shape
    if N < 5 or T < 15:
        raise OESError("Needs at least 5 units and 15 periods.")
    b, se, tv, H = _logt(P)
    sd = np.log(P).std(0, ddof=1)
    g = (np.log(P[:, -1]) - np.log(P[:, 0])) / (T - 1)
    bc = Fit(g, add_const(np.log(P[:, 0])))
    sig = Fit(sd, add_const(np.arange(T)), hac=4)
    pre = [descriptives(d, [y]), table("Panel dimensions", ["Units", "Periods"], [[N, T]])]
    spec = [coef_table(["Constant", "Log initial level"], bc.b, bc.se, "Beta convergence: growth on the initial level", dist="t", df=N - 2),
            coef_table(["Constant", "Trend"], sig.b, sig.se, "Sigma convergence: trend in the cross-section dispersion", dist="z")]
    clubs, out = _clubs(P, list(W.index))
    rows = []
    for k, c in enumerate(clubs, 1):
        bb, _, tt, _ = _logt(P[c])
        rows.append([f"Club {k}", len(c), ", ".join(str(W.index[i]) for i in c), f(bb, 4), f(tt, 3)])
    if out:
        rows.append(["Diverging", len(out), ", ".join(str(W.index[i]) for i in out), None, None])
    main = [coef_table(["log t (all units)"], [b], [se], "Phillips-Sul log t regression", dist="z", note="Convergence of the whole panel is rejected if t < -1.65."),
            table("Convergence clubs", ["Club", "Units", "Members", "log t slope", "t"], rows, "Data-driven clustering: core group, then sieve. Inspect marginal members.")]
    lam = np.log(np.maximum(-bc.b[1] * (T - 1) * 0 + (1 + bc.b[1] * (T - 1)), 1e-9)) * -1 / (T - 1)
    diag = [tests_table([test_row("Overall convergence (one-sided log t)", tv, float(stats.norm.cdf(tv)), "reject convergence when small")]),
            table("Implied speed of beta convergence", ["Item", "Value"], [["Speed per period", f(lam, 5)], ["Half-life (periods)", f(np.log(2) / lam, 1) if lam > 0 else "no convergence"]])]

    def v(PP=P, r=0.3):
        def go():
            a = _logt(PP, r)
            return a[0], a[1]
        return go

    rob = [("Baseline log t slope", v()), ("Discard 20%", v(r=0.2)), ("Discard 40%", v(r=0.4)), ("Without the richest unit", v(np.delete(P, P[:, -1].argmax(), 0))),
           ("Without the poorest unit", v(np.delete(P, P[:, -1].argmin(), 0))), ("Later two thirds of the periods", v(P[:, T // 3:]))]
    return paper("convergence_clubs", "Convergence clubs", N * T, [stat("log t slope", b), stat("t statistic", tv), stat("Clubs", len(clubs))], pre, spec, main, diag, robust_table(rob),
                 [chart("Cross-section dispersion", [str(c) for c in W.columns], [("Std. dev. of logs", sd)], "Period", "Dispersion")])


# ------------------------------------------------------------------ 29. saving-investment
def _fe(d, y, xs, u, t=None, trend=False):
    g = [d[u].to_numpy()] + ([d[t].to_numpy()] if t else [])
    M = demean(d[[y] + xs].to_numpy(float), g)
    return Fit(M[:, 0], M[:, 1:], cluster=d[u], absorbed=d[t].nunique() if t else 0)


@register(MODELS, "saving_investment", PD, "Saving-investment correlation (Feldstein-Horioka)", [F("investment", "Investment (% of GDP)"), F("saving", "Saving (% of GDP)"), F("unit", "Country"), F("time", "Year")])
def saving_investment(df, s):
    d = data(df, s, ["investment", "saving"], keep=("unit", "time"), time="time", min_n=100)
    y, x, u, t = s["investment"], s["saving"], s["unit"], s["time"]
    d = d.sort_values([u, t], kind="stable").reset_index(drop=True)
    d["_dy"], d["_dx"] = d.groupby(u)[y].diff(), d.groupby(u)[x].diff()
    d["_ly"], d["_lx"] = d.groupby(u)[y].shift(), d.groupby(u)[x].shift()
    pooled = Fit(d[y], add_const(d[x]), cluster=d[u])
    fe, tw = _fe(d, y, [x], u), _fe(d, y, [x], u, t)
    mg = []
    for _, g in d.groupby(u):
        if len(g) > 10:
            mg.append(np.linalg.lstsq(add_const(g[x]), g[y], rcond=None)[0][1])
    mg = np.array(mg)
    ec = d.dropna(subset=["_dy", "_ly"])
    ecm = _fe(ec, "_dy", ["_ly", "_lx", "_dx"], u)
    theta = -ecm.b[1] / ecm.b[0]
    G = np.array([ecm.b[1] / ecm.b[0] ** 2, -1 / ecm.b[0], 0])
    theta_se = float(np.sqrt(G @ ecm.V @ G))
    W = d.pivot_table(index=t, columns=u, values=y).dropna(axis=1)
    res = demean(d[[y, x]].to_numpy(float), [d[u].to_numpy()])
    E = d[[u, t]].assign(e=res[:, 0] - fe.b[0] * res[:, 1]).pivot_table(index=t, columns=u, values="e")
    C = E.corr().to_numpy()
    iu = np.triu_indices(C.shape[0], 1)
    Tn = E.notna().sum().min()
    N = C.shape[0]
    cd = np.sqrt(2 * Tn / (N * (N - 1))) * np.nansum(C[iu])
    pre = [descriptives(d, [y, x]), table("Panel dimensions", ["Countries", "Years"], [[d[u].nunique(), d[t].nunique()]])]
    spec = tests_table([test_row("Pesaran CD: cross-sectional dependence in FE residuals", cd, float(2 * stats.norm.sf(abs(cd))), "H0: independence")], "Cross-sectional dependence")
    main = [coef_table(["Pooled OLS", "Country fixed effects", "Two-way fixed effects", "Mean group"], [pooled.b[1], fe.b[0], tw.b[0], mg.mean()],
                       [pooled.se[1], fe.se[0], tw.se[0], mg.std(ddof=1) / np.sqrt(len(mg))], "Saving-retention coefficient", dist="z", note="Near 1 would indicate low capital mobility; near 0 high mobility."),
            coef_table(["Long-run coefficient", "Error-correction speed"], [theta, ecm.b[0]], [theta_se, ecm.se[0]], "Error-correction form with country effects", dist="z")]
    sw = mg
    diag = [tests_table([test_row("Retention coefficient equals 1 (FE)", (fe.b[0] - 1) / fe.se[0], pz(fe.b[0] - 1, fe.se[0]), "")]),
            table("Slope heterogeneity across countries", ["Item", "Value"], [["Min", f(sw.min(), 4)], ["Median", f(np.median(sw), 4)], ["Max", f(sw.max(), 4)], ["Std. dev.", f(sw.std(ddof=1), 4)]])]
    yrs = sorted(d[t].unique())

    def v(frame=d, two=False):
        def go():
            r = _fe(frame, y, [x], u, t if two else None)
            return r.b[0], r.se[0]
        return go

    big = d.groupby(u)[x].mean().idxmax()
    av = d.assign(_p=(d[t].map({v_: i for i, v_ in enumerate(yrs)}) // 5)).groupby([u, "_p"], as_index=False)[[y, x]].mean()
    rob = [("Baseline fixed effects", v()), ("Two-way fixed effects", v(two=True)), ("Five-year averages", v(av)), ("First half", v(d[d[t] <= yrs[len(yrs) // 2 - 1]])),
           ("Second half", v(d[d[t] > yrs[len(yrs) // 2 - 1]])), ("Without the highest-saving country", v(d[d[u] != big]))]
    return paper("saving_investment", "Saving-investment correlation", len(d), [stat("FE coefficient", fe.b[0]), stat("Long-run coefficient", theta)], pre, spec, main, diag, robust_table(rob))


# ------------------------------------------------------------------ 30. early warning
def _logit(y, X, ridge=1e-8):
    b = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        H = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(len(b))
        step_ = np.linalg.solve(H, X.T @ (y - p) - ridge * b)
        b += step_
        if np.abs(step_).max() < 1e-9:
            break
    p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
    return b, p, np.linalg.pinv((X * (p * (1 - p))[:, None]).T @ X)


def _auc(y, p):
    r = stats.rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        raise OESError("Both crisis and calm observations are needed.")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


@register(MODELS, "early_warning", PD, "Crisis early-warning system", [F("y", "Crisis-ahead dummy"), F("x", "Indicators", "cols"), F("unit", "Country"), F("time", "Year"),
                                                                       F("cost", "Weight on missing a crisis (0 to 1)", "num", 0.5)])
def early_warning(df, s):
    d = data(df, s, ["y", "x"], keep=("unit", "time"), time="time", min_n=200)
    xs, u, t = list(s["x"]), s["unit"], s["time"]
    y = d[s["y"]].to_numpy(float)
    if not np.isin(y, [0, 1]).all() or y.sum() < 10:
        raise OESError("The crisis dummy must be 0/1 with at least ten crisis observations.")
    mu_c = float_option(s, "cost", 0.5, "Weight")
    X = add_const(d[xs].to_numpy(float))
    b, p, V = _logit(y, X)
    sc = X * (y - p)[:, None]
    codes = pd.factorize(d[u])[0]
    g = np.zeros((codes.max() + 1, X.shape[1]))
    np.add.at(g, codes, sc)
    Vc = V @ (g.T @ g) @ V * len(g) / (len(g) - 1)

    def usefulness(y, sig):
        a = [(mu_c * (1 - sig[y == 1].mean()) + (1 - mu_c) * sig[y == 0].mean())]
        return min(mu_c, 1 - mu_c) - a[0]

    def best(y, z):
        cuts = np.quantile(z, np.linspace(0.02, 0.98, 97))
        u_ = [usefulness(y, (z >= c).astype(float)) for c in cuts]
        k = int(np.argmax(u_))
        return cuts[k], u_[k]

    rows = []
    for v in xs:
        z = d[v].to_numpy(float)
        a = _auc(y, z)
        z = z if a >= 0.5 else -z
        c, uu = best(y, z)
        sig = z >= c
        nsr = sig[y == 0].mean() / max(sig[y == 1].mean(), 1e-9)
        rows.append([v, "high" if a >= 0.5 else "low", f(max(a, 1 - a), 4), f(nsr, 3), f(uu, 4)])
    cut, use = best(y, p)
    sig = p >= cut
    tab = [["Crisis follows", int((sig & (y == 1)).sum()), int((~sig & (y == 1)).sum())], ["No crisis", int((sig & (y == 0)).sum()), int((~sig & (y == 0)).sum())]]
    pre = [descriptives(d, xs), table("Crisis frequency", ["Item", "Value"], [["Observations", len(y)], ["Crisis-ahead observations", int(y.sum())], ["Frequency", f(y.mean(), 4)]])]
    spec = table("Signals approach: one indicator at a time", ["Indicator", "Signals when", "AUROC", "Noise-to-signal", "Usefulness"], rows)
    me = (p * (1 - p)).mean() * b[1:]
    auc = _auc(y, p)
    main = [coef_table(["Constant"] + xs, b, np.sqrt(np.diag(Vc)), "Pooled logit early-warning model", dist="z", note="Standard errors clustered by country."),
            table("Average marginal effects", ["Variable", "Effect on crisis probability"], [[v, f(m_, 5)] for v, m_ in zip(xs, me)]),
            table("Signals at the usefulness-maximising threshold", ["Outcome", "Signal", "No signal"], tab, f"Threshold {cut:.4f}, usefulness {use:.4f}, AUROC {auc:.4f}.")]
    yrs = sorted(d[t].unique())
    mid = yrs[int(len(yrs) * 0.6)]
    tr, te = (d[t] <= mid).to_numpy(), (d[t] > mid).to_numpy()
    b_tr = _logit(y[tr], X[tr])[0]
    oos = _auc(y[te], X[te] @ b_tr) if 0 < y[te].sum() < te.sum() else np.nan
    loo = np.full(len(y), np.nan)
    for c in np.unique(codes):
        m = codes != c
        loo[~m] = X[~m] @ _logit(y[m], X[m])[0]
    bins = pd.qcut(p, 10, labels=False, duplicates="drop")
    hl = sum(((y[bins == k].sum() - p[bins == k].sum()) ** 2) / max((p[bins == k] * (1 - p[bins == k])).sum(), 1e-9) for k in np.unique(bins))
    diag = [tests_table([test_row("Hosmer-Lemeshow calibration", hl, float(stats.chi2.sf(hl, max(len(np.unique(bins)) - 2, 1))), "H0: well calibrated")]),
            table("Out-of-sample discrimination", ["Test", "AUROC"], [["In sample", f(auc, 4)], [f"Trained to {mid}, tested after", f(oos, 4)], ["Leave one country out", f(_auc(y, loo), 4)]])]

    def v(Xm=X, m=np.ones(len(y), bool), j=1):
        def go():
            bb, _, VV = _logit(y[m], Xm[m])
            return bb[j], np.sqrt(VV[j, j])
        return go

    w = d[xs].clip(d[xs].quantile(0.01), d[xs].quantile(0.99), axis=1)
    dm = demean(d[xs].to_numpy(float), [d[u].to_numpy()])
    rob = [(f"Baseline coefficient on {xs[0]}", lambda: (b[1], np.sqrt(Vc[1, 1]))), ("Winsorised indicators", v(add_const(w.to_numpy(float)))), ("Indicators demeaned by country", v(add_const(dm))),
           ("Training years only", v(m=tr)), ("Without the country with most crises", v(m=(d[u] != d.groupby(u)[s["y"]].sum().idxmax()).to_numpy()))]
    return paper("early_warning", "Early-warning system", len(y), [stat("AUROC", auc), stat("Usefulness", use)], pre, spec, main, diag, robust_table(rob))
