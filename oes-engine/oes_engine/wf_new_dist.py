"""Ten distribution, demand and productivity paper workflows."""
import numpy as np
import pandas as pd
from scipy import optimize, stats

from .core import OESError, chart, coef_table, f, float_option, int_option, stat, table, test_row, tests_table
from .wf_core import descriptives
from .wf_kit import F, Fit, add_const, boot_se, data, demean, paper, pz, register, robust_table

MODELS = []
ME, PD = "Causal inference", "Panel data"


def _groups(df, s, extra=("x",), min_n=200):
    d = data(df, s, ["y", "group"] + list(extra), min_n=min_n)
    g = d[s["group"]].to_numpy(float)
    if not np.isin(g, [0, 1]).all() or g.mean() in (0, 1):
        raise OESError("The group variable must be a 0/1 dummy with both values.")
    return d, d[s["y"]].to_numpy(float), g


# ------------------------------------------------------------------ 31. Oaxaca-Blinder
def _oaxaca(y, X, g, ref="pooled"):
    X1, X0 = X[g == 1], X[g == 0]
    b1 = np.linalg.lstsq(X1, y[g == 1], rcond=None)[0]
    b0 = np.linalg.lstsq(X0, y[g == 0], rcond=None)[0]
    m1, m0 = X1.mean(0), X0.mean(0)
    if ref == "0":
        bs = b0
    elif ref == "1":
        bs = b1
    else:
        bs = np.linalg.lstsq(np.column_stack([X, g]), y, rcond=None)[0][:-1]
    expl = (m1 - m0) * bs
    unex = m1 * (b1 - bs) + m0 * (bs - b0)
    gap = y[g == 1].mean() - y[g == 0].mean()
    return np.concatenate([[gap, expl.sum(), unex.sum()], expl[1:], unex]), b0, b1


@register(MODELS, "oaxaca", ME, "Oaxaca-Blinder decomposition",
          [F("y", "Outcome (e.g. log wage)"), F("group", "Group dummy (gap = group 1 minus group 0)"), F("x", "Characteristics", "cols"),
           F("reps", "Bootstrap replications", "num", 199)])
def oaxaca(df, s):
    d, y, g = _groups(df, s)
    xs = list(s["x"])
    X = add_const(d[xs].to_numpy(float))
    reps = int_option(s, "reps", 199, 20, 999, "Replications")
    est, b0, b1 = _oaxaca(y, X, g)
    se = boot_se(lambda i: _oaxaca(y[i], X[i], g[i])[0], len(y), reps)[0]
    k = len(xs)
    pre = [descriptives(d, [s["y"]] + xs), table("Means by group", ["Variable", "Group 0", "Group 1", "Difference"],
           [[v, f(d[v][g == 0].mean(), 4), f(d[v][g == 1].mean(), 4), f(d[v][g == 1].mean() - d[v][g == 0].mean(), 4)] for v in [s["y"]] + xs])]
    f0, f1 = Fit(y[g == 0], X[g == 0]), Fit(y[g == 1], X[g == 1])
    spec = [coef_table(["Constant"] + xs, f0.b, f0.se, "Regression for group 0", dist="z"), coef_table(["Constant"] + xs, f1.b, f1.se, "Regression for group 1", dist="z")]
    main = [coef_table(["Raw gap", "Explained by characteristics", "Unexplained (coefficients)"], est[:3], se[:3], "Two-fold decomposition (pooled reference with group dummy)", dist="z"),
            coef_table(xs, est[3:3 + k], se[3:3 + k], "Detailed explained part", dist="z"),
            coef_table(["Constant"] + xs, est[3 + k:], se[3 + k:], "Detailed unexplained part", dist="z", note="The split of the unexplained part across variables depends on the choice of zero points and omitted categories.")]
    pooled = Fit(y, np.column_stack([X, g, X[:, 1:] * g[:, None]]))
    W, p = pooled.wald(range(X.shape[1], 2 * X.shape[1]))
    diag = tests_table([test_row("Coefficients are equal across groups (Chow)", W, p, f"chi2({X.shape[1]})")])

    def v(ref="pooled", m=np.ones(len(y), bool), part=2, Xm=X):
        def go():
            return (_oaxaca(y[m], Xm[m], g[m], ref)[0][part],
                    boot_se(lambda i: _oaxaca(y[m][i], Xm[m][i], g[m][i], ref)[0][part], int(m.sum()), min(reps, 99))[0][0])
        return go

    lo, hi = np.quantile(y, [0.01, 0.99])
    sq = np.column_stack([X, d[xs].to_numpy(float) ** 2])
    rob = [("Baseline unexplained gap", lambda: (est[2], se[2])), ("Group 0 coefficients as reference", v("0")), ("Group 1 coefficients as reference", v("1")),
           ("Trim 1% outcome tails", v(m=(y >= lo) & (y <= hi))), ("Add squared characteristics", v(Xm=sq))]
    return paper("oaxaca", "Oaxaca-Blinder decomposition", len(y), [stat("Gap", est[0]), stat("Explained", est[1]), stat("Unexplained", est[2])], pre, spec, main, diag, robust_table(rob))


# ------------------------------------------------------------------ 32. RIF regression
def _kde_at(y, v, scale=1.0):
    h = scale * 0.9 * min(y.std(ddof=1), np.subtract(*np.percentile(y, [75, 25])) / 1.34) * len(y) ** (-0.2)
    return float(np.mean(stats.norm.pdf((v - y) / h)) / h)


def _rif(y, tau, scale=1.0):
    q = np.quantile(y, tau)
    return q + (tau - (y <= q)) / _kde_at(y, q, scale)


@register(MODELS, "rif", ME, "Unconditional quantile regression (recentred influence functions)",
          [F("y", "Outcome"), F("x", "Explanatory variables", "cols"), F("reps", "Bootstrap replications", "num", 199)])
def rif(df, s):
    d = data(df, s, ["y", "x"], min_n=300)
    y, xs = d[s["y"]].to_numpy(float), list(s["x"])
    X = add_const(d[xs].to_numpy(float))
    reps = int_option(s, "reps", 199, 20, 999, "Replications")
    taus = [0.1, 0.25, 0.5, 0.75, 0.9]

    def calc(i=slice(None), scale=1.0):
        yy, XX = y[i], X[i]
        return np.array([np.linalg.lstsq(XX, _rif(yy, t, scale), rcond=None)[0] for t in taus])

    B = calc()
    SE = boot_se(lambda i: calc(i).ravel(), len(y), reps)[0].reshape(B.shape)
    pre = [descriptives(d, [s["y"]] + xs), table("Unconditional quantiles and densities", ["Quantile", "Value", "Density"], [[t, f(np.quantile(y, t), 4), f(_kde_at(y, np.quantile(y, t)), 4)] for t in taus])]
    ols = Fit(y, X)
    spec = coef_table(["Constant"] + xs, ols.b, ols.se, "OLS (effect on the mean)", dist="z")
    main = [coef_table(["Constant"] + xs, B[j], SE[j], f"Unconditional quantile {t:g}", dist="z") for j, t in enumerate(taus)]
    rows = []
    for k, v_ in enumerate(xs, 1):
        dif = B[4, k] - B[0, k]
        sd = boot_se(lambda i: calc(i)[4, k] - calc(i)[0, k], len(y), min(reps, 99))[0][0]
        rows.append(test_row(f"{v_}: same effect at quantiles 0.1 and 0.9", dif / sd, pz(dif, sd), f"difference {dif:.4f}"))
    diag = tests_table(rows, "Does the effect differ across the distribution?")

    def v(scale=1.0, m=np.ones(len(y), bool), tau=0.5):
        def go():
            yy, XX = y[m], X[m]
            fn = lambda i: np.linalg.lstsq(XX[i], _rif(yy[i], tau, scale), rcond=None)[0][1]
            return fn(slice(None)), boot_se(fn, len(yy), min(reps, 99))[0][0]
        return go

    lo, hi = np.quantile(y, [0.01, 0.99])
    rob = [(f"Baseline median effect of {xs[0]}", lambda: (B[2, 1], SE[2, 1])), ("Half the density bandwidth", v(0.5)), ("Double the bandwidth", v(2.0)), ("Trim 1% tails", v(m=(y >= lo) & (y <= hi)))]
    ch = [chart(f"Effect of {xs[0]} across quantiles", taus, [("RIF effect", B[:, 1])], "Quantile", "Effect", band=(B[:, 1] - 1.96 * SE[:, 1], B[:, 1] + 1.96 * SE[:, 1]))]
    return paper("rif", "Unconditional quantile regression", len(y), [stat(f"Median effect of {xs[0]}", B[2, 1]), stat("Std. error", SE[2, 1])], pre, spec, main, diag, robust_table(rob), ch)


# ------------------------------------------------------------------ 33. DiNardo-Fortin-Lemieux
def _logit_p(y, X):
    b = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        st = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(len(b)), X.T @ (y - p))
        b += st
        if np.abs(st).max() < 1e-9:
            break
    return 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))


def _wq(y, w, q):
    o = np.argsort(y)
    c = np.cumsum(w[o]) / w.sum()
    return y[o][np.minimum(np.searchsorted(c, q), len(y) - 1)]


def _dfl(y, X, g, trim=0.0):
    p = _logit_p(g, X)
    keep = (p >= trim) & (p <= 1 - trim)
    y, g, p = y[keep], g[keep], p[keep]
    share = g.mean()
    # group 0 reweighted to the characteristics of group 1
    w = (p / (1 - p)) * ((1 - share) / share)
    q = np.array([0.1, 0.5, 0.9])
    y0, y1, w0 = y[g == 0], y[g == 1], w[g == 0]
    out = []
    for stat_fn in (lambda v, ww: np.average(v, weights=ww), *[(lambda v, ww, t=t: _wq(v, ww, t)) for t in q]):
        a, b, c = stat_fn(y1, np.ones(len(y1))), stat_fn(y0, np.ones(len(y0))), stat_fn(y0, w0)
        out += [a - b, c - b, a - c]
    return np.array(out), p, w, keep


@register(MODELS, "dfl", ME, "Reweighting decomposition (DiNardo-Fortin-Lemieux)",
          [F("y", "Outcome"), F("group", "Group dummy"), F("x", "Characteristics", "cols"), F("reps", "Bootstrap replications", "num", 199)])
def dfl(df, s):
    d, y, g = _groups(df, s)
    xs = list(s["x"])
    X = add_const(d[xs].to_numpy(float))
    reps = int_option(s, "reps", 199, 20, 999, "Replications")
    est, p, w, _ = _dfl(y, X, g)
    se = boot_se(lambda i: _dfl(y[i], X[i], g[i])[0], len(y), reps)[0]
    pre = [descriptives(d, [s["y"]] + xs)]
    bal = []
    for v_ in xs:
        z = d[v_].to_numpy(float)
        sd = z.std(ddof=1)
        bal.append([v_, f((z[g == 1].mean() - z[g == 0].mean()) / sd, 4), f((z[g == 1].mean() - np.average(z[g == 0], weights=w[g == 0])) / sd, 4)])
    spec = table("Balance: standardised mean differences", ["Variable", "Before reweighting", "After reweighting"], bal, "After reweighting the differences should be close to zero.")
    labels = ["Mean", "10th percentile", "Median", "90th percentile"]
    main = [coef_table(["Total gap", "Due to characteristics", "Remaining (wage structure)"], est[3 * j:3 * j + 3], se[3 * j:3 * j + 3], f"Decomposition at the {l.lower()}", dist="z") for j, l in enumerate(labels)]
    ww = w[g == 0]
    diag = [table("Reweighting diagnostics", ["Item", "Value"], [["Largest weight", f(ww.max(), 3)], ["Effective sample size of group 0", f(ww.sum() ** 2 / (ww ** 2).sum(), 1)],
                  ["Min propensity score", f(p.min(), 4)], ["Max propensity score", f(p.max(), 4)]], "Very large weights signal weak overlap.")]

    def v(Xm=X, trim=0.0):
        def go():
            e = _dfl(y, Xm, g, trim)[0][2]
            return e, boot_se(lambda i: _dfl(y[i], Xm[i], g[i], trim)[0][2], len(y), min(reps, 99))[0][0]
        return go

    sq = np.column_stack([X, d[xs].to_numpy(float) ** 2])
    inter = np.column_stack([sq] + [d[a].to_numpy(float) * d[b].to_numpy(float) for i, a in enumerate(xs) for b in xs[i + 1:]])
    rob = [("Baseline remaining mean gap", lambda: (est[2], se[2])), ("Add squares to the propensity model", v(sq)), ("Add squares and interactions", v(inter)),
           ("Trim propensity below 0.02 / above 0.98", v(trim=0.02)), ("Trim below 0.05 / above 0.95", v(trim=0.05))]
    grid = np.linspace(np.quantile(y, 0.01), np.quantile(y, 0.99), 60)
    y0, y1 = y[g == 0], y[g == 1]
    h = 1.06 * y.std() * len(y) ** (-0.2)
    dens = lambda v, ww: [float(np.average(stats.norm.pdf((x - v) / h), weights=ww) / h) for x in grid]
    ch = [chart("Densities", [float(x) for x in grid], [("Group 1", dens(y1, None)), ("Group 0", dens(y0, None)), ("Group 0 with group 1 characteristics", dens(y0, ww))], s["y"], "Density")]
    return paper("dfl", "Reweighting decomposition", len(y), [stat("Gap", est[0]), stat("Due to characteristics", est[1]), stat("Remaining", est[2])], pre, spec, main, diag, robust_table(rob), ch)


# ------------------------------------------------------------------ 34. inequality
def _ineq(y, w):
    o = np.argsort(y)
    y, w = y[o], w[o] / w.sum()
    mu = w @ y
    F_ = np.cumsum(w) - w / 2
    gini = 2 * np.sum(w * y * F_) / mu - 1
    theil = np.sum(w * (y / mu) * np.log(y / mu))
    mld = np.sum(w * np.log(mu / y))
    atk = 1 - np.exp(-mld)
    cum = np.cumsum(w * y) / mu
    pw = np.cumsum(w)
    lor = lambda p: np.interp(p, np.r_[0, pw], np.r_[0, cum])
    top10 = 1 - lor(0.9)
    palma = top10 / lor(0.4)
    return np.array([gini, theil, mld, atk, top10, palma]), (np.r_[0, pw], np.r_[0, cum])


INEQ = ["Gini", "Theil T", "Mean log deviation", "Atkinson (e = 1)", "Top 10% share", "Palma ratio"]


@register(MODELS, "inequality", ME, "Inequality measurement and decomposition",
          [F("y", "Income (positive)"), F("group", "Group (region, education)"), F("time", "Year", required=False), F("reps", "Bootstrap replications", "num", 199)])
def inequality(df, s):
    d = data(df, s, ["y"], keep=("group", "time"), min_n=100)
    if not s.get("group"):
        raise OESError("Choose the group.")
    y = d[s["y"]].to_numpy(float)
    dropped = int((y <= 0).sum())
    d = d[y > 0].reset_index(drop=True)
    y = d[s["y"]].to_numpy(float)
    w = np.ones(len(y))
    reps = int_option(s, "reps", 199, 20, 999, "Replications")
    est, (px, py_) = _ineq(y, w)
    se = boot_se(lambda i: _ineq(y[i], w[i])[0], len(y), reps)[0]
    grp = d[s["group"]].astype(str).to_numpy()
    mu = y.mean()
    rows, within, between = [], 0.0, 0.0
    for k in sorted(set(grp)):
        m = grp == k
        e = _ineq(y[m], w[m])[0]
        share = m.mean()
        within += share * e[2]
        between += share * np.log(mu / y[m].mean())
        rows.append([k, int(m.sum()), f(y[m].mean(), 3), f(e[0], 4), f(e[2], 4), f(share, 4)])
    pre = [descriptives(d, [s["y"]]), table("Sample", ["Item", "Value"], [["Observations", len(y)], ["Non-positive incomes dropped", dropped]])]
    spec = table("Percentile ratios", ["Ratio", "Value"], [[n, f(np.quantile(y, a) / np.quantile(y, b), 3)] for n, a, b in (("P90/P10", 0.9, 0.1), ("P90/P50", 0.9, 0.5), ("P50/P10", 0.5, 0.1))])
    main = [coef_table(INEQ, est, se, "Inequality indices", dist="z"), table("By group", ["Group", "Obs.", "Mean", "Gini", "MLD", "Population share"], rows),
            table("Decomposition of the mean log deviation", ["Component", "Value", "Share"], [["Within groups", f(within, 4), f(within / est[2], 4)], ["Between groups", f(between, 4), f(between / est[2], 4)], ["Total", f(est[2], 4), 1.0]])]
    diag = []
    if s.get("time"):
        t = d[s["time"]].to_numpy()
        yrs = sorted(set(t))
        tr = [[str(v_)] + [f(x, 4) for x in _ineq(y[t == v_], w[t == v_])[0]] for v_ in yrs]
        diag.append(table("Trend", ["Period"] + INEQ, tr))
        if len(yrs) > 1:
            a, b = y[t == yrs[0]], y[t == yrs[-1]]
            diff = _ineq(b, np.ones(len(b)))[0][0] - _ineq(a, np.ones(len(a)))[0][0]
            rng = np.random.default_rng(0)
            sd = np.std([_ineq(b[rng.integers(0, len(b), len(b))], np.ones(len(b)))[0][0] - _ineq(a[rng.integers(0, len(a), len(a))], np.ones(len(a)))[0][0] for _ in range(reps)], ddof=1)
            diag.append(tests_table([test_row(f"Gini is the same in {yrs[0]} and {yrs[-1]}", diff / sd, pz(diff, sd), f"change {diff:.4f}")]))
    ks = stats.kstest(np.log(y), "norm", args=(np.log(y).mean(), np.log(y).std()))
    diag.append(tests_table([test_row("Log-normality (Kolmogorov-Smirnov)", ks.statistic, ks.pvalue, "approximate: parameters estimated from the data")], "Distribution shape"))

    def v(z, ww=None):
        def go():
            ww_ = np.ones(len(z)) if ww is None else ww
            return _ineq(z, ww_)[0][0], boot_se(lambda i: _ineq(z[i], ww_[i])[0][0], len(z), min(reps, 99))[0][0]
        return go

    lo, hi = np.quantile(y, [0.01, 0.99])
    rob = [("Baseline Gini", lambda: (est[0], se[0])), ("Trim 1% tails", v(y[(y >= lo) & (y <= hi)])), ("Winsorise 1% tails", v(np.clip(y, lo, hi))), ("Drop the richest observation", v(np.delete(y, y.argmax())))]
    return paper("inequality", "Inequality", len(y), [stat("Gini", est[0]), stat("Std. error", se[0]), stat("Between-group share", between / est[2])], pre, spec, main, diag, robust_table(rob),
                 [chart("Lorenz curve", [float(v_) for v_ in np.linspace(0, 1, 21)], [("Lorenz", np.interp(np.linspace(0, 1, 21), px, py_)), ("Equality", np.linspace(0, 1, 21))], "Population share", "Income share")])


# ------------------------------------------------------------------ 35. poverty
def _fgt(y, z, w=None):
    gap = np.maximum(1 - y / z, 0)
    poor = (y < z).astype(float)
    return np.array([np.average(poor, weights=w), np.average(gap, weights=w), np.average(gap ** 2 * poor, weights=w)])


@register(MODELS, "poverty", ME, "Poverty measurement (Foster-Greer-Thorbecke)",
          [F("y", "Consumption or income per head"), F("line", "Poverty line", "num", 1), F("group", "Group"), F("time", "Year", required=False), F("reps", "Bootstrap replications", "num", 199)])
def poverty(df, s):
    d = data(df, s, ["y"], keep=("group", "time"), min_n=100)
    if not s.get("group"):
        raise OESError("Choose the group.")
    y = d[s["y"]].to_numpy(float)
    z = float_option(s, "line", 1.0, "Poverty line")
    if z <= 0:
        raise OESError("The poverty line must be positive.")
    reps = int_option(s, "reps", 199, 20, 999, "Replications")
    est = _fgt(y, z)
    if est[0] in (0, 1):
        raise OESError("Everyone or no one is below this line.")
    se = boot_se(lambda i: _fgt(y[i], z), len(y), reps)[0]
    names = ["Headcount ratio (P0)", "Poverty gap (P1)", "Squared gap (P2)"]
    grp = d[s["group"]].astype(str).to_numpy()
    rows = []
    for k in sorted(set(grp)):
        m = grp == k
        e = _fgt(y[m], z)
        rows.append([k, int(m.sum()), f(e[0], 4), f(e[1], 4), f(e[2], 4), f(m.mean() * e[0] / est[0], 4)])
    mults = [0.5, 0.75, 1.0, 1.25, 1.5]
    pre = [descriptives(d, [s["y"]])]
    spec = table("Sensitivity to the poverty line", ["Line", "P0", "P1", "P2"], [[f(z * m, 4)] + [f(v_, 4) for v_ in _fgt(y, z * m)] for m in mults])
    main = [coef_table(names, est, se, f"Poverty at the line {z:g}", dist="z"), table("Profile by group", ["Group", "Obs.", "P0", "P1", "P2", "Share of the poor"], rows, "FGT indices are additively decomposable.")]
    diag = []
    if s.get("time"):
        t = d[s["time"]].to_numpy()
        yrs = sorted(set(t))
        diag.append(table("Trend", ["Period", "P0", "P1", "P2", "Mean"], [[str(v_)] + [f(x, 4) for x in _fgt(y[t == v_], z)] + [f(y[t == v_].mean(), 4)] for v_ in yrs]))
        if len(yrs) > 1:
            a, b = y[t == yrs[0]], y[t == yrs[-1]]
            tot = _fgt(b, z)[0] - _fgt(a, z)[0]
            gr = _fgt(a * b.mean() / a.mean(), z)[0] - _fgt(a, z)[0]
            rd = _fgt(b * a.mean() / b.mean(), z)[0] - _fgt(a, z)[0]
            diag.append(table("Growth and redistribution decomposition of the headcount (Datt-Ravallion)", ["Component", "Change"], [["Growth", f(gr, 4)], ["Redistribution", f(rd, 4)], ["Residual", f(tot - gr - rd, 4)], ["Total", f(tot, 4)]]))
    near = np.mean(np.abs(y / z - 1) < 0.05)
    diag.append(table("Measurement-error exposure", ["Item", "Value"], [["Share of observations within 5% of the line", f(near, 4)]], "A large share means the headcount is fragile."))

    def v(yy, line=z):
        def go():
            return _fgt(yy, line)[0], boot_se(lambda i: _fgt(yy[i], line)[0], len(yy), min(reps, 99))[0][0]
        return go

    pos = y[y > 0]
    lo, hi = np.quantile(y, [0.01, 0.99])
    rob = [("Baseline headcount", lambda: (est[0], se[0])), ("Line 10% lower", v(y, 0.9 * z)), ("Line 10% higher", v(y, 1.1 * z)), ("Trim 1% tails", v(y[(y >= lo) & (y <= hi)])),
           ("Drop non-positive values", v(pos)), ("Relative line: half the median", v(y, 0.5 * np.median(y)))]
    grid = np.linspace(np.quantile(y, 0.01), np.quantile(y, 0.9), 40)
    return paper("poverty", "Poverty", len(y), [stat("Headcount", est[0]), stat("Gap", est[1]), stat("Std. error", se[0])], pre, spec, main, diag, robust_table(rob),
                 [chart("Poverty incidence curve", [float(v_) for v_ in grid], [("P0", [float(np.mean(y < v_)) for v_ in grid])], "Poverty line", "Headcount")])


# ------------------------------------------------------------------ 36. AIDS demand system
def _aids(W, lp, lx, restrict=True, Z=None):
    """Linear-approximate AIDS with Stone's index; homogeneity and symmetry by restricted least squares."""
    n, G = W.shape
    P = (W * lp).sum(1) if Z is None else (Z * lp).sum(1)
    lr = lx - P
    k = 2 + G
    Xi = np.column_stack([np.ones(n), lr, lp])
    m = G - 1
    XtX = Xi.T @ Xi
    # SUR with identical regressors: equation-by-equation OLS
    B = np.linalg.lstsq(Xi, W[:, :m], rcond=None)[0].T
    E = W[:, :m] - Xi @ B.T
    S = E.T @ E / n
    b = B.ravel()
    V = np.kron(S, np.linalg.pinv(XtX))
    R = []
    for i in range(m):
        r = np.zeros(m * k)
        r[i * k + 2:i * k + 2 + G] = 1
        R.append(r)
    for i in range(m):
        for j in range(i + 1, m):
            r = np.zeros(m * k)
            r[i * k + 2 + j], r[j * k + 2 + i] = 1, -1
            R.append(r)
    R = np.array(R)
    mid = np.linalg.pinv(R @ V @ R.T)
    wald = float((R @ b) @ mid @ (R @ b))
    if restrict:
        b = b - V @ R.T @ mid @ (R @ b)
        V = V - V @ R.T @ mid @ R @ V
    Bm = b.reshape(m, k)
    last = -Bm.sum(0)
    last[0] += 1
    Bf = np.vstack([Bm, last])
    wbar = W.mean(0)
    beta, gam = Bf[:, 1], Bf[:, 2:]
    ex = 1 + beta / wbar
    marsh = np.array([[-(i == j) + gam[i, j] / wbar[i] - beta[i] * wbar[j] / wbar[i] for j in range(G)] for i in range(G)])
    hicks = marsh + np.outer(ex, wbar)
    return Bf, V, wald, len(R), ex, marsh, hicks


@register(MODELS, "aids", ME, "Demand system: Almost Ideal Demand System",
          [F("shares", "Budget shares (all goods, adding to 1)", "cols"), F("prices", "Prices, in the same order", "cols"), F("expenditure", "Total expenditure"), F("reps", "Bootstrap replications", "num", 199)])
def aids(df, s):
    d = data(df, s, ["shares", "prices", "expenditure"], min_n=150)
    shares, prices = list(s["shares"]), list(s["prices"])
    if len(shares) != len(prices) or len(shares) < 3:
        raise OESError("Choose at least three shares and as many prices, in the same order.")
    W = d[shares].to_numpy(float)
    if np.abs(W.sum(1) - 1).max() > 0.01:
        raise OESError("The budget shares must add to one in every row.")
    P, x = d[prices].to_numpy(float), d[s["expenditure"]].to_numpy(float)
    if (P <= 0).any() or (x <= 0).any():
        raise OESError("Prices and expenditure must be positive.")
    lp, lx = np.log(P / P.mean(0)), np.log(x)
    lx = lx - lx.mean()
    reps = int_option(s, "reps", 199, 20, 999, "Replications")
    Bf, V, wald, q, ex, marsh, hicks = _aids(W, lp, lx)

    def flat(i, **kw):
        r = _aids(W[i], lp[i], lx[i], **kw)
        return np.concatenate([r[4], np.diag(r[5]), np.diag(r[6])])

    G = len(shares)
    se = boot_se(flat, len(W), reps)[0]
    pre = [descriptives(d, shares + prices + [s["expenditure"]])]
    spec = tests_table([test_row("Homogeneity and symmetry", wald, float(stats.chi2.sf(wald, q)), f"Wald chi2({q}); H0: the restrictions of demand theory hold")], "Restrictions from theory")
    main = [table("Coefficients (restricted)", ["Share", "Constant", "Real expenditure"] + [f"log {p}" for p in prices], [[n] + [f(v_, 4) for v_ in Bf[i]] for i, n in enumerate(shares)], "Adding-up holds by construction."),
            coef_table(shares, ex, se[:G], "Expenditure elasticities", dist="z"), coef_table(shares, np.diag(marsh), se[G:2 * G], "Own-price elasticities, Marshallian", dist="z"),
            coef_table(shares, np.diag(hicks), se[2 * G:], "Own-price elasticities, compensated", dist="z"),
            table("Marshallian price elasticities", ["Good"] + prices, [[n] + [f(v_, 4) for v_ in marsh[i]] for i, n in enumerate(shares)])]
    wbar = W.mean(0)
    gam = Bf[:, 2:]
    Sm = gam + np.outer(wbar, wbar) - np.diag(wbar)
    ev = np.linalg.eigvalsh((Sm + Sm.T) / 2)
    quad = []
    for i, n in enumerate(shares[:-1]):
        lr = lx - (W * lp).sum(1)
        r = Fit(W[:, i], add_const(lr, lr ** 2, lp))
        quad.append(test_row(f"{n}: quadratic expenditure term", r.b[2] / r.se[2], pz(r.b[2], r.se[2]), "rejection points to QUAIDS"))
    diag = [tests_table(quad, "Is the Engel curve linear in log expenditure?"), table("Concavity (negativity)", ["Item", "Value"], [["Largest eigenvalue of the Slutsky matrix at mean shares", f(ev.max(), 6)],
             ["Satisfied", "yes" if ev.max() < 1e-6 else "no"]])]

    def v(m=np.ones(len(W), bool), restrict=True, Z=None):
        def go():
            fn = lambda i: _aids(W[m][i], lp[m][i], lx[m][i], restrict, None if Z is None else Z[m][i])[5][0, 0]
            return fn(slice(None)), boot_se(fn, int(m.sum()), min(reps, 99))[0][0]
        return go

    lo, hi = np.quantile(x, [0.02, 0.98])
    rob = [(f"Baseline own-price elasticity of {shares[0]}", lambda: (marsh[0, 0], se[G])), ("Without theory restrictions", v(restrict=False)), ("Stone index with mean shares", v(Z=np.tile(wbar, (len(W), 1)))),
           ("Trim expenditure tails", v((x >= lo) & (x <= hi))), ("Lower-expenditure half", v(x <= np.median(x))), ("Upper-expenditure half", v(x > np.median(x)))]
    return paper("aids", "Almost Ideal Demand System", len(W), [stat(f"Own-price elasticity of {shares[0]}", marsh[0, 0]), stat(f"Expenditure elasticity of {shares[0]}", ex[0])], pre, spec, main, diag, robust_table(rob))


# ------------------------------------------------------------------ 37. logit demand (Berry inversion)
def _tsls(y, X, Z, cluster):
    Xh = Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
    b = np.linalg.lstsq(Xh, y, rcond=None)[0]
    e = y - X @ b
    bread = np.linalg.pinv(Xh.T @ Xh)
    codes = pd.factorize(cluster)[0]
    g = np.zeros((codes.max() + 1, X.shape[1]))
    np.add.at(g, codes, Xh * e[:, None])
    V = bread @ g.T @ g @ bread * len(g) / (len(g) - 1)
    return b, V, e


@register(MODELS, "blp_logit", ME, "Differentiated-products demand (logit with Berry inversion)",
          [F("share", "Market share of the product (of the whole market)"), F("price", "Price"), F("x", "Product characteristics", "cols"), F("z", "Price instruments (cost shifters, rival characteristics)", "cols"),
           F("market", "Market"), F("product", "Product"), F("nest", "Nest (optional)", required=False)])
def blp_logit(df, s):
    d = data(df, s, ["share", "price", "x", "z"], keep=("market", "product", "nest"), min_n=200)
    if not s.get("market") or not s.get("product"):
        raise OESError("Choose the market and product identifiers.")
    xs, zs, mk, pr = list(s["x"]), list(s["z"]), s["market"], s["product"]
    sh = d[s["share"]].to_numpy(float)
    inside = d.groupby(mk)[s["share"]].transform("sum").to_numpy(float)
    if (sh <= 0).any() or (inside >= 1).any():
        raise OESError("Shares must be positive and add to less than one in each market (the rest is the outside good).")
    y = np.log(sh) - np.log(1 - inside)
    price = d[s["price"]].to_numpy(float)
    X = add_const(price, d[xs].to_numpy(float))
    Z = add_const(d[xs].to_numpy(float), d[zs].to_numpy(float))
    ols = Fit(y, X, cluster=d[mk])
    b, V, e = _tsls(y, X, Z, d[mk])
    se = np.sqrt(np.diag(V))
    names = ["Constant", s["price"]] + xs
    alpha = b[1]
    own = alpha * price * (1 - sh)
    pre = [descriptives(d, [s["share"], s["price"]] + xs + zs), table("Markets", ["Item", "Value"], [["Markets", d[mk].nunique()], ["Products", d[pr].nunique()], ["Mean outside share", f(1 - inside.mean(), 4)]])]
    full, red = Fit(price, Z), Fit(price, add_const(d[xs].to_numpy(float)))
    F1 = (red.e @ red.e - full.e @ full.e) / len(zs) / (full.e @ full.e / (len(y) - full.k))
    spec = tests_table([test_row("First-stage F of the price instruments", F1, float(stats.f.sf(F1, len(zs), len(y) - full.k)), "below about 10 signals weak instruments")], "Instrument strength")
    main = [coef_table(names, ols.b, ols.se, "OLS logit (price treated as exogenous)", dist="z"), coef_table(names, b, se, "IV logit", dist="z", note="Clustered by market."),
            table("Implied elasticities and markups", ["Item", "Value"], [["Mean own-price elasticity", f(own.mean(), 4)], ["Share of products with inelastic demand", f((np.abs(own) < 1).mean(), 4)],
                  ["Mean single-product markup (price units)", f(np.mean(1 / (-alpha * (1 - sh))), 4) if alpha < 0 else "price coefficient is not negative"]])]
    J = len(y) * Fit(e, Z).r2
    dfj = len(zs) - 1
    cf = price - Z @ np.linalg.lstsq(Z, price, rcond=None)[0]
    hw = Fit(y, np.column_stack([X, cf]), cluster=d[mk])
    rows = [test_row("Price is exogenous (control-function Hausman)", hw.b[-1] / hw.se[-1], pz(hw.b[-1], hw.se[-1]), "rejection means OLS is biased")]
    if dfj > 0:
        rows.append(test_row("Over-identification (Sargan)", J, float(stats.chi2.sf(J, dfj)), f"chi2({dfj})"))
    diag = tests_table(rows)

    def v(extra_fe=None, m=np.ones(len(y), bool), z=None, nest=False):
        def go():
            XX, ZZ, yy = X.copy(), (Z if z is None else z).copy(), y.copy()
            if nest:
                g = d[s["nest"]].astype(str)
                sg = sh / d.groupby([mk, g])[s["share"]].transform("sum").to_numpy(float)
                cnt = d.groupby([mk, g])[s["share"]].transform("size").to_numpy(float)
                XX = np.column_stack([XX, np.log(sg)])
                ZZ = np.column_stack([ZZ, np.log(cnt)])
            if extra_fe:
                M = demean(np.column_stack([yy, XX[:, 1:], ZZ[:, 1:]]), [d[extra_fe].to_numpy()])
                yy, XX, ZZ = M[:, 0], M[:, 1:XX.shape[1]], M[:, XX.shape[1]:]
                keepx = XX.std(0) > 1e-8
                XX, ZZ = XX[:, keepx], ZZ[:, ZZ.std(0) > 1e-8]
                bb, VV, _ = _tsls(yy[m], XX[m], ZZ[m], d[mk][m])
                return bb[0], np.sqrt(VV[0, 0])
            bb, VV, _ = _tsls(yy[m], XX[m], ZZ[m], d[mk][m])
            return bb[1], np.sqrt(VV[1, 1])
        return go

    rob = [("Baseline IV price coefficient", lambda: (b[1], se[1])), ("OLS", lambda: (ols.b[1], ols.se[1])), ("Product fixed effects", v(pr)), ("Market fixed effects", v(mk)),
           ("First instrument only", v(z=add_const(d[xs].to_numpy(float), d[zs[0]].to_numpy(float)))), ("Drop the 5% smallest shares", v(m=sh > np.quantile(sh, 0.05)))]
    if s.get("nest"):
        rob.append(("Nested logit", v(nest=True)))
    return paper("blp_logit", "Logit demand", len(y), [stat("Price coefficient", alpha), stat("Std. error", se[1]), stat("Mean own elasticity", own.mean())], pre, spec, main, diag, robust_table(rob))


# ------------------------------------------------------------------ 38-39. production functions
def _firm_panel(df, s, keys):
    d = data(df, s, keys, keep=("firm", "year"), min_n=300)
    if not s.get("firm") or not s.get("year"):
        raise OESError("Choose the firm and year identifiers.")
    d = d.sort_values([s["firm"], s["year"]], kind="stable").reset_index(drop=True)
    return d


def _acf(d, fi, y, l, k, m, degree=3):
    """Ackerberg-Caves-Frazer: value-added production function with materials as the proxy."""
    Y, L, K, M = (d[c].to_numpy(float) for c in (y, l, k, m))
    Ls, Ks, Ms = ((v - v.mean()) / v.std() for v in (L, K, M))
    terms = [Ls ** a * Ks ** b * Ms ** c for a in range(degree + 1) for b in range(degree + 1 - a) for c in range(degree + 1 - a - b)]
    X = np.column_stack(terms)
    phi = X @ np.linalg.lstsq(X, Y, rcond=None)[0]
    prev = d.groupby(fi).cumcount().to_numpy() > 0
    i = np.where(prev)[0]
    inst = np.column_stack([np.ones(len(i)), L[i - 1], K[i]])

    def omega_xi(beta):
        w = phi - beta[0] * L - beta[1] * K
        G = np.column_stack([np.ones(len(i)), w[i - 1], w[i - 1] ** 2, w[i - 1] ** 3])
        return w[i] - G @ np.linalg.lstsq(G, w[i], rcond=None)[0]

    def moments(beta):
        return inst[:, 1:].T @ omega_xi(beta) / len(i)

    # the ACF moments can have a second, spurious root: search the economically admissible box from several starts
    start = np.clip(np.linalg.lstsq(add_const(L, K), Y, rcond=None)[0][1:], 0.01, 0.99)
    best = None
    for x0 in (start, (0.5, 0.3), (0.3, 0.2), (0.8, 0.2)):
        res = optimize.least_squares(moments, x0, bounds=(0, 1), xtol=1e-12, ftol=1e-12)
        if best is None or res.cost < best.cost * 0.999 - 1e-18:
            best = res
        if best.cost < 1e-14:
            break
    beta = best.x
    w = phi - beta[0] * L - beta[1] * K
    return beta, w, phi


def _firm_boot(d, fi, fn, reps, seed=0):
    rng = np.random.default_rng(seed)
    groups = list(d.groupby(fi, sort=False).indices.values())
    out = []
    for _ in range(reps):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[g] for g in pick])
        z = d.iloc[idx].copy()
        z[fi] = np.repeat(np.arange(len(pick)), [len(groups[g]) for g in pick])
        out.append(np.atleast_1d(fn(z.reset_index(drop=True))))
    return np.std(np.array(out), axis=0, ddof=1)


def _lp_first(d, y, l, k, m, degree=3):
    """Levinsohn-Petrin first stage: labour coefficient from a partially linear regression."""
    K, M = ((d[c] - d[c].mean()) / d[c].std() for c in (k, m))
    poly = [K.to_numpy() ** a * M.to_numpy() ** b for a in range(degree + 1) for b in range(degree + 1 - a)]
    r = Fit(d[y], np.column_stack([d[l]] + poly), cluster=None)
    return r.b[0]


PFIELDS = [F("y", "Log value added"), F("labor", "Log labour"), F("capital", "Log capital"), F("materials", "Log materials (proxy)"), F("firm", "Firm"), F("year", "Year"),
           F("reps", "Bootstrap replications", "num", 49)]


@register(MODELS, "prodfn", PD, "Production function estimation with a proxy variable (Ackerberg-Caves-Frazer)", PFIELDS)
def prodfn(df, s):
    d = _firm_panel(df, s, ["y", "labor", "capital", "materials"])
    y, l, k, m, fi, yr = s["y"], s["labor"], s["capital"], s["materials"], s["firm"], s["year"]
    reps = int_option(s, "reps", 49, 20, 499, "Replications")
    beta, w, phi = _acf(d, fi, y, l, k, m)
    se = _firm_boot(d, fi, lambda z: _acf(z, fi, y, l, k, m)[0], reps)
    ols = Fit(d[y], add_const(d[l], d[k]), cluster=d[fi])
    M_ = demean(d[[y, l, k]].to_numpy(float), [d[fi].to_numpy(), d[yr].to_numpy()])
    fe = Fit(M_[:, 0], M_[:, 1:], cluster=d[fi])
    pre = [descriptives(d, [y, l, k, m]), table("Panel", ["Item", "Value"], [["Firms", d[fi].nunique()], ["Years", d[yr].nunique()], ["Observations", len(d)]])]
    spec = [coef_table(["Labour", "Capital"], ols.b[1:], ols.se[1:], "OLS benchmark (biased by productivity-driven input choice)", dist="z"),
            coef_table(["Labour", "Capital"], fe.b, fe.se, "Two-way fixed-effects benchmark", dist="z")]
    main = coef_table(["Labour elasticity", "Capital elasticity"], beta, se, "Ackerberg-Caves-Frazer estimates", dist="z",
                      note="Third-order polynomial control function; productivity follows a cubic Markov process. Firm bootstrap. Elasticities are searched between 0 and 1, "
                      "because these moments can have a second, economically inadmissible solution.")
    rts = beta.sum()
    rse = _firm_boot(d, fi, lambda z: _acf(z, fi, y, l, k, m)[0].sum(), min(reps, 49), 1)[0]
    d["_w"] = w - w.mean()
    lag = d.groupby(fi)["_w"].shift()
    ok = lag.notna()
    ar = Fit(d["_w"][ok], add_const(lag[ok]), cluster=d[fi][ok])
    disp = np.quantile(d["_w"], 0.9) - np.quantile(d["_w"], 0.1)
    diag = [tests_table([test_row("Constant returns to scale", (rts - 1) / rse, pz(rts - 1, rse), f"returns to scale {rts:.3f}")]),
            table("Estimated productivity", ["Item", "Value"], [["Persistence (AR1)", f(ar.b[1], 4)], ["90-10 log difference", f(disp, 4)], ["Standard deviation", f(d['_w'].std(), 4)]])]

    def v(frame=d, degree=3):
        def go():
            return _acf(frame, fi, y, l, k, m, degree)[0][0], _firm_boot(frame, fi, lambda z: _acf(z, fi, y, l, k, m, degree)[0][0], 20, 2)[0]
        return go

    yrs = sorted(d[yr].unique())
    bal = d.groupby(fi)[yr].transform("size") == len(yrs)
    rob = [("Baseline labour elasticity", lambda: (beta[0], se[0])), ("OLS", lambda: (ols.b[1], ols.se[1])), ("Fixed effects", lambda: (fe.b[0], fe.se[0])), ("Second-order polynomial", v(degree=2)),
           ("Levinsohn-Petrin labour coefficient", lambda: (_lp_first(d, y, l, k, m), None)), ("Balanced panel", v(d[bal].reset_index(drop=True))),
           ("Later half of the years", v(d[d[yr] >= yrs[len(yrs) // 2]].reset_index(drop=True)))]
    return paper("prodfn", "Production function", len(d), [stat("Labour elasticity", beta[0]), stat("Capital elasticity", beta[1]), stat("Returns to scale", rts)], pre, spec, main, diag, robust_table(rob))


@register(MODELS, "markup", PD, "Firm markups from the production approach (De Loecker-Warzynski)",
          PFIELDS[:6] + [F("wagebill", "Wage bill share of revenue"), F("reps", "Bootstrap replications", "num", 49)])
def markup(df, s):
    d = _firm_panel(df, s, ["y", "labor", "capital", "materials", "wagebill"])
    y, l, k, m, fi, yr, a = s["y"], s["labor"], s["capital"], s["materials"], s["firm"], s["year"], s["wagebill"]
    share = d[a].to_numpy(float)
    if (share <= 0).any() or (share >= 1.5).any():
        raise OESError("The wage share must be a positive fraction of revenue.")
    reps = int_option(s, "reps", 49, 20, 499, "Replications")

    def calc(z, degree=3):
        beta, w, phi = _acf(z, fi, y, l, k, m, degree)
        eps = z[y].to_numpy(float) - phi                       # remove measurement error from the share
        mu = beta[0] / (z[a].to_numpy(float) * np.exp(eps))
        return mu, beta, w

    mu, beta, w = calc(d)
    med = np.median(mu)
    agg = np.average(mu, weights=np.exp(d[y]))
    se = _firm_boot(d, fi, lambda z: [np.median((r := calc(z))[0]), r[1][0]], reps)
    pre = [descriptives(d, [y, l, k, m, a]), table("Panel", ["Item", "Value"], [["Firms", d[fi].nunique()], ["Years", d[yr].nunique()]])]
    spec = coef_table(["Labour elasticity"], [beta[0]], [se[1]], "Output elasticity of the variable input (ACF)", dist="z",
                      note="The markup is the output elasticity of labour divided by its revenue share. It requires labour to be chosen without adjustment costs.")
    yrs = sorted(d[yr].unique())
    main = [coef_table(["Median markup"], [med], [se[0]], "Markup", dist="z"),
            table("Markups by year", ["Year", "Median", "Output-weighted mean", "25th", "75th"], [[str(t), f(np.median(mu[d[yr] == t]), 4), f(np.average(mu[d[yr] == t], weights=np.exp(d[y][d[yr] == t])), 4),
                  f(np.quantile(mu[d[yr] == t], 0.25), 4), f(np.quantile(mu[d[yr] == t], 0.75), 4)] for t in yrs])]
    size = d[l].to_numpy(float)
    big = size > np.median(size)
    sl = Fit(np.log(mu), add_const(size), cluster=d[fi])
    diag = [tests_table([test_row("Median markup equals 1 (price equals marginal cost)", (med - 1) / se[0], pz(med - 1, se[0]), ""),
                         test_row("Markups vary with firm size", sl.b[1] / sl.se[1], pz(sl.b[1], sl.se[1]), f"slope of log markup on log labour {sl.b[1]:.4f}")])]

    def v(frame=d, degree=3, mask=None):
        def go():
            fn = lambda z: np.median(calc(z, degree)[0])
            est = np.median(calc(frame, degree)[0][mask]) if mask is not None else fn(frame)
            return est, None if mask is not None else _firm_boot(frame, fi, fn, 20, 2)[0]
        return go

    ols = Fit(d[y], add_const(d[l], d[k]))
    q = (mu > np.quantile(mu, 0.01)) & (mu < np.quantile(mu, 0.99))
    rob = [("Baseline median markup", lambda: (med, se[0])), ("Second-order polynomial", v(degree=2)), ("OLS elasticity instead of ACF", lambda: (float(np.median(ols.b[1] / share)), None)),
           ("Without measurement-error correction", lambda: (float(np.median(beta[0] / share)), None)), ("Trim 1% tails", lambda: (float(np.median(mu[q])), None)),
           ("Large firms", v(mask=big)), ("Small firms", v(mask=~big))]
    return paper("markup", "Markups", len(d), [stat("Median markup", med), stat("Std. error", se[0]), stat("Labour elasticity", beta[0])], pre, spec, main, diag, robust_table(rob))


# ------------------------------------------------------------------ 40. development accounting
@register(MODELS, "dev_accounting", PD, "Development and growth accounting (Hall-Jones; Caselli)",
          [F("y", "Output per worker"), F("k", "Capital per worker"), F("h", "Human capital per worker (index)"), F("unit", "Country"), F("time", "Year"), F("alpha", "Capital share", "num", 0.33)])
def dev_accounting(df, s):
    d = data(df, s, ["y", "k", "h"], keep=("unit", "time"), min_n=40)
    if not s.get("unit") or not s.get("time"):
        raise OESError("Choose the country and year.")
    u, t = s["unit"], s["time"]
    V = d[[s["y"], s["k"], s["h"]]].to_numpy(float)
    if (V <= 0).any():
        raise OESError("Output, capital and human capital must be positive.")
    al = float_option(s, "alpha", 0.33, "Capital share")
    if not 0 < al < 1:
        raise OESError("The capital share must be between 0 and 1.")
    ly, lk, lh = np.log(V).T
    yrs = sorted(d[t].unique())
    last = (d[t] == yrs[-1]).to_numpy()
    if last.sum() < 10:
        raise OESError("At least 10 countries are needed in the last year.")

    def success(a, m=last):
        kh = a * lk[m] + (1 - a) * lh[m]
        return float(kh.var() / ly[m].var())

    def cov_share(a, m=last):
        kh = a * lk[m] + (1 - a) * lh[m]
        return float(np.cov(ly[m], kh)[0, 1] / ly[m].var(ddof=1))

    lA = ly - al * lk - (1 - al) * lh
    idx = np.where(last)[0]
    sh = cov_share(al)
    se = boot_se(lambda i: cov_share(al, idx[i]), len(idx), 299)[0][0]
    pre = [descriptives(d, [s["y"], s["k"], s["h"]]), table("Panel", ["Countries", "Years", "Last year"], [[d[u].nunique(), len(yrs), str(yrs[-1])]])]
    spec = table("Sensitivity of the success ratios to the capital share", ["Capital share", "Variance success ratio", "Covariance share of inputs"], [[a, f(success(a), 4), f(cov_share(a), 4)] for a in (0.25, 0.3, 0.33, 0.4, 0.5)])
    names = d[u].to_numpy()[last]
    order = np.argsort(-ly[last])
    main = [table(f"Variance decomposition of log output per worker, {yrs[-1]}", ["Component", "Share"], [["Physical and human capital (covariance share)", f(sh, 4)], ["Total factor productivity (covariance share)", f(1 - sh, 4)],
                  ["Success ratio var(inputs)/var(output)", f(success(al), 4)]]),
            table("Country levels relative to the leader", ["Country", "Output per worker", "Capital", "Human capital", "TFP"], [[str(names[i]), f(np.exp(ly[last][i] - ly[last][order[0]]), 4),
                  f(np.exp(al * (lk[last][i] - lk[last][order[0]])), 4), f(np.exp((1 - al) * (lh[last][i] - lh[last][order[0]])), 4), f(np.exp(lA[last][i] - lA[last][order[0]]), 4)] for i in order])]
    z = d.assign(_y=ly, _k=lk, _h=lh, _a=lA).sort_values([u, t])
    g = z.groupby(u)
    span = len(yrs) - 1
    diag = []
    if span > 0:
        gy = (g["_y"].last() - g["_y"].first()) / span
        gk = al * (g["_k"].last() - g["_k"].first()) / span
        gh = (1 - al) * (g["_h"].last() - g["_h"].first()) / span
        diag.append(table("Growth accounting, average annual log change", ["Component", "Mean across countries"], [["Output per worker", f(gy.mean(), 5)], ["Capital deepening", f(gk.mean(), 5)], ["Human capital", f(gh.mean(), 5)], ["TFP", f((gy - gk - gh).mean(), 5)]]))
    pf = Fit(ly, add_const(lk - lh, lh), cluster=d[u])
    diag.append(tests_table([test_row("Regression capital share equals the calibrated one", (pf.b[1] - al) / pf.se[1], pz(pf.b[1] - al, pf.se[1]), f"OLS estimate {pf.b[1]:.3f}, biased upward if inputs respond to TFP")]))

    def v(a=al, m=idx):
        def go():
            return cov_share(a, m), boot_se(lambda i: cov_share(a, m[i]), len(m), 99)[0][0]
        return go

    first = np.where((d[t] == yrs[0]).to_numpy())[0]
    rob = [("Baseline input share", lambda: (sh, se)), ("Capital share 0.25", v(0.25)), ("Capital share 0.45", v(0.45)), ("First year", v(m=first)),
           ("Without the three richest", v(m=idx[np.argsort(ly[idx])[:-3]])), ("Without the three poorest", v(m=idx[np.argsort(ly[idx])[3:]]))]
    return paper("dev_accounting", "Development accounting", len(d), [stat("Share explained by inputs", sh), stat("Share explained by TFP", 1 - sh)], pre, spec, main, diag, robust_table(rob))
