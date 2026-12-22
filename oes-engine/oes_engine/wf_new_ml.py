"""Ten forecasting, machine-learning and sensitivity-analysis paper workflows."""
import itertools

import numpy as np
import pandas as pd
from scipy import optimize, stats

from .core import OESError, chart, coef_table, f, float_option, int_option, stat, table, test_row, tests_table
from .wf_core import descriptives, forecast_table, unit_root_table
from .wf_kit import F, Fit, add_const, boot_se, data, demean, paper, pz, register, robust_table

MODELS = []
ML, TS, CI = "Machine learning", "Time series", "Causal inference"


def _xy(df, s, min_n=150, time=False):
    d = data(df, s, ["y", "x"], keep=("time",) if time else (), time="time" if time else None, min_n=min_n)
    return d, d[s["y"]].to_numpy(float), d[list(s["x"])].to_numpy(float), list(s["x"])


XY = [F("y", "Outcome"), F("x", "Predictors", "cols")]


def _split(n, seed=0, shares=(0.5, 0.25)):
    p = np.random.default_rng(seed).permutation(n)
    a, b = int(shares[0] * n), int((shares[0] + shares[1]) * n)
    return p[:a], p[a:b], p[b:]


def _ols_pred(X, y, Xn):
    return add_const(Xn) @ np.linalg.lstsq(add_const(X), y, rcond=None)[0]


def _forest(leaf=5, trees=200, seed=0):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=trees, min_samples_leaf=leaf, max_features=0.6, random_state=seed, n_jobs=1)


# ------------------------------------------------------------------ 41. conformal prediction
def _conformal(X, y, alpha, fit, cqr=False, seed=0, scale=False):
    tr, cal, te = _split(len(y), seed)
    pred = fit(X[tr], y[tr])
    mu_c, mu_t = pred(X[cal]), pred(X[te])
    if scale:
        sc = fit(X[tr], np.abs(y[tr] - pred(X[tr])))
        s_c, s_t = np.maximum(sc(X[cal]), 1e-6), np.maximum(sc(X[te]), 1e-6)
    else:
        s_c, s_t = np.ones(len(cal)), np.ones(len(te))
    score = np.abs(y[cal] - mu_c) / s_c
    q = np.sort(score)[min(int(np.ceil((len(cal) + 1) * (1 - alpha))) - 1, len(cal) - 1)]
    lo, hi = mu_t - q * s_t, mu_t + q * s_t
    cover = (y[te] >= lo) & (y[te] <= hi)
    return cover, hi - lo, mu_t, te, lo, hi


@register(MODELS, "conformal", ML, "Conformal prediction intervals", XY + [F("alpha", "Miscoverage level", "num", 0.1)])
def conformal(df, s):
    d, y, X, xs = _xy(df, s, 200)
    alpha = float_option(s, "alpha", 0.1, "Level")
    if not 0.01 <= alpha <= 0.5:
        raise OESError("The level must be between 0.01 and 0.5.")
    lin = lambda Xa, ya: (lambda b: (lambda Xn: add_const(Xn) @ b))(np.linalg.lstsq(add_const(Xa), ya, rcond=None)[0])
    rf = lambda Xa, ya: _forest().fit(Xa, ya).predict
    fits = {"Linear": lin, "Random forest": rf}
    res = {(n, sc): _conformal(X, y, alpha, fn, scale=sc) for n, fn in fits.items() for sc in (False, True)}
    name = lambda k: f"{k[0]}, {'locally scaled' if k[1] else 'constant width'}"
    good = [k for k in res if res[k][0].mean() >= 1 - alpha - 2 * np.sqrt(alpha * (1 - alpha) / len(res[k][0]))]
    best = min(good or list(res), key=lambda k: res[k][1].mean())
    cover, width, mu, te, lo, hi = res[best]
    pre = [descriptives(d, [s["y"]] + xs), table("Data split", ["Part", "Observations"], [["Training", int(0.5 * len(y))], ["Calibration", int(0.25 * len(y))], ["Test", len(te)]], "Random split: valid for exchangeable data, not for time series.")]
    spec = table("Point accuracy on the test set", ["Model", "RMSE"], [[name(k), f(np.sqrt(np.mean((y[r[3]] - r[2]) ** 2)), 4)] for k, r in res.items() if not k[1]])
    main = table("Intervals", ["Method", "Coverage", "Average width"], [[name(k), f(r[0].mean(), 4), f(r[1].mean(), 4)] for k, r in res.items()],
                 f"Target coverage {1 - alpha:.0%}. Split conformal guarantees marginal coverage without a correct model. Narrowest valid method: {name(best)}.")
    n = len(cover)
    bt = stats.binomtest(int(cover.sum()), n, 1 - alpha)
    rows = [test_row("Test coverage equals the target", cover.mean(), bt.pvalue, f"binomial, {n} observations")]
    cond = []
    for j, v_ in enumerate(xs):
        half = X[te, j] > np.median(X[te, j])
        a, b = cover[~half].mean(), cover[half].mean()
        cond.append([v_, f(a, 4), f(b, 4)])
    diag = [tests_table(rows), table("Conditional coverage by predictor halves", ["Predictor", "Lower half", "Upper half"], cond, "Conformal prediction does not guarantee these; large gaps suggest local scaling.")]

    def v(seed=0, a=alpha, k=best):
        def go():
            r = _conformal(X, y, a, fits[k[0]], seed=seed, scale=k[1])
            return r[0].mean(), np.sqrt(r[0].mean() * (1 - r[0].mean()) / len(r[0]))
        return go

    rob = [("Baseline coverage", v()), ("Another random split (1)", v(1)), ("Another random split (2)", v(2)), ("80% target", v(a=0.2)), ("95% target", v(a=0.05))]
    o = np.argsort(mu)
    return paper("conformal", "Conformal prediction", len(y), [stat("Coverage", cover.mean()), stat("Average width", width.mean())], pre, spec, main, diag, robust_table(rob),
                 [chart("Test-set intervals sorted by prediction", list(range(n)), [("Outcome", y[te][o]), ("Prediction", mu[o])], "Test observation", s["y"], band=(lo[o], hi[o]))])


# ------------------------------------------------------------------ 42. quantile regression forest
def _qrf(Xtr, ytr, Xte, taus, leaf=10, trees=200, seed=0):
    m = _forest(leaf, trees, seed).fit(Xtr, ytr)
    Ltr, Lte = m.apply(Xtr), m.apply(Xte)
    order = np.argsort(ytr)
    W = np.zeros((len(Xte), len(ytr)))
    for t in range(trees):
        same = (Lte[:, t][:, None] == Ltr[:, t][None, :]).astype(float)
        W += same / np.maximum(same.sum(1, keepdims=True), 1)
    C = np.cumsum(W[:, order] / trees, axis=1)
    Q = np.column_stack([ytr[order][np.minimum((C < t - 1e-12).sum(1), len(ytr) - 1)] for t in taus])
    return Q, m


def _pinball(y, q, t):
    u = y - q
    return float(np.mean(np.maximum(t * u, (t - 1) * u)))


@register(MODELS, "qrf", ML, "Quantile regression forests", XY + [F("leaf", "Minimum leaf size", "num", 10)])
def qrf(df, s):
    d, y, X, xs = _xy(df, s, 200)
    if len(y) > 5000:
        raise OESError("Use at most 5000 observations for quantile forests in the browser.")
    leaf = int_option(s, "leaf", 10, 1, 100, "Leaf size")
    taus = [0.1, 0.25, 0.5, 0.75, 0.9]
    tr, _, te = _split(len(y), shares=(0.7, 0.0))
    Q, m = _qrf(X[tr], y[tr], X[te], taus, leaf)
    from .wf_new_fin import _qreg
    lin = np.column_stack([add_const(X[te]) @ _qreg(y[tr], add_const(X[tr]), t) for t in taus])
    un = np.column_stack([np.full(len(te), np.quantile(y[tr], t)) for t in taus])
    pre = [descriptives(d, [s["y"]] + xs), table("Data split", ["Training", "Test"], [[len(tr), len(te)]])]
    spec = table("Tuning: test pinball loss at the median", ["Minimum leaf", "Loss"], [[l, f(_pinball(y[te], _qrf(X[tr], y[tr], X[te], [0.5], l, 100)[0][:, 0], 0.5), 4)] for l in (3, 10, 30)])
    loss = [[t, f(_pinball(y[te], Q[:, j], t), 4), f(_pinball(y[te], lin[:, j], t), 4), f(_pinball(y[te], un[:, j], t), 4)] for j, t in enumerate(taus)]
    q_prof = []
    med = np.median(X, 0)
    grid = np.quantile(X[:, 0], [0.1, 0.3, 0.5, 0.7, 0.9])
    Xg = np.tile(med, (5, 1))
    Xg[:, 0] = grid
    Qg, _ = _qrf(X[tr], y[tr], Xg, taus, leaf)
    main = [table("Out-of-sample pinball loss", ["Quantile", "Quantile forest", "Linear quantile regression", "Unconditional"], loss),
            table(f"Conditional quantiles as {xs[0]} varies (other predictors at their medians)", [xs[0]] + [f"q{t:g}" for t in taus], [[f(g, 4)] + [f(v_, 4) for v_ in Qg[i]] for i, g in enumerate(grid)]),
            table("Variable importance", ["Predictor", "Share"], [[v_, f(w, 4)] for v_, w in sorted(zip(xs, m.feature_importances_), key=lambda a: -a[1])])]
    cov = [test_row(f"Coverage at quantile {t:g}", float((y[te] <= Q[:, j]).mean()), stats.binomtest(int((y[te] <= Q[:, j]).sum()), len(te), t).pvalue, f"nominal {t:g}") for j, t in enumerate(taus)]
    width = Q[:, -1] - Q[:, 0]
    diag = tests_table(cov, "Calibration")
    skill = 1 - _pinball(y[te], Q[:, 2], 0.5) / _pinball(y[te], un[:, 2], 0.5)

    def v(seed=0, l=leaf, split=0):
        def go():
            a, _, b = _split(len(y), split, (0.7, 0.0))
            q = _qrf(X[a], y[a], X[b], [0.5], l, 200, seed)[0][:, 0]
            return 1 - _pinball(y[b], q, 0.5) / _pinball(y[b], np.full(len(b), np.median(y[a])), 0.5), None
        return go

    rob = [("Baseline median skill over the unconditional", lambda: (skill, None)), ("Another forest seed", v(seed=1)), ("Another split", v(split=1)), ("Smaller leaves", v(l=max(leaf // 2, 1))), ("Larger leaves", v(l=leaf * 3))]
    return paper("qrf", "Quantile regression forest", len(y), [stat("Median skill", skill), stat("80% interval width", width.mean()), stat("80% coverage", float(((y[te] >= Q[:, 0]) & (y[te] <= Q[:, -1])).mean()))],
                 pre, spec, main, diag, robust_table(rob), [chart("Conditional quantiles", [float(g) for g in grid], [(f"q{t:g}", Qg[:, j]) for j, t in enumerate(taus)], xs[0], s["y"])])


# ------------------------------------------------------------------ forecasting helpers
def _design(d, y, xs, p, h):
    v = d[y].to_numpy(float)
    cols = [pd.Series(v).shift(l).to_numpy() for l in range(p)]
    for x in xs:
        cols += [d[x].shift(l).to_numpy(float) for l in range(p)]
    X = np.column_stack(cols)
    Y = pd.Series(v).shift(-h).to_numpy()
    ok = np.isfinite(X).all(1)
    return X[ok], Y[ok]


def _oos(X, Y, h, start, models, refit=1, window=None):
    out = {n: [] for n in models}
    fitted = {}
    for k, t in enumerate(range(start, len(Y))):
        if not np.isfinite(Y[t]):
            break
        end = t - h + 1
        a = 0 if window is None else max(0, end - window)
        for n, fn in models.items():
            if k % (refit if n in ("Random forest",) else 1) == 0 or n not in fitted:
                fitted[n] = fn(X[a:end], Y[a:end])
            out[n].append(float(fitted[n](X[t:t + 1])[0]))
    return {n: np.array(v) for n, v in out.items()}


def _linear(alpha=0.0, cols=None):
    def fit(X, y):
        Z = X if cols is None else X[:, :cols]
        mu, sd = Z.mean(0), Z.std(0) + 1e-12
        S = (Z - mu) / sd
        b = np.linalg.solve(S.T @ S + alpha * np.eye(S.shape[1]), S.T @ (y - y.mean()))
        c = y.mean()
        return lambda Xn: c + ((Xn if cols is None else Xn[:, :cols]) - mu) / sd @ b
    return fit


def _lasso(X, y):
    from sklearn.linear_model import LassoCV
    mu, sd = X.mean(0), X.std(0) + 1e-12
    m = LassoCV(cv=5, max_iter=5000).fit((X - mu) / sd, y)
    return lambda Xn: m.predict((Xn - mu) / sd)


def _mean(X, y):
    c = y.mean()
    return lambda Xn: np.full(len(Xn), c)


def _pcr(k=3):
    def fit(X, y):
        mu, sd = X.mean(0), X.std(0) + 1e-12
        S = (X - mu) / sd
        V = np.linalg.svd(S, full_matrices=False)[2][:k].T
        b = np.linalg.lstsq(add_const(S @ V), y, rcond=None)[0]
        return lambda Xn: add_const((Xn - mu) / sd @ V) @ b
    return fit


def _models(p, full=True):
    m = {"AR": _linear(cols=p), "Historical mean": _mean, "OLS": _linear(1e-8), "Ridge": _linear(10.0), "LASSO": _lasso, "Principal components": _pcr()}
    if full:
        m["Random forest"] = lambda X, y: _forest(5, 100).fit(X, y).predict
    return m


FFIELDS = [F("y", "Target series"), F("x", "Predictors", "cols"), F("time", "Time / date column", required=False), F("horizon", "Forecast horizon", "num", 1), F("lags", "Lags", "num", 2),
           F("share", "Share of the sample for out-of-sample forecasts", "num", 0.3)]


def _fsetup(df, s, min_n=120):
    d, _, _, xs = _xy(df, s, min_n, time=True)
    h = int_option(s, "horizon", 1, 1, 24, "Horizon")
    p = int_option(s, "lags", 2, 1, 12, "Lags")
    share = float_option(s, "share", 0.3, "Share")
    if not 0.1 <= share <= 0.6:
        raise OESError("The out-of-sample share must be between 0.1 and 0.6.")
    X, Y = _design(d, s["y"], xs, p, h)
    n = int(np.isfinite(Y).sum())
    start = int(n * (1 - share))
    return d, xs, X, Y[:n], h, p, start


def _rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _fpre(d, s, xs):
    ut, _ = unit_root_table(d, [s["y"]] + xs)
    return [descriptives(d, [s["y"]] + xs), ut]


# ------------------------------------------------------------------ 43. forecasting horse race
@register(MODELS, "forecast_race", ML, "Machine-learning forecasting comparison", FFIELDS)
def forecast_race(df, s):
    d, xs, X, Y, h, p, start = _fsetup(df, s)
    refit = max(1, (len(Y) - start) // 12)
    fc = _oos(X, Y, h, start, _models(p), refit)
    a = Y[start:]
    rm = {n: _rmse(a, v_) for n, v_ in fc.items()}
    best = min(rm, key=rm.get)
    spec = table("Forecast design", ["Item", "Value"], [["Horizon", h], ["Lags", p], ["Predictors in the matrix", X.shape[1]], ["First training sample", start - h + 1], ["Out-of-sample forecasts", len(a)],
                                                        ["Window", "expanding"], ["Forest re-estimated every", refit]])
    main = [forecast_table(a, fc, "Out-of-sample accuracy (AR benchmark)", h=h), table("Ranking", ["Model", "RMSE relative to AR"], [[n, f(rm[n] / rm["AR"], 4)] for n in sorted(rm, key=rm.get)])]
    half = len(a) // 2
    cum = np.cumsum((a - fc["AR"]) ** 2 - (a - fc[best]) ** 2)
    diag = [table("Stability across the evaluation period", ["Model", "RMSE, first half", "RMSE, second half"], [[n, f(_rmse(a[:half], v_[:half]), 4), f(_rmse(a[half:], v_[half:]), 4)] for n, v_ in fc.items()]),
            tests_table([test_row(f"Bias of the {best} forecast", float(np.mean(a - fc[best])), float(stats.ttest_1samp(a - fc[best], 0).pvalue), "H0: unbiased (ignores serial correlation)")])]

    def v(lags=p, window=None, sh=None, hh=h):
        def go():
            X2, Y2 = _design(d, s["y"], xs, lags, hh)
            Y2 = Y2[np.isfinite(Y2)]
            st = int(len(Y2) * (1 - (sh or (len(a) / len(Y)))))
            f2 = _oos(X2, Y2, hh, st, {n: m for n, m in _models(lags, False).items() if n in ("AR", best)}, 1, window)
            if best not in f2:
                f2[best] = _oos(X2, Y2, hh, st, {best: _models(lags)[best]}, refit, window)[best]
            return _rmse(Y2[st:], f2[best]) / _rmse(Y2[st:], f2["AR"]), None
        return go

    rob = [(f"Baseline: relative RMSE of {best}", lambda: (rm[best] / rm["AR"], None)), ("One more lag", v(lags=p + 1)), ("Rolling window", v(window=start)), ("Longer evaluation period", v(sh=0.45)), ("Horizon plus 3", v(hh=h + 3))]
    return paper("forecast_race", "Forecasting comparison", len(Y), [stat("Best model", best), stat("Best relative RMSE", rm[best] / rm["AR"])], _fpre(d, s, xs), spec, main, diag, robust_table(rob),
                 [chart(f"Cumulative squared-error gain of {best} over AR", list(range(len(a))), [("Gain", cum)], "Out-of-sample period", "Gain"), chart("Actual and forecasts", list(range(len(a))), [("Actual", a), (best, fc[best]), ("AR", fc["AR"])], "Period", s["y"])])


# ------------------------------------------------------------------ 44. model confidence set
def _mcs(L, reps=999, block=5, seed=0):
    """Hansen, Lunde and Nason (2011) with the range statistic; returns MCS p-values."""
    rng = np.random.default_rng(seed)
    T = len(L)
    idx = []
    for _ in range(reps):
        st = rng.integers(0, T, int(np.ceil(T / block)))
        idx.append(np.concatenate([(np.arange(a, a + block) % T) for a in st])[:T])
    mb = np.array([L[i].mean(0) for i in idx])
    m = L.mean(0)
    alive = list(range(L.shape[1]))
    pvals, running = {}, 0.0
    while len(alive) > 1:
        a = np.array(alive)
        D = m[a][:, None] - m[a][None, :]
        Db = mb[:, a][:, :, None] - mb[:, a][:, None, :]
        var = ((Db - D) ** 2).mean(0)
        sd = np.sqrt(np.where(var > 0, var, np.inf))
        TR = np.abs(D / sd).max()
        TRb = np.abs((Db - D) / sd).max((1, 2))
        p = float((TRb >= TR).mean())
        worst = int(np.argmax((D / sd).max(1)))
        running = max(running, p)
        pvals[alive[worst]] = running
        alive.pop(worst)
    pvals[alive[0]] = 1.0
    return pvals


@register(MODELS, "mcs", TS, "Model confidence set for forecast comparison",
          [F("y", "Realised values"), F("forecasts", "Competing forecasts", "cols"), F("loss", "Loss function", "select", "se", [["se", "Squared error"], ["ae", "Absolute error"]]),
           F("alpha", "Level", "num", 0.1), F("block", "Bootstrap block length", "num", 5), F("time", "Time column", required=False)])
def mcs(df, s):
    d = data(df, s, ["y", "forecasts"], keep=("time",), time="time", min_n=40)
    names = list(s["forecasts"])
    if len(names) < 2:
        raise OESError("Choose at least two forecasts.")
    y = d[s["y"]].to_numpy(float)
    Fm = d[names].to_numpy(float)
    kind = s.get("loss", "se")
    alpha, block = float_option(s, "alpha", 0.1, "Level"), int_option(s, "block", 5, 1, 60, "Block length")
    E = y[:, None] - Fm
    L = E ** 2 if kind == "se" else np.abs(E)
    pv = _mcs(L, block=block)
    inside = [names[j] for j in range(len(names)) if pv[j] >= alpha]
    pre = [descriptives(d, [s["y"]] + names)]
    spec = table("Loss and bootstrap", ["Item", "Value"], [["Loss", "squared error" if kind == "se" else "absolute error"], ["Block length", block], ["Replications", 999]])
    main = [table("Model confidence set", ["Forecast", "Mean loss", "MCS p-value", "In the set"], [[names[j], f(L[:, j].mean(), 5), f(pv[j], 4), "yes" if pv[j] >= alpha else "no"] for j in np.argsort(L.mean(0))],
                  f"The set contains the best forecast with probability at least {1 - alpha:.0%}. Range statistic."),
            forecast_table(y, {n: Fm[:, j] for j, n in enumerate(names)}, "RMSE, MAE and Diebold-Mariano tests")]
    mz = []
    for j, n in enumerate(names):
        r = Fit(y, add_const(Fm[:, j]), hac=4)
        R = r.b - np.array([0, 1])
        W = float(R @ np.linalg.pinv(r.V) @ R)
        mz.append(test_row(f"{n}: Mincer-Zarnowitz (intercept 0, slope 1)", W, float(stats.chi2.sf(W, 2)), "H0: efficient forecast"))
    diag = tests_table(mz, "Forecast efficiency")

    def v(Lm=L, bl=block, seed=0):
        def go():
            p = _mcs(Lm, block=bl, seed=seed)
            return float(sum(p[j] >= alpha for j in p)), None
        return go

    T = len(y)
    best = int(L.mean(0).argmin())
    rob = [("Baseline number of models in the set", v()), ("Block length 1", v(bl=1)), ("Block length doubled", v(bl=2 * block)), ("Another seed", v(seed=1)),
           ("Absolute-error loss" if kind == "se" else "Squared-error loss", v(np.abs(E) if kind == "se" else E ** 2)), ("First half", v(L[:T // 2])), ("Second half", v(L[T // 2:]))]
    return paper("mcs", "Model confidence set", T, [stat("Models in the set", len(inside)), stat("Lowest-loss model", names[best])], pre, spec, main, diag, robust_table(rob),
                 [chart("Cumulative loss", list(range(T)), [(n, L[:, j].cumsum()) for j, n in enumerate(names)], "Period", "Loss")])


# ------------------------------------------------------------------ 45. forecast combination
def _combine(y, F_, start, h=1, window=None):
    n, k = F_.shape
    out = {m: [] for m in ("Equal weights", "Median", "Inverse MSE", "Granger-Ramanathan", "Constrained least squares")}
    W = []
    for t in range(start, n):
        a = 0 if window is None else max(0, t - h + 1 - window)
        Y, X = y[a:t - h + 1], F_[a:t - h + 1]
        mse = ((Y[:, None] - X) ** 2).mean(0)
        wi = (1 / mse) / (1 / mse).sum()
        out["Equal weights"].append(F_[t].mean())
        out["Median"].append(np.median(F_[t]))
        out["Inverse MSE"].append(F_[t] @ wi)
        b = np.linalg.lstsq(add_const(X), Y, rcond=None)[0]
        out["Granger-Ramanathan"].append(b[0] + F_[t] @ b[1:])
        lam = 1e3 * np.sqrt(len(Y)) * max(np.abs(Y).mean(), 1)
        w = optimize.nnls(np.vstack([X, lam * np.ones(k)]), np.r_[Y, lam])[0]
        w = w / w.sum()
        out["Constrained least squares"].append(F_[t] @ w)
        W.append(w)
    return {m: np.array(v) for m, v in out.items()}, np.array(W)


@register(MODELS, "forecast_comb", TS, "Forecast combination",
          [F("y", "Realised values"), F("forecasts", "Individual forecasts", "cols"), F("time", "Time column", required=False), F("horizon", "Forecast horizon", "num", 1), F("train", "Initial share used to estimate weights", "num", 0.4)])
def forecast_comb(df, s):
    d = data(df, s, ["y", "forecasts"], keep=("time",), time="time", min_n=60)
    names = list(s["forecasts"])
    if len(names) < 2:
        raise OESError("Choose at least two forecasts.")
    y, Fm = d[s["y"]].to_numpy(float), d[names].to_numpy(float)
    h = int_option(s, "horizon", 1, 1, 24, "Horizon")
    share = float_option(s, "train", 0.4, "Share")
    start = max(int(len(y) * share), len(names) + h + 10)
    if start > len(y) - 20:
        raise OESError("Too few observations are left to evaluate the combinations.")
    comb, W = _combine(y, Fm, start, h)
    a = y[start:]
    ind = {n: Fm[start:, j] for j, n in enumerate(names)}
    allf = {"Equal weights": comb["Equal weights"], **{k: v_ for k, v_ in comb.items() if k != "Equal weights"}, **ind}
    rm = {n: _rmse(a, v_) for n, v_ in allf.items()}
    best = min(rm, key=rm.get)
    E = y[:, None] - Fm
    pre = [descriptives(d, [s["y"]] + names), table("Correlation of forecast errors", ["Forecast"] + names, [[n] + [f(c, 3) for c in np.corrcoef(E.T)[i]] for i, n in enumerate(names)], "Highly correlated errors limit the gain from combining.")]
    enc = []
    for i, n in enumerate(names):
        for j, m in enumerate(names):
            if i < j:
                r = Fit(E[:, i], (E[:, i] - E[:, j])[:, None], hac=h + 2)
                enc.append(test_row(f"{n} encompasses {m}", r.b[0] / r.se[0], pz(r.b[0], r.se[0]), f"weight on {m}: {r.b[0]:.3f}"))
    spec = tests_table(enc, "Forecast encompassing", "Rejection means the second forecast adds information.")
    main = [forecast_table(a, allf, "Combinations and individual forecasts (equal weights as benchmark)", h=h),
            table("Constrained least-squares weights", ["Forecast", "Average", "Latest"], [[n, f(W[:, j].mean(), 4), f(W[-1, j], 4)] for j, n in enumerate(names)])]
    half = len(a) // 2
    diag = table("Stability", ["Forecast", "RMSE, first half", "RMSE, second half"], [[n, f(_rmse(a[:half], v_[:half]), 4), f(_rmse(a[half:], v_[half:]), 4)] for n, v_ in allf.items()])

    def v(window=None, st=start, drop=None):
        def go():
            keep = [j for j in range(len(names)) if j != drop]
            c, _ = _combine(y, Fm[:, keep], st, h, window)
            return min(_rmse(y[st:], z) for z in c.values()) / min(_rmse(y[st:], Fm[st:, j]) for j in keep), None
        return go

    base = min(rm[m] for m in comb) / min(rm[n] for n in names)
    rob = [("Baseline: best combination relative to best individual", lambda: (base, None)), ("Rolling weights", v(window=start)), ("Longer training share", v(st=min(int(1.3 * start), len(y) - 20))),
           ("Without the best individual forecast", v(drop=int(np.argmin([rm[n] for n in names]))) if len(names) > 2 else v()), ("Without the worst individual forecast", v(drop=int(np.argmax([rm[n] for n in names]))) if len(names) > 2 else v())]
    return paper("forecast_comb", "Forecast combination", len(y), [stat("Best method", best), stat("Equal-weight RMSE", rm["Equal weights"]), stat("Best combination / best individual", base)], pre, spec, main, diag, robust_table(rob),
                 [chart("Combination weights over time", list(range(len(W))), [(n, W[:, j]) for j, n in enumerate(names)], "Out-of-sample period", "Weight")])


# ------------------------------------------------------------------ 46. partial identification
def _manski(y, D, lo, hi, z=None):
    p = D.mean()
    y1, y0 = y[D == 1].mean(), y[D == 0].mean()
    worst = np.array([y1 * p + lo * (1 - p) - (y0 * (1 - p) + hi * p), y1 * p + hi * (1 - p) - (y0 * (1 - p) + lo * p)])
    mtr = np.array([0.0, worst[1]])
    mts = np.array([worst[0], y1 - y0])
    both = np.array([0.0, y1 - y0])
    out = {"No assumptions (Manski)": worst, "Monotone treatment response": mtr, "Monotone treatment selection": mts, "Both (response and selection)": both}
    if z is not None:
        lows1, ups1, lows0, ups0 = [], [], [], []
        for k in np.unique(z):
            m = z == k
            q = D[m].mean()
            a = y[m][D[m] == 1].mean() if q > 0 else 0
            b = y[m][D[m] == 0].mean() if q < 1 else 0
            lows1.append(a * q + lo * (1 - q))
            ups1.append(a * q + hi * (1 - q))
            lows0.append(b * (1 - q) + lo * q)
            ups0.append(b * (1 - q) + hi * q)
        out["Instrument independence"] = np.array([max(lows1) - min(ups0), min(ups1) - max(lows0)])
    return out


@register(MODELS, "manski", CI, "Partial identification: treatment-effect bounds",
          [F("y", "Outcome (bounded)"), F("treat", "Treatment dummy"), F("z", "Instrument or covariate cell (optional)", required=False), F("reps", "Bootstrap replications", "num", 299)])
def manski(df, s):
    keys = ["y", "treat"] + (["z"] if s.get("z") else [])
    d = data(df, s, keys, min_n=100)
    y, D = d[s["y"]].to_numpy(float), d[s["treat"]].to_numpy(float)
    if not np.isin(D, [0, 1]).all() or D.mean() in (0, 1):
        raise OESError("The treatment must be a 0/1 dummy.")
    z = d[s["z"]].to_numpy() if s.get("z") else None
    if z is not None and len(np.unique(z)) > 20:
        raise OESError("The instrument must have at most 20 distinct values.")
    lo, hi = float(y.min()), float(y.max())
    reps = int_option(s, "reps", 299, 50, 999, "Replications")
    est = _manski(y, D, lo, hi, z)
    keys_ = list(est)
    _, draws = boot_se(lambda i: np.concatenate(list(_manski(y[i], D[i], lo, hi, None if z is None else z[i]).values())), len(y), reps)
    rows = []
    for j, k in enumerate(keys_):
        a, b = est[k]
        rows.append([k, f(a, 4), f(b, 4), f(np.quantile(draws[:, 2 * j], 0.05), 4), f(np.quantile(draws[:, 2 * j + 1], 0.95), 4), "yes" if a > 0 or b < 0 else "no"])
    naive = Fit(y, add_const(D))
    pre = [descriptives(d, [s["y"], s["treat"]]), table("Ingredients", ["Item", "Value"], [["Share treated", f(D.mean(), 4)], ["Mean outcome, treated", f(y[D == 1].mean(), 4)], ["Mean outcome, untreated", f(y[D == 0].mean(), 4)], ["Outcome support", f"[{lo:g}, {hi:g}]"]])]
    spec = coef_table(["Naive difference in means"], naive.b[1:], naive.se[1:], "Point estimate under random assignment", dist="z")
    main = table("Bounds on the average treatment effect", ["Assumption", "Lower", "Upper", "5% of lower", "95% of upper", "Sign identified"], rows,
                 "Each row adds only the stated assumption. Outcome bounds are taken from the observed range. The last two columns are a bootstrap confidence region.")
    diff = y[D == 1].mean() - y[D == 0].mean()
    checks = [test_row("Difference in means is non-negative (needed for response and selection together)", diff / naive.se[1], float(stats.norm.cdf(diff / naive.se[1])), "rejection refutes the joint monotonicity assumptions")]
    if "Instrument independence" in est:
        a, b = est["Instrument independence"]
        checks.append([("Instrument bounds do not cross"), f(b - a, 4), None, "satisfied" if b >= a else "violated: the instrument is not independent"])
    diag = tests_table(checks, "Can the assumptions be refuted?")

    def v(yy=y, a=lo, b=hi):
        def go():
            e = _manski(yy, D, a, b)["No assumptions (Manski)"]
            return e[1] - e[0], None
        return go

    r = hi - lo
    q1, q99 = np.quantile(y, [0.01, 0.99])
    rob = [("Baseline width of the no-assumption bounds", v()), ("Support widened by 10% each side", v(a=lo - 0.1 * r, b=hi + 0.1 * r)), ("Outcome winsorised at 1% and 99%", v(np.clip(y, q1, q99), q1, q99)),
           ("Binary outcome: above the median", v((y > np.median(y)).astype(float), 0, 1))]
    a, b = est["Both (response and selection)"]
    return paper("manski", "Treatment-effect bounds", len(y), [stat("Lower bound (no assumptions)", est[keys_[0]][0]), stat("Upper bound (no assumptions)", est[keys_[0]][1]), stat("Upper bound (both monotonicity)", b)],
                 pre, spec, main, diag, robust_table(rob))


# ------------------------------------------------------------------ 47. sensitivity to unobserved confounding
def _sens(y, D, X, rmax_mult=1.3):
    short = Fit(y, add_const(D))
    full = Fit(y, add_const(D, X))
    b0, r0 = short.b[1], short.r2
    b1, r1 = full.b[1], full.r2
    rmax = min(rmax_mult * r1, 1.0)
    bstar = b1 - (b0 - b1) * (rmax - r1) / max(r1 - r0, 1e-12)
    delta = b1 * (r1 - r0) / ((b0 - b1) * (rmax - r1)) if abs((b0 - b1) * (rmax - r1)) > 1e-12 else np.inf
    dof = full.n - full.k
    Xc = add_const(D, X)
    resid = y - Xc @ full.b
    se = np.sqrt(np.linalg.pinv(Xc.T @ Xc)[1, 1] * (resid @ resid) / dof)
    t = b1 / se
    fy = abs(t) / np.sqrt(dof)
    rv = 0.5 * (np.sqrt(fy ** 4 + 4 * fy ** 2) - fy ** 2)
    return dict(b0=b0, r0=r0, b=b1, se=se, r=r1, bstar=bstar, delta=delta, rv=rv, dof=dof, short=short, full=full)


@register(MODELS, "sensitivity", CI, "Sensitivity to omitted variables (Oster; Cinelli-Hazlett)",
          [F("y", "Outcome"), F("treat", "Treatment"), F("x", "Observed controls", "cols"), F("rmax", "R-max as a multiple of the full R-squared", "num", 1.3)])
def sensitivity(df, s):
    d = data(df, s, ["y", "treat", "x"], min_n=80)
    y, D, xs = d[s["y"]].to_numpy(float), d[s["treat"]].to_numpy(float), list(s["x"])
    X = d[xs].to_numpy(float)
    mult = float_option(s, "rmax", 1.3, "R-max multiple")
    r = _sens(y, D, X, mult)
    pre = [descriptives(d, [s["y"], s["treat"]] + xs)]
    spec = table("How much do observed controls move the estimate?", ["Specification", "Coefficient", "R-squared"], [["No controls", f(r["b0"], 5), f(r["r0"], 4)], ["All controls", f(r["b"], 5), f(r["r"], 4)]])
    main = [coef_table([s["treat"]] + xs, r["full"].b[1:], r["full"].se[1:], "Regression with all controls", dist="z"),
            table("Sensitivity statistics", ["Statistic", "Value"], [["Oster bias-adjusted coefficient (delta = 1)", f(r["bstar"], 5)], ["Oster delta for a zero effect", f(r["delta"], 4)],
                  ["R-max used", f(min(mult * r["r"], 1), 4)], ["Robustness value: confounder strength that brings the estimate to zero", f(r["rv"], 4)]],
                  "A robustness value of q means an unobserved confounder must explain at least q of the residual variance of both treatment and outcome to remove the effect.")]
    bench = []
    rD = Fit(D, add_const(X))
    for j, v_ in enumerate(xs):
        others = np.delete(X, j, 1)
        r2y = 1 - (Fit(y, add_const(D, X)).e ** 2).sum() / (Fit(y, add_const(D, others) if others.shape[1] else add_const(D)).e ** 2).sum()
        r2d = 1 - (rD.e ** 2).sum() / (Fit(D, add_const(others) if others.shape[1] else np.ones((len(D), 1))).e ** 2).sum()
        bf = r["se"] * np.sqrt(r["dof"] * r2y * min(r2d / (1 - r2d), 1e6) / max(1 - r2d, 1e-9)) if r2d < 1 else np.nan
        adj = np.sign(r["b"]) * (abs(r["b"]) - bf)
        bench.append([v_, f(r2d, 4), f(r2y, 4), f(adj, 5)])
    diag = [table("Benchmark: a confounder as strong as each observed control", ["Control", "Partial R2 with treatment", "Partial R2 with outcome", "Estimate after such a confounder"], bench,
                  "Uses the bias formula of Cinelli and Hazlett with the control's own partial R-squared values."),
            tests_table([test_row("Proportional selection needed exceeds 1", r["delta"], np.nan, "Oster's rule of thumb: |delta| above 1 is reassuring")])]
    grid = [1.0, 1.15, 1.3, 1.6, 2.0]

    def v(mu=None, m=np.ones(len(y), bool), Xm=X):
        def go():
            q = _sens(y[m], D[m], Xm[m], mu or mult)
            return q["bstar"], None
        return go

    lo, hi = np.quantile(y, [0.01, 0.99])
    rob = [("Baseline bias-adjusted coefficient", lambda: (r["bstar"], None))] + [(f"R-max = {g:g} x R-squared", v(g)) for g in (1.15, 2.0)] + [("Trim 1% outcome tails", v(m=(y >= lo) & (y <= hi))), ("Add squared controls", v(Xm=np.column_stack([X, X ** 2])))]
    return paper("sensitivity", "Omitted-variable sensitivity", len(y), [stat("Coefficient", r["b"]), stat("Bias-adjusted", r["bstar"]), stat("Oster delta", r["delta"]), stat("Robustness value", r["rv"])],
                 pre, spec, main, diag, robust_table(rob), [chart("Bias-adjusted coefficient by R-max", grid, [("Adjusted", [_sens(y, D, X, g)["bstar"] for g in grid])], "R-max multiple", "Coefficient")])


# ------------------------------------------------------------------ 48. specification curve
@register(MODELS, "spec_curve", CI, "Specification curve (multiverse) analysis",
          [F("y", "Outcome"), F("treat", "Variable of interest"), F("x", "Optional controls (all subsets)", "cols"), F("unit", "Unit (optional)", required=False), F("time", "Period (optional)", required=False),
           F("reps", "Permutation draws", "num", 99)])
def spec_curve(df, s):
    d = data(df, s, ["y", "treat", "x"], keep=("unit", "time"), min_n=80)
    y, D, xs = d[s["y"]].to_numpy(float), d[s["treat"]].to_numpy(float), list(s["x"])
    if len(xs) > 8:
        raise OESError("At most 8 optional controls (256 subsets).")
    X = d[xs].to_numpy(float)
    reps = int_option(s, "reps", 99, 19, 499, "Draws")
    fes = [("no fixed effects", [])]
    if s.get("unit"):
        fes.append(("unit effects", [d[s["unit"]].to_numpy()]))
    if s.get("time"):
        fes.append(("period effects", [d[s["time"]].to_numpy()]))
    if s.get("unit") and s.get("time"):
        fes.append(("unit and period effects", [d[s["unit"]].to_numpy(), d[s["time"]].to_numpy()]))
    lo, hi = np.quantile(y, [0.01, 0.99])
    samples = [("full sample", np.ones(len(y), bool)), ("1% tails trimmed", (y >= lo) & (y <= hi))]
    subsets = [c for k in range(len(xs) + 1) for c in itertools.combinations(range(len(xs)), k)]
    blocks = []
    for fen, fe in fes:
        for sn, m in samples:
            M = np.column_stack([y, D, X])[m]
            M = demean(M, [g[m] for g in fe]) if fe else M - M.mean(0)
            blocks.append((fen, sn, m, M))

    def run(Dn=None):
        out = []
        for fen, sn, m, M in blocks:
            if Dn is not None:
                M = M.copy()
                M[:, 1] = Dn[m] - Dn[m].mean()
            G = M.T @ M
            n = len(M)
            for c in subsets:
                k = [1] + [2 + j for j in c]
                A = np.linalg.pinv(G[np.ix_(k, k)])
                b = A @ G[k, 0]
                rss = G[0, 0] - b @ G[k, 0]
                se = np.sqrt(max(A[0, 0] * rss / max(n - len(k) - 1, 1), 1e-30))
                out.append((b[0], se, fen, sn, c))
        return out

    base = run()
    B = np.array([r[0] for r in base])
    T = B / np.array([r[1] for r in base])
    med = float(np.median(B))
    sgn = np.sign(med) or 1
    share = float(np.mean((np.sign(B) == sgn) & (np.abs(T) > 1.96)))
    rng = np.random.default_rng(0)
    pm, ps = [], []
    for _ in range(reps):
        o = run(D[rng.permutation(len(D))])
        bb = np.array([r[0] for r in o])
        tt = bb / np.array([r[1] for r in o])
        pm.append(np.median(bb))
        ps.append(np.mean((np.sign(bb) == sgn) & (np.abs(tt) > 1.96)))
    p_med = (1 + np.sum(np.abs(pm) >= abs(med))) / (reps + 1)
    p_sh = (1 + np.sum(np.array(ps) >= share)) / (reps + 1)
    order = np.argsort(B)
    pre = [descriptives(d, [s["y"], s["treat"]] + xs)]
    spec = table("The set of specifications", ["Choice", "Options"], [["Control subsets", len(subsets)], ["Fixed effects", ", ".join(n for n, _ in fes)], ["Samples", ", ".join(n for n, _ in samples)], ["Total specifications", len(base)]])
    qs = [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]
    by = []
    for j, v_ in enumerate(xs):
        inn = np.array([j in r[4] for r in base])
        by.append([f"Control {v_}", f(np.median(B[inn]), 5), f(np.median(B[~inn]), 5)])
    for nm, idx in [(n, 2) for n, _ in fes] + [(n, 3) for n, _ in samples]:
        m = np.array([r[idx] == nm for r in base])
        by.append([nm, f(np.median(B[m]), 5), f(np.median(B[~m]), 5) if (~m).any() else None])
    main = [table("Distribution of estimates", ["Quantile", "Coefficient"], [[q, f(np.quantile(B, q), 5)] for q in qs]),
            table("Which choices matter?", ["Choice", "Median when used", "Median when not"], by)]
    diag = tests_table([test_row("Median effect (joint permutation test)", med, float(p_med), f"{reps} permutations of the variable of interest"),
                        test_row("Share significant with the median's sign", share, float(p_sh), "H0: no effect in any specification")], "Joint inference",
                       "Permutation inference assumes the variable of interest is exchangeable; with panel or selected treatments read it as descriptive.")

    def v(mask):
        def go():
            return float(np.median(B[mask])), None
        return go

    rob = [("Median over all specifications", v(np.ones(len(B), bool))), ("All controls included only", v(np.array([len(r[4]) == len(xs) for r in base]))), ("Trimmed samples only", v(np.array([r[3] != "full sample" for r in base]))),
           ("Richest fixed effects only", v(np.array([r[2] == fes[-1][0] for r in base])))]
    se = np.array([r[1] for r in base])
    return paper("spec_curve", "Specification curve", len(y), [stat("Median estimate", med), stat("Share significant", share), stat("Specifications", len(base))], pre, spec, main, diag, robust_table(rob),
                 [chart("Specification curve", list(range(len(B))), [("Estimate", B[order])], "Specification (sorted)", "Coefficient", band=((B - 1.96 * se)[order], (B + 1.96 * se)[order]))])


# ------------------------------------------------------------------ 49. local-projection DiD
def _lpdid(d, y, h, pmean=False):
    """Dube, Girardi, Jorda and Taylor: long differences on newly treated units and clean controls."""
    g = d.groupby("_u")[y]
    fwd = g.shift(-h)
    base = g.shift(1)
    if pmean:
        base = g.transform(lambda a: a.expanding().mean().shift(1))
    dD = d["_D"] - d.groupby("_u")["_D"].shift(1)
    future = d.groupby("_u")["_D"].shift(-max(h, 0))
    keep = (fwd.notna() & base.notna() & ((dD == 1) | ((future == 0) & (d["_D"] == 0))))
    z = pd.DataFrame({"dy": (fwd - base)[keep], "dD": (dD[keep] == 1).astype(float), "t": d["_t"][keep], "u": d["_u"][keep]})
    if z["dD"].sum() < 5:
        raise OESError("Too few treatment onsets at this horizon.")
    M = demean(z[["dy", "dD"]].to_numpy(float), [z["t"].to_numpy()])
    r = Fit(M[:, 0], M[:, 1:], cluster=z["u"], absorbed=z["t"].nunique())
    return r.b[0], r.se[0], int(z["dD"].sum()), len(z)


@register(MODELS, "lpdid", CI, "Local-projection difference-in-differences",
          [F("y", "Outcome"), F("treat", "Treatment dummy (absorbing)"), F("unit", "Unit"), F("time", "Period"), F("pre", "Periods before", "num", 4), F("post", "Periods after", "num", 4)])
def lpdid(df, s):
    d = data(df, s, ["y", "treat"], keep=("unit", "time"), min_n=100)
    u, t, y = s["unit"], s["time"], s["y"]
    if d.duplicated([u, t]).any():
        raise OESError("Each unit must appear once per period.")
    d = d.sort_values([u, t], kind="stable").reset_index(drop=True)
    d["_u"] = pd.factorize(d[u])[0]
    d["_t"] = d[t].map({v_: i for i, v_ in enumerate(sorted(d[t].unique()))})
    d["_D"] = d[s["treat"]]
    if not np.isin(d["_D"], [0, 1]).all() or (d.groupby("_u")["_D"].diff() < 0).any():
        raise OESError("The treatment must be an absorbing 0/1 dummy.")
    K, H = int_option(s, "pre", 4, 2, 20, "Periods before"), int_option(s, "post", 4, 0, 20, "Periods after")
    ks = [k for k in range(-K, H + 1) if k != -1]
    res = {k: _lpdid(d, y, k) for k in ks}

    def pooled(frame=d, pmean=False, hmax=H):
        g = frame.groupby("_u")[y]
        z = frame.copy()
        fwd = sum(g.shift(-h) for h in range(hmax + 1)) / (hmax + 1)
        base = g.transform(lambda a: a.expanding().mean().shift(1)) if pmean else g.shift(1)
        dD = z["_D"] - z.groupby("_u")["_D"].shift(1)
        fut = z.groupby("_u")["_D"].shift(-hmax)
        keep = fwd.notna() & base.notna() & ((dD == 1) | ((fut == 0) & (z["_D"] == 0)))
        w = pd.DataFrame({"dy": (fwd - base)[keep], "dD": (dD[keep] == 1).astype(float), "t": z["_t"][keep], "u": z["_u"][keep]})
        if w["dD"].sum() < 5:
            raise OESError("Too few treatment onsets.")
        M = demean(w[["dy", "dD"]].to_numpy(float), [w["t"].to_numpy()])
        r = Fit(M[:, 0], M[:, 1:], cluster=w["u"], absorbed=w["t"].nunique())
        return r.b[0], r.se[0]

    att, se = pooled()
    onset = d[(d["_D"] == 1) & (d.groupby("_u")["_D"].shift(1) == 0)]["_t"].value_counts().sort_index()
    periods = sorted(d[t].unique())
    pre = [descriptives(d, [y, s["treat"]]), table("Treatment onsets", ["Period", "Units"], [[str(periods[int(k)]), int(v_)] for k, v_ in onset.items()])]
    spec = table("Clean samples by horizon", ["Horizon", "Newly treated", "Observations"], [[k, res[k][2], res[k][3]] for k in ks])
    full = list(range(-K, H + 1))
    b = np.array([0 if k == -1 else res[k][0] for k in full])
    e = np.array([0 if k == -1 else res[k][1] for k in full])
    main = [coef_table(["Pooled post-treatment ATT"], [att], [se], "Pooled LP-DiD", dist="z"),
            coef_table([f"h = {k}" for k in ks], [res[k][0] for k in ks], [res[k][1] for k in ks], "Event study by local projections", dist="z", note="Each horizon is a separate regression with period effects, comparing units switching into treatment with units still untreated.")]
    leads = [test_row(f"Pre-trend at h = {k}", res[k][0] / res[k][1], pz(res[k][0], res[k][1]), "") for k in ks if k < -1]
    diag = tests_table(leads, "Pre-trend tests (with a Bonferroni reading: divide the level by the number of rows)")
    Dm = demean(d[[y, "_D"]].to_numpy(float), [d["_u"].to_numpy(), d["_t"].to_numpy()])
    tw = Fit(Dm[:, 0], Dm[:, 1:], cluster=d["_u"], absorbed=d["_t"].nunique())
    per = d["_t"].max()
    rob = [("Baseline pooled ATT", lambda: (att, se)), ("Pre-treatment mean as the base", lambda: pooled(pmean=True)), ("Two-way fixed effects", lambda: (tw.b[0], tw.se[0])),
           ("Shorter post window", lambda: pooled(hmax=max(H - 2, 0))), ("Drop the first periods", lambda: pooled(d[d["_t"] >= 2].reset_index(drop=True))), ("Drop the last periods", lambda: pooled(d[d["_t"] <= per - 1].reset_index(drop=True)))]
    return paper("lpdid", "Local-projection DiD", len(d), [stat("ATT", att), stat("Std. error", se)], pre, spec, main, diag, robust_table(rob),
                 [chart("Event study", full, [("Effect", b)], "Horizon", "Effect", band=(b - 1.96 * e, b + 1.96 * e))])


# ------------------------------------------------------------------ 50. policy learning
def _tree(X, G, depth, q=16):
    """Exact search over depth-1 or depth-2 trees maximising the summed doubly robust gain from treating."""
    def leaf(m):
        v = G[m].sum()
        return max(v, 0.0), ("treat" if v > 0 else "do not treat")

    def best(m, dp):
        val, act = leaf(m)
        out = (val, act)
        if dp == 0:
            return out
        for j in range(X.shape[1]):
            for c in np.unique(np.quantile(X[m, j], np.linspace(0, 1, q + 1)[1:-1])) if m.sum() > 20 else []:
                l, r = m & (X[:, j] <= c), m & (X[:, j] > c)
                if l.sum() < 10 or r.sum() < 10:
                    continue
                a, b = best(l, dp - 1), best(r, dp - 1)
                if a[0] + b[0] > out[0] + 1e-12:
                    out = (a[0] + b[0], (j, float(c), a[1], b[1]))
        return out

    return best(np.ones(len(G), bool), depth)


def _apply(tree, X):
    if isinstance(tree, str):
        return np.full(len(X), tree == "treat")
    j, c, a, b = tree
    return np.where(X[:, j] <= c, _apply(a, X), _apply(b, X))


def _dr_scores(y, D, X, folds=5, seed=0):
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(y)) % folds
    G = np.zeros(len(y))
    ps = np.zeros(len(y))
    for k in range(folds):
        tr, te = fold != k, fold == k
        e = D[tr].mean() * np.ones(te.sum())
        from .wf_new_dist import _logit_p
        Z = add_const(X[tr])
        p = _logit_p(D[tr], Z)
        beta = np.linalg.lstsq(Z, np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))), rcond=None)[0]
        e = 1 / (1 + np.exp(-add_const(X[te]) @ beta))
        e = np.clip(e, 0.02, 0.98)
        m1 = _forest(10, 100).fit(X[tr][D[tr] == 1], y[tr][D[tr] == 1]).predict(X[te])
        m0 = _forest(10, 100).fit(X[tr][D[tr] == 0], y[tr][D[tr] == 0]).predict(X[te])
        G[te] = m1 - m0 + D[te] * (y[te] - m1) / e - (1 - D[te]) * (y[te] - m0) / (1 - e)
        ps[te] = e
    return G, ps


@register(MODELS, "policy_tree", ML, "Policy learning: who should be treated (Athey-Wager)",
          [F("y", "Outcome"), F("treat", "Treatment dummy"), F("x", "Targeting variables", "cols"), F("cost", "Cost of treating one unit, in outcome units", "num", 0), F("depth", "Tree depth", "num", 2)])
def policy_tree(df, s):
    d = data(df, s, ["y", "treat", "x"], min_n=300)
    y, D, xs = d[s["y"]].to_numpy(float), d[s["treat"]].to_numpy(float), list(s["x"])
    X = d[xs].to_numpy(float)
    if not np.isin(D, [0, 1]).all() or min(D.sum(), len(D) - D.sum()) < 50:
        raise OESError("The treatment must be 0/1 with at least 50 units in each arm.")
    cost = float_option(s, "cost", 0.0, "Cost")
    depth = int_option(s, "depth", 2, 1, 2, "Depth")
    G0, ps = _dr_scores(y, D, X)
    G = G0 - cost
    half = np.random.default_rng(1).permutation(len(y)) < len(y) // 2
    _, tree = _tree(X[half], G[half], depth)
    pi = _apply(tree, X[~half]).astype(float)
    Gt = G[~half]

    def mean_se(v):
        return v.mean(), v.std(ddof=1) / np.sqrt(len(v))

    val, vse = mean_se(pi * Gt)
    all_, ase = mean_se(Gt)
    gain, gse = mean_se((pi - (1 if Gt.mean() > 0 else 0)) * Gt)
    ate, ate_se = mean_se(G0)

    def rules(tr, path="everyone"):
        if isinstance(tr, str):
            return [[path, tr]]
        j, c, a, b = tr
        pre_ = "" if path == "everyone" else path + " and "
        return rules(a, f"{pre_}{xs[j]} <= {c:.4g}") + rules(b, f"{pre_}{xs[j]} > {c:.4g}")

    pre = [descriptives(d, [s["y"], s["treat"]] + xs), tests_table([test_row("Average treatment effect (doubly robust)", ate / ate_se, pz(ate, ate_se), f"estimate {ate:.4f}")], "Average effect")]
    qs = np.quantile(X, 0.5, axis=0)
    het = []
    for j, v_ in enumerate(xs):
        hi = X[:, j] > qs[j]
        a, b = mean_se(G0[~hi]), mean_se(G0[hi])
        dif, sd = b[0] - a[0], np.hypot(a[1], b[1])
        het.append(test_row(f"Effect differs above and below median {v_}", dif / sd, pz(dif, sd), f"{a[0]:.4f} below, {b[0]:.4f} above"))
    spec = tests_table(het, "Is there heterogeneity to target?")
    main = [table("Learned rule", ["If", "Then"], rules(tree), "Learned on a random half of the data."),
            table("Value on the other half (gain over treating no one)", ["Policy", "Value per unit", "Std. err."], [["Learned rule", f(val, 5), f(vse, 5)], ["Treat everyone", f(all_, 5), f(ase, 5)], ["Treat no one", 0.0, 0.0]], f"Share treated by the rule: {pi.mean():.3f}. Cost per treated unit {cost:g}.")]
    diag = [tests_table([test_row("Rule beats the best uniform policy", gain / gse, float(stats.norm.sf(gain / gse)) if gse > 0 else 1.0, f"gain {gain:.4f}, one-sided")]),
            table("Overlap", ["Item", "Value"], [["Min propensity", f(ps.min(), 4)], ["Max propensity", f(ps.max(), 4)]])]

    def v(seed=1, dp=depth, c=cost):
        def go():
            hf = np.random.default_rng(seed).permutation(len(y)) < len(y) // 2
            g = G0 - c
            tr = _tree(X[hf], g[hf], dp)[1]
            return mean_se(_apply(tr, X[~hf]) * g[~hf])
        return go

    scale = y.std()
    rob = [("Baseline value of the rule", lambda: (val, vse)), ("Another split", v(seed=2)), ("A third split", v(seed=3)), ("Depth one", v(dp=1)), ("Treatment cost higher by 0.1 s.d.", v(c=cost + 0.1 * scale))]
    return paper("policy_tree", "Policy tree", len(y), [stat("Value of rule", val), stat("Share treated", pi.mean()), stat("Gain over uniform", gain)], pre, spec, main, diag, robust_table(rob))
