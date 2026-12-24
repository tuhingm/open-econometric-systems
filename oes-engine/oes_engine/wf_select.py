"""Variable selection for a linear regression, and indicator saturation for breaks and outliers.

varsel      forward, backward and stepwise selection by p-value, all subsets by information criterion, and general-to-specific
            (GETS) search along several deletion paths with misspecification tests (Hendry and Krolzig 2005; Pretis, Reade and
            Sucarrat 2018). The candidates that every method keeps, bootstrap selection frequencies and a split-sample check are
            reported, because p-values after a search on the same data are too small.
saturation  impulse and step indicator saturation: a dummy for every observation, searched block by block (Hendry, Johansen and
            Santos 2008; Castle, Doornik, Hendry and Pretis 2015).
"""
import math
from itertools import combinations

import numpy as np
from scipy import stats

from . import wf_core as W
from . import wf_kit as K
from .core import OESError, as_list, chart, coef_table, distinct, f, float_option, int_option, need, stat, table, tests_table, test_row
from .timeseries import _cov_kw, _diagnostics, _series_frame


# ---------------------------------------------------------------- least squares on any subset, from the moment matrix
class Moments:
    def __init__(self, y, X):
        self.y, self.X = np.asarray(y, float), np.asarray(X, float)
        self.n = len(self.y)
        self.scale = np.sqrt((self.X ** 2).mean(0))
        self.scale[self.scale == 0] = 1.0
        Z = self.X / self.scale
        self.A, self.c, self.yy = Z.T @ Z, Z.T @ self.y, float(self.y @ self.y)

    def fit(self, idx):
        """Coefficients, t-ratios, two-sided p-values and residual sum of squares of the regression on columns idx."""
        idx = list(idx)
        k = len(idx)
        A = self.A[np.ix_(idx, idx)]
        try:
            C = np.linalg.cholesky(A)
        except np.linalg.LinAlgError:
            return None
        if np.min(np.diag(C)) ** 2 < 1e-10 * self.n:
            return None
        Ai = np.linalg.inv(A)
        b = Ai @ self.c[idx]
        e = self.y - (self.X[:, idx] / self.scale[idx]) @ b
        rss, dof = float(e @ e), self.n - k
        if dof <= 0 or rss <= 0:
            return None
        t = b / np.sqrt(np.diag(Ai) * rss / dof)
        return {"idx": idx, "b": b / self.scale[idx], "t": t, "p": 2 * stats.t.sf(np.abs(t), dof), "rss": rss, "k": k, "e": e}

    def ic(self, r, which="bic"):
        pen = {"bic": math.log(self.n), "aic": 2.0, "hqic": 2 * math.log(math.log(self.n))}[which]
        return self.n * math.log(r["rss"] / self.n) + r["k"] * pen


def _entry_p(M, r, cand):
    """p-value of each candidate if it is added to the regression r."""
    out = {}
    for j in cand:
        q = M.fit(r["idx"] + [j])
        if q is not None:
            out[j] = float(q["p"][-1])
    return out


def forward(M, keep, cand, enter, remove=None, log=None):
    """Forward selection; with remove set, stepwise: after each entry, variables that lost their significance leave."""
    r, left, seen = M.fit(keep), list(cand), set()
    for _ in range(4 * len(cand) + 4):
        ps = _entry_p(M, r, left)
        if not ps:
            break
        j = min(ps, key=ps.get)
        if ps[j] >= enter:
            break
        r = M.fit(r["idx"] + [j])
        left.remove(j)
        if log is not None:
            log.append(("Added", j, ps[j], r))
        while remove is not None:
            out = [(p, i) for p, i in zip(r["p"], r["idx"]) if i not in keep and p > remove]
            if not out:
                break
            p, i = max(out)
            r = M.fit([q for q in r["idx"] if q != i])
            left.append(i)
            if log is not None:
                log.append(("Removed", i, p, r))
        key = tuple(sorted(r["idx"]))
        if key in seen:                       # the search came back to a model it had already visited
            break
        seen.add(key)
    return r


def backward(M, keep, cand, alpha, log=None):
    r = M.fit(list(keep) + list(cand))
    if r is None:
        raise OESError("The regression with all candidates cannot be estimated: there are more variables than observations, or some are collinear. "
                       "Use forward or stepwise selection, or fewer candidates.")
    return backward_from(M, keep, r, alpha, log)


def backward_from(M, keep, r, alpha, log=None):
    while True:
        out = [(p, i) for p, i in zip(r["p"], r["idx"]) if i not in keep and p >= alpha]
        if not out:
            return r
        p, i = max(out)
        r = M.fit([q for q in r["idx"] if q != i])
        if log is not None:
            log.append(("Removed", i, p, r))


def subsets(M, keep, cand, which):
    best = None
    for k in range(len(cand) + 1):
        for c in combinations(cand, k):
            r = M.fit(list(keep) + list(c))
            if r is not None:
                v = M.ic(r, which)
                if best is None or v < best[0]:
                    best = (v, r)
    return best[1]


def _healthy(M, r, ts):
    """p-values of quick misspecification tests: autocorrelation (time series), ARCH (time series), normality."""
    e, n = r["e"], M.n
    s = (e - e.mean()) / e.std()
    jb = n / 6 * ((s ** 3).mean() ** 2 + ((s ** 4).mean() - 3) ** 2 / 4)
    out = {"normality": float(stats.chi2.sf(jb, 2))}
    if ts:
        X = M.X[:, r["idx"]] / M.scale[r["idx"]]
        L = np.column_stack([np.r_[np.zeros(j), e[:-j]] for j in (1, 2)])
        Z = np.column_stack([X, L])
        g = np.linalg.lstsq(Z, e, rcond=None)[0]
        u = e - Z @ g
        d2 = n - Z.shape[1]
        out["autocorrelation"] = float(stats.f.sf(((e @ e - u @ u) / 2) / (u @ u / d2), 2, d2))
        q = e ** 2
        x = np.column_stack([np.ones(n - 1), q[:-1]])
        g = np.linalg.lstsq(x, q[1:], rcond=None)[0]
        v = q[1:] - x @ g
        out["ARCH"] = float(stats.chi2.sf(max(0.0, (n - 1) * (1 - (v @ v) / ((q[1:] - q[1:].mean()) ** 2).sum())), 1))
    return out


def gets(M, keep, cand, alpha, ts, alpha_diag=0.01, max_paths=40, which="bic", log=None):
    """General-to-specific: one deletion path for each insignificant variable of the general model. A deletion is accepted when the
    reduced model is not rejected against the general one and no test that the general model passes starts to fail."""
    G = M.fit(list(keep) + list(cand))
    if G is None or M.n - G["k"] < 5:
        raise OESError("GETS starts from the regression with all candidates, which cannot be estimated here: there are too many variables for the sample, "
                       "or some are collinear. Use stepwise selection or fewer candidates.")
    watch = [k for k, p in _healthy(M, G, ts).items() if p > alpha_diag]
    dfg = M.n - G["k"]

    def ok(r):
        m = G["k"] - r["k"]
        if m and stats.f.sf(((r["rss"] - G["rss"]) / m) / (G["rss"] / dfg), m, dfg) < alpha:
            return False
        h = _healthy(M, r, ts)
        return all(h[k] > alpha_diag for k in watch)

    weak = lambda r: [i for p, i in sorted(((p, i) for p, i in zip(r["p"], r["idx"]) if i not in keep and p >= alpha), reverse=True)]
    done, cache = {}, {}
    starts = weak(G)
    for s in starts[:max_paths] or [None]:
        r = G
        if s is not None:
            q = M.fit([i for i in G["idx"] if i != s])
            if not ok(q):
                continue
            r = q
        while True:
            key = tuple(sorted(r["idx"]))
            if key in cache:
                r = cache[key]
                break
            step = None
            for i in weak(r):
                q = M.fit([j for j in r["idx"] if j != i])
                if ok(q):
                    step = q
                    break
            if step is None:
                cache[key] = r
                break
            r = step
        done[tuple(sorted(r["idx"]))] = r
    if not done:
        done[tuple(sorted(G["idx"]))] = G
    best = min(done.values(), key=lambda r: M.ic(r, which))
    if log is not None:
        log.extend(sorted(done.values(), key=lambda r: M.ic(r, which)))
    return best, G, watch


METHODS = [["gets", "General-to-specific (GETS)"], ["stepwise", "Stepwise"], ["forward", "Forward"], ["backward", "Backward"], ["subsets", "All subsets (up to 15 candidates)"]]


def _select(M, method, keep, cand, alpha, ts, which, log=None):
    if method == "gets":
        return gets(M, keep, cand, alpha, ts, which=which, log=log)[0]
    if method == "forward":
        return forward(M, keep, cand, alpha, None, log)
    if method == "stepwise":
        return forward(M, keep, cand, alpha, min(2 * alpha, 0.99), log)
    if method == "backward":
        return backward(M, keep, cand, alpha, log)
    return subsets(M, keep, cand, which)


def varsel(df, spec):
    import statsmodels.api as sm
    y = need(spec, "y", "dependent variable")
    x = as_list(need(spec, "x", "candidate variables"))
    kept = [v for v in as_list(spec.get("keep")) if v]
    x = [v for v in x if v not in kept]
    distinct([y], x + kept)
    if len(x) < 2:
        raise OESError("Choose at least two candidate variables.")
    method = spec.get("method") or "gets"
    if method not in dict(METHODS):
        raise OESError("Choose one of the selection methods in the list.")
    which = spec.get("ic") or "bic"
    alpha = float_option(spec, "alpha", 0.05, "The significance level")
    if not 0 < alpha < 0.5:
        raise OESError("The significance level must lie between 0 and 0.5.")
    if method == "subsets" and len(x) > 15:
        raise OESError(f"All subsets of {len(x)} candidates are too many. Use at most 15, or GETS or stepwise selection.")
    cov, hac = spec.get("cov") or "nonrobust", int_option(spec, "hac_lags", 4, 0, 48, "HAC lags")
    d, labels = _series_frame(df, spec, [y] + kept + x)
    ts = bool(spec.get("time")) and d[spec["time"]].nunique() == len(d)
    n, names = len(d), ["const"] + kept + x
    if n < len(kept) + 10:
        raise OESError("There are too few complete observations for a search.")
    X = np.column_stack([np.ones(n), d[kept + x].to_numpy(float)])
    flat = [names[j] for j in range(1, X.shape[1]) if np.ptp(X[:, j]) == 0]
    if flat:
        raise OESError(", ".join(flat) + " never changes in the sample. Remove it from the candidates.")
    M = Moments(d[y], X)
    keep, cand = list(range(len(kept) + 1)), list(range(len(kept) + 1, len(names)))
    if M.fit(keep) is None:
        raise OESError("The variables that are always kept are collinear.")
    log = []
    best = _select(M, method, keep, cand, alpha, ts, which, log)
    chosen = [i for i in best["idx"] if i not in keep]
    order = keep + sorted(chosen)
    sel = [names[i] for i in order]

    # the selected regression, with the requested standard errors
    Xs = sm.add_constant(d[[v for v in sel if v != "const"]].astype(float), has_constant="add") if len(sel) > 1 else d[[y]].assign(const=1.0)[["const"]]
    base = sm.OLS(d[y].astype(float), Xs).fit()
    res = sm.OLS(d[y].astype(float), Xs).fit(**_cov_kw(cov, hac))
    robust = cov != "nonrobust"
    main = coef_table(sel, res.params, res.bse, title="Selected model", dist="z" if robust else "t", df=res.df_resid,
                      note=("Standard errors: " + ({"HAC": f"Newey-West HAC ({hac} lags)"}.get(cov, f"heteroskedasticity-robust {cov}") if robust else "conventional")
                            + ". They do not account for the search: p-values after selection on the same data are too small."))

    # the path of the search
    est = [main]
    if method == "gets":
        rows = [[i + 1, ", ".join(names[j] for j in sorted(r["idx"]) if j not in keep) or "(none)", len([j for j in r["idx"] if j not in keep]), f(M.ic(r, "bic"), 3), f(M.ic(r, "aic"), 3), "yes" if r is best else ""] for i, r in enumerate(log[:12])]
        path = table("Terminal models of the search", ["Model", "Variables", "Number", "BIC", "AIC", "Selected"], rows, "Each deletion path from the general model ends in a terminal model. The one with the lowest " + which.upper() + " is selected.")
    elif method == "subsets":
        path = None
    else:
        rows = [[i + 1, a, names[j], f(p, 4), len(r["idx"]) - len(keep), f(M.ic(r, "bic"), 3)] for i, (a, j, p, r) in enumerate(log)]
        path = table("Steps of the search", ["Step", "Action", "Variable", "p-value", "Variables in the model", "BIC"], rows or [[1, "None", "", None, 0 if method == "forward" else len(cand), f(M.ic(best, "bic"), 3)]])

    # every method on the same data
    results = {}
    for m, _ in METHODS:
        if m == "subsets" and len(cand) > 12 and m != method:
            continue
        try:
            results[m] = best if m == method else _select(M, m, keep, cand, alpha, ts, which)
        except OESError:
            pass
    lab = {"gets": "GETS", "stepwise": "Stepwise", "forward": "Forward", "backward": "Backward", "subsets": "All subsets"}
    full = M.fit(keep + cand)
    rows = [[names[j]] + ["yes" if j in results[m]["idx"] else "" for m in results] + [sum(j in r["idx"] for r in results.values()), f(float(full["p"][full["idx"].index(j)]), 4) if full else None] for j in cand]
    agree = table("Variables kept by each method", ["Variable"] + [lab[m] for m in results] + ["Methods", "P>|t|, all candidates"], rows, f"Significance level {alpha:g}; all subsets by {which.upper()}.")

    def loo(r):
        Z = M.X[:, r["idx"]]
        h = np.einsum("ij,ij->i", Z @ np.linalg.pinv(Z.T @ Z), Z)
        return float(np.sqrt(np.mean((r["e"] / np.maximum(1 - h, 1e-9)) ** 2)))
    tss = float(((M.y - M.y.mean()) ** 2).sum())
    fit = lambda label, r: [label, r["k"] - len(keep), f(1 - (r["rss"] / (n - r["k"])) / (tss / (n - 1)), 4), f(M.ic(r, "bic"), 3), f(M.ic(r, "aic"), 3), f(loo(r), 4)]
    comp = table("Fit of the models", ["Model", "Candidates kept", "Adj. R-squared", "BIC", "AIC", "Leave-one-out RMSE"],
                 ([fit("All candidates", full)] if full else []) + [fit(lab[m], r) for m, r in results.items()] + [fit("No candidates", M.fit(keep))], "Lower BIC, AIC and leave-one-out RMSE are better.")
    est += [agree, comp]

    diag = []
    if full and len(best["idx"]) < full["k"]:
        q, dof = full["k"] - best["k"], n - full["k"]
        F = ((best["rss"] - full["rss"]) / q) / (full["rss"] / dof)
        diag.append(tests_table([test_row(f"F test of the {q} deleted variables", F, float(stats.f.sf(F, q, dof)), "H0: the coefficients of the deleted variables are zero", dist="F", df=(q, dof))], "Selected against general model"))
    diag.append(tests_table(_diagnostics(base), "Residual diagnostics of the selected model"))

    # how stable is the choice? the same search on resampled data, and on one half with estimates on the other
    rng, reps = np.random.default_rng(int_option(spec, "seed", 0, 0, 10 ** 9, "Random seed")), int_option(spec, "boot", 100, 0, 1000, "Bootstrap resamples")
    freq, used = np.zeros(len(names)), 0
    quick = "stepwise" if method == "subsets" and len(cand) > 8 else method
    block = max(1, round(n ** (1 / 3))) if ts else 1
    for _ in range(reps):
        if block > 1:
            st = rng.integers(0, n - block + 1, int(np.ceil(n / block)))
            ix = (st[:, None] + np.arange(block)).ravel()[:n]
        else:
            ix = rng.integers(0, n, n)
        try:
            Mb = Moments(M.y[ix], M.X[ix])
            r = _select(Mb, quick, keep, cand, alpha, False, which)
        except (OESError, np.linalg.LinAlgError, TypeError):
            continue
        freq[r["idx"]] += 1
        used += 1
    rob, charts = [], [chart("Actual and fitted values", labels, [(y, d[y]), ("fitted", base.fittedvalues)])] if ts else []
    if used:
        share = 100 * freq / used
        o = sorted(cand, key=lambda j: -share[j])
        rob.append(table("How often each variable is selected in resampled data", ["Variable", "Selected, % of resamples", "In the selected model"], [[names[j], f(share[j], 1), "yes" if j in chosen else ""] for j in o],
                         f"{used} bootstrap resamples" + (f" in blocks of {block} periods" if block > 1 else "") + (f"; the {lab[quick].lower()} search is used" if quick != method else "") + ". A choice near 100% does not depend on a few observations."))
        charts.append(chart("Selected in resampled data, % of resamples", [names[j] for j in o], [("Share, %", [share[j] for j in o])], kind="bar"))
    try:
        order_ = np.arange(n) if ts else rng.permutation(n)
        a, b = np.sort(order_[: n // 2]), np.sort(order_[n // 2:])
        r1 = _select(Moments(M.y[a], M.X[a]), method, keep, cand, alpha, ts, which)
        r2 = Moments(M.y[b], M.X[b]).fit(r1["idx"])
        rows = [[names[j], f(r1["b"][r1["idx"].index(j)]), f(float(r1["p"][r1["idx"].index(j)]), 4), f(r2["b"][r2["idx"].index(j)]), f(float(r2["p"][r2["idx"].index(j)]), 4)] for j in sorted(r1["idx"]) if j in cand]
        if rows:
            rob.append(table("Selected on one half of the sample, estimated on the other", ["Variable", "Estimate, first half", "p-value, first half", "Estimate, second half", "p-value, second half"], rows,
                             "The second half was not used to choose the variables, so its p-values are not distorted by the search." + (" The halves are the earlier and the later periods." if ts else " The halves are random.")))
    except (OESError, TypeError, np.linalg.LinAlgError):
        pass
    pre = [W.descriptives(d, [y] + kept + x, labels if spec.get("time") else None)]
    summary = [stat("Observations", n), stat("Method", lab[method]), stat("Candidates", len(cand)), stat("Selected", len(chosen)), stat("Adj. R-squared", base.rsquared_adj), stat("BIC", M.ic(best, "bic"), 3)]
    return K.paper("varsel", f"Variable selection: {y}", n, summary, pre, [path] if path else [], est, diag, rob, charts,
                   ["The chosen variables predict the dependent variable in this sample. A search does not show which of them cause it."])


# ---------------------------------------------------------------- indicator saturation
def _saturate(M, keep, blocks, alpha):
    """Search each block of indicators next to the kept regressors, then the union of what the blocks kept."""
    found = []
    for b in blocks:
        r = M.fit(keep + b)
        if r is None:                          # collinear block (steps close to the ends): drop indicators one at a time from the left
            b2 = []
            for j in b:
                if M.fit(keep + b2 + [j]) is not None:
                    b2.append(j)
            b = b2
            if not b:
                continue
        found += [i for i in backward(M, keep, b, alpha)["idx"] if i not in keep]
    while True:
        found = sorted(set(found))
        if len(found) + len(keep) > 0.6 * M.n:
            found = sorted(found, key=lambda j: -abs(M.fit(keep + [j])["t"][-1]) if M.fit(keep + [j]) else 0)[: int(0.5 * M.n)]
        r = M.fit(keep + found)
        if r is not None:
            return backward(M, keep, found, alpha)
        found = found[:-1]


def _indicators(n, kind):
    cols, names = [], []
    if kind in ("iis", "both"):
        cols.append(np.eye(n)); names += [("impulse", t) for t in range(n)]
    if kind in ("sis", "both"):
        cols.append(np.tril(np.ones((n, n)))[:, 1:]); names += [("step", t) for t in range(1, n)]
    return np.column_stack(cols), names


def _reenter(M, keep, r, cand, alpha):
    """Give every dropped indicator a second chance next to the retained ones, one at a time, until none is significant."""
    best, seen = r, {tuple(sorted(r["idx"]))}
    for _ in range(60):
        Q = np.linalg.qr(M.X[:, r["idx"]] / M.scale[r["idx"]])[0]
        out = [j for j in cand if j not in r["idx"]]
        D = M.X[:, out]
        R = D - Q @ (Q.T @ D)
        ss, xy = (R ** 2).sum(0), R.T @ r["e"]
        good = ss > 1e-8 * np.maximum((D ** 2).sum(0), 1e-12)
        gain = np.where(good, xy ** 2 / np.where(good, ss, 1), 0)
        i = int(np.argmax(gain))
        dof = M.n - r["k"] - 1
        if dof < 5 or 2 * stats.t.sf(math.sqrt(gain[i] / max((r["rss"] - gain[i]) / dof, 1e-300)), dof) >= alpha:
            return r
        q = M.fit(r["idx"] + [out[i]])
        if q is None:
            return r
        r = backward_from(M, keep, q, alpha)
        key = tuple(sorted(r["idx"]))
        if M.ic(r) < M.ic(best):
            best = r
        if key in seen:
            return best
        seen.add(key)
    return best


def _run_saturation(y, X, kind, alpha, nblocks=None):
    n, k = X.shape
    D, names = _indicators(n, kind)
    M = Moments(y, np.column_stack([X, D]))
    keep, m = list(range(k)), D.shape[1]
    nb = nblocks or max(2, int(math.ceil(m / max(4, 0.35 * n))))
    first = [[k + j for j in part] for part in np.array_split(np.arange(m), nb)]
    second = [[k + j for j in range(s, m, nb)] for s in range(nb)]          # a second partition, so that no pair is always split
    a = _saturate(M, keep, first, alpha)
    b = _saturate(M, keep, second, alpha)
    union = sorted(set(a["idx"] + b["idx"]) - set(keep))
    r = None
    while r is None:
        r = M.fit(keep + union)
        if r is None:
            union = union[:-1]
    r = _reenter(M, keep, backward(M, keep, union, alpha), list(range(k, k + m)), alpha)
    return M, r, [names[i - k] for i in sorted(r["idx"]) if i >= k], [i for i in sorted(r["idx"]) if i >= k]


def saturation(df, spec):
    import statsmodels.api as sm
    y = need(spec, "y", "dependent variable")
    x = [v for v in as_list(spec.get("x")) if v]
    distinct([y], x)
    kind = spec.get("kind") or "both"
    if kind not in ("iis", "sis", "both"):
        raise OESError("Choose impulses, steps or both.")
    lags = int_option(spec, "ar", 0, 0, 12, "Lags of the dependent variable")
    if not spec.get("time"):
        raise OESError("Choose the time column: the indicators are dated.")
    d, labels = _series_frame(df, spec, [y] + x)
    if d[spec["time"]].nunique() != len(d):
        raise OESError("The time column repeats. Indicator saturation is for one time series; restrict the sample to one unit first.")
    names = ["const"] + [f"L{j}.{y}" for j in range(1, lags + 1)] + x
    Y = d[y].to_numpy(float)
    X = np.column_stack([np.ones(len(d))] + [np.r_[np.full(j, np.nan), Y[:-j]] for j in range(1, lags + 1)] + [d[v].to_numpy(float) for v in x])
    Y, X, labels = Y[lags:], X[lags:], labels[lags:]
    n = len(Y)
    if n < 30 + len(names):
        raise OESError("Indicator saturation needs at least 30 observations more than regressors.")
    if n > 600:
        raise OESError("Indicator saturation creates a dummy for every period; use at most 600 periods (restrict the sample or lower the frequency).")
    m = {"iis": n, "sis": n - 1, "both": 2 * n - 1}[kind]
    a = spec.get("alpha")
    alpha = min(0.05, 1.0 / m) if a in (None, "") else float_option(spec, "alpha", 0.01, "The significance level")
    if not 0 < alpha <= 0.1:
        raise OESError("The significance level must lie between 0 and 0.1. With a dummy for every period, use a tight level such as 0.01 or 1/n.")
    M, r, inds, idx = _run_saturation(Y, X, kind, alpha)
    k = len(names)
    lab = [(f"Outlier {labels[t]}" if s == "impulse" else f"Shift from {labels[t]}") for s, t in inds]
    Z = M.X[:, list(range(k)) + idx]
    fit = sm.OLS(Y, Z).fit()
    base = sm.OLS(Y, X).fit()
    tab = coef_table(names + lab, fit.params, fit.bse, title="Model with the retained indicators", df=fit.df_resid, note="Standard errors: conventional.")
    est = [table("Outliers and shifts found", ["Date", "Type", "Size", "t", "P>|t|"],
                 [[labels[t], "outlier in this period" if s == "impulse" else "lasting shift from this period", f(fit.params[k + i]), f(fit.tvalues[k + i], 3), f(fit.pvalues[k + i], 6)] for i, (s, t) in enumerate(inds)]
                 or [["(none)", "", None, None, None]],
                 f"{m} indicators searched at the {100 * alpha:.3g}% level: if nothing had happened, about {m * alpha:.1f} to {2 * m * alpha:.1f} would be kept by chance (theory and simulations of this search).")]
    est.append(tab)
    est.append(table("Coefficients without and with the indicators", ["Variable", "Without", "s.e.", "With", "s.e. (with)"], [[v, f(base.params[i]), f(base.bse[i]), f(fit.params[i]), f(fit.bse[i])] for i, v in enumerate(names)],
                     f"Residual standard deviation {f(math.sqrt(base.scale), 4)} without and {f(math.sqrt(fit.scale), 4)} with the indicators."))
    diag = [tests_table(_diagnostics(fit), "Residual diagnostics with the indicators"), tests_table(_diagnostics(base), "Residual diagnostics without the indicators")]
    rows = []
    for lb, kd, al in (("Baseline", kind, alpha), ("Impulses only", "iis", alpha), ("Steps only", "sis", alpha), ("Level ten times tighter", kind, alpha / 10), ("Level three times looser", kind, min(0.1, 3 * alpha))):
        if lb != "Baseline" and kd == kind and lb in ("Impulses only", "Steps only"):
            continue
        r1 = _run_saturation(Y, X, kd, al)[2] if lb != "Baseline" else inds
        rows.append([lb, n, sum(s == "impulse" for s, _ in r1), sum(s == "step" for s, _ in r1), "; ".join(labels[t] for _, t in r1[:8]) + (" ..." if len(r1) > 8 else "")])
    rob = [table("Robustness of the main results", ["Specification", "Observations", "Outliers", "Shifts", "Dates"], rows, "The search with one kind of indicator only and at other significance levels.")]
    steps = [i for i, (s, _) in enumerate(inds) if s == "step"]
    level = X @ fit.params[:k] + (Z[:, [k + i for i in steps]] @ fit.params[[k + i for i in steps]] if steps else 0)
    charts = [chart("Series and fitted level without the outliers", labels, [(y, Y), ("fitted, with the shifts", level)]), chart("Residuals with the indicators", labels, [("residual", fit.resid)])]
    summary = [stat("Observations", n), stat("Outliers", sum(s == "impulse" for s, _ in inds)), stat("Shifts", len(steps)), stat("Significance level", alpha, 5), stat("R-squared", fit.rsquared), stat("Residual std. dev.", math.sqrt(fit.scale))]
    return K.paper("saturation", f"Indicator saturation: {y}", n, summary, [W.descriptives(d, [y] + x, None), W.unit_root_table(d, [y] + x)[0]], [], est, diag, rob, charts,
                   ["A retained indicator dates an unusual period; it does not say what caused it."])
