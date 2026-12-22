"""Shared kit for the 2027 paper workflows: registration, small regression tools and the five-step result."""
import numpy as np
import pandas as pd
from scipy import stats

from .core import OESError, as_list, chart, check_columns, coef_table, f, result, stat, table, test_row, tests_table, time_order
from .wf_core import descriptives, step


def F(key, label, kind="col", default=None, options=None, required=True):
    d = {"key": key, "label": label, "type": kind, "help": ""}
    if kind in ("col", "cols"):
        d["required"] = required
    else:
        d["default"] = "" if default is None else default
    if options:
        d["options"] = options
    return d


def register(models, mid, group, name, fields):
    def deco(fn):
        models.append(dict(id=mid, group=group, name=name + " workflow", guide="", fn=fn, fields=fields,
                           example=dict(file=f"oes/examples/{mid}.csv", spec={})))
        return fn
    return deco


def data(df, spec, keys, keep=(), time=None, min_n=30):
    """Numeric complete cases of the columns named by spec[keys]; keep columns are left as they are."""
    cols = []
    for k in keys:
        v = as_list(spec.get(k))
        if not v:
            raise OESError(f"Choose the {k}.")
        cols += v
    if len(set(cols)) != len(cols):
        raise OESError("A variable is used in more than one role.")
    keepc = [spec[k] for k in keep if spec.get(k)]
    check_columns(df, cols + keepc)
    if time and spec.get(time):
        df = time_order(df, spec[time])
    d = df[list(dict.fromkeys(keepc + cols))].copy()
    for c in cols:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    if len(d) < min_n:
        raise OESError(f"At least {min_n} complete observations are needed; the data have {len(d)}.")
    return d


class Fit:
    """OLS or weighted OLS with robust (HC1), clustered or Newey-West covariance."""

    def __init__(self, y, X, cluster=None, hac=None, w=None, absorbed=0):
        y, X = np.asarray(y, float), np.asarray(X, float)
        if X.ndim == 1:
            X = X[:, None]
        if w is not None:
            r = np.sqrt(np.asarray(w, float))
            y, X = y * r, X * r[:, None]
        n, k = X.shape
        if n <= k + absorbed:
            raise OESError("Too few observations for this specification.")
        self.bread = np.linalg.pinv(X.T @ X)
        self.b = self.bread @ X.T @ y
        self.e = y - X @ self.b
        self.n, self.k = n, k
        s = X * self.e[:, None]
        if cluster is not None:
            codes = pd.factorize(cluster)[0]
            G = codes.max() + 1
            g = np.zeros((G, k))
            np.add.at(g, codes, s)
            meat = g.T @ g * G / max(G - 1, 1) * (n - 1) / max(n - k - absorbed, 1)
        elif hac is not None:
            meat = s.T @ s
            for lag in range(1, int(hac) + 1):
                c = s[lag:].T @ s[:-lag]
                meat += (1 - lag / (hac + 1)) * (c + c.T)
            meat *= n / max(n - k - absorbed, 1)
        else:
            meat = s.T @ s * n / max(n - k - absorbed, 1)
        self.V = self.bread @ meat @ self.bread
        self.se = np.sqrt(np.clip(np.diag(self.V), 0, None))
        tss = float(((y - y.mean()) ** 2).sum())
        self.r2 = 1 - float(self.e @ self.e) / tss if tss > 0 else np.nan

    def wald(self, idx):
        idx = list(idx)
        b = self.b[idx]
        W = float(b @ np.linalg.pinv(self.V[np.ix_(idx, idx)]) @ b)
        return W, float(stats.chi2.sf(W, len(idx)))


def add_const(*cols):
    cols = [np.asarray(c, float) for c in cols]
    cols = [c[:, None] if c.ndim == 1 else c for c in cols]
    return np.column_stack([np.ones(len(cols[0]))] + cols)


def demean(M, groups, tol=1e-10, w=None):
    """Within transformation for one or more factors (alternating projections, so unbalanced panels are exact)."""
    M = np.array(M, float)
    one = M.ndim == 1
    if one:
        M = M[:, None]
    w = np.ones(len(M)) if w is None else np.asarray(w, float)
    codes = [pd.factorize(g)[0] for g in groups]
    tot = [np.bincount(c, w) for c in codes]
    for _ in range(2000):
        big = 0.0
        for c, t in zip(codes, tot):
            for j in range(M.shape[1]):
                m = np.bincount(c, w * M[:, j]) / t
                M[:, j] -= m[c]
                big = max(big, float(np.abs(m).max()))
        if big < tol or len(codes) == 1:
            break
    return M[:, 0] if one else M


def pz(est, se):
    if not se or not np.isfinite(se):
        return np.nan
    return float(2 * stats.norm.sf(abs(est / se)))


def boot_se(fn, n, reps, seed=0, cluster=None, block=None):
    """Bootstrap standard errors of the vector fn(row_index). cluster: resample whole groups; block: moving blocks."""
    rng = np.random.default_rng(seed)
    groups = None
    if cluster is not None:
        codes = pd.factorize(cluster)[0]
        groups = [np.where(codes == g)[0] for g in range(codes.max() + 1)]
    out = []
    for _ in range(reps):
        if groups is not None:
            i = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        elif block:
            st = rng.integers(0, n - block + 1, int(np.ceil(n / block)))
            i = np.concatenate([np.arange(s, s + block) for s in st])[:n]
        else:
            i = rng.integers(0, n, n)
        try:
            out.append(np.atleast_1d(np.asarray(fn(i), float)))
        except (np.linalg.LinAlgError, OESError, ValueError, ZeroDivisionError):
            continue
    if len(out) < max(10, reps // 2):
        raise OESError("The bootstrap failed in most replications; the sample is too thin for this design.")
    return np.nanstd(np.array(out), axis=0, ddof=1), np.array(out)


def robust_table(rows):
    """rows: (label, callable returning (estimate, std. error or None)). A failed variant is reported, not hidden."""
    out = []
    for label, fn in rows:
        try:
            est, se = fn()
            out.append([label, f(est, 4), f(se, 4) if se is not None else None,
                        f(pz(est, se), 4) if se else None, ""])
        except (OESError, np.linalg.LinAlgError, ValueError, ZeroDivisionError, IndexError) as e:
            out.append([label, None, None, None, f"not estimated: {e}"])
    return table("Robustness of the main results", ["Specification", "Estimate", "Std. err.", "p-value", "Note"], out)


def paper(mid, title, nobs, summary, pre, spec, est, diag, robust, charts=(), notes=()):
    tabs = []
    for n, group in enumerate((pre, spec, est, diag, robust), 1):
        for t in (group if isinstance(group, list) else [group]):
            tabs.append(step(n, t))
    return result(mid, title, nobs, summary, tabs, charts, notes)
