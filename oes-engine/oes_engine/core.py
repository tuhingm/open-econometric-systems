"""Shared helpers: reading data, validating column roles and building the result object.

Every estimator returns a plain dict that the browser renders without knowing the model:

    {"model": id, "title": str, "nobs": int,
     "summary": [{"label", "value"}],                  key statistics shown as tiles
     "tables":  [{"title", "columns", "rows", "note"}],  coefficient and test tables
     "charts":  [{"title", "x", "series": [{"name", "y"}], "xlabel", "ylabel", "kind"}],
     "notes":   [str]}                                 assumptions and warnings
"""
import io
import sys
import math
import warnings

import sys

import numpy as np
import pandas as pd
from scipy import stats


class OESError(Exception):
    """An error caused by the data or the specification, reported to the user as is."""


def f(x, nd=6):
    """Round for display; None for missing, NaN or infinite values."""
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    return round(x, nd)


def read_csv(text):
    if not isinstance(text, str) or not text.strip():
        raise OESError("The dataset is empty.")
    try:
        df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
    except Exception as e:  # pragma: no cover - parser messages vary
        raise OESError(f"Could not read the file as CSV ({e}).")
    df.columns = [str(c).strip() for c in df.columns]
    if df.shape[1] < 2:
        raise OESError("The file needs at least two columns.")
    return df


def need(spec, key, label=None):
    v = spec.get(key)
    if v in (None, "", []):
        raise OESError(f"Choose the {label or key}.")
    return v


def as_list(v):
    if v in (None, ""):
        return []
    return [v] if isinstance(v, str) else [c for c in v if c not in (None, "")]


def check_columns(df, cols):
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise OESError("Column(s) not found in the data: " + ", ".join(miss))


def numeric(df, cols, keep=()):
    """Numeric copy of the columns in cols (plus untouched columns in keep), rows with missing values dropped."""
    cols = list(dict.fromkeys(cols))
    check_columns(df, cols + list(keep))
    d = df[list(keep) + [c for c in cols if c not in keep]].copy()
    for c in cols:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=cols)
    if len(d) == 0:
        raise OESError("No complete numeric rows remain for the selected variables.")
    return d


def distinct(*groups):
    seen = []
    for g in groups:
        for c in as_list(g):
            if c in seen:
                raise OESError(f"The variable {c} is used in more than one role.")
            seen.append(c)


def pval(stat, dist="t", df=None):
    stat = abs(float(stat))
    if dist == "t" and df:
        return 2 * stats.t.sf(stat, df)
    return 2 * stats.norm.sf(stat)


def coef_table(names, b, se, title="Coefficient estimates", dist="t", df=None, level=0.95, note=None, p=None, stat=None):
    b, se = np.asarray(b, float), np.asarray(se, float)
    _keep_covariance(names, b, se, title, dist, df)
    z = b / se if stat is None else np.asarray(stat, float)
    crit = stats.t.ppf(0.5 + level / 2, df) if (dist == "t" and df) else stats.norm.ppf(0.5 + level / 2)
    p = [pval(v, dist, df) for v in z] if p is None else list(p)
    lab = "t" if dist == "t" else "z"
    pct = int(round(level * 100))
    rows = [[str(n), f(bi), f(si), f(zi, 4), f(pi, 4), f(bi - crit * si), f(bi + crit * si)]
            for n, bi, si, zi, pi in zip(names, b, se, z, p)]
    return table(title, ["Variable", "Coef.", "Std. err.", lab, "p-value", f"{pct}% CI low", f"{pct}% CI high"], rows, note)


def table(title, columns, rows, note=None):
    clean = [[(f(v) if isinstance(v, (float, np.floating, np.integer)) and not isinstance(v, bool) else v) for v in r] for r in rows]
    t = {"title": title, "columns": list(columns), "rows": clean}
    if note:
        t["note"] = note
    return t


# The covariance matrix behind a coefficient table is kept while a model runs, so that the page can test any restriction on the
# coefficients afterwards. It is looked up in the calling functions and accepted only when it reproduces every standard error.
def _keep_covariance(names, b, se, title, dist, df):
    log = _COEFS.get()
    if log is None or len(log) >= 60 or not 1 <= len(b) <= 60 or not (np.isfinite(b).all() and np.isfinite(se).all() and (se > 0).all()):
        return
    try:
        V = _find_covariance(se, sys._getframe(2))
        if V is not None:
            log.append({"title": title, "names": [str(n) for n in names], "b": b.copy(), "V": V, "dist": "t" if dist == "t" and df else "z", "df": float(df) if df else None})
    except Exception:  # an extra only: never break an estimate
        pass


def _find_covariance(se, frame):
    n, diagonal = len(se), None
    for _ in range(3):
        if frame is None or "oes_engine" not in frame.f_code.co_filename:
            break
        for v in list(frame.f_locals.values()):
            for M in _square(v):
                if M.shape[0] < n or M.shape[0] > 400:
                    continue
                d = np.sqrt(np.clip(np.diag(M), 0, None))
                at = _positions(d, se)
                if at is None:
                    continue
                S = M[np.ix_(at, at)]
                if not np.isfinite(S).all() or not np.allclose(S, S.T, rtol=1e-6, atol=1e-10 * np.abs(S).max()):
                    continue
                if n > 1 and np.count_nonzero(S - np.diag(np.diag(S))) == 0:
                    diagonal = S          # may be a matrix built from the standard errors: use it only if nothing better turns up
                    continue
                return S
        frame = frame.f_back
    for M in reversed(_SEEN.get() or ()):          # matrices whose diagonal a helper function has read
        at = _positions(np.sqrt(np.clip(np.diagonal(M), 0, None)), se) if M.shape[0] >= n else None
        if at is not None:
            S = np.array(M[np.ix_(at, at)], float)
            if np.isfinite(S).all() and np.allclose(S, S.T, rtol=1e-6, atol=1e-10 * np.abs(S).max()) and (n == 1 or np.count_nonzero(S - np.diag(np.diag(S)))):
                return S
    return None


class keep_matrices:
    """While a model runs, remember the square matrices given to numpy.diag: this is how helpers read standard errors."""
    def __enter__(self):
        import collections
        self.seen = collections.deque(maxlen=400)
        self.tok = _SEEN.set(self.seen)
        self.diag, seen = np.diag, self.seen
        orig = self.diag

        def diag(v, k=0):
            if isinstance(v, np.ndarray) and v.ndim == 2 and k == 0 and v.shape[0] == v.shape[1] <= 400 and v.dtype.kind == "f":
                seen.append(v)
            return orig(v, k)
        np.diag = diag
        return self

    def __exit__(self, *a):
        np.diag = self.diag
        _SEEN.reset(self.tok)


def _square(v):
    if hasattr(v, "cov_params") and callable(v.cov_params):
        try:
            v = v.cov_params()
        except Exception:
            return
    if hasattr(v, "to_numpy") and getattr(v, "ndim", 0) == 2:
        v = v.to_numpy()
    if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[0] == v.shape[1] and v.dtype.kind == "f":
        yield v
    elif isinstance(v, dict):
        for x in list(v.values())[:40]:
            if isinstance(x, np.ndarray):
                yield from _square(x)
    elif isinstance(v, (tuple, list)) and len(v) <= 12:
        for x in v:
            if isinstance(x, np.ndarray):
                yield from _square(x)


def _positions(d, se):
    n = len(se)
    same = lambda a, b: np.allclose(a, b, rtol=1e-9, atol=0)
    for k in range(len(d) - n + 1):
        if same(d[k:k + n], se):
            return np.arange(k, k + n)
    at = []
    for x in se:
        hit = np.flatnonzero(np.isclose(d, x, rtol=1e-9, atol=0))
        if len(hit) != 1:
            return None
        at.append(int(hit[0]))
    return np.array(at) if len(set(at)) == n else None


# Every test built with test_row is also recorded, unrounded, while a model runs (see run() in __init__.py), so that
# the interpretation layer can print a full test report (distribution, critical values, decision) for every model.
import contextvars
_TESTS = contextvars.ContextVar("oes_tests", default=None)
_COEFS = contextvars.ContextVar("oes_coefs", default=None)
_SEEN = contextvars.ContextVar("oes_matrices", default=None)


def start_test_log():
    tok = _TESTS.set([])
    return tok


def stop_test_log(tok):
    log = _TESTS.get() or []
    _TESTS.reset(tok)
    return log


def report_test(**rep):
    """Record a detailed test report (EViews-style): name, h0, h1, stat, p, dist, df, rows, aux, extra."""
    log = _TESTS.get()
    if log is not None:
        log.append(rep)


def test_row(name, statistic, p, extra="", nd=4, dist=None, df=None, h1=None):
    """One row of a tests table. dist ("chi2", "F", "t", "z") and df may be given so the full report can show
    critical values; otherwise the distribution is inferred from the reported p-value where possible."""
    log = _TESTS.get()
    if log is not None:
        try:
            log.append({"name": name, "stat": float(statistic), "p": float(p), "detail": extra, "dist": dist, "df": df, "h1": h1})
        except (TypeError, ValueError):
            pass
    return [name, f(statistic, nd), f(p, 4), extra]


def tests_table(rows, title="Specification and diagnostic tests", note=None):
    return table(title, ["Test", "Statistic", "p-value", "Detail"], rows, note)


def stat(label, value, nd=4):
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return {"label": label, "value": int(value)}
    if isinstance(value, (float, np.floating)):
        return {"label": label, "value": f(value, nd)}
    return {"label": label, "value": value}


def chart(title, x, series, xlabel="", ylabel="", kind="line", band=None):
    out = {"title": title, "x": [v if isinstance(v, str) else f(v) for v in x],
           "series": [{"name": n, "y": [f(v) for v in y]} for n, y in series], "xlabel": xlabel, "ylabel": ylabel, "kind": kind}
    if band is not None:
        out["band"] = {"lo": [f(v) for v in band[0]], "hi": [f(v) for v in band[1]]}
    return out


def result(model, title, nobs, summary=(), tables=(), charts=(), notes=()):
    return {"model": model, "title": title, "nobs": int(nobs), "summary": list(summary), "tables": list(tables),
            "charts": list(charts), "notes": list(notes)}


def time_order(df, col):
    """Sort a data frame by a time column that may be numeric, a date or text."""
    t = pd.to_numeric(df[col], errors="coerce")
    if t.notna().all():
        return df.assign(_order=t).sort_values("_order").drop(columns="_order")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = pd.to_datetime(df[col], errors="coerce")
    if d.notna().all():
        return df.assign(_order=d).sort_values("_order").drop(columns="_order")
    return df.sort_values(col)


def int_option(spec, key, default, lo, hi, label):
    v = spec.get(key, default)
    if v in (None, ""):
        v = default
    try:
        v = int(v)
    except (TypeError, ValueError):
        raise OESError(f"{label} must be a whole number.")
    if not lo <= v <= hi:
        raise OESError(f"{label} must be between {lo} and {hi}.")
    return v


def float_option(spec, key, default, label):
    v = spec.get(key, default)
    if v in (None, ""):
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        raise OESError(f"{label} must be a number.")
