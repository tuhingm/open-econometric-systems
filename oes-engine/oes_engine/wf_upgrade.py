"""Full paper chains for models that already had most of the steps.

Each upgraded model keeps its own estimator and tables. The wrapper here adds what was missing (descriptive
statistics and unit-root or panel pre-tests where the model had none), labels every table with its step
(pre-tests, specification, estimation, diagnostics, robustness) and adds a robustness step that re-runs the same
model under alternative specifications and subsamples and reports the key results side by side."""
import re
import warnings

import numpy as np
import pandas as pd

from . import wf_core as W
from .core import f, table, tests_table, time_order

STEP_RE = re.compile(r"^Step \d+, [^:]+: ")

# default rules: first match wins, unmatched tables are estimation (step 3)
RULES = [
    (r"unit-root|unit root|stationarity|descriptive|tests for time-varying volatility|tests for a threshold|linearity tests", 1),
    (r"lag order|lag selection|order selection|overall tightness|number of regimes|number of factors|posterior of the delay|"
     r"specification comparison|linearity: likelihood|information criteria", 2),
    (r"diagnostic|residual|convergence|^stability|kupiec|value at risk|first stage|heterogeneity|regime classification|"
     r"specification and|simulated critical", 4),
    (r"sensitivity|for comparison|compared|comparison|out-of-sample|hold-out|fit against the linear|without cross-sectional|"
     r"robustness", 5),
]


def _step_of(title, rules):
    t = STEP_RE.sub("", title).lower()
    for pat, s in rules:
        if re.search(pat, t):
            return s
    return 3


def _as_list(v):
    if v is None or v == "":
        return []
    return list(v) if isinstance(v, (list, tuple)) else [v]


# ---------- key results ----------

def _strip(title):
    return STEP_RE.sub("", title)


def summary_val(r, label):
    for s in r.get("summary", []):
        if s["label"] == label:
            return s["value"]
    return None


def table_val(r, prefix, row, col):
    for t in r.get("tables", []):
        if _strip(t["title"]).startswith(prefix):
            cols = t["columns"]
            j = cols.index(col) if isinstance(col, str) else col
            for rw in t["rows"]:
                if (isinstance(row, int) and t["rows"].index(rw) == row) or str(rw[0]) == str(row):
                    return rw[j]
    return None


def irf_vals(r, resp, shock, hs=(4, 12), names=None):
    """Values of the response of resp to a shock in shock at the given horizons, for each series in the chart."""
    charts = [c for c in r.get("charts", []) if c["title"].startswith(f"Response of {resp} to a shock in {shock}")]
    if not charts:
        charts = [c for c in r.get("charts", []) if c["title"].startswith("Response of")]
    if not charts:
        return []
    c = charts[0]
    out = []
    xs = [str(x) for x in c["x"]]
    for i, s in enumerate(c["series"][:3]):
        for h in hs:
            k = xs.index(str(h)) if str(h) in xs else (h if h < len(s["y"]) else None)
            lab = c["title"].split(" (")[0].replace("Response of ", "").replace(" to a shock in ", " to ")
            sn = names[i] if names and i < len(names) else s["name"]
            name = f"{lab}, h={h}" + (f" ({sn})" if len(c["series"]) > 1 else "")
            out.append((name, s["y"][k] if k is not None else None))
    return out


# ---------- variants ----------

def halves(df, spec, kind="time"):
    """First and second half of the sample by time (or two halves of the units for panels when kind='units')."""
    time, unit = spec.get("time"), spec.get("unit")
    if kind == "units" and unit:
        us = sorted(df[unit].astype(str).unique())
        a, b = us[0::2], us[1::2]
        return [(f"Half of the units ({len(a)})", df[df[unit].astype(str).isin(a)].reset_index(drop=True), spec),
                (f"Other half of the units ({len(b)})", df[df[unit].astype(str).isin(b)].reset_index(drop=True), spec)]
    if not time or time not in df:
        return []
    d = time_order(df, time)
    ts = list(dict.fromkeys(d[time].astype(str)))
    h = len(ts) // 2
    first, second = set(ts[:h]), set(ts[h:])
    return [(f"First half ({ts[0]} to {ts[h - 1]})", d[d[time].astype(str).isin(first)].reset_index(drop=True), spec),
            (f"Second half ({ts[h]} to {ts[-1]})", d[d[time].astype(str).isin(second)].reset_index(drop=True), spec)]


def break_split(df, spec, date):
    """The sample before and after an estimated break date."""
    time = spec.get("time")
    if not date or not time or time not in df:
        return []
    d = time_order(df, time).reset_index(drop=True)
    ts = list(d[time].astype(str))
    if str(date) not in ts:
        return []
    k = ts.index(str(date))
    return [(f"Before the break ({ts[0]} to {ts[k - 1]})", d.iloc[:k].reset_index(drop=True), spec),
            (f"From the break ({ts[k]} to {ts[-1]})", d.iloc[k:].reset_index(drop=True), spec)]


def alt(df, spec, label, **changes):
    s = dict(spec)
    s.update(changes)
    return (label, df, s)


def lags_pm(df, spec, key="lags", default=1, lo=1, noun="lag"):
    p = int(spec.get(key) or default)
    out = []
    if p - 1 >= lo:
        out.append(alt(df, spec, f"{p - 1} {noun}{'s' if p - 1 != 1 else ''}", **{key: p - 1}))
    out.append(alt(df, spec, f"{p + 1} {noun}s", **{key: p + 1}))
    return out


def fewer_draws(spec, n=500):
    s = dict(spec)
    for k, m in (("draws", n), ("burn", n // 2)):
        if k in s or k == "draws":
            s[k] = min(int(s.get(k) or m), m)
    return s


# ---------- pre-tests added where a model had none ----------

def ts_pretests(df, spec, names):
    time = spec.get("time")
    d = time_order(df, time) if time and time in df else df
    labels = list(d[time].astype(str)) if time and time in d else None
    names = [v for v in names if v in d and pd.api.types.is_numeric_dtype(d[v])]
    ur, _ = W.unit_root_table(d, names)
    return [W.descriptives(d, names, labels), ur]


def panel_pretests(df, spec, names):
    from . import _panel_tests as PT
    from .panel import _long_panel_tests
    unit, time = spec["unit"], spec["time"]
    d = df.copy()
    d["_u"] = d[unit].astype(str)
    d["_ti"] = pd.factorize(d[time].astype(str), sort=True)[0]
    names = [v for v in names if v in d and pd.api.types.is_numeric_dtype(d[v])]
    rows = []
    for v in names:
        wide = d.pivot_table(index="_ti", columns="_u", values=v).to_numpy(float)
        try:
            lv, df1 = PT._cips(wide, 1), PT._cips(np.diff(wide, axis=0), 1)
        except Exception:
            lv = df1 = None
        rows.append([v, lv["stat"] if lv else None, lv["p"] if lv else None, df1["stat"] if df1 else None, df1["p"] if df1 else None])
    out = [W.descriptives(d, names, None),
           table("Panel unit-root tests (Pesaran CIPS, intercept, 1 lag)", ["Variable", "CIPS level", "p-value", "CIPS first difference", "p-value"], rows,
                 "H0: every unit has a unit root. CIPS allows for cross-sectional dependence through cross-section averages. With short panels the p-values are approximate.")]
    y, x = spec.get("y"), _as_list(spec.get("x"))
    if y and x:
        try:
            out.append(tests_table(_long_panel_tests(d, unit, y, x), "Cross-sectional dependence and slope heterogeneity (pre-test)",
                                   "Pesaran CD on the residuals of unit-by-unit regressions and the Pesaran-Yamagata slope-homogeneity test."))
        except Exception:
            pass
    return out


# ---------- diagnostics added where a model had none ----------

def _num_series(df, spec, cols):
    time = spec.get("time")
    d = time_order(df, time) if time and time in df else df
    d = d[[c for c in cols]].apply(pd.to_numeric, errors="coerce").dropna()
    return d


def _stability_rows(e, X, label):
    from .core import test_row
    path, up, cross = W.cusum(e, X)
    return test_row(f"CUSUM of recursive residuals, {label}", float(np.max(np.abs(path) / up)), None,
                    "Largest |CUSUM| relative to the 5% boundary; above 1 means the coefficients are not stable" + (" (crossed)" if cross else " (not crossed)"))


def tar_diag(df, spec, base):
    """Residuals of the estimated threshold model: regime-by-regime OLS at the estimated delay and thresholds."""
    from . import diagnostics as D
    y, xs, p = spec["y"], _as_list(spec.get("x")), int(spec.get("ar_lags") or 1)
    qv = spec.get("threshold") or y
    delay = int(summary_val(base, "Delay") or spec.get("delay") or 1)
    thr = []
    for t in base["tables"]:
        if _strip(t["title"]).startswith("Estimated thresholds"):
            thr = sorted(float(rw[1]) for rw in t["rows"] if rw[1] is not None)
    d = _num_series(df, spec, list(dict.fromkeys([y] + xs + [qv])))
    yy, n = d[y].to_numpy(float), len(d)
    start = max(p, delay, int(spec.get("max_delay") or 0) if spec.get("search_delay") in ("yes", True) else 0)
    rows = np.arange(start, n)
    X = np.column_stack([np.ones(len(rows))] + [yy[rows - j] for j in range(1, p + 1)] + [d[c].to_numpy(float)[rows] for c in xs])
    Y, q = yy[rows], d[qv].to_numpy(float)[rows - delay]
    reg = np.searchsorted(thr, q, side="right") if thr else np.zeros(len(rows), int)
    e = np.zeros(len(rows))
    for g in np.unique(reg):
        m = reg == g
        b = np.linalg.lstsq(X[m], Y[m], rcond=None)[0]
        e[m] = Y[m] - X[m] @ b
    out = D.resid_tests(e[:, None], [y], title="Residual diagnostics of the threshold model")
    out["note"] = (out.get("note") or "") + f" Residuals from regime-by-regime OLS at delay {delay} and the estimated threshold(s)."
    return [out]


def coint_diag(df, spec, base):
    """Residual diagnostics and coefficient stability of the dynamic OLS regression (2 leads and 2 lags)."""
    from . import diagnostics as D
    y, xs = spec["y"], _as_list(spec.get("x"))
    d = _num_series(df, spec, [y] + xs)
    Y, Xl = d[y].to_numpy(float), d[xs].to_numpy(float)
    dX = np.diff(Xl, axis=0)
    k, n = 2, len(Y)
    rows = np.arange(k + 1, n - k)
    lead_lag = [dX[rows - 1 + j] for j in range(-k, k + 1)]
    X = np.column_stack([np.ones(len(rows)), Xl[rows]] + lead_lag)
    e = Y[rows] - X @ np.linalg.lstsq(X, Y[rows], rcond=None)[0]
    tab = D.resid_tests(e[:, None], [y], title="Residual diagnostics of the dynamic OLS regression")
    Xs = np.column_stack([np.ones(len(rows)), Xl[rows]])
    tab["rows"].append(_stability_rows(Y[rows] - Xs @ np.linalg.lstsq(Xs, Y[rows], rcond=None)[0], Xs, "static long-run regression"))
    tab["note"] = (tab.get("note") or "") + (" Serial correlation in DOLS residuals is expected and is why the DOLS standard errors are HAC."
                                             " A CUSUM crossing points to a break in the long-run relation, which the Gregory-Hansen test allows for.")
    return [tab]


# ---------- the wrapper ----------

def _run(fn, df, spec):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = fn(df.copy(), dict(spec))
        if isinstance(r, dict) and r.get("error"):
            return None, r["error"]
        return r, None
    except Exception as e:                                     # a variant that cannot be estimated is reported, not fatal
        return None, str(e).split("\n")[0][:120]


def robustness_table(fn, df, spec, base, key, variants, note):
    base_keys = key(base, spec)
    cols = [k for k, _ in base_keys]
    rows = [["Baseline", base.get("nobs")] + [v for _, v in base_keys] + [""]]
    for lab, dv, sv in variants:
        r, err = _run(fn, dv, sv)
        if r is None:
            rows.append([lab, len(dv)] + [None] * len(cols) + [f"not estimated: {err}"])
            continue
        got = key(r, spec)                                       # results named as in the baseline
        kv = dict(got)
        vals = [kv.get(c) for c in cols]
        if all(v is None for v in vals) and len(got) == len(cols):   # labels that carry a variant's own value (a cutoff, an option): match by position
            vals = [v for _, v in got]
        rows.append([lab, r.get("nobs")] + vals + [""])
    return table("Robustness of the main results", ["Specification", "Observations"] + cols + ["Note"], rows, note)


def _add_only(fn, df, spec, base, cfg):
    """Keep the model's own tables exactly as they are (titles, positions and numbers) and add the missing steps after
    them, each labelled with its step: pre-tests, diagnostics and robustness."""
    import inspect
    pre, diag = [], []
    if cfg.get("pre"):
        try:
            pre = cfg["pre"](df, spec)
        except Exception:
            pre = []
    if cfg.get("diag"):
        try:
            diag = cfg["diag"](df, spec, base)
        except Exception:
            diag = []
    vf = cfg["variants"]
    variants = vf(df, spec, base) if len(inspect.signature(vf).parameters) > 2 else vf(df, spec)
    rb = robustness_table(fn, df, spec, base, cfg["key"], variants, cfg.get("note", "Each row re-estimates the model with one change."))
    out = dict(base)
    out["tables"] = list(base["tables"]) + [W.step(1, dict(t)) for t in pre] + [W.step(4, dict(t)) for t in diag] + [W.step(5, rb)]
    out["notes"] = list(base.get("notes", [])) + [
        "Added for a full paper chain, after the model's own tables (which are unchanged): step 1 pre-tests, step 4 diagnostics and step 5 robustness."]
    return out


def wrap(mid, fn, cfg):
    rules = cfg.get("rules", []) + RULES

    def run(df, spec):
        base = fn(df, spec)
        if not isinstance(base, dict) or base.get("error"):
            return base
        if cfg.get("add_only"):
            return _add_only(fn, df, spec, base, cfg)
        tabs = []
        if cfg.get("pre"):
            try:
                tabs += [(1, t) for t in cfg["pre"](df, spec)]
            except Exception:
                pass
        tabs += [(_step_of(t["title"], rules), t) for t in base["tables"]]
        if cfg.get("diag"):
            try:
                tabs += [(4, t) for t in cfg["diag"](df, spec, base)]
            except Exception:
                pass
        import inspect
        vf = cfg["variants"]
        variants = vf(df, spec, base) if len(inspect.signature(vf).parameters) > 2 else vf(df, spec)
        rb = robustness_table(fn, df, spec, base, cfg["key"], variants, cfg.get("note", "Each row re-estimates the model with one change."))
        tabs.append((5, rb))
        tabs.sort(key=lambda st: st[0])                         # stable: keeps the model's own order within a step
        out = []
        for s, t in tabs:
            t = dict(t)
            if not t["title"].startswith("Step "):
                W.step(s, t)
            out.append(t)
        base = dict(base)
        base["tables"] = out
        base["notes"] = list(base.get("notes", [])) + [
            "The output follows the chain a paper reports: step 1 pre-tests, step 2 specification, step 3 estimation, step 4 diagnostics and step 5 robustness."]
        return base

    run.__name__ = getattr(fn, "__name__", mid)
    run.__module__ = __name__
    run.__doc__ = fn.__doc__
    run.wrapped = fn
    return run


# ---------- per-model configuration ----------

def _vars(spec):
    return _as_list(spec.get("vars"))


def _var_key(spec):
    v = _vars(spec)
    return (v[-1], v[0]) if v else (None, None)


def _bayes_var_variants(df, spec, tight=True, reorder=True):
    s = fewer_draws(spec)
    out = lags_pm(df, s)
    if tight:
        lam = float(spec.get("lambda1") or 0.1)
        out.append(alt(df, s, f"Looser prior (lambda1 = {f(lam * 2, 3)})", lambda1=lam * 2))
        out.append(alt(df, s, f"Tighter prior (lambda1 = {f(lam / 2, 3)})", lambda1=lam / 2))
    v = _vars(spec)
    if reorder and len(v) > 1:
        ch = {"vars": v[::-1]}
        for k in ("ss_mean", "ss_sd"):                         # steady-state priors are listed in the order of the variables
            if spec.get(k):
                ch[k] = ", ".join([x.strip() for x in str(spec[k]).split(",")][::-1])
        out.append(alt(df, s, "Reversed variable order", **ch))
    out += [(lab, d, s) for lab, d, _ in halves(df, spec)]
    return out


def _irf_key(resp_shock):
    def key(r, spec):
        resp, shock = resp_shock(spec)
        return irf_vals(r, resp, shock)
    return key


def _ms_key(r, spec):
    out = []
    for t in r.get("tables", []):
        if _strip(t["title"]).startswith("Parameter estimates"):
            for rw in [rw for rw in t["rows"] if not str(rw[0]).startswith("p[")][:4]:
                out.append((str(rw[0]), rw[1]))
            break
        if _strip(t["title"]).startswith("Implied regime means"):
            for rw in t["rows"][:2]:
                for j, c in enumerate(t["columns"][1:3], 1):
                    out.append((f"{rw[0]}: {c}", rw[j]))
            break
    for t in r.get("tables", []):
        if _strip(t["title"]).startswith("Transition probabilities"):
            for i, rw in enumerate(t["rows"][:2]):
                out.append((f"P(stay in regime {i})", rw[i + 1] if len(rw) > i + 1 else None))
            break
    return out


def _coef_key(prefix, names_of, col=1):
    def key(r, spec):
        return [(f"{prefix.split(':')[0][:30]}: {n}", table_val(r, prefix, n, col)) for n in names_of(spec)]
    return key


def _sum_key(labels):
    def key(r, spec):
        return [(lab, summary_val(r, lab)) for lab in labels]
    return key


def _combine(*keys):
    def key(r, spec):
        out = []
        for k in keys:
            out += k(r, spec)
        return out
    return key


CONFIG = {
    "bvar": dict(variants=_bayes_var_variants, key=_irf_key(_var_key),
                 note="Responses (posterior median) of the last variable to a shock in the first. Each row changes one choice; variants use fewer draws."),
    "mabvar": dict(variants=lambda df, s: _bayes_var_variants(df, s) + [alt(df, fewer_draws(s), "Wider steady-state prior (s.d. doubled)",
                                                                             ss_sd=", ".join(str(2 * float(v)) for v in str(s.get("ss_sd") or "").split(",") if v.strip()))] if s.get("ss_sd") else _bayes_var_variants(df, s),
                   key=_combine(lambda r, s: [(lab, summary_val(r, lab)) for lab in [x["label"] for x in r["summary"] if x["label"].startswith("Steady state")]],
                                _irf_key(_var_key)),
                   note="Posterior steady states and the response of the last variable to a shock in the first, at horizons 4 and 12."),
    "favar": dict(variants=lambda df, s: lags_pm(df, fewer_draws(s), "lags", 2) + lags_pm(df, fewer_draws(s), "factors", 2, noun="factor")
                  + [alt(df, fewer_draws(s), "Minnesota prior", prior="minnesota")] + [(l, d, fewer_draws(s)) for l, d, _ in halves(df, s)],
                  key=_irf_key(lambda s: (_as_list(s.get("y"))[0], _as_list(s.get("y"))[-1])),
                  note="Response of the first VAR variable to a shock in the last (the policy variable), posterior median."),
    "tvar": dict(variants=lambda df, s: lags_pm(df, fewer_draws(s)) + [alt(df, fewer_draws(s), "Trimming 10%", trim=0.10), alt(df, fewer_draws(s), "Trimming 25%", trim=0.25)]
                 + [(l, d, fewer_draws(s)) for l, d, _ in halves(df, s)],
                 key=_combine(_sum_key(["Threshold", "Delay", "High-regime share"]), _irf_key(_var_key)),
                 note="Threshold, delay and regime responses (posterior median) of the last variable to a shock in the first."),
    "svvar": dict(variants=lambda df, s: _bayes_var_variants(df, s, tight=True, reorder=False),
                  key=_combine(lambda r, s: [(x["label"], x["value"]) for x in r["summary"] if x["label"].startswith("Last volatility")],
                               lambda r, s: irf_vals(r, _vars(s)[0], _vars(s)[-1], names=["calm date", "volatile date", "last date"])),
                  note="Volatility at the end of the sample and the response of the first variable to a shock in the last (the policy shock) at the calm, volatile and last dates of each run. The structural shocks are recursive, so the order is part of the identification and is not varied."),
    "tvpvar": dict(variants=lambda df, s: [alt(df, fewer_draws(s, 150), "Slower drift (kQ = 0.005)", kQ=0.005), alt(df, fewer_draws(s, 150), "Faster drift (kQ = 0.02)", kQ=0.02),
                                         alt(df, fewer_draws(s, 150), "1 lag", lags=1)],
                   key=lambda r, s: [(f"{rw[0]}, {rw[1]}: change", rw[4]) for t in r["tables"] if _strip(t["title"]).startswith("Coefficients at the start")
                                     for rw in t["rows"] if str(rw[1]).startswith("L1." + str(rw[0]))][:3],
                   note="Change of each equation's own first lag between the start and the end of the sample (posterior mean). Variants use fewer draws."),
    "mfbvar": dict(variants=lambda df, s: lags_pm(df, fewer_draws(s, 150), "lags", 5, 2)[:1] + [alt(df, fewer_draws(s, 150), "Looser prior (lambda1 = 0.4)", lambda1=0.4),
                                                                                             alt(df, fewer_draws(s, 150), "Tighter prior (lambda1 = 0.1)", lambda1=0.1)],
                   key=_irf_key(lambda s: (_as_list(s.get("quarterly"))[0], _as_list(s.get("quarterly"))[0])),
                   note="Response of the quarterly variable to its own shock at horizons 4 and 12 months. Variants use fewer draws."),
    "pvar": dict(variants=lambda df, s: lags_pm(df, fewer_draws(s)) + [alt(df, fewer_draws(s), lab, estimator=e) for e, lab in
                                                                       (("pooled", "Bayesian pooled estimator"), ("zh", "Zellner-Hong random effects"), ("hierarchical", "Hierarchical estimator")) if e != s.get("estimator")]
                 + [(l, d, fewer_draws(s)) for l, d, _ in halves(df, s, "units")],
                 key=_irf_key(_var_key),
                 note="Response of the last variable to a shock in the first, median over units or draws."),
    "ms_reg": dict(variants=lambda df, s: [alt(df, s, "Switching variance " + ("on" if s.get("switching_variance", "yes") == "no" else "off"),
                                               switching_variance="yes" if s.get("switching_variance", "yes") == "no" else "no")]
                   + ([alt(df, s, "Constant coefficients on x", switching_exog="no")] if s.get("x") else []) + halves(df, s),
                   key=_ms_key, note="Regime parameters and the probability of staying in each regime. Regime labels can swap between rows."),
    "ms_ar": dict(variants=lambda df, s: lags_pm(df, s, "order", 4, noun="autoregressive lag") + [alt(df, s, "Switching variance on", switching_variance="yes")] + halves(df, s),
                  key=_ms_key, note="Regime parameters and the probability of staying in each regime. Regime labels can swap between rows."),
    "msvar": dict(variants=lambda df, s: lags_pm(df, s) + [alt(df, s, f"{sw} specification", switching=sw) for sw in ("MSI", "MSIH") if sw != s.get("switching", "MSIH")] + halves(df, s),
                  key=_combine(_ms_key), note="Implied regime means and the probability of staying in each regime. Regime labels can swap between rows."),
    "mspvar": dict(variants=lambda df, s: lags_pm(df, s) + [alt(df, s, f"{sw} specification", switching=sw) for sw in ("MSI", "MSIH") if sw != s.get("switching", "MSIH")]
                   + [alt(df, s, "No demeaning", demean="no" if s.get("demean", "yes") == "yes" else "yes")] + halves(df, s, "units"),
                   key=_ms_key, note="Implied regime means and the probability of staying in each regime. Regime labels can swap between rows."),
    "arima": dict(variants=lambda df, s: [alt(df, s, "Integration order 1", d="1") if str(s.get("d", "auto")) != "1" else alt(df, s, "Integration order 0", d="0"),
                                          alt(df, s, "Smaller search (p, q up to 1)", max_p=1, max_q=1),
                                          alt(df, s, "Longer hold-out", holdout=int(s.get("holdout") or 12) * 2)] + halves(df, s),
                  key=_sum_key(["Selected p", "Selected d", "Selected q", "Hold-out RMSE ratio vs random walk"]),
                  note="The selected orders and the forecast accuracy relative to a random walk."),
    "garch": dict(variants=lambda df, s, b: [alt(df, s, m, model=m) for m in ("GARCH, t", "GJR, t", "EGARCH, t") if m != summary_val(b, "Selected model (BIC)")]
                  + [(lab, d, dict(s, model=summary_val(b, "Selected model (BIC)") or "GARCH, t")) for lab, d, _ in halves(df, s)],
                  key=_sum_key(["Selected model (BIC)", "Persistence", "Log-likelihood"]),
                  pre=lambda df, s: ts_pretests(df, s, [s["y"]])[:1],
                  note="The model and the persistence of volatility. The subsample rows keep the baseline model."),
    "cointegration": dict(diag=coint_diag, rules=[(r"engle-granger|johansen|gregory-hansen", 3)], variants=lambda df, s, b: halves(df, s) + break_split(df, s, summary_val(b, "Break date (C/S)")),
                          key=_combine(_sum_key(["Engle-Granger p", "Break date (C/S)", "Rejects at 5% (C/S)"]),
                                       lambda r, s: [(f"DOLS slope: {n}", next((rw[2] for t in r["tables"] if _strip(t["title"]).startswith("Dynamic OLS")
                                                                                  for rw in t["rows"] if rw[1] == n), None)) for n in _as_list(s.get("x"))]),
                          note="Cointegration tests and the full-sample dynamic OLS slope, on halves of the sample and before and after the Gregory-Hansen break date."),
    "str": dict(variants=lambda df, s: [alt(df, s, f"Delay {k}", delay=k) for k in (1, 2, 4) if k != int(s.get("delay") or 1)]
                + [alt(df, s, "Exponential form", form="exponential") if s.get("form") != "exponential" else alt(df, s, "Logistic form", form="logistic"),
                   alt(df, s, "Trimming 15th to 85th", trim="0.15")] + halves(df, s),
                key=_sum_key(["Transition function", "Linearity p", "gamma", "c"]),
                pre=lambda df, s: ts_pretests(df, s, [s["y"]] + _as_list(s.get("x")) + _as_list(s.get("transition"))),
                note="The transition function, the linearity test and the speed and location of the transition."),
    "tar": dict(diag=tar_diag, variants=lambda df, s: lags_pm(df, s, "ar_lags", 1, noun="autoregressive lag") + [alt(df, s, "Trimming 10%", trim="0.10"), alt(df, s, "Trimming 25%", trim="0.25"),
                                                                     alt(df, s, "One threshold at most", max_thresholds="1")] + halves(df, s),
                key=_combine(_sum_key(["Delay", "Sup-F against linearity", "Bootstrap p (linearity)", "Thresholds found"]),
                             lambda r, s: [("First threshold", table_val(r, "Estimated thresholds", 0, 1))]),
                pre=lambda df, s: ts_pretests(df, s, [s["y"]] + _as_list(s.get("x"))),
                note="The linearity test and the estimated threshold."),
    "iv_gmm": dict(variants=lambda df, s: [alt(df, s, "2SLS" if s.get("method") == "gmm" else "Two-step GMM", method="2sls" if s.get("method") == "gmm" else "gmm"),
                                           alt(df, s, "Robust (not HAC) covariance", cov="robust")]
                   + ([alt(df, s, "Fewer instruments (last two dropped)", instruments=_as_list(s["instruments"])[:-2])] if len(_as_list(s.get("instruments"))) > len(_as_list(s.get("endog"))) + 2 else [])
                   + halves(df, s),
                   key=lambda r, s: [(f"Coefficient: {n}", (r["tables"][0]["rows"][[str(x[0]) for x in r["tables"][0]["rows"]].index(n)][1]
                                                           if n in [str(x[0]) for x in r["tables"][0]["rows"]] else None)) for n in _as_list(s.get("endog"))]
                   + [("Min first-stage F", summary_val(r, "Min first-stage F"))],
                   pre=lambda df, s: ts_pretests(df, s, [s["y"]] + _as_list(s.get("endog")) + _as_list(s.get("exog"))),
                   note="Coefficients on the endogenous regressors and instrument strength."),
    "pcoint": dict(rules=[(r"residual-based tests|simulated critical", 3), (r"cross-sectional dependence and robustness", 4)], variants=lambda df, s: halves(df, s, "units") + ([alt(df, s, f"Without {xx}", x=[v for v in _as_list(s['x']) if v != xx]) for xx in _as_list(s["x"])][:2]
                                                                    if len(_as_list(s.get("x"))) > 1 else []),
                   key=_combine(_sum_key(["Kao p", "Group ADF", "Westerlund Gt p"]),
                                lambda r, s: [(f"Long run: {n}", table_val(r, "Long-run coefficients", n, 1)) for n in _as_list(s.get("x"))]),
                   note="Cointegration tests and long-run coefficients on two halves of the units and with one regressor left out."),
    "amg": dict(variants=lambda df, s: [alt(df, s, "Common process imposed with a unit coefficient" if s.get("cdp", "regressor") == "regressor" else "Common process as a regressor",
                                            cdp="imposed" if s.get("cdp", "regressor") == "regressor" else "regressor"),
                                        alt(df, s, "With unit trends" if s.get("trend", "no") == "no" else "Without unit trends", trend="yes" if s.get("trend", "no") == "no" else "no")]
                + halves(df, s, "units") + halves(df, s),
                key=lambda r, s: [(f"AMG: {n}", table_val(r, "Augmented mean group", n, 1)) for n in _as_list(s.get("x"))],
                pre=lambda df, s: panel_pretests(df, s, [s["y"]] + _as_list(s.get("x"))),
                note="AMG coefficients under each change."),
    "csardl": dict(variants=lambda df, s: [alt(df, s, f"{k} lag(s) of the cross-section averages", pt=k) for k in (0, 2) if str(k) != str(s.get("pt", ""))]
                   + halves(df, s, "units"),
                   key=lambda r, s: [(f"Long run: {n}", table_val(r, "CS-ARDL", n, 1)) for n in _as_list(s.get("x"))]
                   + [("Speed of adjustment", table_val(r, "Speed of adjustment", 0, 1))],
                   pre=lambda df, s: panel_pretests(df, s, [s["y"]] + _as_list(s.get("x"))),
                   note="Mean-group long-run coefficients and the speed of adjustment under each change. Halves of the time span are too short for unit-by-unit ARDL regressions, so the sample is split by units."),
}


for _cfg in CONFIG.values():                                     # the owner's rule: keep each model's own tables, add the missing steps
    _cfg["add_only"] = True
