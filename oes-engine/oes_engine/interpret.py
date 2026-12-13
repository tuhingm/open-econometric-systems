"""Plain-language reading of a result: a model header and an interpretation list, added to every model's output.

    header          [{"label", "value"}]             what was estimated, on which sample, with which settings
    interpretation  [{"kind", "text"}]                kind: "key" (main finding), "warn" (a check failed),
                                                     "ok" (a check passed), "info" (a test verdict), "next" (what to do)

It works from the common result format (core.py) alone, so it covers every model without model-specific code:
estimate tables (a name column, an estimate column and a p-value column) are read for sign and significance, and
test tables ("Test", "Statistic", "p-value", "Detail" with "H0: ...") are read against their null hypothesis. A table
of rules below says, for the null hypotheses that recur across the models, whether rejecting it is a problem and
what to do about it. Unknown tests still get a verdict worded from their own null hypothesis.
"""
import math
import re

import pandas as pd

ALPHA = 0.05
MAX_LIST = 6
INTERCEPTS = {"const", "constant", "intercept", "(intercept)", "_cons", "cons"}

# ---------------------------------------------------------------------------------------------------------------
# Null hypotheses that recur across the models.  pattern: regex on the H0 text (lower case).
# bad: "reject" if rejecting H0 is a problem, "accept" if failing to reject is a problem, None if neither (a choice).
# rej / acc: what it means when H0 is rejected / not rejected.
RULES = [
    (r"normal", "reject",
     "the residuals are not normally distributed",
     "normality is not rejected",
     "Point estimates are unaffected; in small samples, prefer robust or bootstrap inference, and look for outliers."),
    (r"no (residual |first-order |second-order )?(serial |auto)correlation|no autocorrelation", "reject",
     "the residuals are serially correlated",
     "no evidence of serial correlation",
     "Use HAC (Newey-West) or clustered standard errors, add lags of the dependent variable, or check the dynamic specification."),
    (r"conditional heteroskedasticity|no arch", "reject",
     "the residual variance changes over time (ARCH effects)",
     "no ARCH effects",
     "Use robust standard errors; if volatility itself matters, model it with GARCH."),
    (r"constant variance|homoskedastic|equal variances|error variance is the same", "reject",
     "the error variance is not constant (heteroskedasticity)",
     "the variance looks constant",
     "Report heteroskedasticity-robust (HC) or clustered standard errors."),
    (r"functional form|regression function is linear|link function is correctly|link and the index|effect of .* is linear", "reject",
     "the functional form looks misspecified",
     "no evidence against the functional form",
     "Try logs, squares or interactions of the regressors, or a nonlinear model."),
    (r"cross-sectional (dependence|independence)|no contemporaneous correlation", "reject",
     "the units' errors are correlated with one another (cross-sectional dependence)",
     "no evidence of cross-sectional dependence",
     "Use Driscoll-Kraay or panel-corrected standard errors, time effects, or a CCE / interactive-effects estimator."),
    (r"instruments? (are |is )?valid|all instruments are valid", "reject",
     "the over-identifying restrictions are rejected: at least one instrument looks invalid",
     "the over-identifying restrictions are not rejected",
     "Re-examine the exclusion restrictions; drop doubtful instruments and compare the estimates."),
    (r"regressors are exogenous|treatment exogenous", None,
     "the regressor(s) are endogenous, so instrumenting is warranted",
     "exogeneity is not rejected: OLS would be consistent and more efficient",
     None),
    (r"parallel pre-trends", "reject",
     "the pre-treatment trends differ, which undermines the parallel-trends assumption",
     "pre-trends are parallel, supporting the identifying assumption",
     "Inspect the event-study leads; consider unit-specific trends, a matched sample or synthetic control."),
    (r"no manipulation", "reject",
     "units appear to bunch at the cutoff (possible manipulation of the running variable)",
     "no evidence of manipulation at the cutoff",
     "Consider a donut RD that drops observations nearest the cutoff."),
    (r"equal covariate means", "reject",
     "the groups are imbalanced on covariates",
     "covariates are balanced",
     "Adjust for covariates or use matching / weighting and recheck balance."),
    (r"homogeneous slopes|parallel slopes|same at every cut-point|long-run homogeneity", "reject",
     "the slopes differ across units or categories",
     "slope homogeneity is not rejected",
     "Use an estimator that allows heterogeneous slopes (mean group, CCE-MG) or a generalised / partial model."),
    (r"no unit effects|all unit intercepts equal|pooled model is adequate|pooled ols is fine", None,
     "unit effects matter, so pooled OLS is inadequate (prefer fixed or random effects)",
     "unit effects are not significant, so pooled OLS is acceptable",
     None),
    (r"sigma_u = 0", None,
     "there is a significant random unit effect (prefer random effects to pooled OLS)",
     "no significant random unit effect (pooled OLS is acceptable)",
     None),
    (r"re consistent|uncorrelated with the regressors|unit means irrelevant", None,
     "the unit effects are correlated with the regressors: random effects is inconsistent, use fixed effects",
     "random effects is not rejected and is more efficient than fixed effects",
     None),
    (r"dfe consistent", None,
     "dynamic fixed effects is rejected in favour of the heterogeneous estimator",
     "dynamic fixed effects is not rejected",
     None),
    (r"does not granger-cause", None,
     None, None, None),   # worded from the H0 itself
    (r"all units have a unit root|unit root", "accept",
     "the unit-root null is rejected: the series look stationary",
     "a unit root cannot be rejected: the series may be non-stationary",
     "Difference the data, or use a cointegration framework (ARDL, VECM, panel cointegration) for the levels."),
    (r"all slope coefficients are zero|slopes are all zero|no better than a constant|no better than the category", "accept",
     "the regressors are jointly significant",
     "the regressors are not jointly significant: the model explains little",
     "Reconsider the choice of explanatory variables."),
    (r"same (long|short)-run effect", None,
     "the effect is asymmetric (increases and decreases have different effects)",
     "no evidence of asymmetry",
     None),
    (r"no jump", None,
     "there is a significant jump",
     "no significant jump",
     None),
    (r"variance = mean|equidispersion", "reject",
     "the data are overdispersed relative to Poisson",
     "equidispersion is not rejected",
     "Use a negative binomial model or robust (quasi-Poisson) standard errors."),
    (r"no selection bias|rho = 0", None,
     "sample selection is significant, so the correction matters",
     "no significant selection bias",
     None),
    (r"no spatial", "reject",
     "there is spatial dependence",
     "no evidence of spatial dependence",
     "Use a spatial model (SAR, SEM or SDM)."),
    (r"factors price the assets", "reject",
     "the factors do not fully price the assets (the alphas are jointly non-zero)",
     "the alphas are jointly zero: the factors price the assets",
     None),
    (r"predicted and observed frequencies agree|reproduces the covariance matrix|reproduce the correlations", "reject",
     "the model does not fit the data well",
     "the model fits adequately",
     None),
    (r"identity", "accept",
     "the variables are correlated enough to summarise",
     "the correlation matrix is close to the identity: little common structure to summarise",
     None),
]

MEANING_WORDS = {"Coef.", "Estimate", "Coefficient", "Effect", "Response", "dy/dx", "dE[y]/dx", "dPr/dx", "dE/dx",
                 "coef (log HR)", "coef", "Coefficient (log time)", "Mean difference", "Difference"}


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _fmt(v):
    if not _num(v):
        return str(v)
    a = abs(v)
    if a == 0:
        return "0"
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 1:
        return f"{v:.3g}" if a < 100 else f"{v:.1f}"
    return f"{v:.3g}"


def _p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _stars(p):
    return "1%" if p < 0.01 else "5%" if p < 0.05 else "10%" if p < 0.10 else None


def _join(items):
    items = list(items)
    if len(items) > MAX_LIST:
        return ", ".join(items[:MAX_LIST]) + f" and {len(items) - MAX_LIST} more"
    return ", ".join(items[:-1]) + (" and " if len(items) > 1 else "") + items[-1] if items else ""


def _pcol(cols):
    for i, c in enumerate(cols):
        if c == "p-value" or c.lower() in ("p-value", "boot. p-value", "adjusted p-value", "bootstrap p-value", "monte carlo p-value", "dm p-value"):
            return i
    for i, c in enumerate(cols):
        if "p-value" in c.lower():
            return i
    return None


# ---------------------------------------------------------------------------------------------------------------
def _estimates(t):
    """Main-finding lines from a table of estimates with p-values."""
    cols, rows = t["columns"], t["rows"]
    pc = _pcol(cols)
    if pc is None or len(cols) < 3 or not rows:
        return []
    ec = next((i for i, c in enumerate(cols) if c in MEANING_WORDS), None)
    if ec is None:
        ec = 1
        if not any(k in cols[1].lower() for k in ("coef", "estimate", "effect", "response", "d", "value")):
            return []
    if cols[0] in ("Test", "Null hypothesis", "Statistic", "Item", "Source", "Measure", "Pair", "Model"):
        return []
    sig = {"positive": [], "negative": []}
    insig = []
    for r in rows:
        name, b, p = r[0], r[ec] if ec < len(r) else None, r[pc] if pc < len(r) else None
        if not (_num(b) and _num(p)) or str(name).strip().lower() in INTERCEPTS:
            continue
        label = str(name)
        if p < ALPHA:
            sig["positive" if b > 0 else "negative"].append(f"{label} ({_fmt(b)}, {_p(p)})")
        else:
            insig.append(label)
    if not (sig["positive"] or sig["negative"] or insig):
        return []
    out = []
    head = t["title"]
    if len(rows) == 1 and (sig["positive"] or sig["negative"]):
        r = rows[0]
        b, p = r[ec], r[pc]
        out.append(("key", f"{head}: {r[0]} is {_fmt(b)} and statistically significant at the {_stars(p)} level ({_p(p)})."))
        return out
    if len(rows) == 1:
        r = rows[0]
        out.append(("key", f"{head}: {r[0]} is {_fmt(r[ec])} but not statistically different from zero ({_p(r[pc])})."))
        return out
    parts = []
    if sig["positive"]:
        parts.append("significant positive: " + _join(sig["positive"]))
    if sig["negative"]:
        parts.append("significant negative: " + _join(sig["negative"]))
    if insig:
        parts.append("not significant at 5%: " + _join(insig))
    out.append(("key", f"{head}. " + "; ".join(parts) + "."))
    return out


def _rule(h0):
    h = h0.lower()
    for pat, bad, rej, acc, act in RULES:
        if re.search(pat, h):
            return bad, rej, acc, act
    return None


def _tests(t, actions):
    cols, rows = t["columns"], t["rows"]
    pc = _pcol(cols)
    out = []
    if pc is None:
        return out
    dc = next((i for i, c in enumerate(cols) if c in ("Detail", "Hypotheses", "H0", "Note")), None)
    for r in rows:
        name, p = str(r[0]), r[pc] if pc < len(r) else None
        detail = str(r[dc]) if dc is not None and dc < len(r) and r[dc] is not None else ""
        m = re.search(r"H0:\s*([^;]+)", detail)
        h0 = m.group(1).strip().rstrip(".") if m else (name if cols[0] == "Null hypothesis" else "")
        if not _num(p):
            continue
        reject = p < ALPHA
        rule = _rule(h0) if h0 else None
        if rule:
            bad, rej, acc, act = rule
            meaning = (rej if reject else acc) or (f"reject H0 ({h0})" if reject else f"cannot reject H0 ({h0})")
            problem = (bad == "reject" and reject) or (bad == "accept" and not reject)
            kind = "warn" if problem else ("ok" if bad else "info")
            out.append((kind, f"{name} ({_p(p)}): {meaning}."))
            if problem and act and act not in actions:
                actions.append(act)
        elif h0:
            out.append(("info", f"{name} ({_p(p)}): " + (f"H0 ({h0}) is rejected at 5%." if reject else f"H0 ({h0}) is not rejected at 5%.")))
        elif cols[0] in ("Test", "Null hypothesis"):
            out.append(("info", f"{name}: {_p(p)}, " + ("significant at 5%." if reject else "not significant at 5%.")))
    return out


def _special(result, actions):
    out = []
    for t in result.get("tables", []):
        cols = t["columns"]
        for r in t["rows"]:
            if r and str(r[0]).startswith("Durbin-Watson") and len(r) > 1 and _num(r[1]):
                dw = r[1]
                if dw < 1.5 or dw > 2.5:
                    out.append(("warn", f"Durbin-Watson = {dw:.2f}, far from 2: the residuals are {'positively' if dw < 2 else 'negatively'} autocorrelated."))
                    a = "Use HAC (Newey-West) or clustered standard errors, add lags of the dependent variable, or check the dynamic specification."
                    if a not in actions:
                        actions.append(a)
                else:
                    out.append(("ok", f"Durbin-Watson = {dw:.2f}, close to 2: little first-order autocorrelation."))
        if cols[:2] == ["Variable", "VIF"]:
            high = [f"{r[0]} ({_fmt(r[1])})" for r in t["rows"] if _num(r[1]) and r[1] > 10]
            if high:
                out.append(("warn", "Strong multicollinearity (VIF > 10): " + _join(high) + "."))
                actions.append("Multicollinearity inflates the standard errors: drop or combine highly correlated regressors, or use ridge / LASSO.")
            else:
                mx = max((r[1] for r in t["rows"] if _num(r[1])), default=None)
                if mx is not None:
                    out.append(("ok", f"No serious multicollinearity (largest VIF {_fmt(mx)})."))
    return out


def _fit(result):
    out = []
    s = {x["label"]: x["value"] for x in result.get("summary", [])}
    for lab in ("Adj. R-squared", "R-squared", "Within R-squared", "Test R-squared", "Pseudo R-squared", "McFadden R-squared"):
        v = s.get(lab)
        if _num(v):
            word = "very low" if v < 0.1 else "modest" if v < 0.3 else "moderate" if v < 0.6 else "high"
            extra = " Low explanatory power is common with micro or differenced data and does not by itself bias the estimates." if v < 0.1 else ""
            out.append(("info", f"{lab} = {v:.3f}: the model explains a {word} share of the variation ({v * 100:.1f}%).{extra}"))
            break
    n = result.get("nobs")
    if _num(n) and 0 < n < 30:
        out.append(("warn", f"Only {int(n)} observations: asymptotic tests may be unreliable; treat p-values with caution."))
    return out


# ---------------------------------------------------------------------------------------------------------------
def _label(field, value):
    if field.get("type") == "select":
        for o in field.get("options", []):
            if str(o[0]) == str(value):
                return o[1]
    if isinstance(value, list):
        return ", ".join(map(str, value))
    return str(value)


def header(model, spec, df, result):
    """What was estimated: model, data sample and every setting the user chose."""
    h = [{"label": "Model", "value": model["name"]}, {"label": "Group", "value": model["group"]}]
    for k, lab in (("y", "Dependent variable"), ("outcome", "Outcome"), ("treat", "Treatment"), ("unit", "Unit identifier"), ("time", "Time variable")):
        v = spec.get(k)
        if isinstance(v, str) and v and (df is None or v in df.columns):
            h.append({"label": lab, "value": v})
    n = result.get("nobs")
    if _num(n):
        h.append({"label": "Observations used", "value": f"{int(n):,}"})
    t = spec.get("time")
    if df is not None and isinstance(t, str) and t in df.columns:
        used = [c for c in _spec_cols(spec) if c in df.columns]
        d = df.dropna(subset=used) if used else df
        if len(d):
            v = d[t]
            try:
                lo, hi = v.min(), v.max()
            except TypeError:
                lo, hi = v.iloc[0], v.iloc[-1]
            h.append({"label": "Sample", "value": f"{lo} to {hi}"})
    if df is not None and isinstance(spec.get("unit"), str) and spec["unit"] in df.columns:
        h.append({"label": "Units in data", "value": f"{df[spec['unit']].nunique():,}"})
    skip = {"y", "outcome", "treat", "unit", "time"}
    for f in model.get("fields", []):
        k = f["key"]
        if k in skip:
            continue
        v = spec.get(k, f.get("default"))
        if v in (None, "", []):
            continue
        h.append({"label": f["label"], "value": _label(f, v)})
    return h


def _spec_cols(spec):
    out = []
    for v in spec.values():
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, list):
            out += [x for x in v if isinstance(x, str)]
    return out


def interpret(model, spec, df, result):
    items, actions = [], []
    # main findings: the first two estimate tables
    n_est = 0
    for t in result.get("tables", []):
        if n_est >= 2:
            break
        e = _estimates(t)
        if e:
            items += e
            n_est += 1
    items += _fit(result)
    for t in result.get("tables", []):
        items += _tests(t, actions)
    items += _special(result, actions)
    warns = sum(1 for k, _ in items if k == "warn")
    checks = sum(1 for k, _ in items if k in ("warn", "ok"))
    if checks:
        items.insert(0, ("warn" if warns else "ok",
                         f"{warns} of {checks} specification checks flag a problem; see the notes below before relying on the inference."
                         if warns else f"All {checks} specification checks pass at the 5% level."))
    for a in actions:
        items.append(("next", a))
    if model.get("guide"):
        items.append(("next", "The model's guide page explains each test and shows how to report this model in a paper."))
    seen, out = set(), []
    for k, txt in items:
        if txt not in seen:
            seen.add(txt)
            out.append({"kind": k, "text": txt})
    return out


# ---------------------------------------------------------------------------------------------------------------
# Full test reports for every test of every model
from scipy import stats as _st

H1_RULES = [
    (r"normal", "the residuals are not normally distributed"),
    (r"serial correlation|autocorrelation", "the residuals are serially correlated"),
    (r"arch|conditional heteroskedasticity", "conditional heteroskedasticity (ARCH effects)"),
    (r"constant variance|homoskedastic|equal variances|variance is the same", "heteroskedasticity"),
    (r"functional form|linear", "the functional form is misspecified"),
    (r"cross-sectional", "cross-sectional dependence"),
    (r"all units have a unit root", "stationarity in at least some units"),
    (r"unit root", "stationarity (no unit root)"),
    (r"stationar", "a unit root"),
    (r"instruments? (are |is )?valid", "at least one instrument is invalid"),
    (r"no unit effects|intercepts equal|pooled", "unit effects are present (pooled OLS is inadequate)"),
    (r"re consistent|uncorrelated with the regressors|unit means irrelevant", "the unit effects are correlated with the regressors (use fixed effects)"),
    (r"does not granger-cause", "Granger causality"),
    (r"slope coefficients are zero|slopes are all zero", "at least one slope coefficient is non-zero"),
    (r"parallel pre-trends", "pre-treatment trends differ"),
    (r"homogeneous slopes|parallel slopes", "slopes differ"),
    (r"no break|no jump|none", "a break / jump is present"),
    (r"exogenous", "endogeneity"),
]


def _h1(h0):
    h = (h0 or "").lower()
    for pat, txt in H1_RULES:
        if re.search(pat, h):
            return txt
    return "H0 does not hold" if h0 else ""


def _dist_label(dist, df):
    if dist == "chi2":
        return f"chi2({_dfs(df)})"
    if dist == "F":
        return f"F({_dfs(df[0])}, {_dfs(df[1])})"
    if dist == "t":
        return f"t({_dfs(df)})"
    if dist == "z":
        return "N(0,1), two-sided"
    return ""


def _dfs(v):
    return str(int(v)) if float(v).is_integer() else f"{v:.2f}"


def _sf(dist, df, x):
    if dist == "chi2":
        return _st.chi2.sf(x, df)
    if dist == "F":
        return _st.f.sf(x, *df)
    if dist == "t":
        return 2 * _st.t.sf(abs(x), df)
    if dist == "z":
        return 2 * _st.norm.sf(abs(x))
    return None


def _crit(dist, df):
    if dist == "F" and not (isinstance(df, (tuple, list)) and all(_num(v) for v in df)):
        return []
    if dist in ("chi2", "t") and not _num(df):
        return []
    out = []
    for a in (0.10, 0.05, 0.01):
        if dist == "chi2":
            out.append(_st.chi2.ppf(1 - a, df))
        elif dist == "F":
            out.append(_st.f.ppf(1 - a, *df))
        elif dist == "t":
            out.append(_st.t.ppf(1 - a / 2, df))
        elif dist == "z":
            out.append(_st.norm.ppf(1 - a / 2))
    return out


def _agrees(dist, df, x, p):
    try:
        q = _sf(dist, df, x)
    except Exception:
        return False
    return q is not None and math.isfinite(q) and abs(q - p) <= 1e-6 + 1e-4 * p


def _infer(name, detail, x, p, dist=None, df=None):
    """Distribution and df of a test statistic: as given, else stated in its label, else the one that reproduces p."""
    if dist == "F" and df is not None:
        return "F", tuple(df)
    if dist in ("chi2", "t") and df is not None:
        return dist, df
    if dist == "z":
        return "z", None
    if not (_num(x) and _num(p)):
        return None, None
    text = f"{name} {detail}"
    cands = []
    m = re.search(r"F\(\s*(\d+)\s*,\s*(\d+)\s*\)", text)
    if m:
        cands.append(("F", (int(m.group(1)), int(m.group(2)))))
    for m in re.finditer(r"chi2?\(\s*(\d+)\s*\)|\((\d+) df|df\s*=\s*(\d+)|\((\d+) lags?|(\d+) lags?\)", text):
        v = int(next(g for g in m.groups() if g))
        if v > 0:
            cands.append(("chi2", v))
    cands.append(("z", None))
    for dd, ff in cands:
        if _agrees(dd, ff, x, p):
            return dd, ff
    if p < 1e-10 and cands and cands[0][0] != "z":     # p underflows: trust the label
        return cands[0]
    if x > 0:
        for v in range(1, 301):
            if _agrees("chi2", v, x, p):
                return "chi2", v
    return None, None


def _decision(p):
    if not _num(p):
        return "no p-value: compare the statistic with its critical values", "info"
    lv = next((l for l, a in (("1%", 0.01), ("5%", 0.05), ("10%", 0.10)) if p < a), None)
    if lv:
        return f"Reject H0 at the {lv} level ({_p4(p)}).", "reject"
    return f"Do not reject H0 at the 10% level ({_p4(p)}).", "accept"


def _p4(p):
    return "p < 0.0001" if p < 0.0001 else f"p = {p:.4f}"


def _kind(h0, reject):
    r = _rule(h0) if h0 else None
    if not r or reject is None:
        return "info"
    bad = r[0]
    if (bad == "reject" and reject) or (bad == "accept" and not reject):
        return "warn"
    return "ok" if bad else "info"


def test_reports(result, tlog):
    """One full report per test: hypotheses, statistic(s), distribution, p-value, critical values, decision."""
    tlog = tlog or []
    rich = [t for t in tlog if "rows" in t]
    covered = {t.get("covers") for t in rich if t.get("covers")}
    simple = {}
    for t in tlog:
        if "rows" not in t and t["name"] not in simple:
            simple[t["name"]] = t
    reps, done = [], set()
    # walk the tables in order so the reports follow the output
    for tb in result.get("tables", []):
        pc = _pcol(tb["columns"])
        for r in tb["rows"]:
            name = str(r[0]) if r else ""
            if name in covered:
                for rt in rich:
                    if rt.get("covers") == name and rt["name"] not in done:
                        reps.append(_rich(rt)); done.add(rt["name"])
                continue
            if name in done:
                continue
            if name in simple:
                t = simple[name]
                reps.append(_simple(t["name"], t["stat"], t["p"], t.get("detail") or "", t.get("dist"), t.get("df"), t.get("h1"), tb["title"]))
                done.add(name)
            elif (tb["columns"][:1] not in (["Test"], ["Null hypothesis"]) or tb["columns"] not in (["Test", "Statistic", "p-value", "Detail"], ["Null hypothesis", "Statistic", "p-value"])) and _is_test_table(tb):
                try:
                    rep = _row_test(tb, r)
                except Exception:
                    rep = None
                if rep and rep["name"] not in done:
                    reps.append(rep); done.add(rep["name"])
            elif tb["columns"][:1] in (["Test"], ["Null hypothesis"]) and pc is not None and len(r) > pc and _num(r[pc]):
                stat_v = r[1] if len(r) > 1 and _num(r[1]) else None
                dc = next((i for i, c in enumerate(tb["columns"]) if c in ("Detail", "Hypotheses", "H0", "Note")), None)
                det = str(r[dc]) if dc is not None and dc < len(r) and r[dc] is not None else ""
                if tb["columns"][0] == "Null hypothesis":
                    det = f"H0: {name}" + ("; " + det if det else "")
                reps.append(_simple(name, stat_v, r[pc], det, None, None, None, tb["title"], rounded=True))
                done.add(name)
        if tb["columns"][:1] == ["Test"] and pc is None and _is_test_table(tb):
            for r in tb["rows"]:
                try:
                    rep = _row_test(tb, r)
                except Exception:
                    rep = None
                if rep and rep["name"] not in done:
                    reps.append(rep); done.add(rep["name"])
    for rt in rich:                               # reports not tied to a table row (joint Wald tests etc.)
        if rt["name"] not in done:
            reps.append(_rich(rt)); done.add(rt["name"])
    return reps


_SE = ("std. err", "std. error", "se", "s.e.", "robust se", "naive se", "boot. s.e.", "cluster s.e.", "standard error")
_STATNAMES = ("statistic", "chi-square", "chi-squared", "wald", "lr", "dm statistic", "cd statistic", "trace", "ljung-box", "f", "t", "z", "w-bar", "z-bar")


def _crit_cols(cols):
    out = {}
    for i, c in enumerate(cols):
        m = re.search(r"(\d+)%\s*(critical value|cv|c\.v\.)", c.lower())
        if m:
            out[int(m.group(1))] = i
    return out


def _is_test_table(tb):
    low = [c.lower() for c in tb["columns"]]
    if any(c in _SE or c.startswith("std.") for c in low):
        return False
    return (_pcol(tb["columns"]) is not None or "p" in low or bool(_crit_cols(tb["columns"]))) and len(tb["rows"]) > 0


def _stat_col(cols, skip):
    for i, c in enumerate(cols):
        if i in skip:
            continue
        cl = c.lower()
        if any(cl == k or cl.startswith(k + " ") or k in cl.split(" (")[0].split() for k in _STATNAMES) and "decision" not in cl:
            return i
    return None


def _row_test(tb, r):
    cols = tb["columns"]
    low = [c.lower() for c in cols]
    crit = _crit_cols(cols)
    pcs = [i for i, c in enumerate(low) if c in ("p", "p-value") or "p-value" in c]
    dfc = [i for i, c in enumerate(low) if c in ("df", "num df", "den df", "df1", "df2") or "lags" in c or c in ("obs.", "t", "n", "periods")]
    skip = set(crit.values()) | set(pcs) | set(dfc)
    if not r:
        return None
    first_txt = isinstance(r[0], str)
    name = f"{tb['title']}: {r[0]}" if first_txt else tb["title"]
    # pairs (statistic, p) in the row: a statistic column followed by a "p" column (e.g. LR, p, LR, p)
    pairs = []
    for pi in pcs:
        named = [i for i in range(pi - 1, -1, -1) if i not in skip and i < len(r) and _num(r[i])
                 and any(k in low[i].split(" (")[0].replace("-", " ").split() or low[i] == k for k in _STATNAMES)]
        if named and not any(pp < pi and pp > named[0] for pp in pcs):
            pairs.append((named[0], pi))
            continue
        si = pi - 1
        while si >= 0 and (si in skip or not (si < len(r) and _num(r[si]))):
            si -= 1
        if si >= (1 if first_txt else 0) and pi < len(r):
            pairs.append((si, pi))
    if not pairs:
        si = _stat_col(cols, skip)
        if si is None:
            si = next((i for i in range(1 if first_txt else 0, len(r)) if i not in skip and _num(r[i])), None)
        if si is None or si >= len(r) or not _num(r[si]):
            if pcs and pcs[0] < len(r) and _num(r[pcs[0]]):
                pairs = [(None, pcs[0])]
            else:
                return None
        else:
            pairs = [(si, None)]
    rows = []
    for si, pi in pairs:
        x = r[si] if si is not None else None
        pv = r[pi] if pi is not None and pi < len(r) and _num(r[pi]) else None
        if not _num(x) and pv is None:
            continue
        dd, ff = None, None
        lowc = {c: i for i, c in enumerate(low)}
        if "df1" in lowc and "df2" in lowc and _num(r[lowc["df1"]]) and _num(r[lowc["df2"]]):
            dd, ff = "F", (r[lowc["df1"]], r[lowc["df2"]])
        elif "num df" in lowc and "den df" in lowc and _num(r[lowc["num df"]]) and _num(r[lowc["den df"]]):
            dd, ff = "F", (r[lowc["num df"]], r[lowc["den df"]])
        elif "df" in lowc and _num(r[lowc["df"]]):
            for cand in (("chi2", r[lowc["df"]]), ("t", r[lowc["df"]])):
                if pv is not None and abs((_sf(*cand, x) or 9) - pv) <= 5e-4 + 0.002 * pv:
                    dd, ff = cand
                    break
        if dd is None and pv is not None and _num(x):
            dd, ff = _infer(cols[si], "", x, pv)
            if dd and abs((_sf(dd, ff, x) or 9) - pv) > 6e-5:   # table values are rounded: insist on agreement
                dd, ff = None, None
        cv = [r[crit[l]] if l in crit and crit[l] < len(r) else None for l in (10, 5, 1)]
        if not any(_num(v) for v in cv):
            cv = _crit(dd, ff) if dd else []
            dist = _dist_label(dd, ff) if dd else "not stated"
        else:
            dist = "non-standard" if not dd else _dist_label(dd, ff)
        rows.append({"label": cols[si] if si is not None else "p-value only", "stat": x, "dist": dist, "p": pv, "crit": cv})
    if not rows:
        return None
    main = rows[0]
    if main["p"] is not None:
        dec, d = _decision(main["p"])
    else:
        c5 = main["crit"][1] if len(main["crit"]) > 1 else None
        if _num(c5) and _num(main["stat"]):
            rej = main["stat"] < c5 if c5 < 0 else main["stat"] > c5
            dec, d = (("Reject" if rej else "Do not reject") + f" H0 at the 5% level (statistic {_cell(main['stat'])} vs critical value {_cell(c5)})."), ("reject" if rej else "accept")
        else:
            return None
    h0 = ""
    hc = next((i for i, c in enumerate(low) if c in ("h0", "null hypothesis", "hypotheses")), None)
    if hc is not None and hc < len(r):
        h0 = str(r[hc])
    m = re.search(r"H0:\s*([^;.)]+)", tb["title"] + " " + (tb.get("note") or ""))
    if not h0 and m:
        h0 = m.group(1).strip()
    h1 = _h1(h0)
    mr = re.fullmatch(r"\s*r\s*(<=|=)\s*(\d+)\s*", h0 or "")
    if mr:
        k = int(mr.group(2))
        h1 = f"cointegrating rank > {k}" if "race" in tb["title"] else f"cointegrating rank = {k + 1}"
        h0 = f"cointegrating rank {mr.group(1)} {k}"
    extra = []
    for i, c in enumerate(cols):
        if i in skip or i == 0 or any(i == p[0] for p in pairs) or i >= len(r) or r[i] in (None, ""):
            continue
        extra.append([c, r[i]])
    if tb.get("note"):
        extra.append(["Table note", tb["note"]])
    extra.append(["Reported in", tb["title"]])
    return {"name": name, "h0": h0, "h1": h1, "rows": rows, "decision": dec,
            "kind": _kind(h0, d == "reject"), "aux": None, "extra": extra}


def _rich(t):
    main = t["rows"][t.get("main", 0)] if t["rows"] else None
    dec, d = _decision(main["p"]) if main else ("", "info")
    rows = [{"label": r["label"], "stat": r["stat"], "dist": _dist_label(r["dist"], r["df"]), "p": r["p"],
             "crit": r.get("crit") or _crit(r["dist"], r["df"])} for r in t["rows"]]
    if main and len(rows) > 1:
        dec = dec.rstrip(".") + f", based on the {main['label']}."
    return {"name": t["name"], "h0": t["h0"], "h1": t["h1"], "rows": rows, "decision": dec,
            "kind": _kind(t["h0"], d == "reject" if d != "info" else None), "aux": t.get("aux"), "extra": t.get("extra") or []}


def _simple(name, x, p, detail, dist, df, h1, source, rounded=False):
    m = re.search(r"H0:\s*([^;]+)", detail)
    h0 = m.group(1).strip().rstrip(".") if m else ""
    rest = re.sub(r"H0:\s*[^;]+;?\s*", "", detail).strip(" ;")
    dd, ff = (None, None) if rounded and not re.search(r"F\(|df|chi2|lags?", f"{name} {detail}") else _infer(name, detail, x, p, dist, df)
    if rounded and dd and not _agrees(dd, ff, x, p) and abs((_sf(dd, ff, x) or 9) - p) > 6e-5:
        dd, ff = None, None
    crit = _crit(dd, ff) if dd else []
    dec, d = _decision(p)
    extra = [["Note", rest]] if rest else []
    extra.append(["Reported in", source])
    return {"name": name, "h0": h0, "h1": h1 or _h1(h0), "decision": dec, "kind": _kind(h0, d == "reject" if d != "info" else None),
            "rows": [{"label": "Statistic", "stat": x, "dist": _dist_label(dd, ff) if dd else "not stated", "p": p, "crit": crit}],
            "aux": None, "extra": extra}


# ---------------------------------------------------------------------------------------------------------------
# A complete plain-text output log
W = 92


def _cell(v):
    if v is None:
        return "."
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return f"{v:,}" if abs(v) >= 10000 else str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            return "."
        a = abs(v)
        if a != 0 and (a < 1e-4 or a >= 1e8):
            return f"{v:.4e}"
        return f"{v:.6f}".rstrip("0").rstrip(".") if a < 1000 else f"{v:,.3f}"
    return str(v)


def _txt_table(t):
    cols = [str(c) for c in t["columns"]]
    rows = [[_cell(v) for v in r] for r in t["rows"]]
    textcol = [not any(isinstance(r[i], (int, float)) and not isinstance(r[i], bool) for r in t["rows"] if i < len(r) and r[i] is not None)
               for i in range(len(cols))]
    anytext = [any(isinstance(r[i], str) for r in t["rows"] if i < len(r)) for i in range(len(cols))]
    w = [min(max([len(c)] + [len(r[i]) for r in rows if i < len(r)]), 40 if i == 0 else (70 if anytext[i] else 22)) for i, c in enumerate(cols)]
    fit = lambda s, n: s if len(s) <= n else s[: n - 1] + "~"
    line = lambda cells: "  ".join(fit(c, w[i]).ljust(w[i]) if (i == 0 or textcol[i]) else fit(c, w[i]).rjust(w[i]) for i, c in enumerate(cells))
    width = min(max(sum(w) + 2 * (len(w) - 1), 40), 140)
    out = [t["title"], "-" * width, line(cols), "-" * width] + [line(r + [""] * (len(cols) - len(r))) for r in rows] + ["-" * width]
    if t.get("note"):
        out += _wrap(t["note"], max(width, W))
    return out + [""]


def _wrap(text, width=W, indent=""):
    import textwrap
    return textwrap.wrap(str(text), width=width, initial_indent=indent, subsequent_indent=indent) or [indent]


def _txt_report(r, i):
    out = [f"[{i}] {r['name']}", "    H0: " + (r["h0"] or "(see note)"), "    H1: " + (r["h1"] or "H0 does not hold")]
    hdr = f"    {'':<20}{'Statistic':>13}  {'Distribution':<20}{'Prob.':>9}{'10% c.v.':>11}{'5% c.v.':>11}{'1% c.v.':>11}"
    out += ["    " + "-" * (len(hdr) - 4), hdr, "    " + "-" * (len(hdr) - 4)]
    for row in r["rows"]:
        c = (row.get("crit") or []) + [None, None, None]
        out.append(f"    {row['label'][:20]:<20}{_cell(row['stat']):>13}  {row['dist'][:20]:<20}{_cell(row['p']):>9}"
                   f"{_cell(c[0]):>11}{_cell(c[1]):>11}{_cell(c[2]):>11}")
    out += ["    " + "-" * (len(hdr) - 4), "    Decision: " + r["decision"]]
    for k, v in r.get("extra") or []:
        out += _wrap(f"{k}: {_cell(v)}", W, "    ")
    if r.get("aux"):
        out += [""] + ["    " + ln for ln in _txt_table(r["aux"])]
    return out + [""]


def text_log(model, result):
    eq = "=" * W
    out = [eq, f"  Open Econometric Systems {result.get('engine', '')}   |   {result.get('title', '')}", eq, ""]
    if result.get("header"):
        out += ["MODEL SETUP", "-" * W]
        lw = max(len(h["label"]) for h in result["header"])
        lw = min(lw, 44)
        for h in result["header"]:
            out += _wrap(f"{h['label'][:lw]:<{lw}} : {h['value']}", W)
        out.append("")
    if result.get("summary"):
        out += ["KEY STATISTICS", "-" * W] + [f"{s['label']:<34}{_cell(s['value']):>20}" for s in result["summary"]] + [""]
    if result.get("estimation_output"):
        out += ["ESTIMATION OUTPUT", "=" * W]
        for t in result["estimation_output"]:
            out += _txt_table(t)
    out += ["RESULTS", "=" * W]
    for t in result.get("tables", []):
        out += _txt_table(t)
    if result.get("test_reports"):
        out += ["TEST REPORTS", "=" * W, "Critical values: upper tail for chi2 and F, two-sided for t and N(0,1); for non-standard tests (unit root, cointegration, breaks) the tabulated or simulated values reported by the test. '.' = not available.", ""]
        for i, r in enumerate(result["test_reports"], 1):
            out += _txt_report(r, i)
    if result.get("interpretation"):
        mark = {"key": "*", "warn": "!", "ok": "+", "info": "-", "next": ">"}
        out += ["INTERPRETATION", "=" * W]
        for it in result["interpretation"]:
            out += _wrap(f"{mark.get(it['kind'], '-')} {it['text']}", W)
            out[-1:] = out[-1:]
        out.append("")
    if result.get("notes"):
        out += ["NOTES", "-" * W]
        for n_ in result["notes"]:
            out += _wrap(n_, W) + [""]
    if result.get("charts"):
        out += ["Charts produced (see the web page): " + "; ".join(c["title"] for c in result["charts"]), ""]
    return "\n".join(out)


def enrich(model, spec, df, result, tlog=None):
    """Add header, test reports and a text log to a result in place; a failure here never breaks the estimate."""
    try:
        result["header"] = header(model, spec, df, result)
    except Exception:  # pragma: no cover - descriptive only
        result["header"] = [{"label": "Model", "value": model.get("name", "")}]
    try:
        result["test_reports"] = test_reports(result, tlog)
    except Exception as e:  # pragma: no cover
        result["test_reports"] = []
        result.setdefault("notes", []).append(f"(Test reports unavailable: {e})")
    try:
        result["log"] = text_log(model, result)
    except Exception:  # pragma: no cover
        result["log"] = ""
    return result


def explain(result):
    """Print the full text log of a result (for scripts and notebooks)."""
    print(result.get("log") or "")
