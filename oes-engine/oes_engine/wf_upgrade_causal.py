"""Full paper chains for causal-inference and machine-learning models (batch 7).

The model's own tables stay first and unchanged. After them come the steps an economics paper reports around the
design: pre-tests on the data (descriptives, covariate balance between treated and untreated units, a test of
differential pre-treatment trends for panel designs, collinearity of the predictors), econometric diagnostics where
the model reports none (residual diagnostics of the regression behind the design, or of a linear benchmark for a
machine-learning model, whose RESET test shows whether the nonlinearity the learner exploits is there), and a
robustness table that re-runs the model with one change per row. Field-specific checks the models already report
(placebos, bandwidths, cross-validation, calibration) stay where they are."""
import numpy as np
import pandas as pd
from scipy import stats

from . import wf_core as W
from .core import f, table, test_row, tests_table
from .wf_upgrade import _as_list, _strip, alt, halves, summary_val
from .wf_upgrade_panel import first_rows_key, panel_diag_rows, _panel_frame
from .wf_upgrade_ts import reset_test, resid_diag


# ---------- helpers ----------

def _num(df, cols):
    return df[[c for c in cols if c in df]].apply(pd.to_numeric, errors="coerce")


def _y(s):
    return s.get("outcome") or s.get("y")


def _d(s):
    return s.get("treat")


def _xs(s):
    out = []
    for k in ("x", "covariates", "controls"):
        out += _as_list(s.get(k))
    return [v for v in dict.fromkeys(out) if v and v not in (_y(s), _d(s))]


def descriptives(df, names):
    names = [v for v in names if v in df]
    d = _num(df, names)
    return W.descriptives(d, names, None)


def balance(df, s, xs=None):
    """Standardised mean differences of the covariates between treated and untreated units (before any adjustment)."""
    d, xs = _d(s), xs if xs is not None else _xs(s)
    if not d or d not in df or not xs:
        return None
    t = pd.to_numeric(df[d], errors="coerce")
    if set(t.dropna().unique()) - {0, 1}:
        return None
    rows = []
    for v in xs:
        x = pd.to_numeric(df[v], errors="coerce")
        a, b = x[t == 1].dropna(), x[t == 0].dropna()
        if len(a) < 2 or len(b) < 2:
            continue
        sd = np.sqrt((a.var() + b.var()) / 2)
        smd = (a.mean() - b.mean()) / sd if sd > 0 else 0.0
        p = stats.ttest_ind(a, b, equal_var=False).pvalue
        rows.append([v, f(a.mean(), 4), f(b.mean(), 4), f(smd, 3), f(p, 4), "imbalanced" if abs(smd) > 0.1 else ""])
    return table(f"Covariate balance before adjustment ({d} = 1 against {d} = 0)", ["Covariate", "Mean, treated", "Mean, untreated", "Standardised difference", "p-value (Welch t)", "Flag (|SMD| > 0.1)"],
                 rows, "Differences above 0.1 standard deviations mean the groups are not comparable without adjustment (Rosenbaum and Rubin 1985; Imbens and Rubin 2015).")


def collinearity(df, xs, top=12):
    """Variance inflation factors of the predictors."""
    xs = [v for v in xs if v in df]
    X = _num(df, xs).dropna()
    X = X.loc[:, X.std() > 0]
    if X.shape[1] < 2 or len(X) <= X.shape[1] + 2:
        return None
    Z = np.column_stack([np.ones(len(X)), X.to_numpy(float)])
    rows = []
    for j, v in enumerate(X.columns, 1):
        others = np.delete(Z, j, axis=1)
        b = np.linalg.lstsq(others, Z[:, j], rcond=None)[0]
        e = Z[:, j] - others @ b
        tss = ((Z[:, j] - Z[:, j].mean()) ** 2).sum()
        r2 = 1 - e @ e / tss if tss > 0 else 0
        rows.append([v, f(1 / max(1 - r2, 1e-12), 2)])
    rows.sort(key=lambda r: -(r[1] or 0))
    return table("Collinearity of the predictors (variance inflation factors, largest first)", ["Predictor", "VIF"], rows[:top],
                 "VIF above 10 signals strong collinearity: coefficients of a linear model are imprecise, and importance measures of a learner are shared among correlated predictors.")


def cs_pre(df, s, with_vif=False):
    out = [descriptives(df, [_y(s)] + ([_d(s)] if _d(s) else []) + _xs(s)[:15])]
    b = balance(df, s)
    if b:
        out.append(b)
    if with_vif:
        v = collinearity(df, _xs(s))
        if v:
            out.append(v)
    return out


def ml_pre(df, s):
    xs = _as_list(s.get("x"))
    out = [descriptives(df, ([_y(s)] if _y(s) else []) + ([_d(s)] if _d(s) else []) + xs[:15])]
    if _d(s):
        b = balance(df, s, [v for v in xs if v != _d(s)][:20])
        if b:
            out.append(b)
    v = collinearity(df, [x for x in xs if x != _d(s)])
    if v:
        out.append(v)
    return out


def pretrend_test(df, s):
    """Do treated and untreated units trend differently before treatment? Two-way fixed effects with an
    ever-treated x linear time interaction, on the periods before the first treatment, clustered by unit."""
    y, d, unit, time = _y(s), _d(s), s["unit"], s["time"]
    p = _panel_frame(df, dict(s, unit=unit, time=time), [y, d])
    ever = p.groupby("_u")[d].transform("max") > 0
    first = p.loc[p[d] > 0, "_ti"].min()
    pre = p[p["_ti"] < first].copy() if np.isfinite(first) else p.iloc[0:0]
    if pre["_ti"].nunique() < 3 or (~ever[pre.index]).sum() == 0 or ever[pre.index].sum() == 0:
        return None
    pre["_ev"] = ever[pre.index].astype(float)
    U = pd.get_dummies(pre["_u"], drop_first=True).to_numpy(float)
    Tm = pd.get_dummies(pre["_ti"], drop_first=True).to_numpy(float)
    z = pre["_ev"].to_numpy() * pre["_ti"].to_numpy(float)
    X = np.column_stack([np.ones(len(pre)), U, Tm, z])
    Y = pre[y].to_numpy(float)
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    e = Y - X @ b
    XtXi = np.linalg.pinv(X.T @ X)
    cl = pre["_u"].to_numpy()
    meat = np.zeros((X.shape[1], X.shape[1]))
    for c in np.unique(cl):
        g = X[cl == c].T @ e[cl == c]
        meat += np.outer(g, g)
    G = len(np.unique(cl))
    V = XtXi @ meat @ XtXi * G / (G - 1)
    se = np.sqrt(V[-1, -1])
    t = b[-1] / se
    pv = 2 * stats.t.sf(abs(t), G - 1)
    return tests_table([test_row("Differential pre-treatment trend (ever treated x time)", float(t), float(pv),
                                 f"slope difference per period = {f(b[-1], 4)} (s.e. {f(se, 4)}); {pre['_ti'].nunique()} pre-treatment periods, clustered by unit")],
                       "Pre-treatment trends of treated and untreated units",
                       "H0: parallel pre-treatment trends. A rejection is a warning for any design that relies on parallel trends; note that a non-rejection does not prove them (Roth 2022).")


def panel_design_pre(df, s):
    out = [descriptives(df, [_y(s), _d(s)])]
    try:
        p = pretrend_test(df, s)
        if p:
            out.append(p)
    except Exception:
        pass
    return out


# ---------- diagnostics ----------

def panel_design_diag(df, s, base):
    rows = panel_diag_rows(df, dict(s, unit=s["unit"], time=s["time"]), _y(s), [_d(s)])
    if not rows:
        return []
    return [tests_table(rows, "Residual diagnostics of the two-way fixed-effects regression of the outcome on the treatment",
                        "Serial correlation in the outcome is why difference-in-differences errors must be clustered by unit (Bertrand, Duflo and Mullainathan 2004); cross-section dependence calls for factor-based designs such as the generalized synthetic control.")]


def its_diag(df, s, base):
    from .core import time_order
    y, d, tcol = _y(s), _d(s), s["time"]
    dd = time_order(df, tcol)
    Y = pd.to_numeric(dd[y], errors="coerce").to_numpy(float)
    D = pd.to_numeric(dd[d], errors="coerce").to_numpy(float)
    t = np.arange(len(Y), dtype=float)
    t0 = np.argmax(D > 0) if (D > 0).any() else len(Y)
    X = np.column_stack([np.ones(len(Y)), t, D, np.maximum(t - t0, 0) * D])
    ok = np.isfinite(Y) & np.isfinite(D)
    b = np.linalg.lstsq(X[ok], Y[ok], rcond=None)[0]
    e = Y[ok] - X[ok] @ b
    tab = resid_diag(e, [y], "Residual diagnostics of the segmented regression", X[ok],
                     "Autocorrelated residuals make the usual segmented-regression standard errors too small; use Newey-West errors or an ARIMA error term.")
    tab["rows"].append(reset_test(Y[ok], X[ok]))
    return [tab]


def ols_benchmark_diag(title="Diagnostics of a linear benchmark (OLS on the same predictors)", extra_note=""):
    def diag(df, s, base):
        y = _y(s)
        xs = [v for v in (_as_list(s.get("x")) or _xs(s)) if v in df and v != y]
        if _d(s) and _d(s) not in xs:
            xs = [_d(s)] + xs
        d = _num(df, [y] + xs).dropna()
        if len(d) <= len(xs) + 5 or not xs:
            return []
        X = np.column_stack([np.ones(len(d)), d[xs].to_numpy(float)])
        keep = [0] + [j for j in range(1, X.shape[1]) if np.std(X[:, j]) > 0]
        X = X[:, keep]
        Y = d[y].to_numpy(float)
        b = np.linalg.lstsq(X, Y, rcond=None)[0]
        e = Y - X @ b
        from statsmodels.stats.diagnostic import het_breuschpagan
        from statsmodels.stats.stattools import jarque_bera
        rows = [reset_test(Y, X)]
        try:
            bp = het_breuschpagan(e, X)
            rows.append(test_row("Breusch-Pagan", bp[0], bp[1], "H0: homoskedastic errors"))
        except Exception:
            pass
        jb = jarque_bera(e)
        rows.append(test_row("Jarque-Bera", jb[0], jb[1], "H0: normal errors"))
        r2 = 1 - e @ e / ((Y - Y.mean()) ** 2).sum()
        rows.append(test_row("R-squared of the linear benchmark (in sample)", float(r2), None, "Compare with the learner's out-of-sample fit"))
        return [tests_table(rows, title, ("A rejected RESET means the conditional mean is nonlinear in the predictors, which is what a flexible learner can capture. "
                                          "Heteroskedasticity calls for robust standard errors in the linear benchmark. " + extra_note).strip())]
    return diag


def mediation_diag(df, s, base):
    y, d, m = _y(s), _d(s), s.get("mediator")
    xs = [v for v in _as_list(s.get("covariates")) if v in df]
    out = []
    for dep, regs, lab in ((m, [d] + xs, "mediator"), (y, [d, m] + xs, "outcome")):
        dd = _num(df, [dep] + regs).dropna()
        X = np.column_stack([np.ones(len(dd)), dd[regs].to_numpy(float)])
        Y = dd[dep].to_numpy(float)
        e = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
        from statsmodels.stats.diagnostic import het_breuschpagan
        rows = [reset_test(Y, X)]
        try:
            bp = het_breuschpagan(e, X)
            rows.append(test_row("Breusch-Pagan", bp[0], bp[1], "H0: homoskedastic errors"))
        except Exception:
            pass
        out.append(tests_table(rows, f"Specification of the {lab} equation ({dep})",
                               "Mediation estimates assume both equations are correctly specified; a rejected RESET suggests adding the treatment-mediator interaction or nonlinear terms."))
    return out


# ---------- robustness ----------

def _trim_time(df, s, k=2):
    time = s.get("time")
    if not time or time not in df:
        return []
    ts = sorted(df[time].unique(), key=lambda v: (pd.to_numeric(pd.Series([v]), errors="coerce").iloc[0], str(v)))
    if len(ts) <= 2 * k + 4:
        return []
    return [(f"Without the first {k} periods", df[df[time].isin(ts[k:])].reset_index(drop=True), s),
            (f"Without the last {k} periods", df[df[time].isin(ts[:-k])].reset_index(drop=True), s)]


def _small(s, **caps):
    t = dict(s)
    for k, cap in caps.items():
        t[k] = min(int(t.get(k) or cap), cap)
    return t


def _drop_one(df, s, key, n=2, min_left=1):
    xs = _as_list(s.get(key))
    if len(xs) <= min_left:
        return []
    return [alt(df, s, f"Without {v}", **{key: [w for w in xs if w != v]}) for v in xs[:n]]


def _half_rows(df, s):
    n = len(df)
    idx = np.arange(n)
    return [("Odd-numbered observations", df.iloc[idx % 2 == 1].reset_index(drop=True), s),
            ("Even-numbered observations", df.iloc[idx % 2 == 0].reset_index(drop=True), s)]


def _rd_variants(df, s):
    r, c = s["running"], float(s.get("cutoff") or 0)
    x = pd.to_numeric(df[r], errors="coerce")
    out = []
    width = (x.max() - x.min()) * 0.01
    out.append((f"Donut: without observations within {f(width, 4)} of the cutoff", df[(x - c).abs() > width].reset_index(drop=True), s))
    left, right = x[x < c].median(), x[x >= c].median()
    out.append((f"Placebo cutoff {f(left, 4)} (left side only)", df[x < c].reset_index(drop=True), dict(s, cutoff=float(left))))
    out.append((f"Placebo cutoff {f(right, 4)} (right side only)", df[x >= c].reset_index(drop=True), dict(s, cutoff=float(right))))
    return out


def _ml_variants(df, s, extra=None):
    out = [alt(df, s, "Test share 0.3", test_share=0.3), alt(df, s, "Test share 0.15", test_share=0.15)]
    out += extra(df, s) if extra else []
    xs = _as_list(s.get("x"))
    if len(xs) > 3:
        out.append(alt(df, s, f"First half of the predictors ({len(xs) // 2})", x=xs[:len(xs) // 2]))
    return out + _half_rows(df, s)


def rows_key(k=3, col=1, prefix=None, label_cols=None):
    """First k rows of the model's first table (or the one whose title starts with prefix), value from column col."""
    def key(r, s):
        for tb in r.get("tables", []):
            if tb["title"].startswith("Step "):
                continue
            if prefix is None or _strip(tb["title"]).startswith(prefix):
                c = col if isinstance(col, int) else (tb["columns"].index(col) if col in tb["columns"] else 1)
                name = tb["columns"][c]
                return [(f"{rw[0]}: {name}", rw[c] if len(rw) > c else None) for rw in tb["rows"][:k]]
        return []
    return key


def first_estimate(label):
    """The model's headline estimate (first row of its first table) under a fixed name, whatever the learner."""
    def key(r, s):
        for tb in r.get("tables", []):
            if not tb["title"].startswith("Step ") and tb["rows"]:
                return [(label, tb["rows"][0][1])]
        return []
    return key


def summ(labels):
    return lambda r, s: [(lab, summary_val(r, lab)) for lab in labels]


def both(*keys):
    return lambda r, s: [kv for k in keys for kv in k(r, s)]


CONFIG = {
    # ---- causal inference: panel designs ----
    "did": dict(pre=panel_design_pre, diag=panel_design_diag, variants=lambda df, s: [(l, d, _small(sv, boot=99)) for l, d, sv in _trim_time(df, s) + halves(df, s, "units")],
                key=rows_key(2), note="The average effect on the treated without the first or last periods and on halves of the units (99 bootstrap draws in the variants)."),
    "staggered": dict(pre=panel_design_pre, diag=panel_design_diag, variants=lambda df, s: [(l, d, _small(sv, boot=99)) for l, d, sv in _trim_time(df, s) + halves(df, s, "units")],
                      key=rows_key(2), note="The average effect on the treated without the first or last periods and on halves of the units (99 bootstrap draws in the variants)."),
    "gsc": dict(pre=panel_design_pre, diag=panel_design_diag, variants=lambda df, s: [(l, d, _small(sv, boot=99)) for l, d, sv in _trim_time(df, s) + halves(df, s, "units")],
                key=rows_key(2), note="The average effect on the treated without the first or last periods and on halves of the units."),
    "eventstudy": dict(pre=panel_design_pre, diag=panel_design_diag,
                       variants=lambda df, s: [alt(df, _small(s, boot=60), "Shorter pre-period window (3)", pre=3), alt(df, _small(s, boot=60), "Longer post-period window (5)", post=5)]
                       + [(l, d, _small(sv, boot=60)) for l, d, sv in _trim_time(df, s)],
                       key=lambda r, s: [(f"{rw[0]}", rw[1]) for t in r["tables"][:1] for rw in t["rows"] if str(rw[0]).strip() in ("0", "1", "2", "-2", "-3")][:5],
                       note="Event-time coefficients under other windows and sample periods (60 bootstrap draws in the variants)."),
    "sdid": dict(pre=panel_design_pre, diag=panel_design_diag, variants=lambda df, s: [(l, d, _small(sv, placebos=20)) for l, d, sv in _trim_time(df, s)],
                 key=rows_key(3), note="The synthetic difference-in-differences estimate without the first or last periods (20 placebos in the variants)."),
    "scm": dict(pre=panel_design_pre, diag=panel_design_diag, variants=lambda df, s: _trim_time(df, s, 3),
                key=lambda r, s: [(f"{rw[0]}", rw[1]) for t in r["tables"][1:2] for rw in t["rows"][:3]],
                note="Synthetic-control inference without the first or last three periods."),
    "its": dict(pre=lambda df, s: __import__("oes_engine.wf_upgrade", fromlist=["ts_pretests"]).ts_pretests(df, s, [_y(s)]), diag=its_diag, variants=lambda df, s: _trim_time(df, s, max(len(df) // 10, 2)),
                key=rows_key(4), note="Segmented-regression coefficients without the first or last tenth of the series."),
    # ---- causal inference: cross-section designs ----
    "iv": dict(pre=lambda df, s: [descriptives(df, [_y(s), _d(s)] + _as_list(s.get("instruments")) + _xs(s))], variants=lambda df, s: _drop_one(df, s, "controls", 3) + _drop_one(df, s, "instruments", 2) + _half_rows(df, s),
               key=rows_key(1), note="The IV estimate without one control, without one instrument (when over-identified) and on halves of the sample."),
    "weakiv": dict(pre=lambda df, s: cs_pre(df, s), variants=lambda df, s: [(l, d, _small(sv, sims=300)) for l, d, sv in _drop_one(df, s, "instruments", 2) + _drop_one(df, s, "controls", 2) + _half_rows(df, s)],
                   key=rows_key(3), note="Point estimates and weak-instrument-robust results without one instrument or control and on halves of the sample."),
    "bartik": dict(pre=lambda df, s: [descriptives(df, [s["y"], s["x"]])], diag=ols_benchmark_diag("Diagnostics of the OLS regression of the outcome on the endogenous variable"),
                   variants=lambda df, s: _half_rows(df, s), key=rows_key(3), note="The shift-share IV estimate on halves of the locations."),
    "rdd": dict(pre=lambda df, s: [descriptives(df, [_y(s), s["running"]] + _as_list(s.get("controls")))], variants=_rd_variants,
                key=rows_key(1), note="The RD estimate with a donut around the cutoff and at placebo cutoffs on each side (where no effect should appear)."),
    "matching": dict(pre=lambda df, s: cs_pre(df, s, with_vif=True), variants=lambda df, s: [(l, d, _small(sv, boot=50)) for l, d, sv in _drop_one(df, s, "x", 3) + _half_rows(df, s)],
                     key=rows_key(4), note="The estimates without one covariate and on halves of the sample (50 bootstrap draws in the variants)."),
    "experiment": dict(pre=lambda df, s: [descriptives(df, [_y(s), _d(s)] + _as_list(s.get("covariates")))],
                       variants=lambda df, s: [alt(df, _small(s, draws=500), "Without covariates", covariates=[])] + [(l, d, _small(sv, draws=500)) for l, d, sv in _half_rows(df, s)],
                       key=rows_key(3), note="The average treatment effect without covariate adjustment and on halves of the sample."),
    "mediation": dict(pre=lambda df, s: cs_pre(df, s), diag=mediation_diag,
                      variants=lambda df, s: [alt(df, _small(s, boot=100), "Without covariates", covariates=[])] + [(l, d, _small(sv, boot=100)) for l, d, sv in _half_rows(df, s)],
                      key=rows_key(3), note="ACME, ADE and total effect without covariates and on halves of the sample (100 bootstrap draws)."),
    "leebounds": dict(pre=lambda df, s: [descriptives(df, [_y(s), _d(s), s.get("selected")])], variants=lambda df, s: [(l, d, _small(sv, boot=100)) for l, d, sv in _half_rows(df, s)],
                      key=rows_key(3, prefix="Effect of"), note="The bounds on halves of the sample (100 bootstrap draws)."),
    "qte": dict(pre=lambda df, s: cs_pre(df, s), variants=lambda df, s: [(l, d, _small(sv, boot=100)) for l, d, sv in _half_rows(df, s)]
                + [(f"Without the top 1% of {_y(s)}", df[pd.to_numeric(df[_y(s)], errors="coerce") <= pd.to_numeric(df[_y(s)], errors="coerce").quantile(0.99)].reset_index(drop=True), _small(s, boot=100))],
                key=rows_key(5, col="QTE"), note="Quantile treatment effects on halves of the sample and without the largest outcomes (100 bootstrap draws)."),
    # ---- machine learning ----
    "lasso": dict(pre=ml_pre, diag=ols_benchmark_diag(), variants=lambda df, s: _ml_variants(df, s), key=rows_key(3, col=1), note="Out-of-sample accuracy under other test shares, half the predictors and halves of the sample."),
    "ridge": dict(pre=ml_pre, diag=ols_benchmark_diag(), variants=lambda df, s: _ml_variants(df, s), key=rows_key(3, col=1), note="Out-of-sample accuracy under other test shares, half the predictors and halves of the sample."),
    "enet": dict(pre=ml_pre, diag=ols_benchmark_diag(), variants=lambda df, s: _ml_variants(df, s), key=rows_key(3, col=1), note="Out-of-sample accuracy under other test shares, half the predictors and halves of the sample."),
    "rf": dict(pre=ml_pre, diag=ols_benchmark_diag(), variants=lambda df, s: _ml_variants(df, s, lambda df, s: [alt(df, s, "Larger leaves (min_leaf 20)", min_leaf=20)]),
               key=rows_key(3, col=1), note="Out-of-sample accuracy under other test shares, larger leaves, half the predictors and halves of the sample."),
    "xgb": dict(pre=ml_pre, diag=ols_benchmark_diag(), variants=lambda df, s: _ml_variants(df, s, lambda df, s: [alt(df, s, "Shallower trees (depth 2)", max_depth=2)]),
                key=rows_key(3, col=1), note="Out-of-sample accuracy under other test shares, shallower trees, half the predictors and halves of the sample."),
    "svr": dict(pre=ml_pre, diag=ols_benchmark_diag(), variants=lambda df, s: _ml_variants(df, s, lambda df, s: [alt(df, s, "Linear kernel" if (s.get("kernel") or "rbf") == "rbf" else "RBF kernel", kernel="linear" if (s.get("kernel") or "rbf") == "rbf" else "rbf")]),
                key=rows_key(3, col=1), note="Out-of-sample accuracy under other test shares and kernels, half the predictors and halves of the sample."),
    "krls": dict(pre=ml_pre, diag=ols_benchmark_diag(), variants=lambda df, s: _ml_variants(df, s), key=rows_key(3, col=1), note="Out-of-sample accuracy under other test shares, half the predictors and halves of the sample."),
    "nnet": dict(pre=ml_pre, diag=ols_benchmark_diag(), variants=lambda df, s: _ml_variants(df, s), key=rows_key(3, col=1, prefix="Out-of-sample"), note="Out-of-sample accuracy under other test shares, half the predictors and halves of the sample."),
    "stacking": dict(pre=ml_pre, diag=ols_benchmark_diag(), variants=lambda df, s: _ml_variants(df, s), key=rows_key(4, col=1), note="Learner weights under other test shares, half the predictors and halves of the sample."),
    "classify": dict(pre=ml_pre, variants=lambda df, s: _ml_variants(df, s), key=rows_key(3, col=1), note="Out-of-sample classification accuracy under other test shares, half the predictors and halves of the sample."),
    "interpret": dict(pre=ml_pre, diag=ols_benchmark_diag(), variants=lambda df, s: [alt(df, s, "Gradient boosting" if (s.get("model") or "rf") == "rf" else "Random forest", model="gb" if (s.get("model") or "rf") == "rf" else "rf")] + _ml_variants(df, s),
                      key=rows_key(3, col=1), note="Permutation importance of the leading predictors with another learner, other test shares and halves of the sample."),
    "cluster": dict(pre=lambda df, s: [descriptives(df, _as_list(s.get("x")))] + ([collinearity(df, _as_list(s.get("x")))] if collinearity(df, _as_list(s.get("x"))) else []),
                    variants=lambda df, s: [alt(df, s, lab, method=m) for m, lab in (("kmeans", "k-means"), ("gmm", "Gaussian mixture"), ("ward", "Ward")) if m != (s.get("method") or "kmeans")] + _half_rows(df, s),
                    key=lambda r, s: [(x["label"], x["value"]) for x in r["summary"] if x["label"] not in ("Observations", "Variables")][:4], note="The number of clusters and their fit with other methods and on halves of the sample."),
    "dml_plr": dict(pre=ml_pre, diag=ols_benchmark_diag("Diagnostics of the linear regression of the outcome on the treatment and controls"),
                    variants=lambda df, s: [alt(df, s, f"{lab} learner", learner=l) for l, lab in (("lasso", "Lasso"), ("rf", "Random-forest")) if l != (s.get("learner") or "both")] + [alt(df, s, "10 folds", folds=10)] + _half_rows(df, s),
                    key=lambda r, s: first_estimate("DML estimate (first learner)")(r, s), note="The debiased effect with other learners, more folds and on halves of the sample."),
    "dml_irm": dict(pre=ml_pre, variants=lambda df, s: [alt(df, s, "Lasso learner", learner="lasso")] + [(l, d, _small(sv, trees=50)) for l, d, sv in _half_rows(df, s)],
                    key=lambda r, s: first_estimate("DML estimate")(r, s) + [(f"{rw[0]}", rw[1]) for t in r["tables"][:1] for rw in t["rows"][1:2]],
                    note="The debiased effect with a lasso learner and on halves of the sample (50 trees in the halves)."),
    "dml_iv": dict(pre=ml_pre, variants=lambda df, s: [alt(df, s, "Lasso learner", learner="lasso")] + [(l, d, _small(sv, trees=50)) for l, d, sv in _half_rows(df, s)],
                   key=lambda r, s: first_estimate("DML IV estimate")(r, s) + [(f"{rw[0]}", rw[1]) for t in r["tables"][:1] for rw in t["rows"][1:2]],
                   note="The debiased IV effect with a lasso learner and on halves of the sample (50 trees in the halves)."),
    "causal_forest": dict(pre=ml_pre, variants=lambda df, s: [(l, d, _small(sv, n_estimators=150, trees=50)) for l, d, sv in _half_rows(df, s)],
                          key=lambda r, s: rows_key(1)(r, s) + rows_key(2, prefix="Best linear predictor")(r, s),
                          note="The average effect and the heterogeneity test on halves of the sample (smaller forests in the variants)."),
    "hetero": dict(pre=lambda df, s: cs_pre(df, dict(s, covariates=_as_list(s.get("x")))), variants=lambda df, s: [alt(df, s, "3 groups", groups=3), alt(df, s, "5 groups", groups=5), alt(df, s, "10 splits", splits=10)] + _half_rows(df, s),
                   key=rows_key(3), note="The best linear predictor of the effect with other numbers of groups and splits and on halves of the sample."),
    "dsel": dict(pre=ml_pre, diag=ols_benchmark_diag("Diagnostics of the regression of the outcome on the treatment and all controls"),
                 variants=lambda df, s: [alt(df, s, "Looser penalty (c = 0.8)", c=0.8), alt(df, s, "Stricter penalty (c = 1.5)", c=1.5)] + _half_rows(df, s),
                 key=lambda r, s: [(f"Double selection: {c}", v) for tb in r["tables"][:1] for rw in tb["rows"] if str(rw[0]).startswith("Double selection (plug-in")
                                   for c, v in (("Estimate", rw[1]), ("Robust std. error", rw[2]), ("Controls", rw[5] if len(rw) > 5 else None))],
                 note="The post-double-selection effect under other penalty levels and on halves of the sample."),
}

for _cfg in CONFIG.values():                                     # keep each model's own tables, add the missing steps after them
    _cfg["add_only"] = True
