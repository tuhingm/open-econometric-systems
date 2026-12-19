"""Full paper chains for the panel estimators and the panel tests (batch 6).

The model's own tables stay exactly as they are; the steps a panel paper reports around them are added after them:
pre-tests on the data (descriptives, cross-section dependence, slope heterogeneity and, when the time dimension
allows, second-generation panel unit-root tests), residual diagnostics of the fixed-effects regression (serial
correlation, groupwise heteroskedasticity and cross-section dependence) where the model reports none, and a
robustness table that re-runs the model with one change per row."""
import numpy as np
import pandas as pd
from scipy import stats

from .core import f, table, test_row, tests_table
from .wf_upgrade import _as_list, _strip, alt, halves, summary_val, table_val
from . import wf_core as W


# ---------- data ----------

def _panel_frame(df, s, names):
    unit, time = s["unit"], s["time"]
    d = df[[unit, time] + [c for c in dict.fromkeys(names) if c in df]].copy()
    for c in names:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna()
    d["_u"] = d[unit].astype(str)
    d["_ti"] = pd.factorize(d[time].astype(str), sort=True)[0]
    return d.sort_values(["_u", "_ti"]).reset_index(drop=True)


def _xs(s):
    xs = _as_list(s.get("x")) + _as_list(s.get("endog")) + _as_list(s.get("x1")) + _as_list(s.get("x2"))
    return list(dict.fromkeys(v for v in xs if v))


def _n_periods(df, s):
    return df[s["time"]].nunique()


# ---------- pre-tests ----------

def panel_pre(df, s, names=None):
    from . import _panel_tests as PT
    names = names or ([s["y"]] + _xs(s))
    d = _panel_frame(df, s, names)
    names = [v for v in names if v in d]
    out = [W.descriptives(d, names, None)]
    T = d["_ti"].nunique()
    rows = []
    for v in names:
        wide = d.pivot_table(index="_ti", columns="_u", values=v).to_numpy(float)
        cd = PT._cd(wide)
        rows.append(test_row(f"Pesaran CD: {v}", cd[0], cd[1], f"mean |rho| = {f(cd[2], 3)}" if cd[0] is not None else "too few overlapping periods"))
    out.append(tests_table(rows, "Cross-section dependence of the variables",
                           "Pesaran (2004) CD, H0: no cross-section dependence. Strong dependence calls for Driscoll-Kraay errors, common-correlated-effects or factor models."))
    if T >= 10:
        ur = []
        for v in names:
            wide = d.pivot_table(index="_ti", columns="_u", values=v).to_numpy(float)
            try:
                lv, d1 = PT._cips(wide, 1), PT._cips(np.diff(wide, axis=0), 1)
            except Exception:
                lv = d1 = None
            ur.append([v, lv["stat"] if lv else None, lv["p"] if lv else None, d1["stat"] if d1 else None, d1["p"] if d1 else None])
        out.append(table("Panel unit-root tests (Pesaran CIPS, intercept, 1 lag)", ["Variable", "CIPS level", "p-value", "CIPS first difference", "p-value"], ur,
                         "H0: every unit has a unit root. CIPS allows for cross-section dependence. Non-stationary variables call for cointegration methods or differencing."))
    else:
        out[-1]["note"] += f" With {T} periods, panel unit-root tests are not informative and a short (micro) panel does not need them; the asymptotics run in the number of units."
    return out


# ---------- diagnostics ----------

def _within(a, codes):
    m = pd.Series(a).groupby(codes).transform("mean").to_numpy()
    return a - m


def fe_residuals(df, s, y, xs):
    d = _panel_frame(df, s, [y] + xs)
    Y = _within(d[y].to_numpy(float), d["_u"].to_numpy())
    X = np.column_stack([_within(d[c].to_numpy(float), d["_u"].to_numpy()) for c in xs]) if xs else np.zeros((len(d), 0))
    b = np.linalg.lstsq(X, Y, rcond=None)[0] if xs else np.zeros(0)
    return d, Y - X @ b


def wooldridge_ar1(d, y, xs):
    """Wooldridge (2002) test for first-order serial correlation in the idiosyncratic errors of a fixed-effects model."""
    g = d.groupby("_u")
    dy = g[y].diff().to_numpy()
    DX = np.column_stack([g[c].diff().to_numpy() for c in xs]) if xs else np.zeros((len(d), 0))
    ok = np.isfinite(dy) & (np.isfinite(DX).all(axis=1) if xs else True)
    b = np.linalg.lstsq(DX[ok], dy[ok], rcond=None)[0] if xs else np.zeros(0)
    u = np.full(len(d), np.nan)
    u[ok] = dy[ok] - (DX[ok] @ b if xs else 0)
    ul = pd.Series(u).groupby(d["_u"].to_numpy()).shift(1).to_numpy()
    m = np.isfinite(u) & np.isfinite(ul)
    if m.sum() < 10:
        return None
    x, z, cl = ul[m], u[m], d["_u"].to_numpy()[m]
    rho = float(x @ z / (x @ x))
    e = z - rho * x
    meat = sum((x[cl == c] @ e[cl == c]) ** 2 for c in np.unique(cl))
    G = len(np.unique(cl))
    se = np.sqrt(meat / (x @ x) ** 2 * G / (G - 1))
    F = float(((rho + 0.5) / se) ** 2)
    return test_row("Wooldridge serial correlation (first order)", F, stats.f.sf(F, 1, G - 1),
                    f"H0: no serial correlation; coefficient on lagged differenced residual = {f(rho, 3)} (-0.5 under H0)")


def modified_wald(d, e):
    """Greene's modified Wald test for groupwise heteroskedasticity in fixed-effects residuals."""
    W_, N = 0.0, 0
    s2 = float(np.mean(e ** 2))
    for c, idx in d.groupby("_u").indices.items():
        ei = e[idx]
        Ti = len(ei)
        if Ti < 3:
            continue
        si = float(np.mean(ei ** 2))
        Vi = float(np.sum((ei ** 2 - si) ** 2) / (Ti * (Ti - 1)))
        if Vi > 0:
            W_ += (si - s2) ** 2 / Vi
            N += 1
    return test_row("Modified Wald, groupwise heteroskedasticity", W_, stats.chi2.sf(W_, N), f"H0: equal error variance across the {N} units")


def panel_diag_rows(df, s, y, xs):
    from . import _panel_tests as PT
    d, e = fe_residuals(df, s, y, xs)
    rows = []
    try:
        r = wooldridge_ar1(d, y, xs)
        if r:
            rows.append(r)
    except Exception:
        pass
    try:
        groups = [e[idx] for idx in d.groupby("_u").indices.values() if len(idx) >= 3]
        bf = stats.levene(*groups, center="median")
        rows.append(test_row("Groupwise heteroskedasticity (Brown-Forsythe)", float(bf.statistic), float(bf.pvalue),
                             f"H0: equal error variance across the {len(groups)} units; valid in short panels"))
        if min(len(g) for g in groups) >= 30:                    # Greene's modified Wald is badly oversized with few periods
            rows.append(modified_wald(d, e))
    except Exception:
        pass
    try:
        wide = pd.DataFrame({"u": d["_u"], "t": d["_ti"], "e": e}).pivot_table(index="t", columns="u", values="e").to_numpy(float)
        cd = PT._cd(wide)
        if cd[0] is not None:
            rows.append(test_row("Pesaran CD on the residuals", cd[0], cd[1], f"H0: no cross-section dependence; mean |rho| = {f(cd[2], 3)}"))
    except Exception:
        pass
    return rows


def panel_diag(title="Residual diagnostics of the fixed-effects regression", note=None):
    def diag(df, s, base):
        y, xs = s["y"], [v for v in _xs(s) if v in df]
        rows = panel_diag_rows(df, s, y, xs)
        if not rows:
            return []
        return [tests_table(rows, title, note or "Residuals of the within (fixed-effects) regression of the dependent variable on the regressors. "
                                                 "Serial correlation and heteroskedasticity call for clustered errors; cross-section dependence for Driscoll-Kraay errors or common factors.")]
    return diag


def punit_diag(df, s, base):
    """First-generation panel unit-root tests assume independent units: test dependence in the first differences."""
    from . import _panel_tests as PT
    d = _panel_frame(df, s, [s["y"]])
    wide = d.pivot_table(index="_ti", columns="_u", values=s["y"]).to_numpy(float)
    cd = PT._cd(np.diff(wide, axis=0))
    if cd[0] is None:
        return []
    return [tests_table([test_row("Pesaran CD on the first differences", cd[0], cd[1], f"H0: independent units; mean |rho| = {f(cd[2], 3)}")],
                        "Is the independence assumption of the first-generation tests met?",
                        "A rejection means the Levin-Lin-Chu, IPS and Fisher tests are oversized; rely on CIPS (step 1) or the cross-sectionally demeaned row in step 5.")]


def dh_diag(df, s, base):
    """Residuals of the unit-by-unit Granger regressions: cross-section dependence and serial correlation."""
    from . import _panel_tests as PT
    from statsmodels.stats.diagnostic import acorr_ljungbox
    y, x = s["y"], _as_list(s.get("x"))[0]
    p = int(s.get("lags") or 1)
    d = _panel_frame(df, s, [y, x])
    res, lbp = {}, []
    for u, g in d.groupby("_u"):
        Y = g[y].to_numpy(float)
        X_ = g[x].to_numpy(float)
        if s.get("diff_y") == "yes":
            Y = np.diff(Y)
            X_ = X_[1:]
        if s.get("diff_x") == "yes":
            X_ = np.r_[np.nan, np.diff(X_)][-len(Y):]
        n = len(Y)
        if n <= 2 * p + 5:
            continue
        rows = np.arange(p, n)
        Z = np.column_stack([np.ones(len(rows))] + [Y[rows - j] for j in range(1, p + 1)] + [X_[rows - j] for j in range(1, p + 1)])
        ok = np.isfinite(Z).all(axis=1)
        e = Y[rows][ok] - Z[ok] @ np.linalg.lstsq(Z[ok], Y[rows][ok], rcond=None)[0]
        res[u] = pd.Series(e, index=g["_ti"].to_numpy()[rows][ok])
        lbp.append(float(acorr_ljungbox(e, lags=[min(4, len(e) // 4)], return_df=True)["lb_pvalue"].iloc[0]))
    rows_out = []
    if res:
        wide = pd.DataFrame(res).to_numpy(float)
        cd = PT._cd(wide)
        if cd[0] is not None:
            rows_out.append(test_row("Pesaran CD on the residuals", cd[0], cd[1], f"H0: independent units; mean |rho| = {f(cd[2], 3)}"))
        rows_out.append(test_row("Share of units with residual autocorrelation (Ljung-Box p < 0.05)", float(np.mean(np.array(lbp) < 0.05)), None,
                                 "Around 0.05 if the lag order is adequate; higher calls for more lags"))
    return [tests_table(rows_out, f"Residual diagnostics of the unit regressions of {y} on lags of {y} and {x}",
                        "Cross-section dependence distorts the Dumitrescu-Hurlin Z-bar; the bootstrap version of the test is the remedy.")] if rows_out else []


# ---------- robustness ----------

def first_rows_key(prefix=None, k=4, col=1, names=None):
    """The model's leading coefficients: rows of its first table (or the first table whose title starts with prefix)."""
    def key(r, s):
        t = None
        for tb in r.get("tables", []):
            if tb["title"].startswith("Step "):
                continue
            if prefix is None or _strip(tb["title"]).startswith(prefix):
                t = tb
                break
        if t is None:
            return []
        want = names(s) if names else None
        rows = [rw for rw in t["rows"] if (want is None or str(rw[0]) in want)][:k]
        return [(f"{rw[0]}", rw[col] if len(rw) > col else None) for rw in rows]
    return key


def _drop_x(df, s, n=2, key="x"):
    xs = _as_list(s.get(key))
    if len(xs) < 2:
        return []
    return [alt(df, s, f"Without {v}", **{key: [w for w in xs if w != v]}) for v in xs[:n]]


def _time_halves(df, s):
    return halves(df, s) if _n_periods(df, s) >= 10 else []


def _unit_halves(df, s):
    return halves(df, s, "units")


def _cov_alt(df, s, default="clustered"):
    cur = s.get("cov") or default
    return [alt(df, s, "Driscoll-Kraay errors", cov="dk")] if cur != "dk" else [alt(df, s, "Clustered errors", cov="clustered")]


def _static(extra=None):
    def v(df, s):
        out = _cov_alt(df, s) + (extra(df, s) if extra else []) + _drop_x(df, s) + _unit_halves(df, s) + _time_halves(df, s)
        return out
    return v


def _toggle(key, label_on, label_off, on="yes", off="no", default="no"):
    def v(df, s):
        cur = s.get(key) or default
        return [alt(df, s, label_on if cur == off else label_off, **{key: on if cur == off else off})]
    return v


def _boot_small(s, **caps):
    t = dict(s)
    for k, cap in caps.items():
        if k in t or True:
            t[k] = min(int(t.get(k) or cap), cap)
    return t


def COEF(prefix=None):
    """Coefficients on the regressors, plus the standard error of the first one (so a change of errors shows)."""
    base = first_rows_key(prefix, names=lambda s: _xs(s))
    se = first_rows_key(prefix, k=1, col=2, names=lambda s: _xs(s)[:1])

    def key(r, s):
        return base(r, s) + [(f"s.e. {k}", v) for k, v in se(r, s)]
    return key

CONFIG = {
    "pols": dict(pre=panel_pre, diag=panel_diag(), variants=_static(), key=COEF(), note="Coefficients under other standard errors, without one regressor and on halves of the units and periods."),
    "fe": dict(pre=panel_pre, diag=panel_diag(), variants=_static(_toggle("time_effects", "With time effects", "Without time effects")), key=COEF(),
               note="Coefficients with and without time effects, other standard errors, one regressor left out and halves of the sample."),
    "re": dict(pre=panel_pre, diag=panel_diag(), variants=_static(), key=COEF(), note="Coefficients under other standard errors, without one regressor and on halves of the sample."),
    "fd": dict(pre=panel_pre, diag=panel_diag(), variants=lambda df, s: [alt(df, s, "Clustered errors", cov="clustered") if (s.get("cov") or "dk") == "dk" else alt(df, s, "Driscoll-Kraay errors", cov="dk")]
               + _drop_x(df, s) + _unit_halves(df, s) + _time_halves(df, s), key=first_rows_key(k=4), note="Coefficients under other standard errors, without one regressor and on halves of the sample."),
    "fedk": dict(pre=panel_pre, diag=panel_diag(), variants=lambda df, s: _toggle("time_effects", "With time effects", "Without time effects")(df, s)
                 + [alt(df, s, "Bandwidth 1", bandwidth=1), alt(df, s, "Bandwidth 5", bandwidth=5)] + _drop_x(df, s) + _unit_halves(df, s) + _time_halves(df, s),
                 key=COEF(), note="Coefficients with and without time effects, other Driscoll-Kraay bandwidths, one regressor left out and halves of the sample."),
    "pcse": dict(pre=panel_pre, diag=panel_diag(), variants=lambda df, s: [alt(df, s, lab, corr=c) for c, lab in (("none", "No serial correlation"), ("ar1", "Common AR(1)"), ("psar1", "Panel-specific AR(1)")) if c != (s.get("corr") or "none")]
                 + _toggle("unit_effects", "With unit effects", "Without unit effects")(df, s) + _unit_halves(df, s) + _time_halves(df, s),
                 key=COEF(), note="Coefficients under other error structures, with unit effects and on halves of the sample."),
    "fgls": dict(pre=panel_pre, diag=panel_diag(), variants=lambda df, s: [alt(df, s, lab, panels=p) for p, lab in (("iid", "Homoskedastic panels"), ("het", "Heteroskedastic panels"), ("corr", "Correlated panels")) if p != (s.get("panels") or "het")]
                 + [alt(df, s, lab, corr=c) for c, lab in (("none", "No serial correlation"), ("ar1", "Common AR(1)")) if c != (s.get("corr") or "none")] + _unit_halves(df, s)
                 + (_time_halves(df, s) if (s.get("panels") or "het") != "corr" else []),
                 key=COEF(), note="Coefficients under other covariance structures and on halves of the sample."),
    "diff_gmm": dict(pre=panel_pre, variants=lambda df, s: [alt(df, s, "Collapsed instruments" if (s.get("collapse") or "no") == "no" else "Uncollapsed instruments", collapse="yes" if (s.get("collapse") or "no") == "no" else "no"),
                                                           alt(df, s, "Instruments from lag 3", gmm_first=3), alt(df, s, "At most 3 lags as instruments", gmm_last=3)] + _unit_halves(df, s),
                     key=first_rows_key(k=4), note="Leading coefficients with collapsed instruments, a later first instrument lag, fewer instrument lags and on halves of the firms."),
    "sys_gmm": dict(pre=panel_pre, variants=lambda df, s: [alt(df, s, "Collapsed instruments" if (s.get("collapse") or "no") == "no" else "Uncollapsed instruments", collapse="yes" if (s.get("collapse") or "no") == "no" else "no"),
                                                          alt(df, s, "One-step" if (s.get("steps") or "two") == "two" else "Two-step", steps="one" if (s.get("steps") or "two") == "two" else "two"),
                                                          alt(df, s, "Difference GMM", equations="difference"), alt(df, s, "At most 2 lags as instruments", gmm_last=2)] + _unit_halves(df, s),
                    key=lambda r, s: first_rows_key(k=4)(r, s) + [("Persistence", summary_val(r, "Persistence (sum of lags)"))],
                    note="Leading coefficients and persistence with collapsed instruments, one-step weights, difference GMM, fewer instrument lags and halves of the firms. Persistence between OLS and fixed effects is the usual sanity check."),
    "mg": dict(pre=panel_pre, diag=panel_diag(), variants=lambda df, s: [alt(df, s, "CCE mean group" if (s.get("method") or "mg") == "mg" else "Mean group", method="cce" if (s.get("method") or "mg") == "mg" else "mg"),
                                                                       _toggle("trend", "With unit trends", "Without unit trends")(df, s)[0]] + _unit_halves(df, s) + _time_halves(df, s),
               key=COEF(), note="Mean-group coefficients with common correlated effects, unit trends and on halves of the sample."),
    "pmg": dict(pre=panel_pre, diag=panel_diag(), variants=lambda df, s: _drop_x(df, s) + _unit_halves(df, s) + _time_halves(df, s),
                key=lambda r, s: first_rows_key("Pooled mean group: long-run", names=lambda s: _xs(s))(r, s) + [("PMG speed of adjustment", summary_val(r, "PMG speed of adjustment"))],
                note="PMG long-run coefficients and the speed of adjustment without one regressor and on halves of the sample. The model already reports MG and DFE beside PMG."),
    "pfmols": dict(pre=panel_pre, diag=panel_diag(), variants=lambda df, s: [alt(df, s, "Unit trends" if (s.get("trend") or "c") == "c" else "Constant only", trend="ct" if (s.get("trend") or "c") == "c" else "c")]
                   + _drop_x(df, s) + _unit_halves(df, s) + _time_halves(df, s),
                   key=COEF(), note="Group-mean long-run coefficients with unit trends, without one regressor and on halves of the sample."),
    "gvar": dict(pre=lambda df, s: panel_pre(df, s, _as_list(s.get("vars"))),
                 variants=lambda df, s: [alt(df, s, "2 domestic lags", p=2), alt(df, s, "2 foreign lags", q=2),
                                         alt(df, s, "In differences" if (s.get("form") or "levels") == "levels" else "In levels", form="differences" if (s.get("form") or "levels") == "levels" else "levels")] + _time_halves(df, s),
                 key=lambda r, s: [(f"{rw[0]}, {rw[1]}", rw[2]) for t in r["tables"][:1] for rw in t["rows"][:4]],
                 note="Contemporaneous foreign effects in the country models under other lag orders, in differences and on halves of the sample."),
    "plp": dict(pre=lambda df, s: panel_pre(df, s, [s["y"], s["shock"]] + _as_list(s.get("controls"))),
                diag=lambda df, s, b: panel_diag("Residual diagnostics of the horizon-0 regression")(df, dict(s, x=[s["shock"]] + _as_list(s.get("controls")) + _as_list(s.get("contemp"))), b),
                variants=lambda df, s: [alt(df, s, f"{max(int(s.get('lags') or 2) - 1, 1)} lag(s)", lags=max(int(s.get("lags") or 2) - 1, 1)), alt(df, s, f"{int(s.get('lags') or 2) + 1} lags", lags=int(s.get("lags") or 2) + 1),
                                        alt(df, s, "Two-way effects" if (s.get("effects") or "unit") != "twoway" else "Unit effects", effects="twoway" if (s.get("effects") or "unit") != "twoway" else "unit"),
                                        alt(df, s, "Driscoll-Kraay errors" if (s.get("cov") or "clustered") != "dk" else "Clustered errors", cov="dk" if (s.get("cov") or "clustered") != "dk" else "clustered")] + _unit_halves(df, s),
                key=lambda r, s: [(f"Response, h = {h}", next((rw[1] for t in r["tables"][:1] for rw in t["rows"] if str(rw[0]) == str(h)), None)) for h in (0, 2, 4)],
                note="The response at horizons 0, 2 and 4 under other lags, effects and standard errors, and on halves of the units."),
    "pthresh": dict(pre=lambda df, s: panel_pre(df, s, [s["y"]] + _xs(s) + _as_list(s.get("threshold"))),
                    diag=panel_diag("Residual diagnostics of the linear fixed-effects model (the null of the threshold test)"),
                    variants=lambda df, s: [alt(df, _boot_small(s, boot=100), "Trimming 10%", trim=0.10), alt(df, _boot_small(s, boot=100), "One threshold at most", max_thresholds="1")]
                    + [(l, d, _boot_small(sv, boot=100)) for l, d, sv in _unit_halves(df, s)],
                    key=lambda r, s: [(f"Threshold {rw[0]}", rw[1]) for t in r["tables"] if _strip(t["title"]).startswith("Estimated thresholds") for rw in t["rows"][:2]]
                    + [(f"Test: {rw[0]}", rw[1]) for t in r["tables"][:1] for rw in t["rows"][:2]],
                    note="Estimated thresholds and the threshold tests (bootstrap with 100 draws in the variants)."),
    "hausman_taylor": dict(pre=lambda df, s: panel_pre(df, s, [s["y"]] + _as_list(s.get("x1")) + _as_list(s.get("x2"))),
                           diag=lambda df, s, b: panel_diag()(df, dict(s, x=_as_list(s.get("x1")) + _as_list(s.get("x2"))), b),
                           variants=lambda df, s: _unit_halves(df, s) + _time_halves(df, s),
                           key=first_rows_key(k=6, col=2), note="Hausman-Taylor coefficients on halves of the sample."),
    "cre": dict(pre=panel_pre, diag=panel_diag(), variants=lambda df, s: _toggle("time_effects", "With time effects", "Without time effects", default="yes")(df, s) + _drop_x(df, s) + _unit_halves(df, s) + _time_halves(df, s),
                key=first_rows_key(k=5), note="Coefficients with and without time effects, without one regressor and on halves of the sample."),
    "ife": dict(pre=panel_pre, diag=panel_diag(), variants=lambda df, s: [alt(df, s, f"{k} factor(s)", factors=k) for k in (1, 3) if k != int(s.get("factors") or 2)]
                + [alt(df, s, "Unit effects only" if (s.get("effects") or "twoway") == "twoway" else "Two-way effects", effects="unit" if (s.get("effects") or "twoway") == "twoway" else "twoway")] + _unit_halves(df, s) + _time_halves(df, s),
                key=COEF(), note="Coefficients with other numbers of factors, other additive effects and on halves of the sample."),
    "twfe": dict(pre=panel_pre, diag=panel_diag(), variants=lambda df, s: [(l, d, _boot_small(sv, boot=99, placebo=50)) for l, d, sv in _unit_halves(df, s) + _time_halves(df, s)],
                 key=lambda r, s: [(f"{rw[0]}: {c}", rw[j]) for t in r["tables"] if _strip(t["title"]).startswith("Coefficients under three sets") for rw in t["rows"][:2] for j, c in enumerate(t["columns"][1:3], 1)],
                 note="Coefficients under the alternative sets of effects on halves of the sample (bootstrap and placebo draws reduced in the variants)."),
    "dpthresh": dict(pre=lambda df, s: panel_pre(df, s, [s["y"]] + _xs(s) + _as_list(s.get("tvar"))),
                     variants=lambda df, s: [alt(df, _boot_small(s, boot=49), "Trimming 10%", trim=0.10), alt(df, _boot_small(s, boot=49), "Trimming 25%", trim=0.25)]
                     + [(l, d, _boot_small(sv, boot=49)) for l, d, sv in _unit_halves(df, s)],
                     key=lambda r, s: [(f"{rw[0]}", rw[1]) for t in r["tables"] if _strip(t["title"]).startswith("Threshold") for rw in t["rows"][:2]]
                     + [(f"{rw[0]}", rw[1]) for t in r["tables"] if _strip(t["title"]).startswith("Estimates at the") for rw in t["rows"][:3]],
                     note="The threshold and the regime coefficients under other trimming and on halves of the units (bootstrap with 49 draws in the variants)."),
    "pquant": dict(pre=panel_pre, diag=panel_diag("Residual diagnostics of the fixed-effects mean regression"),
                   variants=lambda df, s: [(l, d, _boot_small(sv, boot=20)) for l, d, sv in _toggle("time_effects", "With time effects", "Without time effects", default="yes")(df, s) + _unit_halves(df, s)],
                   key=lambda r, s: [(f"{rw[0]}, q{rw[1]}", rw[2]) for t in r["tables"][:1] for rw in t["rows"] if float(rw[1]) in (0.1, 0.5, 0.9)][:6],
                   note="The coefficient by quantile with and without time effects and on halves of the units (20 bootstrap draws in the variants, which affects only the standard errors)."),
    "spatial": dict(pre=panel_pre, diag=panel_diag("Residual diagnostics of the non-spatial fixed-effects regression"),
                    variants=lambda df, s: ([alt(df, s, "3 nearest neighbours", knn=3), alt(df, s, "8 nearest neighbours", knn=8)] if s.get("lat") and not s.get("neighbours") else []) + _drop_x(df, s) + _time_halves(df, s),
                    key=lambda r, s: [(f"{rw[0]}: {c}", rw[j]) for t in r["tables"] if _strip(t["title"]).startswith("Coefficients") for rw in t["rows"][:2] for j, c in enumerate(t["columns"][1:4], 1)],
                    note="SAR, SEM and SDM coefficients with other neighbour sets, without one regressor and on halves of the periods."),
    # ---- panel tests ----
    "punitroot": dict(pre=lambda df, s: panel_pre(df, s, [s["y"]])[:2], diag=punit_diag,
                      variants=lambda df, s: [alt(df, s, "Constant and trend" if (s.get("trend") or "c") == "c" else "Constant only", trend="ct" if (s.get("trend") or "c") == "c" else "c"),
                                              alt(df, s, "Lags by BIC" if (s.get("ic") or "aic") == "aic" else "Lags by AIC", ic="bic" if (s.get("ic") or "aic") == "aic" else "aic"),
                                              alt(df, s, "Cross-sectionally demeaned" if (s.get("demean") or "no") == "no" else "Not demeaned", demean="yes" if (s.get("demean") or "no") == "no" else "no"),
                                              alt(df, s, "Maximum lag 4", maxlag=4)] + _unit_halves(df, s),
                      key=lambda r, s: [(f"{rw[0]}: p", rw[3] if len(rw) > 3 else None) for t in r["tables"][:1] for rw in t["rows"][:5]],
                      note="p-values of the panel unit-root tests with a trend, other lag choices, cross-sectional demeaning and on halves of the units. Cross-sectional demeaning is the simple remedy for dependence in first-generation tests."),
    "dh_causality": dict(pre=lambda df, s: panel_pre(df, s, [s["y"]] + _as_list(s.get("x"))), diag=dh_diag,
                         variants=lambda df, s: [alt(df, s, "2 lags", lags=2), alt(df, s, "3 lags", lags=3),
                                                 alt(df, s, "Both series differenced", diff_y="yes", diff_x="yes")] + _unit_halves(df, s),
                         key=lambda r, s: [(f"{rw[0]}: W-bar", rw[1]) for t in r["tables"][:1] for rw in t["rows"][:2]] + [(f"{rw[0]}: p (Z-bar)", rw[3]) for t in r["tables"][:1] for rw in t["rows"][:2]],
                         note="Dumitrescu-Hurlin statistics with more lags, in differences and on halves of the units. The test assumes stationary series: see the CIPS pre-tests."),
}

for _cfg in CONFIG.values():                                     # keep each model's own tables, add the missing steps after them
    _cfg["add_only"] = True
