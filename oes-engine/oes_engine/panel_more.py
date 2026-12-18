"""More panel estimators: system GMM (Blundell-Bond) and long-run estimators for heterogeneous cointegrated panels
(augmented mean group, and group-mean panel FMOLS and CCR)."""
import numpy as np
import pandas as pd
from scipy import stats

from .core import OESError, as_list, chart, coef_table, f, int_option, need, result, stat, table, test_row, tests_table
from .panel import _panel
from . import _sys_gmm


def _yes(spec, key, default="no"):
    return str(spec.get(key, default)).lower() in ("yes", "true", "1")


# ------------------------------------------------------------------------------------------------ system GMM
def sys_gmm(df, spec):
    y = need(spec, "y", "dependent variable")
    x = as_list(spec.get("x"))
    endog = as_list(spec.get("endog"))
    if set(x) & set(endog):
        raise OESError("A regressor cannot be both exogenous and endogenous.")
    if y in x + endog:
        raise OESError("The dependent variable enters through its own lags; do not list it as a regressor.")
    d, unit, time, N, T = _panel(df, spec, [y], extra=x + endog)
    lags = int_option(spec, "lags_y", 1, 1, 4, "Lags of the dependent variable")
    first = int_option(spec, "gmm_first", 2, 2, 10, "First instrument lag")
    last = spec.get("gmm_last")
    last = None if last in (None, "", "all") else int_option(spec, "gmm_last", 4, first, 30, "Last instrument lag")
    collapse = _yes(spec, "collapse")
    steps = 1 if str(spec.get("steps", "two")).lower() in ("one", "1") else 2
    dummies = _yes(spec, "time_dummies", "yes")
    level = str(spec.get("equations", "system")) != "difference"
    kind = "System GMM" if level else "Difference GMM"
    dd = d.assign(_tt=d["_ti"].astype(int))
    try:
        r = _sys_gmm.sys_gmm(dd, unit="_u", time="_tt", y=y, lags_y=lags, exog=x, endog=endog, gmm_lags=(first, last),
                             collapse=collapse, steps=steps, level=level, dummies=dummies)
    except (ValueError, np.linalg.LinAlgError) as e:
        raise OESError(f"{kind} could not be estimated: {e}")
    tb = r["table"]
    keep = [i for i in tb.index if not str(i).startswith("t_")]
    h, dfh, ph = r["hansen"]
    s, dfs, ps = r["sargan"]
    rows = [test_row("Arellano-Bond AR(1) in differences", r["ar1"][0], r["ar1"][1], "expected to reject"),
            test_row("Arellano-Bond AR(2) in differences", r["ar2"][0], r["ar2"][1], "H0: no second-order serial correlation (needed)"),
            test_row(f"Hansen J ({dfh} df)", h, ph, "H0: instruments valid; robust to heteroskedasticity; p near 1 hints at too many instruments"),
            test_row(f"Sargan ({dfs} df)", s, ps, "H0: instruments valid; not robust, weakened by many instruments")]
    for label, j_sub, df_sub, p_sub, dj, ddf, pdj in r["diff_hansen"]:
        if not np.isfinite(dj):
            kc = len(r["beta"])
            rows.append([f"Difference-in-Hansen: {label} ({ddf} df)", "not computed", "",
                         f"without this group only {df_sub + kc} instruments would remain for {kc} coefficients, "
                         "so the restricted model is not over-identified"])
            continue
        rows.append(test_row(f"Difference-in-Hansen: {label} ({ddf} df)", dj, pdj, f"H0: this subset is valid; Hansen without it = {f(j_sub, 3)} ({df_sub} df)"))
    est = "two-step with Windmeijer-corrected standard errors" if steps == 2 else "one-step with robust standard errors"
    lr = None
    lag_names = [n for n in keep if str(n).startswith("L") and str(n).endswith("." + y)]
    rho = sum(float(tb.loc[n, "coef"]) for n in lag_names)
    notes = [f"System GMM (Arellano and Bover 1995; Blundell and Bond 1998), {est}. The differenced equations use lagged levels as "
             "instruments and the level equations use lagged differences, which requires that changes in the instrumenting "
             "variables are uncorrelated with the fixed effects."] if level else [
             f"Difference GMM (Arellano and Bond 1991), {est}, estimated with the same instruments for the differenced equations as "
             "the system estimator, for comparison."]
    if endog:
        notes.append("Endogenous regressors (" + ", ".join(endog) + ") are instrumented GMM-style like the lagged dependent variable; "
                     "the exogenous regressors and the time dummies are their own instruments.")
    if dummies:
        notes.append("Time dummies are included (the first period is the base) but not shown.")
    if r["instruments"] > r["units"]:
        notes.append(f"There are more instruments ({r['instruments']}) than units ({r['units']}): the Hansen test is weak and the "
                     "two-step standard errors can be too small. Collapse the instruments or limit the lags (Roodman 2009).")
    tabs = [coef_table(keep, tb.loc[keep, "coef"].values, tb.loc[keep, "std err"].values, dist="z", title=f"{kind} estimates ({est})"),
            tests_table(rows, "Specification tests")]
    if abs(rho) < 1 and x + endog:
        names = x + endog
        lrv = [float(tb.loc[v, "coef"]) / (1 - rho) for v in names]
        # delta method for b / (1 - rho)
        idx = {n: j for j, n in enumerate(r["names"])}
        V = r["V"]
        se = []
        for v, b in zip(names, lrv):
            g = np.zeros(len(r["names"]))
            g[idx[v]] = 1 / (1 - rho)
            for n in lag_names:
                g[idx[n]] = float(tb.loc[v, "coef"]) / (1 - rho) ** 2
            se.append(float(np.sqrt(max(g @ V @ g, 0))))
        tabs.append(coef_table(names, lrv, se, dist="z", title="Implied long-run effects",
                               note="Coefficient / (1 - sum of the lagged-dependent coefficients); delta-method standard errors."))
        lr = dict(zip(names, lrv))
    summary = [stat("Observations (differenced eqs.)", r["nobs"]), stat("Units", r["units"]), stat("Instruments", r["instruments"]),
               stat("Persistence (sum of lags)", float(rho))]
    _go = None
    try:
        from . import _fitstats as FS
        _go = FS.stats_block(f"Blundell-Bond system GMM, {est}", y,
                             [["Number of instruments", r["instruments"]], ["Hansen J statistic", f(h, 4)], ["Prob > chi2", f(ph, 4)],
                              ["AR(1) z", f(r["ar1"][0], 4)], ["AR(2) z", f(r["ar2"][0], 4)]],
                             [["Obs. (differenced eqs.)", r["nobs"]], ["Obs. (level eqs.)", r["nobs_level"]], ["Number of groups", r["units"]],
                              ["Instruments / groups", f(r["instruments"] / r["units"], 3)]],
                             "A ratio of instruments to groups above 1 weakens the Hansen test (Roodman 2009).")
    except Exception:
        _go = None
    out = result("sys_gmm", f"{kind}: {y}", r["nobs"], summary, tabs, notes=notes)
    if _go:
        out["estimation_output"] = _go
    return out


# ------------------------------------------------------------------------------------------------ long-run estimators
def _unit_names(d, unit):
    return d.drop_duplicates("_u").set_index("_u")[unit].astype(str)


def pfmols(df, spec):
    from . import _panel_lr
    y = need(spec, "y", "dependent variable")
    x = as_list(need(spec, "x", "regressors"))
    d, unit, time, N, T = _panel(df, spec, [y] + x)
    trend = "ct" if str(spec.get("trend", "c")) == "ct" else "c"
    main = str(spec.get("method", "fmols")).lower()
    if main not in ("fmols", "ccr"):
        main = "fmols"
    res = {}
    for m in ("fmols", "ccr"):
        try:
            res[m] = _panel_lr.group_mean(d, "_u", y, x, m, trend)
        except (ValueError, np.linalg.LinAlgError) as e:
            raise OESError(f"Group-mean {m.upper()} could not be estimated: {e}")
    lab = {"fmols": "FMOLS", "ccr": "CCR"}
    names = _unit_names(d, unit)
    tabs = []
    for m in [main] + [k for k in ("fmols", "ccr") if k != main]:
        r = res[m]
        tabs.append(coef_table(x, r["beta"], r["se_mg"], dist="z", stat=r["t"],
                               title=f"Group-mean panel {lab[m]} (Pedroni): long-run coefficients",
                               note="Coef. = average of the unit estimates; the z column is Pedroni's group-mean t "
                                    "(sum of unit t statistics / sqrt(N)); Std. err. and the interval use the spread of the "
                                    "unit estimates (s.d. / sqrt(N))."))
    r = res[main]
    unit_rows = []
    for (i, n, bw, om), b, t in zip(r["units"], r["unit_beta"], r["unit_t"]):
        unit_rows.append([names.get(i, str(i)), n, int(bw)] + [f(v) for pair in zip(b, t) for v in pair])
    cols_ = ["Unit", "Obs.", "Bandwidth"] + [c for v in x for c in (f"{v}", f"t({v})")]
    tabs.append(table(f"Unit-by-unit {lab[main]} estimates", cols_, unit_rows,
                      "Bartlett kernel long-run covariances with the Newey-West (1994) automatic bandwidth."))
    s = pd.Series(r["unit_beta"][:, 0], index=[names.get(i, str(i)) for i, *_ in r["units"]]).sort_values()
    charts = [chart(f"Unit {lab[main]} coefficients on {x[0]} (sorted)", list(s.index), [(x[0], s.values)], "unit", "coefficient", kind="bar")]
    notes = [f"Group-mean panel {lab[main]} (Pedroni 2000, 2001): {lab[main]} is run unit by unit "
             + ("(Phillips and Hansen 1990)" if main == "fmols" else "(Park 1992)")
             + ", which corrects the cointegrating regression for endogeneity and serial correlation, and the unit estimates "
             "are averaged. The estimator assumes that the variables are I(1) and cointegrated in every unit; test that first "
             "(Panel cointegration tests).",
             "Deterministic terms: " + ("unit constant and unit trend." if trend == "ct" else "unit constant.")]
    summary = [stat("Units", r["n"]), stat("Periods", T), stat(f"Group-mean {lab[main]}: {x[0]}", float(r["beta"][0])),
               stat(f"Group-mean t: {x[0]}", float(r["t"][0]))]
    return result("pfmols", f"Group-mean panel {lab[main]}: {y}", len(d), summary, tabs, charts, notes)


def amg(df, spec):
    from . import _panel_lr
    y = need(spec, "y", "dependent variable")
    x = as_list(need(spec, "x", "regressors"))
    d, unit, time, N, T = _panel(df, spec, [y] + x)
    imposed = str(spec.get("cdp", "regressor")) == "imposed"
    trend = _yes(spec, "trend")
    try:
        r = _panel_lr.amg(d, "_u", "_ti", y, x, imposed=imposed, trend=trend)
    except (ValueError, np.linalg.LinAlgError) as e:
        raise OESError(f"AMG could not be estimated: {e}")
    names = list(r["coef"].index)
    U = r["units"]
    tabs = [coef_table(names, r["coef"].values, r["se"].values, dist="z", title="Augmented mean group (AMG) estimates",
                       note="Averages of the unit estimates; nonparametric standard errors (s.d. of the unit estimates / sqrt(N)). "
                            "cdp is the coefficient on the common dynamic process.")]
    dist = [[v, f(U[v].mean()), f(U[v].median()), f(U[v].std()), f(U[v].min()), f(U[v].max()), f((U[v] > 0).mean(), 3)] for v in x]
    tabs.append(table("Distribution of unit slopes", ["Variable", "Mean", "Median", "S.d.", "Min", "Max", "Share > 0"], dist))
    # mean group without the common process, for comparison
    from . import _panel_core
    try:
        mg = _panel_core.mean_group(d.assign(_tt=d["_ti"]), "_u", "_tt", y, x, trend=trend)
        tabs.append(coef_table(list(mg["table"].index), mg["table"]["coef"].values, mg["table"]["std err"].values, dist="z",
                               title="For comparison: mean group without the common process (Pesaran-Smith)"))
    except Exception:
        pass
    from .panel import _long_panel_tests
    tabs.append(tests_table(_long_panel_tests(d, unit, y, x), "Cross-sectional dependence and slope heterogeneity"))
    times = d.drop_duplicates("_ti").sort_values("_ti")[time].tolist()
    mu = r["mu"]
    charts = [chart("Common dynamic process (year effects from the first-difference regression)", times, [("common dynamic process", mu.values)], time, "level")]
    unames = _unit_names(d, unit)
    s = U[x[0]].sort_values()
    charts.append(chart(f"Unit slopes of {x[0]} (sorted)", [unames.get(i, str(i)) for i in s.index], [(x[0], s.values)], "unit", "slope", kind="bar"))
    notes = ["Augmented mean group (Eberhardt and Teal 2010; Bond and Eberhardt 2013). Stage 1: a pooled regression in first "
             "differences with first-differenced year dummies; the dummy coefficients trace the common dynamic process, an "
             "estimate of the unobserved common factors. Stage 2: unit-by-unit regressions in levels "
             + ("of y minus the common process (imposed with a unit coefficient)" if imposed else "with the common process as an extra regressor")
             + (" and a unit trend" if trend else "") + "; the unit slopes are averaged."]
    summary = [stat("Units", r["n"]), stat("Periods", T), stat(f"AMG: {x[0]}", float(r["coef"][x[0]])),
               stat("Average unit RMSE", float(r["rmse"]))]
    return result("amg", f"Augmented mean group: {y}", len(d), summary, tabs, charts, notes)


# ------------------------------------------------------------------------------------------------ global VAR
def gvar(df, spec):
    from . import _gvar
    v = as_list(need(spec, "vars", "variables of each country model"))
    size = spec.get("weights") or ""
    size = "" if size in ("equal", "none") else size
    if size and size in v:
        raise OESError("The weight (size) variable should not also be a model variable.")
    d, unit, time, N, T = _panel(df, spec, v, extra=[size] if size else [])
    if N < 3:
        raise OESError("A global VAR needs at least three units.")
    p = int_option(spec, "p", 1, 1, 4, "Lags of the domestic variables")
    q = int_option(spec, "q", 1, 0, 4, "Lags of the foreign variables")
    trend = _yes(spec, "trend")
    diff = str(spec.get("form", "levels")) == "differences"
    H = int_option(spec, "horizon", 10, 1, 40, "Impulse-response horizon")
    k = len(v)
    names = _unit_names(d, unit)
    # balanced block: periods present for every unit
    wide = d.pivot(index="_ti", columns="_u", values=v)
    wide = wide.dropna()
    if size:
        s = d.pivot(index="_ti", columns="_u", values=size).loc[wide.index].mean()
        if (s <= 0).any() or s.isna().any():
            raise OESError("The weight variable must be positive for every unit.")
        s = s.sort_index().to_numpy()
    else:
        s = None
    Xa = np.stack([wide[c].to_numpy() for c in v], axis=2)          # T x N x k (columns sorted by unit code)
    periods = d.drop_duplicates("_ti").set_index("_ti").loc[wide.index, time].tolist()
    X0 = Xa                                                          # levels, kept for the correlation table
    if diff:
        Xa = np.diff(Xa, axis=0)
        periods = periods[1:]
    Tn = Xa.shape[0]
    nreg = 1 + trend + k * p + k * (q + 1)
    if Tn - max(p, q) <= nreg + 2:
        raise OESError(f"Each country model has {nreg} regressors per equation but only {Tn - max(p, q)} usable periods "
                       "(after dropping periods missing for any unit). Use fewer lags or variables.")
    W = _gvar.weights(range(N), s)
    try:
        g = _gvar.build(Xa, W, p=p, q=q, trend=trend)
    except np.linalg.LinAlgError as e:
        raise OESError(f"The global VAR could not be estimated: {e}")
    # shock
    su = str(spec.get("shock_unit") or names.iloc[0])
    lookup = {str(n): i for i, n in names.items()}
    if su not in lookup:
        raise OESError(f"Shock unit '{su}' is not in the data.")
    sv = spec.get("shock_var") or v[0]
    if sv not in v:
        raise OESError(f"Shock variable '{sv}' is not one of the model variables.")
    ui, vi = lookup[su], v.index(sv)
    R = _gvar.girf(g, ui * k + vi, H)                               # (H+1) x Nk
    lab = lambda i, j: f"{names[i]}: {v[j]}"
    tabs = []
    # impact elasticities of domestic on foreign variables
    rows = []
    for i in range(N):
        e = g["ests"][i]
        for j in range(k):
            c = e["names"].index(f"x*{j}")
            b, se = e["B"][c, j], e["se"][c, j]
            rows.append([names[i], v[j], f(b), f(se), f(b / se), f(2 * stats.t.sf(abs(b / se), e["dof"]), 4), f(e["r2"][j], 3)])
    tabs.append(table("Country models: contemporaneous effect of the foreign variable on its domestic counterpart",
                      ["Unit", "Variable", "Impact elasticity", "Std. err.", "t", "p", "R-squared"], rows,
                      note="Coefficient on x*(t) in each VARX*(p, q) equation; OLS standard errors."))
    # responses
    hs = sorted({0, 1, min(2, H), min(4, H), H})
    tabs.append(table(f"Generalised impulse responses to a one s.d. shock in {su}: {sv}",
                      ["Response of"] + [f"h={h}" for h in hs],
                      [[lab(i, j)] + [f(R[h, i * k + j]) for h in hs] for i in range(N) for j in range(k)]))
    # cross-section correlations (Dees et al. 2007, Table 2)
    def avg_corr(A):
        out = []
        for j in range(k):
            C = np.corrcoef(A[:, :, j].T)
            out.append((C.sum() - N) / (N * (N - 1)))
        return out
    lev = avg_corr(X0)
    dif = avg_corr(np.diff(X0, axis=0))
    res = avg_corr(g["resid"].reshape(-1, N, k))
    tabs.append(table("Average pairwise cross-section correlations", ["Variable", "Levels", "First differences", "VARX* residuals"],
                      [[v[j], f(lev[j], 3), f(dif[j], 3), f(res[j], 3)] for j in range(k)],
                      note="Weak residual correlation after conditioning on the foreign variables is what the GVAR needs: the "
                           "foreign variables should absorb most of the common movement."))
    mod = np.sort(np.abs(g["eig"]))[::-1]
    tabs.append(table("Eigenvalues of the global VAR (largest moduli)", ["Rank", "Modulus"],
                      [[i + 1, f(m, 4)] for i, m in enumerate(mod[:min(10, len(mod))])],
                      note="All moduli below one: the global model is stable. Moduli at or near one mark unit roots, as expected "
                           "for variables in levels."))
    wt = pd.DataFrame(W, index=names.values, columns=names.values)
    tabs.append(table("Weights used to build the foreign variables (row = home unit)", ["Unit"] + [str(c) for c in wt.columns],
                      [[str(r)] + [f(x, 3) for x in wt.loc[r]] for r in wt.index]))
    hz = list(range(H + 1))
    charts = [chart(f"Responses of {sv} in each unit to a one s.d. shock in {su}: {sv}", hz,
                    [(str(names[i]), R[:, i * k + vi]) for i in range(N)], "horizon", sv)]
    for j in range(k):
        if j != vi:
            charts.append(chart(f"Responses of {v[j]} to the same shock", hz, [(str(names[i]), R[:, i * k + j]) for i in range(N)],
                                "horizon", v[j]))
    notes = [f"Global VAR (Pesaran, Schuermann and Weiner 2004; Dees, di Mauro, Pesaran and Smith 2007). Each of the {N} units "
             f"has a VARX*({p}, {q}) model in {', '.join(v)}{' (first differences)' if diff else ''} with a constant"
             + (" and trend" if trend else "") + ", estimated by OLS with the foreign variables treated as weakly exogenous. "
             "Foreign variables are weighted averages of the other units, "
             + (f"with weights proportional to the sample mean of {size}." if size else "with equal weights.")
             + " The country models are stacked and solved into one VAR for all units; responses are generalised impulse "
               "responses (Pesaran and Shin 1998) using the covariance of all country residuals.",
             f"Balanced block used: {Tn} periods ({periods[0]} to {periods[-1]}). Weak exogeneity of the foreign variables is "
             "assumed, not tested; with cointegrated levels the usual practice estimates VECMX* country models."]
    summary = [stat("Units", N), stat("Variables per unit", k), stat("Periods used", Tn), stat("Global VAR dimension", N * k),
               stat("Largest eigenvalue modulus", float(mod[0])), stat(f"Impact response of {sv} in {su}", float(R[0, ui * k + vi]))]
    return result("gvar", f"Global VAR: {', '.join(v)}", Tn * N, summary, tabs, charts, notes)
