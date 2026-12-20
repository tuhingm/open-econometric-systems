"""Nine-stage time-series workflows (batch 1 of the 2026-12 workflow set).

coint_breaks   cointegration with multiple breaks: Maki (2012) and Kejriwal-Perron (2010) tests, break dates,
               regime-specific long-run estimates by dynamic OLS, stability
"""
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from . import _breaks_coint as BC
from . import wf_core as W
from . import wf9 as N
from .core import OESError, as_list, chart, distinct, f, int_option, need, result, stat, table
from .timeseries import _series_frame


def _hac_ols(y, X, L=None):
    """OLS with Newey-West standard errors (Bartlett, automatic lag)."""
    n, k = X.shape
    sc = np.sqrt((X ** 2).sum(0))
    sc[sc == 0] = 1.0
    Xs = X / sc                                       # column scaling keeps X'X well conditioned (realized variances are ~1e-5)
    XtXi = np.linalg.pinv(Xs.T @ Xs) / np.outer(sc, sc)
    b = XtXi @ X.T @ y
    e = y - X @ b
    L = int(4 * (n / 100) ** (2 / 9)) if L is None else L
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for j in range(1, L + 1):
        G = Xe[j:].T @ Xe[:-j]
        S += (1 - j / (L + 1)) * (G + G.T)
    V = XtXi @ S @ XtXi * n / (n - k)
    return b, np.sqrt(np.diag(V)), e, V


def _dols(Y, X, leads, lags, pos=(), extra=None):
    """Dynamic OLS with regime-specific constant and slopes (breaks at pos) and common leads and lags of the
    differences. Returns the long-run coefficients by regime, their HAC standard errors, residuals and rows used."""
    ok, Zl = BC.dols_design(Y, X, leads, lags)
    Wm = np.column_stack([np.ones(len(Y)), X])
    Wb = BC.regime_design(Wm, list(pos)) if pos else Wm
    D = np.column_stack([Wb, Zl])[ok]
    b, se, e, V = _hac_ols(Y[ok], D)
    q = Wm.shape[1]
    nreg = len(pos) + 1
    return b[:q * nreg].reshape(nreg, q), se[:q * nreg].reshape(nreg, q), e, ok, V[:q * nreg, :q * nreg]


def coint_breaks(df, spec):
    y = need(spec, "y", "dependent variable")
    xs = as_list(need(spec, "x", "regressors"))
    distinct([y], xs)
    if len(xs) > 4:
        raise OESError("The Maki test is tabulated for one to four regressors.")
    d, labels = _series_frame(df, spec, [y] + xs)
    T = len(d)
    if T < 60:
        raise OESError("The multiple-break cointegration workflow needs at least 60 observations.")
    M = int_option(spec, "max_breaks", 3, 1, 5, "Maximum number of breaks")
    trim = float(spec.get("trim", 0.15) or 0.15)
    if not 0.05 <= trim <= 0.25:
        raise OESError("Trimming must be between 0.05 and 0.25.")
    lagrule = str(spec.get("lag_rule", "tsig"))
    if lagrule not in ("tsig", "aic", "bic"):
        raise OESError("Lag rule must be tsig, aic or bic.")
    maxlags = int_option(spec, "max_lags", 8, 0, 16, "Maximum ADF lag")
    leads = int_option(spec, "leads", 2, 0, 6, "Leads and lags (DOLS)")
    mspec = str(spec.get("model", "auto"))
    Yv = d[y].to_numpy(float)
    Xv = d[xs].to_numpy(float)
    k = len(xs)
    h = max(int(trim * T), 2 * (1 + k) + 2)
    tabs, charts = [], []

    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.ts_design(
        f"Is there a long-run (cointegrating) relation between {y} and {', '.join(xs)}, and did it shift at unknown dates?",
        labels, T, k + 1, 100,
        extra=[("Dependent variable", y, "Normalised on this variable; the long-run coefficients are elasticities if the series are in logs."),
               ("Regressors", ", ".join(xs), f"{k} I(1) regressor(s): the Maki table covers 1 to 4."),
               ("Maximum breaks and trimming", f"{M} breaks, each regime at least {h} observations ({int(100 * trim)}% of the sample)",
                f"With T = {T} at most {T // h - 1} breaks fit; more breaks than that cannot be estimated.")],
        warnings=[(T / max(M + 1, 1) < 40, (f"About {T // (M + 1)} observations per regime with {M} breaks",
                                             "Regime-specific long-run coefficients will be imprecise; lower the maximum number of breaks."))])))

    # ---------------------------------------------------------------- stage 2
    ur, orders = W.unit_root_table(d, [y] + xs, note="Cointegration needs every variable to be I(1).")
    tabs.append(N.stage(2, ur))
    pre = []
    i1 = all(o == 1 for o in orders.values())
    bad = [v for v, o in orders.items() if o != 1]
    pre.append(N.vrow("Order of integration (ADF, 5%)", ", ".join(f"{v}: I({o})" if o < 2 else f"{v}: I(2+)" for v, o in orders.items()), None, None,
                      "all I(1)" if i1 else "not all I(1): " + ", ".join(bad),
                      "Go on to the cointegration tests." if i1 else "An I(0) regressor: use the ARDL bounds workflow; an I(2) series: difference it first. The workflow continues, but read the results with care."))
    from statsmodels.tsa.stattools import coint
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eg = coint(Yv, Xv, trend="c", maxlag=maxlags, autolag="aic")
    eg_rej = eg[1] < 0.05
    pre.append(N.vrow(f"Engle-Granger, no break", float(eg[0]), float(eg[1]), f(eg[2][1], 3), "cointegrated" if eg_rej else "no cointegration",
                      "Check whether the relation is stable (the break tests below)." if eg_rej else
                      "Linear cointegration is rejected; breaks may be the reason (Gregory-Hansen and Maki below)."))
    # Gregory-Hansen (one break, regime shift), min ADF over break dates
    from .ts_extra import _gh_design, _adf_stat
    gh_best = (np.inf, None)
    for tb in range(h, T - h):
        Z = _gh_design(Xv, tb, "C/S")
        e = Yv - Z @ np.linalg.lstsq(Z, Yv, rcond=None)[0]
        tstat, _ = _adf_stat(e, min(maxlags, 6))
        if tstat < gh_best[0]:
            gh_best = (tstat, tb)
    gh_cv = {1: -4.95, 2: -5.50, 3: -6.00, 4: -6.41}[k]          # Gregory-Hansen (1996) Table 1, C/S model, 5%
    gh_rej = gh_best[0] < gh_cv
    pre.append(N.vrow("Gregory-Hansen, one regime shift (C/S)", gh_best[0], None, gh_cv, ("cointegrated with one break at " + labels[gh_best[1]]) if gh_rej else "no cointegration with one break",
                      "One break may not be enough: the Maki test allows several." if gh_rej else "Try more breaks (Maki)."))
    # Maki for model 0..3
    maki = {}
    for mdl in (0, 1, 2, 3):
        tau, pos, lag, taus = BC.maki_test(Yv, Xv, M, mdl, trim, lagrule, maxlags)
        cv = BC.maki_cv(k, M, mdl)
        maki[mdl] = dict(tau=tau, pos=pos, lag=lag, cv=cv, rej=cv is not None and tau < cv[1])
    for mdl, r in maki.items():
        pre.append(N.vrow(f"Maki, {BC.MAKI_MODELS[mdl]} (up to {M} breaks)", r["tau"], None, r["cv"][1] if r["cv"] else None,
                          ("cointegrated with breaks at " + ", ".join(labels[p] for p in r["pos"])) if r["rej"] else "no cointegration",
                          "Cointegration holds once breaks are allowed: estimate the break dates and the regimes." if r["rej"] else "Not rejected for this specification."))
    tabs.append(N.stage(2, N.vtable("Cointegration tests without and with breaks", pre,
                                    "Engle-Granger: MacKinnon p-value. Gregory-Hansen C/S: 5% critical values from Gregory and Hansen (1996, Table 1). "
                                    f"Maki (2012): smallest ADF t over sequentially found breaks, lag rule {lagrule} (max {maxlags}), trimming {trim}; 5% critical values from "
                                    "Maki (2012, Table 1) as transcribed in the R package makicoint 2.0.0 (not checked against the journal table).")))
    # Kejriwal-Perron type tests in the DOLS regression
    ok, Zl = BC.dols_design(Yv, Xv, leads, leads)
    Wm = np.column_stack([np.ones(T), Xv])
    yk, Wk, Zk = Yv[ok], Wm[ok], Zl[ok]
    n2 = len(yk)
    h2 = max(int(trim * n2), Wk.shape[1] + 2)
    Mk = min(M, n2 // h2 - 1)
    kp = BC.kp_tests(yk, Wk, Zk, Mk, h2)
    q = Wk.shape[1]
    cvt = BC.KP_CV.get(min(q, 5))
    kp_rows = []
    for j, F in enumerate(kp["supf"], 1):
        cv = cvt["supf"][j - 1] if cvt else None
        kp_rows.append(N.vrow(f"sup-F({j}): no break against {j} break(s)", F, None, cv, ("breaks at " + ", ".join(labels[int(np.flatnonzero(ok)[p])] for p in kp["breaks"][j])) if cv and F > cv else "not significant",
                              "Significant: the cointegrating vector is not stable." if cv and F > cv else "No evidence of exactly this many breaks."))
    udcv = cvt["udmax"] if cvt else None
    kp_rows.append(N.vrow("UDmax (any number up to the maximum)", kp["udmax"], None, udcv, "at least one break" if udcv and kp["udmax"] > udcv else "no break",
                          "Use the sequential tests to count the breaks." if udcv and kp["udmax"] > udcv else "Keep the stable cointegrating regression."))
    nseq = 0
    for l, F in enumerate(kp["seq"], 1):
        cv = cvt["seq"][l - 1] if cvt else None
        sig = cv is not None and F > cv
        if sig and nseq == l - 1:
            nseq = l
        rule_ = (f"Test {l + 1} against {l + 2}." if sig else f"Stop at {l} break(s).") if nseq >= l - 1 else "Not used: the sequence already stopped."
        kp_rows.append(N.vrow(f"Sequential F({l + 1} | {l})", F, None, cv, "one more break" if sig else "no further break", rule_))
    if udcv and kp["udmax"] > udcv:
        nseq = max(nseq, 1)
    tabs.append(N.stage(2, N.vtable("Break tests in the cointegrating regression (Kejriwal-Perron type)", kp_rows,
                                    f"Dynamic OLS with {leads} leads and lags; the constant and the {k} slope(s) break, the leads and lags do not. F statistics scaled by a "
                                    f"Bartlett long-run variance of the no-break residuals ({BC.lrv.__doc__.split('with the ')[1].split(')')[0]})). Critical values simulated for "
                                    "this engine (exogenous random-walk regressors, T = 400, 2,000 replications), not the Kejriwal-Perron (2010) tables.")))

    # ---------------------------------------------------------------- stage 3
    ic = BC.info_criteria(yk, Wk, Zk, Mk, h2, kp["ssr"])
    bic_k = min(ic, key=lambda r: r[1])[0]
    lwz_k = min(ic, key=lambda r: r[2])[0]
    tabs.append(N.stage(3, table("Number of breaks by information criteria", ["Breaks", "BIC", "LWZ"], [[r[0], f(r[1], 4), f(r[2], 4)] for r in ic],
                                 f"BIC chooses {bic_k}, LWZ {lwz_k}. Bai and Perron (2003) recommend the sequential tests; LWZ guards against too many breaks.")))
    any_coint = eg_rej or gh_rej or any(r["rej"] for r in maki.values())
    if mspec in ("0", "1", "2", "3"):
        mdl = int(mspec)
        mreason = "set by the user"
    else:
        cand = [m_ for m_ in (2, 0, 3, 1) if maki[m_]["rej"]]
        mdl = cand[0] if cand else 2
        mreason = "the first rejecting model in the order regime shift, level shift, regime shift with trend, level shift with trend" if cand else "no Maki model rejects; the regime-shift model is kept to describe the breaks"
    nb = nseq
    tree = [("Are all variables I(1)?", "Stage 2 unit-root table", "yes" if i1 else "no", "Cointegration analysis" if i1 else "Use ARDL (I(0) regressors) or difference I(2) series"),
            ("Is there cointegration without breaks?", f"Engle-Granger {N.pv(eg[1])}", "yes" if eg_rej else "no", "Test its stability" if eg_rej else "Allow breaks"),
            ("Is there cointegration with breaks?", "Gregory-Hansen and Maki", "yes" if any_coint else "no", "Estimate the regimes" if any_coint else "No long-run relation: model the differences (VAR in differences)"),
            ("Which deterministic and break structure?", f"Maki models rejecting: {', '.join(BC.MAKI_MODELS[m_] for m_ in maki if maki[m_]['rej']) or 'none'}", BC.MAKI_MODELS[mdl], mreason),
            ("How many breaks in the long-run coefficients?", f"sequential F: {nseq}; BIC {bic_k}; LWZ {lwz_k}", str(nb), "the sequential tests decide; the criteria are shown for comparison"),
            ("Estimator", "", "dynamic OLS with regime-specific coefficients" if nb else "dynamic OLS (stable relation)",
             "Dynamic OLS corrects for endogenous regressors and serial correlation, so the long-run coefficients have standard t statistics (Saikkonen 1991; Stock and Watson 1993).")]
    tabs.append(N.stage(3, N.tree_table(tree)))
    pos_k = kp["breaks"].get(nb, []) if nb else []
    idx = np.flatnonzero(ok)
    pos_full = [int(idx[p]) for p in pos_k]

    # ---------------------------------------------------------------- stage 4
    b0, se0, e0, ok0, _ = _dols(Yv, Xv, leads, leads)
    rows = [["no breaks (baseline)", f"{labels[0]} to {labels[-1]}", "constant", f(b0[0, 0], 4), f(se0[0, 0], 4), None]]
    rows += [["no breaks (baseline)", f"{labels[0]} to {labels[-1]}", v, f(b0[0, j + 1], 4), f(se0[0, j + 1], 4), f(2 * stats.norm.sf(abs(b0[0, j + 1] / se0[0, j + 1])), 4)] for j, v in enumerate(xs)]
    bb = se = None
    if nb:
        bb, se, ee, okb, Vb = _dols(Yv, Xv, leads, leads, pos_full)
        edges = [0] + pos_full + [T]
        for r in range(nb + 1):
            span = f"{labels[edges[r]]} to {labels[edges[r + 1] - 1]}"
            rows.append([f"regime {r + 1}", span, "constant", f(bb[r, 0], 4), f(se[r, 0], 4), None])
            for j, v in enumerate(xs):
                rows.append([f"regime {r + 1}", span, v, f(bb[r, j + 1], 4), f(se[r, j + 1], 4), f(2 * stats.norm.sf(abs(bb[r, j + 1] / se[r, j + 1])), 4)])
    tabs.append(N.stage(4, table(f"Long-run coefficients of {y} (dynamic OLS)", ["Model", "Period", "Variable", "Coefficient", "HAC s.e.", "p-value"], rows,
                                 f"Dynamic OLS with {leads} leads and lags of the differenced regressors; Newey-West standard errors. Break dates from the Kejriwal-Perron type "
                                 "global SSR minimisation in Stage 2.")))
    # equality of slopes across regimes
    eqrow = []
    if nb:
        bvec = bb[:, 1:].ravel()
        Vs = Vb[np.ix_([r * (k + 1) + 1 + j for r in range(nb + 1) for j in range(k)], [r * (k + 1) + 1 + j for r in range(nb + 1) for j in range(k)])]
        R = np.zeros((nb * k, (nb + 1) * k))
        for r in range(nb):
            for j in range(k):
                R[r * k + j, r * k + j], R[r * k + j, (r + 1) * k + j] = 1, -1
        Wd, pw = W.hac_wald(bvec, Vs, R)
        eqrow.append(N.vrow("Wald: equal long-run slopes in all regimes", Wd, pw, f(stats.chi2.ppf(0.95, R.shape[0]), 3), "slopes differ" if pw < 0.05 else "only the constant shifts",
                            "Report regime-specific elasticities." if pw < 0.05 else "A level-shift model is enough; report one elasticity.", dist="chi2", df=R.shape[0]))
        tabs.append(N.stage(4, N.vtable("Do the long-run slopes change?", eqrow)))

    # ---------------------------------------------------------------- stage 5
    model_e = ee if nb else e0
    ur_e = BC.adf_tau(model_e - model_e.mean(), lagrule, maxlags)
    diag = [N.vrow("ADF on the final cointegrating residual", ur_e[0], None, (BC.maki_cv(k, max(nb, 1), 2) or (None, None))[1] if nb else f(eg[2][1], 3),
                   "stationary" if ur_e[0] < ((BC.maki_cv(k, max(nb, 1), 2) or (0, -4))[1] if nb else eg[2][1]) else "not clearly stationary",
                   "The equilibrium error is mean-reverting: the regimes describe a valid long-run relation." if ur_e[0] < ((BC.maki_cv(k, max(nb, 1), 2) or (0, -4))[1] if nb else eg[2][1])
                   else "Treat the long-run estimates as descriptive.")]
    tabs.append(N.stage(5, N.vtable("Stationarity of the equilibrium error", diag,
                                    "Critical value: Maki regime-shift model with the chosen number of breaks (or Engle-Granger without breaks); a guide, since the break dates were estimated.")))
    tabs.append(N.stage(5, W.resid_tests if False else _resid_rows(model_e)))
    path, up, cross = W.cusum(model_e, np.ones((len(model_e), 1)))
    tabs.append(N.stage(5, N.vtable("Parameter stability within the final model", [
        N.vrow("CUSUM of the residuals (Brown-Durbin-Evans)", float(np.max(np.abs(path) / up)), None, "1.000 (path / 5% bound)",
               "crosses the bound" if cross else "inside the bounds", "A further break: raise the maximum number of breaks." if cross else "No remaining instability is detected.")],
        "The statistic is the largest ratio of the CUSUM path to its 5% boundary; a ratio above one is a rejection.")))

    # ---------------------------------------------------------------- stage 6
    rob = []
    for mdl_ in (0, 1, 2, 3):
        r = maki[mdl_]
        rob.append([f"Maki model: {BC.MAKI_MODELS[mdl_]}", f(r["tau"], 3), f(r["cv"][1], 3) if r["cv"] else None, ", ".join(labels[p] for p in r["pos"]), None])
    for tr in sorted({0.10, 0.15, 0.20} - {trim}):
        tau, pos, lag, _ = BC.maki_test(Yv, Xv, M, mdl, tr, lagrule, maxlags)
        rob.append([f"Trimming {tr} ({BC.MAKI_MODELS[mdl]})", f(tau, 3), f(BC.maki_cv(k, M, mdl)[1], 3), ", ".join(labels[p] for p in pos), None])
    for lr in sorted({"tsig", "aic", "bic"} - {lagrule}):
        tau, pos, lag, _ = BC.maki_test(Yv, Xv, M, mdl, trim, lr, maxlags)
        rob.append([f"ADF lag rule {lr}", f(tau, 3), f(BC.maki_cv(k, M, mdl)[1], 3), ", ".join(labels[p] for p in pos), None])
    for mm in sorted({max(1, M - 1), min(5, M + 1)} - {M}):
        try:
            tau, pos, lag, _ = BC.maki_test(Yv, Xv, mm, mdl, trim, lagrule, maxlags)
            rob.append([f"Up to {mm} breaks", f(tau, 3), f(BC.maki_cv(k, mm, mdl)[1], 3), ", ".join(labels[p] for p in pos), None])
        except OESError:
            pass
    for L in sorted({1, 3} - {leads}):
        bL, seL, _, _, _ = _dols(Yv, Xv, L, L, pos_full)
        rob.append([f"DOLS with {L} leads and lags", None, None, ", ".join(labels[p] for p in pos_full) or "none",
                    "; ".join(f"regime {r + 1}: {xs[0]} {f(bL[r, 1], 3)} ({f(seL[r, 1], 3)})" for r in range(bL.shape[0]))])
    cut = int(0.1 * T)
    for lab, sl in ((f"Drop the first 10% ({labels[cut]} on)", slice(cut, T)), (f"Drop the last 10% (to {labels[T - cut - 1]})", slice(0, T - cut))):
        try:
            tau, pos, lag, _ = BC.maki_test(Yv[sl], Xv[sl], min(M, 2), mdl, trim, lagrule, maxlags)
            lab_s = labels[sl]
            rob.append([lab + f", up to {min(M, 2)} breaks", f(tau, 3), f(BC.maki_cv(k, min(M, 2), mdl)[1], 3), ", ".join(lab_s[p] for p in pos), None])
        except OESError:
            pass
    tabs.append(N.stage(6, table("Robustness of the break test and the long-run estimates", ["Variation", "Maki statistic", "5% critical value", "Break dates", "Long-run estimates (s.e.)"], rob,
                                 "A conclusion is robust when the statistic stays below its critical value and the break dates move by a few periods at most.")))
    rob_rej = sum(1 for r in rob if r[1] is not None and r[2] is not None and r[1] < r[2])
    rob_tot = sum(1 for r in rob if r[1] is not None and r[2] is not None)

    # ---------------------------------------------------------------- stage 7
    ext = []
    edges = [0] + pos_full + [T]
    resid_full = np.full(T, np.nan)
    resid_full[np.flatnonzero(ok)] = model_e
    for r in range(len(edges) - 1):
        a, b_ = edges[r], edges[r + 1]
        u = resid_full[a:b_]
        u = u[~np.isnan(u)]
        if len(u) < 12:
            continue
        du, ul = np.diff(u), u[:-1]
        Zr = np.column_stack([ul, np.ones(len(ul))])
        br, ser, _, _ = _hac_ols(du, Zr)
        rho = br[0]
        hl = np.log(0.5) / np.log(1 + rho) if -1 < rho < 0 else np.nan
        ext.append([f"Regime {r + 1} ({labels[a]} to {labels[b_ - 1]})", f(rho, 4), f(ser[0], 4), f(hl, 1)])
    tabs.append(N.stage(7, table("Speed of adjustment to the long-run relation in each regime", ["Regime", "Adjustment coefficient", "HAC s.e.", "Half-life (periods)"], ext,
                                 "Regression of the change in the equilibrium error on its lagged level within each regime; half-life = ln(0.5) / ln(1 + coefficient).")))
    fitted = np.full(T, np.nan)
    fitted[np.flatnonzero(ok)] = Yv[ok] - model_e
    charts.append(chart(f"{y} and its break-adjusted long-run fit", labels, [(y, Yv), ("long-run fit", fitted)], "", y))
    charts.append(chart("Equilibrium error", labels, [("error", resid_full)], "", "deviation"))
    if nb:
        lr_path = np.full(T, np.nan)
        for r in range(nb + 1):
            lr_path[edges[r]:edges[r + 1]] = bb[r, 1]
        charts.append(chart(f"Long-run coefficient of {xs[0]} by regime", labels, [(xs[0], lr_path)], "", "coefficient"))

    # ---------------------------------------------------------------- stage 8
    mk = maki[mdl]
    bdates = ", ".join(labels[p] for p in pos_full) or "none"
    method = (f"We test for cointegration between {y} and {', '.join(xs)} allowing for structural breaks at unknown dates. After establishing the order of integration "
              f"(ADF, Phillips-Perron and KPSS), we apply the Engle-Granger test, the Gregory and Hansen (1996) one-break test and the Maki (2012) test, which allows up to {M} "
              f"breaks found sequentially. We then estimate the number and dates of breaks in the cointegrating vector with Kejriwal and Perron (2010) type sup-F and sequential tests "
              f"in a dynamic OLS regression with {leads} leads and lags, minimising the sum of squared residuals over all partitions with a minimum regime length of {int(100 * trim)}% of the sample. "
              "Long-run coefficients are estimated by dynamic OLS with regime-specific coefficients and Newey-West standard errors.")
    lr_txt = "; ".join(f"{f(bb[r, 1], 3)} (s.e. {f(se[r, 1], 3)}) in regime {r + 1}" for r in range(nb + 1)) if nb else f"{f(b0[0, 1], 3)} (s.e. {f(se0[0, 1], 3)})"
    results = (f"The variables are {'all I(1)' if i1 else 'not all I(1)'}. The Engle-Granger test {'rejects' if eg_rej else 'does not reject'} the null of no cointegration ({N.pv(eg[1])}), "
               f"and the Maki {BC.MAKI_MODELS[mdl]} test statistic is {N.num(mk['tau'])} against a 5% critical value of {N.num(mk['cv'][1]) if mk['cv'] else 'n/a'}, so cointegration with breaks "
               f"is {'supported' if mk['rej'] else 'not supported'}. The sequential break tests in the cointegrating regression select {nb} break(s) ({bdates}). "
               f"The long-run coefficient of {xs[0]} is {lr_txt}." + (f" Equality of the long-run slopes across regimes is {'rejected' if eqrow and pw < 0.05 else 'not rejected'}." if nb else "")
               + f" The Maki test rejects in {rob_rej} of {rob_tot} robustness variations.")
    limits = ("Break dates are estimated, so the regime-specific standard errors ignore the uncertainty about the dates. The Maki critical values come from a secondary "
              "transcription of the original table and the Kejriwal-Perron type critical values were simulated for this engine with exogenous regressors; "
              "with strongly endogenous regressors or short regimes the tests can be oversized. Breaks may proxy for an omitted variable (financial innovation, a policy regime) "
              "that a richer long-run model would include.")
    referee = [("Are the series really I(1), given that breaks can bias unit-root tests towards I(1)?", "Stage 2 unit-root table; add a break unit-root test if the levels look trend-stationary with shifts."),
               ("Why these break dates; do they match known events?", "Stage 2 Kejriwal-Perron table and Stage 4 periods; compare them with the history of the variables."),
               ("Is the number of breaks driven by the trimming or the lag rule?", "Stage 6 rows on trimming, lag rule and the maximum number of breaks."),
               ("Are the long-run estimates sensitive to the DOLS leads and lags?", "Stage 6 DOLS rows."),
               ("Is the equilibrium error stationary within regimes, and how fast does it close?", "Stage 5 ADF row and Stage 7 adjustment table."),
               ("Could the shifts reflect an omitted variable rather than a break?", "Limitations paragraph; add the candidate variable and rerun.")]
    exhibits = [("Table 1", "Unit-root tests", "Stage 2"), ("Table 2", "Cointegration tests with and without breaks", "Stage 2"),
                ("Table 3", "Break tests and number of breaks", "Stages 2 and 3"), ("Table 4", "Regime-specific long-run coefficients", "Stage 4"),
                ("Table 5", "Robustness", "Stage 6"), ("Figure 1", "Series, long-run fit and break dates", "Stage 7 charts"), ("Figure 2", "Equilibrium error", "Stage 7 charts")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("coint_breaks", spec, None)
    summary = [stat("Observations", T), stat("Engle-Granger p-value", float(eg[1]), 4), stat(f"Maki ({BC.MAKI_MODELS[mdl]})", mk["tau"], 3),
               stat("Maki 5% critical value", mk["cv"][1] if mk["cv"] else None, 3), stat("Breaks chosen", nb), stat("Break dates", bdates),
               stat(f"Long-run coefficient of {xs[0]} (last regime)", float(bb[-1, 1]) if nb else float(b0[0, 1]), 4)]
    notes = ["Nine stages: design, pre-tests (unit roots; Engle-Granger, Gregory-Hansen and Maki tests; Kejriwal-Perron type break tests), selection of the break structure, "
             "regime-specific dynamic OLS, diagnostics, robustness, adjustment speeds, paper kit and reproducibility.",
             "References: Maki (2012), Economic Modelling 29, 2011-2015; Kejriwal and Perron (2010), Journal of Business and Economic Statistics 28, 503-522; "
             "Gregory and Hansen (1996), Journal of Econometrics 70, 99-126; Bai and Perron (2003), Journal of Applied Econometrics 18, 1-22; Stock and Watson (1993), Econometrica 61, 783-820."]
    return result("coint_breaks", f"Cointegration with multiple breaks: {y} on {', '.join(xs)}", T, summary, tabs, charts, notes)


def _resid_rows(e):
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    from statsmodels.stats.stattools import jarque_bera
    lb = acorr_ljungbox(e, lags=[8], return_df=True)
    jb = jarque_bera(e)
    ar = het_arch(e, nlags=4)
    lbp, jbp, arp = float(lb["lb_pvalue"].iloc[0]), float(jb[1]), float(ar[1])
    return N.vtable("Residual diagnostics of the final dynamic OLS regression", [
        N.vrow("Ljung-Box, 8 lags", float(lb["lb_stat"].iloc[0]), lbp, f(stats.chi2.ppf(0.95, 8), 3), "autocorrelated" if lbp < 0.05 else "no autocorrelation",
               "Expected in a levels regression; the HAC standard errors allow for it." if lbp < 0.05 else "Nothing to change.", dist="chi2", df=8),
        N.vrow("Jarque-Bera", float(jb[0]), jbp, f(stats.chi2.ppf(0.95, 2), 3), "non-normal" if jbp < 0.05 else "normal", "Large outliers may be further breaks; inspect the error chart." if jbp < 0.05 else "Nothing to change.", dist="chi2", df=2),
        N.vrow("ARCH LM, 4 lags", float(ar[0]), arp, f(stats.chi2.ppf(0.95, 4), 3), "heteroskedastic" if arp < 0.05 else "homoskedastic", "HAC standard errors are robust to it." if arp < 0.05 else "Nothing to change.", dist="chi2", df=4)])


# ================================================================================================ HAR-RV realized volatility forecasting
def _har_x(rv, ret=None, bpv=None, rq=None, kind="har"):
    """HAR regressors at t (rows 21..T-1): daily, weekly (5-day) and monthly (22-day) averages; leverage terms; continuous
    and jump parts; RQ interaction. Returns the matrix (with constant) and the names."""
    T = len(rv)
    def avg(x, n):
        return pd.Series(x).rolling(n).mean().to_numpy()
    cols, names = [np.ones(T)], ["constant"]
    if kind in ("har", "harl", "harq"):
        cols += [rv, avg(rv, 5), avg(rv, 22)]
        names += ["RV daily", "RV weekly", "RV monthly"]
    if kind == "harcj":
        J = np.maximum(rv - bpv, 0.0)
        C = rv - J
        cols += [C, avg(C, 5), avg(C, 22), J, avg(J, 5), avg(J, 22)]
        names += ["C daily", "C weekly", "C monthly", "J daily", "J weekly", "J monthly"]
    if kind == "harl":
        rn = np.minimum(ret, 0.0)
        cols += [rn, avg(rn, 5), avg(rn, 22)]
        names += ["negative return daily", "negative return weekly", "negative return monthly"]
    if kind == "harq":
        s = np.sqrt(rq)
        cols.append((s - np.nanmean(s)) * rv)
        names.append("sqrt(RQ) x RV daily")
    return np.column_stack(cols), names


def _har_target(rv, h):
    T = len(rv)
    c = np.concatenate([[0.0], np.cumsum(rv)])
    y = np.full(T, np.nan)
    y[:T - h] = (c[1 + h:] - c[1:T - h + 1]) / h      # mean of rv[t+1 .. t+h]
    return y


def _fit_rows(X, y, lo, hi):
    rows = np.arange(lo, hi)
    ok = rows[~np.isnan(X[rows]).any(1) & ~np.isnan(y[rows])]
    return ok


def har_rv(df, spec):
    rvc = need(spec, "rv", "realized variance")
    pc = spec.get("price") or None
    bc = spec.get("bpv") or None
    qc = spec.get("rq") or None
    cols_ = [rvc] + [c for c in (pc, bc, qc) if c]
    distinct(*[[c] for c in cols_])
    d, labels = _series_frame(df, spec, cols_)
    T = len(d)
    h = int_option(spec, "horizon", 1, 1, 22, "Forecast horizon (days)")
    w = int_option(spec, "window", 1000, 250, 5000, "Rolling estimation window")
    if T < w + 100:
        raise OESError(f"The rolling window of {w} days leaves {T - w} forecasts; use a shorter window or a longer sample (at least 100 forecasts).")
    rv = d[rvc].to_numpy(float)
    if (rv <= 0).any():
        raise OESError("Realized variance must be positive.")
    ret = np.concatenate([[np.nan], np.diff(np.log(d[pc].to_numpy(float)))]) if pc else None
    bpv = d[bc].to_numpy(float) if bc else None
    rq = d[qc].to_numpy(float) if qc else None
    L = max(5, 2 * h)
    tabs, charts = [], []
    yv = _har_target(rv, h)
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.ts_design(
        f"Which components of past volatility (daily, weekly, monthly{', leverage' if pc else ''}{', jumps' if bc else ''}{', measurement error' if qc else ''}) best forecast realized variance {h} day(s) ahead, and do they beat the plain HAR out of sample?",
        labels, T, len(cols_), w + 250,
        extra=[("Target", f"average realized variance over the next {h} day(s)", "HAR regressions on overlapping targets need HAC standard errors with at least 2h lags."),
               ("Out-of-sample design", f"rolling window of {w} days, {T - w - h + 1} forecasts", "All forecasts use only data available at the forecast origin."),
               ("Optional inputs", ", ".join(f"{a}: {b or 'not given'}" for a, b in (("price (leverage)", pc), ("bipower variation (jumps)", bc), ("realized quarticity (HARQ)", qc))),
                "Each optional input adds one branch of the model tree; without it that branch is skipped and reported as such.")])))
    # ---------------------------------------------------------------- stage 2
    from .ts_extra import _gph
    lrv_ = np.log(rv)
    m_gph = int(len(rv) ** 0.5)
    dg, sdg = _gph(lrv_, m_gph)
    from statsmodels.tsa.stattools import adfuller, kpss
    from statsmodels.stats.diagnostic import acorr_ljungbox
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf = adfuller(lrv_, autolag="AIC")
        kp = kpss(lrv_, regression="c", nlags="auto")
    lb = acorr_ljungbox(rv, lags=[22], return_df=True)
    pre = [N.vrow(f"Long memory: GPH d of log RV (m = {m_gph})", dg, float(2 * stats.norm.sf(abs(dg / sdg))), None,
                  f"d = {N.num(dg, 2)} (s.e. {N.num(sdg, 2)})" + (": long memory" if dg / sdg > 1.96 else ""),
                  "Persistent volatility with long memory: the HAR cascade approximates it without fractional differencing." if 0 < dg and (dg - 0.5) / sdg < 1.645 else
                  ("d clearly above 0.5: model log RV in differences or use a fractionally integrated model." if dg >= 0.5 else "Short memory: an AR model may suffice.")),
           N.vrow("ADF on log RV", float(adf[0]), float(adf[1]), f(adf[4]["5%"], 3), "no unit root" if adf[1] < 0.05 else "unit root not rejected",
                  "Estimate in levels." if adf[1] < 0.05 else "Volatility near a unit root: check the log-HAR in Stage 6."),
           N.vrow("KPSS on log RV", float(kp[0]), float(kp[1]), f(kp[3]["5%"], 3), "stationarity rejected" if kp[1] < 0.05 else "stationary",
                  "With a stationary ADF this is the usual long-memory signature." if kp[1] < 0.05 else "Consistent with a stationary model."),
           N.vrow("Ljung-Box of RV, 22 lags", float(lb["lb_stat"].iloc[0]), float(lb["lb_pvalue"].iloc[0]), f(stats.chi2.ppf(0.95, 22), 3),
                  "strong autocorrelation" if lb["lb_pvalue"].iloc[0] < 0.05 else "white noise", "Volatility is forecastable: go on." if lb["lb_pvalue"].iloc[0] < 0.05 else "Nothing to forecast.", dist="chi2", df=22)]
    if pc:
        ok = ~np.isnan(ret)
        rn, rvn = np.minimum(ret[:-1], 0)[ok[:-1]], rv[1:][ok[:-1]]
        rho, prho = stats.pearsonr(rn, rvn)
        pre.append(N.vrow("Leverage: corr(negative return t-1, RV t)", rho, float(prho), None, "leverage effect" if prho < 0.05 and rho < 0 else "no leverage",
                          "Add negative-return terms (HAR-L)." if prho < 0.05 and rho < 0 else "Keep the symmetric HAR."))
    else:
        pre.append(N.vrow("Leverage", "not tested", None, None, "no price column", "Give the closing price to test for leverage."))
    if bc:
        js = np.maximum(rv - bpv, 0) / rv
        share = float(js.mean())
        tj = share / (js.std(ddof=1) / np.sqrt(T))
        pre.append(N.vrow("Jump share: mean of max(RV - BPV, 0) / RV", share, float(stats.norm.sf(tj)), None, f"{N.pct(share)} of variance on average",
                          "Split RV into continuous and jump parts (HAR-CJ)." if share > 0.02 else "Jumps are a negligible part of variance."))
    else:
        pre.append(N.vrow("Jumps", "not tested", None, None, "no bipower variation column", "Give bipower variation to test the jump component."))
    if qc:
        cvq = float(np.std(np.sqrt(rq)) / np.mean(np.sqrt(rq)))
        pre.append(N.vrow("Measurement error: dispersion of sqrt(RQ)", cvq, None, None, f"coefficient of variation {N.num(cvq, 2)}",
                          "Time-varying measurement error: let the daily coefficient depend on sqrt(RQ) (HARQ)." if cvq > 0.5 else "Measurement error is stable; HARQ adds little."))
    else:
        pre.append(N.vrow("Measurement error", "not tested", None, None, "no realized quarticity column", "Give realized quarticity to test the HARQ branch."))
    tabs.append(N.stage(2, W.descriptives(pd.DataFrame({"RV x 10^4": 1e4 * rv, "log RV": lrv_, "annualised volatility (%)": 100 * np.sqrt(252 * rv)}), ["RV x 10^4", "log RV", "annualised volatility (%)"], labels)))
    tabs.append(N.stage(2, N.vtable("Properties of realized variance", pre)))
    # ---------------------------------------------------------------- stage 3 and 4: in-sample fits
    kinds = [("har", "HAR")] + ([("harl", "HAR-L (leverage)")] if pc else []) + ([("harcj", "HAR-CJ (jumps)")] if bc else []) + ([("harq", "HARQ")] if qc else [])
    fits = {}
    for kd, nm in kinds:
        X, names = _har_x(rv, ret, bpv, rq, kd)
        ok = _fit_rows(X, yv, 0, T)
        b, se, e, V = _hac_ols(yv[ok], X[ok], L)
        n, kp_ = len(ok), X.shape[1]
        bic = n * np.log(e @ e / n) + kp_ * np.log(n)
        r2 = 1 - (e @ e) / ((yv[ok] - yv[ok].mean()) @ (yv[ok] - yv[ok].mean()))
        fits[kd] = dict(name=nm, b=b, se=se, e=e, ok=ok, names=names, bic=bic, r2=r2, X=X, V=V)
    tests = []
    if "harl" in fits:
        F = fits["harl"]
        idx = [i for i, nm in enumerate(F["names"]) if nm.startswith("negative")]
        Wd, pw = W.hac_wald(F["b"], F["V"], np.eye(len(F["b"]))[idx])
        fits["harl"]["sig"] = pw < 0.05
        tests.append(("Do negative returns raise future volatility?", f"HAC Wald = {N.num(Wd, 2)}, {N.pv(pw)}", "yes" if pw < 0.05 else "no", "keep the leverage terms" if pw < 0.05 else "drop them"))
    if "harcj" in fits:
        F = fits["harcj"]
        idx = [i for i, nm in enumerate(F["names"]) if nm.startswith("J")]
        Wd, pw = W.hac_wald(F["b"], F["V"], np.eye(len(F["b"]))[idx])
        fits["harcj"]["sig"] = pw < 0.05
        tests.append(("Do jumps predict volatility differently from continuous variation?", f"HAC Wald on the jump terms = {N.num(Wd, 2)}, {N.pv(pw)}", "yes" if pw < 0.05 else "no",
                      "separate jumps (HAR-CJ)" if pw < 0.05 else "jumps carry no separate signal"))
    if "harq" in fits:
        F = fits["harq"]
        tq = F["b"][-1] / F["se"][-1]
        fits["harq"]["sig"] = abs(tq) > 1.96 and F["b"][-1] < 0
        tests.append(("Is the daily coefficient lower when measurement error is high?", f"sqrt(RQ) interaction t = {N.num(tq, 2)}", "yes" if fits['harq']['sig'] else "no",
                      "use HARQ" if fits["harq"]["sig"] else "the constant-coefficient HAR is enough"))
    bic_best = min(fits, key=lambda k_: fits[k_]["bic"])
    sig_models = [k_ for k_ in fits if k_ != "har" and fits[k_].get("sig")]
    choice = bic_best if bic_best in sig_models or bic_best == "har" else (sig_models[0] if sig_models else "har")
    tests.insert(0, ("Is volatility persistent with long memory?", f"GPH d = {N.num(dg, 2)}", "yes" if dg > 0 else "no", "HAR cascade as the baseline"))
    tests.append(("Which specification has the lowest BIC?", "; ".join(f"{fits[k_]['name']} {N.num(fits[k_]['bic'], 1)}" for k_ in fits), fits[bic_best]["name"], "candidate"))
    tests.append(("Chosen model", "significant extra component and BIC", fits[choice]["name"], "estimated next to the HAR baseline in Stage 4 and tested out of sample in Stage 7"))
    tabs.append(N.stage(3, N.tree_table(tests)))
    allnames = list(dict.fromkeys(n_ for k_ in fits for n_ in fits[k_]["names"]))
    erows = []
    for nm_ in allnames:
        row = [nm_]
        for k_ in fits:
            F = fits[k_]
            if nm_ in F["names"]:
                i = F["names"].index(nm_)
                sc = 1e4 if nm_ == "constant" else 1
                row.append(f"{F['b'][i] * sc:.4f}" + ("*" if abs(F['b'][i] / F['se'][i]) > 1.96 else "") + f" ({F['se'][i] * sc:.4f})")
            else:
                row.append("")
        erows.append(row)
    erows.append(["R-squared"] + [f(fits[k_]["r2"], 4) for k_ in fits])
    erows.append(["BIC"] + [f(fits[k_]["bic"], 1) for k_ in fits])
    erows.append(["Observations"] + [len(fits[k_]["ok"]) for k_ in fits])
    tabs.append(N.stage(4, table(f"HAR regressions for the {h}-day average RV (full sample)", ["Regressor"] + [fits[k_]["name"] for k_ in fits], erows,
                                 f"OLS with Newey-West standard errors ({L} lags) in parentheses; * = |t| > 1.96. Constant multiplied by 10^4. Chosen model: {fits[choice]['name']}.")))
    # ---------------------------------------------------------------- stage 5
    F = fits[choice]
    e = F["e"]
    fitted = yv[F["ok"]] - e
    from statsmodels.stats.diagnostic import het_arch
    lbe = acorr_ljungbox(e, lags=[22], return_df=True)
    ar = het_arch(e, nlags=5)
    neg = float((fitted <= 0).mean())
    fz = fitted / fitted.std()
    Xmz = np.column_stack([F["X"][F["ok"]], fz ** 2, fz ** 3])
    bmz, semz, _, Vmz = _hac_ols(yv[F["ok"]], Xmz, L)
    kx = F["X"].shape[1]
    wmz, pmz = W.hac_wald(bmz, Vmz, np.eye(kx + 2)[kx:])
    tabs.append(N.stage(5, N.vtable(f"Diagnostics of the {F['name']} regression", [
        N.vrow("Ljung-Box of residuals, 22 lags", float(lbe["lb_stat"].iloc[0]), float(lbe["lb_pvalue"].iloc[0]), f(stats.chi2.ppf(0.95, 22), 3),
               "residual autocorrelation" if lbe["lb_pvalue"].iloc[0] < 0.05 else "none", ("Expected with overlapping targets (h > 1); HAC errors handle it." if h > 1 else "Some persistence is left: the log-HAR (Stage 6) often removes it.") if lbe["lb_pvalue"].iloc[0] < 0.05 else "Nothing to change.", dist="chi2", df=22),
        N.vrow("ARCH LM of residuals, 5 lags", float(ar[0]), float(ar[1]), f(stats.chi2.ppf(0.95, 5), 3), "heteroskedastic" if ar[1] < 0.05 else "homoskedastic",
               "Volatility of volatility: use HAC errors and compare with WLS (Stage 6)." if ar[1] < 0.05 else "Nothing to change.", dist="chi2", df=5),
        N.vrow("Share of non-positive fitted variances", neg, None, "0", "some negative fits" if neg > 0 else "all positive", "Prefer the log-HAR (Stage 6) for positivity." if neg > 0 else "Levels are fine."),
        N.vrow("RESET: squared and cubed fitted values (HAC Wald)", wmz, pmz, f(stats.chi2.ppf(0.95, 2), 3), "nonlinearity left" if pmz < 0.05 else "linear form adequate",
               "The level HAR misses curvature: compare the log-HAR in Stages 6 and 7." if pmz < 0.05 else "Nothing to change.", dist="chi2", df=2)])))
    # ---------------------------------------------------------------- stage 6
    rob = []
    def persist(b, names):
        return sum(b[i] for i, n_ in enumerate(names) if n_.startswith(("RV ", "C ")))
    Xh, nh = _har_x(rv, kind="har")
    ly = np.log(_har_target(rv, h))
    lX, _ = _har_x(np.log(rv), kind="har")
    okl = _fit_rows(lX, ly, 0, T)
    bl, sel, el, _ = _hac_ols(ly[okl], lX[okl], L)
    rob.append(["log-HAR (full sample)", f(bl[1], 3), f(bl[2], 3), f(bl[3], 3), f(bl[1] + bl[2] + bl[3], 3), "logs keep forecasts positive"])
    okh = fits["har"]["ok"]
    fh = yv[okh] - fits["har"]["e"]
    wts = 1 / np.maximum(fh, np.percentile(fh, 1)) ** 2
    Xw, yw = Xh[okh] * np.sqrt(wts)[:, None], yv[okh] * np.sqrt(wts)
    bw = np.linalg.lstsq(Xw, yw, rcond=None)[0]
    rob.append(["WLS-HAR (weights 1 / fitted^2)", f(bw[1], 3), f(bw[2], 3), f(bw[3], 3), f(bw[1] + bw[2] + bw[3], 3), "downweights turbulent days (Patton and Sheppard 2015)"])
    half = T // 2
    for lab, lo, hi in ((f"First half ({labels[0]} to {labels[half - 1]})", 0, half), (f"Second half ({labels[half]} to {labels[-1]})", half, T)):
        ok = _fit_rows(Xh, yv, lo, hi)
        b_, _, _, _ = _hac_ols(yv[ok], Xh[ok], L)
        rob.append([lab, f(b_[1], 3), f(b_[2], 3), f(b_[3], 3), f(b_[1] + b_[2] + b_[3], 3), "HAR in levels"])
    for hh in sorted({1, 5, 22} - {h}):
        yh = _har_target(rv, hh)
        ok = _fit_rows(Xh, yh, 0, T)
        b_, _, _, _ = _hac_ols(yh[ok], Xh[ok], max(5, 2 * hh))
        rob.append([f"Horizon {hh} day(s)", f(b_[1], 3), f(b_[2], 3), f(b_[3], 3), f(b_[1] + b_[2] + b_[3], 3), "longer horizons load on the monthly term"])
    tabs.append(N.stage(6, table("Robustness of the HAR coefficients", ["Variation", "Daily", "Weekly", "Monthly", "Sum (persistence)", "Comment"], rob,
                                 "A stable cascade (weights shifting from daily to monthly as the horizon grows, persistence below one) supports the HAR interpretation.")))
    # ---------------------------------------------------------------- stage 7: rolling out-of-sample evaluation
    fc = {k_: [] for k_ in fits}
    fc["log-HAR"] = []
    fc["random walk (RV today)"] = []
    act, lab_fc, nfloor = [], [], {}
    for t0 in range(w, T - h):
        tr = np.arange(t0 - w, t0 - h + 1)                  # targets known by t0
        act.append(yv[t0])
        lab_fc.append(labels[t0])
        floor = rv[t0 - w:t0 + 1].min()
        for k_ in fits:
            X = fits[k_]["X"]
            ok = tr[~np.isnan(X[tr]).any(1) & ~np.isnan(yv[tr])]
            b_ = np.linalg.lstsq(X[ok], yv[ok], rcond=None)[0]
            v_ = float(X[t0] @ b_)
            if v_ < floor:                                  # insanity filter: a level forecast below the smallest RV in the window is replaced by it
                v_ = floor
                nfloor[k_] = nfloor.get(k_, 0) + 1
            fc[k_].append(v_)
        ok = tr[~np.isnan(lX[tr]).any(1) & ~np.isnan(ly[tr])]
        b_, _, el_, _ = _hac_ols(ly[ok], lX[ok], 1)
        fc["log-HAR"].append(float(np.exp(lX[t0] @ b_ + 0.5 * el_.var())))
        fc["random walk (RV today)"].append(rv[t0])
    act = np.array(act)
    names_fc = {k_: fits[k_]["name"] for k_ in fits}
    names_fc.update({"log-HAR": "log-HAR", "random walk (RV today)": "random walk (RV today)"})
    base_loss = None
    orows = []
    losses = {}
    for k_, v in fc.items():
        v = np.maximum(np.array(v), 1e-12)
        mse = (act - v) ** 2
        ql = act / v - np.log(act / v) - 1
        losses[k_] = (mse, ql)
    from .finance import _dm
    for k_ in fc:
        mse, ql = losses[k_]
        if k_ == "har":
            orows.append([names_fc[k_], f(1e8 * mse.mean(), 4), f(ql.mean(), 4), None, None, None, None])
        else:
            d1 = _dm(ql, losses["har"][1], L)
            d2 = _dm(mse, losses["har"][0], L)
            orows.append([names_fc[k_], f(1e8 * mse.mean(), 4), f(ql.mean(), 4), f(d1[0], 3), f(d1[1], 4), f(d2[0], 3), f(d2[1], 4)])
    best = min(fc, key=lambda k_: losses[k_][1].mean())
    tabs.append(N.stage(7, table(f"Out-of-sample forecasts of the {h}-day RV ({len(act)} rolling forecasts, window {w})",
                                 ["Model", "MSE x 10^8", "QLIKE", "DM vs HAR (QLIKE)", "p-value", "DM vs HAR (MSE)", "p-value"], orows,
                                 f"Rolling re-estimation each day. QLIKE = RV/F - log(RV/F) - 1 (Patton 2011), robust to noise in RV. Diebold-Mariano with Newey-West ({L} lags); "
                                 f"a negative statistic means the model beats the HAR. Best by QLIKE: {names_fc[best]}. Level forecasts below the smallest RV of the window were set to it "
                                 f"(insanity filter): " + (", ".join(f"{names_fc[k_]} {v} time(s)" for k_, v in nfloor.items()) if nfloor else "never needed") + ".")))
    k = max(1, len(act) // 500)
    charts.append(chart("Realized volatility and forecasts (annualised, %)", lab_fc[::k],
                        [("realized", 100 * np.sqrt(252 * act[::k])), ("HAR", 100 * np.sqrt(252 * np.maximum(np.array(fc['har']), 1e-12)[::k]))] +
                        ([(names_fc[choice], 100 * np.sqrt(252 * np.maximum(np.array(fc[choice]), 1e-12)[::k]))] if choice != "har" else []), "", "% a year"))
    bh = fits["har"]["b"]
    pers = bh[1] + bh[2] + bh[3]
    tabs.append(N.stage(7, table("What the HAR cascade implies", ["Quantity", "Value", "Interpretation"], [
        ["Persistence (sum of HAR slopes)", f(pers, 3), "close to one: shocks to volatility die out slowly"],
        ["Unconditional volatility implied by the HAR", f(100 * np.sqrt(252 * bh[0] / max(1 - pers, 1e-6)), 2) if pers < 1 else None, "annualised %, b0 / (1 - persistence)"],
        ["Share of the weekly plus monthly components", f((bh[2] + bh[3]) / pers, 3) if pers else None, "how much of the forecast comes from slow-moving traders (Corsi 2009)"]])))
    # ---------------------------------------------------------------- stage 8
    beat = [names_fc[k_] for k_ in fc if k_ != "har" and losses[k_][1].mean() < losses["har"][1].mean() and _dm(losses[k_][1], losses["har"][1], L)[1] < 0.05]
    method = (f"We model daily realized variance with the heterogeneous autoregressive (HAR) model of Corsi (2009), regressing the {h}-day-ahead average RV on its daily, "
              f"weekly and monthly averages. Pre-tests document long memory (GPH) and, where the data allow, leverage, jumps and measurement error. We compare the HAR with "
              + ", ".join(fits[k_]["name"] for k_ in fits if k_ != "har") + (" and a log-HAR" if True else "")
              + f". Coefficients are estimated by OLS with Newey-West standard errors. Forecasts are evaluated out of sample with a rolling {w}-day window using the MSE and QLIKE "
              "losses and Diebold-Mariano tests.")
    results = (f"Realized variance is highly persistent (GPH d = {N.num(dg, 2)}). In the full sample the HAR slopes are {N.num(bh[1], 3)} (daily), {N.num(bh[2], 3)} (weekly) and "
               f"{N.num(bh[3], 3)} (monthly), with persistence {N.num(pers, 3)} and R-squared {N.num(fits['har']['r2'], 3)}. The selection tree chooses {fits[choice]['name']}. "
               f"Out of sample the lowest QLIKE belongs to {names_fc[best]} ({N.num(losses[best][1].mean(), 4)} against {N.num(losses['har'][1].mean(), 4)} for the HAR); "
               + (f"models that beat the HAR significantly at 5% under QLIKE: {', '.join(beat)}." if beat else "no model beats the HAR significantly at 5% under QLIKE.")
               + (f" The in-sample choice, {fits[choice]['name']}, ranks {sorted(fc, key=lambda k_: losses[k_][1].mean()).index(choice) + 1} of {len(fc)} out of sample"
                  + (f" and needed the insanity filter {nfloor[choice]} times." if nfloor.get(choice) else ".") if choice != "har" else ""))
    limits = ("Realized variance is itself an estimate: microstructure noise and the choice of sampling frequency affect both the regressors and the target. The jump split "
              "uses the truncated difference RV - BPV rather than a jump test, and out-of-sample results depend on the window length and the sample period; "
              "one high-volatility episode can dominate the MSE ranking, which is why QLIKE is the main criterion.")
    referee = [("Is the out-of-sample gain robust to the loss function?", "Stage 7 reports MSE and QLIKE side by side."),
               ("Are the standard errors valid with overlapping targets?", f"Newey-West with {L} lags (Stage 4 note)."),
               ("Would a log specification change the ranking?", "Stage 6 (log-HAR coefficients) and Stage 7 (log-HAR forecasts)."),
               ("Are the HAR weights stable over time?", "Stage 6 subsample rows."),
               ("Is the leverage or jump effect economically relevant, not only significant?", "Stage 4 coefficients and the Stage 7 loss reductions."),
               ("Does the model beat a naive random walk?", "Stage 7 random-walk row.")]
    exhibits = [("Table 1", "Descriptive statistics and properties of RV", "Stage 2"), ("Table 2", "HAR regressions", "Stage 4"), ("Table 3", "Diagnostics", "Stage 5"),
                ("Table 4", "Robustness", "Stage 6"), ("Table 5", "Out-of-sample losses and DM tests", "Stage 7"), ("Figure 1", "Realized volatility and forecasts", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("har_rv", spec, None)
    summary = [stat("Days", T), stat("Horizon (days)", h), stat("GPH d of log RV", dg, 3), stat("HAR persistence", pers, 3), stat("Chosen model", fits[choice]["name"]),
               stat("Best out of sample (QLIKE)", names_fc[best]), stat("Out-of-sample forecasts", len(act))]
    notes = ["Nine stages: design, properties of RV (long memory, leverage, jumps, measurement error), model tree, HAR family estimates, diagnostics, robustness (logs, WLS, "
             "subsamples, horizons), rolling out-of-sample evaluation, paper kit and reproducibility.",
             "References: Corsi (2009), Journal of Financial Econometrics 7, 174-196; Andersen, Bollerslev and Diebold (2007), Review of Economics and Statistics 89, 701-720; "
             "Bollerslev, Patton and Quaedvlieg (2016), Journal of Econometrics 192, 1-18; Patton (2011), Journal of Econometrics 160, 246-256; Corsi and Reno (2012), Journal of Business and Economic Statistics 30, 368-380."]
    return result("har_rv", f"Realized volatility forecasting (HAR family), {h}-day horizon", T, summary, tabs, charts, notes)


# ================================================================================================ jump analysis
THETA_BNS = np.pi ** 2 / 4 + np.pi - 5                      # asymptotic variance constant of the ratio jump statistic


def _bns_z(rv, bv, iq, M):
    """Ratio-max-adjusted jump statistic (Barndorff-Nielsen and Shephard 2006; Huang and Tauchen 2005)."""
    return ((rv - bv) / rv) / np.sqrt(THETA_BNS / M * np.maximum(1.0, iq / bv ** 2))


def _lm_test(r, K, alpha):
    """Lee and Mykland (2008): L_i = r_i / sigma_i, sigma_i^2 = (1/(K-2)) sum_{j=i-K+2}^{i-1} |r_j||r_{j-1}|; reject when
    (|L_i| - C_n) / S_n > -log(-log(1 - alpha)). Returns L, the rejection indicator and the scaled statistic."""
    n_all = len(r)
    a = np.abs(r)
    prod = np.concatenate([[np.nan], a[1:] * a[:-1]])        # prod[j] = |r_j||r_{j-1}|
    c = np.sqrt(2 / np.pi)
    Ls = np.full(n_all, np.nan)
    for i in range(K, n_all):
        s2 = np.nansum(prod[i - K + 2:i]) / (K - 2)
        Ls[i] = r[i] / np.sqrt(s2) if s2 > 0 else np.nan
    ok = ~np.isnan(Ls)
    n = int(ok.sum())
    Cn = np.sqrt(2 * np.log(n)) / c - (np.log(np.pi) + np.log(np.log(n))) / (2 * c * np.sqrt(2 * np.log(n)))
    Sn = 1 / (c * np.sqrt(2 * np.log(n)))
    xi = (np.abs(Ls) - Cn) / Sn
    beta = -np.log(-np.log(1 - alpha))
    return Ls, (xi > beta) & ok, xi, beta


def jumps(df, spec):
    rvc = need(spec, "rv", "realized variance")
    bvc = need(spec, "bpv", "bipower variation")
    iqc = need(spec, "iq", "integrated quarticity estimate (MedRQ or tripower quarticity)")
    pc = need(spec, "price", "closing price")
    rvb = spec.get("medrv") or None
    distinct([rvc], [bvc], [iqc], [pc], [rvb] if rvb else [])
    d, labels = _series_frame(df, spec, [rvc, bvc, iqc, pc] + ([rvb] if rvb else []))
    T = len(d)
    if T < 300:
        raise OESError("The jump workflow needs at least 300 days.")
    M = int_option(spec, "m", 78, 10, 100000, "Intraday returns per day")
    alpha = float(spec.get("alpha", 0.001) or 0.001)
    if not 0 < alpha < 0.2:
        raise OESError("The significance level must be between 0 and 0.2.")
    K = int_option(spec, "k", 16, 5, 500, "Lee-Mykland window")
    w = int_option(spec, "window", 750, 250, 5000, "Rolling window for forecasts")
    rv, bv, iq = d[rvc].to_numpy(float), d[bvc].to_numpy(float), d[iqc].to_numpy(float)
    if (rv <= 0).any() or (bv <= 0).any():
        raise OESError("Realized and bipower variation must be positive.")
    px = d[pc].to_numpy(float)
    r = np.concatenate([[np.nan], np.diff(np.log(px))])
    tabs, charts = [], []
    zcrit = stats.norm.ppf(1 - alpha)
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.ts_design(
        "How often does the price jump, how much of total variance do jumps contribute, and can jump days and jump risk be forecast?",
        labels, T, 4, 750,
        extra=[("Intraday sampling behind RV and BPV", f"{M} returns a day", "Sets the precision of the daily jump test: fewer intraday returns, less power."),
               ("Significance level of the daily tests", f"{alpha}", f"With {T} days, about {T * alpha:.1f} false jump days are expected under no jumps; a small alpha keeps the count honest."),
               ("Lee-Mykland window", f"K = {K} days of daily returns", "Lee and Mykland (2008) recommend K = 16 for daily data, 78 for hourly and 270 for 5-minute returns.")])))
    # ---------------------------------------------------------------- stage 2
    z = _bns_z(rv, bv, iq, M)
    jday = z > zcrit
    Ls, lmj, xi, beta = _lm_test(r, K, alpha)
    from statsmodels.stats.diagnostic import acorr_ljungbox
    lbj = acorr_ljungbox(jday.astype(float), lags=[10], return_df=True)
    binom_p = float(stats.binom.sf(jday.sum() - 1, T, alpha))
    share = float(np.maximum(rv - bv, 0).sum() / rv.sum())
    neg_share = float((rv < bv).mean())
    pre = [N.vrow(f"BNS ratio test: days with jumps at {alpha}", int(jday.sum()), binom_p, f"{T * alpha:.1f} expected by chance",
                  f"{int(jday.sum())} jump days ({N.pct(jday.mean())})" if binom_p < 0.05 else "no more jump days than chance",
                  "Jumps are present: separate them from continuous variation." if binom_p < 0.05 else "Treat volatility as continuous; jump forecasting is moot."),
           N.vrow(f"Lee-Mykland on daily returns (K = {K}): days with jumps", int(lmj.sum()), None, f"beta* = {N.num(beta, 3)}",
                  f"{int(lmj.sum())} jump days", "Large daily moves relative to local volatility; compare their dates with the BNS days." if lmj.sum() else "No daily return is extreme relative to local volatility."),
           N.vrow("Agreement of the two tests", f"{int((jday & lmj).sum())} common days", None, None, "the tests answer different questions",
                  "BNS detects jumps within the day; Lee-Mykland flags close-to-close moves, including overnight gaps."),
           N.vrow("Clustering of BNS jump days (Ljung-Box, 10 lags)", float(lbj["lb_stat"].iloc[0]), float(lbj["lb_pvalue"].iloc[0]), f(stats.chi2.ppf(0.95, 10), 3),
                  "jump days cluster" if lbj["lb_pvalue"].iloc[0] < 0.05 else "no clustering", "Jump arrival is predictable: model its intensity (Stage 7)." if lbj["lb_pvalue"].iloc[0] < 0.05 else "Jump arrival looks like a constant-intensity process.", dist="chi2", df=10),
           N.vrow("Jump share of total variance, sum of max(RV - BPV, 0) / sum of RV", share, None, None, N.pct(share), "Before the jump test; noise also makes RV - BPV positive on some days."),
           N.vrow("Days with RV below BPV", neg_share, None, None, N.pct(neg_share), "Noise in both measures; truncating at zero only on these days biases the jump share up, which is why the test is used.")]
    tabs.append(N.stage(2, W.descriptives(pd.DataFrame({"RV x 10^4": 1e4 * rv, "BPV x 10^4": 1e4 * bv, "BNS z": z, "daily return (%)": 100 * r}),
                                         ["RV x 10^4", "BPV x 10^4", "BNS z", "daily return (%)"], labels)))
    tabs.append(N.stage(2, N.vtable("Jump tests", pre, f"BNS: z = ((RV - BPV) / RV) / sqrt(theta / M * max(1, IQ / BPV^2)), theta = pi^2/4 + pi - 5, with IQ from {iqc}; one-sided normal critical value {N.num(zcrit, 3)}. "
                                    "Binomial p-value: probability of at least this many rejections if no day had a jump. Lee-Mykland: Gumbel critical value beta* = -log(-log(1 - alpha)).")))
    # ---------------------------------------------------------------- stage 3
    J = np.where(jday, np.maximum(rv - bv, 0), 0.0)
    C = rv - J
    tree = [("Are there jumps?", f"{int(jday.sum())} BNS jump days, binomial {N.pv(binom_p)}", "yes" if binom_p < 0.05 else "no", "decompose RV = C + J with significant jumps only (Andersen, Bollerslev and Diebold 2007)"),
            ("Which jump-robust variance?", "BPV and, if given, MedRV", "bipower variation",
             "the standard choice for the ratio test; MedRV, more robust to zero returns and to jumps in consecutive intervals (Andersen, Dobrev and Schaumburg 2012), is the check in Stage 5" if rvb else "the standard choice for the ratio test"),
            ("Is jump arrival predictable?", f"Ljung-Box {N.pv(float(lbj['lb_pvalue'].iloc[0]))}", "yes" if lbj["lb_pvalue"].iloc[0] < 0.05 else "no", "logit of jump days on lagged volatility (Stage 7)"),
            ("Model for volatility", "", "HAR-CJ with significant jumps", "continuous and jump parts enter with their own coefficients")]
    tabs.append(N.stage(3, N.tree_table(tree)))
    # ---------------------------------------------------------------- stage 4
    years = pd.Series([s[:4] for s in labels])
    yt = []
    for yr in sorted(years.unique()):
        m_ = (years == yr).to_numpy()
        yt.append([yr, int(m_.sum()), int(jday[m_].sum()), f(100 * jday[m_].mean(), 2), f(100 * J[m_].sum() / rv[m_].sum(), 2), f(100 * np.sqrt(252 * C[m_].mean()), 2), int(lmj[m_].sum())])
    tabs.append(N.stage(4, table("Jumps by year", ["Year", "Days", "BNS jump days", "% of days", "Jump share of variance (%)", "Continuous volatility (annualised %)", "Lee-Mykland jump days"], yt,
                                 f"Significant jumps only: J = 1(z > {N.num(zcrit, 3)}) max(RV - BPV, 0); C = RV - J.")))
    js = J[jday]
    sz = np.sqrt(js) * np.sign(r[jday]) if jday.any() else np.array([])
    tabs.append(N.stage(4, table("Size of the detected jumps", ["Statistic", "Value"], [
        ["Number of jump days", int(jday.sum())], ["Mean jump variance x 10^4", f(1e4 * js.mean(), 4) if len(js) else None],
        ["Mean absolute jump (% of price)", f(100 * np.sqrt(js).mean(), 3) if len(js) else None],
        ["Share of jump days with a negative daily return", f(float(np.nanmean(r[jday] < 0)), 3) if len(js) else None],
        ["Jump share of total variance (significant jumps)", f(J.sum() / rv.sum(), 4)]])))
    # ---------------------------------------------------------------- stage 5
    z_rq = _bns_z(rv, bv, iq, M)
    diag = []
    if rvb:
        mr = d[rvb].to_numpy(float)
        z2 = _bns_z(rv, mr, iq, M)
        diag.append(N.vrow("Jump days with MedRV in place of BPV", int((z2 > zcrit).sum()), None, None, f"{int(((z2 > zcrit) & jday).sum())} shared with BPV",
                           "Robust count: the decomposition does not hinge on the estimator." if abs((z2 > zcrit).sum() - jday.sum()) < 0.3 * max(jday.sum(), 1) else "The count depends on the estimator: report both."))
    zm = z[np.isfinite(z)]
    diag.append(N.vrow("Mean of the BNS z on non-jump days", float(zm[zm <= zcrit].mean()), None, "0 under no jumps", "close to zero" if abs(zm[zm <= zcrit].mean()) < 0.5 else "shifted",
                       "The test is centred on continuous days." if abs(zm[zm <= zcrit].mean()) < 0.5 else "Microstructure noise or a poor quarticity estimate shifts the statistic: try a sparser RV."))
    hl, phl = stats.pearsonr(np.log(C[1:]), jday[1:].astype(float)) if jday.any() else (np.nan, np.nan)
    diag.append(N.vrow("Do jumps occur more on high-volatility days? corr(log C, jump day)", hl, phl, None, "related" if phl < 0.05 else "unrelated",
                       "Report jump intensity conditional on the volatility level." if phl < 0.05 else "Jump arrival is independent of the level of volatility."))
    tabs.append(N.stage(5, N.vtable("Checks on the decomposition", diag)))
    # ---------------------------------------------------------------- stage 6
    rob = []
    for a_ in (0.05, 0.01, 0.001, 0.0001):
        zc = stats.norm.ppf(1 - a_)
        jd = z > zc
        rob.append([f"BNS, alpha = {a_}", int(jd.sum()), f(100 * jd.mean(), 2), f(100 * np.where(jd, np.maximum(rv - bv, 0), 0).sum() / rv.sum(), 2), f(T * a_, 1)])
    for KK in sorted({10, 16, 30, 60} - {K}):
        _, lm2, _, _ = _lm_test(r, KK, alpha)
        rob.append([f"Lee-Mykland, K = {KK}", int(lm2.sum()), f(100 * lm2.mean(), 2), None, None])
    zz = ((rv - bv) / rv) / np.sqrt(THETA_BNS / M)
    rob.append(["BNS without the quarticity adjustment", int((zz > zcrit).sum()), f(100 * (zz > zcrit).mean(), 2), None, f(T * alpha, 1)])
    half = T // 2
    rob.append([f"First half ({labels[0]} to {labels[half - 1]})", int(jday[:half].sum()), f(100 * jday[:half].mean(), 2), f(100 * J[:half].sum() / rv[:half].sum(), 2), f(half * alpha, 1)])
    rob.append([f"Second half ({labels[half]} to {labels[-1]})", int(jday[half:].sum()), f(100 * jday[half:].mean(), 2), f(100 * J[half:].sum() / rv[half:].sum(), 2), f((T - half) * alpha, 1)])
    tabs.append(N.stage(6, table("Robustness of the jump counts", ["Variation", "Jump days", "% of days", "Jump share of variance (%)", "Expected false jump days"], rob,
                                 "A count well above the false-positive count at every alpha is strong evidence of jumps; the share of variance is less sensitive than the count.")))
    # ---------------------------------------------------------------- stage 7: jump forecasting
    import statsmodels.api as sm
    lc = np.log(C)
    Xlog = pd.DataFrame({"log C (t)": lc, "log C weekly": pd.Series(lc).rolling(5).mean(), "jump day (t)": jday.astype(float),
                         "jumps in the past 22 days": pd.Series(jday.astype(float)).rolling(22).sum(), "negative return (t)": np.minimum(np.nan_to_num(r), 0) * 100})
    yj = pd.Series(jday.astype(float)).shift(-1)
    D = pd.concat([Xlog, yj.rename("y")], axis=1).dropna()
    lrows, auc_in = [], np.nan
    try:
        lg = sm.Logit(D["y"], sm.add_constant(D[Xlog.columns])).fit(disp=0, cov_type="HC1")
        for nm in ["const"] + list(Xlog.columns):
            lrows.append([nm, f(lg.params[nm], 4), f(lg.bse[nm], 4), f(lg.pvalues[nm], 4)])
        lrows.append(["McFadden pseudo R-squared", f(lg.prsquared, 4), None, None])
    except Exception:
        lg = None
    def auc(y, s):
        y, s = np.asarray(y), np.asarray(s)
        pos, neg = s[y == 1], s[y == 0]
        if len(pos) == 0 or len(neg) == 0:
            return np.nan
        rk = stats.rankdata(np.concatenate([pos, neg]))
        return float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
    if lg is not None:
        auc_in = auc(D["y"], lg.predict(sm.add_constant(D[Xlog.columns])))
        tabs.append(N.stage(7, table("Forecasting jump days: logit of a jump tomorrow", ["Regressor", "Coefficient", "Robust s.e.", "p-value"], lrows, f"In-sample AUC {N.num(auc_in, 3)} (0.5 = no skill).")))
    # rolling out of sample: logit probabilities and HAR-CJ volatility
    probs, ys, base = [], [], []
    yv = _har_target(rv, 1)
    Xh, _ = _har_x(rv, kind="har")
    Jw, Cw = pd.Series(J).rolling(5).mean().to_numpy(), pd.Series(C).rolling(5).mean().to_numpy()
    Jm, Cm = pd.Series(J).rolling(22).mean().to_numpy(), pd.Series(C).rolling(22).mean().to_numpy()
    Xcj = np.column_stack([np.ones(T), C, Cw, Cm, J, Jw, Jm])
    fh, fcj, act = [], [], []
    idx = D.index.to_numpy()
    for t0 in range(w, T - 1):
        tr = idx[(idx < t0) & (idx >= t0 - w)]
        if t0 in idx and len(tr) > 50 and D.loc[tr, "y"].sum() >= 3:
            try:
                m_ = sm.Logit(D.loc[tr, "y"], sm.add_constant(D.loc[tr, Xlog.columns], has_constant="add")).fit(disp=0)
                probs.append(float(m_.predict(sm.add_constant(D.loc[[t0], Xlog.columns], has_constant="add")).iloc[0]))
                ys.append(float(D.loc[t0, "y"]))
                base.append(float(D.loc[tr, "y"].mean()))
            except Exception:
                pass
        rows_ = np.arange(t0 - w, t0)
        for X_, out_ in ((Xh, fh), (Xcj, fcj)):
            ok = rows_[~np.isnan(X_[rows_]).any(1) & ~np.isnan(yv[rows_])]
            b_ = np.linalg.lstsq(X_[ok], yv[ok], rcond=None)[0]
            out_.append(max(float(X_[t0] @ b_), rv[t0 - w:t0].min()))
        act.append(yv[t0])
    act, fh, fcj = np.array(act), np.array(fh), np.array(fcj)
    from .finance import _dm
    ql = lambda a, f_: a / f_ - np.log(a / f_) - 1
    dmq = _dm(ql(act, fcj), ql(act, fh), 5)
    probs, ys, base = np.array(probs), np.array(ys), np.array(base)
    auc_oos = auc(ys, probs)
    brier, brier0 = float(np.mean((probs - ys) ** 2)), float(np.mean((base - ys) ** 2))
    tabs.append(N.stage(7, table(f"Out-of-sample jump forecasting (rolling {w}-day window)", ["Forecast", "Measure", "Value", "Benchmark", "Comparison"], [
        ["Jump day tomorrow (logit)", "AUC", f(auc_oos, 3), "0.5", "skill" if auc_oos > 0.55 else ("no skill (below chance)" if auc_oos < 0.5 else "little skill")],
        ["Jump day tomorrow (logit)", "Brier score", f(brier, 4), f"{N.num(brier0, 4)} (unconditional rate)", "better" if brier < brier0 else "not better"],
        ["RV tomorrow: HAR-CJ vs HAR", "QLIKE", f(ql(act, fcj).mean(), 4), f(ql(act, fh).mean(), 4), f"DM = {N.num(dmq[0], 2)}, {N.pv(dmq[1])}"]],
        f"{len(ys)} logit forecasts and {len(act)} volatility forecasts; every forecast uses only the preceding {w} days.")))
    charts.append(chart("BNS jump statistic and its critical value", labels, [("z", z), ("critical value", np.full(T, zcrit))], "", "z"))
    charts.append(chart("Continuous and jump variance (annualised volatility, %)", labels, [("continuous", 100 * np.sqrt(252 * C)), ("jump", 100 * np.sqrt(252 * J))], "", "%"))
    # ---------------------------------------------------------------- stage 8
    method = (f"We identify jumps day by day with the ratio test of Barndorff-Nielsen and Shephard (2006) in the max-adjusted form of Huang and Tauchen (2005), using "
              f"{M} intraday returns a day, bipower variation as the jump-robust variance and {iqc} as the integrated quarticity, at the {alpha} level. We complement it with the "
              f"Lee and Mykland (2008) test on daily returns (window K = {K}). Following Andersen, Bollerslev and Diebold (2007), realized variance is split into a continuous part "
              "and significant jumps. We test whether jump days cluster, forecast them with a logit on lagged continuous volatility and past jumps, and compare HAR-CJ and HAR "
              f"forecasts of realized variance out of sample with a rolling {w}-day window.")
    results = (f"The ratio test finds {int(jday.sum())} jump days out of {T} ({N.pct(jday.mean())}), against {T * alpha:.1f} expected by chance (binomial {N.pv(binom_p)}); "
               f"significant jumps account for {N.pct(J.sum() / rv.sum())} of total variance. The Lee-Mykland test flags {int(lmj.sum())} days, {int((jday & lmj).sum())} of them shared. "
               f"Jump days {'cluster' if lbj['lb_pvalue'].iloc[0] < 0.05 else 'do not cluster'} (Ljung-Box {N.pv(float(lbj['lb_pvalue'].iloc[0]))}). Out of sample the jump logit has an AUC of "
               f"{N.num(auc_oos, 3)}, and the HAR-CJ QLIKE is {N.num(ql(act, fcj).mean(), 4)} against {N.num(ql(act, fh).mean(), 4)} for the HAR (DM {N.pv(dmq[1])}).")
    limits = ("Daily tests cannot locate a jump within the day or separate several jumps on one day; the daily Lee-Mykland test also flags overnight gaps, which the intraday "
              "measures exclude. Detection depends on the sampling frequency behind RV and BPV, on microstructure noise and on the quarticity estimator; jump days are rare, "
              "so the logit is estimated on few events and its out-of-sample skill is imprecise.")
    referee = [("How many jump days would appear by chance?", "Stage 2 binomial row and the expected counts in Stage 6."),
               ("Does the result depend on the significance level or on the quarticity estimator?", "Stage 6 rows by alpha and without the quarticity adjustment."),
               ("Are intraday jumps and overnight moves confused?", "Stage 2 agreement row: BNS uses intraday returns, Lee-Mykland daily returns."),
               ("Is microstructure noise driving the detections?", "Stage 5 centring check; rerun with a sparser sampling frequency."),
               ("Do jumps help forecast volatility beyond the continuous part?", "Stage 7 HAR-CJ vs HAR Diebold-Mariano test."),
               ("Is jump arrival predictable at all?", "Stage 2 clustering test and the Stage 7 AUC.")]
    exhibits = [("Table 1", "Descriptives and jump tests", "Stage 2"), ("Table 2", "Jumps by year", "Stage 4"), ("Table 3", "Robustness of the counts", "Stage 6"),
                ("Table 4", "Jump logit and out-of-sample forecasts", "Stage 7"), ("Figure 1", "BNS statistic", "Stage 7 chart"), ("Figure 2", "Continuous and jump variance", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("jumps", spec, None)
    summary = [stat("Days", T), stat("BNS jump days", int(jday.sum())), stat("Expected by chance", round(T * alpha, 1)), stat("Jump share of variance", float(J.sum() / rv.sum()), 4),
               stat("Lee-Mykland jump days", int(lmj.sum())), stat("Out-of-sample AUC (jump days)", auc_oos, 3)]
    notes = ["Nine stages: design, jump tests (BNS ratio, Lee-Mykland, clustering), choice of decomposition, jumps by year, checks, robustness, jump and volatility forecasting, paper kit, reproducibility.",
             "References: Barndorff-Nielsen and Shephard (2006), Journal of Financial Econometrics 4, 1-30; Huang and Tauchen (2005), Journal of Financial Econometrics 3, 456-499; "
             "Lee and Mykland (2008), Review of Financial Studies 21, 2535-2563; Andersen, Bollerslev and Diebold (2007), Review of Economics and Statistics 89, 701-720; "
             "Andersen, Dobrev and Schaumburg (2012), Journal of Econometrics 169, 75-93."]
    return result("jumps", "Jump analysis: tests, decomposition and forecasting", T, summary, tabs, charts, notes)


# ================================================================================================ seasonal unit roots and seasonal cointegration (quarterly)
def _lagv(x, k):
    out = np.full(len(x), np.nan)
    if k == 0:
        return x.copy()
    out[k:] = x[:-k]
    return out


def _seas_filters(y):
    """HEGY transforms of a quarterly series: y1 keeps the zero-frequency root, y2 the root -1, y3 the roots +-i."""
    y1 = y + _lagv(y, 1) + _lagv(y, 2) + _lagv(y, 3)
    y2 = -(y - _lagv(y, 1) + _lagv(y, 2) - _lagv(y, 3))
    y3 = -(y - _lagv(y, 2))
    d4 = y - _lagv(y, 4)
    return y1, y2, y3, d4


def _det(T, det, start_q):
    q = (np.arange(T) + start_q) % 4
    cols = [np.ones(T)]
    if "s" in det:
        cols += [(q == j).astype(float) for j in (1, 2, 3)]
    if "t" in det:
        cols.append(np.arange(T, dtype=float))
    return np.column_stack(cols)


def _hegy(y, p, det, start_q=0):
    """HEGY (1990) regression. Returns t(pi1), t(pi2), F(pi3, pi4), F(pi2..pi4), F(pi1..pi4), residuals, n."""
    T = len(y)
    y1, y2, y3, d4 = _seas_filters(y)
    X = [_lagv(y1, 1), _lagv(y2, 1), _lagv(y3, 2), _lagv(y3, 1)]
    X += [_lagv(d4, j) for j in range(1, p + 1)]
    Dm = _det(T, det, start_q)
    Z = np.column_stack(X + [Dm[:, j] for j in range(Dm.shape[1])])
    ok = ~np.isnan(Z).any(1) & ~np.isnan(d4)
    Z, yy = Z[ok], d4[ok]
    n, k = Z.shape
    b, res, rk, _ = np.linalg.lstsq(Z, yy, rcond=None)
    e = yy - Z @ b
    s2 = e @ e / (n - k)
    V = s2 * np.linalg.pinv(Z.T @ Z)
    t = b[:4] / np.sqrt(np.diag(V)[:4])
    def F(idx):
        bb = b[idx]
        return float(bb @ np.linalg.solve(V[np.ix_(idx, idx)], bb) / len(idx))
    return dict(t1=t[0], t2=t[1], F34=F([2, 3]), F234=F([1, 2, 3]), F1234=F([0, 1, 2, 3]), e=e, n=n, k=k)


def _hegy_null(T, p_sim, det, sims, rng):
    out = []
    for _ in range(sims):
        e = rng.standard_normal(T + 8)
        y = np.zeros(T + 8)
        for t in range(4, T + 8):
            y[t] = y[t - 4] + e[t]
        r = _hegy(y[8:], p_sim, det)
        out.append([r["t1"], r["t2"], r["F34"], r["F234"], r["F1234"]])
    out = np.array(out)
    return dict(t1=np.percentile(out[:, 0], [1, 5, 10]), t2=np.percentile(out[:, 1], [1, 5, 10]),
                F34=np.percentile(out[:, 2], [99, 95, 90]), F234=np.percentile(out[:, 3], [99, 95, 90]), F1234=np.percentile(out[:, 4], [99, 95, 90]), draws=out)


def _hegy_lag(y, det, pmax, start_q):
    best = (np.inf, 0)
    for p in range(0, pmax + 1):
        r = _hegy(y[pmax - p:], p, det, (start_q + pmax - p) % 4)
        bic = r["n"] * np.log(r["e"] @ r["e"] / r["n"]) + r["k"] * np.log(r["n"])
        if bic < best[0]:
            best = (bic, p)
    return best[1]


def _canova_hansen(y, start_q=0):
    """Canova-Hansen (1995) test of stable seasonality on the first difference: residuals of dy on a constant and the
    seasonal cycles, partial sums with the cycles, Newey-West variance. Returns L for frequency pi, pi/2 and jointly."""
    dy = np.diff(y)
    T = len(dy)
    q = (np.arange(T) + start_q + 1) % 4
    th = 2 * np.pi * q / 4
    Fm = np.column_stack([np.cos(np.pi * q), np.cos(th), np.sin(th)])        # frequency pi (1 regressor) and pi/2 (2)
    Z = np.column_stack([np.ones(T), Fm])
    e = dy - Z @ np.linalg.lstsq(Z, dy, rcond=None)[0]
    U = Fm * e[:, None]
    S = np.cumsum(U, 0)
    L_ = int(np.floor(4 * (T / 100) ** 0.25))
    Om = U.T @ U / T
    for j in range(1, L_ + 1):
        G = U[j:].T @ U[:-j] / T
        Om += (1 - j / (L_ + 1)) * (G + G.T)
    def Lstat(idx):
        Oi = np.linalg.inv(Om[np.ix_(idx, idx)])
        return float(sum(S[t, idx] @ Oi @ S[t, idx] for t in range(T)) / T ** 2)
    return Lstat([0]), Lstat([1, 2]), Lstat([0, 1, 2])


def _seas_coint(c, x, p):
    """Engle, Granger, Hylleberg and Lee (1993): residual-based tests at frequency 0, 1/2 and 1/4 (annual)."""
    c1, c2, c3, _ = _seas_filters(c)
    x1, x2, x3, _ = _seas_filters(x)
    out = {}
    # zero frequency
    ok = ~np.isnan(c1) & ~np.isnan(x1)
    Z = np.column_stack([np.ones(ok.sum()), x1[ok]])
    b1 = np.linalg.lstsq(Z, c1[ok], rcond=None)[0]
    u = c1[ok] - Z @ b1
    du = np.diff(u)
    R = np.column_stack([u[p:-1]] + [du[p - j:len(du) - j] for j in range(1, p + 1)])
    yy = du[p:]
    bb = np.linalg.lstsq(R, yy, rcond=None)[0]
    ee = yy - R @ bb
    s2 = ee @ ee / (len(yy) - R.shape[1])
    out["zero"] = dict(stat=float(bb[0] / np.sqrt(s2 * np.linalg.pinv(R.T @ R)[0, 0])), coef=b1, u=u)
    # semiannual frequency: (1 + L) v_t = rho (-v_{t-1}) + lags
    ok = ~np.isnan(c2) & ~np.isnan(x2)
    Z = np.column_stack([x2[ok]])
    b2 = np.linalg.lstsq(Z, c2[ok], rcond=None)[0]
    v = c2[ok] - Z @ b2
    sv = v[1:] + v[:-1]
    R = np.column_stack([-v[p:-1]] + [sv[p - j:len(sv) - j] for j in range(1, p + 1)])
    yy = sv[p:]
    bb = np.linalg.lstsq(R, yy, rcond=None)[0]
    ee = yy - R @ bb
    s2 = ee @ ee / (len(yy) - R.shape[1])
    out["semi"] = dict(stat=float(bb[0] / np.sqrt(s2 * np.linalg.pinv(R.T @ R)[0, 0])), coef=b2, u=v)
    # annual frequency: w_t = c3 - g1 x3_t - g2 x3_{t-1}; (1 + L^2) w_t = a1 (-w_{t-2}) + a2 (-w_{t-1}) + lags; F on a1 = a2 = 0
    ok = ~np.isnan(c3) & ~np.isnan(x3) & ~np.isnan(_lagv(x3, 1))
    Z = np.column_stack([x3[ok], _lagv(x3, 1)[ok]])
    b3 = np.linalg.lstsq(Z, c3[ok], rcond=None)[0]
    w = c3[ok] - Z @ b3
    sw = w[2:] + w[:-2]
    n3 = len(sw)
    R = np.column_stack([-w[p:n3 - 0][:n3 - p] if False else -w[p:len(w) - 2], -w[p + 1:len(w) - 1]] + [sw[p - j:n3 - j] for j in range(1, p + 1)])
    yy = sw[p:]
    bb = np.linalg.lstsq(R, yy, rcond=None)[0]
    ee = yy - R @ bb
    s2 = ee @ ee / (len(yy) - R.shape[1])
    V = s2 * np.linalg.pinv(R.T @ R)
    Fv = float(bb[:2] @ np.linalg.solve(V[:2, :2], bb[:2]) / 2)
    out["annual"] = dict(stat=Fv, coef=b3, u=w)
    return out


def _seas_coint_null(T, p, sims, rng):
    st = []
    for _ in range(sims):
        ys = []
        for _k in range(2):
            e = rng.standard_normal(T + 8)
            y = np.zeros(T + 8)
            for t in range(4, T + 8):
                y[t] = y[t - 4] + e[t]
            ys.append(y[8:])
        r = _seas_coint(ys[0], ys[1], p)
        st.append([r["zero"]["stat"], r["semi"]["stat"], r["annual"]["stat"]])
    st = np.array(st)
    return dict(zero=np.percentile(st[:, 0], [1, 5, 10]), semi=np.percentile(st[:, 1], [1, 5, 10]), annual=np.percentile(st[:, 2], [99, 95, 90]))


def _root_poly(r):
    """Lag polynomial removing the unit roots found by HEGY: (1-L) at zero, (1+L) at 1/2, (1+L^2) at 1/4."""
    c = np.array([1.0])
    if r.get("root0"):
        c = np.convolve(c, [1.0, -1.0])
    if r.get("rootpi"):
        c = np.convolve(c, [1.0, 1.0])
    if r.get("rooti"):
        c = np.convolve(c, [1.0, 0.0, 1.0])
    return c


def _poly_name(c):
    return {1: "levels", 2: "first differences" if c[1] < 0 else "(1+L) differences", 3: "(1-L^2) differences" if len(c) == 3 and c[1] == 0 and c[2] < 0 else "second-order differences",
            4: "(1-L)(1+L^2) differences" if c[1] < 0 else "(1+L)(1+L^2) differences", 5: "fourth differences"}[len(c)]


def _apply_poly(v, c):
    out = np.full(len(v), np.nan)
    k = len(c) - 1
    for t in range(k, len(v)):
        out[t] = sum(c[j] * v[t - j] for j in range(k + 1))
    return out


def seasonal_coint(df, spec):
    y = need(spec, "y", "dependent variable")
    x = need(spec, "x", "partner variable")
    distinct([y], [x])
    d, labels = _series_frame(df, spec, [y, x])
    freq, ppy = N.frequency_of(labels)
    if spec.get("time") and ppy not in (4, None):
        raise OESError("This workflow is for quarterly data (HEGY and EGHL tests at the four quarterly frequencies).")
    T = len(d)
    if T < 48:
        raise OESError("The seasonal workflow needs at least 48 quarters.")
    det = str(spec.get("deterministics", "cst"))
    if det not in ("c", "cs", "cst"):
        raise OESError("Deterministic terms must be c, cs or cst.")
    pmax = int_option(spec, "max_lags", 6, 0, 12, "Maximum lag of the fourth difference")
    sims = int_option(spec, "sims", 3000, 200, 20000, "Simulations for the critical values")
    seed = N.seed_of(spec, 1990)
    rng = np.random.default_rng(seed)
    import re as _re
    m0 = _re.match(r"\d{4}[Qq](\d)", labels[0])
    sq = int(m0.group(1)) - 1 if m0 else 0
    Yv, Xv = d[y].to_numpy(float), d[x].to_numpy(float)
    detname = {"c": "constant", "cs": "constant and seasonal dummies", "cst": "constant, seasonal dummies and trend"}[det]
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.ts_design(
        f"Do {y} and {x} have unit roots at the seasonal frequencies, and do they share a long-run relation at each frequency (zero, semiannual, annual)?",
        labels, T, 2, 80,
        extra=[("Seasonal structure", "quarterly, unadjusted data needed", "Seasonally adjusted data remove exactly what this workflow tests; use the raw series."),
               ("Deterministic terms", detname, "HEGY critical values depend on them; seasonal dummies are needed to test the seasonal roots against deterministic seasonality."),
               ("Critical values", f"simulated for T = {T} with {sims} draws (seed {seed})", "Exact for this sample size and specification; HEGY (1990) tabulate only T = 48 to 200.")])))
    # ---------------------------------------------------------------- stage 2
    null = _hegy_null(T, 0, det, sims, rng)
    pre, hres = [], {}
    for v in (y, x):
        s_ = d[v].to_numpy(float)
        p = _hegy_lag(s_, det, pmax, sq)
        r = _hegy(s_, p, det, sq)
        hres[v] = dict(r=r, p=p, root0=r["t1"] > null["t1"][1], rootpi=r["t2"] > null["t2"][1], rooti=r["F34"] < null["F34"][1])
        h_ = hres[v]
        pre.append(N.vrow(f"{v}: HEGY t(pi1), zero frequency ({p} lags)", r["t1"], float((null["draws"][:, 0] <= r["t1"]).mean()), null["t1"][1],
                          "unit root at frequency 0" if h_["root0"] else "no zero-frequency root", "Take the long-run relation at frequency 0 into the cointegration tests." if h_["root0"] else "Stationary around a trend in the long run."))
        pre.append(N.vrow(f"{v}: HEGY t(pi2), semiannual frequency", r["t2"], float((null["draws"][:, 1] <= r["t2"]).mean()), null["t2"][1],
                          "unit root at frequency 1/2" if h_["rootpi"] else "no semiannual root", "Test semiannual cointegration." if h_["rootpi"] else "Seasonal dummies capture the semiannual pattern."))
        pre.append(N.vrow(f"{v}: HEGY F(pi3, pi4), annual frequency", r["F34"], float((null["draws"][:, 2] >= r["F34"]).mean()), null["F34"][1],
                          "unit roots at frequency 1/4" if h_["rooti"] else "no annual root", "Test annual-frequency cointegration." if h_["rooti"] else "Seasonal dummies capture the annual pattern."))
        pre.append(N.vrow(f"{v}: F(pi2, pi3, pi4), all seasonal roots", r["F234"], float((null["draws"][:, 3] >= r["F234"]).mean()), null["F234"][1],
                          "all seasonal roots not rejected" if r["F234"] < null["F234"][1] else "not all seasonal roots",
                          "The seasonal difference (1 - L^4) is consistent with the data." if r["F234"] < null["F234"][1] else "The fourth difference over-differences: Stage 3 builds the filter from the individual roots above."))
        L1, L2, L3 = _canova_hansen(s_, sq)
        pre.append(N.vrow(f"{v}: Canova-Hansen, joint seasonal stability (first difference)", L3, None, 1.01, "unstable seasonality" if L3 > 1.01 else "stable seasonality",
                          "Confirms seasonal unit roots from the other side (stationarity null)." if L3 > 1.01 else "Deterministic seasonality is not rejected; weigh against the HEGY result."))
    tabs.append(N.stage(2, W.descriptives(d, [y, x], labels)))
    tabs.append(N.stage(2, N.vtable("Seasonal unit-root tests", pre,
                                    f"HEGY regression of the fourth difference on the transformed lagged levels, {detname}, lags by BIC (max {pmax}). Critical values and p-values simulated for "
                                    f"this sample (seasonal random walk, {sims} draws). Canova-Hansen: Lagrange multiplier test of stable seasonal dummies on the first difference, "
                                    "Newey-West variance; 5% critical value 1.01 for three degrees of freedom (Canova and Hansen 1995).")))
    # ---------------------------------------------------------------- stage 3
    pc = max(hres[y]["p"], hres[x]["p"], 1)
    sc = _seas_coint(Yv, Xv, pc)
    cn = _seas_coint_null(T, pc, max(400, sims // 2), rng)
    both = {fr: all(hres[v][k_] for v in (y, x)) for fr, k_ in (("zero", "root0"), ("semi", "rootpi"), ("annual", "rooti"))}
    rej = {"zero": sc["zero"]["stat"] < cn["zero"][1], "semi": sc["semi"]["stat"] < cn["semi"][1], "annual": sc["annual"]["stat"] > cn["annual"][1]}
    crow = []
    lab_fr = {"zero": "zero frequency (long run)", "semi": "semiannual frequency (1/2)", "annual": "annual frequency (1/4)"}
    for fr in ("zero", "semi", "annual"):
        crow.append(N.vrow(f"EGHL cointegration at the {lab_fr[fr]}", sc[fr]["stat"], None, cn[fr][1],
                           ("cointegrated" if rej[fr] else "not cointegrated") if both[fr] else "not applicable (the root is not in both series)",
                           ("Include this error-correction term in the seasonal ECM." if rej[fr] else "Leave this frequency in differences.") if both[fr] else "Not applicable: the frequency needs a unit root in both series."))
    tabs.append(N.stage(3, N.vtable("Seasonal cointegration tests (Engle, Granger, Hylleberg and Lee 1993)", crow,
                                    f"Residual-based tests with {pc} augmentation lag(s). Zero and semiannual: t statistics (reject when below the critical value); annual: F statistic on the two "
                                    f"coefficients (reject when above). Critical values simulated from independent seasonal random walks ({max(400, sims // 2)} draws).")))
    ect = [fr for fr in ("zero", "semi", "annual") if rej[fr] and both[fr]]
    cy, cx = _root_poly(hres[y]), _root_poly(hres[x])
    pname = _poly_name(cy)
    tree = [("Which seasonal roots does each series have?", "; ".join(f"{v}: " + ", ".join(nm for nm, k_ in (("0", "root0"), ("1/2", "rootpi"), ("1/4", "rooti")) if hres[v][k_]) for v in (y, x)), "see Stage 2", "only frequencies with a root in both series can cointegrate"),
            ("At which frequencies are the series cointegrated?", "EGHL tests", ", ".join(lab_fr[fr] for fr in ect) or "none", "error-correction terms for these frequencies" if ect else "no error-correction term"),
            ("Which filter removes exactly the roots found?", f"roots of {y}: " + (", ".join(nm for nm, k_ in (("0", "root0"), ("1/2", "rootpi"), ("1/4", "rooti")) if hres[y][k_]) or "none"),
             pname, "the fourth difference over-differences when some seasonal roots are absent; deterministic seasonality is left to the dummies"),
            ("Model", "", "seasonal error-correction model" if ect else f"VAR equation in {pname} with seasonal dummies",
             "fourth differences on the left, the selected error-correction terms and lagged fourth differences on the right (EGHL 1993)" if ect else
             "no frequency is cointegrated, so the series are modelled in the differences implied by their roots; the fourth-difference VAR is the baseline")]
    tabs.append(N.stage(3, N.tree_table(tree)))
    # ---------------------------------------------------------------- stage 4
    def ecm_design(terms, p_):
        _, _, _, d4c = _seas_filters(Yv)
        _, _, _, d4x = _seas_filters(Xv)
        cols, names = [], []
        c1, c2, c3, _ = _seas_filters(Yv)
        x1, x2, x3, _ = _seas_filters(Xv)
        if "zero" in terms:
            b1 = sc["zero"]["coef"]
            cols.append(_lagv(c1 - b1[0] - b1[1] * x1, 1)); names.append("EC zero frequency (t-1)")
        if "semi" in terms:
            b2 = sc["semi"]["coef"]
            cols.append(_lagv(c2 - b2[0] * x2, 1)); names.append("EC semiannual (t-1)")
        if "annual" in terms:
            b3 = sc["annual"]["coef"]
            w = c3 - b3[0] * x3 - b3[1] * _lagv(x3, 1)
            cols += [_lagv(w, 2), _lagv(w, 1)]; names += ["EC annual (t-2)", "EC annual (t-1)"]
        for j in range(1, p_ + 1):
            cols += [_lagv(d4c, j), _lagv(d4x, j)]; names += [f"D4 {y} (t-{j})", f"D4 {x} (t-{j})"]
        Dm = _det(T, "cs", sq)
        cols += [Dm[:, j] for j in range(Dm.shape[1])]; names += ["constant", "Q2 dummy", "Q3 dummy", "Q4 dummy"]
        Z = np.column_stack(cols)
        ok = ~np.isnan(Z).any(1) & ~np.isnan(d4c)
        return d4c, Z, names, ok
    p_ecm = min(pc, 4)
    d4c, Z, enames, ok = ecm_design(ect, p_ecm)
    b, se, e, V = _hac_ols(d4c[ok], Z[ok], 4)
    d4b, Zb, bnames, okb = ecm_design([], p_ecm)
    bb_, seb, eb, _ = _hac_ols(d4b[okb], Zb[okb], 4)
    rows = []
    for nm in list(dict.fromkeys(enames + bnames)):
        r_ = [nm]
        for (nn, bv, sv) in ((bnames, bb_, seb), (enames, b, se)):
            if nm in nn:
                i = nn.index(nm)
                r_.append(f"{bv[i]:.4f}" + ("*" if abs(bv[i] / sv[i]) > 1.96 else "") + f" ({sv[i]:.4f})")
            else:
                r_.append("")
        rows.append(r_)
    r2 = lambda yv_, ev: 1 - ev @ ev / ((yv_ - yv_.mean()) @ (yv_ - yv_.mean()))
    rows.append(["R-squared", f(r2(d4b[okb], eb), 3), f(r2(d4c[ok], e), 3)])
    # the model in the differences implied by the HEGY roots (the tree's choice when no frequency cointegrates)
    def filt_design(Yv_, Xv_, p_):
        fy, fx = _apply_poly(Yv_, cy), _apply_poly(Xv_, cx)
        cols = []
        for j in range(1, p_ + 1):
            cols += [_lagv(fy, j), _lagv(fx, j)]
        Dm = _det(len(Yv_), "cs", sq)
        return fy, np.column_stack(cols + [Dm[:, j] for j in range(4)])
    fy, Zf = filt_design(Yv, Xv, p_ecm)
    okf = ~np.isnan(Zf).any(1) & ~np.isnan(fy)
    bf, sef, ef, _ = _hac_ols(fy[okf], Zf[okf], 4)
    fnames = [n_ for j in range(1, p_ecm + 1) for n_ in (f"filtered {y} (t-{j})", f"filtered {x} (t-{j})")] + ["constant", "Q2 dummy", "Q3 dummy", "Q4 dummy"]
    frows = [[nm, f"{bf[i]:.4f}" + ("*" if abs(bf[i] / sef[i]) > 1.96 else "") + f" ({sef[i]:.4f})"] for i, nm in enumerate(fnames)] + [["R-squared", f(r2(fy[okf], ef), 3)]]
    tabs.append(N.stage(4, table(f"Model in {pname} of {y} (filter from the HEGY roots: {y} {_poly_name(cy)}, {x} {_poly_name(cx)})", ["Regressor", "Estimate (s.e.)"], frows,
                                 "OLS with Newey-West standard errors (4 lags), seasonal dummies for the deterministic seasonal pattern; * = |t| > 1.96.")))
    if not ect:
        e = ef                                         # diagnostics of the tree's choice
    if ect:
        tabs.append(N.stage(4, table(f"Fourth-difference model of {y}: baseline (no error correction) and seasonal ECM", ["Regressor", "Baseline: VAR equation in D4", "Seasonal ECM"], rows,
                                     "OLS, Newey-West standard errors (4 lags) in parentheses; * = |t| > 1.96. Error-correction terms use the first-step EGHL coefficients: "
                                     + "; ".join(f"{lab_fr[fr]}: {', '.join(f(v_, 3) for v_ in sc[fr]['coef'])}" for fr in ect) + ".")))
    else:
        tabs.append(N.stage(4, table(f"Baseline: VAR equation of {y} in fourth differences", ["Regressor", "Estimate (s.e.)"], [r_[:2] for r_ in rows],
                                     "OLS, Newey-West standard errors (4 lags) in parentheses; * = |t| > 1.96. No frequency cointegrates, so there is no seasonal ECM.")))
    # ---------------------------------------------------------------- stage 5
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    from statsmodels.stats.stattools import jarque_bera
    lb4 = acorr_ljungbox(e, lags=[8], return_df=True)
    jb = jarque_bera(e)
    ar = het_arch(e, nlags=4)
    ecp = [i for i, nm in enumerate(enames) if nm.startswith("EC")]
    sign_ok = all(b[i] < 0 for i in ecp if "annual" not in enames[i]) if ecp else True
    diag = [N.vrow("Ljung-Box, 8 lags", float(lb4["lb_stat"].iloc[0]), float(lb4["lb_pvalue"].iloc[0]), f(stats.chi2.ppf(0.95, 8), 3), "autocorrelated" if lb4["lb_pvalue"].iloc[0] < 0.05 else "white noise",
                    "Add lags of the differenced series (Stage 6 varies them)." if lb4["lb_pvalue"].iloc[0] < 0.05 else "Lag length is adequate.", dist="chi2", df=8),
            N.vrow("Jarque-Bera", float(jb[0]), float(jb[1]), f(stats.chi2.ppf(0.95, 2), 3), "non-normal" if jb[1] < 0.05 else "normal", "Check for outlier quarters (strikes, tax changes)." if jb[1] < 0.05 else "Nothing to change.", dist="chi2", df=2),
            N.vrow("ARCH LM, 4 lags", float(ar[0]), float(ar[1]), f(stats.chi2.ppf(0.95, 4), 3), "heteroskedastic" if ar[1] < 0.05 else "homoskedastic", "HAC errors are used." if ar[1] < 0.05 else "Nothing to change.", dist="chi2", df=4),
            N.vrow("Error-correction signs (zero and semiannual terms negative)", "; ".join(f"{enames[i]} {N.num(b[i], 3)}" for i in ecp) or "no error-correction terms", None, None,
                   ("consistent with adjustment" if sign_ok else "wrong sign") if ecp else "not applicable",
                   ("The relation is error-correcting." if sign_ok else "A positive coefficient moves away from equilibrium: question that frequency's relation.") if ecp else "No frequency cointegrates, so there is no adjustment to check.")]
    tabs.append(N.stage(5, N.vtable("Diagnostics of the seasonal ECM" if ect else f"Diagnostics of the model in {pname}", diag)))
    # ---------------------------------------------------------------- stage 6
    rob = []
    for dt in sorted({"c", "cs", "cst"} - {det}):
        nl = _hegy_null(T, 0, dt, max(400, sims // 3), rng)
        for v in (y, x):
            r = _hegy(d[v].to_numpy(float), hres[v]["p"], dt, sq)
            rob.append([f"HEGY with {dt}", v, f(r["t1"], 3), f(nl["t1"][1], 3), f(r["t2"], 3), f(nl["t2"][1], 3), f(r["F34"], 3), f(nl["F34"][1], 3)])
    for p_ in sorted({0, 2, 4} - {hres[y]["p"]}):
        r = _hegy(Yv, p_, det, sq)
        rob.append([f"HEGY with {p_} lags", y, f(r["t1"], 3), f(null["t1"][1], 3), f(r["t2"], 3), f(null["t2"][1], 3), f(r["F34"], 3), f(null["F34"][1], 3)])
    for p_ in sorted({1, 2, 4} - {pc}):
        s2_ = _seas_coint(Yv, Xv, p_)
        rob.append([f"EGHL with {p_} lag(s)", f"{y} on {x}", f(s2_["zero"]["stat"], 3), f(cn["zero"][1], 3), f(s2_["semi"]["stat"], 3), f(cn["semi"][1], 3), f(s2_["annual"]["stat"], 3), f(cn["annual"][1], 3)])
    s3_ = _seas_coint(Xv, Yv, pc)
    rob.append(["EGHL, reversed normalisation", f"{x} on {y}", f(s3_["zero"]["stat"], 3), f(cn["zero"][1], 3), f(s3_["semi"]["stat"], 3), f(cn["semi"][1], 3), f(s3_["annual"]["stat"], 3), f(cn["annual"][1], 3)])
    h = T // 2
    for lab, sl in ((f"First half ({labels[0]} to {labels[h - 1]})", slice(0, h)), (f"Second half ({labels[h]} to {labels[-1]})", slice(h, T))):
        sq2 = (sq + sl.start) % 4
        r = _hegy(Yv[sl], hres[y]["p"], det, sq2)
        rob.append([lab, y, f(r["t1"], 3), None, f(r["t2"], 3), None, f(r["F34"], 3), None])
    tabs.append(N.stage(6, table("Robustness", ["Variation", "Series", "t(pi1) or zero-frequency stat", "5% cv", "t(pi2) or semiannual stat", "5% cv", "F(pi3,pi4) or annual stat", "5% cv"], rob,
                                 "Subsample rows have no critical values of their own (the sample is shorter); compare their direction with the full sample.")))
    # ---------------------------------------------------------------- stage 7: out-of-sample forecasts
    H = min(20, T // 5)
    fc_rows, act, f_ecm, f_d4, f_dum, f_flt = [], [], [], [], [], []
    for t0 in range(T - H, T):
        yy_, xx_ = Yv[:t0], Xv[:t0]
        # seasonal ECM refit
        sc_t = _seas_coint(yy_, xx_, pc)
        def design_t(Yv_, Xv_, terms, sct):
            c1, c2, c3, d4c_ = _seas_filters(Yv_)
            x1, x2, x3, d4x_ = _seas_filters(Xv_)
            cols = []
            if "zero" in terms:
                cols.append(_lagv(c1 - sct["zero"]["coef"][0] - sct["zero"]["coef"][1] * x1, 1))
            if "semi" in terms:
                cols.append(_lagv(c2 - sct["semi"]["coef"][0] * x2, 1))
            if "annual" in terms:
                w_ = c3 - sct["annual"]["coef"][0] * x3 - sct["annual"]["coef"][1] * _lagv(x3, 1)
                cols += [_lagv(w_, 2), _lagv(w_, 1)]
            for j in range(1, p_ecm + 1):
                cols += [_lagv(d4c_, j), _lagv(d4x_, j)]
            Dm = _det(len(Yv_), "cs", sq)
            return d4c_, np.column_stack(cols + [Dm[:, j] for j in range(4)])
        # one step ahead: build the design on data up to t0 (inclusive) and read the last row
        for terms, out_ in ((ect, f_ecm), ([], f_d4)):
            d4c_, Zt = design_t(Yv[:t0 + 1], Xv[:t0 + 1], terms, sc_t)
            okt = ~np.isnan(Zt[:-1]).any(1) & ~np.isnan(d4c_[:-1])
            bt = np.linalg.lstsq(Zt[:-1][okt], d4c_[:-1][okt], rcond=None)[0]
            out_.append(Yv[t0 - 4] + float(Zt[-1] @ bt))
        fy_, Zf_ = filt_design(Yv[:t0 + 1], Xv[:t0 + 1], p_ecm)
        okt = ~np.isnan(Zf_[:-1]).any(1) & ~np.isnan(fy_[:-1])
        bt = np.linalg.lstsq(Zf_[:-1][okt], fy_[:-1][okt], rcond=None)[0]
        f_flt.append(float(Zf_[-1] @ bt) - sum(cy[j] * Yv[t0 - j] for j in range(1, len(cy))))
        dy_ = np.diff(Yv[:t0])
        Dq = _det(t0 - 1, "cs", (sq + 1) % 4)
        bq = np.linalg.lstsq(Dq, dy_, rcond=None)[0]
        f_dum.append(Yv[t0 - 1] + float(_det(t0, "cs", sq)[-1] @ bq) if False else Yv[t0 - 1] + float(_det(t0 + 1, "cs", sq)[t0] @ bq))
        act.append(Yv[t0])
    act = np.array(act)
    from .finance import _dm
    errs = {"seasonal ECM": act - np.array(f_ecm), "VAR equation in fourth differences": act - np.array(f_d4), f"VAR equation in {pname} (HEGY filter)": act - np.array(f_flt),
            "first differences with seasonal dummies": act - np.array(f_dum)}
    if not ect:
        errs.pop("seasonal ECM")
    for nm, er in errs.items():
        dmv = _dm(er ** 2, errs["VAR equation in fourth differences"] ** 2, 2) if nm != "VAR equation in fourth differences" else (None, None)
        fc_rows.append([nm, f(np.sqrt(np.mean(er ** 2)) * 100, 3), f(np.mean(np.abs(er)) * 100, 3), f(dmv[0], 3), f(dmv[1], 4)])
    tabs.append(N.stage(7, table(f"One-quarter-ahead forecasts of {y}, last {H} quarters (recursive)", ["Model", "RMSE x 100", "MAE x 100", "DM vs fourth-difference VAR", "p-value"], fc_rows,
                                 "Each forecast re-estimates the cointegrating regressions and the ECM on data up to the forecast origin. With few forecasts the DM test has little power.")))
    for fr in ect:
        u_ = sc[fr]["u"]
        charts.append(chart(f"Equilibrium error at the {lab_fr[fr]}", labels[T - len(u_):], [("error", u_)], "", "deviation"))
    charts.append(chart(f"{y} and {x}", labels, [(y, Yv), (x, Xv)], "", "log level"))
    # ---------------------------------------------------------------- stage 8
    method = (f"We test {y} and {x} for unit roots at the zero, semiannual and annual frequencies with the HEGY (Hylleberg, Engle, Granger and Yoo 1990) regression, "
              f"including a {detname}, with lags chosen by BIC, and confirm the seasonal pattern with the Canova-Hansen (1995) stability test. Critical values are simulated for "
              f"the sample size. We then test cointegration frequency by frequency with the residual-based tests of Engle, Granger, Hylleberg and Lee (1993) and estimate a seasonal "
              "error-correction model with the error-correction terms of the cointegrated frequencies, compared with a model in fourth differences.")
    results = (f"For {y} the HEGY statistics are t(pi1) = {N.num(hres[y]['r']['t1'], 2)}, t(pi2) = {N.num(hres[y]['r']['t2'], 2)} and F(pi3,pi4) = {N.num(hres[y]['r']['F34'], 2)} "
               f"(5% critical values {N.num(null['t1'][1], 2)}, {N.num(null['t2'][1], 2)} and {N.num(null['F34'][1], 2)}); for {x} they are {N.num(hres[x]['r']['t1'], 2)}, "
               f"{N.num(hres[x]['r']['t2'], 2)} and {N.num(hres[x]['r']['F34'], 2)}. " + (("Cointegration is found at the " + ", ".join(lab_fr[fr] for fr in ect) + ".") if ect else
               f"Cointegration is not found at any frequency, so the model is a VAR equation in {pname}, the filter implied by the roots.")
               + " Out of sample (RMSE x 100): " + "; ".join(f"{r_[0]} {r_[1]}" for r_ in fc_rows) + ".")
    limits = ("The tests have low power in samples of a few decades, especially at the seasonal frequencies where each root uses one observation a year. "
              "Results depend on the deterministic terms (Stage 6) and on structural changes in seasonal patterns, which can look like seasonal unit roots. "
              "The two-step EGHL estimates treat the first-step cointegrating coefficients as known in the ECM.")
    referee = [("Are the seasonal roots real or the product of a change in seasonal pattern?", "Stage 2 Canova-Hansen rows and the Stage 6 subsamples."),
               ("Do the results depend on seasonal dummies and the trend?", "Stage 6 rows with other deterministic terms."),
               ("Why not simply use seasonally adjusted data?", "Stage 1: adjustment filters distort the dynamics this workflow models; the seasonal ECM keeps them."),
               ("Is the lag length adequate?", "Stage 5 Ljung-Box row and the Stage 6 lag rows."),
               ("Does the seasonal ECM forecast better?", "Stage 7 table.")]
    exhibits = [("Table 1", "HEGY and Canova-Hansen tests", "Stage 2"), ("Table 2", "Seasonal cointegration tests", "Stage 3"), ("Table 3", "Seasonal ECM", "Stage 4"),
                ("Table 4", "Robustness", "Stage 6"), ("Table 5", "Forecast comparison", "Stage 7"), ("Figure 1", "Equilibrium errors by frequency", "Stage 7 charts")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("seasonal_coint", spec, seed)
    summary = [stat("Quarters", T), stat(f"{y}: t(pi1)", hres[y]["r"]["t1"], 3), stat(f"{y}: F(pi3, pi4)", hres[y]["r"]["F34"], 3),
               stat("Cointegrated frequencies", ", ".join(lab_fr[fr] for fr in ect) or "none"), stat("Seed", seed)]
    notes = ["Nine stages: design, seasonal unit roots (HEGY, Canova-Hansen), seasonal cointegration by frequency and the model tree, seasonal ECM, diagnostics, robustness, forecasts, paper kit, reproducibility.",
             "References: Hylleberg, Engle, Granger and Yoo (1990), Journal of Econometrics 44, 215-238; Engle, Granger, Hylleberg and Lee (1993), Journal of Econometrics 55, 275-298; "
             "Canova and Hansen (1995), Journal of Business and Economic Statistics 13, 237-252; Ghysels, Lee and Noh (1994), Journal of Econometrics 62, 415-442."]
    return result("seasonal_coint", f"Seasonal unit roots and seasonal cointegration: {y} and {x}", T, summary, tabs, charts, notes)


# ================================================================================================ Bayesian stochastic volatility with leverage
def _sign_bias(e):
    """Engle and Ng (1993) sign and size bias tests on standardised residuals of a constant-variance model."""
    e2 = e[1:] ** 2
    el = e[:-1]
    Sn = (el < 0).astype(float)
    Z = np.column_stack([np.ones(len(el)), Sn, Sn * el, (1 - Sn) * el])
    b = np.linalg.lstsq(Z, e2, rcond=None)[0]
    u = e2 - Z @ b
    s2 = u @ u / (len(u) - 4)
    V = s2 * np.linalg.inv(Z.T @ Z)
    t = b / np.sqrt(np.diag(V))
    R2 = 1 - u @ u / ((e2 - e2.mean()) @ (e2 - e2.mean()))
    joint = len(e2) * R2
    return t[1:], joint, float(stats.chi2.sf(joint, 3))


def sv_leverage(df, spec):
    from . import _svlev as SV
    from .diagnostics import ess, geweke
    from .ts_extra import _fit_garch, _garch_view
    pc = spec.get("price") or None
    rc = spec.get("returns") or None
    if not pc and not rc:
        raise OESError("Choose a price column or a returns column.")
    rvc = spec.get("rv") or None
    cols_ = [c for c in (pc, rc, rvc) if c]
    d, labels = _series_frame(df, spec, cols_)
    if pc:
        r = 100 * np.diff(np.log(d[pc].to_numpy(float)))
        labels = labels[1:]
        rv = 1e4 * d[rvc].to_numpy(float)[1:] if rvc else None
    else:
        r = d[rc].to_numpy(float)
        rv = d[rvc].to_numpy(float) if rvc else None
    T = len(r)
    if T < 300:
        raise OESError("Stochastic volatility needs at least 300 returns.")
    draws = int_option(spec, "draws", 3000, 500, 50000, "Posterior draws")
    burn = int_option(spec, "burn", 1000, 200, 20000, "Burn-in")
    seed = N.seed_of(spec, 2007)
    phi_a = float(spec.get("phi_a", 5) or 5)
    sig_s = float(spec.get("sigma_scale", 1) or 1)
    prior = dict(mu=(0.0, 10.0), phi=(phi_a, 1.5), sigma=sig_s, rho=(4.0, 4.0))
    y = r - r.mean()
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.ts_design(
        "How persistent is the volatility of returns, do falling prices raise volatility (leverage), and does a stochastic volatility model describe volatility better than GARCH?",
        labels, T, 1, 1000,
        extra=[("Returns", "100 x log price change, demeaned" if pc else f"{rc} (as given), demeaned", "The model is for the variance; the sample mean is removed first."),
               ("Benchmark for the volatility path", f"realized variance ({rvc})" if rvc else "squared returns", "Realized variance is a far less noisy proxy and sharpens the comparison with GARCH." if rvc else "Give realized variance to compare models on a better proxy."),
               ("MCMC", f"{burn} burn-in and {draws} kept draws, seed {seed}", "Reported results are posterior means and 90% credible intervals; Stage 5 checks convergence.")])))
    # ---------------------------------------------------------------- stage 2
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    from statsmodels.stats.stattools import jarque_bera
    lb = acorr_ljungbox(r, lags=[10], return_df=True)
    ar = het_arch(y, nlags=10)
    jb = jarque_bera(r)
    tsb, jsb, psb = _sign_bias(y / y.std())
    pre = [N.vrow("Ljung-Box of returns, 10 lags", float(lb["lb_stat"].iloc[0]), float(lb["lb_pvalue"].iloc[0]), f(stats.chi2.ppf(0.95, 10), 3),
                  "autocorrelated mean" if lb["lb_pvalue"].iloc[0] < 0.05 else "no predictable mean", "Model the mean (an AR term) before the variance." if lb["lb_pvalue"].iloc[0] < 0.05 else "A constant mean is enough.", dist="chi2", df=10),
           N.vrow("ARCH LM, 10 lags", float(ar[0]), float(ar[1]), f(stats.chi2.ppf(0.95, 10), 3), "volatility clustering" if ar[1] < 0.05 else "no clustering",
                  "Volatility is time-varying: go on to SV and GARCH." if ar[1] < 0.05 else "A constant variance may be enough; the SV results will show sigma near zero.", dist="chi2", df=10),
           N.vrow("Jarque-Bera", float(jb[0]), float(jb[1]), f(stats.chi2.ppf(0.95, 2), 3), "fat tails" if jb[1] < 0.05 else "normal", "SV produces fat tails through random volatility; check whether its standardised residuals are normal (Stage 5).", dist="chi2", df=2),
           N.vrow("Engle-Ng sign bias (joint test)", jsb, psb, f(stats.chi2.ppf(0.95, 3), 3), "asymmetric response" if psb < 0.05 else "symmetric",
                  "Allow leverage (rho < 0 in SV, gamma in GJR)." if psb < 0.05 else "Leverage may be small; the credible interval of rho decides.", dist="chi2", df=3)]
    tabs.append(N.stage(2, W.descriptives(pd.DataFrame({"return (%)": r}), ["return (%)"], labels)))
    tabs.append(N.stage(2, N.vtable("Properties of the returns", pre)))
    # ---------------------------------------------------------------- stage 3
    tree = [("Is volatility time-varying?", f"ARCH LM {N.pv(float(ar[1]))}", "yes" if ar[1] < 0.05 else "no", "estimate a volatility model"),
            ("Is the response to news asymmetric?", f"sign-bias {N.pv(psb)}", "yes" if psb < 0.05 else "no", "SV with leverage (correlated return and volatility shocks)" if psb < 0.05 else "SV with leverage still estimated, with SV without leverage as the comparison"),
            ("Bayesian or likelihood?", "latent volatility", "Bayesian MCMC", "the SV likelihood has no closed form; MCMC gives the path of volatility with credible bands (Omori et al. 2007)"),
            ("Benchmarks", "", "GARCH(1,1) and GJR-GARCH by maximum likelihood", "Stage 4 estimates them side by side; Stage 7 compares the volatility paths")]
    tabs.append(N.stage(3, N.tree_table(tree)))
    # ---------------------------------------------------------------- stage 4
    fl = SV.sample(y, draws, burn, prior, True, seed=seed)
    f0 = SV.sample(y, draws, burn, prior, False, seed=seed + 1)
    th, th0 = fl["theta"], f0["theta"]
    names = ["mu (mean log variance)", "phi (persistence)", "sigma (vol of vol)", "rho (leverage)"]
    rows = []
    for j, nm in enumerate(names):
        q = np.percentile(th[:, j], [5, 95])
        q0 = np.percentile(th0[:, j], [5, 95])
        rows.append([nm, f(th[:, j].mean(), 4), f(th[:, j].std(), 4), f(q[0], 4), f(q[1], 4), f(th0[:, j].mean(), 4) if j < 3 else 0.0, f"[{N.num(q0[0], 3)}, {N.num(q0[1], 3)}]" if j < 3 else "fixed"])
    g11 = _fit_garch(y, "garch", "normal")
    gjr = _fit_garch(y, "gjr", "normal")
    tabs.append(N.stage(4, table("Posterior of the stochastic volatility models", ["Parameter", "SV-leverage: mean", "sd", "5%", "95%", "SV (no leverage): mean", "90% interval"], rows,
                                 f"Priors: mu ~ N(0, 10^2), (phi + 1)/2 ~ Beta({phi_a}, 1.5), sigma^2 ~ {sig_s}^2 chi2(1), (rho + 1)/2 ~ Beta(4, 4). Returns in percent, so exp(mu / 2) is the typical daily volatility in percent.")))
    grows = []
    for nm_, fit in (("GARCH(1,1)", g11), ("GJR-GARCH(1,1)", gjr)):
        thg = fit["theta"]
        se_full = np.full(len(thg), np.nan)
        se_full[fit["free"]] = fit["se"]
        grows.append([nm_, f(thg[1], 5), f(thg[2], 4), f(thg[3], 4) if nm_.startswith("GJR") else None, f(thg[4], 4), f(thg[2] + thg[4] + 0.5 * thg[3], 4), f(fit["ll"], 2)])
    tabs.append(N.stage(4, table("Benchmark GARCH models (maximum likelihood, normal errors)", ["Model", "omega", "alpha", "gamma (leverage)", "beta", "Persistence", "Log-likelihood"], grows)))
    # ---------------------------------------------------------------- stage 5
    mrows = []
    for j, nm in enumerate(names):
        x = th[:, j]
        h2 = len(x) // 2
        a_, b_ = x[:h2], x[h2:]
        W_ = 0.5 * (a_.var(ddof=1) + b_.var(ddof=1))
        Bv = h2 * np.var([a_.mean(), b_.mean()], ddof=1)
        rhat = np.sqrt(((h2 - 1) / h2 * W_ + Bv / h2) / W_) if W_ > 0 else np.nan
        e_ = ess(x)
        gz = geweke(x)
        mrows.append(N.vrow(f"{nm}: ESS {int(e_)}, split R-hat {N.num(rhat, 3)}", float(gz), float(2 * stats.norm.sf(abs(gz))), "|z| < 1.96",
                            "converged" if abs(gz) < 1.96 and rhat < 1.1 and e_ > 100 else "check convergence",
                            "Nothing to change." if abs(gz) < 1.96 and rhat < 1.1 and e_ > 100 else "Run more draws or a longer burn-in (Stage 6 shows a second seed)."))
    mrows.append(N.vrow("Metropolis acceptance rate (parameters)", fl["acc"], None, "0.15 to 0.5", "fine" if 0.1 < fl["acc"] < 0.6 else "poor tuning", "Nothing to change." if 0.1 < fl["acc"] < 0.6 else "Rerun with more burn-in for better adaptation."))
    zst = y / fl["vol_mean"]
    jbz = jarque_bera(zst)
    lbz = acorr_ljungbox(zst ** 2, lags=[10], return_df=True)
    mrows.append(N.vrow("Standardised returns y / E[exp(h/2)]: Jarque-Bera", float(jbz[0]), float(jbz[1]), f(stats.chi2.ppf(0.95, 2), 3), "non-normal" if jbz[1] < 0.05 else "normal",
                        "Tails beyond normal remain: consider Student-t errors." if jbz[1] < 0.05 else "Normal errors given volatility are adequate.", dist="chi2", df=2))
    mrows.append(N.vrow("Standardised returns squared: Ljung-Box, 10 lags", float(lbz["lb_stat"].iloc[0]), float(lbz["lb_pvalue"].iloc[0]), f(stats.chi2.ppf(0.95, 10), 3),
                        "clustering left" if lbz["lb_pvalue"].iloc[0] < 0.05 else "no clustering left", "The volatility process misses some dynamics." if lbz["lb_pvalue"].iloc[0] < 0.05 else "The SV path captures the clustering.", dist="chi2", df=10))
    tabs.append(N.stage(5, N.vtable("MCMC convergence and model checks", mrows, "Geweke z compares the first 10% and last 50% of the kept draws; split R-hat compares the two halves.")))
    # ---------------------------------------------------------------- stage 6
    rob = []
    for lab, pr in ((f"Flatter persistence prior: Beta(2, 1.5)", dict(prior, phi=(2.0, 1.5))), ("Tighter vol-of-vol prior: sigma scale 0.1", dict(prior, sigma=0.1)),
                    ("Leverage prior centred on zero but tight: Beta(20, 20)", dict(prior, rho=(20.0, 20.0)))):
        fr = SV.sample(y, max(800, draws // 3), max(400, burn // 2), pr, True, seed=seed + 7)
        rob.append([lab, f(fr["theta"][:, 1].mean(), 4), f(fr["theta"][:, 2].mean(), 4), f(fr["theta"][:, 3].mean(), 4)])
    fr = SV.sample(y, max(800, draws // 3), max(400, burn // 2), prior, True, seed=seed + 101)
    rob.append([f"Another seed ({seed + 101})", f(fr["theta"][:, 1].mean(), 4), f(fr["theta"][:, 2].mean(), 4), f(fr["theta"][:, 3].mean(), 4)])
    h_ = T // 2
    for lab, sl in ((f"First half ({labels[0]} to {labels[h_ - 1]})", slice(0, h_)), (f"Second half ({labels[h_]} to {labels[-1]})", slice(h_, T))):
        ys = y[sl] - y[sl].mean()
        fr = SV.sample(ys, max(800, draws // 3), max(400, burn // 2), prior, True, seed=seed + 3)
        rob.append([lab, f(fr["theta"][:, 1].mean(), 4), f(fr["theta"][:, 2].mean(), 4), f(fr["theta"][:, 3].mean(), 4)])
    tabs.append(N.stage(6, table("Robustness: posterior means under other priors, seeds and samples", ["Variation", "phi", "sigma", "rho"], rob,
                                 "Shorter chains than the main run; a result is robust when the posterior means move little relative to the posterior sd in Stage 4.")))
    # ---------------------------------------------------------------- stage 7
    thm = th.mean(0)
    pv_sv, lpd_sv = SV.pf_predictive(y, thm, n=2000, seed=seed)
    pv_sv0, lpd_sv0 = SV.pf_predictive(y, np.append(th0.mean(0)[:3], 0.0), n=2000, seed=seed)
    _, _, _, _, s2g = _garch_view(g11, y)
    _, _, _, _, s2j = _garch_view(gjr, y)
    proxy = rv if rv is not None else y ** 2
    from .finance import _dm
    def ql(p_, f_):
        return p_ / f_ - np.log(np.maximum(p_, 1e-12) / f_) - 1 if rv is not None else np.log(f_) + p_ / f_
    comps = [("SV with leverage (particle filter)", pv_sv, lpd_sv), ("SV without leverage", pv_sv0, lpd_sv0), ("GARCH(1,1)", s2g, None), ("GJR-GARCH(1,1)", s2j, None)]
    lg = lambda s2: -0.5 * (np.log(2 * np.pi * s2) + y ** 2 / s2)
    crow = []
    for nm_, v_, lpd_ in comps:
        loss = ql(proxy, v_)
        dmv = _dm(loss, ql(proxy, pv_sv), 10) if nm_ != comps[0][0] else (None, None)
        crow.append([nm_, f(loss.mean(), 4), f(dmv[0], 3), f(dmv[1], 4), f((lpd_ if lpd_ is not None else lg(v_)).sum(), 2)])
    tabs.append(N.stage(7, table("One-step-ahead variance: SV against GARCH", ["Model", f"QLIKE against {'realized variance' if rv is not None else 'squared returns'}", "DM vs SV-leverage", "p-value", "Predictive log-likelihood"], crow,
                                 "All four use information up to the previous day (SV through a particle filter at the posterior mean; GARCH through its recursion at the MLE). "
                                 "Parameters are full-sample estimates. DM with Newey-West (10 lags); a positive statistic means the model loses to SV-leverage.")))
    hl = np.log(0.5) / np.log(thm[1]) if 0 < thm[1] < 1 else np.nan
    tabs.append(N.stage(7, table("What the SV estimates mean", ["Quantity", "Value", "Interpretation"], [
        ["Typical daily volatility exp(mu/2)", f(np.exp(thm[0] / 2), 3), "percent a day; x sqrt(252) for an annual figure"],
        ["Half-life of a volatility shock", f(hl, 1), "days for half of a shock to log variance to die out"],
        ["Leverage correlation rho", f(thm[3], 3), "negative: a falling price raises next-day volatility"],
        ["Posterior probability that rho < 0", f(float((th[:, 3] < 0).mean()), 3), "evidence for leverage"]])))
    k = max(1, T // 600)
    bandlo = 100 * 0 + np.exp((fl["h_mean"] - 1.645 * fl["h_sd"]) / 2)
    bandhi = np.exp((fl["h_mean"] + 1.645 * fl["h_sd"]) / 2)
    charts.append(chart("Smoothed volatility (% a day) with a 90% band", labels[::k], [("SV posterior mean", fl["vol_mean"][::k])] +
                        ([("sqrt(realized variance)", np.sqrt(rv)[::k])] if rv is not None else []), "", "% a day", band=(bandlo[::k], bandhi[::k])))
    charts.append(chart("One-step-ahead volatility: SV and GARCH (% a day)", labels[::k], [("SV leverage", np.sqrt(pv_sv)[::k]), ("GJR-GARCH", np.sqrt(s2j)[::k])], "", "% a day"))
    # ---------------------------------------------------------------- stage 8
    bestm = min(crow, key=lambda r_: r_[1])[0]
    method = (f"We estimate a stochastic volatility model with leverage, in which the log variance follows an AR(1) whose shocks are correlated with return shocks, by Markov chain "
              f"Monte Carlo using the ten-component mixture sampler of Omori, Chib, Shephard and Nakajima (2007), with {burn} burn-in and {draws} kept draws. The priors follow Kastner (2016). "
              "We compare it with an SV model without leverage and with GARCH(1,1) and GJR-GARCH estimated by maximum likelihood, evaluating one-step-ahead variances "
              f"against {'realized variance' if rv is not None else 'squared returns'} with the QLIKE loss and the predictive log-likelihood.")
    results = (f"Volatility is highly persistent (phi = {N.num(thm[1], 3)}, 90% interval [{N.num(np.percentile(th[:, 1], 5), 3)}, {N.num(np.percentile(th[:, 1], 95), 3)}]; half-life {N.num(hl, 1)} days) "
               f"with a volatility of log variance of {N.num(thm[2], 3)}. The leverage correlation is {N.num(thm[3], 3)} (90% interval [{N.num(np.percentile(th[:, 3], 5), 3)}, "
               f"{N.num(np.percentile(th[:, 3], 95), 3)}]), so falling prices raise future volatility. By QLIKE the best one-step-ahead variance comes from {bestm}.")
    limits = ("The mixture sampler approximates the distribution of log squared returns; the reweighting step that makes it exact is not applied, though the approximation is "
              "close. Errors are normal given volatility and there are no jumps, so extreme days are attributed to volatility spikes. Model comparison uses full-sample "
              "parameters, so it measures fit rather than real-time forecasting performance.")
    referee = [("Did the chain converge?", "Stage 5 ESS, Geweke and split R-hat rows."),
               ("How much do the priors drive phi, sigma and rho?", "Stage 6 prior rows."),
               ("Is the leverage effect significant in a Bayesian sense?", "Stage 7: posterior probability that rho < 0."),
               ("Why SV instead of GARCH?", "Stage 7 comparison table and the volatility charts."),
               ("Are standardised residuals well behaved?", "Stage 5 residual rows.")]
    exhibits = [("Table 1", "Descriptives and pre-tests", "Stage 2"), ("Table 2", "Posterior of the SV models and GARCH estimates", "Stage 4"),
                ("Table 3", "Convergence diagnostics", "Stage 5"), ("Table 4", "Prior and sample sensitivity", "Stage 6"), ("Table 5", "SV against GARCH", "Stage 7"),
                ("Figure 1", "Smoothed volatility with credible band", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("sv_leverage", spec, seed)
    summary = [stat("Returns", T), stat("phi", thm[1], 4), stat("sigma", thm[2], 4), stat("rho", thm[3], 4), stat("P(rho < 0)", float((th[:, 3] < 0).mean()), 3), stat("Best by QLIKE", bestm), stat("Seed", seed)]
    notes = ["Nine stages: design, return properties (autocorrelation, ARCH, tails, sign bias), model tree, SV posteriors and GARCH benchmarks, MCMC and residual checks, prior/seed/sample robustness, SV vs GARCH comparison, paper kit, reproducibility.",
             "References: Omori, Chib, Shephard and Nakajima (2007), Journal of Econometrics 140, 425-449; Kim, Shephard and Chib (1998), Review of Economic Studies 65, 361-393; "
             "Kastner (2016), Journal of Statistical Software 69(5); Engle and Ng (1993), Journal of Finance 48, 1749-1778; Glosten, Jagannathan and Runkle (1993), Journal of Finance 48, 1779-1801."]
    return result("sv_leverage", "Bayesian stochastic volatility with leverage", T, summary, tabs, charts, notes)


# ================================================================================================ GARCH-MIDAS
def _beta_w(K, w2, w1=1.0):
    k = np.arange(1, K + 1) / (K + 1)
    w = k ** (w1 - 1) * (1 - k) ** (w2 - 1)
    return w / w.sum()


def _gm_unpack(z, K, has_x, free_w1=False):
    mu = z[0]
    a = 1 / (1 + np.exp(-z[1]))
    b = (1 - a) / (1 + np.exp(-z[2]))                # alpha + beta < 1
    out = dict(mu=mu, alpha=a, beta=b, m=z[3])
    if has_x:
        out["theta"] = z[4]
        out["w2"] = 1 + np.exp(z[5])
        out["w1"] = 1 + np.exp(z[6]) if free_w1 else 1.0
    return out


def _gm_filter(par, r, month_id, Xm, K):
    """Daily GARCH component g and monthly long-run component tau (log tau = m + theta sum_k phi_k X_{t-k})."""
    from scipy.signal import lfilter
    nm = int(month_id.max()) + 1
    if Xm is None:
        ltau_m = np.full(nm, par["m"])
    else:
        w = _beta_w(K, par["w2"], par["w1"])
        ltau_m = np.full(nm, np.nan)
        for t in range(K, nm):
            ltau_m[t] = par["m"] + par["theta"] * (w @ Xm[t - K:t][::-1])
        ltau_m[:K] = ltau_m[K]                        # the first K months only start the filter
    tau = np.exp(ltau_m[month_id])
    u2 = (r - par["mu"]) ** 2
    a, b = par["alpha"], par["beta"]
    x = np.concatenate([[1.0], u2[:-1] / tau[:-1]])
    z = (1 - a - b) + a * x
    z[0] = 1.0 * (1 - b)                              # g_0 = 1 (unconditional mean of g)
    g = lfilter([1.0], [1.0, -b], z)
    return tau, g


def _gm_negll(z, r, month_id, Xm, K, start, free_w1=False):
    par = _gm_unpack(z, K, Xm is not None, free_w1)
    tau, g = _gm_filter(par, r, month_id, Xm, K)
    s2 = tau[start:] * g[start:]
    if not np.all(np.isfinite(s2)) or np.any(s2 <= 0):
        return 1e10
    e2 = (r[start:] - par["mu"]) ** 2
    return float(0.5 * np.sum(np.log(2 * np.pi * s2) + e2 / s2))


def _gm_fit(r, month_id, Xm, K, start, free_w1=False):
    from scipy import optimize
    v = np.var(r[start:])
    has = Xm is not None
    z0s = []
    base = [np.mean(r), np.log(0.08 / 0.92), np.log(0.9 / 0.1), np.log(v)]
    if has:
        sx = np.nanstd(Xm) or 1.0
        for th0 in (0.0, 0.3 / sx, -0.3 / sx):
            z0s.append(np.array(base + [th0, np.log(4.0)] + ([np.log(0.5)] if free_w1 else [])))
    else:
        z0s.append(np.array(base))
    best = None
    for z0 in z0s:
        try:
            o = optimize.minimize(_gm_negll, z0, args=(r, month_id, Xm, K, start, free_w1), method="Nelder-Mead",
                                  options=dict(maxiter=6000, xatol=1e-6, fatol=1e-7, adaptive=True))
            o = optimize.minimize(_gm_negll, o.x, args=(r, month_id, Xm, K, start, free_w1), method="BFGS")
        except Exception:
            continue
        if best is None or o.fun < best.fun:
            best = o
    from .ts_extra import _hessian
    try:
        H = _hessian(lambda zz: _gm_negll(zz, r, month_id, Xm, K, start, free_w1), best.x)
        Vz = np.linalg.inv(H)
    except Exception:
        Vz = np.full((len(best.x), len(best.x)), np.nan)
    par = _gm_unpack(best.x, K, has, free_w1)
    # delta-method standard errors for the reported parameters
    def vec(zz):
        p_ = _gm_unpack(zz, K, has, free_w1)
        return np.array([p_["mu"], p_["alpha"], p_["beta"], p_["m"]] + ([p_["theta"], p_["w2"]] + ([p_["w1"]] if free_w1 else []) if has else []))
    J = np.zeros((len(vec(best.x)), len(best.x)))
    for j in range(len(best.x)):
        e = np.zeros(len(best.x)); e[j] = 1e-5
        J[:, j] = (vec(best.x + e) - vec(best.x - e)) / 2e-5
    se = np.sqrt(np.clip(np.diag(J @ Vz @ J.T), 0, None))
    return dict(par=par, ll=-best.fun, k=len(best.x), se=se, est=vec(best.x), z=best.x)


def garch_midas(df, spec):
    rc = need(spec, "y", "daily return")
    xs = as_list(spec.get("x"))
    tcol = need(spec, "time", "date column (YYYY-MM-DD)")
    distinct([rc], xs)
    d, labels = _series_frame(df, spec, [rc] + xs)
    months = pd.Series([str(s)[:7] for s in labels])
    if months.nunique() < 36:
        raise OESError("GARCH-MIDAS needs at least 36 months of daily data (dates as YYYY-MM-DD).")
    K = int_option(spec, "k", 12, 3, 60, "MIDAS lags (months)")
    test_m = int_option(spec, "test_months", 24, 6, 120, "Out-of-sample months")
    r = d[rc].to_numpy(float)
    codes, uniq = pd.factorize(months)
    month_id = codes.astype(int)
    nm = len(uniq)
    if nm < K + test_m + 24:
        raise OESError(f"{nm} months are too few for {K} MIDAS lags, {test_m} out-of-sample months and a 24-month estimation sample.")
    start = int(np.flatnonzero(month_id == K)[0])
    rd = r - r.mean()
    rv_m = np.array([np.sum(rd[month_id == t] ** 2) for t in range(nm)])
    Xsets = {"monthly realized variance (log)": np.log(rv_m)}
    for v in xs:
        Xsets[v] = np.array([d[v].to_numpy(float)[month_id == t][0] for t in range(nm)])
    tabs, charts = [], []
    T = len(r)
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(
        "Is the long-run level of stock-market volatility driven by macroeconomic conditions, beyond the short-run GARCH dynamics, and does that help forecast monthly variance?",
        [("Data structure", "daily returns with monthly variables (mixed frequency)", "Daily returns drive the short-run component, monthly variables the long-run component."),
         ("Sample", f"{labels[0]} to {labels[-1]}", f"{T} days in {nm} months"),
         ("MIDAS lags", f"{K} months of each monthly variable", f"The first {K} months only initialise the long-run component; estimation uses {nm - K} months."),
         ("Monthly variables", ", ".join(Xsets), "Realized variance is the benchmark driver; macro variables enter one at a time and are compared by likelihood."),
         ("Out-of-sample design", f"last {test_m} months", "Parameters estimated once on the earlier months; forecasts of each month's variance use information up to its start.")],
        [(nm - K < 120, (f"Only {nm - K} months for the long-run component", "Macro effects on volatility are slow; with few months their coefficients are imprecise and the out-of-sample test has little power."))])))
    # ---------------------------------------------------------------- stage 2
    from statsmodels.stats.diagnostic import het_arch
    from statsmodels.tsa.stattools import adfuller
    ar = het_arch(rd, nlags=10)
    pre = [N.vrow("ARCH LM on daily returns, 10 lags", float(ar[0]), float(ar[1]), f(stats.chi2.ppf(0.95, 10), 3), "volatility clustering" if ar[1] < 0.05 else "none",
                  "Model the short-run component with GARCH." if ar[1] < 0.05 else "Short-run dynamics are weak.", dist="chi2", df=10)]
    lrv_ = np.log(rv_m)
    ac = [np.corrcoef(lrv_[k:], lrv_[:-k])[0, 1] for k in (1, 3, 6, 12)]
    pre.append(N.vrow("Persistence of monthly log RV: autocorrelation at 1, 3, 6, 12 months", ac[0], None, None, ", ".join(N.num(a, 2) for a in ac),
                      "Slowly decaying: a smooth long-run component is justified." if ac[2] > 0.2 else "Monthly variance is not persistent; GARCH alone may do."))
    for v in xs:
        Xv = Xsets[v]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adp = adfuller(Xv[~np.isnan(Xv)], autolag="AIC")[1]
        pre.append(N.vrow(f"ADF on {v} (monthly)", None, float(adp), None, "stationary" if adp < 0.05 else "unit root not rejected",
                          "Enter it as it is." if adp < 0.05 else "Use its change or growth rate instead, or the filter will load a trend on volatility."))
        Xl = np.array([Xv[t - K:t].mean() for t in range(K, nm)])
        rho_, p_ = stats.pearsonr(Xl, lrv_[K:])
        pre.append(N.vrow(f"corr(log RV this month, mean of {v} over the past {K} months)", rho_, float(p_), None, "related" if p_ < 0.05 else "unrelated",
                          f"{v} is a candidate long-run driver." if p_ < 0.05 else f"{v} may add little; the likelihood comparison decides."))
    tabs.append(N.stage(2, W.descriptives(pd.DataFrame({"daily return": r, "monthly RV": np.r_[rv_m, [np.nan] * (len(r) - nm)][:len(r)]}), ["daily return"], labels)))
    tabs.append(N.stage(2, N.vtable("Pre-tests for a two-component volatility model", pre)))
    # ---------------------------------------------------------------- stage 3 and 4
    fits = {"GARCH(1,1)": _gm_fit(r, month_id, None, K, start)}
    for nmx, Xm in Xsets.items():
        fits[f"GARCH-MIDAS: {nmx}"] = _gm_fit(r, month_id, Xm, K, start)
    nT = T - start
    bics = {k_: -2 * v["ll"] + v["k"] * np.log(nT) for k_, v in fits.items()}
    lr_rows = []
    g0 = fits["GARCH(1,1)"]
    for k_, v in fits.items():
        if k_ == "GARCH(1,1)":
            continue
        LR = 2 * (v["ll"] - g0["ll"])
        lr_rows.append(N.vrow(f"LR: {k_} against GARCH(1,1)", LR, float(stats.chi2.sf(max(LR, 0), 1)), f(stats.chi2.ppf(0.95, 1), 3), "long-run component matters" if LR > 3.84 else "no gain",
                              "Keep this driver in the comparison." if LR > 3.84 else "The driver does not move long-run volatility.", dist="chi2", df=1))
    best = min(bics, key=bics.get)
    tabs.append(N.stage(3, N.vtable("Does a long-run component help? Likelihood-ratio tests", lr_rows,
                                    "Under theta = 0 the MIDAS weight parameter is not identified (a Davies problem), so the chi-squared(1) p-value is a guide; BIC below does not depend on it.")))
    tabs.append(N.stage(3, N.tree_table([("Is there volatility clustering?", f"ARCH LM {N.pv(float(ar[1]))}", "yes" if ar[1] < 0.05 else "no", "GARCH short-run component"),
                                         ("Is there a slow-moving level?", f"autocorrelation of monthly log RV at 6 months {N.num(ac[2], 2)}", "yes" if ac[2] > 0.2 else "weak", "MIDAS long-run component"),
                                         ("Which driver?", "; ".join(f"{k_}: BIC {N.num(v, 1)}" for k_, v in bics.items()), best, "lowest BIC"),
                                         ("Weighting scheme", "", "restricted beta (omega1 = 1)", "monotonically declining weights (Engle, Ghysels and Sohn 2013); Stage 6 frees omega1")])))
    pn = ["mu", "alpha", "beta", "m", "theta", "omega2"]
    rows = []
    for j, p_ in enumerate(pn):
        row = [p_]
        for k_, v in fits.items():
            if j < len(v["est"]):
                row.append(f"{v['est'][j]:.4f} ({v['se'][j]:.4f})")
            else:
                row.append("")
        rows.append(row)
    rows.append(["Log-likelihood"] + [f(v["ll"], 2) for v in fits.values()])
    rows.append(["BIC"] + [f(bics[k_], 1) for k_ in fits])
    vr = {}
    for k_, v in fits.items():
        tau, g = _gm_filter(v["par"], r, month_id, Xsets.get(k_.replace("GARCH-MIDAS: ", "")), K)
        lt, ls = np.log(tau[start:]), np.log(tau[start:] * g[start:])
        vr[k_] = float(np.var(lt) / np.var(ls)) if k_ != "GARCH(1,1)" else 0.0
    rows.append(["Variance ratio Var(log tau) / Var(log tau g)"] + [f(vr[k_], 3) for k_ in fits])
    tabs.append(N.stage(4, table("GARCH(1,1) and GARCH-MIDAS estimates", ["Parameter"] + list(fits), rows,
                                 "Maximum likelihood, normal errors; standard errors from the numerical Hessian (delta method). log tau_t = m + theta sum_k phi_k(omega2) X_{t-k}. "
                                 "The variance ratio is the share of the variance of log total variance that the long-run component explains (Engle, Ghysels and Sohn 2013).")))
    # ---------------------------------------------------------------- stage 5
    vb = fits[best]
    Xb = Xsets.get(best.replace("GARCH-MIDAS: ", ""))
    tau, g = _gm_filter(vb["par"], r, month_id, Xb, K)
    zst = (r[start:] - vb["par"]["mu"]) / np.sqrt(tau[start:] * g[start:])
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.stats.stattools import jarque_bera
    lbz = acorr_ljungbox(zst ** 2, lags=[10], return_df=True)
    jbz = jarque_bera(zst)
    arz = het_arch(zst, nlags=10)
    zm = np.array([np.mean(zst[month_id[start:] == t] ** 2) for t in range(K, nm)])
    lbm = acorr_ljungbox(zm, lags=[6], return_df=True)
    tabs.append(N.stage(5, N.vtable(f"Diagnostics of {best}", [
        N.vrow("Ljung-Box of squared standardised returns, 10 lags", float(lbz["lb_stat"].iloc[0]), float(lbz["lb_pvalue"].iloc[0]), f(stats.chi2.ppf(0.95, 10), 3), "clustering left" if lbz["lb_pvalue"].iloc[0] < 0.05 else "none left", "Add a lag or asymmetry to the short-run part." if lbz["lb_pvalue"].iloc[0] < 0.05 else "Nothing to change.", dist="chi2", df=10),
        N.vrow("ARCH LM of standardised returns", float(arz[0]), float(arz[1]), f(stats.chi2.ppf(0.95, 10), 3), "ARCH left" if arz[1] < 0.05 else "none", "As above." if arz[1] < 0.05 else "Nothing to change.", dist="chi2", df=10),
        N.vrow("Monthly mean of squared standardised returns: Ljung-Box, 6 lags", float(lbm["lb_stat"].iloc[0]), float(lbm["lb_pvalue"].iloc[0]), f(stats.chi2.ppf(0.95, 6), 3), "long-run dynamics left" if lbm["lb_pvalue"].iloc[0] < 0.05 else "long-run level captured",
               "The long-run component misses slow variation: more lags or another driver." if lbm["lb_pvalue"].iloc[0] < 0.05 else "Nothing to change.", dist="chi2", df=6),
        N.vrow("Jarque-Bera of standardised returns", float(jbz[0]), float(jbz[1]), f(stats.chi2.ppf(0.95, 2), 3), "fat tails" if jbz[1] < 0.05 else "normal", "Standard errors are quasi-ML; consider Student-t errors." if jbz[1] < 0.05 else "Nothing to change.", dist="chi2", df=2)])))
    # ---------------------------------------------------------------- stage 6
    rob = []
    if Xb is not None:
        for KK in sorted({6, 12, 24, 36} - {K}):
            if nm - KK < 36:
                continue
            st2 = int(np.flatnonzero(month_id == KK)[0])
            v2 = _gm_fit(r, month_id, Xb, KK, st2)
            rob.append([f"{KK} MIDAS lags", f(v2["par"]["theta"], 4), f(v2["par"]["w2"], 3), f(v2["par"]["alpha"] + v2["par"]["beta"], 4), f(v2["ll"], 2)])
        v3 = _gm_fit(r, month_id, Xb, K, start, free_w1=True)
        rob.append(["omega1 free (hump-shaped weights allowed)", f(v3["par"]["theta"], 4), f(v3["par"]["w2"], 3), f(v3["par"]["alpha"] + v3["par"]["beta"], 4), f(v3["ll"], 2)])
        half_m = K + (nm - K) // 2
        cut = int(np.flatnonzero(month_id == half_m)[0])
        s2_start = max(0, int(np.flatnonzero(month_id == half_m - K)[0]))
        for lab, sl in ((f"First half (to {months.iloc[cut - 1]})", slice(0, cut)), (f"Second half (estimation from {months.iloc[cut]}; the {K} months before only start the filter)", slice(s2_start, T))):
            mid = month_id[sl] - month_id[sl][0]
            Xsub = Xb[month_id[sl][0]:month_id[sl][-1] + 1]
            st3 = int(np.flatnonzero(mid == K)[0])
            v4 = _gm_fit(r[sl], mid, Xsub, K, st3)
            rob.append([lab, f(v4["par"]["theta"], 4), f(v4["par"]["w2"], 3), f(v4["par"]["alpha"] + v4["par"]["beta"], 4), f(v4["ll"], 2)])
    tabs.append(N.stage(6, table(f"Robustness of {best}", ["Variation", "theta", "omega2", "alpha + beta", "Log-likelihood"], rob,
                                 "A stable sign and size of theta across lags, weighting schemes and halves of the sample supports the long-run effect. "
                                 "Log-likelihoods are comparable only within rows that use the same days (more lags drop more initial months).")))
    # ---------------------------------------------------------------- stage 7: out-of-sample monthly variance
    cut_m = nm - test_m
    cut = int(np.flatnonzero(month_id == cut_m)[0])
    fc = {}
    for k_, v in fits.items():
        Xm = Xsets.get(k_.replace("GARCH-MIDAS: ", ""))
        vf = _gm_fit(r[:cut], month_id[:cut], Xm[:cut_m] if Xm is not None else None, K, start)
        par = vf["par"]
        # filter with fixed parameters through the whole sample, forecast each test month from its first day
        Xfull = Xm
        tau, g = _gm_filter(par, r, month_id, Xfull, K)
        out = []
        for t in range(cut_m, nm):
            idx = np.flatnonzero(month_id == t)
            i0 = idx[0]
            g1 = (1 - par["alpha"] - par["beta"]) + par["alpha"] * (r[i0 - 1] - par["mu"]) ** 2 / tau[i0 - 1] + par["beta"] * g[i0 - 1]
            pers = par["alpha"] + par["beta"]
            eg = 1 + pers ** np.arange(len(idx)) * (g1 - 1)
            out.append(float(tau[i0] * eg.sum()))
        fc[k_] = np.array(out)
    act = rv_m[cut_m:]
    from .finance import _dm
    ql = lambda a_, f_: a_ / f_ - np.log(a_ / f_) - 1
    orow = []
    for k_, v in fc.items():
        dmv = _dm(ql(act, v), ql(act, fc["GARCH(1,1)"]), 3) if k_ != "GARCH(1,1)" else (None, None)
        orow.append([k_, f(ql(act, v).mean(), 4), f(np.sqrt(np.mean((act - v) ** 2)), 3), f(dmv[0], 3), f(dmv[1], 4)])
    tabs.append(N.stage(7, table(f"Forecasts of monthly realized variance, last {test_m} months", ["Model", "QLIKE", "RMSE", "DM vs GARCH (QLIKE)", "p-value"], orow,
                                 f"Parameters estimated on the months before {uniq[cut_m]}; each month's variance is forecast from its first day (multi-step GARCH forecast times the long-run component). "
                                 "With few forecast months the DM test has little power.")))
    tau, g = _gm_filter(vb["par"], r, month_id, Xb, K)
    k = max(1, T // 600)
    charts.append(chart(f"Total and long-run volatility ({best}, annualised %)", labels[start::k], [("total", np.sqrt(252 * tau[start::k] * g[start::k])), ("long-run", np.sqrt(252 * tau[start::k]))], "", "%"))
    if Xb is not None:
        charts.append(chart("MIDAS weights on past months", [str(i) for i in range(1, K + 1)], [("weight", _beta_w(K, vb["par"]["w2"], vb["par"]["w1"]))], "months ago", "weight", kind="bar"))
    # ---------------------------------------------------------------- stage 8
    pb = vb["par"]
    method = (f"We decompose the conditional variance of daily returns into a short-run GARCH(1,1) component and a long-run component that moves with monthly variables through "
              f"MIDAS beta-lag weights over {K} months (Engle, Ghysels and Sohn 2013). Each candidate driver ({', '.join(Xsets)}) enters log long-run variance one at a time; models are estimated "
              "by maximum likelihood and compared with GARCH(1,1) by likelihood-ratio tests and BIC. We report the variance ratio, residual diagnostics, robustness to the lag length, "
              f"the weighting scheme and the sample, and forecast monthly realized variance over the last {test_m} months.")
    results = (f"The lowest BIC belongs to {best}" + (f", with theta = {N.num(pb['theta'], 3)} and a variance ratio of {N.num(vr[best], 3)}" if "theta" in pb else "")
               + f". Out of sample, QLIKE losses are " + "; ".join(f"{r_[0]} {r_[1]}" for r_ in orow) + ".")
    limits = ("The macro data are final revised values, not real-time vintages, and enter with a one-month lag only. The long-run effect is identified from slow variation, "
              "so a decade of data gives few independent observations; the likelihood-ratio test faces a nuisance parameter that is unidentified under the null. Normal errors "
              "make the estimates quasi-maximum likelihood.")
    referee = [("Is the long-run effect more than a smooth of past realized variance?", "Stage 4 compares macro drivers with the realized-variance benchmark."),
               ("Is the LR test valid when omega2 is unidentified under theta = 0?", "Stage 3 note; the BIC comparison does not rely on it."),
               ("Are the results driven by the lag length or the weighting scheme?", "Stage 6 rows."),
               ("Does the model forecast better than GARCH?", "Stage 7 table."),
               ("Would real-time macro data change the results?", "Limitations paragraph.")]
    exhibits = [("Table 1", "Pre-tests", "Stage 2"), ("Table 2", "LR tests and model choice", "Stage 3"), ("Table 3", "Estimates and variance ratios", "Stage 4"),
                ("Table 4", "Diagnostics and robustness", "Stages 5 and 6"), ("Table 5", "Monthly variance forecasts", "Stage 7"), ("Figure 1", "Total and long-run volatility", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("garch_midas", spec, None)
    summary = [stat("Days", T), stat("Months", nm), stat("Best model (BIC)", best), stat("Variance ratio", vr[best], 3)] + ([stat("theta", pb["theta"], 4)] if "theta" in pb else [])
    notes = ["Nine stages: mixed-frequency design, pre-tests, LR tests and choice of driver, GARCH and GARCH-MIDAS estimates, diagnostics, robustness, monthly forecasts, paper kit, reproducibility.",
             "References: Engle, Ghysels and Sohn (2013), Review of Economics and Statistics 95, 776-797; Engle and Rangel (2008), Review of Financial Studies 21, 1187-1222; "
             "Ghysels, Santa-Clara and Valkanov (2004), Working paper / (2006) Journal of Econometrics 131, 59-95; Conrad and Loch (2015), Journal of Applied Econometrics 30, 1090-1114."]
    return result("garch_midas", "GARCH-MIDAS: short- and long-run volatility", T, summary, tabs, charts, notes)


# ================================================================================================ density forecasting
def _crps_norm(y, m, s):
    z = (y - m) / s
    return s * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def _crps_t(y, m, s, nu):
    """Closed form for the location-scale Student t with nu > 1 (Jordan, Kruger and Lerch 2019, scoringRules)."""
    from scipy.special import beta as B
    z = (y - m) / s
    F, fz = stats.t.cdf(z, nu), stats.t.pdf(z, nu)
    return s * (z * (2 * F - 1) + 2 * fz * (nu + z ** 2) / (nu - 1) - 2 * np.sqrt(nu) * B(0.5, nu - 0.5) / ((nu - 1) * B(0.5, nu / 2) ** 2))


def _ar_design(y, p):
    T = len(y)
    X = np.column_stack([np.ones(T - p)] + [y[p - j:T - j] for j in range(1, p + 1)])
    return X, y[p:]


def _berkowitz(pit):
    z = stats.norm.ppf(np.clip(pit, 1e-6, 1 - 1e-6))
    X = np.column_stack([np.ones(len(z) - 1), z[:-1]])
    b = np.linalg.lstsq(X, z[1:], rcond=None)[0]
    e = z[1:] - X @ b
    s2 = e @ e / len(e)
    ll1 = -0.5 * len(e) * (np.log(2 * np.pi * s2) + 1)
    ll0 = -0.5 * np.sum(np.log(2 * np.pi) + z[1:] ** 2)
    LR = 2 * (ll1 - ll0)
    return LR, float(stats.chi2.sf(LR, 3)), z


def _coverage(pit, level):
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    hit = ((pit >= lo) & (pit <= hi)).astype(float)
    n, x = len(hit), hit.sum()
    ph = x / n
    if ph in (0, 1):
        return ph, np.nan
    LR = -2 * (x * np.log(level) + (n - x) * np.log(1 - level) - x * np.log(ph) - (n - x) * np.log(1 - ph))
    return ph, float(stats.chi2.sf(LR, 1))


def density_fc(df, spec):
    from .ts_extra import _fit_garch, _garch_view
    yname = need(spec, "y", "variable to forecast")
    d, labels = _series_frame(df, spec, [yname])
    y = d[yname].to_numpy(float)
    T = len(y)
    p = int_option(spec, "lags", 2, 1, 8, "AR lags")
    first = spec.get("start_oos") or None
    if first and str(first) in labels:
        t0 = labels.index(str(first))
    else:
        t0 = int(T * 0.6)
    if t0 < 40 or T - t0 < 30:
        raise OESError("Need at least 40 observations before the forecast sample and 30 forecasts.")
    win = int_option(spec, "rw_window", 20, 4, 200, "Window of the random-walk density")
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.ts_design(
        f"Which model gives the best whole predictive distribution of {yname} one period ahead, are its densities calibrated, and does combining densities help?",
        labels, T, 1, 120,
        extra=[("Forecast sample", f"{labels[t0]} to {labels[-1]} ({T - t0} one-step forecasts)", "Every density uses only data before its target date (expanding window)."),
               ("Scores", "log score, CRPS, PIT calibration, interval coverage", "The log score rewards sharp and correct densities; CRPS is less sensitive to tails; PITs check calibration.")])))
    # ---------------------------------------------------------------- stage 2
    from statsmodels.tsa.stattools import adfuller, kpss
    from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox
    from statsmodels.stats.stattools import jarque_bera
    X, yy = _ar_design(y[:t0], p)
    b = np.linalg.lstsq(X, yy, rcond=None)[0]
    e = yy - X @ b
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf = adfuller(y[:t0], autolag="AIC")
        kp = kpss(y[:t0], regression="c", nlags="auto")
    arch = het_arch(e, nlags=4)
    jb = jarque_bera(e)
    lb = acorr_ljungbox(e, lags=[8], return_df=True)
    path, up, cross = W.cusum(yy, X)
    pre = [N.vrow(f"ADF on {yname} (training sample)", float(adf[0]), float(adf[1]), f(adf[4]["5%"], 3), "stationary" if adf[1] < 0.05 else "unit root not rejected",
                  "AR densities in levels are appropriate." if adf[1] < 0.05 else "Persistent series: the random-walk density is a serious competitor."),
           N.vrow("KPSS", float(kp[0]), float(kp[1]), f(kp[3]["5%"], 3), "stationarity rejected" if kp[1] < 0.05 else "stationary", "Shifting mean: compare expanding and rolling estimation (Stage 6)." if kp[1] < 0.05 else "Nothing to change."),
           N.vrow(f"ARCH LM on AR({p}) residuals, 4 lags", float(arch[0]), float(arch[1]), f(stats.chi2.ppf(0.95, 4), 3), "time-varying variance" if arch[1] < 0.05 else "constant variance",
                  "Include a GARCH density." if arch[1] < 0.05 else "A constant-variance density may be calibrated.", dist="chi2", df=4),
           N.vrow("Jarque-Bera on AR residuals", float(jb[0]), float(jb[1]), f(stats.chi2.ppf(0.95, 2), 3), "fat tails" if jb[1] < 0.05 else "normal", "Include a Student-t density." if jb[1] < 0.05 else "Gaussian densities are adequate.", dist="chi2", df=2),
           N.vrow("Ljung-Box on AR residuals, 8 lags", float(lb["lb_stat"].iloc[0]), float(lb["lb_pvalue"].iloc[0]), f(stats.chi2.ppf(0.95, 8), 3), "autocorrelation left" if lb["lb_pvalue"].iloc[0] < 0.05 else "white noise", "More lags." if lb["lb_pvalue"].iloc[0] < 0.05 else f"{p} lags are enough.", dist="chi2", df=8),
           N.vrow("CUSUM stability of the AR model", float(np.max(np.abs(path) / up)), None, "1.000 (path / bound)", "unstable" if cross else "stable", "Add a rolling-window or random-walk density." if cross else "Nothing to change.")]
    tabs.append(N.stage(2, W.descriptives(d, [yname], labels)))
    tabs.append(N.stage(2, N.vtable("Pre-tests that decide the candidate densities", pre)))
    # ---------------------------------------------------------------- stage 3
    cands = ["AR Gaussian", "AR Student-t", "AR-GARCH(1,1)", f"Random walk ({win}-period variance)", "Unconditional normal"]
    why = {"AR Gaussian": "benchmark", "AR Student-t": "fat tails" if jb[1] < 0.05 else "check for tails", "AR-GARCH(1,1)": "ARCH effects" if arch[1] < 0.05 else "check for variance dynamics",
           cands[3]: "persistence or instability" if (adf[1] >= 0.05 or cross) else "naive benchmark", "Unconditional normal": "no-information benchmark"}
    tabs.append(N.stage(3, N.tree_table([(f"Should {c} be a candidate?", why[c], "yes", "scored out of sample in Stages 4 and 5") for c in cands] +
                                        [("Final choice", "", "the density with the best log score, unless a pool scores better", "decided in Stages 4 and 7")])))
    # ---------------------------------------------------------------- recursive forecasts
    M = {c: dict(mu=[], s=[], nu=[]) for c in cands}
    garch_fit = None
    for t in range(t0, T):
        ytr = y[:t]
        X, yy = _ar_design(ytr, p)
        b = np.linalg.lstsq(X, yy, rcond=None)[0]
        e = yy - X @ b
        xnew = np.concatenate([[1.0], ytr[::-1][:p]])
        mu = float(xnew @ b)
        sg = float(np.sqrt(e @ e / (len(e) - X.shape[1])))
        M["AR Gaussian"]["mu"].append(mu); M["AR Gaussian"]["s"].append(sg); M["AR Gaussian"]["nu"].append(np.inf)
        nu, loc, sc = stats.t.fit(e, floc=0)
        nu = float(np.clip(nu, 3.0, 60.0))
        sc = float(np.std(e, ddof=X.shape[1]) * np.sqrt((nu - 2) / nu))
        M["AR Student-t"]["mu"].append(mu); M["AR Student-t"]["s"].append(sc); M["AR Student-t"]["nu"].append(nu)
        if garch_fit is None or (t - t0) % 4 == 0:
            try:
                garch_fit = _fit_garch(e, "garch", "normal")
            except Exception:
                garch_fit = None
        if garch_fit is not None:
            th = garch_fit["theta"]
            _, _, _, ee, s2 = _garch_view(garch_fit, e)
            s2n = th[1] + th[2] * ee[-1] ** 2 + th[4] * s2[-1]
            M["AR-GARCH(1,1)"]["mu"].append(mu); M["AR-GARCH(1,1)"]["s"].append(float(np.sqrt(s2n)))
        else:
            M["AR-GARCH(1,1)"]["mu"].append(mu); M["AR-GARCH(1,1)"]["s"].append(sg)
        M["AR-GARCH(1,1)"]["nu"].append(np.inf)
        rw = cands[3]
        M[rw]["mu"].append(float(ytr[-4:].mean())); M[rw]["s"].append(float(np.std(np.diff(ytr[-win - 1:]), ddof=1) * np.sqrt(1.0))); M[rw]["nu"].append(np.inf)
        M["Unconditional normal"]["mu"].append(float(ytr.mean())); M["Unconditional normal"]["s"].append(float(ytr.std(ddof=1))); M["Unconditional normal"]["nu"].append(np.inf)
    ya = y[t0:]
    nF = len(ya)
    res = {}
    for c in cands:
        mu, s, nu = np.array(M[c]["mu"]), np.array(M[c]["s"]), np.array(M[c]["nu"])
        if np.isfinite(nu).any():
            pit = stats.t.cdf((ya - mu) / s, nu)
            ls = stats.t.logpdf((ya - mu) / s, nu) - np.log(s)
            cr = _crps_t(ya, mu, s, nu)
        else:
            pit = stats.norm.cdf(ya, mu, s)
            ls = stats.norm.logpdf(ya, mu, s)
            cr = _crps_norm(ya, mu, s)
        res[c] = dict(mu=mu, s=s, nu=nu, pit=pit, ls=ls, crps=cr)
    # ---------------------------------------------------------------- stage 4
    from .finance import _dm
    bench = "AR Gaussian"
    rows = []
    for c in cands:
        R = res[c]
        if c == bench:
            rows.append([c, f(R["ls"].mean(), 4), f(R["crps"].mean(), 4), None, None, None, None])
        else:
            ag = _dm(-R["ls"], -res[bench]["ls"], 4)
            dc = _dm(R["crps"], res[bench]["crps"], 4)
            rows.append([c, f(R["ls"].mean(), 4), f(R["crps"].mean(), 4), f(ag[0], 3), f(ag[1], 4), f(dc[0], 3), f(dc[1], 4)])
    best_ls = max(cands, key=lambda c: res[c]["ls"].mean())
    tabs.append(N.stage(4, table(f"Out-of-sample density scores ({nF} one-step forecasts)", ["Density", "Mean log score", "Mean CRPS", "Amisano-Giacomini vs AR Gaussian", "p-value", "DM on CRPS", "p-value"], rows,
                                 "Higher log score and lower CRPS are better. Amisano and Giacomini (2007) test: Diebold-Mariano on log-score differences (sign: negative favours the row); "
                                 f"Newey-West, 4 lags. Best by log score: {best_ls}.")))
    # ---------------------------------------------------------------- stage 5
    prow = []
    for c in cands:
        pit = res[c]["pit"]
        ks = stats.kstest(pit, "uniform")
        LR, pb, z = _berkowitz(pit)
        lbz = acorr_ljungbox(z, lags=[4], return_df=True)
        c70, p70 = _coverage(pit, 0.7)
        c90, p90 = _coverage(pit, 0.9)
        ok = ks.pvalue > 0.05 and pb > 0.05
        prow.append([c, f(ks.statistic, 3), f(ks.pvalue, 4), f(LR, 3), f(pb, 4), f(float(lbz["lb_pvalue"].iloc[0]), 4), f(c70, 3), f(p70, 4), f(c90, 3), f(p90, 4),
                     "calibrated" if ok else "miscalibrated"])
        N.vrow(f"Berkowitz LR, {c}", LR, pb, f(stats.chi2.ppf(0.95, 3), 3), "", "", dist="chi2", df=3)
    tabs.append(N.stage(5, table("Calibration of the predictive densities (PIT tests)", ["Density", "KS", "p-value", "Berkowitz LR3", "p-value", "Ljung-Box of z, 4 lags: p", "70% coverage", "p-value", "90% coverage", "p-value", "Verdict"], prow,
                                 "PIT = predictive CDF at the outcome; calibrated densities give uniform, independent PITs. Berkowitz (2001): z = inverse-normal PIT, AR(1) LR test of mean 0, slope 0 and variance 1. "
                                 "Coverage: Christoffersen-type LR test of the central intervals. Parameter estimation error is ignored in these tests (a known caveat for KS).")))
    calibrated = [r_[0] for r_ in prow if r_[-1] == "calibrated"]
    # ---------------------------------------------------------------- stage 6
    rob = []
    for lab, start in ((f"Forecasts from {labels[int(T * 0.75)]}", int(T * 0.75)), (f"Forecasts from {labels[int(T * 0.5)]}", int(T * 0.5))):
        if start <= t0 and lab.endswith(labels[t0]):
            continue
        k_ = max(0, start - t0)
        if start >= t0:
            rob.append([lab] + [f(res[c]["ls"][k_:].mean(), 3) for c in cands])
    # rolling AR Gaussian (40 observations)
    mu_r, s_r = [], []
    for t in range(t0, T):
        ytr = y[max(0, t - 40):t]
        X, yy = _ar_design(ytr, p)
        b = np.linalg.lstsq(X, yy, rcond=None)[0]
        e = yy - X @ b
        mu_r.append(float(np.concatenate([[1.0], ytr[::-1][:p]]) @ b)); s_r.append(float(np.sqrt(e @ e / (len(e) - X.shape[1]))))
    ls_r = stats.norm.logpdf(ya, mu_r, s_r)
    rob.append(["AR Gaussian with a 40-period rolling window (log score)", f(ls_r.mean(), 3)] + [None] * (len(cands) - 1))
    for pp in sorted({1, 4} - {p}):
        ls_p = []
        for t in range(t0, T):
            X, yy = _ar_design(y[:t], pp)
            b = np.linalg.lstsq(X, yy, rcond=None)[0]
            e = yy - X @ b
            ls_p.append(stats.norm.logpdf(y[t], float(np.concatenate([[1.0], y[:t][::-1][:pp]]) @ b), float(np.sqrt(e @ e / (len(e) - X.shape[1])))))
        rob.append([f"AR({pp}) Gaussian (log score)", f(np.mean(ls_p), 3)] + [None] * (len(cands) - 1))
    tabs.append(N.stage(6, table("Robustness: mean log scores over other forecast samples and specifications", ["Variation"] + cands, rob,
                                 "A ranking that survives the choice of forecast sample, lag length and window is the one to report.")))
    # ---------------------------------------------------------------- stage 7: combination
    dens = np.array([np.exp(res[c]["ls"]) for c in cands]).T          # nF x n
    eq = dens.mean(1)
    w_hist, pool = [], []
    from scipy.optimize import minimize
    wcur = np.full(len(cands), 1 / len(cands))
    for i in range(nF):
        if i >= 20:
            past = dens[:i]
            def obj(a):
                w_ = np.exp(a) / np.exp(a).sum()
                return -np.sum(np.log(past @ w_ + 1e-300))
            o = minimize(obj, np.log(wcur + 1e-6), method="Nelder-Mead", options=dict(maxiter=2000))
            wcur = np.exp(o.x) / np.exp(o.x).sum()
        w_hist.append(wcur.copy())
        pool.append(dens[i] @ wcur)
    pool = np.array(pool)
    w_hist = np.array(w_hist)
    # CRPS and PIT of the pools on a grid
    grid = np.linspace(min(ya.min(), np.min([res[c]["mu"] - 6 * res[c]["s"] for c in cands])), max(ya.max(), np.max([res[c]["mu"] + 6 * res[c]["s"] for c in cands])), 1500)
    def mix_cdf(i, w_):
        F = np.zeros_like(grid)
        pit_ = 0.0
        for j, c in enumerate(cands):
            R = res[c]
            if np.isfinite(R["nu"][i]):
                F += w_[j] * stats.t.cdf((grid - R["mu"][i]) / R["s"][i], R["nu"][i]); pit_ += w_[j] * stats.t.cdf((ya[i] - R["mu"][i]) / R["s"][i], R["nu"][i])
            else:
                F += w_[j] * stats.norm.cdf(grid, R["mu"][i], R["s"][i]); pit_ += w_[j] * stats.norm.cdf(ya[i], R["mu"][i], R["s"][i])
        crps_ = np.trapz((F - (grid >= ya[i])) ** 2, grid)
        return crps_, pit_
    cr_eq, pit_eq, cr_op, pit_op = [], [], [], []
    for i in range(nF):
        a_, b_ = mix_cdf(i, np.full(len(cands), 1 / len(cands))); cr_eq.append(a_); pit_eq.append(b_)
        a_, b_ = mix_cdf(i, w_hist[i]); cr_op.append(a_); pit_op.append(b_)
    crow = []
    for nm_, lsc, crs, pits in (("Equal-weight linear pool", np.log(eq), np.array(cr_eq), np.array(pit_eq)), ("Recursively optimised linear pool (log score weights)", np.log(pool), np.array(cr_op), np.array(pit_op)),
                                (f"Best single density: {best_ls}", res[best_ls]["ls"], res[best_ls]["crps"], res[best_ls]["pit"])):
        ag = _dm(-lsc, -res[bench]["ls"], 4)
        LR, pb, _ = _berkowitz(pits)
        crow.append([nm_, f(lsc.mean(), 4), f(crs.mean(), 4), f(ag[0], 3), f(ag[1], 4), f(pb, 4)])
    tabs.append(N.stage(7, table("Density combination", ["Density", "Mean log score", "Mean CRPS", "AG vs AR Gaussian", "p-value", "Berkowitz p-value"], crow,
                                 "Optimal weights maximise the past log score of the pool (Hall and Mitchell 2007; Geweke and Amisano 2011), re-estimated each period after 20 forecasts; equal weights before.")))
    tabs.append(N.stage(7, table("Final weights of the optimised pool", ["Density", "Weight"], [[c, f(w_hist[-1][j], 3)] for j, c in enumerate(cands)])))
    bestR = res[best_ls]
    lab_o = labels[t0:]
    if np.isfinite(bestR["nu"]).any():
        q05 = bestR["mu"] + bestR["s"] * stats.t.ppf(0.05, bestR["nu"]); q95 = bestR["mu"] + bestR["s"] * stats.t.ppf(0.95, bestR["nu"])
    else:
        q05, q95 = bestR["mu"] - 1.645 * bestR["s"], bestR["mu"] + 1.645 * bestR["s"]
    charts.append(chart(f"{yname}: outcome and the 90% predictive interval of {best_ls}", lab_o, [("outcome", ya), ("predictive mean", bestR["mu"])], "", yname, band=(q05, q95)))
    charts.append(chart("PIT histogram of the best density (10 bins)", [f"{i / 10:.1f}" for i in range(10)], [("share", np.histogram(bestR["pit"], bins=10, range=(0, 1))[0] / nF)], "PIT", "share", kind="bar"))
    charts.append(chart("Weights of the optimised pool", lab_o, [(c, w_hist[:, j]) for j, c in enumerate(cands)], "", "weight"))
    # ---------------------------------------------------------------- stage 8
    method = (f"We produce one-step-ahead predictive densities for {yname} from five models (AR({p}) with Gaussian errors, AR with Student-t errors, AR with GARCH(1,1) errors, "
              f"a random-walk density with a {win}-period variance and an unconditional normal), re-estimated on an expanding window from {labels[t0]}. Densities are evaluated "
              "with the log score and the continuous ranked probability score, compared with the Amisano-Giacomini test, and checked for calibration with the PIT (Kolmogorov-Smirnov "
              "and Berkowitz tests) and interval coverage. We then combine them in equal-weight and recursively optimised linear pools.")
    results = (f"Over {nF} forecasts the best log score belongs to {best_ls} ({N.num(res[best_ls]['ls'].mean(), 3)} against {N.num(res[bench]['ls'].mean(), 3)} for the AR Gaussian benchmark). "
               f"Densities that pass the calibration tests: {', '.join(calibrated) if calibrated else 'none'}. The equal-weight pool scores {crow[0][1]} and the optimised pool {crow[1][1]}.")
    limits = ("All scores use final revised data, not the real-time vintages available to forecasters. The PIT tests ignore parameter estimation error, and with about "
              f"{nF} forecasts the tests of equal predictive accuracy have limited power. Only one-step horizons are evaluated; multi-step PITs are serially correlated by construction.")
    referee = [("Are the densities calibrated, not just sharp?", "Stage 5 PIT and coverage tests."),
               ("Is the gain over the benchmark significant?", "Stage 4 Amisano-Giacomini and CRPS tests."),
               ("Does the ranking depend on the forecast sample?", "Stage 6 rows."),
               ("Why not a single best model instead of a pool?", "Stage 7 comparison of pools with the best single density."),
               ("Would real-time data change the conclusion?", "Limitations paragraph.")]
    exhibits = [("Table 1", "Pre-tests", "Stage 2"), ("Table 2", "Log scores and CRPS with tests", "Stage 4"), ("Table 3", "PIT calibration", "Stage 5"), ("Table 4", "Robustness", "Stage 6"),
                ("Table 5", "Density combination", "Stage 7"), ("Figure 1", "Fan chart and PIT histogram", "Stage 7 charts")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("density_fc", spec, None)
    summary = [stat("Forecasts", nF), stat("Best by log score", best_ls), stat("Calibrated densities", len(calibrated)), stat("Optimised pool log score", float(np.log(pool).mean()), 4)]
    notes = ["Nine stages: design, pre-tests choosing the candidate densities, model tree, log scores and CRPS, PIT calibration, robustness, density combination, paper kit, reproducibility.",
             "References: Diebold, Gunther and Tay (1998), International Economic Review 39, 863-883; Berkowitz (2001), Journal of Business and Economic Statistics 19, 465-474; "
             "Amisano and Giacomini (2007), Journal of Business and Economic Statistics 25, 177-190; Gneiting and Raftery (2007), Journal of the American Statistical Association 102, 359-378; "
             "Hall and Mitchell (2007), International Journal of Forecasting 23, 1-13; Geweke and Amisano (2011), Journal of Econometrics 164, 130-141."]
    return result("density_fc", f"Density forecasting: {yname}", T, summary, tabs, charts, notes)


# ================================================================================================ affine term premium (Adrian, Crump and Moench 2013)
def _ns_curve(Y, mats, grid, lam=0.0609):
    """Nelson-Siegel fit date by date (fixed lambda, Diebold and Li 2006) evaluated on a maturity grid (months)."""
    def L(m):
        m = np.asarray(m, float)
        a = lam * m
        return np.column_stack([np.ones_like(m), (1 - np.exp(-a)) / a, (1 - np.exp(-a)) / a - np.exp(-a)])
    Lm, Lg = L(mats), L(grid)
    Bt = np.linalg.lstsq(Lm, Y.T, rcond=None)[0]
    return (Lg @ Bt).T, (Lm @ Bt).T


def _lin_curve(Y, mats, grid):
    return np.array([np.interp(grid, mats, row) for row in Y])


def _pchip_curve(Y, mats, grid):
    """Shape-preserving cubic interpolation between observed maturities (no extrapolation beyond them)."""
    from scipy.interpolate import PchipInterpolator
    g = np.clip(grid, mats.min(), mats.max())
    return np.array([PchipInterpolator(mats, row)(g) for row in Y])


def _acm(curve, rx_mats, K):
    """curve: T x 120 matrix of continuously compounded yields in decimal per month at maturities 1..120.
    Returns the ACM estimates, fitted and risk-neutral yields at every maturity."""
    T, Nm = curve.shape
    sel = [n - 1 for n in rx_mats]
    Yp = curve[:, sel]
    Z = (Yp - Yp.mean(0))
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    X = Z @ Vt[:K].T                                  # pricing factors: first K principal components
    X = X / X.std(0)
    # VAR(1)
    Xl, Xn = X[:-1], X[1:]
    Zv = np.column_stack([np.ones(T - 1), Xl])
    Bv = np.linalg.lstsq(Zv, Xn, rcond=None)[0]
    mu, Phi = Bv[0], Bv[1:].T
    V = Xn - Zv @ Bv
    Sig = V.T @ V / (T - 1)
    # excess returns: rx^{(n-1)}_{t+1} = log P^{(n-1)}_{t+1} - log P^{(n)}_t - r_t (r = 1-month yield)
    logP = -curve * np.arange(1, Nm + 1)[None, :]
    rshort = curve[:, 0]
    rx = np.column_stack([logP[1:, n - 2] - logP[:-1, n - 1] - rshort[:-1] for n in rx_mats])      # (T-1) x N
    Zr = np.column_stack([np.ones(T - 1), V, Xl])
    Br = np.linalg.lstsq(Zr, rx, rcond=None)[0]
    a, beta, c = Br[0], Br[1:K + 1], Br[K + 1:].T     # beta: K x N, c: N x K
    E = rx - Zr @ Br
    sig2 = float(np.trace(E @ E.T) / (rx.size))
    Bstar = np.array([np.outer(beta[:, i], beta[:, i]).ravel() for i in range(beta.shape[1])])
    bb = beta @ beta.T
    lam1 = np.linalg.solve(bb, beta @ c)
    lam0 = np.linalg.solve(bb, beta @ (a + 0.5 * (Bstar @ Sig.ravel() + sig2)))
    d = np.linalg.lstsq(np.column_stack([np.ones(T), X]), rshort, rcond=None)[0]
    d0, d1 = d[0], d[1:]
    def recurse(l0, l1):
        A, B = np.zeros(Nm + 1), np.zeros((Nm + 1, K))
        for n in range(1, Nm + 1):
            A[n] = A[n - 1] + B[n - 1] @ (mu - l0) + 0.5 * (B[n - 1] @ Sig @ B[n - 1] + sig2) - d0
            B[n] = B[n - 1] @ (Phi - l1) - d1
        return A[1:], B[1:]
    A, B = recurse(lam0, lam1)
    Aq, Bq = recurse(np.zeros(K), np.zeros((K, K)))
    n = np.arange(1, Nm + 1)
    yfit = -(A[None, :] + X @ B.T) / n[None, :]
    yrn = -(Aq[None, :] + X @ Bq.T) / n[None, :]
    return dict(X=X, mu=mu, Phi=Phi, Sig=Sig, a=a, beta=beta, c=c, lam0=lam0, lam1=lam1, sig2=sig2, E=E, rx=rx, Br=Br, Zr=Zr,
                yfit=yfit, yrn=yrn, tp=yfit - yrn, ev=s ** 2 / (s ** 2).sum(), d0=d0, d1=d1)


def acm_tp(df, spec):
    import re as _re
    ycols = as_list(need(spec, "yields", "yield columns"))
    if len(ycols) < 4:
        raise OESError("Choose at least four yields of different maturities.")
    mtxt = str(spec.get("maturities", "") or "").strip()
    if mtxt:
        mats = [float(v) for v in mtxt.replace(";", ",").split(",") if v.strip()]
    else:
        mats = []
        for c_ in ycols:
            m_ = _re.findall(r"\d+", c_)
            if not m_:
                raise OESError(f"Cannot read the maturity of {c_}; give the maturities in months.")
            mats.append(float(m_[-1]))
    if len(mats) != len(ycols):
        raise OESError("Give one maturity (in months) for each yield column.")
    order = np.argsort(mats)
    ycols, mats = [ycols[i] for i in order], np.array(mats)[order]
    d, labels = _series_frame(df, spec, ycols)
    T = len(d)
    if T < 120:
        raise OESError("The affine term-structure workflow needs at least 120 monthly observations.")
    K = int_option(spec, "factors", 5, 2, 8, "Pricing factors")
    maxm = int(min(120, mats.max()))
    rx_mats = [n for n in (6, 12, 18, 24, 36, 48, 60, 72, 84, 96, 108, 120) if n <= maxm]
    if len(rx_mats) <= K:
        raise OESError("Too few return maturities for the number of factors.")
    Y = d[ycols].to_numpy(float) / 1200.0              # percent a year -> decimal a month
    grid = np.arange(1, maxm + 1)
    curve = _pchip_curve(Y, mats, grid)
    ns_curve, fit_obs = _ns_curve(Y, mats, grid)
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.ts_design(
        "How much of the long-term yield is expected future short rates and how much is a term premium, and what drives the price of interest-rate risk?",
        labels, T, len(ycols), 240,
        extra=[("Maturities observed", ", ".join(f"{int(m_)}" for m_ in mats) + " months", "Shape-preserving cubic (PCHIP) interpolation fills the maturities in between; Stage 6 uses linear interpolation and a Nelson-Siegel curve instead."),
               ("Excess returns", f"one-month holding returns at {', '.join(str(n) for n in rx_mats)} months", "Adrian, Crump and Moench (2013) regress these on the factor innovations and lagged factors."),
               ("Fit of a Nelson-Siegel curve (for comparison)", f"RMSE {N.num(1200 * 100 * np.sqrt(np.mean((fit_obs - Y) ** 2)), 1)} basis points",
                "A three-factor curve cannot carry more than three pricing factors, which is why the baseline interpolates the observed yields instead.")])))
    # ---------------------------------------------------------------- stage 2
    ur, orders = W.unit_root_table(pd.DataFrame(Y * 1200, columns=ycols), [ycols[0], ycols[len(ycols) // 2], ycols[-1]], note="Yields are near unit-root processes; the VAR of the factors is estimated in levels, as ACM do.")
    tabs.append(N.stage(2, ur))
    Zc = curve[:, [n - 1 for n in rx_mats]]
    sv = np.linalg.svd(Zc - Zc.mean(0), compute_uv=False)
    ev = sv ** 2 / (sv ** 2).sum()
    pre = [N.vrow(f"Principal component {j + 1}: share of yield variance", ev[j], None, None, N.pct(ev[j], 3), "level" if j == 0 else ("slope" if j == 1 else ("curvature" if j == 2 else "higher-order")))
           for j in range(min(6, len(ev)))]
    m5 = _acm(curve, rx_mats, K)
    Om5 = m5["E"].T @ m5["E"] / len(m5["E"])
    idc = [1 + K + j for j in range(K)]
    XtXi5 = np.linalg.inv(m5["Zr"].T @ m5["Zr"])[np.ix_(idc, idc)]
    Vc5 = np.kron(Om5, XtXi5)                           # vec of c (asset by asset) under homoskedastic errors
    Pi5 = np.linalg.solve(m5["beta"] @ m5["beta"].T, m5["beta"])
    Rl = np.vstack([np.kron(Pi5[i][None, :], np.eye(K)) for i in range(K)])      # vec(lambda_1) row by row = Rl vec(c)
    Wc, pc_ = W.hac_wald(m5["c"].ravel(), Vc5, Rl)
    pre.append(N.vrow("Are prices of risk time-varying? (Wald, lambda_1 = 0)", Wc, pc_, f(stats.chi2.ppf(0.95, K * K), 2),
                      "time-varying risk premia" if pc_ < 0.05 else "constant risk premia", "Estimate lambda_1 (prices of risk that move with the factors)." if pc_ < 0.05 else "lambda_1 may be zero: the term premium would be constant.", dist="chi2", df=K * K))
    tabs.append(N.stage(2, N.vtable("Factor structure and return predictability", pre,
                                    "Wald test of lambda_1 = (beta beta')^-1 beta c = 0 with homoskedastic standard errors of the return regressions, beta treated as known; it signals whether a time-varying term premium is worth estimating.")))
    # ---------------------------------------------------------------- stage 3
    sel_rows = []
    fits = {}
    for k_ in sorted({3, 4, 5, K}):
        if k_ >= len(rx_mats):
            continue
        m_ = _acm(curve, rx_mats, k_)
        fits[k_] = m_
        rmse = 1200 * 100 * np.sqrt(np.mean((m_["yfit"][:, [n - 1 for n in rx_mats]] - curve[:, [n - 1 for n in rx_mats]]) ** 2))
        rx_r = 1e4 * np.sqrt(np.mean(m_["E"] ** 2))
        sel_rows.append([k_, f(100 * ev[:k_].sum(), 3), f(rmse, 2), f(rx_r, 2), f(m_["sig2"] * 1e6, 4)])
    tabs.append(N.stage(3, table("Choice of the number of pricing factors", ["Factors K", "% of yield variance", "Yield fitting error (bp)", "Return pricing error (bp a month)", "sigma^2 x 10^6"], sel_rows,
                                 "ACM use five factors; fewer can leave pricing errors that are themselves predictable.")))
    chosen = K
    tabs.append(N.stage(3, N.tree_table([("Are yields persistent?", "Stage 2 unit roots", "yes", "VAR(1) of the factors in levels"),
                                         ("How many factors?", f"{N.pct(ev[:K].sum(), 2)} of variance with {K}", str(K), "yield errors in Stage 3 table; ACM's benchmark is five"),
                                         ("Are risk premia time-varying?", f"Wald {N.pv(pc_)}", "yes" if pc_ < 0.05 else "no", "estimate lambda_1"),
                                         ("Estimator", "", "ACM three-step linear regressions", "no numerical optimisation; robust to the starting values that trouble maximum likelihood")])))
    m = fits.get(chosen) or _acm(curve, rx_mats, chosen)
    # ---------------------------------------------------------------- stage 4
    lrows = []
    # standard errors of lambda by bootstrap-free approximation: report via t of c on factors instead (ACM give Wald tests)
    for i in range(chosen):
        lrows.append([f"factor {i + 1}", f(m["lam0"][i], 4)] + [f(v, 4) for v in m["lam1"][i]])
    tabs.append(N.stage(4, table("Market prices of risk", ["Row", "lambda_0"] + [f"lambda_1: factor {j + 1}" for j in range(chosen)], lrows,
                                 "lambda_0 + lambda_1 X_t is the price of risk of each factor shock. Factors are standardised principal components of the fitted yields.")))
    # Wald tests on rows of lambda_1 (ACM eq. for a row): use the return regression c coefficients
    E = m["E"]; Zr = m["Zr"]
    Om = E.T @ E / len(E)
    XtXi = np.linalg.inv(Zr.T @ Zr)
    wl = []
    bta = m["beta"]
    Pi = np.linalg.solve(bta @ bta.T, bta)              # K x N
    for i in range(chosen):
        idx = [1 + chosen + j for j in range(chosen)]
        Vc = np.kron(Om, XtXi[np.ix_(idx, idx)])          # var of vec(c') stacked by asset
        R = np.kron(Pi[i][None, :], np.eye(chosen))      # row i of lambda_1 = Pi_i c
        cv = m["c"].ravel()
        Vr = R @ Vc @ R.T
        w_ = float(m["lam1"][i] @ np.linalg.solve(Vr, m["lam1"][i]))
        wl.append(N.vrow(f"Factor {i + 1}: row of lambda_1 = 0", w_, float(stats.chi2.sf(w_, chosen)), f(stats.chi2.ppf(0.95, chosen), 2),
                         "its price of risk varies over time" if stats.chi2.sf(w_, chosen) < 0.05 else "constant price of risk", "Keep it time-varying." if stats.chi2.sf(w_, chosen) < 0.05 else "Could be restricted to zero.", dist="chi2", df=chosen))
    tabs.append(N.stage(4, N.vtable("Which factors carry time-varying risk prices?", wl, "Wald tests with the return-regression covariance, treating beta as known (a simplification of ACM's formula). With interpolated yields the excess returns are "
                                    "almost exactly spanned by the factor innovations, so the residual variance is tiny and the statistics are very large; read them as a ranking of the factors.")))
    rows_y = []
    for n in (12, 24, 60, 120):
        if n <= maxm:
            rows_y.append([f"{n}-month yield", f(1200 * curve[:, n - 1].mean(), 3), f(1200 * m["yfit"][:, n - 1].mean(), 3), f(1200 * m["yrn"][:, n - 1].mean(), 3),
                           f(1200 * m["tp"][:, n - 1].mean(), 3), f(1200 * m["tp"][:, n - 1].std(), 3)])
    tabs.append(N.stage(4, table("Decomposition of yields (sample averages, % a year)", ["Maturity", "Observed (smoothed)", "Model-fitted", "Expected short rates (risk-neutral)", "Term premium", "s.d. of the term premium"], rows_y)))
    # ---------------------------------------------------------------- stage 5
    from statsmodels.stats.diagnostic import acorr_ljungbox
    dg = []
    err = 1200 * 100 * (m["yfit"] - curve)
    for n in rx_mats[::2] + ([rx_mats[-1]] if rx_mats[-1] not in rx_mats[::2] else []):
        e_ = err[:, n - 1]
        lbp = float(acorr_ljungbox(e_, lags=[6], return_df=True)["lb_pvalue"].iloc[0])
        dg.append([f"{n} months", f(np.sqrt(np.mean(e_ ** 2)), 2), f(e_.mean(), 2), f(lbp, 4)])
    eig = float(np.abs(np.linalg.eigvals(m["Phi"])).max())
    eigq = float(np.abs(np.linalg.eigvals(m["Phi"] - m["lam1"])).max())
    tabs.append(N.stage(5, table("Yield pricing errors by maturity (basis points)", ["Maturity", "RMSE", "Mean", "Ljung-Box p (6 lags)"], dg,
                                 "Small, unbiased errors mean the affine model reproduces the curve; persistent errors are common and suggest a missing factor.")))
    tabs.append(N.stage(5, N.vtable("Stability of the dynamics", [
        N.vrow("Largest eigenvalue of Phi (physical VAR)", eig, None, "below 1", "stationary" if eig < 1 else "explosive", "Expected short rates converge." if eig < 1 else "Long-horizon expectations explode: restrict the VAR."),
        N.vrow("Largest eigenvalue of Phi - lambda_1 (risk-neutral)", eigq, None, "near 1 is usual", "persistent" if eigq > 0.99 else "mean-reverting", "Risk-neutral dynamics are more persistent than physical ones, the usual finding." if eigq > eig else "Unusual: check the factor count.")])))
    # ---------------------------------------------------------------- stage 6
    rob = []
    for k_, m_ in fits.items():
        rob.append([f"{k_} factors", f(1200 * m_["tp"][:, maxm - 1].mean(), 3), f(1200 * m_["tp"][:, maxm - 1].std(), 3), f(np.corrcoef(m_["tp"][:, maxm - 1], m["tp"][:, maxm - 1])[0, 1], 3)])
    curve_l = _lin_curve(Y, mats, grid)
    ml = _acm(curve_l, rx_mats, chosen)
    rob.append(["Linear interpolation instead of PCHIP", f(1200 * ml["tp"][:, maxm - 1].mean(), 3), f(1200 * ml["tp"][:, maxm - 1].std(), 3), f(np.corrcoef(ml["tp"][:, maxm - 1], m["tp"][:, maxm - 1])[0, 1], 3)])
    mn = _acm(ns_curve, rx_mats, 3)
    rob.append(["Nelson-Siegel curve with 3 factors (its maximum)", f(1200 * mn["tp"][:, maxm - 1].mean(), 3), f(1200 * mn["tp"][:, maxm - 1].std(), 3), f(np.corrcoef(mn["tp"][:, maxm - 1], m["tp"][:, maxm - 1])[0, 1], 3)])
    h = T // 2
    for lab, sl in ((f"First half ({labels[0]} to {labels[h - 1]})", slice(0, h)), (f"Second half ({labels[h]} to {labels[-1]})", slice(h, T))):
        ms = _acm(curve[sl], rx_mats, chosen)
        rob.append([lab, f(1200 * ms["tp"][:, maxm - 1].mean(), 3), f(1200 * ms["tp"][:, maxm - 1].std(), 3), f(np.corrcoef(ms["tp"][:, maxm - 1], m["tp"][sl, maxm - 1])[0, 1], 3)])
    tabs.append(N.stage(6, table(f"Robustness of the {maxm}-month term premium", ["Variation", "Mean (% a year)", "s.d.", "Correlation with the baseline"], rob,
                                 "A term premium that keeps its level and its time path across factor counts, interpolation methods and subsamples is a robust finding.")))
    # ---------------------------------------------------------------- stage 7
    ytp = 1200 * m["tp"][:, maxm - 1]
    dy = np.diff(1200 * curve[:, maxm - 1])
    dtp = np.diff(ytp)
    share = float(np.cov(dtp, dy)[0, 1] / np.var(dy))
    tabs.append(N.stage(7, table("What moves the long yield?", ["Quantity", "Value", "Interpretation"], [
        [f"Share of the variance of monthly changes in the {maxm}-month yield due to the term premium", f(share, 3), "cov(dTP, dy) / var(dy); the rest is expected short rates"],
        ["Correlation of the term premium with the yield-curve slope", f(np.corrcoef(ytp, 1200 * (curve[:, maxm - 1] - curve[:, 0]))[0, 1], 3), "term premia are higher when the curve is steep"],
        ["Term premium at the last date", f(ytp[-1], 3), f"% a year, {labels[-1]}"]])))
    k = max(1, T // 600)
    charts.append(chart(f"{maxm}-month yield: fitted, expected short rates and term premium (% a year)", labels[::k],
                        [("fitted yield", 1200 * m["yfit"][::k, maxm - 1]), ("expected short rates", 1200 * m["yrn"][::k, maxm - 1]), ("term premium", ytp[::k])], "", "%"))
    # ---------------------------------------------------------------- stage 8
    method = (f"We decompose Treasury yields into expected short rates and term premia with the affine model of Adrian, Crump and Moench (2013). Monthly zero yields at "
              f"maturities up to {maxm} months are interpolated from the observed yields with shape-preserving cubic splines; the pricing factors are the first {chosen} principal "
              f"components. A VAR(1) gives the factor dynamics, one-month excess returns on bonds of {len(rx_mats)} maturities are regressed on the factor innovations and lagged "
              "factors, and the market prices of risk follow from cross-sectional regressions; model yields and risk-neutral yields come from the affine recursions.")
    results = (f"With {chosen} factors the model fits the curve with an average error of {sel_rows[[r_[0] for r_ in sel_rows].index(chosen)][2] if chosen in [r_[0] for r_ in sel_rows] else 'n/a'} basis points. "
               f"The {maxm}-month term premium averages {N.num(ytp.mean(), 2)}% with a standard deviation of {N.num(ytp.std(), 2)} points and accounts for {N.pct(share)} of the variance "
               f"of monthly changes in the {maxm}-month yield. The test that prices of risk are constant (lambda_1 = 0) {'rejects' if pc_ < 0.05 else 'does not reject'} ({N.pv(pc_)}).")
    limits = ("Interpolated yields stand in for observed zero yields at unobserved maturities, so part of the pricing error comes from interpolation. Expected short rates "
              "from a VAR(1) in highly persistent factors are imprecise at long horizons (small-sample bias makes them too mean-reverting, which inflates term premia). "
              "The Wald tests treat beta as known and ignore cross-equation estimation error.")
    referee = [("How many factors, and does the answer depend on it?", "Stage 3 table and the Stage 6 factor rows."),
               ("Are the term premia driven by the interpolation?", "Stage 6 linear-interpolation and Nelson-Siegel rows."),
               ("Are excess returns really predictable?", "Stage 2 Wald test and Stage 4 lambda_1 tests."),
               ("Is the VAR biased towards fast mean reversion?", "Stage 5 eigenvalues and the limitations paragraph; a bias-corrected VAR is the next step."),
               ("Are pricing errors small and unbiased?", "Stage 5 table.")]
    exhibits = [("Table 1", "Unit roots and factor structure", "Stage 2"), ("Table 2", "Factor choice", "Stage 3"), ("Table 3", "Prices of risk and Wald tests", "Stage 4"),
                ("Table 4", "Yield decomposition", "Stage 4"), ("Table 5", "Pricing errors and robustness", "Stages 5 and 6"), ("Figure 1", "Long yield, expected rates and term premium", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("acm_tp", spec, None)
    summary = [stat("Months", T), stat("Factors", chosen), stat(f"Mean {maxm}-month term premium (%)", float(ytp.mean()), 3), stat("Term-premium share of yield changes", share, 3)]
    notes = ["Nine stages: design and curve smoothing, unit roots and factor structure, factor choice, prices of risk and the yield decomposition, pricing errors and stability, robustness, drivers of the long yield, paper kit, reproducibility.",
             "References: Adrian, Crump and Moench (2013), Journal of Financial Economics 110, 110-138; Diebold and Li (2006), Journal of Econometrics 130, 337-364; "
             "Cochrane and Piazzesi (2005), American Economic Review 95, 138-160; Bauer, Rudebusch and Wu (2012), Journal of Business and Economic Statistics 30, 454-467."]
    return result("acm_tp", "Affine term premium (Adrian-Crump-Moench)", T, summary, tabs, charts, notes)


# ================================================================================================ exchange-rate forecasting against the random walk
def _clark_west(y, f_model, L=0):
    """Clark and West (2007): the benchmark forecasts zero (driftless random walk in the change). One-sided t test."""
    e1, e2 = y, y - f_model
    fadj = e1 ** 2 - (e2 ** 2 - f_model ** 2)
    n = len(fadj)
    m = fadj.mean()
    u = fadj - m
    v = u @ u / n
    for j in range(1, L + 1):
        v += 2 * (1 - j / (L + 1)) * (u[j:] @ u[:-j]) / n
    t = m / np.sqrt(v / n)
    return float(t), float(stats.norm.sf(t))


def _gw(dloss):
    """Giacomini and White (2006) conditional test, one-step horizon, instruments (1, loss differential at t-1)."""
    d = dloss[1:]
    Z = np.column_stack([np.ones(len(d)), dloss[:-1]])
    zd = Z * d[:, None]
    m = zd.mean(0)
    Om = (zd - 0).T @ zd / len(d)
    stat_ = len(d) * float(m @ np.linalg.solve(Om, m))
    return stat_, float(stats.chi2.sf(stat_, 2))


def _pesaran_timmermann(y, f_):
    a, p_ = (y > 0).astype(float), (f_ > 0).astype(float)
    n = len(y)
    P, Py, Px = np.mean(a == p_), a.mean(), p_.mean()
    Ps = Py * Px + (1 - Py) * (1 - Px)
    vP = Ps * (1 - Ps) / n
    vPs = ((2 * Py - 1) ** 2 * Px * (1 - Px) + (2 * Px - 1) ** 2 * Py * (1 - Py)) / n + 4 * Py * Px * (1 - Py) * (1 - Px) / n ** 2
    st = (P - Ps) / np.sqrt(max(vP - vPs, 1e-12))
    return float(P), float(st), float(stats.norm.sf(st))


def fx_rw(df, spec):
    sname = need(spec, "y", "log exchange rate (x 100)")
    fp = need(spec, "x", "predictor (forward premium or interest differential)")
    extra = as_list(spec.get("controls"))
    distinct([sname], [fp], extra)
    d, labels = _series_frame(df, spec, [sname, fp] + extra)
    T = len(d)
    w = int_option(spec, "window", 120, 24, 1000, "Rolling window")
    if T < w + 36:
        raise OESError(f"A rolling window of {w} leaves {T - w} forecasts; at least 36 are needed.")
    s = d[sname].to_numpy(float)
    x = d[fp].to_numpy(float)
    ds = np.diff(s)                     # Delta s_{t+1} for t = 0..T-2
    xl = x[:-1]                          # predictor at t
    Xe = d[extra].to_numpy(float)[:-1] if extra else None
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.ts_design(
        f"Can {fp} forecast changes in {sname} better than a random walk, out of sample?",
        labels, T, 2 + len(extra), 180,
        extra=[("Target", f"one-period change of {sname}", "The random walk forecasts no change; Meese and Rogoff (1983) found it hard to beat."),
               ("Forecast design", f"rolling window of {w} periods, {T - 1 - w} forecasts", "Rolling windows adapt to instability; Stage 6 repeats with other windows and a recursive scheme.")])))
    # ---------------------------------------------------------------- stage 2
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.stats.diagnostic import het_arch
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a_s = adfuller(s, autolag="AIC"); a_ds = adfuller(ds, autolag="AIC"); a_x = adfuller(x, autolag="AIC")
    rho_x = float(np.corrcoef(x[1:], x[:-1])[0, 1])
    Xf = np.column_stack([np.ones(len(ds)), xl])
    bF, seF, eF, VF = _hac_ols(ds, Xf, 6)
    w1, p1 = W.hac_wald(bF - np.array([0, 1]), VF, np.array([[0, 1.0]]))
    ar = het_arch(eF, nlags=6)
    pre = [N.vrow(f"ADF on {sname} (level)", float(a_s[0]), float(a_s[1]), f(a_s[4]["5%"], 3), "unit root" if a_s[1] >= 0.05 else "stationary",
                  "Forecast the change, with the random walk as the benchmark." if a_s[1] >= 0.05 else "Mean reversion in levels: an AR benchmark is fairer than the random walk."),
           N.vrow(f"ADF on the change in {sname}", float(a_ds[0]), float(a_ds[1]), f(a_ds[4]["5%"], 3), "stationary" if a_ds[1] < 0.05 else "unit root", "The change is the right target." if a_ds[1] < 0.05 else "Difference again."),
           N.vrow(f"ADF on {fp}", float(a_x[0]), float(a_x[1]), f(a_x[4]["5%"], 3), "stationary" if a_x[1] < 0.05 else "persistent",
                  "A standard predictive regression." if a_x[1] < 0.05 else "A persistent predictor: in-sample t statistics are biased (Stambaugh); trust the out-of-sample tests more."),
           N.vrow(f"Engel-West condition: persistence of {fp} (AR(1) coefficient)", rho_x, None, "near 1", "highly persistent" if rho_x > 0.9 else "moderate",
                  "With I(1)-like fundamentals and a discount factor near one, Engel and West (2005) show the exchange rate is close to a random walk: expect small forecast gains." if rho_x > 0.9 else "The near-random-walk argument is weaker; gains are possible."),
           N.vrow(f"Fama regression: slope of {fp} (HAC)", float(bF[1]), float(2 * stats.norm.sf(abs(bF[1] / seF[1]))), None, f"beta = {N.num(bF[1], 2)} (s.e. {N.num(seF[1], 2)})",
                  "In-sample predictability: test it out of sample." if abs(bF[1] / seF[1]) > 1.96 else "No in-sample predictability: an out-of-sample gain would be surprising."),
           N.vrow("Uncovered interest parity: beta = 1", w1, p1, f(stats.chi2.ppf(0.95, 1), 3), "UIP rejected" if p1 < 0.05 else "UIP not rejected", "The forward-premium puzzle: the UIP-restricted forecast is unlikely to help." if p1 < 0.05 else "Include the UIP-restricted forecast.", dist="chi2", df=1),
           N.vrow("ARCH LM on the Fama residuals, 6 lags", float(ar[0]), float(ar[1]), f(stats.chi2.ppf(0.95, 6), 3), "heteroskedastic" if ar[1] < 0.05 else "homoskedastic", "Use HAC errors in every test." if ar[1] < 0.05 else "Nothing to change.", dist="chi2", df=6)]
    tabs.append(N.stage(2, W.descriptives(pd.DataFrame({f"change in {sname}": np.r_[np.nan, ds], fp: x}), [f"change in {sname}", fp], labels)))
    tabs.append(N.stage(2, N.vtable("Pre-tests", pre, "Engle and West (2005) is a theorem, not a test: the row reports the persistence condition under which it predicts near-random-walk behaviour.")))
    # ---------------------------------------------------------------- stage 3
    models = {"Random walk with drift": lambda tr: (np.ones((len(tr), 1)), np.ones(1)),
              f"Fama regression on {fp}": None, "UIP restricted (change = forward premium)": None, "AR(1) in changes": None}
    if extra:
        models[f"Fama regression plus {', '.join(extra)}"] = None
    tabs.append(N.stage(3, N.tree_table([("Is the exchange rate I(1)?", f"ADF {N.pv(float(a_s[1]))}", "yes" if a_s[1] >= 0.05 else "no", "forecast changes; benchmark = driftless random walk (no change)"),
                                         ("Are the competing models nested in the random walk?", "every model forecasts zero when its coefficients are zero", "yes", "Clark-West test (adjusts the MSPE for the noise in nested models); Diebold-Mariano as a complement"),
                                         ("Is predictability stable?", "Stage 5 CUSUM and rolling slopes", "see Stage 5", "rolling window; robustness to the window in Stage 6"),
                                         ("Models", ", ".join(models), f"{len(models)} models", "each forecasts out of sample against the random walk")])))
    # ---------------------------------------------------------------- stage 4: full-sample estimates
    rows = [["Fama: constant", f(bF[0], 4), f(seF[0], 4)], [f"Fama: {fp}", f(bF[1], 4), f(seF[1], 4)]]
    Xa = np.column_stack([np.ones(len(ds) - 1), ds[:-1]])
    bA, seA, _, _ = _hac_ols(ds[1:], Xa, 6)
    rows += [["AR(1): constant", f(bA[0], 4), f(seA[0], 4)], ["AR(1): lagged change", f(bA[1], 4), f(seA[1], 4)], ["Drift (mean change)", f(ds.mean(), 4), f(ds.std(ddof=1) / np.sqrt(len(ds)), 4)]]
    if extra:
        Xx = np.column_stack([Xf, Xe])
        bX, seX, _, _ = _hac_ols(ds, Xx, 6)
        rows += [[f"Fama plus: {v}", f(bX[2 + j], 4), f(seX[2 + j], 4)] for j, v in enumerate(extra)]
    tabs.append(N.stage(4, table("In-sample estimates (full sample)", ["Coefficient", "Estimate", "HAC s.e."], rows, "Newey-West, 6 lags.")))
    # ---------------------------------------------------------------- forecasts
    def rolling(win, recursive=False):
        fc = {k_: [] for k_ in models}
        act = []
        for t in range(win, len(ds)):
            lo = 0 if recursive else t - win
            y_ = ds[lo:t]
            x_ = xl[lo:t]
            act.append(ds[t])
            fc["Random walk with drift"].append(y_.mean())
            b_ = np.linalg.lstsq(np.column_stack([np.ones(len(y_)), x_]), y_, rcond=None)[0]
            fc[f"Fama regression on {fp}"].append(b_[0] + b_[1] * xl[t])
            fc["UIP restricted (change = forward premium)"].append(xl[t])
            if len(y_) > 2:
                ba = np.linalg.lstsq(np.column_stack([np.ones(len(y_) - 1), y_[:-1]]), y_[1:], rcond=None)[0]
                fc["AR(1) in changes"].append(ba[0] + ba[1] * ds[t - 1])
            if extra:
                Zx = np.column_stack([np.ones(len(y_)), x_, Xe[lo:t]])
                bx = np.linalg.lstsq(Zx, y_, rcond=None)[0]
                fc[f"Fama regression plus {', '.join(extra)}"].append(float(np.concatenate([[1.0, xl[t]], Xe[t]]) @ bx))
        return np.array(act), {k_: np.array(v) for k_, v in fc.items()}
    act, fc = rolling(w)
    from .finance import _dm
    orow = []
    cw_res = {}
    for k_, f_ in fc.items():
        mspe_r = np.mean((act - f_) ** 2) / np.mean(act ** 2)
        cw, pcw = _clark_west(act, f_, 3)
        dm, pdm = _dm((act - f_) ** 2, act ** 2, 3)
        gws, gwp = _gw((act - f_) ** 2 - act ** 2)
        hit, pt, ppt = _pesaran_timmermann(act, f_)
        cw_res[k_] = (cw, pcw, mspe_r)
        orow.append([k_, f(mspe_r, 4), f(cw, 3), f(pcw, 4), f(dm, 3), f(pdm, 4), f(gws, 3), f(gwp, 4), f(hit, 3), f(ppt, 4)])
    # ---------------------------------------------------------------- stage 5
    path, up, cross = W.cusum(ds, Xf)
    rb = np.array([np.linalg.lstsq(Xf[t - w:t], ds[t - w:t], rcond=None)[0][1] for t in range(w, len(ds) + 1)])
    tabs.append(N.stage(5, N.vtable("Stability of the predictive relation", [
        N.vrow("CUSUM of the Fama regression", float(np.max(np.abs(path) / up)), None, "1.000 (path / bound)", "unstable" if cross else "stable",
               "Predictability comes and goes: favour rolling windows and report window robustness." if cross else "A recursive window is acceptable."),
        N.vrow(f"Range of the rolling ({w}-period) Fama slope", f"{N.num(rb.min(), 2)} to {N.num(rb.max(), 2)}", None, None, "sign changes" if rb.min() < 0 < rb.max() else "same sign",
               "Unstable sign: in-sample fit will not carry over (Rossi 2013)." if rb.min() < 0 < rb.max() else "A stable sign supports using the predictor.")])))
    charts.append(chart(f"Rolling {w}-period slope of {fp} (UIP = 1)", labels[w + 1:], [("slope", rb[1:]), ("UIP", np.ones(len(rb) - 1))], "", "slope"))
    # ---------------------------------------------------------------- stage 6
    rob = []
    for win_ in sorted({60, 90, 120, 150} - {w}):
        if len(ds) - win_ < 36:
            continue
        a2, f2 = rolling(win_)
        k1 = f"Fama regression on {fp}"
        cw2, p2 = _clark_west(a2, f2[k1], 3)
        rob.append([f"Rolling window {win_}", f(np.mean((a2 - f2[k1]) ** 2) / np.mean(a2 ** 2), 4), f(cw2, 3), f(p2, 4)])
    a3, f3 = rolling(w, recursive=True)
    cw3, p3 = _clark_west(a3, f3[f"Fama regression on {fp}"], 3)
    rob.append([f"Recursive window from {w}", f(np.mean((a3 - f3[f'Fama regression on {fp}']) ** 2) / np.mean(a3 ** 2), 4), f(cw3, 3), f(p3, 4)])
    half = len(act) // 2
    k1 = f"Fama regression on {fp}"
    for lab, sl in (("First half of the forecasts", slice(0, half)), ("Second half of the forecasts", slice(half, len(act)))):
        cw4, p4 = _clark_west(act[sl], fc[k1][sl], 3)
        rob.append([lab, f(np.mean((act[sl] - fc[k1][sl]) ** 2) / np.mean(act[sl] ** 2), 4), f(cw4, 3), f(p4, 4)])
    tabs.append(N.stage(6, table(f"Robustness of the {k1} result", ["Variation", "MSPE ratio vs random walk", "Clark-West", "p-value"], rob,
                                 "Choosing the window after seeing the results inflates the chance of a false rejection (Rossi and Inoue 2012): report every window, as here.")))
    # ---------------------------------------------------------------- stage 7
    tabs.append(N.stage(7, table(f"Out-of-sample comparison with the driftless random walk ({len(act)} forecasts)",
                                 ["Model", "MSPE ratio (model / RW)", "Clark-West", "p-value (one-sided)", "Diebold-Mariano", "p-value", "Giacomini-White", "p-value", "Direction hit rate", "Pesaran-Timmermann p"], orow,
                                 "MSPE ratio below 1: the model beats the random walk. Clark-West (2007) is the right test for nested models; Diebold-Mariano is undersized there. "
                                 "Giacomini-White (2006): conditional test with instruments (1, lagged loss differential). Pesaran-Timmermann (1992): direction of change.")))
    k = max(1, len(act) // 400)
    charts.append(chart("Cumulative squared-error difference: random walk minus model (rising = model better)", labels[w + 1::k],
                        [(k_, np.cumsum(act ** 2 - (act - f_) ** 2)[::k]) for k_, f_ in list(fc.items())[:3]], "", "cumulative"))
    # ---------------------------------------------------------------- stage 8
    beat = [k_ for k_, v in cw_res.items() if v[1] < 0.05]
    method = (f"We forecast the monthly change in {sname} one step ahead with a rolling window of {w} periods and compare each model with the driftless random walk. "
              f"The candidates are the Fama regression on {fp}, the UIP-restricted forecast, an AR(1) in changes and a random walk with drift. Because every model nests the "
              "random walk, we use the Clark and West (2007) test, together with Diebold-Mariano, Giacomini-White conditional and Pesaran-Timmermann direction-of-change tests, and "
              "report results for several window sizes.")
    results = (f"In sample the Fama slope is {N.num(bF[1], 2)} (HAC s.e. {N.num(seF[1], 2)}), and UIP (slope 1) is {'rejected' if p1 < 0.05 else 'not rejected'} ({N.pv(p1)}). "
               f"Out of sample the MSPE ratio of the Fama regression to the random walk is {N.num(cw_res[k1][2], 3)} (Clark-West {N.pv(cw_res[k1][1])}). "
               + (f"Models that beat the random walk at 5% by Clark-West: {', '.join(beat)}." if beat else "No model beats the random walk at 5% by Clark-West.")
               + f" {sum(1 for r_ in rob if r_[3] is not None and r_[3] < 0.05)} of {len(rob)} robustness variations reject.")
    limits = ("The forward premium is the only fundamental here; monetary or Taylor-rule fundamentals may do better (Molodtsova and Papell 2009). Results depend on the window "
              "and the sample, and the evaluation period covers one exchange-rate regime. Clark-West p-values are approximate for rolling windows.")
    referee = [("Is the comparison against the right benchmark and with the right test?", "Stage 3 tree and the Clark-West column of Stage 7."),
               ("Is the result driven by the window size?", "Stage 6 rows for other windows and a recursive scheme."),
               ("Is predictability stable over time?", "Stage 5 rolling slope and CUSUM."),
               ("Is the gain economically meaningful (direction of change)?", "Stage 7 Pesaran-Timmermann column."),
               ("Why should the random walk be hard to beat?", "Stage 2 Engel-West persistence row.")]
    exhibits = [("Table 1", "Pre-tests and the Fama regression", "Stage 2"), ("Table 2", "In-sample estimates", "Stage 4"), ("Table 3", "Out-of-sample tests", "Stage 7"),
                ("Table 4", "Window robustness", "Stage 6"), ("Figure 1", "Rolling slope", "Stage 5 chart"), ("Figure 2", "Cumulative squared-error differences", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("fx_rw", spec, None)
    summary = [stat("Observations", T), stat("Forecasts", len(act)), stat("Fama slope", float(bF[1]), 3), stat("MSPE ratio (Fama / RW)", cw_res[k1][2], 4), stat("Clark-West p", cw_res[k1][1], 4)]
    notes = ["Nine stages: design, unit roots and the Fama regression, model tree, in-sample estimates, stability, window robustness, out-of-sample tests against the random walk, paper kit, reproducibility.",
             "References: Meese and Rogoff (1983), Journal of International Economics 14, 3-24; Clark and West (2007), Journal of Econometrics 138, 291-311; Engel and West (2005), "
             "Journal of Political Economy 113, 485-517; Giacomini and White (2006), Econometrica 74, 1545-1578; Rossi (2013), Journal of Economic Literature 51, 1063-1119; "
             "Rossi and Inoue (2012), Journal of Business and Economic Statistics 30, 432-453; Fama (1984), Journal of Monetary Economics 14, 319-338."]
    return result("fx_rw", f"Exchange-rate forecasting against the random walk: {sname}", T, summary, tabs, charts, notes)


# ==================================================================================================== 8 real-time data and revisions
def _rt_growth(L, kind):
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.log(L)
    g = np.full_like(L, np.nan)
    if kind == "yoy":
        g[4:] = 100 * (lg[4:] - lg[:-4])
    else:
        g[1:] = 400 * (lg[1:] - lg[:-1])
    return g


def _rt_releases(g, kmax):
    """first[t]: index of the first vintage with an observation for t; R[t, k-1]: the k-th release of t."""
    T, V = g.shape
    first = np.full(T, -1)
    R = np.full((T, kmax), np.nan)
    last = [int(np.flatnonzero(np.isfinite(g[:, v]))[-1]) if np.isfinite(g[:, v]).any() else -1 for v in range(V)]
    for t in range(T):
        idx = np.flatnonzero(np.isfinite(g[t]))
        # a true first release: t is the newest observation of the vintage in which it first appears (older
        # observations in the first vintage are already revised history)
        if len(idx) and last[idx[0]] == t:
            first[t] = idx[0]
            for k in range(kmax):
                if idx[0] + k < V:
                    R[t, k] = g[t, idx[0] + k]
    return first, R


def _rt_news_noise(rel, fin, L):
    """Mankiw-Shapiro regressions of the revision fin - rel on the release (news) and on the final value (noise)."""
    ok = np.isfinite(rel) & np.isfinite(fin)
    r, a, z = (fin - rel)[ok], rel[ok], fin[ok]
    n = len(r)
    b0, se0, _, _ = _hac_ols(r, np.ones((n, 1)), L)
    bN, _, _, VN = _hac_ols(r, np.column_stack([np.ones(n), a]), L)
    wN, pN = W.hac_wald(bN, VN, np.eye(2))
    bZ, seZ, _, VZ = _hac_ols(r, np.column_stack([np.ones(n), z]), L)
    wZ, pZ = W.hac_wald(bZ[1:], VZ[1:, 1:], np.eye(1))
    return dict(n=n, mean=float(b0[0]), se=float(se0[0]), t=float(b0[0] / se0[0]), p_mean=float(2 * stats.norm.sf(abs(b0[0] / se0[0]))),
                bN=bN, wN=float(wN), pN=float(pN), bZ=bZ, wZ=float(wZ), pZ=float(pZ),
                sd_rev=float(np.std(r, ddof=1)), var_ratio=float(np.var(a, ddof=1) / np.var(z, ddof=1)), mar=float(np.mean(np.abs(r))))


def realtime_rev(df, spec):
    tcol = need(spec, "time", "observation date column")
    check = [c for c in as_list(spec.get("vintages"))]
    from .core import check_columns
    if not check:
        check = [c for c in df.columns if c != tcol and pd.api.types.is_numeric_dtype(df[c])]
    check_columns(df, [tcol] + check)
    if len(check) < 16:
        raise OESError("Choose at least 16 vintage columns, oldest first (one column per vintage, one row per observation date).")
    d = df[[tcol] + check].copy()
    labels = d[tcol].astype(str).tolist()
    L = d[check].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    kind = "yoy" if str(spec.get("growth", "")).startswith("year") else "qoq"
    gname = "year-on-year growth, %" if kind == "yoy" else "annualized quarter-on-quarter growth, %"
    V = len(check)
    hfin = int_option(spec, "final", 12, 0, V - 4, "Release treated as final (0 = latest vintage)")
    p = int_option(spec, "lags", 2, 1, 8, "AR lags for the real-time forecasts")
    g = _rt_growth(L, kind)
    kmax = max(hfin, 16) if hfin else 16
    first, R = _rt_releases(g, min(kmax, V))
    latest = g[:, -1]
    fin = R[:, hfin - 1] if hfin else latest
    fin_lab = f"release {hfin}" if hfin else "latest vintage"
    fin_the = fin_lab if hfin else "the latest vintage"
    rel_k = [k for k in (1, 2, 3, 4, 8) if (not hfin or k < hfin)]
    ok1 = np.isfinite(R[:, 0]) & np.isfinite(fin)
    n1 = int(ok1.sum())
    if n1 < 30:
        raise OESError(f"Only {n1} observations have both a first release and a {fin_lab} value; at least 30 are needed. Lower the final release.")
    tabs, charts = [], []
    Lhac = max(hfin - 1, 4) if hfin else 4
    # ---------------------------------------------------------------- stage 1
    obs_rel = np.flatnonzero(first >= 0)
    # benchmark vintages: history at least 12 quarters old changes for more than half the observations
    bench = []
    for v in range(1, V):
        a, b = g[:, v - 1], g[:, v]
        old = np.isfinite(a) & np.isfinite(b)
        old[max(0, int(np.sum(np.isfinite(b))) - 12):] = False
        if old.sum() > 20 and np.mean(np.abs(a[old] - b[old]) > 0.05) > 0.5:
            bench.append(check[v])
    tabs.append(N.stage(1, N.design_table(
        "How large and how predictable are data revisions, and does using real-time data change the empirical result?",
        [("Data structure", f"a vintage triangle: {len(labels)} observation dates x {V} vintages ({check[0]} to {check[-1]})", "Each column is the data as published at one date; reading along a row follows one observation's revisions."),
         ("Observations with a first release in the sample", f"{len(obs_rel)} ({labels[obs_rel[0]]} to {labels[obs_rel[-1]]})", "Earlier observations exist only as revised history and enter Stage 7 as forecasting history."),
         ("Measure", gname, "Revisions are studied in growth rates: levels change with every rebasing."),
         ("'Final' value", f"{fin_lab}; {n1} observations have both a first release and a final value", "Final means the value after the main revisions; Stage 6 repeats with other choices."),
         ("Benchmark (comprehensive) revisions", f"{len(bench)} vintages rewrite most of the old history" + (f": {', '.join(bench[:6])}" + (" ..." if len(bench) > 6 else "") if bench else ""),
          "Benchmark revisions redefine the series; revisions across them are partly definitional, not news. Stage 6 shows results without the observations they affect.")],
        [(n1 < 60, f"Only {n1} observations with a final value: tests of revision properties have low power."),
         (len(bench) == 0, "No benchmark revision detected: check that the columns are ordered oldest to newest.")])))
    # ---------------------------------------------------------------- stage 2
    nn = {k: _rt_news_noise(R[:, k - 1], fin, max(Lhac - k + 1, 4)) for k in rel_k}
    pre = []
    for k in rel_k:
        r = nn[k]
        pre.append(N.vrow(f"Release {k}: mean revision = 0 (HAC t)", r["t"], r["p_mean"], "1.960", "biased" if r["p_mean"] < 0.05 else "unbiased",
                          f"Release {k} is biased by {N.num(r['mean'], 2)} points: bias-correct it." if r["p_mean"] < 0.05 else "No bias correction needed."))
        pre.append(N.vrow(f"Release {k}: news test (revision on release, constant and slope = 0)", r["wN"], r["pN"], f(stats.chi2.ppf(0.95, 2), 3),
                          "not news (revisions predictable)" if r["pN"] < 0.05 else "news (revisions unpredictable)",
                          "The release is not an efficient forecast of the final value: Stage 3 sends you to the filtered estimate." if r["pN"] < 0.05 else "The release is an efficient forecast: use it as published.", dist="chi2", df=2))
        pre.append(N.vrow(f"Release {k}: noise test (revision on final value, slope = 0)", r["wZ"], r["pZ"], f(stats.chi2.ppf(0.95, 1), 3),
                          "not pure noise" if r["pZ"] < 0.05 else "noise not rejected",
                          "Revisions add new information." if r["pZ"] < 0.05 else "The release looks like the final value plus noise: shrink it toward the mean.", dist="chi2", df=1))
    rev1 = (fin - R[:, 0])[ok1]
    from statsmodels.stats.diagnostic import acorr_ljungbox
    lb = acorr_ljungbox(rev1, lags=[4], return_df=True)
    pre.append(N.vrow("Ljung-Box on the first-to-final revision, 4 lags", float(lb["lb_stat"].iloc[0]), float(lb["lb_pvalue"].iloc[0]), f(stats.chi2.ppf(0.95, 4), 3),
                      "autocorrelated" if lb["lb_pvalue"].iloc[0] < 0.05 else "no autocorrelation",
                      f"Expected: revisions of neighbouring quarters share the same later vintages (overlap up to {Lhac} quarters), so every test uses HAC errors." if lb["lb_pvalue"].iloc[0] < 0.05 else "Nothing to change.", dist="chi2", df=4))
    tabs.append(N.stage(2, table("Revision statistics by release", ["Release", "Observations", "Mean revision", "Std. dev. of revision", "Mean absolute revision", "Var(release) / Var(final)"],
                                 [[f"Release {k}", nn[k]["n"], f(nn[k]["mean"], 3), f(nn[k]["sd_rev"], 3), f(nn[k]["mar"], 3), f(nn[k]["var_ratio"], 3)] for k in rel_k],
                                 f"Revision = {fin_the} minus the release. Under news the release varies less than the final value (ratio below 1); under noise it varies more (Mankiw and Shapiro 1986).")))
    tabs.append(N.stage(2, N.vtable("Pre-tests: bias, news and noise", pre,
                                    f"HAC (Newey-West) errors with a lag of {Lhac} minus the release number plus one, at least 4, because revisions of neighbouring quarters overlap.")))
    # ---------------------------------------------------------------- stage 3
    r1 = nn[1]
    news1, noise1, bias1 = r1["pN"] >= 0.05, r1["pZ"] >= 0.05, r1["p_mean"] < 0.05
    eff = next((k for k in rel_k if nn[k]["pN"] >= 0.05 and nn[k]["p_mean"] >= 0.05), None)
    if news1 and not noise1:
        choice, why = "as published", "news: the first release is an efficient forecast"
    elif not news1:
        choice, why = "filtered", "revisions are predictable from the first release"
    else:
        choice, why = "as published", "neither hypothesis is rejected: the tests have low power"
    if bias1 and choice == "as published":
        choice, why = "bias-corrected", "the first release is biased"
    tabs.append(N.stage(3, N.tree_table([
        ("Is the first release biased?", f"mean revision {N.num(r1['mean'], 2)}, {N.pv(r1['p_mean'])}", "yes" if bias1 else "no", "add the mean revision (estimated in real time)" if bias1 else "no correction"),
        ("Are revisions news?", f"news test {N.pv(r1['pN'])}", "yes" if news1 else "no", "the release is the best estimate available" if news1 else "a projection of the final value on the release improves on it"),
        ("Are revisions noise?", f"noise test {N.pv(r1['pZ'])}", "yes" if noise1 else "no", "shrink toward the mean (signal extraction)" if noise1 else "no shrinkage from noise"),
        ("Which release is efficient?", "first release with news not rejected and no bias", f"release {eff}" if eff else "none in the sample", "use it where timeliness allows"),
        ("Estimate of the final value used in Stage 4", why, choice, "compared with the raw first release, in sample and in real time")])))
    # ---------------------------------------------------------------- stage 4
    rows = []
    for k in rel_k:
        ok = np.isfinite(R[:, k - 1]) & np.isfinite(fin)
        X = np.column_stack([np.ones(ok.sum()), R[ok, k - 1]])
        b, se, e, Vb = _hac_ols(fin[ok], X, max(Lhac - k + 1, 4))
        w_, p_ = W.hac_wald(b - np.array([0, 1.0]), Vb, np.eye(2))
        r2 = 1 - np.var(e) / np.var(fin[ok])
        rows.append([f"Release {k}", int(ok.sum()), f(b[0], 3), f(se[0], 3), f(b[1], 3), f(se[1], 3), f(r2, 3), f(w_, 3), f(p_, 4)])
    tabs.append(N.stage(4, table(f"Mincer-Zarnowitz regressions of {fin_the} on each release", ["Release", "N", "Constant", "s.e.", "Slope", "s.e.", "R-squared", "Wald (0, 1)", "p-value"], rows,
                                 "An efficient, unbiased release has constant 0 and slope 1; a slope below 1 is the signature of noise (the release over-reacts).")))
    # real-time estimators of the final value, re-estimated with only the finals known at the time of the first release
    idx = np.flatnonzero(ok1)
    known_at = first + (hfin - 1 if hfin else 10 ** 6)  # vintage at which the final value becomes known
    prev = np.array([g[t - 1, first[t]] if t > 0 and first[t] >= 0 else np.nan for t in range(len(labels))])
    est = {"First release as published": [], "Bias-corrected": [], "Filtered (projection on the release)": [], "Filtered plus previous quarter": []}
    act = []
    for t in idx:
        if not hfin:
            break
        past = np.flatnonzero(ok1 & (known_at <= first[t]) & np.isfinite(prev))
        if len(past) < 20:
            continue
        a, z, pr = R[past, 0], fin[past], prev[past]
        x0 = R[t, 0]
        est["First release as published"].append(x0)
        est["Bias-corrected"].append(x0 + np.mean(z - a))
        b = np.linalg.lstsq(np.column_stack([np.ones(len(a)), a]), z, rcond=None)[0]
        est["Filtered (projection on the release)"].append(b[0] + b[1] * x0)
        b2 = np.linalg.lstsq(np.column_stack([np.ones(len(a)), a, pr]), z, rcond=None)[0]
        est["Filtered plus previous quarter"].append(b2[0] + b2[1] * x0 + b2[2] * prev[t])
        act.append(fin[t])
    act = np.array(act)
    est = {k: np.array(v) for k, v in est.items()}
    rt_rows = []
    if len(act) >= 10:
        base = est["First release as published"]
        for k, v in est.items():
            d_ = (act - base) ** 2 - (act - v) ** 2
            dm = d_.mean() / (np.std(d_, ddof=1) / np.sqrt(len(d_))) if k != "First release as published" and np.std(d_) > 0 else None
            rt_rows.append([k, f(np.sqrt(np.mean((act - v) ** 2)), 3), f(np.sqrt(np.mean((act - v) ** 2)) / np.sqrt(np.mean((act - base) ** 2)), 3),
                            f(dm, 3) if dm is not None else None, f(2 * stats.norm.sf(abs(dm)), 4) if dm is not None else None])
        tabs.append(N.stage(4, table(f"Real-time estimates of the final value ({len(act)} quarters; each estimator uses only finals known at the first release)",
                                     ["Estimator", "RMSE vs final", "Ratio to first release", "Diebold-Mariano (gain)", "p-value"], rt_rows,
                                     "A positive Diebold-Mariano statistic means the estimator beats the raw first release. Overlapping errors make the p-value approximate.")))
    best = min(rt_rows[1:], key=lambda r_: float(r_[1])) if len(rt_rows) > 1 else None
    # ---------------------------------------------------------------- stage 5
    ok = ok1
    X = np.column_stack([np.ones(ok.sum()), R[ok, 0]])
    b, se, e, _ = _hac_ols(fin[ok], X, Lhac)
    from statsmodels.stats.diagnostic import het_arch
    from statsmodels.stats.stattools import jarque_bera
    jb = jarque_bera(e)
    arch = het_arch(e, nlags=4)
    path, up, cross = W.cusum(rev1, np.ones((len(rev1), 1)))
    half = len(rev1) // 2
    tm = (rev1[:half].mean() - rev1[half:].mean()) / np.sqrt(rev1[:half].var(ddof=1) / half + rev1[half:].var(ddof=1) / (len(rev1) - half))
    big = idx[np.argsort(-np.abs(rev1))[:3]]
    tabs.append(N.stage(5, N.vtable("Diagnostics of the release-1 Mincer-Zarnowitz regression and of the revision process", [
        N.vrow("Jarque-Bera on the residuals", float(jb[0]), float(jb[1]), f(stats.chi2.ppf(0.95, 2), 3), "non-normal" if jb[1] < 0.05 else "normal",
               f"Large revisions dominate: the biggest are {', '.join(labels[t] for t in big)}; check them against benchmark revisions." if jb[1] < 0.05 else "Nothing to change.", dist="chi2", df=2),
        N.vrow("ARCH LM, 4 lags", float(arch[0]), float(arch[1]), f(stats.chi2.ppf(0.95, 4), 3), "heteroskedastic" if arch[1] < 0.05 else "homoskedastic",
               "Revision size varies over time (larger in recessions): HAC errors cover it." if arch[1] < 0.05 else "Nothing to change.", dist="chi2", df=4),
        N.vrow("CUSUM of the mean revision", float(np.max(np.abs(path) / up)), None, "1.000 (path / 5% bound)", "unstable" if cross else "stable",
               "The revision bias changed over time: report subsamples (Stage 6)." if cross else "No change in the revision mean."),
        N.vrow("Equal mean revision in the two halves (Welch t)", float(tm), float(2 * stats.norm.sf(abs(tm))), "1.960", "differs" if abs(tm) > 1.96 else "same",
               "Use the recent half to bias-correct." if abs(tm) > 1.96 else "A full-sample correction is fine.")])))
    # ---------------------------------------------------------------- stage 6
    rob = []
    for hh in sorted({4, 8, 12, 16} - {hfin}):
        if hh <= R.shape[1] or hh == 0:
            f_alt = R[:, hh - 1] if hh <= R.shape[1] else None
            if f_alt is None:
                continue
            r = _rt_news_noise(R[:, 0], f_alt, max(hh - 1, 4))
            if r["n"] >= 30:
                rob.append([f"Final = release {hh}", r["n"], f(r["mean"], 3), f(r["p_mean"], 4), f(r["pN"], 4), f(r["pZ"], 4)])
    if hfin:
        r = _rt_news_noise(R[:, 0], latest, 4)
        rob.append(["Final = latest vintage", r["n"], f(r["mean"], 3), f(r["p_mean"], 4), f(r["pN"], 4), f(r["pZ"], 4)])
    mid = idx[len(idx) // 2]
    for lab, m in (("First half of the sample", np.arange(len(labels)) < mid), ("Second half of the sample", np.arange(len(labels)) >= mid)):
        r = _rt_news_noise(np.where(m, R[:, 0], np.nan), fin, Lhac)
        rob.append([lab, r["n"], f(r["mean"], 3), f(r["p_mean"], 4), f(r["pN"], 4), f(r["pZ"], 4)])
    if bench:
        bpos = [check.index(c) for c in bench]
        span_end = first + (hfin - 1 if hfin else V)
        cross_b = np.array([any(first[t] < bp <= span_end[t] for bp in bpos) if first[t] >= 0 else True for t in range(len(labels))])
        r = _rt_news_noise(np.where(~cross_b, R[:, 0], np.nan), fin, Lhac)
        if r["n"] >= 15:
            rob.append(["Only revisions that cross no benchmark vintage", r["n"], f(r["mean"], 3), f(r["p_mean"], 4), f(r["pN"], 4), f(r["pZ"], 4)])
    q_out = np.nanpercentile(np.abs(fin - R[:, 0]), 95)
    r = _rt_news_noise(np.where(np.abs(fin - R[:, 0]) <= q_out, R[:, 0], np.nan), fin, Lhac)
    rob.append(["Drop the 5% largest revisions", r["n"], f(r["mean"], 3), f(r["p_mean"], 4), f(r["pN"], 4), f(r["pZ"], 4)])
    g_alt = _rt_growth(L, "qoq" if kind == "yoy" else "yoy")
    _, R_alt = _rt_releases(g_alt, R.shape[1])
    f_alt = R_alt[:, hfin - 1] if hfin else g_alt[:, -1]
    r = _rt_news_noise(R_alt[:, 0], f_alt, Lhac + (3 if kind == "qoq" else 0))
    rob.append(["Other growth measure (" + ("year-on-year" if kind == "qoq" else "quarter-on-quarter") + ")", r["n"], f(r["mean"], 3), f(r["p_mean"], 4), f(r["pN"], 4), f(r["pZ"], 4)])
    tabs.append(N.stage(6, table("Robustness of the release-1 tests", ["Variation", "N", "Mean revision", "Bias p", "News test p", "Noise test p"], rob,
                                 "Read across rows: a conclusion that flips with the definition of 'final' or with benchmark revisions is about definitions, not about news.")))
    # ---------------------------------------------------------------- stage 7: real-time versus latest-vintage forecasting
    fc = {"real-time data": [], "latest-vintage data": [], "mean of real-time data": []}
    tgt1, tgtF = [], []
    for v in range(8, V - 1):
        col = g[:, v]
        end = int(np.flatnonzero(np.isfinite(col))[-1])
        tq = end + 1
        if tq >= len(labels) or not np.isfinite(g[tq, v + 1]):
            continue
        for lab_, series in (("real-time data", col[:end + 1]), ("latest-vintage data", latest[:end + 1])):
            s = series[np.isfinite(series)]
            Y = s[p:]
            X = np.column_stack([np.ones(len(Y))] + [s[p - j:len(s) - j] for j in range(1, p + 1)])
            bb = np.linalg.lstsq(X, Y, rcond=None)[0]
            fc[lab_].append(bb[0] + bb[1:] @ s[::-1][:p])
            if lab_ == "real-time data":
                fc["mean of real-time data"].append(s.mean())
        tgt1.append(g[tq, v + 1])
        tgtF.append(fin[tq] if np.isfinite(fin[tq]) else np.nan)
    tgt1, tgtF = np.array(tgt1), np.array(tgtF)
    fc = {k: np.array(v) for k, v in fc.items()}
    frow = []
    for k, v in fc.items():
        okF = np.isfinite(tgtF)
        frow.append([f"AR({p}) on {k}" if k != "mean of real-time data" else "Historical mean (real-time data)", len(v),
                     f(np.sqrt(np.mean((tgt1 - v) ** 2)), 3), f(np.median(np.abs(tgt1 - v)), 3),
                     f(np.sqrt(np.mean((tgtF[okF] - v[okF]) ** 2)), 3) if okF.sum() > 5 else None])
    gap = float(np.sqrt(np.mean((tgt1 - fc["latest-vintage data"]) ** 2)) / np.sqrt(np.mean((tgt1 - fc["real-time data"]) ** 2)))
    tabs.append(N.stage(7, table(f"Does the data vintage matter? One-quarter-ahead AR({p}) forecasts made in each vintage", ["Forecast", "Forecasts", "RMSE vs first release", "Median absolute error vs first release", f"RMSE vs {fin_lab}"], frow,
                                 "Real-time forecasts use only the vintage available at the time; latest-vintage forecasts use today's revised history up to the same date, "
                                 "which a forecaster could not have had (Stark and Croushore 2002). A gap between the two rows is the error from ignoring revisions. "
                                 "A few extreme quarters can dominate the RMSE; the median absolute error is robust to them.")))
    # charts
    k_ = idx[np.argmax(np.abs(rev1))]
    path_ = g[k_, :]
    charts.append(chart(f"Revision path of {labels[k_]} (largest first-to-final revision) across vintages", check, [(f"{labels[k_]}", path_)], "vintage", gname))
    charts.append(chart(f"First release and {fin_lab}", [labels[t] for t in idx], [("first release", R[idx, 0]), (fin_lab, fin[idx])], "", gname))
    kk = [k for k in range(1, R.shape[1] + 1) if not hfin or k < hfin]
    charts.append(chart(f"Mean absolute revision to {fin_the}, by release", [str(k) for k in kk],
                        [("mean absolute revision", [float(np.nanmean(np.abs(fin - R[:, k - 1]))) for k in kk])], "release", "points"))
    # ---------------------------------------------------------------- stage 8
    method = (f"We study revisions to {gname.split(',')[0]} using a vintage triangle of {V} vintages ({check[0]} to {check[-1]}). For each observation we take the k-th release "
              f"and treat {fin_the} as the final value. Following Mankiw and Shapiro (1986) we test whether revisions are news (uncorrelated with the release) or noise "
              "(uncorrelated with the final value), with Newey-West errors that allow for the overlap of revisions. We then compare real-time estimators of the final value, "
              "each estimated only with data available at the time, and measure how much the vintage matters for forecasting by comparing AR forecasts made with real-time "
              "and with latest-vintage data (Croushore and Stark 2001).")
    results = (f"The mean revision from the first release to {fin_the} is {N.num(r1['mean'], 2)} points ({N.pv(r1['p_mean'])}); its mean absolute size is {N.num(r1['mar'], 2)} points. "
               f"The news hypothesis is {'not rejected' if news1 else 'rejected'} ({N.pv(r1['pN'])}) and the noise hypothesis is {'not rejected' if noise1 else 'rejected'} ({N.pv(r1['pZ'])}). "
               + ((f"In real time the best estimator, {best[0].lower()}, has an RMSE ratio of {best[2]} to the raw first release. " if float(best[2]) < 1 else
                   f"In real time no estimator beats the raw first release (the best RMSE ratio is {best[2]}): the in-sample predictability does not survive real-time estimation. ") if best else "")
               + f"Forecasts based on latest-vintage data have an RMSE {N.num(gap, 3)} times that of real-time forecasts when both are scored against the first release.")
    limits = ("The final value is itself revised again at later benchmark revisions, and benchmark revisions change definitions; the tests have low power with a few dozen "
              "observations and overlapping revisions. Vintages are assumed to be one per period, oldest first. A full state-space model of revisions (Jacobs and van Norden 2011) "
              "would separate news and noise jointly; this workflow tests them one at a time.")
    referee = [("Are your results robust to using real-time rather than revised data?", "Stage 7 real-time versus latest-vintage forecasts."),
               ("Are revisions news or noise?", "Stage 2 news and noise tests and the variance ratio."),
               ("Is the conclusion an artefact of benchmark revisions?", "Stage 6 row with only revisions that cross no benchmark vintage."),
               ("Does the definition of 'final' matter?", "Stage 6 rows for releases 4, 8, 16 and the latest vintage."),
               ("Could the first release be improved in real time?", "Stage 4 real-time estimators with Diebold-Mariano tests.")]
    exhibits = [("Table 1", "Revision statistics by release", "Stage 2"), ("Table 2", "News and noise tests", "Stage 2"), ("Table 3", "Mincer-Zarnowitz regressions", "Stage 4"),
                ("Table 4", "Real-time estimators of the final value", "Stage 4"), ("Table 5", "Robustness", "Stage 6"), ("Table 6", "Real-time versus latest-vintage forecasts", "Stage 7"),
                ("Figure 1", "First release and final value", "Stage 7 chart"), ("Figure 2", "Revision path of one quarter", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("realtime_rev", spec, None)
    summary = [stat("Vintages", V), stat("Observations with a final value", n1), stat("Mean revision (release 1)", r1["mean"], 3),
               stat("News test p", r1["pN"], 4), stat("Noise test p", r1["pZ"], 4), stat("RMSE ratio latest / real-time", gap, 3)]
    notes = ["Nine stages: vintage design, bias, news and noise tests, choice of estimate, Mincer-Zarnowitz and real-time estimators, diagnostics, robustness to the final value and benchmark revisions, real-time forecasting, paper kit, reproducibility.",
             "References: Mankiw and Shapiro (1986), Survey of Current Business 66(5), 20-25; Croushore and Stark (2001), Journal of Econometrics 105, 111-130; Stark and Croushore (2002), "
             "Journal of Macroeconomics 24, 507-531; Croushore (2011), Journal of Economic Literature 49, 72-100; Aruoba (2008), Journal of Money, Credit and Banking 40, 319-340; "
             "Jacobs and van Norden (2011), Journal of Econometrics 161, 101-109."]
    return result("realtime_rev", f"Real-time data and revisions: {V} vintages", len(labels), summary, tabs, charts, notes)
