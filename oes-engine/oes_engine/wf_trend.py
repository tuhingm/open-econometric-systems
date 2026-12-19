"""Paper workflows for trends, cycles and nowcasting: dynamic factor nowcasting, MIDAS regression, the natural rate of
interest (Holston, Laubach and Williams), trend inflation with stochastic volatility (Stock and Watson), the
Beveridge-Nelson filter (Kamber, Morley and Wong) and the Markov-switching dynamic factor model. Each workflow runs
pre-tests, specification, estimation, diagnostics and robustness checks on one dataset (see wf_core.py)."""
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from .core import OESError, as_list, chart, distinct, f, int_option, need, result, stat, table, test_row, tests_table
from .diagnostics import resid_tests
from .timeseries import _series_frame
from . import wf_core as W


def _frame_keep_na(df, spec, cols):
    """Data frame sorted by time with the columns as numbers, keeping missing values (mixed-frequency data)."""
    from .core import check_columns, time_order
    tcol = spec.get("time")
    if not tcol:
        raise OESError("Give the time (date) column.")
    check_columns(df, [tcol] + list(cols))
    d = time_order(df, tcol).reset_index(drop=True)
    out = pd.DataFrame({c: pd.to_numeric(d[c], errors="coerce") for c in cols})
    return out, d[tcol].astype(str).tolist()


def _monthly_complete(d, labels):
    """Put monthly data on a complete calendar: months absent from the file become rows of missing values, so that
    row positions are months (the MIDAS lags and the factor model's aggregation count months by position)."""
    idx = _monthly_index(labels)
    if idx.has_duplicates:
        raise OESError("The time column has repeated months.")
    full = pd.period_range(idx.min(), idx.max(), freq="M")
    if len(full) == len(idx):
        return d, labels
    out = d.copy()
    out.index = idx
    out = out.reindex(full).reset_index(drop=True)
    return out, [str(p) for p in full]


def _monthly_index(labels):
    try:
        return pd.PeriodIndex(pd.to_datetime(pd.Series(labels)), freq="M")
    except Exception:
        raise OESError("The time column must hold monthly dates such as 2019-12.")


# ================================================================================================ dynamic factor nowcasting
def _dfmq(mon, qq, k, p, ar1, maxiter=200):
    from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = DynamicFactorMQ(mon, endog_quarterly=qq, factors=k, factor_orders=p, idiosyncratic_ar1=ar1, standardize=True)
        res = mod.fit(disp=False, maxiter=maxiter)
    return mod, res


def _smoothed_target(mod, res):
    """Smoothed value of the quarterly target at every month (in its own units)."""
    sf = res.smoother_results.smoothed_forecasts[-1]
    return sf * float(np.asarray(mod._endog_std)[-1]) + float(np.asarray(mod._endog_mean)[-1])


def _quarter_rows(idx):
    """Positions of quarter-end months."""
    return [i for i, pdx in enumerate(idx) if pdx.month % 3 == 0]


def dfm_nowcast(df, spec):
    mcols = as_list(need(spec, "monthly", "monthly indicators"))
    target = need(spec, "quarterly", "quarterly target (values in the last month of each quarter)")
    distinct(mcols, [target])
    if len(mcols) < 3:
        raise OESError("A dynamic factor nowcast needs at least three monthly indicators.")
    d, labels = _frame_keep_na(df, spec, mcols + [target])
    d, labels = _monthly_complete(d, labels)
    idx = _monthly_index(labels)
    if len(d) < 120:
        raise OESError("A dynamic factor nowcast needs at least ten years of monthly data.")
    mon = d[mcols].set_axis(idx)
    qobs = d[target].set_axis(idx)
    qq = qobs.dropna().to_frame(target)
    qq.index = qq.index.asfreq("Q")
    if (qq.index.to_timestamp(how="end").month % 3 != 0).any() or len(qq) < 30:
        raise OESError("The quarterly target must sit in the last month of each quarter and have at least 30 observations.")
    p = int_option(spec, "factor_lags", 2, 1, 6, "Factor autoregressive order")
    ar1 = (spec.get("idio_ar", "yes") or "yes") == "yes"
    nev = int_option(spec, "eval_quarters", 20, 4, 80, "Quarters in the out-of-sample evaluation")
    news_m = int_option(spec, "news_months", 1, 1, 3, "Months of new data in the news decomposition")
    tabs, charts = [], []
    tabs.append(W.step(1, W.descriptives(d, mcols + [target], labels)))
    ur_rows, orders = [], {}
    for v in mcols + [target]:
        x = d[v].dropna().to_numpy(float)
        r_, o = W.integration_order(x)
        ur_rows.append([v] + r_)
        orders[v] = o
    tabs.append(W.step(1, table("Unit-root tests", ["Variable", "ADF level, constant: p", "ADF level, trend: p", "PP level: p", "KPSS level: p", "ADF first difference: p", "Order of integration"],
                                ur_rows, "The factor model needs stationary inputs: growth rates, changes or spreads. The target is tested on its quarterly observations.")))
    bal = mon.dropna()
    kmax = max(1, min(3, len(mcols) // 2))
    bn_tab, kbn = W.bai_ng(bal.to_numpy(float), kmax)
    tabs.append(W.step(2, bn_tab))
    k = int_option(spec, "factors", kbn, 1, 4, "Number of factors") if spec.get("factors") not in (None, "", "auto") else kbn
    mod, res = _dfmq(mon, qq, k, p, ar1)
    # loadings
    par = res.params
    lrows = []
    for v in mcols + [target]:
        lrows.append([v] + [f(float(par.get(f"loading.{j}->{v}", np.nan)), 4) for j in range(k)])
    tabs.append(W.step(3, table("Factor loadings (standardised data)", ["Variable"] + [f"Factor {j + 1}" for j in range(k)], lrows,
                                f"Dynamic factor model with {k} factor(s) following a VAR({p}){', AR(1) idiosyncratic errors' if ar1 else ''}, estimated by EM (Banbura and Modugno 2014; at most 200 iterations). "
                                "The quarterly target loads on the monthly factor through the Mariano-Murasawa (2003) aggregation of monthly growth rates.")))
    fac = res.factors.smoothed
    charts.append(chart("Estimated factor(s)", labels, [(f"factor {j + 1}", fac.iloc[:, j].to_numpy(float)) for j in range(k)], "", "standardised"))
    smooth = _smoothed_target(mod, res)
    qe = _quarter_rows(idx)
    obs = qobs.to_numpy(float)
    charts.append(chart(f"{target}: data and model estimate", [labels[i] for i in qe], [("data", obs[qe]), ("smoothed estimate", smooth[qe])], "", target))
    # nowcast of the latest quarter without a target value
    miss = [i for i in qe if np.isnan(obs[i])]
    rows_now = []
    last_q = miss[-1] if miss else qe[-1]
    rows_now.append([labels[last_q], f(smooth[last_q], 4), "nowcast (target not yet observed)" if miss else "in-sample estimate"])
    tabs.append(W.step(3, table(f"Nowcast of {target}", ["Quarter (last month)", "Estimate", "Status"], rows_now,
                                "The nowcast uses every monthly observation up to the end of the sample.")))
    # news decomposition: what the last months of data changed
    try:
        mon_prev = mon.copy()
        mon_prev.iloc[-news_m:] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_prev = res.apply(mon_prev, endog_quarterly=qq)
            nw = res.news(r_prev, impact_date=str(idx[last_q]), impacted_variable=target, comparison_type="previous")
        det = nw.details_by_impact.reset_index()
        g = det.groupby("updated variable")["impact"].sum()
        prev_v = float(nw.prev_impacted_forecasts[target].iloc[0])
        post_v = float(nw.post_impacted_forecasts[target].iloc[0])
        nrows = [["Nowcast before the new data", f(prev_v, 4), None]]
        for v in mcols:
            if v in g.index:
                nrows.append([f"News in {v}", f(float(g[v]), 4), f"{len(det[det['updated variable'] == v])} release(s)"])
        nrows.append(["Nowcast after the new data", f(post_v, 4), f"revision {f(post_v - prev_v, 4)}"])
        tabs.append(W.step(3, table(f"News decomposition of the {target} nowcast", ["Item", "Value", "Detail"], nrows,
                                    f"The last {news_m} month(s) of monthly data are treated as new releases; each line is the revision caused by the surprise "
                                    "in that indicator (news times weight; Banbura and Modugno 2014). The impacts add up to the revision.")))
    except Exception:
        pass
    # out-of-sample evaluation with the full-sample parameters (pseudo real time)
    evq = [i for i in qe if not np.isnan(obs[i])][-nev:]
    nowc, ar_fc, mean_fc, act = [], [], [], []
    qvals = qq[target].to_numpy(float)
    qpos = {i: j for j, i in enumerate([i for i in qe if not np.isnan(obs[i])])}
    for i in evq:
        mv = mon.copy()
        mv.iloc[i + 1:] = np.nan
        qv = qq.copy()
        j = qpos[i]
        qv.iloc[j:] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rv = res.apply(mv, endog_quarterly=qv)
        sv = _smoothed_target(mod, rv)
        nowc.append(sv[i])
        hist = qvals[:j]
        X = np.column_stack([np.ones(len(hist) - 1), hist[:-1]])
        b = np.linalg.lstsq(X, hist[1:], rcond=None)[0]
        ar_fc.append(b[0] + b[1] * hist[-1])
        mean_fc.append(hist.mean())
        act.append(obs[i])
    tabs.append(W.step(4, W.forecast_table(act, {"Dynamic factor nowcast": nowc, "AR(1) of the target": ar_fc, "Historical mean": mean_fc},
                                           f"Pseudo out-of-sample nowcasts of {target} for the last {len(evq)} quarters",
                                           "End-of-quarter nowcasts: monthly data up to the last month of the quarter, the target only up to the previous quarter. "
                                           "Parameters are the full-sample estimates (a pseudo real-time evaluation of the filter, not of parameter estimation); data are the final vintage.")))
    charts.append(chart(f"Pseudo out-of-sample nowcasts of {target}", [labels[i] for i in evq], [("actual", act), ("factor nowcast", nowc), ("AR(1)", ar_fc)], "", target))
    err = np.array(act) - np.array(nowc)
    from statsmodels.stats.diagnostic import acorr_ljungbox
    lb = acorr_ljungbox(err, lags=[min(4, len(err) // 3)], return_df=True)
    dg = [test_row("Ljung-Box on the nowcast errors", float(lb["lb_stat"].iloc[0]), float(lb["lb_pvalue"].iloc[0]), "H0: errors are not autocorrelated"),
          test_row("Mean nowcast error (t test)", float(err.mean() / (err.std(ddof=1) / np.sqrt(len(err)))), float(2 * stats.t.sf(abs(err.mean() / (err.std(ddof=1) / np.sqrt(len(err)))), len(err) - 1)),
                   f"mean error {f(err.mean(), 3)}; H0: unbiased nowcasts", dist="t", df=len(err) - 1),
          ["Log likelihood", f(res.llf, 3), None, f"{res.nobs} months"]]
    tabs.append(W.step(4, tests_table(dg, "Nowcast error diagnostics")))
    # robustness: number of factors, factor lags, idiosyncratic dynamics
    rob = []
    for kk, pp, aa, lab in ((k, p, ar1, "Baseline"), (max(1, k - 1), p, ar1, f"{max(1, k - 1)} factor(s)"), (min(4, k + 1), p, ar1, f"{min(4, k + 1)} factors"),
                            (k, 1 if p > 1 else 2, ar1, f"Factor VAR({1 if p > 1 else 2})")):
        if lab != "Baseline" and (kk, pp, aa) == (k, p, ar1):
            continue
        try:
            m2, r2 = (mod, res) if lab == "Baseline" else _dfmq(mon, qq, kk, pp, aa, maxiter=100)
            ncs = []
            for i in evq:
                mv = mon.copy(); mv.iloc[i + 1:] = np.nan
                qv = qq.copy(); qv.iloc[qpos[i]:] = np.nan
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ncs.append(_smoothed_target(m2, r2.apply(mv, endog_quarterly=qv))[i])
            e2 = np.array(act) - np.array(ncs)
            rob.append([lab, f(float(np.sqrt(np.mean(e2 ** 2))), 4), f(float(_smoothed_target(m2, r2)[last_q]), 4), f(r2.llf, 2)])
        except Exception:
            continue
    tabs.append(W.step(5, table("Alternative specifications", ["Specification", "Out-of-sample RMSE", f"Nowcast for {labels[last_q]}", "Log likelihood"], rob,
                                "Same evaluation quarters as step 4; the alternative models are estimated with at most 100 EM iterations.")))
    rm = float(np.sqrt(np.mean(err ** 2)))
    summary = [stat("Months", len(d)), stat("Monthly indicators", len(mcols)), stat("Factors", k), stat("Factor lags", p),
               stat(f"Nowcast for {labels[last_q]}", float(smooth[last_q]), 3), stat("Out-of-sample RMSE", rm, 3)]
    notes = ["Workflow: unit-root pre-tests, the number of factors by Bai and Ng, a mixed-frequency dynamic factor model estimated by EM, the nowcast and its news decomposition, "
             "a pseudo out-of-sample comparison with an AR(1) and the historical mean, and robustness to the number of factors and the dynamics.",
             "Missing values are handled by the Kalman filter, so indicators may start late or end early (ragged edge)."]
    return result("dfm_nowcast", f"Dynamic factor nowcasting workflow: {target}", len(d), summary, tabs, charts, notes)


# ================================================================================================ MIDAS regression
SCHEMES = {"expalmon": "exponential Almon", "beta": "beta", "umidas": "unrestricted (U-MIDAS)", "flat": "flat (quarterly average)"}


def _cap(s):
    return s[:1].upper() + s[1:]


def midas_weights(theta, K, scheme):
    k = np.arange(K, dtype=float)
    if scheme == "expalmon":
        z = theta[0] * k + theta[1] * k ** 2
        z = z - z.max()
        w = np.exp(z)
    elif scheme == "beta":
        eps = 1e-6
        x = eps + (1 - 2 * eps) * k / max(K - 1, 1)
        a, b = np.exp(theta[0]), np.exp(theta[1])        # positive shape parameters
        w = np.exp((a - 1) * np.log(x) + (b - 1) * np.log(1 - x))
    elif scheme == "flat":
        w = np.ones(K)
    else:
        raise ValueError(scheme)
    s = w.sum()
    return w / s if s > 0 and np.isfinite(s) else np.ones(K) / K


def _midas_design(d, y, x, K, ylags):
    """Quarterly regression sample: rows are quarter-end months with y observed; Xh holds x at months i, i-1, ...,
    i-K+1 (most recent first); Ylag holds y in the previous ylags quarters."""
    yv = d[y].to_numpy(float)
    xv = d[x].to_numpy(float)
    q = np.where(~np.isnan(yv))[0]
    rows, Xh, Yl, yy = [], [], [], []
    for j, i in enumerate(q):
        if i - K + 1 < 0 or i - 3 * ylags < 0:
            continue
        hx = xv[i - K + 1:i + 1][::-1]
        lags = [yv[i - 3 * l] for l in range(1, ylags + 1)]          # the target in the previous calendar quarters
        if np.isnan(hx).any() or np.isnan(lags).any():
            continue
        rows.append(i)
        Xh.append(hx)
        Yl.append(lags)
        yy.append(yv[i])
    return np.array(rows), np.array(yy), np.array(Xh), np.array(Yl).reshape(len(yy), ylags)


def _midas_fit(yy, Xh, Yl, scheme, starts=None):
    """NLS by profiling: for given weight parameters the rest is OLS. Returns theta, the coefficient vector
    (constant, AR lags, beta or the U-MIDAS coefficients), SSR and fitted values."""
    from scipy.optimize import minimize
    n, K = Xh.shape
    W0 = np.column_stack([np.ones(n), Yl])
    if scheme == "umidas":
        X = np.column_stack([W0, Xh])
        b = np.linalg.lstsq(X, yy, rcond=None)[0]
        e = yy - X @ b
        return np.array([]), b, float(e @ e), X @ b
    if scheme == "flat":
        X = np.column_stack([W0, Xh @ midas_weights(None, K, "flat")])
        b = np.linalg.lstsq(X, yy, rcond=None)[0]
        e = yy - X @ b
        return np.array([]), b, float(e @ e), X @ b

    def ssr(th):
        X = np.column_stack([W0, Xh @ midas_weights(th, K, scheme)])
        b = np.linalg.lstsq(X, yy, rcond=None)[0]
        e = yy - X @ b
        return float(e @ e)
    starts = starts or ([(0.0, 0.0), (-0.1, 0.0), (0.1, -0.01), (-0.5, 0.01)] if scheme == "expalmon" else [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (-0.5, 1.5)])
    best = None
    for s0 in starts:
        r = minimize(ssr, np.array(s0, float), method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-9, maxiter=2000))
        if best is None or r.fun < best.fun:
            best = r
    th = best.x
    X = np.column_stack([W0, Xh @ midas_weights(th, K, scheme)])
    b = np.linalg.lstsq(X, yy, rcond=None)[0]
    return th, b, best.fun, X @ b


def _midas_cov(yy, Xh, Yl, scheme, th, b, L=4):
    """HAC (Newey-West) covariance of the full parameter vector (constant, AR lags, beta, theta) from the numerical
    Jacobian of the regression function."""
    n, K = Xh.shape
    W0 = np.column_stack([np.ones(n), Yl])
    par = np.concatenate([b, th])
    nb = len(b)

    def fun(pv):
        w = midas_weights(pv[nb:], K, scheme)
        return W0 @ pv[:nb - 1] + pv[nb - 1] * (Xh @ w)
    e = yy - fun(par)
    J = np.empty((n, len(par)))
    for j in range(len(par)):
        h = 1e-6 * max(1.0, abs(par[j]))
        pp, pm = par.copy(), par.copy()
        pp[j] += h; pm[j] -= h
        J[:, j] = (fun(pp) - fun(pm)) / (2 * h)
    A = np.linalg.pinv(J.T @ J)
    S = J * e[:, None]
    M = S.T @ S
    for l in range(1, L + 1):
        G = S[l:].T @ S[:-l]
        M += (1 - l / (L + 1)) * (G + G.T)
    return par, A @ M @ A, e


def _ic(ssr, n, k):
    return n * np.log(ssr / n) + 2 * k, n * np.log(ssr / n) + k * np.log(n)


def midas(df, spec):
    y = need(spec, "y", "low-frequency (quarterly) target")
    x = need(spec, "x", "high-frequency (monthly) predictor")
    distinct([y], [x])
    scheme = spec.get("weights", "expalmon") or "expalmon"
    if scheme not in ("expalmon", "beta"):
        raise OESError("The weighting scheme must be expalmon or beta (U-MIDAS and flat weights are reported for comparison).")
    ylags = int_option(spec, "ylags", 1, 0, 4, "Autoregressive lags of the target")
    d, labels = _frame_keep_na(df, spec, [y, x])
    d, labels = _monthly_complete(d, labels)
    kgrid = [k_ for k_ in (3, 6, 9, 12, 15, 18, 24) if k_ <= int_option(spec, "max_k", 18, 3, 36, "Largest number of monthly lags")]
    tabs, charts = [], []
    # step 1: pre-tests on each frequency
    yq = d[y].dropna().to_numpy(float)
    xm = d[x].dropna().to_numpy(float)
    rows = []
    for nm, v, fr in ((y, yq, "quarterly"), (x, xm, "monthly")):
        r_, o = W.integration_order(v)
        rows.append([nm, fr, len(v)] + r_)
    tabs.append(W.step(1, table("Unit-root tests at each variable's own frequency", ["Variable", "Frequency", "Obs.", "ADF level, constant: p", "ADF level, trend: p", "PP level: p",
                                                                                 "KPSS level: p", "ADF first difference: p", "Order of integration"], rows,
                                "MIDAS regressions need stationary variables: growth rates or changes.")))
    tabs.append(W.step(1, W.descriptives(pd.DataFrame({y: pd.Series(yq), x: pd.Series(xm)}), [y, x])))
    # step 2: number of high-frequency lags (common sample of the largest K) and the weighting scheme
    Kmax = max(kgrid)
    rws, yy0, Xh0, Yl0 = _midas_design(d, y, x, Kmax, ylags)
    if len(yy0) < 30:
        raise OESError("Too few quarters with the target and the monthly lags observed.")
    krows, best = [], None
    for K in kgrid:
        th, b, ss, _ = _midas_fit(yy0, Xh0[:, :K], Yl0, scheme)
        a_, bic = _ic(ss, len(yy0), 1 + ylags + 1 + 2)
        krows.append([K, f(ss, 4), f(a_, 3), f(bic, 3)])
        if best is None or bic < best[1]:
            best = (K, bic)
    Kc = best[0]
    K = int_option(spec, "k", Kc, 2, 36, "Monthly lags") if spec.get("k") not in (None, "", "auto") else Kc
    tabs.append(W.step(2, table("Number of monthly lags", ["Monthly lags K", "SSR", "AIC", "BIC"], krows,
                                f"{_cap(SCHEMES[scheme])} weights, common sample of {len(yy0)} quarters. BIC chooses K = {Kc}; used: {K}.")))
    rws, yy, Xh, Yl = _midas_design(d, y, x, K, ylags)
    n = len(yy)
    fits = {}
    srows = []
    for sc in ("expalmon", "beta", "umidas", "flat"):
        th, b, ss, fv = _midas_fit(yy, Xh, Yl, sc)
        npar = len(b) + len(th)
        a_, bic = _ic(ss, n, npar)
        fits[sc] = (th, b, ss, fv, npar)
        srows.append([SCHEMES[sc], npar, f(ss, 4), f(1 - ss / ((yy - yy.mean()) ** 2).sum(), 4), f(a_, 3), f(bic, 3)])
    tabs.append(W.step(2, table("Weighting schemes", ["Scheme", "Parameters", "SSR", "R-squared", "AIC", "BIC"], srows,
                                f"{K} monthly lags of {x} and {ylags} lag(s) of {y}. U-MIDAS estimates one coefficient per monthly lag by OLS (Foroni, Marcellino and Schumacher 2015); "
                                "flat weights are the regression on the quarterly average.")))
    # restriction test against U-MIDAS
    th, b, ss, fv, npar = fits[scheme]
    ssu, nu = fits["umidas"][2], fits["umidas"][4]
    q = nu - npar
    Fr = ((ss - ssu) / q) / (ssu / (n - nu)) if q > 0 else np.nan
    pr = stats.f.sf(Fr, q, n - nu) if q > 0 else np.nan
    rest = [test_row(f"{_cap(SCHEMES[scheme])} weights against U-MIDAS (F)", Fr, pr, f"F({q}, {n - nu}); H0: the parametric weights fit as well as unrestricted lags", dist="F", df=(q, n - nu))]
    ssf = fits["flat"][2]
    qf = npar - fits["flat"][4]
    Ff = ((ssf - ss) / qf) / (ss / (n - npar))
    rest.append(test_row("Flat weights against the estimated weights (F)", Ff, stats.f.sf(Ff, qf, n - npar),
                         f"F({qf}, {n - npar}); H0: equal weights are enough (time aggregation loses nothing)", dist="F", df=(qf, n - npar)))
    tabs.append(W.step(2, tests_table(rest, "Tests of the weighting restrictions"), "Specification"))
    # step 3: estimates
    par, V, e = _midas_cov(yy, Xh, Yl, scheme, th, b)
    names = ["constant"] + [f"{y} lag {l}" for l in range(1, ylags + 1)] + [f"{x} (beta, total effect)"] + (["theta1", "theta2"] if scheme == "expalmon" else ["log a", "log b"])
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    from .core import coef_table
    tabs.append(W.step(3, coef_table(names, par, se, f"MIDAS regression of {y} on {x} ({SCHEMES[scheme]} weights, K = {K})", dist="z",
                                     note=f"Nonlinear least squares by profiling the weight parameters; Newey-West (4 lags) standard errors from the numerical Jacobian. {n} quarters.")))
    w = midas_weights(th, K, scheme)
    wu = fits["umidas"][1][1 + ylags:]
    tabs.append(W.step(3, table("Lag weights of the monthly predictor", ["Months back", "Weight", "Weighted coefficient (beta x weight)", "U-MIDAS coefficient"],
                                [[k_, f(w[k_], 4), f(par[ylags + 1] * w[k_], 4), f(wu[k_], 4)] for k_ in range(K)],
                                "Month 0 is the last month of the quarter. The weights sum to one, so beta is the total effect of a sustained one-unit change in the predictor.")))
    charts.append(chart(f"MIDAS lag weights on {x}", list(range(K)), [(f"{SCHEMES[scheme]} (beta x weight)", par[ylags + 1] * w), ("U-MIDAS", wu)], "months back", "coefficient", kind="bar"))
    charts.append(chart(f"{y}: data and MIDAS fit", [labels[i] for i in rws], [("data", yy), ("fit", fv)], "", y))
    # step 4: diagnostics
    tabs.append(W.step(4, resid_tests(e[:, None], [y], lags=min(8, n // 5), title="Residual diagnostics")))
    # step 5: out-of-sample nowcasts (expanding window)
    start = max(int(0.6 * n), 25)
    act, fm, far, ffl, fu = [], [], [], [], []
    th_prev = None
    for t in range(start, n):
        # only data up to t: the default starts plus the previous window's estimate (never the full-sample estimate)
        st = None if th_prev is None else [(0.0, 0.0), tuple(th_prev)]
        thc, bc, _, _ = _midas_fit(yy[:t], Xh[:t], Yl[:t], scheme, starts=st)
        th_prev = thc
        W0n = np.concatenate([[1.0], Yl[t]])
        fm.append(float(np.concatenate([W0n, [Xh[t] @ midas_weights(thc, K, scheme)]]) @ bc))
        _, bu, _, _ = _midas_fit(yy[:t], Xh[:t], Yl[:t], "umidas")
        fu.append(float(np.concatenate([W0n, Xh[t]]) @ bu))
        _, bf, _, _ = _midas_fit(yy[:t], Xh[:t], Yl[:t], "flat")
        ffl.append(float(np.concatenate([W0n, [Xh[t].mean()]]) @ bf))
        if ylags:
            Xa = np.column_stack([np.ones(t), Yl[:t]])
            ba = np.linalg.lstsq(Xa, yy[:t], rcond=None)[0]
            far.append(float(W0n @ ba))
        else:
            far.append(float(yy[:t].mean()))
        act.append(yy[t])
    tabs.append(W.step(5, W.forecast_table(act, {f"MIDAS ({SCHEMES[scheme]})": fm, "U-MIDAS": fu, "Flat weights": ffl, f"AR({ylags}) without {x}" if ylags else "Mean": far},
                                           f"Out-of-sample nowcasts of {y} over the last {n - start} quarters",
                                           f"Expanding window from quarter {start + 1}; each nowcast uses the monthly predictor up to the last month of the quarter.")))
    charts.append(chart(f"Out-of-sample nowcasts of {y}", [labels[i] for i in rws[start:]], [("actual", act), ("MIDAS", fm), ("AR", far)], "", y))
    rk = []
    for K2 in sorted({max(3, K // 2), K + 3, 2 * K} - {K}):
        if K2 > Kmax + 12:
            continue
        r2, y2, X2, L2 = _midas_design(d, y, x, K2, ylags)
        if len(y2) < 30:
            continue
        th2, b2, ss2, _ = _midas_fit(y2, X2, L2, scheme)
        rk.append([f"K = {K2}", len(y2), f(b2[ylags + 1], 4), f(1 - ss2 / ((y2 - y2.mean()) ** 2).sum(), 4)])
    th3, b3, ss3, _ = _midas_fit(yy, Xh, Yl, "beta" if scheme == "expalmon" else "expalmon")
    rk.append([f"{_cap(SCHEMES['beta' if scheme == 'expalmon' else 'expalmon'])} weights", n, f(b3[ylags + 1], 4), f(1 - ss3 / ((yy - yy.mean()) ** 2).sum(), 4)])
    tabs.append(W.step(5, table("Total effect of the predictor under alternative lag lengths and weights", ["Specification", "Quarters", "beta (total effect)", "R-squared"], rk)))
    summary = [stat("Quarters", n), stat("Monthly lags", K), stat("Weights", SCHEMES[scheme]), stat("Total effect (beta)", par[ylags + 1], 4),
               stat("R-squared", 1 - ss / ((yy - yy.mean()) ** 2).sum(), 4)]
    notes = ["Workflow: unit-root pre-tests at each frequency, the number of monthly lags by BIC, a comparison of weighting schemes and F tests of the weight restrictions, "
             "NLS estimates with HAC standard errors and the lag weights, residual diagnostics, and an out-of-sample comparison with U-MIDAS, flat weights and an AR benchmark.",
             "MIDAS (Ghysels, Santa-Clara and Valkanov 2004; Andreou, Ghysels and Kourtellos 2010) lets a quarterly variable depend on many monthly lags through a few weight parameters."]
    return result("midas", f"MIDAS regression workflow: {y} on {x}", n, summary, tabs, charts, notes)


# ================================================================================================ natural rate of interest (Holston, Laubach and Williams)
def _hlw_model(Ydata, lam_g, lam_z, init):
    """State-space form of the Holston-Laubach-Williams (2017) model with the signal-to-noise ratios fixed.
    State: y*_t, y*_t-1, y*_t-2, g_t, g_t-1, g_t-2, z_t, z_t-1, z_t-2 (g annualised). Observables: 100 x log GDP and inflation."""
    from statsmodels.tsa.statespace.mlemodel import MLEModel

    class HLW(MLEModel):
        def __init__(self, endog, exog_terms):
            super().__init__(endog, k_states=9, k_posdef=3, initialization="known", initial_state=init[0], initial_state_cov=init[1])
            self.ex = exog_terms
            T = np.zeros((9, 9))
            T[0, 0] = 1.0; T[0, 3] = 0.25
            T[1, 0] = 1.0; T[2, 1] = 1.0
            T[3, 3] = 1.0; T[4, 3] = 1.0; T[5, 4] = 1.0
            T[6, 6] = 1.0; T[7, 6] = 1.0; T[8, 7] = 1.0
            self["transition"] = T
            R = np.zeros((9, 3)); R[0, 0] = 1; R[3, 1] = 1; R[6, 2] = 1
            self["selection"] = R

        @property
        def param_names(self):
            return ["a_y1", "a_y2", "a_r", "b_pi", "b_y", "sigma_ygap", "sigma_pi", "sigma_ystar"]

        @property
        def start_params(self):
            return np.array(init[2])

        def transform_params(self, u):
            return np.array([u[0], u[1], -0.0025 - np.exp(u[2]), u[3], 0.025 + np.exp(u[4]), np.exp(u[5]), np.exp(u[6]), np.exp(u[7])])

        def untransform_params(self, p):
            return np.array([p[0], p[1], np.log(max(-p[2] - 0.0025, 1e-8)), p[3], np.log(max(p[4] - 0.025, 1e-8)), np.log(p[5]), np.log(p[6]), np.log(p[7])])

        def update(self, params, **kw):
            params = super().update(params, **kw)
            a1, a2, ar, bp, by, s1, s2, s4 = params
            Z = np.zeros((2, 9))
            Z[0, 0] = 1; Z[0, 1] = -a1; Z[0, 2] = -a2
            Z[0, 4] = Z[0, 5] = -ar / 2           # r* = g + z
            Z[0, 7] = Z[0, 8] = -ar / 2
            Z[1, 1] = -by
            self["design"] = Z
            ex = self.ex
            d = np.vstack([a1 * ex["y1"] + a2 * ex["y2"] + ar / 2 * (ex["r1"] + ex["r2"]),
                           bp * ex["p1"] + (1 - bp) * ex["pbar"] + by * ex["y1"]])
            self["obs_intercept"] = d
            self["obs_cov"] = np.diag([s1 ** 2, s2 ** 2])
            sz = lam_z * s1 / abs(ar)
            self["state_cov"] = np.diag([s4 ** 2, (lam_g * s4) ** 2, sz ** 2])
    return HLW


def _hlw_prepare(y, pi, i):
    """Real rate with expected inflation as the average of current and past three quarters of inflation, and the
    lagged terms of the IS and Phillips curves; the first four quarters are used for lags."""
    T = len(y)
    pe = np.array([pi[max(0, t - 3):t + 1].mean() for t in range(T)])
    r = i - pe
    s = slice(4, T)
    ex = dict(y1=y[3:T - 1], y2=y[2:T - 2], r1=r[3:T - 1], r2=r[2:T - 2], p1=pi[3:T - 1],
              pbar=np.array([pi[t - 4:t - 1].mean() for t in range(4, T)]))
    return np.column_stack([y[s], pi[s]]), ex, r


def _hlw_fit(y, pi, i, lam_g, lam_z):
    from statsmodels.tsa.filters.hp_filter import hpfilter
    Yd, ex, r = _hlw_prepare(y, pi, i)
    cyc, trend = hpfilter(y, 1600)
    gap = y - trend
    # starting values from OLS on the HP gap (a stage-1 style regression)
    X = np.column_stack([gap[3:-1], gap[2:-2], (r[3:-1] + r[2:-2]) / 2])
    b_is = np.linalg.lstsq(X, gap[4:], rcond=None)[0]
    e_is = gap[4:] - X @ b_is
    pbar = ex["pbar"]
    Xp = np.column_stack([pi[3:-1] - pbar, gap[3:-1]])
    b_pc = np.linalg.lstsq(Xp, pi[4:] - pbar, rcond=None)[0]
    e_pc = pi[4:] - pbar - Xp @ b_pc
    g0 = 4 * float(np.mean(np.diff(trend[:8])))
    z0 = float(np.mean(r[:20])) - g0
    x0 = np.array([trend[4], trend[3], trend[2], g0, g0, g0, z0, z0, z0])
    P0 = np.diag([1.0, 1.0, 1.0, 0.25, 0.25, 0.25, 1.0, 1.0, 1.0])
    start = [float(b_is[0]), float(b_is[1]), min(float(b_is[2]), -0.01), float(b_pc[0]), max(float(b_pc[1]), 0.05),
             float(np.std(e_is)), float(np.std(e_pc)), 0.5]
    Mod = _hlw_model(Yd, lam_g, lam_z, (x0, P0, start))
    mod = Mod(Yd, ex)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = mod.fit(disp=False, maxiter=500, method="lbfgs")
        res = mod.fit(res.params, disp=False, maxiter=200, method="nm") if not np.isfinite(res.llf) else res
    return mod, res, (b_is, b_pc, gap, r)


def hlw_rstar(df, spec):
    yv_ = need(spec, "y", "100 x log real GDP")
    pv_ = need(spec, "inflation", "inflation")
    iv_ = need(spec, "rate", "nominal policy rate")
    distinct([yv_], [pv_], [iv_])
    d, labels = _series_frame(df, spec, [yv_, pv_, iv_])
    if len(d) < 80:
        raise OESError("The natural-rate model needs at least 80 quarters.")
    lam_g = float(spec.get("lambda_g", 0.05) or 0.05)
    lam_z = float(spec.get("lambda_z", 0.03) or 0.03)
    if not (0 < lam_g < 1 and 0 < lam_z < 1):
        raise OESError("The signal-to-noise ratios must be between 0 and 1.")
    y, pi, i = (d[c].to_numpy(float) for c in (yv_, pv_, iv_))
    tabs, charts = [], []
    Tn = len(y)
    tabs.append(W.step(1, W.descriptives(d, [yv_, pv_, iv_], labels)))
    pe = np.array([pi[max(0, t - 3):t + 1].mean() for t in range(Tn)])
    rr = i - pe
    dd = pd.DataFrame({yv_: y, pv_: pi, "real rate": rr})
    ur, orders = W.unit_root_table(dd, [yv_, pv_, "real rate"], note="Log GDP should be I(1); the model treats potential output, its growth rate g and the other determinant z of the natural rate as random walks.")
    tabs.append(W.step(1, ur))
    mod, res, (b_is, b_pc, gap, r) = _hlw_fit(y, pi, i, lam_g, lam_z)
    tabs.append(W.step(2, table("Starting regressions on the HP-filter output gap", ["Equation", "Coefficient", "Estimate"],
                                [["IS curve", "gap lag 1", f(b_is[0], 4)], ["IS curve", "gap lag 2", f(b_is[1], 4)], ["IS curve", "real rate (average of lags 1 and 2)", f(b_is[2], 4)],
                                 ["Phillips curve", "inflation lag 1 (relative to its lags 2 to 4)", f(b_pc[0], 4)], ["Phillips curve", "gap lag 1", f(b_pc[1], 4)]],
                                "OLS with the Hodrick-Prescott (lambda 1600) gap, used only to start the maximum likelihood estimation. A negative real-rate coefficient and a positive gap "
                                "coefficient in the Phillips curve are what the model needs to identify the natural rate.")))
    # likelihood over the signal-to-noise ratios
    grid_rows = []
    for lg in (lam_g / 2, lam_g, 2 * lam_g):
        for lz in (lam_z / 2, lam_z, 2 * lam_z):
            try:
                _, rr_, _ = _hlw_fit(y, pi, i, lg, lz)
                st = rr_.smoothed_state
                grid_rows.append([f(lg, 4), f(lz, 4), f(rr_.llf, 3), f(float(st[3, -1] + st[6, -1]), 3)])
            except Exception:
                continue
    tabs.append(W.step(2, table("Log likelihood and end-of-sample natural rate for other signal-to-noise ratios", ["lambda_g", "lambda_z", "Log likelihood", f"r* in {labels[-1]}"], grid_rows,
                                "lambda_g = sigma_g / sigma_y* and lambda_z = |a_r| sigma_z / sigma_ygap are fixed, as in Holston, Laubach and Williams (2017), who estimate them by "
                                "median-unbiased methods because maximum likelihood pushes the trend variances towards zero (the pile-up problem). A flat likelihood across rows is the reason r* is uncertain.")))
    # estimates
    se = np.sqrt(np.clip(np.diag(res.cov_params()), 0, None)) if res.cov_params() is not None else np.full(8, np.nan)
    from .core import coef_table
    tabs.append(W.step(3, coef_table(res.param_names, np.asarray(res.params), se, "Maximum likelihood estimates", dist="z",
                                     note=f"lambda_g = {lam_g}, lambda_z = {lam_z}; r* = g + z. Constraints a_r <= -0.0025 and b_y >= 0.025, as in HLW. Standard errors from the numerical Hessian.")))
    st = res.smoothed_state
    sv = res.smoothed_state_cov
    fs = res.filtered_state
    rs = st[3] + st[6]
    rs_se = np.sqrt(sv[3, 3] + sv[6, 6] + 2 * sv[3, 6])
    rf = fs[3] + fs[6]
    lab = labels[4:]
    gap_s = y[4:] - st[0]
    charts.append(chart("Natural rate of interest r* (two-sided)", lab, [("r*", rs), ("real rate", r[4:])], "", "% a year", band=(rs - 1.96 * rs_se, rs + 1.96 * rs_se)))
    charts.append(chart("Trend growth g and other determinant z", lab, [("g", st[3]), ("z", st[6])], "", "% a year"))
    charts.append(chart("Output gap", lab, [("output gap", gap_s)], "", "% of potential"))
    pick = sorted(set([0, len(lab) // 4, len(lab) // 2, 3 * len(lab) // 4, len(lab) - 1]))
    tabs.append(W.step(3, table("Natural rate, trend growth and output gap at selected dates", ["Quarter", "r* (two-sided)", "95% band", "r* (one-sided, real time)", "g", "z", "Output gap"],
                                [[lab[k], f(rs[k], 3), f"[{f(rs[k] - 1.96 * rs_se[k], 2)}, {f(rs[k] + 1.96 * rs_se[k], 2)}]", f(rf[k], 3), f(st[3, k], 3), f(st[6, k], 3), f(gap_s[k], 3)] for k in pick],
                                "Two-sided estimates use the whole sample (Kalman smoother); one-sided estimates use data up to that quarter only (Kalman filter), as HLW publish.")))
    # diagnostics
    dg = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            sc = res.test_serial_correlation("ljungbox", lags=8)
            for j, nm in enumerate(["GDP", "inflation"]):
                dg.append(test_row(f"Ljung-Box(8), standardised forecast errors of {nm}", float(sc[j][0][-1]), float(sc[j][1][-1]), "H0: no autocorrelation"))
            nt = res.test_normality("jarquebera")
            for j, nm in enumerate(["GDP", "inflation"]):
                dg.append(test_row(f"Jarque-Bera, {nm}", float(nt[j][0]), float(nt[j][1]), "H0: normal errors"))
            ht = res.test_heteroskedasticity("breakvar")
            for j, nm in enumerate(["GDP", "inflation"]):
                dg.append(test_row(f"Variance ratio (last third over first third), {nm}", float(ht[j][0]), float(ht[j][1]), "H0: constant variance"))
        except Exception:
            pass
    a_r, b_y = float(res.params[2]), float(res.params[4])
    dg.append(["a_r at its bound (-0.0025)", "yes" if abs(a_r + 0.0025) < 1e-4 else "no", None, f"a_r = {f(a_r, 4)}; a binding bound means the IS curve barely identifies r*"])
    dg.append(["b_y at its bound (0.025)", "yes" if abs(b_y - 0.025) < 1e-4 else "no", None, f"b_y = {f(b_y, 4)}"])
    dg.append(["Log likelihood", f(res.llf, 3), None, f"{res.nobs} quarters"])
    tabs.append(W.step(4, tests_table(dg, "Diagnostics of the state-space model")))
    # robustness: subsamples and the ratios
    rob = []
    def _rrow(lab_, yy, pp, ii, lg, lz, last_lab):
        try:
            _, r2, _ = _hlw_fit(yy, pp, ii, lg, lz)
            s2 = r2.smoothed_state
            f2 = r2.filtered_state
            return [lab_, f(float(s2[3, -1] + s2[6, -1]), 3), f(float(f2[3, -1] + f2[6, -1]), 3), f(float(s2[3, -1]), 3), f(float(r2.params[2]), 4), last_lab]
        except Exception:
            return None
    rob.append(_rrow("Baseline", y, pi, i, lam_g, lam_z, labels[-1]))
    for lg, lz, lab_ in ((lam_g, 0.0001, "No z (r* moves only with g)"), (2 * lam_g, lam_z, "lambda_g doubled"), (lam_g, 2 * lam_z, "lambda_z doubled")):
        rob.append(_rrow(lab_, y, pi, i, lg, lz, labels[-1]))
    cut = [k for k, l in enumerate(labels) if l.startswith("2007")]
    if cut and cut[-1] > 80:
        c_ = cut[-1] + 1
        rob.append(_rrow("Sample ends in 2007 (before the crisis)", y[:c_], pi[:c_], i[:c_], lam_g, lam_z, labels[c_ - 1]))
    st70 = [k for k, l in enumerate(labels) if l.startswith("1970")]
    if st70 and Tn - st70[0] > 80:
        rob.append(_rrow("Sample starts in 1970", y[st70[0]:], pi[st70[0]:], i[st70[0]:], lam_g, lam_z, labels[-1]))
    tabs.append(W.step(5, table("Natural rate under alternative assumptions", ["Specification", "r* at the end (two-sided)", "r* at the end (one-sided)", "g at the end", "a_r", "End of sample"],
                                [r_ for r_ in rob if r_], "The end-of-sample estimates are the ones policy discussions use, and the ones most sensitive to the assumptions.")))
    summary = [stat("Quarters", res.nobs), stat(f"r* in {lab[-1]} (two-sided)", float(rs[-1]), 3), stat(f"r* in {lab[-1]} (one-sided)", float(rf[-1]), 3),
               stat("Trend growth g at the end", float(st[3, -1]), 3), stat("a_r (IS slope)", a_r, 4), stat("lambda_g", lam_g), stat("lambda_z", lam_z)]
    notes = ["Workflow: unit-root pre-tests, starting regressions on the HP gap, the likelihood across signal-to-noise ratios, maximum likelihood estimates of the Holston-Laubach-Williams model "
             "with one- and two-sided natural-rate estimates and bands, forecast-error diagnostics, and robustness to z, the ratios and the sample.",
             "Model: output gap = a_y1 gap(-1) + a_y2 gap(-2) + a_r/2 [(r - r*)(-1) + (r - r*)(-2)]; inflation = b_pi pi(-1) + (1 - b_pi) average of pi(-2) to pi(-4) + b_y gap(-1); "
             "r* = g + z; potential output, g and z are random walks (Laubach and Williams 2003; Holston, Laubach and Williams 2017). Expected inflation is the average of current and past three quarters.",
             "The signal-to-noise ratios are fixed by the user (HLW estimate them in two earlier stages by median-unbiased methods, which this workflow does not reproduce); step 2 shows how much they matter."]
    return result("hlw_rstar", "Natural rate of interest workflow (Holston-Laubach-Williams)", res.nobs, summary, tabs, charts, notes)


# ================================================================================================ UC-SV trend inflation (Stock and Watson 2007)
KSC_P = np.array([0.00730, 0.10556, 0.00002, 0.04395, 0.34001, 0.24566, 0.25750])
KSC_M = np.array([-10.12999, -3.97281, -8.56686, 2.77786, 0.61942, 1.79518, -1.08819]) - 1.2704
KSC_V = np.array([5.79596, 2.61369, 5.17950, 0.16735, 0.64009, 0.34023, 1.26261])


def _draw_tridiag(diag, off, b, rng):
    """Draw x ~ N(P^-1 b, P^-1) for a symmetric tridiagonal precision P (main diagonal diag, first off-diagonal off)."""
    from scipy.linalg import cholesky_banded, cho_solve_banded, solve_banded
    n = len(diag)
    ab = np.zeros((2, n))
    ab[0] = diag
    ab[1, :-1] = off
    Lb = cholesky_banded(ab, lower=True)
    mu = cho_solve_banded((Lb, True), b)
    # solve L' u = z with L' upper bidiagonal
    up = np.zeros((2, n))
    up[1] = Lb[0]
    up[0, 1:] = Lb[1, :-1]
    u = solve_banded((0, 1), up, rng.standard_normal(n))
    return mu + u


def _rw_state(obs, obs_var, q, m0, v0, rng):
    """Draw a random-walk state x_t (x_1 ~ N(m0, v0), innovation variance q) observed with noise: obs_t = x_t + e_t,
    e_t ~ N(0, obs_var_t). Precision-based sampler (Chan and Jeliazkov 2009)."""
    n = len(obs)
    diag = 1.0 / obs_var + 2.0 / q
    diag[-1] = 1.0 / obs_var[-1] + 1.0 / q
    diag[0] = 1.0 / obs_var[0] + 1.0 / q + 1.0 / v0
    off = np.full(n - 1, -1.0 / q)
    b = obs / obs_var
    b[0] += m0 / v0
    return _draw_tridiag(diag, off, b, rng)


def _sv_draw(e, h, gamma2, rng, h0=0.0, v0=10.0):
    """One Gibbs step for a log-variance path h given residuals e (Kim, Shephard and Chib 1998 mixture)."""
    ys = np.log(e ** 2 + 1e-6)
    # mixture indicators
    lp = np.log(KSC_P)[None, :] - 0.5 * np.log(KSC_V)[None, :] - 0.5 * (ys[:, None] - h[:, None] - KSC_M[None, :]) ** 2 / KSC_V[None, :]
    lp -= lp.max(1, keepdims=True)
    pr = np.exp(lp)
    pr /= pr.sum(1, keepdims=True)
    u = rng.random(len(ys))
    s = (pr.cumsum(1) < u[:, None]).sum(1)
    s = np.minimum(s, 6)
    return _rw_state(ys - KSC_M[s], KSC_V[s], gamma2, h0, v0, rng)


def ucsv_gibbs(pi, gamma, draws, burn, rng):
    T = len(pi)
    g2 = gamma ** 2
    h0 = float(np.log(np.var(np.diff(pi)) / 2))
    he = np.full(T, h0)
    hn = he.copy()
    keep_tau, keep_se, keep_sn = [], [], []
    for it in range(draws + burn):
        # trend given the variances: pi_t = tau_t + eta_t, tau_t = tau_t-1 + eps_t
        tau = _rw_state_tv(pi, np.exp(hn), np.exp(he), pi[0], 10.0, rng)
        hn = _sv_draw(pi - tau, hn, g2, rng, h0=h0, v0=5.0)
        eps = np.concatenate([[tau[0] - pi[0]], np.diff(tau)])
        he = _sv_draw(eps, he, g2, rng, h0=h0, v0=5.0)
        if it >= burn:
            keep_tau.append(tau)
            keep_se.append(np.exp(he / 2))
            keep_sn.append(np.exp(hn / 2))
    return np.array(keep_tau), np.array(keep_se), np.array(keep_sn)


def _rw_state_tv(obs, obs_var, state_var, m0, v0, rng):
    """Random-walk state with time-varying observation and innovation variances (precision sampler)."""
    n = len(obs)
    qi = 1.0 / state_var                       # qi[t] is the precision of the innovation entering x_t
    diag = 1.0 / obs_var + qi
    diag[:-1] += qi[1:]
    diag[0] = 1.0 / obs_var[0] + qi[1] + 1.0 / v0 if n > 1 else 1.0 / obs_var[0] + 1.0 / v0
    off = -qi[1:]
    b = obs / obs_var
    b[0] += m0 / v0
    return _draw_tridiag(diag, off, b, rng)


def ucsv_particle_filter(pi, gamma, N, rng):
    """Bootstrap particle filter of the UC-SV model with gamma fixed: the real-time (one-sided) trend estimate."""
    T = len(pi)
    tau = pi[0] + 2 * rng.standard_normal(N)
    v0 = np.log(np.var(np.diff(pi[:min(T, 40)])) / 2)
    he = v0 + rng.standard_normal(N)
    hn = v0 + rng.standard_normal(N)
    out = np.empty(T)
    out_se, out_sn = np.empty(T), np.empty(T)
    for t in range(T):
        he = he + gamma * rng.standard_normal(N)
        hn = hn + gamma * rng.standard_normal(N)
        tau = tau + np.exp(he / 2) * rng.standard_normal(N)
        lw = -0.5 * hn - 0.5 * (pi[t] - tau) ** 2 / np.exp(hn)
        w = np.exp(lw - lw.max())
        w /= w.sum()
        out[t] = w @ tau
        out_se[t] = w @ np.exp(he / 2)
        out_sn[t] = w @ np.exp(hn / 2)
        pos = (rng.random() + np.arange(N)) / N
        idx = np.minimum(np.searchsorted(np.cumsum(w), pos), N - 1)
        tau, he, hn = tau[idx], he[idx], hn[idx]
    return out, out_se, out_sn


def ucsv(df, spec):
    y = need(spec, "y", "inflation")
    d, labels = _series_frame(df, spec, [y])
    pi = d[y].to_numpy(float)
    T = len(pi)
    if T < 60:
        raise OESError("The UC-SV model needs at least 60 observations.")
    gamma = float(spec.get("gamma", 0.2) or 0.2)
    draws = int_option(spec, "draws", 5000, 200, 50000, "Posterior draws")
    burn = int_option(spec, "burn", 2000, 100, 50000, "Burn-in draws")
    Np = int_option(spec, "particles", 2000, 200, 20000, "Particles")
    rng = np.random.default_rng(int(spec.get("seed", 12345) or 12345))
    tabs, charts = [], []
    tabs.append(W.step(1, W.descriptives(d, [y], labels)))
    ur, orders = W.unit_root_table(d, [y], note="Trend inflation is a random walk in the UC-SV model, which matches a unit root or near unit root in inflation.")
    tabs.append(W.step(1, ur))
    from statsmodels.stats.diagnostic import het_arch
    dpi = np.diff(pi)
    pre = [test_row("ARCH LM(4) on the change in inflation", *het_arch(dpi, nlags=4)[:2], "H0: constant variance; rejection motivates stochastic volatility")]
    h = len(dpi) // 2
    Fv = np.var(dpi[:h], ddof=1) / np.var(dpi[h:], ddof=1)
    pv = 2 * min(stats.f.sf(Fv, h - 1, len(dpi) - h - 1), stats.f.cdf(Fv, h - 1, len(dpi) - h - 1))
    pre.append(test_row(f"Variance of the change in inflation, first half over second half (F)", Fv, pv, f"{labels[1]} to {labels[h]} against the rest", dist="F", df=(h - 1, len(dpi) - h - 1)))
    tabs.append(W.step(1, tests_table(pre, "Is the volatility of inflation constant?"), "Pre-tests"))
    # constant-variance benchmark: local level
    import statsmodels.api as sm
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ll = sm.tsa.UnobservedComponents(pi, "llevel").fit(disp=False)
    s_eta, s_eps = np.sqrt(ll.params[0]), np.sqrt(ll.params[1])
    tabs.append(W.step(2, table("Constant-variance benchmark: local level model", ["Quantity", "Estimate"],
                                [["Standard deviation of the transitory shock", f(s_eta, 4)], ["Standard deviation of the permanent (trend) shock", f(s_eps, 4)],
                                 ["Signal-to-noise ratio (permanent / transitory variance)", f(s_eps ** 2 / s_eta ** 2, 4)], ["Log likelihood", f(ll.llf, 3)]],
                                "The UC model with constant variances is an IMA(1,1) for inflation. Stock and Watson (2007) show that the relative size of the two shocks changes over time, which this model cannot capture.")))
    taus, ses, sns = ucsv_gibbs(pi, gamma, draws, burn, rng)
    med = np.median(taus, 0)
    lo, hi = np.percentile(taus, 16, 0), np.percentile(taus, 84, 0)
    se_m, sn_m = np.median(ses, 0), np.median(sns, 0)
    charts.append(chart("Trend inflation (UC-SV, two-sided)", labels, [("inflation", pi), ("trend", med)], "", y, band=(lo, hi)))
    charts.append(chart("Standard deviations of the permanent and transitory shocks", labels, [("permanent (trend)", se_m), ("transitory", sn_m)], "", "standard deviation"))
    pick = sorted(set(list(range(0, T, max(1, T // 6))) + [T - 1]))
    tabs.append(W.step(3, table("Trend inflation and shock volatilities at selected dates", ["Period", "Inflation", "Trend (median)", "68% band", "Permanent shock s.d.", "Transitory shock s.d.",
                                                                                         "Permanent share of variance (%)"],
                                [[labels[k], f(pi[k], 3), f(med[k], 3), f"[{f(lo[k], 2)}, {f(hi[k], 2)}]", f(se_m[k], 3), f(sn_m[k], 3),
                                  f(100 * se_m[k] ** 2 / (se_m[k] ** 2 + sn_m[k] ** 2), 1)] for k in pick],
                                f"Gibbs sampler with the Kim-Shephard-Chib mixture for the log variances, gamma = {gamma} as in Stock and Watson (2007), {draws} draws after {burn} burn-in. Smoothed (two-sided) estimates.")))
    # diagnostics: convergence and residuals
    from .diagnostics import mcmc_table
    qd = np.column_stack([taus[:, -1], ses[:, -1], sns[:, -1], taus.mean(1), ses.mean(1)])
    mt = mcmc_table(qd, [f"trend in {labels[-1]}", f"permanent s.d. in {labels[-1]}", f"transitory s.d. in {labels[-1]}", "average trend", "average permanent s.d."])
    mt["note"] = (mt.get("note", "") + " The volatility of the permanent shock mixes slowly in this model, because the trend and its volatility are drawn one after the other. "
                  "A small effective sample size there means more draws are needed before reporting that volatility; the trend itself mixes well.").strip()
    tabs.append(W.step(4, mt))
    zres = (pi - med) / sn_m
    from statsmodels.stats.diagnostic import acorr_ljungbox
    lb = acorr_ljungbox(zres, lags=[8], return_df=True)
    dg = [test_row("Ljung-Box(8) on standardised transitory component", float(lb["lb_stat"].iloc[0]), float(lb["lb_pvalue"].iloc[0]), "H0: no autocorrelation; the transitory part should be white noise"),
          test_row("Jarque-Bera on standardised transitory component", *stats.jarque_bera(zres)[:2], "H0: normal after scaling by the time-varying volatility")]
    tabs.append(W.step(4, tests_table(dg, "Residual checks")))
    # step 5: real-time trend (particle filter) and out-of-sample forecasts
    pf, pf_se, pf_sn = ucsv_particle_filter(pi, gamma, Np, rng)
    charts.append(chart("Trend inflation in real time (particle filter) and smoothed", labels, [("one-sided (real time)", pf), ("two-sided (smoothed)", med)], "", y))
    start = max(40, T // 3)
    fc_rows_tabs = []
    for hh in (1, 4):
        act, f_uc, f_ao, f_ar, f_ll = [], [], [], [], []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            llf = sm.tsa.UnobservedComponents(pi, "llevel").smooth(ll.params).filtered_state[0]
        from .ts_extra import _ar_fc
        for t in range(start, T - hh):
            act.append(pi[t + hh])
            f_uc.append(pf[t])
            f_ao.append(pi[t - 3:t + 1].mean())
            f_ar.append(_ar_fc(pi[:t + 1], hh, 4))
            f_ll.append(llf[t])
        fc_rows_tabs.append(W.step(5, W.forecast_table(act, {"UC-SV trend (real time)": f_uc, "Average of the last four quarters (Atkeson-Ohanian)": f_ao,
                                                            "AR(p) by BIC, recursive": f_ar, "Local level, constant variances": f_ll},
                                                       f"Out-of-sample forecasts of inflation {hh} quarter(s) ahead, {labels[start]} onwards",
                                                       "The UC-SV forecast at every horizon is the real-time trend from the particle filter (no parameters are estimated, gamma is fixed). "
                                                       "The local level uses full-sample variances.", h=hh)))
    tabs += fc_rows_tabs
    rg = []
    for g_ in (gamma / 2, 1.5 * gamma):
        t2, s2, n2 = ucsv_gibbs(pi, g_, max(400, draws // 4), max(200, burn // 4), rng)
        rg.append([f"gamma = {f(g_, 3)}", f(float(np.median(t2[:, -1])), 3), f(float(np.median(s2[:, -1])), 3), f(float(np.median(n2[:, -1])), 3),
                   f(float(np.corrcoef(np.median(t2, 0), med)[0, 1]), 4)])
    rg.insert(0, [f"gamma = {gamma} (baseline)", f(med[-1], 3), f(se_m[-1], 3), f(sn_m[-1], 3), 1.0])
    tabs.append(W.step(5, table("Sensitivity to the volatility of volatility gamma", ["Specification", f"Trend in {labels[-1]}", "Permanent s.d.", "Transitory s.d.", "Correlation of the trend with the baseline"], rg,
                                "The alternative runs use a quarter of the baseline draws.")))
    summary = [stat("Observations", T), stat("gamma", gamma), stat("Posterior draws", draws), stat(f"Trend in {labels[-1]}", float(med[-1]), 3),
               stat(f"Permanent shock s.d. in {labels[-1]}", float(se_m[-1]), 3), stat(f"Transitory shock s.d. in {labels[-1]}", float(sn_m[-1]), 3)]
    notes = ["Workflow: unit-root and volatility pre-tests, the constant-variance local level as a benchmark, the UC-SV posterior of trend inflation and of the two shock volatilities, "
             "MCMC convergence and residual checks, real-time trends from a particle filter with out-of-sample forecast comparisons, and sensitivity to gamma.",
             "Model (Stock and Watson 2007): inflation = trend + transitory shock, trend = trend(-1) + permanent shock; the log variances of both shocks are random walks with innovation "
             f"standard deviation gamma = {gamma}."]
    return result("ucsv", f"Trend inflation workflow (UC-SV): {y}", T, summary, tabs, charts, notes)


# ================================================================================================ Beveridge-Nelson filter (Kamber, Morley and Wong 2018)
def _bn_cycle_from_ar(dy, mu, phi):
    """BN cycle c_t = -[1 0 ... 0] F (I-F)^-1 X_t for an AR(p) in demeaned growth."""
    p = len(phi)
    F = np.zeros((p, p))
    F[0] = phi
    if p > 1:
        F[1:, :-1] = np.eye(p - 1)
    if np.max(np.abs(np.linalg.eigvals(F))) >= 1:
        return None
    G = -(F @ np.linalg.inv(np.eye(p) - F))[0]
    z = dy - mu
    T = len(dy)
    c = np.full(T, np.nan)
    for t in range(p - 1, T):
        c[t] = G @ z[t - np.arange(p)]
    return c


def _bn_fit(dy, p, delta, mu=None, shrink=0.02):
    """AR(p) for growth in Dickey-Fuller form with the sum of coefficients rho = 1 - 1/sqrt(delta) imposed and a ridge penalty
    (rising with the square of the lag) on the coefficients of lagged changes in growth. delta=None gives unrestricted OLS."""
    mu = dy.mean() if mu is None else mu
    z = dy - mu
    T = len(z)
    Y = z[p:]
    lagz = np.column_stack([z[p - j:T - j] for j in range(1, p + 1)])
    if delta is None:
        phi = np.linalg.lstsq(lagz, Y, rcond=None)[0]
    else:
        rho = 1.0 - 1.0 / np.sqrt(delta)
        if p == 1:
            phi = np.array([rho])
        else:
            D = lagz[:, :-1] - lagz[:, 1:]                   # change in growth at lags 1..p-1
            yy = Y - rho * lagz[:, 0]
            pen = shrink * np.trace(D.T @ D) / (p - 1) * np.diag(np.arange(1, p) ** 2) / (p - 1)
            b = np.linalg.solve(D.T @ D + pen, D.T @ yy)
            phi = np.zeros(p)
            phi[0] = rho + b[0]
            for j in range(1, p - 1):
                phi[j] = b[j] - b[j - 1]
            phi[p - 1] = -b[p - 2]
    e = Y - lagz @ phi
    c = _bn_cycle_from_ar(dy, mu, phi)
    return phi, e, c, mu


def _bn_delta_ols(phi):
    return 1.0 / (1.0 - phi.sum()) ** 2


def _bn_auto(dy, p, mu=None, grid=None):
    phi0, e0, _, _ = _bn_fit(dy, p, None, mu)
    d_ols = _bn_delta_ols(phi0)
    grid = np.geomspace(0.01, max(d_ols, 0.02), 60) if grid is None else grid
    rows = []
    for dl in grid:
        phi, e, c, _ = _bn_fit(dy, p, dl, mu)
        if c is None:
            continue
        anr = np.nanvar(c) / np.var(e)
        rows.append((dl, anr, phi, e, c))
    # Automatic rule (KMW 2018): the delta below one (and below the OLS value) at which the amplitude-to-noise ratio has a local
    # maximum; with several, the one with the largest ratio. With none, fall back to the largest ratio on the grid.
    cand = [rows[i] for i in range(1, len(rows) - 1)
            if rows[i][0] < min(1.0, d_ols) and rows[i][1] >= rows[i - 1][1] and rows[i][1] >= rows[i + 1][1]]
    best = max(cand, key=lambda r: r[1]) if cand else max(rows, key=lambda r: r[1])
    return best, rows, d_ols


def _hamilton_cycle(y, h=8, p=4):
    T = len(y)
    c = np.full(T, np.nan)
    rows = list(range(h + p - 1, T))
    X = np.column_stack([np.ones(len(rows))] + [y[[t - h - j for t in rows]] for j in range(p)])
    b = np.linalg.lstsq(X, y[rows], rcond=None)[0]
    c[rows] = y[rows] - X @ b
    return c


def bn_filter(df, spec):
    import statsmodels.api as sm
    from statsmodels.tsa.filters.hp_filter import hpfilter
    y = need(spec, "y", "log output (in percent, e.g. 100 x log GDP)")
    rec = spec.get("recession") or None
    cols = [y] + ([rec] if rec else [])
    d, labels = _series_frame(df, spec, cols)
    yv = d[y].to_numpy(float)
    if (spec.get("log") or "no") == "yes":
        if (yv <= 0).any():
            raise OESError("The log transformation needs a series that is positive in every period.")
        yv = 100 * np.log(yv)
    T = len(yv)
    if T < 60:
        raise OESError("The BN filter workflow needs at least 60 observations.")
    p = int_option(spec, "p", 12, 1, 24, "AR lags for growth")
    dmode = (spec.get("delta") or "automatic").strip()
    dy = np.diff(yv)
    gl = labels[1:]
    tabs, charts = [], []
    gdf = pd.DataFrame({"level": yv})
    tabs.append(W.step(1, W.descriptives(pd.DataFrame({"growth": dy}), ["growth"], gl)))
    ur, _ = W.unit_root_table(gdf, ["level"], note="The BN decomposition assumes the level has a unit root (a stochastic trend) and growth is stationary.")
    tabs.append(W.step(1, ur))
    from statsmodels.stats.diagnostic import acorr_ljungbox
    lb = acorr_ljungbox(dy, lags=[4, 8], return_df=True)
    aic = []
    for q in range(1, min(16, len(dy) // 6) + 1):
        ph, e, _, _ = _bn_fit(dy[16 - q:] if q <= 16 else dy, q, None)
        n = len(e)
        aic.append([q, f(np.log(e @ e / n) + 2 * q / n, 4), f(np.log(e @ e / n) + q * np.log(n) / n, 4)])
    tabs.append(W.step(1, tests_table([test_row(f"Ljung-Box({k}) on growth", float(lb["lb_stat"].iloc[i]), float(lb["lb_pvalue"].iloc[i]),
                                                "H0: growth is white noise; rejection means there are predictable movements, so a cycle exists") for i, k in enumerate([4, 8])],
                                      "Is growth predictable?"), "Pre-tests"))
    tabs.append(W.step(2, table("Lag length for the growth autoregression (common sample)", ["Lags", "AIC", "BIC"], aic,
                                f"KMW use a long autoregression (12 lags for quarterly data) and rely on shrinkage instead of a short lag length. The workflow uses {p} lags.")))
    # step 2: delta
    phi_ols, e_ols, c_ols, mu = _bn_fit(dy, p, None)
    d_ols = _bn_delta_ols(phi_ols)
    best, grid_rows, _ = _bn_auto(dy, p)
    if dmode in ("automatic", "", "auto"):
        delta = best[0]
    elif dmode == "ols":
        delta = None
    else:
        try:
            delta = float(dmode)
        except ValueError:
            raise OESError("delta must be automatic, ols or a positive number such as 0.24.")
        if not delta > 0:
            raise OESError("delta must be a positive number.")
    pick = [r for i, r in enumerate(grid_rows) if i % 6 == 0 or r is best]
    tabs.append(W.step(2, table("Choosing the signal-to-noise ratio delta", ["delta", "Sum of AR coefficients", "Amplitude-to-noise ratio", "Cycle s.d.", "Residual s.d."],
                                [[f"{r[0]:.4f}" + (" (chosen)" if r is best else ""), f(r[2].sum(), 4), f(r[1], 4), f(np.nanstd(r[4]), 3), f(np.std(r[3]), 4)] for r in pick],
                                f"delta is the variance of trend shocks relative to the variance of growth forecast errors, delta = 1/(1 - sum of AR coefficients)^2. "
                                f"Unrestricted OLS gives delta = {f(d_ols, 3)}, which puts most movement in the trend. The automatic rule of Kamber, Morley and Wong (2018) "
                                f"chooses the delta below one at which the amplitude-to-noise ratio (cycle variance over residual variance) has its local maximum: {f(best[0], 3)}.")))
    phi, e, c, mu = _bn_fit(dy, p, delta)
    if c is None:
        raise OESError("The estimated autoregression is not stationary, so the BN cycle is not defined. Try fewer lags or a different delta.")
    dl_used = _bn_delta_ols(phi)
    cyc = np.concatenate([[np.nan], c])
    trend = yv - cyc
    # step 3: estimates
    prow = [[f"lag {j + 1}", f(phi[j], 4), f(phi_ols[j], 4)] for j in range(p)]
    prow += [["Sum", f(phi.sum(), 4), f(phi_ols.sum(), 4)], ["delta", f(dl_used, 4), f(d_ols, 4)], ["Mean growth (per period)", f(mu, 4), f(mu, 4)],
             ["Residual s.d.", f(np.std(e), 4), f(np.std(e_ols), 4)]]
    tabs.append(W.step(3, table("Growth autoregression: restricted (BN filter) and unrestricted", ["Coefficient", "BN filter", "OLS"], prow,
                                "The BN filter imposes the sum of coefficients implied by delta and shrinks the remaining coefficients toward zero, more strongly at longer lags.")))
    # other filters
    hp_c = np.asarray(hpfilter(yv, 1600)[0])
    ham = _hamilton_cycle(yv)
    from .ts_extra import _uc_fit
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, ucr = _uc_fit(yv, "smooth trend", True, 4, (6, 40))
    uc_c = np.asarray(ucr.cycle.smoothed)
    cycles = {"BN filter": cyc, "Hodrick-Prescott (1600)": hp_c, "Hamilton (h=8, p=4)": ham, "UC, smooth trend + stochastic cycle": uc_c, "BN, unrestricted OLS": np.concatenate([[np.nan], c_ols]) if c_ols is not None else np.full(T, np.nan)}
    ok = np.all([~np.isnan(v) for v in cycles.values()], axis=0)
    names = list(cycles)
    crow = []
    for nm in names:
        v = cycles[nm]
        ar1 = np.corrcoef(v[ok][1:], v[ok][:-1])[0, 1]
        rr = [nm, f(np.std(v[ok]), 3), f(ar1, 3)] + [f(np.corrcoef(v[ok], cycles[o][ok])[0, 1], 3) for o in names[:4]]
        if rec:
            r_ = d[rec].to_numpy(float)
            rr += [f(v[ok][r_[ok] == 1].mean(), 3), f(v[ok][r_[ok] == 0].mean(), 3)]
        crow.append(rr)
    head = ["Filter", "Cycle s.d.", "AR(1)"] + [f"Corr. with {o}" for o in names[:4]] + (["Mean in recessions", "Mean in expansions"] if rec else [])
    tabs.append(W.step(3, table("Output gap estimates compared (common sample)", head, crow,
                                "KMW argue that a good output gap is negative in recessions, has an amplitude comparable to other estimates and is not revised much. "
                                "The unrestricted BN cycle is small and noisy, which is the problem the filter fixes.")))
    sel = sorted(set(list(range(1, T, max(1, T // 8))) + [T - 1]))
    tabs.append(W.step(3, table("BN output gap and trend at selected dates", ["Period", "Output gap", "Trend growth (annualised)"],
                                [[labels[k], f(cyc[k], 3), f(4 * (trend[k] - trend[k - 1]) if k > 1 and not np.isnan(trend[k - 1]) else np.nan, 3)] for k in sel],
                                "The BN trend is the long-horizon forecast of the level, so trend growth moves with forecast revisions.")))
    charts.append(chart("Output gap: BN filter against other filters", labels, [(nm, v) for nm, v in list(cycles.items())[:4]], "", "percent"))
    charts.append(chart("Output and BN trend", labels, [(y, yv), ("BN trend", trend)], "", y))
    # step 4: diagnostics
    lbe = acorr_ljungbox(e, lags=[8], return_df=True)
    F = np.zeros((p, p))
    F[0] = phi
    if p > 1:
        F[1:, :-1] = np.eye(p - 1)
    rmax = float(np.max(np.abs(np.linalg.eigvals(F))))
    dg = [test_row("Ljung-Box(8) on the restricted AR residuals", float(lbe["lb_stat"].iloc[0]), float(lbe["lb_pvalue"].iloc[0]), "H0: no autocorrelation left"),
          test_row("Jarque-Bera on the residuals", *stats.jarque_bera(e)[:2], "H0: normal")]
    r2 = 1 - (e @ e) / ((dy[p:] - mu) @ (dy[p:] - mu))
    r2o = 1 - (e_ols @ e_ols) / ((dy[p:] - mu) @ (dy[p:] - mu))
    nq = len(e)
    Fs = ((e @ e - e_ols @ e_ols) / 1) / (e_ols @ e_ols / (nq - p))
    dg.append(test_row("F test of the restriction against OLS (approximate, one restriction on the sum)", Fs, stats.f.sf(Fs, 1, nq - p),
                       "H0: the imposed delta fits as well as OLS; ignores the extra shrinkage", dist="F", df=(1, nq - p)))
    tabs.append(W.step(4, tests_table(dg, f"Residual checks (largest root of the AR {f(rmax, 3)}, fit R2 {f(r2, 3)} against {f(r2o, 3)} for OLS)",
                                      "Imposing a low delta always costs some one-step fit, and the data usually reject the restriction. KMW accept this trade-off because the resulting gap "
                                      "is larger, negative in recessions and barely revised. If the fit loss here looks too large, use a larger delta or less shrinkage and compare the gaps in Step 5.")))
    # step 5: real-time revisions and robustness
    nrt = min(40, T // 4)
    rev = {"BN filter": [], "Hodrick-Prescott (1600)": [], "Hamilton (h=8, p=4)": []}
    for t in range(T - nrt, T):
        ys = yv[:t + 1]
        ph_, e_, c_, _ = _bn_fit(np.diff(ys), p, delta if delta is not None else None)
        rev["BN filter"].append((c_[-1] if c_ is not None else np.nan, cyc[t]))
        rev["Hodrick-Prescott (1600)"].append((np.asarray(hpfilter(ys, 1600)[0])[-1], hp_c[t]))
        rev["Hamilton (h=8, p=4)"].append((_hamilton_cycle(ys)[-1], ham[t]))
    rrows = []
    for nm, pairs in rev.items():
        a = np.array(pairs, float)
        a = a[~np.isnan(a).any(1)]
        rv = a[:, 1] - a[:, 0]
        rrows.append([nm, f(np.sqrt(np.mean(rv ** 2)), 3), f(np.sqrt(np.mean(rv ** 2)) / np.std(a[:, 1]), 3), f(np.corrcoef(a[:, 0], a[:, 1])[0, 1], 3)])
    tabs.append(W.step(5, table(f"Real-time reliability: end-of-sample estimate against the full-sample estimate, last {nrt} periods",
                                ["Filter", "RMS revision", "Revision relative to gap s.d.", "Correlation of real-time and final"], rrows,
                                "Each filter is re-run on data ending at each date, and its last value is compared with the full-sample estimate for that date (quasi-real time: final data, no data revisions). "
                                "BN and Hamilton estimates are one-sided, so they move only with re-estimated parameters; HP is two-sided and is revised more.")))
    rb = []
    base_c = cyc
    def addrow(lab, cc):
        okk = ~np.isnan(cc) & ~np.isnan(base_c)
        rb.append([lab, f(np.nanstd(cc), 3), f(cc[-1], 3), f(np.corrcoef(cc[okk], base_c[okk])[0, 1], 3)])
    for q in sorted({4, 8, 16} - {p}):
        bq, _, _ = _bn_auto(dy, q)
        _, _, cq, _ = _bn_fit(dy, q, bq[0])
        addrow(f"{q} lags (delta chosen again: {f(bq[0], 3)})", np.concatenate([[np.nan], cq]) if cq is not None else np.full(T, np.nan))
    for dl in (0.05, 0.24, 0.5):
        _, _, cq, _ = _bn_fit(dy, p, dl)
        if cq is not None:
            addrow(f"delta fixed at {dl}", np.concatenate([[np.nan], cq]))
    bd = spec.get("break_date") or ""
    if bd and bd in labels:
        k = labels.index(bd)
        mu_t = np.where(np.arange(1, T) < k, dy[:k - 1].mean(), dy[k - 1:].mean())
        zz = dy - mu_t
        _, _, cq, _ = _bn_fit(zz + 0.0, p, delta, mu=0.0)
        if cq is not None:
            addrow(f"mean growth allowed to change in {bd}", np.concatenate([[np.nan], cq]))
    tabs.append(W.step(5, table("Robustness of the BN output gap", ["Specification", "Gap s.d.", f"Gap in {labels[-1]}", "Correlation with the baseline gap"], rb)))
    summary = [stat("Observations", T), stat("AR lags", p), stat("delta (used)", float(dl_used), 4), stat("delta (unrestricted OLS)", float(d_ols), 4),
               stat(f"Output gap in {labels[-1]}", float(cyc[-1]), 3), stat("Gap standard deviation", float(np.nanstd(cyc)), 3)]
    notes = ["Workflow: unit-root and predictability pre-tests, lag length, the choice of the signal-to-noise ratio delta, the BN output gap with the restricted autoregression, "
             "comparison with HP, Hamilton and UC gaps (and NBER recessions), residual checks, quasi-real-time revisions and robustness to lags, delta and a break in mean growth.",
             "Reference: Kamber, Morley and Wong (2018), Intuitive and reliable estimates of the output gap from a Beveridge-Nelson filter, Review of Economics and Statistics 100(3)."]
    return result("bn_filter", f"Output gap workflow (Beveridge-Nelson filter): {y}", T, summary, tabs, charts, notes)


# ================================================================================================ Markov-switching dynamic factor model (two-step)
def _ms_fit_starts(mod, series, nstart=4):
    """Maximum likelihood for a Markov-switching mean model from economically sensible starts (a rare low-mean regime and
    persistent regimes) as well as the default ones; keeps the highest likelihood."""
    from .markov import _fit
    best = _fit(mod, quick=True)
    x = np.asarray(series, float)
    k = mod.k_regimes
    names = list(mod.param_names)
    sd = x.std()
    for lo_mu, p_stay in ((-1.5, 0.8), (-1.0, 0.9), (-2.0, 0.7), (-0.8, 0.95))[:nstart]:
        sp = np.array(mod.start_params, float)
        mus = np.linspace(x.mean() + lo_mu * sd, x.mean() + 0.3 * sd, k)
        for i, nm in enumerate(names):
            if nm.startswith("p["):
                a, b = nm[2:-1].split("->")
                sp[i] = p_stay if a == b else (1 - p_stay) / max(k - 1, 1)
            elif nm.startswith("const["):
                sp[i] = mus[int(nm[6:-1])]
            elif nm.startswith("sigma2"):
                sp[i] = 0.6 * sd ** 2
            elif nm.startswith("ar.L"):
                sp[i] = 0.1
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = mod.fit(start_params=sp, disp=False, maxiter=500)
            if np.isfinite(r.llf) and r.llf > best.llf + 1e-6:
                best = r
        except Exception:
            continue
    return best


class _MSWrap:
    """Makes the regime-number table fit each alternative from the sensible starts as well."""
    def __init__(self, mod, series):
        self._m, self._s = mod, series

    def fit(self, **kw):
        return _ms_fit_starts(self._m, self._s)

    def __getattr__(self, a):
        return getattr(self._m, a)


def _ms_low_regime(res, k):
    pn = list(res.model.param_names)
    mus = [float(np.asarray(res.params)[pn.index(f"const[{j}]")]) for j in range(k)]
    return int(np.argmin(mus)), mus


def _ms_summary_row(lab, res, k, ref):
    from . import diagnostics as D
    smp = np.asarray(res.smoothed_marginal_probabilities)
    if smp.ndim == 1:
        smp = np.column_stack([smp, 1 - smp])
    lo, mus = _ms_low_regime(res, k)
    dur = np.asarray(res.expected_durations, float).ravel()
    reg = smp.argmax(1)
    row = [lab, f(res.llf, 2), f(D.rcm(smp), 1), f(mus[lo], 3), f(max(mus), 3), f(dur[lo], 2), int((np.diff(reg) != 0).sum())]
    if ref is not None:
        r_ = np.asarray(ref, float)[-len(smp):]
        row.append(f(((smp[:, lo] > .5) == (r_ > .5)).mean(), 3))
    return row


def ms_dfm(df, spec):
    import statsmodels.api as sm
    from . import diagnostics as D
    from .markov import _fit, _ms_tables, _sm_paper_tables, _collapse_notes
    vs = as_list(need(spec, "vars", "coincident indicators (growth rates)"))
    if len(vs) < 3:
        raise OESError("A dynamic factor model needs at least three indicators.")
    ref = spec.get("reference") or None
    d, labels = _series_frame(df, spec, vs + ([ref] if ref else []))
    X = d[vs].to_numpy(float)
    T, N = X.shape
    if T < 80:
        raise OESError("The MS factor workflow needs at least 80 observations.")
    k = int_option(spec, "regimes", 2, 2, 3, "Number of regimes")
    order = int_option(spec, "order", 2, 0, 4, "AR order of the factor in the switching model")
    refv = d[ref].to_numpy(float) if ref else None
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    tabs, charts = [], []
    tabs.append(W.step(1, W.descriptives(d, vs, labels)))
    ur, _ = W.unit_root_table(d, vs, note="The factor model is written for stationary indicators (growth rates).")
    tabs.append(W.step(1, ur))
    corr = np.corrcoef(Z.T)
    tabs.append(W.step(1, table("Correlations of the indicators", ["Indicator"] + vs, [[v] + [f(corr[i, j], 3) for j in range(N)] for i, v in enumerate(vs)],
                                "Coincident indicators should all move together; low correlations mean one common factor is a poor summary.")))
    ev = np.linalg.eigvalsh(np.cov(Z.T))[::-1]
    bn_tab, kbn = W.bai_ng(Z, min(3, N - 1))
    tabs.append(W.step(1, table("How many common factors?", ["Factor", "Eigenvalue", "Share of variance (%)", "Cumulative (%)"],
                                [[j + 1, f(ev[j], 3), f(100 * ev[j] / ev.sum(), 1), f(100 * ev[:j + 1].sum() / ev.sum(), 1)] for j in range(N)],
                                f"The Bai-Ng IC_p2 criterion (next table) chooses {kbn}, but it is designed for large panels and is unreliable with only {N} indicators. "
                                "The Kim-Nelson/Chauvet model uses one factor for the business cycle; a dominant first eigenvalue supports that.")))
    tabs.append(W.step(1, bn_tab))
    # step 2: DFM and regime number
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dfm = sm.tsa.DynamicFactor(Z, k_factors=1, factor_order=2, error_order=1)
        dres = dfm.fit(disp=False, maxiter=1000)
    fac = np.asarray(dres.smoothed_state[0], float)
    pn = list(dfm.param_names)
    lam = np.array([dres.params[pn.index(f"loading.f1.y{i + 1}")] for i in range(N)])
    lse = np.array([dres.bse[pn.index(f"loading.f1.y{i + 1}")] for i in range(N)])
    sgn = 1.0 if lam.sum() >= 0 else -1.0
    fac, lam = sgn * fac, sgn * lam
    pc1 = Z @ np.linalg.eigh(np.cov(Z.T))[1][:, -1]
    pc1 *= np.sign(np.corrcoef(pc1, fac)[0, 1])
    lrows = [[v, f(lam[i], 4), f(lse[i], 4), f(lam[i] / lse[i], 3), f(1 - dres.params[pn.index(f"sigma2.y{i + 1}")], 3)] for i, v in enumerate(vs)]
    lrows += [["Factor AR(1) coefficient", f(sgn ** 0 * dres.params[pn.index("L1.f1.f1")], 4), f(dres.bse[pn.index("L1.f1.f1")], 4), None, None],
              ["Factor AR(2) coefficient", f(dres.params[pn.index("L2.f1.f1")], 4), f(dres.bse[pn.index("L2.f1.f1")], 4), None, None]]
    tabs.append(W.step(2, table("Step one: dynamic factor model (one factor, AR(2) factor, AR(1) idiosyncratic errors)", ["Indicator / parameter", "Loading", "s.e.", "z", "Share explained by the factor (approx.)"], lrows,
                                f"Indicators are standardised. Maximum likelihood with the Kalman filter; log likelihood {f(dres.llf, 2)}. "
                                f"Correlation of the smoothed factor with the first principal component: {f(np.corrcoef(fac, pc1)[0, 1], 3)}.")))
    yy = pd.Series(fac)

    def factory(kk, sv=False, od=order, series=yy):
        if kk == 1:
            from statsmodels.tsa.ar_model import AutoReg
            return AutoReg(series, lags=od, trend="c").fit() if od > 0 else sm.OLS(series.to_numpy(), np.ones(len(series))).fit()
        if od == 0:
            return sm.tsa.MarkovRegression(series, k_regimes=kk, trend="c", switching_variance=sv)
        return sm.tsa.MarkovAutoregression(series, k_regimes=kk, order=od, switching_ar=False, switching_variance=sv)
    res = _ms_fit_starts(factory(k), fac)

    def factory2(kk, **kw):
        m_ = factory(kk, **kw)
        return m_ if kk == 1 else _MSWrap(m_, fac)
    pre, post = _sm_paper_tables(res, factory2, fac, labels, 3, ref, refv)
    for t_ in pre[1:]:
        tabs.append(W.step(2, t_))
    # step 3: switching model
    mt, mch, smp = _ms_tables(res, k, labels, fac, "factor")
    mt[0]["title"] = f"Step two: Markov-switching AR({order}) for the factor, switching mean"
    for t_ in mt:
        tabs.append(W.step(3, t_))
    lo, mus = _ms_low_regime(res, k)
    lab_s = labels[-len(smp):]
    series = [(f"probability of the low-growth regime", smp[:, lo])]
    if ref:
        series.append((ref, refv[-len(smp):]))
    charts.append(chart("Smoothed probability of the low-growth (recession) regime", lab_s, series, "", "probability"))
    charts.append(chart("Common factor and first principal component", labels, [("DFM factor", fac), ("first principal component", pc1)], "", "standard units"))
    charts += mch[1:]
    # step 4: diagnostics (RCM, dating, residuals, NBER comparison)
    for t_ in post:
        tabs.append(W.step(4, t_))
    if ref:
        r_ = refv[-len(smp):] > .5
        pr = smp[:, lo]
        qps = float(2 * np.mean((pr - r_) ** 2))
        # turning points: start of each low-regime spell against each NBER peak
        def starts(b):
            return [i for i in range(1, len(b)) if b[i] and not b[i - 1]]
        def ends(b):
            return [i for i in range(1, len(b)) if not b[i] and b[i - 1]]
        s_ms, s_nb, e_ms, e_nb = starts(pr > .5), starts(r_), ends(pr > .5), ends(r_)
        trow = []
        for a in s_nb:
            near = min(s_ms, key=lambda b: abs(b - a)) if s_ms else None
            if near is None or abs(near - a) > 4:
                trow.append([lab_s[a - 1] if a > 0 else lab_s[a], "not detected (no model peak within 4 periods)", None])
            else:
                trow.append([lab_s[a - 1] if a > 0 else lab_s[a], lab_s[near - 1], near - a])
        tabs.append(W.step(4, table(f"Turning points: recession starts by the model against {ref}", [f"{ref} peak", "Model peak", "Lead (-) or lag (+) in periods"], trow,
                                    f"A model peak is the last period before the low-growth probability rises above 0.5. Quadratic probability score against {ref}: {f(qps, 3)} (0 is perfect). "
                                    "The model's signal comes with a delay in real time; these are smoothed (full-sample) probabilities.")))
    # step 5: robustness
    rb = [_ms_summary_row(f"Baseline: DFM factor, MS-AR({order}), {k} regimes", res, k, refv)]
    alts = [("First principal component instead of the DFM factor", lambda: _ms_fit_starts(factory(k, series=pd.Series(pc1)), pc1, 2), k),
            ("Switching variance as well as mean", lambda: _ms_fit_starts(factory(k, sv=True), fac, 2), k),
            ("No autoregressive terms (MS mean only)", lambda: _ms_fit_starts(factory(k, od=0), fac, 2), k),
            (f"MS-AR({order}) on {vs[0]} alone (Hamilton 1989)", lambda: _ms_fit_starts(factory(k, series=pd.Series(Z[:, 0])), Z[:, 0], 2), k)]
    if k == 2:
        alts.append(("Three regimes", lambda: _ms_fit_starts(factory(3), fac, 2), 3))
    for lab_, fn, kk in alts:
        try:
            rb.append(_ms_summary_row(lab_, fn(), kk, refv))
        except Exception:
            rb.append([lab_] + [None] * (7 if ref else 6))
    head = ["Specification", "Log likelihood", "RCM", "Mean in low regime", "Mean in high regime", "Low-regime duration", "Regime switches"] + ([f"Concordance with {ref}"] if ref else [])
    tabs.append(W.step(5, table("Robustness of the regimes", head, rb,
                                "Log likelihoods are comparable only within the same series. A one-step (joint) estimate as in Kim and Nelson (1998) and Chauvet (1998) is not run here; "
                                "Camacho, Perez-Quiros and Poncela (2018) find the two-step approach gives very similar probabilities.")))
    summary = [stat("Observations", T), stat("Indicators", N), stat("Regimes", k), stat("Low-regime mean of the factor", mus[lo], 3),
               stat("Regime classification measure", D.rcm(smp), 1), stat("Log likelihood (switching model)", res.llf, 2)]
    notes = ["Workflow: unit roots, correlations and the number of factors, the dynamic factor model (step one), regime-number tests, the Markov-switching model for the factor (step two), "
             "regime classification, dating, residual checks and comparison with the reference cycle, and robustness to the factor estimate, switching variance, AR order, a single indicator and three regimes.",
             "Two-step MS-DFM: the common factor is estimated first, then a Markov-switching autoregression is fitted to it (Diebold and Rudebusch 1996; Camacho, Perez-Quiros and Poncela 2018)."]
    return result("ms_dfm", "Business-cycle regimes workflow (Markov-switching dynamic factor model)", T, summary, tabs, charts, notes + _collapse_notes(res))
