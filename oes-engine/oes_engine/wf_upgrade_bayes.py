"""Full paper chains for the remaining Bayesian and Markov-switching models (batch 8, part 2).

The model's own tables stay first and unchanged: most of these models already report convergence diagnostics and a
prior-sensitivity table. After them come the econometric steps a paper also reports: pre-tests on the data (unit-root
tests for time series, cross-sectional dependence and panel unit roots for panels, descriptives and collinearity for
cross-sections), residual diagnostics of the frequentist counterpart where the model reports none, and a robustness
table that re-runs the model with one change per row: another prior, another lag length or link, one regressor fewer,
and halves or trimmed versions of the sample."""
import numpy as np
import pandas as pd
from scipy import stats

from . import diagnostics as D
from .core import f, table, test_row, tests_table
from .wf_upgrade import _as_list, _strip, alt, fewer_draws, halves, lags_pm, ts_pretests
from .wf_upgrade_causal import _half_rows, ols_benchmark_diag as _olsb, rows_key
from .wf_upgrade_micro import _drop_last, _trim_top, binary_diag, both, count_diag, micro_pre, summary_key, table_rows_key
from .wf_upgrade_panel import panel_diag_rows, panel_pre
from .wf_upgrade_ts import _var_diag, lp_diag


def ols_benchmark_diag(title):
    """OLS residual diagnostics of the regression behind a Bayesian model (heteroskedasticity, normality, RESET)."""
    inner = _olsb(title)

    def diag(df, s, base):
        out = inner(df, s, base)
        for t in out:
            t["rows"] = [r for r in t["rows"] if not str(r[0]).startswith("R-squared of the linear benchmark")]
            t["note"] = ("A rejected RESET means the mean is nonlinear in the regressors; heteroskedastic or non-normal errors mean the "
                         "normal likelihood behind the posterior is misspecified, which leaves posterior means usable but understates their spread.")
        return out
    return diag


def named_key(prefix, names, col=1, label=None):
    """Values of the rows named in names(s) in the model's table whose title starts with prefix (rows may be sorted
    differently in each run)."""
    def key(r, s):
        for tb in r.get("tables", []):
            if tb["title"].startswith("Step "):
                continue
            if _strip(tb["title"]).startswith(prefix):
                c = col if isinstance(col, int) else tb["columns"].index(col)
                d = {str(rw[0]): rw[c] for rw in tb["rows"]}
                return [(f"{v}: {label or tb['columns'][c]}", d.get(v)) for v in names(s)]
        return []
    return key


def _trim_ends(df, s, share=0.1):
    time = s.get("time")
    if not time or time not in df:
        return []
    from .wf_upgrade import time_order
    d = time_order(df, time).reset_index(drop=True)
    k = max(int(len(d) * share), 2)
    if len(d) - k < 30:
        return []
    return [(f"Without the first {k} periods", d.iloc[k:].reset_index(drop=True), s),
            (f"Without the last {k} periods", d.iloc[:-k].reset_index(drop=True), s)]


def changepoint_diag(df, s, base):
    """Residual diagnostics of the most probable segmentation (regime means, or regime regressions)."""
    y, time = s["y"], s.get("time")
    from .wf_upgrade import time_order
    d = time_order(df, time).reset_index(drop=True) if time and time in df else df.reset_index(drop=True)
    seg = None
    for tb in base.get("tables", []):
        if _strip(tb["title"]).startswith("Most probable segmentation"):
            seg = tb
    if seg is None:
        return []
    lab = d[time].astype(str).tolist() if time else [str(i) for i in range(len(d))]
    Y = pd.to_numeric(d[y], errors="coerce").to_numpy(float)
    xs = _as_list(s.get("x"))
    e = np.full(len(Y), np.nan)
    for per in dict.fromkeys(str(rw[1]) for rw in seg["rows"]):
        a, _, b = per.partition(" to ")
        if a not in lab or b not in lab:
            return []
        i, j = lab.index(a), lab.index(b) + 1
        X = np.column_stack([np.ones(j - i)] + [pd.to_numeric(d[v], errors="coerce").to_numpy(float)[i:j] for v in xs])
        bb = np.linalg.lstsq(X, Y[i:j], rcond=None)[0]
        e[i:j] = Y[i:j] - X @ bb
    e = e[~np.isnan(e)]
    tab = D.resid_tests(e[:, None], [y], title="Residual diagnostics of the most probable segmentation")
    tab["note"] = ("Autocorrelation left in the residuals after allowing for the breaks suggests persistence the change-point model "
                   "treats as breaks, or breaks it has missed.")
    return [tab]


def bayes_ms_diag(df, s, base):
    """A frequentist check of the regime split: Hamilton's model by maximum likelihood, and the linearity test of
    the model with one regime against two."""
    import statsmodels.api as sm
    from .wf_upgrade import time_order
    y, time = s["y"], s.get("time")
    d = time_order(df, time) if time and time in df else df
    Y = pd.to_numeric(d[y], errors="coerce").dropna().to_numpy(float)
    rows = []
    try:
        ms = sm.tsa.MarkovRegression(Y, k_regimes=2, trend="c", switching_variance=str(s.get("switching_variance") or "yes").lower() in ("yes", "true", "1")).fit(disp=False)
        lin = sm.OLS(Y, np.ones(len(Y))).fit()
        lr = 2 * (ms.llf - lin.llf)
        rows.append([f"Likelihood ratio, two regimes against one (maximum likelihood)", f(lr, 4), None,
                     "the distribution is non-standard (nuisance parameters unidentified under H0); compare with Hansen (1992) or Garcia (1998) critical values, about 8 to 12 at 5%"])
        mu = np.asarray(ms.params)[2:4]
        rows.append(["Regime means by maximum likelihood", f"{f(mu.min(), 4)} and {f(mu.max(), 4)}", None, "compare with the posterior means above"])
    except Exception:
        pass
    lb = D.resid_tests((Y - Y.mean())[:, None], [y], title="x")["rows"][:1]
    rows += [[f"{r[0]} (series before switching)"] + list(r[1:]) for r in lb]
    return [tests_table(rows, "Frequentist checks of the regime model",
                        "Strong autocorrelation in the series is what a regime model explains; the ML fit checks the posterior against the likelihood.")] if rows else []


def _ts(s, *keys):
    out = []
    for k in keys:
        out += _as_list(s.get(k))
    return list(dict.fromkeys(v for v in out if v))


def bma_names(s):
    return _as_list(s.get("x"))[:6]


def shrink_names(s):
    return _as_list(s.get("x"))[:6]


CONFIG = {
    "bayes_reg": dict(pre=lambda df, s: micro_pre(df, s, dist=False), diag=ols_benchmark_diag("Diagnostics of the regression by OLS (heteroskedasticity, normality, functional form)"),
                      variants=lambda df, s: [alt(df, s, "Normal prior (s.d. 10)", prior="normal", prior_sd=10), alt(df, s, "Gibbs sampler", method="gibbs")]
                      + _drop_last(df, s) + _half_rows(df, s) + _trim_top(df, s, s["y"]),
                      key=rows_key(5, prefix="Posterior of the coefficients"),
                      note="Posterior means under another prior and sampler, one regressor fewer, halves of the sample and without the top 1% of the outcome."),
    "blp": dict(pre=lambda df, s: ts_pretests(df, s, _ts(s, "y", "shock", "contemp", "controls")), diag=lp_diag,
                variants=lambda df, s: lags_pm(df, s, default=4) + [alt(df, s, "Smoother prior (tau halved)", tau=float(s.get("tau") or 0.0619) / 2),
                                                                   alt(df, s, "Looser prior (tau doubled)", tau=float(s.get("tau") or 0.0619) * 2)] + _trim_ends(df, s),
                key=lambda r, s: [(f"Posterior mean, h = {rw[0]}", rw[3]) for tb in r["tables"][:1] for rw in tb["rows"] if str(rw[0]) in ("1", "4", "8", "12")],
                note="Posterior responses with one lag more or fewer, a tighter or looser smoothness prior and without the first or last tenth of the sample."),
    "sign_bvar": dict(pre=lambda df, s: ts_pretests(df, s, _ts(s, "vars")),
                      diag=lambda df, s, base: _var_diag(df, s, _ts(s, "vars"), int(s.get("lags") or 4)),
                      variants=lambda df, s: [(l, d, fewer_draws(sv, 500)) for l, d, sv in lags_pm(df, s, default=4)
                                              + [alt(df, s, "Tighter prior (lambda1 0.1)", lambda1=0.1), alt(df, s, "Looser prior (lambda1 0.5)", lambda1=0.5),
                                                 alt(df, s, "Restrictions for 1 period", restrict_horizon=1),
                                                 alt(df, s, f"Restrictions for {2 * int(s.get('restrict_horizon') or 4)} periods", restrict_horizon=2 * int(s.get("restrict_horizon") or 4))] + _trim_ends(df, s)],
                      key=lambda r, s: [(str(rw[0]), rw[1]) for tb in r["tables"][:1] for rw in tb["rows"]
                                        if any(str(rw[0]).endswith(f"horizon {h}") for h in (0, 4, 8))][:9],
                      note="Median responses with one lag more or fewer, other prior tightness, restrictions held for one period or twice as long and without the first or last tenth of the sample (500 draws in the variants)."),
    "hier_panel": dict(pre=lambda df, s: panel_pre(df, dict(s, x=_as_list(s.get("x")) + _as_list(s.get("controls"))), [s["y"]] + _ts(s, "x", "controls")),
                       diag=lambda df, s, base: [tests_table(panel_diag_rows(df, s, s["y"], _ts(s, "x", "controls")), "Residual diagnostics of the fixed-effects regression",
                                                             "Serial correlation or cross-sectional dependence in the residuals is not modelled by the hierarchical prior.")],
                        variants=lambda df, s: [alt(df, s, "Strong pooling prior on the slope spread (scale 0.01)", scale_slope=0.01)]
                                              + ([alt(df, s, "Without controls", controls=[])] if _as_list(s.get("controls")) else [])
                                              + halves(df, s, "units") + halves(df, s),
                       key=both(summary_key(["Average slope", "Spread of slopes (median)"])),
                       note="The average slope and the spread of unit slopes under a strong pooling prior, without controls and on halves of the units and of the period."),
    "bma": dict(pre=lambda df, s: micro_pre(df, s, dist=False), diag=ols_benchmark_diag("Diagnostics of the regression with all candidates (OLS)"),
                variants=lambda df, s: [alt(df, s, lb, g=g) for g, lb in (("uip", "Unit-information prior (g = n)"), ("ric", "Risk-inflation prior (g = K squared)"))
                                        if g != (s.get("g") or "bric") and not (g == "uip" and (s.get("g") or "bric") == "bric" and len(df) >= len(_as_list(s.get("x"))) ** 2)]
                                       + ([alt(df, s, "Uniform model prior", model_prior="uniform")] if (s.get("model_prior") or "random") != "uniform" else [])
                                       + [alt(df, s, "Binomial model prior, expected size 3", model_prior="binomial", expected_size=3)] + _half_rows(df, s),
                key=named_key("Posterior inclusion probabilities", bma_names, 1),
                note="Posterior inclusion probabilities of the first six candidates under other g-priors and model priors and on halves of the sample."),
    "bayes_binary": dict(pre=micro_pre, diag=binary_diag,
                         variants=lambda df, s: [alt(df, s, "Probit link" if (s.get("link") or "logit") == "logit" else "Logit link", link="probit" if (s.get("link") or "logit") == "logit" else "logit"),
                                                 alt(df, s, "Tighter prior (s.d. 1)", prior_sd=1), alt(df, s, "Looser prior (s.d. 10)", prior_sd=10)]
                         + _drop_last(df, s) + _half_rows(df, s),
                         key=table_rows_key("Posterior of the average marginal effects", 1, 6),
                         note="Posterior average marginal effects under the other link, other priors, one regressor fewer and on halves of the sample."),
    "bayes_shrink": dict(pre=lambda df, s: micro_pre(df, dict(s, x=_as_list(s.get("x"))[:15]), dist=False),
                         diag=ols_benchmark_diag("Diagnostics of the regression with all regressors (OLS)"),
                         variants=lambda df, s: [(l, d, fewer_draws(sv, 1000)) for l, d, sv in
                                                 [alt(df, s, lb, prior=p) for p, lb in (("horseshoe", "Horseshoe prior"), ("lasso", "Bayesian lasso prior"), ("ridge", "Ridge prior"))
                                                  if p != (s.get("prior") or "horseshoe")] + _half_rows(df, s)],
                         key=named_key("Posterior of the coefficients", shrink_names, 1),
                         note="Posterior means of the first six regressors under the other shrinkage priors and on halves of the sample."),
    "changepoint": dict(pre=lambda df, s: ts_pretests(df, s, _ts(s, "y", "x")), diag=changepoint_diag,
                        variants=lambda df, s: [alt(df, s, "Fewer breaks expected (0.5)", expected_breaks=0.5), alt(df, s, "More breaks expected (2)", expected_breaks=2)]
                        + _trim_ends(df, s),
                        key=lambda r, s: summary_key(["Most probable number of breaks", "Posterior mean number of breaks"])(r, s)
                        + [("Most probable break after", rw[0]) for tb in r["tables"][1:2] for rw in tb["rows"][:1]],
                        note="The number and date of breaks with other prior expectations and without the first or last tenth of the sample."),
    "bayes_qr": dict(pre=lambda df, s: micro_pre(df, s, dist=False), diag=ols_benchmark_diag("Diagnostics of the mean regression (OLS): heteroskedasticity motivates quantile regression"),
                     variants=lambda df, s: [(l, d, fewer_draws(sv, 1000)) for l, d, sv in
                                             [alt(df, s, "No scale adjustment of the posterior", adjust="no"), alt(df, s, "Tighter prior (s.d. 1)", prior_sd=1)]
                                             + _drop_last(df, s) + _half_rows(df, s) + _trim_top(df, s, s["y"])],
                     key=lambda r, s: [(f"q = {rw[0]}: {rw[1]}", rw[2]) for tb in r["tables"][:1] for rw in tb["rows"] if str(rw[1]) != "const"][:6]
                     + [(f"q = {rw[0]}: {rw[1]}, posterior s.d.", rw[3]) for tb in r["tables"][:1] for rw in tb["rows"] if str(rw[1]) != "const"][:1],
                     note="Posterior slopes at each quantile without the scale adjustment, with a tighter prior, one regressor fewer, on halves of the sample and without the top 1% of the outcome."),
    "bsts": dict(pre=lambda df, s: ts_pretests(df, s, _ts(s, "y", "x")),
                 variants=lambda df, s: [(l, d, fewer_draws(sv, 800)) for l, d, sv in
                                         [alt(df, s, "Local level only" if (s.get("trend") or "level") == "trend" else "Local linear trend", trend="level" if (s.get("trend") or "level") == "trend" else "trend"),
                                          alt(df, s, "Tighter variance prior (scale 0.001)", prior_scale=0.001), alt(df, s, "Looser variance prior (scale 0.1)", prior_scale=0.1)] + _trim_ends(df, s)],
                 key=lambda r, s: rows_key(3, prefix="Posterior of the standard deviations")(r, s) + [("Forecast +1", rw[1]) for tb in r["tables"] if _strip(tb["title"]).startswith("Forecast") for rw in tb["rows"][:1]],
                 note="Component standard deviations and the one-step forecast with the other trend, other variance priors and without the first or last tenth of the sample."),
    "bayes_count": dict(pre=micro_pre, diag=lambda df, s, base: count_diag(df, dict(s, family="negbin" if (s.get("family") or "nbinom") == "nbinom" else "poisson"), base),
                        variants=lambda df, s: [alt(df, s, "Poisson" if (s.get("family") or "nbinom") == "nbinom" else "Negative binomial", family="poisson" if (s.get("family") or "nbinom") == "nbinom" else "nbinom"),
                                                alt(df, s, "Tighter prior (s.d. 1)", prior_sd=1)] + _drop_last(df, s) + _half_rows(df, s) + _trim_top(df, s, s["y"]),
                        key=lambda r, s: [(f"{rw[0]}: rate ratio", rw[3]) for tb in r["tables"][:1] for rw in tb["rows"] if str(rw[0]) != "const"][:6],
                        note="Posterior rate ratios under the other distribution, a tighter prior, one regressor fewer, halves of the sample and without the top 1% of counts."),
    "ms_tvtp": dict(pre=lambda df, s: ts_pretests(df, s, _ts(s, "y", "driver")),
                    variants=lambda df, s: [alt(df, s, "Driver not lagged" if (s.get("lag_driver") or "yes") == "yes" else "Driver lagged", lag_driver="no" if (s.get("lag_driver") or "yes") == "yes" else "yes"),
                                            alt(df, s, "Common variance" if (s.get("switching_variance") or "yes") == "yes" else "Switching variance",
                                                switching_variance="no" if (s.get("switching_variance") or "yes") == "yes" else "yes")] + _trim_ends(df, s),
                    key=summary_key(["Mean, high-growth", "Mean, low-growth", "LR vs constant", "LR p-value"]),
                    note="Regime means and the test against constant probabilities with the driver unlagged, a common variance and without the first or last tenth of the sample."),
    "bayes_ms": dict(pre=lambda df, s: ts_pretests(df, s, _ts(s, "y", "x")), diag=bayes_ms_diag,
                     variants=lambda df, s: [(l, d, fewer_draws(sv, 1500)) for l, d, sv in
                                             [alt(df, s, "Switching variance" if (s.get("switching_variance") or "yes") == "no" else "Common variance",
                                                  switching_variance="yes" if (s.get("switching_variance") or "yes") == "no" else "no"),
                                              alt(df, s, f"AR({int(s.get('ar') or 0) + 1}) dynamics", ar=int(s.get("ar") or 0) + 1)] + _trim_ends(df, s)],
                     key=lambda r, s: [(f"{rw[0]}: level", rw[2]) for tb in r["tables"][:1] for rw in tb["rows"] if "ntercept" in str(rw[1]) or "Level at the mean" in str(rw[1])][:2]
                     + [(str(rw[0]), rw[1]) for tb in r["tables"][1:2] for rw in tb["rows"] if str(rw[0]) in ("1 -> 1", "2 -> 2")],
                     note="Regime levels and staying probabilities with the variance switching or not, an extra autoregressive lag and without the first or last tenth of the sample (1,500 draws in the variants)."),
    "bayes_mc": dict(pre=lambda df, s: [micro_pre(df, dict(s, y=s["state"], x=[]), dist=True)[i] for i in range(2)],
                     variants=lambda df, s: [alt(df, s, "Jeffreys prior (0.5)", prior=0.5), alt(df, s, "Stronger prior (5)", prior=5)]
                     + halves(df, dict(s, unit=s.get("id")), "units") + halves(df, s),
                     key=lambda r, s: [(f"{rw[0]} -> {rw[1]}", rw[4]) for tb in r["tables"][:1] for rw in tb["rows"]][:4] + summary_key(["Shorrocks mobility"])(r, s),
                     note="Posterior transition probabilities and mobility under other priors, on halves of the units and on each half of the period."),
}

for _c in CONFIG.values():
    _c["add_only"] = True
