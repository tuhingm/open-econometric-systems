"""Open Econometric Systems estimation engine.

Pure Python (NumPy, pandas, SciPy, statsmodels, scikit-learn, XGBoost), so the same code runs on a server, on a laptop
and in the browser under Pyodide. Entry points:

    run(model_id, csv_text, spec)   -> dict (or JSON string with run_json) in the common result format (core.py)
    catalog()                       -> list of the models with their input fields and the guide example
    prepare(df, ops)                -> data frame after the data operations (lags, differences, logs, growth, sample)
"""
import json
import warnings

import numpy as np
import pandas as pd

from . import bayes, bayes_extra, bayes_more, breaks, causal, causal_extra, lp, markov, micro, ml, panel, pthreshold, pvar, smooth, statespace_var, svar, tar, timeseries, ts_extra
from . import panel_extra, ml_extra
from . import panel_more, ts_more
from . import wf_var
from . import wf_trend
from . import wf_nonlin
from . import wf_upgrade
from . import wf_upgrade_ts
from . import wf_upgrade_panel
from . import ts_connect
from . import wf_upgrade_causal
from . import wf_upgrade_micro
from . import wf_upgrade_bayes
from . import wf_upgrade_fin
from . import wf_upgrade_stat
from . import wf_upgrade_dec
from . import ecb_methods
from . import wf_upgrade_ecb
from . import wf9_ts
from . import wf9_macro
from . import wf9_panel
from . import wf9_causal
from . import wf9_micro
from . import wf9_more
from . import finance, nonparam, productivity
from . import stat_registry
from .core import OESError, read_csv, time_order, start_test_log, stop_test_log
from .report import frame, plot, show, summary, tables
from .interpret import enrich, explain
from . import _fitstats

__version__ = "1.22.0"

# field helpers -------------------------------------------------------------------------------------------------
def col(key, label, required=True, help=""):
    return {"key": key, "label": label, "type": "col", "required": required, "help": help}


def cols(key, label, required=True, help=""):
    return {"key": key, "label": label, "type": "cols", "required": required, "help": help}


def num(key, label, default, help=""):
    return {"key": key, "label": label, "type": "num", "default": default, "help": help}


def txt(key, label, default="", help=""):
    """A short free-text input (a name rather than a number)."""
    return {"key": key, "label": label, "type": "str", "default": default, "help": help}


def sel(key, label, options, default, help=""):
    return {"key": key, "label": label, "type": "select", "options": options, "default": default, "help": help}


TIME = col("time", "Time / date column (sorts the data)", required=False)
UNIT = col("unit", "Unit (entity) identifier")
PTIME = col("time", "Time identifier")
PCOV = sel("cov", "Standard errors", [["clustered", "Clustered by unit"], ["robust", "Robust (White)"], ["unadjusted", "Conventional"],
                                      ["dk", "Driscoll-Kraay"]], "clustered")
BW = num("bandwidth", "Driscoll-Kraay bandwidth (blank = automatic)", "")

TS = "time-series-guide/examples/"
PD = "panel-data-guide/examples/"
CI = "causal-inference-guide/examples/"
MLD = "ml-guide/examples/"
_HP_B = ["lnox", "rooms", "dist", "radial", "proptax", "stratio", "lowstat", "lcrime"]
_HP_X = _HP_B + ["sq_" + b for b in _HP_B] + [a + "_x_" + b for i, a in enumerate(_HP_B) for b in _HP_B[i + 1:]]   # 44 regressors of hprice2_poly.csv
ME = "microeconometrics-guide/examples/"
LAG4 = [1, 2, 3, 4]

MODELS = [
    # ------------------------------------------------------------------ time series
    dict(id="ols", group="Time series", name="OLS with diagnostics", guide="time-series-guide/ols.html", fn=timeseries.ols,
         fields=[col("y", "Dependent variable"), cols("x", "Explanatory variables"), TIME,
                 sel("cov", "Standard errors", [["HC1", "Robust HC1"], ["HC0", "Robust HC0"], ["HC2", "Robust HC2"], ["HC3", "Robust HC3"],
                                                 ["HAC", "Newey-West HAC"], ["nonrobust", "Conventional"]], "HC1"),
                 num("hac_lags", "HAC lags", 4)],
         example=dict(file=TS + "returns.csv", spec=dict(y="sp500_return", x=["ip_growth", "d_fedfunds", "d_credit_spread"], time="date", cov="HC1"))),
    dict(id="ardl", group="Time series", name="ARDL bounds test", guide="time-series-guide/ardl.html", fn=timeseries.ardl,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors"), TIME, num("max_lag", "Maximum lag of y", 4),
                 num("max_order", "Maximum lag of regressors", 4), sel("ic", "Lag selection", [["aic", "AIC"], ["bic", "BIC"], ["hqic", "HQIC"]], "aic"),
                 sel("case", "Bounds-test case", [["3", "3: unrestricted constant"], ["2", "2: restricted constant"], ["5", "5: unrestricted trend"],
                                                  ["4", "4: restricted trend"], ["1", "1: no deterministic terms"]], "3")],
         example=dict(file=TS + "yield.csv", spec=dict(y="yield_10y", x=["inflation", "gdp_growth", "unemployment"], time="date"))),
    dict(id="nardl", group="Time series", name="Nonlinear ARDL (NARDL)", guide="time-series-guide/nardl.html", fn=timeseries.nardl,
         fields=[col("y", "Dependent variable"), cols("x", "Asymmetric regressor(s)"), cols("controls", "Symmetric controls", required=False), TIME,
                 num("max_lag", "Maximum lag of y", 4), num("max_order", "Maximum lag of regressors", 4),
                 sel("ic", "Lag selection", [["aic", "AIC"], ["bic", "BIC"]], "aic"), sel("case", "Bounds-test case", [["3", "3"], ["2", "2"], ["5", "5"]], "3")],
         example=dict(file=TS + "passthrough.csv", spec=dict(y="baa_yield", x=["fedfunds"], time="date", max_lag=6, max_order=6))),
    dict(id="var", group="Time series", name="Vector autoregression (VAR)", guide="time-series-guide/var.html", fn=timeseries.var,
         fields=[cols("vars", "Variables (Cholesky order)"), TIME, sel("transform", "Transformation", [["levels", "Levels (as given)"], ["diff", "First differences"]], "levels"),
                 num("max_lags", "Maximum lag for selection", 8), num("lags", "Lag order (blank = selected)", ""),
                 sel("ic", "Lag selection", [["aic", "AIC"], ["bic", "BIC"], ["hqic", "HQIC"], ["fpe", "FPE"]], "aic"), num("horizon", "IRF horizon", 12)],
         example=dict(file=TS + "prices.csv", spec=dict(vars=["log_sp500", "log_indpro"], time="date", transform="diff", max_lags=12))),
    dict(id="vecm", group="Time series", name="Vector error correction (VECM)", guide="time-series-guide/vecm.html", fn=timeseries.vecm,
         fields=[cols("vars", "Variables"), TIME,
                 sel("deterministic", "Deterministic terms", [["ci", "Constant in the cointegrating relation"], ["co", "Constant outside"],
                                                               ["li", "Trend in the cointegrating relation"], ["lo", "Linear trend outside"], ["n", "None"]], "ci"),
                 num("max_lags", "Maximum lag for selection", 8), num("lags", "Lags in differences (blank = selected)", ""),
                 num("rank", "Cointegration rank (blank = trace test)", ""), num("horizon", "IRF horizon", 12)],
         example=dict(file=TS + "rates.csv", spec=dict(vars=["yield_10y", "yield_1y"], time="date", deterministic="ci"))),
    dict(id="iv_gmm", group="Time series", name="2SLS and GMM", guide="time-series-guide/gmm.html", fn=timeseries.iv_gmm,
         fields=[col("y", "Dependent variable"), cols("endog", "Endogenous regressors"), cols("instruments", "Excluded instruments"),
                 cols("exog", "Exogenous regressors (included)", required=False), TIME,
                 sel("method", "Estimator", [["2sls", "2SLS"], ["gmm", "Two-step efficient GMM"]], "2sls"),
                 sel("cov", "Standard errors", [["kernel", "HAC (Bartlett)"], ["robust", "Robust"], ["unadjusted", "Conventional"]], "kernel"),
                 num("bandwidth", "HAC bandwidth", 4)],
         example=dict(file=TS + "taylor.csv",
                      ops=[dict(op="lag", vars=["fedfunds", "inflation", "output_gap"], lags=LAG4, time="date"),
                           dict(op="sample", time="date", start="1979Q3", end="2007Q4")],
                      spec=dict(y="fedfunds", endog=["inflation", "output_gap"], exog=["fedfunds_l1"], time="date",
                                instruments=["inflation_l1", "inflation_l2", "inflation_l3", "inflation_l4", "output_gap_l1", "output_gap_l2",
                                             "output_gap_l3", "output_gap_l4", "fedfunds_l2"], method="gmm", cov="kernel", bandwidth=4))),
    dict(id="lp", group="Time series", name="Local projections (impulse responses)", guide="time-series-guide/lp.html", fn=lp.lp,
         fields=[col("y", "Response variable"), col("shock", "Shock variable"),
                 cols("contemp", "Contemporaneous controls (ordered before the shock)", required=False),
                 cols("controls", "Other controls (lags only)", required=False),
                 cols("instrument", "Instrument(s) for the shock (LP-IV)", required=False), TIME,
                 num("lags", "Lags of every variable", 4), num("horizon", "Horizon", 12),
                 sel("outcome", "Outcome", [["level", "Level: y(t+h)"], ["diff", "Change since t-1: y(t+h) - y(t-1)"],
                                            ["cumsum", "Cumulative sum: y(t) + ... + y(t+h)"]], "level"),
                 sel("scale", "Size of the shock", [["unit", "One unit"], ["sd", "One standard deviation"]], "unit"),
                 sel("cov", "Standard errors", [["hac", "Newey-West HAC"], ["robust", "Robust (HC1)"]], "hac"),
                 num("bandwidth", "HAC bandwidth (blank = horizon + 1)", ""),
                 sel("lag_augment", "Lag augmentation", [["no", "No"], ["yes", "Yes (one extra lag, robust errors)"]], "no")],
         example=dict(file=TS + "returns.csv",
                      spec=dict(y="ip_growth", shock="d_credit_spread", contemp=["sp500_return"], controls=["d_fedfunds"], outcome="cumsum",
                                scale="sd", time="date", lags=6, horizon=24))),
    # ------------------------------------------------------------------ panel data
    dict(id="svar", group="Time series", name="Structural VAR (SVAR)", guide="time-series-guide/svar.html", fn=svar.svar,
         fields=[cols("vars", "Variables (in the order of the identification)"), col("shock", "Shock to trace (blank = the first variable)", required=False), TIME,
                 sel("identification", "Identification", [["cholesky", "Recursive (Cholesky ordering)"], ["longrun", "Long-run restrictions (Blanchard-Quah)"],
                                                          ["proxy", "External instrument (proxy-SVAR)"]], "cholesky"),
                 cols("instrument", "Instrument for the shock (proxy-SVAR only)", required=False),
                 sel("transform", "Transformation", [["levels", "Levels (as given)"], ["diff", "First differences"]], "levels"),
                 num("lags", "VAR lags (blank = chosen by AIC)", ""), num("horizon", "Horizon", 16), num("boot", "Bootstrap replications", 200),
                 sel("level", "Confidence band", [["95", "95%"], ["90", "90%"], ["68", "68%"]], "95"),
                 num("size", "Shock size (proxy-SVAR, in units of the shock variable)", 1)],
         example=dict(file=TS + "yield.csv", spec=dict(vars=["gdp_growth", "unemployment"], shock="gdp_growth", identification="longrun", time="date",
                                                       lags=4, horizon=20, boot=200))),
    dict(id="bp", group="Time series", name="Structural breaks (Bai-Perron)", guide="time-series-guide/bp.html", fn=breaks.breaks,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors that may change (blank = mean shifts only)", required=False), TIME,
                 sel("trim", "Trimming (minimum regime share)", [["0.15", "15% (up to 5 breaks)"], ["0.10", "10% (up to 8 breaks)"], ["0.20", "20% (up to 3 breaks)"],
                                                                 ["0.25", "25% (up to 2 breaks)"]], "0.15"),
                 num("max_breaks", "Maximum number of breaks", 5),
                 sel("select", "Choose the number of breaks by", [["bic", "BIC"], ["lwz", "LWZ"], ["sequential", "Sequential supF(l+1|l) tests"],
                                                                 ["udmax", "UDmax, then sequential"]], "bic")],
         example=dict(file=TS + "yield.csv", spec=dict(y="inflation", time="date", trim="0.15", max_breaks=5, select="bic"))),
    dict(id="tar", group="Time series", name="Threshold regression (TAR / SETAR)", guide="time-series-guide/tar.html", fn=tar.tar,
         fields=[col("y", "Dependent variable"), cols("x", "Other regressors (blank = lags only)", required=False),
                 col("threshold", "Threshold variable (blank = lag of the dependent variable: SETAR)", required=False), TIME,
                 num("ar_lags", "Lags of the dependent variable", 1), num("delay", "Delay of the threshold variable", 1),
                 sel("search_delay", "Choose the delay by least squares", [["no", "No, use the delay above"], ["yes", "Yes, search 1 to the largest delay"]], "no"),
                 num("max_delay", "Largest delay to search", 4),
                 sel("trim", "Trimming (minimum regime share)", [["0.15", "15%"], ["0.10", "10%"], ["0.20", "20%"], ["0.25", "25%"]], "0.15"),
                 sel("max_thresholds", "Look for", [["2", "Up to two thresholds"], ["1", "One threshold"]], "2"),
                 num("boot", "Bootstrap replications", 199)],
         example=dict(file=TS + "yield.csv", spec=dict(y="inflation", time="date", ar_lags=2, search_delay="yes", max_delay=4, trim="0.15", max_thresholds="2", boot=199))),
    dict(id="str", group="Time series", name="Smooth-transition regression (LSTAR / ESTAR)", guide="time-series-guide/str.html", fn=smooth.smooth,
         fields=[col("y", "Dependent variable"), cols("x", "Other regressors (blank = lags only)", required=False),
                 col("transition", "Transition variable (blank = lag of the dependent variable)", required=False), TIME,
                 num("ar_lags", "Lags of the dependent variable", 1), num("delay", "Delay of the transition variable", 1),
                 sel("form", "Transition function", [["auto", "Choose by Terasvirta's tests"], ["logistic", "Logistic (LSTAR)"], ["exponential", "Exponential (ESTAR)"]], "auto"),
                 sel("trim", "Range for the location c (percentiles)", [["0.10", "10th to 90th"], ["0.15", "15th to 85th"], ["0.20", "20th to 80th"]], "0.10")],
         example=dict(file=TS + "taylor.csv", spec=dict(y="fedfunds", x=["inflation", "output_gap"], transition="output_gap", time="date", ar_lags=1, delay=3, form="auto", trim="0.10"))),
    dict(id="pols", group="Panel data", name="Pooled OLS", guide="panel-data-guide/pols.html", fn=panel.pols,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors"), UNIT, PTIME, PCOV, BW],
         example=dict(file=PD + "crime4.csv", spec=dict(y="lcrmrte", x=["lprbarr", "lprbconv", "lprbpris", "lavgsen", "lpolpc"], unit="county", time="year"))),
    dict(id="fe", group="Panel data", name="Fixed effects", guide="panel-data-guide/fe.html", fn=panel.fe,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors (time-varying)"), UNIT, PTIME,
                 sel("time_effects", "Time effects", [["no", "No"], ["yes", "Yes (two-way FE)"]], "no"), PCOV, BW],
         example=dict(file=PD + "wagepan.csv", spec=dict(y="lwage", x=["union", "married", "expersq"], unit="nr", time="year", time_effects="yes"))),
    dict(id="re", group="Panel data", name="Random effects", guide="panel-data-guide/re.html", fn=panel.re,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors"), UNIT, PTIME, PCOV, BW],
         example=dict(file=PD + "laborsupply.csv", spec=dict(y="lnhr", x=["lnwg", "kids", "age", "disab"], unit="id", time="year"))),
    dict(id="fd", group="Panel data", name="Panel in first differences", guide="panel-data-guide/diff.html", fn=panel.fd,
         fields=[col("y", "Dependent variable (levels)"), cols("x", "Regressors (levels)"), UNIT, PTIME,
                 sel("cov", "Standard errors", [["dk", "Driscoll-Kraay"], ["clustered", "Clustered by unit"], ["robust", "Robust"], ["unadjusted", "Conventional"]], "dk"),
                 num("bandwidth", "Driscoll-Kraay bandwidth (blank = automatic)", 2)],
         example=dict(file=PD + "gasoline.csv", spec=dict(y="lgaspcar", x=["lincomep", "lrpmg", "lcarpcap"], unit="country", time="year", bandwidth=2))),
    dict(id="fedk", group="Panel data", name="Fixed effects with Driscoll-Kraay errors", guide="panel-data-guide/fedk.html", fn=panel.fedk,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors"), UNIT, PTIME,
                 sel("time_effects", "Time effects", [["no", "No"], ["yes", "Yes (two-way FE)"]], "no"), num("bandwidth", "Bandwidth (blank = automatic)", 3)],
         example=dict(file=PD + "garrett.csv", ops=[dict(op="diff", vars=["trade"], unit="country", time="year")],
                      spec=dict(y="gdp_growth", x=["unem", "d_trade"], unit="country", time="year", bandwidth=3))),
    dict(id="pcse", group="Panel data", name="Panel-corrected standard errors (PCSE, Beck-Katz)", guide="panel-data-guide/pcse.html", fn=panel_extra.pcse,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors"), UNIT, PTIME,
                 sel("corr", "Serial correlation", [["none", "None (pooled OLS)"], ["ar1", "Common AR(1) (Prais-Winsten)"], ["psar1", "Panel-specific AR(1) (Prais-Winsten)"]], "none"),
                 sel("cov", "Cross-sectional structure", [["full", "Contemporaneous correlation and panel heteroskedasticity"], ["hetonly", "Panel heteroskedasticity only"]], "full"),
                 sel("unit_effects", "Unit effects", [["no", "No"], ["yes", "Yes (unit dummies)"]], "no")],
         example=dict(file=PD + "gasoline.csv", spec=dict(y="lgaspcar", x=["lincomep", "lrpmg", "lcarpcap"], unit="country", time="year", corr="ar1", cov="full"))),
    dict(id="fgls", group="Panel data", name="Feasible GLS (Parks-Kmenta)", guide="panel-data-guide/fgls.html", fn=panel_extra.fgls,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors"), UNIT, PTIME,
                 sel("panels", "Errors across units", [["iid", "Homoskedastic and independent"], ["het", "Panel heteroskedastic"],
                                                         ["corr", "Heteroskedastic and contemporaneously correlated (needs T >= N)"]], "het"),
                 sel("corr", "Serial correlation", [["none", "None"], ["ar1", "Common AR(1) (Prais-Winsten)"], ["psar1", "Panel-specific AR(1) (Prais-Winsten)"]], "none"),
                 sel("unit_effects", "Unit effects", [["no", "No"], ["yes", "Yes (unit dummies)"]], "no")],
         example=dict(file=PD + "gasoline.csv", spec=dict(y="lgaspcar", x=["lincomep", "lrpmg", "lcarpcap"], unit="country", time="year", panels="corr", corr="ar1"))),
    dict(id="diff_gmm", group="Panel data", name="Difference GMM (Arellano-Bond)", guide="panel-data-guide/gmm.html", fn=panel.diff_gmm,
         fields=[col("y", "Dependent variable"), cols("x", "Strictly exogenous regressors", required=False), UNIT, PTIME,
                 num("lags_y", "Lags of the dependent variable", 1), num("gmm_first", "First instrument lag", 2),
                 num("gmm_last", "Last instrument lag (blank = all)", ""), sel("collapse", "Collapse instruments", [["no", "No"], ["yes", "Yes"]], "no")],
         example=dict(file=PD + "employment.csv",
                      ops=[dict(op="lag", vars=["log_wage", "log_output"], lags=[1, 2], unit="firm", time="year"),
                           dict(op="lag", vars=["log_capital"], lags=[1, 2], unit="firm", time="year")],
                      spec=dict(y="log_emp", x=["log_wage", "log_wage_l1", "log_capital", "log_capital_l1", "log_capital_l2", "log_output",
                                                "log_output_l1", "log_output_l2"], unit="firm", time="year", lags_y=2))),
    dict(id="sys_gmm", group="Panel data", name="System GMM (Blundell-Bond)", guide="panel-data-guide/system-gmm.html", fn=panel_more.sys_gmm,
         fields=[col("y", "Dependent variable"), cols("x", "Exogenous regressors", required=False),
                 cols("endog", "Endogenous regressors (instrumented GMM-style)", required=False), UNIT, PTIME,
                 num("lags_y", "Lags of the dependent variable", 1), num("gmm_first", "First instrument lag", 2),
                 num("gmm_last", "Last instrument lag (blank = all)", ""), sel("collapse", "Collapse instruments", [["no", "No"], ["yes", "Yes"]], "no"),
                 sel("steps", "Estimator", [["two", "Two-step (Windmeijer standard errors)"], ["one", "One-step (robust standard errors)"]], "two"),
                 sel("time_dummies", "Time dummies", [["yes", "Yes"], ["no", "No"]], "yes"),
                 sel("equations", "Equations", [["system", "System (differences and levels)"], ["difference", "Differences only (Arellano-Bond, for comparison)"]], "system")],
         example=dict(file=PD + "employment.csv",
                      spec=dict(y="log_emp", x=[], endog=["log_wage", "log_capital"], unit="firm", time="year", lags_y=1, gmm_last=3, collapse="no", steps="two"))),
    dict(id="mg", group="Panel data", name="Mean group and CCE mean group", guide="panel-data-guide/mg.html", fn=panel.mg,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors"), UNIT, PTIME,
                 sel("method", "Estimator", [["mg", "Mean group (Pesaran-Smith)"], ["cce", "CCE mean group (Pesaran 2006)"]], "mg"),
                 sel("trend", "Unit trends (MG)", [["no", "No"], ["yes", "Yes"]], "no")],
         example=dict(file=PD + "growth_saving.csv", ops=[dict(op="growth", vars=["gdp"], unit="country", time="year")],
                      spec=dict(y="g_gdp", x=["sr"], unit="country", time="year", method="mg"))),
    dict(id="amg", group="Panel data", name="Augmented mean group (AMG)", guide="panel-data-guide/amg.html", fn=panel_more.amg,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors"), UNIT, PTIME,
                 sel("cdp", "Common dynamic process", [["regressor", "Extra regressor in every unit (AMG)"], ["imposed", "Imposed with a unit coefficient"]], "regressor"),
                 sel("trend", "Unit trends", [["no", "No"], ["yes", "Yes"]], "no")],
         example=dict(file=PD + "gasoline.csv", spec=dict(y="lgaspcar", x=["lincomep", "lrpmg", "lcarpcap"], unit="country", time="year", cdp="regressor"))),
    dict(id="pfmols", group="Panel data", name="Panel FMOLS and CCR (group-mean, Pedroni)", guide="panel-data-guide/panel-fmols.html", fn=panel_more.pfmols,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors (I(1), cointegrated with y)"), UNIT, PTIME,
                 sel("method", "Estimator shown first", [["fmols", "Fully modified OLS (FMOLS)"], ["ccr", "Canonical cointegrating regression (CCR)"]], "fmols"),
                 sel("trend", "Deterministic terms", [["c", "Unit constant"], ["ct", "Unit constant and trend"]], "c")],
         example=dict(file=PD + "gasoline.csv", spec=dict(y="lgaspcar", x=["lincomep", "lrpmg", "lcarpcap"], unit="country", time="year", method="fmols", trend="c"))),
    dict(id="gvar", group="Panel data", name="Global VAR (GVAR)", guide="panel-data-guide/gvar.html", fn=panel_more.gvar,
         fields=[cols("vars", "Variables of each country model"), UNIT, PTIME,
                 col("weights", "Size variable for the weights (blank = equal weights)", required=False),
                 num("p", "Lags of the domestic variables", 1), num("q", "Lags of the foreign variables", 1),
                 sel("form", "Variables in", [["levels", "Levels"], ["differences", "First differences"]], "levels"),
                 sel("trend", "Linear trend", [["no", "No"], ["yes", "Yes"]], "no"),
                 txt("shock_unit", "Shocked unit (blank = first unit)"), txt("shock_var", "Shocked variable (blank = first variable)"),
                 num("horizon", "Response horizon", 10)],
         example=dict(file=PD + "gvar_growth.csv", spec=dict(vars=["log_gdp_pc", "saving_rate"], unit="country", time="year", weights="output",
                                                             p=1, q=1, form="levels", trend="yes", shock_unit="USA", shock_var="log_gdp_pc", horizon=10))),
    dict(id="pmg", group="Panel data", name="Panel ARDL: PMG, MG and DFE", guide="panel-data-guide/pmg.html", fn=panel.pmg,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors"), UNIT, PTIME,
                 sel("method", "Main estimator", [["pmg", "Pooled mean group"], ["mg", "Mean group"], ["dfe", "Dynamic fixed effects"]], "pmg")],
         example=dict(file=PD + "cigar.csv", ops=[dict(op="demean", vars=["log_sales", "log_price", "log_income", "log_pimin"], time="year")],
                      spec=dict(y="dm_log_sales", x=["dm_log_price", "dm_log_income", "dm_log_pimin"], unit="state", time="year"))),
    dict(id="csardl", group="Panel data", name="Cross-sectionally augmented ARDL (CS-ARDL)", guide="panel-data-guide/csardl.html", fn=panel.csardl,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors"), UNIT, PTIME, num("pt", "Lags of the averages (blank = T^(1/3))", "")],
         example=dict(file=PD + "cigar.csv", spec=dict(y="log_sales", x=["log_price", "log_income", "log_pimin"], unit="state", time="year", pt=1))),
    dict(id="plp", group="Panel data", name="Panel local projections", guide="panel-data-guide/plp.html", fn=lp.plp,
         fields=[col("y", "Response variable"), col("shock", "Shock variable"),
                 cols("contemp", "Contemporaneous controls", required=False), cols("controls", "Other controls (lags only)", required=False), UNIT, PTIME,
                 num("lags", "Lags of every variable", 2), num("horizon", "Horizon", 8),
                 sel("effects", "Fixed effects", [["unit", "Unit effects"], ["twoway", "Unit and time effects"], ["none", "None (pooled)"]], "unit"),
                 sel("outcome", "Outcome", [["level", "Level: y(t+h)"], ["diff", "Change since t-1: y(t+h) - y(t-1)"],
                                            ["cumsum", "Cumulative sum: y(t) + ... + y(t+h)"]], "level"),
                 sel("scale", "Size of the shock", [["unit", "One unit"], ["sd", "One standard deviation"]], "unit"),
                 sel("cov", "Standard errors", [["clustered", "Clustered by unit"], ["dk", "Driscoll-Kraay"]], "clustered"), BW],
         example=dict(file=PD + "cigar.csv", ops=[dict(op="diff", vars=["log_price", "log_income"], unit="state", time="year")],
                      spec=dict(y="log_sales", shock="d_log_price", contemp=["d_log_income"], unit="state", time="year", lags=2, horizon=8,
                                effects="unit", cov="clustered", scale="sd"))),
    dict(id="pthresh", group="Panel data", name="Panel threshold regression (Hansen)", guide="panel-data-guide/pthresh.html", fn=pthreshold.pthresh,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors whose slopes change with the regime"),
                 cols("controls", "Controls (common slope)", required=False), col("threshold", "Threshold variable"), UNIT, PTIME,
                 num("trim", "Trimming (minimum regime share)", 0.05), num("grid", "Grid points", 100), num("boot", "Bootstrap replications", 300),
                 sel("max_thresholds", "Test for", [["2", "One and two thresholds"], ["1", "One threshold only"]], "2")],
         example=dict(file=PD + "crime4.csv", spec=dict(y="lcrmrte", x=["lprbarr"], controls=["lprbconv", "lavgsen"], threshold="lpolpc",
                                                      unit="county", time="year", trim=0.05, grid=100, boot=300))),
    # ------------------------------------------------------------------ causal inference
    dict(id="did", group="Causal inference", name="Difference-in-differences", guide="causal-inference-guide/did.html", fn=causal.did,
         fields=[col("outcome", "Outcome"), col("treat", "Treatment indicator (0/1, on when treated)"), col("unit", "Unit identifier"), col("time", "Time variable"),
                 num("boot", "Bootstrap replications", 199)],
         example=dict(file=CI + "castle_2007.csv", spec=dict(outcome="l_homicide", treat="castle_law", unit="state", time="year"))),
    dict(id="staggered", group="Causal inference", name="Staggered DiD (Callaway-Sant'Anna)", guide="causal-inference-guide/staggered.html", fn=causal.staggered,
         fields=[col("outcome", "Outcome"), col("treat", "Treatment indicator (0/1)"), col("unit", "Unit identifier"), col("time", "Time variable"),
                 num("boot", "Bootstrap replications", 199)],
         example=dict(file=CI + "castle.csv", spec=dict(outcome="l_homicide", treat="castle_law", unit="state", time="year"))),
    dict(id="its", group="Causal inference", name="Interrupted time series", guide="causal-inference-guide/its.html", fn=causal.its,
         fields=[col("outcome", "Outcome"), col("treat", "Intervention indicator (0 before, 1 after)"), col("time", "Time variable"),
                 col("unit", "Unit identifier (optional)", required=False)],
         example=dict(file=CI + "seatbelt.csv", spec=dict(outcome="deaths", treat="law", time="time"))),
    dict(id="iv", group="Causal inference", name="Instrumental variables (2SLS)", guide="causal-inference-guide/iv.html", fn=causal.iv,
         fields=[col("outcome", "Outcome"), col("treat", "Treatment (endogenous)"), cols("instruments", "Instrument(s)"), cols("controls", "Controls", required=False)],
         example=dict(file=CI + "card.csv", spec=dict(outcome="lwage", treat="educ", instruments=["nearc4"], controls=["exper", "black", "smsa", "south", "married"]))),
    dict(id="rdd", group="Causal inference", name="Regression discontinuity", guide="causal-inference-guide/rdd.html", fn=causal.rdd,
         fields=[col("outcome", "Outcome"), col("running", "Running variable"), num("cutoff", "Cutoff", 0),
                 col("treat", "Treatment (only for a fuzzy design)", required=False), cols("controls", "Covariates to check for continuity", required=False)],
         example=dict(file=CI + "close_elections.csv", spec=dict(outcome="score", running="demvoteshare", cutoff=0.5, controls=["lagdemvoteshare"]))),
    dict(id="scm", group="Causal inference", name="Synthetic control", guide="causal-inference-guide/scm.html", fn=causal.scm,
         fields=[col("outcome", "Outcome"), col("treat", "Treatment indicator (0/1)"), col("unit", "Unit identifier"), col("time", "Time variable")],
         example=dict(file=CI + "texas.csv", spec=dict(outcome="bmprison", treat="expansion", unit="state", time="year"))),
    dict(id="gsc", group="Causal inference", name="Generalized synthetic control", guide="causal-inference-guide/gsc.html", fn=causal.gsc,
         fields=[col("outcome", "Outcome"), col("treat", "Treatment indicator (0/1)"), col("unit", "Unit identifier"), col("time", "Time variable"),
                 num("boot", "Bootstrap replications", 199)],
         example=dict(file=CI + "castle_murder.csv", spec=dict(outcome="l_murder", treat="castle_law", unit="state", time="year"))),
    # ------------------------------------------------------------------ machine learning
    dict(id="lasso", group="Machine learning", name="LASSO", guide="ml-guide/lasso.html", fn=ml.lasso,
         fields=[col("y", "Outcome to predict"), cols("x", "Predictors"), col("time", "Time column (time-ordered validation)", required=False),
                 num("test_share", "Test share", 0.2)],
         example=dict(file=MLD + "econmath.csv", spec=dict(y="score", x=["age", "work", "study", "econhs", "colgpa", "hsgpa", "acteng", "actmth", "male",
                                                                        "calculus", "attexc", "attgood", "fathcoll", "mothcoll"]))),
    dict(id="ridge", group="Machine learning", name="Ridge", guide="ml-guide/ridge.html", fn=ml.ridge,
         fields=[col("y", "Outcome to predict"), cols("x", "Predictors"), col("time", "Time column (time-ordered validation)", required=False),
                 num("test_share", "Test share", 0.2)],
         example=dict(file=MLD + "wage2.csv", spec=dict(y="lwage", x=["hours", "IQ", "KWW", "educ", "exper", "tenure", "age", "married", "black", "south",
                                                                     "urban", "sibs", "brthord", "meduc", "feduc"]))),
    dict(id="enet", group="Machine learning", name="Elastic net", guide="ml-guide/enet.html", fn=ml.enet,
         fields=[col("y", "Outcome to predict"), cols("x", "Predictors"), col("time", "Time column (time-ordered validation)", required=False),
                 num("test_share", "Test share", 0.2)],
         example=dict(file=MLD + "macro.csv", ops=[dict(op="diff", vars=["tbilrate_l1", "tbilrate_l2", "tbilrate_l3", "tbilrate_l4"], time="quarter")],
                      spec=dict(y="infl", time="quarter", x=[f"{v}_l{k}" for v in ("infl", "unemp", "gdp_growth", "m1_growth") for k in LAG4]
                                + [f"d_tbilrate_l{k}" for k in LAG4]))),
    dict(id="rf", group="Machine learning", name="Random forest", guide="ml-guide/rf.html", fn=ml.rf,
         fields=[col("y", "Outcome to predict"), cols("x", "Predictors"), col("time", "Time column (time-ordered validation)", required=False),
                 num("test_share", "Test share", 0.2), num("n_estimators", "Number of trees", 300), num("min_leaf", "Minimum leaf size", 5)],
         example=dict(file=MLD + "mlb1.csv", spec=dict(y="lsalary", x="__all__"))),
    dict(id="xgb", group="Machine learning", name="XGBoost", guide="ml-guide/xgb.html", fn=ml.xgb,
         fields=[col("y", "Outcome to predict"), cols("x", "Predictors"), col("time", "Time column (time-ordered validation)", required=False),
                 num("test_share", "Test share", 0.2), num("n_estimators", "Number of trees", 400), num("learning_rate", "Learning rate", 0.05),
                 num("max_depth", "Maximum depth", 4)],
         example=dict(file=MLD + "injury.csv", spec=dict(y="ldurat", x="__all__"))),
    dict(id="svr", group="Machine learning", name="Support vector regression (SVR)", guide="ml-guide/svr.html", fn=ml.svr,
         fields=[col("y", "Outcome to predict"), cols("x", "Predictors"), col("time", "Time column (time-ordered validation)", required=False),
                 num("test_share", "Test share", 0.2), sel("kernel", "Kernel", [["rbf", "Gaussian (radial basis)"], ["linear", "Linear"]], "rbf"),
                 num("epsilon", "Epsilon tube (standard deviations of the outcome)", 0.1)],
         example=dict(file=MLD + "mlb1.csv", spec=dict(y="lsalary", x="__all__"))),
    dict(id="krls", group="Machine learning", name="Kernel regularized least squares (KRLS)", guide="ml-guide/krls.html", fn=ml.krls,
         fields=[col("y", "Outcome to predict"), cols("x", "Predictors"), col("time", "Time column (time-ordered validation)", required=False),
                 num("test_share", "Test share", 0.2), num("sigma", "Kernel bandwidth sigma2 (blank = number of predictors)", ""),
                 num("lambda", "Regularisation lambda (blank = leave-one-out CV)", "")],
         example=dict(file=MLD + "wage2.csv", spec=dict(y="lwage", x=["educ", "exper", "tenure", "IQ", "married", "black", "south", "urban"]))),
    dict(id="dml_plr", group="Machine learning", name="Double ML: partially linear model", guide="ml-guide/dml-plr.html", fn=ml.dml_plr,
         fields=[col("y", "Outcome"), col("treat", "Treatment (continuous or binary)"), cols("x", "Controls"),
                 sel("learner", "Learners", [["both", "LASSO and random forest"], ["lasso", "LASSO"], ["rf", "Random forest"]], "both"),
                 num("folds", "Folds", 5), num("reps", "Repetitions", 2), num("trees", "Trees in the random forests", 100)],
         example=dict(file=MLD + "growth.csv", spec=dict(y="growth", treat="gdpsh465", x="__all__", reps=1))),
    dict(id="dml_irm", group="Machine learning", name="Double ML: interactive model (binary treatment)", guide="ml-guide/dml-irm.html", fn=ml.dml_irm,
         fields=[col("y", "Outcome"), col("treat", "Binary treatment (0/1)"), cols("x", "Controls"),
                 sel("learner", "Learners", [["both", "LASSO and random forest"], ["lasso", "LASSO"], ["rf", "Random forest"]], "both"),
                 num("folds", "Folds", 5), num("reps", "Repetitions", 1), num("trees", "Trees in the random forests", 100)],
         example=dict(file=MLD + "k401_irm.csv", spec=dict(y="net_tfa", treat="e401", x="__all__", learner="rf", reps=1))),
    dict(id="dml_iv", group="Machine learning", name="Double ML: partially linear IV", guide="ml-guide/dml-iv.html", fn=ml.dml_iv,
         fields=[col("y", "Outcome"), col("treat", "Treatment (endogenous)"), col("instrument", "Instrument"), cols("x", "Controls"),
                 sel("learner", "Learners", [["both", "LASSO and random forest"], ["lasso", "LASSO"], ["rf", "Random forest"]], "both"),
                 num("folds", "Folds", 5), num("reps", "Repetitions", 1), num("trees", "Trees in the random forests", 100)],
         example=dict(file=MLD + "k401_iv.csv", spec=dict(y="net_tfa", treat="p401", instrument="e401", x="__all__", learner="rf", reps=1))),
    dict(id="causal_forest", group="Machine learning", name="Causal forest (heterogeneous effects)", guide="ml-guide/causal-forest.html", fn=ml.causal_forest,
         fields=[col("y", "Outcome"), col("treat", "Binary treatment (0/1)"), cols("x", "Controls"), num("folds", "Folds", 5),
                 num("n_estimators", "Number of trees", 300), num("min_leaf", "Minimum leaf size", 20),
                 num("trees", "Trees in the nuisance forests", 100)],
         example=dict(file=MLD + "k401_irm.csv", spec=dict(y="net_tfa", treat="e401", x="__all__"))),
]

MODELS += [
    dict(id="classify", group="Machine learning", name="Classification: logit, L1 logit, random forest, boosting (ROC, calibration)", guide="ml-guide/classification.html", fn=ml_extra.classify,
         fields=[col("y", "Binary outcome (0/1)"), cols("x", "Predictors"), col("time", "Time column (time-ordered validation)", required=False), num("test_share", "Test share", 0.25), num("n_estimators", "Number of trees", 200)],
         example=dict(file=MLD + "loanapp.csv", spec=dict(y="approve", x=["white", "married", "male", "dep", "sch", "hrat", "obrat", "loanprc", "unem", "cosign", "chist", "pubrec", "mortlat1", "mortlat2", "vr"]))),
    dict(id="interpret", group="Machine learning", name="Interpreting a machine-learning model (importance, partial dependence, interactions)", guide="ml-guide/interpretation.html", fn=ml_extra.interpret,
         fields=[col("y", "Outcome to predict"), cols("x", "Predictors"), sel("model", "Model", [["rf", "Random forest"], ["gb", "Gradient boosting"]], "rf"), col("time", "Time column (time-ordered validation)", required=False),
                 num("test_share", "Test share", 0.25), num("repeats", "Permutation repeats", 20), num("top", "Predictors to profile", 3)],
         example=dict(file=MLD + "wage2.csv", spec=dict(y="lwage", x=["hours", "IQ", "KWW", "educ", "exper", "tenure", "age", "married", "black", "south", "urban", "sibs", "brthord", "meduc", "feduc"], top=3))),
    dict(id="stacking", group="Machine learning", name="Stacking: the super learner", guide="ml-guide/stacking.html", fn=ml_extra.stacking,
         fields=[col("y", "Outcome to predict"), cols("x", "Predictors"), col("time", "Time column (time-ordered validation)", required=False), num("test_share", "Test share", 0.25), num("folds", "Cross-validation folds", 5)],
         example=dict(file=MLD + "mlb1.csv", spec=dict(y="lsalary", x="__all__"))),
    dict(id="hetero", group="Machine learning", name="Heterogeneous effects in experiments: BLP, GATES and CLAN", guide="ml-guide/heterogeneity-gates.html", fn=ml_extra.hetero,
         fields=[col("y", "Outcome"), col("treat", "Treatment (0/1, randomised)"), cols("x", "Covariates"), num("groups", "Groups", 4), num("splits", "Random splits", 20), num("seed", "Random seed", 0)],
         example=dict(file=CI + "nsw_mediation.csv", spec=dict(y="re78", treat="train", x=["age", "educ", "black", "hisp", "married", "nodegree", "re74", "re75"], groups=4, splits=20))),
    dict(id="dsel", group="Machine learning", name="Double-selection LASSO (post-double-selection inference)", guide="ml-guide/double-selection.html", fn=ml_extra.dsel,
         fields=[col("y", "Outcome"), col("treat", "Treatment or target variable"), cols("x", "Potential controls"), num("c", "Penalty constant c", 1.1)],
         example=dict(file=MLD + "growth.csv", spec=dict(y="growth", treat="gdpsh465", x="__all__"))),
    dict(id="cluster", group="Machine learning", name="Clustering: k-means, Gaussian mixture and Ward (number of clusters, stability)", guide="ml-guide/clustering.html", fn=ml_extra.cluster,
         fields=[cols("x", "Variables to cluster on"), sel("method", "Method", [["kmeans", "k-means"], ["gmm", "Gaussian mixture"], ["ward", "Ward hierarchical"]], "kmeans"), num("k", "Number of clusters (auto = chosen by the data)", "auto"), num("kmax", "Largest number of clusters to try", 8), num("boot", "Stability resamples", 50)],
         example=dict(file=MLD + "growth.csv", spec=dict(x=["gdpsh465", "human65", "lifee065", "fert65", "invsh41", "govwb1", "freeop", "pop65"], method="kmeans", k="auto"))),
    dict(id="nnet", group="Machine learning", name="Neural network regression (multilayer perceptron, early stopping, ensemble)", guide="ml-guide/neural-network.html", fn=ml_extra.nnet,
         fields=[col("y", "Outcome to predict"), cols("x", "Predictors"), col("time", "Time column (time-ordered validation)", required=False), num("test_share", "Test share", 0.25), num("seeds", "Networks in the ensemble", 5)],
         example=dict(file=MLD + "hprice2.csv", spec=dict(y="lprice", x="__all__"))),
]

# ------------------------------------------------------------------ Bayesian
OX = "oes/examples/"
FI = "finance-guide/examples/"
PR = "productivity-guide/examples/"
NP = "nonparametric-guide/examples/"
BV_PRIOR = sel("prior", "Prior", [["minnesota", "Minnesota (Litterman)"], ["nw", "Normal-Wishart"], ["inw", "Independent Normal-Wishart"],
                                  ["nd", "Normal-diffuse"]], "minnesota")
HYP = [num("lambda1", "Overall tightness lambda1", 0.1), num("lambda2", "Cross-variable tightness lambda2", 0.5),
       num("lambda3", "Lag decay lambda3", 1), num("lambda4", "Constant tightness lambda4", 100)]
DRAWS = [num("draws", "Posterior draws", 1000), num("burn", "Burn-in (Gibbs samplers)", 500), num("seed", "Random seed", 0)]
MODELS += [
    dict(id="bayes_reg", group="Bayesian", name="Bayesian linear regression", guide="bayesian-guide/bayes-reg.html", fn=bayes.bayes_reg,
         fields=[col("y", "Dependent variable"), cols("x", "Explanatory variables"), TIME,
                 sel("method", "Method", [["conjugate", "Exact (Normal-inverse-gamma)"], ["gibbs", "Gibbs sampler (independent prior)"]], "conjugate"),
                 sel("prior", "Prior on the slopes", [["gprior", "Zellner g-prior"], ["normal", "Normal, common s.d."]], "gprior"),
                 num("g", "g (blank = number of observations)", ""), num("prior_sd", "Prior s.d. (normal prior)", 10),
                 num("prior_mean", "Prior means of the slopes (blank = 0; one or a comma list)", ""),
                 num("draws", "Draws (Gibbs)", 5000), num("burn", "Burn-in (Gibbs)", 1000), num("seed", "Random seed", 0)],
         example=dict(file=MLD + "wage2.csv", spec=dict(y="lwage", x=["educ", "exper", "tenure", "IQ", "married", "black", "south", "urban"]))),
    dict(id="bvar", group="Bayesian", name="Bayesian VAR (Minnesota, Normal-Wishart, ...)", guide="bayesian-guide/bvar.html", fn=bayes.bvar,
         fields=[cols("vars", "Variables (Cholesky order)"), TIME, num("lags", "Lags", 4), BV_PRIOR] + HYP +
                [num("delta", "Prior mean of own first lag (1 = random walk; one or a comma list)", 1),
                 cols("block", "Block-exogenous variables (not affected by the others)", required=False),
                 num("horizon", "IRF horizon", 20), num("fhorizon", "Forecast horizon", 8)] + DRAWS,
         example=dict(file=TS + "money.csv", spec=dict(vars=["log_price", "log_m2", "log_gdp"], time="date", lags=4, prior="minnesota"))),
    dict(id="favar", group="Bayesian", name="Factor-augmented VAR (FAVAR)", guide="bayesian-guide/favar.html", fn=bayes.favar,
         fields=[cols("y", "Observed VAR variables (policy variable last)"), cols("x", "Informational series (for the factors)"), TIME,
                 num("factors", "Number of factors", 2), num("lags", "Lags", 2),
                 sel("prior", "Prior", [["nw", "Normal-Wishart"], ["minnesota", "Minnesota"], ["inw", "Independent Normal-Wishart"], ["nd", "Normal-diffuse"]], "nw"),
                 num("lambda1", "Overall tightness lambda1", 0.1),
                 num("delta", "Prior mean of own first lag of the observed variables (1 = random walk; one or a comma list)", 0),
                 num("horizon", "IRF horizon", 20)] + DRAWS,
         example=dict(file=OX + "us_macro.csv", spec=dict(y=["inflation", "unemp", "tbilrate"], time="date", factors=2,
                                                          x=["gdp_growth", "cons_growth", "inv_growth", "gov_growth", "income_growth", "m1_growth"]))),
    dict(id="mabvar", group="Bayesian", name="Mean-adjusted (steady-state) BVAR", guide="bayesian-guide/steady-state.html", fn=bayes.mabvar,
         fields=[cols("vars", "Variables (Cholesky order)"), TIME, num("lags", "Lags", 2),
                 num("ss_mean", "Prior means of the steady states (comma list; blank = sample means)", ""),
                 num("ss_sd", "Prior s.d. of the steady states (comma list; blank = sample s.d.)", ""),
                 num("lambda1", "Overall tightness lambda1", 0.1), num("lambda2", "Cross-variable tightness lambda2", 0.5),
                 num("horizon", "IRF horizon", 20), num("fhorizon", "Forecast horizon", 20)] + DRAWS,
         example=dict(file=OX + "us_macro.csv", spec=dict(vars=["gdp_growth", "inflation", "tbilrate"], time="date", lags=2,
                                                          ss_mean="3, 3.5, 5", ss_sd="0.5, 1, 1"))),
    dict(id="pvar", group="Bayesian", name="Panel VAR (6 estimators)", guide="bayesian-guide/panel-var.html", fn=pvar.pvar,
         fields=[cols("vars", "Variables (Cholesky order)"), UNIT, PTIME, num("lags", "Lags", 1),
                 sel("estimator", "Estimator", [["mg", "OLS mean group"], ["pooled", "Bayesian pooled"], ["zh", "Zellner-Hong random effects"],
                                                ["hierarchical", "Hierarchical (Jarocinski)"], ["static", "Static factor (Canova-Ciccarelli)"],
                                                ["dynamic", "Dynamic factor (Canova-Ciccarelli)"]], "mg"),
                 num("lambda1", "lambda1 (pooled, Zellner-Hong)", 0.1), num("prior_var", "Prior variance of the factors", 1),
                 num("horizon", "IRF horizon", 12)] + DRAWS,
         example=dict(file=PD + "garrett.csv", spec=dict(vars=["gdp_growth", "unem"], unit="country", time="year", lags=1, estimator="mg"))),
    dict(id="tvpvar", group="Bayesian", name="Time-varying parameter VAR (TVP-VAR)", guide="bayesian-guide/tvp-var.html", fn=statespace_var.tvpvar,
         fields=[cols("vars", "Variables (Cholesky order)"), TIME, num("lags", "Lags", 2), num("training", "Training-sample length", 40),
                 num("kQ", "kQ (amount of time variation)", 0.01), num("horizon", "IRF horizon", 20),
                 num("draws", "Posterior draws", 500), num("burn", "Burn-in", 300), num("seed", "Random seed", 0)],
         example=dict(file=OX + "us_macro.csv", spec=dict(vars=["inflation", "unemp", "tbilrate"], time="date", lags=2))),
    dict(id="svvar", group="Bayesian", name="Stochastic-volatility VAR (SV-VAR)", guide="bayesian-guide/sv-var.html", fn=statespace_var.svvar,
         fields=[cols("vars", "Variables (Cholesky order)"), TIME, num("lags", "Lags", 2), num("lambda1", "Overall tightness lambda1", 0.1),
                 num("lambda2", "Cross-variable tightness lambda2", 0.5), num("delta", "Prior mean of own first lag", 0),
                 num("horizon", "IRF horizon", 20)] + DRAWS,
         example=dict(file=OX + "us_macro.csv", spec=dict(vars=["inflation", "unemp", "tbilrate"], time="date", lags=2))),
    dict(id="mfbvar", group="Bayesian", name="Mixed-frequency BVAR (monthly + quarterly)", guide="bayesian-guide/mixed-frequency.html", fn=statespace_var.mfbvar,
         fields=[cols("monthly", "Monthly variables"), cols("quarterly", "Quarterly variables (value in the quarter's last month, other months blank)"),
                 col("time", "Month column", required=False), num("lags", "Lags (months)", 5),
                 sel("aggregation", "Quarterly aggregation", [["triangle", "Growth rates: triangle weights (1,2,3,2,1)/9"], ["average", "Levels: 3-month average"]], "triangle"),
                 num("lambda1", "Overall tightness lambda1", 0.2), num("delta", "Prior mean of own first lag", 0), num("horizon", "IRF horizon", 24),
                 num("draws", "Posterior draws", 300), num("burn", "Burn-in", 200), num("seed", "Random seed", 0)],
         example=dict(file=OX + "mixed_frequency.csv", spec=dict(monthly=["ip_growth", "fedfunds"], quarterly=["gdp_growth"], time="date", lags=5))),
    dict(id="tvar", group="Bayesian", name="Threshold VAR (Bayesian)", guide="bayesian-guide/threshold-var.html", fn=bayes.tvar,
         fields=[cols("vars", "Variables (Cholesky order)"), col("threshold_var", "Threshold variable"), TIME, num("lags", "Lags", 2),
                 num("max_delay", "Maximum delay d", 2), num("trim", "Minimum share in each regime", 0.15), num("grid", "Threshold grid points", 40),
                 num("lambda1", "Overall tightness lambda1", 0.2), num("horizon", "IRF horizon", 20), num("draws", "Posterior draws", 1000), num("seed", "Random seed", 0)],
         example=dict(file=OX + "us_macro.csv", spec=dict(vars=["gdp_growth", "inflation", "tbilrate"], threshold_var="inflation", time="date", lags=2))),
    # ------------------------------------------------------------------ Markov switching
    dict(id="ms_reg", group="Markov switching", name="Markov-switching regression", guide="markov-guide/ms-regression.html", fn=markov.ms_reg,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors (optional)", required=False), TIME, num("regimes", "Number of regimes", 2),
                 sel("switching_variance", "Switching variance", [["yes", "Yes"], ["no", "No"]], "yes"),
                 sel("switching_exog", "Switching slopes", [["yes", "Yes"], ["no", "No"]], "yes"), col("reference", "Reference 0/1 series, e.g. recession dates (optional)", required=False, help="Compared with the estimated regimes")],
         example=dict(file=OX + "fedfunds.csv", spec=dict(y="fedfunds", time="date", switching_variance="no"))),
    dict(id="ms_ar", group="Markov switching", name="Markov-switching autoregression (Hamilton)", guide="markov-guide/ms-ar.html", fn=markov.ms_ar,
         fields=[col("y", "Variable"), TIME, num("regimes", "Number of regimes", 2), num("order", "AR order", 4),
                 sel("switching_ar", "Switching AR coefficients", [["no", "No"], ["yes", "Yes"]], "no"),
                 sel("switching_variance", "Switching variance", [["no", "No"], ["yes", "Yes"]], "no"), col("reference", "Reference 0/1 series, e.g. recession dates (optional)", required=False, help="Compared with the estimated regimes")],
         example=dict(file=OX + "hamilton_gnp.csv", spec=dict(y="gnp_growth", time="date", order=4, reference="nber_recession"))),
    dict(id="msvar", group="Markov switching", name="Markov-switching VAR", guide="markov-guide/ms-var.html", fn=markov.msvar,
         fields=[cols("vars", "Variables (Cholesky order)"), TIME, num("regimes", "Number of regimes", 2), num("lags", "Lags", 1),
                 sel("switching", "What switches", [["MSIH", "MSIH: intercepts and covariances"], ["MSI", "MSI: intercepts only"],
                                                     ["MSIAH", "MSIAH: intercepts, lags and covariances"]], "MSIH"),
                 num("starts", "Starting values", 6), num("horizon", "IRF horizon", 20), col("reference", "Reference 0/1 series, e.g. recession dates (optional)", required=False, help="Compared with the estimated regimes")],
         example=dict(file=OX + "us_macro.csv", spec=dict(vars=["gdp_growth", "inflation"], time="date", lags=1, switching="MSIH"))),
    dict(id="mspvar", group="Markov switching", name="Markov-switching panel VAR", guide="markov-guide/ms-panel-var.html", fn=markov.mspvar,
         fields=[cols("vars", "Variables (Cholesky order)"), UNIT, PTIME, num("regimes", "Number of regimes", 2), num("lags", "Lags", 1),
                 sel("switching", "What switches", [["MSIH", "MSIH: intercepts and covariances"], ["MSI", "MSI: intercepts only"],
                                                     ["MSIAH", "MSIAH: intercepts, lags and covariances"]], "MSIH"),
                 sel("demean", "Remove unit means", [["yes", "Yes"], ["no", "No"]], "yes"), num("starts", "Starting values", 6), num("horizon", "IRF horizon", 20)],
         example=dict(file=PD + "garrett.csv", spec=dict(vars=["gdp_growth", "unem"], unit="country", time="year", lags=1, switching="MSIH"))),
]

MODELS += [
    dict(id="blp", group="Bayesian", name="Bayesian local projections", guide="bayesian-guide/blp.html", fn=bayes_extra.blp,
         fields=[col("y", "Response variable"), col("shock", "Shock variable"), cols("contemp", "Contemporaneous controls (ordered before the shock)", required=False), TIME,
                 num("lags", "Lags of every variable", 4), num("horizon", "Horizon", 16), num("s0", "Prior sd of the first response (blank = automatic)", ""),
                 num("tau", "Smoothness tau (blank = marginal likelihood)", ""), num("seed", "Random seed", 0)],
         example=dict(file=OX + "us_macro.csv", spec=dict(y="unemp", shock="tbilrate", contemp=["inflation"], time="date", lags=4, horizon=16))),
    dict(id="sign_bvar", group="Bayesian", name="Sign-restricted Bayesian VAR", guide="bayesian-guide/sign-bvar.html", fn=bayes_extra.sign_bvar,
         fields=[cols("vars", "Variables"), col("shock_var", "Variable that rises on impact after the shock"), cols("neg", "Variables restricted to fall", required=False),
                 cols("pos", "Other variables restricted to rise", required=False), TIME, num("lags", "Lags", 4), num("restrict_horizon", "Restriction horizon (periods)", 4),
                 num("lambda1", "Overall tightness lambda1", 0.2), num("horizon", "IRF horizon", 20), num("draws", "Posterior draws", 1000), num("seed", "Random seed", 0)],
         example=dict(file=OX + "us_macro.csv", spec=dict(vars=["gdp_growth", "inflation", "m1_growth", "tbilrate"], shock_var="tbilrate", neg=["inflation", "m1_growth"], time="date", draws=500))),
    dict(id="hier_panel", group="Bayesian", name="Hierarchical panel regression", guide="bayesian-guide/hier-panel.html", fn=bayes_extra.hier_panel,
         fields=[col("y", "Dependent variable"), col("x", "Variable with a unit-specific slope"), cols("controls", "Controls (common slopes)", required=False), UNIT, col("time", "Time identifier (optional)", required=False),
                 num("chains", "Chains", 2), num("iters", "Iterations per chain", 3000), num("burn", "Burn-in", 1000),
                 num("scale_slope", "Half-Cauchy scale, spread of slopes", 1), num("scale_intercept", "Half-Cauchy scale, spread of intercepts", 5)],
         example=dict(file=PD + "garrett.csv", spec=dict(y="gdp_growth", x="trade", controls=["unem"], unit="country", time="year", iters=2500, burn=800))),
    dict(id="ms_tvtp", group="Markov switching", name="Markov switching with time-varying probabilities", guide="markov-guide/ms-tvtp.html", fn=bayes_extra.ms_tvtp,
         fields=[col("y", "Dependent variable"), cols("driver", "Driver(s) of the transition probabilities"), TIME,
                 sel("lag_driver", "Lag the driver one period", [["yes", "Yes (known at the start of the period)"], ["no", "No"]], "yes"),
                 sel("switching_variance", "Switching variance", [["yes", "Yes"], ["no", "No"]], "yes"),
                 col("reference", "Reference 0/1 series, e.g. recession dates (optional)", required=False, help="Compared with the estimated regimes")],
         example=dict(file=OX + "gnp_fedfunds.csv", spec=dict(y="gnp_growth", driver=["d_fedfunds"], time="date", reference="nber_recession"))),
    # ------------------------------------------------------------------ microeconometrics
    dict(id="logit_probit", group="Microeconometrics", name="Logit and probit (binary outcome)", guide="microeconometrics-guide/logit-probit.html", fn=micro.binary,
         fields=[col("y", "Binary outcome variable (0/1)"), cols("x", "Explanatory variables"),
                 sel("link", "Link function", [["logit", "Logit"], ["probit", "Probit"]], "logit"),
                 sel("cov", "Standard errors", [["oim", "Conventional"], ["robust", "Robust (HC1)"], ["cluster", "Clustered"]], "oim"),
                 col("cluster", "Cluster variable (clustered errors only)", required=False),
                 sel("me", "Marginal effects", [["ame", "Average marginal effects"], ["mem", "At the sample means"]], "ame"),
                 num("cutoff", "Classification cut-off", 0.5)],
         example=dict(file=ME + "spector.csv", spec=dict(y="GRADE", x=["GPA", "TUCE", "PSI"], link="logit", cov="oim", me="ame", cutoff=0.5)),
         check=dict(table=0, row=1, col=1)),
    dict(id="ordered", group="Microeconometrics", name="Ordered logit and probit (ordinal outcome)", guide="microeconometrics-guide/ordered-logit-probit.html", fn=micro.ordered,
         fields=[col("y", "Ordinal outcome variable (3 to 10 ordered categories)"), cols("x", "Explanatory variables"),
                 sel("link", "Link function", [["logit", "Logit (proportional odds)"], ["probit", "Probit"]], "logit"),
                 sel("cov", "Standard errors", [["oim", "Conventional"], ["robust", "Robust (HC1)"]], "oim")],
         example=dict(file=ME + "housing.csv", spec=dict(y="Sat", x=["InflMedium", "InflHigh", "TypeApartment", "TypeAtrium", "TypeTerrace", "ContHigh"], link="logit", cov="oim")),
         check=dict(table=0, row=0, col=1)),
    dict(id="multinomial", group="Microeconometrics", name="Multinomial logit (unordered outcome)", guide="microeconometrics-guide/multinomial-logit.html", fn=micro.multinomial,
         fields=[col("y", "Outcome variable (category code, 3 to 10 categories)"), cols("x", "Explanatory variables"),
                 num("base", "Base category (blank = the lowest code)", "")],
         example=dict(file=ME + "beps.csv", spec=dict(y="vote", x=["age", "econ_national", "econ_household", "europe", "political_knowledge", "female"], base=0)),
         check=dict(table=0, row=1, col=1)),
    dict(id="tobit", group="Microeconometrics", name="Tobit (censored outcome)", guide="microeconometrics-guide/tobit.html", fn=micro.tobit,
         fields=[col("y", "Censored outcome variable"), cols("x", "Explanatory variables"),
                 num("lower", "Lower limit (blank = none)", 0), num("upper", "Upper limit (blank = none)", "")],
         example=dict(file=ME + "affairs.csv", spec=dict(y="affairs", x=["age", "yearsmarried", "religiousness", "occupation", "rating"], lower=0)),
         check=dict(table=0, row=1, col=1)),
    dict(id="heckman", group="Microeconometrics", name="Heckman sample-selection model", guide="microeconometrics-guide/heckman.html", fn=micro.heckman,
         fields=[col("y", "Outcome (blank when not selected)"), cols("x", "Outcome-equation variables"), col("sel", "Selection indicator (1 = outcome observed)"),
                 cols("z", "Selection-equation variables (include an exclusion restriction)")],
         example=dict(file=ME + "mroz.csv", spec=dict(y="lwage", x=["educ", "exper", "expersq"], sel="inlf", z=["educ", "exper", "expersq", "age", "kidslt6", "kidsge6", "nwifeinc"])),
         check=dict(table=0, row=1, col=1)),
    dict(id="count", group="Microeconometrics", name="Poisson and negative-binomial regression (counts)", guide="microeconometrics-guide/count-models.html", fn=micro.count,
         fields=[col("y", "Count outcome"), cols("x", "Explanatory variables"), sel("family", "Model", [["poisson", "Poisson"], ["negbin", "Negative binomial (NB2)"]], "poisson"),
                 sel("cov", "Standard errors", [["robust", "Robust (sandwich)"], ["model", "Model-based"]], "robust"), col("exposure", "Exposure variable (optional)", required=False)],
         example=dict(file=ME + "doctor_visits.csv", spec=dict(y="mdvis", x=["lncoins", "idp", "lpi", "fmde", "physlm", "disea", "hlthg", "hlthf", "hlthp"], family="negbin")),
         check=dict(table=0, row=1, col=1)),
    dict(id="zero_count", group="Microeconometrics", name="Zero-inflated and hurdle count models", guide="microeconometrics-guide/zero-inflated-hurdle.html", fn=micro.zero_count,
         fields=[col("y", "Count outcome"), cols("x", "Count-equation variables"), cols("z", "Zero-equation variables (blank = same as count)", required=False),
                 sel("model", "Model", [["zip", "Zero-inflated Poisson"], ["zinb", "Zero-inflated negative binomial"], ["hurdle_poisson", "Poisson hurdle"], ["hurdle_nb", "Negative-binomial hurdle"]], "zinb")],
         example=dict(file=ME + "arrests.csv", spec=dict(y="narr86", x=["pcnv", "ptime86", "qemp86", "black", "hispan"], z=["pcnv", "ptime86", "qemp86", "black", "hispan"], model="zinb")),
         check=dict(table=0, row=1, col=1)),
    dict(id="glm", group="Microeconometrics", name="Generalized linear model (fractional, gamma, quasi-likelihood)", guide="microeconometrics-guide/glm-fractional.html", fn=micro.glm,
         fields=[col("y", "Outcome"), cols("x", "Explanatory variables"),
                 sel("family", "Family", [["binomial", "Binomial (fractional response 0-1)"], ["gamma", "Gamma (positive, skewed)"], ["inverse_gaussian", "Inverse Gaussian"], ["poisson", "Poisson (quasi)"], ["gaussian", "Gaussian"]], "binomial"),
                 sel("link", "Link function", [["default", "Default for the family"], ["logit", "Logit"], ["probit", "Probit"], ["cloglog", "Complementary log-log"], ["log", "Log"], ["identity", "Identity"], ["inverse", "Inverse"], ["inverse_squared", "Inverse squared"]], "default"),
                 sel("cov", "Standard errors", [["robust", "Robust (sandwich)"], ["model", "Model-based"]], "robust")],
         example=dict(file=ME + "pension_participation.csv", spec=dict(y="prate", x=["mrate", "ltotemp", "age", "sole"], family="binomial", link="logit")),
         check=dict(table=0, row=1, col=1)),
    dict(id="systems", group="Microeconometrics", name="Systems of equations: SUR and three-stage least squares", guide="microeconometrics-guide/systems-sur-3sls.html", fn=micro.systems,
         fields=[sel("estimator", "Estimator", [["sur", "SUR (seemingly unrelated regressions)"], ["3sls", "Three-stage least squares"], ["ols", "Equation-by-equation OLS"]], "sur"),
                 col("y1", "Equation 1: outcome"), cols("x1", "Equation 1: explanatory variables"), col("y2", "Equation 2: outcome"), cols("x2", "Equation 2: explanatory variables"),
                 col("y3", "Equation 3: outcome (optional)", required=False), cols("x3", "Equation 3: explanatory variables", required=False),
                 col("y4", "Equation 4: outcome (optional)", required=False), cols("x4", "Equation 4: explanatory variables", required=False),
                 cols("endog", "Endogenous regressors (3SLS only)", required=False), cols("inst", "Additional instruments (3SLS only)", required=False),
                 sel("iterate", "Iterate to convergence", [["no", "No (one step)"], ["yes", "Yes (maximum likelihood)"]], "no")],
         example=dict(file=ME + "sleep_work.csv", spec=dict(estimator="sur", y1="sleep", x1=["educ", "age", "male", "yngkid", "gdhlth"], y2="totwrk", x2=["educ", "age", "male", "union", "south"])),
         check=dict(table=0, row=1, col=1)),
    dict(id="paneldiscrete", group="Microeconometrics", name="Panel logit and probit (pooled, random effects, fixed effects)", guide="microeconometrics-guide/panel-logit-probit.html", fn=micro.paneldiscrete,
         fields=[col("y", "Binary outcome (0/1)"), cols("x", "Explanatory variables"), col("id", "Unit identifier"),
                 sel("estimator", "Estimator", [["re", "Random effects"], ["cre", "Correlated random effects (Mundlak)"], ["fe", "Fixed effects (conditional logit)"], ["pooled", "Pooled (clustered errors)"]], "cre"),
                 sel("link", "Link", [["logit", "Logit"], ["probit", "Probit"]], "logit")],
         example=dict(file=ME + "wagepan_union.csv", spec=dict(y="union", x=["married", "educ", "black", "hisp", "exper", "expersq"], id="nr", estimator="cre", link="logit")),
         check=dict(table=0, row=1, col=1)),
    dict(id="ivprobit", group="Microeconometrics", name="IV probit and control function (endogenous regressors in a binary model)", guide="microeconometrics-guide/iv-probit.html", fn=micro.ivprobit,
         fields=[col("y", "Binary outcome (0/1)"), cols("x", "Exogenous explanatory variables"), cols("endog", "Endogenous regressor(s)"), cols("inst", "Excluded instruments"),
                 sel("estimator", "Estimator", [["cf", "Control function (two-step, corrected s.e.)"], ["mle", "Maximum likelihood (one endogenous regressor)"]], "cf")],
         example=dict(file=ME + "mroz_iv.csv", spec=dict(y="inlf", x=["exper", "expersq", "age", "kidslt6", "kidsge6", "nwifeinc"], endog=["educ"], inst=["motheduc", "fatheduc"], estimator="cf")),
         check=dict(table=1, row=1, col=1)),
    dict(id="choice", group="Microeconometrics", name="Conditional and mixed logit (discrete choice among alternatives)", guide="microeconometrics-guide/conditional-mixed-logit.html", fn=micro.choice,
         fields=[col("y", "Chosen-alternative indicator (0/1)"), col("id", "Choice-situation identifier"), col("alt", "Alternative identifier"),
                 cols("xalt", "Alternative-specific variables (cost, time)", required=False), cols("xcase", "Case-specific variables (income, age)", required=False),
                 sel("model", "Model", [["clogit", "Conditional logit"], ["mixed", "Mixed logit (random coefficients)"]], "clogit"),
                 cols("random", "Variables with random coefficients (mixed logit)", required=False), num("draws", "Draws per person (mixed logit)", 100),
                 sel("asc", "Alternative-specific constants", [["yes", "Yes"], ["no", "No"]], "yes"), col("base", "Base alternative (blank = first)", required=False),
                 col("numeraire", "Variable to divide by (willingness to pay)", required=False)],
         example=dict(file=ME + "travel_mode.csv", spec=dict(y="choice", id="id", alt="alt", xalt=["ttme", "invc", "invt", "gc"], xcase=[], model="clogit", asc="yes", base="car", numeraire="invc")),
         check=dict(table=0, row=0, col=1)),
]

CE = "oes/examples/"
MODELS += [
    dict(id="eventstudy", group="Causal inference", name="Event study (Sun-Abraham) with pre-trend sensitivity", guide="causal-inference-guide/eventstudy.html", fn=causal_extra.eventstudy,
         fields=[col("y", "Outcome"), UNIT, PTIME, col("treat", "Treatment indicator (0/1, stays 1 once treated)"), num("pre", "Pre-treatment periods", 5), num("post", "Post-treatment periods", 3),
                 num("boot", "Bootstrap replications (over units)", 150), num("seed", "Random seed", 0)],
         example=dict(file=CI + "castle_murder.csv", spec=dict(y="l_murder", unit="state", time="year", treat="castle_law", pre=5, post=3, boot=100))),
    dict(id="sdid", group="Causal inference", name="Synthetic difference-in-differences", guide="causal-inference-guide/sdid.html", fn=causal_extra.sdid,
         fields=[col("y", "Outcome"), UNIT, PTIME, col("treat", "Treatment indicator (0/1, common adoption period)"), num("placebos", "Placebo draws (several treated units)", 100), num("seed", "Random seed", 0)],
         example=dict(file=CI + "texas.csv", spec=dict(y="bmprison", unit="state", time="year", treat="expansion"))),
    dict(id="matching", group="Causal inference", name="Matching, IPW and doubly robust estimation", guide="causal-inference-guide/matching.html", fn=causal_extra.matching,
         fields=[col("y", "Outcome"), col("treat", "Treatment indicator (0/1)"), cols("x", "Covariates"), num("boot", "Bootstrap replications", 200), num("seed", "Random seed", 0)],
         example=dict(file=CE + "card_college.csv", spec=dict(y="lwage", treat="college", x=["black", "smsa", "south", "married", "exper", "exper2"], boot=100))),
    dict(id="bartik", group="Causal inference", name="Shift-share (Bartik) instrumental variables", guide="causal-inference-guide/bartik.html", fn=causal_extra.bartik,
         fields=[col("y", "Outcome"), col("x", "Endogenous variable"), cols("shares", "Initial industry shares (one column per industry)"), num("shocks", "Industry shocks (comma-separated, in the order of the share columns)", ""),
                 cols("controls", "Controls", required=False)],
         example=dict(file=CE + "shiftshare.csv", spec=dict(y="dy", x="dx", shares=["share_%d" % i for i in range(1, 61)], shocks="0.0488,-0.0333,-0.1236,0.0050,-0.0012,0.0200,0.1599,-0.0827,0.1836,-0.0420,-0.0827,0.1521,0.1407,0.0583,0.0484,-0.0651,0.1687,-0.0155,0.0787,-0.0534,-0.0304,-0.0182,0.1980,0.0610,0.0978,-0.0517,-0.0176,0.0100,-0.0759,0.0436,0.0152,0.0930,0.0000,-0.0198,0.1069,-0.0313,0.0109,0.0365,-0.0230,-0.0143,0.1044,-0.1253,0.0507,-0.1275,0.1389,-0.2460,-0.0570,-0.1034,0.0927,0.0241,-0.0149,0.0479,0.3004,-0.0136,-0.0935,0.0754,-0.0107,0.0125,-0.1818,0.0238"))),
    dict(id="weakiv", group="Causal inference", name="Weak-instrument-robust IV inference (AR, LM, CLR, LIML)", guide="causal-inference-guide/weak-iv.html", fn=causal_extra.weakiv,
         fields=[col("outcome", "Outcome"), col("treat", "Endogenous regressor"), cols("instruments", "Instruments"), cols("controls", "Controls", required=False), num("level", "Confidence level", 0.95), num("sims", "Simulation draws for the CLR test", 1000), num("seed", "Random seed", 0)],
         example=dict(file=CI + "card_full.csv", spec=dict(outcome="lwage", treat="educ", instruments=["nearc4", "nearc2"], controls=["exper", "expersq", "black", "smsa", "south"]))),
    dict(id="bayes_iv", group="Causal inference", name="Bayesian IV with a flat prior on instrument strength (Giannone-Lenza-Primiceri)", guide="causal-inference-guide/bayesian-iv.html", fn=ecb_methods.bayes_iv,
         fields=[col("outcome", "Outcome"), col("treat", "Endogenous regressor"), cols("instruments", "Instruments"), cols("controls", "Controls", required=False), col("time", "Time column (time-series data, optional)", required=False),
                 num("draws", "Posterior draws", 10000), num("burn", "Burn-in draws", 2000), num("level", "Credible level", 0.95), num("seed", "Random seed", 0)],
         example=dict(file=CI + "euler.csv", spec=dict(outcome="cons_growth", treat="real_rate", instruments=["inflation_l2", "cons_growth_l2", "income_growth_l2"], time="date"))),
    dict(id="bayes_scm", group="Causal inference", name="Bayesian synthetic control (spike-and-slab donor selection)", guide="causal-inference-guide/bayesian-synthetic-control.html", fn=ecb_methods.bayes_scm,
         fields=[col("outcome", "Outcome"), col("treat", "Treatment indicator (0/1)"), col("unit", "Unit identifier"), col("time", "Time variable"), txt("treated_unit", "Treated unit to show (blank = all, up to 5)", ""),
                 num("prior_r2", "Prior R-squared", 0.85), num("prior_df", "Prior sample size for the noise variance", 10), num("incl_prob", "Prior inclusion probability of each donor", 0.5),
                 num("g", "g-prior scale (blank = number of pre-treatment periods)", ""), sel("placebos", "Placebo-in-space tests", [["yes", "Yes"], ["no", "No"]], "yes"),
                 num("draws", "Posterior draws", 3000), num("burn", "Burn-in sweeps", 500), num("level", "Credible level", 0.90), num("seed", "Random seed", 0)],
         example=dict(file=CI + "prop99.csv", spec=dict(outcome="packs", treat="prop99", unit="state", time="year"))),
    dict(id="experiment", group="Causal inference", name="Randomised experiments: balance, adjustment, randomisation inference, power", guide="causal-inference-guide/experiments.html", fn=causal_extra.experiment,
         fields=[col("outcome", "Outcome"), col("treat", "Treatment (0/1)"), cols("covariates", "Pre-treatment covariates", required=False), num("draws", "Randomisation draws", 2000), num("seed", "Random seed", 0)],
         example=dict(file=CI + "nsw_experiment.csv", spec=dict(outcome="re78", treat="train", covariates=["age", "educ", "black", "hisp", "married", "nodegree", "re74", "re75"], draws=2000))),
    dict(id="mediation", group="Causal inference", name="Causal mediation analysis (ACME, ADE, sensitivity)", guide="causal-inference-guide/mediation.html", fn=causal_extra.mediation,
         fields=[col("outcome", "Outcome"), col("treat", "Treatment (0/1)"), col("mediator", "Mediator"), cols("covariates", "Pre-treatment covariates", required=False), sel("interaction", "Treatment-by-mediator interaction", [["no", "No"], ["yes", "Yes"]], "no"),
                 num("boot", "Bootstrap replications", 500), num("seed", "Random seed", 0)],
         example=dict(file=CI + "nsw_mediation.csv", spec=dict(outcome="re78", treat="train", mediator="employed78", covariates=["age", "educ", "black", "hisp", "married", "nodegree", "re74", "re75"], boot=300))),
    dict(id="leebounds", group="Causal inference", name="Lee bounds for sample selection and attrition", guide="causal-inference-guide/lee-bounds.html", fn=causal_extra.leebounds,
         fields=[col("outcome", "Outcome (missing where not selected)"), col("treat", "Treatment (0/1)"), col("selected", "Selection indicator (1 = outcome observed)"), num("ymin", "Lowest possible outcome (Manski bound, optional)", ""), num("ymax", "Highest possible outcome (Manski bound, optional)", ""),
                 num("boot", "Bootstrap replications", 500), num("seed", "Random seed", 0)],
         example=dict(file=CI + "nsw_attrition.csv", spec=dict(outcome="earn_if_employed", treat="train", selected="employed78", boot=300))),
    dict(id="qte", group="Causal inference", name="Distributional effects: quantile treatment effects and KS tests", guide="causal-inference-guide/quantile-effects.html", fn=causal_extra.qte,
         fields=[col("outcome", "Outcome"), col("treat", "Treatment (0/1)"), cols("covariates", "Covariates (conditional quantile regression)", required=False), num("taus", "Quantiles (comma-separated)", "0.1,0.25,0.5,0.75,0.9"),
                 num("boot", "Bootstrap replications", 500), num("seed", "Random seed", 0)],
         example=dict(file=CI + "nsw_mediation.csv", spec=dict(outcome="re78", treat="train", covariates=["age", "educ", "black", "hisp", "married", "nodegree", "re74", "re75"], boot=300))),
]

MODELS += [
    dict(id="arima", group="Time series", name="ARIMA / SARIMA with forecast evaluation", guide="time-series-guide/arima.html", fn=ts_extra.arima,
         fields=[col("y", "Series"), TIME, sel("d", "Differencing order d", [["auto", "Automatic (ADF)"], ["0", "0"], ["1", "1"], ["2", "2"]], "auto"),
                 num("max_p", "Largest p in the grid", 3), num("max_q", "Largest q in the grid", 3), num("season", "Seasonal period (0 = none)", 0),
                 sel("sdiff", "Seasonal differencing", [["no", "No"], ["yes", "Yes"]], "no"), num("holdout", "Hold-out periods", 12)],
         example=dict(file=OX + "pce_inflation.csv", spec=dict(y="infl", time="date", d="0", max_p=2, max_q=2, holdout=24))),
    dict(id="garch", group="Time series", name="GARCH, GJR and EGARCH volatility models", guide="time-series-guide/garch.html", fn=ts_extra.garch,
         fields=[col("y", "Return series"), TIME, sel("model", "Reported model", [["best", "Lowest BIC"], ["GARCH, t", "GARCH, t"], ["GJR, t", "GJR, t"], ["EGARCH, t", "EGARCH, t"],
                                                                                 ["GJR, skewed t", "GJR, skewed t"], ["EGARCH, skewed t", "EGARCH, skewed t"]], "best")],
         example=dict(file=OX + "markets.csv", spec=dict(y="sp500_return", time="date"))),
    dict(id="quantile", group="Time series", name="Quantile regression (growth at risk)", guide="time-series-guide/quantile.html", fn=ts_extra.quantile,
         fields=[col("y", "Dependent variable"), cols("x", "Explanatory variables"), TIME, num("taus", "Quantiles (comma-separated)", "0.05,0.25,0.5,0.75,0.95"),
                 num("boot", "Bootstrap replications", 200), num("block", "Block length (1 = pairs bootstrap)", 8), num("seed", "Random seed", 0)],
         example=dict(file=OX + "growth_risk.csv", spec=dict(y="growth_next4", x=["spread", "term", "growth"], time="date", boot=100, block=8))),
    dict(id="cointegration", group="Time series", name="Cointegration tests (Engle-Granger, Johansen, Gregory-Hansen)", guide="time-series-guide/cointegration.html", fn=ts_extra.cointegration,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors"), TIME, num("sims", "Simulation replications (break test critical values)", 100), num("seed", "Random seed", 0)],
         example=dict(file=OX + "taylor.csv", spec=dict(y="fedfunds", x=["inflation"], time="date", sims=60))),
    dict(id="qardl", group="Time series", name="Quantile ARDL (QARDL)", guide="time-series-guide/qardl.html", fn=ts_more.qardl,
         fields=[col("y", "Dependent variable"), cols("x", "Long-run regressors"), TIME,
                 num("p", "Lags of y (p; blank or auto = BIC)", "auto"), num("q", "Lags of x (q)", 1),
                 num("taus", "Quantiles (comma separated)", "0.1, 0.25, 0.5, 0.75, 0.9"),
                 num("boot", "Bootstrap replications", 200), num("block", "Block length (blank = n^(1/3))", ""), num("seed", "Random seed", 0)],
         example=dict(file=TS + "dividends_earnings.csv", spec=dict(y="log_real_dividend", x=["log_real_earnings"], time="year", p="auto", boot=100))),
    dict(id="qq", group="Time series", name="Quantile-on-quantile regression", guide="time-series-guide/quantile-on-quantile.html", fn=ts_more.qq,
         fields=[col("y", "Dependent variable"), col("x", "Explanatory variable"), TIME,
                 sel("step", "Quantile grid", [["0.1", "0.1, 0.2, ..., 0.9"], ["0.05", "0.05, 0.10, ..., 0.95 (slower)"]], "0.1"),
                 num("bandwidth", "Kernel bandwidth h", 0.05), sel("lag_y", "Include y(t-1)", [["yes", "Yes"], ["no", "No"]], "yes")],
         example=dict(file=OX + "markets.csv", spec=dict(y="krw_change", x="sp500_return", time="date", step="0.1", bandwidth=0.05))),
    dict(id="fourier_coint", group="Time series", name="Fourier cointegration test (Tsong et al.)", guide="time-series-guide/fourier-cointegration.html", fn=ts_more.fourier_coint,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors (up to four)"), TIME,
                 sel("trend", "Deterministic terms", [["c", "Constant"], ["ct", "Constant and trend"]], "c"),
                 num("leads", "Leads and lags of the differences (DOLS)", 2), num("kmax", "Largest frequency", 3),
                 num("sims", "Simulation replications (critical values)", 1000), num("seed", "Random seed", 0)],
         example=dict(file=TS + "dividends_earnings.csv", spec=dict(y="log_real_dividend", x=["log_real_earnings"], time="year", trend="c", sims=500))),
    # ------------------------------------------------------------------ macro paper workflows (pre-tests, estimation, diagnostics, robustness)
    dict(id="proxy_svar", group="Time series", name="Proxy SVAR workflow (external instrument)", guide="time-series-guide/proxy-svar.html", fn=wf_var.proxy_svar,
         fields=[cols("vars", "VAR variables"), col("shock", "Policy variable the shock moves (blank = the first)", required=False),
                 col("instrument", "Instrument (external shock series)"), col("alt_instrument", "Second instrument for robustness (optional)", required=False), TIME,
                 sel("transform", "Transformation", [["levels", "Levels (as given)"], ["diff", "First differences"]], "levels"),
                 num("lags", "VAR lags (blank = by the criterion)", ""), num("max_lags", "Maximum lag", 12), sel("ic", "Lag selection", [["aic", "AIC"], ["bic", "BIC"], ["hqic", "HQIC"]], "aic"),
                 num("horizon", "Horizon", 36), num("boot", "Bootstrap replications", 200), sel("level", "Confidence band", [["90", "90%"], ["95", "95%"], ["68", "68%"]], "90"),
                 num("size", "Shock size (units of the policy variable)", 1)],
         example=dict(file=TS + "monetary_proxy.csv", spec=dict(vars=["ffr", "log_ip", "log_cpi", "credit_spread"], shock="ffr", instrument="mp_shock", time="date",
                                                                lags=12, horizon=48, boot=200, level="90"))),
    dict(id="maxshare_svar", group="Time series", name="Long-run and max-share SVAR workflow (Blanchard-Quah, Uhlig, news shocks)", guide="time-series-guide/max-share-svar.html", fn=wf_var.maxshare_svar,
         fields=[cols("vars", "VAR variables"), col("target", "Target variable (blank = the first)", required=False), TIME,
                 sel("identification", "Identification", [["maxshare", "Maximum variance share (Uhlig; Francis et al.)"], ["longrun", "Long-run restriction (Blanchard-Quah)"],
                                                          ["news", "News shock: max share, no impact effect (Barsky-Sims)"]], "maxshare"),
                 sel("cumulate", "Target in growth rates: shares of its level", [["yes", "Yes"], ["no", "No"]], "yes"),
                 num("share_horizon", "Horizon of the maximised share", 40),
                 sel("transform", "Transformation", [["levels", "Levels (as given)"], ["diff", "First differences"]], "levels"),
                 num("lags", "VAR lags (blank = by the criterion)", ""), num("max_lags", "Maximum lag", 8), sel("ic", "Lag selection", [["aic", "AIC"], ["bic", "BIC"], ["hqic", "HQIC"]], "aic"),
                 num("horizon", "Horizon", 40), num("boot", "Bootstrap replications", 200), sel("level", "Confidence band", [["90", "90%"], ["95", "95%"], ["68", "68%"]], "90")],
         example=dict(file=TS + "us_macro.csv", spec=dict(vars=["gdp_growth", "unemp", "inflation"], target="gdp_growth", identification="maxshare", cumulate="yes",
                                                          share_horizon=40, time="date", lags=4, horizon=40, boot=200, level="90"))),
    dict(id="lp_iv", group="Time series", name="LP-IV and smooth local projections workflow", guide="time-series-guide/lp-iv.html", fn=wf_var.lp_iv,
         fields=[col("y", "Response variable"), col("shock", "Shock or policy variable"), col("instrument", "Instrument (blank = treat the shock as exogenous)", required=False),
                 cols("contemp", "Contemporaneous controls (ordered before the shock)", required=False), cols("controls", "Lagged controls", required=False), TIME,
                 num("lags", "Lags", 12), num("horizon", "Horizon", 36),
                 sel("outcome", "Outcome", [["level", "y(t+h)"], ["diff", "y(t+h) - y(t-1)"], ["cumsum", "Cumulative sum"]], "level"),
                 num("penalty_order", "Smoothness penalty order (2 = towards a line)", 2), num("max_lags", "Maximum lag (VAR comparison)", 12), sel("ic", "Lag selection", [["aic", "AIC"], ["bic", "BIC"], ["hqic", "HQIC"]], "aic")],
         example=dict(file=TS + "monetary_proxy.csv", spec=dict(y="log_cpi", shock="ffr", instrument="mp_shock", controls=["log_ip", "credit_spread"], time="date",
                                                                lags=12, horizon=36))),
    dict(id="qvar", group="Time series", name="Quantile VAR and quantile local projections workflow", guide="time-series-guide/quantile-var.html", fn=wf_var.qvar,
         fields=[cols("vars", "Variables (in the recursive order)"), col("shock", "Shock variable (blank = the first)", required=False),
                 col("response", "Response variable (blank = the last)", required=False), TIME, txt("quantiles", "Quantiles", "0.1, 0.5, 0.9"),
                 num("lags", "Lags", 2), num("horizon", "Horizon", 12), num("boot", "Bootstrap replications (0 = none)", 100), num("max_lags", "Maximum lag", 8),
                 sel("ic", "Lag selection", [["bic", "BIC"], ["aic", "AIC"], ["hqic", "HQIC"]], "bic")],
         example=dict(file=TS + "growth_risk.csv", spec=dict(vars=["spread", "growth"], shock="spread", response="growth", time="date", quantiles="0.1, 0.5, 0.9",
                                                             lags=2, horizon=12, boot=100))),
    dict(id="asym_causality", group="Time series", name="Asymmetric causality workflow (Hatemi-J)", guide="time-series-guide/asymmetric-causality.html", fn=wf_var.asym_causality,
         fields=[col("y", "Effect variable"), col("x", "Causing variable"), TIME, num("max_lags", "Maximum lag", 8),
                 sel("ic", "Lag selection", [["hjc", "HJC (Hatemi-J)"], ["aic", "AIC"], ["bic", "BIC"]], "hjc"),
                 num("dmax", "Extra lags dmax (blank = from the unit-root tests)", ""), num("boot", "Bootstrap replications", 300)],
         example=dict(file=TS + "passthrough.csv", spec=dict(y="baa_yield", x="fedfunds", time="date", max_lags=12, boot=300))),
    dict(id="freq_causality", group="Time series", name="Frequency-domain and time-varying Granger causality workflow", guide="time-series-guide/frequency-causality.html", fn=wf_var.freq_causality,
         fields=[col("y", "Effect variable"), col("x", "Causing variable"), TIME,
                 sel("transform", "Transformation", [["auto", "Difference the I(1) series"], ["levels", "Levels"], ["diff", "First differences"]], "auto"),
                 num("lags", "Lags (blank = by the criterion)", ""), num("max_lags", "Maximum lag", 8), sel("ic", "Lag selection", [["aic", "AIC"], ["bic", "BIC"], ["hqic", "HQIC"]], "aic"),
                 sel("augment", "Lag-augmented time-varying tests", [["yes", "Yes (one extra lag)"], ["no", "No"]], "yes"),
                 num("window", "Minimum window (blank = 20% of the sample)", ""), num("sims", "Simulations for critical values", 500)],
         example=dict(file=TS + "growth_risk.csv", spec=dict(y="growth", x="term", time="date", max_lags=8))),
    dict(id="dfm_nowcast", group="Time series", name="Dynamic factor nowcasting workflow (mixed frequency, news decomposition)", guide="time-series-guide/dfm-nowcast.html", fn=wf_trend.dfm_nowcast,
         fields=[cols("monthly", "Monthly indicators"), col("quarterly", "Quarterly target (value in the last month of each quarter)"), TIME,
                 num("factors", "Number of factors (blank = Bai-Ng)", ""), num("factor_lags", "Factor VAR lags", 2),
                 sel("idio_ar", "AR(1) idiosyncratic errors", [["yes", "Yes"], ["no", "No"]], "yes"),
                 num("eval_quarters", "Quarters in the out-of-sample evaluation", 20), num("news_months", "Months of new data in the news decomposition", 1)],
         example=dict(file=TS + "nowcast_us.csv", spec=dict(monthly=["ip_growth", "unrate_change", "cpi_inflation", "sp500_return", "baa_spread", "term_spread", "m2_growth"],
                                                            quarterly="gdp_growth", time="date", factor_lags=2, eval_quarters=20))),
    dict(id="midas", group="Time series", name="MIDAS regression workflow (mixed-frequency nowcasting)", guide="time-series-guide/midas.html", fn=wf_trend.midas,
         fields=[col("y", "Quarterly target (value in the last month of each quarter)"), col("x", "Monthly predictor"), TIME,
                 sel("weights", "Weighting scheme", [["expalmon", "Exponential Almon"], ["beta", "Beta"]], "expalmon"),
                 num("k", "Monthly lags (blank = by BIC)", ""), num("max_k", "Largest number of monthly lags", 18), num("ylags", "Autoregressive lags of the target", 1)],
         example=dict(file=TS + "nowcast_us.csv", spec=dict(y="gdp_growth", x="ip_growth", time="date", weights="expalmon", max_k=18, ylags=1))),
    dict(id="hlw_rstar", group="Time series", name="Natural rate of interest workflow (Holston-Laubach-Williams)", guide="time-series-guide/hlw-rstar.html", fn=wf_trend.hlw_rstar,
         fields=[col("y", "Log real GDP x 100"), col("inflation", "Inflation (annualised quarterly)"), col("rate", "Nominal policy rate"), TIME,
                 num("lambda_g", "Signal-to-noise ratio lambda_g", 0.05), num("lambda_z", "Signal-to-noise ratio lambda_z", 0.03)],
         example=dict(file=TS + "macro_quarterly.csv", spec=dict(y="log_gdp", inflation="pce_inflation", rate="fedfunds", time="date", lambda_g=0.05, lambda_z=0.03))),
    dict(id="ucsv", group="Time series", name="Trend inflation workflow (UC-SV, Stock-Watson)", guide="time-series-guide/ucsv.html", fn=wf_trend.ucsv,
         fields=[col("y", "Inflation"), TIME, num("gamma", "Volatility of volatility gamma", 0.2), num("draws", "Posterior draws", 5000), num("burn", "Burn-in draws", 2000),
                 num("particles", "Particles (real-time filter)", 2000), num("seed", "Random seed", 12345)],
         example=dict(file=TS + "macro_quarterly.csv", spec=dict(y="pce_inflation", time="date", gamma=0.2, draws=5000, burn=2000, particles=2000, seed=12345))),
    dict(id="bn_filter", group="Time series", name="Output gap workflow (Beveridge-Nelson filter, Kamber-Morley-Wong)", guide="time-series-guide/bn-filter.html", fn=wf_trend.bn_filter,
         fields=[col("y", "Log output x 100 (or set Log to yes)"), col("recession", "Recession indicator 0/1 (optional)", required=False), TIME,
                 sel("log", "Take 100 x log first", [["no", "No"], ["yes", "Yes"]], "no"), num("p", "AR lags for growth", 12),
                 txt("delta", "Signal-to-noise ratio delta (automatic, ols or a number)", "automatic"), txt("break_date", "Break in mean growth for robustness (period label, optional)", "")],
         example=dict(file=TS + "macro_quarterly.csv", spec=dict(y="log_gdp", recession="nber_recession", time="date", p=12, delta="automatic", break_date="2006Q1"))),
    dict(id="ms_dfm", group="Time series", name="Business-cycle regimes workflow (Markov-switching dynamic factor model)", guide="time-series-guide/ms-dfm.html", fn=wf_trend.ms_dfm,
         fields=[cols("vars", "Coincident indicators (growth rates)"), col("reference", "Reference recession indicator 0/1 (optional)", required=False), TIME,
                 num("regimes", "Regimes", 2), num("order", "AR order of the factor", 2)],
         example=dict(file=TS + "coincident_us.csv", spec=dict(vars=["gdp_growth", "cons_growth", "inv_growth", "income_growth"], reference="nber_recession", time="date",
                                                               regimes=2, order=2))),
    dict(id="kss_ur", group="Time series", name="Nonlinear unit-root workflow (KSS and Fourier KSS)", guide="time-series-guide/kss.html", fn=wf_nonlin.kss_ur,
         fields=[col("y", "Series"), TIME, sel("deterministic", "Deterministic terms", [["demeaned", "Demeaned"], ["detrended", "Detrended"], ["raw", "None"]], "demeaned"),
                 num("max_lags", "Maximum lag", 12), sel("ic", "Lag selection", [["bic", "BIC"], ["aic", "AIC"]], "bic"), num("kmax", "Largest Fourier frequency", 3),
                 num("sims", "Simulations for p-values", 1000), num("seed", "Random seed", 2024)],
         example=dict(file=TS + "real_rate.csv", spec=dict(y="real_rate", time="date", deterministic="demeaned", max_lags=12, ic="bic", kmax=3, sims=1000))),
    dict(id="tar_coint", group="Time series", name="Threshold cointegration workflow (Enders-Siklos, Hansen-Seo)", guide="time-series-guide/threshold-cointegration.html", fn=wf_nonlin.tar_coint,
         fields=[col("y", "Dependent variable"), col("x", "Cointegrating partner"), TIME, num("lags", "Lags of the differences", 2), num("trim", "Trimming", 0.10),
                 num("boot", "Bootstrap replications (SupLM)", 200), num("sims", "Simulations (Enders-Siklos)", 500), num("seed", "Random seed", 7)],
         example=dict(file=TS + "irates.csv", spec=dict(y="r120", x="r12", time="month", lags=2, trim=0.10, boot=200, sims=500))),
    dict(id="ardl_boot", group="Time series", name="Bootstrap ARDL bounds test and dynamic simulation workflow", guide="time-series-guide/bootstrap-ardl.html", fn=wf_nonlin.ardl_boot,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors"), TIME, num("max_lags", "Maximum lag of the dependent variable", 4), num("max_order", "Maximum lag of the regressors", 4),
                 sel("ic", "Lag selection", [["bic", "BIC"], ["aic", "AIC"]], "bic"), sel("trend", "Linear trend", [["no", "No"], ["yes", "Yes"]], "no"),
                 num("boot", "Bootstrap replications", 499), col("shock", "Regressor to shock (blank = the first)", required=False), num("size", "Size of the change (blank = one s.d. of its change)", ""),
                 num("horizon", "Simulation horizon", 40), num("seed", "Random seed", 11)],
         example=dict(file=TS + "dividends_earnings.csv", spec=dict(y="log_real_dividend", x=["log_real_earnings"], time="year", max_lags=4, max_order=4, ic="bic", boot=499, horizon=40))),
    dict(id="panel_nardl", group="Panel data", name="Panel NARDL workflow (asymmetric pooled mean group)", guide="panel-data-guide/panel-nardl.html", fn=wf_nonlin.panel_nardl,
         fields=[col("y", "Dependent variable"), col("x", "Asymmetric regressor"), cols("controls", "Symmetric controls", required=False), UNIT, PTIME,
                 num("horizon", "Multiplier horizon", 10)],
         example=dict(file=PD + "gasoline.csv", spec=dict(y="lgaspcar", x="lrpmg", controls=["lincomep", "lcarpcap"], unit="country", time="year", horizon=10))),
    dict(id="pstr", group="Panel data", name="Panel smooth transition regression workflow (PSTR)", guide="panel-data-guide/pstr.html", fn=wf_nonlin.pstr,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors"), col("transition", "Transition variable"), cols("alt_transition", "Other candidate transition variables", required=False),
                 UNIT, PTIME],
         example=dict(file=PD + "produc.csv", spec=dict(y="log_gsp", x=["log_pcap", "log_pc", "log_emp"], transition="unemp", alt_transition=["log_pcap"], unit="state", time="year"))),
    dict(id="wavelet", group="Time series", name="Wavelet coherence", guide="time-series-guide/wavelet.html", fn=ts_extra.wavelet,
         fields=[col("x", "First series"), col("y", "Second series"), TIME, num("pmin", "Shortest period", 16), num("pmax", "Longest period", ""), num("sims", "Simulation replications", 100), num("seed", "Random seed", 0)],
         example=dict(file=OX + "wavelet_us.csv", spec=dict(x="infl", y="m2", time="date", pmin=16, pmax=256, sims=60))),
    dict(id="unitroot", group="Time series", name="Unit-root and stationarity tests (ADF, DF-GLS, PP, KPSS, Zivot-Andrews)", guide="time-series-guide/unit-root.html", fn=ts_extra.unitroot,
         fields=[col("y", "Series"), TIME, num("maxlag", "Maximum lag", 8), sel("ic", "Lag selection", [["bic", "BIC"], ["aic", "AIC"]], "bic"),
                 num("sims", "Simulation replications (DF-GLS critical values)", 200), num("seed", "Random seed", 0)],
         example=dict(file=OX + "us_macro.csv", spec=dict(y="tbilrate", time="date", maxlag=8, ic="bic", sims=100))),
    dict(id="unobserved", group="Time series", name="Unobserved components: trend-cycle decomposition (with HP and Hamilton filters)", guide="time-series-guide/trend-cycle.html", fn=ts_extra.unobserved,
         fields=[col("y", "Series (a level, e.g. log GDP)"), TIME, sel("log", "Take 100 x log first", [["no", "No"], ["yes", "Yes"]], "no"),
                 sel("trend", "Trend", [["smooth trend", "Smooth trend (integrated random walk)"], ["local linear trend", "Local linear trend"], ["random walk with drift", "Random walk with drift"]], "smooth trend"),
                 sel("cycle", "Add a stochastic cycle", [["yes", "Yes"], ["no", "No"]], "yes"), num("ppy", "Periods per year (4 = quarterly, 12 = monthly)", 4),
                 num("pmin", "Shortest cycle (periods)", 6), num("pmax", "Longest cycle (periods)", 40)],
         example=dict(file=OX + "us_gdp_level.csv", spec=dict(y="gdp_level", time="date", log="no", trend="smooth trend", cycle="yes", ppy=4, pmin=6, pmax=40))),
    dict(id="forecast_eval", group="Time series", name="Forecast comparison (rolling forecasts, Diebold-Mariano tests)", guide="time-series-guide/forecast-comparison.html", fn=ts_extra.forecast_eval,
         fields=[col("y", "Series to forecast"), TIME, num("h", "Forecast horizon", 1), num("window", "Initial estimation window", ""), num("maxp", "Maximum AR lags", 4),
                 sel("loss", "Loss function", [["squared", "Squared error"], ["absolute", "Absolute error"]], "squared"),
                 sel("benchmark", "Benchmark", [["random walk", "Random walk"], ["historical mean", "Historical mean"], ["AR (BIC)", "AR (BIC)"], ["exponential smoothing", "Damped exponential smoothing"]], "random walk")],
         example=dict(file=OX + "us_macro.csv", spec=dict(y="inflation", time="date", h=1, window=100, maxp=4, loss="squared", benchmark="random walk"))),
    dict(id="connectedness", group="Time series", name="Connectedness and spillovers (Diebold-Yilmaz)", guide="time-series-guide/spillovers.html", fn=ts_extra.connectedness,
         fields=[cols("x", "Variables (two or more)"), TIME, num("horizon", "Forecast horizon", 10), num("maxlag", "Maximum VAR lag (BIC)", 6), num("window", "Rolling window", 120)],
         example=dict(file="time-series-guide/examples/returns.csv", spec=dict(x=["sp500_return", "ip_growth", "d_fedfunds", "d_credit_spread"], time="date", horizon=10, maxlag=6, window=120))),
    dict(id="tvp_connectedness", group="Time series", name="TVP-VAR connectedness (Antonakakis-Gabauer dynamic spillovers)", guide="time-series-guide/tvp-connectedness.html", fn=ts_connect.tvp_connectedness,
         fields=[cols("x", "Variables (two or more, stationary)"), TIME, num("horizon", "Forecast horizon", 10), num("lags", "VAR lags (blank = BIC)", ""), num("maxlag", "Maximum lag for BIC", 4),
                 num("kappa1", "Forgetting factor, coefficients", 0.99), num("kappa2", "Decay factor, covariance", 0.99)],
         example=dict(file="time-series-guide/examples/returns.csv", spec=dict(x=["sp500_return", "ip_growth", "d_fedfunds", "d_credit_spread"], time="date", horizon=10, maxlag=4))),
    dict(id="cross_quantilogram", group="Time series", name="Cross-quantilogram (directional tail predictability)", guide="time-series-guide/cross-quantilogram.html", fn=ts_connect.cross_quantilogram,
         fields=[col("y", "Series to predict"), col("x", "Predicting series"), TIME, txt("quantiles", "Quantiles (same for both series)", "0.05,0.1,0.5,0.9,0.95"),
                 num("lags", "Number of lags", 10), num("boot", "Bootstrap replications", 200), num("block", "Mean block length (blank = T^(1/3))", ""), num("seed", "Random seed", 0)],
         example=dict(file="finance-guide/examples/eustock.csv", spec=dict(y="r_ftse", x="r_dax", time="t", lags=10, boot=200, quantiles="0.05,0.1,0.5,0.9,0.95"))),
    dict(id="tvar_copula", group="Time series", name="Threshold VAR with an endogenous threshold (copula control function)", guide="time-series-guide/tvar-endogenous-threshold.html", fn=ecb_methods.tvar_copula,
         fields=[cols("vars", "VAR variables (two or more)"), col("threshold_var", "Threshold variable (current value, outside the VAR)"), TIME, num("lags", "VAR lags (blank = AIC)", ""), num("maxlag", "Maximum lag for AIC", 4),
                 sel("control", "Control function", [["gaussian", "Gaussian copula"], ["hermite", "Gaussian copula + Hermite term"], ["none", "None (exogenous threshold)"]], "gaussian"),
                 num("trim", "Trimming share", 0.10), num("grid", "Threshold grid points", 60), num("boot", "Bootstrap replications", 199), num("block", "Block length (blank = T^(1/3))", ""),
                 num("horizon", "IRF horizon", 20), num("level", "Confidence level for the threshold", 0.90), num("seed", "Random seed", 0)],
         example=dict(file="time-series-guide/examples/taylor.csv", spec=dict(vars=["inflation", "fedfunds"], threshold_var="output_gap", time="date", maxlag=4, boot=199))),
    dict(id="granger_ty", group="Time series", name="Granger causality in levels (Toda-Yamamoto)", guide="time-series-guide/granger-causality.html", fn=ts_extra.granger_ty,
         fields=[cols("x", "Variables (two or more, in levels)"), TIME, num("dmax", "Extra lags dmax (highest order of integration)", 1), sel("ic", "Lag criterion", [["aic", "AIC"], ["bic", "BIC"], ["hqic", "HQIC"]], "aic"),
                 num("lags", "Lags p (blank = criterion)", ""), num("maxlag", "Maximum lag", 8)],
         example=dict(file="time-series-guide/examples/money.csv", spec=dict(x=["log_price", "log_m2", "log_gdp"], time="date", dmax=1, ic="aic", maxlag=8))),
    dict(id="seasonal", group="Time series", name="Seasonal decomposition and adjustment (STL)", guide="time-series-guide/seasonality.html", fn=ts_extra.seasonal,
         fields=[col("y", "Series"), TIME, num("period", "Seasonal period (4 quarterly, 12 monthly)", 4), sel("mode", "Decomposition", [["multiplicative", "Multiplicative (log)"], ["additive", "Additive"]], "multiplicative"),
                 sel("robust", "Robust to outliers", [["yes", "Yes"], ["no", "No"]], "yes"), num("swindow", "Seasonal window (odd; larger = more stable pattern)", 7)],
         example=dict(file=OX + "uk_gas.csv", spec=dict(y="gas", time="date", period=4, mode="multiplicative", robust="yes", swindow=7))),
    dict(id="longmemory", group="Time series", name="Long memory (GPH and local Whittle fractional integration)", guide="time-series-guide/long-memory.html", fn=ts_extra.longmemory,
         fields=[col("y", "Series"), TIME, sel("transform", "Transform", [["level", "Level"], ["absolute", "Absolute deviation"], ["squared", "Squared deviation"], ["log absolute", "Log absolute deviation"]], "level"),
                 num("power", "Bandwidth power (m = n^power)", 0.65)],
         example=dict(file=OX + "us_macro.csv", spec=dict(y="inflation", time="date", transform="level", power=0.65))),
    dict(id="factors", group="Time series", name="Factor model (principal components, Bai-Ng number of factors)", guide="time-series-guide/factor-models.html", fn=ts_extra.factors,
         fields=[cols("x", "Variables (five or more, stationary)"), TIME, num("kmax", "Maximum factors", 8), num("r", "Number of factors to extract (blank = IC_p2)", "")],
         example=dict(file=OX + "inflation_countries.csv", spec=dict(x=['USA', 'CAN', 'MEX', 'CHL', 'COL', 'GBR', 'FRA', 'DEU', 'ITA', 'ESP', 'NLD', 'BEL', 'AUT', 'SWE', 'NOR', 'DNK', 'FIN', 'CHE', 'IRL', 'PRT', 'GRC', 'HUN', 'JPN', 'KOR', 'AUS', 'NZL', 'IND', 'IDN', 'THA', 'MYS', 'PHL', 'ZAF', 'ISR', 'EGY'], time="date", kmax=6))),
    dict(id="spectral", group="Time series", name="Spectral analysis (cycles, coherence)", guide="time-series-guide/spectral-analysis.html", fn=ts_extra.spectral,
         fields=[col("y", "Series"), col("x", "Second series for coherence", required=False), TIME, num("ppy", "Periods per year (4 quarterly, 12 monthly)", 4),
                 sel("detrend", "Detrend", [["linear", "Linear trend"], ["mean", "Mean only"], ["none", "None"]], "linear"), num("segment", "Welch segment length", "")],
         example=dict(file=OX + "us_macro.csv", spec=dict(y="gdp_growth", x="unemp", time="date", ppy=4, detrend="linear"))),
    dict(id="tvp_regression", group="Time series", name="Time-varying-parameter regression (Kalman filter)", guide="time-series-guide/time-varying-parameters.html", fn=ts_extra.tvp_regression,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors"), TIME],
         example=dict(file=OX + "phillips.csv", spec=dict(y="inflation", x=["inflation_lag", "unemp"], time="date"))),
]

MODELS += [
    dict(id="hausman_taylor", group="Panel data", name="Hausman-Taylor estimator (endogenous and time-invariant regressors)", guide="panel-data-guide/hausman-taylor.html", fn=panel_extra.hausman_taylor,
         fields=[col("y", "Dependent variable"), cols("x1", "Time-varying, exogenous", required=False), cols("x2", "Time-varying, endogenous", required=False), cols("z1", "Time-invariant, exogenous", required=False),
                 cols("z2", "Time-invariant, endogenous", required=False), UNIT, PTIME],
         example=dict(file=PD + "psid_wages.csv", spec=dict(y="lwage", x1=["occ", "south", "smsa", "ind"], x2=["exp", "exp2", "wks", "ms", "union"], z1=["fem", "blk"], z2=["ed"], unit="id", time="year"))),
    dict(id="punitroot", group="Panel data", name="Panel unit-root tests (Levin-Lin-Chu type, IPS, Fisher, Hadri)", guide="panel-data-guide/panel-unit-root.html", fn=panel_extra.punitroot,
         fields=[col("y", "Variable to test"), UNIT, PTIME, sel("trend", "Deterministic terms", [["c", "Constant"], ["ct", "Constant and trend"]], "c"), sel("ic", "Lag criterion", [["aic", "AIC"], ["bic", "BIC"]], "aic"),
                 num("maxlag", "Maximum lags", 2), sel("demean", "Remove cross-sectional means", [["no", "No"], ["yes", "Yes"]], "no"), num("sims", "Simulation replications", 200), num("seed", "Random seed", 0)],
         example=dict(file=PD + "inflation_panel.csv", spec=dict(y="inflation", unit="country", time="year", sims=100))),
    dict(id="dh_causality", group="Panel data", name="Panel Granger causality (Dumitrescu-Hurlin)", guide="panel-data-guide/panel-granger.html", fn=panel_extra.dh_causality,
         fields=[col("y", "Variable that may be caused"), col("x", "Variable that may cause it"), UNIT, PTIME, num("lags", "Lags", 1), sel("diff_y", "First-difference the caused variable", [["no", "No"], ["yes", "Yes"]], "no"),
                 sel("diff_x", "First-difference the causing variable", [["no", "No"], ["yes", "Yes"]], "no")],
         example=dict(file=PD + "garrett.csv", spec=dict(y="gdp_growth", x="unem", unit="country", time="year", lags=1, diff_x="yes"))),
    dict(id="cre", group="Panel data", name="Correlated random effects (Mundlak) and robust Hausman test", guide="panel-data-guide/mundlak-cre.html", fn=panel_extra.cre,
         fields=[col("y", "Dependent variable"), cols("x", "Time-varying regressors"), cols("z", "Time-invariant regressors", required=False), UNIT, PTIME, sel("time_effects", "Period dummies", [["yes", "Yes"], ["no", "No"]], "yes")],
         example=dict(file=PD + "wagepan_full.csv", spec=dict(y="lwage", x=["union", "married", "expersq"], z=["educ", "black", "hisp"], unit="nr", time="year"))),
    dict(id="ife", group="Panel data", name="Interactive fixed effects (Bai 2009): common factors with unit-specific loadings", guide="panel-data-guide/interactive-fixed-effects.html", fn=panel_extra.ife,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors"), UNIT, PTIME, num("factors", "Number of factors", 2), sel("effects", "Additive effects removed first", [["twoway", "Unit and period"], ["unit", "Unit only"], ["none", "None"]], "twoway"),
                 num("rmax", "Largest number of factors compared", 5)],
         example=dict(file=PD + "cigar.csv", spec=dict(y="log_sales", x=["log_price", "log_income"], unit="state", time="year", factors=2))),
]

MODELS += [
    dict(id="twfe", group="Panel data", name="Two-way fixed effects: clustering, wild bootstrap, placebo", guide="panel-data-guide/twfe.html", fn=panel_extra.twfe,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors (the first is tested with the bootstrap)"), UNIT, PTIME, num("boot", "Wild cluster bootstrap draws", 499), num("placebo", "Placebo experiment draws (0 = skip)", 200), num("seed", "Random seed", 0)],
         example=dict(file=PD + "cigar.csv", spec=dict(y="log_sales", x=["log_price", "log_income"], unit="state", time="year", boot=299, placebo=100))),
    dict(id="dpthresh", group="Panel data", name="Dynamic panel threshold regression", guide="panel-data-guide/dpthresh.html", fn=panel_extra.dpthresh,
         fields=[col("y", "Dependent variable (its lag is a regressor)"), col("x", "Regressor with a threshold effect"), cols("controls", "Controls (no threshold)", required=False), UNIT, PTIME,
                 col("tvar", "Threshold variable (blank = the regressor); its lag is used", required=False), num("trim", "Trimming share", 0.15), num("grid", "Grid points", 71), num("boot", "Bootstrap draws (threshold test)", 99), num("seed", "Random seed", 0)],
         example=dict(file=PD + "laborsupply.csv", spec=dict(y="lnhr", x="lnwg", controls=["kids"], unit="id", time="year", boot=49))),
    dict(id="pcoint", group="Panel data", name="Panel cointegration tests (Kao, Westerlund-type, CIPS)", guide="panel-data-guide/pcoint.html", fn=panel_extra.pcoint,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors"), UNIT, PTIME, num("sims", "Simulation replications", 200), num("seed", "Random seed", 0)],
         example=dict(file=PD + "gasoline.csv", spec=dict(y="lgaspcar", x=["lincomep", "lrpmg", "lcarpcap"], unit="country", time="year", sims=100))),
    dict(id="pquant", group="Panel data", name="Panel quantile regression (pooled, Canay, MM-QR)", guide="panel-data-guide/pquant.html", fn=panel_extra.pquant,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors"), UNIT, PTIME, sel("time_effects", "Period dummies", [["yes", "Yes"], ["no", "No"]], "yes"),
                 num("taus", "Quantiles (comma-separated, at least three)", "0.1,0.25,0.5,0.75,0.9"), num("boot", "Bootstrap replications (over units)", 100), num("seed", "Random seed", 0)],
         example=dict(file=PD + "wagepan_full.csv", spec=dict(y="lwage", x=["union", "married", "expersq"], unit="nr", time="year", boot=30))),
    dict(id="spatial", group="Panel data", name="Spatial panel models (SAR, SEM, SDM)", guide="panel-data-guide/spatial.html", fn=panel_extra.spatial,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors"), UNIT, PTIME, col("neighbours", "Neighbour list column (unit names separated by ;)", required=False, help="Same list on every row of a unit"),
                 col("lat", "Latitude (alternative to the neighbour list)", required=False), col("lon", "Longitude (alternative to the neighbour list)", required=False),
                 num("knn", "Nearest neighbours (coordinates only)", 5), num("sims", "Simulation draws for the effects", 500), num("seed", "Random seed", 0)],
         example=dict(file=OX + "produc_nb.csv", spec=dict(y="log_gsp", x=["log_pcap", "log_pc", "log_emp", "unemp"], unit="state", time="year", neighbours="neighbours"))),
    dict(id="bma", group="Bayesian", name="Bayesian model averaging (g-prior, PIPs, MC3)", guide="bayesian-guide/bma.html", fn=bayes_more.bma,
         fields=[col("y", "Dependent variable"), cols("x", "Candidate regressors"),
                 sel("g", "g-prior", [["bric", "BRIC: g = max(n, k^2)"], ["uip", "Unit information: g = n"], ["ric", "Risk inflation: g = k^2"]], "bric"),
                 sel("model_prior", "Model prior", [["random", "Random inclusion probability (beta-binomial)"], ["uniform", "Uniform over models"], ["binomial", "Binomial, fixed expected size"]], "random"),
                 num("expected_size", "Expected model size (binomial prior; blank = k/2)", ""), num("top", "Best models to list", 10),
                 sel("method", "Method", [["auto", "Exact for 14 or fewer regressors, else MC3"], ["exact", "Exact enumeration (up to 18)"], ["mc3", "MC3 sampler"]], "auto"),
                 num("draws", "MC3 iterations (more than 14 regressors)", 20000), num("burn", "MC3 burn-in", 5000), num("seed", "Random seed", 0)],
         example=dict(file="bayesian-guide/examples/wage2.csv", spec=dict(y="lwage", x=["IQ", "KWW", "educ", "exper", "tenure", "age", "married", "black", "south", "urban", "sibs", "brthord", "meduc", "feduc"]))),
    dict(id="bayes_binary", group="Bayesian", name="Bayesian logit and probit (MCMC, marginal effects)", guide="bayesian-guide/bayes-logit.html", fn=bayes_more.bayes_binary,
         fields=[col("y", "Binary outcome (0/1)"), cols("x", "Explanatory variables"),
                 sel("link", "Link", [["logit", "Logit (Metropolis-Hastings)"], ["probit", "Probit (Albert-Chib Gibbs sampler)"]], "logit"),
                 num("prior_sd", "Prior s.d. of each slope, per one-s.d. change in x", 2.5),
                 num("draws", "Draws per chain", 2000), num("burn", "Burn-in", 1000), num("chains", "Chains", 2), num("seed", "Random seed", 0)],
         example=dict(file="microeconometrics-guide/examples/mroz.csv", spec=dict(y="inlf", x=["nwifeinc", "educ", "exper", "age", "kidslt6", "kidsge6"]))),
    dict(id="bayes_shrink", group="Bayesian", name="Bayesian shrinkage regression (horseshoe, lasso, ridge priors)", guide="bayesian-guide/bayes-shrinkage.html", fn=bayes_more.bayes_shrink,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors (many)"),
                 sel("prior", "Prior", [["horseshoe", "Horseshoe"], ["lasso", "Bayesian lasso"], ["ridge", "Ridge (normal, half-Cauchy scale)"]], "horseshoe"),
                 num("tau", "Global scale tau (horseshoe, ridge; blank = estimated)", ""), num("lasso_lambda", "Lasso penalty (blank = estimated)", ""),
                 num("threshold", "Negligible effect: share of the s.d. of y per s.d. of x", 0.05),
                 num("draws", "Draws per chain", 2000), num("burn", "Burn-in", 1000), num("chains", "Chains", 2), num("seed", "Random seed", 0)],
         example=dict(file="bayesian-guide/examples/hprice2_poly.csv", spec=dict(y="lprice", x=_HP_X, draws=1000, burn=500))),
    dict(id="changepoint", group="Bayesian", name="Bayesian change points (exact posterior, regressions allowed)", guide="bayesian-guide/change-points.html", fn=bayes_more.changepoint,
         fields=[col("y", "Series"), cols("x", "Regressors that may change (optional)", required=False), TIME,
                 num("expected_breaks", "Expected number of breaks (prior)", 1), num("min_segment", "Minimum regime length (blank = default)", ""),
                 num("max_breaks", "Largest number of breaks considered (blank = automatic)", ""), num("prior_scale", "Prior scale c (blank = n)", "")],
         example=dict(file="bayesian-guide/examples/nile.csv", spec=dict(y="flow", time="year"))),
    dict(id="bayes_qr", group="Bayesian", name="Bayesian quantile regression (asymmetric Laplace)", guide="bayesian-guide/quantile-regression.html", fn=bayes_more.bayes_qr,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors"),
                 sel("quantiles", "Quantiles", [["0.1, 0.25, 0.5, 0.75, 0.9", "10, 25, 50, 75, 90%"], ["0.1, 0.5, 0.9", "10, 50, 90%"], ["0.05, 0.5, 0.95", "5, 50, 95%"],
                                                ["0.25, 0.5, 0.75", "25, 50, 75%"], ["0.5", "Median only"]], "0.1, 0.25, 0.5, 0.75, 0.9"),
                 sel("adjust", "Interval adjustment", [["yes", "Sandwich rescaling (recommended)"], ["no", "Raw asymmetric-Laplace posterior"]], "yes"),
                 num("prior_sd", "Prior s.d. of the standardised coefficients", 10),
                 num("draws", "Draws per chain", 2000), num("burn", "Burn-in", 1000), num("chains", "Chains", 2), num("seed", "Random seed", 0)],
         example=dict(file="bayesian-guide/examples/engel.csv", spec=dict(y="foodexp", x=["income"], draws=1000, burn=500))),
    dict(id="bsts", group="Bayesian", name="Bayesian structural time series (local level / trend, seasonal, forecasts)", guide="bayesian-guide/structural-time-series.html", fn=bayes_more.bsts,
         fields=[col("y", "Series (blank cells are filled in)"), cols("x", "Regressors (optional, no forecast with them)", required=False), TIME,
                 sel("trend", "Trend", [["level", "Local level (random walk)"], ["trend", "Local linear trend (random-walk slope)"]], "level"),
                 num("seasonal", "Seasonal period (0 = none; 12 monthly, 4 quarterly)", 0), num("horizon", "Forecast horizon (periods)", 0),
                 num("prior_scale", "Prior guess for each component's s.d., share of the s.d. of y", 0.01),
                 num("draws", "Draws per chain", 1500), num("burn", "Burn-in", 500), num("chains", "Chains", 2), num("seed", "Random seed", 0)],
         example=dict(file="bayesian-guide/examples/airline.csv", spec=dict(y="lpass", time="month", trend="trend", seasonal=12, horizon=12, draws=800, burn=300))),
    dict(id="bayes_count", group="Bayesian", name="Bayesian count regression (Poisson, negative binomial)", guide="bayesian-guide/count-regression.html", fn=bayes_more.bayes_count,
         fields=[col("y", "Count outcome"), cols("x", "Explanatory variables"), col("exposure", "Exposure (optional, e.g. person-years)", required=False),
                 sel("family", "Family", [["nbinom", "Negative binomial (overdispersed)"], ["poisson", "Poisson"]], "nbinom"),
                 num("prior_sd", "Prior s.d. of the coefficients per s.d. of x", 5),
                 num("draws", "Draws per chain", 2000), num("burn", "Burn-in", 500), num("chains", "Chains", 2), num("seed", "Random seed", 0)],
         example=dict(file="bayesian-guide/examples/doctor_visits.csv", spec=dict(y="mdvis", x=["lncoins", "idp", "lpi", "fmde", "physlm", "disea", "hlthg", "hlthf", "hlthp"], draws=800, burn=300))),
    dict(id="bayes_ms", group="Markov switching", name="Bayesian Markov-switching regression (Gibbs sampler)", guide="markov-guide/bayesian-ms.html", fn=bayes_more.bayes_ms,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors (optional)", required=False), TIME, num("ar", "Autoregressive lags", 0), num("regimes", "Number of regimes", 2),
                 sel("switching_variance", "Switching variance", [["yes", "Yes"], ["no", "No"]], "no"),
                 sel("switching_slopes", "Switching slopes", [["no", "No: only the intercept switches"], ["yes", "Yes"]], "no"),
                 sel("order", "Order the regimes by", [["mean", "Intercept (low to high)"], ["variance", "Variance (low to high)"]], "mean"),
                 col("reference", "Reference 0/1 series, e.g. recession dates (optional)", required=False, help="Compared with regime 1"),
                 num("prior_sd", "Prior s.d. of the standardised coefficients", 5), num("prior_stay", "Extra prior weight on staying in a regime", 0),
                 num("draws", "Draws per chain", 3000), num("burn", "Burn-in", 1000), num("chains", "Chains", 2), num("seed", "Random seed", 0)],
         example=dict(file=OX + "hamilton_gnp.csv", spec=dict(y="gnp_growth", time="date", reference="nber_recession", draws=1500, burn=500))),
    dict(id="bayes_mc", group="Markov switching", name="Markov chain transition model (Bayesian, stationary distribution, mobility)", guide="markov-guide/markov-chain.html", fn=bayes_more.bayes_mc,
         fields=[col("state", "State variable (categories, or a continuous variable to be cut into states)"), col("id", "Unit (optional)", required=False), TIME,
                 num("bins", "States for a continuous variable", 4), num("prior", "Dirichlet prior weight per cell", 1), num("draws", "Posterior draws", 4000), num("seed", "Random seed", 0)],
         example=dict(file=ME + "wagepan_union.csv", spec=dict(state="union", id="nr", time="year"))),
    dict(id="capm", group="Finance", name="Factor-pricing regressions (CAPM, multi-factor) and the GRS test", guide="finance-guide/capm.html", fn=finance.capm,
         fields=[cols("assets", "Asset or portfolio returns"), cols("factors", "Factor(s), e.g. the market excess return"), col("rf", "Risk-free rate to subtract from the assets (optional)", required=False), TIME,
                 num("lags", "Newey-West lags", 4)],
         example=dict(file=FI + "capm.csv", spec=dict(assets=["rfood", "rdur", "rcon"], factors=["rmrf"], time="month"))),
    dict(id="var_es", group="Finance", name="Value at risk and expected shortfall with backtests", guide="finance-guide/var-es.html", fn=finance.var_es,
         fields=[col("y", "Return series"), TIME, num("alpha", "Tail probability", 0.01), num("window", "Estimation window (days)", 500), num("lambda", "EWMA decay", 0.94)],
         example=dict(file=FI + "crspday.csv", spec=dict(y="crsp", time="date", alpha=0.01, window=500))),
    dict(id="dcc", group="Finance", name="Dynamic conditional correlation (DCC-GARCH)", guide="finance-guide/dcc.html", fn=finance.dcc,
         fields=[cols("y", "Return series (2 to 5)"), TIME],
         example=dict(file=FI + "crspday.csv", spec=dict(y=["ibm", "ge", "mobil"], time="date"))),
    dict(id="portfolio", group="Finance", name="Portfolio optimisation: minimum variance, maximum Sharpe, risk parity", guide="finance-guide/portfolio.html", fn=finance.portfolio,
         fields=[cols("assets", "Asset returns (at least 3)"), TIME,
                 sel("objective", "Strategy whose weights get a bootstrap interval", [["maxsharpe", "Maximum Sharpe ratio"], ["minvar", "Minimum variance"], ["riskparity", "Risk parity"], ["equal", "Equal weights"]], "maxsharpe"),
                 sel("long_only", "Positions", [["yes", "Long only"], ["no", "Short positions allowed"]], "yes"), sel("shrink", "Covariance matrix", [["ledoit", "Ledoit-Wolf shrinkage"], ["none", "Sample covariance"]], "ledoit"),
                 num("periods", "Periods per year", 252), num("window", "Window for the out-of-sample test", 250), num("rebalance", "Rebalance every (periods)", 21), num("rf", "Risk-free rate per period", 0), num("boot", "Bootstrap replications", 300), num("seed", "Random seed", 0)],
         example=dict(file=FI + "eustock.csv", spec=dict(assets=["r_dax", "r_smi", "r_cac", "r_ftse"], time="t", boot=100))),
    dict(id="vol_eval", group="Finance", name="Volatility forecast evaluation (QLIKE, Mincer-Zarnowitz, Diebold-Mariano)", guide="finance-guide/volatility-forecasts.html", fn=finance.vol_eval,
         fields=[col("y", "Return series"), TIME, num("window", "Estimation window", 500), num("lambda", "EWMA decay", 0.94),
                 sel("benchmark", "Benchmark for the Diebold-Mariano tests", [["EWMA", "EWMA"], ["GARCH(1,1)", "GARCH(1,1)"]], "EWMA")],
         example=dict(file=FI + "crspday.csv", spec=dict(y="crsp", time="date", window=500))),
    dict(id="bubble", group="Finance", name="Explosive bubble tests (SADF, GSADF) and date-stamping", guide="finance-guide/bubbles.html", fn=finance.bubble,
         fields=[col("y", "Price or price ratio"), TIME, sel("log", "Transform", [["no", "Use the series as it is"], ["yes", "Take logs"]], "no"), num("min_window", "Minimum window (blank = Phillips-Shi-Yu rule)", ""), num("reps", "Monte Carlo replications", 200), num("seed", "Random seed", 0)],
         example=dict(file=FI + "shiller.csv", spec=dict(y="pd_ratio", time="date", reps=60))),
    dict(id="nelson_siegel", group="Finance", name="Nelson-Siegel yield curve: level, slope and curvature factors", guide="finance-guide/yield-curve.html", fn=finance.nelson_siegel,
         fields=[cols("yields", "Yield columns (one per maturity)"), num("maturities", "Maturities in months, in the same order (comma-separated)", "1,3,6,12,36,60,120"), TIME,
                 num("lambda", "lambda per month (blank = estimate)", ""), num("horizon", "Forecast horizon (months)", 12)],
         example=dict(file=FI + "irates.csv", spec=dict(yields=["r1", "r3", "r6", "r12", "r36", "r60", "r120"], maturities="1,3,6,12,36,60,120", time="month"))),
    dict(id="sfa", group="Productivity and spatial", name="Stochastic frontier analysis: technical efficiency", guide="productivity-guide/stochastic-frontier.html", fn=productivity.sfa,
         fields=[col("y", "Output"), cols("x", "Inputs"), cols("z", "Variables that shift inefficiency (optional, heteroskedastic u)", required=False), col("group", "Group for efficiency summaries (optional)", required=False),
                 sel("frontier", "Frontier", [["production", "Production (output frontier)"], ["cost", "Cost (cost frontier)"]], "production"),
                 sel("distribution", "Distribution of inefficiency", [["half-normal", "Half-normal"], ["exponential", "Exponential"], ["truncated", "Truncated normal"]], "half-normal"),
                 sel("log", "Take logs of output and inputs", [["yes", "Yes (Cobb-Douglas frontier)"], ["no", "No (already in logs)"]], "yes")],
         example=dict(file=PR + "ricefarms.csv", spec=dict(y="goutput", x=["size", "seed", "urea", "totlabor"], group="region"))),
    dict(id="dea", group="Productivity and spatial", name="Data envelopment analysis: efficiency scores and peers", guide="productivity-guide/dea.html", fn=productivity.dea,
         fields=[cols("inputs", "Inputs"), cols("outputs", "Outputs"), col("label", "Unit name (optional)", required=False),
                 sel("orientation", "Orientation", [["input", "Input (minimise inputs)"], ["output", "Output (maximise outputs)"]], "input"),
                 sel("super", "Super-efficiency ranking", [["no", "No"], ["yes", "Yes"]], "no")],
         example=dict(file=PR + "produc_1986.csv", spec=dict(inputs=["pc", "emp"], outputs=["gsp"], label="state", super="yes"))),
    dict(id="malmquist", group="Productivity and spatial", name="Malmquist productivity index: catch-up and frontier shift", guide="productivity-guide/malmquist.html", fn=productivity.malmquist,
         fields=[cols("inputs", "Inputs"), cols("outputs", "Outputs"), col("id", "Unit identifier"), col("time", "Time identifier"),
                 sel("orientation", "Orientation", [["input", "Input"], ["output", "Output"]], "input")],
         example=dict(file=PR + "produc.csv", spec=dict(inputs=["pc", "emp"], outputs=["gsp"], id="state", time="year"))),
    dict(id="growth", group="Productivity and spatial", name="Growth regressions: augmented Solow model and convergence", guide="productivity-guide/growth-regressions.html", fn=productivity.growth,
         fields=[col("y0", "Initial income per worker"), col("y1", "Final income per worker"), col("invest", "Investment rate (percent of GDP)"), col("popgrowth", "Population growth (percent a year)"),
                 col("school", "Human capital proxy, e.g. schooling (percent, optional)", required=False), col("sample", "Sample filter column (optional)", required=False), num("sample_value", "Keep rows where the filter column equals", ""),
                 num("years", "Years between the two income observations", 25), num("gd", "g + delta", 0.05)],
         example=dict(file=PR + "growthdj.csv", spec=dict(y0="gdp60", y1="gdp85", invest="invest", popgrowth="popgrowth", school="school", sample="oil", sample_value="no"))),
    dict(id="prodfun", group="Productivity and spatial", name="Production and cost functions: elasticities and returns to scale", guide="productivity-guide/production-cost-function.html", fn=productivity.prodfun,
         fields=[col("y", "Output (production) or total cost (cost function)"), cols("x", "Inputs (production) or input prices (cost)"), col("output", "Output quantity (cost function only)", required=False),
                 sel("kind", "Function", [["production", "Production"], ["cost", "Cost"]], "production"),
                 sel("form", "Functional form", [["cobb-douglas", "Cobb-Douglas"], ["translog", "Translog"]], "cobb-douglas"), col("normalise", "Price to divide by, imposing homogeneity (cost, optional)", required=False)],
         example=dict(file=PR + "electricity1970.csv", spec=dict(y="cost", output="output", x=["labor", "capital", "fuel"], kind="cost", form="cobb-douglas"))),
    dict(id="spatial_cs", group="Productivity and spatial", name="Spatial regression: Moran's I, spatial lag and spatial error", guide="productivity-guide/spatial-regression.html", fn=productivity.spatial,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors"), col("x_coord", "Coordinate x (or longitude)"), col("y_coord", "Coordinate y (or latitude)"), num("neighbours", "Nearest neighbours in the weights matrix", 5)],
         example=dict(file=PR + "columbus.csv", spec=dict(y="crime", x=["inc", "hoval"], x_coord="x", y_coord="y", neighbours=5))),
    dict(id="kernreg", group="Nonparametric and robust", name="Kernel and local linear regression: bandwidth by cross-validation", guide="nonparametric-guide/kernel-regression.html", fn=nonparam.kernreg,
         fields=[col("y", "Outcome"), col("x", "Regressor (one variable)"), sel("degree", "Local polynomial", [["1", "Local linear"], ["0", "Local constant (Nadaraya-Watson)"]], "1"), sel("kernel", "Kernel", [["gaussian", "Gaussian"], ["epanechnikov", "Epanechnikov"]], "gaussian"),
                 num("bandwidth", "Bandwidth (blank = cross-validation)", ""), num("reps", "Bootstrap replications for the linearity test", 199), num("seed", "Random seed", 0)],
         example=dict(file=NP + "cps71.csv", spec=dict(y="logwage", x="age", reps=99))),
    dict(id="plm", group="Nonparametric and robust", name="Partially linear model (Robinson): parametric effects with a flexible control", guide="nonparametric-guide/partially-linear.html", fn=nonparam.plm,
         fields=[col("y", "Outcome"), cols("x", "Parametric regressors"), col("z", "Variable with an unknown functional form")],
         example=dict(file=NP + "engel95.csv", spec=dict(y="food", x=["nkids", "logwages"], z="logexp"))),
    dict(id="pspline", group="Nonparametric and robust", name="Penalised splines and additive models (P-splines, GCV)", guide="nonparametric-guide/splines.html", fn=nonparam.pspline,
         fields=[col("y", "Outcome"), col("x", "Variable to smooth"), cols("z", "Linear covariates (optional)", required=False), num("knots", "Number of knots", 20), num("lambda", "Smoothing parameter (blank = generalised cross-validation)", "")],
         example=dict(file=NP + "mcycle.csv", spec=dict(y="accel", x="times"))),
    dict(id="robreg", group="Nonparametric and robust", name="Robust regression: Huber, bisquare, LAD and MM estimators", guide="nonparametric-guide/robust-regression.html", fn=nonparam.robreg,
         fields=[col("y", "Outcome"), cols("x", "Regressors"), col("label", "Observation label (optional)", required=False), num("flag", "Flag observations beyond this many robust standard deviations", 2.5), num("seed", "Random seed", 0)],
         example=dict(file=NP + "hills.csv", spec=dict(y="time", x=["dist", "climb"], label="race"))),
    dict(id="wildboot", group="Nonparametric and robust", name="Cluster-robust inference and the wild cluster bootstrap", guide="nonparametric-guide/wild-cluster-bootstrap.html", fn=nonparam.wildboot,
         fields=[col("y", "Outcome"), cols("x", "Regressors"), col("cluster", "Cluster identifier"), col("test", "Variable to test (blank = first regressor)", required=False),
                 sel("weights", "Bootstrap weights", [["rademacher", "Rademacher (+1 or -1)"], ["webb", "Webb six-point (few clusters)"]], "rademacher"), num("null", "Null value", 0), num("reps", "Bootstrap replications", 999), num("seed", "Random seed", 0)],
         example=dict(file=NP + "petersencl.csv", spec=dict(y="y", x=["x"], cluster="firm", reps=499))),
    dict(id="kde", group="Nonparametric and robust", name="Kernel density estimation: bandwidth selection and test of modes", guide="nonparametric-guide/kernel-density.html", fn=nonparam.kde,
         fields=[col("x", "Variable"), num("bandwidth", "Bandwidth (blank = Sheather-Jones)", ""), sel("log", "Take logs", [["no", "No"], ["yes", "Yes"]], "no"), num("modes", "Null number of modes for Silverman's test", 1), num("reps", "Bootstrap replications (0 = skip the test)", 100), num("seed", "Random seed", 0)],
         example=dict(file=NP + "faithful.csv", spec=dict(x="waiting", reps=100))),
    dict(id="fdr", group="Nonparametric and robust", name="Multiple testing: Bonferroni, Holm, Benjamini-Hochberg and q-values", guide="nonparametric-guide/multiple-testing.html", fn=nonparam.fdr,
         fields=[col("p", "Column of p-values"), col("label", "Name of each test (optional)", required=False), num("alpha", "Level", 0.05)],
         example=dict(file=NP + "coralpval.csv", spec=dict(p="p", label="id", alpha=0.05))),
    dict(id="evt", group="Nonparametric and robust", name="Extreme value analysis: generalised Pareto tail, Hill estimator and return levels", guide="nonparametric-guide/extreme-values.html", fn=nonparam.evt,
         fields=[col("x", "Variable (losses, claims, returns)"), sel("tail", "Tail", [["upper", "Upper tail (large values)"], ["lower", "Lower tail (large negative values)"]], "upper"), sel("returns", "Convert a price series to log returns", [["no", "No"], ["yes", "Yes"]], "no"),
                 num("threshold", "Threshold (blank = use the quantile)", ""), num("quantile", "Threshold quantile", 0.95)],
         example=dict(file=NP + "danish.csv", spec=dict(x="claim", threshold=10))),
]

# nine-stage research workflows, batch 1 (2026-12): each model runs the research question and design, pre-tests with
# rules, a model-selection tree, estimation, diagnostics, robustness, extensions, a paper kit and a reproducibility record
FG = "finance-guide/examples/"
MODELS += [
    dict(id="coint_breaks", group="Time series", name="Cointegration with multiple structural breaks workflow (Maki, Kejriwal-Perron)", guide="time-series-guide/cointegration-breaks.html", fn=wf9_ts.coint_breaks,
         fields=[col("y", "Dependent variable (I(1))"), cols("x", "Regressors (I(1), up to 4)"), TIME, num("max_breaks", "Maximum number of breaks", 3), num("trim", "Trimming", 0.15),
                 sel("lag_rule", "ADF lag rule", [["tsig", "t-sig (general to specific)"], ["aic", "AIC"], ["bic", "BIC"]], "tsig"), num("max_lags", "Maximum ADF lag", 8),
                 num("leads", "Leads and lags (dynamic OLS)", 2),
                 sel("model", "Maki model", [["auto", "Chosen by the tree"], ["0", "Level shift"], ["1", "Level shift with trend"], ["2", "Regime shift"], ["3", "Regime shift with trend"]], "auto")],
         example=dict(file=TS + "stock_dividends.csv", spec=dict(y="log_real_price", x=["log_real_dividend"], time="year", max_breaks=3, trim=0.15, lag_rule="tsig", max_lags=8, leads=2, model="auto"))),
    dict(id="seasonal_coint", group="Time series", name="Seasonal unit roots and seasonal cointegration workflow (HEGY, Canova-Hansen, EGHL)", guide="time-series-guide/seasonal-unit-roots.html", fn=wf9_ts.seasonal_coint,
         fields=[col("y", "Dependent variable (quarterly, logs)"), col("x", "Partner variable (quarterly, logs)"), TIME,
                 sel("deterministics", "Deterministic terms", [["cst", "Constant, seasonal dummies and trend"], ["cs", "Constant and seasonal dummies"], ["c", "Constant only"]], "cst"),
                 num("max_lags", "Maximum lag of the fourth difference", 6), num("sims", "Simulations for the critical values", 3000), num("seed", "Random seed", 1990)],
         example=dict(file=TS + "uk_consumption_income.csv", spec=dict(y="log_consumption", x="log_income", time="date", deterministics="cst", max_lags=6, sims=3000, seed=1990))),
    dict(id="har_rv", group="Finance", name="Realized volatility workflow (HAR, HAR-J/CJ, HARQ)", guide="finance-guide/har-realized-volatility.html", fn=wf9_ts.har_rv,
         fields=[col("rv", "Daily realized variance"), col("price", "Closing price (for the leverage term, optional)", required=False), col("bpv", "Bipower variation (for jumps, optional)", required=False),
                 col("rq", "Realized quarticity (for HARQ, optional)", required=False), TIME, num("horizon", "Forecast horizon (days)", 1), num("window", "Rolling estimation window (days)", 1000)],
         example=dict(file=FG + "spy_realized.csv", spec=dict(rv="rv5", price="close", bpv="bpv5", rq="rq5", time="date", horizon=1, window=1000))),
    dict(id="jumps", group="Finance", name="Jump detection workflow (Barndorff-Nielsen-Shephard, Lee-Mykland)", guide="finance-guide/jumps.html", fn=wf9_ts.jumps,
         fields=[col("rv", "Daily realized variance"), col("bpv", "Bipower variation"), col("iq", "Integrated quarticity estimate (MedRQ or tripower)"), col("price", "Closing price"),
                 col("medrv", "MedRV (robustness, optional)", required=False), TIME, num("m", "Intraday returns per day", 78), num("alpha", "Significance level of the daily jump test", 0.001),
                 num("k", "Lee-Mykland window (days)", 16), num("window", "Rolling window for forecasts (days)", 750)],
         example=dict(file=FG + "spy_realized.csv", spec=dict(rv="rv5", bpv="bpv5", iq="medrq5", price="close", medrv="medrv5", time="date", m=78, alpha=0.001, k=16, window=750))),
    dict(id="sv_leverage", group="Finance", name="Bayesian stochastic volatility with leverage workflow", guide="finance-guide/stochastic-volatility.html", fn=wf9_ts.sv_leverage,
         fields=[col("price", "Price (or choose returns)", required=False), col("returns", "Returns in % (if no price)", required=False), col("rv", "Realized variance (for evaluation, optional)", required=False), TIME,
                 num("draws", "Posterior draws", 3000), num("burn", "Burn-in draws", 1000), num("seed", "Random seed", 2007), num("phi_a", "Beta prior on (phi+1)/2: first parameter", 5),
                 num("sigma_scale", "Prior scale of the volatility of volatility", 1)],
         example=dict(file=FG + "spy_realized.csv", spec=dict(price="close", rv="rv5", time="date", draws=3000, burn=1000, seed=2007, phi_a=5, sigma_scale=1))),
    dict(id="garch_midas", group="Finance", name="GARCH-MIDAS workflow: macro drivers of long-run volatility", guide="finance-guide/garch-midas.html", fn=wf9_ts.garch_midas,
         fields=[col("y", "Daily return, %"), cols("x", "Monthly macro variables (repeated on each day, optional)", required=False), col("time", "Date column (YYYY-MM-DD)"),
                 num("k", "MIDAS lags (months)", 12), num("test_months", "Out-of-sample months", 24)],
         example=dict(file=FG + "crsp_macro_daily.csv", spec=dict(y="ret", x=["ip_growth", "inflation_change"], time="date", k=12, test_months=24))),
    dict(id="density_fc", group="Time series", name="Density forecast evaluation workflow (log score, CRPS, PIT, pooling)", guide="time-series-guide/density-forecasts.html", fn=wf9_ts.density_fc,
         fields=[col("y", "Variable to forecast"), TIME, num("lags", "AR lags", 2), txt("start_oos", "First forecast period (blank = 60% of the sample)", ""), num("rw_window", "Window of the random-walk density", 20)],
         example=dict(file=TS + "us_quarterly_growth.csv", spec=dict(y="inflation", time="date", lags=2, start_oos="", rw_window=20))),
    dict(id="realtime_rev", group="Time series", name="Real-time data and revisions workflow (news vs noise, real-time forecasting)", guide="time-series-guide/real-time-revisions.html", fn=wf9_ts.realtime_rev,
         fields=[col("time", "Observation date column"), cols("vintages", "Vintage columns, oldest first (blank = all other columns)", required=False),
                 num("final", "Release treated as final (0 = latest vintage)", 12),
                 sel("growth", "Growth measure", [["quarter", "Annualized quarter-on-quarter"], ["year", "Year-on-year"]], "quarter"), num("lags", "AR lags for the real-time forecasts", 2)],
         example=dict(file=TS + "realtime_gdp_us.csv", spec=dict(time="date", final=12, growth="quarter", lags=2))),
    dict(id="acm_tp", group="Finance", name="Term premium workflow (Adrian-Crump-Moench affine model)", guide="finance-guide/term-premium.html", fn=wf9_ts.acm_tp,
         fields=[cols("yields", "Yield columns (% a year)"), txt("maturities", "Maturities in months, same order (blank = read from the names)", ""), TIME, num("factors", "Pricing factors", 5)],
         example=dict(file=FG + "irates.csv", spec=dict(yields=["r1", "r2", "r3", "r5", "r6", "r11", "r12", "r36", "r60", "r120"], maturities="", time="month", factors=5))),
    dict(id="fx_rw", group="Time series", name="Exchange-rate forecasting against the random walk workflow (Meese-Rogoff, Clark-West)", guide="time-series-guide/exchange-rate-forecasting.html", fn=wf9_ts.fx_rw,
         fields=[col("y", "Log exchange rate x 100"), col("x", "Predictor (forward premium or interest differential)"), cols("controls", "Other fundamentals (optional)", required=False), TIME,
                 num("window", "Rolling window", 120)],
         example=dict(file=TS + "fx_forward.csv", spec=dict(y="log_usd_gbp", x="fwd_premium_gbp", time="date", window=120))),
    # nine-stage research workflows, batch 2 (2026-12): macro, monetary and panel
    dict(id="nkpc", group="Time series", name="Hybrid New Keynesian Phillips curve workflow (GMM, weak identification, slope stability)", guide="time-series-guide/hybrid-nkpc.html", fn=wf9_macro.nkpc,
         fields=[col("inflation", "Inflation (annualised, %)"), col("driver", "Driving variable (labour share or output gap)"), cols("instruments", "Extra instruments (lagged automatically)", required=False),
                 cols("alt_drivers", "Alternative drivers for robustness", required=False), TIME, num("lags", "Instrument lags", 4), num("hac", "Newey-West lags", 4),
                 txt("break_date", "Candidate break date (label)", ""), sel("detrend", "Detrend the driver", [["auto", "Decided by the pre-tests"], ["yes", "Yes"], ["no", "No"]], "auto")],
         example=dict(file=TS + "nkpc_us.csv", spec=dict(inflation="inflation", driver="labor_share", instruments=["wage_inflation", "spread"], alt_drivers=["output_gap"], time="date", lags=4, hac=4, break_date="1984Q1", detrend="auto"))),
    dict(id="taylor", group="Time series", name="Taylor rule workflow (real-time data, interest smoothing, GMM, regimes)", guide="time-series-guide/taylor-rule.html", fn=wf9_macro.taylor,
         fields=[col("rate", "Policy rate"), col("inflation", "Inflation (4-quarter, %)"), col("gap", "Output gap (%)"), col("gap_realtime", "Real-time output gap (optional)", required=False), TIME,
                 num("zlb", "Lower bound (%)", 0.25), num("lags", "Instrument lags", 4), num("hac", "Newey-West lags", 4), txt("break_date", "Candidate break date (label)", ""), num("seed", "Random seed", 2000)],
         example=dict(file=TS + "taylor_rt.csv", spec=dict(rate="ffr", inflation="inflation", gap="output_gap", gap_realtime="gap_realtime", time="date", zlb=0.25, lags=4, hac=4, break_date="1979Q3", seed=2000))),
    dict(id="fiscal_mult", group="Time series", name="Fiscal multipliers workflow (Blanchard-Perotti, anticipated shocks, state dependence)", guide="time-series-guide/fiscal-multipliers.html", fn=wf9_macro.fiscal_mult,
         fields=[col("gov", "Log real government purchases"), col("gdp", "Log real GDP"), col("tax", "Log real taxes (optional)", required=False), col("shock", "Anticipated-spending shock (optional)", required=False),
                 col("state", "State variable (e.g. moving-average growth; optional)", required=False), TIME, num("lags", "Lags of the controls", 4), num("horizon", "Horizon (quarters)", 20),
                 num("poly", "Degree of the potential-output polynomial", 6), num("gamma", "Smooth-transition curvature", 1.5), num("hac", "Newey-West lags", 8), num("boot", "Bootstrap replications (SVAR)", 300), num("seed", "Random seed", 1947)],
         example=dict(file=TS + "fiscal_us.csv", spec=dict(gov="log_gov", gdp="log_gdp", tax="log_tax", shock="gov_shock", state="gdp_growth_ma7", time="date", lags=4, horizon=20, poly=6, gamma=1.5, hac=8, boot=300))),
    dict(id="fiscal_react", group="Time series", name="Fiscal reaction function and debt sustainability workflow (Bohn test, fiscal fatigue, fiscal space)", guide="time-series-guide/fiscal-sustainability.html", fn=wf9_macro.fiscal_react,
         fields=[col("primary_balance", "Primary balance (% of GDP)"), col("debt", "Debt (% of GDP)"), col("interest", "Effective nominal interest rate (%)"), col("growth", "Nominal GDP growth (%)"),
                 col("gap", "Output gap (optional)", required=False), col("gvar", "Temporary spending (optional)", required=False), col("revenue", "Revenue (% of GDP, optional)", required=False),
                 col("outlays", "Outlays (% of GDP, optional)", required=False), TIME, num("horizon", "Projection horizon", 10), num("sims", "Simulated debt paths", 2000), num("boot", "Bootstrap replications (threshold test)", 499),
                 num("hac", "Newey-West lags", 2), num("seed", "Random seed", 1998)],
         example=dict(file=TS + "us_fiscal_cbo.csv", spec=dict(primary_balance="primary_balance", debt="debt", interest="eff_interest_rate", growth="nominal_growth", gap="output_gap", gvar="temp_spending",
                                                              revenue="revenue", outlays="outlays", time="fiscal_year", horizon=10, sims=2000, boot=499, hac=2))),
    dict(id="hf_surprises", group="Time series", name="High-frequency monetary policy surprises workflow (policy factor, information effects, sign-restricted split)", guide="time-series-guide/monetary-surprises.html", fn=wf9_macro.hf_surprises,
         fields=[col("time", "Announcement date-time"), cols("rates", "Interest-rate futures surprises"), col("stock", "Stock-price surprise"), cols("outcomes", "Other asset surprises (optional)", required=False),
                 cols("predictors", "Pre-announcement public data (optional)", required=False), col("scheduled", "Scheduled-announcement flag (optional)", required=False), col("scale_to", "Contract that sets the scale (blank = last rate)", required=False)],
         example=dict(file=TS + "fomc_surprises.csv", spec=dict(time="datetime", rates=["MP1", "FF4", "ED2", "ED3", "ED4"], stock="SP500", outcomes=["TFUT02", "TFUT05", "TFUT10", "TFUT30", "EUR"],
                                                               predictors=["ip_growth_12m", "cpi_infl_12m", "spread_chg_3m"], scheduled="scheduled"))),
    dict(id="oil_svar", group="Time series", name="Oil-market SVAR workflow (supply, demand and risk shocks; sign and elasticity restrictions)", guide="time-series-guide/oil-market-svar.html", fn=wf9_macro.oil_svar,
         fields=[col("production", "Oil production (level)"), col("activity", "Global real activity index"), col("price", "Oil price (nominal)"), col("deflator", "Price deflator (optional)", required=False),
                 col("risk", "Risk index (optional, e.g. geopolitical risk)", required=False), TIME, num("lags", "VAR lags", 12), num("horizon", "Impulse-response horizon", 24), num("draws", "Accepted draws", 300),
                 num("elasticity", "Bound on the impact supply elasticity", 0.0258), num("seed", "Random seed", 2009)],
         example=dict(file=TS + "oil_market.csv", spec=dict(production="us_crude_kbd", activity="global_activity", price="oil_price", deflator="us_cpi", risk="gpr", time="month", lags=12, horizon=24, draws=300, elasticity=0.0258))),
    dict(id="ews", group="Panel data", name="Early-warning system for crises workflow (signals, logit, thresholds, AUROC, out of sample)", guide="panel-data-guide/early-warning.html", fn=wf9_macro.ews,
         fields=[UNIT, PTIME, col("crisis", "Crisis-start indicator (0/1)"), cols("x", "Early-warning indicators"), num("horizon", "Warning horizon (periods)", 2), num("exclude_after", "Periods excluded after a crisis start", 2),
                 num("theta", "Weight on missed crises (0 to 1)", 0.5), num("oos_from", "First out-of-sample period (blank = 60th percentile)", ""), num("seed", "Random seed", 2006)],
         example=dict(file=PD + "banking_crises_panel.csv", spec=dict(unit="country", time="year", crisis="banking_crisis_start", x=["gdp_growth_3y", "inv_boom", "cons_share_chg", "net_exports", "price_level_dev", "xr_depr"],
                                                                     horizon=2, exclude_after=2, theta=0.5, oos_from=2000))),
    dict(id="growth_acc", group="Productivity and spatial", name="Growth and development accounting workflow (TFP, Hall-Jones levels, success measures)", guide="productivity-guide/growth-accounting.html", fn=wf9_macro.growth_acc,
         fields=[UNIT, PTIME, col("output", "Real GDP (constant prices)"), col("capital", "Real capital stock"), col("labor", "Employment"), col("human_capital", "Human capital index (optional)", required=False),
                 col("labor_share", "Labour share (optional)", required=False), col("hours", "Average hours (optional)", required=False), col("output_level", "Output at PPP for levels (optional)", required=False),
                 col("capital_level", "Capital at PPP for levels (optional)", required=False), txt("benchmark", "Benchmark unit for levels", ""), num("level_year", "Year for levels (blank = latest)", ""),
                 num("alpha", "Capital share if no labour share", 0.3333), col("tfp_check", "Published TFP index to compare (optional)", required=False)],
         example=dict(file=PR + "pwt_growth.csv", spec=dict(unit="country", time="year", output="rgdpna", capital="rnna", labor="emp", human_capital="hc", labor_share="labsh", hours="avh", output_level="cgdpo",
                                                           capital_level="cn", benchmark="United States of America", level_year=2019, tfp_check="rtfpna"))),
    dict(id="gfe", group="Panel data", name="Grouped fixed effects workflow (Bonhomme-Manresa latent groups)", guide="panel-data-guide/grouped-fixed-effects.html", fn=wf9_panel.gfe,
         fields=[col("y", "Dependent variable"), cols("x", "Regressors", required=False), UNIT, PTIME, num("max_groups", "Largest number of groups", 8), num("starts", "Random starts", 100), num("seed", "Random seed", 2015)],
         example=dict(file=PD + "democracy_income.csv", spec=dict(y="democracy", x=["democracy_lag", "income_lag"], unit="country", time="year", max_groups=8, starts=100))),
    dict(id="dyn_bias", group="Panel data", name="Dynamic panel bias correction workflow (Nickell, bias-corrected LSDV, half-panel jackknife, GMM)", guide="panel-data-guide/dynamic-panel-bias.html", fn=wf9_panel.dyn_bias,
         fields=[col("y", "Dependent variable"), cols("x", "Strictly exogenous regressors", required=False), UNIT, PTIME, sel("time_effects", "Time effects", [["yes", "Yes"], ["no", "No"]], "yes"),
                 num("gmm_lags", "GMM instrument lags", 4), num("boot", "Bootstrap replications", 100), num("seed", "Random seed", 1981)],
         example=dict(file=PD + "employment.csv", spec=dict(y="log_emp", x=["log_wage", "log_capital", "log_output"], unit="firm", time="year", time_effects="yes", gmm_lags=4, boot=100))),
    # ---- batch 3 of the nine-stage workflows
    dict(id="pvecm", group="Panel data", name="Panel VECM workflow (panel unit roots, Larsson-Lyhagen-Lothgren rank test, Breitung two-step long run)", guide="panel-data-guide/panel-vecm.html", fn=wf9_panel.pvecm,
         fields=[col("y", "Dependent variable (normalised in the long run)"), cols("x", "Other variables in the long-run relation"), UNIT, PTIME, num("max_lag", "Largest lag in levels", 3)],
         example=dict(file=PD + "saving_investment_oecd.csv", spec=dict(y="investment", x=["saving"], unit="country", time="year", max_lag=3))),
    dict(id="panel_sfa", group="Productivity and spatial", name="Panel stochastic frontier workflow (Pitt-Lee, Battese-Coelli 1992 and 1995, true fixed effects)", guide="productivity-guide/panel-frontier.html", fn=wf9_panel.panel_sfa,
         fields=[col("y", "Log output"), cols("x", "Log inputs"), cols("z", "Determinants of inefficiency", required=False), UNIT, PTIME,
                 sel("form", "Functional form", [["auto", "Chosen by LR test"], ["cd", "Cobb-Douglas"], ["translog", "Translog"]], "auto"), sel("trend", "Time trend", [["yes", "Yes"], ["no", "No"]], "yes")],
         example=dict(file=PR + "rice_farms.csv", spec=dict(y="log_prod", x=["log_area", "log_labor", "log_npk"], z=["age", "edyrs", "hhsize", "banrat"], unit="farm", time="year", form="auto", trend="yes"))),
    dict(id="clubs", group="Productivity and spatial", name="Convergence clubs workflow (Phillips-Sul log t test, clustering and merging)", guide="productivity-guide/convergence-clubs.html", fn=wf9_panel.clubs,
         fields=[col("y", "Income per capita (or any positive level)"), UNIT, PTIME, sel("log", "Take logs", [["yes", "Yes"], ["no", "No (already in logs)"]], "yes"),
                 num("hp_lambda", "Hodrick-Prescott lambda (0 = no filter)", 400), num("trim", "Share of periods dropped at the start", 0.3333), num("cstar", "Sieve threshold c*", 0),
                 sel("order_by", "Order units by", [["last", "Last-period level"], ["last3", "Mean of the last third"]], "last")],
         example=dict(file=PR + "gdp_pc_152.csv", spec=dict(y="gdp_pc", unit="country", time="year", log="yes", hp_lambda=400, trim=0.3333, cstar=0))),
    dict(id="climate_damage", group="Panel data", name="Climate damage function workflow (weather and growth, optimum temperature, growth versus level effects)", guide="panel-data-guide/climate-damage.html", fn=wf9_panel.climate_damage,
         fields=[col("y", "Growth of income per capita"), col("temp", "Temperature"), col("precip", "Precipitation (optional)", required=False), UNIT, PTIME,
                 num("trend_order", "Order of unit-specific trends", 2), num("lags", "Lags for the growth-or-level test", 5), num("warming", "Uniform warming for the illustration (degrees)", 2),
                 num("boot", "Bootstrap draws for the optimum", 200), num("seed", "Random seed", 2015)],
         example=dict(file=PD + "climate_growth.csv", spec=dict(y="growth", temp="temp", precip="precip", unit="iso3", time="year", trend_order=2, lags=5, warming=2, boot=200))),
    dict(id="cdid", group="Causal inference", name="DiD with a non-binary treatment workflow (de Chaisemartin-D'Haultfoeuille DID(l), two-way FE weights)", guide="causal-inference-guide/continuous-did.html", fn=wf9_causal.cdid,
         fields=[col("y", "Outcome"), col("treatment", "Treatment (binary, discrete or continuous)"), UNIT, PTIME, col("weight", "Unit weight (optional)", required=False),
                 col("cluster", "Cluster for the bootstrap (optional)", required=False), col("outcome2", "Second outcome (optional)", required=False), num("effects", "Number of dynamic effects", 5),
                 num("placebos", "Number of placebos", 3), num("boot", "Bootstrap draws", 200), num("seed", "Random seed", 2020)],
         example=dict(file=CI + "bank_deregulation.csv", spec=dict(y="loan_growth", treatment="deregulation", unit="county", time="year", weight="weight", cluster="state", outcome2="hpi_growth", effects=5, placebos=3, boot=200))),
    dict(id="fuzzy_did", group="Causal inference", name="Fuzzy DiD and changes-in-changes workflow (Wald-DiD, Athey-Imbens CiC, quantile effects)", guide="causal-inference-guide/fuzzy-did-cic.html", fn=wf9_causal.fuzzy_did,
         fields=[col("y", "Outcome"), col("group", "Treated group (0/1)"), col("post", "Post period (0/1)"), col("treatment", "Treatment intensity for the Wald-DiD (optional)", required=False),
                 cols("x", "Covariates (composition checks)", required=False), col("subset_col", "Subsample column (optional)", required=False), num("subset_val", "Subsample value", ""),
                 num("boot", "Bootstrap draws", 300), num("seed", "Random seed", 2006)],
         example=dict(file=CI + "injury_benefits.csv", spec=dict(y="ldurat", group="highearn", post="afchnge", treatment="log_benefit", x=["male", "married", "age", "hosp", "manuf", "construc"],
                                                               subset_col="ky", subset_val=1, boot=300))),
    dict(id="diff_disc", group="Causal inference", name="Difference-in-discontinuities workflow (two jumps, density and covariate checks, placebo cutoffs)", guide="causal-inference-guide/diff-in-disc.html", fn=wf9_causal.diff_disc,
         fields=[col("y", "Outcome"), col("running", "Running variable"), col("post", "Period (0 before, 1 after)"), num("cutoff", "Cutoff", 0), cols("x", "Covariates (balance and subgroups)", required=False),
                 num("bandwidth", "Bandwidth (blank = Imbens-Kalyanaraman)", ""), sel("kernel", "Kernel", [["triangular", "Triangular"], ["uniform", "Uniform"]], "triangular"), num("poly", "Local polynomial order", 1)],
         example=dict(file=CI + "rebp_austria.csv", spec=dict(y="duration", running="age", post="after", cutoff=50, x=["female"]))),
    dict(id="gmethods", group="Causal inference", name="G-methods workflow (IP-weighted marginal structural model, g-formula, g-estimation, AIPW)", guide="causal-inference-guide/g-methods.html", fn=wf9_causal.gmethods,
         fields=[col("y", "Outcome"), col("treatment", "Binary treatment"), cols("x", "Continuous confounders"), cols("squares", "Confounders that also enter squared", required=False),
                 cols("categorical", "Categorical confounders", required=False), col("censored", "Censoring indicator (optional)", required=False), cols("interact", "Treatment interactions in the outcome model", required=False),
                 col("modifier", "Effect modifier (optional)", required=False), num("boot", "Bootstrap draws", 200), num("seed", "Random seed", 2020)],
         example=dict(file=CI + "nhefs.csv", spec=dict(y="wt82_71", treatment="qsmk", x=["sex", "race", "age", "smokeintensity", "smokeyrs", "wt71"], squares=["age", "smokeintensity", "smokeyrs", "wt71"],
                                                     categorical=["education", "exercise", "active"], censored="censored", interact=["smokeintensity"], modifier="sex", boot=200))),
    dict(id="late_diag", group="Causal inference", name="LATE diagnostics workflow (IV validity test, strata, compliers, kappa weights)", guide="causal-inference-guide/late-diagnostics.html", fn=wf9_causal.late_diag,
         fields=[col("y", "Outcome"), col("treatment", "Binary treatment"), col("instrument", "Binary instrument"), cols("x", "Controls", required=False), col("outcome2", "Second outcome (optional)", required=False),
                 cols("alt_instruments", "Alternative instruments for an overidentification test", required=False), num("bins", "Outcome bins for the validity test", 10), num("boot", "Bootstrap draws", 300), num("seed", "Random seed", 1997)],
         example=dict(file=CI + "fertility_samesex.csv", spec=dict(y="weeks_worked", treatment="morekids", instrument="samesex", x=["age", "afam", "hispanic", "other", "boy1"], outcome2="worked",
                                                                 alt_instruments=["twoboys", "twogirls"], bins=10, boot=300))),
    dict(id="many_iv", group="Causal inference", name="Many-instrument IV workflow (LIML, Fuller, JIVE, split-sample, post-lasso, Bekker standard errors)", guide="causal-inference-guide/many-instruments.html", fn=wf9_causal.many_iv,
         fields=[col("y", "Outcome"), col("endogenous", "Endogenous regressor"), cols("instruments", "Base instruments"), cols("interact_with", "Categorical variables to interact with the instruments", required=False),
                 cols("controls", "Exogenous controls", required=False), num("boot", "Bootstrap draws (split-sample IV)", 100), num("seed", "Random seed", 1995)],
         example=dict(file=CI + "card_schooling.csv", spec=dict(y="lwage", endogenous="educ", instruments=["nearc4", "nearc2"], interact_with=["region66", "momdad14"],
                                                              controls=["exper", "expersq", "black", "smsa", "south", "smsa66"], boot=100))),
    # ---- batch 4 of the nine-stage workflows (2026-12): sensitivity, heterogeneity, trade, decompositions, limited dependent variables
    dict(id="pexo_iv", group="Causal inference", name="Plausibly exogenous IV and omitted-variable sensitivity workflow (Conley-Hansen-Rossi, Oster, Cinelli-Hazlett)", guide="causal-inference-guide/plausibly-exogenous.html", fn=wf9_micro.pexo_iv,
         fields=[col("y", "Outcome"), col("treatment", "Treatment"), col("instrument", "Instrument"), cols("x", "Controls", required=False), col("benchmark", "Benchmark covariate for the bounds (one of the controls)", required=False),
                 num("gamma_max", "Largest direct effect of the instrument (blank = half the reduced form)", ""), num("rmax_factor", "Oster Rmax as a multiple of R2", 1.3), num("scale", "Divide the outcome by", 1), num("seed", "Random seed", 2012)],
         example=dict(file=CI + "pension_401k.csv", spec=dict(y="net_tfa", treatment="p401", instrument="e401", x=["inc", "age", "fsize", "educ", "marr", "twoearn", "db", "pira", "hown"], benchmark="inc", scale=1000, rmax_factor=1.3))),
    dict(id="mte", group="Causal inference", name="Marginal treatment effects workflow (local IV, ATE/ATT/ATU, policy-relevant effects)", guide="causal-inference-guide/marginal-treatment-effects.html", fn=wf9_micro.mte,
         fields=[col("y", "Outcome"), col("treatment", "Treatment (0/1, or a variable with a threshold)"), num("threshold", "Threshold that defines treatment (blank if 0/1)", ""), cols("instruments", "Instruments"),
                 cols("x", "Controls", required=False), cols("categorical", "Categorical controls", required=False), num("degree", "Degree of the polynomial in P", 2), num("trim", "Trim the propensity score at this tail share", 0.01),
                 num("shift", "Policy: rise in every propensity score", 0.05), num("boot", "Bootstrap draws", 100), num("seed", "Random seed", 2011)],
         example=dict(file=CI + "card_schooling.csv", spec=dict(y="lwage", treatment="educ", threshold=13, instruments=["nearc4", "nearc2"], x=["black", "smsa", "smsa66", "south66", "momdad14", "sinmom14", "age76"],
                                                              categorical=["region66"], degree=2, trim=0.01, shift=0.05, boot=100))),
    dict(id="ascm", group="Causal inference", name="Augmented synthetic control with staggered adoption workflow (partial pooling, ridge augmentation, jackknife)", guide="causal-inference-guide/augmented-synthetic-control.html", fn=wf9_micro.ascm,
         fields=[col("y", "Outcome"), UNIT, PTIME, col("treatment", "Treatment indicator (0/1, stays on once adopted)"), num("horizon", "Periods after adoption", 10),
                 txt("nu", "Pooling nu (blank or auto = Ben-Michael et al. rule)", "auto"), sel("augment", "Augmentation", [["ridge", "Ridge outcome model"], ["none", "None"]], "ridge"), num("seed", "Random seed", 2022)],
         example=dict(file=CI + "divorce_suicide.csv", spec=dict(y="suicide_rate", unit="state", time="year", treatment="unilateral", horizon=10, nu="auto", augment="ridge"))),
    dict(id="dose_gps", group="Causal inference", name="Dose-response with the generalized propensity score workflow (Hirano-Imbens, stabilised IPW, subclassification)", guide="causal-inference-guide/dose-response.html", fn=wf9_micro.dose_gps,
         fields=[col("y", "Outcome"), col("treatment", "Continuous treatment (dose)"), cols("x", "Confounders"), cols("categorical", "Categorical confounders", required=False),
                 sel("transform_t", "Dose scale", [["log", "Log"], ["none", "Levels"]], "log"), sel("transform_y", "Outcome scale", [["none", "Levels"], ["log", "Log (drops zeros)"]], "none"),
                 num("boot", "Bootstrap draws", 100), num("seed", "Random seed", 2004)],
         example=dict(file=CI + "nmes_smoking.csv", spec=dict(y="medical_exp", treatment="packyears", x=["age", "age_start", "male"], categorical=["race", "beltuse", "educ", "marital", "region", "poverty"],
                                                            transform_y="log", transform_t="log", boot=100))),
    dict(id="gravity", group="Productivity and spatial", name="Structural gravity workflow (PPML with exporter-year, importer-year and pair fixed effects)", guide="productivity-guide/structural-gravity.html", fn=wf9_micro.gravity,
         fields=[col("exporter", "Exporter"), col("importer", "Importer"), col("time", "Year"), col("trade", "Trade flow"), col("distance", "Distance"), cols("gravity", "Other bilateral variables", required=False),
                 col("policy", "Policy dummy (e.g. trade agreement)"), cols("leads", "Leads of the policy", required=False), cols("lags", "Lags of the policy", required=False), num("seed", "Random seed", 2016)],
         example=dict(file=PR + "gravity_agtpa.csv", spec=dict(exporter="exporter", importer="importer", time="year", trade="trade", distance="dist", gravity=["cntg", "lang", "clny"], policy="rta",
                                                             leads=["rta_lead4"], lags=["rta_lag4", "rta_lag8", "rta_lag12"]))),
    dict(id="decomp", group="Microeconometrics", name="Gap decomposition workflow (Oaxaca-Blinder, reweighting, RIF quantile decomposition)", guide="microeconometrics-guide/wage-decomposition.html", fn=wf9_micro.decomp,
         fields=[col("y", "Outcome"), col("group", "Group indicator (0/1)"), cols("x", "Characteristics"), cols("categorical", "Categorical characteristics", required=False),
                 txt("taus", "Quantiles", "0.1,0.25,0.5,0.75,0.9"), num("boot", "Bootstrap draws", 100), num("seed", "Random seed", 1973)],
         example=dict(file=ME + "cps1988_wages.csv", spec=dict(y="log_wage", group="afam", x=["education", "experience", "experience_sq", "smsa", "parttime"], categorical=["region"], taus="0.1,0.25,0.5,0.75,0.9", boot=100))),
    dict(id="ivqr", group="Causal inference", name="IV quantile regression workflow (Chernozhukov-Hansen inverse QR, complier quantile effects)", guide="causal-inference-guide/iv-quantile.html", fn=wf9_micro.ivqr,
         fields=[col("y", "Outcome"), col("treatment", "Binary treatment"), col("instrument", "Binary instrument"), cols("x", "Controls", required=False), txt("taus", "Quantiles", "0.1,0.25,0.5,0.75,0.9"),
                 num("scale", "Divide the outcome by", 1), num("boot", "Bootstrap draws (complier effects)", 100), num("seed", "Random seed", 2004)],
         example=dict(file=CI + "pension_401k.csv", spec=dict(y="net_tfa", treatment="p401", instrument="e401", x=["inc", "age", "fsize", "educ", "marr", "twoearn", "db", "pira", "hown"], scale=1000,
                                                            taus="0.1,0.25,0.5,0.75,0.9", boot=100))),
    dict(id="biprobit", group="Microeconometrics", name="Recursive bivariate probit workflow (binary outcome, binary endogenous regressor)", guide="microeconometrics-guide/bivariate-probit.html", fn=wf9_micro.biprobit,
         fields=[col("y", "Binary outcome"), col("treatment", "Binary endogenous regressor"), cols("instruments", "Excluded instruments"), cols("x", "Controls", required=False),
                 cols("alt_instruments", "Alternative instruments (robustness)", required=False), num("seed", "Random seed", 1998)],
         example=dict(file=ME + "fertility_samesex.csv", spec=dict(y="worked", treatment="morekids", instruments=["samesex"], x=["age", "afam", "hispanic", "other", "boy1"], alt_instruments=["twoboys", "twogirls"]))),
    dict(id="dhurdle", group="Microeconometrics", name="Double-hurdle workflow (tobit, Cragg hurdles, independent and dependent double hurdles)", guide="microeconometrics-guide/double-hurdle.html", fn=wf9_micro.dhurdle,
         fields=[col("y", "Outcome with zeros"), cols("participation", "Participation regressors"), cols("amount", "Amount regressors (blank = the same)", required=False), num("seed", "Random seed", 1971)],
         example=dict(file=ME + "interview_expenditure.csv", spec=dict(y="alcohol", participation=["linc", "size", "educ", "age", "smsa", "female", "white", "hispanic"], amount=["linc", "size", "age", "smsa", "female"]))),
    dict(id="inequality", group="Microeconometrics", name="Inequality and poverty workflow (Gini, GE and Atkinson indices, FGT, decompositions, dominance)", guide="microeconometrics-guide/inequality-poverty.html", fn=wf9_micro.inequality,
         fields=[col("income", "Household income"), col("size", "Household size (blank = income is already per person)", required=False), col("group", "Group (e.g. urban/rural)", required=False),
                 col("region", "Second grouping (e.g. region)", required=False), num("theta", "Equivalence exponent (1 = per person)", 1), txt("line", "Poverty line (below 5 = share of the median)", "0.6"),
                 sel("person_weights", "Weights", [["yes", "Persons (household size)"], ["no", "Households"]], "yes"), num("boot", "Bootstrap draws", 200), num("seed", "Random seed", 1984)],
         example=dict(file=ME + "ilocos_income.csv", spec=dict(income="income", size="family_size", group="urbanity", region="province", theta=1, line="0.6", person_weights="yes", boot=200))),
    # ---- batch 5 of the nine-stage workflows (2026-12): latent classes, tilting, trees, policy rules, conformal, text, asset pricing
    dict(id="fmm", group="Microeconometrics", name="Latent class count workflow (finite mixture of negative binomial regressions, Deb-Trivedi)", guide="microeconometrics-guide/latent-class-counts.html", fn=wf9_more.fmm,
         fields=[col("y", "Count outcome"), cols("x", "Regressors"), cols("categorical", "Categorical regressors", required=False), num("classes", "Largest number of classes (2 to 4)", 3),
                 num("starts", "Starting values per model", 5), num("seed", "Random seed", 1997)],
         example=dict(file=ME + "nmes1988_visits.csv", spec=dict(y="visits", x=["chronic", "health_poor", "health_excellent", "adl_limited", "age", "afam", "male", "married", "school", "income", "employed", "insurance", "medicaid"],
                                                              categorical=["region"], classes=3, starts=5))),
    dict(id="etilt", group="Time series", name="Entropic tilting workflow (density forecasts tilted to factor-model moments, log score and CRPS tests)", guide="time-series-guide/entropic-tilting.html", fn=wf9_more.etilt,
         fields=[col("time", "Date"), col("target", "Series to forecast"), sel("transform", "Target transformation", [["dlog12", "Annualised monthly growth (1200 x change in log)"], ["diff", "First difference"], ["none", "Levels"]], "dlog12"),
                 cols("panel", "Panel for the factors (blank = all other columns)", required=False), cols("level_vars", "Panel series to difference instead of log-differencing", required=False),
                 num("horizon", "Forecast horizon", 1), num("p_max", "Largest AR lag", 12), num("r_max", "Largest number of factors", 8), num("draws", "Predictive draws", 2000),
                 txt("start", "First forecast origin (e.g. 1990-01)", ""), sel("window", "Estimation window", [["expanding", "Expanding"], ["rolling", "Rolling (240)"]], "expanding"), num("seed", "Random seed", 2005)],
         example=dict(file=TS + "fred_md_subset.csv", spec=dict(time="date", target="CPIAUCSL", transform="dlog12", level_vars=["UNRATE", "FEDFUNDS", "GS10", "TB3MS", "GS1", "GS5", "AAAFFM", "T10YFFM", "CUMFNS", "AWHMAN"],
                                                             horizon=1, p_max=12, r_max=8, draws=2000, start="1990-01", window="expanding"))),
    dict(id="bart", group="Machine learning", name="BART workflow (Bayesian additive regression trees, causal BART and ps-BART treatment effects)", guide="ml-guide/bart.html", fn=wf9_more.bart,
         fields=[col("y", "Outcome"), col("treatment", "Binary treatment"), cols("x", "Covariates"), num("trees", "Number of trees", 100), num("burn", "Burn-in per chain", 500), num("draws", "Kept draws per chain", 250),
                 num("chains", "Chains", 4), num("benchmark", "Benchmark effect to compare with (optional)", ""), num("seed", "Random seed", 2011)],
         example=dict(file=MLD + "lalonde_psid.csv", spec=dict(y="re78", treatment="treat", x=["age", "educ", "black", "hispan", "married", "nodegree", "re74", "re75"], trees=100, burn=500, draws=250, chains=4, benchmark=1794.34))),
    dict(id="policy", group="Machine learning", name="Policy learning workflow (doubly robust scores, shallow treatment rules, cross-validated policy value)", guide="ml-guide/policy-learning.html", fn=wf9_more.policy,
         fields=[col("y", "Outcome"), col("treatment", "Binary treatment"), cols("x", "Covariates for the scores"), cols("policy_x", "Variables a rule may use (blank = the covariates)", required=False),
                 num("propensity", "Known propensity score (blank = estimate)", ""), num("cost", "Cost per treated unit", 0), num("folds", "Cross-fitting folds", 5), num("seed", "Random seed", 2021)],
         example=dict(file=MLD + "nsw_experiment.csv", spec=dict(y="re78", treatment="treat", x=["age", "educ", "black", "hisp", "marr", "nodegree", "re74", "re75"], policy_x=["age", "educ", "re74", "re75"],
                                                               propensity=0.415730, cost=0, folds=5))),
    dict(id="conformal", group="Machine learning", name="Conformal prediction workflow (split conformal, conformalized quantile regression, jackknife+, CV+)", guide="ml-guide/conformal-prediction.html", fn=wf9_more.conformal,
         fields=[col("y", "Outcome"), cols("x", "Predictors"), cols("squares", "Predictors that also enter squared", required=False), num("alpha", "Miscoverage level (0.1 = 90% intervals)", 0.1),
                 num("test_share", "Share held out for evaluation", 0.25), num("reps", "Random splits for the robustness check", 50), num("seed", "Random seed", 2019)],
         example=dict(file=MLD + "hprice2.csv", spec=dict(y="lprice", x=["lnox", "rooms", "dist", "radial", "proptax", "stratio", "lowstat", "lcrime"], squares=["rooms", "lowstat"], alpha=0.1, test_share=0.25, reps=50))),
    dict(id="predret", group="Finance", name="Return predictability workflow (Stambaugh bias, Amihud-Hurvich, IVX Wald, out-of-sample R2)", guide="finance-guide/return-predictability.html", fn=wf9_more.predret,
         fields=[col("time", "Date"), col("returns", "Excess return to predict"), cols("predictors", "Predictors"), txt("oos_start", "First out-of-sample period (e.g. 1980-01)", ""),
                 num("gamma", "Risk aversion for the utility gain", 3), num("seed", "Random seed", 2008)],
         example=dict(file=FG + "us_portfolios_macro.csv", spec=dict(time="month", returns="MktRF", predictors=["tbill", "term", "aaa_ff", "inflation"], oos_start="1980-01", gamma=3))),
    dict(id="textdata", group="Machine learning", name="Text as data workflow (latent Dirichlet allocation, held-out perplexity, dictionary sentiment)", guide="ml-guide/text-as-data.html", fn=wf9_more.textdata,
         fields=[col("text", "Text column"), col("time", "Year or date"), col("group", "Group (optional)", required=False), col("label", "Document label (optional)", required=False),
                 num("k_min", "Fewest topics", 3), num("k_max", "Most topics", 8), num("min_docs", "Keep words found in at least this many documents", 3), num("seed", "Random seed", 2003)],
         example=dict(file=MLD + "inaugural_speeches.csv", spec=dict(text="text", time="year", group="party", label="president", k_min=3, k_max=8, min_docs=3))),
    dict(id="fmb", group="Finance", name="Fama-MacBeth workflow (two-pass risk premia, Shanken standard errors, pricing-error tests)", guide="finance-guide/fama-macbeth.html", fn=wf9_more.fmb,
         fields=[col("time", "Date"), cols("assets", "Test asset returns"), col("rf", "Risk-free rate (blank if returns are already excess)", required=False), cols("factors", "Factors (first = market)"),
                 num("rolling", "Window for rolling betas", 60), num("seed", "Random seed", 1973)],
         example=dict(file=FG + "us_portfolios_macro.csv", spec=dict(time="month", assets=["S1V1", "S1V3", "S1V5", "S3V1", "S3V3", "S3V5", "S5V1", "S5V3", "S5V5", "S1M1", "S1M3", "S1M5", "S3M1", "S3M3", "S3M5",
                                                                                   "S5M1", "S5M3", "S5M5", "NoDur", "Durbl", "Manuf", "Enrgy", "Chems", "BusEq", "Telcm", "Utils", "Shops", "Hlth", "Money", "Other"],
                                                                     rf="RF", factors=["MktRF", "SMB", "HML", "Mom"], rolling=60))),
    dict(id="sysrisk", group="Finance", name="Systemic risk workflow (CoVaR and Delta-CoVaR by quantile regression, marginal expected shortfall)", guide="finance-guide/systemic-risk.html", fn=wf9_more.sysrisk,
         fields=[col("time", "Date"), col("market", "System (market) return"), cols("institutions", "Institution or sector returns"), col("rf", "Risk-free rate to subtract from the institutions (optional)", required=False),
                 cols("states", "Lagged state variables", required=False), col("focus", "Institution to follow over time", required=False), num("q", "Tail level", 0.05), num("boot", "Bootstrap draws", 100), num("seed", "Random seed", 2016)],
         example=dict(file=FG + "us_portfolios_macro.csv", spec=dict(time="month", market="MktRF", institutions=["NoDur", "Durbl", "Manuf", "Enrgy", "Chems", "BusEq", "Telcm", "Utils", "Shops", "Hlth", "Money", "Other"],
                                                                     rf="RF", states=["tbill", "term", "aaa_ff"], focus="Money", q=0.05, boot=100))),
    dict(id="ccapm", group="Finance", name="Consumption CAPM workflow (Hansen-Singleton GMM, S-sets, linear SDF, Hansen-Jagannathan bound and distance)", guide="finance-guide/consumption-capm.html", fn=wf9_more.ccapm,
         fields=[col("time", "Date"), cols("assets", "Test asset returns"), col("rf", "Risk-free rate"), col("market", "Market excess return"), col("consumption", "Log real consumption growth"),
                 col("inflation", "Log inflation (to deflate returns)", required=False), num("lags", "Newey-West lags", 3), num("seed", "Random seed", 1982)],
         example=dict(file=FG + "us_portfolios_macro.csv", spec=dict(time="month", assets=["S1V1", "S1V3", "S1V5", "S3V1", "S3V3", "S3V5", "S5V1", "S5V3", "S5V5"], rf="RF", market="MktRF",
                                                                     consumption="cons_growth", inflation="inflation", lags=3))),
]

wf_upgrade.CONFIG.update(wf_upgrade_ts.CONFIG)
wf_upgrade.CONFIG.update(wf_upgrade_panel.CONFIG)
wf_upgrade.CONFIG.update(wf_upgrade_causal.CONFIG)
wf_upgrade.CONFIG.update(wf_upgrade_micro.CONFIG)
wf_upgrade.CONFIG.update(wf_upgrade_bayes.CONFIG)
wf_upgrade.CONFIG.update(wf_upgrade_fin.CONFIG)
wf_upgrade.CONFIG.update(wf_upgrade_dec.CONFIG)
wf_upgrade.CONFIG.update(wf_upgrade_ecb.CONFIG)
for _m in MODELS:                                          # models upgraded to the full paper chain
    if _m["id"] in wf_upgrade.CONFIG:
        _m["fn"] = wf_upgrade.wrap(_m["id"], _m["fn"], wf_upgrade.CONFIG[_m["id"]])
STAT_MODELS = stat_registry.build(col, cols, num, sel)       # the Statistics Division: its own page, registered like every other model
STAT_GROUPS = stat_registry.STAT_GROUPS
for _m in STAT_MODELS:                                     # Statistics Division procedures with the full chain added
    if _m["id"] in wf_upgrade_stat.CONFIG:
        _m["fn"] = wf_upgrade.wrap(_m["id"], _m["fn"], wf_upgrade_stat.CONFIG[_m["id"]])
BY_ID = {m["id"]: m for m in MODELS + STAT_MODELS}
GROUPS = ["Time series", "Panel data", "Causal inference", "Machine learning", "Bayesian", "Markov switching"]


NUMPY_ML = {"bart", "policy", "conformal", "textdata"}          # machine-learning workflows written in NumPy and SciPy only


def packages(model_id):
    """Pyodide packages a model needs beyond NumPy, pandas, SciPy and statsmodels."""
    m = BY_ID[model_id]
    if m["group"] != "Machine learning" or model_id in NUMPY_ML:
        return []
    return ["scikit-learn", "xgboost"] if model_id == "xgb" else ["scikit-learn"]


SLOW = {"svr", "krls", "dml_irm", "dml_iv", "causal_forest", "staggered", "tvpvar", "mfbvar", "svvar", "hier_panel", "sign_bvar", "ms_tvtp", "eventstudy", "sdid", "matching", "bartik", "arima", "garch", "quantile", "cointegration", "wavelet", "twfe", "dpthresh", "pcoint", "pquant", "spatial", "qardl", "qq", "coint_breaks", "seasonal_coint", "sv_leverage", "garch_midas", "jumps", "har_rv", "oil_svar", "gfe", "dyn_bias", "fiscal_react", "fiscal_mult", "panel_sfa", "climate_damage", "gmethods", "ascm", "gravity", "ivqr", "biprobit", "fmm", "bart", "etilt", "textdata", "sysrisk"}


def catalog(division="econometrics"):
    """The models of one division: "econometrics" (the OES page) or "statistics" (the Statistics Division page)."""
    models = STAT_MODELS if division == "statistics" else MODELS
    return [dict({k: v for k, v in m.items() if k != "fn"}, packages=packages(m["id"]), slow=m["id"] in SLOW) for m in models]


def catalog_json():
    return json.dumps(catalog())


# data operations ------------------------------------------------------------------------------------------------
def _sorted(df, op):
    unit, time = op.get("unit"), op.get("time")
    for c in (unit, time):
        if c and c not in df.columns:
            raise OESError(f"Column {c} not found for the data operation.")
    if time:
        if unit:
            df = df.assign(_ord=np.arange(len(df)))
            df = time_order(df, time)
            df = df.sort_values(unit, kind="stable")
        else:
            df = time_order(df, time)
    return df.reset_index(drop=True), (df.groupby(unit, sort=False) if unit else None)


def prepare(df, ops):
    """Apply data operations in order. Each op is a dict with op in {lag, diff, log, growth, sample} and vars."""
    for op in ops or []:
        kind = op.get("op")
        vars_ = [v for v in (op.get("vars") or []) if v]
        miss = [v for v in vars_ if v not in df.columns]
        if miss:
            raise OESError("Column(s) not found for the data operation: " + ", ".join(miss))
        if kind == "sample":
            t = op.get("time")
            if not t or t not in df.columns:
                raise OESError("Choose the time column for the sample restriction.")
            df = time_order(df, t).reset_index(drop=True)
            lab = df[t].astype(str)
            s, e = op.get("start"), op.get("end")
            keep = np.ones(len(df), bool)
            num = pd.to_numeric(df[t], errors="coerce")
            if s not in (None, ""):
                keep &= (num >= float(s)).to_numpy() if num.notna().all() and _isnum(s) else (lab >= str(s)).to_numpy()
            if e not in (None, ""):
                keep &= (num <= float(e)).to_numpy() if num.notna().all() and _isnum(e) else (lab <= str(e)).to_numpy()
            df = df[keep].reset_index(drop=True)
            continue
        df, g = _sorted(df, op)
        for v in vars_:
            x = pd.to_numeric(df[v], errors="coerce")
            sh = (lambda k: x.groupby(df[op["unit"]], sort=False).shift(k)) if op.get("unit") else (lambda k: x.shift(k))
            if kind == "lag":
                for k in op.get("lags") or [1]:
                    df[f"{v}_l{int(k)}"] = sh(int(k))
            elif kind == "diff":
                df[f"d_{v}"] = x - sh(1)
            elif kind == "log":
                df[f"ln_{v}"] = np.log(x.where(x > 0))
            elif kind == "demean":
                df[f"dm_{v}"] = x - x.groupby(df[op["time"]]).transform("mean")
            elif kind == "growth":
                lx = np.log(x.where(x > 0))
                lsh = lx.groupby(df[op["unit"]], sort=False).shift(1) if op.get("unit") else lx.shift(1)
                df[f"g_{v}"] = 100 * (lx - lsh)
            else:
                raise OESError(f"Unknown data operation {kind}.")
    return df


def _isnum(s):
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


# entry point ----------------------------------------------------------------------------------------------------
def run(model_id, csv_text, spec=None):
    warnings.simplefilter("ignore")
    if isinstance(spec, str):
        spec = json.loads(spec) if spec.strip() else {}
    spec = dict(spec or {})
    m = BY_ID.get(model_id)
    if m is None:
        return {"error": f"Unknown model {model_id}."}
    try:
        if m.get("nodata") and not (isinstance(csv_text, str) and csv_text.strip()):
            df = pd.DataFrame({"_": [0]})
            spec.pop("ops", None)
        else:
            df = read_csv(csv_text) if isinstance(csv_text, str) else csv_text.copy()
            df = prepare(df, spec.pop("ops", None))
        if spec.get("x") == "__all__":
            used = {spec.get(k) for k in ("y", "treat", "instrument", "time", "unit")}
            spec["x"] = [c for c in df.columns if c not in used and pd.api.types.is_numeric_dtype(df[c])]
        for k in ("case",):
            if k in spec and spec[k] not in (None, ""):
                spec[k] = int(spec[k])
        tok = start_test_log()
        _fitstats.take_offer()
        try:
            with _fitstats.capture() as fits:
                out = m["fn"](df, spec)
            try:
                _fitstats.add_fit_output(out, fits, m, spec)
                _fitstats.add_other_output(out, m, spec, df)
            except Exception:  # descriptive only: never break an estimate
                pass
            del fits
        finally:
            tlog = stop_test_log(tok)
        out["guide"] = m["guide"]
        out["engine"] = __version__
        enrich(m, spec, None if m.get("nodata") and "_" in df.columns else df, out, tlog)
        return _clean(out)
    except OESError as e:
        return {"error": str(e)}
    except np.linalg.LinAlgError as e:
        return {"error": f"The model could not be estimated: a matrix is singular ({e}). Check for collinear or constant variables."}
    except Exception as e:  # report rather than crash the page
        return {"error": f"The estimation failed: {type(e).__name__}: {e}"}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def run_json(model_id, csv_text, spec_json="{}"):
    return json.dumps(run(model_id, csv_text, spec_json))
