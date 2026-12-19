"""Full paper chains for finance, productivity and spatial, and nonparametric and robust models (batch 9).

The model's own tables stay first and unchanged. After them come the steps a paper reports around the estimates:
pre-tests on the data (descriptives, unit-root tests for return and yield series, collinearity of the regressors,
normality and volatility clustering of returns), econometric diagnostics where the model reports none (residual tests of
the regression behind a frontier, a cost function or a spatial model; serial correlation and ARCH in factor-model
residuals), and a robustness table that re-runs the model with one change per row: another window, tail probability,
distribution, functional form, bandwidth or threshold, one regressor fewer, and halves or trimmed versions of the sample."""
import numpy as np
import pandas as pd
from scipy import stats

from . import diagnostics as D
from .core import f, table, test_row, tests_table
from .wf_upgrade import _as_list, _strip, alt, halves, lags_pm, ts_pretests
from .wf_upgrade_bayes import _trim_ends, named_key
from .wf_upgrade_causal import _half_rows, collinearity, rows_key
from .wf_upgrade_micro import _drop_last, _trim_top, both, descriptives, summary_key, table_rows_key
from .wf_upgrade_ts import reset_test


def _num(df, cols):
    return df[[c for c in cols if c in df]].apply(pd.to_numeric, errors="coerce")


def ols_tests(Y, X, title, note):
    """RESET, Breusch-Pagan and Jarque-Bera for the OLS regression of Y on X (X with a constant)."""
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.stats.stattools import jarque_bera
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    e = Y - X @ b
    rows = [reset_test(Y, X)]
    try:
        bp = het_breuschpagan(e, X)
        rows.append(test_row(f"Breusch-Pagan heteroskedasticity ({X.shape[1] - 1} df)", bp[0], bp[1], "H0: homoskedastic errors", dist="chi2", df=X.shape[1] - 1))
    except Exception:
        pass
    jb = jarque_bera(e)
    rows.append(test_row("Jarque-Bera normality", jb[0], jb[1], "H0: normal errors", dist="chi2", df=2))
    return tests_table(rows, title, note)


def reg_diag(y_of, xs_of, title, note, log=lambda s: False):
    """Diagnostics of the OLS regression of y on xs (in logs when log(s) is true)."""
    def diag(df, s, base):
        y, xs = y_of(s), [v for v in xs_of(s) if v in df]
        d = _num(df, [y] + xs).dropna()
        if log(s):
            d = d[(d > 0).all(axis=1)]
            d = np.log(d)
        if len(d) <= len(xs) + 5 or not xs:
            return []
        X = np.column_stack([np.ones(len(d)), d[xs].to_numpy(float)])
        return [ols_tests(d[y].to_numpy(float), X, title, note)]
    return diag


def returns_pre(cols_of, time=True):
    """Descriptives (with skewness and kurtosis), unit-root tests, and volatility clustering of each return series."""
    def pre(df, s):
        names = [v for v in cols_of(s) if v in df]
        out = ts_pretests(df, s, names) if time and s.get("time") else [descriptives(df, names)]
        d = _num(df, names).dropna()
        if len(d) > 30:
            E = (d - d.mean()).to_numpy(float)
            t = D.resid_tests(E, names, title="Autocorrelation, normality and volatility clustering of the series")
            t["rows"] = [r for r in t["rows"] if not str(r[0]).startswith("Portmanteau")]
            t["note"] = "ARCH effects and fat tails are the norm for returns; they motivate the volatility models and fat-tailed distributions behind the estimates."
            out.append(t)
        return out
    return pre


def capm_diag(df, s, base):
    assets, factors = _as_list(s.get("assets")), _as_list(s.get("factors"))
    d = _num(df, assets + factors).dropna()
    X = np.column_stack([np.ones(len(d)), d[factors].to_numpy(float)])
    E = np.column_stack([d[a].to_numpy(float) - X @ np.linalg.lstsq(X, d[a].to_numpy(float), rcond=None)[0] for a in assets])
    t = D.resid_tests(E, assets, title="Residual diagnostics of the time-series regressions")
    from statsmodels.stats.diagnostic import het_breuschpagan
    for j, a in enumerate(assets):
        bp = het_breuschpagan(E[:, j], X)
        t["rows"].append(test_row(f"Breusch-Pagan, {a}", bp[0], bp[1], "H0: homoskedastic errors", dist="chi2", df=X.shape[1] - 1))
    t["note"] = ("The GRS test assumes normal, homoskedastic and serially uncorrelated errors; rejections here favour the "
                 "Newey-West Wald version of the alpha test.")
    return [t]


def _years(df, s):
    return halves(df, s) or _half_rows(df, s)


def _bw_variants(df, s, base, key="bandwidth", label="Bandwidth"):
    from .wf_upgrade import summary_val
    bw = summary_val(base, label) if base else None
    if not bw:
        return []
    return [alt(df, s, f"{label} halved ({f(bw / 2, 4)})", **{key: bw / 2}), alt(df, s, f"{label} doubled ({f(bw * 2, 4)})", **{key: bw * 2})]


def _without_max(df, s, col, n=1):
    v = pd.to_numeric(df[col], errors="coerce")
    idx = v.nlargest(n).index
    return [(f"Without the {n} largest value{'s' if n > 1 else ''} of {col}", df.drop(index=idx).reset_index(drop=True), s)]


def _without_unit(df, s, label_col, which):
    if not which or label_col not in df:
        return []
    return [(f"Without {which}", df[df[label_col].astype(str) != str(which)].reset_index(drop=True), s)]


def dea_variants(df, s, base):
    out = [alt(df, s, "Output orientation" if (s.get("orientation") or "input") == "input" else "Input orientation",
               orientation="output" if (s.get("orientation") or "input") == "input" else "input")]
    ins = _as_list(s.get("inputs"))
    if len(ins) > 1:
        out += [alt(df, s, f"Without the input {v}", inputs=[w for w in ins if w != v]) for v in ins]
    top = None
    for tb in (base or {}).get("tables", []):
        if _strip(tb["title"]).startswith("Super-efficiency") and tb["rows"]:
            top = tb["rows"][0][0]
    out += _without_unit(df, s, s.get("label"), top)
    return out


def malm_variants(df, s, base):
    out = []   # the constant-returns Malmquist index does not depend on the orientation
    ins = _as_list(s.get("inputs"))
    if len(ins) > 1:
        out += [alt(df, s, f"Without the input {v}", inputs=[w for w in ins if w != v]) for v in ins]
    return out + halves(df, dict(s, unit=s.get("id")), "units") + halves(df, dict(s, unit=s.get("id")))


def growth_diag(df, s, base):
    """Residual diagnostics of the unrestricted Mankiw-Romer-Weil regression in levels."""
    g = float(s.get("gd") or 0.05)
    d = df.copy()
    if s.get("sample") and s.get("sample_value") not in (None, ""):
        d = d[d[s["sample"]].astype(str) == str(s["sample_value"])]
    cols = [s["y1"], s["invest"], s["popgrowth"]] + ([s["school"]] if s.get("school") else [])
    d = _num(d, cols).dropna()
    d = d[(d[s["y1"]] > 0) & (d[s["invest"]] > 0)]
    inv = d[s["invest"]] / 100 if d[s["invest"]].max() > 1 else d[s["invest"]]
    n = d[s["popgrowth"]] / 100 if d[s["popgrowth"]].max() > 1 else d[s["popgrowth"]]
    Xs = [np.log(inv), np.log(n + g)]
    if s.get("school"):
        sc = d[s["school"]] / 100 if d[s["school"]].max() > 1 else d[s["school"]]
        Xs.append(np.log(sc.clip(lower=1e-6)))
    X = np.column_stack([np.ones(len(d))] + [x.to_numpy(float) for x in Xs])
    return [ols_tests(np.log(d[s["y1"]].to_numpy(float)), X, "Residual diagnostics of the Solow regression in levels (OLS)",
                      "Heteroskedasticity across countries is usual (robust errors are reported above); a RESET rejection questions the log-linear form.")]


def _fdr_halves(df, s):
    n = len(df)
    idx = np.arange(n)
    return [("Odd-numbered tests", df.iloc[idx % 2 == 1].reset_index(drop=True), s), ("Even-numbered tests", df.iloc[idx % 2 == 0].reset_index(drop=True), s)]


def fdr_pre(df, s):
    p = pd.to_numeric(df[s["p"]], errors="coerce").dropna()
    edges = [0, 0.01, 0.05, 0.1, 0.5, 1.0001]
    h = np.histogram(p, bins=edges)[0]
    rows = [[f"{a:g} to {min(b, 1):g}", int(c), f(c / len(p), 4), f((min(b, 1) - a), 4)] for a, b, c in zip(edges[:-1], edges[1:], h)]
    ks = stats.kstest(p, "uniform")
    return [descriptives(df, [s["p"]]),
            table("Distribution of the p-values", ["Range", "Tests", "Share", "Share expected if all nulls were true"], rows,
                  f"Kolmogorov-Smirnov against the uniform: D = {f(ks.statistic, 4)}, p = {f(ks.pvalue, 4)}. A spike near zero is the signal; a bump near one suggests one-sided or discrete tests.")]


def kde_pre(df, s):
    x = s["x"]
    out = [descriptives(df, [x])]
    v = pd.to_numeric(df[x], errors="coerce").dropna()
    jb = stats.jarque_bera(v)
    sw = stats.shapiro(v.to_numpy()[:5000])
    out.append(tests_table([test_row("Jarque-Bera normality", float(jb.statistic), float(jb.pvalue), "H0: normal", dist="chi2", df=2),
                            test_row("Shapiro-Wilk normality", float(sw.statistic), float(sw.pvalue), "H0: normal")],
                           "Is a parametric density enough?", "Rejected normality is the reason to estimate the density nonparametrically."))
    return out


def wild_pre(df, s):
    out = [descriptives(df, [s["y"]] + _as_list(s.get("x")))]
    c = s.get("cluster")
    if c and c in df:
        sz = df.groupby(c).size()
        out.append(table("Cluster sizes", ["Measure", "Value"], [["Clusters", int(len(sz))], ["Smallest", int(sz.min())], ["Median", f(sz.median(), 2)], ["Largest", int(sz.max())]],
                         "Few or very unequal clusters make cluster-robust t tests over-reject; the wild cluster bootstrap corrects this (Cameron, Gelbach and Miller 2008)."))
    return out


def _cluster_halves(df, s):
    c = s.get("cluster")
    if not c or c not in df:
        return _half_rows(df, s)
    ids = sorted(df[c].unique())
    a, b = set(ids[0::2]), set(ids[1::2])
    return [(f"Half of the clusters ({len(a)})", df[df[c].isin(a)].reset_index(drop=True), s), (f"Other half of the clusters ({len(b)})", df[df[c].isin(b)].reset_index(drop=True), s)]


def _highest_leverage(df, s):
    xs = _as_list(s.get("x"))
    d = _num(df, xs).dropna()
    X = np.column_stack([np.ones(len(d)), d.to_numpy(float)])
    H = np.einsum("ij,jk,ik->i", X, np.linalg.pinv(X.T @ X), X)
    i = d.index[int(np.argmax(H))]
    lab = df.loc[i, s["label"]] if s.get("label") in df else i
    return [(f"Without the highest-leverage observation ({lab})", df.drop(index=i).reset_index(drop=True), s)]


def _largest_resid(df, s, base):
    for tb in (base or {}).get("tables", []):
        if _strip(tb["title"]).startswith("Largest robust residuals") and tb["rows"]:
            lab = tb["rows"][0][0]
            col = s.get("label")
            if col in df:
                return [(f"Without the largest robust residual ({lab})", df[df[col].astype(str) != str(lab)].reset_index(drop=True), s)]
    return []


def fitted_key(prefix, idx=(0, 5, 10, 15)):
    def key(r, s):
        for tb in r.get("tables", []):
            if not tb["title"].startswith("Step ") and _strip(tb["title"]).startswith(prefix):
                return [(f"Fit at row {i + 1}", tb["rows"][i][1]) for i in idx if i < len(tb["rows"])]
        return []
    return key


CONFIG = {
    # ---------- finance ----------
    "capm": dict(pre=returns_pre(lambda s: _as_list(s.get("assets")) + _as_list(s.get("factors"))), diag=capm_diag,
                 variants=lambda df, s: lags_pm(df, s, default=int(np.floor(4 * (len(df) / 100) ** (2 / 9))), lo=0) + _years(df, s) + _trim_ends(df, s),
                 key=lambda r, s: table_rows_key("Alpha and factor loadings", 1, 6)(r, s) + [(f"{rw[0]}: s.e. of alpha", rw[2]) for tb in r["tables"][:1] for rw in tb["rows"][:1]]
                 + summary_key(["GRS F"])(r, s),
                 note="Alphas and the GRS statistic with one Newey-West lag more or fewer, on each half of the period and without the first or last tenth."),
    "var_es": dict(pre=returns_pre(lambda s: [s["y"]]),
                   variants=lambda df, s: [alt(df, s, "5% tail (95% VaR)", alpha=0.05) if float(s.get("alpha") or 0.01) != 0.05 else alt(df, s, "1% tail (99% VaR)", alpha=0.01),
                                           alt(df, s, "Window 250 days", window=250), alt(df, s, "Window 1000 days", window=1000),
                                           alt(df, s, "EWMA decay 0.97", **{"lambda": 0.97})] + _years(df, s),
                   key=table_rows_key("Out-of-sample value at risk", 2, 6),
                   note="Violation rates (percent) of each method with another tail probability, rolling window, EWMA decay and on each half of the period."),
    "portfolio": dict(pre=returns_pre(lambda s: _as_list(s.get("assets"))),
                      variants=lambda df, s: [(l, d, dict(sv, boot=min(int(sv.get("boot") or 100), 50))) for l, d, sv in
                                              [alt(df, s, "No covariance shrinkage" if (s.get("shrink") or "ledoit") == "ledoit" else "Ledoit-Wolf shrinkage",
                                                   shrink="none" if (s.get("shrink") or "ledoit") == "ledoit" else "ledoit"),
                                               alt(df, s, "Short sales allowed" if (s.get("long_only") or "yes") == "yes" else "Long only",
                                                   long_only="no" if (s.get("long_only") or "yes") == "yes" else "yes"),
                                               alt(df, s, "Estimation window 500", window=500), alt(df, s, "Rebalancing every 63 periods", rebalance=63)] + _years(df, s)],
                      key=table_rows_key("Out-of-sample performance", "Sharpe ratio", 6),
                      note="Out-of-sample Sharpe ratios of each strategy without shrinkage, with short sales, a longer window, less frequent rebalancing and on each half of the period."),
    "vol_eval": dict(pre=returns_pre(lambda s: [s["y"]]),
                     variants=lambda df, s: [alt(df, s, "Window 250 days", window=250), alt(df, s, "Window 1000 days", window=1000),
                                             alt(df, s, "EWMA decay 0.97", **{"lambda": 0.97})] + _years(df, s),
                     key=table_rows_key("Out-of-sample loss", 2, 6),
                     note="QLIKE loss of each forecast with another window, EWMA decay and on each half of the period."),
    "nelson_siegel": dict(pre=lambda df, s: ts_pretests(df, s, _as_list(s.get("yields"))),
                          variants=lambda df, s: [alt(df, s, "Diebold-Li lambda (0.0609)", **{"lambda": 0.0609}), alt(df, s, "6-month forecast horizon", horizon=6)] + _trim_ends(df, s),
                          key=lambda r, s: summary_key(["lambda", "Mean RMSE of the fit"])(r, s) + rows_key(3, prefix="Factors")(r, s)
                          + [(f"Forecast RMSE, {rw[0]}, {tb['columns'][1]}", rw[1]) for tb in r["tables"] if "forecast RMSE" in tb["title"] and not tb["title"].startswith("Step ") for rw in tb["rows"][1:2]],
                          note="The fit and the factor means with the Diebold-Li decay, a shorter forecast horizon and without the first or last tenth of the sample."),
    # ---------- productivity and spatial ----------
    "sfa": dict(pre=lambda df, s: [descriptives(df, [s["y"]] + _as_list(s.get("x")))] + ([collinearity(df, _as_list(s.get("x")))] if collinearity(df, _as_list(s.get("x"))) else []),
                diag=reg_diag(lambda s: s["y"], lambda s: _as_list(s.get("x")), "Diagnostics of the OLS regression behind the frontier (in logs)",
                              "Heteroskedastic noise or inefficiency biases the frontier and the efficiency scores; a RESET rejection suggests a translog form.",
                              log=lambda s: (s.get("log") or "yes") == "yes"),
                variants=lambda df, s: [alt(df, s, lb, distribution=d) for d, lb in (("half-normal", "Half-normal inefficiency"), ("exponential", "Exponential inefficiency"))
                                        if d != (s.get("distribution") or "half-normal")] + _drop_last(df, s, n=1) + _trim_top(df, s, s["y"]),
                key=both(rows_key(4, prefix="Stochastic"), summary_key(["Mean efficiency", "lambda"])),
                note="Frontier coefficients and mean efficiency under the other inefficiency distribution, one input fewer and without the largest 1% of producers."),
    "dea": dict(pre=lambda df, s: [descriptives(df, _as_list(s.get("inputs")) + _as_list(s.get("outputs"))),
                                   table("Correlation of inputs and outputs", ["Input"] + _as_list(s.get("outputs")),
                                         [[i] + [f(_num(df, [i, o]).corr().iloc[0, 1], 3) for o in _as_list(s.get("outputs"))] for i in _as_list(s.get("inputs"))],
                                         "DEA assumes more input goes with more output (isotonicity); negative correlations question the choice of variables.")],
                variants=dea_variants,
                key=summary_key(["Mean CCR efficiency", "Mean BCC efficiency", "Mean scale efficiency", "Units on the CCR frontier"]),
                note="Mean efficiencies under the other orientation, with one input left out and without the most super-efficient unit (DEA is sensitive to outliers on the frontier)."),
    "malmquist": dict(pre=lambda df, s: [descriptives(df, _as_list(s.get("inputs")) + _as_list(s.get("outputs")))],
                      variants=malm_variants,
                      key=summary_key(["Mean TFP change", "Mean efficiency change", "Mean technical change"]),
                      note="Mean TFP change and its parts with one input left out, on halves of the units and on each half of the period."),
    "growth": dict(pre=lambda df, s: [descriptives(df, [s["y0"], s["y1"], s["invest"], s["popgrowth"]] + ([s["school"]] if s.get("school") else []))],
                   diag=growth_diag,
                   variants=lambda df, s: ([alt(df, s, "All countries", sample_value="")] if s.get("sample_value") not in (None, "") else [])
                   + [alt(df, s, "g + delta = 0.06", gd=0.06), alt(df, s, "g + delta = 0.04", gd=0.04)] + _half_rows(df, s),
                   key=summary_key(["Capital share (restricted)", "Unconditional beta", "Conditional beta", "Conditional speed lambda"]),
                   note="The implied capital share and convergence speed in the full sample, with other values of g + delta and on halves of the countries."),
    "prodfun": dict(pre=lambda df, s: [descriptives(df, [s["y"]] + ([s["output"]] if s.get("output") else []) + _as_list(s.get("x")))]
                    + ([collinearity(np.log(_num(df, _as_list(s.get("x"))).clip(lower=1e-12)), _as_list(s.get("x")))] if len(_as_list(s.get("x"))) > 1 else []),
                    diag=reg_diag(lambda s: s["y"], lambda s: ([s["output"]] if s.get("output") else []) + _as_list(s.get("x")),
                                  "Diagnostics of the Cobb-Douglas regression in logs (OLS)", "A RESET rejection favours the translog form; heteroskedasticity calls for the robust errors reported above.",
                                  log=lambda s: True),
                    variants=lambda df, s: [alt(df, s, "Translog form" if (s.get("form") or "cobb-douglas") == "cobb-douglas" else "Cobb-Douglas form",
                                                form="translog" if (s.get("form") or "cobb-douglas") == "cobb-douglas" else "cobb-douglas")]
                    + _half_rows(df, s) + _trim_top(df, s, s.get("output") or s["y"]),
                    key=both(summary_key(["Returns to scale", "R-squared"]), rows_key(3)),
                    note="Returns to scale and the first coefficients under the other functional form, on halves of the sample and without the largest 1% of firms."),
    "spatial_cs": dict(pre=lambda df, s: [descriptives(df, [s["y"]] + _as_list(s.get("x")))] + ([collinearity(df, _as_list(s.get("x")))] if len(_as_list(s.get("x"))) > 1 else []),
                       diag=reg_diag(lambda s: s["y"], lambda s: _as_list(s.get("x")), "Diagnostics of the OLS regression (non-spatial)",
                                     "Heteroskedasticity and non-normality affect the LM tests for spatial dependence, which assume normal homoskedastic errors."),
                       variants=lambda df, s: [alt(df, s, "4 nearest neighbours", neighbours=4), alt(df, s, "8 nearest neighbours", neighbours=8)] + _drop_last(df, s, n=1)
                       + _without_max(df, s, s["y"]),
                       key=summary_key(["Moran's I of residuals", "SAR rho", "SEM lambda", "Best model by AIC"]),
                       note="Spatial dependence with other numbers of neighbours in the weights, one regressor fewer and without the largest outcome."),
    # ---------- nonparametric and robust ----------
    "kernreg": dict(pre=lambda df, s: [descriptives(df, [s["y"], s["x"]])],
                    diag=reg_diag(lambda s: s["y"], lambda s: [s["x"]], "Diagnostics of the linear regression (OLS)", "A RESET rejection agrees with the nonparametric test of the linear form above."),
                    variants=lambda df, s, base=None: [(l, d, dict(sv, reps=min(int(sv.get("reps") or 99), 49))) for l, d, sv in
                                                       [alt(df, s, "Epanechnikov kernel" if (s.get("kernel") or "gaussian") == "gaussian" else "Gaussian kernel",
                                                            kernel="epanechnikov" if (s.get("kernel") or "gaussian") == "gaussian" else "gaussian"),
                                                        alt(df, s, "Local constant (Nadaraya-Watson)" if str(s.get("degree") or "1") == "1" else "Local linear", degree="0" if str(s.get("degree") or "1") == "1" else "1")]
                                                       + _bw_variants(df, s, base) + _half_rows(df, s)],
                    key=both(fitted_key("Estimated regression function"), summary_key(["CV error"])),
                    note="The fitted function at a few points of the grid with the other kernel and degree, half and double the bandwidth, and on halves of the sample."),
    "plm": dict(pre=lambda df, s: [descriptives(df, [s["y"]] + _as_list(s.get("x")) + [s["z"]])] + ([collinearity(df, _as_list(s.get("x")) + [s["z"]])]),
                diag=reg_diag(lambda s: s["y"], lambda s: _as_list(s.get("x")) + [s["z"]], "Diagnostics of the fully linear regression (OLS)",
                              "A RESET rejection supports leaving the effect of z unrestricted, as the partially linear model does."),
                variants=lambda df, s: _drop_last(df, s, n=1) + _half_rows(df, s) + _trim_top(df, s, s["y"]),
                key=rows_key(4),
                note="The linear coefficients with one regressor fewer, on halves of the sample and without the top 1% of the outcome."),
    "pspline": dict(pre=lambda df, s: [descriptives(df, [s["y"], s["x"]])],
                    diag=reg_diag(lambda s: s["y"], lambda s: [s["x"]], "Diagnostics of the linear regression (OLS)", "A RESET rejection agrees with the test of nonlinearity above."),
                    variants=lambda df, s, base=None: [alt(df, s, "10 knots", knots=10), alt(df, s, "40 knots", knots=40)] + _bw_variants(df, s, base, "lambda", "Lambda") + _half_rows(df, s),
                    key=both(summary_key(["Effective df", "R-squared"]), fitted_key("Estimated smooth function")),
                    note="Effective degrees of freedom and the fitted curve with fewer or more knots, a smaller or larger penalty and on halves of the sample."),
    "robreg": dict(pre=lambda df, s: [descriptives(df, [s["y"]] + _as_list(s.get("x")))] + ([collinearity(df, _as_list(s.get("x")))] if len(_as_list(s.get("x"))) > 1 else []),
                   diag=reg_diag(lambda s: s["y"], lambda s: _as_list(s.get("x")), "Diagnostics of the OLS regression", "Non-normal, heavy-tailed OLS residuals are the case for robust estimation."),
                   variants=lambda df, s, base=None: _highest_leverage(df, s) + _largest_resid(df, s, base) + _drop_last(df, s, n=1),
                   key=table_rows_key("Coefficients by estimator", "MM", 4),
                   note="MM coefficients without the highest-leverage observation, without the largest robust residual and with one regressor fewer (the sample is too small to split)."),
    "wildboot": dict(pre=wild_pre,
                     diag=reg_diag(lambda s: s["y"], lambda s: _as_list(s.get("x")), "Diagnostics of the OLS regression", "Heteroskedasticity is expected; it is what the robust and bootstrap inference allows for."),
                     variants=lambda df, s: [(l, d, dict(sv, reps=min(int(sv.get("reps") or 499), 199))) for l, d, sv in
                                             [alt(df, s, "Webb six-point weights" if (s.get("weights") or "rademacher") == "rademacher" else "Rademacher weights",
                                                  weights="webb" if (s.get("weights") or "rademacher") == "rademacher" else "rademacher")] + _cluster_halves(df, s)],
                     key=lambda r, s: summary_key([f"{_as_list(s.get('x'))[0]} coefficient"])(r, s) + table_rows_key("Inference on", "Standard error", 3)(r, s)
                     + [(f"{rw[0]}: {c}", rw[j]) for tb in r["tables"] if _strip(tb["title"]).startswith("95% confidence") and not tb["title"].startswith("Step ")
                        for rw in tb["rows"][-1:] for j, c in ((1, "lower"), (2, "upper"))],
                     note="Standard errors and the wild bootstrap interval with the other bootstrap weights and on halves of the clusters (199 replications in the variants)."),
    "kde": dict(pre=kde_pre,
                variants=lambda df, s, base=None: [(l, d, dict(sv, reps=min(int(sv.get("reps") or 100), 50))) for l, d, sv in
                                                   _bw_variants(df, s, base) + [alt(df, s, "Density of the log", log="yes")] * (float(pd.to_numeric(df[s["x"]], errors="coerce").min()) > 0)
                                                   + _half_rows(df, s) + _trim_top(df, s, s["x"])],
                key=summary_key(["Bandwidth", "Modes", "Modes test p-value"]),
                note="The number of modes and the modes test with half and double the bandwidth, on a log scale, on halves of the sample and without the top 1%."),
    "fdr": dict(pre=fdr_pre,
                variants=lambda df, s: [alt(df, s, "Level 0.01", alpha=0.01), alt(df, s, "Level 0.10", alpha=0.10)] + _fdr_halves(df, s),
                key=table_rows_key("Number of rejections", 1, 6),
                note="Rejections by each method at other levels and on halves of the tests."),
    "evt": dict(pre=lambda df, s: [descriptives(df, [s["x"]])],
                variants=lambda df, s: [alt(df, s, "Threshold at the 90% quantile", threshold="", quantile=0.90), alt(df, s, "Threshold at the 97.5% quantile", threshold="", quantile=0.975)]
                + _without_max(df, s, s["x"]) + _half_rows(df, s),
                key=both(summary_key(["Threshold", "Exceedances", "Shape xi", "Scale sigma"]), table_rows_key("Return levels", 1, 1)),
                note="The tail shape, scale and the 1-in-100 return level at other thresholds, without the largest observation and on halves of the sample."),
}

for _c in CONFIG.values():
    _c["add_only"] = True
