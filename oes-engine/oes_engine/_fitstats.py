"""Estimation statistics for any model estimated with statsmodels.

While a model runs, every statsmodels results object it creates is recorded (capture()). Afterwards the fit whose
estimates reproduce the coefficient table shown to the user is found (by value, so it works for fits on arrays too),
and its full statistics block is added to the output: sample, method, covariance, log likelihood, information
criteria, R-squared or pseudo R-squared, LR or F test of the model, dependent-variable moments, S.E. of regression,
convergence, and, for time-ordered data, the residual correlogram (AC, PAC, Ljung-Box Q, Prob).
"""
import contextlib
import math

import numpy as np
from scipy import stats

from .core import f, report_test, table

_CAP = 400
TWO_STEP = {"ivprobit", "iv", "iv_gmm", "weakiv", "bartik", "heckman", "dml_iv", "paneldiscrete"}


@contextlib.contextmanager
def capture():
    """Record statsmodels results objects created inside the block."""
    fits = []
    try:
        import statsmodels.base.wrapper as W
    except Exception:  # pragma: no cover
        yield fits
        return
    orig = W.ResultsWrapper.__init__

    def init(self, results, *a, **k):
        orig(self, results, *a, **k)
        if len(fits) < _CAP:
            fits.append(self)
    W.ResultsWrapper.__init__ = init
    try:
        yield fits
    finally:
        W.ResultsWrapper.__init__ = orig


def _vals(x):
    try:
        return np.asarray(x, float).ravel()
    except Exception:
        return np.array([])


def _coef_tables(result):
    out = []
    for ti, t in enumerate(result.get("tables", [])):
        cols = t["columns"]
        if "comparison" in t["title"].lower() or "compared" in t["title"].lower():
            continue
        if len(cols) < 3 or not any(c.lower().startswith(("std", "se", "robust se", "s.e.")) for c in cols[2:4]):
            continue
        num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
        pr = [(r[1], r[2]) for r in t["rows"] if len(r) > 2 and num(r[1]) and num(r[2])]
        if pr:
            out.append((ti, np.array([a for a, _ in pr], float), np.array([b for _, b in pr], float)))
    return out


def _match(fits, result):
    """The recorded fit whose parameters reproduce the most coefficients of the first coefficient table it matches."""
    targets = _coef_tables(result)
    best, best_score = None, 0
    for w in fits:
        try:
            p = _vals(w.params)
            se = _vals(w.bse)
        except Exception:
            continue
        if p.size == 0 or p.size > 400 or se.size != p.size:
            continue
        for rank, (ti, v, sv) in enumerate(targets[:3]):
            # a coefficient counts only if the same parameter also reproduces its standard error, so that
            # statistics of an auxiliary fit (e.g. a 2SLS second stage) are never shown for the reported model
            if type(w.model).__name__ in ("OLS", "WLS", "GLS"):
                hit = sum(1 for a, b in zip(v, sv) if np.any((np.abs(p - a) <= 1e-5 + 2e-4 * abs(a)) & (np.abs(se - b) <= 1e-5 + 2e-3 * abs(b))))
            else:   # likelihood models: fit statistics depend on the estimates only, so a match on them suffices
                hit = sum(1 for a in v if np.any(np.abs(p - a) <= 1e-5 + 2e-4 * abs(a)))
                se_ok = sum(1 for b in sv if np.any(np.abs(se - b) <= 1e-5 + 2e-3 * abs(b))) >= 0.8 * len(sv)
                w._oes_own_se = se_ok
            need = max(2, int(math.ceil(0.8 * len(v)))) if len(v) > 1 else 1
            if hit >= need:
                score = hit * 10 - rank
                if score > best_score:
                    best, best_score = (w, ti), score
                break
    return best


def _get(res, name):
    try:
        v = getattr(res, name)
        v = v() if callable(v) else v
        return v
    except Exception:
        return None


def _method(res):
    m = res.model
    name = type(m).__name__
    extra = ""
    if name == "GLM":
        try:
            fam = type(m.family).__name__
            link = type(m.family.link).__name__.lower()
            extra = f" ({fam}, {link} link)"
        except Exception:
            pass
    names = {"OLS": "Least squares (OLS)", "WLS": "Weighted least squares", "GLS": "Generalised least squares",
             "Logit": "Binary logit (ML)", "Probit": "Binary probit (ML)", "MNLogit": "Multinomial logit (ML)",
             "Poisson": "Poisson regression (ML)", "NegativeBinomial": "Negative binomial regression (ML)",
             "QuantReg": "Quantile regression", "RLM": "Robust regression (M-estimation, IRLS)",
             "SARIMAX": "ARIMA / SARIMAX (exact ML, Kalman filter)", "ARIMA": "ARIMA (exact ML)", "AutoReg": "Autoregression (conditional ML)",
             "MarkovRegression": "Markov-switching regression (ML)", "MarkovAutoregression": "Markov-switching autoregression (ML)",
             "UnobservedComponents": "Unobserved components (ML, Kalman filter)", "OrderedModel": "Ordered response model (ML)",
             "GLM": "Generalised linear model (IRLS)", "VAR": "Vector autoregression (OLS)"}
    return names.get(name, name) + extra


def fit_block(res, model_name=""):
    """Rows [Statistic, Value, Statistic, Value] for one statsmodels results object."""
    left, right = [], []
    m = res.model
    n = _get(res, "nobs")
    y = None
    try:
        y = np.asarray(m.endog, float)
        if y.ndim > 1 and y.shape[1] == 1:
            y = y.ravel()
    except Exception:
        pass
    k = _vals(res.params).size
    llf = _get(res, "llf")
    if isinstance(llf, (int, float, np.floating)) and math.isfinite(llf):
        left.append(["Log likelihood", f(llf, 4)])
    for lab, at in (("R-squared", "rsquared"), ("Adjusted R-squared", "rsquared_adj"), ("Pseudo R-squared (McFadden)", "prsquared")):
        v = _get(res, at)
        if isinstance(v, (int, float, np.floating)) and math.isfinite(v):
            left.append([lab, f(v, 6)])
    ssr = _get(res, "ssr")
    if type(m).__name__ in ("OLS", "WLS", "GLS") and ssr is not None:
        dfr = _get(res, "df_resid")
        left.append(["S.E. of regression", f(math.sqrt(ssr / dfr), 6) if dfr else None])
        left.append(["Sum squared resid", f(ssr, 6)])
    fv, fp = _get(res, "fvalue"), _get(res, "f_pvalue")
    if fv is not None and type(m).__name__ in ("OLS", "WLS", "GLS"):
        try:
            left.append([f"F-statistic F({int(res.df_model)}, {int(res.df_resid)})", f(float(np.squeeze(fv)), 4)])
            left.append(["Prob(F-statistic)", f(float(fp), 6)])
        except Exception:
            pass
    llr, llrp, lln = _get(res, "llr"), _get(res, "llr_pvalue"), _get(res, "llnull")
    if llr is not None and math.isfinite(float(llr)):
        dfm = _get(res, "df_model")
        left.append([f"LR statistic (chi2({int(dfm)}))" if dfm is not None else "LR statistic", f(llr, 4)])
        left.append(["Prob(LR statistic)", f(llrp, 6)])
        if lln is not None:
            left.append(["Restricted log likelihood", f(lln, 4)])
    for lab, at in (("Deviance", "deviance"), ("Pearson chi2", "pearson_chi2"), ("Scale (dispersion)", "scale")):
        if type(m).__name__ == "GLM":
            v = _get(res, at)
            if v is not None:
                left.append([lab, f(v, 6)])
    if type(m).__name__ in ("QuantReg",):
        for lab, at in (("Pseudo R-squared (Koenker-Machado)", "prsquared"), ("Bandwidth", "bandwidth")):
            v = _get(res, at)
            if v is not None:
                left.append([lab, f(v, 6)])
    # right column: sample, dependent variable, information criteria
    if n is not None:
        right.append(["Included observations", int(n)])
    right.append(["Estimated parameters", int(k)])
    if y is not None and y.ndim == 1 and y.size:
        right.append(["Mean dependent var", f(float(np.mean(y)), 6)])
        right.append(["S.D. dependent var", f(float(np.std(y, ddof=1)), 6) if y.size > 1 else None])
    if llf is not None and n:
        try:
            llf_ = float(llf); n_ = float(n)
            right.append(["Akaike info criterion", f(-2 * llf_ / n_ + 2 * k / n_, 6)])
            right.append(["Schwarz criterion", f(-2 * llf_ / n_ + k * math.log(n_) / n_, 6)])
            right.append(["Hannan-Quinn criter.", f(-2 * llf_ / n_ + 2 * k * math.log(math.log(n_)) / n_, 6)])
            right.append(["AIC (total)", f(-2 * llf_ + 2 * k, 4)])
            right.append(["BIC (total)", f(-2 * llf_ + k * math.log(n_), 4)])
        except Exception:
            pass
    s2 = _get(res, "sigma2") if type(m).__name__ not in ("OLS", "WLS", "GLS") else None
    if s2 is not None:
        try:
            right.append(["Innovation variance (sigma^2)", f(float(np.squeeze(s2)), 6)])
        except Exception:
            pass
    ct = _get(res, "cov_type") if getattr(res, "_oes_own_se", True) else None
    if not getattr(res, "_oes_own_se", True):
        right.append(["Coefficient covariance", "see coefficient table"])
    if ct:
        right.append(["Coefficient covariance", {"nonrobust": "conventional", "HC0": "White HC0", "HC1": "White HC1",
                                                 "HC2": "HC2", "HC3": "HC3", "HAC": "Newey-West HAC", "cluster": "clustered",
                                                 "opg": "outer product of gradients", "approx": "numerical Hessian"}.get(ct, ct)])
    mr = _get(res, "mle_retvals")
    if isinstance(mr, dict):
        conv = mr.get("converged")
        it = mr.get("iterations")
        if conv is not None:
            right.append(["Convergence", ("achieved" if conv else "NOT achieved") + (f" after {it} iterations" if it is not None else "")])
    rows = []
    for i in range(max(len(left), len(right))):
        a = left[i] if i < len(left) else ["", ""]
        b = right[i] if i < len(right) else ["", ""]
        rows.append(a + b)
    return rows


def correlogram(e, lags=None):
    """Correlogram of residuals: AC, PAC, Ljung-Box Q and its p-value at each lag."""
    from statsmodels.tsa.stattools import acf, pacf
    e = np.asarray(e, float)
    e = e[np.isfinite(e)]
    n = e.size
    L = lags or int(min(12, max(4, n // 5)))
    if n < 12:
        return None
    L = min(L, n // 2 - 1)
    ac = acf(e, nlags=L, fft=False)
    pc = pacf(e, nlags=L, method="ywm")
    rows, Q = [], 0.0
    for j in range(1, L + 1):
        Q += n * (n + 2) * ac[j] ** 2 / (n - j)
        rows.append([j, f(ac[j], 4), f(pc[j], 4), f(Q, 4), f(stats.chi2.sf(Q, j), 4)])
    band = 2 / math.sqrt(n)
    report_test(name=f"Ljung-Box Q test on the residuals ({L} lags)", h0=f"no residual autocorrelation up to lag {L}",
                h1="residual autocorrelation", aux=None, main=0, covers=None,
                extra=[["Approximate 95% band for AC and PAC", f"+/- {band:.4f}"]],
                rows=[{"label": f"Q-stat ({L} lags)", "stat": float(Q), "dist": "chi2", "df": L, "p": float(stats.chi2.sf(Q, L)),
                       "crit": [float(stats.chi2.ppf(1 - a, L)) for a in (0.10, 0.05, 0.01)]}])
    return table("Correlogram of residuals", ["Lag", "AC", "PAC", "Q-stat", "Prob"], rows,
                 f"Q-stat: Ljung-Box statistic up to each lag, chi-squared with that many df (no adjustment for estimated ARMA terms). "
                 f"Approximate 95% band for AC and PAC: +/- {band:.4f}.")


def add_fit_output(result, fits, model, spec):
    """Attach a statistics block (and a residual correlogram for time-ordered data) to a result that has none."""
    if result.get("estimation_output") or not fits:
        return
    if model.get("id") in TWO_STEP:          # a step's likelihood is not the reported model's
        return
    hit = _match(fits, result)
    if hit is None:
        return
    res, ti = hit
    try:
        rows = fit_block(res)
    except Exception:
        return
    if not rows:
        return
    t = result["tables"][ti]
    head = table("Estimation summary", ["Item", "Value"], [["Method", _method(res)], ["Statistics refer to", t["title"]]] +
                 ([["Dependent variable", spec.get("y")]] if isinstance(spec.get("y"), str) else []))
    blocks = [head, table("Estimation statistics", ["Statistic", "Value", "Statistic", "Value"], rows,
                          "Information criteria per observation: -2 lnL/n + penalty/n; totals: -2 lnL + penalty.")]
    timeseries = model.get("group") in ("Time series", "Finance", "Markov switching") or (spec.get("time") and not spec.get("unit"))
    if timeseries:
        try:
            e = _vals(getattr(res, "resid"))
            if e.size == _vals(res.model.endog).size or e.size > 0:
                c = correlogram(e)
                if c:
                    blocks.append(c)
        except Exception:
            pass
    result["estimation_output"] = blocks


# ---------------------------------------------------------------------------------------------------------------
# Models estimated outside statsmodels.
# Likelihood models: the log likelihood the model reports, its number of free parameters (rows of its parameter
# tables, derived quantities excluded) and the sample give the information criteria. Each entry was checked against
# the AIC the model itself prints where it prints one.
ML_PARAMS = {
    "garch": [("Estimates", ())],
    "tobit": [("Coefficient estimates", ())],
    "heckman": [("Outcome equation", ("lambda = rho x sigma",)), ("Selection equation", ())],
    "sfa": [("Stochastic production frontier", ())],
    "zero_count": [("Count equation", ()), ("Zero (inflation) equation", ())],
    "paneldiscrete": [("Random-effects", ())],
    "choice": [("Conditional logit", ())],
    "stat_glmm": [("Fixed effects", ()), ("Random intercept", "ALL_BUT_FIRST")],
    "stat_aft": [("Weibull accelerated failure time model", ()), ("Distribution parameters", "ALL_BUT_FIRST")],
}
LINEAR = {"iv_gmm", "fgls", "pcse"}          # y = X b + e, coefficients named after data columns


def _ll_from_summary(result):
    for s in result.get("summary", []):
        if s["label"].lower().replace("-", " ") in ("log likelihood",) and isinstance(s["value"], (int, float)):
            return float(s["value"])
    return None


def _k_from_tables(result, rules):
    k = 0
    for prefix, excl in rules:
        t = next((t for t in result["tables"] if t["title"].startswith(prefix)), None)
        if t is None:
            return None
        rows = [r for r in t["rows"] if r and isinstance(r[1] if len(r) > 1 else None, (int, float))]
        if excl == "ALL_BUT_FIRST":
            rows = rows[:1]
        else:
            rows = [r for r in rows if str(r[0]) not in excl]
        k += len(rows)
    return k or None


def _dep_moments(df, spec, n):
    y = spec.get("y")
    if df is None or not isinstance(y, str) or y not in df.columns:
        return []
    try:
        cols = [c for c in _spec_cols(spec) if c in df.columns]
        v = df.dropna(subset=cols)[y].astype(float)
    except Exception:
        return []
    if len(v) != n:                      # only when the sample is the model's own
        return []
    return [["Mean dependent var", f(float(v.mean()), 6)], ["S.D. dependent var", f(float(v.std(ddof=1)), 6)]]


def _spec_cols(spec):
    out = []
    for kk, v in spec.items():
        if kk in ("ops",):
            continue
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, list):
            out += [x for x in v if isinstance(x, str)]
    return out


def _ic_rows(llf, n, k):
    return [["Akaike info criterion", f(-2 * llf / n + 2 * k / n, 6)], ["Schwarz criterion", f(-2 * llf / n + k * math.log(n) / n, 6)],
            ["Hannan-Quinn criter.", f(-2 * llf / n + 2 * k * math.log(math.log(n)) / n, 6)],
            ["AIC (total)", f(-2 * llf + 2 * k, 4)], ["BIC (total)", f(-2 * llf + k * math.log(n), 4)]]


def _pair(left, right):
    return [(left[i] if i < len(left) else ["", ""]) + (right[i] if i < len(right) else ["", ""]) for i in range(max(len(left), len(right)))]


def ml_output(result, model, spec, df):
    rules = ML_PARAMS.get(model.get("id"))
    llf = _ll_from_summary(result)
    n = result.get("nobs")
    if not rules or llf is None or not n:
        return None
    k = _k_from_tables(result, rules)
    if not k:
        return None
    left = [["Log likelihood", f(llf, 4)], ["Estimated parameters", k], ["Included observations", int(n)]] + _dep_moments(df, spec, n)
    head = table("Estimation summary", ["Item", "Value"], [["Method", model.get("name", "") + " (maximum likelihood)"]] +
                 ([["Dependent variable", spec["y"]]] if isinstance(spec.get("y"), str) else []))
    return [head, table("Estimation statistics", ["Statistic", "Value", "Statistic", "Value"], _pair(left, _ic_rows(llf, n, k)),
                        "Information criteria per observation: -2 lnL/n + penalty/n; totals: -2 lnL + penalty. "
                        "Parameters counted: every free parameter in the estimates tables (derived quantities excluded).")]


def linear_output(result, model, spec, df):
    if model.get("id") not in LINEAR or df is None:
        return None
    y = spec.get("y")
    T = _coef_tables(result)
    if not T or not isinstance(y, str) or y not in df.columns:
        return None
    ti = T[0][0]
    t = result["tables"][ti]
    names = [str(r[0]) for r in t["rows"]]
    b = np.array([r[1] for r in t["rows"]], float)
    xs = [c for c in names if c not in ("const", "Constant", "(Intercept)")]
    if any(c not in df.columns for c in xs):
        return None
    cols = [c for c in _spec_cols(spec) if c in df.columns]
    d = df.dropna(subset=list(dict.fromkeys(cols + [y] + xs)))
    if len(d) != result.get("nobs"):
        return None
    X = np.column_stack([np.ones(len(d)) if c in ("const", "Constant", "(Intercept)") else d[c].astype(float).to_numpy() for c in names])
    Y = d[y].astype(float).to_numpy()
    e = Y - X @ b
    n, k = X.shape
    ssr, tss = float(e @ e), float(((Y - Y.mean()) ** 2).sum())
    r2 = 1 - ssr / tss
    left = [["R-squared", f(r2, 6)], ["Adjusted R-squared", f(1 - (1 - r2) * (n - 1) / (n - k), 6)],
            ["S.E. of regression", f(math.sqrt(ssr / (n - k)), 6)], ["Sum squared resid", f(ssr, 6)]]
    right = [["Included observations", n], ["Estimated coefficients", k], ["Mean dependent var", f(float(Y.mean()), 6)],
             ["S.D. dependent var", f(float(Y.std(ddof=1)), 6)]]
    tsdata = spec.get("time") and not spec.get("unit")
    if tsdata:
        de = np.diff(e)
        left.append(["Durbin-Watson stat", f(float(de @ de) / ssr, 6)])
    head = table("Estimation summary", ["Item", "Value"], [["Method", model.get("name", "")], ["Dependent variable", y],
                                                         ["Statistics refer to", t["title"]]])
    blocks = [head, table("Estimation statistics", ["Statistic", "Value", "Statistic", "Value"], _pair(left, right),
                          "Residuals e = y - Xb use the observed regressors (for instrumental-variable estimators this is the "
                          "structural residual, so R-squared can be low or negative and has no goodness-of-fit meaning).")]
    if tsdata:
        c = correlogram(e)
        if c:
            blocks.append(c)
    return blocks


def evt_output(result, model, spec, df):
    if model.get("id") != "evt":
        return None
    t = next((t for t in result["tables"] if t["title"].startswith("Generalised Pareto fit")), None)
    if t is None:
        return None
    rows = {str(r[0]): r[1] for r in t["rows"]}
    llf, nu = rows.get("Log-likelihood"), rows.get("Exceedances")
    if not isinstance(llf, (int, float)) or not isinstance(nu, (int, float)):
        return None
    return stats_block("Generalised Pareto distribution, maximum likelihood (peaks over threshold)", None,
                       [["Log likelihood", f(llf, 4)], ["Shape xi", rows.get("Shape xi")], ["Scale sigma", rows.get("Scale sigma")], ["Threshold u", rows.get("Threshold u")]],
                       [["Exceedances (observations used)", int(nu)], ["Estimated parameters", 2]] + ic(llf, nu, 2))


def add_other_output(result, model, spec, df):
    offered = take_offer()
    if result.get("estimation_output"):
        return
    if offered:
        result["estimation_output"] = offered
        return
    for fn in (ml_output, linear_output, evt_output):
        try:
            out = fn(result, model, spec, df)
        except Exception:
            out = None
        if out:
            result["estimation_output"] = out
            return


# ---------------------------------------------------------------------------------------------------------------
# Helpers the estimators call directly with their own exact quantities
def stats_block(method, dep=None, left=(), right=(), note=None, extra_head=()):
    head = table("Estimation summary", ["Item", "Value"], [["Method", method]] + ([["Dependent variable", dep]] if dep else []) + [list(r) for r in extra_head])
    return [head, table("Estimation statistics", ["Statistic", "Value", "Statistic", "Value"], _pair([list(r) for r in left], [list(r) for r in right]), note)]


def ic(llf, n, k):
    return _ic_rows(float(llf), float(n), int(k))


def group_rows(codes):
    Ti = np.bincount(np.asarray(codes, int))
    Ti = Ti[Ti > 0]
    return [["Number of groups", int(len(Ti))], ["Obs per group: min", int(Ti.min())], ["Obs per group: avg", f(float(Ti.mean()), 1)],
            ["Obs per group: max", int(Ti.max())]]


def wald_rows(b, V, label="Wald chi2"):
    b = np.asarray(b, float); V = np.asarray(V, float)
    W = float(b @ np.linalg.pinv(V) @ b)
    k = len(b)
    report_test(name="Joint significance of the coefficients (Wald)", h0="all coefficients tested are zero", h1="at least one is non-zero",
                aux=None, main=0, covers=None, extra=[],
                rows=[{"label": f"{label}({k})", "stat": W, "dist": "chi2", "df": k, "p": float(stats.chi2.sf(W, k)),
                       "crit": [float(stats.chi2.ppf(1 - a, k)) for a in (0.10, 0.05, 0.01)]}])
    return [[f"{label}({k})", f(W, 4)], ["Prob > chi2", f(float(stats.chi2.sf(W, k)), 6)]]


def resid_rows(y, e, k, ts=False):
    y = np.asarray(y, float); e = np.asarray(e, float)
    n = len(e)
    ssr, tss = float(e @ e), float(((y - y.mean()) ** 2).sum())
    llf = -n / 2 * (1 + math.log(2 * math.pi) + math.log(ssr / n))
    left = [["R-squared", f(1 - ssr / tss, 6)], ["Adjusted R-squared", f(1 - (ssr / (n - k)) / (tss / (n - 1)), 6)],
            ["S.E. of regression", f(math.sqrt(ssr / (n - k)), 6)], ["Sum squared resid", f(ssr, 6)], ["Log likelihood (Gaussian)", f(llf, 4)]]
    if ts:
        left.append(["Durbin-Watson stat", f(float(np.sum(np.diff(e) ** 2)) / ssr, 6)])
    right = [["Included observations", n], ["Estimated coefficients", k], ["Mean dependent var", f(float(y.mean()), 6)],
             ["S.D. dependent var", f(float(y.std(ddof=1)), 6)]] + _ic_rows(llf, n, k)
    return left, right


# ---------------------------------------------------------------------------------------------------------------
# Estimators can offer a statistics block computed from their own internals; it is used when nothing better exists.
import contextvars as _cv
_OFFER = _cv.ContextVar("oes_offer", default=None)


def offer(blocks):
    _OFFER.set(blocks)


def take_offer():
    b = _OFFER.get()
    _OFFER.set(None)
    return b


def var_equation_block(names, Yl, Xl, Bm, Sm, method):
    """Equation statistics of a VAR at given coefficients (posterior means for Bayesian VARs)."""
    E = Yl - Xl @ Bm
    T, k = Xl.shape
    rows = []
    for i, v in enumerate(names):
        e = E[:, i]; y = Yl[:, i]; ssr = float(e @ e); tss = float(((y - y.mean()) ** 2).sum())
        rows.append([v, f(1 - ssr / tss, 6), f(1 - (ssr / (T - k)) / (tss / (T - 1)), 6), f(ssr, 6), f(math.sqrt(ssr / (T - k)), 6),
                     f(float(y.mean()), 6), f(float(y.std(ddof=1)), 6)])
    S_ml = E.T @ E / T
    sign, logdet = np.linalg.slogdet(S_ml)
    head = table("Estimation summary", ["Item", "Value"], [["Method", method], ["Included observations", T], ["Coefficients per equation", k],
                                                         ["Equations", len(names)]])
    eq = table("Equation statistics (at the posterior mean)", ["Equation", "R-squared", "Adj. R-squared", "Sum sq. resids", "S.E. equation",
                                                              "Mean dependent", "S.D. dependent"], rows,
               "Fit of each equation evaluated at the posterior mean of the coefficients.")
    srows = [["Determinant resid covariance (at posterior mean)", f(float(np.exp(logdet)), 10)], ["Log determinant", f(float(logdet), 6)]]
    if Sm is not None:
        srows.append(["Determinant of the posterior-mean Sigma", f(float(np.linalg.det(np.asarray(Sm, float))), 10)])
    sysr = table("System statistics", ["Statistic", "Value"], srows)
    return [head, eq, sysr]
