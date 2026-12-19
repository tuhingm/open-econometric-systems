"""Full paper chains for the time-series estimators and the standalone time-series tests.

Each entry uses the shared wrapper in wf_upgrade: the model's own tables are labelled by step, pre-tests are added
where the model had none, diagnostics are added where it had none (rebuilt from the data and the model's own
estimates), and a robustness table re-runs the model with one change per row. For a test, the chain is the one a
paper reports around a test: the data and its properties, the choice of lags or bandwidth, the test, checks of the
test regression, and the test under other choices and samples."""
import numpy as np
import pandas as pd

from . import diagnostics as D
from .core import f, table, test_row, tests_table
from .wf_upgrade import (_as_list, _combine, _num_series, _stability_rows, _strip, _sum_key, alt, break_split, coint_diag, halves,
                         irf_vals, lags_pm, summary_val, table_val, ts_pretests)


# ---------- helpers ----------

def _ols(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return b, y - X @ b


def resid_diag(e, names, title, X=None, note=None):
    """Ljung-Box, Jarque-Bera and ARCH on residuals, with RESET, Breusch-Pagan and CUSUM when the regressors are given."""
    e = np.asarray(e, float)
    E = e[:, None] if e.ndim == 1 else e
    tab = D.resid_tests(E, names, title=title)
    if X is not None and E.shape[1] == 1 and X.shape[1] > 1:
        from statsmodels.stats.diagnostic import het_breuschpagan
        try:
            bp = het_breuschpagan(E[:, 0], X)
            tab["rows"].append(test_row("Breusch-Pagan", bp[0], bp[1], "H0: homoskedastic errors"))
        except Exception:
            pass
        try:
            tab["rows"].append(_stability_rows(E[:, 0], X, "coefficients"))
        except Exception:
            pass
    if note:
        tab["note"] = ((tab.get("note") or "") + " " + note).strip()
    return tab


def reset_test(y, X, power=3):
    from scipy import stats
    b, e = _ols(y, X)
    fit = X @ b
    Z = np.column_stack([X] + [fit ** k for k in range(2, power + 1)])
    _, e1 = _ols(y, Z)
    q, n, k = power - 1, len(y), Z.shape[1]
    F = ((e @ e - e1 @ e1) / q) / (e1 @ e1 / (n - k))
    return test_row(f"Ramsey RESET (powers 2 to {power})", F, stats.f.sf(F, q, n - k), "H0: the functional form is adequate")


def var_resid(df, spec, names, p, diff=False):
    from statsmodels.tsa.api import VAR
    d = _num_series(df, spec, names)
    Y = d.to_numpy(float)
    if diff:
        Y = np.diff(Y, axis=0)
    res = VAR(Y).fit(p)
    roots = np.abs(res.roots) if p > 0 else np.array([np.inf])
    return res.resid, (float(np.min(roots)) if len(roots) else None)


def _var_diag(df, spec, names, p, diff=False, title="Residual diagnostics of the reduced-form VAR"):
    e, rmin = var_resid(df, spec, names, max(int(p), 1), diff)
    tab = D.resid_tests(e, names, title=title)
    if rmin is not None:
        tab["rows"].append(test_row("Stability: smallest modulus of the roots of the VAR polynomial", rmin, None,
                                    "Above 1 means the VAR is stable (all companion eigenvalues inside the unit circle)"))
    return [tab]


def _series(df, spec, col):
    d = _num_series(df, spec, [col])
    return d[col].to_numpy(float)


def _first_table(r, prefix):
    for t in r.get("tables", []):
        if _strip(t["title"]).startswith(prefix):
            return t
    return None


def _coef(prefix, names_fn, col=1, label=None):
    def key(r, s):
        return [((label or "Coefficient") + f": {n}", table_val(r, prefix, n, col)) for n in names_fn(s)]
    return key


def _xs(s):
    return _as_list(s.get("x"))


def _pre_y(df, s):
    return ts_pretests(df, s, [s["y"]])


def _pre_yx(df, s):
    return ts_pretests(df, s, [s["y"]] + _xs(s))


def _pre_vars(key):
    return lambda df, s: ts_pretests(df, s, _as_list(s.get(key)))


def _nw_cov(X, e, L):
    """Newey-West covariance of OLS coefficients with Bartlett weights and L lags."""
    U = X * e[:, None]
    S = U.T @ U
    for j in range(1, L + 1):
        G = U[j:].T @ U[:-j]
        S += (1 - j / (L + 1)) * (G + G.T)
    XtXi = np.linalg.inv(X.T @ X)
    return XtXi @ S @ XtXi


# ---------- diagnostics built from the data and the model's estimates ----------

def ols_diag(df, s, base):
    return []                                                    # OLS reports its own specification and diagnostic tests


def vecm_diag(df, s, base):
    from statsmodels.tsa.vector_ar.vecm import VECM
    names = _as_list(s["vars"])
    d = _num_series(df, s, names)
    k = int(summary_val(base, "Lags in differences") or 1)
    r = int(summary_val(base, "Cointegration rank") or 1)
    det = summary_val(base, "Deterministic") or s.get("deterministic") or "ci"
    res = VECM(d.to_numpy(float), k_ar_diff=k, coint_rank=r, deterministic=det).fit()
    tab = D.resid_tests(res.resid, names, title="Residual diagnostics of the VECM")
    try:
        from .wf_core import companion
        A = res.var_rep
        ev = np.abs(np.linalg.eigvals(companion(np.asarray(A))))
        unit = int(np.sum(np.isclose(ev, 1, atol=1e-6)))
        tab["rows"].append(test_row("Largest root that is not a unit root", float(np.max(ev[~np.isclose(ev, 1, atol=1e-6)])) if np.any(~np.isclose(ev, 1, atol=1e-6)) else None, None,
                                    f"Below 1 means the system is stable apart from the {len(names) - r} unit root(s) the rank implies ({unit} found)"))
    except Exception:
        pass
    return [tab]


def svar_diag(df, s, base):
    names = _as_list(s["vars"])
    p = int(summary_val(base, "Lags") or s.get("lags") or 2)
    return _var_diag(df, s, names, p, diff=s.get("transform") == "diff")


def var_extra_diag(df, s, base):
    return []


def lp_diag(df, s, base):
    """Is the shock predictable from lags of the outcome, the shock and the controls? A predictable shock is not a shock."""
    from scipy import stats
    y, sh = s["y"], s["shock"]
    ctrl = _as_list(s.get("controls")) + _as_list(s.get("contemp"))
    p = int(s.get("lags") or 4)
    d = _num_series(df, s, list(dict.fromkeys([y, sh] + ctrl)))
    cols = [y, sh] + ctrl
    A = d[cols].to_numpy(float)
    T = len(A)
    rows = np.arange(p, T)
    L = np.column_stack([A[rows - j, i] for j in range(1, p + 1) for i in range(len(cols))])
    X = np.column_stack([np.ones(len(rows)), L])
    Y = A[rows, 1]
    _, e1 = _ols(Y, X)
    _, e0 = _ols(Y, np.ones((len(rows), 1)))
    q, n, k = L.shape[1], len(rows), X.shape[1]
    F = ((e0 @ e0 - e1 @ e1) / q) / (e1 @ e1 / (n - k))
    lb = D.resid_tests(e1[:, None], [sh], title="x")["rows"]
    rows_out = [test_row(f"Predictability of {sh} from {p} lags of the system (F)", F, stats.f.sf(F, q, n - k),
                         "H0: the shock is not predictable. A rejection means the shock is partly anticipated, so control for its lags (the LP does) or use an instrument."),
                ] + [r for r in lb if r[0].startswith("Ljung-Box")]
    for r in rows_out[1:]:
        r[0] = r[0].replace("Ljung-Box", "Ljung-Box, shock innovation")
    return [tests_table(rows_out, "Shock diagnostics", "Local projection residuals are serially correlated by construction at h > 0, which the HAC standard errors handle; the check that matters is whether the shock is a surprise.")]


def ardl_order_resid(df, s, p, q, xs):
    y = s["y"]
    d = _num_series(df, s, [y] + xs)
    Y = d[y].to_numpy(float)
    Xs = d[xs].to_numpy(float)
    m = max(p, q)
    rows = np.arange(m, len(Y))
    X = np.column_stack([np.ones(len(rows))] + [Y[rows - j] for j in range(1, p + 1)] + [Xs[rows - j, i] for i in range(len(xs)) for j in range(0, q + 1)])
    return Y[rows], X


def qardl_diag(df, s, base):
    order = str(summary_val(base, "ARDL order") or "(1, 1)").strip("()").split(",")
    p, q = int(order[0]), int(order[1])
    Y, X = ardl_order_resid(df, s, p, q, _xs(s))
    _, e = _ols(Y, X)
    tab = resid_diag(e, [s["y"]], "Residual diagnostics of the conditional-mean ARDL", X,
                     f"OLS ARDL{tuple([p, q])} with the same lags as the quantile model; the quantile regressions do not assume normal or homoskedastic errors, so non-normality and heteroskedasticity here are a reason to look at quantiles, not a failure.")
    tab["rows"].append(reset_test(Y, X))
    return [tab]


def quantile_diag(df, s, base):
    y, xs = s["y"], _xs(s)
    d = _num_series(df, s, [y] + xs)
    Y, X = d[y].to_numpy(float), np.column_stack([np.ones(len(d)), d[xs].to_numpy(float)])
    _, e = _ols(Y, X)
    tab = resid_diag(e, [y], "Diagnostics of the conditional-mean (OLS) regression", X,
                     "Heteroskedasticity and non-normality are what make quantile effects differ from the mean effect.")
    tab["rows"].append(reset_test(Y, X))
    return [tab]


def tvp_diag(df, s, base):
    y, xs = s["y"], _xs(s)
    d = _num_series(df, s, [y] + xs)
    Y = d[y].to_numpy(float)
    X = np.column_stack([np.ones(len(d)), d[xs].to_numpy(float)])
    B = []
    for nm in ["const"] + xs:
        c = next((c for c in base.get("charts", []) if c["title"] == f"Smoothed coefficient: {nm}"), None)
        if c is None:
            return []
        B.append(np.asarray([np.nan if v is None else v for v in c["series"][0]["y"]], float))
    B = np.column_stack(B)
    if len(B) != len(Y):
        return []
    e = Y - np.sum(X * B, axis=1)
    return [resid_diag(e, [y], "Residual diagnostics at the smoothed coefficient paths", None,
                       "Residuals evaluated at the smoothed (two-sided) paths, so they are smaller than one-step forecast errors.")]


def uc_diag(df, s, base):
    from .ts_extra import _uc_fit
    y = s["y"]
    x = _series(df, s, y)
    if (s.get("log") or "no") == "yes":
        x = 100 * np.log(x)
    _, r = _uc_fit(x, s.get("trend") or "smooth trend", (s.get("cycle") or "yes") == "yes", int(s.get("ppy") or 4),
                   (int(s.get("pmin") or 6), int(s.get("pmax") or 40)))
    e = np.asarray(r.standardized_forecasts_error[0], float)
    e = e[np.isfinite(e)][int(r.loglikelihood_burn) + 2:]
    return [resid_diag(e, [y], "Diagnostics of the one-step prediction errors (standardised)", None,
                       "The Kalman filter's standardised prediction errors should be white noise if the components are specified well.")]


def factors_diag(df, s, base):
    return []


def adf_resid(x, maxlag, ic):
    from statsmodels.tsa.stattools import adfuller
    out = adfuller(x, maxlag=maxlag, autolag=ic.upper() if ic else "AIC", regression="c", regresults=True)
    res = out[-1].resols
    return res.resid, res.model.exog, out[2]


def unitroot_diag(df, s, base):
    x = _series(df, s, s["y"])
    e, X, lag = adf_resid(x, int(s.get("maxlag") or 8), s.get("ic") or "bic")
    tab = resid_diag(e, ["ADF regression"], "Diagnostics of the ADF test regression (level, constant)", None,
                     f"Lags chosen: {lag}. Serial correlation left in the test regression biases the ADF test; heteroskedasticity matters less, and Phillips-Perron is robust to it.")
    return [tab]


def bubble_diag(df, s, base):
    x = _series(df, s, s["y"])
    if (s.get("log") or "no") == "yes":
        x = np.log(x)
    e, X, lag = adf_resid(x, 4, "bic")
    return [resid_diag(e, ["ADF regression"], "Diagnostics of the full-sample ADF regression", None,
                       f"Lags chosen by BIC: {lag}. Strong heteroskedasticity can produce false explosive episodes in the right-tailed tests (Harvey et al. 2016); a wild bootstrap of the critical values is the remedy.")]


def bp_diag(df, s, base):
    y, xs = s["y"], _xs(s)
    from .core import time_order
    tcol = s.get("time")
    d0 = time_order(df, tcol) if tcol and tcol in df else df
    num = d0[[y] + xs].apply(pd.to_numeric, errors="coerce")
    keep = num.notna().all(axis=1).to_numpy()
    d = num[keep].reset_index(drop=True)
    labels = [str(v) for v in (d0[tcol][keep] if tcol and tcol in d0 else range(len(d)))]
    dates = []
    t = _first_table(base, "Estimated break dates")
    if t:
        for rw in t["rows"]:
            for v in rw[1:]:
                if str(v) in labels:
                    dates.append(labels.index(str(v)))
                    break
    Y = d[y].to_numpy(float)
    Xb = np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in xs])
    seg = np.searchsorted(sorted(dates), np.arange(len(Y)), side="right")
    e = np.zeros(len(Y))
    for g in np.unique(seg):
        m = seg == g
        b, ee = _ols(Y[m], Xb[m])
        e[m] = ee
    return [resid_diag(e, [y], "Residual diagnostics of the model with the selected breaks", None,
                       f"Residuals with regime-specific coefficients at the {len(dates)} estimated break date(s). Bai and Perron allow serial correlation and heteroskedasticity through HAC standard errors.")]


def granger_diag(df, s, base):
    names = _as_list(s["x"])
    p = int(summary_val(base, "Lags tested (p)") or 2) + int(summary_val(base, "Extra lags (dmax)") or 1)
    return _var_diag(df, s, names, p, title="Residual diagnostics of the augmented VAR (levels)")


def connect_diag(df, s, base):
    names = _as_list(s["x"])
    p = int(summary_val(base, "VAR lags (BIC)") or 1)
    return _var_diag(df, s, names, p)


def fourier_coint_diag(df, s, base):
    return coint_diag(df, s, base)


def seasonal_diag(df, s, base):
    from statsmodels.tsa.seasonal import STL
    x = _series(df, s, s["y"])
    mult = (s.get("mode") or "additive") == "multiplicative"
    z = np.log(x) if mult and (x > 0).all() else x
    sw = int(s.get("swindow") or 7)
    r = STL(z, period=int(s.get("period") or 12), seasonal=sw if sw % 2 else sw + 1, robust=(s.get("robust") or "yes") == "yes").fit()
    return [resid_diag(np.asarray(r.resid), ["remainder"], "Diagnostics of the STL remainder", None,
                       "Seasonality left in the remainder shows up as autocorrelation at the seasonal lag; a robust fit down-weights outliers, which can make the remainder non-normal.")]


def spectral_diag(df, s, base):
    """Fisher's g test for a hidden periodic component, on the detrended series."""
    from scipy import signal
    x = _series(df, s, s["y"])
    x = signal.detrend(x) if (s.get("detrend") or "linear") == "linear" else x - x.mean()
    n = len(x)
    I = np.abs(np.fft.rfft(x)) ** 2
    I = I[1:(n - 1) // 2 + 1]
    m = len(I)
    g = float(I.max() / I.sum())
    p = float(min(1.0, m * (1 - g) ** (m - 1)))                 # first term of Fisher's exact series, accurate in the upper tail
    from statsmodels.stats.diagnostic import acorr_ljungbox
    lb = acorr_ljungbox(x, lags=[min(20, n // 5)], return_df=True)
    rows = [test_row("Fisher's g test (largest periodogram ordinate)", g, max(p, 0.0), "H0: no hidden periodic component (white noise)"),
            test_row("Ljung-Box on the detrended series", float(lb["lb_stat"].iloc[0]), float(lb["lb_pvalue"].iloc[0]), "H0: no autocorrelation, i.e. a flat spectrum")]
    return [tests_table(rows, "Is there a cycle to find?", "If neither test rejects, the spectral peaks are not distinguishable from noise.")]


def wavelet_diag(df, s, base):
    """The significance of wavelet coherence is judged against AR(1) red noise: check that AR(1) describes each series."""
    rows = []
    for v in (s["x"], s["y"]):
        x = _series(df, s, v)
        x = x - x.mean()
        rho = float(x[1:] @ x[:-1] / (x[:-1] @ x[:-1]))
        e = x[1:] - rho * x[:-1]
        from statsmodels.stats.diagnostic import acorr_ljungbox
        lb = acorr_ljungbox(e, lags=[10], return_df=True)
        rows.append(test_row(f"AR(1) coefficient, {v}", rho, None, "Persistence used for the red-noise null"))
        rows.append(test_row(f"Ljung-Box on AR(1) residuals, {v}", float(lb["lb_stat"].iloc[0]), float(lb["lb_pvalue"].iloc[0]),
                             "H0: AR(1) is adequate. A rejection means the red-noise null is too simple and significance is overstated."))
    return [tests_table(rows, "Adequacy of the red-noise null")]


def longmemory_diag(df, s, base):
    return []


def forecast_diag(df, s, base):
    """Mincer-Zarnowitz efficiency regressions and error autocorrelation for each forecast."""
    from scipy import stats
    from statsmodels.stats.diagnostic import acorr_ljungbox
    c = next((c for c in base.get("charts", []) if c["title"].endswith("actual and forecasts")), None)
    if c is None:
        return []
    act = np.asarray([np.nan if v is None else v for v in c["series"][0]["y"]], float)
    rows = []
    h = int(s.get("h") or 1)
    for sr in c["series"][1:]:
        fc = np.asarray([np.nan if v is None else v for v in sr["y"]], float)
        m = np.isfinite(act) & np.isfinite(fc)
        if m.sum() < 10:
            continue
        X = np.column_stack([np.ones(m.sum()), fc[m]])
        b, e = _ols(act[m], X)
        n = m.sum()
        V = _nw_cov(X, e, max(h - 1, int(4 * (n / 100) ** (2 / 9))))
        dvec = b - np.array([0.0, 1.0])
        W = float(dvec @ np.linalg.pinv(V) @ dvec)
        err = act[m] - fc[m]
        lb = acorr_ljungbox(err, lags=[max(h, 4)], return_df=True)
        rows.append([sr["name"], f(b[0], 3), f(b[1], 3), f(W, 3), f(float(stats.chi2.sf(W, 2)), 4), f(float(lb["lb_pvalue"].iloc[0]), 4)])
    return [table("Forecast efficiency (Mincer-Zarnowitz) and error autocorrelation",
                  ["Forecast", "Intercept a", "Slope b", "Wald (a = 0, b = 1)", "p-value", f"Ljung-Box p, errors"], rows,
                  f"actual = a + b forecast + error. An efficient forecast has a = 0 and b = 1 (HAC covariance). For h = {h}, errors should not be autocorrelated beyond lag {h - 1}.")]


# ---------- robustness keys and variants ----------

def _bounds_key(r, s):
    out = [("Model", summary_val(r, "Model")), ("Bounds F", summary_val(r, "Bounds F")), ("Speed of adjustment", summary_val(r, "Speed of adjustment"))]
    for n in _xs(s)[:3]:
        out.append((f"Long run: {n}", table_val(r, "Long-run coefficients", n, 1)))
    return out


def _nardl_key(r, s):
    out = [("Model", summary_val(r, "Model")), ("Bounds F", summary_val(r, "Bounds F")), ("Speed of adjustment", summary_val(r, "Speed of adjustment"))]
    t = _first_table(r, "Long-run coefficients")
    if t:
        for rw in t["rows"][:4]:
            out.append((f"Long run: {rw[0]}", rw[1]))
    t = _first_table(r, "Asymmetry")
    if t:
        for rw in t["rows"][:2]:
            out.append((f"{rw[0]}: p", rw[2] if len(rw) > 2 else None))
    return out


def _lp_key(r, s):
    out = [("Peak response", summary_val(r, "Peak response")), ("Peak horizon", summary_val(r, "Peak horizon"))]
    t = _first_table(r, "Impulse response by horizon")
    if t:
        for h in (0, 4, 12):
            rw = next((rw for rw in t["rows"] if str(rw[0]) == str(h)), None)
            out.append((f"Response, h = {h}", rw[1] if rw else None))
    return out


def _quantile_key(r, s):
    t = _first_table(r, "Quantile regression coefficients")
    out = []
    if t:
        x0 = _xs(s)[0]
        for rw in t["rows"]:
            if str(rw[0]) == x0 and float(rw[1]) in (0.05, 0.5, 0.95):
                out.append((f"{x0}, quantile {rw[1]}", rw[2]))
    return out


def _vecm_key(r, s):
    out = [("Cointegration rank", summary_val(r, "Cointegration rank")), ("Lags in differences", summary_val(r, "Lags in differences"))]
    t = _first_table(r, "Cointegrating vector 1")
    if t:
        for rw in t["rows"][1:3]:
            out.append((f"beta: {rw[0]}", rw[1]))
    t = _first_table(r, "Adjustment coefficients")
    if t:
        for rw in t["rows"][:2]:
            out.append((f"alpha: {rw[0]}", rw[1]))
    return out


def _svar_key(r, s):
    v = _as_list(s["vars"])
    out = []
    for c in r.get("charts", []):
        if c["title"].startswith(f"Response of {v[-1]} to"):
            y = c["series"][0]["y"]
            for h in (0, 4, 12):
                out.append((f"{v[-1]} response, h = {h}", y[h] if h < len(y) else None))
            break
    return out


def _var_key(r, s):
    out = [("Lags", summary_val(r, "Lags")), ("Stable", summary_val(r, "Stable"))]
    t = _first_table(r, "Granger causality")
    if t:
        for rw in t["rows"][:2]:
            out.append((f"{rw[0]}: p", rw[2] if len(rw) > 2 else None))
    return out


def _ur_key(r, s):
    return [("ADF p (level, constant)", summary_val(r, "ADF p-value (level, constant)")), ("KPSS p (level)", summary_val(r, "KPSS p-value (level)")),
            ("Conclusion", summary_val(r, "Conclusion"))]


def _bp_key(r, s):
    out = [("Breaks selected", summary_val(r, "Breaks selected"))]
    t = _first_table(r, "Estimated break dates")
    if t:
        out.append(("Break dates", ", ".join(str(rw[1]) for rw in t["rows"])))
    return out


def _granger_key(r, s):
    t = _first_table(r, "Toda-Yamamoto")
    out = [("Lags tested", summary_val(r, "Lags tested (p)"))]
    if t:
        for rw in t["rows"][:6]:
            out.append((f"{rw[0]}: p", rw[3] if len(rw) > 3 else None))
    return out


VAR_KEY = {"var": _var_key}
ADD_ONLY = True                                                  # the owner's rule for these models: keep their tables, add the missing steps

CONFIG = {
    # ---- time-series estimators ----
    "ols": dict(pre=_pre_yx, variants=lambda df, s: [alt(df, s, "Newey-West (HAC) errors", cov="HAC") if s.get("cov") != "HAC" else alt(df, s, "Robust (HC1) errors", cov="HC1")]
                + [alt(df, s, f"Without {x}", x=[v for v in _xs(s) if v != x]) for x in _xs(s)][:3] + halves(df, s),
                key=lambda r, s: _coef("Coefficient estimates", _xs)(r, s) + [(f"p-value: {x}", table_val(r, "Coefficient estimates", x, 4)) for x in _xs(s)[:2]],
                note="Coefficients (and p-values of the first two regressors) under other standard errors, with one regressor left out and on halves of the sample."),
    "ardl": dict(pre=_pre_yx, variants=lambda df, s: [alt(df, s, "Lags by BIC" if (s.get("ic") or "aic") == "aic" else "Lags by AIC", ic="bic" if (s.get("ic") or "aic") == "aic" else "aic"),
                                                       alt(df, s, "Shorter maximum lag (2)", max_lag=2, max_order=2),
                                                       alt(df, s, "Case 5 (unrestricted trend)" if str(s.get("case", "3")) == "3" else "Case 3", case="5" if str(s.get("case", "3")) == "3" else "3")] + halves(df, s),
                 key=_bounds_key, note="Bounds F, speed of adjustment and long-run coefficients. Critical values (case 3, k regressors) are about 3.8 for I(1) at 5%."),
    "nardl": dict(pre=lambda df, s: ts_pretests(df, s, [s["y"]] + _xs(s) + _as_list(s.get("controls"))),
                  variants=lambda df, s: [alt(df, s, "Lags by BIC" if (s.get("ic") or "aic") == "aic" else "Lags by AIC", ic="bic" if (s.get("ic") or "aic") == "aic" else "aic"),
                                          alt(df, s, "Shorter maximum lag (3)", max_lag=3, max_order=3)] + halves(df, s),
                  key=_nardl_key, note="Bounds F, speed of adjustment, long-run positive and negative effects and the asymmetry tests."),
    "var": dict(pre=_pre_vars("vars"), variants=lambda df, s: [alt(df, s, "Lags by BIC" if (s.get("ic") or "aic") == "aic" else "Lags by AIC", ic="bic" if (s.get("ic") or "aic") == "aic" else "aic"),
                                                              alt(df, s, "Fixed 2 lags", lags=2), alt(df, s, "Fixed 8 lags", lags=8)] + halves(df, s),
                key=_var_key, note="Lag order, stability and the Granger causality p-values."),
    "vecm": dict(pre=_pre_vars("vars"), diag=vecm_diag, rules=[(r"johansen trace test", 2)],
                 variants=lambda df, s, b: [alt(df, s, f"{int(summary_val(b, 'Lags in differences') or 2) - 1} lags in differences", lags=max(int(summary_val(b, "Lags in differences") or 2) - 1, 1)),
                                            alt(df, s, f"{int(summary_val(b, 'Lags in differences') or 2) + 1} lags in differences", lags=int(summary_val(b, "Lags in differences") or 2) + 1),
                                            alt(df, s, "Constant outside the cointegrating space", deterministic="co") if s.get("deterministic", "ci") != "co" else alt(df, s, "Constant inside", deterministic="ci")] + halves(df, s),
                 key=_vecm_key, note="Cointegration rank, the normalised cointegrating vector and the adjustment coefficients."),
    "svar": dict(pre=_pre_vars("vars"), diag=svar_diag,
                 variants=lambda df, s: lags_pm(df, s, "lags", int(s.get("lags") or 4))
                 + ([alt(df, s, "Recursive (Cholesky) identification", identification="cholesky")] if s.get("identification") != "cholesky" else [])
                 + [(l, d, dict(s, boot=min(int(s.get("boot") or 200), 100))) for l, d, _ in halves(df, s)],
                 key=_svar_key, note="Response of the last variable to the identified shock at horizons 0, 4 and 12."),
    "lp": dict(pre=lambda df, s: ts_pretests(df, s, [s["y"], s["shock"]] + _as_list(s.get("controls"))), diag=lp_diag,
               variants=lambda df, s: lags_pm(df, s, "lags", int(s.get("lags") or 4), 2)
               + ([alt(df, s, "Without contemporaneous controls", contemp=[])] if s.get("contemp") else []) + halves(df, s),
               key=_lp_key, note="Peak response and the response at horizons 0, 4 and 12."),
    "quantile": dict(pre=_pre_yx, diag=quantile_diag, variants=lambda df, s: [alt(df, dict(s, boot=50), "Block length 4", block=4), alt(df, dict(s, boot=50), "Block length 12", block=12)]
                     + [alt(df, dict(s, boot=50), f"Without {x}", x=[v for v in _xs(s) if v != x]) for x in _xs(s)[1:3]] + [(l, d, dict(s, boot=50)) for l, d, _ in halves(df, s)],
                     key=_quantile_key, note="Coefficients on the first regressor at the lower, middle and upper quantiles. Variants use 50 bootstrap replications, which affects only the standard errors."),
    "qardl": dict(pre=_pre_yx, diag=qardl_diag, variants=lambda df, s, b: [alt(df, dict(s, boot=50), "1 lag of y", p=1), alt(df, dict(s, boot=50), "2 lags of y", p=2)] + [(l, d, dict(s, boot=50)) for l, d, _ in halves(df, s)],
                  key=lambda r, s: [(x["label"], x["value"]) for x in r["summary"] if x["label"] != "Observations"],
                  note="ARDL order, the speed of adjustment and the long-run coefficient at the median."),
    "qq": dict(pre=_pre_yx, rules=[(r"^check:", 4)], variants=lambda df, s: [alt(df, s, "Bandwidth 0.03", bandwidth=0.03), alt(df, s, "Bandwidth 0.10", bandwidth=0.10),
                                                   alt(df, s, "Without y(t-1)", lag_y="no")] + halves(df, s),
               key=_sum_key(["Slope, low y and low x", "Slope, high y and high x"]), note="Quantile-on-quantile slopes in the two tails."),
    "tvp_regression": dict(pre=_pre_yx, diag=tvp_diag, variants=lambda df, s: [alt(df, s, f"Without {x}", x=[v for v in _xs(s) if v != x]) for x in _xs(s)][:2] + halves(df, s),
                           key=lambda r, s: [("AIC (TVP)", summary_val(r, "AIC (TVP)")), ("AIC (constant)", summary_val(r, "AIC (constant)"))]
                           + [(f"{rw[0]}: TVP last period", rw[5]) for t in r["tables"] if _strip(t["title"]).startswith("Coefficients") for rw in t["rows"][1:3]],
                           note="Whether time variation is preferred (lower AIC) and where the coefficients end."),
    "unobserved": dict(pre=_pre_y, diag=uc_diag,
                       variants=lambda df, s: [alt(df, s, "Local linear trend", trend="local linear trend") if s.get("trend") != "local linear trend" else alt(df, s, "Smooth trend", trend="smooth trend"),
                                               alt(df, s, "100 x log of the series", log="yes") if (s.get("log") or "no") == "no" else alt(df, s, "Series in levels", log="no")] + halves(df, s),
                       key=_sum_key(["Cycle period (years)", "Cycle damping", "AIC"]), note="The length and persistence of the estimated cycle."),
    "factors": dict(pre=lambda df, s: [ts_pretests(df, s, _xs(s))[0]],
                    rules=[(r"stability of the factor", 4)],
                    variants=lambda df, s: [alt(df, s, "Largest number of factors 4", kmax=4), alt(df, s, "Largest number of factors 10", kmax=10),
                                            alt(df, s, "One factor fixed", r=1), alt(df, s, "Two factors fixed", r=2)],
                    key=_sum_key(["Factors (IC_p2)", "Variance explained by the factors used (%)"]), note="The number of factors chosen and the variance they explain."),
    # ---- standalone tests ----
    "unitroot": dict(pre=lambda df, s: [ts_pretests(df, s, [s["y"]])[0]], diag=unitroot_diag,
                     rules=[(r"summary of the evidence|unit-root tests \(h0|stationarity test \(h0|zivot-andrews", 3)],
                     variants=lambda df, s: [alt(df, s, "Lags by AIC" if (s.get("ic") or "bic") == "bic" else "Lags by BIC", ic="aic" if (s.get("ic") or "bic") == "bic" else "bic"),
                                             alt(df, s, "Maximum lag 4", maxlag=4), alt(df, s, "Maximum lag 12", maxlag=12)] + halves(df, s),
                     key=_ur_key, note="The ADF and KPSS p-values and the overall conclusion under other lag choices and samples."),
    "bp": dict(pre=_pre_yx, diag=bp_diag, rules=[(r"tests of no break|sequential tests|information criteria by number", 3)],
               variants=lambda df, s: [alt(df, s, "Trimming 10%", trim="0.10"), alt(df, s, "Trimming 20%", trim="0.20", max_breaks=min(int(s.get("max_breaks") or 5), 3)),
                                       alt(df, s, "Sequential selection" if (s.get("select") or "bic") != "sequential" else "BIC selection", select="sequential" if (s.get("select") or "bic") != "sequential" else "bic"),
                                       alt(df, s, "At most 3 breaks", max_breaks=3)],
               key=_bp_key, note="The number and dates of the breaks under other trimming, selection rules and maximum numbers of breaks."),
    "granger_ty": dict(pre=_pre_vars("x"), diag=granger_diag, rules=[(r"p-values for other lag", 5), (r"lag selection", 2)],
                       variants=lambda df, s: [alt(df, s, "Two extra lags (dmax = 2)", dmax=2), alt(df, s, "Lags by BIC" if (s.get("ic") or "aic") == "aic" else "Lags by AIC", ic="bic" if (s.get("ic") or "aic") == "aic" else "aic")] + halves(df, s),
                       key=_granger_key, note="Toda-Yamamoto p-values for each direction."),
    "bubble": dict(pre=_pre_y, diag=bubble_diag,
                   variants=lambda df, s: [alt(df, s, "In logs" if (s.get("log") or "no") == "no" else "In levels", log="yes" if (s.get("log") or "no") == "no" else "no"),
                                           alt(df, s, "Shorter minimum window (5% of the sample)", min_window=max(int(0.05 * len(df)), 12)),
                                           alt(df, s, "Longer minimum window (20% of the sample)", min_window=int(0.2 * len(df)))] + halves(df, s),
                   key=_sum_key(["SADF", "GSADF", "GSADF 95% critical value", "Episodes"]), note="Right-tailed test statistics and the number of explosive episodes."),
    "longmemory": dict(pre=_pre_y, rules=[(r"does fractional differencing", 4), (r"autocorrelations", 1)],
                       variants=lambda df, s: [alt(df, s, "Bandwidth m = T^0.5", power=0.5), alt(df, s, "Bandwidth m = T^0.8", power=0.8)] + halves(df, s),
                       key=_sum_key(["GPH d", "Local Whittle d", "Bandwidth m"]), note="The fractional order under other bandwidths, transformations and samples."),
    "forecast_eval": dict(pre=_pre_y, diag=forecast_diag, rules=[(r"pairwise diebold|out-of-sample accuracy", 3)],
                          variants=lambda df, s: [alt(df, s, "Absolute loss", loss="absolute") if (s.get("loss") or "squared") == "squared" else alt(df, s, "Squared loss", loss="squared"),
                                                  alt(df, s, "Four-step-ahead forecasts", h=4) if int(s.get("h") or 1) == 1 else alt(df, s, "One-step-ahead forecasts", h=1),
                                                  alt(df, s, "Expanding window", window="") if s.get("window") else alt(df, s, "Rolling window of 60", window=60)],
                          key=lambda r, s: [("Lowest RMSE", summary_val(r, "Lowest RMSE")), ("Forecasts", summary_val(r, "Forecasts"))], note="Which forecast is most accurate under other losses, horizons and windows."),
    "seasonal": dict(pre=_pre_y, diag=seasonal_diag, rules=[(r"is the seasonal pattern stable", 5)],
                     variants=lambda df, s: [alt(df, s, "Seasonal window 5", swindow=5), alt(df, s, "Seasonal window 13", swindow=13),
                                             alt(df, s, "Additive" if (s.get("mode") or "additive") == "multiplicative" else "Multiplicative", mode="additive" if (s.get("mode") or "additive") == "multiplicative" else "multiplicative"),
                                             alt(df, s, "Non-robust fit", robust="no") if (s.get("robust") or "yes") == "yes" else alt(df, s, "Robust fit", robust="yes")] + halves(df, s),
                     key=_sum_key(["Seasonal strength", "Trend strength", "Seasonality test p-value"]), note="Seasonal and trend strength under other STL settings and samples."),
    "spectral": dict(pre=lambda df, s: ts_pretests(df, s, [s["y"]] + _as_list(s.get("x"))), diag=spectral_diag,
                     variants=lambda df, s: [alt(df, s, "Demeaned only", detrend="mean") if (s.get("detrend") or "linear") == "linear" else alt(df, s, "Linear detrending", detrend="linear"),
                                             alt(df, s, "Shorter segments (1/4 of the sample)", segment=max(len(df) // 4, 16))] + halves(df, s),
                     key=_sum_key(["Dominant period (years)", "Power in the business-cycle band (%)", "Average coherence in the business-cycle band"]),
                     note="The dominant cycle, the share of variance at business-cycle frequencies and the coherence."),
    "wavelet": dict(pre=lambda df, s: ts_pretests(df, s, [s["x"], s["y"]]), diag=wavelet_diag, rules=[(r"^overall", 3)],
                    variants=lambda df, s: [alt(df, s, "Shorter periods only (up to 64)", pmax=64), alt(df, s, "Longer periods only (from 32)", pmin=32)] + halves(df, s),
                    key=_sum_key(["Share significant", "Null share (mean)"]), note="The share of the time-frequency plane with significant coherence, against the share expected under the null."),
    "connectedness": dict(pre=_pre_vars("x"), diag=connect_diag, rules=[(r"total connectedness over time", 5)],
                          variants=lambda df, s: [alt(df, s, "Horizon 5", horizon=5), alt(df, s, "Horizon 20", horizon=20),
                                                  alt(df, s, "Reversed variable order", x=_as_list(s["x"])[::-1])] + halves(df, s),
                          key=_sum_key(["Total connectedness (%)", "Largest net transmitter"]),
                          note="Total connectedness and the largest net transmitter. The generalised decomposition does not depend on the order, so the reversed row is a check."),
    "fourier_coint": dict(pre=_pre_yx, diag=fourier_coint_diag, rules=[(r"are the fourier terms needed", 2)],
                          variants=lambda df, s: [alt(df, s, "Constant and trend", trend="ct") if (s.get("trend") or "c") == "c" else alt(df, s, "Constant only", trend="c"),
                                                  alt(df, s, "1 lead and lag", leads=1), alt(df, s, "3 leads and lags", leads=3), alt(df, s, "Largest frequency 2", kmax=2)] + halves(df, s),
                          key=_sum_key(["Frequency k", "Fourier Shin statistic", "5% critical value"]),
                          note="The Fourier Shin statistic (H0: cointegration) against its critical value: cointegration holds where the statistic is below it."),
}


for _cfg in CONFIG.values():
    _cfg["add_only"] = ADD_ONLY
