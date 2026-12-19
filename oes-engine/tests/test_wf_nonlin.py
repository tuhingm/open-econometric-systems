"""Validation of the batch-3 workflows (KSS, threshold cointegration, bootstrap ARDL, panel NARDL, PSTR) against
packages, closed forms and simulated data with known parameters."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from oes_engine import wf_nonlin as NL  # noqa: E402

SITE = os.environ.get("OES_SITE", os.path.join(os.path.dirname(__file__), "..", "..", "..", "almamun"))


def _csv(rel):
    p = os.path.join(SITE, rel)
    if not os.path.exists(p):
        pytest.skip("example data not available")
    return pd.read_csv(p)


# ------------------------------------------------------------------------------------------------ KSS
def test_kss_t_matches_statsmodels_ols():
    import statsmodels.api as sm
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.standard_normal(300))
    x = x - x.mean()
    t, b, e, n = NL.kss_stat(x, 2)
    dx = np.diff(x)
    X = np.column_stack([x[2:-1] ** 3, dx[1:-1], dx[:-2]])
    r = sm.OLS(dx[2:], X).fit()
    assert abs(r.tvalues[0] - t) < 1e-8


def test_kss_null_matches_published_critical_value():
    rng = np.random.default_rng(2)
    null = NL.kss_null(1000, "demeaned", 0, 1500, rng)
    assert abs(np.percentile(null, 5) - (-2.93)) < 0.15          # KSS (2003) Table 1, demeaned case


def test_kss_robust_lags_stay_within_max_lags():
    for pmax in range(0, 15):
        for p in range(pmax + 1):
            lags = NL._kss_robust_lags(p, pmax)
            assert all(0 <= q <= pmax for q in lags) and p not in lags
    assert NL._kss_robust_lags(4, 4) == [2]


def test_kss_rejects_a_stationary_estar_process():
    rng = np.random.default_rng(3)
    T = 600
    x = np.zeros(T)
    for t in range(1, T):
        x[t] = x[t - 1] - 0.5 * x[t - 1] * (1 - np.exp(-0.3 * x[t - 1] ** 2)) + rng.standard_normal()
    xd, _ = NL._deterministic(x, "demeaned")
    t_nl = NL.kss_stat(xd, 0)[0]
    assert t_nl < -2.93
    est = NL._estar_fit(xd, 0, 1, float(np.std(xd, ddof=1)))
    assert est["phi"] < 0


# ------------------------------------------------------------------------------------------------ threshold cointegration
def _asym_coint(T, rho1, rho2, seed):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.standard_normal(T))
    e = np.zeros(T)
    for t in range(1, T):
        r = rho1 if e[t - 1] >= 0 else rho2
        e[t] = (1 + r) * e[t - 1] + rng.standard_normal()
    return 1.0 + 0.8 * x + e, x


def test_enders_siklos_recovers_asymmetric_adjustment():
    # on the equilibrium error itself (the Engle-Granger residual is demeaned, which moves the attractor away from zero
    # when adjustment is asymmetric; the consistent-threshold version is there for that case)
    y, x = _asym_coint(3000, -0.05, -0.4, 4)
    e = y - 1.0 - 0.8 * x
    r = NL._es_fit(e, 0, "TAR", False)
    assert abs(r["rho"][0] + 0.05) < 0.03 and abs(r["rho"][1] + 0.4) < 0.05
    assert r["Fsym"] > 10
    _, eg = NL._eg_resid(y, x[:, None])
    assert NL._es_fit(eg, 0, "TAR", True)["Fsym"] > NL._es_fit(eg, 0, "TAR", False)["Fsym"]


def test_phi_equals_the_joint_f_test():
    import statsmodels.api as sm
    y, x = _asym_coint(400, -0.2, -0.2, 5)
    _, e = NL._eg_resid(y, x[:, None])
    r = NL._es_reg(e, 1, "TAR", 0.0, 2)
    de = np.diff(e)
    I = (e[2:-1] >= 0).astype(float)
    X = np.column_stack([I * e[2:-1], (1 - I) * e[2:-1], de[1:-1]])
    f = sm.OLS(de[2:], X).fit().f_test("x1 = 0, x2 = 0")
    assert abs(float(f.fvalue) - r["Phi"]) < 1e-6


def test_sup_lm_is_larger_under_threshold_adjustment():
    rng = np.random.default_rng(6)
    T = 600
    def make(thr):
        x = np.cumsum(rng.standard_normal(T))
        e = np.zeros(T)
        for t in range(1, T):
            a = (-0.6 if e[t - 1] > 1 else -0.02) if thr else -0.2
            e[t] = (1 + a) * e[t - 1] + rng.standard_normal()
        Yl = np.column_stack([x + e, x])
        ect = Yl @ np.array([1.0, -1.0])
        D, Z, w = NL._tvecm_design(Yl, ect, 1)
        g = np.quantile(w, np.linspace(0.1, 0.9, 60))
        return NL._sup_lm(D, Z, w, g)[0]
    assert make(True) > make(False)


# ------------------------------------------------------------------------------------------------ bootstrap ARDL
def test_bounds_f_matches_statsmodels_uecm():
    from statsmodels.tsa.ardl import UECM
    df = _csv("time-series-guide/examples/dividends_earnings.csv")
    Y, X = df.log_real_dividend.to_numpy(float), df[["log_real_earnings"]].to_numpy(float)
    fit = NL._uecm_fit(Y, X, 3, [2], 3)
    Fo, to, Fx = NL._bounds_stats(fit, 1)
    u = UECM(pd.Series(Y), lags=3, exog=pd.DataFrame(X, columns=["e"]), order={"e": 2}, trend="c").fit()
    bt = u.bounds_test(case=3)
    assert abs(bt.stat - Fo) < 1e-6 * max(1, abs(Fo))
    assert abs(float(u.tvalues.iloc[1]) - to) < 1e-6


def test_dynamic_simulation_converges_to_the_long_run():
    df = _csv("time-series-guide/examples/dividends_earnings.csv")
    Y, X = df.log_real_dividend.to_numpy(float), df[["log_real_earnings"]].to_numpy(float)
    fit = NL._uecm_fit(Y, X, 3, [1], 4)
    th = NL._long_run(fit, 1)[0][0]
    sims = NL._dynsim(Y, X, fit, 0, 1.0, 60, 200, np.random.default_rng(0))
    assert abs(sims.mean(0)[-1] - th) < 0.03
    assert abs(sims.mean(0)[0]) < 1e-12                            # nothing happens before the change


def test_bootstrap_bounds_size_under_no_cointegration():
    rng = np.random.default_rng(8)
    rej = 0
    for _ in range(20):
        Y, X = np.cumsum(rng.standard_normal(120)), np.cumsum(rng.standard_normal((120, 1)), axis=0)
        fit = NL._uecm_fit(Y, X, 1, [1], 2)
        out = NL._boot_bounds(Y, X, fit, 1, 99, rng)
        rej += out["F (all lagged levels)"][2] < 0.05
    assert rej <= 4                                                 # nominal 5% (1 of 20 expected)


# ------------------------------------------------------------------------------------------------ panel NARDL
def test_partial_sums_add_up_to_the_change():
    d = pd.DataFrame({"_u": [0, 0, 0, 1, 1, 1], "x": [1.0, 3.0, 2.0, 5.0, 4.0, 6.0]})
    pos, neg = NL._partial_sums(d, "x")
    start = d.groupby("_u")["x"].transform("first").to_numpy()
    assert np.allclose(pos + neg, d["x"].to_numpy() - start)
    assert (pos >= 0).all() and (neg <= 0).all()


def test_panel_nardl_recovers_asymmetric_long_run():
    rng = np.random.default_rng(9)
    rows = []
    for i in range(20):
        x = np.cumsum(rng.standard_normal(60))
        dx = np.diff(x, prepend=x[0])
        xp, xn = np.cumsum(np.clip(dx, 0, None)), np.cumsum(np.clip(dx, None, 0))
        y = np.zeros(60)
        for t in range(1, 60):
            y[t] = y[t - 1] - 0.5 * (y[t - 1] - 1.0 * xp[t - 1] - 0.3 * xn[t - 1]) + 0.2 * rng.standard_normal()
        rows += [dict(unit=i, year=t, y=y[t], x=x[t]) for t in range(60)]
    r = NL.panel_nardl(pd.DataFrame(rows), dict(y="y", x="x", unit="unit", time="year"))
    s = {v["label"]: v["value"] for v in r["summary"]}
    assert abs(s["theta+ (PMG)"] - 1.0) < 0.1 and abs(s["theta- (PMG)"] - 0.3) < 0.1
    assert s["Long-run symmetry p-value"] < 0.01


def test_cumulative_multiplier_converges():
    m = NL._multiplier(-0.4, 0.8, 0.1, 50)
    assert abs(m[0] - 0.1) < 1e-12 and abs(m[-1] - 0.8) < 1e-6


# ------------------------------------------------------------------------------------------------ PSTR
def test_pstr_recovers_simulated_transition():
    rng = np.random.default_rng(10)
    N, T = 60, 20
    u = np.repeat(np.arange(N), T)
    q = rng.uniform(0, 10, N * T)
    x = rng.standard_normal(N * T)
    mu = np.repeat(rng.standard_normal(N), T)
    g = 1 / (1 + np.exp(-3.0 / q.std(ddof=1) * (q - 5.0)))
    y = mu + 0.5 * x + 1.0 * x * g + 0.3 * rng.standard_normal(N * T)
    fit = NL._pstr_fit(y, x[:, None], q, u, float(q.std(ddof=1)))
    assert abs(fit["b"][0] - 0.5) < 0.08 and abs(fit["b"][1] - 1.0) < 0.12
    assert abs(fit["c"] - 5.0) < 0.6


def test_pstr_linearity_lm_size_and_power():
    rng = np.random.default_rng(11)
    N, T = 50, 15
    u = np.repeat(np.arange(N), T)
    q = rng.standard_normal(N * T)
    x = rng.standard_normal(N * T)
    for beta1, expect_reject in ((0.0, False), (0.8, True)):
        y = np.repeat(rng.standard_normal(N), T) + x + beta1 * x * (q > 0) + 0.5 * rng.standard_normal(N * T)
        Yd, Xd = NL._demean(y, u), NL._demean(x[:, None], u)
        out = NL._pstr_lm(Yd, Xd, NL._demean((x * q)[:, None], u), u, N)
        assert (out[3] < 0.01) == expect_reject
