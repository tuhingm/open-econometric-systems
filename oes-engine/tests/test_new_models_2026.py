"""Tests of the six model families added in December 2026: system GMM, panel long-run estimators (AMG, group-mean FMOLS
and CCR), quantile ARDL and quantile-on-quantile, Fourier unit-root and cointegration tests, global VAR, and structural
equation models. Each estimator is checked against an independent implementation (pydynpd, arch, statsmodels, semopy),
values printed in the original papers, or a mathematical identity. The reference numbers are written out here so the
tests need none of those packages. Set OES_SITE to a checkout of the website for the example files."""
import numpy as np
import pandas as pd
import pytest

import oes_engine as E
from test_models import example, rows
from oes_engine.wf_upgrade import _strip as _st   # workflow tables carry a step label in front of the title


def T(r, prefix):
    assert "error" not in r, r.get("error")
    return next(t for t in r["tables"] if _st(t["title"]).startswith(prefix))


def S(r, label):
    return next(s["value"] for s in r["summary"] if s["label"] == label)


def _employment():
    from test_models import site
    return pd.read_csv(site("panel-data-guide/examples/employment.csv"))


# ------------------------------------------------------------------------------------------------ system GMM
def test_system_gmm_example_matches_pydynpd():
    # pydynpd 0.2.2: abond("log_emp L(1:1).log_emp log_wage log_capital d1978..d1984 |
    #                      gmm(log_emp log_wage log_capital, 2:3) iv(d1978..d1984)", two-step)
    r = example("sys_gmm")
    est = rows(T(r, "System GMM estimates"))
    assert est["L1.log_emp"][1] == pytest.approx(0.918886, abs=1e-6) and est["L1.log_emp"][2] == pytest.approx(0.041587, abs=1e-6)
    assert est["log_wage"][1] == pytest.approx(-0.200494, abs=1e-6) and est["log_wage"][2] == pytest.approx(0.102977, abs=1e-6)
    assert est["log_capital"][1] == pytest.approx(0.109486, abs=1e-6) and est["log_capital"][2] == pytest.approx(0.029078, abs=1e-6)
    tests = rows(T(r, "Specification tests"))
    assert tests["Hansen J (57 df)"][1] == pytest.approx(79.5114, abs=1e-3)
    assert tests["Arellano-Bond AR(1) in differences"][1] == pytest.approx(-2.5097, abs=1e-3)
    assert tests["Arellano-Bond AR(2) in differences"][1] == pytest.approx(-0.9599, abs=1e-3)
    assert S(r, "Instruments") == 68


@pytest.mark.parametrize("steps,collapse,last,ref", [
    # pydynpd 0.2.2, gmm(log_emp, 2:99 or 2:4) iv(log_wage log_capital d1978..d1984): L1 coef and s.e., log_wage coef, Hansen J
    (2, False, None, (0.755616, 0.064675, -0.173529, 47.908115)),
    (1, False, None, (0.753558, 0.058830, -0.171245, 47.908115)),
    (2, True, 4, (0.603540, 0.181508, -0.220839, 4.777173)),
])
def test_system_gmm_core_matches_pydynpd(steps, collapse, last, ref):
    from oes_engine import _sys_gmm
    df = _employment()
    df["t"] = df.year - df.year.min()
    r = _sys_gmm.sys_gmm(df, "firm", "t", "log_emp", 1, ["log_wage", "log_capital"], [], (2, last), collapse, steps)
    tb = r["table"]
    assert tb.loc["L1.log_emp", "coef"] == pytest.approx(ref[0], abs=1e-6)
    assert tb.loc["L1.log_emp", "std err"] == pytest.approx(ref[1], abs=1e-6)
    assert tb.loc["log_wage", "coef"] == pytest.approx(ref[2], abs=1e-6)
    assert r["hansen"][0] == pytest.approx(ref[3], abs=1e-4)


def test_system_gmm_without_level_equations_matches_pydynpd_difference_gmm():
    # pydynpd 0.2.2: abond("log_emp L(1:1).log_emp log_wage d1979..d1984 | gmm(log_emp, 2:99) iv(log_wage d1979..d1984) | onestep nolevel")
    from oes_engine import _sys_gmm
    df = _employment()
    df["t"] = df.year - df.year.min()
    r = _sys_gmm.sys_gmm(df, "firm", "t", "log_emp", 1, ["log_wage"], [], (2, None), False, 1, level=False)
    assert r["table"].loc["L1.log_emp", "coef"] == pytest.approx(0.458786, abs=1e-6)
    assert r["table"].loc["L1.log_emp", "std err"] == pytest.approx(0.139022, abs=1e-6)
    assert r["table"].loc["log_wage", "coef"] == pytest.approx(-0.463847, abs=1e-6)
    assert r["instruments"] == 35


# ------------------------------------------------------------------------------------------------ panel long-run estimators
def _gasoline(country):
    from test_models import site
    df = pd.read_csv(site("panel-data-guide/examples/gasoline.csv"))
    return df[df.country == country].sort_values("year")


X3 = ["lincomep", "lrpmg", "lcarpcap"]


def test_fmols_matches_arch_for_one_country():
    # arch 7.2.0: FullyModifiedOLS(y, x, trend="c").fit() for Austria (Bartlett kernel, automatic bandwidth)
    from oes_engine import _panel_lr
    g = _gasoline("AUSTRIA")
    r = _panel_lr.fmols(g.lgaspcar.values, g[X3].values, "c")
    assert r["beta"] == pytest.approx([0.7104123, -0.83433886, -0.50700359, 3.51091264], abs=1e-7)
    assert np.sqrt(np.diag(r["V"])) == pytest.approx([0.12388086, 0.07866732, 0.06811321, 0.19967353], abs=1e-7)


def test_ccr_with_trend_matches_arch_for_one_country():
    # arch 7.2.0: CanonicalCointegratingReg(y, x, trend="ct").fit() for Canada
    from oes_engine import _panel_lr
    g = _gasoline("CANADA")
    r = _panel_lr.ccr(g.lgaspcar.values, g[X3].values, "ct")
    assert r["beta"] == pytest.approx([0.16977415, -0.3723413, -0.81047331, -1.31757056, 0.02059935], abs=1e-7)
    assert np.sqrt(np.diag(r["V"])) == pytest.approx([0.07167984, 0.03590624, 0.11927699, 1.37747797, 0.00644025], abs=1e-7)


def test_group_mean_fmols_example_matches_arch_unit_by_unit():
    # mean of arch's 18 unit FMOLS estimates and sum of their t statistics / sqrt(18)
    est = rows(T(example("pfmols"), "Group-mean panel FMOLS"))
    assert [est[v][1] for v in X3] == pytest.approx([0.34779358, -0.28249041, -0.43215088], abs=1e-6)
    assert [est[v][3] for v in X3] == pytest.approx([15.9487, -17.5094, -31.8734], abs=1e-3)


def test_amg_two_stages_by_hand():
    # stage 1 = OLS of dy on dx and first-differenced year dummies; stage 2 = unit OLS of y on x, mu_t and a constant
    import statsmodels.api as sm
    from test_models import site
    from oes_engine import _panel_lr
    d = pd.read_csv(site("panel-data-guide/examples/gasoline.csv")).sort_values(["country", "year"])
    r = _panel_lr.amg(d, "country", "year", "lgaspcar", X3)
    years = sorted(d.year.unique())
    D = pd.get_dummies(d.year).astype(float)[years[1:]]
    parts = []
    for c, g in d.groupby("country"):
        Dg = D.loc[g.index]
        parts.append(pd.concat([g[["lgaspcar"] + X3].diff(), Dg.diff()], axis=1).iloc[1:])
    P = pd.concat(parts)
    s1 = sm.OLS(P["lgaspcar"], P[X3 + years[1:]]).fit()
    assert r["mu"].values[1:] == pytest.approx(s1.params[years[1:]].values, abs=1e-10)
    g = d[d.country == "FRANCE"]
    Z = sm.add_constant(pd.concat([g[X3], pd.Series(r["mu"].reindex(g.year).values, index=g.index, name="cdp")], axis=1))
    s2 = sm.OLS(g["lgaspcar"], Z).fit()
    assert r["units"].loc["FRANCE", X3 + ["cdp"]].values == pytest.approx(s2.params[X3 + ["cdp"]].values, abs=1e-10)


def test_amg_removes_the_bias_from_a_common_factor():
    # simulated heterogeneous panel with a nonstationary common factor that drives both x and y: the mean group estimate
    # is biased, AMG recovers the mean slope (1)
    from oes_engine import _panel_lr, _panel_core
    rng = np.random.default_rng(1)
    N, Tn = 40, 40
    fct = np.cumsum(rng.normal(size=Tn))
    rows_ = []
    for i in range(N):
        b, lam, gam = 1 + 0.3 * rng.normal(), rng.uniform(0.5, 1.5), rng.uniform(0.5, 1.5)
        x = np.cumsum(rng.normal(size=Tn)) + gam * fct
        y = 2 + b * x + lam * fct + rng.normal(scale=0.5, size=Tn)
        rows_ += [dict(u=i, t=t, y=y[t], x=x[t]) for t in range(Tn)]
    d = pd.DataFrame(rows_)
    a = _panel_lr.amg(d, "u", "t", "y", ["x"])
    m = _panel_core.mean_group(d, "u", "t", "y", ["x"])
    assert abs(a["coef"]["x"] - 1) < 2 * a["se"]["x"]
    assert m["table"].loc["x", "coef"] - 1 > 4 * m["table"].loc["x", "std err"]


# ------------------------------------------------------------------------------------------------ quantile ARDL and QQ
def _wlp_qr(y, X, w, tau):
    """Weighted quantile regression solved exactly as a linear programme (HiGHS), independent of statsmodels."""
    from scipy.optimize import linprog
    n, k = X.shape
    c = np.concatenate([np.zeros(2 * k), tau * w, (1 - tau) * w])
    A = np.hstack([X, -X, np.eye(n), -np.eye(n)])
    r = linprog(c, A_eq=A, b_eq=y, bounds=[(0, None)] * (2 * k + 2 * n), method="highs")
    return r.x[:k] - r.x[k:2 * k]


def test_qardl_long_run_equals_levels_ardl_quantile_regression():
    # the error-correction form is a linear reparametrisation of the ARDL in levels, so the quantile regression long run
    # -theta/rho equals sum(x coefficients) / (1 - sum(y lag coefficients)) of the levels ARDL(3, 1) at every quantile
    from test_models import site
    from oes_engine import ts_more
    d = pd.read_csv(site("time-series-guide/examples/dividends_earnings.csv"))
    yv, xv = d.log_real_dividend.to_numpy(), d.log_real_earnings.to_numpy()
    Y, X, _ = ts_more._ardl_design(yv, xv[:, None], 3, 1)
    s = 3
    L = np.column_stack([np.ones(len(yv) - s), yv[s - 1:-1], yv[s - 2:-2], yv[s - 3:-3], xv[s:], xv[s - 1:-1]])
    for tau in (0.1, 0.5, 0.9):
        b = _wlp_qr(Y, X, np.ones(len(Y)), tau)
        a = _wlp_qr(yv[s:], L, np.ones(len(Y)), tau)
        assert -b[2] / b[1] == pytest.approx((a[4] + a[5]) / (1 - a[1:4].sum()), abs=1e-6)
        assert ts_more._qr(Y, X, tau) == pytest.approx(b, abs=1e-4)          # statsmodels agrees with the exact LP


def test_qardl_example_runs_and_reports_the_long_run():
    r = example("qardl")
    assert S(r, "ARDL order") == "(3, 1)"
    lr = [x for x in T(r, "Long-run coefficients")["rows"] if x[0] == "Long-run log_real_earnings" and x[1] == "0.5"][0]
    assert lr[2] == pytest.approx(0.8326, abs=1e-3)
    assert T(r, "Wald tests")["rows"][0][2] > 0.05


def test_qardl_recovers_a_known_long_run_coefficient():
    from oes_engine import ts_more
    rng = np.random.default_rng(3)
    n = 400
    x = np.cumsum(rng.normal(size=n))
    y = np.zeros(n)
    for t in range(1, n):   # dy = -0.3 (y(t-1) - 2 x(t-1)) + 0.5 dx + heavy-tailed noise
        y[t] = y[t - 1] - 0.3 * (y[t - 1] - 2 * x[t - 1]) + 0.5 * (x[t] - x[t - 1]) + rng.standard_t(4) * 0.5
    r = ts_more.qardl(pd.DataFrame({"y": y, "x": x}), dict(y="y", x=["x"], p=1, q=1, boot=40))
    lr = {(x_[0], x_[1]): x_[2] for x_ in T(r, "Long-run coefficients")["rows"]}
    for tau in (0.1, 0.5, 0.9):
        assert lr[("Long-run x", f"{tau:g}")] == pytest.approx(2.0, abs=0.05)
        assert lr[("ECM speed (rho)", f"{tau:g}")] == pytest.approx(-0.3, abs=0.1)


def test_quantile_on_quantile_weighted_fit_matches_an_exact_linear_programme():
    from scipy import stats as st
    from oes_engine import ts_more
    from test_models import site
    d = pd.read_csv(site("oes/examples/markets.csv"))
    yv, xv = d.krw_change.to_numpy(float), d.sp500_return.to_numpy(float)
    B1, A = ts_more.qq_estimate(yv, xv, [0.25, 0.75], [0.3, 0.8], 0.05, True)
    Y, x, yl = yv[1:], xv[1:], yv[:-1]
    F = st.rankdata(x) / len(x)
    for j, tau in enumerate([0.3, 0.8]):
        w = st.norm.pdf((F - tau) / 0.05)
        X = np.column_stack([np.ones(len(Y)), x - np.quantile(x, tau), yl])
        for i, th in enumerate([0.25, 0.75]):
            b = _wlp_qr(Y, X, w, th)
            assert B1[i, j] == pytest.approx(b[1], abs=2e-4) and A[i, j] == pytest.approx(b[2], abs=2e-4)


def test_quantile_on_quantile_average_is_close_to_quantile_regression_at_the_median():
    r = example("qq")
    chk = rows(T(r, "Check: quantile regression"))
    assert abs(chk["0.5"][3]) < 0.02


# ------------------------------------------------------------------------------------------------ Fourier tests
@pytest.mark.parametrize("trend,k,paper", [
    # Enders and Lee (2012, Economics Letters), Table 1, T = 100: 1%, 5%, 10% critical values of the Fourier DF test
    (False, 1, (-4.42, -3.81, -3.49)), (False, 3, (-3.77, -3.07, -2.71)),
    (True, 1, (-4.95, -4.35, -4.05)), (True, 2, (-4.69, -4.05, -3.71)),
])
def test_fourier_adf_simulated_critical_values_match_enders_lee(trend, k, paper):
    from oes_engine import ts_more
    tau, F = ts_more.sim_fadf(100, k, trend, 10000, np.random.default_rng(42), kmax=1)
    assert ts_more._cv(tau) == pytest.approx(paper, abs=0.05)


@pytest.mark.parametrize("trend,paper", [(False, (10.35, 7.58, 6.35)), (True, (12.21, 9.14, 7.78))])
def test_fourier_f_test_simulated_critical_values_match_enders_lee(trend, paper):
    # Enders and Lee (2012), F test of the trigonometric terms at the SSR-minimizing frequency, T = 100
    from oes_engine import ts_more
    _, F = ts_more.sim_fadf(100, 1, trend, 4000, np.random.default_rng(7))
    assert ts_more._cv(F, False) == pytest.approx(paper, rel=0.05)


def test_kpss_core_without_fourier_terms_matches_statsmodels():
    import warnings
    from statsmodels.tsa.stattools import kpss
    from oes_engine import ts_more
    x = np.cumsum(np.random.default_rng(0).standard_normal(200)) * 0.1 + np.random.default_rng(1).standard_normal(200)
    for trend, reg in ((False, "c"), (True, "ct")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = kpss(x, regression=reg, nlags=5)[0]
        assert ts_more.fkpss_stat(x, 0, trend, 5)[0] == pytest.approx(ref, rel=1e-10)


def test_fourier_adf_t_statistic_is_the_ols_t_statistic():
    import statsmodels.api as sm
    from oes_engine import ts_more
    y = np.cumsum(np.random.default_rng(5).standard_normal(150))
    tau, F, *_ = ts_more._fadf_reg(y, 2, 3, True)
    T = len(y)
    t = np.arange(1, T + 1)
    dy = np.diff(y)
    idx = np.arange(4, T)
    X = np.column_stack([y[idx - 1], np.ones(len(idx)), idx + 1, np.sin(2 * np.pi * 2 * t[idx] / T), np.cos(2 * np.pi * 2 * t[idx] / T)]
                        + [dy[idx - 1 - j] for j in (1, 2, 3)])
    r = sm.OLS(dy[idx - 1], X).fit()
    assert tau == pytest.approx(r.tvalues[0], rel=1e-10)
    R = np.zeros((2, X.shape[1]))
    R[0, 3] = R[1, 4] = 1
    assert F == pytest.approx(r.f_test(R).fvalue, rel=1e-8)


def test_fourier_shin_keeps_cointegration_with_a_smooth_break_that_misleads_the_shin_test():
    from oes_engine import ts_more
    rng = np.random.default_rng(11)
    T = 200
    x = np.cumsum(rng.standard_normal(T))
    t = np.arange(1, T + 1)
    y = 2 * x + 3 * np.sin(2 * np.pi * t / T) + 0.5 * rng.standard_normal(T)      # cointegrated around a smooth break
    r = ts_more.fourier_coint(pd.DataFrame({"y": y, "x": x}), dict(y="y", x=["x"], sims=300, kmax=3))
    tb = rows(T_(r))
    assert tb["Fourier Shin (Tsong et al. 2016)"][1] == 1 and tb["Fourier Shin (Tsong et al. 2016)"][7] == "do not reject"
    assert tb["Shin (1994), no Fourier terms"][7] == "reject"


def T_(r):
    return T(r, "Fourier cointegration test")


def test_fourier_examples_run():
    r = example("fourier_coint")
    assert S(r, "Frequency k") == 2


# ------------------------------------------------------------------------------------------------ global VAR
def _gvar_sim(T=4000, seed=3, N=3):
    """An N-unit, 2-variable VARX*(1,1) system with known coefficients, simulated through its global form. Only unit 0
    reacts to the foreign variables within the period, so no unit's foreign variables respond to its own shock in the
    same period: OLS on each country model is then consistent and the estimates can be checked against the truth."""
    from oes_engine import _gvar
    rng = np.random.default_rng(seed)
    k = 2
    W = _gvar.weights(range(N), 1.0 + np.arange(N) % 3)
    if N == 3:
        W[1:, 0] = 0.0                               # unit 0 is small: it does not enter the others' foreign variables
        W[1:] /= W[1:].sum(1, keepdims=True)
    Phi = [np.array([[0.5, 0.1], [0.0, 0.4]]), np.array([[0.3, 0.0], [0.1, 0.5]]), np.array([[0.6, -0.1], [0.0, 0.2]])]
    L0 = [np.array([[0.3, 0.1], [0.0, 0.2]]), np.zeros((2, 2)), np.zeros((2, 2))]
    L1 = [np.array([[-0.1, 0.0], [0.0, 0.05]]), np.array([[0.0, 0.0], [0.05, -0.1]]), np.array([[-0.05, 0.0], [0.0, 0.0]])]
    nk = N * k
    G0, G1 = np.zeros((nk, nk)), np.zeros((nk, nk))
    for i in range(N):
        r = slice(i * k, (i + 1) * k)
        S = np.zeros((k, nk)); S[:, r] = np.eye(k)
        Wi = np.kron(W[i][None, :], np.eye(k))
        G0[r] = S - (L0[0] if i == 0 else 0 * L0[1]) @ Wi
        G1[r] = Phi[i % 3] @ S + L1[i % 3] @ Wi
    G0i = np.linalg.inv(G0)
    x = np.zeros((T, nk))
    e = rng.standard_normal((T, nk)) * 0.5
    for t in range(1, T):
        x[t] = G0i @ (G1 @ x[t - 1] + e[t])
    return x.reshape(T, N, k), W, G0, G1, dict(Phi=Phi, L0=L0, L1=L1)


def test_gvar_country_equations_are_ols():
    import statsmodels.api as sm
    from oes_engine import _gvar
    Xa, W, *_ = _gvar_sim(T=200)  # noqa
    g = _gvar.build(Xa, W, p=1, q=1, trend=True)
    star = np.einsum("ij,tjk->tik", W, Xa)
    i = 1
    Z = np.column_stack([np.ones(199), np.arange(1, 200), Xa[:-1, i, :], star[1:, i, :], star[:-1, i, :]])
    for j in range(2):
        m = sm.OLS(Xa[1:, i, j], Z).fit()
        np.testing.assert_allclose(g["ests"][i]["B"][:, j], m.params, atol=1e-10)
        np.testing.assert_allclose(g["ests"][i]["se"][:, j], m.bse, atol=1e-10)


def test_gvar_global_form_reproduces_country_residuals():
    from oes_engine import _gvar
    Xa, W, *_ = _gvar_sim(T=150)
    g = _gvar.build(Xa, W, p=2, q=1, trend=False)
    T, N, k = Xa.shape
    x = Xa.reshape(T, N * k)
    G0a0 = g["G0"] @ g["a0"]
    e = np.array([g["G0"] @ x[t] - G0a0 - g["G"][0] @ x[t - 1] - g["G"][1] @ x[t - 2] for t in range(2, T)])
    np.testing.assert_allclose(e, g["resid"], atol=1e-10)


def test_gvar_recovers_known_system_and_responses():
    from oes_engine import _gvar
    Xa, W, G0, G1, true = _gvar_sim(T=5000, N=3)
    g = _gvar.build(Xa, W, p=1, q=1)
    for i in range(3):
        B = g["ests"][i]["B"].T                                   # const, x(-1) [2], x* [2], x*(-1) [2]
        np.testing.assert_allclose(B[:, 1:3], true["Phi"][i], atol=0.05)
        np.testing.assert_allclose(B[:, 3:5], true["L0"][i] if i == 0 else 0, atol=0.08)
        np.testing.assert_allclose(B[:, 5:7], true["L1"][i], atol=0.08)
    np.testing.assert_allclose(g["G0"], G0, atol=0.08)
    np.testing.assert_allclose(g["F"][0], np.linalg.solve(G0, G1), atol=0.06)
    # true GIRF with Sigma = 0.25 I
    F = np.linalg.solve(G0, G1)
    G0i = np.linalg.inv(G0)
    j = 2
    true_r = np.array([np.linalg.matrix_power(F, h) @ G0i[:, j] * 0.5 for h in range(6)])
    est = _gvar.girf(g, j, 5)
    np.testing.assert_allclose(est, true_r, atol=0.04)
    # the impact response of the shocked variable equals (G0^-1 Sigma)_jj / sqrt(sigma_jj)
    S = g["Sigma"]
    assert est[0, j] == pytest.approx((g["G0i"] @ S[:, j])[j] / np.sqrt(S[j, j]))


def test_gvar_example_runs():
    r = example("gvar")
    s = {x["label"]: x["value"] for x in r["summary"]}
    assert s["Units"] == 10 and s["Global VAR dimension"] == 20
    assert s["Largest eigenvalue modulus"] < 1
    corr = [t for t in r["tables"] if _st(t["title"]).startswith("Average pairwise")][0]["rows"]
    assert abs(float(corr[0][3])) < abs(float(corr[0][1]))


# ------------------------------------------------------------------------------------------------ code review fixes
def test_system_gmm_reports_a_difference_in_hansen_test_it_cannot_compute():
    from oes_engine import panel_more
    r = panel_more.sys_gmm(_employment(), dict(y="log_emp", unit="firm", time="year", collapse="yes", gmm_last=2,
                                               time_dummies="no", steps="one"))
    t = rows(T(r, "Specification tests"))
    row = t["Difference-in-Hansen: GMM instruments for the level equations (1 df)"]
    assert row[1] == "not computed" and "not over-identified" in row[3]


def test_qardl_rejects_a_block_longer_than_half_the_sample():
    from oes_engine import ts_more
    from oes_engine.core import OESError
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(size=70))
    y = 0.5 * x + rng.normal(size=70)
    with pytest.raises(OESError, match="block length"):
        ts_more.qardl(pd.DataFrame({"y": y, "x": x}), dict(y="y", x=["x"], p=1, q=1, boot=20, block=50))


def test_fourier_cointegration_rejects_more_coefficients_than_the_sample_supports():
    from oes_engine import ts_more
    from oes_engine.core import OESError
    rng = np.random.default_rng(1)
    X = np.cumsum(rng.normal(size=(55, 4)), axis=0)
    d = pd.DataFrame(X, columns=["x1", "x2", "x3", "x4"]).assign(y=X.sum(1) + rng.normal(size=55))
    with pytest.raises(OESError, match="usable observations"):
        ts_more.fourier_coint(d, dict(y="y", x=["x1", "x2", "x3", "x4"], leads=6, sims=100))


def test_fourier_adf_null_uses_the_selected_lags_and_frequency_rule():
    from oes_engine import ts_more
    # with lags the simulated tau is the tau of the same regression on a random walk
    tau, _ = ts_more.sim_fadf(120, 1, False, 3, np.random.default_rng(9), kmax=1, p=3)
    y = np.cumsum(np.random.default_rng(9).standard_normal(120))
    assert tau[0] == pytest.approx(ts_more._fadf_reg(y, 1, 3, False)[0])
    # with a fixed frequency the simulated F is the F at that frequency, not the largest over frequencies
    _, F_fix = ts_more.sim_fadf(120, 2, False, 3, np.random.default_rng(9), kmax=5, fixed_k=True)
    _, F_max = ts_more.sim_fadf(120, 2, False, 3, np.random.default_rng(9), kmax=5)
    assert F_fix[0] == pytest.approx(ts_more._fadf_reg(y, 2, 0, False)[1])
    assert F_max[0] == pytest.approx(max(ts_more._fadf_reg(y, kk, 0, False)[1] for kk in range(1, 6)))
    # choosing k by the smallest SSR is choosing the largest F, so the observed F matches the maximum rule
    k, p = ts_more.fadf_select(y, False, 5, 0)
    assert ts_more._fadf_reg(y, k, 0, False)[1] == pytest.approx(F_max[0])



def test_fourier_ur_reports_the_largest_f_when_the_frequency_is_chosen():
    """With lag selection on a common sample, the k with the smallest SSR need not give the largest F in the final
    regression. The null draws are the largest F over k at the chosen lag, so the observed F must be the same statistic."""
    from oes_engine import ts_more
    rng = np.random.default_rng(35)
    T_ = 120
    x = np.cumsum(rng.standard_normal(T_)) + 3 * np.sin(np.linspace(0, 6, T_))
    k, p = ts_more.fadf_select(x, True, 5, 8)
    F_k = ts_more._fadf_reg(x, k, p, True)[1]
    F_max = max(ts_more._fadf_reg(x, kk, p, True)[1] for kk in range(1, 6))
    assert F_max > F_k * 1.05      # the two statistics differ for this series
    r = ts_more.fourier_ur(pd.DataFrame({"y": x}), dict(y="y", trend="ct", sims=100, seed=1))
    row = next(r_ for r_ in T(r, "Fourier unit-root")["rows"] if r_[0].startswith("F test"))
    assert float(row[4]) == pytest.approx(F_max, abs=1e-4)
    # the row shows the frequency that gives that F, not the frequency chosen by the smallest SSR
    k_F = max(range(1, 6), key=lambda kk: ts_more._fadf_reg(x, kk, p, True)[1])
    assert k_F != k and row[2] == k_F

def test_gvar_shock_fields_take_names():
    m = next(m for m in E.MODELS if m["id"] == "gvar")
    types = {f_["key"]: f_["type"] for f_ in m["fields"]}
    assert types["shock_unit"] == "str" and types["shock_var"] == "str"
    r = example("gvar")
    assert "error" not in r


def test_gvar_correlation_table_uses_levels_in_the_differences_model():
    from oes_engine import panel_more
    from test_models import site
    d = pd.read_csv(site("panel-data-guide/examples/gvar_growth.csv"))
    spec = dict(vars=["log_gdp_pc", "saving_rate"], unit="country", time="year", weights="output", p=1, q=1)
    lev = T(panel_more.gvar(d, dict(spec, form="levels", trend="yes")), "Average pairwise")
    dif = T(panel_more.gvar(d, dict(spec, form="differences", trend="no")), "Average pairwise")
    assert lev["columns"][1] == "Levels"
    assert [r_[1:3] for r_ in dif["rows"]] == [r_[1:3] for r_ in lev["rows"]]


def test_gvar_collinear_regressors_give_a_clear_error():
    from oes_engine import panel_more
    from oes_engine.core import OESError
    rng = np.random.default_rng(2)
    rows_ = [dict(c=c, t=t, a=rng.normal(), b=1.0) for c in "ABCD" for t in range(40)]
    with pytest.raises(OESError, match="collinear"):
        panel_more.gvar(pd.DataFrame(rows_), dict(vars=["a", "b"], unit="c", time="t", p=1, q=1))


def _chain_data(n=400, seed=4):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    m = 0.6 * x + rng.normal(size=n)
    y = 0.5 * m + rng.normal(size=n)
    return pd.DataFrame({"x": x, "m": m, "y": y})


def test_sem_effects_table_keeps_paths_without_an_indirect_route():
    from oes_engine import stat_sem
    r = stat_sem.sem(_chain_data(), dict(model="m ~ x\ny ~ m"))
    eff = [x[0] for x in T(r, "Direct, indirect and total effects")["rows"]]
    assert "m -> y (direct)" in eff and "m -> y (total)" in eff and "m -> y (indirect)" not in eff
    assert "x -> y (indirect)" in eff and "x -> y (direct)" in eff


def test_sem_effects_table_appears_without_mediation():
    from oes_engine import stat_sem
    rng = np.random.default_rng(6)
    d = pd.DataFrame(rng.normal(size=(300, 2)), columns=["x1", "x2"])
    d["y"] = 0.4 * d.x1 - 0.3 * d.x2 + rng.normal(size=300)
    r = stat_sem.sem(d, dict(model="y ~ x1 + x2"))
    eff = rows(T(r, "Direct, indirect and total effects"))
    assert eff["x1 -> y (direct)"][1] == pytest.approx(eff["x1 -> y (total)"][1])
