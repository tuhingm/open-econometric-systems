"""Checks of the structural macro workflows (wf_var.py) against known identities, other modules, statsmodels and
simulated data with known answers."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

import oes_engine as E
from oes_engine import wf_core as W, wf_var as V
from test_models import example


def _sim_var(T=4000, seed=1, B=None):
    rng = np.random.default_rng(seed)
    A1 = np.array([[0.5, 0.1, 0.0], [0.2, 0.4, 0.1], [0.0, 0.2, 0.6]])
    B = np.array([[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [-0.3, 0.4, 1.0]]) if B is None else B
    e = rng.standard_normal((T, 3))
    Y = np.zeros((T, 3))
    for t in range(1, T):
        Y[t] = A1 @ Y[t - 1] + B @ e[t]
    return Y, e, A1, B


# ------------------------------------------------------------------------------------------------ proxy SVAR
def test_proxy_impact_recovers_the_true_column_and_ar_set_covers_it():
    Y, e, A1, B = _sim_var(T=40000)
    z = 0.7 * e[:, 1] + 0.5 * np.random.default_rng(5).standard_normal(len(e))   # instrument for shock 2
    _, _, U, _ = W.var_fit(Y, 1)
    zr = z[1:]
    b = V._proxy_impact(U, zr, 1)
    assert b == pytest.approx(B[:, 1] / B[1, 1], abs=0.05)
    # Anderson-Rubin set: bounded with a strong instrument and contains the truth
    s = V._ar_set(U, zr, 1, 2, 95)
    lo, hi = [float(v) for v in s.strip("[]").split(",")]
    assert lo < B[2, 1] / B[1, 1] < hi


def test_proxy_robust_f_is_the_hc0_t_squared():
    import statsmodels.api as sm
    Y, e, _, _ = _sim_var(T=500)
    z = e[:, 0] + np.random.default_rng(2).standard_normal(len(e))
    _, _, U, _ = W.var_fit(Y, 1)
    Fr, F0, r2, n = V._first_stage(U, z[1:], 0)
    fit = sm.OLS(U[:, 0], sm.add_constant(z[1:])).fit(cov_type="HC0")
    assert Fr == pytest.approx(fit.tvalues[1] ** 2, rel=1e-8)
    assert F0 == pytest.approx(sm.OLS(U[:, 0], sm.add_constant(z[1:])).fit().tvalues[1] ** 2, rel=1e-8)


def test_proxy_workflow_example_runs():
    r = example("proxy_svar")
    titles = [t["title"] for t in r["tables"]]
    assert any(t.startswith("Step 1") for t in titles) and any(t.startswith("Step 5") for t in titles)
    assert any("Anderson-Rubin" in t or "Weak-instrument-robust" in t for t in titles)
    F = next(s["value"] for s in r["summary"] if s["label"] == "First-stage robust F")
    assert F > 10


# ------------------------------------------------------------------------------------------------ long-run and max share
def test_longrun_identification_matches_the_svar_module():
    from oes_engine import svar
    Y, _, _, _ = _sim_var(T=600, seed=3)
    _, A, U, X = W.var_fit(Y, 2)
    S = U.T @ U / (len(U) - X.shape[1])
    b, _ = V._identify("longrun", A, S, 20, 40, False)
    B_svar = svar._impact("longrun", A, U, S, 0, None, 1)
    assert b == pytest.approx(B_svar[:, 0], rel=1e-10)


def test_max_share_beats_every_cholesky_shock_and_matches_longrun_in_the_long_run():
    rng = np.random.default_rng(4)
    T = 6000
    # bivariate system in growth rates: only shock 1 moves the level of variable 1 in the long run
    e = rng.standard_normal((T, 2))
    dy = np.zeros(T); u = np.zeros(T)
    for t in range(1, T):
        dy[t] = 0.3 * dy[t - 1] + e[t, 0] + 0.8 * e[t, 1] - 0.8 * e[t - 1, 1]
        u[t] = 0.5 * u[t - 1] + 0.6 * e[t, 0] + e[t, 1]
    Y = np.column_stack([dy, u])
    _, A, U, X = W.var_fit(Y, 6)
    S = U.T @ U / (len(U) - X.shape[1])
    Psi = W.ma_coefs(A, 200)
    b, g = V._identify("maxshare", A, S, 40, 40, True)
    share = V._fev_share(Psi, b, S, 0, 40, True)
    C = np.linalg.cholesky(S)
    for j in range(2):
        assert share >= V._fev_share(Psi, C[:, j], S, 0, 40, True) - 1e-12
    bl, _ = V._identify("longrun", A, S, 40, 40, True)
    blr, _ = V._identify("maxshare", A, S, 200, 200, True)
    if (np.linalg.inv(np.eye(2) - sum(A)) @ bl)[0] < 0:
        bl = -bl
    assert blr == pytest.approx(bl, abs=0.08)


def test_news_shock_has_no_impact_on_the_target():
    Y, _, _, _ = _sim_var(T=800, seed=6)
    _, A, U, X = W.var_fit(Y, 2)
    S = U.T @ U / (len(U) - X.shape[1])
    b, g = V._identify("news", A, S, 20, 20, False)
    assert abs(b[0]) < 1e-12 and np.linalg.norm(g) == pytest.approx(1)


def test_maxshare_example_runs():
    r = example("maxshare_svar")
    rob = next(t for t in r["tables"] if t["title"].startswith("Step 5"))
    assert any(row[0].startswith("Identification: longrun") for row in rob["rows"])


# ------------------------------------------------------------------------------------------------ LP-IV and smooth LP
def test_lp_path_matches_the_lp_module():
    from test_models import frame
    d0, spec = frame("lp_iv")
    from oes_engine.timeseries import _series_frame
    d, _ = _series_frame(d0, spec, ["log_cpi", "ffr", "mp_shock", "log_ip", "credit_spread"])
    path = V._lp_path(d, "log_cpi", "ffr", "mp_shock", [], ["log_ip", "credit_spread"], 12, 8, "level")
    from oes_engine import lp
    r = lp.lp(d0, dict(y="log_cpi", shock="ffr", instrument="mp_shock", controls=["log_ip", "credit_spread"], time="date", lags=12, horizon=8))
    rows = r["tables"][0]["rows"]
    for q, row in zip(path, rows):
        assert q[1] == pytest.approx(float(row[1]), abs=1e-5)


def test_smooth_lp_large_penalty_gives_a_line_and_tracks_a_smooth_truth():
    rng = np.random.default_rng(7)
    T, H = 1500, 20
    x = rng.standard_normal(T)
    true = np.array([np.sin(np.pi * h / H) for h in range(H + 1)])     # hump-shaped response
    y = np.zeros(T)
    for t in range(T):
        y[t] = sum(true[h] * x[t - h] for h in range(H + 1) if t - h >= 0) + rng.standard_normal() * 2
    d = pd.DataFrame({"y": y, "x": x})
    beta, se, lams, cv, lam = V.smooth_lp(d, "y", "x", None, [], [], 2, H, "level", lams=np.array([1e9]))
    # second differences vanish away from the clamped boundary knots: a straight line in the interior
    assert np.abs(np.diff(beta, 2))[2:-2].max() < 1e-3 and np.abs(np.diff(beta, 2)).max() < 0.01
    beta, se, lams, cv, lam = V.smooth_lp(d, "y", "x", None, [], [], 2, H, "level")
    path = V._lp_path(d, "y", "x", None, [], [], 2, H, "level")
    lpb = np.array([q[1] for q in path])
    assert np.mean((beta - true) ** 2) < np.mean((lpb - true) ** 2)
    assert np.all(se > 0)


def test_lp_iv_example_runs():
    r = example("lp_iv")
    assert any("Smooth local projection" in t["title"] for t in r["tables"])
    F = next(s["value"] for s in r["summary"] if s["label"].startswith("First-stage"))
    assert F > 10


# ------------------------------------------------------------------------------------------------ quantile VAR
def test_mean_qvar_is_the_cholesky_var_response():
    Y, _, _, _ = _sim_var(T=500, seed=8)
    r = V._qvar_irf(Y, 2, 0, 10, 0.5, rq=False)
    _, A, U, X = W.var_fit(Y, 2)
    S = U.T @ U / len(U)
    C = np.linalg.cholesky(S)
    ref = W.ma_coefs(A, 10) @ (C[:, 0] / C[0, 0])
    assert r == pytest.approx(ref, abs=1e-8)


def test_koenker_bassett_rejects_under_heteroskedasticity_only():
    rng = np.random.default_rng(9)
    n = 1500
    x = rng.uniform(0, 2, n)
    X = np.column_stack([np.ones(n), x])
    y_iid = 1 + x + rng.standard_normal(n)
    y_het = 1 + x + (0.5 + x) * rng.standard_normal(n)
    assert V.kb_slope_test(y_iid, X, [0.1, 0.5, 0.9], 1)[1] > 0.01
    assert V.kb_slope_test(y_het, X, [0.1, 0.5, 0.9], 1)[1] < 0.001


def test_qvar_example_runs():
    r = example("qvar")
    t = next(t for t in r["tables"] if "by quantile" in t["title"])
    for row in t["rows"]:
        if row[3] is not None:
            assert float(row[3]) <= float(row[4])                      # band is ordered
            if row[1] == 0:
                assert float(row[3]) - 1e-9 <= float(row[2]) <= float(row[4]) + 1e-9   # impact estimate inside its band


# ------------------------------------------------------------------------------------------------ asymmetric causality
def test_components_add_up_and_mwald_matches_toda_yamamoto():
    x = np.cumsum(np.random.default_rng(10).standard_normal(300))
    pos, neg = V._components(x)
    assert pos + neg == pytest.approx(x - x[0])
    assert np.all(np.diff(pos) >= 0) and np.all(np.diff(neg) <= 0)
    rng = np.random.default_rng(11)
    Y = np.cumsum(rng.standard_normal((300, 2)), axis=0)
    Wd, X, idx = V._mwald(Y, 3, 1, 0, 1)
    from oes_engine import ts_extra
    r = ts_extra.granger_ty(pd.DataFrame(Y, columns=["a", "b"]), dict(x=["a", "b"], dmax=1, lags=3))
    w_ty = float(next(row for row in r["tables"][0]["rows"] if row[0] == "b -> a")[1])
    T, k = X.shape
    assert Wd == pytest.approx(w_ty * T / (T - k), rel=1e-3)


def test_leveraged_bootstrap_null_distribution_is_close_to_chi2():
    rng = np.random.default_rng(12)
    Y = np.cumsum(rng.standard_normal((200, 2)), axis=0)
    bs = V._leveraged_boot(Y, 2, 1, 0, 1, 400, rng)
    assert np.percentile(bs, 95) == pytest.approx(stats.chi2.ppf(0.95, 2), rel=0.35)


def test_asym_example_runs():
    r = example("asym_causality")
    t = next(t for t in r["tables"] if "Hatemi-J" in t["title"])
    assert len(t["rows"]) == 10


# ------------------------------------------------------------------------------------------------ frequency and time-varying causality
def test_breitung_candelon_at_frequency_zero_is_the_sum_restriction():
    import statsmodels.api as sm
    rng = np.random.default_rng(13)
    T = 400
    x = rng.standard_normal(T); y = np.zeros(T)
    for t in range(3, T):
        y[t] = 0.3 * y[t - 1] + 0.4 * x[t - 1] - 0.2 * x[t - 2] + rng.standard_normal()
    out, dfd = V._bc_test(y, x, 3, [1e-9])
    X = V._lagmat(np.column_stack([y, x]), 3)
    R = np.zeros((1, X.shape[1])); R[0, [2, 4, 6]] = 1
    ft = sm.OLS(y[3:], X).fit().f_test(R)
    assert out[0][1] == pytest.approx(float(ft.fvalue), rel=1e-8)
    # with two lags the two restrictions are the full Granger test at every frequency
    out2, _ = V._bc_test(y, x, 2, [0.7, 2.0])
    X2 = V._lagmat(np.column_stack([y, x]), 2)
    R2 = np.zeros((2, X2.shape[1])); R2[0, 2] = 1; R2[1, 4] = 1
    f2 = float(sm.OLS(y[2:], X2).fit().f_test(R2).fvalue)
    assert out2[0][1] == pytest.approx(f2, rel=1e-8) and out2[1][1] == pytest.approx(f2, rel=1e-8)


def test_forward_sequence_ends_at_the_full_sample_wald():
    rng = np.random.default_rng(14)
    Y = rng.standard_normal((150, 2))
    ends, fe, ro, re = V._tv_sequences(Y, 2, 1, 0, 1, 40)
    full = V._hc_wald(Y, 2, 1, 0, 1, 0, len(Y) - 3)
    assert fe[-1] == pytest.approx(full) and re[-1] >= fe[-1] - 1e-9
    cv = V._tv_critical(2, 147, 40, 200, np.random.default_rng(0))
    assert cv[2] >= cv[0] and cv[0] > stats.chi2.ppf(0.95, 2)


def test_freq_example_runs():
    r = example("freq_causality")
    assert sum(1 for c in r["charts"] if "Time-varying" in c["title"]) == 6


def test_recursive_var_traces_the_shock_after_contemporaneous_controls():
    rng = np.random.default_rng(11)
    T = 600
    e = rng.standard_normal((T, 3))
    Y = np.zeros((T, 3))
    for t in range(1, T):
        Y[t] = 0.4 * Y[t - 1] + e[t] @ np.array([[1.0, 0.5, 0.2], [0.0, 1.0, 0.6], [0.0, 0.0, 1.0]])
    d = pd.DataFrame(Y, columns=["c", "s", "y"])
    r = V._var_internal(d, ["c", "s", "y"], "s", 1, 6, "c", shock_var="s")
    assert abs(r[0]) < 1e-12                                            # the control ordered first does not move on impact
    rs = V._var_internal(d, ["c", "s", "y"], "s", 1, 6, "s", shock_var="s")
    assert abs(rs[0] - 1) < 1e-12                                       # scaled so the shock variable moves one unit


def test_descriptives_handles_an_empty_column():
    d = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [np.nan] * 3})
    t = W.descriptives(d, ["a", "b"])
    assert t["rows"][1][1] == 0 and t["rows"][1][2] is None
