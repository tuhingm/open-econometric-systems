"""Nine-stage workflows, batch 3: panel VECM, panel stochastic frontier, convergence clubs, climate damage function,
DiD with a non-binary treatment, fuzzy DiD and changes-in-changes, difference in discontinuities, g-methods, LATE diagnostics
and many-instrument IV. Checks against closed forms, simulated data with known parameters and published textbook numbers,
then the nine-stage structure of every workflow on its example data."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import oes_engine as E  # noqa: E402
from oes_engine import wf9_causal as C  # noqa: E402
from oes_engine import wf9_panel as P  # noqa: E402

SITE = os.environ.get("OES_SITE", os.path.join(os.path.dirname(__file__), "..", "..", "..", "almamun"))
IDS = ["pvecm", "panel_sfa", "clubs", "climate_damage", "cdid", "fuzzy_did", "diff_disc", "gmethods", "late_diag", "many_iv"]


def _example(mid):
    ex = E.BY_ID[mid]["example"]
    p = os.path.join(SITE, ex["file"])
    if not os.path.exists(p):
        pytest.skip("example data not available")
    return E.run(mid, open(p).read(), ex["spec"])


def _table(r, end):
    return next(t for t in r["tables"] if t["title"].endswith(end))


def _cell(t, row_start, col):
    i = t["columns"].index(col)
    return next(r_[i] for r_ in t["rows"] if str(r_[0]).startswith(row_start))


# ------------------------------------------------------------------------------------------------ panel tools
def test_trace_quantiles_match_published_critical_values():
    # 95% points of the Johansen trace test with a restricted constant: MacKinnon, Haug and Michelis (1999) 9.16, 20.26, 35.19
    q = {k: np.interp(0.95, np.linspace(0.005, 0.995, len(P._TRACE_Q[k])), P._TRACE_Q[k]) for k in (1, 2, 3)}
    assert abs(q[1] - 9.16) < 0.3 and abs(q[2] - 20.26) < 0.4 and abs(q[3] - 35.19) < 0.5


def test_johansen_finds_simulated_cointegration():
    rng = np.random.default_rng(3)
    T = 400
    x = np.cumsum(rng.standard_normal(T))
    y = 2.0 + 0.5 * x + rng.standard_normal(T) * 0.5
    lam, V, *_ = P._johansen_ci(np.column_stack([y, x]), 1)
    b = V[:, 0] / V[0, 0]
    assert abs(-b[1] - 0.5) < 0.05
    assert P._trace(lam, 398, 0) > 20.26


def test_logt_converging_and_diverging_panels():
    rng = np.random.default_rng(5)
    T, Nn = 60, 30
    t = np.arange(1, T + 1)
    conv = np.array([np.log(100) + 0.02 * t + rng.normal(0, 1) / t for _ in range(Nn)])
    div = np.array([np.log(100) + g * t for g in np.linspace(0.0, 0.05, Nn)])
    assert P._logt(conv)[2] > -1.65
    assert P._logt(div)[2] < -1.65


def test_half_normal_frontier_recovers_parameters():
    rng = np.random.default_rng(7)
    n = 3000
    x = rng.standard_normal(n)
    y = 1.0 + 0.6 * x + rng.normal(0, 0.2, n) - np.abs(rng.normal(0, 0.4, n))
    X = np.column_stack([np.ones(n), x])
    nll = lambda p: -np.sum(P._hn_ll(p, y, X)[0])
    p, ll, se, _ = P._mle(nll, np.r_[np.linalg.lstsq(X, y, rcond=None)[0], np.log(0.05), np.log(0.05)])
    assert abs(p[1] - 0.6) < 0.03
    assert abs(np.exp(0.5 * p[3]) - 0.4) < 0.06


def test_fe_fit_matches_dummy_regression():
    rng = np.random.default_rng(9)
    g = np.repeat(np.arange(15), 12)
    t = np.tile(np.arange(12), 15)
    X = rng.standard_normal((len(g), 1))
    y = 0.3 * X[:, 0] + rng.standard_normal(15)[g] + rng.standard_normal(12)[t] + rng.standard_normal(len(g)) * 0.1
    b, V, e = P._fe_fit(y, X, g, t, t.astype(float), 0)
    D = np.column_stack([X, (g[:, None] == np.arange(15)).astype(float), (t[:, None] == np.arange(1, 12)).astype(float)])
    assert abs(b[0] - np.linalg.lstsq(D, y, rcond=None)[0][0]) < 1e-8


# ------------------------------------------------------------------------------------------------ causal tools
def test_dcdh_recovers_constant_effect():
    rng = np.random.default_rng(11)
    G, T = 200, 10
    F = rng.integers(3, 12, G)
    D = (np.arange(T)[None, :] >= F[:, None]).astype(float) * 2.0
    Y = rng.standard_normal((G, 1)) + 0.1 * np.arange(T)[None, :] + 0.7 * D + rng.standard_normal((G, T)) * 0.1
    r = C._dcdh(Y, D, np.ones(G), 3, 2)
    assert all(abs(v - 1.4) < 0.05 for v in r["eff"])          # DID(l) = effect x change in treatment (2)
    assert abs(r["ate"] - 0.7) < 0.03                             # per unit of treatment
    assert all(abs(v) < 0.05 for v in r["plac"])


def test_cic_equals_did_under_a_pure_shift():
    rng = np.random.default_rng(13)
    y00, y01 = rng.standard_normal(4000), rng.standard_normal(4000) + 0.5
    y10, y11 = rng.standard_normal(4000) + 1.0, rng.standard_normal(4000) + 1.5 + 0.3
    m, q, _ = C._cic(y00, y01, y10, y11, [0.5])
    assert abs(m - 0.3) < 0.08


def test_kclass_one_is_2sls_and_liml_with_one_instrument():
    rng = np.random.default_rng(15)
    n = 1000
    z = rng.standard_normal((n, 1))
    u = rng.standard_normal(n)
    x = 0.7 * z[:, 0] + 0.5 * u + rng.standard_normal(n)
    y = 1.0 + 0.4 * x + u
    W = np.ones((n, 1))
    b1, *_ = C._kclass(y, x, W, z, 1.0)
    b2, *_ = C._tsls(y, np.column_stack([x, W]), np.column_stack([z, W]))
    assert abs(b1[0] - b2[0]) < 1e-8
    assert abs(C._liml_kappa(y, x, W, z) - 1.0) < 1e-8


def test_ik_bandwidth_is_positive_and_finite():
    rng = np.random.default_rng(17)
    x = rng.uniform(-1, 1, 3000)
    y = 1 + x + 0.5 * (x >= 0) + rng.standard_normal(3000) * 0.3
    h = C._ik_bw(x, y)
    assert 0.05 < h < 2


# ------------------------------------------------------------------------------------------------ published numbers
def test_fuzzy_did_reproduces_wooldridge_example_13_4():
    r = _example("fuzzy_did")
    t = _table(r, "Average effects on ldurat")
    assert abs(float(_cell(t, "DiD (OLS", "Estimate")) - 0.1906) < 5e-4      # Wooldridge, Example 13.4: .191 (.069)
    assert abs(float(_cell(t, "DiD (OLS", "s.e.")) - 0.069) < 1e-3


def test_many_iv_just_identified_matches_card():
    r = _example("many_iv")
    t = next(t for t in r["tables"] if "instruments are added" in t["title"])
    assert abs(float(t["rows"][0][1]) - 0.1315) < 1e-3                      # Card (1995) via Wooldridge, Example 15.4: .132 (.055)


def test_gmethods_reproduce_hernan_robins():
    r = _example("gmethods")
    t = next(t for t in r["tables"] if t["title"].startswith("Stage 4") and "Average effect" in t["title"])
    vals = {row[0].split(" (")[0]: float(row[1]) for row in t["rows"]}
    assert abs(vals["Parametric g-formula"] - 3.52) < 0.01
    assert abs(vals["G-estimation of a structural nested mean model"] - 3.446) < 0.005


# ------------------------------------------------------------------------------------------------ structure
@pytest.mark.parametrize("mid", IDS)
def test_nine_stages(mid):
    r = _example(mid)
    st = {int(t["title"].split(",")[0].split()[1]) for t in r["tables"] if t["title"].startswith("Stage")}
    assert st == set(range(1, 10))
    assert any("Replication script" in t["title"] for t in r["tables"])
