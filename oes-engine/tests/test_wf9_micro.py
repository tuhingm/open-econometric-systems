"""Nine-stage workflows, batch 4: plausibly exogenous IV and sensitivity, marginal treatment effects, augmented synthetic control,
dose-response with the GPS, structural gravity, gap decompositions, IV quantile regression, bivariate probit, double hurdles and
inequality. Checks against closed forms, simulated data with known parameters and the formulas of reference software, then the
nine-stage structure of every workflow on its example data."""
import os
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import oes_engine as E  # noqa: E402
from oes_engine import wf9_micro as M  # noqa: E402

SITE = os.environ.get("OES_SITE", os.path.join(os.path.dirname(__file__), "..", "..", "..", "almamun"))
IDS = ["pexo_iv", "mte", "ascm", "dose_gps", "gravity", "decomp", "ivqr", "biprobit", "dhurdle", "inequality"]


def _example(mid):
    ex = E.BY_ID[mid]["example"]
    p = os.path.join(SITE, ex["file"])
    if not os.path.exists(p):
        pytest.skip("example data not available")
    return E.run(mid, open(p).read(), ex["spec"])


# ------------------------------------------------------------------------------------------------ building blocks
def test_bivariate_normal_cdf_matches_scipy():
    from scipy.stats import multivariate_normal as mvn
    for h, k, r in [(0.3, -0.5, 0.4), (-1.2, 1.5, -0.7), (2.0, 2.0, 0.9), (-2.5, -1.0, 0.95), (0.1, 0.2, -0.95)]:
        assert abs(M.bvn_cdf(h, k, r) - mvn.cdf([h, k], cov=[[1, r], [r, 1]])) < 1e-9


def test_robustness_value_matches_sensemakr_formula():
    # sensemakr::robustness_value: fq = q|t|/sqrt(dof); RV = (sqrt(fq^4 + 4 fq^2) - fq^2)/2
    t, dof = 4.18, 783
    fq = t / np.sqrt(dof)
    assert abs(M._rv(t, dof) - 0.5 * (np.sqrt(fq ** 4 + 4 * fq ** 2) - fq ** 2)) < 1e-12
    # Cinelli and Hazlett (2020), Darfur example: t = 4.18, dof = 783 gives RV = 13.9% and RV(alpha = 0.05) = 7.6%
    assert abs(M._rv(t, dof) - 0.139) < 0.001
    assert abs(M._rv(t, dof, alpha=0.05) - 0.076) < 0.001


def test_oster_delta_zero_sets_coefficient_to_zero():
    b0, r0, b1, r1, rmax = 2.0, 0.1, 1.2, 0.3, 0.45
    _, dz = M._oster(b0, r0, b1, r1, rmax)
    bstar, _ = M._oster(b0, r0, b1, r1, rmax, delta=dz)
    assert abs(bstar) < 1e-12


def test_ppml_recovers_poisson_coefficients_with_fixed_effects():
    rng = np.random.default_rng(1)
    G, T = 40, 6
    i = np.repeat(np.arange(G), T); t = np.tile(np.arange(T), G)
    x = rng.normal(size=G * T)
    mu = np.exp(0.5 * x + rng.normal(size=G)[i] + 0.2 * t)
    y = rng.poisson(mu).astype(float)
    b, V, *_ = M._ppml(y, x[:, None], [i, t], i)
    assert abs(b[0] - 0.5) < 4 * np.sqrt(V[0, 0])


def test_qreg_median_of_constant_is_sample_median():
    rng = np.random.default_rng(2)
    y = rng.exponential(size=501)
    b = M._qreg(y, np.ones((501, 1)), 0.5)
    assert abs(b[0] - np.median(y)) < 1e-3


def test_ivqr_recovers_simulated_quantile_effect():
    rng = np.random.default_rng(4)
    n = 3000
    z = rng.integers(0, 2, n).astype(float)
    v = rng.normal(size=n)
    d = ((0.8 * z - 0.4 + v) > 0).astype(float)
    u = rng.normal(size=n) + 0.5 * v
    y = 1.0 + 2.0 * d + u
    est, ci, _, _ = M._ivqr_tau(y, d, z, np.ones((n, 1)), 0.5, 2.0, 1.5)
    assert ci[0] < 2.0 < ci[1] and abs(est - 2.0) < 0.4


def test_biprobit_recovers_rho_and_effect():
    rng = np.random.default_rng(6)
    n = 6000
    x = rng.normal(size=n); z = rng.integers(0, 2, n).astype(float)
    e = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], n)
    d = (0.2 + 0.5 * x + 0.8 * z + e[:, 1] > 0).astype(float)
    y = (-0.3 + 0.4 * x + 0.7 * d + e[:, 0] > 0).astype(float)
    X1 = np.column_stack([d, np.ones(n), x]); X2 = np.column_stack([np.ones(n), x, z])
    th, V, _ = M._biprobit(y, d, X1, X2)
    assert abs(th[0] - 0.7) < 4 * np.sqrt(V[0, 0])
    assert abs(np.tanh(th[-1]) - 0.5) < 0.15


def test_gini_and_ge_closed_forms():
    x = np.array([1.0, 2.0, 3.0, 4.0]); w = np.ones(4)
    assert abs(M._gini(x, w) - 0.25) < 1e-12           # mean absolute difference / (2 mean) = 1.25 / 5
    assert abs(M._ge(np.full(5, 3.0), np.ones(5), 1)) < 1e-12
    assert abs(M._fgt(x, w, 2.5, 0) - 0.5) < 1e-12


def test_theil_decomposes_exactly():
    rng = np.random.default_rng(8)
    x = rng.lognormal(size=400); g = rng.integers(0, 3, 400); w = np.ones(400)
    mu = x.mean()
    within = sum((x[g == k].sum() / x.sum()) * M._ge(x[g == k], w[g == k], 1) for k in range(3))
    btw = M._ge(np.array([x[g == k].mean() for k in g]), w, 1)
    assert abs(M._ge(x, w, 1) - within - btw) < 1e-10
    del mu


def test_oaxaca_parts_add_up():
    rng = np.random.default_rng(9)
    n = 800
    d = pd.DataFrame({"g": rng.integers(0, 2, n), "x": rng.normal(size=n), "c": rng.choice(list("abc"), n)})
    d["y"] = 1 + 0.5 * d.x + 0.3 * (d.c == "b") - 0.4 * d.g + rng.normal(size=n)
    X, names, blocks = M._yun_design(d, ["x"], ["c"])
    A, B = d.g.to_numpy() == 0, d.g.to_numpy() == 1
    y = d.y.to_numpy()
    o = M._ob(y[A], X[A], y[B], X[B], blocks, ["c"], ref="A")
    assert abs(o["expl"].sum() + o["unex_x"].sum() + o["unex_c"] - o["gap"]) < 1e-10


def test_simplex_projection():
    v = np.array([[0.5, 2.0, -1.0], [0.2, 0.2, 0.2]])
    p = M._proj_simplex(v)
    assert np.allclose(p.sum(1), 1) and (p >= 0).all()


def test_dhurdle_tobit_loglik_matches_scipy_formula():
    rng = np.random.default_rng(10)
    n = 300
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    y = np.maximum(0, X @ [0.2, 1.0] + rng.normal(size=n))
    th = np.array([0.2, 1.0, 0.0])
    ll = M._dh_ll(th, y, X, X, "tobit")
    ref = np.sum(np.where(y > 0, stats.norm.logpdf(y - X @ th[:2]), stats.norm.logcdf(-(X @ th[:2]))))
    assert abs(ll - ref) < 1e-9


# ------------------------------------------------------------------------------------------------ example data
@pytest.mark.parametrize("mid", IDS)
def test_nine_stages(mid):
    r = _example(mid)
    st = {int(t["title"].split(",")[0].split()[1]) for t in r["tables"] if t["title"].startswith("Stage")}
    assert st == set(range(1, 10))
    assert any("Replication script" in t["title"] for t in r["tables"])


def test_gravity_rta_effect_in_published_range():
    r = _example("gravity")
    s = {x["label"]: x["value"] for x in r["summary"]}
    assert 0.45 < s["rta (pair FE)"] < 0.65                   # Yotov et al. (2016): about 0.56 with pair fixed effects
