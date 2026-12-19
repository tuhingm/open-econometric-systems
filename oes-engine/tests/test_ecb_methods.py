"""Three methods from recent ECB working papers: Bayesian IV (WP 3189), the threshold VAR with an endogenous threshold
(WP 3263) and Bayesian synthetic control (WP 3212). Checks against the papers' own simulation designs, against exact
enumeration of the spike-and-slab posterior, and the full chain around each model's tables."""
import itertools
import os
import re

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import oes_engine as E
from oes_engine import ecb_methods as M
from oes_engine.bayes import lagmat

SITE = os.environ.get("OES_SITE", "")


def _biv(Z, x, y, flat, seed, nd=1200, burn=300):
    T, k = Z.shape
    Mm = dict(ZZ=Z.T @ Z, Zx=Z.T @ x, Zy=Z.T @ y, xx=float(x @ x), xy=float(x @ y), yy=float(y @ y))
    D, acc = M._biv_gibbs(Mm, k, T - 1, nd, burn, np.random.default_rng(seed), flat_mu2=flat)
    return D, acc


def _iv_data(rng, T, pi, beta=0.0, delta=0.75):
    k = len(pi)
    Z = rng.standard_normal((T, k))
    v, e = rng.standard_normal(T), rng.standard_normal(T)
    x = Z @ pi + v
    y = beta * x + delta * v + e
    return Z - Z.mean(0), x - x.mean(), y - y.mean()


def test_bayes_iv_irrelevant_instruments_paper_experiment_1():
    """WP 3189, experiment 1 (T = 250, k = 10, pi = 0, beta = 0, delta = 0.75): 2SLS intervals cover the truth far less
    than 95% of the time, the flat-prior-on-mu2 interval covers it and is very wide."""
    rng = np.random.default_rng(1)
    cov_b = cov_t = 0
    R = 30
    for r in range(R):
        Z, x, y = _iv_data(rng, 250, np.zeros(10))
        D, _ = _biv(Z, x, y, True, r)
        lo, hi = np.quantile(D[:, 0], [0.025, 0.975])
        cov_b += lo <= 0 <= hi
        xh = Z @ np.linalg.solve(Z.T @ Z, Z.T @ x)
        b = xh @ y / (xh @ x)
        u = y - b * x
        se = np.sqrt(u @ u / 248 / (xh @ x))
        cov_t += abs(b / se) < 1.96
    assert cov_b / R >= 0.9 and cov_t / R <= 0.7


def test_bayes_iv_strong_instruments_agree_with_2sls():
    rng = np.random.default_rng(2)
    Z, x, y = _iv_data(rng, 500, np.full(5, 0.5), beta=0.3)
    D, _ = _biv(Z, x, y, True, 0, nd=3000)
    xh = Z @ np.linalg.solve(Z.T @ Z, Z.T @ x)
    b2 = xh @ y / (xh @ x)
    assert abs(np.median(D[:, 0]) - b2) < 0.02


@pytest.mark.parametrize("k", [1, 2])
def test_bayes_iv_few_instruments(k):
    """k = 1 uses the Metropolis step (acceptance min(1, |pi*|/|pi|)); k = 2 is flat in pi and always accepts."""
    rng = np.random.default_rng(3)
    Z, x, y = _iv_data(rng, 400, np.full(k, 0.6), beta=0.5)
    D, acc = _biv(Z, x, y, True, 0, nd=2000)
    assert abs(np.median(D[:, 0]) - 0.5) < 0.15
    assert (acc == 1.0) if k == 2 else (0.3 < acc < 1.0)


def _tvar_sim(rng, T, rho=(0.8, -0.7)):
    """WP 3263 Monte Carlo, scenario 2: bivariate TVAR(1), z ~ U(-4, 3), threshold 1.25, regime-dependent endogeneity."""
    A1, A2 = np.array([[.7, .1], [.1, .7]]), np.array([[.1, .7], [.7, .1]])
    B = np.array([[1, 0], [.8, 1]])
    z = rng.uniform(-4, 3, T + 50)
    d0, p = 1.25, (1.25 + 4) / 7
    F = (z + 4) / 7
    lo = z <= d0
    zs = stats.norm.ppf(np.clip(np.where(lo, F / p, (F - p) / (1 - p)), 1e-9, 1 - 1e-9))
    r = np.where(lo, rho[0], rho[1])
    e = r[:, None] * zs[:, None] + np.sqrt(1 - r ** 2)[:, None] * rng.standard_normal((T + 50, 2))
    u = e @ B.T
    y = np.zeros((T + 50, 2))
    for t in range(1, T + 50):
        y[t] = (A1 if lo[t] else A2) @ y[t - 1] + u[t]
    return y[50:], z[50:], d0


def _thr(y, z, kind):
    Y, X = lagmat(y, 1)
    zz = z[1:]
    grid = np.unique(np.quantile(zz, np.linspace(0.1, 0.9, 80)))
    des = M._tvar_design(X, zz, grid, int(0.1 * len(Y)), kind)
    r, _ = M._tvar_fit_grid(Y, des)
    return des[int(np.argmin(r))][0]


def test_tvar_copula_removes_threshold_bias():
    """The copula-corrected threshold is close to the truth; ignoring the endogeneity biases it strongly (WP 3263, Table 1)."""
    rng = np.random.default_rng(7)
    bn, bx = [], []
    for _ in range(15):
        y, z, d0 = _tvar_sim(rng, 300)
        bn.append(_thr(y, z, "gaussian") - d0)
        bx.append(_thr(y, z, "none") - d0)
    assert abs(np.mean(bn)) < 0.1 and np.mean(bx) < -1.5


def test_tvar_copula_rejects_a_threshold_inside_the_var():
    df = pd.DataFrame(np.random.default_rng(0).standard_normal((120, 3)), columns=["a", "b", "c"])
    with pytest.raises(Exception):
        M.tvar_copula(df, dict(vars=["a", "b"], threshold_var="a"))


def test_spike_slab_gibbs_matches_exact_enumeration():
    rng = np.random.default_rng(3)
    T0, J = 20, 7
    F = rng.standard_normal((T0, 2)).cumsum(0)
    X = F @ rng.standard_normal((2, J)) + rng.standard_normal((T0, J))
    y = 1 + X[:, :3] @ np.array([.5, .3, .2]) + 0.5 * rng.standard_normal(T0)
    m = M._SpikeSlab(y, X, T0, 0.5, 0.85, 10, J)
    G = np.array(list(itertools.product([0, 1], repeat=J)))
    lm = np.array([m.logm(np.where(g)[0]) for g in G])
    p = np.exp(lm - lm.max())
    p /= p.sum()
    exact = (G * p[:, None]).sum(0)
    B, _, _, _ = m.run(8000, 500, rng, X)
    assert np.abs(exact - (B != 0).mean(0)).max() < 0.02


def test_bayes_scm_recovers_a_known_effect():
    rng = np.random.default_rng(5)
    T0, T1, J = 26, 4, 20
    F = rng.standard_normal((T0 + T1, 3)).cumsum(0)
    X = F @ rng.uniform(0.5, 1.5, (3, J)) + rng.standard_normal((T0 + T1, J))
    y = X[:, :3] @ np.array([.5, .3, .2]) + 0.5 * rng.standard_normal(T0 + T1)
    y[T0:] -= 5
    rows = [dict(unit="treated", t=t, y=y[t], d=int(t >= T0)) for t in range(T0 + T1)]
    rows += [dict(unit=f"d{j}", t=t, y=X[t, j], d=0) for j in range(J) for t in range(T0 + T1)]
    r = M.bayes_scm(pd.DataFrame(rows), dict(outcome="y", treat="d", unit="unit", time="t", draws=1500, burn=300, placebos="no"))
    s = {x["label"]: x["value"] for x in r["summary"]}
    assert abs(float(s["Average effect (posterior mean)"]) + 5) < 1.5
    assert float(s["90% interval, lower"]) < -5 < float(s["90% interval, upper"])


@pytest.mark.parametrize("mid", ["bayes_iv", "tvar_copula", "bayes_scm"])
def test_ecb_models_run_the_full_chain(mid):
    ex = E.BY_ID[mid]["example"]
    path = os.path.join(SITE, ex["file"])
    if not os.path.exists(path):
        pytest.skip("example data not found; set OES_SITE")
    r = E.run(mid, open(path).read(), dict(ex["spec"]))
    assert "error" not in r, r.get("error")
    steps = [int(re.match(r"Step (\d)", t["title"]).group(1)) for t in r["tables"] if t["title"].startswith("Step ")]
    assert steps == sorted(steps) and 1 in steps and 4 in steps and 5 in steps
    rb = r["tables"][-1]
    assert all(row[2:-1] != rb["rows"][0][2:-1] for row in rb["rows"][1:])
