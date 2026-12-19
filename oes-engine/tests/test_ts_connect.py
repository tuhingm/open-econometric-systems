"""TVP-VAR connectedness and the cross-quantilogram: checks against the constant-parameter Diebold-Yilmaz code, against
OLS, on simulated data with a known break, against the textbook formula, and the full chain around the model tables."""
import os
import re

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.api import VAR

import oes_engine as E
from oes_engine import ts_connect as C
from oes_engine import ts_extra as X

SITE = os.environ.get("OES_SITE", "")


def _var_data(T=600, switch=False, seed=0):
    rng = np.random.default_rng(seed)
    A = np.array([[0.4, 0.2, 0], [0.0, 0.3, 0.25], [0.1, 0, 0.5]])
    L = np.linalg.cholesky(np.array([[1, .3, .2], [.3, 1, .1], [.2, .1, 1]]))
    Y = np.zeros((T, 3))
    for t in range(1, T):
        A2 = A.copy()
        if switch:
            A2[1, 0] = 0.0 if t < T // 2 else 0.6
        Y[t] = A2 @ Y[t - 1] + L @ rng.standard_normal(3)
    return Y - Y.mean(0)


def test_gfevd_matches_the_diebold_yilmaz_code():
    Y = _var_data()
    res = VAR(Y).fit(1, trend="n")
    th = C.gfevd(C._ma_coefs(res.coefs[0], 3, 1, 10), np.asarray(res.sigma_u))
    assert np.abs(th - X._gfevd(res, 10)).max() < 1e-12


def test_without_forgetting_the_filter_ends_at_ols():
    Y = _var_data()
    Bs, _ = C.tvp_var_filter(Y, 1, 1.0, 0.999)
    res = VAR(Y).fit(1, trend="n")
    assert np.abs(Bs[-1] - res.coefs[0]).max() < 0.005


def test_tvp_connectedness_tracks_a_break():
    Y = _var_data(switch=True)
    Bs, Ss = C.tvp_var_filter(Y, 1, 0.99, 0.99)
    tci = np.array([C.connectedness_measures(C.gfevd(C._ma_coefs(B, 3, 1, 10), S))[0] for B, S in zip(Bs, Ss)])
    assert tci[330:].mean() > tci[30:270].mean() + 4
    assert Bs[249][1, 0] < 0.3 and Bs[549][1, 0] > 0.45


def test_cross_quantilogram_formula():
    rng = np.random.default_rng(1)
    y1, y2 = rng.standard_normal(800), rng.standard_normal(800)
    a, k = 0.1, 2
    h1 = (y1 < np.quantile(y1, a)) - a
    h2 = (y2 < np.quantile(y2, a)) - a
    want = np.sum(h1[k:] * h2[:-k]) / np.sqrt(np.sum(h1[k:] ** 2) * np.sum(h2[:-k] ** 2))
    assert abs(C.cq_rho(y1, y2, a, a, k) - want) < 1e-12


def _q5_p(y1, y2, seed):
    df = pd.DataFrame(dict(t=range(len(y1)), a=y1, b=y2))
    r = C.cross_quantilogram(df, dict(y="a", x="b", time="t", lags=5, boot=99, quantiles="0.1", seed=seed))
    return [x for x in r["tables"][1]["rows"] if x[0].startswith("Q(5)")][0][2]


def test_cross_quantilogram_size_and_power():
    rng = np.random.default_rng(2)
    rej = np.mean([_q5_p(rng.standard_normal(400), rng.standard_normal(400), s) < 0.05 for s in range(20)])
    y2 = rng.standard_normal(500)
    y1 = rng.standard_normal(500)
    y1[1:] += -1.5 * (y2[:-1] < np.quantile(y2, 0.1))
    assert rej <= 0.15 and _q5_p(y1, y2, 0) < 0.05


@pytest.mark.parametrize("mid", ["tvp_connectedness", "cross_quantilogram"])
def test_new_models_run_the_full_chain(mid):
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
