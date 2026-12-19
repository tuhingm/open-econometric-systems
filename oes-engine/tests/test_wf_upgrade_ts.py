"""Time-series estimators and standalone tests upgraded to the full paper chain (batch 5)."""
import os
import re

import numpy as np
import pandas as pd
import pytest

import oes_engine as E
from oes_engine import wf_upgrade_ts as T

SITE = os.environ.get("OES_SITE", "")
IDS = ["ols", "ardl", "nardl", "var", "vecm", "svar", "lp", "qq", "tvp_regression", "unobserved", "factors",
       "unitroot", "bp", "granger_ty", "longmemory", "forecast_eval", "seasonal", "spectral", "wavelet", "connectedness", "fourier_coint"]


def example(mid):
    ex = E.BY_ID[mid]["example"]
    path = os.path.join(SITE, ex["file"])
    if not os.path.exists(path):
        pytest.skip("example data not found; set OES_SITE")
    spec = dict(ex["spec"])
    if ex.get("ops"):
        spec["ops"] = ex["ops"]
    return E.run(mid, open(path).read(), spec)


def test_batch5_models_are_wrapped():
    for mid in T.CONFIG:
        assert mid in E.BY_ID and getattr(E.BY_ID[mid]["fn"], "wrapped", None) is not None
    assert len(T.CONFIG) == 24


@pytest.mark.parametrize("mid", IDS)
def test_chain_adds_steps_and_keeps_the_model_tables(mid):
    r = example(mid)
    assert "error" not in r, r.get("error")
    ex = E.BY_ID[mid]["example"]
    spec = dict(ex["spec"])
    raw = E.BY_ID[mid]["fn"].wrapped(E.prepare(E.read_csv(open(os.path.join(SITE, ex["file"])).read()), ex.get("ops")), spec)
    own = r["tables"][:len(raw["tables"])]                                          # the model's own tables come first, untouched
    assert not any(t["title"].startswith("Step ") for t in own) and all(t["title"].startswith("Step ") for t in r["tables"][len(own):])
    assert [t["title"] for t in own] == [t["title"] for t in raw["tables"]]          # the model's tables, untouched and in order
    assert [t["rows"] for t in own] == [t["rows"] for t in raw["tables"]]
    added = [int(re.match(r"Step (\d)", t["title"]).group(1)) for t in r["tables"] if t["title"].startswith("Step ")]
    assert added == sorted(added) and 5 in added
    assert 1 in added or any("unit-root" in t["title"].lower() or "unit root" in t["title"].lower() for t in own)
    assert 4 in added or any(w in t["title"].lower() for w in ("diagnostic", "check", "stability of", "does fractional") for t in own)  # own diagnostics count
    rb = [t for t in r["tables"] if t["title"].endswith("Robustness of the main results")][0]
    ok = [row for row in rb["rows"][1:] if not str(row[-1]).startswith("not estimated")]
    assert len(ok) >= 2 and any(v is not None for v in rb["rows"][0][2:-1])


def test_newey_west_matches_statsmodels():
    import statsmodels.api as sm
    rng = np.random.default_rng(0)
    x = rng.standard_normal(300)
    e = np.convolve(rng.standard_normal(302), [1, 0.5, 0.3], "valid")
    y = 1 + 0.5 * x + e
    X = sm.add_constant(x)
    ref = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 4, "use_correction": False})
    b, res = T._ols(y, X)
    V = T._nw_cov(X, res, 4)
    assert np.allclose(np.sqrt(np.diag(V)), ref.bse, rtol=1e-6)


def test_mincer_zarnowitz_accepts_an_efficient_forecast_and_rejects_a_biased_one():
    rng = np.random.default_rng(1)
    n = 300
    fc = rng.standard_normal(n)
    act = fc + 0.5 * rng.standard_normal(n)
    def chart(series):
        return {"charts": [{"title": "y: actual and forecasts", "x": list(range(n)), "series": [{"name": "actual", "y": list(act)}] + series}]}
    good = T.forecast_diag(None, {"h": 1}, chart([{"name": "good", "y": list(fc)}]))[0]["rows"][0]
    bad = T.forecast_diag(None, {"h": 1}, chart([{"name": "bad", "y": list(2 * fc + 1)}]))[0]["rows"][0]
    assert good[4] > 0.05 and bad[4] < 0.001


def test_fisher_g_finds_a_hidden_cycle():
    rng = np.random.default_rng(2)
    n = 256
    t = np.arange(n)
    df = pd.DataFrame({"t": t, "noise": rng.standard_normal(n), "cycle": 2 * np.sin(2 * np.pi * t / 16) + rng.standard_normal(n)})
    p_noise = T.spectral_diag(df, {"y": "noise", "time": "t", "detrend": "mean"}, {})[0]["rows"][0][2]
    p_cycle = T.spectral_diag(df, {"y": "cycle", "time": "t", "detrend": "mean"}, {})[0]["rows"][0][2]
    assert p_noise > 0.05 and p_cycle < 0.001


def test_lp_shock_predictability():
    rng = np.random.default_rng(3)
    n = 400
    y = rng.standard_normal(n)
    surprise = rng.standard_normal(n)
    anticipated = np.r_[0, 0.8 * y[:-1]] + 0.3 * rng.standard_normal(n)
    df = pd.DataFrame({"t": np.arange(n), "y": y, "s1": surprise, "s2": anticipated})
    p1 = T.lp_diag(df, {"y": "y", "shock": "s1", "time": "t", "lags": 2}, {})[0]["rows"][0][2]
    p2 = T.lp_diag(df, {"y": "y", "shock": "s2", "time": "t", "lags": 2}, {})[0]["rows"][0][2]
    assert p1 > 0.05 and p2 < 0.001
