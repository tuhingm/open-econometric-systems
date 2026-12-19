"""Causal-inference and machine-learning models with the full paper chain added (batch 7): the model's own tables stay
first and unchanged, then pre-tests, diagnostics and robustness."""
import os
import re

import numpy as np
import pandas as pd
import pytest

import oes_engine as E
from oes_engine import wf_upgrade_causal as C

SITE = os.environ.get("OES_SITE", "")
IDS = sorted(C.CONFIG)


def example(mid):
    ex = E.BY_ID[mid]["example"]
    path = os.path.join(SITE, ex["file"])
    if not os.path.exists(path):
        pytest.skip("example data not found; set OES_SITE")
    spec = dict(ex["spec"])
    if ex.get("ops"):
        spec["ops"] = ex["ops"]
    return E.run(mid, open(path).read(), spec), ex, path


def test_batch7_models_are_wrapped():
    assert len(C.CONFIG) == 34
    for mid in C.CONFIG:
        assert getattr(E.BY_ID[mid]["fn"], "wrapped", None) is not None
        assert C.CONFIG[mid].get("add_only")


def unwrapped_run(mid, path, ex):
    """The same model run through the engine with the added steps switched off."""
    m = E.BY_ID[mid]
    full = m["fn"]
    m["fn"] = full.wrapped
    try:
        spec = dict(ex["spec"])
        if ex.get("ops"):
            spec["ops"] = ex["ops"]
        return E.run(mid, open(path).read(), spec)
    finally:
        m["fn"] = full


def _same(a, b):
    """Equal, allowing the last digits of iterative solvers (a few learners are not bit-for-bit reproducible)."""
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= 1e-3 * max(1.0, abs(a), abs(b))
    return a == b


@pytest.mark.parametrize("mid", IDS)
def test_causal_and_ml_chain_keeps_the_model_tables(mid):
    r, ex, path = example(mid)
    assert "error" not in r, r.get("error")
    raw = unwrapped_run(mid, path, ex)
    own = r["tables"][:len(raw["tables"])]
    assert [t["title"] for t in own] == [t["title"] for t in raw["tables"]]
    assert _same([t["rows"] for t in own], [t["rows"] for t in raw["tables"]])
    added = [int(re.match(r"Step (\d)", t["title"]).group(1)) for t in r["tables"][len(own):]]
    assert added == sorted(added) and 1 in added and 5 in added
    rb = r["tables"][-1]
    ok = [row for row in rb["rows"][1:] if not str(row[-1]).startswith("not estimated")]
    assert len(ok) >= 1 and any(v not in (None, "", "n/a") for v in rb["rows"][0][2:-1])
    assert any(row[2:-1] != rb["rows"][0][2:-1] for row in ok), "every robustness row repeats the baseline"


def _cs(n=400, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    d = rng.integers(0, 2, n)
    x1 = rng.standard_normal(n) + shift * d
    x2 = rng.standard_normal(n)
    return pd.DataFrame(dict(y=d + x1 + rng.standard_normal(n), d=d, x1=x1, x2=x2))


def test_balance_flags_only_imbalanced_covariates():
    t = C.balance(_cs(n=5000, shift=0.8), dict(y="y", treat="d", x=["x1", "x2"]))
    rows = {r[0]: r for r in t["rows"]}
    assert rows["x1"][-1] == "imbalanced" and abs(rows["x1"][3]) > 0.5
    assert rows["x2"][-1] == "" and abs(rows["x2"][3]) < 0.2


def test_balance_skips_a_continuous_treatment():
    df = _cs()
    df["d"] = df["d"] + 0.5 * df["x2"]
    assert C.balance(df, dict(y="y", treat="d", x=["x1"])) is None


def test_vif_is_large_for_collinear_predictors():
    df = _cs()
    rng = np.random.default_rng(1)
    df["x3"] = df["x1"] + 0.05 * rng.standard_normal(len(df))
    rows = {r[0]: r[1] for r in C.collinearity(df, ["x1", "x2", "x3"])["rows"]}
    assert rows["x1"] > 50 and rows["x3"] > 50 and rows["x2"] < 2


def _did_panel(diff_trend=0.0, N=40, T=10, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(N):
        tr = i < N // 2
        a = rng.standard_normal()
        for t in range(T):
            post = tr and t >= 7
            rows.append(dict(u=i, t=2000 + t, d=int(post), y=a + 0.2 * t + diff_trend * t * tr + 1.0 * post + 0.5 * rng.standard_normal()))
    return pd.DataFrame(rows)


def _pretrend_p(df):
    t = C.pretrend_test(df, dict(y="y", treat="d", unit="u", time="t"))
    return t["rows"][0][2]


def test_pretrend_test_has_size_and_power():
    rej0 = np.mean([_pretrend_p(_did_panel(0.0, seed=s)) < 0.05 for s in range(20)])
    p1 = _pretrend_p(_did_panel(0.3))
    assert rej0 <= 0.2 and p1 < 0.001


def test_variant_specs_are_used():
    """Each robustness row runs with its own spec (an earlier version of the wrapper dropped it)."""
    df = _did_panel()
    vs = C.CONFIG["did"]["variants"](df, dict(y="y", treat="d", unit="u", time="t", boot=999))
    assert vs and all(sv.get("boot") == 99 for _, _, sv in vs)
