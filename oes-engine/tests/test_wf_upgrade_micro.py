"""Microeconometric, Bayesian and Markov-switching models with the full paper chain added (batch 8): the model's own
tables stay first and unchanged, then pre-tests, diagnostics and robustness."""
import os
import re

import numpy as np
import pandas as pd
import pytest

import oes_engine as E
from oes_engine import wf_upgrade_bayes as B
from oes_engine import wf_upgrade_micro as M

SITE = os.environ.get("OES_SITE", "")
IDS = sorted(M.CONFIG) + sorted(B.CONFIG)


def _run(mid, path, ex):
    spec = dict(ex["spec"])
    if ex.get("ops"):
        spec["ops"] = ex["ops"]
    return E.run(mid, open(path).read(), spec)


def unwrapped_run(mid, path, ex):
    m = E.BY_ID[mid]
    full = m["fn"]
    m["fn"] = full.wrapped
    try:
        return _run(mid, path, ex)
    finally:
        m["fn"] = full


def _same(a, b):
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= 1e-3 * max(1.0, abs(a), abs(b))
    return a == b


def test_batch8_models_are_wrapped():
    assert len(M.CONFIG) == 12 and len(B.CONFIG) == 14
    for mid in IDS:
        assert getattr(E.BY_ID[mid]["fn"], "wrapped", None) is not None
        assert (M.CONFIG.get(mid) or B.CONFIG.get(mid)).get("add_only")


@pytest.mark.parametrize("mid", IDS)
def test_chain_keeps_the_model_tables(mid):
    ex = E.BY_ID[mid]["example"]
    path = os.path.join(SITE, ex["file"])
    if not os.path.exists(path):
        pytest.skip("example data not found; set OES_SITE")
    r = _run(mid, path, ex)
    assert "error" not in r, r.get("error")
    raw = unwrapped_run(mid, path, ex)
    own = r["tables"][:len(raw["tables"])]
    assert [t["title"] for t in own] == [t["title"] for t in raw["tables"]]
    assert _same([t["rows"] for t in own], [t["rows"] for t in raw["tables"]])
    added = [int(re.match(r"Step (\d)", t["title"]).group(1)) for t in r["tables"][len(own):]]
    assert added == sorted(added) and 1 in added and 5 in added
    rb = r["tables"][-1]
    ok = [row for row in rb["rows"][1:] if not str(row[-1]).startswith("not estimated")]
    assert len(ok) >= 2 and any(v not in (None, "", "n/a") for v in rb["rows"][0][2:-1])
    assert all(row[2:-1] != rb["rows"][0][2:-1] for row in ok if not row[0].startswith(("Robust", "Model-based"))), \
        "a robustness row repeats the baseline exactly"


def _binary(n=2000, het=0.0, seed=0):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.standard_normal(n), rng.standard_normal(n)
    e = rng.standard_normal(n) * np.exp(het * x1)
    return pd.DataFrame(dict(y=(0.3 + x1 - 0.5 * x2 + e > 0).astype(float), x1=x1, x2=x2))


def _lm_p(df):
    t = M.binary_diag(df, dict(y="y", x=["x1", "x2"], link="probit"), {})[0]
    return [r for r in t["rows"] if r[0].startswith("Heteroskedasticity")][0][2]


def test_binary_heteroskedasticity_test_has_size_and_power():
    rej = np.mean([_lm_p(_binary(seed=s)) < 0.05 for s in range(20)])
    assert rej <= 0.2 and _lm_p(_binary(het=0.5)) < 0.001


def _censored(two_part=False, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    if two_part:
        part = (0.5 + 1.5 * x + rng.standard_normal(n)) > 0
        amt = np.abs(2.0 - 1.0 * x + rng.standard_normal(n)) + 0.1
        y = np.where(part, amt, 0.0)
    else:
        y = np.maximum(0.5 + x + rng.standard_normal(n), 0.0)
    df = pd.DataFrame(dict(y=y, x=x))
    return df


def _cragg_p(df):
    base = getattr(E.BY_ID["tobit"]["fn"], "wrapped", E.BY_ID["tobit"]["fn"])(df, dict(y="y", x=["x"], lower=0))
    t = M.tobit_diag(df, dict(y="y", x=["x"], lower=0), base)[0]
    return [r for r in t["rows"] if r[0].startswith("Cragg")][0][2]


def test_cragg_test_separates_tobit_from_two_part_data():
    assert _cragg_p(_censored()) > 0.01
    assert _cragg_p(_censored(two_part=True)) < 0.001


def test_combining_categories_test():
    rng = np.random.default_rng(0)
    n = 3000
    x = rng.standard_normal(n)
    u = rng.gumbel(size=(n, 3))
    util = np.column_stack([np.zeros(n), 1.0 * x, 1.0 * x]) + u
    y = util.argmax(1).astype(float)
    t = M.multinomial_diag(pd.DataFrame(dict(y=y, x=x)), dict(y="y", x=["x"]), {})[0]
    p = {r[0]: r[2] for r in t["rows"]}
    assert p["Combine categories 1.0 and 2.0 (1 df)"] > 0.01 and p["Combine categories 0.0 and 1.0 (1 df)"] < 0.001


def test_heckman_exclusion_restriction_rows():
    df = pd.read_csv(os.path.join(SITE, E.BY_ID["heckman"]["example"]["file"])) if SITE else None
    if df is None:
        pytest.skip("example data not found; set OES_SITE")
    s = dict(E.BY_ID["heckman"]["example"]["spec"])
    rows = M.heckman_diag(df, s, {})[0]["rows"]
    assert rows[0][0].startswith("Exclusion restrictions") and rows[0][2] < 0.001
    rows = M.heckman_diag(df, dict(s, z=s["x"]), {})[0]["rows"]
    assert "functional form alone" in rows[0][3]


def test_named_key_follows_names_not_order():
    r = {"tables": [{"title": "Posterior inclusion probabilities x", "columns": ["Variable", "PIP"], "rows": [["b", 0.2], ["a", 0.9]]}]}
    assert B.named_key("Posterior inclusion", lambda s: ["a", "b"], 1)(r, {}) == [("a: PIP", 0.9), ("b: PIP", 0.2)]
