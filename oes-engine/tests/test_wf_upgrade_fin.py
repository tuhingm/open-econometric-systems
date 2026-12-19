"""Finance, productivity and spatial, and nonparametric and robust models with the full paper chain added (batch 9):
the model's own tables stay first and unchanged, then pre-tests, diagnostics and robustness."""
import os
import re

import numpy as np
import pandas as pd
import pytest

import oes_engine as E
from oes_engine import wf_upgrade_fin as F

SITE = os.environ.get("OES_SITE", "")
IDS = sorted(F.CONFIG)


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


def test_batch9_models_are_wrapped():
    assert len(F.CONFIG) == 19
    for mid in IDS:
        assert getattr(E.BY_ID[mid]["fn"], "wrapped", None) is not None
        assert F.CONFIG[mid].get("add_only")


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


def test_ols_tests_detect_heteroskedasticity():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(2000)
    X = np.column_stack([np.ones(2000), x])
    p0 = F.ols_tests(1 + x + rng.standard_normal(2000), X, "t", "")["rows"][1][2]
    p1 = F.ols_tests(1 + x + rng.standard_normal(2000) * np.exp(x), X, "t", "")["rows"][1][2]
    assert p0 > 0.01 and p1 < 0.001


def test_pvalue_distribution_under_the_null_is_flat():
    rng = np.random.default_rng(1)
    df = pd.DataFrame(dict(p=rng.uniform(size=5000)))
    t = F.fdr_pre(df, dict(p="p"))[1]
    for row in t["rows"]:
        assert abs(row[2] - row[3]) < 0.03
