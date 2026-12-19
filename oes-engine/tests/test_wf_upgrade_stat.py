"""The Statistics Division with the full chain added (batch 10): the procedure's own tables stay first and unchanged,
then pre-tests, a check by a test with other assumptions, and robustness."""
import os
import re

import numpy as np
import pandas as pd
import pytest

import oes_engine as E
from oes_engine import wf_upgrade_stat as F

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


def test_batch10_models_are_wrapped():
    assert len(F.CONFIG) == 32
    for mid in IDS:
        assert getattr(E.BY_ID[mid]["fn"], "wrapped", None) is not None
        assert F.CONFIG[mid].get("add_only")


@pytest.mark.parametrize("mid", IDS)
def test_chain_keeps_the_model_tables(mid):
    ex = E.BY_ID[mid]["example"]
    path = os.path.join(SITE, ex["file"]) if ex.get("file") else os.devnull
    if not os.path.exists(path):
        pytest.skip("example data not found; set OES_SITE")
    r = _run(mid, path, ex)
    assert "error" not in r, r.get("error")
    raw = unwrapped_run(mid, path, ex)
    own = r["tables"][:len(raw["tables"])]
    assert [t["title"] for t in own] == [t["title"] for t in raw["tables"]]
    assert _same([t["rows"] for t in own], [t["rows"] for t in raw["tables"]])
    added = [int(re.match(r"Step (\d)", t["title"]).group(1)) for t in r["tables"][len(own):]]
    assert added == sorted(added) and 5 in added and (1 in added or E.BY_ID[mid].get("nodata"))
    rb = r["tables"][-1]
    ok = [row for row in rb["rows"][1:] if not str(row[-1]).startswith("not estimated")]
    assert len(ok) >= 2 and any(v not in (None, "", "n/a") for v in rb["rows"][0][2:-1])
    assert all(row[2:-1] != rb["rows"][0][2:-1] for row in ok if not row[0].startswith(("Robust", "Model-based"))), \
        "a robustness row repeats the baseline exactly"


def test_normality_table_flags_skewed_groups():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(dict(y=np.r_[rng.standard_normal(200), rng.exponential(size=200)], g=["a"] * 200 + ["b"] * 200))
    rows = {r[0]: r for r in F.normality_by_group(df, "y", "g")["rows"]}
    assert rows["a"][3] > 0.01 and rows["b"][3] < 0.001


def test_outliers_are_removed_within_groups():
    df = pd.DataFrame(dict(y=[1.0, 1.1, 0.9, 1.0, 50.0, 10.0, 10.2, 9.8, 10.1, 9.9], g=["a"] * 5 + ["b"] * 5))
    (label, d, _), = F._without_outliers(df, {}, ["y"], "g")
    assert len(d) == 9 and 50.0 not in d["y"].tolist()


def test_rank_check_agrees_with_scipy():
    rng = np.random.default_rng(2)
    df = pd.DataFrame(dict(y=np.r_[rng.standard_normal(30), rng.standard_normal(30) + 1], g=["a"] * 30 + ["b"] * 30))
    rows = F.rank_check("mann_whitney")(df, dict(y="y", group="g"), {})[0]["rows"]
    from scipy import stats
    assert abs(rows[0][2] - stats.ttest_ind(df.y[:30], df.y[30:], equal_var=False).pvalue) < 1e-3
