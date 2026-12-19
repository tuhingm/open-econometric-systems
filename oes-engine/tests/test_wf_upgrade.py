"""The 21 models upgraded to the full paper chain: steps, robustness re-runs and the added diagnostics."""
import os
import re

import numpy as np
import pandas as pd
import pytest

import oes_engine as E
from oes_engine import wf_upgrade as U

SITE = os.environ.get("OES_SITE", "")
FAST = ["bvar", "favar", "tvar", "pvar", "ms_reg", "msvar", "mspvar", "arima", "cointegration", "str", "tar", "iv_gmm", "pcoint", "amg", "csardl"]


def example(mid):
    ex = E.BY_ID[mid]["example"]
    path = os.path.join(SITE, ex["file"])
    if not os.path.exists(path):
        pytest.skip("example data not found; set OES_SITE")
    spec = dict(ex["spec"])
    if ex.get("ops"):
        spec["ops"] = ex["ops"]
    return E.run(mid, open(path).read(), spec)


def steps_of(r):
    return [int(re.match(r"Step (\d)", t["title"]).group(1)) for t in r["tables"]]


def test_all_configured_models_are_wrapped():
    assert len(U.CONFIG) >= 21
    for mid in U.CONFIG:
        assert getattr(E.BY_ID[mid]["fn"], "wrapped", None) is not None


@pytest.mark.parametrize("mid", FAST)
def test_upgraded_model_keeps_its_tables_and_adds_the_steps(mid):
    r = example(mid)
    assert "error" not in r, r.get("error")
    ex = E.BY_ID[mid]["example"]
    raw = E.BY_ID[mid]["fn"].wrapped(E.prepare(E.read_csv(open(os.path.join(SITE, ex["file"])).read()), ex.get("ops")), dict(ex["spec"]))
    own = r["tables"][:len(raw["tables"])]                                          # the model's own tables come first, untouched
    assert not any(t["title"].startswith("Step ") for t in own) and all(t["title"].startswith("Step ") for t in r["tables"][len(own):])
    assert [t["title"] for t in own] == [t["title"] for t in raw["tables"]] and [t["rows"] for t in own] == [t["rows"] for t in raw["tables"]]
    added = [int(re.match(r"Step (\d)", t["title"]).group(1)) for t in r["tables"] if t["title"].startswith("Step ")]
    assert added == sorted(added) and 5 in added
    rb = [t for t in r["tables"] if t["title"].endswith("Robustness of the main results")]
    assert len(rb) == 1 and rb[0]["rows"][0][0] == "Baseline" and len(rb[0]["rows"]) >= 3
    estimated = [row for row in rb[0]["rows"][1:] if not str(row[-1]).startswith("not estimated")]
    assert len(estimated) >= 2


def test_baseline_row_matches_the_estimation():
    r = example("str")
    rb = [t for t in r["tables"] if t["title"].endswith("Robustness of the main results")][0]
    cols = rb["columns"]
    assert rb["rows"][0][cols.index("gamma")] == U.summary_val(r, "gamma")


def test_show_still_finds_tables_by_their_old_titles():
    r = example("arima")
    assert E.tables(r, "Unit-root tests") and E.tables(r, "Robustness of the main results") and E.tables(r, "Step 5")


def test_halves_split_time_and_units():
    df = pd.DataFrame({"u": np.repeat(list("abcd"), 10), "t": np.tile(np.arange(10), 4), "y": np.arange(40.0)})
    (l1, d1, _), (l2, d2, _) = U.halves(df, {"time": "t", "unit": "u"})
    assert set(d1.t) == set(range(5)) and set(d2.t) == set(range(5, 10))
    (l1, d1, _), (l2, d2, _) = U.halves(df, {"time": "t", "unit": "u"}, "units")
    assert set(d1.u) == {"a", "c"} and set(d2.u) == {"b", "d"}


def test_tar_residuals_come_from_the_estimated_regimes():
    rng = np.random.default_rng(0)
    T = 500
    y = np.zeros(T)
    for t in range(1, T):
        y[t] = (0.8 * y[t - 1] if y[t - 1] < 0 else 0.2 * y[t - 1]) + rng.standard_normal()
    df = pd.DataFrame({"t": np.arange(T), "y": y})
    spec = dict(y="y", time="t", ar_lags=1, delay=1, boot=0)
    base = {"summary": [{"label": "Delay", "value": 1}], "tables": [{"title": "Estimated thresholds", "columns": ["", "Threshold"], "rows": [["1", 0.0]]}]}
    tab = U.tar_diag(df, spec, base)[0]
    lb = [row for row in tab["rows"] if row[0].startswith("Ljung-Box")][0]
    assert lb[2] > 0.01                                          # the true regimes leave white-noise residuals


def test_fourier_unit_root_page_is_removed_but_its_code_remains():
    assert "fourier_ur" not in E.BY_ID
    from oes_engine import ts_more
    assert callable(ts_more.fourier_ur)
