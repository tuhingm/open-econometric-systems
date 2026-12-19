"""Panel estimators and panel tests with the full paper chain added (batch 6): the model's own tables stay first and
unchanged, then pre-tests, diagnostics and robustness."""
import os
import re

import numpy as np
import pandas as pd
import pytest

import oes_engine as E
from oes_engine import wf_upgrade_panel as P

SITE = os.environ.get("OES_SITE", "")
IDS = ["pols", "fd", "fedk", "pcse", "fgls", "diff_gmm", "sys_gmm", "mg", "pmg", "pfmols", "gvar", "plp", "pthresh", "cre", "ife", "twfe",
       "dpthresh", "spatial", "punitroot", "dh_causality"]


def example(mid):
    ex = E.BY_ID[mid]["example"]
    path = os.path.join(SITE, ex["file"])
    if not os.path.exists(path):
        pytest.skip("example data not found; set OES_SITE")
    spec = dict(ex["spec"])
    if ex.get("ops"):
        spec["ops"] = ex["ops"]
    return E.run(mid, open(path).read(), spec), ex, path


def test_batch6_models_are_wrapped():
    assert len(P.CONFIG) == 24
    for mid in P.CONFIG:
        assert getattr(E.BY_ID[mid]["fn"], "wrapped", None) is not None


@pytest.mark.parametrize("mid", IDS)
def test_panel_chain_keeps_the_model_tables(mid):
    r, ex, path = example(mid)
    assert "error" not in r, r.get("error")
    raw = E.BY_ID[mid]["fn"].wrapped(E.prepare(E.read_csv(open(path).read()), ex.get("ops")), dict(ex["spec"]))
    own = r["tables"][:len(raw["tables"])]
    assert [t["title"] for t in own] == [t["title"] for t in raw["tables"]] and [t["rows"] for t in own] == [t["rows"] for t in raw["tables"]]
    added = [int(re.match(r"Step (\d)", t["title"]).group(1)) for t in r["tables"][len(own):]]
    assert added == sorted(added) and 1 in added and 5 in added
    rb = r["tables"][-1]
    ok = [row for row in rb["rows"][1:] if not str(row[-1]).startswith("not estimated")]
    assert len(ok) >= 2 and any(v not in (None, "") for v in rb["rows"][0][2:-1])


def _panel(N=40, T=12, rho=0.0, het=False, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(N):
        a = rng.standard_normal()
        e_prev = 0.0
        sd = 0.5 + 2.0 * (i % 2) if het else 1.0
        for t in range(T):
            x = rng.standard_normal()
            e = rho * e_prev + sd * rng.standard_normal()
            e_prev = e
            rows.append(dict(u=i, t=t, x=x, y=a + 0.5 * x + e))
    return pd.DataFrame(rows)


def test_wooldridge_test_has_size_and_power():
    s = dict(y="y", x=["x"], unit="u", time="t")
    p0 = [r for r in P.panel_diag_rows(_panel(rho=0.0), s, "y", ["x"]) if r[0].startswith("Wooldridge")][0][2]
    p1 = [r for r in P.panel_diag_rows(_panel(rho=0.6), s, "y", ["x"]) if r[0].startswith("Wooldridge")][0][2]
    assert p0 > 0.05 and p1 < 0.001


def test_groupwise_heteroskedasticity_test_has_size_and_power():
    s = dict(y="y", x=["x"], unit="u", time="t")
    p0 = [r for r in P.panel_diag_rows(_panel(), s, "y", ["x"]) if r[0].startswith("Groupwise")][0][2]
    p1 = [r for r in P.panel_diag_rows(_panel(het=True), s, "y", ["x"]) if r[0].startswith("Groupwise")][0][2]
    assert p0 > 0.01 and p1 < 0.001


def test_short_panels_skip_unit_root_tests():
    titles = [t["title"] for t in P.panel_pre(_panel(T=6), dict(y="y", x=["x"], unit="u", time="t"))]
    assert not any("unit-root" in t for t in titles)
    titles = [t["title"] for t in P.panel_pre(_panel(T=20), dict(y="y", x=["x"], unit="u", time="t"))]
    assert any("unit-root" in t for t in titles)


def test_robustness_rows_apply_their_own_change():
    r, ex, path = example("cre")
    rb = r["tables"][-1]
    rows = {row[0]: row[2:-1] for row in rb["rows"]}
    assert rows["Without time effects"] != rows["Baseline"]                 # the variant's spec is the one estimated
