"""The 50 paper workflows added in December 2026: each runs through run() on simulated data, has the five steps,
and, where the simulation fixes a true value, recovers it."""
import pathlib
import sys

import pytest

import oes_engine as E
from oes_engine.wf_new_specs import SPECS

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import make_examples_2027 as G  # noqa: E402


def test_fifty_workflows_are_registered_once():
    assert len(SPECS) == 50 and set(SPECS) == set(G.GEN)
    ids = [m["id"] for m in E.MODELS + E.STAT_MODELS]
    assert len(ids) == len(set(ids)) and set(SPECS) <= set(ids)


@pytest.mark.parametrize("mid", sorted(SPECS))
def test_workflow(mid):
    r = E.run(mid, G.make(mid).to_csv(index=False), dict(SPECS[mid]))
    assert "error" not in r, r.get("error")
    assert sorted({int(t["title"][5]) for t in r["tables"]}) == [1, 2, 3, 4, 5]
    robust = r["tables"][-1]["rows"]
    assert len(robust) >= 3 and not [row for row in robust if str(row[-1]).startswith("not estimated")]
    for field in E.BY_ID[mid]["fields"]:
        if field.get("required"):
            assert field["key"] in SPECS[mid], field["key"]
    if mid in G.TRUTH:
        label, value, tol = G.TRUTH[mid]
        got = {x["label"]: x["value"] for x in r["summary"]}[label]
        assert abs(got - value) <= tol, (label, got, value)
