"""The policy-optimisation models: every example runs all five steps, and key results match independent checks."""
import pathlib
import numpy as np
import pytest
import oes_engine as E
from oes_engine import opt_models

SITE = pathlib.Path(__import__("os").environ.get("OES_SITE", "/home/claude/almamun"))


def run(mid):
    m = E.BY_ID[mid]
    r = E.run(mid, (SITE / m["example"]["file"]).read_text(), dict(m["example"]["spec"]))
    assert "error" not in r, r.get("error")
    return r


def table(r, title):
    return next(t for t in r["tables"] if t["title"].endswith(title))


@pytest.mark.parametrize("mid", [m["id"] for m in opt_models.MODELS])
def test_five_steps(mid):
    r = run(mid)
    assert {int(t["title"][5]) for t in r["tables"]} == {1, 2, 3, 4, 5}


def test_algorithms_agree():
    a, b = (dict((s["label"], s["value"]) for s in run(m)["summary"]) for m in ("opt_gd", "opt_newton"))
    assert a["Loss"] == pytest.approx(b["Loss"], abs=1e-3)


def test_linear_programme():
    r = run("opt_lp")
    assert r["summary"][0]["value"] == pytest.approx(1600)
    for row in table(r, "Shadow price checked by re-solving")["rows"]:
        assert row[1] == pytest.approx(row[2], abs=1e-4)


def test_integer_against_enumeration():
    import itertools, pandas as pd
    d = pd.read_csv(SITE / "oes/examples/opt_integer.csv")
    best = max(np.dot(x, d.benefit) for x in itertools.product((0, 1), repeat=len(d)) if np.dot(x, d.cost) <= 100)
    assert run("opt_integer")["summary"][0]["value"] == pytest.approx(best)


@pytest.mark.parametrize("mid", [m["id"] for m in opt_models.MODELS])
def test_explains_itself(mid):
    r = run(mid)
    assert [k for k, _ in r["explain"]] == ["The question", "Why we optimise", "The answer", "What optimising gains"]
    assert all(v and "nan" not in v.split() for _, v in r["explain"])


def test_optimised_rule_beats_historical():
    r = run("opt_newton")
    hist, best = table(r, "Comparison with the rule that fits the historical data")["rows"]
    assert best[3] < 0.8 * hist[3]


def test_integer_beats_ratio_ranking():
    rows = dict((a[0], a[1]) for a in table(run("opt_integer"), "Comparison")["rows"])
    assert rows["Integer programme"] > rows["Rank by benefit-cost ratio"]
