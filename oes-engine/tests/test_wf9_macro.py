"""Nine-stage workflows, batch 2: hybrid NKPC, Taylor rule, fiscal multipliers, fiscal reaction and debt sustainability,
high-frequency monetary surprises, oil-market SVAR, crisis early warning, growth accounting, grouped fixed effects and
dynamic panel bias correction. Checks against closed forms and simulated data with known parameters, then the nine-stage
structure of every workflow on its example data."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import oes_engine as E  # noqa: E402
from oes_engine import wf9_macro as M  # noqa: E402
from oes_engine import wf9_panel as P  # noqa: E402

SITE = os.environ.get("OES_SITE", os.path.join(os.path.dirname(__file__), "..", "..", "..", "almamun"))
IDS = ["nkpc", "taylor", "fiscal_mult", "fiscal_react", "hf_surprises", "oil_svar", "ews", "growth_acc", "gfe", "dyn_bias"]


def _example(mid):
    ex = E.BY_ID[mid]["example"]
    p = os.path.join(SITE, ex["file"])
    if not os.path.exists(p):
        pytest.skip("example data not available")
    return E.run(mid, open(p).read(), ex["spec"])


def _table(r, end):
    return next(t for t in r["tables"] if t["title"].endswith(end))


# ------------------------------------------------------------------------------------------------ GMM and IV tools
def test_gmm_just_identified_equals_iv():
    rng = np.random.default_rng(1)
    n = 2000
    z = rng.standard_normal(n)
    u = rng.standard_normal(n)
    x = 0.8 * z + 0.6 * u + rng.standard_normal(n) * 0.3
    y = 1.0 + 0.5 * x + u
    X = np.column_stack([np.ones(n), x])
    Z = np.column_stack([np.ones(n), z])
    b, se, J, pJ, V, e = M._gmm(y, X, Z, L=0, steps=2)
    biv = np.linalg.solve(Z.T @ X, Z.T @ y)
    assert np.allclose(b, biv, atol=1e-10)
    assert abs(b[1] - 0.5) < 0.1 and J == pytest.approx(0, abs=1e-8) and pJ is None


def test_anderson_rubin_accepts_the_true_value_and_rejects_far_values():
    rng = np.random.default_rng(2)
    n = 3000
    z = rng.standard_normal((n, 2))
    u = rng.standard_normal(n)
    x = z @ np.array([0.6, 0.4]) + 0.5 * u + rng.standard_normal(n) * 0.5
    y = 0.7 * x + u
    Zx = np.ones((n, 1))
    assert M._ar_test(y, x[:, None], Zx, z, np.array([0.7]), 0)[1] > 0.01
    assert M._ar_test(y, x[:, None], Zx, z, np.array([2.0]), 0)[1] < 1e-6


# ------------------------------------------------------------------------------------------------ fiscal reaction
def test_bohn_slope_is_recovered_on_simulated_data():
    rng = np.random.default_rng(3)
    T = 80
    d = np.zeros(T)
    pb = np.zeros(T)
    d[0] = 50
    for t in range(1, T):
        pb[t] = -1.0 + 0.06 * d[t - 1] + rng.standard_normal() * 0.5
        d[t] = 1.0 / 1.03 * d[t - 1] * 1.04 - pb[t]
    df = pd.DataFrame({"year": np.arange(T), "pb": pb, "debt": d, "i": 4.0, "g": 3.0})
    r = E.run("fiscal_react", df.iloc[1:].to_csv(index=False), dict(primary_balance="pb", debt="debt", interest="i", growth="g", time="year", boot=99, sims=200))
    rho = next(s["value"] for s in r["summary"] if s["label"].startswith("rho"))
    assert abs(rho - 0.06) < 0.02


def test_threshold_sup_f_finds_a_planted_break():
    rng = np.random.default_rng(4)
    n = 200
    q = rng.uniform(0, 100, n)
    X = np.column_stack([np.ones(n), q])
    y = np.where(q <= 60, 0.0 + 0.01 * q, -3.0 + 0.08 * q) + rng.standard_normal(n) * 0.2
    Fv, gam, _ = M._thresh_sup_f(y, X, q)
    assert 55 < gam < 65 and Fv > 50


# ------------------------------------------------------------------------------------------------ high-frequency surprises
def test_jk_decomposition_adds_up_and_respects_signs():
    rng = np.random.default_rng(5)
    mp = rng.standard_normal(400) * 0.05
    cbi = rng.standard_normal(400) * 0.03
    pc = mp + cbi
    sp = -4 * mp + 3 * cbi + rng.standard_normal(400) * 0.01
    a, b, c, d, nadm = M._jk_rotation(pc, sp)
    assert np.allclose(a + b, pc) and np.allclose(c + d, pc)
    assert np.all((a == 0) | (a * sp <= 0))                         # poor man's MP: opposite signs only
    assert nadm > 0 and np.corrcoef(c, mp)[0, 1] > 0.7 and np.corrcoef(d, cbi)[0, 1] > 0.5


# ------------------------------------------------------------------------------------------------ oil SVAR
def test_oil_restrictions_accept_a_textbook_impact_matrix():
    A = np.array([[-1.0, 0.01, 0.01], [-0.5, 1.0, -0.5], [1.0, 2.0, 1.5]])
    assert M._oil_restr(A[None], False, 0.0258)[0]
    A2 = A.copy()
    A2[0, 1] = 0.2                                                    # supply elasticity 0.1 > bound
    assert not M._oil_restr(A2[None], False, 0.0258)[0]
    assert M._oil_restr(A2[None], False, 0.0258, elastic=False)[0]


# ------------------------------------------------------------------------------------------------ early warning
def test_delong_auc_matches_mann_whitney():
    from scipy import stats
    rng = np.random.default_rng(6)
    y = rng.integers(0, 2, 300).astype(bool)
    s = rng.standard_normal(300) + 0.8 * y
    auc, se = M._auc_delong(y, s)
    U = stats.mannwhitneyu(s[y], s[~y]).statistic
    assert auc == pytest.approx(U / (y.sum() * (~y).sum()), abs=1e-12)
    assert 0 < se < 0.05


# ------------------------------------------------------------------------------------------------ growth accounting
def test_growth_accounting_recovers_planted_tfp_growth():
    rng = np.random.default_rng(7)
    rows = []
    for u in range(12):
        K, L, h, A = 100.0, 50.0, 2.0, 1.0
        gA = 0.01 + 0.002 * u
        for t in range(40):
            Y = A * K ** (1 / 3) * (h * L) ** (2 / 3)
            rows.append((f"c{u}", 1980 + t, Y, K, L, h))
            K *= 1.03 + rng.uniform(-0.01, 0.01)
            L *= 1.01
            h *= 1.005
            A *= np.exp(gA)
    df = pd.DataFrame(rows, columns=["c", "t", "Y", "K", "L", "h"])
    r = E.run("growth_acc", df.to_csv(index=False), dict(unit="c", time="t", output="Y", capital="K", labor="L", human_capital="h", alpha=1 / 3))
    med = next(s["value"] for s in r["summary"] if s["label"] == "Median TFP contribution")
    assert med == pytest.approx(100 * np.median([0.01 + 0.002 * u for u in range(12)]), abs=0.02)


# ------------------------------------------------------------------------------------------------ grouped fixed effects
def test_gfe_recovers_two_planted_groups():
    rng = np.random.default_rng(8)
    Nn, T = 60, 10
    g = np.r_[np.zeros(30, int), np.ones(30, int)]
    paths = np.array([np.linspace(0, 1, T), np.linspace(1, -1, T)])
    X = rng.standard_normal((T, Nn))
    Y = 0.5 * X + paths[g].T + rng.standard_normal((T, Nn)) * 0.2
    obj, th, grp, alpha = P._gfe(Y, [X], 2, 20, np.random.default_rng(0))
    agree = max(np.mean(grp == g), np.mean(grp == 1 - g))
    assert agree == 1.0 and abs(th[0] - 0.5) < 0.03


# ------------------------------------------------------------------------------------------------ dynamic panel bias
def test_nickell_bias_formula_matches_simulation():
    rng = np.random.default_rng(9)
    Nn, T, rho = 2000, 6, 0.5
    y = np.zeros((Nn, T + 1))
    a = rng.standard_normal(Nn)
    y[:, 0] = a / (1 - rho) + rng.standard_normal(Nn) / np.sqrt(1 - rho ** 2)
    for t in range(1, T + 1):
        y[:, t] = a + rho * y[:, t - 1] + rng.standard_normal(Nn)
    Y, Yl = y[:, 1:], y[:, :-1]
    Yd, Yld = Y - Y.mean(1, keepdims=True), Yl - Yl.mean(1, keepdims=True)
    rfe = float((Yd * Yld).sum() / (Yld ** 2).sum())
    assert rfe - rho == pytest.approx(P._nickell_bias(rho, T), abs=0.02)


def test_bias_corrected_lsdv_moves_towards_the_truth():
    rng = np.random.default_rng(10)
    Nn, T, rho = 150, 7, 0.6
    rows = []
    for i in range(Nn):
        a = rng.standard_normal()
        yy = a / (1 - rho)
        for t in range(T + 1):
            x = rng.standard_normal()
            yy = a + rho * yy + 0.5 * x + rng.standard_normal()
            rows.append((i, t, yy, x))
    df = pd.DataFrame(rows, columns=["i", "t", "y", "x"])
    r = E.run("dyn_bias", df.to_csv(index=False), dict(y="y", x=["x"], unit="i", time="t", time_effects="no", boot=60))
    s = {x["label"]: x["value"] for x in r["summary"]}
    assert abs(s["rho bias-corrected LSDV"] - rho) < abs(s["rho LSDV"] - rho)
    assert s["rho LSDV"] < rho < s["rho OLS"]


# ------------------------------------------------------------------------------------------------ every workflow, nine stages
@pytest.mark.parametrize("mid", IDS)
def test_workflow_has_nine_stages_and_valid_json(mid):
    if os.environ.get("OES_FAST") and mid in E.SLOW:
        pytest.skip("slow model skipped with OES_FAST=1")
    r = _example(mid)
    stages = {int(t["title"].split(",")[0].split()[1]) for t in r["tables"] if t["title"].startswith("Stage ")}
    assert stages == set(range(1, 10))
    assert all(t["title"].startswith("Stage ") for t in r["tables"])
    for t in r["tables"]:
        assert all(len(row) == len(t["columns"]) for row in t["rows"]), t["title"]
    rules = [t for t in r["tables"] if t["columns"][-1] == "Rule: what to do next"]
    assert rules and all(row[-1] for t in rules for row in t["rows"])
    kit = " ".join(row[1] for t in r["tables"] if t["title"].endswith("Text for the paper") for row in t["rows"])
    assert len(kit) > 300
    rep = _table(r, "Reproducibility record")
    assert any(row[0] == "Example dataset" and row[1].endswith(".csv") for row in rep["rows"])
    json.dumps(r, allow_nan=False)


def test_hf_policy_factor_reproduces_the_published_jk_factor_scale():
    r = _example("hf_surprises")
    t = _table(r, "Policy factor and its decomposition")
    assert t["rows"][0][2] == pytest.approx(0.0656, abs=0.002)        # standard deviation scaled to ED4


def test_growth_accounting_matches_pwt_tfp():
    r = _example("growth_acc")
    row = next(rw for rw in _table(r, "Diagnostics of the residual")["rows"] if rw[0].startswith("Correlation of own TFP"))
    assert row[1] > 0.95
