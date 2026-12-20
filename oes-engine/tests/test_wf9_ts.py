"""Nine-stage workflows, batch 1: cointegration with breaks, seasonal unit roots, HAR, jumps, SV with leverage,
GARCH-MIDAS, density forecasts, real-time revisions, the ACM term premium and exchange-rate forecasting.
Checks against closed forms, numerical integration, published constants and simulated data with known parameters,
then the nine-stage structure of every workflow on its example data."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import oes_engine as E  # noqa: E402
from oes_engine import _breaks_coint as BC  # noqa: E402
from oes_engine import _svlev as SV  # noqa: E402
from oes_engine import wf9_ts as M  # noqa: E402

SITE = os.environ.get("OES_SITE", os.path.join(os.path.dirname(__file__), "..", "..", "..", "almamun"))
IDS = ["coint_breaks", "seasonal_coint", "har_rv", "jumps", "sv_leverage", "garch_midas", "density_fc", "realtime_rev", "acm_tp", "fx_rw"]


def _example(mid):
    ex = E.BY_ID[mid]["example"]
    p = os.path.join(SITE, ex["file"])
    if not os.path.exists(p):
        pytest.skip("example data not available")
    return E.run(mid, open(p).read(), ex["spec"])


# ------------------------------------------------------------------------------------------------ scoring rules
@pytest.mark.parametrize("y,m,s", [(0.3, 0.0, 1.0), (-2.0, 0.5, 2.0), (5.0, 1.0, 0.7)])
def test_crps_normal_matches_numerical_integration(y, m, s):
    num = integrate.quad(lambda z: (stats.norm.cdf(z, m, s) - (z >= y)) ** 2, -50, 50, points=[y], limit=200)[0]
    assert M._crps_norm(np.array([y]), m, s)[0] == pytest.approx(num, abs=1e-6)


@pytest.mark.parametrize("y,m,s,nu", [(0.3, 0.0, 1.0, 5.0), (-2.0, 0.5, 2.0, 3.0), (5.0, 1.0, 0.7, 10.0)])
def test_crps_student_t_matches_numerical_integration(y, m, s, nu):
    num = integrate.quad(lambda z: (stats.t.cdf(z, nu, m, s) - (z >= y)) ** 2, -2000, 2000, points=[y], limit=500)[0]
    assert M._crps_t(np.array([y]), m, s, nu)[0] == pytest.approx(num, rel=1e-4)


# ------------------------------------------------------------------------------------------------ jumps
def test_lee_mykland_constants_follow_the_paper():
    rng = np.random.default_rng(3)
    r = rng.standard_normal(5000)
    L, rej, xi, beta = M._lm_test(r, 16, 0.01)
    assert beta == pytest.approx(-np.log(-np.log(0.99)))
    assert rej.mean() < 0.01                          # size under the null of no jumps is below alpha (it is a max test)
    r[2500] = 25.0                                    # a planted jump is found
    _, rej2, _, _ = M._lm_test(r, 16, 0.01)
    assert rej2[2500]


# ------------------------------------------------------------------------------------------------ seasonal unit roots
def test_hegy_null_matches_published_critical_values():
    """HEGY (1990) Table 1a, constant + seasonal dummies + trend, T = 200: t(pi1) 5% about -3.53, F(pi3, pi4) 5% about 6.6."""
    cv = M._hegy_null(200, 0, "cst", 600, np.random.default_rng(7))
    assert cv["t1"][1] == pytest.approx(-3.53, abs=0.2)
    assert cv["F34"][1] == pytest.approx(6.6, abs=0.8)


def test_hegy_detects_stationary_seasonality():
    rng = np.random.default_rng(11)
    e = rng.standard_normal(400)
    y = np.zeros(400)
    for t in range(4, 400):
        y[t] = 0.3 * y[t - 4] + e[t]
    r = M._hegy(y, 0, "cs")
    assert r["F34"] > 20 and r["t2"] < -5 and r["t1"] < -5


# ------------------------------------------------------------------------------------------------ breaks
def test_maki_critical_values_are_the_published_table():
    assert BC.maki_cv(1, 1, 0)[1] == pytest.approx(BC.MAKI_TABLE[0][0][0][1])
    assert BC.maki_cv(5, 1, 0) is None


def test_maki_finds_a_planted_regime_shift():
    rng = np.random.default_rng(5)
    T = 200
    x = np.cumsum(rng.standard_normal(T))
    beta = np.where(np.arange(T) < 100, 1.0, 2.0)
    y = 1 + beta * x + rng.standard_normal(T) * 0.5
    tau, pos, lag, _ = BC.maki_test(y, x[:, None], 1, 2, 0.15, "bic", 4)
    assert tau < BC.maki_cv(1, 1, 2)[1]               # rejects no cointegration at 5%
    assert abs(pos[0] - 100) <= 6


# ------------------------------------------------------------------------------------------------ SV with leverage
def test_sv_leverage_sampler_recovers_simulated_parameters():
    rng = np.random.default_rng(2)
    T, mu, phi, sig, rho = 1500, -0.5, 0.95, 0.25, -0.6
    h = np.zeros(T)
    h[0] = mu
    y = np.zeros(T)
    for t in range(T):
        e = rng.standard_normal()
        y[t] = np.exp(h[t] / 2) * e
        if t + 1 < T:
            eta = rho * e + np.sqrt(1 - rho ** 2) * rng.standard_normal()
            h[t + 1] = mu + phi * (h[t] - mu) + sig * eta
    prior = dict(mu=(0.0, 10.0), phi=(5.0, 1.5), sigma=1.0, rho=(4.0, 4.0))
    out = SV.sample(y, 1200, 500, prior, True, seed=4)
    m = out["theta"].mean(0)
    assert m[1] == pytest.approx(phi, abs=0.04)
    assert m[3] == pytest.approx(rho, abs=0.25) and m[3] < 0
    assert np.corrcoef(out["h_mean"], h)[0, 1] > 0.7


def test_omori_mixture_matches_log_chi2():
    w, m, v = SV.P, SV.MEAN, SV.VAR
    assert np.sum(w) == pytest.approx(1, abs=1e-4)
    mean = np.sum(w * m)
    var = np.sum(w * (v + m ** 2)) - mean ** 2
    assert mean == pytest.approx(-1.2704, abs=0.01)   # E log chi2_1
    assert var == pytest.approx(np.pi ** 2 / 2, abs=0.03)


# ------------------------------------------------------------------------------------------------ forecasting tests
def test_clark_west_reduces_to_mspe_difference_plus_adjustment():
    rng = np.random.default_rng(8)
    y = rng.standard_normal(300)
    f_ = 0.3 * rng.standard_normal(300)
    t, p = M._clark_west(y, f_)
    adj = y ** 2 - ((y - f_) ** 2 - f_ ** 2)
    assert t == pytest.approx(adj.mean() / np.sqrt(adj.var() / len(adj)), rel=1e-10)
    assert 0 < p < 1


# ------------------------------------------------------------------------------------------------ revisions
def _triangle(kind, T=160, V=80, seed=0):
    """Vintages of a quarterly level series whose first release is either an efficient forecast (news) or the truth plus noise."""
    rng = np.random.default_rng(seed)
    g = 2 + 2 * rng.standard_normal(T)                       # true growth, % annualized
    first = g + (rng.standard_normal(T) if kind == "noise" else 0)
    if kind == "news":                                      # truth = release + independent news
        first = g.copy()
        g = first + rng.standard_normal(T)
    L = np.full((T, V), np.nan)
    for v in range(V):
        end = T - V + v                                     # vintage v ends at observation end
        gv = g.copy()
        gv[end] = first[end]                                # the newest observation shows its first release
        lev = 100 * np.exp(np.cumsum(gv / 400))
        L[:end + 1, v] = lev[:end + 1]
    cols = [f"v{v:03d}" for v in range(V)]
    df = pd.DataFrame(L, columns=cols)
    df.insert(0, "date", [f"{1980 + t // 4}Q{t % 4 + 1}" for t in range(T)])
    return df


@pytest.mark.parametrize("kind", ["news", "noise"])
def test_news_and_noise_tests_on_simulated_vintages(kind):
    r = E.run("realtime_rev", _triangle(kind).to_csv(index=False), dict(time="date", final=2))
    tab = next(t for t in r["tables"] if "news and noise" in t["title"])
    row_news = next(x for x in tab["rows"] if x[0].startswith("Release 1: news"))
    row_noise = next(x for x in tab["rows"] if x[0].startswith("Release 1: noise"))
    if kind == "news":
        assert row_news[2] > 0.01 and row_noise[2] < 0.01
    else:
        assert row_news[2] < 0.01 and row_noise[2] > 0.01


# ------------------------------------------------------------------------------------------------ ACM
def test_acm_prices_simulated_affine_yields_without_error():
    """Yields generated by a Gaussian affine model are priced back by the ACM regressions with small errors."""
    rng = np.random.default_rng(9)
    T, K = 400, 3
    mats = np.arange(1, 121)
    Phi = np.diag([0.98, 0.9, 0.8])
    X = np.zeros((T, K))
    for t in range(1, T):
        X[t] = Phi @ X[t - 1] + 0.1 * rng.standard_normal(K)
    load = np.column_stack([np.ones(120), (1 - np.exp(-0.06 * mats)) / (0.06 * mats), (1 - np.exp(-0.06 * mats)) / (0.06 * mats) - np.exp(-0.06 * mats)])
    Y = (4 + X @ load.T) / 1200
    out = M._acm(Y, [6, 12, 24, 36, 60, 84, 120], K)
    err = (out["yfit"] - Y) * 1200 * 100                                                 # basis points
    assert np.sqrt(np.mean(err ** 2)) < 5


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
    assert rules and all(row[-1] for t in rules for row in t["rows"])      # every test sends the user somewhere
    kit = " ".join(row[1] for t in r["tables"] if t["title"].endswith("Text for the paper") for row in t["rows"])
    assert len(kit) > 300
    rep = next(t for t in r["tables"] if t["title"].endswith("Reproducibility record"))
    assert any(row[0] == "Example dataset" and row[1].endswith(".csv") for row in rep["rows"])
    json.dumps(r, allow_nan=False)


def test_show_finds_a_stage_by_prefix(capsys):
    r = _example("fx_rw")
    E.show(r, "Stage 7")
    out = capsys.readouterr().out
    assert "Out-of-sample comparison" in out and "Stage 2" not in out
