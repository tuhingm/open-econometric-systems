"""Validation of the batch-2 macro workflows (nowcasting, MIDAS, HLW r-star, UC-SV, BN filter, MS dynamic factor model)
against closed forms, simulated data with known parameters, and identities the methods must satisfy."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from oes_engine import wf_trend as WT  # noqa: E402
from oes_engine import diagnostics as D  # noqa: E402

SITE = os.environ.get("OES_SITE", os.path.join(os.path.dirname(__file__), "..", "..", "..", "almamun"))
EX = os.path.join(SITE, "time-series-guide", "examples")
FAST = os.environ.get("OES_FAST") == "1"


def _ex(name):
    p = os.path.join(EX, name)
    if not os.path.exists(p):
        pytest.skip("example data not available")
    return pd.read_csv(p)


def _rows(r, start):
    return [t for t in r["tables"] if t["title"].startswith(start) or start in t["title"]]


# ----------------------------------------------------------------------------------------------------------- UC-SV
def test_ksc_mixture_matches_log_chi2_moments():
    m = (WT.KSC_P * WT.KSC_M).sum()
    v = (WT.KSC_P * (WT.KSC_V + WT.KSC_M ** 2)).sum() - m ** 2
    assert abs(WT.KSC_P.sum() - 1) < 1e-4
    assert abs(m - (-1.2704)) < 1e-3                   # E log chi2(1)
    assert abs(v - np.pi ** 2 / 2) < 1e-3              # Var log chi2(1)


def test_precision_sampler_mean_equals_kalman_smoother():
    import statsmodels.api as sm
    rng = np.random.default_rng(1)
    T = 120
    x = np.cumsum(0.3 * rng.standard_normal(T))
    y = x + rng.standard_normal(T)
    q, r = 0.09, 1.0
    draws = np.array([WT._rw_state(y, np.full(T, r), q, 0.0, 1e6, rng) for _ in range(3000)])
    mod = sm.tsa.UnobservedComponents(y, "llevel")
    ks = mod.smooth([r, q]).smoothed_state[0]
    assert np.max(np.abs(draws.mean(0) - ks)) < 0.06
    # time-varying version with constant inputs gives the same answer
    draws2 = np.array([WT._rw_state_tv(y, np.full(T, r), np.full(T, q), 0.0, 1e6, rng) for _ in range(3000)])
    assert np.max(np.abs(draws2.mean(0) - ks)) < 0.06


def _sim_ucsv(T, seed, gamma=0.2):
    rng = np.random.default_rng(seed)
    he = np.log(0.3) + np.cumsum(gamma * rng.standard_normal(T))
    hn = np.log(0.8) + np.cumsum(gamma * rng.standard_normal(T))
    tau = 2 + np.cumsum(np.exp(he / 2) * rng.standard_normal(T))
    pi = tau + np.exp(hn / 2) * rng.standard_normal(T)
    return pi, tau


def test_ucsv_gibbs_and_particle_filter_recover_simulated_trend():
    pi, tau = _sim_ucsv(250, 3)
    rng = np.random.default_rng(0)
    taus, ses, sns = WT.ucsv_gibbs(pi, 0.2, 600, 300, rng)
    est = np.median(taus, 0)
    assert np.corrcoef(est, tau)[0, 1] > 0.8
    assert np.sqrt(np.mean((est - tau) ** 2)) < np.sqrt(np.mean((pi - tau) ** 2))   # the trend beats raw inflation
    pf, _, _ = WT.ucsv_particle_filter(pi, 0.2, 1500, rng)
    assert np.corrcoef(pf[10:], tau[10:])[0, 1] > 0.6
    assert np.mean((pf - tau) ** 2) < 0.5 * np.mean((pi - tau) ** 2)    # even the real-time trend beats raw inflation
    assert np.mean((est - tau) ** 2) < np.mean((pf - tau) ** 2)       # two-sided beats one-sided


def test_ucsv_example_runs():
    df = _ex("macro_quarterly.csv")
    r = WT.ucsv(df, dict(y="pce_inflation", time="date", draws=400 if FAST else 2000, burn=200 if FAST else 1000, particles=500))
    s = {x["label"]: x["value"] for x in r["summary"]}
    assert 0.5 < s["Trend in 2019Q3"] < 3.0
    assert len(_rows(r, "Step 5")) >= 3


# ----------------------------------------------------------------------------------------------------------- BN filter
def test_bn_ar1_closed_form():
    rng = np.random.default_rng(2)
    dy = 0.7 + rng.standard_normal(200)
    phi = 0.4
    c = WT._bn_cycle_from_ar(dy, 0.7, np.array([phi]))
    assert np.allclose(c, -phi / (1 - phi) * (dy - 0.7))


def test_bn_imposes_delta_and_matches_ols_when_unrestricted():
    rng = np.random.default_rng(4)
    e = rng.standard_normal(400)
    dy = np.zeros(400)
    for t in range(2, 400):
        dy[t] = 0.3 * dy[t - 1] + 0.15 * dy[t - 2] + e[t]
    for dl in (0.1, 0.24, 0.8):
        phi, _, c, _ = WT._bn_fit(dy, 8, dl)
        assert abs(phi.sum() - (1 - 1 / np.sqrt(dl))) < 1e-10
        assert abs(WT._bn_delta_ols(phi) - dl) < 1e-8
    phi, _, _, mu = WT._bn_fit(dy, 2, None)
    X = np.column_stack([dy[1:-1] - mu, dy[:-2] - mu])
    assert np.allclose(phi, np.linalg.lstsq(X, dy[2:] - mu, rcond=None)[0])


def test_bn_example_gap_is_negative_in_recessions_and_barely_revised():
    df = _ex("macro_quarterly.csv")
    r = WT.bn_filter(df, dict(y="log_gdp", recession="nber_recession", time="date"))
    s = {x["label"]: x["value"] for x in r["summary"]}
    assert 0.1 < s["delta (used)"] < 1.0
    comp = _rows(r, "Output gap estimates compared")[0]["rows"][0]
    assert comp[0] == "BN filter" and comp[-2] < 0 < comp[-1]
    rev = {row[0]: row for row in _rows(r, "Real-time reliability")[0]["rows"]}
    assert rev["BN filter"][1] < rev["Hodrick-Prescott (1600)"][1]


# ----------------------------------------------------------------------------------------------------------- MIDAS
def test_midas_weights_properties():
    for sch, th in (("expalmon", (0.1, -0.02)), ("beta", (0.3, 1.2)), ("expalmon", (0.0, 0.0))):
        w = WT.midas_weights(th, 12, sch)
        assert abs(w.sum() - 1) < 1e-12 and (w >= 0).all()
    assert np.allclose(WT.midas_weights((0.0, 0.0), 9, "expalmon"), np.ones(9) / 9)    # flat weights are a special case


def test_midas_recovers_simulated_weights_and_umidas_is_ols():
    rng = np.random.default_rng(5)
    nq, K = 400, 9
    xm = np.zeros(3 * nq + K)
    for t in range(1, len(xm)):
        xm[t] = 0.5 * xm[t - 1] + rng.standard_normal()
    wtrue = WT.midas_weights((0.2, -0.06), K, "expalmon")
    Xh = np.array([xm[3 * j + K - 1 - np.arange(K)] for j in range(nq)])
    yy = 0.5 + 0.8 * Xh @ wtrue + 0.3 * rng.standard_normal(nq)
    Yl = np.zeros((nq, 0))
    th, b, ssr, _ = WT._midas_fit(yy, Xh, Yl, "expalmon")
    assert abs(b[-1] - 0.8) < 0.05
    assert np.max(np.abs(WT.midas_weights(th, K, "expalmon") - wtrue)) < 0.03
    _, bu, ssru, _ = WT._midas_fit(yy, Xh, Yl, "umidas")
    X = np.column_stack([np.ones(nq), Xh])
    assert np.allclose(bu, np.linalg.lstsq(X, yy, rcond=None)[0])
    assert ssru <= ssr + 1e-9                         # the unrestricted fit is never worse


def test_midas_example_runs():
    df = _ex("nowcast_us.csv")
    r = WT.midas(df, dict(y="gdp_growth", x="ip_growth", time="date"))
    s = {x["label"]: x["value"] for x in r["summary"]}
    assert 0 < s["Total effect (beta)"] < 1


# ----------------------------------------------------------------------------------------------------------- HLW r-star
def _sim_hlw(T, seed, a1=1.5, a2=-0.6, ar=-0.12, bp=0.6, by=0.10, s1=0.35, s2=0.8, s4=0.55, lg=0.05, lz=0.03):
    rng = np.random.default_rng(seed)
    sz, sg = lz * s1 / abs(ar), lg * s4
    n = T + 200
    ys, g, z, y, pi, r, gap = (np.zeros(n), np.full(n, 3.0), np.zeros(n), np.zeros(n), np.full(n, 2.0), np.full(n, 3.0), np.zeros(n))
    for t in range(4, n):
        g[t] = g[t - 1] + sg * rng.standard_normal()
        z[t] = z[t - 1] + sz * rng.standard_normal()
        ys[t] = ys[t - 1] + 0.25 * g[t - 1] + s4 * rng.standard_normal()
        gap[t] = a1 * gap[t - 1] + a2 * gap[t - 2] + ar / 2 * ((r[t - 1] - g[t - 1] - z[t - 1]) + (r[t - 2] - g[t - 2] - z[t - 2])) + s1 * rng.standard_normal()
        y[t] = ys[t] + gap[t]
        pi[t] = bp * pi[t - 1] + (1 - bp) * pi[t - 4:t - 1].mean() + by * gap[t - 1] + s2 * rng.standard_normal()
        r[t] = g[t] + z[t] + 0.5 * gap[t] + 0.5 * (pi[t] - 2) + 0.3 * rng.standard_normal()
    pe = np.array([pi[max(0, t - 3):t + 1].mean() for t in range(n)])
    s = slice(200, n)
    return y[s], pi[s], (r + pe)[s], (g + z)[s]


@pytest.mark.skipif(FAST, reason="slow")
def test_hlw_recovers_simulated_rstar_and_parameters():
    y, pi, i, rstar = _sim_hlw(3000, 0)
    mod, res, _ = WT._hlw_fit(y, pi, i, 0.05, 0.03)
    p = dict(zip(mod.param_names, res.params))
    est = res.smoothed_state[3] + res.smoothed_state[6]
    assert np.corrcoef(est, rstar[4:])[0, 1] > 0.9
    assert abs(p["a_y1"] + p["a_y2"] - 0.9) < 0.1
    assert -0.25 < p["a_r"] < -0.05
    assert abs(p["b_pi"] - 0.6) < 0.1
    assert p["b_y"] >= 0.025 - 1e-9                     # the bound HLW impose; b_y is weakly identified and often sits on it


def test_hlw_example_runs():
    df = _ex("macro_quarterly.csv")
    r = WT.hlw_rstar(df, dict(y="log_gdp", inflation="pce_inflation", rate="fedfunds", time="date"))
    mle = _rows(r, "Step 3")[0]
    assert len(mle["rows"]) >= 8


# ----------------------------------------------------------------------------------------------------------- MS-DFM
def test_ms_dfm_recovers_simulated_regimes():
    rng = np.random.default_rng(7)
    T = 300
    s = np.zeros(T, int)
    for t in range(1, T):
        s[t] = s[t - 1] if rng.random() < (0.95 if s[t - 1] == 0 else 0.8) else 1 - s[t - 1]
    fac = np.zeros(T)
    for t in range(1, T):
        fac[t] = (0.5 if s[t] == 0 else -2.0) + 0.3 * (fac[t - 1] - (0.5 if s[t - 1] == 0 else -2.0)) + 0.6 * rng.standard_normal()
    lam = np.array([1.0, 0.8, 0.6, 0.7])
    X = fac[:, None] * lam + 0.6 * rng.standard_normal((T, 4))
    df = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    df["rec"] = s
    df["date"] = [f"{1950 + t // 4}Q{t % 4 + 1}" for t in range(T)]
    r = WT.ms_dfm(df, dict(vars=["a", "b", "c", "d"], reference="rec", time="date", order=1))
    comp = [t for t in r["tables"] if "Comparison with rec" in t["title"]][0]["rows"]
    assert comp[0][1] > 0.9


def test_rcm_bounds():
    assert D.rcm(np.array([[1.0, 0.0], [0.0, 1.0]])) == 0
    assert abs(D.rcm(np.full((5, 2), 0.5)) - 100) < 1e-9


# ----------------------------------------------------------------------------------------------------------- DFM nowcast
@pytest.mark.skipif(FAST, reason="slow")
def test_dfm_news_adds_up_to_revision():
    df = _ex("nowcast_us.csv")
    r = WT.dfm_nowcast(df, dict(monthly=["ip_growth", "unrate_change", "cpi_inflation", "baa_spread"], quarterly="gdp_growth", time="date", eval_quarters=4))
    nt = [t for t in r["tables"] if "News decomposition" in t["title"]][0]["rows"]
    before, after = nt[0][1], nt[-1][1]
    news = sum(row[1] for row in nt[1:-1])
    assert abs(before + news - after) < 2e-3


def test_midas_design_uses_the_previous_calendar_quarter():
    idx = pd.period_range("2000-01", periods=24, freq="M").astype(str)
    y = np.full(24, np.nan)
    y[2::3] = np.arange(8, dtype=float)             # quarter-end values 0..7
    y[8] = np.nan                                   # quarter 3 missing
    d = pd.DataFrame({"y": y, "x": np.arange(24, dtype=float)}, index=idx)
    rows, yy, Xh, Yl = WT._midas_design(d, "y", "x", 3, 1)
    assert 11 not in rows                           # quarter 4 has no observed previous quarter, so it is dropped
    for r_, lag in zip(rows, Yl[:, 0]):
        assert lag == y[r_ - 3]


def test_midas_handles_months_absent_from_the_file():
    rng = np.random.default_rng(9)
    months = pd.period_range("1990-01", periods=360, freq="M")
    x = rng.standard_normal(360)
    y = np.full(360, np.nan)
    y[2::3] = 0.5 + rng.standard_normal(120)
    df = pd.DataFrame({"date": months.astype(str), "y": y, "x": x})
    full = WT.midas(df, dict(y="y", x="x", time="date", k=6))
    gap = df.drop(index=[121]).reset_index(drop=True)            # February 2000 absent from the file
    d, labels = WT._monthly_complete(*WT._frame_keep_na(gap, dict(time="date"), ["y", "x"]))
    assert len(d) == 360 and np.isnan(d["x"].iloc[121]) and labels[121] == "2000-02"
    rows, yy, Xh, Yl = WT._midas_design(d, "y", "x", 6, 1)
    assert all(Yl[k, 0] == d["y"].iloc[r - 3] for k, r in enumerate(rows))
    assert full["summary"]
