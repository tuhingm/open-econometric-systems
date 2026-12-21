"""Nine-stage workflows, batch 5: latent class counts, entropic tilting, BART, policy learning, conformal prediction,
return predictability, text as data, Fama-MacBeth, systemic risk and the consumption CAPM. Checks against closed forms,
reference distributions and simulated data with known parameters, then the nine-stage structure of every workflow on its
example data."""
import os
import sys

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import oes_engine as E  # noqa: E402
from oes_engine import wf9_more as M  # noqa: E402

SITE = os.environ.get("OES_SITE", os.path.join(os.path.dirname(__file__), "..", "..", "..", "almamun"))
IDS = ["fmm", "etilt", "bart", "policy", "conformal", "predret", "textdata", "fmb", "sysrisk", "ccapm"]


def _example(mid, **override):
    ex = E.BY_ID[mid]["example"]
    p = os.path.join(SITE, ex["file"])
    if not os.path.exists(p):
        pytest.skip("example data not available")
    spec = dict(ex["spec"], **override)
    return E.run(mid, open(p).read(), spec)


# ------------------------------------------------------------------------------------------------ 41 latent class counts
def test_nb2_loglik_matches_scipy():
    y = np.array([0, 1, 3, 7, 12], float)
    mu, a = np.array([0.5, 1.2, 2.0, 6.0, 9.0]), 0.7
    ref = stats.nbinom.logpmf(y, 1 / a, 1 / (1 + a * mu))
    assert np.allclose(M._nb_ll_i(y, mu, a), ref, atol=1e-10)


@pytest.mark.parametrize("common", [False, True])
def test_mixture_score_matches_numerical_gradient(common):
    rng = np.random.default_rng(1)
    n = 300
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    y = rng.poisson(np.exp(0.5 + 0.3 * X[:, 1])).astype(float)
    C = 2
    p = (C + 1 if common else C * 2) + 2 * C - 1
    par = rng.normal(0, 0.3, p)
    _, g = M._fmm_negll(par, y, X, C, common, True)
    num = np.array([(M._fmm_negll(par + 1e-6 * e, y, X, C, common) - M._fmm_negll(par - 1e-6 * e, y, X, C, common)) / 2e-6 for e in np.eye(p)])
    assert np.allclose(g, num, rtol=1e-4, atol=1e-4)


def test_mixture_recovers_two_classes():
    rng = np.random.default_rng(2)
    n = 3000
    x = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x])
    cls = rng.random(n) < 0.3
    mu = np.exp(np.where(cls, 2.0 + 0.5 * x, 0.0 + 0.5 * x))
    y = rng.negative_binomial(1 / 0.3, 1 / (1 + 0.3 * mu)).astype(float)
    par, ll, _ = M._fmm_fit(y, X, 2, rng, starts=3)
    B, A, pi = M._fmm_unpack(par, 2, 2, False)
    hi = int(np.argmax(B[0]))
    assert abs(pi[hi] - 0.3) < 0.07 and abs(B[0, hi] - 2.0) < 0.25 and abs(B[1, hi] - 0.5) < 0.15


# ------------------------------------------------------------------------------------------------ 42 entropic tilting
def test_tilting_hits_mean_and_variance_with_minimum_kl():
    rng = np.random.default_rng(3)
    x = rng.normal(size=5000)
    w, _ = M._tilt(x, 0.3, 1.4)
    m = w @ x
    assert abs(m - 0.3) < 1e-6 and abs(w @ (x - 0.3) ** 2 - 1.4) < 1e-6
    w1, g1 = M._tilt(x, 0.3)                      # mean only: weights are exponential in x
    assert np.allclose(np.log(w1 / w1[0]), g1[0] * (x - x[0]), atol=1e-6)


def test_weighted_crps_matches_definition():
    rng = np.random.default_rng(4)
    x = rng.normal(size=300)
    w = rng.random(300); w /= w.sum()
    y = 0.4
    ref = np.sum(w * np.abs(x - y)) - 0.5 * np.sum(w[:, None] * w[None, :] * np.abs(x[:, None] - x[None, :]))
    assert abs(M._wscore(x, w, y)[1] - ref) < 1e-10


def test_gaussian_crps_closed_form():
    m, s, y = 0.2, 1.3, -0.5
    xs = np.random.default_rng(5).normal(m, s, 400000)
    mc = np.mean(np.abs(xs - y)) - 0.5 * np.mean(np.abs(xs[:200000] - xs[200000:]))
    assert abs(M._gscore(m, s, y)[1] - mc) < 0.01


def test_berkowitz_size():
    rng = np.random.default_rng(6)
    rej = np.mean([M._berkowitz(rng.random(300))[1] < 0.05 for _ in range(300)])
    assert rej < 0.10


# ------------------------------------------------------------------------------------------------ 43 BART
def test_bart_fits_a_nonlinear_function_better_than_ols():
    rng = np.random.default_rng(7)
    n = 400
    X = rng.uniform(size=(n, 5))
    f = 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 10 * X[:, 3]
    y = f + rng.normal(size=n)
    Xt = rng.uniform(size=(300, 5))
    ft = 10 * np.sin(np.pi * Xt[:, 0] * Xt[:, 1]) + 20 * (Xt[:, 2] - 0.5) ** 2 + 10 * Xt[:, 3]
    Xb, cuts = M._bin(X)
    F, F2, S, _ = M._bart_fit(Xb, y, M._bin_with(Xt, cuts), m=50, burn=300, keep=300, rng=rng)
    b = np.linalg.lstsq(np.column_stack([np.ones(n), X]), y, rcond=None)[0]
    ols = np.sqrt(np.mean((np.column_stack([np.ones(300), Xt]) @ b - ft) ** 2))
    assert np.sqrt(np.mean((F2.mean(0) - ft) ** 2)) < 0.8 * ols
    assert 0.7 < S.mean() < 1.5                                  # error s.d. is 1


def test_split_rhat_near_one_for_iid_chains():
    rng = np.random.default_rng(8)
    assert abs(M._rhat([rng.normal(size=500) for _ in range(4)]) - 1) < 0.02
    assert M._rhat([rng.normal(size=500) + k for k in range(4)]) > 1.5


# ------------------------------------------------------------------------------------------------ 44 policy learning
def test_dr_scores_unbiased_in_an_experiment():
    rng = np.random.default_rng(9)
    n = 4000
    X = rng.normal(size=(n, 2))
    t = (rng.random(n) < 0.5).astype(float)
    y = X @ [1, -1] + t * (1 + X[:, 0]) + rng.normal(size=n)
    G, _ = M._dr_scores(y, t, X, rng.permutation(np.arange(n) % 5), 0.5)
    assert abs(G.mean() - 1.0) < 0.1


def test_tree_finds_the_sign_change():
    rng = np.random.default_rng(10)
    P = rng.uniform(-1, 1, (2000, 2))
    G = np.where(P[:, 0] > 0.2, 1.0, -1.0) + rng.normal(0, 0.5, 2000)
    _, tree = M._learn_tree(G, P, [M._cuts(P[:, j]) for j in range(2)], 1)
    assert tree[0] == "split" and tree[1] == 0 and abs(tree[2] - 0.2) < 0.15
    assert (not tree[3][1]) and tree[4][1]


# ------------------------------------------------------------------------------------------------ 45 conformal
def test_conformal_quantile_rank():
    assert M._cq(np.arange(1, 20, dtype=float), 0.1) == 18.0      # ceil(20 x 0.9) = 18th smallest
    assert M._cq(np.arange(1, 5, dtype=float), 0.1) == np.inf


def test_conformal_coverage_on_heteroskedastic_data():
    rng = np.random.default_rng(11)
    cov = {k: [] for k in ("Split conformal", "Conformalized quantile regression (CQR)", "Jackknife+")}
    for _ in range(30):
        n = 400
        x = rng.uniform(0, 3, n)
        y = 1 + x + rng.standard_t(4, n) * (0.3 + x)
        Xd = np.column_stack([np.ones(n), x])
        te = np.zeros(n, bool); te[rng.choice(n, 150, replace=False)] = True
        ints, _ = M._conformal_all(y, Xd, ~te, te, 0.1, rng)
        for k in cov:
            lo, hi = ints[k]
            cov[k].append(np.mean((y[te] >= lo) & (y[te] <= hi)))
    for k, v in cov.items():
        assert np.mean(v) > 0.87, k


# ------------------------------------------------------------------------------------------------ 46 return predictability
def test_ivx_size_with_a_near_unit_root_predictor():
    rng = np.random.default_rng(12)
    rej_ivx = rej_ols = 0
    R = 300
    for _ in range(R):
        T = 300
        e = rng.standard_normal((T, 2))
        u, v = e[:, 0], -0.9 * e[:, 0] + np.sqrt(1 - 0.81) * e[:, 1]
        x = np.zeros(T)
        for t in range(1, T):
            x[t] = 0.99 * x[t - 1] + v[t]
        y = np.r_[0.0, u[1:]]
        rej_ivx += M._ivx(y, x[:, None])[1] > 3.841
        Xo = np.column_stack([np.ones(T - 1), x[:-1]])
        b = np.linalg.lstsq(Xo, y[1:], rcond=None)[0]
        ee = y[1:] - Xo @ b
        rej_ols += abs(b[1] / np.sqrt((np.linalg.inv(Xo.T @ Xo) * (ee @ ee) / (T - 3))[1, 1])) > 1.96
    assert rej_ivx / R < 0.10 and rej_ols / R > 0.12              # OLS over-rejects (Stambaugh), IVX close to 5%


def test_amihud_hurvich_reduces_the_stambaugh_bias():
    rng = np.random.default_rng(13)
    ols, ah = [], []
    for _ in range(400):
        T = 120
        e = rng.standard_normal((T, 2))
        u, v = e[:, 0], -0.9 * e[:, 0] + np.sqrt(0.19) * e[:, 1]
        x = np.zeros(T)
        for t in range(1, T):
            x[t] = 0.95 * x[t - 1] + v[t]
        y = np.r_[0.0, u[1:]]
        Xo = np.column_stack([np.ones(T - 1), x[:-1]])
        ols.append(np.linalg.lstsq(Xo, y[1:], rcond=None)[0][1])
        ah.append(M._amihud_hurvich(y, x)[0])
    assert np.mean(ols) > 0.02 and abs(np.mean(ah)) < 0.5 * np.mean(ols)


# ------------------------------------------------------------------------------------------------ 47 text as data
def test_lda_recovers_planted_topics():
    rng = np.random.default_rng(14)
    D = 60
    b1 = np.r_[np.full(20, 1 / 20), np.zeros(20)]
    b2 = np.r_[np.zeros(20), np.full(20, 1 / 20)]
    th = rng.dirichlet([0.3, 0.3], D)
    C = np.array([rng.multinomial(200, t_[0] * b1 + t_[1] * b2) for t_ in th]).astype(float)
    beta_, theta, _ = M._lda_vb(C, 2, rng)
    k1 = int(np.argmax(beta_[:, :20].sum(1)))
    assert beta_[k1, :20].sum() > 0.95 and beta_[1 - k1, 20:].sum() > 0.95
    assert np.corrcoef(theta[:, k1], th[:, 0])[0, 1] > 0.95


def test_tokens_drop_stop_words_and_short_words():
    assert M._tokens("The people of the United States, we do ordain this Constitution") == ["people", "united", "states", "ordain", "constitution"]


# ------------------------------------------------------------------------------------------------ 48 Fama-MacBeth
def test_two_pass_recovers_the_premium_and_shanken_widens_errors():
    rng = np.random.default_rng(15)
    T, Nn = 600, 25
    f = 0.005 + 0.04 * rng.standard_normal(T)
    beta_ = np.linspace(0.5, 1.5, Nn)
    R = np.outer(f, beta_) + 0.02 * rng.standard_normal((T, Nn))
    r = M._two_pass(R, f[:, None])
    assert abs(r["lam"][1] - 0.005) < 3 * np.sqrt(r["Vsh"][1, 1])
    assert r["Vsh"][1, 1] >= r["Vfm"][1, 1] * 0.95


# ------------------------------------------------------------------------------------------------ 49 systemic risk
def test_christoffersen_independence_size():
    rng = np.random.default_rng(16)
    rej = np.mean([M._christoffersen_ind(rng.random(500) < 0.05)[1] < 0.05 for _ in range(300)])
    assert rej < 0.10


def test_delta_covar_positive_for_a_correlated_institution():
    rng = np.random.default_rng(17)
    T = 1500
    xi = rng.standard_normal(T)
    xs = 0.7 * xi + np.sqrt(0.51) * rng.standard_normal(T)
    r = M._covar_one(xs, xi, np.zeros((T, 0)), 0.05)
    # Gaussian: Delta-CoVaR = rho x (VaR_q - median) of the institution = 0.7 x (-1.645)
    assert abs(r["dco"].mean() - 0.7 * stats.norm.ppf(0.05)) < 0.15


# ------------------------------------------------------------------------------------------------ 50 consumption CAPM
def test_gmm_estimates_a_mean_with_the_right_standard_error():
    rng = np.random.default_rng(18)
    x = 2 + rng.standard_normal(2000)
    th, V, J = M._gmm(lambda p_: (x - p_[0])[:, None], [0.0], 0)
    assert abs(th[0] - x.mean()) < 1e-4 and abs(np.sqrt(V[0, 0]) - x.std() / np.sqrt(2000)) < 1e-3 and J < 1e-6


def test_hj_distance_near_zero_for_the_true_sdf():
    rng = np.random.default_rng(19)
    T = 20000
    f = rng.standard_normal(T)
    Re = 0.1 * rng.standard_normal((T, 3))               # independent of f and mean zero: priced at zero by m = 1 - 0.3 f
    R = np.column_stack([1 + Re, np.ones(T)])
    hj, p, th = M._hj_dist(R, f[:, None], 0, rng, sims=2000)
    assert hj < 0.02 and 0 <= p <= 1 and abs(th[0] - 1) < 0.05


# ------------------------------------------------------------------------------------------------ example data
@pytest.mark.parametrize("mid", IDS)
def test_nine_stages(mid):
    fast = {"bart": dict(trees=30, burn=60, draws=60, chains=2), "fmm": dict(classes=2, starts=2), "etilt": dict(draws=500, start="2015-01"),
            "conformal": dict(reps=5), "textdata": dict(k_min=3, k_max=4), "sysrisk": dict(boot=20)}
    r = _example(mid, **fast.get(mid, {}))
    st = {int(t["title"].split(",")[0].split()[1]) for t in r["tables"] if t["title"].startswith("Stage")}
    assert st == set(range(1, 10))
    assert any("Replication script" in t["title"] for t in r["tables"])


def test_fama_macbeth_momentum_premium_on_example_data():
    r = _example("fmb")
    s = {x["label"]: x["value"] for x in r["summary"]}
    assert s["Test assets"] == 30 and s["Cross-sectional R2"] > 0.3
