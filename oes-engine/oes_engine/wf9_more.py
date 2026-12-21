"""Nine-stage workflows, batch 5 of the 2026-12 workflow set: latent heterogeneity, forecasting with outside
information, Bayesian trees, policy rules, prediction intervals, text, and asset pricing.

fmm         latent class (finite mixture) negative binomial regression for counts (Deb and Trivedi)
etilt       entropic tilting of density forecasts toward moments from another model (Robertson, Tallman and Whiteman)
bart        Bayesian additive regression trees and causal BART for treatment effects (Chipman, George and McCulloch; Hill)
policy      policy learning: doubly robust scores and shallow treatment rules (Athey and Wager; Kitagawa and Tetenov)
conformal   conformal prediction intervals: split, conformalized quantile regression, jackknife+ and CV+
predret     return predictability with persistent predictors (Stambaugh bias, Amihud-Hurvich, IVX, out-of-sample R2)
textdata    text as data: latent Dirichlet allocation and dictionary sentiment
fmb         Fama-MacBeth two-pass regressions with Shanken standard errors and model comparison
sysrisk     systemic risk: CoVaR and Delta-CoVaR by quantile regression, and marginal expected shortfall
ccapm       consumption-based asset pricing: Euler-equation GMM, Hansen-Jagannathan bound and distance
"""
import re

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from . import wf9 as N
from .core import OESError, as_list, chart, distinct, f, need, result, stat, table
from .wf9_causal import EST_COLS, _logit_p, _ols, _row
from .wf9_micro import _dummies, _numhess, _qreg, _qr_se


# ---------------------------------------------------------------------------------------------------- shared helpers
def _num_frame(df, cols):
    d = df[cols].copy()
    for c_ in cols:
        d[c_] = pd.to_numeric(d[c_], errors="coerce")
    return d


def _nw_var(u, lags=None):
    """Newey-West long-run variance of a series (Bartlett kernel)."""
    u = np.asarray(u, float) - np.mean(u)
    n = len(u)
    L = int(np.floor(4 * (n / 100) ** (2 / 9))) if lags is None else int(lags)
    v = u @ u / n
    for l in range(1, L + 1):
        v += 2 * (1 - l / (L + 1)) * (u[l:] @ u[:-l]) / n
    return v


def _nw_mean_test(d, lags=None):
    """t statistic of the mean of d with a Newey-West variance (Diebold-Mariano type)."""
    d = np.asarray(d, float)
    v = _nw_var(d, lags)
    t_ = np.mean(d) / np.sqrt(v / len(d)) if v > 0 else np.nan
    return float(t_), float(2 * stats.norm.sf(abs(t_))) if np.isfinite(t_) else np.nan


def _nw_ols(y, X, lags=None):
    """OLS with Newey-West covariance. Returns b, V, e."""
    n, k = X.shape
    A = np.linalg.pinv(X.T @ X)
    b = A @ X.T @ y
    e = y - X @ b
    L = int(np.floor(4 * (n / 100) ** (2 / 9))) if lags is None else int(lags)
    g = X * e[:, None]
    S = g.T @ g
    for l in range(1, L + 1):
        G = g[l:].T @ g[:-l]
        S += (1 - l / (L + 1)) * (G + G.T)
    return b, A @ S @ A * n / (n - k), e


def _wq(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return float(x[o][np.searchsorted(cw, q)])


# ==================================================================================================== 41 fmm
def _nb_ll_i(y, mu, a):
    ia = 1.0 / a
    return special.gammaln(y + ia) - special.gammaln(ia) - special.gammaln(y + 1) + ia * np.log(ia / (ia + mu)) + y * np.log(mu / (ia + mu))


def _nb_negll(par, y, X, w):
    k = X.shape[1]
    b, la = par[:k], np.clip(par[k], -12, 8)
    a = np.exp(la)
    mu = np.exp(np.clip(X @ b, -30, 30))
    ll = _nb_ll_i(y, mu, a)
    ia = 1 / a
    gb = X.T @ (w * (y - mu) / (1 + a * mu))
    ga = np.sum(w * (ia ** 2 * (special.digamma(ia) - special.digamma(y + ia) + np.log1p(a * mu)) + (y - mu) / (a * (1 + a * mu)))) * a
    return -np.sum(w * ll), -np.r_[gb, ga]


def _nb_fit(y, X, w=None, start=None):
    w = np.ones(len(y)) if w is None else w
    if start is None:
        b0 = np.zeros(X.shape[1]); b0[0] = np.log(max(np.average(y, weights=w), 1e-3))
        start = np.r_[b0, 0.0]
    r = optimize.minimize(_nb_negll, start, args=(y, X, w), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return r.x, -r.fun


def _pois_fit(y, X):
    b = np.zeros(X.shape[1]); b[0] = np.log(max(y.mean(), 1e-3))
    for _ in range(100):
        mu = np.exp(np.clip(X @ b, -30, 30))
        step = np.linalg.solve((X * mu[:, None]).T @ X, X.T @ (y - mu))
        b += step
        if np.max(np.abs(step)) < 1e-10:
            break
    mu = np.exp(X @ b)
    return b, float(np.sum(y * np.log(np.where(mu > 0, mu, 1)) - mu - special.gammaln(y + 1))), mu


def _fmm_unpack(par, C, k, common):
    """Parameters: class slopes (or common slopes plus class intercepts), class log alphas, C-1 logits of shares."""
    if common:
        ints = par[:C]; sl = par[C:C + k - 1]
        B = np.column_stack([np.r_[ints[c], sl] for c in range(C)])
        p = C + k - 1
    else:
        B = par[:C * k].reshape(C, k).T; p = C * k
    la = np.clip(par[p:p + C], -12, 8)
    th = np.r_[0.0, par[p + C:p + 2 * C - 1]]
    pi = np.exp(th - th.max()); pi /= pi.sum()
    return B, np.exp(la), pi


def _fmm_negll(par, y, X, C, common, grad=False):
    """Negative log likelihood of the mixture and, if asked, its analytic gradient."""
    n, k = X.shape
    B, A, pi = _fmm_unpack(par, C, k, common)
    MU = np.exp(np.clip(X @ B, -30, 30))
    L = np.column_stack([np.log(pi[c]) + _nb_ll_i(y, MU[:, c], A[c]) for c in range(C)])
    m = L.max(1, keepdims=True)
    S = np.exp(L - m)
    ll = float(np.sum(m[:, 0] + np.log(S.sum(1))))
    if not grad:
        return -ll
    tau = S / S.sum(1, keepdims=True)
    sb = (y[:, None] - MU) / (1 + A[None, :] * MU)                         # score of the linear index
    ia = 1 / A
    sa = (ia[None, :] ** 2 * (special.digamma(ia)[None, :] - special.digamma(y[:, None] + ia[None, :]) + np.log1p(A[None, :] * MU))
          + (y[:, None] - MU) / (A[None, :] * (1 + A[None, :] * MU))) * A[None, :]
    if common:
        gB = np.r_[np.sum(tau * sb, 0), X[:, 1:].T @ np.sum(tau * sb, 1)]
    else:
        gB = np.concatenate([X.T @ (tau[:, c] * sb[:, c]) for c in range(C)])
    la_raw = par[len(gB):len(gB) + C]
    ga = np.sum(tau * sa, 0) * ((la_raw > -12) & (la_raw < 8))
    gt = np.sum(tau[:, 1:] - pi[None, 1:], 0)
    return -ll, -np.r_[gB, ga, gt]


def _fmm_fit(y, X, C, rng, common=False, starts=5):
    """Direct maximisation of the mixture likelihood (L-BFGS with the analytic gradient) from several starts:
    the first start separates the classes by their intercepts around the NB2 estimates, the others perturb all coefficients at random."""
    n, k = X.shape
    b1, _ = _nb_fit(y, X)
    lls, best = [], None
    for s in range(starts):
        spread = np.linspace(-1, 1, C) * (0.8 if s == 0 else rng.uniform(0.3, 1.5))
        if common:
            par0 = np.r_[b1[0] + spread, b1[1:k], np.full(C, b1[k]), np.zeros(C - 1)]
        else:
            Bs = [b1[:k] + (np.r_[spread[c], np.zeros(k - 1)] if s == 0 else np.r_[spread[c], rng.normal(0, 0.1, k - 1) * (np.abs(b1[1:k]) + 0.05)]) for c in range(C)]
            par0 = np.r_[np.concatenate(Bs), np.full(C, b1[k]) + (0 if s == 0 else rng.normal(0, 0.3, C)), np.zeros(C - 1)]
        r = optimize.minimize(_fmm_negll, par0, args=(y, X, C, common, True), jac=True, method="L-BFGS-B", options={"maxiter": 3000, "maxfun": 6000})
        lls.append(-r.fun)
        if best is None or r.fun < best.fun:
            best = r
    return best.x, -best.fun, np.array(lls)


def _fmm_cov(par, y, X, C, common):
    """Inverse observed information by central differences of the analytic gradient."""
    p = len(par)
    H = np.zeros((p, p))
    for j in range(p):
        h = 1e-5 * max(1.0, abs(par[j]))
        e = np.zeros(p); e[j] = h
        H[:, j] = (_fmm_negll(par + e, y, X, C, common, True)[1] - _fmm_negll(par - e, y, X, C, common, True)[1]) / (2 * h)
    H = (H + H.T) / 2
    try:
        return np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return np.full((p, p), np.nan)


def _fmm_post(par, y, X, C, common):
    B, A, pi = _fmm_unpack(par, C, X.shape[1], common)
    L = np.column_stack([np.log(pi[c]) + _nb_ll_i(y, np.exp(np.clip(X @ B[:, c], -30, 30)), A[c]) for c in range(C)])
    m = L.max(1, keepdims=True)
    t_ = np.exp(L - m)
    return t_ / t_.sum(1, keepdims=True), B, A, pi


def _nb_pmf(j, mu, a):
    return np.exp(_nb_ll_i(np.full_like(mu, j, dtype=float), mu, a))


def fmm(df, spec):
    yn = need(spec, "y", "count outcome")
    xs = as_list(spec.get("x")) or []
    if not xs:
        raise OESError("Choose the regressors.")
    cats = as_list(spec.get("categorical")) or []
    Cmax = max(2, min(4, int(spec.get("classes", 3) or 3)))
    starts = max(1, int(spec.get("starts", 5) or 5))
    seed = N.seed_of(spec, 1997)
    rng = np.random.default_rng(seed)
    distinct([yn], xs + cats)
    d = _num_frame(df, [yn] + xs).join(df[cats]).dropna().reset_index(drop=True)
    y = d[yn].to_numpy(float)
    if np.any(y < 0) or np.any(np.abs(y - np.round(y)) > 1e-9):
        raise OESError(f"{yn} must be a non-negative integer count.")
    Dm, dn = _dummies(d, cats)
    Xr = np.column_stack([d[xs].to_numpy(float), Dm])
    names = ["constant"] + xs + dn
    X = np.column_stack([np.ones(len(d)), Xr])
    n, k = X.shape
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"What drives {yn}, and do the data hide groups of people who use it in different ways?",
        [("Design", f"{n} individuals, cross-section", "One count per person; heterogeneity is modelled as a few latent classes rather than a continuous random effect."),
         ("Outcome", f"{yn}: mean {N.num(y.mean(), 2)}, variance {N.num(y.var(), 2)}, zeros {N.pct(np.mean(y == 0))}, maximum {int(y.max())}", "A variance far above the mean points away from the Poisson model."),
         ("Regressors", ", ".join(xs + cats), "The same regressors enter every class; each class has its own coefficients and dispersion."),
         ("Classes", f"2 to {Cmax}", "The number of classes is chosen by information criteria, not by a likelihood-ratio test (Stage 3)."),
         ("Interpretation", "latent classes", "Classes are statistical groups (for example, low and high users); give them names only after looking at Stage 7.")],
        [(n < 500, ("Fewer than 500 observations", "Mixtures with many parameters are weakly identified in small samples; keep two classes."))])))
    # ---------------------------------------------------------------- stage 2
    bp, llp, mup = _pois_fit(y, X)
    aux = ((y - mup) ** 2 - y) / mup
    ga, Vg, _ = _ols(aux, mup[:, None])
    t_od = float(ga[0] / np.sqrt(Vg[0, 0]))
    p0_pois = float(np.mean(np.exp(-mup)))
    bn, lln = _nb_fit(y, X)
    an = float(np.exp(bn[k]))
    mun = np.exp(X @ bn[:k])
    p0_nb = float(np.mean(_nb_pmf(0, mun, an)))
    lr_nb = 2 * (lln - llp)
    pre = [N.vrow("Overdispersion (Cameron-Trivedi auxiliary regression, NB2 form)", t_od, float(stats.norm.sf(t_od)), 1.645, "overdispersed" if t_od > 1.645 else "no overdispersion",
                  "Reject equidispersion: the Poisson standard errors are too small; move to the negative binomial.", dist="norm"),
           N.vrow("Poisson against NB2 (LR, alpha on the boundary)", lr_nb, float(0.5 * stats.chi2.sf(lr_nb, 1)), float(stats.chi2.ppf(0.90, 1)), "NB2 preferred" if lr_nb > stats.chi2.ppf(0.90, 1) else "Poisson adequate",
                  "Because alpha = 0 is on the boundary, the p-value halves the chi-square(1) tail (critical value 2.71)."),
           N.vrow("Observed share of zeros against the Poisson and NB2 predictions", N.pct(np.mean(y == 0)), None, None, f"Poisson {N.pct(p0_pois)}, NB2 {N.pct(p0_nb)}",
                  "If NB2 still misses the zeros or the tail, a mixture or a hurdle is the next step."),
           N.vrow("Number of classes: likelihood-ratio test", "not used", None, None, "non-standard", "The LR statistic for C against C+1 classes is not chi-square (parameters vanish under the null); use AIC, BIC and CAIC.")]
    tabs.append(N.stage(2, N.vtable("Pre-estimation tests", pre)))
    # ---------------------------------------------------------------- stage 4 (fits needed by stage 3)
    fits = {("full", C_): _fmm_fit(y, X, C_, rng, starts=starts) for C_ in range(2, Cmax + 1)}
    fits[("common", 2)] = _fmm_fit(y, X, 2, rng, common=True, starts=starts)

    def npar(key):
        kind, C_ = key
        return (C_ + k - 1 if kind == "common" else C_ * k) + 2 * C_ - 1

    def ic(ll, p):
        return -2 * ll + 2 * p, -2 * ll + np.log(n) * p, -2 * ll + (np.log(n) + 1) * p

    def mlabel(key):
        return f"FM-NB2, {key[1]} classes" + (", common slopes" if key[0] == "common" else "")
    rows_ic = [["Poisson", f(llp, 2), k] + [f(v, 1) for v in ic(llp, k)], ["NB2", f(lln, 2), k + 1] + [f(v, 1) for v in ic(lln, k + 1)]]
    bic = {"NB2": ic(lln, k + 1)[1]}
    for key in [("common", 2)] + [("full", C_) for C_ in range(2, Cmax + 1)]:
        ll_ = fits[key][1]
        rows_ic.append([mlabel(key), f(ll_, 2), npar(key)] + [f(v, 1) for v in ic(ll_, npar(key))])
        bic[key] = ic(ll_, npar(key))[1]
    mkeys = [kk for kk in bic if kk != "NB2"]
    best = min(mkeys, key=lambda kk: bic[kk])
    pick = bic[best] < bic["NB2"]
    fulls = [kk for kk in mkeys if kk[0] == "full"]
    bfull = min(fulls, key=lambda kk: bic[kk])
    tabs.append(N.stage(3, N.tree_table([
        ("Equidispersion?", f"Cameron-Trivedi t = {N.num(t_od, 2)}", "no" if t_od > 1.645 else "yes", "negative binomial" if t_od > 1.645 else "Poisson is enough"),
        ("One population or several?", f"BIC: NB2 {N.num(bic['NB2'], 1)}, best mixture {N.num(bic[best], 1)}", "several" if pick else "one", "finite mixture of NB2" if pick else "single NB2 (the best mixture is still shown for comparison)"),
        ("How many classes?", f"lowest BIC among free mixtures: {bfull[1]} classes", f"{best[1]}", "more classes add parameters that the data barely identify"),
        ("Do classes differ only in level?", f"BIC common slopes {N.num(bic[('common', 2)], 1)} against 2 free classes {N.num(bic[('full', 2)], 1)}",
         "only in level" if bic[("common", 2)] < bic[("full", 2)] else "in slopes too",
         "common slopes: a latent-class intercept model" if bic[("common", 2)] < bic[("full", 2)] else "each class gets its own coefficients"),
        ("Chosen model", "", mlabel(best) if pick else "NB2", "estimated in Stage 4 with standard errors from the observed information")],
        "Information criteria: AIC = -2LL + 2p, BIC = -2LL + p log n, CAIC = -2LL + p (log n + 1) (Bozdogan 1987).")))
    tabs.append(N.stage(3, table("Model comparison", ["Model", "Log likelihood", "Parameters", "AIC", "BIC", "CAIC"], rows_ic)))
    common = best[0] == "common"
    C = best[1]
    par, ll, lls = fits[best]
    se_p = np.sqrt(np.clip(np.diag(_fmm_cov(par, y, X, C, common)), 0, None))
    tau, B, A, pi = _fmm_post(par, y, X, C, common)
    order = np.argsort([np.mean(np.exp(X @ B[:, c])) for c in range(C)])      # label classes from low to high use
    lab = {c: f"Class {i + 1}" for i, c in enumerate(order)}
    se_nb = np.sqrt(np.clip(np.diag(np.linalg.inv(_numhess(lambda p_: _nb_negll(p_, y, X, np.ones(n))[0], bn, eps=1e-5))), 0, None))
    rows = []
    for j, nm in enumerate(names):
        r_ = [nm, f(bn[j], 4), f(se_nb[j], 4)]
        for c in order:
            ix = (c if j == 0 else C + j - 1) if common else c * k + j
            r_ += [f(B[j, c], 4), f(se_p[ix], 4) if (not common or j == 0 or c == order[0]) else "(common)"]
        rows.append(r_)
    rows.append(["alpha (dispersion)", f(an, 4), ""] + sum([[f(A[c], 4), ""] for c in order], []))
    rows.append(["class share", "1", ""] + sum([[f(pi[c], 4), ""] for c in order], []))
    tabs.append(N.stage(4, table(f"NB2 and the {mlabel(best)} model for {yn}", ["Variable", "NB2", "s.e."] + sum([[lab[c], "s.e."] for c in order], []), rows,
                                 "Classes are ordered by their mean predicted count. Standard errors from the inverse of the observed information (central differences of the analytic score)."
                                 + (" Slopes are common to the classes; only intercepts, dispersion and shares differ." if common else ""))))
    # ---------------------------------------------------------------- stage 5
    mu_c = np.column_stack([np.exp(X @ B[:, c]) for c in range(C)])
    cells = list(range(0, 11))
    obs = [np.mean(y == j) for j in cells] + [np.mean(y > cells[-1])]
    pr_nb = [np.mean(_nb_pmf(j, mun, an)) for j in cells]; pr_nb.append(1 - sum(pr_nb))
    pr_fm = [np.mean(sum(pi[c] * _nb_pmf(j, mu_c[:, c], A[c]) for c in range(C))) for j in cells]; pr_fm.append(1 - sum(pr_fm))
    pr_po = [np.mean(stats.poisson.pmf(j, mup)) for j in cells]; pr_po.append(1 - sum(pr_po))
    chi_nb = n * sum((o - p_) ** 2 / p_ for o, p_ in zip(obs, pr_nb) if p_ > 0)
    chi_fm = n * sum((o - p_) ** 2 / p_ for o, p_ in zip(obs, pr_fm) if p_ > 0)
    ent = 1 - float(-np.sum(tau * np.log(np.clip(tau, 1e-300, None))) / (n * np.log(C)))
    share_best = float(np.mean(np.abs(lls - lls.max()) < 0.05))
    diag = [N.vrow("Fit of the count distribution, NB2 (chi-square over 12 cells)", chi_nb, None, None, "informal", "Compare with the mixture's value; parameters are estimated, so the chi-square reference is only a guide (Andrews 1988 gives the proper test)."),
            N.vrow(f"Fit of the count distribution, FM-NB2 with {C} classes", chi_fm, None, None, "better" if chi_fm < chi_nb else "no better",
                   "A mixture that does not improve the frequencies adds little beyond NB2."),
            N.vrow("Class separation (entropy R2: 1 = perfectly separated)", ent, None, None, "well separated" if ent > 0.6 else "classes overlap",
                   "Low separation: interpret class probabilities as a continuous index, not as hard groups."),
            N.vrow(f"Random starts reaching the best log likelihood ({len(lls)} starts)", N.pct(share_best), None, None, "stable" if share_best >= 0.4 else "multiple optima",
                   "Mixture likelihoods have local maxima; if few starts reach the best value, raise the number of starts."),
            N.vrow("Smallest class share", float(pi.min()), None, None, "small class" if pi.min() < 0.05 else "", "A class below 5% may capture outliers rather than a population.")]
    tabs.append(N.stage(5, N.vtable("Post-estimation diagnostics", diag)))
    tabs.append(N.stage(5, table("Observed and predicted count frequencies", ["Count", "Observed", "Poisson", "NB2", f"FM-NB2 ({C})"],
                                 [[str(j) if j <= 10 else ">10", f(o, 4), f(a_, 4), f(b_, 4), f(c_, 4)] for j, o, a_, b_, c_ in zip(cells + [11], obs, pr_po, pr_nb, pr_fm)])))
    charts.append(chart("Count frequencies: observed and predicted", [str(j) for j in cells] + [">10"],
                        [("observed", obs), ("Poisson", pr_po), ("NB2", pr_nb), (f"FM-NB2 ({C})", pr_fm)], yn, "share"))
    # ---------------------------------------------------------------- stage 6
    rob = [["Chosen in Stage 3" if pick else "Best mixture (NB2 chosen)", mlabel(best), f(ll, 2), ", ".join(f"{lab[c]} {N.pct(pi[c])}" for c in order)]]
    for key in mkeys:
        if key != best:
            pi2 = _fmm_unpack(fits[key][0], key[1], k, key[0] == "common")[2]
            rob.append(["Alternative mixture", mlabel(key), f(fits[key][1], 2), ", ".join(N.pct(v) for v in sorted(pi2))])
    trim = y <= np.quantile(y, 0.99)
    pt, lt, _ = _fmm_fit(y[trim], X[trim], C, rng, common=common, starts=max(2, starts // 2))
    rob.append(["Top 1% of counts removed", mlabel(best), f(lt, 2), ", ".join(N.pct(v) for v in sorted(_fmm_unpack(pt, C, k, common)[2]))])
    tabs.append(N.stage(6, table("Robustness", ["Variant", "Classes", "Log likelihood", "Class shares"], rob)))
    # ---------------------------------------------------------------- stage 7
    hard = np.argmax(tau, 1)
    prof = []
    for j, nm in enumerate(["mean predicted " + yn] + xs):
        v = mu_c[np.arange(n), hard] if j == 0 else d[nm].to_numpy(float)
        prof.append([nm] + [f(np.mean(v[hard == c]), 3) if np.any(hard == c) else "" for c in order])
    prof.append(["people assigned (largest posterior)"] + [str(int(np.sum(hard == c))) for c in order])
    tabs.append(N.stage(7, table("Who is in each class? Means by the most likely class", ["Variable"] + [lab[c] for c in order], prof)))
    ame = []
    for j, nm in enumerate(xs):
        jj = 1 + j
        row = [nm, f(np.mean(bn[jj] * mun), 4)]
        for c in order:
            row.append(f(np.mean(B[jj, c] * mu_c[:, c]), 4))
        row.append(f(np.mean(sum(pi[c] * B[jj, c] * mu_c[:, c] for c in range(C))), 4))
        ame.append(row)
    tabs.append(N.stage(7, table("Average marginal effects on the expected count", ["Variable", "NB2"] + [lab[c] for c in order] + ["Mixture (unconditional)"], ame,
                                 "Effect of a one-unit change on E[y | x]; the mixture's unconditional effect weights the class effects by the class shares.")))
    # ---------------------------------------------------------------- stage 8
    cl_txt = "; ".join(f"{lab[c]}: share {N.pct(pi[c])}, mean predicted count {N.num(np.mean(mu_c[:, c]), 2)}" for c in order)
    method = (f"We model {yn} with a finite mixture of negative binomial (NB2) regressions (Deb and Trivedi 1997): each person belongs to one of C latent classes with its own coefficients and dispersion. "
              f"The likelihood is maximised directly from {starts} starting values with the analytic score; standard errors come from the observed information. "
              f"The number of classes is chosen by BIC, since likelihood-ratio tests for the number of components are non-standard.")
    results = (f"The Poisson model is rejected (overdispersion t = {N.num(t_od, 2)}). BIC prefers {('the ' + mlabel(best) + ' model') if pick else 'the single NB2'} "
               f"(BIC {N.num(bic[best], 1)} against {N.num(bic['NB2'], 1)} for NB2). {cl_txt}. The mixture reproduces the count frequencies with a chi-square distance of {N.num(chi_fm, 1)}, against {N.num(chi_nb, 1)} for NB2.")
    limits = ("Latent classes are a flexible way to describe unobserved heterogeneity, not proof that distinct groups exist; a continuous random effect could fit as well. "
              "Mixture likelihoods have local optima, and class labels are arbitrary up to ordering. The regressors are treated as exogenous.")
    referee = [("Why not a hurdle model?", "Stage 3 tree and Stage 5 frequencies: compare the zeros."), ("How was the number of classes chosen?", "Stage 3 information criteria."),
               ("Are the classes real or an artefact of outliers?", "Stage 5 smallest share and Stage 6 trimmed sample."), ("Is the optimum global?", "Stage 5 random starts.")]
    exhibits = [("Table 1", "Model comparison by AIC, BIC and CAIC", "Stage 3"), ("Table 2", "NB2 and mixture coefficients", "Stage 4"), ("Table 3", "Observed and predicted frequencies", "Stage 5"),
                ("Table 4", "Class profiles and marginal effects", "Stage 7"), ("Figure 1", "Count frequencies", "Stage 5 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("fmm", spec, seed)
    summary = [stat("Observations", n), stat("Classes in the best mixture", C), stat("Overdispersion t", t_od, 3), stat("BIC, NB2", bic["NB2"], 1), stat("BIC, best mixture", bic[best], 1),
               stat("Smallest class share", float(pi.min()), 3)]
    notes = ["Nine stages: design, dispersion and zero checks, choice of the number of classes, mixture estimation, fit and separation, robustness, class profiles and marginal effects, paper kit, reproducibility.",
             "References: Cameron and Trivedi (1990), Journal of Econometrics 46, 347-364; Deb and Trivedi (1997), Journal of Applied Econometrics 12, 313-336; "
             "Deb and Trivedi (2002), Journal of Health Economics 21, 601-625; Bozdogan (1987), Psychometrika 52, 345-370; Andrews (1988), Econometrica 56, 1419-1453; "
             "McLachlan and Peel (2000), Finite Mixture Models, Wiley."]
    return result("fmm", f"Latent class negative binomial model of {yn}", n, summary, tabs, charts, notes)


# ==================================================================================================== 42 etilt
def _tilt(x, g_target, var_target=None):
    """Entropic tilting of equally weighted draws x so that the weighted mean (and variance) hit the targets.
    Minimises the convex dual log mean exp(gamma'g); returns weights and gamma."""
    G = (x - g_target)[:, None]
    if var_target is not None:
        G = np.column_stack([x - g_target, (x - g_target) ** 2 - var_target])
    sc = G.std(0); sc[sc == 0] = 1
    Gs = G / sc
    gam = np.zeros(Gs.shape[1])
    for _ in range(100):
        a = Gs @ gam
        w = np.exp(a - a.max()); w /= w.sum()
        g = w @ Gs
        H = (Gs * w[:, None]).T @ Gs - np.outer(g, g)
        step = np.linalg.solve(H + 1e-10 * np.eye(len(gam)), g)
        t_ = 1.0
        f0 = np.log(np.mean(np.exp(a - a.max()))) + a.max()
        while t_ > 1e-4:
            a2 = Gs @ (gam - t_ * step)
            if np.log(np.mean(np.exp(a2 - a2.max()))) + a2.max() <= f0:
                break
            t_ /= 2
        gam = gam - t_ * step
        if np.max(np.abs(g)) < 1e-10:
            break
    a = Gs @ gam
    w = np.exp(a - a.max()); w /= w.sum()
    return w, gam / sc


def _wkde_bw(x, w):
    m = w @ x
    s = np.sqrt(w @ (x - m) ** 2)
    ess = 1 / np.sum(w ** 2)
    return 1.06 * s * ess ** (-0.2)


def _wscore(x, w, yv):
    """Log score, CRPS and PIT of a weighted sample (Gaussian kernel for the density and the PIT)."""
    h = _wkde_bw(x, w)
    z = (yv - x) / h
    dens = np.sum(w * stats.norm.pdf(z)) / h
    pit = float(np.sum(w * stats.norm.cdf(z)))
    o = np.argsort(x); xs, ws = x[o], w[o]
    cw = np.cumsum(ws)
    e1 = np.sum(ws * np.abs(xs - yv))
    e2 = 2 * np.sum(ws * xs * (2 * (cw - ws / 2) - 1))          # E|X - X'| for a weighted sample
    return float(np.log(max(dens, 1e-300))), float(e1 - 0.5 * e2), pit


def _gscore(m, s, yv):
    z = (yv - m) / s
    crps = s * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))
    return float(stats.norm.logpdf(yv, m, s)), float(crps), float(stats.norm.cdf(z))


def _berkowitz(pit):
    z = stats.norm.ppf(np.clip(np.asarray(pit), 1e-6, 1 - 1e-6))
    y1, y0 = z[1:], z[:-1]
    X = np.column_stack([np.ones(len(y0)), y0])
    b = np.linalg.lstsq(X, y1, rcond=None)[0]
    e = y1 - X @ b
    s2 = e @ e / len(e)
    ll1 = np.sum(stats.norm.logpdf(e, 0, np.sqrt(s2)))
    ll0 = np.sum(stats.norm.logpdf(y1))
    lr = 2 * (ll1 - ll0)
    return float(lr), float(stats.chi2.sf(lr, 3))


def _pca_factors(Z, r):
    Zs = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1)
    U, S, Vt = np.linalg.svd(Zs, full_matrices=False)
    return U[:, :r] * S[:r], S


def _bai_ng(Z, rmax):
    T, Nn = Z.shape
    Zs = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1)
    U, S, Vt = np.linalg.svd(Zs, full_matrices=False)
    ic = []
    for r in range(1, rmax + 1):
        fit = (U[:, :r] * S[:r]) @ Vt[:r]
        V = np.sum((Zs - fit) ** 2) / (T * Nn)
        ic.append(np.log(V) + r * (Nn + T) / (Nn * T) * np.log(min(Nn, T)))       # IC_p2
    return int(np.argmin(ic)) + 1, ic


def _ar_design(x, p, h):
    """Rows s = p-1 .. T-1-h: regress x[s+h] on 1, x[s], ..., x[s-p+1]."""
    T = len(x)
    rows = np.arange(p - 1, T - h)
    X = np.column_stack([np.ones(len(rows))] + [x[rows - j] for j in range(p)])
    return X, x[rows + h], rows


def etilt(df, spec):
    tn = need(spec, "time", "date")
    yn = need(spec, "target", "series to forecast")
    tr = spec.get("transform", "dlog12") or "dlog12"
    panel = as_list(spec.get("panel")) or [c_ for c_ in df.columns if c_ not in (tn, yn)]
    levels = set(as_list(spec.get("level_vars")) or [])
    h = max(1, int(spec.get("horizon", 1) or 1))
    pmax = max(1, int(spec.get("p_max", 12) or 12))
    M = max(500, int(spec.get("draws", 2000) or 2000))
    rmax = max(1, int(spec.get("r_max", 8) or 8))
    win = spec.get("window", "expanding") or "expanding"
    seed = N.seed_of(spec, 2005)
    rng = np.random.default_rng(seed)
    distinct([tn, yn], panel)
    d = df[[tn, yn] + panel].copy()
    for c_ in [yn] + panel:
        d[c_] = pd.to_numeric(d[c_], errors="coerce")
    lab_all = d[tn].astype(str).to_list()
    yr = d[yn].to_numpy(float)
    if tr == "dlog12":
        if np.any(yr <= 0):
            raise OESError(f"{yn} must be positive for a log difference.")
        tgt = np.r_[np.nan, 1200 * np.diff(np.log(yr))]
        tlab = f"annualised monthly growth of {yn} (1200 x change in log)"
    elif tr == "diff":
        tgt = np.r_[np.nan, np.diff(yr)]; tlab = f"change in {yn}"
    else:
        tgt = yr.copy(); tlab = yn
    Zl = []
    used = []
    for c_ in panel:
        v = d[c_].to_numpy(float)
        if c_ in levels or np.nanmin(v) <= 0:
            z = np.r_[np.nan, np.diff(v)]
        else:
            z = np.r_[np.nan, np.diff(np.log(v))]
        Zl.append(z); used.append(c_)
    Z = np.column_stack(Zl)
    ok = np.isfinite(tgt) & np.all(np.isfinite(Z), 1)
    first = int(np.argmax(ok))
    if not ok[first:].all():
        keep = np.all(np.isfinite(Z[first:]), 0)
        Z = Z[:, keep]; used = [u for u, k_ in zip(used, keep) if k_]
    tgt, Z, lab = tgt[first:], Z[first:], lab_all[first:]
    T = len(tgt)
    st = str(spec.get("start", "") or "")
    t0 = next((i for i, l_ in enumerate(lab) if l_ >= st), None) if st else int(0.5 * T)
    if t0 is None or t0 < 60 + pmax or t0 > T - 24 - h:
        raise OESError("The first forecast origin must leave at least 60 observations before it and 24 forecasts after it.")
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.ts_design(f"Do density forecasts of {tlab} improve when they are tilted toward the mean forecast of a factor model?", lab, T, len(used) + 1, 240,
        extra=[("Target", tlab, "The density forecast is for this transformed series, h = " + str(h) + " period(s) ahead."),
               ("Panel for the factors", f"{len(used)} series, log-differenced (or differenced if they can be negative or are rates)", "Factors summarise the panel (a diffusion index, Stock and Watson 2002)."),
               ("Evaluation", f"pseudo out of sample, origins {lab[t0]} to {lab[T - 1 - h]}, {win} window", "Every forecast uses only data up to its origin, so the scores are honest out of sample."),
               ("Draws", f"{M} predictive draws per origin", "The base density is a cloud of draws; tilting reweights the draws, it does not move them.")])))
    # ---------------------------------------------------------------- stage 2
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    adf = adfuller(tgt[:t0], autolag="AIC")
    bics = []
    for p in range(1, pmax + 1):
        Xp, yp, _ = _ar_design(tgt[:t0], p, h)
        Xp, yp = Xp[pmax - p:], yp[pmax - p:]
        e = yp - Xp @ np.linalg.lstsq(Xp, yp, rcond=None)[0]
        bics.append(len(yp) * np.log(e @ e / len(yp)) + Xp.shape[1] * np.log(len(yp)))
    p_ = int(np.argmin(bics)) + 1
    Xp, yp, _ = _ar_design(tgt[:t0], p_, h)
    bp_ = np.linalg.lstsq(Xp, yp, rcond=None)[0]
    ep = yp - Xp @ bp_
    lb = acorr_ljungbox(ep, lags=[12], return_df=True)
    arch = het_arch(ep, nlags=12)
    r_, icv = _bai_ng(Z[:t0], rmax)
    pre = [N.vrow(f"ADF unit-root test on the target (to {lab[t0 - 1]})", float(adf[0]), float(adf[1]), float(adf[4]["5%"]), "stationary" if adf[1] < 0.05 else "unit root not rejected",
                  "Stationary: an autoregression in the transformed series is fine." if adf[1] < 0.05 else
                  "Highly persistent: the AR model keeps the series with up to p_max lags, as density-forecast studies of inflation usually do; the rolling window in Stage 6 guards against drift.", dist="ADF"),
           N.vrow(f"Ljung-Box Q(12) on the AR({p_}) residuals", float(lb["lb_stat"].iloc[0]), float(lb["lb_pvalue"].iloc[0]), float(stats.chi2.ppf(0.95, 12)),
                  "residual autocorrelation" if lb["lb_pvalue"].iloc[0] < 0.05 else "white noise", "Left-over autocorrelation makes the base density too narrow or mis-centred; tilting can only fix the first two moments."),
           N.vrow("ARCH LM test (12 lags) on the AR residuals", float(arch[0]), float(arch[1]), float(stats.chi2.ppf(0.95, 12)), "volatility clusters" if arch[1] < 0.05 else "constant variance",
                  "Changing volatility argues for tilting the variance as well as the mean (Stage 3)."),
           N.vrow("Number of factors (Bai-Ng IC_p2)", f"{r_}", None, None, f"{r_} factor(s)" + (" (at the upper limit)" if r_ == rmax else ""),
                  f"IC_p2 minimised at r = {r_} out of {rmax}" + ("; the criterion is still falling at the limit, a known tendency with small panels, so Stage 6 checks r - 1 and r + 1." if r_ == rmax else "; Stage 6 tries r - 1 and r + 1."))]
    tabs.append(N.stage(2, N.vtable("Pre-estimation tests (initial estimation sample)", pre)))
    tilt_var = arch[1] < 0.05
    tabs.append(N.stage(3, N.tree_table([
        ("Base density", f"BIC over AR(1) to AR({pmax})", f"AR({p_})", "direct h-step autoregression; draws combine parameter uncertainty and resampled residuals"),
        ("Source of the target moment", f"{r_} factors from {len(used)} series", "factor-augmented regression", "its point forecast (and residual variance) is the outside information"),
        ("Tilt the mean only, or the variance too?", f"ARCH p = {N.num(arch[1], 3)}", "mean and variance" if tilt_var else "mean only",
         "both versions are evaluated; the tree's choice is the headline"),
        ("Evaluation", "log score and CRPS", "Amisano-Giacomini and Diebold-Mariano tests, PIT calibration", "a better mean alone does not prove a better density")])))
    # ---------------------------------------------------------------- stage 4: pseudo out of sample
    def run(r_f, window, hh, param_unc=True, keep_path=False):
        out = {k_: [] for k_ in ("y", "base_m", "fac_m", "fac_s", "ls_b", "cr_b", "pit_b", "ls_f", "cr_f", "pit_f", "ls_t1", "cr_t1", "pit_t1", "ls_t2", "cr_t2", "pit_t2", "ess1", "ess2", "tm1", "lab")}
        for t in range(t0, T - hh):
            lo = 0 if window == "expanding" else max(0, t + 1 - 240)
            x = tgt[lo:t + 1]
            Xa, ya, rows = _ar_design(x, p_, hh)
            ba = np.linalg.lstsq(Xa, ya, rcond=None)[0]
            ea = ya - Xa @ ba
            s2 = ea @ ea / (len(ya) - Xa.shape[1])
            xnow = np.r_[1.0, x[-1:-p_ - 1:-1]]
            if param_unc:
                Va = s2 * np.linalg.inv(Xa.T @ Xa)
                bd = rng.multivariate_normal(ba, Va, size=M)
                draws = bd @ xnow + rng.choice(ea, M)
            else:
                draws = xnow @ ba + rng.choice(ea, M)
            F, _ = _pca_factors(Z[lo:t + 1], r_f)
            xf = x
            Xf = np.column_stack([np.ones(len(xf) - hh), F[:len(xf) - hh], xf[:len(xf) - hh]])
            bf = np.linalg.lstsq(Xf, xf[hh:], rcond=None)[0]
            ef = xf[hh:] - Xf @ bf
            sf = np.sqrt(ef @ ef / (len(ef) - Xf.shape[1]))
            mf = float(np.r_[1.0, F[-1], xf[-1]] @ bf)
            yv = tgt[t + hh]
            w0 = np.full(M, 1 / M)
            w1, _ = _tilt(draws, mf)
            w2, _ = _tilt(draws, mf, sf ** 2)
            for key, w_ in (("b", w0), ("t1", w1), ("t2", w2)):
                ls, cr, pit = _wscore(draws, w_, yv)
                out["ls_" + key].append(ls); out["cr_" + key].append(cr); out["pit_" + key].append(pit)
            ls, cr, pit = _gscore(mf, sf, yv)
            out["ls_f"].append(ls); out["cr_f"].append(cr); out["pit_f"].append(pit)
            out["y"].append(yv); out["base_m"].append(float(draws.mean())); out["fac_m"].append(mf); out["fac_s"].append(sf)
            out["ess1"].append(1 / np.sum(w1 ** 2) / M); out["ess2"].append(1 / np.sum(w2 ** 2) / M); out["tm1"].append(float(w1 @ draws)); out["lab"].append(lab[t + hh])
        return {k_: (np.array(v) if k_ != "lab" else v) for k_, v in out.items()}
    R = run(r_, win, h)
    yv = R["y"]
    t2key = "t2" if tilt_var else "t1"
    models = [("Base AR density", R["base_m"], "b"), ("Factor model (Gaussian)", R["fac_m"], "f"), ("Tilted: mean", R["tm1"], "t1"), ("Tilted: mean and variance", R["tm1"], "t2")]
    rows = []
    for nm, m_, key in models:
        rows.append([nm, f(np.sqrt(np.mean((yv - m_) ** 2)), 4), f(np.mean(R["ls_" + key]), 4), f(np.mean(R["cr_" + key]), 4)])
    tabs.append(N.stage(4, table(f"Out-of-sample accuracy, {len(yv)} forecasts of {tlab}, h = {h}", ["Forecast", "RMSE of the mean", "Mean log score (higher is better)", "Mean CRPS (lower is better)"], rows,
                                 "The tilted mean equals the factor model's point forecast by construction, so the two tilted densities share an RMSE; they differ in shape.")))
    # ---------------------------------------------------------------- stage 5
    diag = []
    for nm, key in (("Factor model", "f"), ("Tilted: mean", "t1"), ("Tilted: mean and variance", "t2")):
        t_ls, p_ls = _nw_mean_test(R["ls_" + key] - R["ls_b"], lags=max(h - 1, 4))
        diag.append(N.vrow(f"Amisano-Giacomini: {nm} against the base (log score)", t_ls, p_ls, 1.96, "better" if (p_ls < 0.05 and t_ls > 0) else ("worse" if (p_ls < 0.05 and t_ls < 0) else "no significant difference"),
                           "A positive statistic means a higher average log score than the base density.", dist="norm"))
        t_cr, p_cr = _nw_mean_test(R["cr_b"] - R["cr_" + key], lags=max(h - 1, 4))
        diag.append(N.vrow(f"Diebold-Mariano: {nm} against the base (CRPS)", t_cr, p_cr, 1.96, "better" if (p_cr < 0.05 and t_cr > 0) else ("worse" if (p_cr < 0.05 and t_cr < 0) else "no significant difference"),
                           "A positive statistic means a lower average CRPS than the base density.", dist="norm"))
    for nm, key in (("Base", "b"), ("Factor model", "f"), ("Tilted: mean", "t1"), ("Tilted: mean and variance", "t2")):
        lr, pb = _berkowitz(R["pit_" + key])
        diag.append(N.vrow(f"Berkowitz calibration test, {nm}", lr, pb, float(stats.chi2.ppf(0.95, 3)), "calibrated" if pb >= 0.05 else "miscalibrated",
                           "Joint test that the inverse-normal PIT has mean 0, variance 1 and no autocorrelation; with h > 1 the overlap adds autocorrelation by design." if h > 1 else
                           "Joint test that the inverse-normal PIT has mean 0, variance 1 and no autocorrelation.", dist="chi2", df=3))
    diag.append(N.vrow("Effective sample size after tilting (median share of draws)", float(np.median(R["ess1" if not tilt_var else "ess2"])), None, None,
                       "large tilts" if np.median(R["ess1" if not tilt_var else "ess2"]) < 0.3 else "moderate tilts",
                       "Below about 30% the tilted density rests on few draws: the target moment is far from the base density."))
    tabs.append(N.stage(5, N.vtable("Post-estimation diagnostics", diag, "Newey-West variances for the score differences (Amisano and Giacomini 2007; Diebold and Mariano 1995).")))
    bins = np.linspace(0, 1, 11)
    charts.append(chart("PIT histograms (a flat line at 0.1 means good calibration)", [f"{bins[i]:.1f}-{bins[i + 1]:.1f}" for i in range(10)],
                        [(nm, list(np.histogram(R["pit_" + key], bins)[0] / len(yv))) for nm, key in (("base", "b"), ("factor", "f"), ("tilted mean", "t1"), ("tilted mean and variance", "t2"))],
                        "PIT bin", "share"))
    # ---------------------------------------------------------------- stage 6
    rob = [["Baseline", f(np.mean(R["ls_b"]), 4), f(np.mean(R["ls_" + t2key]), 4), f(np.mean(R["cr_b"]), 4), f(np.mean(R["cr_" + t2key]), 4)]]
    variants = [("Rolling window of 240 months" if win == "expanding" else "Expanding window", r_, "rolling" if win == "expanding" else "expanding", h, True)]
    if r_ > 1:
        variants.append((f"{r_ - 1} factor(s)", r_ - 1, win, h, True))
    variants.append((f"{r_ + 1} factors", r_ + 1, win, h, True))
    variants.append(("No parameter uncertainty in the base draws", r_, win, h, False))
    if h == 1:
        variants.append(("Horizon 12", r_, win, 12, True))
    for nm, rr, ww, hh, pu in variants:
        R2 = run(rr, ww, hh, pu)
        rob.append([nm, f(np.mean(R2["ls_b"]), 4), f(np.mean(R2["ls_" + t2key]), 4), f(np.mean(R2["cr_b"]), 4), f(np.mean(R2["cr_" + t2key]), 4)])
    half = len(yv) // 2
    for nm, sl in ((f"First half of the evaluation ({R['lab'][0]} to {R['lab'][half - 1]})", slice(0, half)), (f"Second half ({R['lab'][half]} to {R['lab'][-1]})", slice(half, None))):
        rob.append([nm, f(np.mean(R["ls_b"][sl]), 4), f(np.mean(R["ls_" + t2key][sl]), 4), f(np.mean(R["cr_b"][sl]), 4), f(np.mean(R["cr_" + t2key][sl]), 4)])
    tlabel = "tilted (mean and variance)" if tilt_var else "tilted (mean)"
    tabs.append(N.stage(6, table("Robustness", ["Variant", "Log score, base", f"Log score, {tlabel}", "CRPS, base", f"CRPS, {tlabel}"], rob)))
    # ---------------------------------------------------------------- stage 7
    step = max(1, len(yv) // 240)
    charts.append(chart(f"{tlab}: outcome, base mean and tilted mean", R["lab"][::step], [("outcome", list(yv[::step])), ("base AR mean", list(R["base_m"][::step])),
                                                                                       ("tilted mean (= factor forecast)", list(R["tm1"][::step]))], "", tlab))
    shift = R["tm1"] - R["base_m"]
    big = np.abs(shift) > np.quantile(np.abs(shift), 0.75)
    gain = R["ls_" + t2key] - R["ls_b"]
    tabs.append(N.stage(7, table("When does tilting help?", ["Forecasts", "Count", "Mean shift of the mean", "Mean log score gain", "Mean CRPS gain"],
                                 [["Largest quarter of tilts", int(big.sum()), f(np.mean(shift[big]), 4), f(np.mean(gain[big]), 4), f(np.mean((R["cr_b"] - R["cr_" + t2key])[big]), 4)],
                                  ["Other forecasts", int((~big).sum()), f(np.mean(shift[~big]), 4), f(np.mean(gain[~big]), 4), f(np.mean((R["cr_b"] - R["cr_" + t2key])[~big]), 4)]],
                                 "Gains are tilted minus base for the log score and base minus tilted for the CRPS, so positive numbers favour tilting.")))
    # ---------------------------------------------------------------- stage 8
    ag_t, ag_p = _nw_mean_test(R["ls_" + t2key] - R["ls_b"], lags=max(h - 1, 4))
    method = (f"The base density forecast of {tlab} comes from a direct AR({p_}) model, with draws that combine parameter uncertainty and resampled residuals. "
              f"We tilt the {M} draws so that their mean{' and variance' if tilt_var else ''} {'match' if tilt_var else 'matches'} the forecast of a factor-augmented regression with {r_} principal-component factors from {len(used)} series "
              f"(Robertson, Tallman and Whiteman 2005; Krüger, Clark and Ravazzolo 2017). Tilting picks the weights closest to equal weights in Kullback-Leibler divergence that satisfy the moment conditions. "
              f"We evaluate {len(yv)} pseudo out-of-sample forecasts from {R['lab'][0]} to {R['lab'][-1]} by the log score and the CRPS.")
    results = (f"The mean log score is {N.num(np.mean(R['ls_b']), 3)} for the base density and {N.num(np.mean(R['ls_' + t2key]), 3)} for the {tlabel} density "
               f"(Amisano-Giacomini t = {N.num(ag_t, 2)}, {N.pv(ag_p)}). The CRPS moves from {N.num(np.mean(R['cr_b']), 3)} to {N.num(np.mean(R['cr_' + t2key]), 3)}. "
               f"The median tilt keeps an effective sample of {N.pct(np.median(R['ess2' if tilt_var else 'ess1']))} of the draws.")
    limits = ("Tilting only changes the moments it targets; the shape of the base density, including its tails, is kept up to reweighting. "
              "The data are a single vintage, so the factor model uses revised data that a real-time forecaster would not have had. Score tests are conditional on the evaluation sample.")
    referee = [("Is the gain just a better point forecast?", "Stage 4: the mean-only tilt isolates the mean; Stage 5 tests the full density."),
               ("Is the tilted density calibrated?", "Stage 5 Berkowitz tests and PIT histograms."), ("Does it depend on the number of factors or the window?", "Stage 6."),
               ("Is the tilt extreme?", "Stage 5 effective sample size; Stage 7 large tilts.")]
    exhibits = [("Table 1", "Out-of-sample accuracy", "Stage 4"), ("Table 2", "Score and calibration tests", "Stage 5"), ("Table 3", "Robustness", "Stage 6"),
                ("Figure 1", "Outcome, base and tilted means", "Stage 7 chart"), ("Figure 2", "PIT histograms", "Stage 5 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("etilt", spec, seed)
    summary = [stat("Forecasts evaluated", len(yv)), stat("AR lags", p_), stat("Factors", r_), stat("Log score, base", float(np.mean(R["ls_b"])), 4),
               stat("Log score, tilted", float(np.mean(R["ls_" + t2key])), 4), stat("Amisano-Giacomini t", ag_t, 3)]
    notes = ["Nine stages: design, unit-root, residual and factor-number tests, choice of base model and moments, pseudo out-of-sample forecasts, score and calibration tests, robustness, when tilting helps, paper kit, reproducibility.",
             "References: Robertson, Tallman and Whiteman (2005), Journal of Money, Credit and Banking 37, 383-401; Krüger, Clark and Ravazzolo (2017), Journal of Business and Economic Statistics 35, 470-485; "
             "Stock and Watson (2002), Journal of Business and Economic Statistics 20, 147-162; Bai and Ng (2002), Econometrica 70, 191-221; Amisano and Giacomini (2007), Journal of Business and Economic Statistics 25, 177-190; "
             "Gneiting and Raftery (2007), Journal of the American Statistical Association 102, 359-378; Berkowitz (2001), Journal of Business and Economic Statistics 19, 465-474; "
             "McCracken and Ng (2016), Journal of Business and Economic Statistics 34, 574-589."]
    return result("etilt", f"Entropic tilting of density forecasts of {yn}", len(yv), summary, tabs, charts, notes)


# ==================================================================================================== 43 bart
class _Tree:
    """A regression tree on pre-binned covariates, tracking the leaf of every training row and of every row of an
    extra (counterfactual) design."""

    def __init__(self, n, n2):
        self.var, self.cut, self.left, self.right, self.parent, self.depth = [-1], [-1], [-1], [-1], [-1], [0]
        self.leaf, self.mu = [True], [0.0]
        self.lt = np.zeros(n, dtype=np.int64)
        self.l2 = np.zeros(n2, dtype=np.int64)

    def leaves(self):
        return [i for i, l_ in enumerate(self.leaf) if l_ and self.depth[i] >= 0]

    def nogs(self):
        return [i for i, l_ in enumerate(self.leaf) if (not l_) and self.depth[i] >= 0 and self.leaf[self.left[i]] and self.leaf[self.right[i]]]


def _bart_fit(Xb, y, X2b, m=50, burn=500, keep=1000, k=2.0, alpha=0.95, beta=2.0, nu=3.0, q=0.9, sig_hat=None, rng=None, minleaf=5):
    """Bayesian additive regression trees (Chipman, George and McCulloch 2010) with grow and prune moves.
    Xb, X2b: integer-binned covariates (training and extra rows). y is rescaled to [-0.5, 0.5] inside.
    Returns draws of the fitted function at the training rows and at the extra rows (original scale), sigma draws and the acceptance rate."""
    rng = np.random.default_rng(0) if rng is None else rng
    n, p = Xb.shape
    n2 = X2b.shape[0]
    ymin, ymax = y.min(), y.max()
    ys = (y - ymin) / (ymax - ymin) - 0.5
    sig_mu = 0.5 / (k * np.sqrt(m))
    s2hat = (sig_hat / (ymax - ymin)) ** 2 if sig_hat is not None else np.var(ys)
    lam = s2hat * stats.chi2.ppf(1 - q, nu) / nu
    sig2 = s2hat
    trees = [_Tree(n, n2) for _ in range(m)]
    fit = np.zeros(n); fit2 = np.zeros(n2)
    out_f, out_f2, out_s = [], [], []
    acc = tries = 0

    def leaf_ll(S, cnt, s2):
        v = s2 + cnt * sig_mu ** 2
        return -0.5 * np.log(v / s2) + sig_mu ** 2 * S ** 2 / (2 * s2 * v)

    def psplit(dd):
        return alpha * (1 + dd) ** (-beta)
    for it in range(burn + keep):
        for T in trees:
            tf = np.asarray(T.mu)[T.lt]
            R = ys - fit + tf
            leaves = T.leaves()
            grow = len(leaves) == 1 or rng.random() < 0.5
            tries += 1
            if grow:
                L = leaves[rng.integers(len(leaves))]
                rows = np.where(T.lt == L)[0]
                if len(rows) >= 2 * minleaf:
                    xr = Xb[rows]
                    lo, hi = xr.min(0), xr.max(0)
                    okv = np.where(hi > lo)[0]
                    if len(okv):
                        v = int(okv[rng.integers(len(okv))])
                        c = int(rng.integers(lo[v], hi[v]))
                        gl = xr[:, v] <= c
                        nl, nr = int(gl.sum()), int((~gl).sum())
                        if nl >= minleaf and nr >= minleaf:
                            Sl, Sr = R[rows[gl]].sum(), R[rows[~gl]].sum()
                            lr = leaf_ll(Sl, nl, sig2) + leaf_ll(Sr, nr, sig2) - leaf_ll(Sl + Sr, nl + nr, sig2)
                            dd = T.depth[L]
                            pr = np.log(psplit(dd)) + 2 * np.log(1 - psplit(dd + 1)) - np.log(1 - psplit(dd))
                            nog_after = len(T.nogs()) + (0 if (T.parent[L] >= 0 and T.leaf[T.left[T.parent[L]]] and T.leaf[T.right[T.parent[L]]]) else 1)
                            pg = 1.0 if len(leaves) == 1 else 0.5
                            trans = np.log(0.5 / nog_after) - np.log(pg / (len(leaves) * len(okv) * max(hi[v] - lo[v], 1)))
                            if np.log(rng.random()) < lr + pr + trans:
                                acc += 1
                                il, ir = len(T.leaf), len(T.leaf) + 1
                                for _ in range(2):
                                    T.var.append(-1); T.cut.append(-1); T.left.append(-1); T.right.append(-1); T.parent.append(L); T.depth.append(dd + 1); T.leaf.append(True); T.mu.append(0.0)
                                T.var[L], T.cut[L], T.left[L], T.right[L], T.leaf[L] = v, c, il, ir, False
                                T.lt[rows[gl]] = il; T.lt[rows[~gl]] = ir
                                r2 = np.where(T.l2 == L)[0]
                                g2 = X2b[r2, v] <= c
                                T.l2[r2[g2]] = il; T.l2[r2[~g2]] = ir
            else:
                nogs = T.nogs()
                if nogs:
                    P = nogs[rng.integers(len(nogs))]
                    il, ir = T.left[P], T.right[P]
                    ml, mr = T.lt == il, T.lt == ir
                    nl, nr = int(ml.sum()), int(mr.sum())
                    Sl, Sr = R[ml].sum(), R[mr].sum()
                    lr = leaf_ll(Sl + Sr, nl + nr, sig2) - leaf_ll(Sl, nl, sig2) - leaf_ll(Sr, nr, sig2)
                    dd = T.depth[P]
                    pr = np.log(1 - psplit(dd)) - np.log(psplit(dd)) - 2 * np.log(1 - psplit(dd + 1))
                    xr = Xb[ml | mr]
                    lo, hi = xr.min(0), xr.max(0)
                    nv = max(int(np.sum(hi > lo)), 1)
                    nleaf_after = len(leaves) - 1
                    pg_after = 1.0 if nleaf_after == 1 else 0.5
                    trans = np.log(pg_after / (nleaf_after * nv * max(hi[T.var[P]] - lo[T.var[P]], 1))) - np.log(0.5 / len(nogs))
                    if np.log(rng.random()) < lr + pr + trans:
                        acc += 1
                        T.lt[ml | mr] = P
                        T.l2[(T.l2 == il) | (T.l2 == ir)] = P
                        T.leaf[P] = True; T.var[P] = T.cut[P] = T.left[P] = T.right[P] = -1
                        T.depth[il] = T.depth[ir] = -1; T.leaf[il] = T.leaf[ir] = False
            # leaf values
            nn = len(T.leaf)
            cnt = np.bincount(T.lt, minlength=nn).astype(float)
            S = np.bincount(T.lt, weights=R, minlength=nn)
            v = 1 / (cnt / sig2 + 1 / sig_mu ** 2)
            mu = v * S / sig2 + np.sqrt(v) * rng.standard_normal(nn)
            T.mu = list(mu)
            fit = fit - tf + mu[T.lt]
        fit2 = np.zeros(n2)
        for T in trees:
            fit2 += np.asarray(T.mu)[T.l2]
        e = ys - fit
        sig2 = (nu * lam + e @ e) / rng.chisquare(nu + n)
        if it >= burn:
            sc = ymax - ymin
            out_f.append((fit + 0.5) * sc + ymin); out_f2.append((fit2 + 0.5) * sc + ymin); out_s.append(np.sqrt(sig2) * sc)
    return np.array(out_f), np.array(out_f2), np.array(out_s), acc / max(tries, 1)


def _bin(X, nbins=100):
    out = np.zeros(X.shape, dtype=np.int64)
    cuts = []
    for j in range(X.shape[1]):
        u = np.unique(X[:, j])
        c = u[:-1] if len(u) <= nbins else np.unique(np.quantile(X[:, j], np.linspace(0, 1, nbins + 1)[1:-1]))
        out[:, j] = np.searchsorted(c, X[:, j], side="left")
        cuts.append(c)
    return out, cuts


def _bin_with(X, cuts):
    return np.column_stack([np.searchsorted(c, X[:, j], side="left") for j, c in enumerate(cuts)])


def _geweke(x, a=0.1, b=0.5):
    x = np.asarray(x, float)
    n = len(x)
    x1, x2 = x[:int(a * n)], x[int((1 - b) * n):]
    v1, v2 = _nw_var(x1) / len(x1), _nw_var(x2) / len(x2)
    z = (x1.mean() - x2.mean()) / np.sqrt(v1 + v2)
    return float(z), float(2 * stats.norm.sf(abs(z)))


def _rhat(chains):
    """Split R-hat (Gelman et al. 2013) from a list of equal-length chains."""
    sp = []
    for c in chains:
        h = len(c) // 2
        sp += [np.asarray(c[:h]), np.asarray(c[h:2 * h])]
    Cm = np.array(sp)
    nn = Cm.shape[1]
    W = Cm.var(1, ddof=1).mean()
    Bv = nn * Cm.mean(1).var(ddof=1)
    return float(np.sqrt(((nn - 1) / nn * W + Bv / nn) / W)) if W > 0 else np.nan


def _ess(x):
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    v = x @ x / n
    s = 0.0
    for l in range(1, min(n - 1, 200)):
        r = (x[l:] @ x[:-l]) / n / v
        if r < 0.05:
            break
        s += r
    return float(n / (1 + 2 * s))


def bart(df, spec):
    yn = need(spec, "y", "outcome")
    tn = need(spec, "treatment", "binary treatment")
    xs = as_list(spec.get("x")) or []
    if not xs:
        raise OESError("Choose the covariates.")
    m = max(10, int(spec.get("trees", 100) or 100))
    burn = max(50, int(spec.get("burn", 500) or 500))
    keep = max(100, int(spec.get("draws", 250) or 250))
    nch = max(1, int(spec.get("chains", 4) or 4))
    bench = spec.get("benchmark")
    bench = float(bench) if bench not in (None, "") else None
    seed = N.seed_of(spec, 2011)
    rng = np.random.default_rng(seed)
    distinct([yn, tn], xs)
    d = _num_frame(df, [yn, tn] + xs).dropna().reset_index(drop=True)
    y = d[yn].to_numpy(float)
    t = d[tn].to_numpy(float)
    if set(np.unique(t)) - {0.0, 1.0}:
        raise OESError(f"{tn} must be 0/1.")
    X = d[xs].to_numpy(float)
    n = len(d)
    n1 = int(t.sum())
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"What is the effect of {tn} on {yn} for the treated, once the covariates are allowed to matter in any nonlinear way?",
        [("Design", f"{n} units: {n1} treated, {n - n1} comparison", "Observational comparison: identification rests on no unmeasured confounding given the covariates."),
         ("Outcome", f"{yn}: mean {N.num(y.mean(), 1)}, zeros {N.pct(np.mean(y == 0))}", "BART models the outcome surface without choosing functional forms; zeros are left in the outcome."),
         ("Covariates", ", ".join(xs), "Every covariate can enter with any interaction; nothing is hand-specified."),
         ("Estimand", "average effect on the treated (ATT), and effects by subgroup", "The posterior of every unit's effect comes free with the fit."),
         ("Prior and sampler", f"{m} trees, Chipman-George-McCulloch defaults (alpha 0.95, beta 2, k 2, nu 3, q 0.9); {nch} chains", "Defaults work well in many settings (Chipman, George and McCulloch 2010); Stage 6 changes k, Stage 5 compares the chains.")],
        [(n1 < 50, ("Fewer than 50 treated units", "Subgroup effects will be very imprecise."))])))
    # ---------------------------------------------------------------- stage 2
    ps = np.asarray(_logit_p(t, X)[0])
    smd = []
    for j, nm in enumerate(xs):
        a, b = X[t == 1, j], X[t == 0, j]
        sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        smd.append((nm, a.mean(), b.mean(), (a.mean() - b.mean()) / sd if sd > 0 else 0.0))
    maxsmd = max(abs(s_[3]) for s_ in smd)
    out_hi = float(np.mean(ps[t == 1] > ps[t == 0].max()))
    out_lo = float(np.mean(ps[t == 0] < ps[t == 1].min()))
    Xo = np.column_stack([np.ones(n), t, X])
    bo, Vo, eo = _ols(y, Xo)
    yh = Xo @ bo
    Xr = np.column_stack([Xo, yh ** 2, yh ** 3])
    br, Vr, _ = _ols(y, Xr)
    W = br[-2:] @ np.linalg.solve(Vr[-2:, -2:], br[-2:])
    pre = [N.vrow("Largest standardised mean difference of a covariate", maxsmd, None, 0.25, "imbalanced" if maxsmd > 0.25 else "balanced",
                  "Differences above 0.25 standard deviations make linear adjustment rely on extrapolation (Imbens and Rubin 2015)."),
           N.vrow("Treated units with a propensity score above every comparison unit", N.pct(out_hi), None, None, "overlap problem" if out_hi > 0.05 else "overlap adequate",
                  "Effects for these units are extrapolations; Stage 6 trims them (min-max rule, Dehejia and Wahba 1999)."),
           N.vrow("Comparison units with a propensity score below every treated unit", N.pct(out_lo), None, None, "many irrelevant controls" if out_lo > 0.2 else "",
                  "For the ATT such controls carry little information; a flexible model can still use them for the shape of the outcome surface."),
           N.vrow("RESET test of the linear outcome model (squares and cubes of the fit)", float(W), float(stats.chi2.sf(W, 2)), float(stats.chi2.ppf(0.95, 2)),
                  "nonlinear" if stats.chi2.sf(W, 2) < 0.05 else "linear adequate", "Rejecting linearity favours a flexible outcome model such as BART.", dist="chi2", df=2)]
    tabs.append(N.stage(2, N.vtable("Pre-estimation tests", pre)))
    tabs.append(N.stage(2, table("Covariate balance", ["Covariate", "Treated mean", "Comparison mean", "Standardised difference"], [[a, f(b, 3), f(c, 3), f(dd, 3)] for a, b, c, dd in smd])))
    tabs.append(N.stage(3, N.tree_table([
        ("Covariates balanced?", f"largest SMD {N.num(maxsmd, 2)}", "no" if maxsmd > 0.25 else "yes", "regression adjustment alone would extrapolate" if maxsmd > 0.25 else "simple adjustment would do"),
        ("Linear outcome model adequate?", f"RESET {N.pv(stats.chi2.sf(W, 2))}", "no" if stats.chi2.sf(W, 2) < 0.05 else "yes", "flexible outcome model" if stats.chi2.sf(W, 2) < 0.05 else "BART as a check on the linear model"),
        ("Outcome model or weighting?", "BART fits the response surface with posterior uncertainty", "outcome model (Hill 2011)", "IPW is reported beside it as a design-based comparison"),
        ("Guard against regularisation-induced confounding?", "propensity score as an extra covariate", "ps-BART", "Hahn, Murray and Carvalho (2020) recommend adding the estimated propensity score"),
        ("Chosen estimator", "", "BART and ps-BART posterior ATT", "posterior means and 95% credible intervals")])))
    # ---------------------------------------------------------------- stage 4
    def fit_bart(Xmat, kk=2.0, mm=m, bb=burn, kp=keep, sub=None, chains=nch):
        ix = np.arange(n) if sub is None else sub
        Xf = np.column_stack([t[ix], Xmat[ix]])
        Xcf = np.column_stack([1 - t[ix], Xmat[ix]])
        Xb, cuts = _bin(Xf)
        X2b = _bin_with(Xcf, cuts)
        Xl = np.column_stack([np.ones(len(ix)), Xf])
        e_ = y[ix] - Xl @ np.linalg.lstsq(Xl, y[ix], rcond=None)[0]
        sh = np.sqrt(e_ @ e_ / (len(ix) - Xl.shape[1]))
        res = [_bart_fit(Xb, y[ix], X2b, m=mm, burn=bb, keep=kp, k=kk, sig_hat=sh, rng=np.random.default_rng(rng.integers(2 ** 31))) for _ in range(chains)]
        F = np.concatenate([r_[0] for r_ in res]); F2 = np.concatenate([r_[1] for r_ in res])
        sgn = 2 * t[ix] - 1
        ite = (F - F2) * sgn[None, :]
        return dict(ite=ite, F=F, F2=F2, S=np.concatenate([r_[2] for r_ in res]), Sch=[r_[2] for r_ in res], acc=float(np.mean([r_[3] for r_ in res])), ix=ix, kp=kp, ch=chains)
    B1 = fit_bart(X, chains=max(1, nch // 2))
    B2 = fit_bart(np.column_stack([X, ps]))
    tr = t == 1

    def att_of(B, mask=None):
        tt = t[B["ix"]] == 1
        if mask is not None:
            tt = tt & mask[B["ix"]]
        return B["ite"][:, tt].mean(1)
    a1, a2 = att_of(B1), att_of(B2)
    naive = y[tr].mean() - y[~tr].mean()
    w_ = ps / (1 - ps)
    ipw = y[tr].mean() - np.sum(w_[~tr] * y[~tr]) / np.sum(w_[~tr])
    bt = []
    for _ in range(200):
        ib = rng.integers(0, n, n)
        if t[ib].sum() < 5 or t[ib].sum() > n - 5:
            continue
        pb = np.asarray(_logit_p(t[ib], X[ib])[0])
        wb = pb / (1 - pb)
        tb = t[ib] == 1
        bt.append(y[ib][tb].mean() - np.sum(wb[~tb] * y[ib][~tb]) / np.sum(wb[~tb]))
    rows = [["Difference in means", f(naive, 2), "", "", "", ""], _row("OLS adjustment (coefficient on the treatment)", bo[1], np.sqrt(Vo[1, 1]), 2),
            _row("IPW for the ATT (odds weights, bootstrap s.e.)", ipw, float(np.std(bt, ddof=1)), 2),
            ["BART (Hill 2011), posterior mean and s.d.", f(a1.mean(), 2), f(a1.std(), 2), "", "", f"{N.num(np.quantile(a1, 0.025), 1)} to {N.num(np.quantile(a1, 0.975), 1)}"],
            ["ps-BART (propensity score added), posterior mean and s.d.", f(a2.mean(), 2), f(a2.std(), 2), "", "", f"{N.num(np.quantile(a2, 0.025), 1)} to {N.num(np.quantile(a2, 0.975), 1)}"]]
    if bench is not None:
        rows.append(["Experimental benchmark (from the user)", f(bench, 2), "", "", "", ""])
    tabs.append(N.stage(4, table(f"Effect of {tn} on {yn} for the treated", EST_COLS, rows,
                                 "BART rows report the posterior mean, posterior standard deviation and the 95% credible interval of the ATT.")))
    # ---------------------------------------------------------------- stage 5
    sd_cf = B2["F2"].std(0)
    sd_f = B2["F"].std(0)
    ratio = sd_cf[tr] / sd_f[tr]
    supp = ~(((t == 1) & (ps > ps[t == 0].max())) | ((t == 0) & (ps < ps[t == 1].min())))
    kp2 = B2["kp"]
    a_ch = [a2[c * kp2:(c + 1) * kp2] for c in range(B2["ch"])]
    rh_a = _rhat(a_ch) if B2["ch"] > 1 else np.nan
    rh_s = _rhat(B2["Sch"]) if B2["ch"] > 1 else np.nan
    gz_s = _geweke(B2["Sch"][0])
    ess_a = float(sum(_ess(c_) for c_ in a_ch))
    diag = [N.vrow(f"Split R-hat of the ATT ({B2['ch']} chains)", rh_a, None, 1.05, "chains agree" if rh_a < 1.05 else ("chains disagree" if np.isfinite(rh_a) else ""),
                   "Above about 1.05 the chains have not mixed: raise the burn-in, the draws or the number of trees (Gelman et al. 2013)."),
            N.vrow(f"Split R-hat of sigma ({B2['ch']} chains)", rh_s, None, 1.05, "chains agree" if rh_s < 1.05 else ("chains disagree" if np.isfinite(rh_s) else ""), ""),
            N.vrow("Geweke test, sigma, first chain (first 10% against last 50%)", gz_s[0], gz_s[1], 1.96, "stationary" if gz_s[1] >= 0.05 else "drifting",
                   "Rejecting equal means suggests a longer burn-in.", dist="norm"),
            N.vrow("Effective sample size of the ATT draws (sum over chains)", ess_a, None, None, f"of {len(a2)} draws", "Below about 200 the credible interval is noisy; raise the number of draws."),
            N.vrow("Acceptance rate of tree moves", B2["acc"], None, None, "", "Typical BART samplers accept a small share of grow and prune proposals."),
            N.vrow("Counterfactual against factual posterior s.d., treated units (median ratio)", float(np.median(ratio)), None, None,
                   f"{N.pct(np.mean(ratio > 2))} of treated above 2", "Posterior uncertainty grows where the model extrapolates; Hill and Su (2013) use this signal to detect missing common support. "
                   "A ratio far above 1 for many units means the ATT leans on extrapolation; Stage 6 trims to common support.")]
    tabs.append(N.stage(5, N.vtable("Post-estimation diagnostics (ps-BART)", diag)))
    charts.append(chart("Posterior draws of the ATT (ps-BART, in draw order)", list(range(1, len(a2) + 1, max(1, len(a2) // 300))), [("ATT", list(a2[::max(1, len(a2) // 300)]))], "draw", "ATT"))
    # ---------------------------------------------------------------- stage 6
    Xps = np.column_stack([X, ps])
    rob = [["ps-BART (baseline)", f(a2.mean(), 2), f"{N.num(np.quantile(a2, 0.025), 1)} to {N.num(np.quantile(a2, 0.975), 1)}"]]
    B3 = fit_bart(Xps, kk=3.0, chains=max(1, nch // 2))
    a3 = att_of(B3)
    rob.append(["Stronger shrinkage of the trees (k = 3)", f(a3.mean(), 2), f"{N.num(np.quantile(a3, 0.025), 1)} to {N.num(np.quantile(a3, 0.975), 1)}"])
    if not supp.all():
        sub = np.where(supp)[0]
        B4 = fit_bart(Xps, sub=sub, chains=max(1, nch // 2))
        a4 = att_of(B4)
        rob.append([f"Common support by the propensity score (min-max rule, {int((~supp).sum())} units dropped)", f(a4.mean(), 2), f"{N.num(np.quantile(a4, 0.025), 1)} to {N.num(np.quantile(a4, 0.975), 1)}"])
    hi_r = np.zeros(n, bool); hi_r[np.where(tr)[0][ratio > 2]] = True
    if 0 < hi_r.sum() < tr.sum() - 10:
        B5 = fit_bart(Xps, sub=np.where(~hi_r)[0], chains=max(1, nch // 2))
        a5 = att_of(B5)
        rob.append([f"Treated units with uncertainty ratio above 2 dropped ({int(hi_r.sum())})", f(a5.mean(), 2), f"{N.num(np.quantile(a5, 0.025), 1)} to {N.num(np.quantile(a5, 0.975), 1)}"])
    rob.append(["BART without the propensity score", f(a1.mean(), 2), f"{N.num(np.quantile(a1, 0.025), 1)} to {N.num(np.quantile(a1, 0.975), 1)}"])
    tabs.append(N.stage(6, table("Robustness of the ATT", ["Variant", "Posterior mean", "95% credible interval"], rob)))
    # ---------------------------------------------------------------- stage 7
    grows = []
    for j, nm in enumerate(xs):
        v = X[:, j]
        u = np.unique(v)
        if len(u) == 2:
            for val in u:
                mk = v == val
                if (mk & tr).sum() >= 10:
                    a_ = att_of(B2, mk)
                    grows.append([f"{nm} = {N.num(val, 0)}", int((mk & tr).sum()), f(a_.mean(), 1), f"{N.num(np.quantile(a_, 0.025), 1)} to {N.num(np.quantile(a_, 0.975), 1)}", f(np.mean(a_ > 0), 3)])
    tabs.append(N.stage(7, table("Effects for subgroups of the treated (ps-BART)", ["Subgroup", "Treated units", "Posterior mean", "95% credible interval", "Posterior P(effect > 0)"], grows,
                                 "Subgroup effects come from the same posterior; they need no new model and no multiple-testing correction in the Bayesian sense, but they are descriptive.")))
    cont = [j for j, nm in enumerate(xs) if len(np.unique(X[:, j])) > 5]
    if cont:
        j = cont[0]
        v = X[tr, j]
        qs = np.unique(np.quantile(v, np.linspace(0, 1, 6)))
        cx, cy, lo_, hi_ = [], [], [], []
        ite_t = B2["ite"][:, t[B2["ix"]] == 1]
        for a_, b_ in zip(qs[:-1], qs[1:]):
            mk = (v >= a_) & (v <= b_)
            if mk.sum() >= 5:
                s_ = ite_t[:, mk].mean(1)
                cx.append(f"{N.num(a_, 0)}-{N.num(b_, 0)}"); cy.append(s_.mean()); lo_.append(np.quantile(s_, 0.025)); hi_.append(np.quantile(s_, 0.975))
        charts.append(chart(f"Effect on the treated by {xs[j]} (ps-BART, 95% band)", cx, [("posterior mean", cy)], xs[j], "effect", band=(lo_, hi_)))
    # ---------------------------------------------------------------- stage 8
    method = (f"We estimate the effect of {tn} on {yn} for the treated with Bayesian additive regression trees (Chipman, George and McCulloch 2010), fitting the outcome as an unknown function of "
              f"the treatment and the covariates and taking the posterior of the difference between each treated unit's fitted outcome with and without treatment (Hill 2011). "
              f"Following Hahn, Murray and Carvalho (2020) we add the estimated propensity score as a covariate. The sampler uses {m} trees and grow and prune moves, with {nch} chains of {burn} burn-in and {keep} kept draws each.")
    results = (f"The ps-BART posterior mean of the ATT is {N.num(a2.mean(), 0)} (95% credible interval {N.num(np.quantile(a2, 0.025), 0)} to {N.num(np.quantile(a2, 0.975), 0)}), "
               f"against {N.num(naive, 0)} for the raw difference in means and {N.num(bo[1], 0)} for OLS." + (f" The experimental benchmark is {N.num(bench, 0)}." if bench is not None else ""))
    limits = ("BART relaxes functional form, not the assumption of no unmeasured confounding. Where treated and comparison units do not overlap, the posterior widens but can still be wrong. "
              "The posterior is conditional on the default priors; Stage 6 varies the shrinkage.")
    referee = [("Is the result driven by functional form?", "Stage 4: OLS, IPW and BART side by side."), ("Is there common support?", "Stage 2 overlap and Stage 5 flagged units."),
               ("Did the sampler converge?", "Stage 5 Geweke tests and effective sample size."), ("Who benefits?", "Stage 7 subgroup effects.")]
    exhibits = [("Table 1", "Covariate balance", "Stage 2"), ("Table 2", "ATT by estimator", "Stage 4"), ("Table 3", "Robustness", "Stage 6"),
                ("Table 4", "Subgroup effects", "Stage 7"), ("Figure 1", "Effect by a continuous covariate", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("bart", spec, seed)
    summary = [stat("Units", n), stat("Treated", n1), stat("ATT, ps-BART", float(a2.mean()), 2), stat("ATT, BART", float(a1.mean()), 2), stat("ATT, OLS", float(bo[1]), 2), stat("Largest SMD", maxsmd, 3)]
    notes = ["Nine stages: design, balance, overlap and linearity tests, choice of estimator, BART and ps-BART posteriors, MCMC and support diagnostics, robustness, subgroup effects, paper kit, reproducibility.",
             "References: Chipman, George and McCulloch (2010), Annals of Applied Statistics 4, 266-298; Hill (2011), Journal of Computational and Graphical Statistics 20, 217-240; "
             "Hill and Su (2013), Annals of Applied Statistics 7, 1386-1420; Gelman, Carlin, Stern, Dunson, Vehtari and Rubin (2013), Bayesian Data Analysis, 3rd ed., CRC Press; Hahn, Murray and Carvalho (2020), Bayesian Analysis 15, 965-1056; Dehejia and Wahba (1999), Journal of the American Statistical Association 94, 1053-1062; "
             "LaLonde (1986), American Economic Review 76, 604-620; Imbens and Rubin (2015), Causal Inference for Statistics, Social, and Biomedical Sciences, Cambridge University Press."]
    return result("bart", f"BART effect of {tn} on {yn}", n, summary, tabs, charts, notes)


# ==================================================================================================== 44 policy
def _dr_scores(y, t, X, folds, e_known=None):
    """Cross-fitted doubly robust (AIPW) scores with linear outcome models by arm and a logit propensity score."""
    n = len(y)
    mu1, mu0, e = np.zeros(n), np.zeros(n), np.zeros(n)
    Xc = np.column_stack([np.ones(n), X])
    for k_ in np.unique(folds):
        tr_, te = folds != k_, folds == k_
        for a, store in ((1, mu1), (0, mu0)):
            ix = tr_ & (t == a)
            b = np.linalg.lstsq(Xc[ix], y[ix], rcond=None)[0]
            store[te] = Xc[te] @ b
        if e_known is None:
            from statsmodels.api import GLM, families
            m_ = GLM(t[tr_], Xc[tr_], family=families.Binomial()).fit()
            e[te] = np.clip(m_.predict(Xc[te]), 0.01, 0.99)
        else:
            e[te] = e_known
    G = mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)
    return G, e


def _cuts(v, q=20):
    u = np.unique(v)
    return u[:-1] if len(u) <= q else np.unique(np.quantile(v, np.linspace(0, 1, q + 1)[1:-1]))


def _best_depth1(G, P, cuts):
    """Best single split (and the no-split rule) maximising the sum of scores of treated units."""
    best = (max(G.sum(), 0.0), None)
    for j in range(P.shape[1]):
        o = np.argsort(P[:, j], kind="stable")
        vs, cs = P[o, j], np.cumsum(G[o])
        tot = cs[-1] if len(cs) else 0.0
        for c in cuts[j]:
            i = np.searchsorted(vs, c, side="right")
            if i == 0 or i == len(vs):
                continue
            L, R = cs[i - 1], tot - cs[i - 1]
            val = max(L, 0) + max(R, 0)
            if val > best[0] + 1e-12:
                best = (val, (j, c, L > 0, R > 0))
    return best


def _learn_tree(G, P, cuts, depth):
    if depth == 1:
        v, sp = _best_depth1(G, P, cuts)
        return v, ("leaf", G.sum() > 0) if sp is None else ("split", sp[0], sp[1], ("leaf", sp[2]), ("leaf", sp[3]))
    best = (max(G.sum(), 0.0), ("leaf", G.sum() > 0))
    v1, t1 = _learn_tree(G, P, cuts, 1)
    if v1 > best[0]:
        best = (v1, t1)
    for j in range(P.shape[1]):
        for c in cuts[j]:
            lm = P[:, j] <= c
            if lm.sum() < 10 or (~lm).sum() < 10:
                continue
            vl, tl = _learn_tree(G[lm], P[lm], cuts, 1)
            vr, tr_ = _learn_tree(G[~lm], P[~lm], cuts, 1)
            if vl + vr > best[0] + 1e-12:
                best = (vl + vr, ("split", j, c, tl, tr_))
    return best


def _apply_tree(tree, P):
    if tree[0] == "leaf":
        return np.full(len(P), bool(tree[1]))
    _, j, c, tl, tr_ = tree
    out = np.zeros(len(P), bool)
    lm = P[:, j] <= c
    out[lm] = _apply_tree(tl, P[lm])
    out[~lm] = _apply_tree(tr_, P[~lm])
    return out


def _tree_text(tree, names, cond=()):
    if tree[0] == "leaf":
        return [(" and ".join(cond) or "everyone", bool(tree[1]))]
    _, j, c, tl, tr_ = tree
    return _tree_text(tl, names, cond + (f"{names[j]} <= {N.num(c, 2)}",)) + _tree_text(tr_, names, cond + (f"{names[j]} > {N.num(c, 2)}",))


def _cv_policy(G, P, cuts, depth, folds):
    """Out-of-fold value of a tree learned on the other folds; returns per-unit treatment indicators."""
    pi = np.zeros(len(G), bool)
    roots = []
    for k_ in np.unique(folds):
        tr_ = folds != k_
        _, tree = _learn_tree(G[tr_], P[tr_], cuts, depth)
        pi[~tr_] = _apply_tree(tree, P[~tr_])
        roots.append(tree[1] if tree[0] == "split" else None)
    return pi, roots


def policy(df, spec):
    yn = need(spec, "y", "outcome")
    tn = need(spec, "treatment", "binary treatment")
    xs = as_list(spec.get("x")) or []
    px = as_list(spec.get("policy_x")) or xs
    if not xs:
        raise OESError("Choose the covariates.")
    ek = spec.get("propensity")
    ek = float(ek) if ek not in (None, "") else None
    cost = float(spec.get("cost", 0) or 0)
    K = max(2, int(spec.get("folds", 5) or 5))
    seed = N.seed_of(spec, 2021)
    rng = np.random.default_rng(seed)
    distinct([yn, tn], list(dict.fromkeys(xs + px)))
    allx = list(dict.fromkeys(xs + px))
    d = _num_frame(df, [yn, tn] + allx).dropna().reset_index(drop=True)
    y, t = d[yn].to_numpy(float), d[tn].to_numpy(float)
    if set(np.unique(t)) - {0.0, 1.0}:
        raise OESError(f"{tn} must be 0/1.")
    X, P = d[xs].to_numpy(float), d[px].to_numpy(float)
    n = len(d)
    folds = rng.permutation(np.arange(n) % K)
    cuts = [_cuts(P[:, j]) for j in range(P.shape[1])]
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"Whom should {tn} be offered to, if the goal is the largest average {yn}" + (f" net of a cost of {N.num(cost, 0)} per treated person" if cost else "") + "?",
        [("Design", f"{n} units: {int(t.sum())} treated, {int(n - t.sum())} not", "Randomised assignment (known propensity score)." if ek is not None else "Observational data: scores rely on no unmeasured confounding."),
         ("Policy variables", ", ".join(px), "A rule may use only these variables, which must be known before treatment is assigned."),
         ("Policy class", "treat everyone, treat no one, and decision trees of depth 1 and 2", "Shallow trees are easy to explain and to implement; Kitagawa and Tetenov (2018) bound the regret of rules in classes of limited complexity."),
         ("Scores", f"doubly robust (AIPW) scores, cross-fitted over {K} folds", "Athey and Wager (2021): maximise the average score of the treated units over the policy class."),
         ("Cost", N.num(cost, 2), "Subtracted from every unit's score, so a rule treats only where the effect beats the cost.")],
        [(n < 500, ("Fewer than 500 units", "Learned rules are noisy; trust the cross-validated value (Stage 4), not the in-sample value."))])))
    # ---------------------------------------------------------------- stage 2
    Xc = np.column_stack([np.ones(n), X])
    bt_, Vt_, _ = _ols(t, Xc)
    Wb = bt_[1:] @ np.linalg.solve(Vt_[1:, 1:], bt_[1:])
    G0, e = _dr_scores(y, t, X, folds, ek)
    G = G0 - cost
    Pc = np.column_stack([np.ones(n), P])
    bg, Vg, _ = _ols(G, Pc)
    Wh = bg[1:] @ np.linalg.solve(Vg[1:, 1:], bg[1:])
    pre = [N.vrow("Balance: treatment regressed on the covariates (joint Wald)", float(Wb), float(stats.chi2.sf(Wb, X.shape[1])), float(stats.chi2.ppf(0.95, X.shape[1])),
                  "balanced" if stats.chi2.sf(Wb, X.shape[1]) >= 0.05 else "imbalanced",
                  "In an experiment this checks the randomisation; if it fails, use the estimated propensity score." if ek is not None else "Expected to fail in observational data; the scores adjust through the propensity score.", dist="chi2", df=X.shape[1]),
           N.vrow("Propensity score range", f"{N.num(e.min(), 3)} to {N.num(e.max(), 3)}", None, None, "fixed by design" if ek is not None else ("near 0 or 1" if (e.min() < 0.05 or e.max() > 0.95) else "away from 0 and 1"),
                  "Scores divide by e and 1 - e; values near 0 or 1 make them explode."),
           N.vrow("Heterogeneity: scores regressed on the policy variables (joint Wald)", float(Wh), float(stats.chi2.sf(Wh, P.shape[1])), float(stats.chi2.ppf(0.95, P.shape[1])),
                  "heterogeneous" if stats.chi2.sf(Wh, P.shape[1]) < 0.05 else "no evidence of heterogeneity",
                  "Without heterogeneity along the policy variables, no targeted rule can beat treating everyone (or no one); proceed, but expect a small gain.", dist="chi2", df=P.shape[1])]
    tabs.append(N.stage(2, N.vtable("Pre-estimation tests", pre)))
    # ---------------------------------------------------------------- stage 4 (stage 3 uses the cross-validated values)
    res = {}
    for depth in (1, 2):
        val, tree = _learn_tree(G, P, cuts, depth)
        picv, roots = _cv_policy(G, P, cuts, depth, folds)
        res[depth] = dict(val=val / n, tree=tree, pi=_apply_tree(tree, P), picv=picv, roots=roots)
    # linear rule: treat if the out-of-fold linear prediction of the score is positive
    lin = np.zeros(n, bool)
    for k_ in range(K):
        tr_ = folds != k_
        b_ = np.linalg.lstsq(Pc[tr_], G[tr_], rcond=None)[0]
        lin[~tr_] = Pc[~tr_] @ b_ > 0

    def gain(pi):
        g = G * pi
        return float(g.mean()), float(g.std(ddof=1) / np.sqrt(n))
    cvd = {dd: gain(res[dd]["picv"])[0] for dd in (1, 2)}
    dbest = 2 if cvd[2] > cvd[1] else 1
    tabs.append(N.stage(3, N.tree_table([
        ("Propensity score known?", "randomised" if ek is not None else "observational", "yes" if ek is not None else "no", f"e = {N.num(ek, 3)} for all" if ek is not None else "cross-fitted logit"),
        ("Heterogeneity along the policy variables?", f"Wald {N.pv(stats.chi2.sf(Wh, P.shape[1]))}", "yes" if stats.chi2.sf(Wh, P.shape[1]) < 0.05 else "weak", "targeting can pay" if stats.chi2.sf(Wh, P.shape[1]) < 0.05 else "treat-all may be as good"),
        ("Depth of the tree", f"cross-validated gain: depth 1 {N.num(cvd[1], 1)}, depth 2 {N.num(cvd[2], 1)}", f"depth {dbest}", "deeper trees fit noise in small samples"),
        ("Does the tree beat treating everyone out of sample?", f"treat-all {N.num(G.mean(), 1)} against tree {N.num(cvd[dbest], 1)}", "yes" if cvd[dbest] > G.mean() else "no",
         "targeted rule" if cvd[dbest] > G.mean() else "recommend treating everyone; the tree in Stage 7 only describes where effects look larger"),
        ("Chosen rule", "", f"depth-{dbest} tree learned on the full sample" if cvd[dbest] > G.mean() else "treat everyone", "honest values are the cross-validated ones")])))
    rows = []
    for nm, pi, note in [("Treat no one", np.zeros(n, bool), ""), ("Treat everyone", np.ones(n, bool), ""),
                         ("Depth-1 tree, in sample", res[1]["pi"], "optimistic"), ("Depth-1 tree, cross-validated", res[1]["picv"], "honest"),
                         ("Depth-2 tree, in sample", res[2]["pi"], "optimistic"), ("Depth-2 tree, cross-validated", res[2]["picv"], "honest"),
                         ("Linear score rule, cross-validated", lin, "honest")]:
        gm, gs = gain(pi)
        rows.append([nm, N.pct(pi.mean()), f(gm, 2), f(gs, 2) if pi.any() else "", note])
    tabs.append(N.stage(4, table(f"Value of each rule: average gain in {yn} per person over treating no one" + (" (net of cost)" if cost else ""), ["Rule", "Share treated", "Gain", "s.e.", "Note"], rows,
                                 "The gain of a rule is the mean of the doubly robust score over the units it treats (zero for the others). In-sample values reuse the data that chose the rule.")))
    # ---------------------------------------------------------------- stage 5
    pb = res[dbest]["picv"]
    dlt = G * pb - G
    t_d = dlt.mean() / (dlt.std(ddof=1) / np.sqrt(n))
    rootvars = [px[r_] if r_ is not None else "no split" for r_ in res[dbest]["roots"]]
    common_root = max(set(rootvars), key=rootvars.count)
    diag = [N.vrow(f"Cross-validated depth-{dbest} rule against treating everyone (paired t)", float(t_d), float(2 * stats.norm.sf(abs(t_d))), 1.96,
                   "targeting helps" if (t_d > 1.96) else ("treating everyone is better" if t_d < -1.96 else "no significant difference"),
                   "A targeted rule is worth its complexity only if it beats the simple rule out of sample.", dist="norm"),
            N.vrow("Stability of the root split across folds", f"{rootvars.count(common_root)} of {K}", None, None, f"root on {common_root}",
                   "If the folds disagree on the first split, the rule is fragile: report it as one of several near-equivalent rules."),
            N.vrow("Largest absolute score relative to the mean absolute score", float(np.max(np.abs(G)) / np.mean(np.abs(G))), None, None, "",
                   "A few huge scores (from extreme propensities or outcomes) can drive the rule; Stage 6 trims the outcome."),
            N.vrow("Share of negative scores", N.pct(np.mean(G < 0)), None, None, "", "Scores are noisy unit-level effects; only their averages within leaves are meaningful.")]
    tabs.append(N.stage(5, N.vtable("Post-estimation diagnostics", diag)))
    # ---------------------------------------------------------------- stage 6
    rob = []
    reps = []
    for r_ in range(5):
        f2 = np.random.default_rng(seed + 100 + r_).permutation(np.arange(n) % K)
        G2 = _dr_scores(y, t, X, f2, ek)[0] - cost
        pi2, _ = _cv_policy(G2, P, cuts, dbest, f2)
        reps.append((G2 * pi2).mean() - G2.mean())
    rob.append(["Five new fold assignments: cross-validated gain over treating everyone", f"mean {N.num(np.mean(reps), 1)}", f"range {N.num(min(reps), 1)} to {N.num(max(reps), 1)}"])
    Gm = (t * y / (e if ek is not None else t.mean()) - (1 - t) * y / (1 - (e if ek is not None else t.mean()))) - cost
    pim, _ = _cv_policy(Gm, P, cuts, dbest, folds)
    if ek is not None:
        Ge = _dr_scores(y, t, X, folds, None)[0] - cost
        pie, _ = _cv_policy(Ge, P, cuts, dbest, folds)
        rob.append(["Estimated propensity score instead of the known one", f"gain {N.num((Ge * pie).mean(), 1)}", f"treat-all {N.num(Ge.mean(), 1)}"])
    rob.append(["Scores without covariate adjustment (IPW only)", f"gain {N.num((Gm * pim).mean(), 1)}", f"treat-all {N.num(Gm.mean(), 1)}"])
    yt = np.minimum(y, np.quantile(y, 0.99))
    Gt = _dr_scores(yt, t, X, folds, ek)[0] - cost
    pit, _ = _cv_policy(Gt, P, cuts, dbest, folds)
    rob.append(["Outcome capped at its 99th percentile", f"gain {N.num((Gt * pit).mean(), 1)}", f"treat-all {N.num(Gt.mean(), 1)}"])
    c2 = cost + max(G0.mean() / 2, 0)
    Gc = G0 - c2
    pic, _ = _cv_policy(Gc, P, cuts, dbest, folds)
    rob.append([f"Cost raised to {N.num(c2, 0)} (half the average effect added)", f"gain {N.num((Gc * pic).mean(), 1)}, treats {N.pct(pic.mean())}", f"treat-all {N.num(Gc.mean(), 1)}"])
    tabs.append(N.stage(6, table("Robustness of the learned rule (cross-validated)", ["Variant", "Learned rule", "Comparison"], rob)))
    # ---------------------------------------------------------------- stage 7
    tree = res[dbest]["tree"]
    leaves = _tree_text(tree, px)
    lrows = []
    for cond, treat in leaves:
        mk = np.ones(n, bool)
        for part in cond.split(" and ") if cond != "everyone" else []:
            nm_, op, v = part.rsplit(" ", 2)
            j = px.index(nm_)
            mk &= (P[:, j] <= float(v) + 1e-9) if op == "<=" else (P[:, j] > float(v) + 1e-9)
        lrows.append([cond, N.pct(mk.mean()), f(G0[mk].mean(), 1) if mk.any() else "", f(G0[mk].std(ddof=1) / np.sqrt(max(mk.sum(), 2)), 1) if mk.sum() > 1 else "", "treat" if treat else "do not treat"])
    tabs.append(N.stage(7, table(f"The learned depth-{dbest} rule", ["Group", "Share of sample", f"Average effect on {yn} (mean score)", "s.e.", "Decision"], lrows,
                                 "Effects are means of the doubly robust scores within each group; with a cost, the decision compares them with the cost.")))
    charts.append(chart("Cross-validated gain over treating no one", ["treat everyone", "depth-1 tree", "depth-2 tree", "linear rule"],
                        [("gain", [gain(np.ones(n, bool))[0], cvd[1], cvd[2], gain(lin)[0]])], "rule", f"gain in {yn}", kind="bar"))
    # ---------------------------------------------------------------- stage 8
    method = (f"We learn a rule that assigns {tn} from {', '.join(px)} by maximising the average doubly robust score of the treated over decision trees of depth one and two "
              f"(Athey and Wager 2021; Kitagawa and Tetenov 2018). Scores combine outcome regressions by arm and the {'known' if ek is not None else 'estimated'} propensity score, cross-fitted over {K} folds. "
              f"We judge rules by their cross-validated value: each fold's rule is learned on the other folds.")
    results = (f"Treating everyone raises average {yn} by {N.num(G.mean(), 0)}" + (" net of cost" if cost else "") + f" (s.e. {N.num(G.std(ddof=1) / np.sqrt(n), 0)}). "
               f"The cross-validated depth-{dbest} tree gains {N.num(cvd[dbest], 0)} while treating {N.pct(pb.mean())}; against treating everyone the difference has t = {N.num(t_d, 2)}, "
               f"so {'the targeted rule is preferred' if (cvd[dbest] > G.mean() and t_d > 1.96) else ('the targeted rule is ahead but not significantly' if cvd[dbest] > G.mean() else 'treating everyone is the recommended policy')}. "
               f"The full-sample tree is: " + "; ".join(f"{c_} -> {'treat' if tr_ else 'do not treat'}" for c_, tr_ in leaves) + ".")
    limits = ("The rule is optimal only within the class of shallow trees and for the population sampled. Doubly robust scores are noisy unit by unit, so leaf effects carry wide intervals. "
              "With small samples, cross-validated values themselves vary with the fold assignment (Stage 6).")
    referee = [("Is the gain real or overfitting?", "Stage 4 cross-validated values and Stage 5 paired test."), ("Is the rule stable?", "Stage 5 root splits and Stage 6 fold assignments."),
               ("Would a simpler rule do?", "Stage 4 treat-all and linear rule."), ("What if treatment is costly?", "Stage 6 higher cost.")]
    exhibits = [("Table 1", "Balance and heterogeneity tests", "Stage 2"), ("Table 2", "Value of each rule", "Stage 4"), ("Table 3", "The learned rule", "Stage 7"),
                ("Table 4", "Robustness", "Stage 6"), ("Figure 1", "Cross-validated gains", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("policy", spec, seed)
    summary = [stat("Units", n), stat("Treat-all gain", float(G.mean()), 2), stat(f"Depth-{dbest} tree gain (CV)", cvd[dbest], 2), stat("Share treated by the rule (CV)", float(pb.mean()), 3),
               stat("Paired t against treat-all", float(t_d), 3)]
    notes = ["Nine stages: design, balance, propensity and heterogeneity tests, choice of tree depth, values of rules in and out of sample, diagnostics, robustness, the learned rule, paper kit, reproducibility.",
             "References: Athey and Wager (2021), Econometrica 89, 133-161; Kitagawa and Tetenov (2018), Econometrica 86, 591-616; Zhou, Athey and Wager (2023), Operations Research 71, 148-183; "
             "Robins, Rotnitzky and Zhao (1994), Journal of the American Statistical Association 89, 846-866; Chernozhukov et al. (2018), Econometrics Journal 21, C1-C68; "
             "Dehejia and Wahba (1999), Journal of the American Statistical Association 94, 1053-1062."]
    return result("policy", f"Policy learning for {tn}", n, summary, tabs, charts, notes)


# ==================================================================================================== 45 conformal
def _cq(scores, alpha):
    """Conformal quantile: the ceil((n+1)(1-alpha))-th smallest score (infinite if that exceeds n)."""
    s = np.sort(scores)
    k_ = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return float(s[k_ - 1]) if k_ <= len(s) else np.inf


def _conformal_all(y, Xd, tr, te, alpha, rng, cal_share=0.5, K=10):
    """Intervals at the test rows from five methods; Xd includes the constant."""
    out = {}
    Xtr, ytr, Xte = Xd[tr], y[tr], Xd[te]
    ntr, k = Xtr.shape
    A = np.linalg.pinv(Xtr.T @ Xtr)
    b = A @ Xtr.T @ ytr
    e = ytr - Xtr @ b
    s = np.sqrt(e @ e / (ntr - k))
    hte = np.einsum("ij,jk,ik->i", Xte, A, Xte)
    mte = Xte @ b
    tq = stats.t.ppf(1 - alpha / 2, ntr - k)
    out["Gaussian OLS interval"] = (mte - tq * s * np.sqrt(1 + hte), mte + tq * s * np.sqrt(1 + hte))
    perm = rng.permutation(ntr)
    ncal = int(cal_share * ntr)
    ic, ip = perm[:ncal], perm[ncal:]
    bp = np.linalg.lstsq(Xtr[ip], ytr[ip], rcond=None)[0]
    q = _cq(np.abs(ytr[ic] - Xtr[ic] @ bp), alpha)
    out["Split conformal"] = (Xte @ bp - q, Xte @ bp + q)
    blo = _qreg(ytr[ip], Xtr[ip], alpha / 2); bhi = _qreg(ytr[ip], Xtr[ip], 1 - alpha / 2)
    E = np.maximum(Xtr[ic] @ blo - ytr[ic], ytr[ic] - Xtr[ic] @ bhi)
    qc = _cq(E, alpha)
    out["Conformalized quantile regression (CQR)"] = (Xte @ blo - qc, Xte @ bhi + qc)
    h = np.einsum("ij,jk,ik->i", Xtr, A, Xtr)
    R = np.abs(e / (1 - h))                                       # leave-one-out residuals
    D = A @ (Xtr * (e / (1 - h))[:, None]).T                       # beta - beta_(-i), columns i
    mloo = mte[None, :] - (Xte @ D).T                              # n_train x n_test predictions without unit i
    lo_k = int(np.floor(alpha * (ntr + 1))); hi_k = int(np.ceil((1 - alpha) * (ntr + 1)))
    L = np.sort(mloo - R[:, None], 0); U = np.sort(mloo + R[:, None], 0)
    out["Jackknife+"] = (L[lo_k - 1] if lo_k >= 1 else np.full(Xte.shape[0], -np.inf), U[hi_k - 1] if hi_k <= ntr else np.full(Xte.shape[0], np.inf))
    fo = rng.permutation(np.arange(ntr) % K)
    mcv = np.zeros((ntr, Xte.shape[0])); Rcv = np.zeros(ntr)
    for k_ in range(K):
        ix = fo == k_
        bk = np.linalg.lstsq(Xtr[~ix], ytr[~ix], rcond=None)[0]
        Rcv[ix] = np.abs(ytr[ix] - Xtr[ix] @ bk)
        mcv[ix] = (Xte @ bk)[None, :]
    L = np.sort(mcv - Rcv[:, None], 0); U = np.sort(mcv + Rcv[:, None], 0)
    out["CV+ (10 folds)"] = (L[lo_k - 1] if lo_k >= 1 else np.full(Xte.shape[0], -np.inf), U[hi_k - 1] if hi_k <= ntr else np.full(Xte.shape[0], np.inf))
    return out, mte


def conformal(df, spec):
    yn = need(spec, "y", "outcome")
    xs = as_list(spec.get("x")) or []
    if not xs:
        raise OESError("Choose the predictors.")
    sq = as_list(spec.get("squares")) or []
    alpha = float(spec.get("alpha", 0.1) or 0.1)
    tshare = float(spec.get("test_share", 0.25) or 0.25)
    reps = max(5, int(spec.get("reps", 50) or 50))
    seed = N.seed_of(spec, 2019)
    rng = np.random.default_rng(seed)
    distinct([yn], xs)
    d = _num_frame(df, [yn] + xs).dropna().reset_index(drop=True)
    y = d[yn].to_numpy(float)
    X = d[xs].to_numpy(float)
    Xs = [X] + [d[[c_]].to_numpy(float) ** 2 for c_ in sq if c_ in xs]
    Xd = np.column_stack([np.ones(len(d))] + Xs)
    n = len(d)
    te = np.zeros(n, bool); te[rng.choice(n, int(tshare * n), replace=False)] = True
    tr = ~te
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"How wide must a prediction interval for {yn} be to contain the truth {N.pct(1 - alpha, 0)} of the time, without assuming normal errors?",
        [("Design", f"{n} observations: {int(tr.sum())} for fitting and calibration, {int(te.sum())} held out for evaluation", "Coverage is checked on data that no method has seen."),
         ("Predictors", ", ".join(xs) + (f"; squares of {', '.join(sq)}" if sq else ""), "The same mean model underlies every interval; conformal methods only change how its errors are turned into an interval."),
         ("Target coverage", N.pct(1 - alpha, 0), "Conformal methods guarantee at least this coverage on average over draws of the data, if the observations are exchangeable."),
         ("Methods", "Gaussian OLS interval, split conformal, CQR, jackknife+, CV+", "Split and CQR guarantee 1 - alpha; jackknife+ and CV+ guarantee 1 - 2 alpha in the worst case and about 1 - alpha in practice (Barber et al. 2021).")])))
    # ---------------------------------------------------------------- stage 2
    from statsmodels.stats.diagnostic import het_breuschpagan, acorr_ljungbox
    bo, Vo, eo = _ols(y[tr], Xd[tr], hc=False)
    bp_ = het_breuschpagan(eo, Xd[tr])
    yh = Xd[tr] @ bo
    Xr = np.column_stack([Xd[tr], yh ** 2, yh ** 3])
    br, Vr, _ = _ols(y[tr], Xr, hc=False)
    Wr = br[-2:] @ np.linalg.solve(Vr[-2:, -2:], br[-2:])
    lbq = acorr_ljungbox(y - Xd @ np.linalg.lstsq(Xd, y, rcond=None)[0], lags=[10], return_df=True)
    jb = stats.jarque_bera(eo)
    pre = [N.vrow("Breusch-Pagan test for heteroskedasticity", float(bp_[0]), float(bp_[1]), float(stats.chi2.ppf(0.95, Xd.shape[1] - 1)), "heteroskedastic" if bp_[1] < 0.05 else "homoskedastic",
                  "Heteroskedastic errors: a constant-width interval over-covers some units and under-covers others; CQR adapts the width.", dist="chi2", df=Xd.shape[1] - 1),
           N.vrow("Jarque-Bera test of normal errors", float(jb[0]), float(jb[1]), float(stats.chi2.ppf(0.95, 2)), "non-normal" if jb[1] < 0.05 else "normal",
                  "Non-normal errors break the Gaussian interval's coverage; conformal coverage does not need normality.", dist="chi2", df=2),
           N.vrow("RESET test of the mean model", float(Wr), float(stats.chi2.sf(Wr, 2)), float(stats.chi2.ppf(0.95, 2)), "misspecified" if stats.chi2.sf(Wr, 2) < 0.05 else "adequate",
                  "Conformal coverage holds even for a wrong mean model; a better model gives narrower intervals.", dist="chi2", df=2),
           N.vrow("Ljung-Box Q(10) of residuals in file order", float(lbq["lb_stat"].iloc[0]), float(lbq["lb_pvalue"].iloc[0]), float(stats.chi2.ppf(0.95, 10)),
                  "ordered data" if lbq["lb_pvalue"].iloc[0] < 0.05 else "no order effect",
                  "Random splits of this file keep the guarantee for these data; order in the file (time, place, sorting) warns that new data from elsewhere may not be exchangeable with them.", dist="chi2", df=10)]
    tabs.append(N.stage(2, N.vtable("Pre-estimation tests (fitting sample)", pre)))
    het = bp_[1] < 0.05
    tabs.append(N.stage(3, N.tree_table([
        ("Normal, homoskedastic errors?", f"JB {N.pv(jb[1])}, BP {N.pv(bp_[1])}", "no" if (het or jb[1] < 0.05) else "yes", "Gaussian interval unreliable" if (het or jb[1] < 0.05) else "Gaussian interval may do"),
        ("Exchangeable observations?", f"Ljung-Box {N.pv(lbq['lb_pvalue'].iloc[0])}", "yes" if lbq["lb_pvalue"].iloc[0] >= 0.05 else "within this sample", "conformal guarantees apply" if lbq["lb_pvalue"].iloc[0] >= 0.05 else "guarantees hold for random splits of this sample; be careful when predicting for new places or periods"),
        ("Width should adapt to the unit?", f"heteroskedasticity {'found' if het else 'not found'}", "yes" if het else "no", "CQR" if het else "split conformal"),
        ("Use every observation for fitting?", f"n = {int(tr.sum())} for fitting", "jackknife+ / CV+", "they avoid losing half the sample to calibration, at more computation"),
        ("Chosen method", "", "CQR" if het else "split conformal", "all five are reported; Stage 5 checks coverage across groups")])))
    # ---------------------------------------------------------------- stage 4
    ints, mte = _conformal_all(y, Xd, tr, te, alpha, rng)
    yt = y[te]
    rows = []
    for nm, (lo, hi) in ints.items():
        cov = np.mean((yt >= lo) & (yt <= hi))
        rows.append([nm, N.pct(cov), f(np.mean(hi - lo), 4), f(np.median(hi - lo), 4)])
    tabs.append(N.stage(4, table(f"Held-out coverage and width of {N.pct(1 - alpha, 0)} prediction intervals for {yn} ({int(te.sum())} test observations)",
                                 ["Method", "Coverage", "Mean width", "Median width"], rows)))
    # ---------------------------------------------------------------- stage 5
    diag = []
    nt = int(te.sum())
    for nm, (lo, hi) in ints.items():
        k_ = int(np.sum((yt >= lo) & (yt <= hi)))
        bt = stats.binomtest(k_, nt, 1 - alpha)
        diag.append(N.vrow(f"Exact binomial test of coverage = {N.pct(1 - alpha, 0)}: {nm}", k_ / nt, float(bt.pvalue), None, "coverage as targeted" if bt.pvalue >= 0.05 else ("under-covers" if k_ / nt < 1 - alpha else "over-covers"),
                           "One test split is a noisy check; Stage 6 repeats the split many times."))
    tabs.append(N.stage(5, N.vtable("Post-estimation diagnostics: marginal coverage", diag)))
    qb = np.quantile(mte, [0.2, 0.4, 0.6, 0.8])
    bix = np.searchsorted(qb, mte)
    crows = []
    for nm, (lo, hi) in ints.items():
        hit = (yt >= lo) & (yt <= hi)
        crows.append([nm] + [N.pct(np.mean(hit[bix == b_])) for b_ in range(5)] + [N.pct(min(np.mean(hit[bix == b_]) for b_ in range(5)))])
    tabs.append(N.stage(5, table("Conditional coverage by quintile of the predicted value (test sample)", ["Method", "Q1", "Q2", "Q3", "Q4", "Q5", "Worst quintile"], crows,
                                 "Marginal guarantees do not promise coverage within groups; adaptive methods such as CQR usually even it out.")))
    charts.append(chart("Mean interval width by quintile of the predicted value", ["Q1", "Q2", "Q3", "Q4", "Q5"],
                        [(nm, [float(np.mean((hi - lo)[bix == b_])) for b_ in range(5)]) for nm, (lo, hi) in ints.items()], "quintile", "width"))
    # ---------------------------------------------------------------- stage 6
    acc = {nm: [] for nm in ints}
    wid = {nm: [] for nm in ints}
    for r_ in range(reps):
        te2 = np.zeros(n, bool); te2[rng.choice(n, int(tshare * n), replace=False)] = True
        i2, _ = _conformal_all(y, Xd, ~te2, te2, alpha, rng)
        for nm, (lo, hi) in i2.items():
            acc[nm].append(np.mean((y[te2] >= lo) & (y[te2] <= hi))); wid[nm].append(np.mean(hi - lo))
    rob = [[nm, N.pct(np.mean(acc[nm])), N.pct(np.std(acc[nm])), f(np.mean(wid[nm]), 4)] for nm in ints]
    i3, _ = _conformal_all(y, Xd, tr, te, 2 * alpha, rng)
    rob += [[f"{nm}, target {N.pct(1 - 2 * alpha, 0)}", N.pct(np.mean((yt >= lo) & (yt <= hi))), "one split", f(np.mean(hi - lo), 4)] for nm, (lo, hi) in i3.items() if "Gaussian" not in nm]
    i4, _ = _conformal_all(y, Xd, tr, te, alpha, rng, cal_share=0.3)
    rob += [[f"{nm}, 30% of the fitting sample for calibration", N.pct(np.mean((yt >= lo) & (yt <= hi))), "one split", f(np.mean(hi - lo), 4)] for nm, (lo, hi) in i4.items() if ("Split" in nm or "CQR" in nm)]
    tabs.append(N.stage(6, table(f"Robustness: {reps} random test splits, another coverage level and another calibration share", ["Method", "Average coverage", "s.d. across splits", "Average width"], rob)))
    # ---------------------------------------------------------------- stage 7
    pts = []
    med = np.median(X, 0)
    j0 = 0
    for lab_, v in ((f"{xs[j0]} at its 10th percentile", np.quantile(X[:, j0], 0.1)), ("all predictors at their medians", med[j0]), (f"{xs[j0]} at its 90th percentile", np.quantile(X[:, j0], 0.9))):
        xr = med.copy(); xr[j0] = v
        row_ = np.r_[1.0, xr, [xr[xs.index(c_)] ** 2 for c_ in sq if c_ in xs]]
        Xn = np.vstack([Xd, row_])
        tn_ = np.zeros(len(Xn), bool); tn_[-1] = True
        trn = np.r_[tr, False]
        yy = np.r_[y, 0.0]
        i5, m5 = _conformal_all(yy, Xn, trn, tn_, alpha, np.random.default_rng(seed + 7))
        pick = "Conformalized quantile regression (CQR)" if het else "Split conformal"
        lo, hi = i5[pick]
        go, gh = i5["Gaussian OLS interval"]
        pts.append([lab_, f(m5[0], 3), f"{N.num(lo[0], 3)} to {N.num(hi[0], 3)}", f"{N.num(go[0], 3)} to {N.num(gh[0], 3)}"])
    tabs.append(N.stage(7, table("Intervals for new observations", ["New observation", "Predicted value", f"{'CQR' if het else 'Split conformal'} interval", "Gaussian interval"], pts)))
    # ---------------------------------------------------------------- stage 8
    pick = "Conformalized quantile regression (CQR)" if het else "Split conformal"
    cov_pick = np.mean(acc[pick]); w_pick = np.mean(wid[pick])
    method = (f"We build {N.pct(1 - alpha, 0)} prediction intervals for {yn} around a linear model by conformal prediction: split conformal (Lei et al. 2018), conformalized quantile regression "
              f"(Romano, Patterson and Candès 2019), jackknife+ and CV+ (Barber et al. 2021), and compare them with the classical Gaussian interval. Coverage and width are measured on a held-out "
              f"{N.pct(tshare, 0)} of the data and averaged over {reps} random splits.")
    results = (f"Over {reps} splits, {pick.split(' (')[0].lower()} covers {N.pct(cov_pick)} of held-out outcomes with an average width of {N.num(w_pick, 3)}, against "
               f"{N.pct(np.mean(acc['Gaussian OLS interval']))} and {N.num(np.mean(wid['Gaussian OLS interval']), 3)} for the Gaussian interval. "
               f"Across quintiles of the predicted value, the worst-covered quintile reaches {crows[list(ints).index(pick)][-1]} for the chosen method.")
    limits = ("Conformal guarantees are marginal (on average over units) and need exchangeable observations; they say nothing about coverage for a particular kind of unit. "
              "The intervals are only as narrow as the underlying model allows.")
    referee = [("Why not the usual OLS interval?", "Stage 2 normality and heteroskedasticity tests; Stage 4 coverage."), ("Is coverage good for every kind of unit?", "Stage 5 conditional coverage."),
               ("Is one test split enough?", f"Stage 6: {reps} splits."), ("Are the data exchangeable?", "Stage 2 order test.")]
    exhibits = [("Table 1", "Pre-tests", "Stage 2"), ("Table 2", "Coverage and width by method", "Stage 4"), ("Table 3", "Conditional coverage", "Stage 5"),
                ("Table 4", "Repeated splits", "Stage 6"), ("Figure 1", "Width by predicted value", "Stage 5 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("conformal", spec, seed)
    summary = [stat("Observations", n), stat("Target coverage", 1 - alpha, 3), stat(f"Coverage, {pick.split(' (')[0]}", float(cov_pick), 3), stat("Coverage, Gaussian", float(np.mean(acc["Gaussian OLS interval"])), 3),
               stat("Width, chosen method", float(w_pick), 4)]
    notes = ["Nine stages: design, error and exchangeability tests, choice of conformal method, intervals and held-out coverage, marginal and conditional coverage checks, repeated splits, intervals for new units, paper kit, reproducibility.",
             "References: Vovk, Gammerman and Shafer (2005), Algorithmic Learning in a Random World, Springer; Lei, G'Sell, Rinaldo, Tibshirani and Wasserman (2018), Journal of the American Statistical Association 113, 1094-1111; "
             "Romano, Patterson and Candès (2019), Advances in Neural Information Processing Systems 32; Barber, Candès, Ramdas and Tibshirani (2021), Annals of Statistics 49, 486-507; "
             "Angelopoulos and Bates (2023), Foundations and Trends in Machine Learning 16, 494-591; Koenker and Bassett (1978), Econometrica 46, 33-50; Breusch and Pagan (1979), Econometrica 47, 1287-1294."]
    return result("conformal", f"Conformal prediction intervals for {yn}", n, summary, tabs, charts, notes)


# ==================================================================================================== 46 predret
def _ivx(y, X, beta_=0.95, cz=1.0, robust=False):
    """IVX Wald test of Kostakis, Magdalinos and Stamatogiannis (2015) for y_t = mu + A x_{t-1} + e_t.
    y: length T (y[t] pairs with X[t-1]); X: T x K. Returns A_ivx, Wald statistic for A = 0, its covariance Q.
    robust=True replaces Z'Z times the error variance by the White-type sum of z z' e^2 (this workflow's extension
    for conditional heteroskedasticity; not part of the published statistic)."""
    T, K = X.shape
    yy = y[1:]
    Xl = X[:-1]
    n = len(yy)
    dX = np.vstack([np.zeros(K), np.diff(X, axis=0)])
    rz = 1 - cz / n ** beta_
    Zt = np.zeros((T, K))
    for t in range(1, T):
        Zt[t] = rz * Zt[t - 1] + dX[t]
    Z = Zt[:-1]
    Yd = yy - yy.mean()
    Xd = Xl - Xl.mean(0)
    A = np.linalg.solve(Z.T @ Xd, Z.T @ Yd)                                      # A' as a column (K,)
    Xo = np.column_stack([np.ones(n), Xl])
    e = yy - Xo @ np.linalg.lstsq(Xo, yy, rcond=None)[0]
    Xa = np.column_stack([np.ones(n), X[:-1]])
    U = X[1:] - Xa @ np.linalg.lstsq(Xa, X[1:], rcond=None)[0]
    Mn = int(np.floor(n ** (1 / 3)))
    See = e @ e / n
    Suu = U.T @ U / n
    Seu = (e[:, None] * U).sum(0) / n
    Luu = np.zeros((K, K)); Lue = np.zeros(K)
    for h in range(1, Mn + 1):
        w = 1 - h / (Mn + 1)
        Luu += w * (U[h:].T @ U[:-h]) / n
        Lue += w * (U[h:] * e[:-h, None]).sum(0) / n
    Ouu = Suu + Luu + Luu.T
    Oeu = Seu + Lue
    Ofm = See - Oeu @ np.linalg.solve(Ouu, Oeu)
    zb = Z.mean(0)
    Ze = Z * e[:, None]
    Mm = (Ze.T @ Ze if robust else Z.T @ Z * See) - n * np.outer(zb, zb) * Ofm
    Ai = np.linalg.inv(Z.T @ Xd)
    Q = Ai @ Mm @ Ai.T
    W = float(A @ np.linalg.solve(Q, A))
    return A, W, Q


def _ar1(x):
    Xa = np.column_stack([np.ones(len(x) - 1), x[:-1]])
    b = np.linalg.lstsq(Xa, x[1:], rcond=None)[0]
    v = x[1:] - Xa @ b
    V = np.linalg.inv(Xa.T @ Xa) * (v @ v) / (len(v) - 2)
    return b, v, float(np.sqrt(V[1, 1]))


def _amihud_hurvich(y, x):
    """Reduced-bias estimator of Amihud and Hurvich (2004) for one predictor."""
    n = len(y) - 1
    b_ar, v, se_rho = _ar1(x)
    rho = b_ar[1]
    rc = rho + (1 + 3 * rho) / n + 3 * (1 + 3 * rho) / n ** 2
    rc = min(rc, 0.9999)
    th = x[1:].mean() - rc * x[:-1].mean()
    vc = x[1:] - th - rc * x[:-1]
    Xr = np.column_stack([np.ones(n), x[:-1], vc])
    b, V, _ = _ols(y[1:], Xr, hc=False)
    var_rc = (1 + 3 / n + 9 / n ** 2) ** 2 * se_rho ** 2
    se = np.sqrt(b[2] ** 2 * var_rc + V[1, 1])
    return float(b[1]), float(se), float(rc)


def predret(df, spec):
    tn = need(spec, "time", "date")
    rn = need(spec, "returns", "excess return")
    xs = as_list(spec.get("predictors")) or []
    if not xs:
        raise OESError("Choose at least one predictor.")
    oos = str(spec.get("oos_start", "") or "")
    gam = float(spec.get("gamma", 3) or 3)
    seed = N.seed_of(spec, 2008)
    distinct([tn, rn], xs)
    d = _num_frame(df, [rn] + xs).assign(_t=df[tn].astype(str)).dropna().reset_index(drop=True)
    lab = d["_t"].to_list()
    r = d[rn].to_numpy(float)
    X = d[xs].to_numpy(float)
    T = len(d)
    n = T - 1
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.ts_design(f"Do {', '.join(xs)} predict next period's {rn}, once the persistence of the predictors is taken into account?", lab, T, len(xs) + 1, 240,
        extra=[("Regression", f"{rn}(t+1) on predictors at t", "One-period-ahead predictive regression; the predictors are known when the forecast is made."),
               ("The problem", "persistent predictors with innovations correlated with returns", "OLS slopes are biased (Stambaugh 1999) and t-tests over-reject; the workflow corrects both."),
               ("Out of sample", f"recursive forecasts from {oos or 'the middle of the sample'}", "In-sample predictability often fails out of sample (Welch and Goyal 2008).")])))
    # ---------------------------------------------------------------- stage 2
    from statsmodels.tsa.stattools import adfuller
    pre, info = [], {}
    for j, nm in enumerate(xs):
        x = X[:, j]
        b_ar, v, se_rho = _ar1(x)
        bo, Vo, eo = _ols(r[1:], np.column_stack([np.ones(n), x[:-1]]), hc=False)
        dl = float(np.corrcoef(eo, v)[0, 1])
        adf = adfuller(x, autolag="AIC")
        info[nm] = dict(rho=b_ar[1], delta=dl, adf=adf)
        pre.append(N.vrow(f"Persistence of {nm}: AR(1) coefficient (ADF p-value)", float(b_ar[1]), float(adf[1]), float(adf[4]["5%"]),
                          "near unit root" if b_ar[1] > 0.95 else "moderately persistent", f"Half-life {N.num(np.log(0.5) / np.log(max(min(b_ar[1], 0.9999), 1e-6)), 1)} periods. "
                          "A coefficient near one makes the OLS t-test unreliable.", dist="ADF"))
        pre.append(N.vrow(f"Correlation of return and {nm} innovations (delta)", dl, None, None, "large" if abs(dl) > 0.3 else "small",
                          "Stambaugh bias = -(delta x sd ratio) x bias of the AR coefficient; with |delta| small the bias is small even for persistent predictors."))
    tabs.append(N.stage(2, N.vtable("Pre-estimation tests", pre)))
    persistent = [nm for nm in xs if info[nm]["rho"] > 0.95]
    tabs.append(N.stage(3, N.tree_table([
        ("Persistent predictors?", ", ".join(f"{nm} rho = {N.num(info[nm]['rho'], 3)}" for nm in xs), "yes: " + ", ".join(persistent) if persistent else "no",
         "OLS t-tests over-reject; use IVX and bias corrections" if persistent else "OLS with Newey-West errors is reliable"),
        ("Bias of the slope?", ", ".join(f"{nm} delta = {N.num(info[nm]['delta'], 2)}" for nm in xs), "Stambaugh and Amihud-Hurvich corrections", "one predictor at a time"),
        ("Inference robust to the degree of persistence?", "unknown whether rho is 1, near 1 or below", "IVX", "valid for stationary, near-unit-root and unit-root predictors alike (Kostakis, Magdalinos and Stamatogiannis 2015)"),
        ("Out-of-sample check", "recursive estimation", "R2_OS, Clark-West, utility gain", "the test that matters to an investor")])))
    # ---------------------------------------------------------------- stage 4
    rows = []
    est = {}
    for j, nm in enumerate(xs):
        x = X[:, j]
        Xo = np.column_stack([np.ones(n), x[:-1]])
        bo, Vo, eo = _nw_ols(r[1:], Xo)
        _, v, _ = _ar1(x)
        bs = bo[1] + (np.cov(eo, v)[0, 1] / np.var(v, ddof=1)) * (1 + 3 * info[nm]["rho"]) / n
        bah, sah, _ = _amihud_hurvich(r, x)
        A, W, Q = _ivx(r, x[:, None])
        _, Wr_, _ = _ivx(r, x[:, None], robust=True)
        est[nm] = dict(ols=bo[1], tols=bo[1] / np.sqrt(Vo[1, 1]), ah=bah, tah=bah / sah, ivx=A[0], wivx=W, wivr=Wr_)
        rows.append([nm, f(bo[1], 5), f(bo[1] / np.sqrt(Vo[1, 1]), 3), f(bs, 5), f(bah, 5), f(bah / sah, 3), f(A[0], 5), f(W, 3), f(stats.chi2.sf(W, 1), 4), f(Wr_, 3), f(stats.chi2.sf(Wr_, 1), 4)])
    tabs.append(N.stage(4, table(f"Predictive regressions for {rn}, one predictor at a time", ["Predictor", "OLS slope", "Newey-West t", "Stambaugh-corrected slope", "Amihud-Hurvich slope", "AH t",
                                                                                           "IVX slope", "IVX Wald", "IVX p", "Robust IVX Wald", "Robust IVX p"], rows,
                                 "The IVX Wald statistic is chi-square(1) under the null of no predictability, whatever the persistence of the predictor (Kostakis, Magdalinos and Stamatogiannis 2015). "
                                 "The robust columns use a White-type middle matrix to allow conditional heteroskedasticity; this variant is this workflow's own extension and has not been published.")))
    Xall = np.column_stack([np.ones(n), X[:-1]])
    bk, Vk, ek = _nw_ols(r[1:], Xall)
    Wk = bk[1:] @ np.linalg.solve(Vk[1:, 1:], bk[1:])
    Aj, Wj, Qj = _ivx(r, X)
    _, Wjr, _ = _ivx(r, X, robust=True)
    K = len(xs)
    tabs.append(N.stage(4, table("All predictors together", ["Test", "Statistic", "df", "p-value"],
                                 [["OLS Newey-West Wald", f(Wk, 3), K, f(stats.chi2.sf(Wk, K), 4)], ["IVX Wald (joint)", f(Wj, 3), K, f(stats.chi2.sf(Wj, K), 4)],
                                  ["Robust IVX Wald (joint, this workflow's extension)", f(Wjr, 3), K, f(stats.chi2.sf(Wjr, K), 4)]])))
    # ---------------------------------------------------------------- stage 5
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    lb = acorr_ljungbox(ek, lags=[12], return_df=True)
    ar = het_arch(ek, nlags=12)
    h = n // 2
    b1_, V1, _ = _nw_ols(r[1:h + 1], Xall[:h]); b2_, V2, _ = _nw_ols(r[h + 1:], Xall[h:])
    dd = b1_[1:] - b2_[1:]
    Wc = dd @ np.linalg.solve(V1[1:, 1:] + V2[1:, 1:], dd)
    diag = [N.vrow("Ljung-Box Q(12) on the joint regression residuals", float(lb["lb_stat"].iloc[0]), float(lb["lb_pvalue"].iloc[0]), float(stats.chi2.ppf(0.95, 12)),
                   "autocorrelated" if lb["lb_pvalue"].iloc[0] < 0.05 else "white noise", "Newey-West errors cover moderate autocorrelation.", dist="chi2", df=12),
            N.vrow("ARCH LM (12 lags)", float(ar[0]), float(ar[1]), float(stats.chi2.ppf(0.95, 12)), "volatility clusters" if ar[1] < 0.05 else "constant variance",
                   "Return volatility clusters almost always; read the Newey-West and robust IVX columns of Stage 4.", dist="chi2", df=12),
            N.vrow(f"Stability: slopes equal in the two halves (split at {lab[h]})", float(Wc), float(stats.chi2.sf(Wc, K)), float(stats.chi2.ppf(0.95, K)),
                   "unstable" if stats.chi2.sf(Wc, K) < 0.05 else "stable", "Predictability that comes and goes is a warning for out-of-sample use (Stage 7).", dist="chi2", df=K)]
    tabs.append(N.stage(5, N.vtable("Post-estimation diagnostics", diag)))
    # ---------------------------------------------------------------- stage 6
    rob = []
    for nm_, sl in ((f"First half ({lab[0]} to {lab[h]})", slice(0, h + 1)), (f"Second half ({lab[h]} to {lab[-1]})", slice(h, T))):
        rr, XX = r[sl], X[sl]
        row = [nm_]
        for j in range(K):
            A_, W_, _ = _ivx(rr, XX[:, j:j + 1])
            row.append(f"{N.num(A_[0], 4)} (p {N.num(stats.chi2.sf(W_, 1), 3)})")
        rob.append(row)
    for bb in (0.9, 0.99):
        row = [f"IVX with persistence exponent {bb} (baseline 0.95)"]
        for j in range(K):
            A_, W_, _ = _ivx(r, X[:, j:j + 1], beta_=bb)
            row.append(f"{N.num(A_[0], 4)} (p {N.num(stats.chi2.sf(W_, 1), 3)})")
        rob.append(row)
    q = np.arange(T) % 3 == 2
    if T > 120:
        r3 = np.array([r[i - 2:i + 1].sum() for i in range(2, T, 3)])
        X3 = X[2::3][:len(r3)]
        row = ["Quarterly sums of returns, end-of-quarter predictors"]
        for j in range(K):
            A_, W_, _ = _ivx(r3, X3[:, j:j + 1])
            row.append(f"{N.num(A_[0], 4)} (p {N.num(stats.chi2.sf(W_, 1), 3)})")
        rob.append(row)
    del q
    tabs.append(N.stage(6, table("Robustness: IVX slope and p-value", ["Variant"] + xs, rob)))
    # ---------------------------------------------------------------- stage 7: out of sample
    t0 = next((i for i, l_ in enumerate(lab) if l_ >= oos), None) if oos else T // 2
    if t0 is None or t0 < 60 or t0 > T - 60:
        t0 = T // 2
    fc = {nm: [] for nm in xs + ["all"]}
    hm, act, var_ = [], [], []
    for t in range(t0, T - 1):
        rr = r[1:t + 1]
        hm.append(rr.mean()); act.append(r[t + 1]); var_.append(np.var(r[max(1, t - 59):t + 1], ddof=1))
        for j, nm in enumerate(xs + ["all"]):
            XX = X[:t, :] if nm == "all" else X[:t, j:j + 1]
            Xo = np.column_stack([np.ones(t), XX])
            b_ = np.linalg.lstsq(Xo, rr, rcond=None)[0]
            xnow = X[t] if nm == "all" else X[t, j:j + 1]
            fc[nm].append(float(np.r_[1.0, xnow] @ b_))
    hm, act, var_ = map(np.array, (hm, act, var_))
    orows = []
    for nm in xs + ["all"]:
        fh = np.array(fc[nm])
        r2 = 1 - np.sum((act - fh) ** 2) / np.sum((act - hm) ** 2)
        fct = np.maximum(fh, 0)
        r2ct = 1 - np.sum((act - fct) ** 2) / np.sum((act - hm) ** 2)
        cw = (act - hm) ** 2 - ((act - fh) ** 2 - (hm - fh) ** 2)
        tcw, _ = _nw_mean_test(cw)
        w1 = np.clip(fh / (gam * var_), 0, 1.5); w0 = np.clip(hm / (gam * var_), 0, 1.5)
        rp1, rp0 = w1 * act, w0 * act
        ce = (rp1.mean() - gam / 2 * rp1.var()) - (rp0.mean() - gam / 2 * rp0.var())
        orows.append(["kitchen sink (all)" if nm == "all" else nm, N.pct(r2, 2), N.pct(r2ct, 2), f(tcw, 3), f(stats.norm.sf(tcw), 4), N.pct(12 * ce, 2)])
    tabs.append(N.stage(7, table(f"Out-of-sample forecasts, {len(act)} months from {lab[t0 + 1]}", ["Predictor", "R2_OS", "R2_OS, forecasts truncated at zero", "Clark-West t", "one-sided p", "Annual utility gain"],
                                 orows, f"R2_OS compares with the recursive historical mean (Campbell and Thompson 2008). Utility gain: certainty-equivalent return of a mean-variance investor with risk aversion {N.num(gam, 0)} "
                                 "using the predictor against the historical mean, weights in [0, 1.5], 60-month variance.")))
    best = orows[int(np.argmax([float(o_[1].rstrip('%')) for o_ in orows]))]
    cs = {nm: np.cumsum((act - hm) ** 2 - (act - np.array(fc[nm])) ** 2) for nm in xs + ["all"]}
    step = max(1, len(act) // 240)
    charts.append(chart("Cumulative squared-error advantage over the historical mean (rising = predictor better)", lab[t0 + 1:T][::step],
                        [("kitchen sink" if nm == "all" else nm, list(cs[nm][::step])) for nm in xs + ["all"]], "", "cumulative difference"))
    # ---------------------------------------------------------------- stage 8
    sig = [nm for nm in xs if stats.chi2.sf(est[nm]["wivx"], 1) < 0.05]
    sigr = [nm for nm in xs if stats.chi2.sf(est[nm]["wivr"], 1) < 0.05]
    method = (f"We regress next month's {rn} on {', '.join(xs)}. Because the predictors are persistent, we correct the OLS slope for small-sample bias (Stambaugh 1999; Amihud and Hurvich 2004) and test "
              f"predictability with the IVX Wald test of Kostakis, Magdalinos and Stamatogiannis (2015), which is valid whether the predictors are stationary, near-unit-root or integrated. "
              f"Out-of-sample forecasts from {lab[t0 + 1]} are compared with the historical mean by R2_OS, the Clark-West test and the utility gain of a mean-variance investor.")
    results = (f"IVX rejects the null of no predictability at 5% for {', '.join(sig) if sig else 'none of the predictors'}" + (f" ({', '.join(sigr) if sigr else 'none'} with the heteroskedasticity-robust version)" if sigr != sig else "")
               + f"; the joint IVX Wald is {N.num(Wj, 2)} ({N.pv(stats.chi2.sf(Wj, K))}; robust version {N.pv(stats.chi2.sf(Wjr, K))}) against a Newey-West OLS Wald of {N.num(Wk, 2)} ({N.pv(stats.chi2.sf(Wk, K))}). "
               f"Out of sample, the best R2_OS is {best[1]} ({best[0]}), with a utility gain of {best[5]} a year.")
    limits = ("Predictive regressions are reduced form: they say nothing about why returns are predictable. " + ("Slopes differ between the two halves of the sample (Stage 5)" if stats.chi2.sf(Wc, K) < 0.05 else "The split-sample test does not reject stability, but Stage 6 shows how much the evidence comes from one half")
              + ", and the out-of-sample statistics depend on the start date. "
              "The Campbell-Yogo Bonferroni test is an alternative to IVX not implemented here.")
    referee = [("Are the t-statistics inflated by persistence?", "Stage 4 IVX and Amihud-Hurvich columns."), ("Does it work out of sample?", "Stage 7."),
               ("Is it stable?", "Stage 5 split-sample test; Stage 6 halves."), ("Is it economically meaningful?", "Stage 7 utility gain.")]
    exhibits = [("Table 1", "Persistence and innovation correlations", "Stage 2"), ("Table 2", "Predictive regressions with bias corrections and IVX", "Stage 4"), ("Table 3", "Out-of-sample statistics", "Stage 7"),
                ("Figure 1", "Cumulative squared-error difference", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("predret", spec, seed)
    summary = [stat("Months", n), stat("Predictors", K), stat("Joint IVX Wald", Wj, 3), stat("Joint IVX p", float(stats.chi2.sf(Wj, K)), 4), stat("Joint robust IVX p", float(stats.chi2.sf(Wjr, K)), 4), stat("Joint OLS Wald", float(Wk), 3)]
    notes = ["Nine stages: design, persistence and innovation-correlation tests, choice of corrections, bias-corrected and IVX estimates, residual and stability diagnostics, robustness, out-of-sample evaluation, paper kit, reproducibility.",
             "References: Stambaugh (1999), Journal of Financial Economics 54, 375-421; Amihud and Hurvich (2004), Journal of Financial and Quantitative Analysis 39, 813-841; "
             "Kostakis, Magdalinos and Stamatogiannis (2015), Review of Financial Studies 28, 1506-1553; Campbell and Yogo (2006), Journal of Financial Economics 81, 27-60; "
             "Welch and Goyal (2008), Review of Financial Studies 21, 1455-1508; Campbell and Thompson (2008), Review of Financial Studies 21, 1509-1531; Clark and West (2007), Journal of Econometrics 138, 291-311; "
             "Newey and West (1987), Econometrica 55, 703-708."]
    return result("predret", f"Return predictability: {rn}", n, summary, tabs, charts, notes)


# ==================================================================================================== 47 textdata
_STOP = set("""a about above after again against all also am an and any are as at be because been before being below between both but by can
could did do does doing done down during each either else ever every few for from further had has have having he her here hers herself him himself
his how however i if in into is it its itself just let may me might more most much must my myself neither no nor not now of off often on once only
or other others otherwise our ours ourselves out over own per rather same shall she should since so some such than that the their theirs them
themselves then there therefore these they this those though through thus to too under until unto up upon us very was we well were what whatever
when where whether which while who whom whose why will with within without would yet you your yours yourself yourselves one two three
first many made make shall thereof whereby herein hereby wherein""".split())


def _tokens(text):
    return [w for w in re.findall(r"[a-z]+", str(text).lower()) if len(w) > 2 and w not in _STOP]


def _lda_vb(C, K, rng, alpha=None, eta=None, iters=150, tol=1e-4):
    """Batch variational Bayes for latent Dirichlet allocation (Blei, Ng and Jordan 2003; Hoffman, Blei and Bach 2010).
    C: documents x vocabulary count matrix. Returns topic-word probabilities (K x V), document-topic proportions and gammas."""
    D, V = C.shape
    alpha = 1.0 / K if alpha is None else alpha
    eta = 1.0 / K if eta is None else eta
    lam = rng.gamma(100.0, 0.01, (K, V))
    docs = [(np.nonzero(C[d_])[0], C[d_][np.nonzero(C[d_])[0]].astype(float)) for d_ in range(D)]
    gam = np.ones((D, K))
    for it in range(iters):
        Elogb = special.digamma(lam) - special.digamma(lam.sum(1, keepdims=True))
        eb = np.exp(Elogb)
        ss = np.zeros((K, V))
        for d_, (ids, cn) in enumerate(docs):
            g = gam[d_]
            ebd = eb[:, ids]
            for _ in range(100):
                et = np.exp(special.digamma(g) - special.digamma(g.sum()))
                ph = et @ ebd + 1e-100
                g2 = alpha + et * ((cn / ph) @ ebd.T)
                if np.mean(np.abs(g2 - g)) < 1e-4:
                    g = g2
                    break
                g = g2
            gam[d_] = g
            et = np.exp(special.digamma(g) - special.digamma(g.sum()))
            ph = et @ ebd + 1e-100
            ss[:, ids] += np.outer(et, cn / ph) * ebd
        lam_new = eta + ss
        ch = np.mean(np.abs(lam_new - lam)) / np.mean(lam)
        lam = lam_new
        if ch < tol:
            break
    beta_ = lam / lam.sum(1, keepdims=True)
    theta = gam / gam.sum(1, keepdims=True)
    return beta_, theta, gam


def _umass(C, top):
    """UMass coherence of a topic from document co-occurrence (Mimno et al. 2011)."""
    B = C > 0
    s = 0.0
    for i in range(1, len(top)):
        for j in range(i):
            dj = B[:, top[j]].sum()
            s += np.log((np.sum(B[:, top[i]] & B[:, top[j]]) + 1) / max(dj, 1))
    return float(s)


def textdata(df, spec):
    xn = need(spec, "text", "text column")
    tn = need(spec, "time", "year or date")
    gn = spec.get("group") or ""
    lab_n = spec.get("label") or ""
    kmin = max(2, int(spec.get("k_min", 3) or 3))
    kmax = max(kmin, int(spec.get("k_max", 8) or 8))
    mindf = max(1, int(spec.get("min_docs", 3) or 3))
    seed = N.seed_of(spec, 2003)
    rng = np.random.default_rng(seed)
    from ._lexicon_bing import NEGATIVE, POSITIVE
    cols = [c_ for c_ in [xn, tn, gn, lab_n] if c_]
    d = df[cols].dropna(subset=[xn, tn]).reset_index(drop=True)
    yr = pd.to_numeric(d[tn], errors="coerce").to_numpy(float)
    if np.isnan(yr).any():
        yr = pd.to_datetime(d[tn], errors="coerce").dt.year.to_numpy(float)
    toks = [_tokens(t_) for t_ in d[xn]]
    raw_len = np.array([len(re.findall(r"[a-z]+", str(t_).lower())) for t_ in d[xn]])
    D = len(toks)
    if D < 20:
        raise OESError("A topic model needs at least 20 documents.")
    names = d[lab_n].astype(str).to_list() if lab_n else [str(i) for i in range(D)]
    docn = [f"{int(yr[i]) if np.isfinite(yr[i]) else ''} {names[i]}".strip() for i in range(D)]
    dfreq = {}
    for tk in toks:
        for w in set(tk):
            dfreq[w] = dfreq.get(w, 0) + 1
    vocab = sorted(w for w, c_ in dfreq.items() if c_ >= mindf and c_ <= 0.9 * D)
    vix = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    C = np.zeros((D, V))
    for d_, tk in enumerate(toks):
        for w in tk:
            j = vix.get(w)
            if j is not None:
                C[d_, j] += 1
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table("Which themes run through these texts, how has their weight changed over time, and how positive or negative is their tone?",
        [("Corpus", f"{D} documents, {int(raw_len.sum())} words before cleaning", "Each document is one row; its words are treated as a bag (order ignored)."),
         ("Cleaning", f"lower case, letters only, words of three letters or more, {len(_STOP)} stop words removed, words in at least {mindf} documents and at most 90% of them", "Rare words add noise; near-universal words carry no theme."),
         ("Vocabulary", f"{V} words, {int(C.sum())} tokens kept", "The document-term matrix is the data for the topic model."),
         ("Methods", "latent Dirichlet allocation (themes) and the Hu-Liu opinion lexicon (tone)", "Unsupervised topics discover themes; a dictionary measures a concept fixed in advance (Grimmer and Stewart 2013).")],
        [(D < 100, ("Fewer than 100 documents", "Topics will be broad and less stable; Stage 5 measures their stability across random starts."))])))
    # ---------------------------------------------------------------- stage 2
    freq = np.sort(C.sum(0))[::-1]
    rk = np.arange(1, len(freq) + 1)
    msk = freq > 0
    zb = np.polyfit(np.log(rk[msk]), np.log(freq[msk]), 1)[0]
    alltok = [w for tk in toks for w in tk]
    cov_ = np.mean([(w in POSITIVE) or (w in NEGATIVE) for w in alltok])
    rho_len = stats.spearmanr(yr, raw_len)
    pre = [N.vrow("Zipf slope of word frequencies (log frequency on log rank)", float(zb), None, None, "Zipf-like" if -1.4 < zb < -0.6 else "unusual",
                  "Natural language gives a slope near -1; a very different slope points to cleaning problems."),
           N.vrow("Share of tokens found in the opinion lexicon", float(cov_), None, None, "low coverage" if cov_ < 0.03 else "", "Tone rests on this share of words; if it is tiny, the tone measure is noisy."),
           N.vrow("Document length against time (Spearman)", float(rho_len.statistic), float(rho_len.pvalue), None, "length trends" if rho_len.pvalue < 0.05 else "no trend",
                  "If length trends, report tone per opinion word, not per document; topic shares are already proportions."),
           N.vrow("Shortest and longest document (words)", f"{int(raw_len.min())} and {int(raw_len.max())}", None, None, "", "Very short documents get topic shares close to the prior.")]
    tabs.append(N.stage(2, N.vtable("Pre-estimation checks", pre)))
    # ---------------------------------------------------------------- stage 3: choose K by held-out perplexity
    tr_ = np.zeros_like(C); te_ = np.zeros_like(C)
    for d_ in range(D):
        for j in np.nonzero(C[d_])[0]:
            c_ = int(C[d_, j])
            k_ = rng.binomial(c_, 0.2)
            te_[d_, j] = k_; tr_[d_, j] = c_ - k_
    perp = {}
    for K in range(kmin, kmax + 1):
        b_, th_, _ = _lda_vb(tr_, K, np.random.default_rng(seed + K))
        pw = th_ @ b_
        perp[K] = float(np.exp(-np.sum(te_ * np.log(pw + 1e-300)) / te_.sum()))
    Kb = min(perp, key=perp.get)
    tabs.append(N.stage(3, N.tree_table([
        ("Themes or a fixed concept?", "both questions", "LDA for themes, dictionary for tone", "they answer different questions and are reported separately"),
        ("How many topics?", ", ".join(f"K={k_}: {N.num(v, 0)}" for k_, v in perp.items()), f"K = {Kb}", "lowest held-out perplexity (20% of each document's words held out)"),
        ("Priors", "symmetric Dirichlet", "alpha = eta = 1/K", "sparse topics and documents dominated by few topics"),
        ("Tone measure", "Hu-Liu lexicon", "(positive - negative) / (positive + negative)", "a ratio that does not grow mechanically with length")])))
    # ---------------------------------------------------------------- stage 4
    beta_, theta, _ = _lda_vb(C, Kb, np.random.default_rng(seed))
    order = np.argsort(-theta.mean(0))
    trows = []
    tops = {}
    for r_, k_ in enumerate(order):
        top = np.argsort(-beta_[k_])[:10]
        tops[k_] = top
        trows.append([f"Topic {r_ + 1}", ", ".join(vocab[j] for j in top), N.pct(theta[:, k_].mean()), docn[int(np.argmax(theta[:, k_]))]])
    tabs.append(N.stage(4, table(f"Topics (K = {Kb})", ["Topic", "Ten most probable words", "Average share", "Document where it is largest"], trows,
                                 "Topics are numbered by average share. Names are for the researcher to give after reading the words and the documents.")))
    pos = np.array([sum(w in POSITIVE for w in tk) for tk in toks]); neg = np.array([sum(w in NEGATIVE for w in tk) for tk in toks])
    tone = (pos - neg) / np.maximum(pos + neg, 1)
    edges = np.unique(np.quantile(yr, np.linspace(0, 1, 5)))
    era = np.clip(np.searchsorted(edges, yr, side="right") - 1, 0, len(edges) - 2)
    erow = []
    for e_ in range(len(edges) - 1):
        mk = era == e_
        erow.append([f"{int(yr[mk].min())} to {int(yr[mk].max())}", int(mk.sum())] + [N.pct(theta[mk, k_].mean()) for k_ in order] + [f(tone[mk].mean(), 3)])
    tabs.append(N.stage(4, table("Topic shares and tone by period", ["Period", "Documents"] + [f"Topic {i + 1}" for i in range(Kb)] + ["Mean net tone"], erow)))
    # ---------------------------------------------------------------- stage 5
    coh = [_umass(C, tops[k_]) for k_ in order]
    sims = []
    for s_ in range(4):
        b2, _, _ = _lda_vb(C, Kb, np.random.default_rng(seed + 1000 + s_))
        S = (beta_ / np.linalg.norm(beta_, axis=1, keepdims=True)) @ (b2 / np.linalg.norm(b2, axis=1, keepdims=True)).T
        ri, ci = optimize.linear_sum_assignment(-S)
        sims.append(S[ri, ci].mean())
    pc = {}
    for tk in toks:
        for w in tk:
            if w in POSITIVE or w in NEGATIVE:
                pc[w] = pc.get(w, 0) + 1
    topp = sorted([w for w in pc if w in POSITIVE], key=lambda w: -pc[w])[:8]
    topn = sorted([w for w in pc if w in NEGATIVE], key=lambda w: -pc[w])[:8]
    diag = [N.vrow("Topic coherence (UMass, mean over topics; closer to 0 is better)", float(np.mean(coh)), None, None, "", "Compare topics with each other; a topic far below the rest is usually a mix of unrelated words."),
            N.vrow("Stability across four new random starts (mean matched cosine similarity)", float(np.mean(sims)), None, None, "stable" if np.mean(sims) > 0.8 else "unstable",
                   "Topics that change with the random start should not carry a paper's argument (Roberts, Stewart and Tingley 2016)."),
            N.vrow("Most frequent positive lexicon words", ", ".join(f"{w} ({pc[w]})" for w in topp), None, None, "check meaning in context",
                   "Lexicon words can mean something else in this corpus (for example a name or a formal word); Stage 6 drops the most frequent ones."),
            N.vrow("Most frequent negative lexicon words", ", ".join(f"{w} ({pc[w]})" for w in topn), None, None, "check meaning in context", "")]
    tabs.append(N.stage(5, N.vtable("Post-estimation diagnostics", diag)))
    tabs.append(N.stage(5, table("Topic coherence and held-out perplexity", ["Item", "Value"], [[f"Topic {i + 1} coherence", f(c_, 2)] for i, c_ in enumerate(coh)] +
                                 [[f"Perplexity, K = {k_}", f(v, 1)] for k_, v in perp.items()])))
    # ---------------------------------------------------------------- stage 6
    rob = []
    for K2 in (Kb - 1, Kb + 1):
        if K2 >= 2:
            b2, _, _ = _lda_vb(C, K2, np.random.default_rng(seed + 50 + K2))
            S = (beta_ / np.linalg.norm(beta_, axis=1, keepdims=True)) @ (b2 / np.linalg.norm(b2, axis=1, keepdims=True)).T
            rob.append([f"K = {K2}: best match of each baseline topic", f(np.mean(S.max(1)), 3), f"{int(np.sum(S.max(1) > 0.8))} of {Kb} topics found again (cosine > 0.8)"])
    drop = set(topp[:5] + topn[:5])
    pos2 = np.array([sum((w in POSITIVE) and w not in drop for w in tk) for tk in toks]); neg2 = np.array([sum((w in NEGATIVE) and w not in drop for w in tk) for tk in toks])
    tone2 = (pos2 - neg2) / np.maximum(pos2 + neg2, 1)
    rob.append(["Tone without the five most frequent positive and negative words", f(stats.spearmanr(tone, tone2).statistic, 3), "rank correlation with the baseline tone"])
    tone3 = (pos - neg) / np.maximum(raw_len, 1) * 1000
    rob.append(["Tone per 1,000 words instead of per opinion word", f(stats.spearmanr(tone, tone3).statistic, 3), "rank correlation with the baseline tone"])
    tabs.append(N.stage(6, table("Robustness", ["Variant", "Value", "Meaning"], rob)))
    # ---------------------------------------------------------------- stage 7
    Xy = np.column_stack([np.ones(D), (yr - yr.mean()) / 100])
    b_t, V_t, _ = _ols(tone, Xy)
    trow = [["Net tone", f(b_t[1], 4), f(b_t[1] / np.sqrt(V_t[1, 1]), 3), f(2 * stats.norm.sf(abs(b_t[1] / np.sqrt(V_t[1, 1]))), 4)]]
    for i, k_ in enumerate(order):
        b_k, V_k, _ = _ols(theta[:, k_], Xy)
        trow.append([f"Topic {i + 1} share", f(b_k[1], 4), f(b_k[1] / np.sqrt(V_k[1, 1]), 3), f(2 * stats.norm.sf(abs(b_k[1] / np.sqrt(V_k[1, 1]))), 4)])
    if gn:
        g = d[gn].astype(str).to_numpy()
        for gv in sorted(set(g)):
            if np.sum(g == gv) >= 5:
                trow.append([f"Mean net tone, {gn} = {gv}", f(tone[g == gv].mean(), 4), "", f"{int(np.sum(g == gv))} documents"])
    tabs.append(N.stage(7, table("Trends per century (OLS with robust errors)", ["Series", "Change per 100 years", "t", "p"], trow,
                                 "Linear trends in the tone and in each topic's share; the documents are treated as independent.")))
    oo = np.argsort(yr)
    charts.append(chart("Topic shares over time", [str(int(v)) for v in yr[oo]], [(f"Topic {i + 1}", list(theta[oo, k_])) for i, k_ in enumerate(order)], tn, "share"))
    charts.append(chart("Net tone over time", [str(int(v)) for v in yr[oo]], [("net tone", list(tone[oo]))], tn, "(positive - negative) / (positive + negative)"))
    # ---------------------------------------------------------------- stage 8
    method = (f"We clean the {D} texts to a vocabulary of {V} words and fit latent Dirichlet allocation (Blei, Ng and Jordan 2003) by variational Bayes, choosing K = {Kb} topics by held-out perplexity. "
              f"Tone is the share of positive minus negative words of the Hu and Liu (2004) opinion lexicon among all lexicon words in a text. We test linear trends in tone and topic shares.")
    results = (f"The {Kb} topics are led by: " + "; ".join(f"Topic {i + 1} ({', '.join(vocab[j] for j in tops[k_][:4])})" for i, k_ in enumerate(order)) + ". "
               f"Net tone averages {N.num(tone.mean(), 3)} and changes by {N.num(b_t[1], 3)} per century (t = {N.num(b_t[1] / np.sqrt(V_t[1, 1]), 2)}). "
               f"Topics are {'stable' if np.mean(sims) > 0.8 else 'only partly stable'} across random starts (matched similarity {N.num(np.mean(sims), 2)}).")
    limits = ("A bag of words ignores word order, negation and irony; a general-purpose lexicon may misread words with a special meaning in this corpus. "
              "Topics are statistical word clusters whose interpretation is the researcher's, and with few documents they depend on the random start.")
    referee = [("Why this number of topics?", "Stage 3 perplexity; Stage 6 K - 1 and K + 1."), ("Are the topics stable?", "Stage 5 random starts."),
               ("Does the lexicon fit this corpus?", "Stage 5 top lexicon words; Stage 6 without them."), ("Is tone driven by document length?", "Stage 2 length trend; Stage 6 per 1,000 words.")]
    exhibits = [("Table 1", "Corpus description", "Stages 1 and 2"), ("Table 2", "Topics and top words", "Stage 4"), ("Table 3", "Shares and tone by period", "Stage 4"),
                ("Table 4", "Trends", "Stage 7"), ("Figure 1", "Topic shares over time", "Stage 7 chart"), ("Figure 2", "Net tone over time", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("textdata", spec, seed)
    summary = [stat("Documents", D), stat("Vocabulary", V), stat("Topics", Kb), stat("Mean net tone", float(tone.mean()), 3), stat("Topic stability", float(np.mean(sims)), 3)]
    notes = ["Nine stages: corpus design, frequency and coverage checks, choice of the number of topics, topics and tone, coherence and stability, robustness, trends, paper kit, reproducibility.",
             "References: Blei, Ng and Jordan (2003), Journal of Machine Learning Research 3, 993-1022; Hoffman, Blei and Bach (2010), Advances in Neural Information Processing Systems 23; "
             "Hu and Liu (2004), Proceedings of the ACM SIGKDD Conference, 168-177; Mimno, Wallach, Talley, Leenders and McCallum (2011), Proceedings of EMNLP, 262-272; "
             "Grimmer and Stewart (2013), Political Analysis 21, 267-297; Roberts, Stewart and Tingley (2016), in Computational Social Science, Cambridge University Press; "
             "Gentzkow, Kelly and Taddy (2019), Journal of Economic Literature 57, 535-574."]
    return result("textdata", f"Text as data: topics and tone of {xn}", D, summary, tabs, charts, notes)


# ==================================================================================================== 48 fmb
def _two_pass(R, F, gls=False, rolling=0):
    """Fama-MacBeth two-pass regressions. R: T x N excess returns, F: T x K factors.
    Returns lambda (with intercept first), FM covariance, Shanken covariance, alphas, their covariance, betas, residual covariance, lambda_t."""
    T, Nn = R.shape
    K = F.shape[1]
    Xf = np.column_stack([np.ones(T), F])
    Bf = np.linalg.lstsq(Xf, R, rcond=None)[0]
    beta_ = Bf[1:].T                                        # N x K
    E = R - Xf @ Bf
    Sig = E.T @ E / T
    lam_t, al_t = [], []
    start = rolling if rolling else 0
    for t in range(start, T):
        if rolling:
            Xr = np.column_stack([np.ones(rolling), F[t - rolling:t]])
            bt = np.linalg.lstsq(Xr, R[t - rolling:t], rcond=None)[0][1:].T
        else:
            bt = beta_
        Xc = np.column_stack([np.ones(Nn), bt])
        if gls:
            w = 1 / np.diag(Sig)
            g = np.linalg.solve((Xc * w[:, None]).T @ Xc, (Xc * w[:, None]).T @ R[t])
        else:
            g = np.linalg.lstsq(Xc, R[t], rcond=None)[0]
        lam_t.append(g)
        al_t.append(R[t] - Xc @ g)
    lam_t, al_t = np.array(lam_t), np.array(al_t)
    Tn = len(lam_t)
    lam = lam_t.mean(0)
    Vfm = np.cov(lam_t.T, ddof=1) / Tn
    Sf = np.cov(F.T, ddof=1).reshape(K, K)
    c = float(lam[1:] @ np.linalg.solve(Sf, lam[1:]))
    Xc = np.column_stack([np.ones(Nn), beta_])
    A = np.linalg.pinv(Xc.T @ Xc) @ Xc.T
    Sfp = np.zeros((K + 1, K + 1)); Sfp[1:, 1:] = Sf
    Vsh = (A @ Sig @ A.T * (1 + c) + Sfp) / Tn
    al = al_t.mean(0)
    Mx = np.eye(Nn) - Xc @ A
    Va = Mx @ Sig @ Mx.T * (1 + c) / Tn
    return dict(lam=lam, Vfm=Vfm, Vsh=Vsh, al=al, Va=Va, Vafm=np.cov(al_t.T, ddof=1) / Tn, beta=beta_, Sig=Sig, lam_t=lam_t, c=c, T=Tn)


def fmb(df, spec):
    tn = need(spec, "time", "date")
    assets = as_list(spec.get("assets")) or []
    fac = as_list(spec.get("factors")) or []
    rfn = spec.get("rf") or ""
    roll = int(spec.get("rolling", 60) or 60)
    if len(assets) < 6 or not fac:
        raise OESError("Choose at least six test assets and at least one factor.")
    seed = N.seed_of(spec, 1973)
    rng = np.random.default_rng(seed)
    distinct([tn], assets + fac + ([rfn] if rfn else []))
    d = _num_frame(df, assets + fac + ([rfn] if rfn else [])).assign(_t=df[tn].astype(str)).dropna().reset_index(drop=True)
    lab = d["_t"].to_list()
    R = d[assets].to_numpy(float) - (d[[rfn]].to_numpy(float) if rfn else 0.0)
    F = d[fac].to_numpy(float)
    T, Nn = R.shape
    K = len(fac)
    models = [fac[:1]] + ([fac[:3]] if K > 3 else []) + ([fac] if K > 1 else [])
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.ts_design(f"Are {', '.join(fac)} priced in the cross-section of {Nn} test assets, and how large are their risk premia?", lab, T, Nn + K, 240,
        extra=[("Test assets", f"{Nn}: {', '.join(assets[:6])}{', ...' if Nn > 6 else ''}", "Portfolios, not single stocks: their betas are measured with less error."),
               ("Returns", "excess returns (minus " + rfn + ")" if rfn else "excess returns as given", "Risk premia are prices of risk for excess returns."),
               ("Models compared", "; ".join("{" + ", ".join(m_) + "}" for m_ in models), "Nested factor models: does adding factors lower pricing errors?"),
               ("Method", "two passes: time-series betas, then monthly cross-sectional regressions (Fama and MacBeth 1973)", "Shanken (1992) corrects the standard errors for the estimated betas.")],
        warnings=[(Nn <= K + 2, ("Few test assets", "With N close to the number of factors the cross-sectional regression has almost no degrees of freedom."))])))
    # ---------------------------------------------------------------- stage 2
    full = _two_pass(R, F)
    Xf = np.column_stack([np.ones(T), F])
    Bf = np.linalg.lstsq(Xf, R, rcond=None)[0]
    E = R - Xf @ Bf
    Sig = E.T @ E / (T - K - 1)
    XtXi = np.linalg.inv(Xf.T @ Xf)
    pre = []
    for k_, nm in enumerate(fac):
        b = Bf[1 + k_]
        Vb = Sig * XtXi[1 + k_, 1 + k_]
        Dm = np.column_stack([np.eye(Nn - 1), -np.ones(Nn - 1)])
        Wb = float((Dm @ b) @ np.linalg.solve(Dm @ Vb @ Dm.T, Dm @ b))
        spread = float(b.std())
        pre.append(N.vrow(f"Betas on {nm} equal across the {Nn} assets (Wald)", Wb, float(stats.chi2.sf(Wb, Nn - 1)), float(stats.chi2.ppf(0.95, Nn - 1)), "relevant" if stats.chi2.sf(Wb, Nn - 1) < 0.05 else "weak factor",
                          "If every asset has the same beta on a factor, its premium is not identified in the cross-section and its estimate can be spurious (Kleibergen 2009).", dist="chi2", df=Nn - 1))
        pre.append(N.vrow(f"Cross-sectional spread of {nm} betas (s.d.)", spread, None, None, "little spread" if spread < 0.1 else "", "Premia are identified by differences in betas across assets; little spread means wide standard errors."))
    if K > 1:
        cc = np.corrcoef(F.T)
        mx = np.max(np.abs(cc[np.triu_indices(K, 1)]))
        pre.append(N.vrow("Largest correlation between factors", float(mx), None, None, "collinear" if mx > 0.7 else "", "Highly correlated factors make their premia hard to separate."))
    tabs.append(N.stage(2, N.vtable("Pre-estimation tests", pre)))
    weak = [nm for k_, nm in enumerate(fac) if pre[2 * k_][4] == "weak factor"]
    tabs.append(N.stage(3, N.tree_table([
        ("Factors identified?", "beta Wald tests", "all relevant" if not weak else f"weak: {', '.join(weak)}", "estimate all premia" if not weak else "interpret the weak factors' premia with caution"),
        ("Errors in the betas?", f"Shanken term c = {N.num(full['c'], 3)}", "correct" if full["c"] > 0.01 else "small", "Shanken (1992) standard errors next to the Fama-MacBeth ones"),
        ("Constant or time-varying betas?", f"T = {T}", "full-sample betas (baseline)", f"rolling {roll}-month betas in Stage 6"),
        ("OLS or GLS in the second pass?", "OLS is the classic choice", "OLS", "GLS (weighted by residual variances) in Stage 6"),
        ("Chosen model", "", "{" + ", ".join(fac) + "}", "compared with the nested models in Stage 4")])))
    # ---------------------------------------------------------------- stage 4
    rows, res = [], {}
    for m_ in models:
        ix = [fac.index(v) for v in m_]
        r_ = _two_pass(R, F[:, ix])
        res[tuple(m_)] = r_
        nmm = "{" + ", ".join(m_) + "}"
        for j, pn in enumerate(["constant"] + m_):
            se_fm, se_sh = np.sqrt(r_["Vfm"][j, j]), np.sqrt(r_["Vsh"][j, j])
            fmean = F[:, fac.index(pn)].mean() if pn != "constant" else 0.0
            rows.append([nmm, pn, f(r_["lam"][j], 5), f(r_["lam"][j] / se_fm, 3), f(r_["lam"][j] / se_sh, 3), f(fmean, 5) if pn != "constant" else ""])
    tabs.append(N.stage(4, table("Risk premia from Fama-MacBeth regressions", ["Model", "Parameter", "Premium per period", "FM t", "Shanken t", "Factor mean"], rows,
                                 "For a traded factor the premium should equal the factor's mean return, and the constant should be zero.")))
    # ---------------------------------------------------------------- stage 5
    diag, crow = [], []
    mr = R.mean(0)
    for m_ in models:
        r_ = res[tuple(m_)]
        nmm = "{" + ", ".join(m_) + "}"
        dfree = Nn - len(m_) - 1
        Wa = float(r_["al"] @ np.linalg.pinv(r_["Va"]) @ r_["al"])
        r2 = 1 - np.var(r_["al"]) / np.var(mr)
        diag.append(N.vrow(f"Pricing errors jointly zero, {nmm} (Shanken covariance)", Wa, float(stats.chi2.sf(Wa, dfree)), float(stats.chi2.ppf(0.95, dfree)),
                           "rejected" if stats.chi2.sf(Wa, dfree) < 0.05 else "not rejected", "A rejected model leaves systematic mispricing; compare models by this statistic and the R2.", dist="chi2", df=dfree))
        crow.append([nmm, f(r2, 3), f(np.sqrt(np.mean(r_["al"] ** 2)) * 12 * 100, 3), f(r_["lam"][0], 5)])
        for j, pn in enumerate(m_):
            dlt = r_["lam"][1 + j] - F[:, fac.index(pn)].mean()
            se = np.sqrt(r_["Vsh"][1 + j, 1 + j])
            diag.append(N.vrow(f"{nmm}: premium of {pn} equals its mean return", float(dlt / se), float(2 * stats.norm.sf(abs(dlt / se))), 1.96,
                               "consistent" if abs(dlt / se) < 1.96 else "inconsistent", "For traded factors the model itself prices the factor; a gap signals misspecification (Lewellen, Nagel and Shanken 2010).", dist="norm"))
    bt = []
    for _ in range(200):
        ib = rng.integers(0, T, T)
        rb = _two_pass(R[ib], F[ib])
        bt.append(1 - np.var(rb["al"]) / np.var(R[ib].mean(0)))
    tabs.append(N.stage(5, N.vtable("Post-estimation diagnostics", diag)))
    tabs.append(N.stage(5, table("Cross-sectional fit", ["Model", "Cross-sectional R2", "Root mean squared pricing error (% a year)", "Constant"], crow,
                                 f"Bootstrap (200 resamples of months) 90% interval of the full model's R2: {N.num(np.quantile(bt, 0.05), 2)} to {N.num(np.quantile(bt, 0.95), 2)}. "
                                 "A high R2 is easy to get with few test assets and factors that line up with them (Lewellen, Nagel and Shanken 2010).")))
    pred = np.column_stack([np.ones(Nn), full["beta"]]) @ full["lam"]
    charts.append(chart("Predicted against realised mean excess returns (full model)", list(pred), [("realised", list(mr))], "predicted", "realised", kind="scatter"))
    # ---------------------------------------------------------------- stage 6
    rob = []
    g_ = _two_pass(R, F, gls=True)
    rob.append(["GLS second pass"] + [f"{N.num(g_['lam'][1 + j], 5)} (t {N.num(g_['lam'][1 + j] / np.sqrt(g_['Vsh'][1 + j, 1 + j]), 2)})" for j in range(K)])
    if T > roll + 60:
        rr = _two_pass(R, F, rolling=roll)
        rob.append([f"Rolling {roll}-month betas (FM t)"] + [f"{N.num(rr['lam'][1 + j], 5)} (t {N.num(rr['lam'][1 + j] / np.sqrt(rr['Vfm'][1 + j, 1 + j]), 2)})" for j in range(K)])
    h = T // 2
    for nm_, sl in ((f"First half ({lab[0]} to {lab[h - 1]})", slice(0, h)), (f"Second half ({lab[h]} to {lab[-1]})", slice(h, T))):
        rs = _two_pass(R[sl], F[sl])
        rob.append([nm_] + [f"{N.num(rs['lam'][1 + j], 5)} (t {N.num(rs['lam'][1 + j] / np.sqrt(rs['Vsh'][1 + j, 1 + j]), 2)})" for j in range(K)])
    rs = _two_pass(R, F)
    keep = np.argsort(np.abs(rs["al"]))[:max(K + 3, Nn - Nn // 5)]
    rk = _two_pass(R[:, keep], F)
    rob.append([f"Without the {Nn - len(keep)} worst-priced assets"] + [f"{N.num(rk['lam'][1 + j], 5)} (t {N.num(rk['lam'][1 + j] / np.sqrt(rk['Vsh'][1 + j, 1 + j]), 2)})" for j in range(K)])
    tabs.append(N.stage(6, table("Robustness of the premia (Shanken t unless stated)", ["Variant"] + fac, rob)))
    # ---------------------------------------------------------------- stage 7
    worst = np.argsort(-np.abs(full["al"]))[:5]
    arow = [[assets[i], f(mr[i] * 1200, 2), f(pred[i] * 1200, 2), f(full["al"][i] * 1200, 2)] + [f(full["beta"][i, j], 3) for j in range(K)] for i in worst]
    tabs.append(N.stage(7, table("Largest pricing errors (percent a year)", ["Asset", "Realised", "Predicted", "Pricing error"] + [f"beta {v}" for v in fac], arow)))
    prow = [[nm, f(full["lam"][1 + j] * 1200, 2), f(F[:, j].mean() * 1200, 2), "yes" if abs(full["lam"][1 + j] / np.sqrt(full["Vsh"][1 + j, 1 + j])) > 3 else "no"] for j, nm in enumerate(fac)]
    tabs.append(N.stage(7, table("Annualised premia and the t > 3 hurdle", ["Factor", "Premium (% a year)", "Mean return (% a year)", "Shanken |t| above 3?"], prow,
                                 "Harvey, Liu and Zhu (2016) argue that after hundreds of factors have been tried, a new factor needs |t| above about 3 to count as discovered.")))
    # ---------------------------------------------------------------- stage 8
    fullm = "{" + ", ".join(fac) + "}"
    Wa_f = float(full["al"] @ np.linalg.pinv(full["Va"]) @ full["al"])
    method = (f"We estimate risk premia for {', '.join(fac)} with Fama-MacBeth (1973) regressions on {Nn} test assets over {lab[0]} to {lab[-1]}: full-sample betas from time-series regressions, "
              f"then a cross-sectional regression each period. Standard errors are corrected for estimated betas (Shanken 1992). Pricing errors are tested jointly, and nested models are compared.")
    results = (f"In the model {fullm}, the premia per period are " + ", ".join(f"{nm} {N.num(full['lam'][1 + j], 4)} (Shanken t {N.num(full['lam'][1 + j] / np.sqrt(full['Vsh'][1 + j, 1 + j]), 2)})" for j, nm in enumerate(fac))
               + f". The cross-sectional R2 is {crow[-1][1]} and the joint test of pricing errors gives chi2 = {N.num(Wa_f, 2)} ({N.pv(stats.chi2.sf(Wa_f, Nn - K - 1))}).")
    limits = ("Results depend on the test assets: portfolios sorted on the same characteristics as the factors flatter the factors (Lewellen, Nagel and Shanken 2010). "
              "Betas are assumed constant in the baseline, and the Shanken correction assumes homoskedastic, serially uncorrelated errors.")
    referee = [("Are the standard errors corrected for estimated betas?", "Stage 4 Shanken t."), ("Is a factor weak?", "Stage 2 beta tests."),
               ("Do traded factors price themselves?", "Stage 5 premium against mean return."), ("Does the result depend on the test assets or period?", "Stage 6.")]
    exhibits = [("Table 1", "Beta tests", "Stage 2"), ("Table 2", "Risk premia by model", "Stage 4"), ("Table 3", "Pricing-error tests and R2", "Stage 5"),
                ("Table 4", "Robustness", "Stage 6"), ("Figure 1", "Predicted against realised returns", "Stage 5 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("fmb", spec, seed)
    summary = [stat("Periods", T), stat("Test assets", Nn), stat("Factors", K), stat("Cross-sectional R2", float(crow[-1][1]), 3), stat("Pricing-error chi2", Wa_f, 2)]
    notes = ["Nine stages: design, beta and collinearity tests, choice of second-pass estimator, premia by model, pricing-error and traded-factor tests, robustness, mispricing and the t-hurdle, paper kit, reproducibility.",
             "References: Fama and MacBeth (1973), Journal of Political Economy 81, 607-636; Shanken (1992), Review of Financial Studies 5, 1-33; Cochrane (2005), Asset Pricing, revised ed., Princeton University Press; "
             "Jagannathan and Wang (1998), Journal of Finance 53, 1285-1309; Kleibergen (2009), Journal of Econometrics 149, 149-173; Lewellen, Nagel and Shanken (2010), Journal of Financial Economics 96, 175-194; "
             "Harvey, Liu and Zhu (2016), Review of Financial Studies 29, 5-68; Fama and French (1993), Journal of Financial Economics 33, 3-56; Carhart (1997), Journal of Finance 52, 57-82."]
    return result("fmb", "Fama-MacBeth risk premia", T, summary, tabs, charts, notes)


# ==================================================================================================== 49 sysrisk
def _christoffersen_ind(hit):
    """Christoffersen (1998) LR test of independence of VaR exceedances (first-order Markov)."""
    h = np.asarray(hit, int)
    a, b = h[:-1], h[1:]
    n00, n01 = np.sum((a == 0) & (b == 0)), np.sum((a == 0) & (b == 1))
    n10, n11 = np.sum((a == 1) & (b == 0)), np.sum((a == 1) & (b == 1))
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1); p = (n01 + n11) / max(len(a), 1)

    def ll(x, k):
        return k * np.log(x) if x > 0 and k > 0 else 0.0
    l1 = ll(1 - p01, n00) + ll(p01, n01) + ll(1 - p11, n10) + ll(p11, n11)
    l0 = ll(1 - p, n00 + n10) + ll(p, n01 + n11)
    lr = 2 * (l1 - l0)
    return float(lr), float(stats.chi2.sf(lr, 1))


def _covar_one(xs, xi, Mz, q):
    """Delta-CoVaR of institution i (Adrian and Brunnermeier 2016) with lagged state variables Mz (may be empty)."""
    T = len(xs)
    Z = np.column_stack([np.ones(T), Mz]) if Mz.size else np.ones((T, 1))
    gq = _qreg(xi, Z, q); g50 = _qreg(xi, Z, 0.5)
    var_q, var_50 = Z @ gq, Z @ g50
    Xc = np.column_stack([Z, xi])
    bq = _qreg(xs, Xc, q)
    V = _qr_se(xs, Xc, bq, q)
    beta_ = bq[-1]
    dco = beta_ * (var_q - var_50)
    covar = np.column_stack([Z, var_q]) @ bq
    return dict(beta=beta_, se=float(np.sqrt(V[-1, -1])), dco=dco, var_q=var_q, covar=covar, gq=gq, fitq=Xc @ bq)


def sysrisk(df, spec):
    tn = need(spec, "time", "date")
    mn = need(spec, "market", "system (market) return")
    inst = as_list(spec.get("institutions")) or []
    states = as_list(spec.get("states")) or []
    rfn = spec.get("rf") or ""
    focus = spec.get("focus") or (inst[0] if inst else "")
    q = float(spec.get("q", 0.05) or 0.05)
    B = max(20, int(spec.get("boot", 100) or 100))
    seed = N.seed_of(spec, 2016)
    rng = np.random.default_rng(seed)
    if len(inst) < 2:
        raise OESError("Choose at least two institutions or sectors.")
    distinct([tn, mn], inst + states + ([rfn] if rfn else []))
    d = _num_frame(df, [mn] + inst + states + ([rfn] if rfn else [])).assign(_t=df[tn].astype(str)).dropna().reset_index(drop=True)
    sub = d[[rfn]].to_numpy(float) if rfn else 0.0
    Xi = d[inst].to_numpy(float) - sub
    xs_all = d[mn].to_numpy(float)
    Ms = d[states].to_numpy(float) if states else np.zeros((len(d), 0))
    # lag the states by one period
    lab = d["_t"].to_list()[1:]
    xs, Xi, Mz = xs_all[1:], Xi[1:], Ms[:-1]
    T, Nn = Xi.shape
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.ts_design(f"Which of {', '.join(inst[:5])}{', ...' if Nn > 5 else ''} adds most to the risk of {mn} when it is in distress?", lab, T, Nn + 1, 300,
        extra=[("System", mn, "The system's return; CoVaR is its value at risk conditional on an institution's distress."),
               ("Institutions", f"{Nn} return series" + (f", in excess of {rfn}" if rfn else ""), "Delta-CoVaR measures each one's contribution; MES measures its exposure to the system's crashes."),
               ("Tail level", N.pct(q, 0), f"About {int(q * T)} observations lie below the {N.pct(q, 0)} quantile; lower levels leave very few."),
               ("State variables", ", ".join(states) if states else "none", "Lagged state variables let VaR and CoVaR move with financial conditions (Adrian and Brunnermeier 2016)."),
               ("SRISK", "not computed", "SRISK needs market values of equity and debt for each firm (Brownlees and Engle 2017); these data hold returns only.")],
        warnings=[(q * T < 30, ("Fewer than 30 tail observations", "Tail quantile regressions will be imprecise; raise q or use more data."))])))
    # ---------------------------------------------------------------- stage 2
    from statsmodels.stats.diagnostic import acorr_ljungbox
    jb = stats.jarque_bera(xs)
    lb2 = acorr_ljungbox(xs ** 2, lags=[12], return_df=True)
    pre = [N.vrow(f"Jarque-Bera test of normality, {mn}", float(jb[0]), float(jb[1]), float(stats.chi2.ppf(0.95, 2)), "fat tails" if jb[1] < 0.05 else "normal",
                  "Fat tails make normal VaR misleading; quantile regression estimates the tail directly.", dist="chi2", df=2),
           N.vrow(f"Ljung-Box Q(12) of squared {mn} returns", float(lb2["lb_stat"].iloc[0]), float(lb2["lb_pvalue"].iloc[0]), float(stats.chi2.ppf(0.95, 12)),
                  "volatility clusters" if lb2["lb_pvalue"].iloc[0] < 0.05 else "no clustering", "Clustering means tail risk moves over time: condition on state variables.", dist="chi2", df=12)]
    if states:
        Z = np.column_stack([np.ones(T), Mz])
        gq = _qreg(xs, Z, q)
        Vq = _qr_se(xs, Z, gq, q)
        Ws = float(gq[1:] @ np.linalg.solve(Vq[1:, 1:], gq[1:]))
        pre.append(N.vrow(f"State variables in the {N.pct(q, 0)} quantile of {mn} (Wald)", Ws, float(stats.chi2.sf(Ws, len(states))), float(stats.chi2.ppf(0.95, len(states))),
                          "tail moves with the states" if stats.chi2.sf(Ws, len(states)) < 0.05 else "no evidence", "If the states shift the tail, time-varying VaR and CoVaR are warranted.", dist="chi2", df=len(states)))
    thr = np.quantile(xs, q)
    exc = []
    for j in range(Nn):
        mk = xs <= thr
        exc.append(np.corrcoef(xs[mk], Xi[mk, j])[0, 1] - np.corrcoef(xs, Xi[:, j])[0, 1])
    pre.append(N.vrow("Average change in correlation with the system in its worst months (exceedance minus full sample)", float(np.mean(exc)), None, None,
                      "lower in the tail" if np.mean(exc) < -0.1 else ("higher in the tail" if np.mean(exc) > 0.1 else "similar"),
                      "Correlations within a truncated sample are biased toward zero (Forbes and Rigobon 2002), so a fall is not evidence of weaker tail dependence and a rise is strong evidence of stronger dependence; "
                      "quantile regressions measure tail co-movement without this bias (Longin and Solnik 2001)."))
    tabs.append(N.stage(2, N.vtable("Pre-estimation tests", pre)))
    st_on = bool(states) and stats.chi2.sf(Ws, len(states)) < 0.05
    tabs.append(N.stage(3, N.tree_table([
        ("Normal tails?", f"JB {N.pv(jb[1])}", "no" if jb[1] < 0.05 else "yes", "quantile regression, not a normal model"),
        ("Tail risk moves over time?", "state-variable Wald" if states else "no state variables given", "yes" if st_on else "not shown",
         "time-varying CoVaR with lagged states" if st_on else ("static CoVaR; the states return in Stage 6" if states else "static CoVaR")),
        ("Which measures?", "contribution and exposure", "Delta-CoVaR and MES", "they answer different questions (Benoit et al. 2017)"),
        ("Tail level", f"{int(q * T)} tail months", N.pct(q, 0), "1% is tried in Stage 6 with a warning")])))
    # ---------------------------------------------------------------- stage 4
    Muse = Mz if st_on else np.zeros((T, 0))
    res = [_covar_one(xs, Xi[:, j], Muse, q) for j in range(Nn)]
    mk = xs <= thr
    mes = -Xi[mk].mean(0)
    Xm = np.column_stack([np.ones(T), xs])
    betas = np.linalg.lstsq(Xm, Xi, rcond=None)[0][1]
    var_u = -np.quantile(Xi, q, axis=0)
    dco_m = np.array([-r_["dco"].mean() for r_ in res])
    rows = []
    for j, nm in enumerate(inst):
        rows.append([nm, f(res[j]["beta"], 4), f(res[j]["se"], 4), f(res[j]["beta"] / res[j]["se"], 2), f(dco_m[j] * 100, 3), f(mes[j] * 100, 3), f(betas[j], 3), f(var_u[j] * 100, 3)])
    order = np.argsort(-dco_m)
    rows = [rows[i] for i in order]
    tabs.append(N.stage(4, table(f"Systemic risk measures at the {N.pct(q, 0)} level (sorted by Delta-CoVaR)", ["Institution", "CoVaR slope", "s.e.", "t", "Delta-CoVaR (% per period, loss)", "MES (% per period, loss)", "Market beta", f"Own VaR {N.pct(q, 0)} (%)"], rows,
                                 "Delta-CoVaR: fall in the system's VaR when the institution moves from its median to its VaR. MES: the institution's average loss in the system's worst periods. Losses are positive numbers.")))
    # ---------------------------------------------------------------- stage 5
    diag = []
    Zs = np.column_stack([np.ones(T), Muse]) if Muse.size else np.ones((T, 1))
    gsys = _qreg(xs, Zs, q)
    hit = xs < Zs @ gsys
    lr, pind = _christoffersen_ind(hit)
    diag.append(N.vrow(f"Independence of exceedances of the system's {N.pct(q, 0)} VaR (Christoffersen)", lr, pind, float(stats.chi2.ppf(0.95, 1)), "clustered" if pind < 0.05 else "independent",
                       "Clustered exceedances mean the conditioning variables miss part of the dynamics.", dist="chi2", df=1))
    cross = int(np.sum([np.any(r_["var_q"] > Zs @ _qreg(Xi[:, j], Zs, 0.5)) for j, r_ in enumerate(res)]))
    diag.append(N.vrow("Institutions whose fitted VaR crosses the median in some period", cross, None, None, "quantile crossing" if cross else "none", "Crossing quantiles signal an over-flexible state model; drop weak states."))
    hits = []
    for j, r_ in enumerate(res):
        dm = Xi[:, j] <= r_["var_q"]
        if dm.sum():
            hits.append(np.mean(xs[dm] <= r_["fitq"][dm]))
    diag.append(N.vrow(f"System below its fitted conditional {N.pct(q, 0)} quantile in the institution's distress periods (average share; target {N.pct(q, 0)})", float(np.mean(hits)), None, None,
                       "close to target" if abs(np.mean(hits) - q) < q else "far from target", "Checks the tail fit where it matters, in the institution's worst periods; few such periods per institution, so read it as a sanity check."))
    bs = []
    for _ in range(B):
        ib = rng.integers(0, T, T)
        bs.append([-_covar_one(xs[ib], Xi[ib, j], Muse[ib], q)["dco"].mean() for j in range(Nn)])
    bs = np.array(bs)
    top = order[0]
    p_top = float(np.mean(np.argmax(bs, 1) == top))
    rk = np.mean([stats.spearmanr(b_, dco_m).statistic for b_ in bs])
    diag.append(N.vrow(f"Bootstrap: share of {B} resamples in which {inst[top]} ranks first", p_top, None, None, "robust ranking" if p_top > 0.5 else "uncertain ranking",
                       "Systemic rankings are noisy; report the uncertainty, not only the order (Danielsson, James, Valenzuela and Zer 2016 make this point for risk measures)."))
    diag.append(N.vrow("Bootstrap: average rank correlation with the baseline ranking", float(rk), None, None, "", ""))
    tabs.append(N.stage(5, N.vtable("Post-estimation diagnostics", diag)))
    lo_, hi_ = np.quantile(bs, 0.05, 0), np.quantile(bs, 0.95, 0)
    charts.append(chart("Delta-CoVaR with 90% bootstrap band (loss, % per period)", [inst[i] for i in order], [("Delta-CoVaR", list(dco_m[order] * 100))], "institution", "loss", kind="bar",
                        band=(list(lo_[order] * 100), list(hi_[order] * 100))))
    # ---------------------------------------------------------------- stage 6
    rob = []

    def rank_corr(v):
        return f(stats.spearmanr(v, dco_m).statistic, 3)
    alt = [("With the state variables" if not st_on else "No state variables", q, not st_on, slice(None))] if states else []
    for nm_, qq, use_states, sl in [(f"Tail level 1% (about {int(0.01 * T)} tail periods)", 0.01, st_on, slice(None))] + alt + [
                                    (f"First half ({lab[0]} to {lab[T // 2 - 1]})", q, st_on, slice(0, T // 2)), (f"Second half ({lab[T // 2]} to {lab[-1]})", q, st_on, slice(T // 2, None))]:
        Mzz = (Mz[sl] if use_states else np.zeros((len(xs[sl]), 0)))
        v = np.array([-_covar_one(xs[sl], Xi[sl, j], Mzz, qq)["dco"].mean() for j in range(Nn)])
        rob.append([nm_, rank_corr(v), inst[int(np.argmax(v))], f(v.max() * 100, 3)])
    mk10 = xs <= np.quantile(xs, 0.10)
    mes10 = -Xi[mk10].mean(0)
    rob.append(["MES with the worst 10% of periods", N.num(stats.spearmanr(mes10, mes).statistic, 3) + " (with baseline MES)", inst[int(np.argmax(mes10))], f(mes10.max() * 100, 3)])
    tabs.append(N.stage(6, table("Robustness of the ranking", ["Variant", "Rank correlation with baseline Delta-CoVaR", "Ranked first", "Its value (%)"], rob)))
    # ---------------------------------------------------------------- stage 7
    rc = [["Delta-CoVaR and own VaR", f(stats.spearmanr(dco_m, var_u).statistic, 3)], ["Delta-CoVaR and MES", f(stats.spearmanr(dco_m, mes).statistic, 3)],
          ["Delta-CoVaR and market beta", f(stats.spearmanr(dco_m, betas).statistic, 3)], ["MES and market beta", f(stats.spearmanr(mes, betas).statistic, 3)]]
    tabs.append(N.stage(7, table("How do the measures relate? (Spearman rank correlations across institutions)", ["Pair", "Rank correlation"], rc,
                                 "Adrian and Brunnermeier (2016) stress that an institution's own VaR says little about its contribution to system risk; MES tends to track beta (Benoit et al. 2017).")))
    if focus in inst:
        j = inst.index(focus)
        if Muse.size:
            step = max(1, T // 300)
            charts.append(chart(f"Time-varying Delta-CoVaR of {focus} (loss, % per period)", lab[::step], [("Delta-CoVaR", list(-res[j]["dco"][::step] * 100))], "", "loss"))
        else:
            w_ = min(120, T // 3)
            ends = list(range(w_, T + 1, 6))
            roll = [-_covar_one(xs[e_ - w_:e_], Xi[e_ - w_:e_, j], np.zeros((w_, 0)), q)["dco"].mean() * 100 for e_ in ends]
            charts.append(chart(f"Delta-CoVaR of {focus} in rolling {w_}-period windows (loss, %)", [lab[e_ - 1] for e_ in ends], [("Delta-CoVaR", roll)], "window end", "loss"))
    # ---------------------------------------------------------------- stage 8
    method = (f"We measure the contribution of {Nn} institutions to the tail risk of {mn} with Delta-CoVaR (Adrian and Brunnermeier 2016), estimated by quantile regressions at the {N.pct(q, 0)} level"
              + (f" conditioned on lagged {', '.join(states)}" if st_on else "") + f", and their exposure with marginal expected shortfall (Acharya et al. 2017). Rankings are bootstrapped ({B} resamples).")
    results = (f"{inst[order[0]]} has the largest Delta-CoVaR ({N.num(dco_m[order[0]] * 100, 2)}% per period), followed by {inst[order[1]]} ({N.num(dco_m[order[1]] * 100, 2)}%). "
               f"It ranks first in {N.pct(p_top, 0)} of bootstrap resamples. The rank correlation between Delta-CoVaR and own VaR is {rc[0][1]}, and between MES and beta {rc[3][1]}.")
    limits = ("Sector portfolios are not institutions: their Delta-CoVaR describes sectors' tail co-movement, not the failure of a firm. Quantile regressions at 5% rest on few observations, "
              "and Delta-CoVaR measures co-movement, not causation. SRISK, which needs balance-sheet data, is not computed.")
    referee = [("Is the ranking robust?", "Stage 5 bootstrap and Stage 6 variants."), ("Why not just use VaR or beta?", "Stage 7 rank correlations."),
               ("Do state variables matter?", "Stage 2 Wald and Stage 6 without states."), ("Is the tail level reasonable for the sample?", "Stages 1 and 6.")]
    exhibits = [("Table 1", "Tail and clustering tests", "Stage 2"), ("Table 2", "Delta-CoVaR, MES, beta and VaR", "Stage 4"), ("Table 3", "Ranking robustness", "Stage 6"),
                ("Figure 1", "Delta-CoVaR with bootstrap band", "Stage 5 chart"), ("Figure 2", "Delta-CoVaR of the focus institution over time", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("sysrisk", spec, seed)
    summary = [stat("Periods", T), stat("Institutions", Nn), stat("Tail level", q, 3), stat("Largest Delta-CoVaR (%)", float(dco_m.max() * 100), 3), stat("Share ranking first (bootstrap)", p_top, 3)]
    notes = ["Nine stages: design, tail and clustering tests, choice of measures, Delta-CoVaR and MES, backtests and bootstrap rankings, robustness, relations between measures, paper kit, reproducibility.",
             "References: Adrian and Brunnermeier (2016), American Economic Review 106, 1705-1741; Acharya, Pedersen, Philippon and Richardson (2017), Review of Financial Studies 30, 2-47; "
             "Brownlees and Engle (2017), Review of Financial Studies 30, 48-79; Benoit, Colliard, Hurlin and Pérignon (2017), Review of Finance 21, 109-152; Koenker and Bassett (1978), Econometrica 46, 33-50; "
             "Christoffersen (1998), International Economic Review 39, 841-862; Longin and Solnik (2001), Journal of Finance 56, 649-676; Forbes and Rigobon (2002), Journal of Finance 57, 2223-2261; Danielsson, James, Valenzuela and Zer (2016), Journal of Financial Stability 23, 79-91."]
    return result("sysrisk", f"Systemic risk contributions to {mn}", T, summary, tabs, charts, notes)


# ==================================================================================================== 50 ccapm
def _hac(u, lags):
    u = u - u.mean(0)
    n = len(u)
    S = u.T @ u / n
    for l in range(1, lags + 1):
        G = u[l:].T @ u[:-l] / n
        S += (1 - l / (lags + 1)) * (G + G.T)
    return S


def _gmm(mom, th0, lags, steps=2):
    """Two-step GMM: mom(theta) returns the T x m matrix of moment contributions."""
    W = np.eye(mom(th0).shape[1])
    th = np.asarray(th0, float)
    for _ in range(steps):
        def obj(p_):
            g = mom(p_).mean(0)
            return float(g @ W @ g)
        r = optimize.minimize(obj, th, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-14, "maxiter": 6000})
        th = r.x
        W = np.linalg.pinv(_hac(mom(th), lags))
    g_t = mom(th)
    T = len(g_t)
    gb = g_t.mean(0)
    eps = 1e-6
    D = np.column_stack([(mom(th + eps * np.eye(len(th))[i]).mean(0) - mom(th - eps * np.eye(len(th))[i]).mean(0)) / (2 * eps) for i in range(len(th))])
    S = _hac(g_t, lags)
    V = np.linalg.pinv(D.T @ np.linalg.pinv(S) @ D) / T
    J = float(T * gb @ np.linalg.pinv(S) @ gb)
    return th, V, J


def _linear_sdf(Re, f, lags):
    """First-stage GMM of E[R^e (1 - b'(f - Ef))] = 0, i.e. mean excess returns on covariances with the factors.
    Returns b, its s.e., pricing errors and the cross-sectional R2."""
    T, Nn = Re.shape
    fc = f - f.mean(0)
    dmat = (Re[:, :, None] * fc[:, None, :]).mean(0)                     # N x K covariances (E[R^e f_c'])
    mu = Re.mean(0)
    b = np.linalg.lstsq(dmat, mu, rcond=None)[0]
    u = Re * (1 - fc @ b)[:, None]                                       # moment contributions
    S = _hac(u, lags)
    A = np.linalg.pinv(dmat.T @ dmat) @ dmat.T
    Vb = A @ S @ A.T / T
    al = mu - dmat @ b
    r2 = 1 - np.var(al) / np.var(mu)
    return b, np.sqrt(np.diag(Vb)), al, r2, dmat


def _hj_dist(R, Fm, lags, rng, sims=5000):
    """Hansen-Jagannathan distance of a linear SDF m = theta'(1, f) for gross returns R, with the weighted chi-square
    p-value of Jagannathan and Wang (1996) by simulation."""
    T, Nn = R.shape
    Y = np.column_stack([np.ones(T), Fm])
    G = R.T @ R / T
    Gi = np.linalg.inv(G)
    D = R.T @ Y / T
    th = np.linalg.solve(D.T @ Gi @ D, D.T @ Gi @ np.ones(Nn))
    e = D @ th - 1
    hj = float(np.sqrt(e @ Gi @ e))
    u = R * (Y @ th)[:, None] - 1
    S = _hac(u, lags)
    w_, V_ = np.linalg.eigh(G)
    Gh = V_ @ np.diag(w_ ** -0.5) @ V_.T
    ws, Vs = np.linalg.eigh(S)
    Sh = Vs @ np.diag(np.sqrt(np.clip(ws, 0, None))) @ Vs.T
    P = np.eye(Nn) - Gh @ D @ np.linalg.inv(D.T @ Gi @ D) @ D.T @ Gh
    lam = np.linalg.eigvalsh(Sh @ Gh @ P @ Gh @ Sh)
    lam = lam[lam > 1e-12]
    sim = (rng.chisquare(1, (sims, len(lam))) * lam).sum(1)
    return hj, float(np.mean(sim >= T * hj ** 2)), th


def ccapm(df, spec):
    tn = need(spec, "time", "date")
    assets = as_list(spec.get("assets")) or []
    rfn = need(spec, "rf", "risk-free rate")
    mkt = need(spec, "market", "market excess return")
    cn = need(spec, "consumption", "log consumption growth")
    pin = spec.get("inflation") or ""
    lags = int(spec.get("lags", 3) or 3)
    seed = N.seed_of(spec, 1982)
    rng = np.random.default_rng(seed)
    if len(assets) < 4:
        raise OESError("Choose at least four test assets.")
    cols_ = assets + [rfn, mkt, cn] + ([pin] if pin else [])
    distinct([tn], cols_)
    d = _num_frame(df, cols_).assign(_t=df[tn].astype(str)).dropna().reset_index(drop=True)
    lab = d["_t"].to_list()
    rf = d[rfn].to_numpy(float)
    infl = d[pin].to_numpy(float) if pin else np.zeros(len(d))
    dc = d[cn].to_numpy(float)
    g = np.exp(dc)
    Ra = d[assets].to_numpy(float)
    Rm = d[mkt].to_numpy(float) + rf
    Re = Ra - rf[:, None]
    defl = np.exp(infl)
    Rreal = (1 + Ra) / defl[:, None]
    Rf_real = (1 + rf) / defl
    Rm_real = (1 + Rm) / defl
    T, Nn = Re.shape
    ppy = N.frequency_of(lab)[1] or 12
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.ts_design(f"Does consumption risk explain the returns of {Nn} test assets, and what risk aversion would it take?", lab, T, Nn + 3, 200,
        extra=[("Model", "power utility: E[beta (C(t+1)/C(t))^(-gamma) R(t+1)] = 1", "The consumption-based model of Lucas (1978) and Breeden (1979), tested by GMM (Hansen and Singleton 1982)."),
               ("Returns", "real gross returns" + (f" (deflated by {pin})" if pin else " (nominal; no inflation series given)"), "Euler equations hold for real returns and real consumption."),
               ("Consumption", f"{cn}: mean {N.pct(dc.mean() * ppy)} a year, s.d. {N.pct(dc.std() * np.sqrt(ppy))} a year", "Smooth consumption is the heart of the equity premium puzzle (Mehra and Prescott 1985)."),
               ("Test assets", f"{Nn} portfolios plus the market and the risk-free rate", "Excess returns identify risk aversion; the risk-free rate also pins down the time discount factor.")])))
    # ---------------------------------------------------------------- stage 2
    b_ar, v_ar, se_ar = _ar1(dc)
    cm = np.corrcoef(dc, Re.mean(1) if Nn else Rm)[0, 1]
    cmk = np.corrcoef(dc, Rm - rf)[0, 1]
    tcm = cmk * np.sqrt((T - 2) / (1 - cmk ** 2))
    covs = np.array([np.cov(dc, Re[:, j])[0, 1] for j in range(Nn)])
    U = (Re - Re.mean(0)) * (dc - dc.mean())[:, None]
    Sc = _hac(U, lags)
    Dm = np.column_stack([np.eye(Nn - 1), -np.ones(Nn - 1)])
    Wsp = float(T * (Dm @ covs) @ np.linalg.solve(Dm @ Sc @ Dm.T, Dm @ covs))
    sr = np.linalg.solve(np.cov(Re.T), Re.mean(0))
    srmax = float(np.sqrt(Re.mean(0) @ sr))
    pre = [N.vrow("First-order autocorrelation of consumption growth", float(b_ar[1]), float(2 * stats.norm.sf(abs(b_ar[1] / se_ar))), None,
                  "serially correlated" if abs(b_ar[1] / se_ar) > 1.96 else "uncorrelated", "Time aggregation of consumption induces autocorrelation (Breeden, Gibbons and Litzenberger 1989); use HAC weights and lagged instruments dated t-1 or earlier.", dist="norm"),
           N.vrow("Correlation of consumption growth with the market excess return", float(cmk), float(2 * stats.t.sf(abs(tcm), T - 2)), None, "weak link" if abs(cmk) < 0.2 else "",
                  "A small correlation forces a large risk aversion to fit the equity premium (Hansen and Jagannathan 1991)."),
           N.vrow("Consumption covariances equal across test assets (Wald)", Wsp, float(stats.chi2.sf(Wsp, Nn - 1)), float(stats.chi2.ppf(0.95, Nn - 1)),
                  "spread in consumption risk" if stats.chi2.sf(Wsp, Nn - 1) < 0.05 else "no spread: weak identification",
                  "Without differences in consumption risk across assets, the cross-section cannot identify gamma; use identification-robust sets.", dist="chi2", df=Nn - 1),
           N.vrow("Largest Sharpe ratio attainable with the test assets (per period)", srmax, None, None, f"{N.num(srmax * np.sqrt(ppy), 2)} a year", "The Hansen-Jagannathan bound: any valid SDF must have s.d./mean at least this large.")]
    del cm
    tabs.append(N.stage(2, N.vtable("Pre-estimation tests", pre)))
    weak = stats.chi2.sf(Wsp, Nn - 1) >= 0.05 or abs(cmk) < 0.2
    tabs.append(N.stage(3, N.tree_table([
        ("Is gamma well identified?", f"covariance spread {N.pv(stats.chi2.sf(Wsp, Nn - 1))}, correlation with the market {N.num(cmk, 2)}", "weakly" if weak else "yes",
         "report the identification-robust S-set (Stock and Wright 2000) next to GMM" if weak else "standard GMM inference"),
        ("Nonlinear or linearised model?", "both", "nonlinear Euler equations and a linear SDF", "the linear SDF gives a cross-sectional fit comparable with factor models"),
        ("Weighting matrix", "pricing errors of different assets", "efficient GMM for estimation, second-moment matrix for the HJ distance", "the HJ distance compares models on a common yardstick (Hansen and Jagannathan 1997)"),
        ("Instruments for the nonlinear model", "lagged consumption growth and returns", "constant, lagged consumption growth, lagged market and risk-free returns", "dated t, so known when the return is earned")])))
    # ---------------------------------------------------------------- stage 4
    Z = np.column_stack([np.ones(T - 1), g[:-1], Rm_real[:-1], Rf_real[:-1]])
    Ylead = np.column_stack([Rf_real[1:], Rm_real[1:]])
    gl = g[1:]

    def mom_hs(p_):
        be, ga = p_
        e = be * gl[:, None] ** (-ga) * Ylead - 1
        return np.column_stack([e[:, i:i + 1] * Z for i in range(2)])
    th, Vh, Jh = _gmm(mom_hs, [0.998, 2.0], lags)
    mJ = 2 * Z.shape[1] - 2
    grid = np.r_[np.linspace(0, 50, 101), np.linspace(52, 400, 175)]

    def svals(Rex):
        out = []
        for ga in grid:
            u = Rex * (g ** (-ga))[:, None]
            gb = u.mean(0)
            S = _hac(u, lags)
            out.append(float(T * gb @ np.linalg.pinv(S) @ gb))
        return np.array(out)
    Sv = svals(Re)
    cut = stats.chi2.ppf(0.95, Nn)
    inset = grid[Sv <= cut]
    gcue = float(grid[np.argmin(Sv)])
    bL, seL, alL, r2L, dL = _linear_sdf(Re, dc[:, None], lags)
    bM, seM, alM, r2M, dM = _linear_sdf(Re, (Rm - rf)[:, None], lags)
    rows = [["Hansen-Singleton GMM (risk-free rate and market, 4 instruments)", "time discount factor beta", f(th[0], 5), f(np.sqrt(Vh[0, 0]), 5)],
            ["", "risk aversion gamma", f(th[1], 3), f(np.sqrt(Vh[1, 1]), 3)],
            [f"Excess-return Euler equations ({Nn} assets), continuously updated", "gamma minimising the S-statistic", f(gcue, 1), ""],
            ["", "95% S-set for gamma", ("empty" if not len(inset) else (f"{N.num(inset.min(), 1)} to {N.num(inset.max(), 1)}" + (" (reaches the grid limit)" if inset.max() >= grid[-1] else ""))), ""],
            ["Linear consumption SDF, first-stage GMM", "price of consumption risk b (about gamma)", f(bL[0], 2), f(seL[0], 2)],
            ["Linear market SDF (CAPM), first-stage GMM", "price of market risk b", f(bM[0], 2), f(seM[0], 2)]]
    tabs.append(N.stage(4, table("Estimates", ["Model", "Parameter", "Estimate", "s.e."], rows,
                                 "The S-set collects the gammas not rejected by the identification-robust S test at 5% (Stock and Wright 2000); grid 0 to 400.")))
    # ---------------------------------------------------------------- stage 5
    Rg = np.column_stack([Rreal, Rf_real])
    hjC, phjC, _ = _hj_dist(Rg, dc[:, None], lags, rng)
    hjM, phjM, _ = _hj_dist(Rg, (Rm - rf)[:, None], lags, rng)
    sdm = []
    for ga in grid:
        m_ = th[0] * g ** (-ga)
        sdm.append(m_.std() / m_.mean())
    sdm = np.array(sdm)
    gmin = grid[np.argmax(sdm >= srmax)] if np.any(sdm >= srmax) else np.nan
    diag = [N.vrow(f"Hansen J test of the Hansen-Singleton model (df {mJ})", Jh, float(stats.chi2.sf(Jh, mJ)), float(stats.chi2.ppf(0.95, mJ)), "rejected" if stats.chi2.sf(Jh, mJ) < 0.05 else "not rejected",
                   "A rejection means no (beta, gamma) prices both assets with these instruments.", dist="chi2", df=mJ),
            N.vrow("S test at the CUE gamma (excess returns)", float(Sv.min()), float(stats.chi2.sf(Sv.min(), Nn)), float(cut), "model rejected at every gamma" if not len(inset) else "some gammas fit",
                   "If even the best gamma is rejected, the power-utility model cannot price the cross-section.", dist="chi2", df=Nn),
            N.vrow("HJ distance, linear consumption SDF (weighted chi-square p-value)", hjC, phjC, None, "rejected" if phjC < 0.05 else "not rejected", "Maximum pricing error per unit of payoff norm (Hansen and Jagannathan 1997; Jagannathan and Wang 1996)."),
            N.vrow("HJ distance, linear market SDF", hjM, phjM, None, "rejected" if phjM < 0.05 else "not rejected", "Compare the two distances: the smaller one prices the assets better."),
            N.vrow("Smallest gamma meeting the Hansen-Jagannathan bound", float(gmin) if np.isfinite(gmin) else "above 400", None, None, "implausible" if (not np.isfinite(gmin) or gmin > 10) else "plausible",
                   "Risk aversion above about 10 is usually seen as implausible (Mehra and Prescott 1985): this is the equity premium puzzle.")]
    tabs.append(N.stage(5, N.vtable("Post-estimation diagnostics", diag)))
    charts.append(chart("Hansen-Jagannathan bound: s.d./mean of the SDF against gamma", [N.num(v, 0) for v in grid[::5]],
                        [("power-utility SDF", list(sdm[::5])), ("bound (largest Sharpe ratio)", [srmax] * len(grid[::5]))], "gamma", "s.d. / mean"))
    charts.append(chart("Linear consumption SDF: predicted against realised mean excess returns", list(dL @ bL), [("realised", list(Re.mean(0)))], "predicted", "realised", kind="scatter"))
    # ---------------------------------------------------------------- stage 6
    rob = [["Baseline (" + N.frequency_of(lab)[0] + ")", f(bL[0], 1), f(r2L, 3), f"{N.num(inset.min(), 0)} to {N.num(inset.max(), 0)}" if len(inset) else "empty"]]

    def aggregate(k_, starts=None):
        idx = [i for i in range(T - k_ + 1) if (starts is None and i % k_ == 0) or (starts is not None and i in starts)]
        dca = np.array([dc[i:i + k_].sum() for i in idx])
        Rea = np.array([np.prod(1 + Ra[i:i + k_], 0) - np.prod(1 + rf[i:i + k_]) for i in idx])
        return dca, Rea
    for nm_, k_, starts in (("Quarterly (3-period sums)", 3, None), ("Annual, December to December", 12, [i for i, l_ in enumerate(lab) if l_[-2:] == "01"])):
        if ppy == 12:
            dca, Rea = aggregate(k_, starts)
            if len(dca) > Nn + 5:
                b2, s2, a2, r22, _ = _linear_sdf(Rea, dca[:, None], 1)
                Tq = len(dca)
                Sv2 = []
                for ga in grid:
                    u = Rea * (np.exp(dca) ** (-ga))[:, None]
                    gb = u.mean(0)
                    Sv2.append(float(Tq * gb @ np.linalg.pinv(_hac(u, 1)) @ gb))
                in2 = grid[np.array(Sv2) <= cut]
                rob.append([nm_ + f", {Tq} periods", f(b2[0], 1), f(r22, 3), f"{N.num(in2.min(), 0)} to {N.num(in2.max(), 0)}" if len(in2) else "empty"])
    crisis = np.array([("2008" <= l_[:4] <= "2009") for l_ in lab])
    if crisis.any() and (~crisis).sum() > 60:
        b3, _, _, r23, _ = _linear_sdf(Re[~crisis], dc[~crisis, None], lags)
        rob.append(["Without 2008 and 2009", f(b3[0], 1), f(r23, 3), ""])
    h = T // 2
    for nm_, sl in ((f"First half ({lab[0]} to {lab[h - 1]})", slice(0, h)), (f"Second half ({lab[h]} to {lab[-1]})", slice(h, T))):
        b4, _, _, r24, _ = _linear_sdf(Re[sl], dc[sl, None], lags)
        rob.append([nm_, f(b4[0], 1), f(r24, 3), ""])
    tabs.append(N.stage(6, table("Robustness of the linear consumption SDF", ["Variant", "b (about gamma)", "Cross-sectional R2", "95% S-set for gamma"], rob,
                                 "Lower-frequency consumption is less affected by time aggregation and measurement error; Jagannathan and Wang (2007) find better fits with fourth-quarter to fourth-quarter growth. "
                                 "The R2 can be negative because the linear SDF has no free intercept in the cross-section: a negative value means the model prices the assets worse than their average return.")))
    # ---------------------------------------------------------------- stage 7
    erp = (Rm - rf).mean() * ppy
    sc = dc.std() * np.sqrt(ppy)
    impl = erp / (np.corrcoef(dc, Rm - rf)[0, 1] * sc * (Rm - rf).std() * np.sqrt(ppy)) if cmk > 0 else np.nan
    irow = [["Market equity premium (a year)", N.pct(erp)], ["S.d. of consumption growth (a year)", N.pct(sc)], ["Correlation of consumption growth and the market", f(cmk, 3)],
            ["Gamma implied by the premium (lognormal approximation)", f(impl, 1) if np.isfinite(impl) else "not defined (correlation not positive)"],
            ["Gamma from the linear SDF", f(bL[0], 1)], ["Smallest gamma meeting the HJ bound", f(gmin, 1) if np.isfinite(gmin) else "above 400"]]
    tabs.append(N.stage(7, table("The equity premium puzzle in these data", ["Quantity", "Value"], irow,
                                 "Lognormal approximation: premium = gamma x cov(consumption growth, market return), so gamma = premium / (correlation x s.d. of consumption x s.d. of the market).")))
    # ---------------------------------------------------------------- stage 8
    method = (f"We test the power-utility consumption model on real returns of {Nn} test assets, the market and the risk-free rate over {lab[0]} to {lab[-1]}. "
              f"We estimate the time discount factor and risk aversion by two-step GMM (Hansen and Singleton 1982) with lagged instruments and a Newey-West weighting matrix ({lags} lags), "
              f"build identification-robust confidence sets for gamma from the S statistic (Stock and Wright 2000), estimate a linearised consumption SDF by first-stage GMM, and compare it with the CAPM by the Hansen-Jagannathan distance.")
    results = (f"GMM gives beta = {N.num(th[0], 4)} and gamma = {N.num(th[1], 2)} (s.e. {N.num(np.sqrt(Vh[1, 1]), 2)}), with J = {N.num(Jh, 2)} ({N.pv(stats.chi2.sf(Jh, mJ))}). "
               f"The 95% S-set for gamma from the excess returns is {rows[3][2]}. The linear consumption SDF has b = {N.num(bL[0], 1)} and a cross-sectional R2 of {N.num(r2L, 2)}, against {N.num(r2M, 2)} for the CAPM; "
               f"the HJ distances are {N.num(hjC, 3)} and {N.num(hjM, 3)}. Meeting the HJ bound takes gamma of at least {N.num(gmin, 0) if np.isfinite(gmin) else 'more than 400'}.")
    limits = ("Measured consumption covers all personal consumption expenditure and is time-aggregated and smoothed; the model concerns nondurables and services consumed at the moment returns are earned. "
              "GMM estimates of gamma are weakly identified when consumption barely co-moves with returns, which is why the robust S-set is reported.")
    referee = [("Is gamma identified?", "Stage 2 covariance spread and Stage 4 S-set."), ("Does the model fit?", "Stage 5 J, S and HJ tests."),
               ("Is it the frequency of consumption data?", "Stage 6 quarterly and annual versions."), ("How big is the puzzle?", "Stage 7 and the HJ bound chart.")]
    exhibits = [("Table 1", "Consumption and identification checks", "Stage 2"), ("Table 2", "GMM, S-set and linear SDF estimates", "Stage 4"), ("Table 3", "J, S and HJ tests", "Stage 5"),
                ("Table 4", "Robustness by frequency and period", "Stage 6"), ("Figure 1", "Hansen-Jagannathan bound", "Stage 5 chart"), ("Figure 2", "Pricing of the test assets", "Stage 5 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("ccapm", spec, seed)
    summary = [stat("Periods", T), stat("Test assets", Nn), stat("GMM gamma", float(th[1]), 3), stat("J p-value", float(stats.chi2.sf(Jh, mJ)), 4), stat("Linear SDF b", float(bL[0]), 2),
               stat("HJ distance, consumption", hjC, 4)]
    notes = ["Nine stages: design, consumption and identification checks, choice of moments and weights, Euler-equation GMM, S-sets and linear SDFs, J, S and HJ tests, robustness by frequency, the equity premium puzzle, paper kit, reproducibility.",
             "References: Lucas (1978), Econometrica 46, 1429-1445; Breeden (1979), Journal of Financial Economics 7, 265-296; Hansen (1982), Econometrica 50, 1029-1054; Hansen and Singleton (1982), Econometrica 50, 1269-1286; Mehra and Prescott (1985), Journal of Monetary Economics 15, 145-161; "
             "Breeden, Gibbons and Litzenberger (1989), Journal of Finance 44, 231-262; Hansen and Jagannathan (1991), Journal of Political Economy 99, 225-262; Hansen and Jagannathan (1997), Journal of Finance 52, 557-590; "
             "Jagannathan and Wang (1996), Journal of Finance 51, 3-53; Stock and Wright (2000), Econometrica 68, 1055-1096; Jagannathan and Wang (2007), Journal of Finance 62, 1623-1661; "
             "Cochrane (2005), Asset Pricing, revised ed., Princeton University Press."]
    return result("ccapm", "Consumption-based asset pricing", T, summary, tabs, charts, notes)
