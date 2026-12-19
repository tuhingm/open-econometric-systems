"""Three methods from recent ECB working papers (added December 2026).

- Bayesian IV with a flat prior on the concentration parameter (Giannone, Lenza and Primiceri, ECB WP 3189, 2026).
- Threshold VAR with a contemporaneous, endogenous threshold variable and a Gaussian-copula control function
  (Christopoulos, McAdam and Tzavalis, ECB WP 3263, 2026).
- Bayesian synthetic control: spike-and-slab regression of the treated unit on the donors, unconstrained weights
  (Zorell and Zwick, ECB WP 3212, 2026; sampler as in Brodersen et al. 2015).
"""
import numpy as np
import pandas as pd
from scipy import stats

from .core import (OESError, as_list, chart, distinct, f, float_option, int_option, need, numeric, result, stat, table,
                   test_row, tests_table)


def _ig(rng, shape, scale):
    """Draw from an inverse gamma with density proportional to x^(-shape-1) exp(-scale / x)."""
    return scale / rng.gamma(shape, 1.0)


def _level(spec, default):
    lv = float(spec.get("level") or default)
    if not 0.5 <= lv < 1:
        raise OESError("The credible level must be between 0.5 and 1.")
    return lv


# =================================================================================================================
# 1. Bayesian IV with a flat prior on the concentration parameter (Giannone, Lenza and Primiceri 2026)
# =================================================================================================================
def _biv_gibbs(M, k, T, ndraw, burn, rng, flat_mu2=True):
    """Gibbs sampler of Appendix B of ECB WP 3189 for y = x b + d v + e, x = Z pi + v (controls partialled out).

    M holds the sufficient moments: ZZ, Zx, Zy, xx, xy, yy. flat_mu2=True is the proposed prior (flat prior on the
    concentration parameter mu2 = pi'Z'Z pi / s2v, i.e. p(pi | s2v) ~ mu2^(-(k-2)/2) s2v^(-k/2)); flat_mu2=False is the
    "naive" flat prior on pi. For k > 2 the proposed prior is drawn hierarchically through gamma2; for k <= 2 with a
    Metropolis step whose proposal is the flat-prior conditional."""
    ZZ, Zx, Zy, xx, xy, yy = M["ZZ"], M["Zx"], M["Zy"], M["xx"], M["xy"], M["yy"]
    L0 = np.linalg.cholesky(ZZ)
    pi = np.linalg.solve(ZZ, Zx)
    s2v = max((xx - pi @ Zx) / max(T - k, 1), 1e-12)
    g2 = float(pi @ ZZ @ pi) / s2v / max(k - 2, 1) if k > 2 else None
    hier = flat_mu2 and k > 2
    out = np.empty((ndraw, 4))
    acc = 0
    for it in range(burn + ndraw):
        # (i) beta, delta, s2e given pi: regress y on W = [x, v], v = x - Z pi
        q = pi @ ZZ @ pi
        vv, vx, vy = xx - 2 * pi @ Zx + q, xx - pi @ Zx, xy - pi @ Zy
        WW = np.array([[xx, vx], [vx, vv]])
        Wy = np.array([xy, vy])
        WWi = np.linalg.inv(WW)
        xi = WWi @ Wy
        S = max(yy - xi @ Wy, 1e-12)
        s2e = _ig(rng, (T - 2) / 2, S / 2)
        w_, V_ = np.linalg.eigh((WWi + WWi.T) / 2 * s2e)
        b, d = xi + V_ @ (np.sqrt(np.maximum(w_, 0)) * rng.standard_normal(2))
        # (ii) s2v given pi (and gamma2)
        if hier:
            s2v = _ig(rng, (T + k - 2) / 2, (vv + q / g2) / 2)
        else:
            s2v = _ig(rng, T / 2, vv / 2)
        # (iii) pi given the rest: x = Z pi + v and y - x (b + d) = -d Z pi + e
        Zyt = Zy - (b + d) * Zx
        prec = 1 / s2v + d * d / s2e + (1 / (g2 * s2v) if hier else 0.0)
        mean = np.linalg.solve(ZZ, Zx / s2v - d * Zyt / s2e) / prec
        prop = mean + np.linalg.solve(L0.T, rng.standard_normal(k)) / np.sqrt(prec)
        if hier or not flat_mu2 or k == 2:
            pi = prop
            acc += 1
        else:                                     # k == 1: accept with prob min(1, |pi*| / |pi|), i.e. (mu2*/mu2)^(1/2)
            qn = float(prop @ ZZ @ prop)
            if np.log(rng.uniform()) < -(k - 2) / 2 * (np.log(qn) - np.log(q)):
                pi = prop
                acc += 1
        q = float(pi @ ZZ @ pi)
        # (iv) gamma2 given pi, s2v
        if hier:
            g2 = _ig(rng, (k - 2) / 2, q / (2 * s2v))
        if it >= burn:
            out[it - burn] = [b, d, q / s2v, s2v]
    return out, acc / (burn + ndraw)


def _biv_prep(df, spec):
    from .causal_extra import _partial
    y = need(spec, "outcome", "outcome")
    x = need(spec, "treat", "endogenous regressor")
    zs = as_list(need(spec, "instruments", "instrument(s)"))
    cs = as_list(spec.get("controls") or [])
    distinct([y, x], zs, cs)
    miss = [c for c in [y, x] + zs + cs if c not in df.columns]
    if miss:
        raise OESError("Column(s) not found in the data: " + ", ".join(miss))
    d = numeric(df, [y, x] + zs + cs)
    n, k = len(d), len(zs)
    if n < 3 * (k + len(cs) + 3):
        raise OESError("Too few observations for this number of instruments and controls.")
    C = np.column_stack([np.ones((n, 1))] + ([d[cs].to_numpy(float)] if cs else []))
    Y = _partial(d[[y, x]].to_numpy(float), C)
    Z = _partial(d[zs].to_numpy(float), C)
    if np.linalg.matrix_rank(Z) < k:
        raise OESError("The instruments are collinear (after partialling out the controls).")
    T = n - C.shape[1]
    return y, x, zs, cs, n, k, T, Y[:, 0], Y[:, 1], Z, C


def bayes_iv(df, spec):
    from .causal_extra import _clr_p, _sqrtm_inv, _wiv_parts
    y, x, zs, cs, n, k, T, yv, xv, Z, C = _biv_prep(df, spec)
    ndraw = int_option(spec, "draws", 10000, 500, 200000, "Posterior draws")
    burn = int_option(spec, "burn", 2000, 0, 50000, "Burn-in draws")
    seed = int_option(spec, "seed", 0, 0, 10 ** 6, "Random seed")
    level = _level(spec, 0.95)
    M = dict(ZZ=Z.T @ Z, Zx=Z.T @ xv, Zy=Z.T @ yv, xx=float(xv @ xv), xy=float(xv @ yv), yy=float(yv @ yv))
    D, acc = _biv_gibbs(M, k, T, ndraw, burn, np.random.default_rng(seed), flat_mu2=True)
    Dn = _biv_gibbs(M, k, T, ndraw, burn, np.random.default_rng(seed + 1), flat_mu2=False)[0] if k >= 3 else None
    a = (1 - level) / 2
    pct = int(round(level * 100))

    def summ(v):
        lo, med, hi = np.quantile(v, [a, 0.5, 1 - a])
        return float(v.mean()), float(med), float(v.std(ddof=1)), float(lo), float(hi), float((v > 0).mean())

    sb = summ(D[:, 0])
    sn = summ(Dn[:, 0]) if Dn is not None else None
    if sn:
        naive_row = ["Bayesian IV, flat prior on the first-stage coefficients (naive)", f(sn[1], 4), f(sn[2], 4), f"[{sn[3]:.3f}, {sn[4]:.3f}]", f(sn[5], 3)]
    elif k == 2:
        naive_row = ["Bayesian IV, flat prior on the first-stage coefficients (naive)", "same as above", "", "with two instruments the two priors coincide", ""]
    else:
        naive_row = ["Bayesian IV, flat prior on the first-stage coefficients (naive)", "not reported", "", "with one instrument a flat prior on pi gives an improper posterior", ""]
    # frequentist benchmarks: 2SLS, LIML and the weak-instrument-robust AR and CLR sets
    ZZ = M["ZZ"]
    PZ = Z @ np.linalg.solve(ZZ, Z.T)
    xh = PZ @ xv
    b2 = float(xh @ yv / (xh @ xv))
    u2 = yv - b2 * xv
    se2 = float(np.sqrt(float(u2 @ u2) / (T - 1) / float(xh @ xv)))
    Wm = np.column_stack([yv, xv])
    A = Wm.T @ Wm
    B = Wm.T @ (Wm - PZ @ Wm)
    kap = float(np.min(np.real(np.linalg.eigvals(np.linalg.solve(B, A)))))
    Mk = np.eye(len(yv)) - kap * (np.eye(len(yv)) - PZ)
    bl = float(xv @ Mk @ yv / (xv @ Mk @ xv))
    ul = yv - bl * xv
    sel = float(np.sqrt(float(ul @ ul) / (T - 1) / float(xv @ Mk @ xv)))
    Pi = np.linalg.solve(ZZ, Z.T @ Wm)
    E = Wm - Z @ Pi
    Om = E.T @ E / (T - k)
    ZZh = _sqrtm_inv(ZZ)
    Num = ZZh @ Z.T @ Wm
    fs = xv - Z @ Pi[:, 1]
    Ffs = float((Pi[:, 1] @ ZZ @ Pi[:, 1]) / k / (float(fs @ fs) / (T - k)))
    half = max(40 * se2, 5 * abs(b2), 1.0, 3 * (sb[4] - sb[3]))
    grid = np.linspace(min(b2 - half, sb[3] - half / 4), max(b2 + half, sb[4] + half / 4), 1201)
    Sd = np.random.default_rng(seed).standard_normal((1000, k))
    ar, clr = np.empty(len(grid)), np.empty(len(grid))
    for i, b0 in enumerate(grid):
        S_, T_ = _wiv_parts(None, None, Z, b0, Om, ZZh, Num)
        ar[i] = stats.chi2.sf(float(S_ @ S_), k)
        clr[i] = _clr_p(S_, T_, Sd) if k > 1 else stats.chi2.sf(float((S_ @ T_) ** 2 / (T_ @ T_)), 1)

    def cset(p):
        ok = p > 1 - level
        if ok.all():
            return "unbounded (the whole grid)"
        if not ok.any():
            return "empty"
        idx = np.where(ok)[0]
        segs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
        return " U ".join("[" + ("-inf" if s[0] == 0 else f"{grid[s[0]]:.3f}") + ", " + ("inf" if s[-1] == len(grid) - 1 else f"{grid[s[-1]]:.3f}") + "]" for s in segs)

    zc = stats.norm.ppf(0.5 + level / 2)
    est = table(f"Effect of {x} on {y}: Bayesian IV and frequentist benchmarks",
                ["Method", "Estimate", "Std. err. / posterior s.d.", f"{pct}% interval", "P(effect > 0)"],
                [["Bayesian IV, flat prior on instrument strength (Giannone-Lenza-Primiceri)", f(sb[1], 4), f(sb[2], 4), f"[{sb[3]:.3f}, {sb[4]:.3f}]", f(sb[5], 3)],
                 naive_row,
                 ["2SLS (Wald interval)", f(b2, 4), f(se2, 4), f"[{b2 - zc * se2:.3f}, {b2 + zc * se2:.3f}]", ""],
                 ["LIML (Wald interval)", f(bl, 4), f(sel, 4), f"[{bl - zc * sel:.3f}, {bl + zc * sel:.3f}]", ""],
                 ["Anderson-Rubin confidence set", "", "", cset(ar), ""],
                 ["Conditional likelihood ratio set (Moreira)" if k > 1 else "Conditional likelihood ratio set (= LM with one instrument)", "", "", cset(clr), ""]],
                "Bayesian rows: posterior median, posterior standard deviation and the equal-tailed credible interval. A flat prior on the first-stage "
                "coefficients puts most prior mass on strong instruments when there are many of them, so its interval tracks 2SLS; a flat prior on the "
                "concentration parameter does not, and its interval widens when the instruments are weak (WP 3189, Proposition 1).")
    mu = D[:, 2]
    qm = np.quantile(mu, [a, 0.5, 1 - a])
    rows_s = [["First-stage F (2SLS)", f(Ffs, 2)], ["Number of instruments (k)", k],
              ["Concentration parameter mu2, posterior median (flat prior on mu2)", f(qm[1], 3)],
              [f"  {pct}% credible interval", f"[{qm[0]:.3f}, {qm[2]:.3f}]"],
              ["mu2 / k, posterior median (comparable with the first-stage F)", f(qm[1] / k, 3)],
              ["Concentration parameter mu2, posterior median (flat prior on pi)", f(float(np.median(Dn[:, 2])), 3) if Dn is not None else "as above" if k == 2 else "not defined (improper posterior)"],
              ["Prior on mu2 implied by a flat prior on pi", f"gamma2 x chi-squared({k}): mass shifts to strong instruments as k grows"]]
    if k <= 2:
        rows_s.append(["Metropolis acceptance rate for pi", f(acc, 3) if k == 1 else "1 (k = 2: the proposed prior is flat in pi)"])
    st = table("Instrument strength", ["Item", "Value"], rows_s,
               "mu2 = pi'Z'Z pi / s2_v (the concentration parameter). With k = 2 the proposed prior is flat in pi; with k = 1 it moves mass away from zero; with k > 2 it shrinks pi toward zero.")
    from .diagnostics import mcmc_table
    mc = mcmc_table(np.column_stack([D[:, 0], D[:, 1], mu]), [f"beta ({x})", "delta (endogeneity)", "mu2"],
                    "MCMC convergence diagnostics (flat prior on instrument strength)")
    ex = tests_table([test_row("Endogeneity (delta = 0): posterior mean of delta", float(D[:, 1].mean()), float(min((D[:, 1] > 0).mean(), (D[:, 1] < 0).mean()) * 2),
                               "delta links the first-stage shock to the outcome; the second column is the two-sided posterior tail probability 2 min(P(delta > 0), P(delta < 0))")],
                     "Endogeneity of the regressor")
    # charts: posterior densities of beta under the two priors, and the trace
    lo_, hi_ = np.quantile(D[:, 0] if Dn is None else np.concatenate([D[:, 0], Dn[:, 0]]), [0.005, 0.995])
    edges = np.linspace(lo_, hi_, 41)
    ser = [("flat prior on instrument strength", np.histogram(D[:, 0], edges, density=True)[0])]
    if Dn is not None:
        ser.append(("flat prior on pi (naive)", np.histogram(Dn[:, 0], edges, density=True)[0]))
    mids = (edges[:-1] + edges[1:]) / 2
    step = max(1, ndraw // 400)
    charts = [chart(f"Posterior of the effect of {x} on {y}", list(mids), ser, f"coefficient on {x}", "density"),
              chart("Trace of the posterior draws (flat prior on instrument strength)", list(range(0, ndraw, step)), [("beta", D[::step, 0])], "draw", "beta")]
    summary = [stat("Observations", n), stat("Instruments", k), stat("Posterior median of beta", sb[1], 4),
               stat(f"{pct}% credible interval, lower", sb[3], 4), stat(f"{pct}% credible interval, upper", sb[4], 4),
               stat("2SLS estimate", b2, 4), stat("First-stage F", Ffs, 2), stat("Posterior median of mu2 / k", float(qm[1] / k), 3)]
    notes = [f"Model: {y} = {x} beta + delta v + e and {x} = Z pi + v, with the {len(cs)} control(s) and a constant partialled out (flat priors on their coefficients). "
             "Flat priors on beta, delta and the variances; the prior on pi is flat in the concentration parameter (Giannone, Lenza and Primiceri, ECB WP 3189, 2026).",
             f"Gibbs sampler of the paper's Appendix B ({'hierarchical gamma2 step' if k > 2 else 'Metropolis-within-Gibbs for pi'}), {ndraw} draws after {burn} burn-in.",
             "Errors are homoskedastic and serially uncorrelated in this model; with time-series data, check the residual diagnostics in the chain below."]
    return result("bayes_iv", f"Bayesian IV: effect of {x} on {y}", n, summary, [est, st, ex, mc], charts, notes)


# =================================================================================================================
# 2. Threshold VAR with a contemporaneous, endogenous threshold: copula control function
#    (Christopoulos, McAdam and Tzavalis 2026)
# =================================================================================================================
def _pit(z):
    """Gaussian scores of the within-regime empirical CDF: Phi^-1(rank / (m + 1)), which keeps the scores away from
    0 and 1 (the role of the paper's winsorisation)."""
    r = stats.rankdata(z, method="average")
    return stats.norm.ppf(r / (len(z) + 1))


def _ctrl(z, kind):
    if kind == "none":
        return np.empty((len(z), 0))
    s = _pit(z)
    return s[:, None] if kind == "gaussian" else np.column_stack([s, s ** 2 - 1])


def _tvar_design(X, z, grid, minobs, kind):
    """For each candidate threshold: regime masks and regressors [X, copula control] per regime, with their
    pseudo-inverses (reused by the bootstrap, which keeps the regressors fixed)."""
    out = []
    for dl in grid:
        lo = z <= dl
        if lo.sum() < minobs or (~lo).sum() < minobs:
            continue
        parts = []
        for m in (lo, ~lo):
            R = np.column_stack([X[m], _ctrl(z[m], kind)])
            parts.append((m, R, np.linalg.pinv(R)))
        out.append((float(dl), parts))
    return out


def _tvar_fit_grid(Y, design):
    rss, ld = [], []
    T, n = Y.shape
    for dl, parts in design:
        S = np.zeros((n, n))
        for m, R, Ri in parts:
            E = Y[m] - R @ (Ri @ Y[m])
            S += E.T @ E
        rss.append(float(np.trace(S)))
        ld.append(float(np.linalg.slogdet(S / T)[1]))
    return np.array(rss), np.array(ld)


def _ma(A_lags, n, p, h):
    Phi = [A_lags[l * n:(l + 1) * n].T for l in range(p)]
    M = [np.eye(n)]
    for s in range(1, h + 1):
        M.append(sum(Phi[l] @ M[s - 1 - l] for l in range(min(p, s))))
    return np.array(M)


def _blocks(rng, T, L):
    """Moving-block bootstrap indices of length T with block length L."""
    starts = rng.integers(0, T - L + 1, size=int(np.ceil(T / L)))
    return np.concatenate([np.arange(s, s + L) for s in starts])[:T]


def tvar_copula(df, spec):
    from .timeseries import _series_frame
    names = as_list(need(spec, "vars", "variables (at least two)"))
    if len(names) < 2:
        raise OESError("A VAR needs at least two variables.")
    zname = need(spec, "threshold_var", "threshold variable")
    distinct(names)
    if zname in names:
        raise OESError("The threshold variable must not be one of the VAR variables: its current value is what the copula control transforms, so inside the VAR "
                       "it would fit its own equation mechanically. Use a separate indicator (in the paper, expected inflation; for example unemployment or a survey).")
    cols = names + [zname]
    d, labels = _series_frame(df, spec, cols)
    Yall = d[names].to_numpy(float)
    zall = d[zname].to_numpy(float)
    n = len(names)
    kind = str(spec.get("control") or "gaussian").lower()
    if kind not in ("gaussian", "hermite", "none"):
        raise OESError("The control function must be gaussian, hermite or none.")
    trim = float_option(spec, "trim", 0.10, "Trimming share")
    if not 0.05 <= trim <= 0.3:
        raise OESError("The trimming share must be between 0.05 and 0.3.")
    ngrid = int_option(spec, "grid", 60, 10, 300, "Threshold grid points")
    nboot = int_option(spec, "boot", 199, 49, 5000, "Bootstrap replications")
    h = int_option(spec, "horizon", 20, 1, 60, "IRF horizon")
    level = _level(spec, 0.90)
    seed = int_option(spec, "seed", 0, 0, 10 ** 6, "Random seed")
    maxlag = int_option(spec, "maxlag", 4, 1, 12, "Maximum lag for AIC")
    from .bayes import lagmat
    if str(spec.get("lags") or "").strip():
        p = int_option(spec, "lags", 1, 1, 12, "Lags")
    else:                                  # AIC on the linear VAR, common sample
        best = None
        for pp in range(1, maxlag + 1):
            Yt, X = lagmat(Yall[maxlag - pp:], pp)
            E = Yt - X @ np.linalg.lstsq(X, Yt, rcond=None)[0]
            aic = np.linalg.slogdet(E.T @ E / len(Yt))[1] + 2 * X.shape[1] * n / len(Yt)
            if best is None or aic < best[0]:
                best = (aic, pp)
        p = best[1]
    Y, X = lagmat(Yall, p)
    z = zall[p:]
    lab = labels[p:]
    T = len(Y)
    m_ctrl = {"none": 0, "gaussian": 1, "hermite": 2}[kind]
    minobs = int(max(np.ceil(trim * T), X.shape[1] + m_ctrl + n + 2))
    grid = np.unique(np.quantile(z, np.linspace(trim, 1 - trim, ngrid)))
    des = _tvar_design(X, z, grid, minobs, kind)
    if len(des) < 3:
        raise OESError("Too few threshold values leave enough observations in both regimes; lower the trimming share or the lag order, or use a longer sample.")
    rss, ld = _tvar_fit_grid(Y, des)
    j = int(np.argmin(rss))
    dhat = des[j][0]
    desX = _tvar_design(X, z, grid, minobs, "none") if kind != "none" else des
    rssX, ldX = _tvar_fit_grid(Y, desX)
    dX = desX[int(np.argmin(rssX))][0]
    # final estimates at the threshold
    regs = []
    cnames = ["const"] + [f"L{l}.{v}" for l in range(1, p + 1) for v in names] + (["copula control"] if m_ctrl >= 1 else []) + (["Hermite term"] if m_ctrl == 2 else [])
    S_thr = np.zeros((n, n))
    fitted = np.zeros_like(Y)
    for m, R, Ri in des[j][1]:
        B = Ri @ Y[m]
        E = Y[m] - R @ B
        S_thr += E.T @ E
        fitted[m] = R @ B
        regs.append(dict(m=m, R=R, B=B, E=E))
    resid_thr = Y - fitted
    # linear VAR (with the copula control over the whole sample) for the linearity test
    Rl = np.column_stack([X, _ctrl(z, kind)])
    Bl = np.linalg.lstsq(Rl, Y, rcond=None)[0]
    El = Y - Rl @ Bl
    ld_lin = float(np.linalg.slogdet(El.T @ El / T)[1])
    LR = T * (ld_lin - ld[j])
    L = int(spec.get("block") or max(2, round(T ** (1 / 3))))
    if not 1 <= L <= T // 4:
        raise OESError("The block length must be between 1 and a quarter of the sample.")
    rng = np.random.default_rng(seed)
    Rli = np.linalg.pinv(Rl)
    LRb, LRd = np.empty(nboot), np.empty(nboot)
    Ib = []
    jj = j
    for b in range(nboot):
        idx = _blocks(rng, T, L)
        ys = Rl @ Bl + El[idx]                                 # null: linear VAR, regressors fixed (Hansen 1996)
        r_, l_ = _tvar_fit_grid(ys, des)
        e_ = ys - Rl @ (Rli @ ys)
        LRb[b] = T * (float(np.linalg.slogdet(e_.T @ e_ / T)[1]) - l_[int(np.argmin(r_))])
        ys = fitted + resid_thr[idx]                           # threshold model at the estimate: threshold set and IRF bands
        r_, l_ = _tvar_fit_grid(ys, des)
        LRd[b] = T * (l_[jj] - l_[int(np.argmin(r_))])
        if b < 300:
            irr = []
            for m, R, Ri in des[jj][1]:
                Bb = Ri @ ys[m]
                U = ys[m] - X[m] @ Bb[:X.shape[1]]
                P = np.linalg.cholesky(U.T @ U / m.sum() + 1e-12 * np.eye(n))
                irr.append(_ma(Bb[1:1 + n * p], n, p, h) @ P)
            Ib.append(irr)
    p_lin = float((np.sum(LRb >= LR) + 1) / (nboot + 1))
    c_a = float(np.quantile(LRd, level))
    prof = T * (ld - ld[j])
    inset = [des[i][0] for i in range(len(des)) if prof[i] <= c_a]
    # exogeneity (Wald on the copula-control coefficients, given the threshold)
    rows_t = [test_row("Linearity: threshold VAR against a linear VAR (likelihood ratio)", float(LR), p_lin,
                       f"bootstrap p-value, {nboot} moving-block draws (block length {L}) with the regressors held fixed; the threshold is not identified under the null, so chi-squared p-values do not apply")]
    W_all, df_all = 0.0, 0
    if m_ctrl:
        for nm, rg in zip(("low", "high"), regs):
            R, B, E = rg["R"], rg["B"], rg["E"]
            ni, c = R.shape
            Sig = E.T @ E / (ni - c)
            V = np.linalg.pinv(R.T @ R)[-m_ctrl:, -m_ctrl:]
            Lm = B[-m_ctrl:]
            W = float(np.trace(np.linalg.solve(Sig, Lm.T @ np.linalg.solve(V, Lm))))
            W_all += W
            df_all += m_ctrl * n
            rows_t.append(test_row(f"Exogeneity of the threshold variable, {nm} regime (copula coefficients = 0)", W, float(stats.chi2.sf(W, m_ctrl * n)),
                                   f"Wald, chi-squared({m_ctrl * n}), conditional on the estimated threshold", dist="chi2", df=m_ctrl * n))
        rows_t.append(test_row("Exogeneity of the threshold variable, both regimes", W_all, float(stats.chi2.sf(W_all, df_all)),
                               f"Wald, chi-squared({df_all}); a rejection means the usual threshold VAR (which ignores the control) is biased", dist="chi2", df=df_all))
    ins_idx = [i for i in range(len(des)) if prof[i] <= c_a]
    ci_txt = (f"[{min(inset):.4g}, {max(inset):.4g}]" + ("" if ins_idx[-1] - ins_idx[0] + 1 == len(ins_idx) else " (not connected)")) if inset else "only the estimate"
    hi_share = float((z > dhat).mean())
    k_par = sum(R.shape[1] for R in [rg["R"] for rg in regs]) * n
    aic = float(np.linalg.slogdet(S_thr / T)[1] + 2 * k_par / T)
    thr_rows = [["Threshold (copula-corrected)", f(dhat, 4)], [f"{int(round(level * 100))}% bootstrap confidence set", ci_txt],
                ["Threshold ignoring endogeneity (standard least squares)", f(dX, 4) if kind != "none" else "same (no control)"],
                ["Observations: low regime", int((z <= dhat).sum())], ["Observations: high regime", int((z > dhat).sum())],
                ["High-regime share", f(hi_share, 3)], ["VAR lags", p], ["Control function", {"gaussian": "Gaussian copula", "hermite": "Gaussian copula + 2nd Hermite term", "none": "none (exogenous threshold)"}[kind]],
                ["Akaike information criterion (log det form)", f(aic, 4)]]
    tabs = [table(f"Threshold and regimes ({zname}, contemporaneous)", ["Item", "Value"], thr_rows,
                  f"Regime is high when {zname}(t) > threshold. The threshold minimises the total residual sum of squares over a grid between the {trim:.0%} and {1 - trim:.0%} quantiles; "
                  "in each regime the copula control Phi^-1(F(z)) of the threshold variable enters as an extra regressor (ECB WP 3263)."),
            tests_table(rows_t, "Tests")]
    for nm, rg in zip(("Low", "High"), regs):
        R, B, E = rg["R"], rg["B"], rg["E"]
        ni, c = R.shape
        XtXi = np.linalg.pinv(R.T @ R)
        rows = []
        for e_i, v in enumerate(names):
            s2 = float(E[:, e_i] @ E[:, e_i]) / (ni - c)
            se = np.sqrt(np.maximum(np.diag(XtXi) * s2, 0))
            for r_i, cn in enumerate(cnames):
                tt = B[r_i, e_i] / se[r_i] if se[r_i] > 0 else np.nan
                rows.append([v, cn, f(B[r_i, e_i], 4), f(se[r_i], 4), f(tt, 3), f(2 * stats.t.sf(abs(tt), ni - c), 4)])
        tabs.append(table(f"{nm} regime: coefficients ({ni} observations)", ["Equation", "Regressor", "Coef.", "Std. err.", "t", "p-value"], rows,
                          "Least-squares standard errors given the threshold (the threshold estimate converges fast enough to be treated as known)."))
    # impulse responses
    I = []
    for rg in regs:
        U = Y[rg["m"]] - X[rg["m"]] @ rg["B"][:X.shape[1]]
        P = np.linalg.cholesky(U.T @ U / rg["m"].sum())
        I.append(_ma(rg["B"][1:1 + n * p], n, p, h) @ P)
    Ib = np.array(Ib)                                      # draws x 2 x (h+1) x n x n
    rows_i = []
    for sj in range(n):
        for ri in range(n):
            lo_i, hi_i = I[0][:, ri, sj], I[1][:, ri, sj]
            pk = lambda v: v[int(np.argmax(np.abs(v)))]
            rows_i.append([names[ri], names[sj], f(lo_i[0], 4), f(hi_i[0], 4), f(pk(lo_i), 4), f(pk(hi_i), 4)])
    tabs.append(table("Impulse responses by regime (Cholesky, in the order the variables are listed)", ["Response", "Shock", "Impact, low", "Impact, high", "Peak, low", "Peak, high"], rows_i,
                      "One-standard-deviation shocks from each regime's own innovation covariance (the copula term is part of the innovation). "
                      "Regime-specific responses assume the economy stays in that regime over the horizon."))
    charts = [chart("Fit across candidate thresholds", [f(des[i][0], 4) for i in range(len(des))],
                    [("copula-corrected", prof)] + ([("ignoring endogeneity", T * (ldX - ldX.min()))] if kind != "none" else []), zname,
                    "T x (log det S(threshold) - minimum)"),
              chart(f"{zname} and the threshold", lab, [(zname, z), ("threshold", [dhat] * T)])]
    for sj in range(n):
        for ri in range(n):
            if len(charts) >= 11:
                break
            band = None
            if len(Ib):
                band = (np.percentile(Ib[:, 1, :, ri, sj], 16, axis=0), np.percentile(Ib[:, 1, :, ri, sj], 84, axis=0))
            charts.append(chart(f"Response of {names[ri]} to a shock in {names[sj]}", list(range(h + 1)),
                                [("low regime", I[0][:, ri, sj]), ("high regime", I[1][:, ri, sj])], "horizon", names[ri], band=band))
    summary = [stat("Observations", T), stat("VAR lags", p), stat("Threshold", dhat, 4), stat("Threshold ignoring endogeneity", dX, 4),
               stat("High-regime share", hi_share, 3), stat("Linearity test p-value (bootstrap)", p_lin, 4)]
    if m_ctrl:
        summary.append(stat("Exogeneity test p-value", float(stats.chi2.sf(W_all, df_all)), 4))
    notes = [f"Two-regime threshold VAR({p}) with the regime set by the current value of {zname}, which may react to the same shocks as the VAR. "
             "Its endogeneity is handled with a Gaussian-copula control function: Phi^-1 of the regime-truncated empirical CDF of the threshold variable enters each regime "
             "(Christopoulos, McAdam and Tzavalis, ECB WP 3263, 2026).",
             "The threshold confidence set inverts the likelihood-ratio profile with a bootstrap critical value; IRF bands (high regime, 16th to 84th percentiles) come from the same "
             "fixed-regressor moving-block bootstrap. The paper's own application identifies the monetary shock with an external instrument; here the responses are recursive (Cholesky)."]
    return result("tvar_copula", f"Threshold VAR with an endogenous threshold ({zname})", T, summary, tabs, charts, notes)


# =================================================================================================================
# 3. Bayesian synthetic control: spike-and-slab regression of the treated unit on the donors
#    (Zorell and Zwick 2026, following Brodersen et al. 2015)
# =================================================================================================================
class _SpikeSlab:
    """Collapsed Gibbs sampler for y = a + X b + e with inclusion indicators phi_j ~ Bernoulli(w), a Zellner g-prior on
    the included coefficients, b_phi | s2 ~ N(0, s2 g (X_phi'X_phi)^-1), and 1/s2 ~ Gamma(nu/2, ss/2) with
    ss = nu (1 - R2) s2_y (the prior R-squared). The intercept has a flat prior and is integrated out by centring."""

    def __init__(self, y, X, g, w, r2, nu, max_size):
        self.T = len(y)
        self.ym, self.xm = y.mean(), X.mean(0)
        self.yc, self.Xc = y - self.ym, X - self.xm
        self.G = self.Xc.T @ self.Xc
        self.c = self.Xc.T @ self.yc
        self.yy = float(self.yc @ self.yc)
        self.g, self.nu = g, nu
        self.ss = nu * (1 - r2) * float(np.var(y, ddof=1))
        self.lw = np.log(w / (1 - w))
        self.max_size = max_size
        self.J = X.shape[1]

    def _fit(self, idx):
        if len(idx) == 0:
            return 0.0, None
        Gi = self.G[np.ix_(idx, idx)]
        try:
            L = np.linalg.cholesky(Gi)
        except np.linalg.LinAlgError:
            return None, None
        v = np.linalg.solve(L, self.c[idx])
        return float(v @ v), L

    def logm(self, idx):
        q = len(idx)
        if q > self.max_size:
            return -np.inf
        r, _ = self._fit(idx)
        if r is None:
            return -np.inf
        s = self.ss + self.yy - self.g / (1 + self.g) * r
        return -q / 2 * np.log1p(self.g) - (self.T - 1 + self.nu) / 2 * np.log(s) + q * self.lw

    def run(self, ndraw, burn, rng, Xall):
        J = self.J
        cor = np.abs(self.c) / np.sqrt(np.maximum(np.diag(self.G), 1e-300) * max(self.yy, 1e-300))
        gam = np.zeros(J, bool)
        gam[int(np.argmax(cor))] = True
        cur = self.logm(np.where(gam)[0])
        B = np.zeros((ndraw, J))
        CF = np.empty((ndraw, Xall.shape[0]))
        S2 = np.empty(ndraw)
        Q = np.empty(ndraw)
        cfac = self.g / (1 + self.g)
        for it in range(burn + ndraw):
            for j in rng.permutation(J):
                gam[j] = ~gam[j]
                alt = self.logm(np.where(gam)[0])
                # P(flip) = exp(alt) / (exp(alt) + exp(cur))
                if np.log(rng.uniform()) < alt - np.logaddexp(alt, cur):
                    cur = alt
                else:
                    gam[j] = ~gam[j]
            if it < burn:
                continue
            k = it - burn
            idx = np.where(gam)[0]
            r, L = self._fit(idx)
            s = self.ss + self.yy - cfac * r
            s2 = 1 / rng.gamma((self.T - 1 + self.nu) / 2, 2 / s)
            b = np.zeros(J)
            if len(idx):
                bh = np.linalg.solve(L.T, np.linalg.solve(L, self.c[idx]))
                b[idx] = cfac * bh + np.sqrt(s2 * cfac) * np.linalg.solve(L.T, rng.standard_normal(len(idx)))
            a = self.ym - self.xm @ b + np.sqrt(s2 / self.T) * rng.standard_normal()
            B[k], S2[k], Q[k] = b, s2, len(idx)
            CF[k] = a + Xall @ b + np.sqrt(s2) * rng.standard_normal(Xall.shape[0])
        return B, CF, S2, Q


def bayes_scm(df, spec):
    from . import _causal_core as C
    from .causal import _panel
    P, G, switch_off, treated = _panel(df, spec)
    d = P["d"]
    y = P["y"]
    W = d.pivot(index="_u", columns="_ti", values=y)
    never = [u for u in G.index if not np.isfinite(G[u])]
    if len(never) < 3:
        raise OESError("Bayesian synthetic control needs at least 3 never-treated donor units.")
    want = as_list(spec.get("treated_unit") or [])
    if want:
        bad = [u for u in want if str(u) not in treated]
        if bad:
            raise OESError("Not a treated unit: " + ", ".join(map(str, bad)))
        treated = [str(u) for u in want]
    if W.loc[never + treated].isna().any().any():
        raise OESError("The panel must be balanced (no missing outcome) for the treated and donor units.")
    r2 = float_option(spec, "prior_r2", 0.85, "Prior R-squared")
    if not 0 < r2 < 1:
        raise OESError("The prior R-squared must be between 0 and 1.")
    nu = float_option(spec, "prior_df", 10.0, "Prior sample size for the noise variance")
    w = float_option(spec, "incl_prob", 0.5, "Prior inclusion probability")
    if not 0 < w < 1:
        raise OESError("The prior inclusion probability must be between 0 and 1.")
    ndraw = int_option(spec, "draws", 3000, 300, 50000, "Posterior draws")
    burn = int_option(spec, "burn", 500, 0, 20000, "Burn-in sweeps")
    seed = int_option(spec, "seed", 0, 0, 10 ** 6, "Random seed")
    level = _level(spec, 0.90)
    do_pl = str(spec.get("placebos") or "yes").lower() not in ("no", "0", "false", "none")
    a = (1 - level) / 2
    pct = int(round(level * 100))
    labs = P["labels"]
    Y0 = W.loc[never].to_numpy(float).T                           # T x J
    tabs, charts, summary = [], [], []
    rng = np.random.default_rng(seed)
    first = None
    for u in treated[:5]:
        g0 = int(G[u])
        T0 = g0
        if T0 < 5:
            raise OESError(f"{u}: at least 5 pre-treatment periods are needed.")
        y1 = W.loc[u].to_numpy(float)
        gpar = float(spec.get("g") or T0)
        max_size = int(max(1, min(len(never), T0 - 3)))
        m = _SpikeSlab(y1[:T0], Y0[:T0], gpar, w, r2, nu, max_size)
        B, CF, S2, Q = m.run(ndraw, burn, rng, Y0)
        eff = y1[None, :] - CF
        post = np.arange(T0, len(y1))
        cf_m = CF.mean(0)
        rows = []
        for t in post:
            e = eff[:, t]
            lo, hi = np.quantile(e, [a, 1 - a])
            rows.append([labs[t], f(y1[t], 4), f(cf_m[t], 4), f(e.mean(), 4), f"[{lo:.4g}, {hi:.4g}]", f((e > 0).mean(), 3)])
        avg = eff[:, post].mean(1)
        lo, hi = np.quantile(avg, [a, 1 - a])
        rows.append(["Average, post-treatment", f(y1[post].mean(), 4), f(cf_m[post].mean(), 4), f(avg.mean(), 4), f"[{lo:.4g}, {hi:.4g}]", f((avg > 0).mean(), 3)])
        tabs.append(table(f"{u}: effect of the treatment on {y} (Bayesian synthetic control)", ["Period", "Actual", "Counterfactual (posterior mean)", "Effect", f"{pct}% credible interval", "P(effect > 0)"], rows,
                          "The counterfactual projects the pre-treatment regression of the treated unit on the donors forward; intervals are posterior predictive, so they include the regression's noise."))
        incl = (B != 0).mean(0)
        order = np.argsort(-incl)[:12]
        bc = np.array([B[B[:, j] != 0, j].mean() if (B[:, j] != 0).any() else 0.0 for j in range(B.shape[1])])
        tabs.append(table(f"{u}: donors (spike-and-slab selection)", ["Donor", "Inclusion probability", "Coefficient if included (posterior mean)", "Coefficient (posterior mean)"],
                          [[never[j], f(incl[j], 3), f(bc[j], 4), f(B[:, j].mean(), 4)] for j in order],
                          f"Prior inclusion probability {w:g} for each of the {len(never)} donors; weights are not forced to be positive or to sum to one. The 12 donors with the highest inclusion probabilities are shown."))
        pre_e = y1[:T0] - cf_m[:T0]
        r2_pre = 1 - float(pre_e @ pre_e) / float(((y1[:T0] - y1[:T0].mean()) ** 2).sum())
        rmspe_pre = float(np.sqrt(np.mean(pre_e ** 2)))
        rmspe_post = float(np.sqrt(np.mean((y1[post] - cf_m[post]) ** 2)))
        wcl = C._synth_weights(y1[:T0], Y0[:T0])
        gap_cl = y1 - Y0 @ wcl
        fit_rows = [["Pre-treatment periods", T0], ["Post-treatment periods", len(post)], ["Donors", len(never)],
                    ["Pre-treatment R-squared (posterior mean counterfactual)", f(r2_pre, 4)], ["Pre-treatment RMSPE", f(rmspe_pre, 4)],
                    ["Post/pre RMSPE ratio", f(rmspe_post / rmspe_pre if rmspe_pre > 0 else np.nan, 3)],
                    ["Average number of donors included", f(Q.mean(), 2)], ["Noise standard deviation (posterior median)", f(float(np.sqrt(np.median(S2))), 4)],
                    ["Classic synthetic control: average post-treatment gap", f(gap_cl[post].mean(), 4)],
                    ["Classic synthetic control: pre-treatment RMSPE", f(float(np.sqrt(np.mean(gap_cl[:T0] ** 2))), 4)],
                    ["Prior", f"R-squared {r2:g} (worth {nu:g} observations), g = {gpar:g}, inclusion probability {w:g}"]]
        perm_p = None
        if do_pl:
            ratios = []
            prow = []
            for j in range(len(never)):
                others = [i for i in range(len(never)) if i != j]
                mj = _SpikeSlab(Y0[:T0, j], Y0[:T0, others], gpar, w, r2, nu, int(max(1, min(len(others), T0 - 3))))
                _, CFj, _, _ = mj.run(min(ndraw, 200), min(burn, 50), rng, Y0[:, others])
                cfj = CFj.mean(0)
                ej = Y0[:, j] - cfj
                pre_j = float(np.sqrt(np.mean(ej[:T0] ** 2)))
                ratios.append(float(np.sqrt(np.mean(ej[post] ** 2))) / pre_j if pre_j > 0 else np.nan)
                prow.append(float(ej[post].mean()))
            ratios = np.array(ratios)
            r_tr = rmspe_post / rmspe_pre
            perm_p = float((np.sum(ratios >= r_tr) + 1) / (np.isfinite(ratios).sum() + 1))
            tabs.append(tests_table([test_row("Placebo-in-space test (post/pre RMSPE ratio)", r_tr, perm_p,
                                              f"share of the {len(never)} donors, each treated as if it had been treated, with a ratio at least as large (treated unit included in the count)"),
                                     test_row("Placebo average effects: share at least as large in absolute value", float(avg.mean()),
                                              float((np.sum(np.abs(prow) >= abs(avg.mean())) + 1) / (len(prow) + 1)), "permutation p-value on the posterior-mean average effect")],
                                    f"{u}: placebo tests", "Each donor is run through the same model with the other donors (200 draws each); a treated unit whose post/pre ratio is unusual among the placebos has a credible effect."))
            charts.append(chart(f"{u}: placebo average effects", [never[j] for j in range(len(never))] + [u], [("average post-treatment effect", prow + [float(avg.mean())])], "unit", "effect", kind="bar"))
        tabs.append(table(f"{u}: fit and comparison", ["Item", "Value"], fit_rows))
        lo_p, hi_p = np.quantile(CF, [a, 1 - a], axis=0)
        charts.insert(0, chart(f"{u} and its Bayesian synthetic control", labs, [(u, y1), ("counterfactual (posterior mean)", cf_m), ("classic synthetic control", Y0 @ wcl)], P["time"], y, band=(lo_p, hi_p)))
        el, eh = np.quantile(eff, [a, 1 - a], axis=0)
        charts.insert(1, chart(f"Effect on {u} (actual minus counterfactual)", labs, [("effect", eff.mean(0))], P["time"], "effect", band=(el, eh)))
        if first is None:
            first = (u, avg, eff, post, perm_p, r2_pre, Q, gap_cl)
    u, avg, eff, post, perm_p, r2_pre, Q, gap_cl = first
    lo, hi = np.quantile(avg, [a, 1 - a])
    summary = [stat("Treated unit", u), stat("Donors", len(never)), stat("Average effect (posterior mean)", float(avg.mean()), 4),
               stat(f"{pct}% interval, lower", float(lo), 4), stat(f"{pct}% interval, upper", float(hi), 4), stat("P(average effect > 0)", float((avg > 0).mean()), 3),
               stat("Last-period effect", float(eff[:, post[-1]].mean()), 4), stat("Pre-treatment R-squared", r2_pre, 4)]
    if perm_p is not None:
        summary.append(stat("Placebo p-value", perm_p, 4))
    summary.append(stat("Classic synthetic control gap", float(gap_cl[post].mean()), 4))
    notes = [f"Bayesian synthetic control (Zorell and Zwick, ECB WP 3212, 2026): the treated unit's pre-treatment {y} is regressed on the donors' with an intercept; "
             "a spike-and-slab prior (Bernoulli inclusion, Zellner g-prior slab, prior R-squared for the noise) selects donors, and the weights are left unconstrained. "
             f"Collapsed Gibbs sampler (Brodersen et al. 2015 style), {ndraw} draws after {burn} burn-in sweeps.",
             "Classic synthetic control (non-negative weights that sum to one) is shown for comparison."]
    if len(treated) > 5:
        notes.append(f"{len(treated)} treated units; the first 5 are shown. Choose one with the treated-unit option.")
    return result("bayes_scm", f"Bayesian synthetic control: {y}", len(d), summary, tabs, charts, notes)
