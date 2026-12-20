"""Bayesian stochastic volatility with leverage: the mixture sampler of Omori, Chib, Shephard and Nakajima (2007).

    y_t = exp(h_t / 2) e_t,   h_{t+1} = mu + phi (h_t - mu) + eta_t,   corr(e_t, eta_t) = rho,   sd(eta_t) = sigma

The latent log variances are drawn jointly from their Gaussian full conditional under the ten-component mixture
approximation of (log e_t^2, eta_t) given the sign of y_t (the constants are those of Omori et al., as coded in the R
package stochvol). The parameters are drawn by an adaptive random-walk Metropolis step from their posterior
given the mixture indicators with h integrated out (the model is linear and Gaussian given the indicators), then h is
drawn given the parameters, as in Omori et al.; every step targets the same approximate posterior, and the reweighting step of Omori et al. that removes the approximation error is not applied. Priors follow the stochvol defaults: mu ~ N(0, 10^2), (phi + 1) / 2 ~ Beta(5, 1.5),
sigma^2 ~ Gamma(1/2, 1/2) (sigma = |N(0, 1)|), (rho + 1) / 2 ~ Beta(4, 4).
"""
import numpy as np
from scipy import linalg, stats

P = np.array([.00609, .04775, .13057, .20674, .22715, .18842, .12047, .05591, .01575, .00115])
MEAN = np.array([1.92677, 1.34744, .73504, .02266, -.85173, -1.97278, -3.46788, -5.55246, -8.68384, -14.65000])
VAR = np.array([.11265, .17788, .26768, .40611, .62699, .98583, 1.57469, 2.54498, 4.16591, 7.33342])
A = np.array([1.01418, 1.02248, 1.03403, 1.05207, 1.08153, 1.13114, 1.21754, 1.37454, 1.68327, 2.50097])
B = np.array([0.50710, 0.51124, 0.51701, 0.52604, 0.54076, 0.56557, 0.60877, 0.68728, 0.84163, 1.25049])
SD = np.sqrt(VAR)


def log_prior(th, prior):
    mu, phi, sig, rho = th
    if not (-1 < phi < 1 and sig > 0 and -1 < rho < 1):
        return -np.inf
    lp = stats.norm.logpdf(mu, prior["mu"][0], prior["mu"][1])
    lp += stats.beta.logpdf((phi + 1) / 2, *prior["phi"])
    lp += stats.gamma.logpdf(sig ** 2, 0.5, scale=2 * prior["sigma"] ** 2) + np.log(2 * sig)     # density of sigma from sigma^2 ~ s^2 chi2_1
    if prior.get("rho") is not None:
        lp += stats.beta.logpdf((rho + 1) / 2, *prior["rho"])
    return lp


def cond_loglik(th, h, y):
    """log p(h | y, theta) from the exact model (transitions of h given y_t)."""
    mu, phi, sig, rho = th
    s2 = sig ** 2 * (1 - rho ** 2)
    m = mu + phi * (h[:-1] - mu) + rho * sig * np.exp(-h[:-1] / 2) * y[:-1]
    ll = -0.5 * np.sum((h[1:] - m) ** 2) / s2 - 0.5 * (len(h) - 1) * np.log(2 * np.pi * s2)
    v0 = sig ** 2 / (1 - phi ** 2)
    ll += -0.5 * (h[0] - mu) ** 2 / v0 - 0.5 * np.log(2 * np.pi * v0)
    return ll


def cond_loglik_mix(th, h, ystar, d, s):
    """log p(h | y*, s, theta) under the mixture approximation, consistent with the draws of h."""
    mu, phi, sig, rho = th
    s2 = sig ** 2 * (1 - rho ** 2)
    m, a, b = MEAN[s[:-1]], A[s[:-1]], B[s[:-1]]
    mt = mu + phi * (h[:-1] - mu) + d[:-1] * rho * sig * np.exp(m / 2) * (a + b * (ystar[:-1] - h[:-1] - m))
    ll = -0.5 * np.sum((h[1:] - mt) ** 2) / s2 - 0.5 * (len(h) - 1) * np.log(2 * np.pi * s2)
    v0 = sig ** 2 / (1 - phi ** 2)
    ll += -0.5 * (h[0] - mu) ** 2 / v0 - 0.5 * np.log(2 * np.pi * v0)
    return ll


def to_z(th):
    mu, phi, sig, rho = th
    return np.array([mu, np.arctanh(phi), np.log(sig), np.arctanh(rho)])


def from_z(z):
    return np.array([z[0], np.tanh(z[1]), np.exp(z[2]), np.tanh(z[3])])


def log_jac(z):
    return np.log(1 - np.tanh(z[1]) ** 2) + z[2] + np.log(1 - np.tanh(z[3]) ** 2)


def draw_s(ystar, d, h, th, rng, leverage):
    mu, phi, sig, rho = th
    T = len(h)
    lw = np.log(P)[None, :] - np.log(SD)[None, :] - 0.5 * ((ystar - h)[:, None] - MEAN[None, :]) ** 2 / VAR[None, :]
    if leverage:
        s2 = sig ** 2 * (1 - rho ** 2)
        z = ((ystar - h)[:-1, None] - MEAN[None, :]) / SD[None, :]
        mt = mu + phi * (h[:-1, None] - mu) + d[:-1, None] * rho * sig * np.exp(MEAN[None, :] / 2) * (A[None, :] + B[None, :] * SD[None, :] * z)
        lw[:-1] += -0.5 * (h[1:, None] - mt) ** 2 / s2
    lw -= lw.max(1, keepdims=True)
    w = np.exp(lw)
    cw = np.cumsum(w, 1)
    u = rng.random(T)[:, None] * cw[:, -1:]
    return (u > cw).sum(1)


def _precision(ystar, d, s, th, leverage):
    """Banded precision, linear term and the pieces of log p(y*, h) of the mixture state-space model given s."""
    mu, phi, sig, rho = th
    T = len(ystar)
    m, v2, a, b = MEAN[s], VAR[s], A[s], B[s]
    diag = 1 / v2
    lin = (ystar - m) / v2
    r_ = rho if leverage else 0.0
    s2 = sig ** 2 * (1 - r_ ** 2)
    k = d[:-1] * r_ * sig * np.exp(m[:-1] / 2)
    g = phi - k * b[:-1]
    c = mu * (1 - phi) + k * (a[:-1] + b[:-1] * (ystar[:-1] - m[:-1]))
    diag = diag.copy()
    diag[1:] += 1 / s2
    diag[:-1] += g ** 2 / s2
    off = -g / s2
    lin = lin.copy()
    lin[1:] += c / s2
    lin[:-1] -= g * c / s2
    diag[0] += (1 - phi ** 2) / sig ** 2
    lin[0] += mu * (1 - phi ** 2) / sig ** 2
    ab = np.zeros((2, T))
    ab[0, 1:] = off
    ab[1] = diag
    return ab, lin, dict(m=m, v2=v2, g=g, c=c, s2=s2)


def log_marginal(ystar, d, s, th, leverage):
    """log p(y* | s, theta) with h integrated out: log p(y*, h) - log p(h | y*) at the conditional mean of h."""
    mu, phi, sig, rho = th
    try:
        ab, lin, q = _precision(ystar, d, s, th, leverage)
        U = linalg.cholesky_banded(ab, lower=False)
    except (np.linalg.LinAlgError, ValueError):
        return -np.inf
    hm = linalg.cho_solve_banded((U, False), lin)
    T = len(ystar)
    lj = -0.5 * np.sum((ystar - hm - q["m"]) ** 2 / q["v2"] + np.log(2 * np.pi * q["v2"]))
    lj += -0.5 * np.sum((hm[1:] - q["g"] * hm[:-1] - q["c"]) ** 2) / q["s2"] - 0.5 * (T - 1) * np.log(2 * np.pi * q["s2"])
    v0 = sig ** 2 / (1 - phi ** 2)
    lj += -0.5 * (hm[0] - mu) ** 2 / v0 - 0.5 * np.log(2 * np.pi * v0)
    logdetP = 2 * np.sum(np.log(U[1]))
    return lj - 0.5 * logdetP + 0.5 * T * np.log(2 * np.pi)


def draw_h(ystar, d, s, th, rng, leverage):
    ab, lin, _ = _precision(ystar, d, s, th, leverage)
    U = linalg.cholesky_banded(ab, lower=False)
    mean = linalg.cho_solve_banded((U, False), lin)
    z = rng.standard_normal(len(ystar))
    return mean + linalg.solve_banded((0, 1), U, z)


def sample(y, draws, burn, prior, leverage=True, seed=1, offset=1e-6, thin=1):
    """MCMC for the SV model (with or without leverage). y: demeaned returns (percent). Returns dict of draws."""
    rng = np.random.default_rng(seed)
    T = len(y)
    ystar = np.log(y ** 2 + offset)
    d = np.where(y >= 0, 1.0, -1.0)
    h = ystar - np.mean(ystar) + np.log(np.var(y))
    h = np.convolve(h, np.ones(5) / 5, mode="same")
    th = np.array([np.log(np.var(y)), 0.95, 0.2, -0.3 if leverage else 0.0])
    z = to_z(th) if leverage else to_z(th)[:3]
    def lpost(zz):
        full = from_z(np.concatenate([zz, [0.0]]) if not leverage else zz)
        if not leverage:
            full[3] = 0.0
        lp = log_prior(full, prior if leverage else dict(prior, rho=None))
        if not np.isfinite(lp):
            return -np.inf
        jac = log_jac(np.concatenate([zz, [0.0]])) if not leverage else log_jac(zz)
        return lp + log_marginal(ystar, d, s_cur[0], full, leverage) + jac
    dim = len(z)
    Cz = np.diag([0.05, 0.05, 0.05, 0.05][:dim]) ** 2
    hist, keep, keep_h, acc = [], [], [], 0
    sum_h, sum_h2, sum_eh = np.zeros(T), np.zeros(T), np.zeros(T)
    total = burn + draws * thin
    s_cur = [np.full(T, 4)]
    cur = lpost(z)
    for it in range(total):
        thf = from_z(np.concatenate([z, [0.0]]) if not leverage else z)
        if not leverage:
            thf[3] = 0.0
        s = draw_s(ystar, d, h, thf, rng, leverage)
        s_cur[0] = s
        cur = lpost(z)
        prop = z + rng.multivariate_normal(np.zeros(dim), Cz * 2.38 ** 2 / dim)
        lp_ = lpost(prop)
        if np.log(rng.random()) < lp_ - cur:
            z, cur = prop, lp_
            if it >= burn:
                acc += 1
        thf = from_z(np.concatenate([z, [0.0]]) if not leverage else z)
        if not leverage:
            thf[3] = 0.0
        h = draw_h(ystar, d, s, thf, rng, leverage)
        hist.append(z.copy())
        if 200 <= it < burn and it % 50 == 0:
            Hh = np.array(hist[it // 2:])
            Cz = np.cov(Hh.T) + 1e-6 * np.eye(dim)
        if it >= burn and (it - burn) % thin == 0:
            thf = from_z(np.concatenate([z, [0.0]]) if not leverage else z)
            if not leverage:
                thf[3] = 0.0
            keep.append(thf)
            sum_h += h
            sum_h2 += h * h
            sum_eh += np.exp(h / 2)
            keep_h.append(h[-1])
    K = np.array(keep)
    n = len(K)
    return dict(theta=K, h_mean=sum_h / n, h_sd=np.sqrt(np.maximum(sum_h2 / n - (sum_h / n) ** 2, 0)), vol_mean=sum_eh / n,
                acc=acc / max(draws * thin, 1), h_last=np.array(keep_h))


def pf_predictive(y, th, n=2000, seed=3):
    """Bootstrap particle filter: one-step-ahead predictive variance E[exp(h_t) | y_1..t-1] and predictive log density."""
    rng = np.random.default_rng(seed)
    mu, phi, sig, rho = th
    T = len(y)
    h = mu + sig / np.sqrt(1 - phi ** 2) * rng.standard_normal(n)
    pv, lpd = np.zeros(T), np.zeros(T)
    for t in range(T):
        pv[t] = np.mean(np.exp(h))
        lw = -0.5 * (h + y[t] ** 2 * np.exp(-h)) - 0.5 * np.log(2 * np.pi)
        mx = lw.max()
        w = np.exp(lw - mx)
        lpd[t] = mx + np.log(w.mean())
        w /= w.sum()
        idx = rng.choice(n, n, p=w)
        h = h[idx]
        h = mu + phi * (h - mu) + rho * sig * np.exp(-h / 2) * y[t] + sig * np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
    return pv, lpd
