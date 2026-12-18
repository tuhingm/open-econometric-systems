"""Global VAR (Pesaran, Schuermann and Weiner 2004; Dees, di Mauro, Pesaran and Smith 2007), written out in plain NumPy.

Every unit (country) i has a VARX*(p, q) model
    x(i,t) = a(i) [+ b(i) t] + sum_l Phi(i,l) x(i,t-l) + Lambda(i,0) x*(i,t) + sum_l Lambda(i,l) x*(i,t-l) + e(i,t),
where x*(i,t) = sum_j w(i,j) x(j,t) are the foreign variables, weighted averages of the other units (w(i,i) = 0, rows sum
to 1). The foreign variables are treated as weakly exogenous, so each country model is estimated by OLS equation by
equation. Writing x*(i,t) = W(i) x(t) for the stacked vector x(t) of all units, the country models combine into
    G0 x(t) = a [+ b t] + sum_l G(l) x(t-l) + e(t),   G0 = [S(i) - Lambda(i,0) W(i)] stacked,
and the global model is x(t) = G0^-1 (...): a VAR in all variables of all units. Impulse responses are generalised
(Pesaran and Shin 1998): the response to a one standard deviation shock to variable j is
    psi(h) = A(h) G0^-1 Sigma e_j / sqrt(sigma_jj),
with A(h) the moving-average coefficients of the global VAR and Sigma the covariance of the stacked country residuals.
"""
import numpy as np
import pandas as pd


def weights(units, size=None):
    """N x N weight matrix: equal weights, or weights proportional to a size measure of the other units."""
    N = len(units)
    s = np.ones(N) if size is None else np.asarray(size, float)
    W = np.tile(s, (N, 1))
    np.fill_diagonal(W, 0.0)
    return W / W.sum(1, keepdims=True)


def build(Xa, W, p=1, q=1, trend=False):
    """Xa: array T x N x k (no missing values). Returns the country estimates and the global solution."""
    T, N, k = Xa.shape
    star = np.einsum("ij,tjk->tik", W, Xa)                      # foreign variables, T x N x k
    m = max(p, q)
    ests = []
    E = np.zeros((T - m, N * k))
    for i in range(N):
        cols, names = [np.ones(T - m)], ["const"]
        if trend:
            cols.append(np.arange(m, T, dtype=float)); names.append("trend")
        for l in range(1, p + 1):
            cols += [Xa[m - l:T - l, i, v] for v in range(k)]
            names += [f"x{v}(-{l})" for v in range(k)]
        cols += [star[m:, i, v] for v in range(k)]
        names += [f"x*{v}" for v in range(k)]
        for l in range(1, q + 1):
            cols += [star[m - l:T - l, i, v] for v in range(k)]
            names += [f"x*{v}(-{l})" for v in range(k)]
        Z = np.column_stack(cols)
        Y = Xa[m:, i, :]
        B, *_ = np.linalg.lstsq(Z, Y, rcond=None)              # columns = equations
        e = Y - Z @ B
        dof = len(Y) - Z.shape[1]
        s2 = (e * e).sum(0) / dof
        if np.linalg.matrix_rank(Z) < Z.shape[1]:
            raise np.linalg.LinAlgError(f"the regressors of country model {i + 1} are collinear (for example a variable that "
                                        "does not change, or a foreign variable identical to a domestic one)")
        ZZi = np.linalg.inv(Z.T @ Z)
        se = np.sqrt(np.outer(np.diag(ZZi), s2))
        E[:, i * k:(i + 1) * k] = e
        ests.append(dict(B=B, se=se, names=names, resid=e, dof=dof, r2=1 - (e * e).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)))
    # global solution
    nk = N * k
    G0 = np.zeros((nk, nk))
    G = [np.zeros((nk, nk)) for _ in range(m)]
    a0, a1 = np.zeros(nk), np.zeros(nk)
    for i, est in enumerate(ests):
        B = est["B"].T                                             # equations x regressors
        r = slice(i * k, (i + 1) * k)
        Si = np.zeros((k, nk)); Si[:, r] = np.eye(k)
        Wi = np.kron(W[i][None, :], np.eye(k))                      # k x nk: x*(i,t) = Wi x(t)
        c = 0
        a0[r] = B[:, c]; c += 1
        if trend:
            a1[r] = B[:, c]; c += 1
        for l in range(1, p + 1):
            G[l - 1][r] += B[:, c:c + k] @ Si; c += k
        L0 = B[:, c:c + k]; c += k
        G0[r] = Si - L0 @ Wi
        for l in range(1, q + 1):
            G[l - 1][r] += B[:, c:c + k] @ Wi; c += k
    G0i = np.linalg.inv(G0)
    F = [G0i @ g for g in G]
    Sigma = E.T @ E / len(E)
    comp = np.zeros((nk * m, nk * m))
    comp[:nk] = np.hstack(F)
    if m > 1:
        comp[nk:, :-nk] = np.eye(nk * (m - 1))
    eig = np.linalg.eigvals(comp)
    return dict(ests=ests, G0=G0, G0i=G0i, G=G, F=F, a0=G0i @ a0, a1=G0i @ a1, Sigma=Sigma, resid=E, star=star, m=m,
                eig=eig, N=N, k=k)


def ma(F, H):
    """Moving-average matrices A(0..H) of x(t) = sum_l F(l) x(t-l) + u(t)."""
    n = F[0].shape[0]
    A = [np.eye(n)]
    for h in range(1, H + 1):
        A.append(sum(F[l] @ A[h - 1 - l] for l in range(len(F)) if h - 1 - l >= 0))
    return A


def girf(g, j, H):
    """Generalised impulse responses (H+1 x nk) of all variables to a one-s.d. shock in the equation of variable j."""
    Sig = g["Sigma"]
    imp = g["G0i"] @ Sig[:, j] / np.sqrt(Sig[j, j])
    return np.array([A @ imp for A in ma(g["F"], H)])
