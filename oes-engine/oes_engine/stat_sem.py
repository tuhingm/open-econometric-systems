"""C7 of the Statistics Division: structural equation modelling (full path models with latent variables).

Models are written in lavaan-style syntax:
    ind60 =~ x1 + x2 + x3          measurement (latent variable defined by its indicators)
    dem60 ~ ind60                  regression (latent or observed on latent or observed)
    y1 ~~ y5                       residual covariance
and estimated by maximum likelihood in the RAM form of McArdle and McDonald (1984):
    Sigma = F (I - A)^-1 S (I - A)^-T F',
with A the directed paths (loadings and regressions), S the variances and covariances of the exogenous variables and
residuals, and F the filter that picks the observed variables. Defaults follow lavaan's sem(): the first loading of each
latent variable is fixed to 1, every observed and latent variable has a free (residual) variance, exogenous latent
variables covary freely, and exogenous observed predictors have free variances and covariances (equivalent to fixed.x
for the estimates and the fit). Standard errors use the expected information matrix; indirect and total effects use the
delta method."""
import re

import numpy as np
from scipy import optimize, stats

from .core import OESError, chart, f, result, stat, table, tests_table
from .stat_multivariate import _alpha, _ci, _num_matrix, _rmsea_ci

_NAME = r"[A-Za-z_][\w.]*"


def parse_sem(text, columns):
    meas, reg, cov = {}, [], []
    for part in re.split(r"[;\n]+", str(text)):
        part = part.split("#")[0].strip()
        if not part:
            continue
        m = re.match(rf"^({_NAME})\s*(=~|~~|~)\s*(.+)$", part)
        if not m:
            raise OESError(f"Cannot read the model line '{part}'. Use =~ for measurement, ~ for regressions and ~~ for covariances.")
        lhs, op, rhs = m.group(1), m.group(2), [t.strip() for t in m.group(3).split("+") if t.strip()]
        for t in rhs:
            if not re.fullmatch(_NAME, t):
                raise OESError(f"'{t}' in '{part}' is not a variable name. Fixed values and labels (2*x, a*x) are not supported.")
        if op == "=~":
            if lhs in columns:
                raise OESError(f"'{lhs}' is a column in the data, so it cannot also be a latent variable.")
            if lhs in meas:
                raise OESError(f"Latent variable {lhs} is defined twice.")
            meas[lhs] = rhs
        elif op == "~":
            reg += [(lhs, t) for t in rhs]
        else:
            cov += [(lhs, t) for t in rhs]
    if not meas and not reg:
        raise OESError("Write at least one measurement (=~) or regression (~) line.")
    latents = list(meas)
    for name, items in meas.items():
        for t in items:
            if t not in columns and t not in latents:
                raise OESError(f"Indicator '{t}' of {name} is not in the data.")
    for y, x in reg + cov:
        for t in (y, x):
            if t not in columns and t not in latents:
                raise OESError(f"Variable '{t}' is neither a column in the data nor a latent variable defined with =~.")
    if len(set(reg)) != len(reg):
        raise OESError("A regression path is listed twice.")
    return meas, reg, cov


class _RAM:
    def __init__(self, meas, reg, cov, observed):
        self.obs = list(observed)
        self.lat = list(meas)
        self.vars = self.obs + self.lat
        self.p, self.m = len(self.obs), len(self.lat)
        self.n = self.p + self.m
        ix = {v: i for i, v in enumerate(self.vars)}
        self.ix = ix
        A_free, A_fix = [], []
        for lv, items in meas.items():
            for j, t in enumerate(items):
                (A_fix if j == 0 else A_free).append((ix[t], ix[lv]))           # path lv -> indicator: A[indicator, lv]
        for y, x in reg:
            A_free.append((ix[y], ix[x]))
        self.A_free, self.A_fix = A_free, A_fix
        self.loads = {(ix[t], ix[lv]) for lv, items in meas.items() for t in items[1:]}
        endo = {i for i, _ in A_free + A_fix}
        exo = [i for i in range(self.n) if i not in endo]
        S_free = [(i, i) for i in range(self.n)]
        # exogenous variables covary freely (lavaan: latent exogenous covariances and fixed.x for observed predictors)
        exo_lat = [i for i in exo if i >= self.p]
        exo_obs = [i for i in exo if i < self.p and any(x == self.vars[i] for _, x in reg)]
        for grp in (exo_lat, exo_obs):
            S_free += [(a, b) for k, a in enumerate(grp) for b in grp[:k]]
        for a, b in cov:
            i, j = sorted((ix[a], ix[b]), reverse=True)
            if i == j:
                continue
            if (i, j) not in S_free:
                S_free.append((i, j))
        self.S_free = S_free
        self.na = len(A_free)
        self.npar = self.na + len(S_free)
        self.F = np.zeros((self.p, self.n))
        self.F[:, :self.p] = np.eye(self.p)
        self.exo = exo

    def mats(self, th):
        A = np.zeros((self.n, self.n))
        for (i, j) in self.A_fix:
            A[i, j] = 1.0
        for k, (i, j) in enumerate(self.A_free):
            A[i, j] = th[k]
        S = np.zeros((self.n, self.n))
        for k, (i, j) in enumerate(self.S_free):
            S[i, j] = S[j, i] = th[self.na + k]
        return A, S

    def implied(self, th):
        A, S = self.mats(th)
        B = np.linalg.inv(np.eye(self.n) - A)
        return B @ S @ B.T, B

    def sigma(self, th):
        return self.F @ self.implied(th)[0] @ self.F.T

    def fit_fn(self, th, Sm, ldS):
        try:
            Sg = self.sigma(th)
        except np.linalg.LinAlgError:
            return 1e10
        sign, ld = np.linalg.slogdet(Sg)
        if sign <= 0:
            return 1e10
        return float(ld + np.trace(np.linalg.solve(Sg, Sm)) - ldS - self.p)

    def grad(self, th, Sm, ldS):
        A, S = self.mats(th)
        try:
            B = np.linalg.inv(np.eye(self.n) - A)
            Sg = self.F @ B @ S @ B.T @ self.F.T
            Si = np.linalg.inv(Sg)
        except np.linalg.LinAlgError:
            return np.zeros_like(th)
        G = Si @ (Sg - Sm) @ Si
        H = B.T @ self.F.T @ G @ self.F @ B
        gA = 2 * H @ S @ B.T
        out = [gA[i, j] for (i, j) in self.A_free]
        out += [H[i, i] if i == j else 2 * H[i, j] for (i, j) in self.S_free]
        return np.array(out)


def _start(mdl, Sm):
    """Loadings start at 1, regression paths and covariances at 0, variances at half the observed variance (of the
    marker indicator for a latent variable)."""
    var = np.diag(Sm)
    th = [1.0 if (i, j) in mdl.loads else 0.0 for (i, j) in mdl.A_free]
    for (i, j) in mdl.S_free:
        if i != j:
            th.append(0.0)
        elif i < mdl.p:
            th.append(0.5 * var[i])
        else:
            marker = [r for (r, c) in mdl.A_fix if c == i]
            th.append(0.5 * var[marker[0]] if marker else 0.5)
    return np.array(th, float)


def _effects(mdl, th, struct):
    """Direct, indirect and total effects among the structural variables: total = (I - A)^-1 - I."""
    A, _ = mdl.mats(th)
    sub = np.ix_(struct, struct)
    As = A[sub]
    T = np.linalg.inv(np.eye(len(struct)) - As) - np.eye(len(struct))
    return As, T - As, T


def sem(df, spec):
    txt = spec.get("model") or ""
    if not str(txt).strip():
        raise OESError("Write the model: measurement lines with =~, regressions with ~ and covariances with ~~.")
    alpha = _alpha(spec)
    meas, reg, cov = parse_sem(txt, list(df.columns))
    lat = set(meas)
    used = []
    for items in meas.values():
        used += [t for t in items if t not in lat]
    for y, x in reg + cov:
        used += [t for t in (y, x) if t not in lat]
    observed = list(dict.fromkeys(used))
    d, X, vs, dropped = _num_matrix(df, observed, 2, 10)
    n, p = X.shape
    Sm = np.cov(X, rowvar=False) * (n - 1) / n
    ldS = np.linalg.slogdet(Sm)[1]
    mdl = _RAM(meas, reg, cov, observed)
    q = mdl.npar
    nstat = p * (p + 1) / 2
    dfm = nstat - q
    if dfm < 0:
        raise OESError(f"The model has {q} free parameters but the data give only {int(nstat)} variances and covariances: it is not identified.")
    th0 = _start(mdl, Sm)
    best = None
    for start in (th0, th0 * 0.9 + 0.05):
        res = optimize.minimize(mdl.fit_fn, start, args=(Sm, ldS), jac=mdl.grad, method="BFGS", options={"gtol": 1e-9, "maxiter": 5000})
        for _ in range(2):
            if res.success:
                break
            res = optimize.minimize(mdl.fit_fn, res.x, args=(Sm, ldS), jac=mdl.grad, method="BFGS", options={"gtol": 1e-9, "maxiter": 5000})
        if best is None or res.fun < best.fun - 1e-10:
            best = res
        if best.success and best.fun < 1e9:
            break
    res = best
    if res.fun >= 1e9:
        raise OESError("The model could not be estimated: the implied covariance matrix is not positive definite at any trial value. Check the model.")
    th = res.x
    Fmin = max(res.fun, 0.0)
    chi = n * Fmin
    pchi = float(stats.chi2.sf(chi, dfm)) if dfm > 0 else None
    # expected-information standard errors (same as the CFA module and lavaan's default)
    def vsig(t):
        return mdl.sigma(t).ravel()
    J = np.zeros((p * p, q))
    for a_ in range(q):
        h = 1e-6 * max(1.0, abs(th[a_]))
        e = np.zeros(q)
        e[a_] = h
        J[:, a_] = (vsig(th + e) - vsig(th - e)) / (2 * h)
    Sg = mdl.sigma(th)
    Si = np.linalg.inv(Sg)
    info = J.T @ np.kron(Si, Si) @ J
    try:
        V = 2.0 / n * np.linalg.inv(info)
        se = np.sqrt(np.clip(np.diag(V), 0, None))
        info_ok = bool(np.all(np.linalg.eigvalsh((info + info.T) / 2) > 1e-10 * np.abs(info).max()))
    except np.linalg.LinAlgError:
        V, se, info_ok = np.full((q, q), np.nan), np.full(q, np.nan), False
    full, _ = mdl.implied(th)
    sd = np.sqrt(np.clip(np.diag(full), 1e-300, None))
    zc = stats.norm.ppf(1 - alpha / 2)
    head = ["Parameter", "Estimate", "Std. err.", "z", "p-value", f"{_ci(alpha)} CI low", "CI high", "Standardised"]
    names = mdl.vars

    def row(lab, b, s_, stdv):
        if s_ is None or not np.isfinite(s_) or s_ == 0:
            return [lab, f(b, 5), None, None, None, None, None, f(stdv, 4)]
        z = b / s_
        return [lab, f(b, 5), f(s_, 5), f(z, 3), f(2 * stats.norm.sf(abs(z)), 6), f(b - zc * s_, 4), f(b + zc * s_, 4), f(stdv, 4)]

    load_rows, reg_rows = [], []
    for lv, items in meas.items():
        for k_, t in enumerate(items):
            i, j = mdl.ix[t], mdl.ix[lv]
            stdv = (1.0 if k_ == 0 else th[mdl.A_free.index((i, j))]) * sd[j] / sd[i]
            if k_ == 0:
                load_rows.append(row(f"{lv} =~ {t}", 1.0, None, stdv))
            else:
                kk = mdl.A_free.index((i, j))
                load_rows.append(row(f"{lv} =~ {t}", th[kk], se[kk], stdv))
    for y, x in reg:
        kk = mdl.A_free.index((mdl.ix[y], mdl.ix[x]))
        reg_rows.append(row(f"{y} ~ {x}", th[kk], se[kk], th[kk] * sd[mdl.ix[x]] / sd[mdl.ix[y]]))
    var_rows, cov_rows = [], []
    for k_, (i, j) in enumerate(mdl.S_free):
        kk = mdl.na + k_
        if i == j:
            lab = (f"{names[i]} (residual variance)" if i not in mdl.exo else f"{names[i]} (variance)")
            var_rows.append(row(lab, th[kk], se[kk], th[kk] / full[i, i]))
        else:
            _, Sx = mdl.mats(th)
            cov_rows.append(row(f"{names[j]} ~~ {names[i]}", th[kk], se[kk], th[kk] / np.sqrt(Sx[i, i] * Sx[j, j])))
    tabs = []
    # fit
    ld0 = np.sum(np.log(np.diag(Sm)))
    chi0, df0 = n * (ld0 - ldS), nstat - p
    cfi = 1 - max(chi - dfm, 0) / max(chi - dfm, chi0 - df0, 1e-12) if dfm > 0 else 1.0
    tli = ((chi0 / df0) - (chi / dfm)) / ((chi0 / df0) - 1) if dfm > 0 else 1.0
    est, lo, hi = _rmsea_ci(chi, dfm, n + 1)
    Dg = np.diag(1 / np.sqrt(np.diag(Sm)))
    resid = Dg @ (Sm - Sg) @ Dg
    Ds = np.diag(1 / np.sqrt(np.diag(Sg)))
    rr = Ds @ (Sm - Sg) @ Ds
    srmr = float(np.sqrt(np.sum(np.tril(rr) ** 2) / nstat))
    loglik = -0.5 * n * (p * np.log(2 * np.pi) + np.linalg.slogdet(Sg)[1] + np.trace(np.linalg.solve(Sg, Sm)))
    aic, bic = -2 * loglik + 2 * q, -2 * loglik + q * np.log(n)
    neg = [names[i] for (i, j), v in zip(mdl.S_free, th[mdl.na:]) if i == j and v < 0]
    fitrows = [["Chi-square (N x F_ML)", f(chi, 4), f(pchi, 6), f"df = {dfm:.0f}; H0: the model reproduces the covariance matrix exactly"],
               ["Baseline chi-square", f(chi0, 4), f(float(stats.chi2.sf(chi0, df0)), 6), f"df = {df0:.0f}; independence model"],
               ["Comparative fit index (CFI)", f(cfi, 4), None, "above 0.90 acceptable, above 0.95 good"],
               ["Tucker-Lewis index (TLI)", f(tli, 4), None, "above 0.90 acceptable, above 0.95 good"],
               ["RMSEA (90% CI)", f(est, 4), None, f"[{lo:.4f}, {hi:.4f}]; below 0.08 acceptable, below 0.05 good" if est is not None else ""],
               ["SRMR", f(srmr, 4), None, "below 0.08 is good"],
               ["Log-likelihood", f(loglik, 3), None, ""], ["AIC", f(aic, 3), None, ""], ["BIC", f(bic, 3), None, ""],
               ["Free parameters", q, None, ""],
               ["Optimiser converged", "yes" if res.success else "no", None, f"gradient norm {np.linalg.norm(mdl.grad(th, Sm, ldS)):.2e}"],
               ["Negative variance (Heywood case)", len(neg), None, ", ".join(neg) if neg else "none"],
               ["Information matrix positive definite", "yes" if info_ok else "no", None, "the standard errors need this"]]
    tabs.append(tests_table(fitrows, "Model fit"))
    if reg_rows:
        tabs.append(table("Regressions (structural paths)", head, reg_rows))
    if load_rows:
        tabs.append(table("Measurement model (loadings)", head, load_rows,
                          "The first loading of each latent variable is fixed to 1 to set its scale; the standardised column uses all variances."))
    if cov_rows:
        tabs.append(table("Covariances", head, cov_rows, "The standardised column is the correlation of the two (residual) terms."))
    tabs.append(table("Variances and residual variances", head, var_rows,
                      "For an endogenous variable the standardised value is the share of its variance left unexplained, 1 minus R-squared."))
    # R-squared of endogenous variables
    endo = sorted({i for i, _ in mdl.A_free + mdl.A_fix})
    _, Sx = mdl.mats(th)
    r2 = [[names[i], f(1 - Sx[i, i] / full[i, i], 4)] for i in endo]
    tabs.append(table("R-squared of the endogenous variables", ["Variable", "R-squared"], r2))
    # direct, indirect and total effects among the structural variables
    struct = sorted({mdl.ix[t] for pair in reg for t in pair})
    if reg and len(struct) > 2:
        Dd, Ii, Tt = _effects(mdl, th, struct)
        if np.abs(Tt).max() > 0:
            def grad_eff(fn):
                g = np.zeros(q)
                for a_ in range(mdl.na):
                    h = 1e-6 * max(1.0, abs(th[a_]))
                    e = np.zeros(q)
                    e[a_] = h
                    g[a_] = (fn(th + e) - fn(th - e)) / (2 * h)
                return g
            eff_rows = []
            for a, i in enumerate(struct):
                for b, j in enumerate(struct):
                    if a == b or (abs(Tt[a, b]) < 1e-12 and abs(Dd[a, b]) < 1e-12):
                        continue
                    kinds = (("direct", Dd, 0), ("indirect", Ii, 1), ("total", Tt, 2)) if abs(Ii[a, b]) >= 1e-12 else (("direct", Dd, 0), ("total", Tt, 2))
                    for kind, M, k_ in kinds:
                        gi = grad_eff(lambda t, a=a, b=b, k_=k_: _effects(mdl, t, struct)[k_][a, b])
                        s_ = float(np.sqrt(max(gi @ V @ gi, 0))) if np.all(np.isfinite(V)) else np.nan
                        eff_rows.append(row(f"{names[j]} -> {names[i]} ({kind})", M[a, b], s_, M[a, b] * sd[j] / sd[i]))
            tabs.append(table("Direct, indirect and total effects", head, eff_rows,
                              "Indirect effects run through the mediating variables of the structural model; standard errors by the delta method."))
    tabs.append(table("Residual correlations (observed minus model-implied)", ["Variable"] + observed,
                      [[observed[i]] + [f(resid[i, j], 3) for j in range(p)] for i in range(p)], "Absolute values above 0.10 point to local misfit."))
    charts = []
    if reg_rows:
        charts.append(chart("Standardised structural paths", [r[0] for r in reg_rows], [("Standardised", [float(r[-1]) for r in reg_rows])], "Path", "Standardised coefficient", kind="bar"))
    if load_rows:
        charts.append(chart("Standardised loadings", [r[0] for r in load_rows], [("Standardised", [float(r[-1]) for r in load_rows])], "Loading", "Standardised loading", kind="bar"))
    notes = [f"{n} observations, {p} observed variables, {mdl.m} latent variable(s), {len(reg)} regression path(s)"
             + (f"; {dropped} row(s) with missing values were dropped." if dropped else "."),
             "Maximum-likelihood estimation (multivariate normal) in RAM form; standard errors from the expected information matrix; "
             "the chi-square uses N times the minimised fit function (as lavaan does by default).",
             "Exogenous latent variables covary freely; exogenous observed predictors have free variances and covariances."]
    summary = [stat("Chi-square", chi, 3), stat("df", int(dfm)), stat("CFI", cfi, 4), stat("RMSEA", est, 4) if est is not None else stat("Parameters", q),
               stat("SRMR", srmr, 4)]
    return result("stat_sem", "Structural equation model (SEM)", n, summary, tabs, charts, notes)
