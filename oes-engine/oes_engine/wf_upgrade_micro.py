"""Full paper chains for microeconometric models (batch 8, part 1).

The model's own tables stay first and unchanged. After them come the steps an applied micro paper reports around the
estimates: pre-tests on the data (descriptives, the distribution of the outcome, collinearity of the regressors),
diagnostics the model does not already report (heteroskedasticity of the latent error in binary models, influential
observations, the choice of link or distribution by information criteria, the strength of exclusion restrictions,
residual checks of each equation of a system), and a robustness table that re-runs the model with one change per row:
the other link or distribution, other standard errors, one regressor fewer, halves of the sample and the sample without
the most influential observations."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from . import wf_core as W
from .core import f, table, test_row, tests_table
from .wf_upgrade import _as_list, _strip, alt
from .wf_upgrade_causal import _half_rows, collinearity, rows_key


# ---------- helpers ----------

def _num(df, cols):
    return df[[c for c in cols if c in df]].apply(pd.to_numeric, errors="coerce")


def descriptives(df, names):
    names = [v for v in dict.fromkeys(names) if v and v in df]
    return W.descriptives(_num(df, names), names, None)


def outcome_distribution(df, y, title=None, top=10):
    """Frequencies of a discrete outcome (or of the censoring point for a continuous one)."""
    v = pd.to_numeric(df[y], errors="coerce").dropna()
    if v.nunique() > top:
        return None
    vc = v.value_counts().sort_index()
    rows = [[f(k, 4), int(c), f(c / len(v), 4)] for k, c in vc.items()]
    return table(title or f"Distribution of the outcome {y}", ["Value", "Observations", "Share"], rows,
                 "Thin categories (a few percent of the sample) make the estimates for them imprecise and can cause separation.")


def micro_pre(df, s, y=None, xs=None, dist=True):
    y = y or s.get("y")
    xs = xs if xs is not None else _as_list(s.get("x"))
    out = [descriptives(df, [y] + xs[:20])]
    if dist:
        d = outcome_distribution(df, y)
        if d:
            out.append(d)
    v = collinearity(df, xs)
    if v:
        out.append(v)
    return out


def _design(df, y, xs, const=True):
    d = _num(df, [y] + xs).dropna()
    X = d[xs].to_numpy(float)
    if const:
        X = np.column_stack([np.ones(len(d)), X])
    return d[y].to_numpy(float), X, d.index


def _binary_fit(Y, X, link):
    mod = sm.Logit(Y, X) if link == "logit" else sm.Probit(Y, X)
    return mod.fit(disp=0, maxiter=200)


def binary_diag_rows(Y, X, link, names):
    """Davidson-MacKinnon LM test of heteroskedasticity of the latent error, Pearson residuals, perfect predictions,
    and logit against probit by information criteria."""
    res = _binary_fit(Y, X, link)
    xb = X @ res.params
    dist = stats.logistic if link == "logit" else stats.norm
    p = np.clip(dist.cdf(xb), 1e-10, 1 - 1e-10)
    dens = dist.pdf(xb)
    w = np.sqrt(p * (1 - p))
    r = (Y - p) / w
    Z = X[:, 1:]
    A = np.column_stack([X * (dens / w)[:, None], Z * (-xb * dens / w)[:, None]])
    b = np.linalg.lstsq(A, r, rcond=None)[0]
    ess = float(((A @ b) ** 2).sum())
    q = Z.shape[1]
    rows = [test_row(f"Heteroskedasticity of the latent error (Davidson-MacKinnon LM, {q} df)", ess, float(stats.chi2.sf(ess, q)),
                     "H0: homoskedastic latent error; the alternative lets its variance be exp(2 z'g) with z the regressors", dist="chi2", df=q)]
    big = int((np.abs(r) > 2).sum())
    rows.append([f"Observations with |Pearson residual| > 2", big, None, f"{f(big / len(Y), 4)} of the sample; about 5% is expected"])
    perfect = int(((p < 1e-6) | (p > 1 - 1e-6)).sum())
    rows.append(["Perfectly predicted observations (fitted probability within 1e-6 of 0 or 1)", perfect, None,
                 "positive counts point to (quasi-)complete separation: a coefficient then drifts to infinity"])
    other = "probit" if link == "logit" else "logit"
    try:
        r2 = _binary_fit(Y, X, other)
        rows.append([f"AIC: {link} {f(res.aic, 2)}, {other} {f(r2.aic, 2)}", f(res.aic - r2.aic, 3), None,
                     f"difference {link} minus {other}; negative favours {link}. BIC: {f(res.bic, 2)} against {f(r2.bic, 2)}"])
    except Exception:
        pass
    return rows, r


def binary_diag(df, s, base):
    y, xs = s["y"], _as_list(s.get("x"))
    Y, X, _ = _design(df, y, xs)
    rows, _ = binary_diag_rows(Y, X, s.get("link") or "logit", xs)
    return [tests_table(rows, "Diagnostics of the binary model",
                        "Heteroskedasticity of the latent error makes logit and probit coefficients and marginal effects inconsistent, "
                        "not only their standard errors (Davidson and MacKinnon 1984; Wooldridge 2010, ch. 15).")]


def _without_influential(df, s, y, xs, link="logit", cut=2.5):
    Y, X, idx = _design(df, y, xs)
    try:
        _, r = binary_diag_rows(Y, X, link, xs)
    except Exception:
        return []
    drop = idx[np.abs(r) > cut]
    if len(drop) == 0 or len(drop) > 0.1 * len(df):
        return []
    return [(f"Without {len(drop)} observations with |Pearson residual| > {cut}", df.drop(index=drop).reset_index(drop=True), s)]


def _drop_last(df, s, key="x", n=2, min_left=1):
    xs = _as_list(s.get(key))
    if len(xs) <= min_left:
        return []
    return [alt(df, s, f"Without {v}", **{key: [w for w in xs if w != v]}) for v in xs[::-1][:n]]


def _trim_top(df, s, col, q=0.99):
    v = pd.to_numeric(df[col], errors="coerce")
    cut = v.quantile(q)
    keep = v <= cut
    if keep.sum() == len(df) or keep.sum() < 0.9 * len(df):
        return []
    return [(f"Without the top 1% of {col} (above {f(cut, 4)})", df[keep].reset_index(drop=True), s)]


def table_rows_key(prefix, col, k=6, value_col=None, name_cols=1, se=False):
    """Values in column col (index or name) of the first k rows of the model's table whose title starts with prefix,
    and with se=True the standard error of the first row (so a change of standard errors shows)."""
    def key(r, s):
        for tb in r.get("tables", []):
            if tb["title"].startswith("Step "):
                continue
            if _strip(tb["title"]).startswith(prefix):
                c = col if isinstance(col, int) else tb["columns"].index(col)
                out = []
                for rw in tb["rows"][:k]:
                    nm = " / ".join(str(v) for v in rw[:name_cols])
                    out.append((f"{nm}: {tb['columns'][c]}", rw[c] if len(rw) > c else None))
                if se and "Std. err." in tb["columns"] and tb["rows"]:
                    j = tb["columns"].index("Std. err.")
                    rw = tb["rows"][0]
                    out.append((f"{' / '.join(str(v) for v in rw[:name_cols])}: Std. err.", rw[j]))
                return out
        return []
    return key


def coef_key(k=6, skip_const=True):
    def key(r, s):
        for tb in r.get("tables", []):
            if tb["title"].startswith("Step "):
                continue
            rows = [rw for rw in tb["rows"] if not (skip_const and str(rw[0]) == "const")]
            return [(f"{rw[0]}: {tb['columns'][1]}", rw[1]) for rw in rows[:k]]
        return []
    return key


def summary_key(labels):
    def key(r, s):
        d = {x["label"]: x["value"] for x in r.get("summary", [])}
        return [(lb, d.get(lb)) for lb in labels]
    return key


def both(*keys):
    def key(r, s):
        out = []
        for k in keys:
            out += k(r, s)
        return out
    return key


# ---------- model-specific diagnostics ----------

def ordered_diag(df, s, base):
    """Logit against probit by information criteria, and the sequence of cumulative binary logits behind the
    proportional-odds assumption (the coefficients should be similar across cut-points)."""
    y, xs = s["y"], _as_list(s.get("x"))
    Y, X, _ = _design(df, y, xs, const=False)
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    rows = []
    fits = {}
    for lk in ("logit", "probit"):
        try:
            fits[lk] = OrderedModel(Y, X, distr=lk).fit(method="bfgs", disp=0, maxiter=500)
        except Exception:
            pass
    if len(fits) == 2:
        a, b = fits["logit"], fits["probit"]
        rows.append([f"AIC: logit {f(a.aic, 2)}, probit {f(b.aic, 2)}", f(a.aic - b.aic, 3), None, f"negative favours logit. BIC: {f(a.bic, 2)} against {f(b.bic, 2)}"])
    out = [tests_table(rows, "Choice of link", "Information criteria compare the two links on the same sample.")] if rows else []
    levels = sorted(np.unique(Y))
    Xc = np.column_stack([np.ones(len(Y)), X])
    crow = []
    for c in levels[:-1]:
        try:
            r = sm.Logit((Y > c).astype(float), Xc).fit(disp=0, maxiter=200)
            crow.append([f"y > {f(c, 4)}"] + [f(v, 4) for v in r.params[1:]])
        except Exception:
            pass
    if len(crow) >= 2:
        out.append(table("Cumulative binary logits at each cut-point (slopes)", ["Split"] + xs, crow,
                         "Under proportional odds each column is roughly constant across the splits; the Brant test above formalises this."))
    return out


def multinomial_diag(df, s, base):
    """Wald tests that two outcome categories can be combined (all slopes equal), for every pair (Long and Freese)."""
    y, xs = s["y"], _as_list(s.get("x"))
    Y, X, _ = _design(df, y, xs)
    levels = sorted(np.unique(Y))
    codes = np.searchsorted(levels, Y)
    res = sm.MNLogit(codes, X).fit(disp=0, maxiter=300, method="newton")
    k = X.shape[1]
    B = np.asarray(res.params)          # k x (J-1), base = level 0
    V = np.asarray(res.cov_params())    # ordered by equation then variable
    rows = []
    J = len(levels)
    for a in range(J):
        for b in range(a + 1, J):
            R = np.zeros((k - 1, V.shape[0]))
            for j in range(1, k):
                if a > 0:
                    R[j - 1, (a - 1) * k + j] += 1
                if b > 0:
                    R[j - 1, (b - 1) * k + j] -= 1
            d = R @ B.T.reshape(-1)
            w = float(d @ np.linalg.pinv(R @ V @ R.T) @ d)
            rows.append(test_row(f"Combine categories {f(levels[a], 4)} and {f(levels[b], 4)} ({k - 1} df)", w, float(stats.chi2.sf(w, k - 1)),
                                 "H0: the regressors do not distinguish the two categories", dist="chi2", df=k - 1))
    return [tests_table(rows, "Can outcome categories be combined?",
                        "A non-rejection means the two categories could be merged without losing information (Long and Freese 2014).")]


def _trunc_nll(t, X, y, lo):
    b, ls = t[:-1], t[-1]
    s = np.exp(ls)
    xb = X @ b
    return -(stats.norm.logpdf((y - xb) / s) - ls - stats.norm.logsf((lo - xb) / s)).sum()


def tobit_diag(df, s, base):
    """Cragg's LR test of the tobit against the two-part model (probit for being above the limit, truncated regression
    for the amount), and normality of the positive part."""
    from scipy.optimize import minimize
    y, xs = s["y"], _as_list(s.get("x"))
    lo = float(s.get("lower") if s.get("lower") not in (None, "") else 0)
    Y, X, _ = _design(df, y, xs)
    pos = Y > lo
    ll_tobit = None
    for x in base.get("summary", []):
        if x["label"] == "Log-likelihood":
            ll_tobit = x["value"]
    rows = []
    try:
        pr = sm.Probit(pos.astype(float), X).fit(disp=0)
        b0 = np.linalg.lstsq(X[pos], Y[pos], rcond=None)[0]
        e = Y[pos] - X[pos] @ b0
        t0 = np.r_[b0, np.log(e.std())]
        tr = minimize(_trunc_nll, t0, args=(X[pos], Y[pos], lo), method="BFGS")
        ll2 = float(pr.llf - tr.fun)
        if ll_tobit is not None and s.get("upper") in (None, ""):
            lr = 2 * (ll2 - ll_tobit)
            dfree = X.shape[1]
            rows.append(test_row(f"Cragg LR test: tobit against the two-part model ({dfree} df)", lr, float(stats.chi2.sf(max(lr, 0), dfree)),
                                 "H0: one index governs both whether y is above the limit and how far; a rejection favours a two-part (hurdle) model",
                                 dist="chi2", df=dfree))
        res = Y[pos] - X[pos] @ tr.x[:-1]
        jb = stats.jarque_bera(res)
        rows.append(test_row("Jarque-Bera on the residuals of the positive part (truncated regression)", float(jb.statistic), float(jb.pvalue),
                             "the tobit likelihood assumes normal errors; non-normality makes it inconsistent", dist="chi2", df=2))
    except Exception:
        pass
    return [tests_table(rows, "Specification of the censored model",
                        "Tobit restricts the participation and amount decisions to share one index and normal errors (Cragg 1971; Wooldridge 2010, ch. 17).")] if rows else []


def heckman_diag(df, s, base):
    """Strength of the exclusion restrictions in the selection equation, and collinearity of the inverse Mills ratio
    with the outcome regressors."""
    sel, xs, zs = s["sel"], _as_list(s.get("x")), _as_list(s.get("z"))
    excl = [z for z in zs if z not in xs]
    allz = list(dict.fromkeys(xs + zs))
    d = _num(df, [sel] + allz).dropna()
    S = (d[sel] > 0).astype(float).to_numpy()
    Z = np.column_stack([np.ones(len(d)), d[allz].to_numpy(float)])
    rows = []
    pr = sm.Probit(S, Z).fit(disp=0)
    if excl:
        Zr = np.column_stack([np.ones(len(d)), d[[v for v in allz if v not in excl]].to_numpy(float)])
        prr = sm.Probit(S, Zr).fit(disp=0)
        lr = 2 * (pr.llf - prr.llf)
        rows.append(test_row(f"Exclusion restrictions: LR test that {', '.join(excl)} are jointly zero in the selection equation ({len(excl)} df)",
                             float(lr), float(stats.chi2.sf(lr, len(excl))), "a strong rejection is needed: without excluded variables identification rests on the normal functional form only",
                             dist="chi2", df=len(excl)))
    else:
        rows.append(["Exclusion restrictions", None, None, "none: every selection variable is also in the outcome equation, so identification rests on functional form alone"])
    zb = Z @ pr.params
    imr = stats.norm.pdf(zb) / np.clip(stats.norm.cdf(zb), 1e-12, None)
    m = S > 0
    Xo = d.loc[m, xs].to_numpy(float)
    A = np.column_stack([np.ones(m.sum()), Xo])
    b = np.linalg.lstsq(A, imr[m], rcond=None)[0]
    e = imr[m] - A @ b
    r2 = 1 - e @ e / ((imr[m] - imr[m].mean()) ** 2).sum()
    rows.append(["Collinearity of the inverse Mills ratio with the outcome regressors (R-squared, VIF)", f(r2, 4), None,
                 f"VIF = {f(1 / max(1 - r2, 1e-12), 2)}; a VIF above about 10 makes the two-step estimates fragile (Puhani 2000)"])
    return [tests_table(rows, "Identification of the selection model",
                        "Heckman's model is credibly identified only through variables that move selection but not the outcome.")]


def count_diag(df, s, base):
    """Link test, Poisson against negative binomial by information criteria, and large Pearson residuals."""
    y, xs = s["y"], _as_list(s.get("x"))
    Y, X, _ = _design(df, y, xs)
    fam = s.get("family") or "poisson"
    fits = {}
    fits["poisson"] = sm.GLM(Y, X, family=sm.families.Poisson()).fit()
    try:
        fits["negbin"] = sm.NegativeBinomial(Y, X).fit(disp=0, maxiter=300)
    except Exception:
        pass
    r = fits.get(fam) or fits["poisson"]
    xb = X @ np.asarray(r.params)[:X.shape[1]]
    A = np.column_stack([np.ones(len(Y)), xb, xb ** 2])
    lt = sm.GLM(Y, A, family=sm.families.Poisson()).fit(cov_type="HC0")
    rows = [test_row("Link test: z on the squared linear index (robust)", float(lt.tvalues[2]), float(lt.pvalues[2]),
                     "H0: the log link and the regressors are correctly specified", dist="z")]
    if len(fits) == 2:
        a, b = fits["poisson"].aic, fits["negbin"].aic
        rows.append([f"AIC: Poisson {f(a, 2)}, negative binomial {f(b, 2)}", f(a - b, 2), None, "positive favours the negative binomial"])
    mu = np.exp(xb)
    pr = (Y - mu) / np.sqrt(mu if fam == "poisson" else mu * (1 + mu * float(np.asarray(r.params)[-1])))
    big = int((np.abs(pr) > 3).sum())
    rows.append(["Observations with |Pearson residual| > 3", big, None, f"{f(big / len(Y), 4)} of the sample"])
    return [tests_table(rows, "Diagnostics of the count model", "The link test is Pregibon's, applied to the count index.")]


def glm_diag(df, s, base):
    """Other links compared by deviance (same family), and large Pearson residuals."""
    y, xs = s["y"], _as_list(s.get("x"))
    Y, X, _ = _design(df, y, xs)
    fam = s.get("family") or "binomial"
    F = {"binomial": sm.families.Binomial, "gamma": sm.families.Gamma, "poisson": sm.families.Poisson,
         "gaussian": sm.families.Gaussian, "inverse_gaussian": sm.families.InverseGaussian}.get(fam)
    if F is None:
        return []
    L = sm.families.links
    cand = {"binomial": [("logit", L.Logit()), ("probit", L.Probit()), ("cloglog", L.CLogLog())],
            "gamma": [("log", L.Log()), ("inverse", L.InversePower()), ("identity", L.Identity())],
            "poisson": [("log", L.Log()), ("identity", L.Identity())],
            "gaussian": [("identity", L.Identity()), ("log", L.Log())],
            "inverse_gaussian": [("log", L.Log()), ("inverse squared", L.InverseSquared())]}[fam]
    rows = []
    for nm, lk in cand:
        try:
            r = sm.GLM(Y, X, family=F(link=lk)).fit()
            rows.append([nm, f(r.deviance, 4), f(r.pearson_chi2 / r.df_resid, 4), f(np.corrcoef(Y, r.fittedvalues)[0, 1] ** 2, 4)])
        except Exception:
            pass
    out = [table(f"Choice of link within the {fam} family", ["Link", "Deviance", "Pearson chi-squared / df", "Squared correlation of y and fit"], rows,
                 "A lower deviance and a higher squared correlation point to the better link on this sample.")] if len(rows) >= 2 else []
    return out


def systems_diag(df, s, base):
    """Residual diagnostics of each equation by OLS: Breusch-Pagan, Jarque-Bera and RESET."""
    out = []
    for i in range(1, 5):
        y, xs = s.get(f"y{i}"), _as_list(s.get(f"x{i}"))
        if not y or not xs:
            continue
        Y, X, _ = _design(df, y, xs)
        r = sm.OLS(Y, X).fit()
        e = r.resid
        bp = sm.stats.diagnostic.het_breuschpagan(e, X)
        jb = stats.jarque_bera(e)
        fit = r.fittedvalues
        Xr = np.column_stack([X, fit ** 2, fit ** 3])
        rr = sm.OLS(Y, Xr).fit()
        F = ((r.ssr - rr.ssr) / 2) / (rr.ssr / rr.df_resid)
        out.append(test_row(f"{y}: Breusch-Pagan heteroskedasticity ({X.shape[1] - 1} df)", float(bp[0]), float(bp[1]), "", dist="chi2", df=X.shape[1] - 1))
        out.append(test_row(f"{y}: Jarque-Bera normality", float(jb.statistic), float(jb.pvalue), "", dist="chi2", df=2))
        out.append(test_row(f"{y}: RESET (squares and cubes of the fit)", float(F), float(stats.f.sf(F, 2, rr.df_resid)), "", dist="F"))
    return [tests_table(out, "Residual diagnostics of each equation (OLS)",
                        "Heteroskedastic or non-normal errors leave SUR and 3SLS consistent but call for robust inference; a RESET rejection points to a misspecified equation.")] if out else []


def paneldiscrete_pre(df, s):
    out = micro_pre(df, s)
    y, idv = s["y"], s.get("id")
    if idv and idv in df:
        g = pd.to_numeric(df[y], errors="coerce").groupby(df[idv])
        m = g.mean()
        switch = ((m > 0) & (m < 1)).mean()
        out.append(table("Within-unit variation of the outcome", ["Measure", "Value"],
                         [["Units", int(len(m))], ["Share of units whose outcome changes over time", f(switch, 4)],
                          ["Share of units always 0", f((m == 0).mean(), 4)], ["Share of units always 1", f((m == 1).mean(), 4)]],
                         "Fixed-effects (conditional) logit uses only the units whose outcome changes; the rest drop out."))
    return out


def ivprobit_diag(df, s, base):
    """Overidentification (Sargan-Hansen) in the linear-probability 2SLS analogue, and the first-stage partial R-squared."""
    y, xs, en, iv = s["y"], _as_list(s.get("x")), _as_list(s.get("endog")), _as_list(s.get("inst"))
    d = _num(df, [y] + xs + en + iv).dropna()
    n = len(d)
    Xx = np.column_stack([np.ones(n), d[xs].to_numpy(float)])
    Z = np.column_stack([Xx, d[iv].to_numpy(float)])
    X = np.column_stack([Xx, d[en].to_numpy(float)])
    Y = d[y].to_numpy(float)
    Pz = Z @ np.linalg.pinv(Z.T @ Z) @ Z.T
    b = np.linalg.pinv(X.T @ Pz @ X) @ X.T @ Pz @ Y
    e = Y - X @ b
    rows = []
    over = len(iv) - len(en)
    if over > 0:
        a = np.linalg.lstsq(Z, e, rcond=None)[0]
        r2 = 1 - ((e - Z @ a) ** 2).sum() / ((e - e.mean()) ** 2).sum()
        J = n * r2
        rows.append(test_row(f"Sargan overidentification test, linear-probability 2SLS ({over} df)", float(J), float(stats.chi2.sf(J, over)),
                             "H0: the instruments are valid (uncorrelated with the error)", dist="chi2", df=over))
    else:
        rows.append(["Overidentification", None, None, "exactly identified: the instruments' validity cannot be tested"])
    for v in en:
        dv = d[v].to_numpy(float)
        r_full = dv - Z @ np.linalg.lstsq(Z, dv, rcond=None)[0]
        r_red = dv - Xx @ np.linalg.lstsq(Xx, dv, rcond=None)[0]
        pr2 = 1 - (r_full @ r_full) / (r_red @ r_red)
        rows.append([f"Partial R-squared of the excluded instruments for {v}", f(pr2, 4), None, "share of the endogenous variable's variation the instruments explain beyond the controls"])
    return [tests_table(rows, "Instrument diagnostics", "The probit model has no exact overidentification test; the linear-probability analogue is the usual check.")]


def choice_pre(df, s):
    y, alt_c, xa = s["y"], s.get("alt"), _as_list(s.get("xalt"))
    out = [descriptives(df, xa + _as_list(s.get("xcase")))]
    if alt_c in df:
        ch = pd.to_numeric(df[y], errors="coerce")
        g = df.assign(_c=ch).groupby(alt_c)
        rows = [[str(a), f(gg["_c"].sum() / ch.sum(), 4)] + [f(pd.to_numeric(gg[v], errors="coerce").mean(), 4) for v in xa] for a, gg in g]
        out.append(table("Market shares and mean attributes by alternative", ["Alternative", "Share chosen"] + [f"Mean {v}" for v in xa], rows,
                         "Alternatives chosen rarely carry little information about their constants."))
    v = collinearity(df, xa)
    if v:
        out.append(v)
    return out


def _case_halves(df, s):
    idv = s.get("id")
    if not idv or idv not in df:
        return []
    ids = sorted(df[idv].unique())
    a, b = set(ids[0::2]), set(ids[1::2])
    return [(f"Half of the choice situations ({len(a)})", df[df[idv].isin(a)].reset_index(drop=True), s),
            (f"Other half ({len(b)})", df[df[idv].isin(b)].reset_index(drop=True), s)]


def _unit_halves(df, s, key="id"):
    idv = s.get(key)
    if not idv or idv not in df:
        return _half_rows(df, s)
    ids = sorted(df[idv].unique())
    a, b = set(ids[0::2]), set(ids[1::2])
    return [(f"Half of the units ({len(a)})", df[df[idv].isin(a)].reset_index(drop=True), s),
            (f"Other half of the units ({len(b)})", df[df[idv].isin(b)].reset_index(drop=True), s)]


def _other(v, a, b):
    return b if (v or a) == a else a


# ---------- configs ----------

CONFIG = {
    "logit_probit": dict(pre=micro_pre, diag=binary_diag,
                         variants=lambda df, s: [alt(df, s, f"{_other(s.get('link'), 'logit', 'probit').title()} link", link=_other(s.get("link"), "logit", "probit")),
                                                 alt(df, s, "Robust (HC1) standard errors", cov="robust")] + _drop_last(df, s) + _half_rows(df, s)
                         + _without_influential(df, s, s["y"], _as_list(s.get("x")), s.get("link") or "logit"),
                         key=table_rows_key("Average marginal effects", 1, 6, se=True),
                         note="Average marginal effects under the other link, robust errors, one regressor fewer, halves of the sample and without influential observations."),
    "ordered": dict(pre=micro_pre, diag=ordered_diag,
                    variants=lambda df, s: [alt(df, s, f"{_other(s.get('link'), 'logit', 'probit').title()} link", link=_other(s.get("link"), "logit", "probit")),
                                            alt(df, s, "Robust (HC1) standard errors", cov="robust")] + _drop_last(df, s) + _half_rows(df, s),
                    key=table_rows_key("Average marginal effects", 2, 6, name_cols=2, se=True),
                    note="Effects on each category under the other link, robust errors, one regressor fewer and halves of the sample. Coefficients change scale with the link; marginal effects do not."),
    "multinomial": dict(pre=micro_pre, diag=multinomial_diag, variants=lambda df, s: _drop_last(df, s) + _half_rows(df, s),
                        key=table_rows_key("Average marginal effects", 2, 6, name_cols=2),
                        note="Average marginal effects with one regressor fewer and on halves of the sample."),
    "tobit": dict(pre=lambda df, s: micro_pre(df, s, dist=False) + [table("Censoring", ["Measure", "Value"],
                                                                            [["Observations at or below the lower limit", int((pd.to_numeric(df[s["y"]], errors="coerce") <= float(s.get("lower") or 0)).sum())],
                                                                             ["Share", f((pd.to_numeric(df[s["y"]], errors="coerce") <= float(s.get("lower") or 0)).mean(), 4)]],
                                                                            "Heavy censoring makes the normality and homoskedasticity assumptions carry much of the estimate.")],
                  diag=tobit_diag, variants=lambda df, s: _drop_last(df, s) + _half_rows(df, s) + _trim_top(df, s, s["y"]),
                  key=both(coef_key(5), summary_key(["Sigma"])),
                  note="Coefficients with one regressor fewer, on halves of the sample and without the top 1% of the outcome."),
    "heckman": dict(pre=lambda df, s: micro_pre(df, s, y=s["y"], xs=list(dict.fromkeys(_as_list(s.get("x")) + _as_list(s.get("z")))), dist=False)
                    + [outcome_distribution(df, s["sel"], f"Selection indicator {s['sel']}")],
                    diag=heckman_diag,
                    variants=lambda df, s: [alt(df, s, f"Without {z} in the selection equation", z=[w for w in _as_list(s.get("z")) if w != z])
                                            for z in [z for z in _as_list(s.get("z")) if z not in _as_list(s.get("x"))][:3]] + _half_rows(df, s),
                    key=both(coef_key(3), summary_key(["rho", "sigma"])),
                    note="Outcome coefficients and the selection correlation without each excluded variable and on halves of the sample."),
    "count": dict(pre=micro_pre, diag=count_diag,
                  variants=lambda df, s: [alt(df, s, "Poisson" if (s.get("family") or "poisson") == "negbin" else "Negative binomial",
                                              family="poisson" if (s.get("family") or "poisson") == "negbin" else "negbin"),
                                          alt(df, s, "Model-based standard errors" if (s.get("cov") or "robust") == "robust" else "Robust standard errors",
                                              cov="model" if (s.get("cov") or "robust") == "robust" else "robust")]
                  + _drop_last(df, s) + _half_rows(df, s) + _trim_top(df, s, s["y"]),
                  key=table_rows_key("Incidence-rate ratios", 1, 6, se=True),
                  note="Incidence-rate ratios under the other distribution, other errors, one regressor fewer, halves of the sample and without the top 1% of counts."),
    "zero_count": dict(pre=micro_pre, diag=lambda df, s, base: [dict(t, title=t["title"].replace("the count model", "the standard count model (no zero process)")) for t in count_diag(df, dict(s, family="negbin"), base)],
                       variants=lambda df, s: [alt(df, s, lb, model=m) for m, lb in
                                                              (("zip", "Zero-inflated Poisson"), ("zinb", "Zero-inflated negative binomial"),
                                                               ("hurdle_poisson", "Poisson hurdle"), ("hurdle_nb", "Negative-binomial hurdle")) if m != (s.get("model") or "zinb")]
                       + _drop_last(df, s, "z") + _half_rows(df, s),
                       key=both(table_rows_key("Average marginal effects", 1, 5), summary_key(["AIC"])),
                       note="Average marginal effects and AIC under the other zero models, one inflation variable fewer and on halves of the sample."),
    "glm": dict(pre=micro_pre, diag=glm_diag,
                variants=lambda df, s: ([alt(df, s, "Probit link", link="probit"), alt(df, s, "Complementary log-log link", link="cloglog")] if (s.get("family") or "binomial") == "binomial" else [])
                + [alt(df, s, "Model-based standard errors" if (s.get("cov") or "robust") == "robust" else "Robust standard errors", cov="model" if (s.get("cov") or "robust") == "robust" else "robust")]
                + _drop_last(df, s) + _half_rows(df, s),
                key=table_rows_key("Average marginal effects", 1, 6, se=True),
                note="Average marginal effects under other links, other errors, one regressor fewer and on halves of the sample."),
    "systems": dict(pre=lambda df, s: micro_pre(df, s, y=s.get("y1"), xs=list(dict.fromkeys(sum([_as_list(s.get(f"x{i}")) for i in range(1, 5)], [])))
                                                + [s.get(f"y{i}") for i in range(2, 5) if s.get(f"y{i}")], dist=False),
                    diag=systems_diag,
                    variants=lambda df, s: [alt(df, s, lb, estimator=e) for e, lb in (("ols", "Equation-by-equation OLS"), ("sur", "SUR"), ("3sls", "Three-stage least squares"))
                                            if e != (s.get("estimator") or "sur") and (e != "3sls" or s.get("inst"))]
                    + ([alt(df, s, "Iterated to maximum likelihood", iterate="yes")] if (s.get("iterate") or "no") == "no" else [])
                    + _drop_last(df, s, "x1", 1) + _half_rows(df, s),
                    key=lambda r, s: [(f"{s.get('y1')}: {k}", v) for k, v in coef_key(3)(r, s)] + [(f"{s.get('y2')}: {k}", v) for k, v in table_rows_key("Equation 2", 1, 4)(r, s) if not k.startswith("const")],
                    note="Coefficients of the first two equations under other estimators, one regressor fewer and on halves of the sample."),
    "paneldiscrete": dict(pre=paneldiscrete_pre,
                          variants=lambda df, s: [alt(df, s, lb, estimator=e) for e, lb in (("pooled", "Pooled (clustered errors)"),
                                                                                             ("cre", "Correlated random effects"), ("fe", "Fixed effects (conditional logit)"))
                                                  if e != (s.get("estimator") or "cre") and (e != "fe" or (s.get("link") or "logit") == "logit")]
                          + [alt(df, s, f"{_other(s.get('link'), 'logit', 'probit').title()} link", link=_other(s.get("link"), "logit", "probit"))]
                          + _unit_halves(df, s),
                          key=coef_key(5),
                          note="Coefficients under the other panel estimators, the other link and on halves of the units. Logit and probit coefficients differ in scale by about 1.6."),
    "ivprobit": dict(pre=lambda df, s: micro_pre(df, s, xs=_as_list(s.get("x")) + _as_list(s.get("endog")) + _as_list(s.get("inst"))),
                     diag=ivprobit_diag,
                     variants=lambda df, s: [alt(df, s, "Maximum likelihood" if (s.get("estimator") or "cf") == "cf" else "Control function",
                                                 estimator="mle" if (s.get("estimator") or "cf") == "cf" else "cf")]
                     + ([alt(df, s, f"Only {v} as instrument", inst=[v]) for v in _as_list(s.get("inst"))] if len(_as_list(s.get("inst"))) > len(_as_list(s.get("endog"))) else [])
                     + _drop_last(df, s) + _half_rows(df, s),
                     key=table_rows_key("Average structural effects", 1, 6),
                     note="Average structural effects under the other estimator, one instrument at a time, one control fewer and on halves of the sample."),
    "choice": dict(pre=choice_pre,
                   variants=lambda df, s: ([alt(df, s, "Without alternative-specific constants", asc="no")] if (s.get("asc") or "yes") == "yes" else [])
                   + [alt(df, s, f"Without {v}", xalt=[w for w in _as_list(s.get("xalt")) if w != v]) for v in _as_list(s.get("xalt"))[::-1][:2]
                      if len(_as_list(s.get("xalt"))) > 1 and v != s.get("numeraire")]
                   + _case_halves(df, s),
                   key=coef_key(5, skip_const=False),
                   note="Attribute coefficients without the alternative constants, with one attribute fewer and on halves of the choice situations."),
}

for _c in CONFIG.values():
    _c["add_only"] = True
