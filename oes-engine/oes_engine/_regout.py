"""Full regression output for least-squares models: header, analysis of variance, statistics and residual tests.

    regression_output(res, y, method, cov_label, robust_res)  -> list of tables (header, ANOVA, statistics)
    diagnostics(res, lags)                                     -> rows for the tests table; detailed reports recorded

Each residual test is reported with the F version and the Obs*R-squared (LM) version with their
distributions, the null and alternative hypotheses, and the test equation (the auxiliary regression).
"""
import numpy as np
from scipy import stats

from .core import coef_table, f, report_test, table, test_row


def _aux(yv, Z, names, title):
    """OLS of yv on Z (Z includes a constant column first). Returns (r2, ssr, table)."""
    import statsmodels.api as sm
    r = sm.OLS(yv, Z).fit()
    t = coef_table(names, r.params, r.bse, df=r.df_resid, title=title,
                   note=f"R-squared {f(r.rsquared, 4)}; adjusted {f(r.rsquared_adj, 4)}; observations {int(r.nobs)}; S.E. of regression {f(np.sqrt(r.scale), 4)}.")
    return r, t


def _xnames(res):
    n = list(getattr(res.model, "exog_names", []) or [])
    return n if len(n) == res.model.exog.shape[1] else [f"x{i}" for i in range(res.model.exog.shape[1])]


def regression_output(res, y, method="Least Squares", cov_label="conventional", robust_res=None):
    e = np.asarray(res.resid, float)
    yv = np.asarray(res.model.endog, float)
    n, k = res.model.exog.shape
    from statsmodels.stats.stattools import durbin_watson
    ssr = float(e @ e)
    tss = float(((yv - yv.mean()) ** 2).sum())
    ess = tss - ssr
    dfm, dfr = k - 1, n - k
    llf = float(res.llf)
    head = table("Estimation summary", ["Item", "Value"], [
        ["Dependent variable", y], ["Method", method], ["Included observations", n],
        ["Regressors (incl. constant)", k], ["Coefficient covariance", cov_label]])
    anova = table("Analysis of variance", ["Source", "SS", "df", "MS"], [
        ["Model", f(ess, 6), dfm, f(ess / dfm, 6) if dfm else None],
        ["Residual", f(ssr, 6), dfr, f(ssr / dfr, 6)],
        ["Total", f(tss, 6), n - 1, f(tss / (n - 1), 6)]],
        f"F({dfm}, {dfr}) = {f(res.fvalue, 4)}, Prob > F = {f(res.f_pvalue, 4)}; Root MSE = {f(np.sqrt(ssr / dfr), 6)} (conventional).")
    aic, sc = -2 * llf / n + 2 * k / n, -2 * llf / n + k * np.log(n) / n
    hq = -2 * llf / n + 2 * k * np.log(np.log(n)) / n
    rows = [["R-squared", f(res.rsquared, 6), "Mean dependent var", f(yv.mean(), 6)],
            ["Adjusted R-squared", f(res.rsquared_adj, 6), "S.D. dependent var", f(yv.std(ddof=1), 6)],
            ["S.E. of regression", f(np.sqrt(ssr / dfr), 6), "Akaike info criterion", f(aic, 6)],
            ["Sum squared resid", f(ssr, 6), "Schwarz criterion", f(sc, 6)],
            ["Log likelihood", f(llf, 4), "Hannan-Quinn criter.", f(hq, 6)],
            ["F-statistic", f(res.fvalue, 4), "Durbin-Watson stat", f(durbin_watson(e), 6)],
            ["Prob(F-statistic)", f(res.f_pvalue, 6), "Root MSE", f(np.sqrt(ssr / n), 6)]]
    if robust_res is not None and dfm:
        try:
            R = np.eye(k)[1:]
            w = robust_res.f_test(R)
            rows.append(["Wald F-statistic (robust)", f(float(np.squeeze(w.fvalue)), 4), "Prob(Wald F-statistic)", f(float(w.pvalue), 6)])
        except Exception:
            pass
    st = table("Regression statistics", ["Statistic", "Value", "Statistic", "Value"], rows,
               "Information criteria per observation: AIC = -2 lnL/n + 2k/n. Root MSE here is sqrt(SSR/n).")
    return [head, anova, st]


def _crit(dist, df):
    out = []
    for a in (0.10, 0.05, 0.01):
        if dist == "chi2":
            out.append(stats.chi2.ppf(1 - a, df))
        elif dist == "F":
            out.append(stats.f.ppf(1 - a, *df))
    return out


def _rep(name, h0, h1, rows, aux=None, extra=None, main=None, covers=None):
    """rows: [label, stat, dist, df, p]. main: index of the row the decision is based on."""
    report_test(name=name, h0=h0, h1=h1, aux=aux, extra=extra or [], covers=covers,
                rows=[{"label": l, "stat": float(s), "dist": d, "df": df, "p": float(p), "crit": [float(c) for c in _crit(d, df)]}
                      for l, s, d, df, p in rows], main=main or 0)


def _rep_for(covers):
    """_rep bound to the name of the summary-table row the report details."""
    return lambda *a, **k: _rep(*a, covers=covers, **k)


def diagnostics(res, lags=4):
    """Detailed residual tests for an OLS result; returns rows for the summary tests table."""
    from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_arch, het_breuschpagan, het_white, linear_reset
    from statsmodels.stats.stattools import durbin_watson, jarque_bera
    import statsmodels.api as sm
    e = np.asarray(res.resid, float)
    X = np.asarray(res.model.exog, float)
    n, k = X.shape
    xn = _xnames(res)
    rows = []
    # Breusch-Godfrey ----------------------------------------------------------------------------------------
    try:
        lm, lmp, F, Fp = acorr_breusch_godfrey(res, nlags=lags)
        L = np.column_stack([np.r_[np.zeros(j), e[:-j]] for j in range(1, lags + 1)])
        _, aux = _aux(e, np.column_stack([X, L]), xn + [f"RESID(-{j})" for j in range(1, lags + 1)],
                      "Test equation: dependent variable RESID (pre-sample residuals set to zero)")
        _rep_for(f"Breusch-Godfrey serial correlation ({lags} lags)")(f"Breusch-Godfrey serial correlation LM test ({lags} lags)", f"no serial correlation at up to {lags} lags",
             f"serial correlation of order 1 to {lags}",
             [("F-statistic", F, "F", (lags, n - k - lags), Fp), ("Obs*R-squared", lm, "chi2", lags, lmp)], aux, main=1)
        rows.append(test_row(f"Breusch-Godfrey serial correlation ({lags} lags)", lm, lmp, "H0: no serial correlation", dist="chi2", df=lags))
    except Exception:
        pass
    # Breusch-Pagan-Godfrey -----------------------------------------------------------------------------------
    try:
        lm, lmp, F, Fp = het_breuschpagan(e, X)
        r_aux, aux = _aux(e ** 2, X, xn, "Test equation: dependent variable RESID^2")
        s2 = float(e @ e) / n
        sess = float(((r_aux.fittedvalues - (e ** 2).mean()) ** 2).sum()) / (2 * s2 ** 2)
        _rep_for("Breusch-Pagan heteroskedasticity")("Heteroskedasticity test: Breusch-Pagan-Godfrey", "homoskedasticity (constant variance)",
             "the variance depends on the regressors",
             [("F-statistic", F, "F", (k - 1, n - k), Fp), ("Obs*R-squared", lm, "chi2", k - 1, lmp),
              ("Scaled explained SS", sess, "chi2", k - 1, stats.chi2.sf(sess, k - 1))], aux, main=1,
             extra=[["Note", "Obs*R-squared is Koenker's studentised version (robust to non-normal errors); the scaled explained SS is the original Breusch-Pagan statistic, which assumes normality."]])
        rows.append(test_row("Breusch-Pagan heteroskedasticity", lm, lmp, "H0: constant variance", dist="chi2", df=k - 1))
    except Exception:
        pass
    # White ---------------------------------------------------------------------------------------------------
    try:
        if 1 < k <= 8:
            lm, lmp, F, Fp = het_white(e, X)
            Z = [np.ones(n)]
            zn = ["const"]
            cols = list(range(1, k))
            for a_i, a in enumerate(cols):
                for b in cols[a_i:]:
                    Z.append(X[:, a] * X[:, b])
                    zn.append(f"{xn[a]}^2" if a == b else f"{xn[a]}*{xn[b]}")
            Z = np.column_stack([np.column_stack(Z), X[:, 1:]])
            zn = zn + xn[1:]
            q = Z.shape[1] - 1
            _, aux = _aux(e ** 2, Z, zn, "Test equation: dependent variable RESID^2 (levels, squares and cross products)")
            _rep_for(f"White heteroskedasticity ({q} df)")("Heteroskedasticity test: White (with cross terms)", "homoskedasticity", "heteroskedasticity of unknown form",
                 [("F-statistic", F, "F", (q, n - q - 1), Fp), ("Obs*R-squared", lm, "chi2", q, lmp)], aux, main=1)
            rows.append(test_row(f"White heteroskedasticity ({q} df)", lm, lmp, "H0: constant variance", dist="chi2", df=q))
    except Exception:
        pass
    # ARCH ----------------------------------------------------------------------------------------------------
    try:
        lm, lmp, F, Fp = het_arch(e, nlags=lags)
        e2 = e ** 2
        Y2 = e2[lags:]
        Z = np.column_stack([np.ones(len(Y2))] + [e2[lags - j:-j] for j in range(1, lags + 1)])
        _, aux = _aux(Y2, Z, ["const"] + [f"RESID^2(-{j})" for j in range(1, lags + 1)], "Test equation: dependent variable RESID^2")
        _rep_for(f"ARCH LM ({lags} lags)")(f"Heteroskedasticity test: ARCH ({lags} lags)", "no ARCH effects", f"ARCH of order 1 to {lags}",
             [("F-statistic", F, "F", (lags, len(Y2) - lags - 1), Fp), ("Obs*R-squared", lm, "chi2", lags, lmp)], aux, main=1)
        rows.append(test_row(f"ARCH LM ({lags} lags)", lm, lmp, "H0: no ARCH effects", dist="chi2", df=lags))
    except Exception:
        pass
    # Jarque-Bera ---------------------------------------------------------------------------------------------
    jb, jbp, skew, kurt = jarque_bera(e)
    _rep_for("Jarque-Bera normality")("Normality test: Jarque-Bera", "the residuals are normally distributed", "the residuals are not normal",
         [("Jarque-Bera", jb, "chi2", 2, jbp)],
         extra=[["Mean", float(e.mean())], ["Median", float(np.median(e))], ["Maximum", float(e.max())], ["Minimum", float(e.min())],
                ["Std. dev.", float(e.std(ddof=1))], ["Skewness", float(skew)], ["Kurtosis (normal = 3)", float(kurt)], ["Observations", int(n)]])
    rows.append(test_row("Jarque-Bera normality", jb, jbp, "H0: normal errors", dist="chi2", df=2))
    # Ramsey RESET --------------------------------------------------------------------------------------------
    try:
        rs = linear_reset(res, power=3, use_f=True)
        yv = np.asarray(res.model.endog, float)
        fit = np.asarray(res.fittedvalues, float)
        Zu = np.column_stack([X, fit ** 2, fit ** 3])
        ru, aux = _aux(yv, Zu, xn + ["FITTED^2", "FITTED^3"], "Unrestricted test equation")
        LR = n * np.log(float(e @ e) / ru.ssr)
        Fv, dfd = float(np.squeeze(rs.fvalue)), n - k - 2
        _rep_for("Ramsey RESET (powers 2-3)")("Ramsey RESET test (powers 2 and 3 of fitted values)", "correct functional form (no omitted nonlinearity)",
             "the model is misspecified",
             [("F-statistic", Fv, "F", (2, dfd), float(rs.pvalue)), ("Likelihood ratio", LR, "chi2", 2, stats.chi2.sf(LR, 2))], aux, main=0)
        rows.append(test_row("Ramsey RESET (powers 2-3)", Fv, float(rs.pvalue), "H0: correct functional form", dist="F", df=(2, dfd)))
    except Exception:
        pass
    rows.append(["Durbin-Watson", f(durbin_watson(e), 4), None, "about 2 means no first-order autocorrelation"])
    return rows
