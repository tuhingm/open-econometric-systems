"""Full chains for the Statistics Division (batch 10).

The model's own tables stay first and unchanged: most of these procedures already report their assumption checks.
After them come the steps a paper reports around a statistical test or model: pre-tests on the data (descriptives,
normality within each group, outliers by the interquartile-range rule, censoring for survival data, multivariate
outliers), a check by a test with other assumptions where the model reports none (the rank-based counterpart of a
parametric test, the parametric counterpart of a rank test), and a robustness table that re-runs the procedure with one
change per row: another option, a variable fewer, the data without outliers, a log scale, or halves of the sample."""
import re

import numpy as np
import pandas as pd
from scipy import stats

from .core import f, table, test_row, tests_table
from .wf_upgrade import _as_list, _strip, alt
from .wf_upgrade_micro import _drop_last, both, descriptives, summary_key, table_rows_key


def _num(df, cols):
    return df[[c for c in cols if c in df]].apply(pd.to_numeric, errors="coerce")


def _outliers(v):
    v = pd.to_numeric(v, errors="coerce").dropna()
    q1, q3 = v.quantile(0.25), v.quantile(0.75)
    w = 1.5 * (q3 - q1)
    return int(((v < q1 - w) | (v > q3 + w)).sum())


def normality_by_group(df, y, group):
    rows = []
    for g, d in df.groupby(group):
        v = pd.to_numeric(d[y], errors="coerce").dropna()
        if len(v) >= 3:
            w = stats.shapiro(v.to_numpy()[:5000])
            rows.append([str(g), len(v), f(w.statistic, 4), f(w.pvalue, 4), f(stats.skew(v), 3), _outliers(v)])
    return table(f"Normality and outliers of {y} within each group", ["Group", "n", "Shapiro-Wilk W", "p-value", "Skewness", "Outliers (1.5 IQR rule)"], rows,
                 "Normal data within each group is what the F and t tests assume; with large groups mild departures matter little, outliers matter more.")


def outlier_table(df, cols):
    rows = [[v, int(pd.to_numeric(df[v], errors="coerce").notna().sum()), _outliers(df[v])] for v in cols if v in df]
    return table("Outliers by the interquartile-range rule", ["Variable", "n", "Outside 1.5 IQR of the quartiles"], rows,
                 "Outliers can drive means, variances and correlations; the robustness table re-runs the analysis without them.")


def mv_outliers(df, cols):
    d = _num(df, cols).dropna()
    if len(d) <= len(cols) + 2:
        return None
    X = d.to_numpy(float) - d.mean().to_numpy()
    S = np.cov(X, rowvar=False)
    m = np.einsum("ij,jk,ik->i", X, np.linalg.pinv(S), X)
    cut = stats.chi2.ppf(0.999, len(cols))
    k = int((m > cut).sum())
    return table("Multivariate outliers (squared Mahalanobis distance)", ["Measure", "Value"],
                 [["Observations", len(d)], [f"Beyond the 0.999 chi-square quantile ({f(cut, 2)})", k], ["Largest distance", f(m.max(), 3)]],
                 "Multivariate outliers distort covariance-based procedures (MANOVA, discriminant, canonical and factor analysis).")


def group_pre(y_of, g_of, extra=lambda s: []):
    def pre(df, s):
        y, g = y_of(s), g_of(s)
        out = [descriptives(df, [y] + extra(s))]
        if g and g in df:
            out.append(normality_by_group(df, y, g))
        return out
    return pre


def _without_outliers(df, s, cols, by=None):
    keep = pd.Series(True, index=df.index)
    for c in cols:
        if c not in df:
            continue
        if by and by in df:
            for _, d in df.groupby(by):
                v = pd.to_numeric(d[c], errors="coerce")
                q1, q3 = v.quantile(0.25), v.quantile(0.75)
                w = 1.5 * (q3 - q1)
                keep[d.index] &= ~((v < q1 - w) | (v > q3 + w))
        else:
            v = pd.to_numeric(df[c], errors="coerce")
            q1, q3 = v.quantile(0.25), v.quantile(0.75)
            w = 1.5 * (q3 - q1)
            keep &= ~((v < q1 - w) | (v > q3 + w))
    n = int((~keep).sum())
    if n == 0 or n > 0.2 * len(df):
        return []
    return [(f"Without {n} outlier{'s' if n > 1 else ''} (1.5 IQR rule)", df[keep].reset_index(drop=True), s)]


def _log_y(df, s, y):
    v = pd.to_numeric(df[y], errors="coerce")
    if not (v > 0).all():
        return []
    return [(f"{y} on the log scale", df.assign(**{y: np.log(v)}), s)]


def _halves(df, s, by=None):
    if by and by in df:
        ids = sorted(df[by].unique(), key=str)
        a, b = set(ids[0::2]), set(ids[1::2])
        return [(f"Half of the {by} units ({len(a)})", df[df[by].isin(a)].reset_index(drop=True), s),
                (f"Other half ({len(b)})", df[df[by].isin(b)].reset_index(drop=True), s)]
    idx = np.arange(len(df))
    return [("Odd-numbered observations", df.iloc[idx % 2 == 1].reset_index(drop=True), s), ("Even-numbered observations", df.iloc[idx % 2 == 0].reset_index(drop=True), s)]


def _strat_halves(df, s, group):
    """Alternate observations within each group, so both halves keep every group."""
    pos = df.groupby(group).cumcount()
    return [("Odd-numbered observations within each group", df[pos % 2 == 1].reset_index(drop=True), s),
            ("Even-numbered observations within each group", df[pos % 2 == 0].reset_index(drop=True), s)]


def _groups(df, y, g):
    return [pd.to_numeric(d[y], errors="coerce").dropna().to_numpy() for _, d in df.groupby(g)]


def rank_check(kind):
    """The test with the other assumptions: rank-based for a parametric test, parametric for a rank test."""
    def diag(df, s, base):
        rows = []
        if kind == "oneway":
            gs = _groups(df, s["y"], s["group"])
            kw = stats.kruskal(*gs)
            rows.append(test_row(f"Kruskal-Wallis ({len(gs) - 1} df)", float(kw.statistic), float(kw.pvalue), "rank-based: no normality assumed", dist="chi2", df=len(gs) - 1))
            if kind == "oneway" and len(gs) >= 2:
                al = stats.alexandergovern(*gs)
                rows.append(test_row("Alexander-Govern", float(al.statistic), float(al.pvalue), "unequal variances allowed", dist="chi2", df=len(gs) - 1))
        elif kind == "kruskal":
            gs = _groups(df, s["y"], s["group"])
            a = stats.f_oneway(*gs)
            rows.append(test_row("One-way ANOVA F", float(a.statistic), float(a.pvalue), "assumes normal data with equal variances", dist="F"))
            al = stats.alexandergovern(*gs)
            rows.append(test_row("Alexander-Govern (Welch-type)", float(al.statistic), float(al.pvalue), "normal data, unequal variances allowed", dist="chi2", df=len(gs) - 1))
        elif kind == "mann_whitney":
            gs = _groups(df, s["y"], s["group"])
            t = stats.ttest_ind(gs[0], gs[1], equal_var=False)
            rows.append(test_row("Welch two-sample t test", float(t.statistic), float(t.pvalue), "parametric counterpart (difference in means)", dist="t"))
            bm = stats.brunnermunzel(gs[0], gs[1])
            rows.append(test_row("Brunner-Munzel", float(bm.statistic), float(bm.pvalue), "rank test valid under unequal variances"))
        elif kind == "wilcoxon":
            d = (pd.to_numeric(df[s["x1"]], errors="coerce") - pd.to_numeric(df[s["x2"]], errors="coerce") - float(s.get("mu0") or 0)).dropna()
            t = stats.ttest_1samp(d, 0)
            rows.append(test_row("Paired t test", float(t.statistic), float(t.pvalue), "parametric counterpart (mean difference)", dist="t"))
            nz = d[d != 0]
            k = int((nz > 0).sum())
            rows.append(test_row("Sign test", k, float(stats.binomtest(k, len(nz)).pvalue), f"{k} positive of {len(nz)} non-zero differences; no symmetry assumed"))
            sw = stats.shapiro(d.to_numpy()) if len(d) >= 3 else None
            if sw:
                rows.append(test_row("Shapiro-Wilk on the differences", float(sw.statistic), float(sw.pvalue), "H0: normal differences (the paired t test's assumption)"))
        elif kind == "friedman":
            w = df.pivot_table(index=s["subject"], columns=s["treatment"], values=s["y"], aggfunc="mean").dropna()
            Y = w.to_numpy(float)
            n, k = Y.shape
            gm = Y.mean()
            ssb = n * ((Y.mean(0) - gm) ** 2).sum()
            sss = k * ((Y.mean(1) - gm) ** 2).sum()
            sse = ((Y - gm) ** 2).sum() - ssb - sss
            F = (ssb / (k - 1)) / (sse / ((k - 1) * (n - 1)))
            rows.append(test_row(f"Repeated-measures ANOVA F ({k - 1}, {(k - 1) * (n - 1)} df)", float(F), float(stats.f.sf(F, k - 1, (k - 1) * (n - 1))),
                                 "parametric counterpart, sphericity assumed", dist="F"))
        elif kind == "kendall":
            d = _num(df, [s["x"], s["y"]]).dropna()
            r = stats.pearsonr(d[s["x"]], d[s["y"]])
            rows.append(test_row("Pearson correlation", float(r.statistic), float(r.pvalue), "linear association; assumes bivariate normality"))
            for v in (s["x"], s["y"]):
                sw = stats.shapiro(d[v].to_numpy()[:5000])
                rows.append(test_row(f"Shapiro-Wilk, {v}", float(sw.statistic), float(sw.pvalue), "H0: normal"))
        elif kind == "rm":
            w = df.pivot_table(index=s["subject"], columns=s["within"], values=s["y"], aggfunc="mean").dropna()
            fr = stats.friedmanchisquare(*[w[c].to_numpy() for c in w.columns])
            rows.append(test_row(f"Friedman test ({w.shape[1] - 1} df)", float(fr.statistic), float(fr.pvalue), "rank-based: no normality or sphericity assumed", dist="chi2", df=w.shape[1] - 1))
        elif kind == "ancova":
            import statsmodels.formula.api as smf
            d = df[[s["y"], s["group"]] + _as_list(s.get("covariates"))].dropna().copy()
            for c in [s["y"]] + _as_list(s.get("covariates")):
                d[c] = stats.rankdata(pd.to_numeric(d[c], errors="coerce"))
            cov = " + ".join(f"Q('{c}')" for c in _as_list(s.get("covariates")))
            full = smf.ols(f"Q('{s['y']}') ~ C(Q('{s['group']}')) + {cov}", d).fit()
            red = smf.ols(f"Q('{s['y']}') ~ {cov}", d).fit()
            F = ((red.ssr - full.ssr) / (full.df_model - red.df_model)) / (full.ssr / full.df_resid)
            rows.append(test_row("Rank ANCOVA (Quade / Conover-Iman), group effect", float(F), float(stats.f.sf(F, full.df_model - red.df_model, full.df_resid)),
                                 "ANCOVA on ranks: robust to non-normal errors and outliers", dist="F"))
            rows.append(test_row("Shapiro-Wilk on the ANCOVA residuals (original scale)", *_sw_resid(df, s), "H0: normal residuals"))
        elif kind == "twoway":
            import statsmodels.formula.api as smf
            a, b = s["factor_a"], s["factor_b"]
            d = df[[s["y"], a, b]].dropna()
            r = smf.ols(f"Q('{s['y']}') ~ C(Q('{a}')) * C(Q('{b}'))", d).fit()
            sw = stats.shapiro(r.resid.to_numpy()[:5000])
            rows.append(test_row("Shapiro-Wilk on the residuals", float(sw.statistic), float(sw.pvalue), "H0: normal residuals"))
            for fac in (a, b):
                kw = stats.kruskal(*_groups(d, s["y"], fac))
                rows.append(test_row(f"Kruskal-Wallis for {fac} (ignoring the other factor)", float(kw.statistic), float(kw.pvalue), "rank-based check of the main effect", dist="chi2"))
        return [tests_table(rows, "Check by a test with other assumptions",
                            "If the two tests agree, the conclusion does not hinge on the distributional assumptions of either.")] if rows else []
    return diag


def _sw_resid(df, s):
    import statsmodels.formula.api as smf
    d = df[[s["y"], s["group"]] + _as_list(s.get("covariates"))].dropna()
    cov = " + ".join(f"Q('{c}')" for c in _as_list(s.get("covariates")))
    r = smf.ols(f"Q('{s['y']}') ~ C(Q('{s['group']}')) + {cov}", d).fit()
    sw = stats.shapiro(r.resid.to_numpy()[:5000])
    return float(sw.statistic), float(sw.pvalue)


def survival_pre(df, s, covs=None):
    t, e = s["time"], s["event"]
    out = [descriptives(df, [t] + (covs if covs is not None else _as_list(s.get("covariates"))))]
    ev = pd.to_numeric(df[e], errors="coerce")
    rows = [["Subjects", int(ev.notna().sum())], ["Events", int((ev > 0).sum())], ["Censored", int((ev == 0).sum())], ["Share censored", f((ev == 0).mean(), 4)]]
    if s.get("cause") not in (None, ""):
        rows.insert(2, [f"Events of cause {s['cause']}", int((ev == float(s["cause"])).sum())])
    out.append(table("Events and censoring", ["Measure", "Value"], rows,
                     "Heavy censoring makes the tail of the survival curve and the hazard ratios imprecise; at least 10 events per covariate is the usual rule."))
    return out


def _drop_line(model, pattern):
    return "\n".join(l for l in model.splitlines() if not re.search(pattern, l))


def meta_pre(df, s):
    cols = [c for c in (s.get("ev1"), s.get("n1"), s.get("ev2"), s.get("n2"), s.get("y"), s.get("se"), s.get("m1"), s.get("m2")) if c and c in df]
    return [descriptives(df, cols)]


def _without_largest_study(df, s):
    n = None
    for c in (s.get("n1"), s.get("n2")):
        if c and c in df:
            n = pd.to_numeric(df[c], errors="coerce") + (n if n is not None else 0)
    if n is None and s.get("se") in df:
        n = 1 / pd.to_numeric(df[s["se"]], errors="coerce") ** 2
    if n is None:
        return []
    i = n.idxmax()
    lab = df.loc[i, s["study"]] if s.get("study") in df else i
    return [(f"Without the largest study ({lab})", df.drop(index=i).reset_index(drop=True), s)]


def _drop_one_of(df, s, key, n=2, min_left=2):
    xs = _as_list(s.get(key))
    if len(xs) <= min_left:
        return []
    return [alt(df, s, f"Without {v}", **{key: [w for w in xs if w != v]}) for v in xs[::-1][:n]]


def _toggle(s, key, a, b, default):
    cur = str(s.get(key) or default)
    return b if cur == a else a


S = summary_key

CONFIG = {
    # ---------- analysis of variance ----------
    "stat_anova1": dict(pre=group_pre(lambda s: s["y"], lambda s: s["group"]), diag=rank_check("oneway"),
                        variants=lambda df, s: _without_outliers(df, s, [s["y"]], s["group"]) + _log_y(df, s, s["y"]) + _strat_halves(df, s, s["group"]),
                        key=S(["F", "p-value", "Eta squared", "Welch p"]),
                        note="The F test, its effect size and the Welch test without outliers, on the log scale and on halves of each group."),
    "stat_anova2": dict(pre=lambda df, s: [descriptives(df, [s["y"]])] + [normality_by_group(df, s["y"], s["factor_a"])], diag=rank_check("twoway"),
                        variants=lambda df, s: ([alt(df, s, f"Type {_toggle(s, 'ss_type', 'III', 'II', 'III')} sums of squares", ss_type=_toggle(s, "ss_type", "III", "II", "III"))]
                                                if df.groupby([s["factor_a"], s["factor_b"]]).size().nunique() > 1 else [])
                                               + [alt(df, s, "Main effects only" if (s.get("interaction") or "yes") == "yes" else "With the interaction",
                                                    interaction="no" if (s.get("interaction") or "yes") == "yes" else "yes")]
                        + _without_outliers(df, s, [s["y"]], s["factor_a"]) + _log_y(df, s, s["y"]),
                        key=table_rows_key("Two-way ANOVA", "F", 3),
                        note="F statistics with the other type of sums of squares (when the design is unbalanced), without the interaction, without outliers and on the log scale."),
    "stat_rm_anova": dict(pre=group_pre(lambda s: s["y"], lambda s: s["within"]), diag=rank_check("rm"),
                          variants=lambda df, s: _halves(df, s, s["subject"]) + _log_y(df, s, s["y"]),
                          key=S(["F", "p-value (used)", "Partial eta squared", "Greenhouse-Geisser epsilon"]),
                          note="The test on halves of the subjects and on the log scale; the sphericity corrections are in the table above."),
    "stat_ancova": dict(pre=group_pre(lambda s: s["y"], lambda s: s["group"], lambda s: _as_list(s.get("covariates"))), diag=rank_check("ancova"),
                        variants=lambda df, s: _without_outliers(df, s, [s["y"]], s["group"]) + _log_y(df, s, s["y"]) + _strat_halves(df, s, s["group"]),
                        key=S(["Group F", "Group p-value", "R-squared"]),
                        note="The group test without outliers, on the log scale and on halves of each group."),
    "stat_manova": dict(pre=lambda df, s: [descriptives(df, _as_list(s.get("y_vars")))] + [t for t in [mv_outliers(df, _as_list(s.get("y_vars")))] if t],
                        variants=lambda df, s: _drop_one_of(df, s, "y_vars") + _strat_halves(df, s, s["group"]),
                        key=S(["Wilks' lambda", "Approx. F", "p-value", "Pillai's trace"]),
                        note="The multivariate tests with one response fewer and on halves of each group."),
    "stat_mancova": dict(pre=lambda df, s: [descriptives(df, _as_list(s.get("y_vars")) + _as_list(s.get("covariates")))] + [t for t in [mv_outliers(df, _as_list(s.get("y_vars")))] if t],
                         variants=lambda df, s: _drop_one_of(df, s, "y_vars") + _drop_one_of(df, s, "covariates", 2, 1) + _strat_halves(df, s, s["group"]),
                         key=S(["Wilks' lambda (group)", "Approx. F", "p-value"]),
                         note="The group test with one response or covariate fewer and on halves of each group."),
    # ---------- nonparametric ----------
    "stat_mann_whitney": dict(pre=group_pre(lambda s: s["y"], lambda s: s["group"]), diag=rank_check("mann_whitney"),
                              variants=lambda df, s: [alt(df, s, "Without continuity correction" if (s.get("continuity") or "yes") == "yes" else "With continuity correction",
                                                          continuity="no" if (s.get("continuity") or "yes") == "yes" else "yes")]
                              + _without_outliers(df, s, [s["y"]], s["group"]) + _strat_halves(df, s, s["group"]),
                              key=S(["U", "p-value", "Rank-biserial r", "Hodges-Lehmann shift"]),
                              note="The test and its effect size without the continuity correction, without outliers and on halves of each group."),
    "stat_wilcoxon": dict(pre=lambda df, s: [descriptives(df.assign(_d=pd.to_numeric(df[s["x1"]], errors="coerce") - pd.to_numeric(df[s["x2"]], errors="coerce")), [s["x1"], s["x2"], "_d"])],
                          diag=rank_check("wilcoxon"),
                          variants=lambda df, s: [alt(df, s, "Pratt treatment of zero differences", zero_method="pratt") if (s.get("zero_method") or "wilcox") != "pratt" else alt(df, s, "Wilcoxon treatment of zeros", zero_method="wilcox"),
                                                  alt(df, s, "Without continuity correction" if (s.get("continuity") or "yes") == "yes" else "With continuity correction",
                                                      continuity="no" if (s.get("continuity") or "yes") == "yes" else "yes")],
                          key=S(["V", "z", "p-value", "Pseudomedian"]),
                          note="The test with the other treatment of zero differences and of the continuity correction (the sample is too small to split)."),
    "stat_kruskal": dict(pre=group_pre(lambda s: s["y"], lambda s: s["group"]), diag=rank_check("kruskal"),
                         variants=lambda df, s: _without_outliers(df, s, [s["y"]], s["group"]) + _strat_halves(df, s, s["group"]),
                         key=S(["H", "p-value", "Epsilon squared"]),
                         note="The test and its effect size without outliers and on halves of each group."),
    "stat_friedman": dict(pre=group_pre(lambda s: s["y"], lambda s: s["treatment"]), diag=rank_check("friedman"),
                          variants=lambda df, s: _halves(df, s, s["subject"]),
                          key=S(["Chi-square", "p-value", "Kendall's W"]),
                          note="The test and Kendall's W on halves of the subjects (ranks do not change under a monotone transform, so no log version is needed)."),
    "stat_kendall": dict(pre=lambda df, s: [descriptives(df, [s["x"], s["y"]]), outlier_table(df, [s["x"], s["y"]])], diag=rank_check("kendall"),
                         variants=lambda df, s: _without_outliers(df, s, [s["x"], s["y"]]) + _halves(df, s),
                         key=S(["Tau-b", "p-value", "Spearman rho"]),
                         note="Tau-b and Spearman's rho without outliers and on halves of the sample."),
    # ---------- multivariate ----------
    "stat_pca": dict(pre=lambda df, s: [descriptives(df, _as_list(s.get("vars"))), outlier_table(df, _as_list(s.get("vars")))],
                     variants=lambda df, s: [alt(df, s, "Covariance basis" if (s.get("basis") or "correlation") == "correlation" else "Correlation basis",
                                                 basis="covariance" if (s.get("basis") or "correlation") == "correlation" else "correlation")]
                     + _drop_one_of(df, s, "vars", 2, 2) + _halves(df, s) + _without_outliers(df, s, _as_list(s.get("vars"))),
                     key=S(["PC1 variance %", "Components retained", "KMO"]),
                     note="The share of the first component and the number retained on the other basis, with one variable fewer, on halves of the sample and without outliers."),
    "stat_efa": dict(pre=lambda df, s: [descriptives(df, _as_list(s.get("vars"))[:15])] + [t for t in [mv_outliers(df, _as_list(s.get("vars")))] if t],
                     variants=lambda df, s: [alt(df, s, "Promax (oblique) rotation" if (s.get("rotation") or "varimax") != "promax" else "Varimax rotation",
                                                 rotation="promax" if (s.get("rotation") or "varimax") != "promax" else "varimax")]
                     + [alt(df, s, f"{int(s.get('n_factors') or 2) + 1} factors", n_factors=int(s.get("n_factors") or 2) + 1)] + _halves(df, s),
                     key=lambda r, s: S(["RMSEA", "Chi-square"])(r, s) + [(f"{rw[0]}: loading on factor 1", rw[1]) for tb in r["tables"][:1] for rw in tb["rows"][:3]],
                     note="Fit and the first loadings with an oblique rotation, one factor more and on halves of the sample."),
    "stat_cfa": dict(pre=lambda df, s: [descriptives(df, sorted(set(re.findall(r"\bx\d+\b|\b[a-zA-Z_][\w.]*\b", s.get("model", ""))) & set(df.columns)))],
                     variants=lambda df, s: [alt(df, s, "Uncorrelated factors" if (s.get("correlated") or "yes") == "yes" else "Correlated factors",
                                                 correlated="no" if (s.get("correlated") or "yes") == "yes" else "yes")] + _halves(df, s),
                     key=S(["Chi-square", "CFI", "RMSEA", "SRMR"]),
                     note="Fit with uncorrelated factors and on halves of the sample (the identification choice changes no fit index, so it is not re-run)."),
    "stat_lda": dict(pre=lambda df, s: [descriptives(df, _as_list(s.get("vars")))] + [t for t in [mv_outliers(df, _as_list(s.get("vars")))] if t],
                     variants=lambda df, s: ([alt(df, s, "Equal priors" if (s.get("priors") or "proportional") == "proportional" else "Proportional priors",
                                                  priors="equal" if (s.get("priors") or "proportional") == "proportional" else "proportional")]
                                             if df[s["group"]].value_counts().nunique() > 1 else [])
                     + _drop_one_of(df, s, "vars", 2, 2) + _strat_halves(df, s, s["group"]),
                     key=S(["Resubstitution accuracy", "Cross-validated accuracy", "LD1 % of trace"]),
                     note="Accuracy with the other priors (when the classes differ in size), one variable fewer and on halves of each class."),
    "stat_cca": dict(pre=lambda df, s: [descriptives(df, _as_list(s.get("x_vars")) + _as_list(s.get("y_vars"))), outlier_table(df, _as_list(s.get("x_vars")) + _as_list(s.get("y_vars")))],
                     variants=lambda df, s: [(l, d, dict(sv, perms=min(int(sv.get("perms") or 499), 199))) for l, d, sv in
                                             _drop_one_of(df, s, "x_vars", 1, 1) + _drop_one_of(df, s, "y_vars", 1, 1) + _without_outliers(df, s, _as_list(s.get("x_vars")) + _as_list(s.get("y_vars")))],
                     key=S(["First canonical correlation", "Wilks' lambda", "Bartlett p-value (all pairs)"]),
                     note="The first canonical correlation and the test with one variable fewer in each set and without outliers (the sample is too small to split)."),
    "stat_ca": dict(pre=lambda df, s: [descriptives(df, _as_list(s.get("counts")))],
                    variants=lambda df, s: _drop_one_of(df, s, "counts", 2, 2) + ([(f"Without the row {df[s['row_var']].iloc[0]}", df.iloc[1:].reset_index(drop=True), s)] if len(df) > 3 else []),
                    key=S(["Total inertia", "Dim 1 inertia %", "Cramer's V"]),
                    note="Inertia with one column category fewer and without the first row category."),
    "stat_sem": dict(pre=lambda df, s: [descriptives(df, sorted(set(re.findall(r"\b[a-zA-Z_][\w.]*\b", s.get("model", ""))) & set(df.columns)))],
                     variants=lambda df, s: ([alt(df, s, "Without residual covariances", model=_drop_line(s["model"], r"~~"))] if "~~" in s.get("model", "") else []) + _halves(df, s),
                     key=lambda r, s: S(["Chi-square", "CFI", "RMSEA"])(r, s) + [(str(rw[0]), rw[1]) for tb in r["tables"] if _strip(tb["title"]).startswith("Regressions") for rw in tb["rows"][:3]],
                     note="Fit and the structural paths without the residual covariances and on halves of the sample."),
    # ---------- survival ----------
    "stat_km": dict(pre=lambda df, s: survival_pre(df, s, []),
                    variants=lambda df, s: [alt(df, s, lb, test=t) for t, lb in (("gehan", "Gehan-Breslow test"), ("peto", "Peto-Peto test"), ("logrank", "Log-rank test")) if t != (s.get("test") or "logrank")][:2]
                    + _halves(df, s),
                    key=lambda r, s: [("Test chi-square" if x["label"].endswith("chi-square") else x["label"], x["value"]) for x in r.get("summary", []) if x["label"] not in ("Subjects", "Events")][:2]
                    + [(f"{rw[0]}: median survival", rw[4]) for tb in r["tables"][:1] for rw in tb["rows"]],
                    note="The test of equal curves with other weightings of the event times and median survival on halves of the sample."),
    "stat_cox": dict(pre=survival_pre,
                     variants=lambda df, s: [alt(df, s, "Breslow ties" if (s.get("ties") or "efron") == "efron" else "Efron ties", ties="breslow" if (s.get("ties") or "efron") == "efron" else "efron")]
                     + _drop_last(df, s, "covariates", 2) + _halves(df, s),
                     key=table_rows_key("Cox proportional hazards", 2, 5),
                     note="Hazard ratios with the other handling of ties, one covariate fewer and on halves of the sample."),
    "stat_aft": dict(pre=survival_pre,
                     variants=lambda df, s: [alt(df, s, lb, distribution=d) for d, lb in (("lognormal", "Log-normal"), ("loglogistic", "Log-logistic"), ("weibull", "Weibull"))
                                             if d != (s.get("distribution") or "weibull")][:2] + _drop_last(df, s, "covariates", 1) + _halves(df, s),
                     key=lambda r, s: [(str(rw[0]), rw[1]) for tb in r["tables"][:1] for rw in tb["rows"] if str(rw[0]) != "(Intercept)"][:4] + S(["AIC"])(r, s),
                     note="Coefficients (effects on log time) under other distributions, with one covariate fewer and on halves of the sample."),
    "stat_finegray": dict(pre=survival_pre,
                          variants=lambda df, s: _drop_last(df, s, "covariates", 2) + _halves(df, s),
                          key=table_rows_key("Fine-Gray", 2, 4),
                          note="Subdistribution hazard ratios with one covariate fewer and on halves of the sample."),
    "stat_parametric": dict(pre=survival_pre,
                            variants=lambda df, s: ([alt(df, s, "Without covariates", covariates=[])] if _as_list(s.get("covariates")) else []) + _halves(df, s),
                            key=lambda r, s: S(["Best by AIC", "Best by BIC"])(r, s) + [(f"{rw[0]}: AIC", rw[3]) for tb in r["tables"][:1] for rw in tb["rows"][:4]],
                            note="The distribution chosen by AIC and BIC without covariates and on halves of the sample."),
    # ---------- mixed effects ----------
    "stat_lmm": dict(pre=group_pre(lambda s: s["y"], lambda s: None, lambda s: _as_list(s.get("covariates"))),
                     variants=lambda df, s: [alt(df, s, "Maximum likelihood" if (s.get("method") or "reml") == "reml" else "REML", method="ml" if (s.get("method") or "reml") == "reml" else "reml")]
                     + ([alt(df, s, "Uncorrelated random effects", correlated="no"), alt(df, s, "Random intercept only", slope="")] if s.get("slope") else [])
                     + _halves(df, s, s["group"]),
                     key=lambda r, s: table_rows_key("Fixed effects", 1, 4)(r, s) + [(f"{rw[0]}: SE", rw[2]) for tb in r["tables"][:1] for rw in tb["rows"][-1:]],
                     note="Fixed effects and a standard error by maximum likelihood, with simpler random effects and on halves of the groups."),
    "stat_glmm": dict(pre=lambda df, s: [descriptives(df, [s["y"]] + ([s["trials"]] if s.get("trials") else []))],
                      variants=lambda df, s: [alt(df, s, "Laplace approximation (1 node)", nodes=1), alt(df, s, "5 quadrature nodes", nodes=5)] + _halves(df, s, s["group"]),
                      key=both(table_rows_key("Fixed effects", 1, 4), S(["Group SD"])),
                      note="Fixed effects and the group spread with the Laplace approximation, fewer quadrature nodes and on halves of the groups."),
    "stat_gee": dict(pre=group_pre(lambda s: s["y"], lambda s: None, lambda s: _as_list(s.get("covariates"))),
                     variants=lambda df, s: [alt(df, s, lb, corr=c) for c, lb in (("independence", "Independence working correlation"), ("ar1", "AR(1) working correlation"),
                                                                                  ("exchangeable", "Exchangeable working correlation")) if c != (s.get("corr") or "exchangeable")]
                     + _halves(df, s, s["group"]),
                     key=lambda r, s: table_rows_key("GEE coefficients", 1, 4)(r, s) + [(f"{rw[0]}: robust SE", rw[2]) for tb in r["tables"][:1] for rw in tb["rows"][1:2]]
                     + S(["Working correlation", "QIC"])(r, s),
                     note="Coefficients and a robust standard error under other working correlations and on halves of the clusters."),
    "stat_icc": dict(pre=lambda df, s: [descriptives(df, _as_list(s.get("raters"))), outlier_table(df, _as_list(s.get("raters")))],
                     variants=lambda df, s: _drop_one_of(df, s, "raters", 4, 2),
                     key=S(["ICC(2,1)", "ICC(3,1)", "Cronbach's alpha"]),
                     note="Agreement and consistency with each rater left out in turn (the sample of subjects is too small to split)."),
    # ---------- resampling ----------
    "stat_bootstrap": dict(pre=lambda df, s: [descriptives(df, [v for v in (s.get("y"), s.get("x")) if v]), outlier_table(df, [v for v in (s.get("y"), s.get("x")) if v])],
                           variants=lambda df, s: [alt(df, s, "Another random seed", seed=int(s.get("seed") or 12345) + 1), alt(df, s, "1000 resamples", n_boot=1000)]
                           + _without_outliers(df, s, [s["y"]]) + _halves(df, s),
                           key=S(["Estimate", "Bootstrap SE", "BCa 95% low", "BCa 95% high"]),
                           note="The estimate and the BCa interval with another seed, fewer resamples, without outliers and on halves of the sample."),
    "stat_permutation": dict(pre=group_pre(lambda s: s["y"], lambda s: s.get("group")),
                             variants=lambda df, s: [alt(df, s, "Another random seed", seed=int(s.get("seed") or 12345) + 1), alt(df, s, "5000 rearrangements", n_perm=5000)]
                             + (_strat_halves(df, s, s["group"]) if s.get("group") in df else _halves(df, s)),
                             key=S(["Observed statistic", "Permutation p-value"]),
                             note="The permutation p-value with another seed, fewer rearrangements and on halves of each group."),
    "stat_power": dict(variants=lambda df, s: [alt(df, s, "Level 0.01", alpha=0.01), alt(df, s, "Power 0.9", power=0.9),
                                               alt(df, s, f"Effect {f(float(s.get('effect') or 0.5) * 0.8, 3)} (20% smaller)", effect=float(s.get("effect") or 0.5) * 0.8),
                                               alt(df, s, "One-sided test", alternative="greater")],
                       key=lambda r, s: [(x["label"], x["value"]) for x in r.get("summary", []) if x["label"] != "Test"],
                       note="The answer at a stricter level, higher power, an effect 20% smaller than assumed and a one-sided test."),
    "stat_meta_fixed": dict(pre=meta_pre,
                            variants=lambda df, s: ([alt(df, s, "Log odds ratio" if (s.get("measure") or "lrr") == "lrr" else "Log risk ratio", measure="lor" if (s.get("measure") or "lrr") == "lrr" else "lrr")]
                                                    if s.get("input") == "binary" else []) + _without_largest_study(df, s) + _halves(df, s),
                            key=S(["Pooled effect", "95% CI low", "CI high"]),
                            note="The pooled effect on the other scale, without the largest study and on halves of the studies."),
    "stat_meta_random": dict(pre=meta_pre,
                             variants=lambda df, s: [alt(df, s, lb, tau_method=t) for t, lb in (("dl", "DerSimonian-Laird tau-squared"), ("pm", "Paule-Mandel tau-squared")) if t != (s.get("tau_method") or "reml")]
                             + [alt(df, s, "Wald interval" if (s.get("ci_method") or "wald") != "wald" else "Hartung-Knapp interval", ci_method="wald" if (s.get("ci_method") or "wald") != "wald" else "hksj")]
                             + _without_largest_study(df, s),
                             key=S(["Pooled effect", "95% CI low", "CI high"]),
                             note="The pooled effect and its interval under other estimators of the between-study variance, the other interval and without the largest study."),
}

for _c in CONFIG.values():
    _c["add_only"] = True
