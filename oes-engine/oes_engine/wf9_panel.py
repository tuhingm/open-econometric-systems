"""Nine-stage panel workflows (batches 2 and 3 of the 2026-12 workflow set).

gfe             grouped fixed effects (Bonhomme-Manresa): heterogeneity tests, BIC choice of groups, stability, composition
dyn_bias        dynamic panel bias: Nickell bias, analytical and bootstrap bias-corrected LSDV, half-panel jackknife against GMM
"""
import numpy as np
import pandas as pd
from scipy import stats

from . import wf9 as N
from .core import OESError, as_list, chart, distinct, f, need, result, stat, table


def _panel(df, spec, cols, balanced=False):
    un, tn = need(spec, "unit", "unit identifier"), need(spec, "time", "time")
    for c_ in [un, tn] + cols:
        if c_ not in df.columns:
            raise OESError(f"Column {c_} is not in the data.")
    d = df[[un, tn] + cols].copy()
    for c_ in [tn] + cols:
        d[c_] = pd.to_numeric(d[c_], errors="coerce")
    d = d.dropna().sort_values([un, tn]).reset_index(drop=True)
    d[un] = d[un].astype(str)
    if balanced:
        Tmax = d.groupby(un)[tn].count().max()
        full = d.groupby(un)[tn].count() == Tmax
        d = d[d[un].isin(full[full].index)].reset_index(drop=True)
    return d, un, tn


def _cd(E):
    """Pesaran (2004, 2015) CD statistic on a T x N residual matrix (NaN allowed)."""
    T, Nn = E.shape
    s, cnt, absr = 0.0, 0, []
    for i in range(Nn):
        for j in range(i + 1, Nn):
            m = np.isfinite(E[:, i]) & np.isfinite(E[:, j])
            if m.sum() < 5:
                continue
            a, b = E[m, i] - E[m, i].mean(), E[m, j] - E[m, j].mean()
            r = float(a @ b / np.sqrt((a @ a) * (b @ b)))
            s += np.sqrt(m.sum()) * r
            absr.append(abs(r))
            cnt += 1
    cd = np.sqrt(2.0 / (Nn * (Nn - 1))) * s
    return float(cd), float(2 * stats.norm.sf(abs(cd))), float(np.mean(absr)) if absr else np.nan


def _wide(d, un, tn, col):
    return d.pivot(index=tn, columns=un, values=col)


# ==================================================================================================== 19 grouped fixed effects
def _gfe(Y, Xs, G, starts, rng, iters=100):
    """Bonhomme and Manresa (2015) algorithm 1 on a balanced panel. Y: T x N; Xs: list of T x N regressor arrays.
    Returns (objective, theta, groups, alpha T x G) for the best of the random starts."""
    T, Nn = Y.shape
    k = len(Xs)
    Xst = np.stack(Xs, -1) if k else np.zeros((T, Nn, 0))
    best = None
    for st in range(starts):
        th = rng.standard_normal(k) * 0.1 if k else np.zeros(0)
        seeds = rng.choice(Nn, G, replace=False)
        R = Y - (Xst @ th if k else 0)
        alpha = R[:, seeds]
        grp = None
        for _ in range(iters):
            R = Y - (Xst @ th if k else 0)
            dist = ((R[:, :, None] - alpha[:, None, :]) ** 2).sum(0)
            g_new = dist.argmin(1)
            for gg in range(G):                      # keep every group non-empty
                if not (g_new == gg).any():
                    g_new[dist.min(1).argmax()] = gg
            # update theta and alpha given groups: y - alpha_{g t} = x theta
            D = np.zeros((T * Nn, T * G))
            rows = np.arange(T * Nn)
            gi = np.tile(g_new, T)
            ti = np.repeat(np.arange(T), Nn)
            D[rows, ti * G + gi] = 1.0
            Xf = np.column_stack([Xst.reshape(T * Nn, k), D]) if k else D
            coef = np.linalg.lstsq(Xf, Y.reshape(-1), rcond=None)[0]
            th = coef[:k]
            alpha = coef[k:].reshape(T, G)
            if grp is not None and np.array_equal(g_new, grp):
                break
            grp = g_new
        R = Y - (Xst @ th if k else 0)
        obj = float(((R - alpha[:, grp]) ** 2).sum())
        if best is None or obj < best[0]:
            best = (obj, th.copy(), grp.copy(), alpha.copy())
    return best


def gfe(df, spec):
    yn = need(spec, "y", "dependent variable")
    xs = as_list(spec.get("x"))
    distinct([yn], xs)
    d, un, tn = _panel(df, spec, [yn] + xs, balanced=True)
    units = sorted(d[un].unique())
    times = sorted(d[tn].unique())
    Nn, T, k = len(units), len(times), len(xs)
    if Nn < 20 or T < 4:
        raise OESError("Grouped fixed effects need a balanced panel with at least 20 units and 4 periods.")
    Gmax = int(spec.get("max_groups", 6) or 6)
    starts = int(spec.get("starts", 100) or 100)
    seed = N.seed_of(spec, 2015)
    rng = np.random.default_rng(seed)
    Y = _wide(d, un, tn, yn).loc[times, units].to_numpy()
    Xs = [_wide(d, un, tn, x_).loc[times, units].to_numpy() for x_ in xs]
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"Do units fall into a few groups that share the same time path of {yn}, and what is the effect of {', '.join(xs) if xs else 'the regressors'} once these group-specific paths are allowed for?",
        [("Data structure", f"balanced panel, N = {Nn}, T = {T} ({times[0]} to {times[-1]})", "Grouped fixed effects need T to grow for consistent group assignment; short T means some misclassification."),
         ("Model", f"{yn}(it) = theta' x(it) + alpha(g(i), t) + v(it)", "Each unit belongs to one of G groups; units in a group share the whole time path alpha(g, t) (Bonhomme and Manresa 2015)."),
         ("Comparison", "pooled OLS, two-way fixed effects, grouped fixed effects with G chosen by BIC", "Two-way FE is the special case where all units share one time path and differ by a constant.")],
        [(T < 8, (f"T = {T}", "Group membership is estimated with error; read group compositions as indicative and check the stability rows."))])))
    # ---------------------------------------------------------------- stage 2
    import statsmodels.api as sm
    Xst = np.stack(Xs, -1) if k else np.zeros((T, Nn, 0))

    def dm2(A):
        return A - A.mean(0, keepdims=True) - A.mean(1, keepdims=True) + A.mean()
    yt = dm2(Y).reshape(-1)
    Xt = np.column_stack([dm2(X_).reshape(-1) for X_ in Xs]) if k else np.zeros((T * Nn, 0))
    bfe = np.linalg.lstsq(Xt, yt, rcond=None)[0] if k else np.zeros(0)
    Efe = (yt - Xt @ bfe).reshape(T, Nn)
    cdv, pcd, ar_ = _cd(Efe)
    # heterogeneous time paths: F test of unit-specific linear trends added to two-way FE
    tt = np.arange(T) - (T - 1) / 2
    trend_part = np.zeros_like(Efe)
    for i in range(Nn):
        trend_part[:, i] = tt * (tt @ Efe[:, i]) / (tt @ tt)
    ssr0 = float((Efe ** 2).sum())
    ssr1 = float(((Efe - trend_part) ** 2).sum())
    df1, df2 = Nn - 1, Nn * T - Nn - T - k - (Nn - 1)
    Ftr = ((ssr0 - ssr1) / df1) / (ssr1 / max(1, df2))
    pFtr = float(stats.f.sf(Ftr, df1, max(1, df2)))
    U_, S_, _ = np.linalg.svd(Efe, full_matrices=False)
    share1 = float(S_[0] ** 2 / np.sum(S_ ** 2))
    pre = [N.vrow("Pesaran CD on two-way fixed-effects residuals", cdv, pcd, "1.960", "units' time paths differ" if pcd < 0.05 else "no remaining dependence",
                  "Common time effects do not fit everyone: heterogeneous paths are present." if pcd < 0.05 else "One common path may suffice; GFE should pick G = 1 or 2.", dist="normal"),
           N.vrow("F test of unit-specific trends added to two-way FE", Ftr, pFtr, f(stats.f.ppf(0.95, df1, max(1, df2)), 3), "heterogeneous trends" if pFtr < 0.05 else "no",
                  "Units follow different paths: grouped or interactive effects are warranted." if pFtr < 0.05 else "Paths are parallel up to noise.", dist="F", df=[df1, max(1, df2)]),
           N.vrow("Share of residual variation in the first principal component", share1, None, None, N.pct(share1), "A strong common component that loads differently on units." if share1 > 0.25 else "No dominant pattern.")]
    tabs.append(N.stage(2, N.vtable("Pre-tests: are time paths heterogeneous?", pre)))
    # ---------------------------------------------------------------- stage 3: choose G
    fits = {}
    for G in range(1, Gmax + 1):
        fits[G] = _gfe(Y, Xs, G, starts if G > 1 else 1, rng)
    sig2 = fits[Gmax][0] / (Nn * T - Gmax * T - Nn - k)
    bic = {G: fits[G][0] / (Nn * T) + sig2 * (G * T + Nn + k) / (Nn * T) * np.log(Nn * T) for G in fits}
    Gb = min(bic, key=bic.get)
    tabs.append(N.stage(3, table("Choosing the number of groups", ["G", "Objective (SSR)", "BIC", "Smallest group size"],
                                 [[str(G), f(fits[G][0], 3), f(bic[G], 5), int(np.bincount(fits[G][2], minlength=G).min())] for G in fits],
                                 f"BIC of Bonhomme and Manresa (2015): SSR/NT + sigma^2 (GT + N + K)/(NT) ln(NT), sigma^2 from G = {Gmax}. {starts} random starts per G (seed {seed}).")))
    tabs.append(N.stage(3, N.tree_table([
        ("Heterogeneous time paths?", f"CD {N.num(cdv, 2)}, trend F {N.pv(pFtr)}", "yes" if pcd < 0.05 or pFtr < 0.05 else "no", "grouped fixed effects" if pcd < 0.05 or pFtr < 0.05 else "two-way FE adequate"),
        ("How many groups?", f"BIC minimum at G = {Gb}" + (" (the largest G searched)" if Gb == Gmax else ""), str(Gb),
         f"estimate GFE with {Gb} groups; G - 1 and G + 1 in Stage 6" + ("; the minimum is at the edge of the search, so raise max_groups to confirm it" if Gb == Gmax else "")),
        ("Inference", "groups estimated, but converge fast as T grows", "treat groups as known", "unit-clustered standard errors (Bonhomme and Manresa 2015, Theorem 2)")])))
    # stability: 20 independent re-runs; keep the best objective found overall
    from scipy.optimize import linear_sum_assignment
    rng2 = np.random.default_rng(seed + 1)
    reruns = [_gfe(Y, Xs, Gb, max(5, starts // 10), rng2) for _ in range(20)]
    first_best = fits[Gb][0]
    for rr_ in reruns:
        if rr_[0] < fits[Gb][0] - 1e-10:
            fits[Gb] = rr_
    # ---------------------------------------------------------------- stage 4
    obj, th, grp, alpha = fits[Gb]
    D = np.zeros((T * Nn, T * Gb))
    D[np.arange(T * Nn), np.repeat(np.arange(T), Nn) * Gb + np.tile(grp, T)] = 1.0
    Xf = np.column_stack([Xst.reshape(T * Nn, k), D]) if k else D
    yv = Y.reshape(-1)
    unit_id = np.tile(np.arange(Nn), T)
    mg = sm.OLS(yv, Xf).fit(cov_type="cluster", cov_kwds={"groups": unit_id})
    pooled = sm.OLS(yv, sm.add_constant(Xst.reshape(T * Nn, k))).fit(cov_type="cluster", cov_kwds={"groups": unit_id}) if k else None
    XtXi = np.linalg.pinv(Xt.T @ Xt) if k else None
    rows = []
    for j, x_ in enumerate(xs):
        Gz = np.zeros((Nn, k))
        np.add.at(Gz, unit_id, Xt * Efe.reshape(-1)[:, None])
        Vfe = XtXi @ (Gz.T @ Gz) @ XtXi * Nn / (Nn - 1)
        rows.append([x_, f(pooled.params[j + 1], 4), f(pooled.bse[j + 1], 4), f(bfe[j], 4), f(np.sqrt(Vfe[j, j]), 4), f(mg.params[j], 4), f(mg.bse[j], 4)])
    if k:
        tabs.append(N.stage(4, table(f"Estimates ({Nn} units, {T} periods, G = {Gb})", ["Regressor", "Pooled OLS", "Clustered s.e.", "Two-way FE", "Clustered s.e.", "Grouped FE", "Clustered s.e."], rows,
                                     "Grouped FE: OLS of y on x and group-by-period dummies at the estimated grouping; standard errors clustered by unit, treating groups as known.")))
    sizes = np.bincount(grp, minlength=Gb)
    order = np.argsort(-alpha.mean(0))
    charts.append(chart(f"Group-specific time paths alpha(g, t) (G = {Gb})", [str(t_) for t_ in times], [(f"group {r + 1} ({sizes[g_]} units)", list(alpha[:, g_])) for r, g_ in enumerate(order)], "", yn))
    # ---------------------------------------------------------------- stage 5
    objs = [r_[0] for r_ in reruns]

    def agree(g1, g2):
        C = np.zeros((Gb, Gb))
        np.add.at(C, (g1, g2), 1)
        ri, ci = linear_sum_assignment(-C)
        return float(C[ri, ci].sum() / len(g1))
    ag = [agree(grp, r_[2]) for r_ in reruns]
    hit = float(np.mean(np.array(objs) <= obj + 1e-8))
    Eg = Y - (Xst @ th if k else 0) - alpha[:, grp]
    cd2, pcd2, ar2 = _cd(Eg)
    diag = [N.vrow("Best objective against the median of 20 independent re-runs", float(obj), None, f(np.median(objs), 3), f"{N.pct(hit, 0)} of re-runs reach the best",
                   ("A re-run improved on the first search and was adopted; use more starts in final work." if obj < first_best - 1e-10 else "The first search found the best solution.")),
            N.vrow("Share of units assigned as in the best solution, median over re-runs", float(np.median(ag)), None, None, N.pct(float(np.median(ag)), 0),
                   "Group membership is stable." if np.median(ag) > 0.9 else "Some units switch groups between runs: membership of borderline units is uncertain."),
            N.vrow("Pesaran CD on grouped-FE residuals", cd2, pcd2, "1.960", "dependence removed" if pcd2 >= 0.05 else "dependence remains", f"Average |rho| from {N.num(ar_, 2)} to {N.num(ar2, 2)}.", dist="normal")]
    tabs.append(N.stage(5, N.vtable("Diagnostics of the grouping", diag)))
    # ---------------------------------------------------------------- stage 6
    rob = []
    for G in sorted({max(1, Gb - 1), min(Gmax, Gb + 1)} - {Gb}):
        o_, t_, g_, a_ = fits[G]
        rob.append([f"G = {G}"] + [f(t_[j], 4) for j in range(k)] + [f(o_, 3)])
    if k > 1:
        for j, x_ in enumerate(xs):
            o_, t_, g_, a_ = _gfe(Y, [X_ for jj, X_ in enumerate(Xs) if jj != j], Gb, max(10, starts // 4), rng)
            rob.append([f"Without {x_} (G = {Gb})"] + [f(t_[jj - (jj > j)], 4) if jj != j else None for jj in range(k)] + [f(o_, 3)])
    # interactive fixed effects with r = G - 1 factors (Bai 2009) as the continuous analogue
    r_ = max(1, min(Gb - 1, T // 3))
    bb = bfe.copy()
    for _ in range(300):
        Rr = Y - (Xst @ bb if k else 0)
        Rr = Rr - Rr.mean(0) - Rr.mean(1, keepdims=True) + Rr.mean()
        Uu, Ss, Vt = np.linalg.svd(Rr, full_matrices=False)
        Fc = Uu[:, :r_] * Ss[:r_] @ Vt[:r_]
        bn = np.linalg.lstsq(Xt, dm2(Y - Fc).reshape(-1), rcond=None)[0] if k else bb
        if k == 0 or np.max(np.abs(bn - bb)) < 1e-9:
            bb = bn
            break
        bb = bn
    rob.append([f"Interactive fixed effects, {r_} factor(s) (Bai 2009)"] + [f(bb[j], 4) for j in range(k)] + [None])
    tabs.append(N.stage(6, table("Robustness", ["Specification"] + xs + ["Objective"], rob,
                                 "With short T, interactive fixed effects (and any within estimator) are biased for a lagged dependent variable; grouped effects suffer less because each group pools many units.")))
    # ---------------------------------------------------------------- stage 7
    comp = []
    for r, g_ in enumerate(order):
        mem = [units[i] for i in np.where(grp == g_)[0]]
        comp.append([f"Group {r + 1}", len(mem), f(Y[:, grp == g_].mean(), 3), f(Y[0, grp == g_].mean(), 3), f(Y[-1, grp == g_].mean(), 3), ", ".join(mem[:12]) + (" ..." if len(mem) > 12 else "")])
    tabs.append(N.stage(7, table("Group composition", ["Group", "Units", f"Mean {yn}", f"{yn} in {times[0]}", f"{yn} in {times[-1]}", "Members (first 12)"], comp)))
    if k >= 2 and xs[0].lower().startswith(yn.lower()[:4]):
        lr = th[1] / (1 - th[0]) if th[0] < 1 else np.nan
        tabs.append(N.stage(7, table("Long-run effect implied by the grouped FE estimates", ["Quantity", "Value"], [["Persistence (first regressor)", f(th[0], 4)], [f"Long-run effect of {xs[1]}", f(lr, 4)]])))
    # ---------------------------------------------------------------- stage 8
    method = (f"We estimate grouped fixed-effects models (Bonhomme and Manresa 2015) on a balanced panel of {Nn} units over {T} periods. Each unit belongs to one of G latent groups that share a time path; "
              "we estimate groups and coefficients jointly by the iterative algorithm with many random starts, choose G by their BIC, and compare with pooled OLS, two-way fixed effects and interactive "
              "fixed effects. Standard errors are clustered by unit and treat the groups as known.")
    results = (f"Two-way fixed-effects residuals show heterogeneous paths (CD = {N.num(cdv, 2)}; unit-trend F test {N.pv(pFtr)}). The BIC selects G = {Gb} groups of sizes {', '.join(str(int(sizes[g_])) for g_ in order)}. "
               + (f"With grouped fixed effects the coefficient on {xs[0]} is {N.num(mg.params[0], 3)} (s.e. {N.num(mg.bse[0], 3)}), against {N.num(bfe[0], 3)} with two-way fixed effects" if k else "")
               + (f" and {N.num(mg.params[1], 3)} on {xs[1]} (two-way FE {N.num(bfe[1], 3)})." if k > 1 else "."))
    limits = ("Group membership is estimated and short panels misclassify borderline units; the inference treats groups as known. The number of groups depends on the BIC penalty, and units in a group "
              "are assumed to share the entire path, which is stronger than the interactive-effects model.")
    referee = [("Why not two-way FE?", "Stage 2 tests and Stage 4 comparison."), ("How was G chosen?", "Stage 3 BIC table and the Stage 6 rows with G - 1 and G + 1."),
               ("Is the grouping stable?", "Stage 5 re-runs and agreement rates."), ("How does this compare with interactive effects?", "Stage 6 interactive fixed-effects row."),
               ("Who is in each group?", "Stage 7 composition table.")]
    exhibits = [("Table 1", "Pre-tests", "Stage 2"), ("Table 2", "Choice of G", "Stage 3"), ("Table 3", "Estimates", "Stage 4"), ("Table 4", "Robustness", "Stage 6"),
                ("Table 5", "Group composition", "Stage 7"), ("Figure 1", "Group time paths", "Stage 4 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("gfe", spec, seed)
    summary = [stat("Units", Nn), stat("Periods", T), stat("Groups (BIC)", Gb), stat("CD (two-way FE)", cdv, 3)] + ([stat(f"GFE {xs[0]}", float(mg.params[0]), 4), stat(f"FE {xs[0]}", float(bfe[0]), 4)] if k else [])
    notes = ["Nine stages: design, heterogeneity tests, choice of G, pooled, FE and grouped FE, stability of the grouping, robustness, group composition, paper kit, reproducibility.",
             "References: Bonhomme and Manresa (2015), Econometrica 83, 1147-1184; Pesaran (2015), Econometric Reviews 34, 1089-1117; Bai (2009), Econometrica 77, 1229-1279; "
             "Acemoglu, Johnson, Robinson and Yared (2008), American Economic Review 98, 808-842."]
    return result("gfe", f"Grouped fixed effects: {yn}", Nn * T, summary, tabs, charts, notes)


# ==================================================================================================== 20 dynamic panel bias correction
def _nickell_bias(rho, T):
    """Nickell (1981) asymptotic (N -> inf, fixed T) bias of the within estimator of an AR(1) with fixed effects."""
    if abs(1 - rho) < 1e-6:
        rho = 1 - 1e-6
    A = (1 - rho ** T) / (T * (1 - rho))
    num = -(1 + rho) / (T - 1) * (1 - A)
    den = 1 - 2 * rho / ((1 - rho) * (T - 1)) * (1 - A)
    return num / den


def _within(y, X, g):
    """Within (unit-demeaned) OLS. g: integer unit codes."""
    def dm(a):
        a = np.asarray(a, float)
        if a.ndim == 1:
            m = np.bincount(g, a) / np.bincount(g)
            return a - m[g]
        return np.column_stack([dm(a[:, j]) for j in range(a.shape[1])])
    yd, Xd = dm(y), dm(X)
    keep = np.abs(Xd).sum(0) > 1e-10
    b = np.zeros(X.shape[1])
    b[keep] = np.linalg.lstsq(Xd[:, keep], yd, rcond=None)[0]
    e = yd - Xd @ b
    return b, e, Xd, yd


def _cluster_V(Xd, e, g):
    XtXi = np.linalg.pinv(Xd.T @ Xd)
    G = np.zeros((g.max() + 1, Xd.shape[1]))
    np.add.at(G, g, Xd * e[:, None])
    n, k, Gn = len(e), Xd.shape[1], g.max() + 1
    return XtXi @ (G.T @ G) @ XtXi * Gn / (Gn - 1) * (n - 1) / (n - k)


def dyn_bias(df, spec):
    yn = need(spec, "y", "dependent variable")
    xs = as_list(spec.get("x"))
    distinct([yn], xs)
    d, un, tn = _panel(df, spec, [yn] + xs)
    B = int(spec.get("boot", 100) or 100)
    seed = N.seed_of(spec, 1981)
    rng = np.random.default_rng(seed)
    L_max = int(spec.get("gmm_lags", 4) or 4)
    td = str(spec.get("time_effects", "yes")) == "yes"
    d["_yl"] = d.groupby(un)[yn].shift(1)
    d["_yl2"] = d.groupby(un)[yn].shift(2)
    s = d.dropna(subset=["_yl"]).reset_index(drop=True)
    g = pd.factorize(s[un])[0]
    Nn = g.max() + 1
    Ti = np.bincount(g)
    Tbar = float(Ti.mean())
    if Nn < 30:
        raise OESError("The dynamic panel workflow needs at least 30 units.")
    years = sorted(s[tn].unique())
    D = np.column_stack([(s[tn] == yr).to_numpy(float) for yr in years[1:]]) if td else np.zeros((len(s), 0))
    y = s[yn].to_numpy(float)
    X = np.column_stack([s["_yl"].to_numpy(float)] + [s[x_].to_numpy(float) for x_ in xs] + ([D] if td else []))
    kx = 1 + len(xs)
    names = [f"{yn}(t-1)"] + xs
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"How persistent is {yn}, and what are the short- and long-run effects of {', '.join(xs) if xs else 'its own past'} once the bias of fixed effects in short dynamic panels is removed?",
        [("Data structure", f"panel of {Nn} units, average T = {Tbar:.1f} after the lag ({int(min(years))} to {int(max(years))})", "Short T and fixed effects: the within estimator of the lag coefficient is biased (Nickell 1981)."),
         ("Model", f"{yn}(it) = rho {yn}(i,t-1) + b' x(it) + a(i)" + (" + d(t)" if td else "") + " + e(it)", "x treated as strictly exogenous; time effects remove common shocks."),
         ("Estimators", "pooled OLS, LSDV, Nickell-corrected LSDV, half-panel jackknife, bootstrap bias-corrected LSDV, Anderson-Hsiao IV, Arellano-Bond difference GMM",
          "OLS and LSDV bracket the true rho (Bond 2002); the corrections and GMM should fall in between.")],
        [(Tbar < 6, (f"Average T = {Tbar:.1f}", "The Nickell bias is of order 1/T and large here; the half-panel jackknife needs T of at least 6 to split."))])))
    # ---------------------------------------------------------------- stage 2
    import statsmodels.api as sm
    Xo = sm.add_constant(X)
    ols = sm.OLS(y, Xo).fit(cov_type="cluster", cov_kwds={"groups": g})
    bfe, efe, Xd, yd = _within(y, X, g)
    Vfe = _cluster_V(Xd, efe, g)
    rho_fe, rho_ols = bfe[0], ols.params[1]
    # Wooldridge-style AR(1) check on within residuals: correlation of e(t) and e(t-1); under iid errors it equals -1/(T-1)
    s["_e"] = efe
    el = s.groupby(un)["_e"].shift(1)
    m_ = el.notna()
    r_e = float(np.corrcoef(s.loc[m_, "_e"], el[m_])[0, 1])
    # instrument strength for difference GMM: first stage of d y(t-1) on y(t-2)
    s["_dy"] = s.groupby(un)[yn].diff()
    s["_dyl"] = s.groupby(un)["_yl"].diff()
    mm = s[["_dyl", "_yl2"]].notna().all(1)
    fs = sm.OLS(s.loc[mm, "_dyl"], sm.add_constant(s.loc[mm, "_yl2"])).fit(cov_type="cluster", cov_kwds={"groups": g[mm.to_numpy()]})
    F_ah = float(fs.tvalues.iloc[1] ** 2)
    bias_ar1 = _nickell_bias(rho_fe, Tbar)
    E_ = s.pivot_table(index=tn, columns=un, values="_e").to_numpy()
    cdv, pcd, _ = _cd(E_) if E_.shape[1] <= 400 else (None, None, None)
    pre = [N.vrow("Average time dimension T", Tbar, None, None, "short" if Tbar < 15 else "moderate", f"Nickell bias of the AR coefficient near rho_FE is about {N.num(bias_ar1, 3)}: correct it." if Tbar < 15 else "Bias is modest."),
           N.vrow("Persistence: pooled OLS rho (upper bound)", float(rho_ols), None, "1", "highly persistent" if rho_ols > 0.8 else "moderate",
                  "Lagged levels are weak instruments for differences: difference GMM is unreliable (Blundell and Bond 1998)." if rho_ols > 0.8 else "Difference GMM instruments should be informative."),
           N.vrow("First stage of the Anderson-Hsiao instrument (y(t-2) for dy(t-1)), clustered F", F_ah, float(fs.pvalues.iloc[1]), "10", "strong" if F_ah >= 10 else "weak",
                  "IV and GMM are identified." if F_ah >= 10 else "Weak: prefer bias-corrected LSDV or the jackknife."),
           N.vrow("Correlation of within residuals with their lag", r_e, None, f"{N.num(-1 / (Tbar - 1), 3)} under iid errors", "close to -1/(T-1)" if abs(r_e + 1 / (Tbar - 1)) < 0.15 else "serial correlation",
                  "Errors behave as assumed." if abs(r_e + 1 / (Tbar - 1)) < 0.15 else "Serially correlated errors invalidate y(t-2) as an instrument; check AR(2) in Stage 5.")]
    if cdv is not None:
        pre.append(N.vrow("Pesaran CD on within residuals", cdv, pcd, "1.960", "dependence" if pcd < 0.05 else "no dependence", "Time effects are needed." if pcd < 0.05 else "Fine.", dist="normal"))
    tabs.append(N.stage(2, N.vtable("Pre-tests: panel length, persistence, instrument strength, errors", pre)))
    # ---------------------------------------------------------------- stage 3
    weak = F_ah < 10 or rho_ols > 0.8
    tabs.append(N.stage(3, N.tree_table([
        ("Is T short?", f"T = {Tbar:.1f}", "yes" if Tbar < 15 else "no", "LSDV is biased; correct it or use GMM"),
        ("Are the GMM instruments strong?", f"AH first-stage F {N.num(F_ah, 1)}, OLS rho {N.num(rho_ols, 2)}", "no" if weak else "yes", "bias-corrected LSDV as lead" if weak else "difference GMM as lead"),
        ("Are the errors serially uncorrelated?", f"residual autocorrelation {N.num(r_e, 2)}", "approximately" if abs(r_e + 1 / (Tbar - 1)) < 0.15 else "no", "checked by AR(2) after GMM"),
        ("Lead estimator", "", "bootstrap bias-corrected LSDV (Everaert and Pozzi 2007)" if weak else "Arellano-Bond difference GMM", "all estimators reported with the OLS-LSDV bounds")])))
    # ---------------------------------------------------------------- stage 4: the estimators
    est = {}
    est["Pooled OLS"] = (ols.params[1:kx + 1], ols.bse[1:kx + 1])
    est["LSDV (within)"] = (bfe[:kx], np.sqrt(np.diag(Vfe))[:kx])
    # Nickell-corrected rho: solve rho_fe = rho + bias(rho)
    rr = rho_fe
    for _ in range(200):
        rr_new = rho_fe - _nickell_bias(rr, Tbar)
        if abs(rr_new - rr) < 1e-10:
            break
        rr = min(rr_new, 0.999)
    bn = bfe[:kx].copy()
    bn[0] = rr
    est["Nickell-corrected LSDV (AR(1) formula)"] = (bn, np.r_[np.sqrt(Vfe[0, 0]), [np.nan] * (kx - 1)])
    # half-panel jackknife: split each unit's observations at its midpoint
    pos = s.groupby(un).cumcount().to_numpy()
    half1 = pos < (Ti[g] / 2)
    b1, *_ = _within(y[half1], X[half1], pd.factorize(s.loc[half1, un])[0])
    b2, *_ = _within(y[~half1], X[~half1], pd.factorize(s.loc[~half1, un])[0])
    bhpj = 2 * bfe[:kx] - 0.5 * (b1[:kx] + b2[:kx])
    # cluster bootstrap s.e. for HPJ and the bootstrap correction
    uid = np.unique(g)
    rows_of = [np.where(g == u_)[0] for u_ in uid]

    hpj_draws = []
    for _ in range(min(B, 200)):
        pick = rng.integers(0, Nn, Nn)
        idxs = [rows_of[i] for i in pick]
        idx = np.concatenate(idxs)
        gg = np.repeat(np.arange(Nn), [len(i) for i in idxs])
        hh = np.concatenate([np.arange(len(i)) < len(i) / 2 for i in idxs])
        bf, *_ = _within(y[idx], X[idx], gg)
        ba, *_ = _within(y[idx][hh], X[idx][hh], pd.factorize(gg[hh])[0])
        bb_, *_ = _within(y[idx][~hh], X[idx][~hh], pd.factorize(gg[~hh])[0])
        hpj_draws.append(2 * bf[:kx] - 0.5 * (ba[:kx] + bb_[:kx]))
    est["Half-panel jackknife (Dhaene and Jochmans 2015)"] = (bhpj, np.array(hpj_draws).std(0, ddof=1))
    # bootstrap bias-corrected LSDV (Everaert and Pozzi 2007): iterate theta until the mean LSDV on simulated data matches the observed LSDV
    first_y = s.groupby(un)["_yl"].first().to_numpy()
    alpha_i = np.bincount(g, y - X @ bfe) / Ti
    res_by = [efe[r] for r in rows_of]
    theta = bfe.copy()

    def simulate(th, draw_rng):
        ys = np.empty_like(y)
        eps_units = draw_rng.integers(0, Nn, Nn)
        for i_, r in enumerate(rows_of):
            ylag = first_y[i_]
            ee = res_by[eps_units[i_]]
            ee = draw_rng.choice(ee, len(r), replace=True)
            for j_, t_ in enumerate(r):
                xr = X[t_].copy()
                xr[0] = ylag
                ys[t_] = xr @ th + alpha_i[i_] + ee[j_]
                ylag = ys[t_]
        return ys

    def lsdv_sim(ys):
        Xs = X.copy()
        Xs[:, 0] = np.concatenate([np.r_[first_y[i_], ys[r][:-1]] for i_, r in enumerate(rows_of)])[np.argsort(np.concatenate(rows_of))]
        return _within(ys, Xs, g)[0]
    for it in range(8):
        sims_ = np.array([lsdv_sim(simulate(theta, np.random.default_rng(seed + 1000 * it + b_))) for b_ in range(max(20, B // 4))])
        theta = theta + (bfe - sims_.mean(0))
        theta[0] = min(theta[0], 0.999)
    # the correction is a smooth shift of the LSDV estimate, so its sampling variability is that of LSDV to first order: use the clustered LSDV s.e.
    est["Bootstrap bias-corrected LSDV (Everaert and Pozzi 2007)"] = (theta[:kx], np.sqrt(np.diag(Vfe))[:kx])
    # Anderson-Hsiao IV in differences
    s["_cons"] = 1.0
    dX = [s.groupby(un)[x_].diff() for x_ in xs]
    dD = [pd.Series(D[:, j], index=s.index).groupby(s[un]).diff() for j in range(D.shape[1])] if td else []
    Mah = pd.concat([s["_dy"], s["_dyl"], s["_yl2"]] + dX + dD, axis=1).dropna()
    gi = g[Mah.index.to_numpy()]
    ya = Mah.iloc[:, 0].to_numpy()
    Xa = Mah.iloc[:, [1] + list(range(3, Mah.shape[1]))].to_numpy()
    Za = Mah.iloc[:, 2:].to_numpy()
    keepc = np.abs(Za).sum(0) > 0
    Za, Xa = Za[:, keepc], Xa[:, np.r_[True, keepc[1:]]] if Xa.shape[1] == Za.shape[1] else Xa
    PZ = Za @ np.linalg.pinv(Za)
    bah = np.linalg.lstsq(PZ @ Xa, ya, rcond=None)[0]
    eah = ya - Xa @ bah
    Vah = _cluster_V(PZ @ Xa, eah, pd.factorize(gi)[0])
    est["Anderson-Hsiao IV (first differences)"] = (bah[:kx], np.sqrt(np.diag(Vah))[:kx])
    # Arellano-Bond difference GMM, collapsed instruments y(t-2)..y(t-1-L)
    s_ = s.copy()
    for l_ in range(2, L_max + 2):
        s_[f"_z{l_}"] = s_.groupby(un)[yn].shift(l_ - 1).shift(0)
    # y(t-l) for l >= 2: _yl is y(t-1); shift _yl by (l-1)
    for l_ in range(2, L_max + 2):
        s_[f"_z{l_}"] = s_.groupby(un)["_yl"].shift(l_ - 1)
    zc = [f"_z{l_}" for l_ in range(2, L_max + 2)]
    Mgm = pd.concat([s["_dy"], s["_dyl"]] + dX + dD + [s_[zc].fillna(0.0)], axis=1)
    Mgm = Mgm[s["_dy"].notna() & s["_dyl"].notna() & s_["_z2"].notna()].dropna()
    gg_ = pd.factorize(g[Mgm.index.to_numpy()])[0]
    yg = Mgm.iloc[:, 0].to_numpy()
    nx = 1 + len(xs) + len(dD)
    Xg = Mgm.iloc[:, 1:1 + nx].to_numpy()
    Zg = np.column_stack([Mgm.iloc[:, 2:1 + nx].to_numpy(), Mgm.iloc[:, 1 + nx:].to_numpy()])
    Zg = Zg[:, np.abs(Zg).sum(0) > 0]
    Xg = Xg[:, np.abs(Xg).sum(0) > 0]
    # one-step with the Arellano-Bond H matrix replaced by Z'Z (robust s.e.), then two-step
    def gmm_step(Wm):
        ZX, Zy = Zg.T @ Xg, Zg.T @ yg
        b = np.linalg.solve(ZX.T @ Wm @ ZX, ZX.T @ Wm @ Zy)
        return b
    W1 = np.linalg.pinv(Zg.T @ Zg)
    b1g = gmm_step(W1)
    e1 = yg - Xg @ b1g
    Gz = np.zeros((Nn, Zg.shape[1]))
    np.add.at(Gz, gg_, Zg * e1[:, None])
    S_ = Gz.T @ Gz
    ZX = Zg.T @ Xg
    A1 = np.linalg.pinv(ZX.T @ W1 @ ZX)
    V1 = A1 @ ZX.T @ W1 @ S_ @ W1 @ ZX @ A1
    W2 = np.linalg.pinv(S_)
    b2g = gmm_step(W2)
    e2 = yg - Xg @ b2g
    V2 = np.linalg.pinv(ZX.T @ W2 @ ZX)
    gbar = Zg.T @ e2
    J = float(gbar @ W2 @ gbar)
    dfJ = Zg.shape[1] - Xg.shape[1]
    pJ = float(stats.chi2.sf(J, dfJ)) if dfJ > 0 else None
    est["Arellano-Bond difference GMM, one step (robust)"] = (b1g[:kx], np.sqrt(np.diag(V1))[:kx])
    est["Arellano-Bond difference GMM, two step"] = (b2g[:kx], np.sqrt(np.diag(V2))[:kx])
    rows = []
    for nm, (b_, se_) in est.items():
        r_ = [nm]
        for j in range(kx):
            r_ += [f(b_[j], 4), f(se_[j], 4)]
        rows.append(r_)
    tabs.append(N.stage(4, table("Estimates of the dynamic panel", ["Estimator"] + sum([[nm_, "s.e."] for nm_ in names], []), rows,
                                 f"Clustered standard errors by unit. The jackknife s.e. comes from {min(B, 200)} cluster-bootstrap replications; the bias correction iterates 8 times on {max(20, B // 4)} simulated panels and keeps the clustered LSDV s.e. (seed {seed}). "
                                 f"GMM uses {Zg.shape[1]} collapsed instruments (lags 2 to {L_max + 1} of {yn} plus the exogenous differences); two-step standard errors are not Windmeijer-corrected.")))
    charts.append(chart("Estimates of rho by estimator", [k_[:28] for k_ in est], [("rho", [v[0][0] for v in est.values()])], "", "rho", kind="bar"))
    # ---------------------------------------------------------------- stage 5
    Mgm2 = Mgm.copy()
    Mgm2["_e"] = e1
    Mgm2["_u"] = gg_
    Mgm2["_t"] = s.loc[Mgm.index, tn].to_numpy()
    Mgm2 = Mgm2.sort_values(["_u", "_t"])

    def ab_ar(lag):
        el_ = Mgm2.groupby("_u")["_e"].shift(lag)
        mk = el_.notna()
        a = (Mgm2.loc[mk, "_e"] * el_[mk])
        num = a.groupby(Mgm2.loc[mk, "_u"]).sum()
        z = float(num.sum() / np.sqrt((num ** 2).sum())) if (num ** 2).sum() > 0 else np.nan
        return z, float(2 * stats.norm.sf(abs(z)))
    z1, p1 = ab_ar(1)
    z2, p2 = ab_ar(2)
    lo_b, hi_b = min(rho_fe, rho_ols), max(rho_fe, rho_ols)
    lead = est["Bootstrap bias-corrected LSDV (Everaert and Pozzi 2007)"] if weak else est["Arellano-Bond difference GMM, one step (robust)"]
    diag = [N.vrow("Arellano-Bond AR(1) in first-differenced residuals", z1, p1, "1.960", "negative correlation, as expected" if z1 < 0 and p1 < 0.05 else "not detected", "Expected by construction."),
            N.vrow("Arellano-Bond AR(2)", z2, p2, "1.960", "no second-order correlation" if p2 >= 0.05 else "second-order correlation", "y(t-2) is a valid instrument." if p2 >= 0.05 else "Use deeper lags as instruments.", dist="normal"),
            N.vrow("Hansen J of the two-step GMM", J, pJ, f(stats.chi2.ppf(0.95, dfJ), 3) if dfJ > 0 else None, "instruments valid" if pJ is None or pJ >= 0.05 else "rejected",
                   "Keep the instrument set." if pJ is None or pJ >= 0.05 else "Some instruments invalid.", dist="chi2", df=dfJ),
            N.vrow("Instruments against units", f"{Zg.shape[1]} vs {Nn}", None, "instruments < units", "fine" if Zg.shape[1] < Nn else "too many", "Collapsed instruments keep the count low (Roodman 2009)."),
            N.vrow("Bond bounds: lead rho between LSDV and OLS", float(lead[0][0]), None, f"[{N.num(lo_b, 3)}, {N.num(hi_b, 3)}]",
                   "inside the bounds" if lo_b <= lead[0][0] <= hi_b else "outside the bounds", "Consistent with the known biases." if lo_b <= lead[0][0] <= hi_b else "Check the specification; a corrected rho outside the bounds signals problems.")]
    for nm, (b_, se_) in est.items():
        if nm.startswith("Arellano-Bond difference GMM, one"):
            diag.append(N.vrow("Difference GMM rho against the bounds", float(b_[0]), None, f"[{N.num(lo_b, 3)}, {N.num(hi_b, 3)}]",
                               "inside" if lo_b <= b_[0] <= hi_b else "below the LSDV lower bound" if b_[0] < lo_b else "above the OLS upper bound",
                               "Weak instruments pull difference GMM towards LSDV (Blundell and Bond 1998)." if b_[0] < lo_b else "Fine."))
    tabs.append(N.stage(5, N.vtable("Diagnostics", diag)))
    # ---------------------------------------------------------------- stage 6
    rob = []
    for lg_ in (2, max(3, L_max // 2)):
        if lg_ == L_max:
            continue
        zc2 = zc[:lg_]
        M2 = Mgm.iloc[:, :1 + nx].join(s_[zc2].fillna(0.0).loc[Mgm.index])
        Z2 = np.column_stack([M2.iloc[:, 2:1 + nx].to_numpy(), M2.iloc[:, 1 + nx:].to_numpy()])
        Z2 = Z2[:, np.abs(Z2).sum(0) > 0]
        Wq = np.linalg.pinv(Z2.T @ Z2)
        ZXq = Z2.T @ Xg
        bq = np.linalg.solve(ZXq.T @ Wq @ ZXq, ZXq.T @ Wq @ (Z2.T @ yg))
        rob.append([f"Difference GMM with {lg_} instrument lag(s)", f(bq[0], 4)] + [f(bq[j], 4) for j in range(1, kx)])
    if td:
        b_nt, *_ = _within(y, X[:, :kx], g)
        rob.append(["LSDV without time effects", f(b_nt[0], 4)] + [f(b_nt[j], 4) for j in range(1, kx)])
    late = s[tn] > years[1]
    bl, *_ = _within(y[late.to_numpy()], X[late.to_numpy()], pd.factorize(s.loc[late, un])[0])
    rob.append([f"LSDV dropping the first period ({int(years[0])})", f(bl[0], 4)] + [f(bl[j], 4) for j in range(1, kx)])
    big = Ti >= np.median(Ti)
    sel = big[g]
    bb2, *_ = _within(y[sel], X[sel], pd.factorize(g[sel])[0])
    rob.append([f"LSDV on units with at least the median T ({int(np.median(Ti))})", f(bb2[0], 4)] + [f(bb2[j], 4) for j in range(1, kx)])
    tabs.append(N.stage(6, table("Robustness", ["Specification"] + names, rob)))
    # ---------------------------------------------------------------- stage 7: long-run effects and half-life
    lr_rows = []
    for nm, (b_, se_) in est.items():
        rho_ = b_[0]
        hl = np.log(0.5) / np.log(rho_) if 0 < rho_ < 1 else np.nan
        lr_rows.append([nm, f(rho_, 3), f(hl, 2)] + [f(b_[j] / (1 - rho_), 3) if rho_ < 1 else None for j in range(1, kx)])
    tabs.append(N.stage(7, table("Persistence and long-run effects by estimator", ["Estimator", "rho", "Half-life (periods)"] + [f"Long-run effect of {x_}" for x_ in xs], lr_rows,
                                 "Half-life = ln(0.5) / ln(rho); long-run effect = b / (1 - rho). Small differences in rho near one move long-run effects a lot.")))
    # ---------------------------------------------------------------- stage 8
    bc = est["Bootstrap bias-corrected LSDV (Everaert and Pozzi 2007)"]
    gm = est["Arellano-Bond difference GMM, one step (robust)"]
    method = (f"We estimate a dynamic panel model of {yn} with unit fixed effects" + (" and time effects" if td else "") + f" on {Nn} units with an average of {Tbar:.1f} periods. Because the within estimator "
              "of the lagged dependent variable is biased in short panels (Nickell 1981), we report the analytical Nickell correction, the half-panel jackknife (Dhaene and Jochmans 2015), the bootstrap "
              "bias-corrected LSDV (Everaert and Pozzi 2007), Anderson-Hsiao IV and Arellano-Bond difference GMM with collapsed instruments, and check every estimate against the OLS and LSDV bounds (Bond 2002).")
    results = (f"Pooled OLS gives rho = {N.num(rho_ols, 3)} and LSDV {N.num(rho_fe, 3)}. The bootstrap bias-corrected LSDV estimate is {N.num(bc[0][0], 3)} (s.e. {N.num(bc[1][0], 3)}), the half-panel jackknife "
               f"{N.num(bhpj[0], 3)} and one-step difference GMM {N.num(gm[0][0], 3)} (s.e. {N.num(gm[1][0], 3)}). The AR(2) test gives {N.pv(p2)} and Hansen's J {N.pv(pJ) if pJ is not None else 'is not defined'}.")
    limits = ("The bias corrections assume strictly exogenous regressors and serially uncorrelated errors; the bootstrap correction also assumes homoskedastic errors within units. Difference GMM loses "
              "information when the series are persistent, and two-step standard errors here are not Windmeijer-corrected. The Nickell formula is exact only without other regressors.")
    referee = [("Why not just fixed effects?", "Stage 2 Nickell bias and Stage 4 comparison."),
               ("Are the GMM instruments weak?", "Stage 2 Anderson-Hsiao first stage and the Stage 5 bounds check."),
               ("Are the instruments valid?", "Stage 5 AR(2) and Hansen J."),
               ("How many instruments?", "Stage 5 instrument count; collapsed instruments throughout."),
               ("How sensitive are long-run effects?", "Stage 7 table across estimators.")]
    exhibits = [("Table 1", "Pre-tests", "Stage 2"), ("Table 2", "All estimators", "Stage 4"), ("Table 3", "Specification tests", "Stage 5"), ("Table 4", "Robustness", "Stage 6"),
                ("Table 5", "Long-run effects", "Stage 7"), ("Figure 1", "rho by estimator", "Stage 4 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("dyn_bias", spec, seed)
    summary = [stat("Units", Nn), stat("Average T", Tbar, 2), stat("rho OLS", float(rho_ols), 4), stat("rho LSDV", float(rho_fe), 4), stat("rho bias-corrected LSDV", float(bc[0][0]), 4),
               stat("rho half-panel jackknife", float(bhpj[0]), 4), stat("rho difference GMM", float(gm[0][0]), 4)]
    notes = ["Nine stages: design, panel-length, persistence and instrument tests, estimator tree, seven estimators, AR and Hansen tests with the Bond bounds, robustness, persistence and long-run effects, paper kit, reproducibility.",
             "References: Nickell (1981), Econometrica 49, 1417-1426; Anderson and Hsiao (1981), Journal of the American Statistical Association 76, 598-606; Arellano and Bond (1991), Review of Economic Studies 58, 277-297; "
             "Blundell and Bond (1998), Journal of Econometrics 87, 115-143; Bond (2002), Portuguese Economic Journal 1, 141-162; Everaert and Pozzi (2007), Journal of Economic Dynamics and Control 31, 1160-1184; "
             "Dhaene and Jochmans (2015), Review of Economic Studies 82, 991-1030; Roodman (2009), Oxford Bulletin of Economics and Statistics 71, 135-158; Kiviet (1995), Journal of Econometrics 68, 53-78."]
    return result("dyn_bias", f"Dynamic panel bias correction: {yn}", len(s), summary, tabs, charts, notes)
