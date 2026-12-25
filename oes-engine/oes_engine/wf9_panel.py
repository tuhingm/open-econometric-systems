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


# Asymptotic Johansen trace distribution, constant restricted to the cointegrating space, simulated for this engine
# (Brownian motions on 1,000 steps, 20,000 draws, seed 2001). 5% points: 9.18 (k=1), 20.19 (k=2), 35.26 (k=3); compare 9.16, 20.26, 35.19
# in MacKinnon, Haug and Michelis (1999). _TRACE_Q[k] holds the quantiles at probabilities 0.005, 0.010, ..., 0.995.
_TRACE_MOM = {1: (4.0678, 7.0933), 2: (12.0152, 19.5536), 3: (24.0115, 38.4612)}
_TRACE_Q = {
    1: [0.487, 0.601, 0.673, 0.736, 0.793, 0.841, 0.885, 0.927, 0.976, 1.020, 1.060, 1.099, 1.129, 1.161, 1.195, 1.226, 1.255, 1.292, 1.324, 1.352, 1.378, 1.410, 1.438, 1.466, 1.494, 1.522, 1.549, 1.578, 1.605, 1.630, 1.655, 1.679, 1.706, 1.730, 1.755, 1.779, 1.807, 1.830, 1.856, 1.882, 1.909, 1.936, 1.960, 1.986, 2.010, 2.032, 2.055, 2.079, 2.104, 2.130, 2.154, 2.180, 2.207, 2.234, 2.259, 2.286, 2.308, 2.330, 2.356, 2.386, 2.411, 2.437, 2.465, 2.492, 2.519, 2.548, 2.573, 2.595, 2.624, 2.650, 2.675, 2.700, 2.724, 2.754, 2.776, 2.800, 2.828, 2.857, 2.883, 2.909, 2.937, 2.967, 2.996, 3.020, 3.049, 3.076, 3.102, 3.128, 3.151, 3.180, 3.211, 3.236, 3.265, 3.293, 3.318, 3.348, 3.372, 3.397, 3.421, 3.454, 3.483, 3.513, 3.542, 3.571, 3.596, 3.625, 3.657, 3.691, 3.727, 3.755, 3.790, 3.821, 3.858, 3.887, 3.924, 3.955, 3.985, 4.018, 4.048, 4.086, 4.121, 4.155, 4.191, 4.223, 4.259, 4.295, 4.332, 4.363, 4.408, 4.453, 4.487, 4.529, 4.560, 4.603, 4.644, 4.681, 4.722, 4.765, 4.804, 4.848, 4.898, 4.937, 4.981, 5.031, 5.077, 5.137, 5.186, 5.232, 5.287, 5.337, 5.392, 5.442, 5.493, 5.545, 5.602, 5.657, 5.714, 5.766, 5.830, 5.900, 5.960, 6.031, 6.099, 6.169, 6.239, 6.316, 6.384, 6.449, 6.527, 6.604, 6.688, 6.776, 6.862, 6.966, 7.064, 7.157, 7.256, 7.345, 7.453, 7.560, 7.689, 7.803, 7.941, 8.070, 8.242, 8.393, 8.548, 8.746, 8.956, 9.179, 9.423, 9.715, 10.025, 10.347, 10.770, 11.298, 11.980, 12.939, 14.339],
    2: [4.031, 4.461, 4.815, 5.034, 5.255, 5.418, 5.569, 5.717, 5.846, 5.966, 6.058, 6.149, 6.255, 6.361, 6.470, 6.578, 6.664, 6.761, 6.842, 6.927, 7.011, 7.079, 7.155, 7.219, 7.303, 7.373, 7.450, 7.524, 7.586, 7.672, 7.730, 7.788, 7.842, 7.903, 7.969, 8.021, 8.078, 8.136, 8.196, 8.258, 8.322, 8.376, 8.424, 8.478, 8.540, 8.591, 8.642, 8.698, 8.752, 8.806, 8.858, 8.921, 8.978, 9.040, 9.092, 9.139, 9.185, 9.236, 9.291, 9.343, 9.390, 9.436, 9.491, 9.542, 9.589, 9.632, 9.684, 9.734, 9.788, 9.841, 9.885, 9.935, 9.980, 10.032, 10.079, 10.126, 10.178, 10.232, 10.276, 10.326, 10.376, 10.431, 10.482, 10.528, 10.575, 10.626, 10.680, 10.736, 10.794, 10.857, 10.904, 10.956, 11.011, 11.064, 11.120, 11.177, 11.228, 11.280, 11.337, 11.393, 11.442, 11.493, 11.544, 11.600, 11.654, 11.709, 11.766, 11.827, 11.879, 11.939, 11.993, 12.059, 12.122, 12.178, 12.228, 12.282, 12.337, 12.399, 12.457, 12.508, 12.574, 12.639, 12.698, 12.744, 12.800, 12.863, 12.920, 12.976, 13.049, 13.110, 13.187, 13.254, 13.315, 13.381, 13.444, 13.504, 13.578, 13.661, 13.735, 13.810, 13.876, 13.955, 14.031, 14.100, 14.175, 14.246, 14.315, 14.376, 14.457, 14.528, 14.618, 14.701, 14.792, 14.879, 14.971, 15.072, 15.155, 15.255, 15.355, 15.438, 15.539, 15.637, 15.739, 15.852, 15.955, 16.079, 16.181, 16.274, 16.379, 16.495, 16.620, 16.762, 16.878, 17.009, 17.162, 17.292, 17.419, 17.602, 17.780, 17.929, 18.106, 18.273, 18.460, 18.654, 18.874, 19.111, 19.374, 19.573, 19.843, 20.189, 20.549, 20.918, 21.277, 21.843, 22.309, 23.037, 23.840, 24.922, 26.907],
    3: [11.628, 12.504, 13.059, 13.454, 13.737, 14.049, 14.347, 14.596, 14.842, 15.039, 15.201, 15.375, 15.546, 15.730, 15.892, 16.021, 16.171, 16.343, 16.465, 16.593, 16.730, 16.835, 16.960, 17.088, 17.200, 17.302, 17.403, 17.498, 17.608, 17.710, 17.808, 17.914, 18.013, 18.107, 18.229, 18.328, 18.436, 18.541, 18.635, 18.713, 18.797, 18.890, 19.000, 19.088, 19.175, 19.241, 19.329, 19.414, 19.488, 19.558, 19.645, 19.721, 19.810, 19.886, 19.990, 20.082, 20.157, 20.232, 20.291, 20.359, 20.440, 20.521, 20.595, 20.674, 20.748, 20.817, 20.893, 20.975, 21.044, 21.122, 21.203, 21.289, 21.354, 21.419, 21.497, 21.569, 21.632, 21.710, 21.776, 21.845, 21.922, 21.991, 22.059, 22.141, 22.214, 22.295, 22.377, 22.447, 22.525, 22.601, 22.680, 22.761, 22.847, 22.926, 23.009, 23.085, 23.169, 23.252, 23.318, 23.382, 23.446, 23.520, 23.590, 23.665, 23.744, 23.800, 23.874, 23.945, 24.032, 24.109, 24.180, 24.262, 24.339, 24.427, 24.510, 24.581, 24.656, 24.733, 24.820, 24.897, 24.985, 25.064, 25.155, 25.255, 25.343, 25.427, 25.518, 25.612, 25.708, 25.791, 25.899, 25.970, 26.057, 26.164, 26.252, 26.348, 26.448, 26.529, 26.618, 26.723, 26.843, 26.931, 27.047, 27.154, 27.251, 27.354, 27.468, 27.587, 27.702, 27.829, 27.935, 28.053, 28.162, 28.299, 28.410, 28.521, 28.620, 28.744, 28.888, 29.008, 29.127, 29.259, 29.381, 29.534, 29.665, 29.806, 29.935, 30.093, 30.247, 30.399, 30.577, 30.716, 30.905, 31.065, 31.267, 31.471, 31.655, 31.841, 32.040, 32.255, 32.488, 32.682, 32.939, 33.241, 33.533, 33.808, 34.113, 34.410, 34.799, 35.256, 35.702, 36.111, 36.630, 37.147, 37.775, 38.653, 39.671, 41.023, 42.978],
}


# ==================================================================================================== 21 panel VECM
def _adf_p(x, maxlag):
    from statsmodels.tsa.stattools import adfuller
    r = adfuller(x, maxlag=maxlag, regression="c", autolag="BIC")
    return float(r[0]), float(r[1])


def _lagmat(Y, p):
    """Rows t = p+1..T-1: dY_t, Y_{t-1}, lagged differences dY_{t-1..t-p}."""
    dY = np.diff(Y, axis=0)
    T = dY.shape[0]
    D0 = dY[p:]
    L1 = Y[p:-1]
    Z = np.column_stack([dY[p - j:T - j] for j in range(1, p + 1)]) if p else np.zeros((T - p, 0))
    return D0, L1, Z


def _johansen_ci(Y, p):
    """Johansen reduced-rank regression with the constant restricted to the cointegrating space (case 2).
    Returns eigenvalues, eigenvectors (k+1 x k, last row the constant), S matrices and the effective T."""
    D0, L1, Z = _lagmat(Y, p)
    T = D0.shape[0]
    L1c = np.column_stack([L1, np.ones(T)])
    if Z.shape[1]:
        Zc = Z
        R0 = D0 - Zc @ np.linalg.lstsq(Zc, D0, rcond=None)[0]
        R1 = L1c - Zc @ np.linalg.lstsq(Zc, L1c, rcond=None)[0]
    else:
        R0, R1 = D0, L1c
    S00, S01, S11 = R0.T @ R0 / T, R0.T @ R1 / T, R1.T @ R1 / T
    from scipy.linalg import eigh
    A = S01.T @ np.linalg.solve(S00, S01)
    lam, V = eigh(A, S11)
    o = np.argsort(lam)[::-1]
    lam, V = np.clip(lam[o], 0, 1 - 1e-12), V[:, o]
    k = Y.shape[1]
    return lam[:k], V[:, :k], S00, S01, S11, T, R0, R1


def _trace(lam, T, r):
    return float(-T * np.sum(np.log(1 - lam[r:])))


def _trace_p(stat_, k):
    """p-value of the trace statistic from the simulated asymptotic distribution (restricted constant)."""
    if k not in _TRACE_Q:
        return np.nan
    q = np.asarray(_TRACE_Q[k])
    probs = np.linspace(0.005, 0.995, len(q))
    if stat_ <= q[0]:
        return 0.9975
    if stat_ >= q[-1]:
        return 0.0025
    return float(1 - np.interp(stat_, q, probs))


def pvecm(df, spec):
    yn = need(spec, "y", "dependent variable")
    xs = as_list(spec.get("x"))
    if not xs:
        raise OESError("Choose at least one regressor for the long-run relation.")
    distinct([yn], xs)
    d, un, tn = _panel(df, spec, [yn] + xs, balanced=True)
    units = sorted(d[un].unique())
    times = sorted(d[tn].unique())
    Nn, T, k = len(units), len(times), 1 + len(xs)
    if Nn < 5 or T < 25:
        raise OESError("A panel VECM needs a balanced panel with at least 5 units and 25 periods.")
    if k > 4:
        raise OESError("Use at most three regressors in the long-run relation.")
    maxlag = int(spec.get("max_lag", 3) or 3)
    vars_ = [yn] + xs
    Ys = {u: d[d[un] == u].sort_values(tn)[vars_].to_numpy(float) for u in units}
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"Is there a long-run relation between {yn} and {', '.join(xs)} across units, how large is the long-run coefficient, and which variable adjusts to restore it?",
        [("Data structure", f"balanced panel, N = {Nn}, T = {T} ({times[0]} to {times[-1]})", "Time-series tests are run unit by unit and combined; with T this long each unit carries information."),
         ("Long-run relation", f"{yn} = c(i) + b' ({', '.join(xs)}) + error, stationary", "Normalised on the dependent variable; c(i) is restricted to the cointegrating space (no trend in levels)."),
         ("Short run", "Delta y(it) = a(i) (beta' y(i,t-1) + c(i)) + sum Gamma(ij) Delta y(i,t-j) + e(it)", "Loadings a(i) and dynamics differ by unit; the panel pools only the long-run coefficient (Breitung 2005)."),
         ("Lag search", f"1 to {maxlag} lags in levels per unit by BIC", "Lags differ by unit; the common rank test uses each unit's own lag.")],
        [(T < 40, (f"T = {T}", "Unit-level Johansen tests have low power and size distortions below about 40 periods; the panel combination helps but read single units with care."))])))
    # ---------------------------------------------------------------- stage 2
    from statsmodels.tsa.api import VAR
    lags = {}
    for u in units:
        bic = {}
        for L in range(1, maxlag + 1):
            try:
                bic[L] = VAR(Ys[u]).fit(L, trend="c").bic
            except Exception:
                pass
        lags[u] = max(1, min(bic, key=bic.get)) if bic else 1
    ur_rows = []
    for j, v in enumerate(vars_):
        for lev in ("level", "first difference"):
            ps, ts_ = [], []
            for u in units:
                x_ = Ys[u][:, j] if lev == "level" else np.diff(Ys[u][:, j])
                t_, p_ = _adf_p(x_, maxlag)
                ps.append(min(max(p_, 1e-10), 1 - 1e-10))
                ts_.append(t_)
            ps = np.array(ps)
            fisher = float(-2 * np.sum(np.log(ps)))
            pf = float(stats.chi2.sf(fisher, 2 * Nn))
            choi = float(np.sum(stats.norm.ppf(ps)) / np.sqrt(Nn))
            pc = float(stats.norm.cdf(choi))
            ur_rows.append(N.vrow(f"Maddala-Wu Fisher ADF, {v}, {lev}", fisher, pf, f(stats.chi2.ppf(0.95, 2 * Nn), 2), "unit root rejected" if pf < 0.05 else "unit root not rejected",
                                  ("Stationary in at least some units." if pf < 0.05 else "Treat as I(1) in levels.") if lev == "level" else ("Differences are stationary: I(1) confirmed." if pf < 0.05 else "May be I(2): check the data."),
                                  dist="chi2", df=[2 * Nn]))
            ur_rows.append(N.vrow(f"Choi inverse-normal Z, {v}, {lev}", choi, pc, "-1.645", "unit root rejected" if pc < 0.05 else "unit root not rejected", "Same unit p-values, combined through the normal quantile.", dist="normal"))
    tabs.append(N.stage(2, N.vtable("Panel unit-root tests (ADF by unit with BIC lags, combined p-values)", ur_rows,
                                    "Fisher and Choi combinations assume independent units; the CD test in Stage 5 shows how far that holds. MacKinnon (1996) p-values for each unit ADF.")))
    lev_rej = [v for j, v in enumerate(vars_) if ur_rows[4 * j][2] is not None and float(ur_rows[4 * j][2]) < 0.05]
    dif_ok = all(ur_rows[4 * j + 2][2] is not None and float(ur_rows[4 * j + 2][2]) < 0.05 for j in range(k))
    # cross-section dependence in the levels' first differences
    E = np.column_stack([np.diff(Ys[u][:, 0]) for u in units])
    cdv, pcd, ar_ = _cd(E)
    # Johansen per unit
    jres = {}
    tr = {r: [] for r in range(k)}
    for u in units:
        lam, V, S00, S01, S11, Te, R0, R1 = _johansen_ci(Ys[u], lags[u] - 1)
        jres[u] = (lam, V, S00, S01, S11, Te, R0, R1)
        for r in range(k):
            tr[r].append(_trace(lam, Te, r))
    rank_rows = []
    rank_sel = 0
    for r in range(k):
        kk = k - r
        mom = _TRACE_MOM.get(kk)
        lbar = float(np.mean(tr[r]))
        if mom:
            z = float(np.sqrt(Nn) * (lbar - mom[0]) / np.sqrt(mom[1]))
            pz = float(stats.norm.sf(z))
        else:
            z, pz = np.nan, np.nan
        pu = np.array([_trace_p(s_, kk) for s_ in tr[r]])
        fj = float(-2 * np.sum(np.log(np.clip(pu, 1e-6, 1))))
        pfj = float(stats.chi2.sf(fj, 2 * Nn))
        rank_rows.append(N.vrow(f"Larsson-Lyhagen-Lothgren standardised trace, H0 rank <= {r}", z, pz, "1.645", "rejected" if pz < 0.05 else "not rejected",
                                "Move to the next rank." if pz < 0.05 else f"Panel rank {r}.", dist="normal"))
        rank_rows.append(N.vrow(f"Fisher-Johansen (combined unit trace p-values), H0 rank <= {r}", fj, pfj, f(stats.chi2.ppf(0.95, 2 * Nn), 2), "rejected" if pfj < 0.05 else "not rejected",
                                f"Units rejecting at 5%: {int(np.sum(pu < 0.05))} of {Nn}.", dist="chi2", df=[2 * Nn]))
        if pz < 0.05 and rank_sel == r:
            rank_sel = r + 1
    rank_sel = min(rank_sel, k - 1)
    rank_rows.append(N.vrow("Pesaran CD on first differences of " + yn, cdv, pcd, "1.960", "dependence" if pcd < 0.05 else "no dependence",
                            "Combined tests over-reject under dependence: Stage 6 repeats them on cross-sectionally demeaned data." if pcd < 0.05 else "Independence across units is plausible.", dist="normal"))
    tabs.append(N.stage(2, N.vtable("Cointegration rank tests (Johansen trace by unit, restricted constant, combined)", rank_rows,
                                    "Moments and quantiles of the asymptotic trace distribution were simulated for this engine (Brownian motions on 1,000 steps, 20,000 draws; see the guide). "
                                    "Larsson, Lyhagen and Lothgren (2001) standardise the average trace statistic with these moments.")))
    # ---------------------------------------------------------------- stage 3
    r_use = max(1, rank_sel)
    tabs.append(N.stage(3, N.tree_table([
        ("Are the variables I(1)?", "Fisher and Choi tests on levels and differences",
         "yes" if not lev_rej and dif_ok else ("mixed: unit root rejected in levels for " + ", ".join(lev_rej) if lev_rej else "check the differences"),
         "model the levels jointly" if not lev_rej else "the Fisher test rejects if some units are stationary; the panel VECM stays valid when a variable is I(0) in some units (it adds a trivial cointegrating vector), so read the rank with care"),
        ("Is there cointegration?", f"panel rank test selects rank {rank_sel}", "yes" if rank_sel >= 1 else "no", "panel VECM with rank " + str(r_use) if rank_sel >= 1 else "no long-run relation: a panel VAR in differences fits; the VECM below is reported for comparison only"),
        ("Common or unit-specific long run?", "estimate both", "compare", "Breitung two-step pooled beta, pooled DOLS and the mean group of unit beta"),
        ("Lags", f"BIC by unit: median {int(np.median(list(lags.values())))} lag(s) in levels", "unit-specific", "short-run dynamics are never pooled")])))
    # ---------------------------------------------------------------- stage 4: unit betas, MG, Breitung, DOLS
    bvec, alph, se_a, lam_u = [], [], [], []
    for u in units:
        lam, V, S00, S01, S11, Te, R0, R1 = jres[u]
        b = V[:, 0] / V[0, 0]          # normalised on y; last element is the constant
        a = S01 @ b / (b @ S11 @ b)
        resid = R0 - np.outer(R1 @ b, a)
        Om = resid.T @ resid / Te
        sa = np.sqrt(np.diag(Om) / (b @ S11 @ b) / Te)
        bvec.append(-b[1:k])
        alph.append(a)
        se_a.append(sa)
        lam_u.append(float(a @ b[:k]))
    bvec, alph, se_a = np.array(bvec), np.array(alph), np.array(se_a)
    mg = bvec.mean(0)
    mg_se = bvec.std(0, ddof=1) / np.sqrt(Nn)
    med = np.median(bvec, 0)
    # Breitung (2005) two-step estimator
    zs, xs_l, gid = [], [], []
    for i, u in enumerate(units):
        lam, V, S00, S01, S11, Te, R0, R1 = jres[u]
        a = alph[i]
        b = np.r_[1.0, -bvec[i], 0.0]
        Om = (R0 - np.outer(R1 @ np.r_[1.0, -bvec[i], V[-1, 0] / V[0, 0]], a))
        Om = Om.T @ Om / Te
        Oi = np.linalg.inv(Om)
        w = Oi @ a / (a @ Oi @ a)
        D0, L1, Z = _lagmat(Ys[u], lags[u] - 1)
        zp = R0 @ w                         # = beta' y(t-1) + c + noise, short-run dynamics partialled out
        R1y = R1[:, :k]
        zs.append(zp - R1y[:, 0])
        xs_l.append(-R1y[:, 1:])
        gid.append(np.full(len(zp), i))
    zs, xl, gid = np.concatenate(zs), np.vstack(xs_l), np.concatenate(gid)
    zd = zs - pd.Series(zs).groupby(gid).transform("mean").to_numpy()
    xd = xl - pd.DataFrame(xl).groupby(gid).transform("mean").to_numpy()
    bb = np.linalg.lstsq(xd, zd, rcond=None)[0]
    eb = zd - xd @ bb
    s2 = eb @ eb / (len(eb) - Nn - len(bb))
    bb_se = np.sqrt(np.diag(s2 * np.linalg.inv(xd.T @ xd)))
    # pooled DOLS (one lead and lag of the differenced regressors, unit fixed effects, unit-clustered errors)
    import statsmodels.api as sm
    rows_, ys_, gg = [], [], []
    for i, u in enumerate(units):
        Y = Ys[u]
        dX = np.diff(Y[:, 1:], axis=0)
        for t in range(2, T - 1):
            rows_.append(np.r_[Y[t, 1:], dX[t], dX[t - 1], dX[t - 2]])
            ys_.append(Y[t, 0])
            gg.append(i)
    Xd = np.array(rows_)
    ys_ = np.array(ys_)
    gg = np.array(gg)
    Xdm = Xd - pd.DataFrame(Xd).groupby(gg).transform("mean").to_numpy()
    ydm = ys_ - pd.Series(ys_).groupby(gg).transform("mean").to_numpy()
    dols = sm.OLS(ydm, Xdm).fit(cov_type="cluster", cov_kwds={"groups": gg})
    est_rows = []
    for j, x_ in enumerate(xs):
        est_rows.append([x_, f(mg[j], 4), f(mg_se[j], 4), f(med[j], 4), f(bb[j], 4), f(bb_se[j], 4), f(dols.params[j], 4), f(dols.bse[j], 4)])
    tabs.append(N.stage(4, table(f"Long-run coefficients on {yn} (rank {r_use})", ["Regressor", "Mean group", "s.e.", "Median of units", "Breitung two-step", "s.e.", "Pooled DOLS", "Clustered s.e."], est_rows,
                                 "Mean group: average of unit Johansen betas (s.e. from their dispersion). Breitung (2005): pooled second step after unit-specific loadings and short-run terms. "
                                 "DOLS: Kao and Chiang (2000) / Mark and Sul (2003) with one lead and two lags of differences, unit fixed effects, standard errors clustered by unit.")))
    ad_rows = []
    for j, v in enumerate(vars_):
        ad_rows.append([f"Loading of Delta {v}", f(alph[:, j].mean(), 4), f(alph[:, j].std(ddof=1) / np.sqrt(Nn), 4), int(np.sum(np.abs(alph[:, j] / se_a[:, j]) > 1.96)),
                        "closes the gap" if (j == 0 and alph[:, j].mean() < 0) or (j > 0 and alph[:, j].mean() * bb[j - 1] > 0) else ("widens the gap on average" if j > 0 else "does not close the gap")])
    tabs.append(N.stage(4, table("Adjustment to the long-run relation (unit loadings, mean group)", ["Equation", "Mean loading", "s.e.", "Units with |t| > 1.96", "Reading"], ad_rows,
                                 f"A negative loading in the {yn} equation means {yn} falls when it is above its long-run level; a loading of the same sign as the coefficient in another equation means that variable also closes the gap.")))
    # ---------------------------------------------------------------- stage 5
    resid_inv = []
    lb_rej = 0
    from statsmodels.stats.diagnostic import acorr_ljungbox
    for i, u in enumerate(units):
        lam, V, S00, S01, S11, Te, R0, R1 = jres[u]
        b = V[:, 0] / V[0, 0]
        e = R0 - np.outer(R1 @ b, alph[i])
        resid_inv.append(e[:, 0])
        if float(acorr_ljungbox(e[:, 0], lags=[2])["lb_pvalue"].iloc[0]) < 0.05:
            lb_rej += 1
    Tm = min(len(e_) for e_ in resid_inv)
    Er = np.column_stack([e_[-Tm:] for e_ in resid_inv])
    cd2, pcd2, ar2 = _cd(Er)
    hz = mg - bb
    hv = mg_se ** 2 - bb_se ** 2
    H = float(np.sum(hz ** 2 / hv)) if np.all(hv > 0) else np.nan
    pH = float(stats.chi2.sf(H, len(xs))) if np.isfinite(H) else np.nan
    weak = [float(np.sqrt(Nn) * np.mean(alph[:, j] / se_a[:, j])) for j in range(k)]
    diag = [N.vrow(f"Pesaran CD on {yn}-equation residuals", cd2, pcd2, "1.960", "dependence" if pcd2 < 0.05 else "no dependence", "Common shocks remain: see the demeaned rerun in Stage 6." if pcd2 < 0.05 else "Units are roughly independent.", dist="normal"),
            N.vrow("Units with residual autocorrelation (Ljung-Box, 2 lags, 5%)", f"{lb_rej} of {Nn}", None, None, "acceptable" if lb_rej <= max(1, round(0.1 * Nn)) else "too many",
                   "Lag choice is adequate." if lb_rej <= max(1, round(0.1 * Nn)) else "Raise max_lag."),
            N.vrow("Hausman-type test: mean group = pooled (Breitung)", H, pH, f(stats.chi2.ppf(0.95, len(xs)), 3) if np.isfinite(H) else None,
                   "heterogeneous long run" if np.isfinite(pH) and pH < 0.05 else ("pooling not rejected" if np.isfinite(pH) else "variance difference not positive"),
                   "Report the mean group." if np.isfinite(pH) and pH < 0.05 else "The pooled beta is efficient and consistent.", dist="chi2", df=[len(xs)])]
    for j, v in enumerate(vars_):
        diag.append(N.vrow(f"Weak exogeneity of {v}: average t of its loading x sqrt(N)", weak[j], float(2 * stats.norm.sf(abs(weak[j]))), "1.960",
                           "adjusts" if abs(weak[j]) > 1.96 else "weakly exogenous", f"{v} responds to the long-run gap." if abs(weak[j]) > 1.96 else f"{v} does not move to close the gap on average.", dist="normal"))
    tabs.append(N.stage(5, N.vtable("Diagnostics", diag)))
    # ---------------------------------------------------------------- stage 6
    def breitung_on(Ysub, lagsub):
        zz, xx, gi = [], [], []
        for i, u in enumerate(Ysub):
            Y = Ysub[u]
            lam, V, S00, S01, S11, Te, R0, R1 = _johansen_ci(Y, lagsub[u] - 1)
            b = V[:, 0] / V[0, 0]
            a = S01 @ b / (b @ S11 @ b)
            e = R0 - np.outer(R1 @ b, a)
            Om = e.T @ e / Te
            Oi = np.linalg.inv(Om)
            w = Oi @ a / (a @ Oi @ a)
            zz.append(R0 @ w - R1[:, 0])
            xx.append(-R1[:, 1:k])
            gi.append(np.full(Te, i))
        zz, xx, gi = np.concatenate(zz), np.vstack(xx), np.concatenate(gi)
        zz = zz - pd.Series(zz).groupby(gi).transform("mean").to_numpy()
        xx = xx - pd.DataFrame(xx).groupby(gi).transform("mean").to_numpy()
        return np.linalg.lstsq(xx, zz, rcond=None)[0]
    rob = [["Baseline (Breitung)"] + [f(v, 4) for v in bb]]
    half = T // 2
    rob.append([f"First half ({times[0]} to {times[half - 1]})"] + [f(v, 4) for v in breitung_on({u: Ys[u][:half] for u in units}, lags)])
    rob.append([f"Second half ({times[half]} to {times[-1]})"] + [f(v, 4) for v in breitung_on({u: Ys[u][half:] for u in units}, lags)])
    rob.append(["One more lag in every unit"] + [f(v, 4) for v in breitung_on(Ys, {u: lags[u] + 1 for u in units})])
    avg = np.mean([Ys[u] for u in units], 0)
    rob.append(["Cross-sectionally demeaned data (common shocks removed)"] + [f(v, 4) for v in breitung_on({u: Ys[u] - avg for u in units}, lags)])
    loo = np.array([breitung_on({u: Ys[u] for u in units if u != v}, lags) for v in units])
    rob.append(["Leave one unit out: smallest"] + [f(loo[:, j].min(), 4) for j in range(len(xs))])
    rob.append(["Leave one unit out: largest"] + [f(loo[:, j].max(), 4) for j in range(len(xs))])
    rob.append(["Mean group (unit-specific long run)"] + [f(v, 4) for v in mg])
    tabs.append(N.stage(6, table("Robustness of the long-run coefficient", ["Specification"] + xs, rob)))
    # ---------------------------------------------------------------- stage 7
    hl = [np.log(0.5) / np.log(1 + l_) if -2 < l_ < 0 else np.nan for l_ in lam_u]
    ct = []
    for i, u in enumerate(units):
        ct.append([u, lags[u]] + [f(bvec[i, j], 3) for j in range(len(xs))] + [f(alph[i, 0], 3), f(alph[i, 1], 3), f(hl[i], 1), f(tr[0][i], 2), f(_trace_p(tr[0][i], k), 3)])
    tabs.append(N.stage(7, table("Unit results", ["Unit", "Lags"] + [f"beta {x_}" for x_ in xs] + [f"Loading {yn}", f"Loading {xs[0]}", "Half-life (periods)", "Trace r = 0", "p-value"], ct,
                                 "Half-life of a deviation from the long-run relation, from the unit's error-correction speed beta' alpha; blank when the unit does not error-correct.")))
    charts.append(chart(f"Long-run coefficient on {xs[0]} by unit", units, [("unit Johansen beta", list(bvec[:, 0])), ("Breitung pooled", [float(bb[0])] * Nn), ("mean group", [float(mg[0])] * Nn)], "", "beta", kind="bar"))
    hlm = float(np.nanmedian(hl))
    tabs.append(N.stage(7, table("Interpretation", ["Quantity", "Value", "Meaning"],
        [[f"Long-run coefficient on {xs[0]} (pooled)", f(bb[0], 3), f"A permanent rise of 1 in {xs[0]} goes with a long-run change of {N.num(bb[0], 2)} in {yn}."],
         ["Test of beta = 1 (pooled)", f((bb[0] - 1) / bb_se[0], 3), f"t statistic; {N.pv(2 * stats.norm.sf(abs((bb[0] - 1) / bb_se[0])))} for one-for-one co-movement."],
         ["Test of beta = 0 (pooled)", f(bb[0] / bb_se[0], 3), N.pv(2 * stats.norm.sf(abs(bb[0] / bb_se[0])))],
         ["Median half-life", f(hlm, 1), "periods for half of a deviation to close"]])))
    # ---------------------------------------------------------------- stage 8
    method = ("We test for unit roots in each variable with ADF regressions by unit and combine the p-values (Maddala and Wu 1999; Choi 2001). The cointegration rank is tested with Johansen trace statistics by unit, "
              "with the constant restricted to the cointegrating space, combined by the standardised average of Larsson, Lyhagen and Lothgren (2001) and by a Fisher combination. We estimate a panel VECM with "
              "unit-specific loadings and short-run dynamics and a common long-run coefficient by the two-step estimator of Breitung (2005), and compare it with pooled dynamic OLS and the mean group of unit estimates.")
    results = (f"For {Nn} units over {times[0]} to {times[-1]}, the panel rank tests select rank {rank_sel}. The pooled long-run coefficient on {xs[0]} is {N.num(bb[0], 3)} (s.e. {N.num(bb_se[0], 3)}), "
               f"against {N.num(dols.params[0], 3)} by pooled DOLS and a mean group of {N.num(mg[0], 3)} (s.e. {N.num(mg_se[0], 3)}). The average loading in the {yn} equation is {N.num(alph[:, 0].mean(), 3)}, "
               f"and the median half-life of a deviation is {N.num(hlm, 1)} periods.")
    limits = ("The combined tests assume independent units, and the CD test shows how far common shocks remain; the demeaned rerun is a partial fix only. Unit Johansen estimates are noisy in short samples, "
              "which inflates the dispersion behind the mean group, and the trace moments are simulated rather than taken from published tables.")
    referee = [("Are the series I(1)?", "Stage 2 panel unit-root tests in levels and differences."), ("Is the rank robust to cross-section dependence?", "Stage 2 CD test and the Stage 6 demeaned rerun."),
               ("Why pool the long run?", "Stage 5 Hausman-type test and the mean group in Stage 4."), ("Which variable adjusts?", "Stage 4 loadings and Stage 5 weak-exogeneity tests."),
               ("Is one unit driving the result?", "Stage 6 leave-one-out range and the Stage 7 unit table.")]
    exhibits = [("Table 1", "Panel unit-root tests", "Stage 2"), ("Table 2", "Rank tests", "Stage 2"), ("Table 3", "Long-run coefficients", "Stage 4"), ("Table 4", "Adjustment", "Stage 4"),
                ("Table 5", "Robustness", "Stage 6"), ("Figure 1", "Unit betas", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("pvecm", spec, None)
    summary = [stat("Units", Nn), stat("Periods", T), stat("Panel rank", rank_sel), stat(f"Pooled beta {xs[0]}", float(bb[0]), 4), stat(f"Mean group beta {xs[0]}", float(mg[0]), 4),
               stat(f"Mean loading {yn}", float(alph[:, 0].mean()), 4)]
    notes = ["Nine stages: design, unit-root and rank tests, model choice, panel VECM, diagnostics, robustness, unit results and interpretation, paper kit, reproducibility.",
             "References: Johansen (1991), Econometrica 59, 1551-1580; Larsson, Lyhagen and Lothgren (2001), Econometrics Journal 4, 109-142; Breitung (2005), Econometric Reviews 24, 151-173; "
             "Maddala and Wu (1999), Oxford Bulletin of Economics and Statistics 61, 631-652; Choi (2001), Journal of International Money and Finance 20, 249-272; Kao and Chiang (2000), Advances in Econometrics 15, 179-222; "
             "Feldstein and Horioka (1980), Economic Journal 90, 314-329."]
    return result("pvecm", f"Panel VECM: {yn} and {', '.join(xs)}", Nn * T, summary, tabs, charts, notes)


# ==================================================================================================== 22 panel stochastic frontier
def _nhess(fun, x, h=1e-4):
    k = len(x)
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.zeros(k), np.zeros(k)
            ei[i], ej[j] = h, h
            v = (fun(x + ei + ej) - fun(x + ei - ej) - fun(x - ei + ej) + fun(x - ei - ej)) / (4 * h * h)
            H[i, j] = H[j, i] = v
    return H


def _mle(nll, x0):
    from scipy.optimize import minimize
    best = None
    for meth in (("BFGS", "Nelder-Mead") if len(x0) <= 20 else ("BFGS",)):
        try:
            r = minimize(nll, x0 if best is None else best.x, method=meth, options={"maxiter": 20000, "gtol": 1e-7} if meth == "BFGS" else {"maxiter": 40000, "xatol": 1e-8, "fatol": 1e-10})
            if best is None or r.fun < best.fun - 1e-9:
                best = r
        except Exception:
            pass
    if best is None:
        raise OESError("The likelihood could not be maximised.")
    x = best.x
    try:
        if len(x) > 30:
            raise ValueError("too many parameters for a numerical Hessian")
        H = _nhess(nll, x)
        V = np.linalg.inv(H)
        se = np.sqrt(np.clip(np.diag(V), 0, None))
    except Exception:
        V, se = None, np.full(len(x), np.nan)
    return x, -float(best.fun), se, V


def _bc92_ll(par, y, X, gid, tt, model):
    """Battese-Coelli (1992) panel log-likelihood; model 'pl' (Pitt-Lee: eta = 0, mu = 0), 'bc92' (eta and mu free)."""
    k = X.shape[1]
    b = par[:k]
    sv2, su2 = np.exp(par[k]), np.exp(par[k + 1])
    mu = par[k + 2] if model == "bc92" else 0.0
    eta = par[k + 3] if model == "bc92" else 0.0
    e = y - X @ b
    et = np.exp(-eta * tt)
    se2 = np.bincount(gid, et * et)
    see = np.bincount(gid, et * e)
    see2 = np.bincount(gid, e * e)
    Ti = np.bincount(gid)
    den = sv2 + su2 * se2
    mus = (mu * sv2 - su2 * see) / den
    sss = np.sqrt(sv2 * su2 / den)
    su = np.sqrt(su2)
    ll = (-0.5 * Ti * np.log(2 * np.pi) - 0.5 * (Ti - 1) * np.log(sv2) - 0.5 * np.log(den) - 0.5 * see2 / sv2 + 0.5 * (mus / sss) ** 2 - 0.5 * (mu / su) ** 2
          + stats.norm.logcdf(mus / sss) - stats.norm.logcdf(mu / su))
    return ll, (mus, sss, et)


def _bc95_ll(par, y, X, Z):
    k, m = X.shape[1], Z.shape[1]
    b, dl = par[:k], par[k:k + m]
    sv2, su2 = np.exp(par[k + m]), np.exp(par[k + m + 1])
    s2 = sv2 + su2
    e = y - X @ b
    mu = Z @ dl
    ss = np.sqrt(sv2 * su2 / s2)
    ms = (sv2 * mu - su2 * e) / s2
    ll = -0.5 * np.log(2 * np.pi * s2) - 0.5 * (e + mu) ** 2 / s2 + stats.norm.logcdf(ms / ss) - stats.norm.logcdf(mu / np.sqrt(su2))
    return ll, (ms, ss)


def _hn_ll(par, y, X):
    """Pooled normal / half-normal frontier (Aigner, Lovell and Schmidt 1977)."""
    k = X.shape[1]
    b = par[:k]
    sv2, su2 = np.exp(par[k]), np.exp(par[k + 1])
    s = np.sqrt(sv2 + su2)
    lam = np.sqrt(su2 / sv2)
    e = y - X @ b
    return np.log(2) - np.log(s) + stats.norm.logpdf(e / s) + stats.norm.logcdf(-e * lam / s), e


def _exp_ll(par, y, X):
    """Pooled normal / exponential frontier."""
    k = X.shape[1]
    b = par[:k]
    sv, su = np.exp(0.5 * par[k]), np.exp(0.5 * par[k + 1])
    e = y - X @ b
    return -np.log(su) + 0.5 * (sv / su) ** 2 + e / su + stats.norm.logcdf(-e / sv - sv / su), e


def _te(ms, ss):
    return stats.norm.cdf(ms / ss - ss) / stats.norm.cdf(ms / ss) * np.exp(-ms + 0.5 * ss ** 2)


def panel_sfa(df, spec):
    yn = need(spec, "y", "log output")
    xs = as_list(spec.get("x"))
    zs = as_list(spec.get("z"))
    if len(xs) < 1:
        raise OESError("Choose the log inputs.")
    distinct([yn], xs, zs)
    d, un, tn = _panel(df, spec, [yn] + xs + zs)
    units = sorted(d[un].unique())
    Nn, n = len(units), len(d)
    gid = d[un].map({u: i for i, u in enumerate(units)}).to_numpy()
    times = sorted(d[tn].unique())
    tt = (d[tn] - d.groupby(un)[tn].transform("max")).to_numpy(float)   # t - T_i, zero in each unit's last period
    trend = spec.get("trend", "yes") != "no"
    form = spec.get("form", "auto")
    y = d[yn].to_numpy(float)
    L = d[xs].to_numpy(float)
    Lc = L - L.mean(0)               # centred logs: first-order terms are elasticities at the sample mean
    tcen = (d[tn] - d[tn].mean()).to_numpy(float)
    names_cd = ["constant"] + xs + (["trend"] if trend else [])
    Xcd = np.column_stack([np.ones(n), Lc] + ([tcen] if trend else []))
    sq, nsq = [], []
    for i in range(len(xs)):
        for j in range(i, len(xs)):
            sq.append(0.5 * Lc[:, i] * Lc[:, j] if i == j else Lc[:, i] * Lc[:, j])
            nsq.append(f"0.5 {xs[i]}^2" if i == j else f"{xs[i]} x {xs[j]}")
    if trend:
        sq.append(0.5 * tcen ** 2)
        nsq.append("0.5 trend^2")
        for i in range(len(xs)):
            sq.append(tcen * Lc[:, i])
            nsq.append(f"trend x {xs[i]}")
    Xtl = np.column_stack([Xcd] + sq)
    names_tl = names_cd + nsq
    import statsmodels.api as sm
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    Ti = np.bincount(gid)
    tabs.append(N.stage(1, N.design_table(f"How far is each unit from the best-practice frontier for {yn}, does inefficiency change over time, and what explains it?",
        [("Data structure", f"panel of {Nn} units, {len(times)} periods ({times[0]} to {times[-1]}), {n} observations" + (", balanced" if Ti.min() == Ti.max() else ", unbalanced"), "Repeated observations separate persistent inefficiency from noise."),
         ("Frontier", f"{yn} = f({', '.join(xs)}{', trend' if trend else ''}) + v(it) - u(it)", "v is symmetric noise; u >= 0 is the shortfall from the frontier. Inputs are centred so first-order terms are elasticities at the mean."),
         ("Inefficiency models", "pooled half-normal, Pitt-Lee (time-invariant), Battese-Coelli 1992 (time-varying decay), Battese-Coelli 1995 (determinants), Greene true fixed effects",
          "Each makes a different assumption about how u behaves over time and how it relates to unobserved heterogeneity."),
         ("Determinants of inefficiency", ", ".join(zs) if zs else "none", "Entered in the mean of the truncated-normal u (one-step estimation; a two-step regression on efficiency scores is biased, Wang and Schmidt 2002).")],
        [(len(times) < 5, (f"{len(times)} periods", "Time-invariant and time-varying models are hard to tell apart in short panels."))])))
    # ---------------------------------------------------------------- stage 2
    ocd = sm.OLS(y, Xcd).fit()
    otl = sm.OLS(y, Xtl).fit()
    lr_form = 2 * (otl.llf - ocd.llf)
    df_form = Xtl.shape[1] - Xcd.shape[1]
    p_form = float(stats.chi2.sf(lr_form, df_form))
    use_tl = (p_form < 0.05) if form == "auto" else (form == "translog")
    X = Xtl if use_tl else Xcd
    names = names_tl if use_tl else names_cd
    ols = otl if use_tl else ocd
    e0 = ols.resid
    m2, m3 = np.mean(e0 ** 2), np.mean(e0 ** 3)
    skew = m3 / m2 ** 1.5
    z3 = m3 / np.sqrt(6 * m2 ** 3 / n)        # Coelli (1995) M3 test
    p3 = float(stats.norm.cdf(z3))
    # pooled half-normal and LR test of no inefficiency
    k = X.shape[1]
    s0 = np.log(max(m2 * 0.5, 1e-6))
    x0 = np.r_[ols.params, s0, s0]
    nll_hn = lambda p: -np.sum(_hn_ll(p, y, X)[0])
    phn, llhn, sehn, Vhn = _mle(nll_hn, x0)
    lr_u = max(0.0, 2 * (llhn - ols.llf))
    p_u = 0.5 * float(stats.chi2.sf(lr_u, 1)) if lr_u > 0 else 0.5
    # Hausman-type: within (fixed) vs random-effects frontier slope comparison is replaced by a variance check of unit means
    um = pd.Series(e0).groupby(gid).mean()
    Fu = (np.var(um, ddof=1) * np.mean(Ti)) / m2
    p_fu = float(stats.f.sf(Fu, Nn - 1, n - Nn))
    pre = [N.vrow("LR test, Cobb-Douglas against translog", lr_form, p_form, f(stats.chi2.ppf(0.95, df_form), 3), "translog" if p_form < 0.05 else "Cobb-Douglas suffices",
                  "Use the translog; report elasticities at the mean." if p_form < 0.05 else "Keep the simpler Cobb-Douglas form.", dist="chi2", df=[df_form]),
           N.vrow("Skewness of OLS residuals (Coelli M3 test, H0: no inefficiency)", z3, p3, "-1.645", f"skewness {N.num(skew, 3)}" + ("; negative, as a frontier needs" if skew < 0 else "; wrong sign"),
                  "Inefficiency is present." if p3 < 0.05 else ("Wrong skew: the data show no one-sided error; frontier estimates will put sigma_u near zero." if skew > 0 else "Weak evidence of inefficiency."), dist="normal"),
           N.vrow("LR test of no inefficiency (pooled half-normal vs OLS)", lr_u, p_u, "2.706", "inefficiency" if p_u < 0.05 else "no inefficiency",
                  "Estimate a frontier." if p_u < 0.05 else "OLS is the frontier; efficiency scores would be uninformative.", dist="mixed chi2"),
           N.vrow("F test of equal unit means of OLS residuals", Fu, p_fu, f(stats.f.ppf(0.95, Nn - 1, n - Nn), 3), "persistent unit differences" if p_fu < 0.05 else "none",
                  "Units differ persistently: panel models that tie u to the unit (Pitt-Lee, BC92) or separate it from heterogeneity (true FE) are needed." if p_fu < 0.05 else "Pooled models are adequate.", dist="F", df=[Nn - 1, n - Nn])]
    tabs.append(N.stage(2, N.vtable("Pre-estimation tests", pre, "The LR test of no inefficiency has a mixed chi-square distribution (Coelli 1995): 5% critical value 2.706 with one restriction; the p-value is half the chi-square(1) tail.")))
    # ---------------------------------------------------------------- stage 3: candidate panel models
    nll_pl = lambda p: -np.sum(_bc92_ll(p, y, X, gid, tt, "pl")[0])
    ppl, llpl, sepl, _ = _mle(nll_pl, phn.copy())
    nll_92 = lambda p: -np.sum(_bc92_ll(p, y, X, gid, tt, "bc92")[0])
    p92, ll92, se92, V92 = _mle(nll_92, np.r_[ppl, 0.0, 0.0])
    lr_eta = max(0.0, 2 * (ll92 - llpl))
    p_eta = float(stats.chi2.sf(lr_eta, 2))
    eta, eta_se = p92[k + 3], se92[k + 3]
    res95 = None
    if zs:
        Z = np.column_stack([np.ones(n), d[zs].to_numpy(float)])
        nll_95 = lambda p: -np.sum(_bc95_ll(p, y, X, Z)[0])
        p95, ll95, se95, _ = _mle(nll_95, np.r_[phn[:k], np.zeros(Z.shape[1]), phn[k:]])
        # restricted: delta = 0 except the constant (truncated normal with a common mean)
        nll_95r = lambda p: -np.sum(_bc95_ll(np.r_[p[:k], p[k], np.zeros(len(zs)), p[k + 1:]], y, X, Z)[0])
        p95r, ll95r, _, _ = _mle(nll_95r, np.r_[phn[:k], 0.0, phn[k:]])
        lr_z = max(0.0, 2 * (ll95 - ll95r))
        p_z = float(stats.chi2.sf(lr_z, len(zs)))
        res95 = (p95, ll95, se95, lr_z, p_z)
    # Greene true fixed effects: unit dummies in the frontier, half-normal u(it)
    Dm = np.zeros((n, Nn))
    Dm[np.arange(n), gid] = 1
    Xf = np.column_stack([X[:, 1:], Dm])
    ofe = sm.OLS(y, Xf).fit()
    nll_tfe = lambda p: -np.sum(_hn_ll(p, y, Xf)[0])
    s0f = np.log(max(np.var(ofe.resid) * 0.5, 1e-6))
    ptfe, lltfe, setfe, _ = _mle(nll_tfe, np.r_[ofe.params, s0f, s0f])
    tfe_bad = np.exp(0.5 * ptfe[-2]) < 0.05 * np.sqrt(np.var(ofe.resid))
    tree = [("Functional form", f"LR {N.num(lr_form, 2)}, {N.pv(p_form)}", "translog" if use_tl else "Cobb-Douglas", "frontier in " + ("translog" if use_tl else "Cobb-Douglas") + " form"),
            ("Is there inefficiency?", f"M3 z = {N.num(z3, 2)}; LR {N.num(lr_u, 2)}", "yes" if p_u < 0.05 else "weak", "frontier models" if p_u < 0.05 else "frontier models are reported, but read sigma_u with care"),
            ("Does inefficiency change over time?", f"BC92 against Pitt-Lee: LR {N.num(lr_eta, 2)} on mu and eta, {N.pv(p_eta)}; eta = {N.num(eta, 3)}",
             "yes" if p_eta < 0.05 else "no", "Battese-Coelli 1992" if p_eta < 0.05 else "Pitt-Lee (time-invariant)")]
    if res95:
        tree.append(("Do the determinants matter?", f"BC95 LR {N.num(res95[3], 2)} on {len(zs)} restrictions, {N.pv(res95[4])}", "yes" if res95[4] < 0.05 else "no",
                     "report the BC95 determinants" if res95[4] < 0.05 else "determinants are not jointly significant"))
    tree.append(("Inefficiency or unobserved heterogeneity?", f"true fixed effects sigma_v = {N.num(np.exp(0.5 * ptfe[-2]), 3)}, sigma_u = {N.num(np.exp(0.5 * ptfe[-1]), 3)}",
                 "not identified in this panel" if tfe_bad else "compare",
                 "true FE degenerates with this few periods: keep the persistent-inefficiency models and say so" if tfe_bad else "true FE treats persistent differences as heterogeneity, so its scores measure only transient inefficiency"))
    chosen = "bc92" if p_eta < 0.05 else "pl"
    tree.append(("Main model", "", "BC92" if chosen == "bc92" else "Pitt-Lee", "efficiency scores and rankings below use it; the others are robustness"))
    tabs.append(N.stage(3, N.tree_table(tree)))
    # ---------------------------------------------------------------- stage 4
    cols = ["Parameter", "OLS", "Pooled half-normal", "Pitt-Lee", "BC92"] + (["BC95"] if res95 else []) + ["True FE"]
    rows = []
    for j, nm in enumerate(names):
        r_ = [nm, f"{N.num(ols.params[j], 4)} ({N.num(ols.bse[j], 3)})", f"{N.num(phn[j], 4)} ({N.num(sehn[j], 3)})", f"{N.num(ppl[j], 4)} ({N.num(sepl[j], 3)})", f"{N.num(p92[j], 4)} ({N.num(se92[j], 3)})"]
        if res95:
            r_.append(f"{N.num(res95[0][j], 4)} ({N.num(res95[2][j], 3)})")
        r_.append("unit dummies" if j == 0 else (f"{N.num(ptfe[j - 1], 4)}" + ("" if not np.isfinite(setfe[j - 1]) else f" ({N.num(setfe[j - 1], 3)})")))
        rows.append(r_)

    def sig(pp, a):
        return N.num(np.exp(0.5 * pp[a]), 4)
    rows.append(["sigma_v", N.num(np.sqrt(ols.mse_resid), 4), sig(phn, k), sig(ppl, k), sig(p92, k)] + ([sig(res95[0], k + 1 + len(zs))] if res95 else []) + [sig(ptfe, len(ptfe) - 2)])
    rows.append(["sigma_u", "", sig(phn, k + 1), sig(ppl, k + 1), sig(p92, k + 1)] + ([sig(res95[0], k + 2 + len(zs))] if res95 else []) + [sig(ptfe, len(ptfe) - 1)])
    rows.append(["mu (mean of the pre-truncation u)", "", "0", "0", f"{N.num(p92[k + 2], 4)} ({N.num(se92[k + 2], 3)})"] + (["in delta"] if res95 else []) + ["0"])
    rows.append(["eta (time decay)", "", "", "0", f"{N.num(eta, 4)} ({N.num(eta_se, 3)})"] + ([""] if res95 else []) + [""])
    if res95:
        for j, z_ in enumerate(["constant"] + zs):
            rows.append([f"delta: {z_}", "", "", "", "", f"{N.num(res95[0][k + j], 4)} ({N.num(res95[2][k + j], 3)})", ""])
    rows.append(["Log-likelihood", N.num(ols.llf, 3), N.num(llhn, 3), N.num(llpl, 3), N.num(ll92, 3)] + ([N.num(res95[1], 3)] if res95 else []) + [N.num(lltfe, 3)])
    tabs.append(N.stage(4, table("Frontier estimates (standard errors in brackets)", cols, rows,
                                 "Maximum likelihood; standard errors from the inverse numerical Hessian (not computed for true FE, which has a parameter per unit). In BC92 u(it) = exp(-eta (t - T_i)) u(i), so eta > 0 means inefficiency falls over time. "
                                 "In BC95 the mean of u is delta' z: a negative delta lowers inefficiency.")))
    # efficiency scores
    _, (mus, sss, et) = _bc92_ll(p92 if chosen == "bc92" else ppl, y, X, gid, tt, chosen)
    ms_it, ss_it = et * mus[gid], et * sss[gid]
    te_main = _te(ms_it, ss_it)
    _, (mus0, sss0, et0) = _bc92_ll(ppl, y, X, gid, tt, "pl")
    te_pl = _te(mus0[gid], sss0[gid])
    llh, eh = _hn_ll(phn, y, X)
    sv2, su2 = np.exp(phn[k]), np.exp(phn[k + 1])
    s2 = sv2 + su2
    te_hn = _te(-eh * su2 / s2, np.full(n, np.sqrt(sv2 * su2 / s2)))
    lt, et_ = _hn_ll(ptfe, y, Xf)
    sv2f, su2f = np.exp(ptfe[-2]), np.exp(ptfe[-1])
    te_tfe = _te(-et_ * su2f / (sv2f + su2f), np.full(n, np.sqrt(sv2f * su2f / (sv2f + su2f))))
    te95 = None
    if res95:
        _, (ms95, ss95) = _bc95_ll(res95[0], y, X, Z)
        te95 = _te(ms95, ss95)
    allte = {"Pooled half-normal": te_hn, "Pitt-Lee": te_pl, "BC92": te_main if chosen == "bc92" else _te(*(lambda r: (r[2] * r[0][gid], r[2] * r[1][gid]))(_bc92_ll(p92, y, X, gid, tt, "bc92")[1])), "True FE": te_tfe}
    if te95 is not None:
        allte["BC95"] = te95
    if tfe_bad:
        allte.pop("True FE")
    tabs.append(N.stage(4, table("Technical efficiency, E[exp(-u) | e] (Battese and Coelli 1988)", ["Model", "Mean", "Min", "Q1", "Median", "Q3", "Max"],
                                 [[m_, f(v.mean(), 3), f(v.min(), 3), f(np.quantile(v, .25), 3), f(np.median(v), 3), f(np.quantile(v, .75), 3), f(v.max(), 3)] for m_, v in allte.items()])))
    # ---------------------------------------------------------------- stage 5
    from scipy.stats import spearmanr
    um_te = {m_: pd.Series(v).groupby(gid).mean().to_numpy() for m_, v in allte.items()}
    keys = list(um_te)
    rk = [[a] + [f(spearmanr(um_te[a], um_te[b_])[0], 3) for b_ in keys] for a in keys]
    tabs.append(N.stage(5, table("Rank correlation of unit mean efficiency across models (Spearman)", ["Model"] + keys, rk,
                                 "High correlations mean the ranking of units does not hinge on the model; true FE often differs because it attributes persistent gaps to heterogeneity.")))
    gam = su2 / s2
    eff_by_t = pd.Series(te_main).groupby(d[tn].to_numpy()).mean()
    resid_main = y - X @ (p92[:k] if chosen == "bc92" else ppl[:k])
    sk2 = float(stats.skew(resid_main))
    diag = [N.vrow("gamma = sigma_u^2 / (sigma_u^2 + sigma_v^2), pooled model", gam, None, None, N.pct(gam), "Share of the composed-error variance due to inefficiency; near zero means the frontier collapses to OLS."),
            N.vrow("Skewness of frontier residuals, main model", sk2, None, "< 0", "negative" if sk2 < 0 else "positive", "Negative skew is consistent with a one-sided term."),
            N.vrow(f"Change in mean efficiency, {times[0]} to {times[-1]} (main model)", float(eff_by_t.iloc[-1] - eff_by_t.iloc[0]), None, None,
                   "constant" if abs(eff_by_t.iloc[-1] - eff_by_t.iloc[0]) < 1e-9 else ("rising" if eff_by_t.iloc[-1] > eff_by_t.iloc[0] else "falling"),
                   "Follows the sign of eta in BC92; constant by construction in Pitt-Lee.")]
    if tfe_bad:
        diag.append(N.vrow("True fixed effects: sigma_v at the maximum", float(np.exp(0.5 * ptfe[-2])), None, None, "degenerate",
                           f"With {int(np.mean(Ti))} periods per unit the unit dummies absorb the noise (incidental parameters; Chen, Schmidt and Wang 2014). Its scores are not reported as evidence."))
    tabs.append(N.stage(5, N.vtable("Diagnostics", diag)))
    # ---------------------------------------------------------------- stage 6
    nll_ex = lambda p: -np.sum(_exp_ll(p, y, X)[0])
    pex, llex, seex, _ = _mle(nll_ex, phn.copy())
    lex, eex = _exp_ll(pex, y, X)
    svx, sux = np.exp(0.5 * pex[k]), np.exp(0.5 * pex[k + 1])
    A = -eex / svx - svx / sux
    te_ex = stats.norm.cdf(A - svx) / stats.norm.cdf(A) * np.exp(eex + svx ** 2 / sux + 0.5 * svx ** 2)
    rob = [["Main model (" + ("BC92" if chosen == "bc92" else "Pitt-Lee") + ")", f(te_main.mean(), 3), "1.000"],
           ["Pooled exponential u", f(te_ex.mean(), 3), f(spearmanr(pd.Series(te_ex).groupby(gid).mean(), um_te["BC92" if chosen == "bc92" else "Pitt-Lee"])[0], 3)]]
    # drop the 5% most extreme OLS residuals
    keep = np.abs(e0 - np.median(e0)) < np.quantile(np.abs(e0 - np.median(e0)), 0.95)
    pk, llk, _, _ = _mle(lambda p: -np.sum(_bc92_ll(p, y[keep], X[keep], pd.factorize(gid[keep])[0], tt[keep], chosen)[0]), (p92 if chosen == "bc92" else ppl).copy())
    _, (mk, sk_, ek) = _bc92_ll(pk, y[keep], X[keep], pd.factorize(gid[keep])[0], tt[keep], chosen)
    te_k = _te(ek * mk[pd.factorize(gid[keep])[0]], ek * sk_[pd.factorize(gid[keep])[0]])
    rob.append(["Main model without the 5% largest residuals", f(te_k.mean(), 3), ""])
    alt_form = Xcd if use_tl else Xtl
    pa, lla, _, _ = _mle(lambda p: -np.sum(_bc92_ll(p, y, alt_form, gid, tt, chosen)[0]),
                         np.r_[sm.OLS(y, alt_form).fit().params, (p92 if chosen == "bc92" else ppl)[k:]])
    _, (ma, sa_, ea) = _bc92_ll(pa, y, alt_form, gid, tt, chosen)
    te_a = _te(ea * ma[gid], ea * sa_[gid])
    rob.append([("Cobb-Douglas" if use_tl else "Translog") + " form, main model", f(te_a.mean(), 3), f(spearmanr(pd.Series(te_a).groupby(gid).mean(), um_te["BC92" if chosen == "bc92" else "Pitt-Lee"])[0], 3)])
    tabs.append(N.stage(6, table("Robustness of efficiency", ["Variant", "Mean efficiency", "Rank correlation with the main model"], rob)))
    # ---------------------------------------------------------------- stage 7
    bmain = p92[:k] if chosen == "bc92" else ppl[:k]
    el = [[x_, f(bmain[1 + i], 4)] for i, x_ in enumerate(xs)]
    rts = float(np.sum(bmain[1:1 + len(xs)]))
    el.append(["Returns to scale (sum of elasticities at the mean)", f(rts, 4)])
    if trend:
        el.append(["Technical change per period (trend coefficient)", f(bmain[1 + len(xs)], 4)])
    tabs.append(N.stage(7, table("Elasticities at the sample mean (main model)", ["Quantity", "Value"], el)))
    ut = pd.DataFrame({"u": units[0:0] or [units[i] for i in gid], "te": te_main})
    um_ = ut.groupby("u").te.mean().sort_values()
    tabs.append(N.stage(7, table("Least and most efficient units (main model, mean over periods)", ["Unit", "Mean efficiency", "Rank"],
                                 [[u, f(v, 3), i + 1] for i, (u, v) in enumerate(um_.items()) if i < 5 or i >= len(um_) - 5])))
    charts.append(chart("Mean technical efficiency by period", [str(t_) for t_ in eff_by_t.index], [(m_, list(pd.Series(v).groupby(d[tn].to_numpy()).mean())) for m_, v in allte.items()], "", "efficiency"))
    if res95:
        tabs.append(N.stage(7, table("Determinants of inefficiency (BC95)", ["Variable", "delta", "s.e.", "Reading"],
                                     [[z_, f(res95[0][k + 1 + j], 4), f(res95[2][k + 1 + j], 4), "raises efficiency" if res95[0][k + 1 + j] < 0 else "lowers efficiency"] for j, z_ in enumerate(zs)])))
    # ---------------------------------------------------------------- stage 8
    method = (f"We estimate stochastic production frontiers on a panel of {Nn} units over {len(times)} periods, in " + ("translog" if use_tl else "Cobb-Douglas") +
              " form with inputs centred at the sample mean. We compare a pooled normal-half-normal model, the time-invariant model of Pitt and Lee (1981), the time-varying decay model of Battese and Coelli (1992)"
              + (", the inefficiency-effects model of Battese and Coelli (1995) with " + ", ".join(zs) if zs else "") +
              " and the true fixed-effects model of Greene (2005). Efficiency is E[exp(-u)|e] (Battese and Coelli 1988).")
    results = (f"The skewness test and the LR test of no inefficiency (LR = {N.num(lr_u, 2)}) " + ("support" if p_u < 0.05 else "give weak support to") +
               f" a one-sided error. In BC92, eta = {N.num(eta, 3)} (s.e. {N.num(eta_se, 3)}); the LR test against Pitt-Lee gives {N.pv(p_eta)}. Mean efficiency in the main model is {N.num(te_main.mean(), 3)}, "
               f"ranging from {N.num(um_.min(), 3)} to {N.num(um_.max(), 3)} across units. Returns to scale at the mean are {N.num(rts, 3)}.")
    limits = ("Efficiency is identified by distributional assumptions on u and v; the rank correlations show how far rankings depend on them. Pitt-Lee and BC92 attribute all persistent unit differences "
              "to inefficiency, true fixed effects to heterogeneity; the truth is likely in between. Inputs are taken as exogenous.")
    referee = [("Is there inefficiency at all?", "Stage 2 skewness and LR tests."), ("Why this distribution and this time pattern?", "Stage 3 tree and the Stage 6 exponential variant."),
               ("Are rankings robust?", "Stage 5 rank correlations and Stage 6."), ("Heterogeneity or inefficiency?", "Stage 4 true fixed-effects column."),
               ("What explains inefficiency?", "Stage 7 BC95 determinants, estimated in one step.")]
    exhibits = [("Table 1", "Pre-tests", "Stage 2"), ("Table 2", "Frontier estimates", "Stage 4"), ("Table 3", "Efficiency distribution", "Stage 4"), ("Table 4", "Rank correlations", "Stage 5"),
                ("Table 5", "Determinants", "Stage 7"), ("Figure 1", "Efficiency over time", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("panel_sfa", spec, None)
    summary = [stat("Units", Nn), stat("Observations", n), stat("Form", "translog" if use_tl else "Cobb-Douglas"), stat("eta (BC92)", float(eta), 4),
               stat("Mean efficiency", float(te_main.mean()), 3), stat("Returns to scale", rts, 3)]
    notes = ["Nine stages: design, form and inefficiency tests, model tree, five frontier models, diagnostics, robustness, elasticities and determinants, paper kit, reproducibility.",
             "References: Aigner, Lovell and Schmidt (1977), Journal of Econometrics 6, 21-37; Pitt and Lee (1981), Journal of Development Economics 9, 43-64; Battese and Coelli (1988), Journal of Econometrics 38, 387-399; "
             "Battese and Coelli (1992), Journal of Productivity Analysis 3, 153-169; Battese and Coelli (1995), Empirical Economics 20, 325-332; Coelli (1995), Journal of Productivity Analysis 6, 247-268; "
             "Greene (2005), Journal of Econometrics 126, 269-303; Wang and Schmidt (2002), Journal of Productivity Analysis 18, 129-144."]
    return result("panel_sfa", f"Panel stochastic frontier: {yn}", n, summary, tabs, charts, notes)


# ==================================================================================================== 23 convergence clubs (Phillips-Sul)
def _qs_lrv(x):
    """Long-run variance with the quadratic-spectral kernel and Andrews (1991) AR(1) plug-in bandwidth."""
    x = np.asarray(x, float)
    t = len(x)
    x1, x2 = x[:-1], x[1:]
    b1 = float(x1 @ x2 / (x1 @ x1)) if x1 @ x1 > 0 else 0.0
    b1 = min(b1, 0.97)
    a = 4 * b1 ** 2 / (1 - b1) ** 4
    B = 1.3221 * (a * t) ** 0.2 if a > 0 else 1e-6
    out = float(x @ x / t)
    for j in range(1, t):
        z = 6 * np.pi / 5 * j / B
        kq = 25 / (12 * np.pi ** 2 * (j / B) ** 2) * (np.sin(z) / z - np.cos(z))
        out += 2 * kq * float(x[:-j] @ x[j:]) / t
    return max(out, 1e-300)


def _logt(Y, r=1 / 3):
    """Phillips and Sul (2007) log t regression on a N x T matrix of (filtered) log levels; returns b, se, t."""
    h = Y / Y.mean(0, keepdims=True)
    H = ((h - 1) ** 2).mean(0)
    T = Y.shape[1]
    tt = np.arange(int(round(T * r)) + 1, T + 1)
    lhs = np.log(H[0] / H[tt - 1]) - 2 * np.log(np.log(tt))
    X = np.column_stack([np.ones(len(tt)), np.log(tt)])
    bb = np.linalg.lstsq(X, lhs, rcond=None)[0]
    e = lhs - X @ bb
    v = _qs_lrv(e) * np.linalg.inv(X.T @ X)[1, 1]
    se = float(np.sqrt(v))
    return float(bb[1]), se, float(bb[1] / se)


def _ps_clubs(Y, order, r, cstar=0.0, crit=-1.65):
    """Club clustering of Phillips and Sul (2007, 2009). order: unit indices sorted by the ordering variable, highest first.
    Returns a list of clubs (index arrays) and the divergent units."""
    rest = list(order)
    clubs = []
    while len(rest) > 1:
        if _logt(Y[rest], r)[2] > crit:
            clubs.append(np.array(rest))
            rest = []
            break
        # core group: first adjacent pair that converges, then grow while t > crit; keep the size with the largest t
        start = None
        for i in range(len(rest) - 1):
            if _logt(Y[rest[i:i + 2]], r)[2] > crit:
                start = i
                break
        if start is None:
            break
        best_k, best_t, k = 2, _logt(Y[rest[start:start + 2]], r)[2], 2
        while start + k < len(rest):
            tk = _logt(Y[rest[start:start + k + 1]], r)[2]
            if tk <= crit:
                break
            k += 1
            if tk > best_t:
                best_k, best_t = k, tk
        core = rest[start:start + best_k]
        others = [u for u in rest if u not in core]
        cand = [u for u in others if _logt(Y[core + [u]], r)[2] > cstar]
        club = core + cand
        if _logt(Y[club], r)[2] <= crit:
            club = core
        clubs.append(np.array(club))
        rest = [u for u in rest if u not in club]
    return clubs, np.array(rest, dtype=int)


def _merge_clubs(Y, clubs, r, crit=-1.65):
    """Merge adjacent clubs when the merged group passes the log t test (Phillips and Sul 2009)."""
    out = [list(c_) for c_ in clubs]
    tests = []
    i = 0
    while i < len(out) - 1:
        b, se, t_ = _logt(Y[out[i] + out[i + 1]], r)
        tests.append((len(out), i, b, t_))
        if t_ > crit:
            out[i] = out[i] + out[i + 1]
            del out[i + 1]
        else:
            i += 1
    return [np.array(c_) for c_ in out], tests


def _hp(x, lam):
    from statsmodels.tsa.filters.hp_filter import hpfilter
    return hpfilter(x, lamb=lam)[1]


def _ari(a, b):
    """Adjusted Rand index of two labelings."""
    from math import comb
    a, b = np.asarray(a), np.asarray(b)
    ua, ub = np.unique(a), np.unique(b)
    C = np.array([[np.sum((a == i) & (b == j)) for j in ub] for i in ua])
    s = sum(comb(int(v), 2) for v in C.ravel())
    sa = sum(comb(int(v), 2) for v in C.sum(1))
    sb = sum(comb(int(v), 2) for v in C.sum(0))
    n = len(a)
    e = sa * sb / comb(n, 2)
    m = 0.5 * (sa + sb)
    return float((s - e) / (m - e)) if m != e else 1.0


def clubs(df, spec):
    yn = need(spec, "y", "income per capita")
    d, un, tn = _panel(df, spec, [yn], balanced=True)
    units = sorted(d[un].unique())
    times = sorted(d[tn].unique())
    Nn, T = len(units), len(times)
    if Nn < 10 or T < 15:
        raise OESError("Club convergence needs a balanced panel with at least 10 units and 15 periods.")
    W = _wide(d, un, tn, yn).loc[times, units].to_numpy(float).T      # N x T
    if (W <= 0).any() and spec.get("log", "yes") != "no":
        raise OESError("The log transformation needs positive values; set log to no for data already in logs.")
    lam = float(spec.get("hp_lambda", 400) or 400)
    r = float(spec.get("trim", 1 / 3) or 1 / 3)
    cstar = float(spec.get("cstar", 0) or 0)
    L = np.log(W) if spec.get("log", "yes") != "no" else W
    Y = np.array([_hp(L[i], lam) for i in range(Nn)]) if lam > 0 else L.copy()
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"Do all units converge to one steady-state path in {yn}, and if not, which convergence clubs do they form?",
        [("Data structure", f"balanced panel, N = {Nn}, T = {T} ({times[0]} to {times[-1]})", "The log t test needs T large enough to drop the first third and still run a time regression."),
         ("Transformation", ("log, then " if spec.get("log", "yes") != "no" else "") + (f"Hodrick-Prescott trend with lambda = {N.num(lam, 0)}" if lam > 0 else "no filter"),
          "Phillips and Sul work with the trend component so that business cycles do not drive the transition paths."),
         ("Relative transition path", "h(it) = y(it) / mean over units of y(t); H(t) = mean of (h(it) - 1)^2", "Convergence means H(t) falls to zero."),
         ("log t regression", f"log(H(1)/H(t)) - 2 log(log t) = a + b log t + u, t from the first {N.pct(r, 0)} dropped", "One-sided t test on b with a HAC standard error: t(b) < -1.65 rejects convergence; b = 2 alpha measures the speed.")],
        [(T < 25, (f"T = {T}", "The log t test has little power in short panels; club membership near the boundary is uncertain."))])))
    # ---------------------------------------------------------------- stage 2
    b0, se0, t0 = _logt(Y, r)
    sd = L.std(0)
    tsd = np.arange(T)
    sl = stats.linregress(tsd, sd)
    g = (L[:, -1] - L[:, 0]) / (T - 1)
    bl = stats.linregress(L[:, 0], g)
    pre = [N.vrow("log t test, all units (H0: convergence)", t0, float(stats.norm.cdf(t0)), "-1.65", "convergence rejected" if t0 < -1.65 else "convergence not rejected",
                  "Search for clubs." if t0 < -1.65 else "All units form one club: stop at Stage 4.", dist="normal"),
           N.vrow(f"Sigma convergence: trend in the cross-section s.d. of log {yn}", sl.slope, sl.pvalue, None, "dispersion falling" if sl.slope < 0 and sl.pvalue < 0.05 else ("dispersion rising" if sl.slope > 0 and sl.pvalue < 0.05 else "no trend"),
                  "Rising dispersion is consistent with rejection of overall convergence."),
           N.vrow("Beta convergence: average growth on initial log level", bl.slope, bl.pvalue, None, "catch-up" if bl.slope < 0 and bl.pvalue < 0.05 else "no catch-up",
                  "Beta convergence is neither necessary nor sufficient for the log t test (Phillips and Sul 2007, section 2); report it for comparison only.")]
    tabs.append(N.stage(2, N.vtable("Is there overall convergence?", pre, f"log t coefficient b = {N.num(b0, 4)} (s.e. {N.num(se0, 4)}); HAC with the quadratic-spectral kernel and an AR(1) plug-in bandwidth (Andrews 1991).")))
    # ---------------------------------------------------------------- stage 3
    ref = spec.get("order_by", "last")
    keyv = Y[:, -1] if ref == "last" else Y[:, -max(1, T // 3):].mean(1)
    order = list(np.argsort(-keyv))
    cl0, dv0 = _ps_clubs(Y, order, r, cstar)
    clm, mtests = _merge_clubs(Y, cl0, r)
    tabs.append(N.stage(3, N.tree_table([
        ("Overall convergence?", f"log t = {N.num(t0, 2)}", "no" if t0 < -1.65 else "yes", "cluster into clubs" if t0 < -1.65 else "one club"),
        ("Ordering for the core group", "trend level in the last period" if ref == "last" else "mean trend level over the last third", "highest first", "core group: the adjacent pair, then the largest group, with the highest log t"),
        ("Sieve threshold c*", f"c* = {N.num(cstar, 2)}", "conservative" if cstar >= 0 else "liberal", "a unit joins the core if core + unit has log t > c*; c* = 0 is the Phillips-Sul choice for moderate T"),
        ("Initial clubs", f"{len(cl0)} club(s) and {len(dv0)} divergent unit(s)", "", "test adjacent clubs for merging"),
        ("Merging", f"{len(cl0) - len(clm)} merge(s) pass the log t test", "", f"final classification: {len(clm)} club(s)")])))
    # ---------------------------------------------------------------- stage 4
    lab = np.full(Nn, -1)
    for j, c_ in enumerate(clm):
        lab[c_] = j
    crow = []
    for j, c_ in enumerate(clm):
        bj, sej, tj = _logt(Y[c_], r) if len(c_) > 1 else (np.nan, np.nan, np.nan)
        mem = [units[i] for i in sorted(c_, key=lambda i: -keyv[i])]
        crow.append([f"Club {j + 1}", len(c_), f(bj, 4), f(sej, 4), f(tj, 3), ", ".join(mem[:15]) + (" ..." if len(mem) > 15 else "")])
    if len(dv0):
        bd, sed, td = _logt(Y[dv0], r) if len(dv0) > 1 else (np.nan, np.nan, np.nan)
        crow.append(["Divergent", len(dv0), f(bd, 4), f(sed, 4), f(td, 3), ", ".join(units[i] for i in dv0)])
    tabs.append(N.stage(4, table("Convergence clubs after merging", ["Club", "Units", "b", "s.e.", "t(b)", "Members (highest first)"], crow,
                                 "Each club passes the log t test (t > -1.65). b >= 2 means convergence in levels; 0 <= b < 2 means conditional convergence in growth rates.")))
    init = []
    for j, c_ in enumerate(cl0):
        bj, sej, tj = _logt(Y[c_], r) if len(c_) > 1 else (np.nan, np.nan, np.nan)
        init.append([f"Initial club {j + 1}", len(c_), f(bj, 4), f(tj, 3)])
    tabs.append(N.stage(4, table("Initial clubs before merging", ["Club", "Units", "b", "t(b)"], init)))
    # ---------------------------------------------------------------- stage 5
    diag = []
    for (nc, i, bm, tm) in mtests:
        diag.append(N.vrow(f"Merge test: initial clubs {i + 1} and {i + 2} (of {nc} at that step)", tm, float(stats.norm.cdf(tm)), "-1.65", "merge" if tm > -1.65 else "keep separate",
                           "The two groups converge to the same path." if tm > -1.65 else "Distinct steady states.", dist="normal"))
    for j in range(len(clm) - 1):
        bm, sem, tm = _logt(Y[np.r_[clm[j], clm[j + 1]]], r)
        diag.append(N.vrow(f"Final clubs {j + 1} and {j + 2} together", tm, float(stats.norm.cdf(tm)), "-1.65", "rejected" if tm < -1.65 else "not rejected",
                           "Club boundaries are supported." if tm < -1.65 else "Boundary is weak.", dist="normal"))
    tabs.append(N.stage(5, N.vtable("Diagnostics: are the clubs distinct?", diag)))
    # ---------------------------------------------------------------- stage 6
    def classify(Yv, rr, cs, by):
        kv = Yv[:, -1] if by == "last" else Yv[:, -max(1, T // 3):].mean(1)
        c1, dv = _ps_clubs(Yv, list(np.argsort(-kv)), rr, cs)
        cm, _ = _merge_clubs(Yv, c1, rr)
        lb = np.full(Nn, -1)
        for j_, c_ in enumerate(cm):
            lb[c_] = j_
        return lb, len(cm), len(dv)
    rob = []
    for nm, Yv, rr, cs, by in [("HP lambda = 100", np.array([_hp(L[i], 100) for i in range(Nn)]), r, cstar, ref),
                               ("HP lambda = 1600", np.array([_hp(L[i], 1600) for i in range(Nn)]), r, cstar, ref),
                               ("Trim 0.2", Y, 0.2, cstar, ref), ("Trim 0.4", Y, 0.4, cstar, ref),
                               ("c* = -1.65 (liberal sieve)", Y, r, -1.65, ref),
                               ("Order by the mean of the last third", Y, r, cstar, "last3" if ref == "last" else "last")]:
        lb, nc, nd = classify(Yv, rr, cs, by)
        rob.append([nm, nc, nd, f(_ari(lab, lb), 3)])
    tabs.append(N.stage(6, table("Robustness of the classification", ["Variant", "Clubs", "Divergent", "Adjusted Rand index with the baseline"], rob,
                                 "An adjusted Rand index of 1 means the same partition; values above about 0.7 mean most units keep their club.")))
    # ---------------------------------------------------------------- stage 7
    h = Y / Y.mean(0, keepdims=True)
    ser = [(f"Club {j + 1}", list(h[c_].mean(0))) for j, c_ in enumerate(clm)]
    if len(dv0):
        ser.append(("Divergent", list(h[dv0].mean(0))))
    charts.append(chart("Relative transition paths by club (average h(it))", [str(t_) for t_ in times], ser, "", "relative to the cross-section mean"))
    ch = []
    for j, c_ in enumerate(clm):
        ch.append([f"Club {j + 1}", len(c_), f(np.exp(L[c_, 0]).mean(), 1), f(np.exp(L[c_, -1]).mean(), 1), N.pct(float(g[c_].mean()), 2), f(h[c_, -1].mean(), 3)])
    tabs.append(N.stage(7, table("Club characteristics", ["Club", "Units", f"Mean {yn} in {times[0]}", f"Mean {yn} in {times[-1]}", "Average growth a year (log points)", "Relative level at the end"], ch)))
    # ---------------------------------------------------------------- stage 8
    method = (f"We test for convergence with the log t regression of Phillips and Sul (2007) on the Hodrick-Prescott trend of log {yn} (lambda = {N.num(lam, 0)}), dropping the first {N.pct(r, 0)} of the sample "
              f"and using a HAC standard error. When convergence is rejected we apply their clustering algorithm: units are ordered by the final-period level, a core group is formed, and units join it when "
              f"the core plus the unit passes the test at c* = {N.num(cstar, 2)}; adjacent clubs are merged when they converge together (Phillips and Sul 2009).")
    results = (f"Overall convergence is {'rejected' if t0 < -1.65 else 'not rejected'} (b = {N.num(b0, 3)}, t = {N.num(t0, 2)}). The algorithm finds {len(cl0)} initial clubs, which merge into {len(clm)}, "
               f"of sizes {', '.join(str(len(c_)) for c_ in clm)}" + (f", with {len(dv0)} divergent unit(s)" if len(dv0) else "") + ". "
               f"The classification is stable to the filter and trimming choices (adjusted Rand index from {N.num(min(float(x_[3]) for x_ in rob), 2)} to {N.num(max(float(x_[3]) for x_ in rob), 2)}).")
    limits = ("The log t test is a test of relative convergence in a factor model; it has low power in short samples and depends on the trend filter and the trimming fraction. Clubs are "
              "statistical groupings, not structural regimes, and membership of units near club boundaries is uncertain.")
    referee = [("Why not beta convergence?", "Stage 2 compares beta, sigma and log t evidence."), ("How sensitive are the clubs to the filter?", "Stage 6 rows for lambda = 100 and 1600."),
               ("Are the clubs distinct?", "Stage 5 merge tests."), ("What characterises each club?", "Stage 7 table and transition paths."),
               ("Does the sieve threshold matter?", "Stage 6 row with c* = -1.65.")]
    exhibits = [("Table 1", "Overall convergence tests", "Stage 2"), ("Table 2", "Clubs", "Stage 4"), ("Table 3", "Merge tests", "Stage 5"), ("Table 4", "Robustness", "Stage 6"),
                ("Table 5", "Club characteristics", "Stage 7"), ("Figure 1", "Transition paths", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("clubs", spec, None)
    summary = [stat("Units", Nn), stat("Periods", T), stat("log t (all)", t0, 3), stat("Clubs", len(clm)), stat("Divergent units", len(dv0))]
    notes = ["Nine stages: design, overall convergence tests, clustering choices, clubs, merge tests, robustness, transition paths and club profiles, paper kit, reproducibility.",
             "References: Phillips and Sul (2007), Econometrica 75, 1771-1855; Phillips and Sul (2009), Journal of Applied Econometrics 24, 1153-1185; Andrews (1991), Econometrica 59, 817-858; "
             "Sichera and Pizzuto (2019), R Journal 11(2), 142-151 (ConvergenceClubs package and the 152-country data)."]
    return result("clubs", f"Convergence clubs: {yn}", Nn * T, summary, tabs, charts, notes)


# ==================================================================================================== 24 climate damage function
def _detrend_by_unit(M, gid, tpos, order):
    """Residualise the columns of M on unit-specific polynomials in time of the given order (0 = unit means)."""
    out = np.empty_like(M, dtype=float)
    for g_ in np.unique(gid):
        ix = np.where(gid == g_)[0]
        tt = tpos[ix] - tpos[ix].mean()
        P = np.column_stack([tt ** p for p in range(order + 1)])
        out[ix] = M[ix] - P @ np.linalg.lstsq(P, M[ix], rcond=None)[0]
    return out


def _fe_fit(y, X, gid, tid, tpos, order, cluster=None):
    """y on X with unit effects, unit polynomial trends of the given order and period effects (FWL). Cluster by unit."""
    tl = np.unique(tid)
    Dt = (tid[:, None] == tl[None, 1:]).astype(float)
    Mall = _detrend_by_unit(np.column_stack([y, X, Dt]), gid, tpos, order)
    yy, XX = Mall[:, 0], Mall[:, 1:]
    b = np.linalg.lstsq(XX, yy, rcond=None)[0]
    e = yy - XX @ b
    k = X.shape[1]
    A = np.linalg.pinv(XX.T @ XX)
    cl = gid if cluster is None else cluster
    S = np.zeros((XX.shape[1], XX.shape[1]))
    for g_ in np.unique(cl):
        ix = cl == g_
        s_ = XX[ix].T @ e[ix]
        S += np.outer(s_, s_)
    G = len(np.unique(cl))
    V = A @ S @ A * G / (G - 1)
    return b[:k], V[:k, :k], e


def climate_damage(df, spec):
    yn = need(spec, "y", "growth of income per capita")
    tn_ = need(spec, "temp", "temperature")
    pn = spec.get("precip") or ""
    xs = [tn_] + ([pn] if pn else [])
    d, un, tn = _panel(df, spec, [yn] + xs)
    units = sorted(d[un].unique())
    Nn, n = len(units), len(d)
    gid = d[un].map({u: i for i, u in enumerate(units)}).to_numpy()
    tid = d[tn].to_numpy()
    tpos = tid.astype(float)
    order = int(spec.get("trend_order", 2) if spec.get("trend_order") not in (None, "") else 2)
    seed = N.seed_of(spec, 2015)
    rng = np.random.default_rng(seed)
    B = int(spec.get("boot", 200) or 200)
    y = d[yn].to_numpy(float)
    Tm = d[tn_].to_numpy(float)
    X = np.column_stack([Tm, Tm ** 2] + ([d[pn].to_numpy(float), d[pn].to_numpy(float) ** 2] if pn else []))
    names = [tn_, f"{tn_}^2"] + ([pn, f"{pn}^2"] if pn else [])
    times = sorted(np.unique(tid))
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    Ti = np.bincount(gid)
    tabs.append(N.stage(1, N.design_table(f"How does {yn} respond to year-to-year changes in {tn_}, is the response nonlinear, and what is the growth-maximising {tn_}?",
        [("Data structure", f"unbalanced panel, {Nn} units, {times[0]} to {times[-1]}, {n} observations (median {int(np.median(Ti))} years per unit)", "Identification comes from within-unit deviations of weather from the unit's own trend."),
         ("Model", f"{yn}(it) = b1 T + b2 T^2" + (" + c1 P + c2 P^2" if pn else "") + f" + unit effect + year effect + unit trends (order {order}) + e(it)",
          "Burke, Hsiang and Miguel (2015): the quadratic lets the marginal effect depend on the unit's climate; year effects absorb global shocks."),
         ("Estimand", "the marginal effect dg/dT = b1 + 2 b2 T and the optimum T* = -b1 / (2 b2)", "Effects on growth, not levels: Stage 6 tests whether they persist with lags (Dell, Jones and Olken 2012)."),
         ("Inference", "standard errors clustered by unit; block bootstrap over units for T*", "Weather is spatially correlated; Stage 5 checks cross-sectional dependence.")])))
    # ---------------------------------------------------------------- stage 2
    Ttil = _detrend_by_unit(np.column_stack([Tm]), gid, tpos, order)[:, 0]
    tl = np.unique(tid)
    Dt = (tid[:, None] == tl[None, 1:]).astype(float)
    resT = Ttil - _detrend_by_unit(Dt, gid, tpos, order) @ np.linalg.lstsq(_detrend_by_unit(Dt, gid, tpos, order), Ttil, rcond=None)[0]
    Tw = Tm - pd.Series(Tm).groupby(gid).transform("mean").to_numpy()
    share = float(np.var(resT) / np.var(Tw))
    bq, Vq, eq = _fe_fit(y, X, gid, tid, tpos, order)
    tq = bq[1] / np.sqrt(Vq[1, 1])
    pq = float(2 * stats.norm.sf(abs(tq)))
    Wj = float(bq[:2] @ np.linalg.solve(Vq[:2, :2], bq[:2]))
    pW = float(stats.chi2.sf(Wj, 2))
    E = pd.DataFrame({"u": gid, "t": tid, "e": eq}).pivot(index="t", columns="u", values="e").to_numpy()
    cdv, pcd, ar_ = _cd(E)
    pre = [N.vrow(f"Share of within-unit {tn_} variance left after trends and year effects", share, None, None, N.pct(share), "This within variation identifies the model; a small share means noisy estimates."),
           N.vrow(f"Wald test that {tn_} and {tn_}^2 are jointly zero", Wj, pW, f(stats.chi2.ppf(0.95, 2), 3), "weather matters" if pW < 0.05 else "no detectable effect",
                  "Report the response function." if pW < 0.05 else "Report the null effect and its confidence band.", dist="chi2", df=[2]),
           N.vrow(f"t test of the quadratic term {tn_}^2", tq, pq, "1.960", "nonlinear" if pq < 0.05 else "linear adequate",
                  "Keep the quadratic and compute the optimum." if pq < 0.05 else "The optimum is not identified; use the linear model.", dist="normal"),
           N.vrow("Pesaran CD on residuals", cdv, pcd, "1.960", "dependence" if pcd < 0.05 else "no dependence",
                  "Year effects leave common shocks: Stage 6 adds Driscoll-Kraay-type (by-year) clustering." if pcd < 0.05 else "Year effects capture the common shocks.", dist="normal")]
    tabs.append(N.stage(2, N.vtable("Pre-estimation tests", pre)))
    # ---------------------------------------------------------------- stage 3: trend order by BIC and tree
    bics = {}
    for o in (0, 1, 2):
        b_, V_, e_ = _fe_fit(y, X, gid, tid, tpos, o)
        kpar = X.shape[1] + (o + 1) * Nn + len(tl) - 1
        bics[o] = n * np.log(e_ @ e_ / n) + kpar * np.log(n)
    ob = min(bics, key=bics.get)
    nonlin = pq < 0.05
    tabs.append(N.stage(3, N.tree_table([
        ("Unit trends", ", ".join(f"order {o}: BIC {N.num(v, 1)}" for o, v in bics.items()), f"BIC prefers order {ob}", f"baseline uses order {order} as in Burke et al.; order {ob} is in Stage 6" if ob != order else f"order {order}"),
        ("Nonlinearity", f"t on T^2 = {N.num(tq, 2)}", "quadratic" if nonlin else "linear", "compute T* and its interval" if nonlin else "report the linear effect"),
        ("Growth or level effect?", "distributed lags in Stage 6", "test", "if the sum of lag effects is near zero the effect is on levels, not growth"),
        ("Main estimator", "", f"fixed effects with year effects and order-{order} unit trends", "clustered by unit; T* by delta method and by block bootstrap")])))
    # ---------------------------------------------------------------- stage 4
    rows = [[nm, f(bq[j], 6), f(np.sqrt(Vq[j, j]), 6), f(bq[j] / np.sqrt(Vq[j, j]), 3), f(2 * stats.norm.sf(abs(bq[j] / np.sqrt(Vq[j, j]))), 4)] for j, nm in enumerate(names)]
    tabs.append(N.stage(4, table(f"Fixed-effects estimates ({n} observations, {Nn} units)", ["Term", "Coefficient", "Clustered s.e.", "t", "p"], rows,
                                 f"Unit effects, year effects and unit-specific polynomial trends of order {order} are partialled out (Frisch-Waugh-Lovell); standard errors clustered by unit.")))
    Topt = -bq[0] / (2 * bq[1]) if bq[1] < 0 else np.nan
    g_ = np.array([-1 / (2 * bq[1]), bq[0] / (2 * bq[1] ** 2)])
    se_opt = float(np.sqrt(g_ @ Vq[:2, :2] @ g_)) if np.isfinite(Topt) else np.nan
    # block bootstrap over units: the unit-level partialling-out does not depend on which units are drawn, so the
    # residualised rows of each unit are computed once and stacked in every draw
    Dt_all = (tid[:, None] == np.unique(tid)[None, 1:]).astype(float)
    Mres = _detrend_by_unit(np.column_stack([y, X, Dt_all]), gid, tpos, order)
    blocks = [Mres[gid == g_] for g_ in range(Nn)]
    bo = []
    for _ in range(B):
        pick = rng.integers(0, Nn, Nn)
        Mb = np.vstack([blocks[p_] for p_ in pick])
        keepc = np.abs(Mb[:, 1:]).sum(0) > 0
        try:
            bb_ = np.linalg.lstsq(Mb[:, 1:][:, keepc], Mb[:, 0], rcond=None)[0]
            bo.append(bb_[:2])
        except Exception:
            pass
    bo = np.array(bo)
    topt_b = np.where(bo[:, 1] < 0, -bo[:, 0] / (2 * bo[:, 1]), np.nan)
    ok = np.isfinite(topt_b)
    lo, hi = (np.quantile(topt_b[ok], [0.05, 0.95]) if ok.sum() > 10 else (np.nan, np.nan))
    tabs.append(N.stage(4, table(f"Growth-maximising {tn_}", ["Quantity", "Value"],
                                 [["T* = -b1 / (2 b2)", f(Topt, 2)], ["Delta-method s.e.", f(se_opt, 2)], ["Delta-method 90% interval", f"{N.num(Topt - 1.645 * se_opt, 2)} to {N.num(Topt + 1.645 * se_opt, 2)}"],
                                  [f"Block bootstrap 90% interval ({len(bo)} draws over units, seed {seed})", f"{N.num(lo, 2)} to {N.num(hi, 2)}"], ["Share of bootstrap draws with a concave response", N.pct(float(ok.mean()))]])))
    # ---------------------------------------------------------------- stage 5
    lead = d.groupby(un)[tn_].shift(-1).to_numpy(float)
    m = np.isfinite(lead)
    Xp = np.column_stack([X[m], lead[m], lead[m] ** 2])
    bp, Vp, _ = _fe_fit(y[m], Xp, gid[m], tid[m], tpos[m], order)
    jp = X.shape[1]
    Wp = float(bp[jp:jp + 2] @ np.linalg.solve(Vp[jp:jp + 2, jp:jp + 2], bp[jp:jp + 2]))
    pWp = float(stats.chi2.sf(Wp, 2))
    e1 = pd.Series(eq).groupby(gid).shift(1).to_numpy()
    mm = np.isfinite(e1)
    rho = float(np.corrcoef(eq[mm], e1[mm])[0, 1])
    mtile = np.quantile(Tm, [0.05, 0.95])
    hot = Tm > mtile[1]
    bh, Vh, _ = _fe_fit(y[~hot], X[~hot], gid[~hot], tid[~hot], tpos[~hot], order)
    diag = [N.vrow(f"Placebo: next year's {tn_} (and square) added", Wp, pWp, f(stats.chi2.ppf(0.95, 2), 3), "no anticipation" if pWp >= 0.05 else "future weather predicts growth",
                   "The design passes the placebo." if pWp >= 0.05 else "Something correlated with weather trends is left in the residual.", dist="chi2", df=[2]),
            N.vrow("First-order autocorrelation of residuals", rho, None, None, "small" if abs(rho) < 0.2 else "persistent", "Clustering by unit already allows any serial correlation."),
            N.vrow("Quadratic term without the hottest 5% of observations", float(bh[1]), float(2 * stats.norm.sf(abs(bh[1] / np.sqrt(Vh[1, 1])))), None,
                   "curvature survives" if bh[1] < 0 and abs(bh[1] / np.sqrt(Vh[1, 1])) > 1.96 else "curvature relies on hot extremes", "Shows whether a few very hot unit-years drive the nonlinearity.")]
    tabs.append(N.stage(5, N.vtable("Diagnostics", diag)))
    # ---------------------------------------------------------------- stage 6
    rob = []

    def add(nm, b_, V_):
        to = -b_[0] / (2 * b_[1]) if b_[1] < 0 else np.nan
        rob.append([nm, f(b_[0], 5), f(b_[1], 6), f(b_[1] / np.sqrt(V_[1, 1]), 2), f(to, 2)])
    add("Baseline", bq, Vq)
    for o in (0, 1):
        b_, V_, _ = _fe_fit(y, X, gid, tid, tpos, o)
        add(f"Unit trends of order {o}", b_, V_)
    b_, V_, _ = _fe_fit(y, X, gid, tid, tpos, order, cluster=tid)
    add("Clustered by year instead of unit", b_, V_)
    keep = np.isin(gid, np.where(Ti >= 30)[0])
    b_, V_, _ = _fe_fit(y[keep], X[keep], pd.factorize(gid[keep])[0], tid[keep], tpos[keep], order)
    add("Units with at least 30 years", b_, V_)
    mid = np.median(times)
    for nm, sel_ in (("Before " + str(int(mid)), tid < mid), (str(int(mid)) + " onwards", tid >= mid)):
        b_, V_, _ = _fe_fit(y[sel_], X[sel_], pd.factorize(gid[sel_])[0], tid[sel_], tpos[sel_], order)
        add(nm, b_, V_)
    tabs.append(N.stage(6, table("Robustness of the response function", ["Specification", f"b1 ({tn_})", f"b2 ({tn_}^2)", "t on b2", "T*"], rob)))
    # distributed lags: growth vs level effects
    nl = int(spec.get("lags", 5) or 5)
    lagc = [d.groupby(un)[tn_].shift(L_).to_numpy(float) for L_ in range(0, nl + 1)]
    LM = np.column_stack(lagc + [c_ ** 2 for c_ in lagc])
    mL = np.isfinite(LM).all(1)
    bl, Vl, _ = _fe_fit(y[mL], LM[mL], gid[mL], tid[mL], tpos[mL], order)
    tref = float(np.median(Tm))
    gv = np.r_[np.ones(nl + 1), 2 * tref * np.ones(nl + 1)]
    g0 = np.r_[1.0, np.zeros(nl), 2 * tref, np.zeros(nl)]
    me0, se0 = float(g0 @ bl), float(np.sqrt(g0 @ Vl @ g0))
    meS, seS = float(gv @ bl), float(np.sqrt(gv @ Vl @ gv))
    tabs.append(N.stage(6, table(f"Growth or level effect? Distributed lags 0 to {nl} at the median {tn_} ({N.num(tref, 1)})", ["Effect of +1 degree", "Estimate", "s.e.", "p"],
                                 [["Same year", f(me0, 5), f(se0, 5), f(2 * stats.norm.sf(abs(me0 / se0)), 4)], [f"Cumulative over {nl + 1} years", f(meS, 5), f(seS, 5), f(2 * stats.norm.sf(abs(meS / seS)), 4)]],
                                 "If the cumulative effect stays near the same-year effect, the shock moves the growth rate (a permanent level loss accumulates); if it returns toward zero, it is a level effect that is recovered.")))
    # ---------------------------------------------------------------- stage 7
    grid = np.linspace(np.quantile(Tm, 0.01), np.quantile(Tm, 0.99), 40)
    fx = bq[0] * grid + bq[1] * grid ** 2
    ref0 = bq[0] * tref + bq[1] * tref ** 2
    Gd = np.column_stack([grid - tref, grid ** 2 - tref ** 2])
    sef = np.sqrt(np.einsum("ij,jk,ik->i", Gd, Vq[:2, :2], Gd))
    charts.append(chart(f"Response of {yn} to {tn_} (relative to the median {N.num(tref, 1)})", [f"{v:.1f}" for v in grid],
                        [("response", list(fx - ref0)), ("lower 95%", list(fx - ref0 - 1.96 * sef)), ("upper 95%", list(fx - ref0 + 1.96 * sef))], tn_, f"change in {yn}"))
    me = [[f"{N.num(q, 1)} ({lab})", f(bq[0] + 2 * bq[1] * q, 5), f(np.sqrt(np.r_[1, 2 * q] @ Vq[:2, :2] @ np.r_[1, 2 * q]), 5)] for q, lab in zip(np.quantile(Tm, [0.1, 0.5, 0.9]), ["10th percentile", "median", "90th percentile"])]
    tabs.append(N.stage(7, table(f"Marginal effect of +1 degree on {yn}", [f"At {tn_} of", "dg/dT", "s.e."], me)))
    um = d.groupby(un)[tn_].mean()
    dT = float(spec.get("warming", 2.0) or 2.0)
    imp = (bq[0] * (um + dT) + bq[1] * (um + dT) ** 2) - (bq[0] * um + bq[1] * um ** 2)
    terc = pd.qcut(um, 3, labels=["coolest third", "middle third", "hottest third"])
    rows7 = [[str(k_), int(v.count()), f(um[terc == k_].mean(), 1), f(v.mean(), 5), f(v.min(), 5), f(v.max(), 5)] for k_, v in imp.groupby(terc, observed=True)]
    tabs.append(N.stage(7, table(f"Illustration: change in annual {yn} if every unit were {N.num(dT, 1)} degrees warmer", ["Units", "Count", f"Mean {tn_}", "Mean change", "Min", "Max"], rows7,
                                 "Applies the estimated response to each unit's average climate; it ignores adaptation, which the year-to-year variation cannot capture (Burke and Emerick 2016).")))
    # ---------------------------------------------------------------- stage 8
    method = (f"We regress {yn} on {tn_} and its square" + (f" and on {pn} and its square" if pn else "") + f", with unit and year fixed effects and unit-specific polynomial trends of order {order}, "
              f"following Burke, Hsiang and Miguel (2015). Standard errors are clustered by unit; the growth-maximising temperature is computed by the delta method and by a block bootstrap over units. "
              f"Distributed lags test whether effects persist (Dell, Jones and Olken 2012).")
    results = (f"In {n} unit-years the quadratic term is {N.num(bq[1], 5)} (t = {N.num(tq, 2)}). " +
               (f"Growth is maximised at {N.num(Topt, 1)} degrees (bootstrap 90% interval {N.num(lo, 1)} to {N.num(hi, 1)}). " if np.isfinite(Topt) else "The response is not concave, so no optimum exists. ") +
               f"At the median temperature one extra degree changes growth by {N.num(me0, 4)} in the same year and by {N.num(meS, 4)} cumulatively over {nl + 1} years. The placebo with next year's temperature gives {N.pv(pWp)}.")
    limits = ("The design identifies the short-run response to weather, not the long-run response to climate, which may differ through adaptation. Temperature here is a population-weighted reanalysis "
              "series and income per capita comes from national accounts with measurement error that differs across countries; the illustration with uniform warming is not a projection.")
    referee = [("Is the effect identified from weather shocks?", "Stage 1 design and the Stage 2 within-variance share."), ("Is the nonlinearity robust?", "Stage 5 hot-extremes row and Stage 6."),
               ("Growth or level effect?", "Stage 6 distributed lags."), ("Is the placebo clean?", "Stage 5 lead test."), ("How uncertain is the optimum?", "Stage 4 delta-method and bootstrap intervals.")]
    exhibits = [("Table 1", "Pre-tests", "Stage 2"), ("Table 2", "Estimates", "Stage 4"), ("Table 3", "Optimum", "Stage 4"), ("Table 4", "Robustness and lags", "Stage 6"),
                ("Figure 1", "Response function with 95% band", "Stage 7 chart"), ("Table 5", "Illustrative warming", "Stage 7")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("climate_damage", spec, seed)
    summary = [stat("Units", Nn), stat("Observations", n), stat(f"b1 ({tn_})", float(bq[0]), 5), stat(f"b2 ({tn_}^2)", float(bq[1]), 6), stat("Optimal temperature", Topt, 2),
               stat("Placebo p", pWp, 3)]
    notes = ["Nine stages: design, within variation and nonlinearity tests, trend choice, panel fixed effects with the optimum, diagnostics with a placebo, robustness and distributed lags, response function, paper kit, reproducibility.",
             "References: Burke, Hsiang and Miguel (2015), Nature 527, 235-239; Dell, Jones and Olken (2012), American Economic Journal: Macroeconomics 4(3), 66-95; Burke and Emerick (2016), American Economic Journal: "
             "Economic Policy 8(3), 106-140; Pesaran (2015), Econometric Reviews 34, 1089-1117; Kalnay et al. (1996), Bulletin of the American Meteorological Society 77, 437-471 (NCEP reanalysis)."]
    return result("climate_damage", f"Climate damage function: {yn}", n, summary, tabs, charts, notes)
