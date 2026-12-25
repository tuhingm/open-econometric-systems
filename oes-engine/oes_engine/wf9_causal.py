"""Nine-stage causal-inference workflows (batch 3 of the 2026-12 workflow set).

cdid            heterogeneity-robust DiD with a non-binary treatment (de Chaisemartin and D'Haultfoeuille)
fuzzy_did       Wald-DiD (fuzzy DiD) and changes-in-changes (Athey and Imbens)
diff_disc       difference-in-discontinuities
gmethods        g-methods: IP weighting of a marginal structural model, the g-formula and g-estimation
late_diag       LATE diagnostics: testable implications of IV validity, compliers and kappa weighting
many_iv         many-instrument IV: LIML, Fuller, JIVE, split-sample IV, post-LASSO IV and many-instrument standard errors
"""
import numpy as np
import pandas as pd
from scipy import stats

from . import wf9 as N
from .core import OESError, as_list, chart, distinct, f, need, result, stat, table


def _cols(df, cols):
    for c_ in cols:
        if c_ not in df.columns:
            raise OESError(f"Column {c_} is not in the data.")
    d = df[cols].apply(pd.to_numeric, errors="coerce")
    return d


def _ols(y, X, cluster=None, hc=True):
    """OLS with HC1 or cluster-robust covariance. Returns b, V, e."""
    n, k = X.shape
    A = np.linalg.pinv(X.T @ X)
    b = A @ X.T @ y
    e = y - X @ b
    if cluster is not None:
        S = np.zeros((k, k))
        for g_ in np.unique(cluster):
            ix = cluster == g_
            s_ = X[ix].T @ e[ix]
            S += np.outer(s_, s_)
        G = len(np.unique(cluster))
        V = A @ S @ A * G / (G - 1) * (n - 1) / (n - k)
    elif hc:
        V = A @ ((X * e[:, None] ** 2).T @ X) @ A * n / (n - k)
    else:
        V = A * (e @ e) / (n - k)
    return b, V, e


def _row(name, b, se, nd=4):
    t_ = b / se if se and np.isfinite(se) and se > 0 else np.nan
    return [name, f(b, nd), f(se, nd), f(t_, 3), f(2 * stats.norm.sf(abs(t_)), 4) if np.isfinite(t_) else None,
            f"{N.num(b - 1.96 * se, nd)} to {N.num(b + 1.96 * se, nd)}" if np.isfinite(t_) else None]


EST_COLS = ["Estimator", "Estimate", "s.e.", "t", "p", "95% interval"]


# ==================================================================================================== 25 heterogeneity-robust DiD with a non-binary treatment
def _dcdh(Y, D, w, L, P):
    """DID_l estimators of de Chaisemartin and D'Haultfoeuille (2024) for the first change of a possibly non-binary treatment.
    Y, D: G x T arrays (NaN allowed); w: unit weights. Returns dict with effects, placebos, normalised effects and counts."""
    G, T = Y.shape
    D1 = D[:, 0]
    F = np.full(G, T + 1)
    for g_ in range(G):
        ch = np.where(np.isfinite(D[g_]) & (D[g_] != D1[g_]))[0]
        if len(ch):
            F[g_] = ch[0]
    out = {"eff": [], "plac": [], "den": [], "dpp": [], "n_sw": [], "n_ctl": []}
    for l in range(1, L + 1):
        num, den, dpp, ws, nsw, nct = 0.0, 0.0, 0.0, 0.0, 0, []
        for g_ in np.where(F <= T)[0]:
            b, t_ = F[g_] - 1, F[g_] - 1 + l
            if b < 0 or t_ > T - 1 or not np.isfinite(Y[g_, t_]) or not np.isfinite(Y[g_, b]):
                continue
            ctl = (D1 == D1[g_]) & (F > t_) & np.isfinite(Y[:, t_]) & np.isfinite(Y[:, b])
            if not ctl.any():
                continue
            dy = (Y[g_, t_] - Y[g_, b]) - np.average(Y[ctl, t_] - Y[ctl, b], weights=w[ctl])
            s_ = np.sign(D[g_, F[g_]] - D1[g_])
            num += w[g_] * s_ * dy
            den += w[g_] * s_ * np.nansum(D[g_, F[g_]:t_ + 1] - D1[g_])
            dpp += w[g_] * s_ * (D[g_, t_] - D1[g_])
            ws += w[g_]
            nsw += 1
            nct.append(int(ctl.sum()))
        out["eff"].append(num / ws if ws else np.nan)
        out["den"].append(den / ws if ws else np.nan)
        out["dpp"].append(dpp / ws if ws else np.nan)
        out["n_sw"].append(nsw)
        out["n_ctl"].append(int(np.median(nct)) if nct else 0)
    for l in range(1, P + 1):
        num, ws = 0.0, 0.0
        for g_ in np.where(F <= T)[0]:
            b, t_, p_ = F[g_] - 1, F[g_] - 1 + l, F[g_] - 1 - l
            if p_ < 0 or t_ > T - 1 or not (np.isfinite(Y[g_, p_]) and np.isfinite(Y[g_, b])):
                continue
            ctl = (D1 == D1[g_]) & (F > t_) & np.isfinite(Y[:, p_]) & np.isfinite(Y[:, b])
            if not ctl.any():
                continue
            dy = (Y[g_, p_] - Y[g_, b]) - np.average(Y[ctl, p_] - Y[ctl, b], weights=w[ctl])
            s_ = np.sign(D[g_, F[g_]] - D1[g_])
            num += w[g_] * s_ * dy
            ws += w[g_]
        out["plac"].append(num / ws if ws else np.nan)
    out["F"] = F
    e, dn, dp = np.array(out["eff"]), np.array(out["den"]), np.array(out["dpp"])
    ok = np.isfinite(e) & np.isfinite(dp)
    out["norm"] = list(e / dn)
    # average total effect per unit of treatment: sum of the effects over the sum of the treatment deviations they reflect
    nw = np.array(out["n_sw"], float)
    out["ate"] = float(np.sum(e[ok] * nw[ok]) / np.sum(dp[ok] * nw[ok])) if ok.any() else np.nan
    return out


def _twfe(Y, D, w, cl):
    """Two-way FE regression of Y on D (weighted), cluster by cl; and the share of treated cells with negative weights."""
    G, T = Y.shape
    m = np.isfinite(Y) & np.isfinite(D)
    gi, ti = np.where(m)
    y, d_, ww = Y[m], D[m], w[gi]
    Xd = np.column_stack([d_] + [(gi == g_).astype(float) for g_ in range(1, G)] + [(ti == t_).astype(float) for t_ in range(T)])
    sw = np.sqrt(ww)
    b, V, e = _ols(y * sw, Xd * sw[:, None], cluster=cl[gi])
    # residualised treatment
    bd = np.linalg.lstsq(Xd[:, 1:] * sw[:, None], d_ * sw, rcond=None)[0]
    eps = d_ - Xd[:, 1:] @ bd
    tr = d_ != 0
    wts = ww[tr] * eps[tr] * d_[tr]
    tot = wts.sum()
    neg = wts < 0
    return float(b[0]), float(np.sqrt(V[0, 0])), int(neg.sum()), int(tr.sum()), float(wts[neg].sum() / tot) if tot else np.nan


def cdid(df, spec):
    yn = need(spec, "y", "outcome")
    dn = need(spec, "treatment", "treatment")
    un, tn = need(spec, "unit", "unit"), need(spec, "time", "time")
    wn = spec.get("weight") or ""
    cn = spec.get("cluster") or ""
    y2 = spec.get("outcome2") or ""
    distinct([yn, dn], [x_ for x_ in (wn, cn, y2) if x_])
    cols = [un, tn, yn, dn] + [x_ for x_ in (wn, cn, y2) if x_]
    d = _cols(df, cols).dropna(subset=[un, tn, dn]).sort_values([un, tn])
    units = sorted(d[un].unique())
    times = sorted(d[tn].unique())
    G, T = len(units), len(times)
    if G < 10 or T < 4:
        raise OESError("This estimator needs at least 10 units and 4 periods.")
    gi = d[un].map({u: i for i, u in enumerate(units)}).to_numpy()
    ti = d[tn].map({t_: i for i, t_ in enumerate(times)}).to_numpy()

    def mat(col):
        M = np.full((G, T), np.nan)
        M[gi, ti] = d[col].to_numpy(float)
        return M
    Y, D = mat(yn), mat(dn)
    w = d.groupby(un)[wn].first().reindex(units).to_numpy(float) if wn else np.ones(G)
    cl = d.groupby(un)[cn].first().reindex(units).to_numpy() if cn else np.arange(G)
    L = int(spec.get("effects", 5) or 5)
    P = int(spec.get("placebos", 3) or 3)
    B = int(spec.get("boot", 200) or 200)
    seed = N.seed_of(spec, 2020)
    rng = np.random.default_rng(seed)
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    vals = np.unique(D[np.isfinite(D)])
    binary = len(vals) <= 2
    tabs.append(N.stage(1, N.design_table(f"What is the effect of {dn} on {yn}, allowing the effect to differ across units and over time since the first change in {dn}?",
        [("Data structure", f"panel of {G} units over {T} periods ({times[0]} to {times[-1]})" + (f", weighted by {wn}" if wn else ""), "The comparison is always between units with the same baseline treatment."),
         ("Treatment", f"{dn}: {'binary' if binary else str(len(vals)) + ' distinct values from ' + N.num(vals.min(), 2) + ' to ' + N.num(vals.max(), 2)}; changes may be staggered and non-absorbing",
          "Two-way fixed effects mixes comparisons with negative weights when effects are heterogeneous (de Chaisemartin and D'Haultfoeuille 2020)."),
         ("Estimand", "DID(l): effect l periods after a unit's first treatment change, against not-yet-switchers with the same baseline treatment", "Normalised DID(l) divides by the cumulative change in treatment, giving an effect per unit of treatment."),
         ("Inference", f"bootstrap over {'clusters of ' + cn if cn else 'units'} ({B} draws, seed {seed})", "Placebo estimates before the first change test parallel trends.")])))
    # ---------------------------------------------------------------- stage 2
    bt, set_, nneg, ntr, sneg = _twfe(Y, D, w, cl)
    res = _dcdh(Y, D, w, L, P)
    F = res["F"]
    nsw = int(np.sum(F <= T - 1 + 1))
    never = int(np.sum(F > T))
    pre = [N.vrow("Treated cells receiving a negative weight in two-way FE", f"{nneg} of {ntr}", None, None, N.pct(nneg / ntr if ntr else np.nan, 1),
                  "Two-way FE can have the wrong sign if effects vary: use the heterogeneity-robust estimator." if nneg > 0 else "No negative weights: two-way FE is a convex combination of effects."),
           N.vrow("Sum of the negative weights", sneg, None, None, N.num(sneg, 3), "The larger in magnitude, the more two-way FE can be distorted by effect heterogeneity."),
           N.vrow("Units whose treatment changes / never changes", f"{nsw} / {never}", None, None, "controls available" if never > 0 or nsw > 0 else "no variation",
                  "Not-yet-switchers and never-switchers with the same baseline serve as controls.")]
    tabs.append(N.stage(2, N.vtable("Pre-estimation diagnostics", pre, "Weights from the regression of the treatment on unit and period effects (de Chaisemartin and D'Haultfoeuille 2020, Theorem 1 and its non-binary extension).")))
    # ---------------------------------------------------------------- stage 3
    tabs.append(N.stage(3, N.tree_table([
        ("Do two-way FE weights go negative?", f"{nneg} negative of {ntr}", "yes" if nneg else "no", "heterogeneity-robust DID(l)" if nneg else "two-way FE is interpretable; DID(l) still reported"),
        ("Is the treatment binary?", f"{len(vals)} values", "yes" if binary else "no", "report DID(l)" if binary else "report DID(l) and the normalised effect per unit of treatment"),
        ("How many effects?", f"{L} requested; switchers available: " + ", ".join(str(n_) for n_ in res["n_sw"]), "", "stop where the number of switchers or controls gets small"),
        ("Parallel trends", f"{P} placebos", "test", "joint test in Stage 5")])))
    # ---------------------------------------------------------------- bootstrap
    clu = np.unique(cl)
    draws_e, draws_p, draws_n, draws_a = [], [], [], []
    for _ in range(B):
        pick = rng.choice(clu, len(clu), replace=True)
        idx = np.concatenate([np.where(cl == c_)[0] for c_ in pick])
        rb = _dcdh(Y[idx], D[idx], w[idx], L, P)
        draws_e.append(rb["eff"])
        draws_p.append(rb["plac"])
        draws_n.append(rb["norm"])
        draws_a.append(rb["ate"])
    de, dp, dnm, da = np.array(draws_e), np.array(draws_p), np.array(draws_n), np.array(draws_a)
    se_e, se_p, se_n = np.nanstd(de, 0, ddof=1), np.nanstd(dp, 0, ddof=1), np.nanstd(dnm, 0, ddof=1)
    se_a = float(np.nanstd(da, ddof=1))
    # ---------------------------------------------------------------- stage 4
    rows = []
    for l in range(L):
        rows.append([f"Effect {l + 1}", f(res["eff"][l], 4), f(se_e[l], 4), f(res["norm"][l], 4), f(se_n[l], 4), res["n_sw"][l], res["n_ctl"][l]])
    for l in range(P):
        rows.append([f"Placebo {l + 1}", f(res["plac"][l], 4), f(se_p[l], 4), None, None, None, None])
    tabs.append(N.stage(4, table(f"DID(l) estimates for {yn}", ["Horizon", "DID(l)", "s.e.", "Normalised (per unit of treatment)", "s.e.", "Switchers", "Median controls"], rows,
                                 "Effect l compares the outcome change from the period before the first treatment change to l - 1 periods after it, against units with the same baseline treatment that have not changed yet.")))
    est = [_row("Two-way fixed effects (clustered)", bt, set_), _row("Average total effect per unit of treatment (DID)", res["ate"], se_a)]
    tabs.append(N.stage(4, table("Summary estimates", EST_COLS, est,
                                 "Average total effect per unit of treatment: the switcher-weighted sum of the DID(l) over the sum of the treatment deviations from baseline at the same horizons; compare it with the two-way FE coefficient.")))
    charts.append(chart(f"Event study of {yn} around the first change in {dn}", [f"-{l}" for l in range(P, 0, -1)] + ["0"] + [str(l) for l in range(1, L + 1)],
                        [("estimate", list(res["plac"][::-1]) + [0.0] + list(res["eff"])),
                         ("lower 95%", list(np.array(res["plac"][::-1]) - 1.96 * se_p[::-1]) + [0.0] + list(np.array(res["eff"]) - 1.96 * se_e)),
                         ("upper 95%", list(np.array(res["plac"][::-1]) + 1.96 * se_p[::-1]) + [0.0] + list(np.array(res["eff"]) + 1.96 * se_e))], "periods since the first change", yn))
    # ---------------------------------------------------------------- stage 5
    okp = np.all(np.isfinite(dp), 1)
    pv_, Vp = np.array(res["plac"]), np.cov(dp[okp].T) if P > 1 else np.array([[np.nanvar(dp, ddof=1)]])
    try:
        Wp = float(pv_ @ np.linalg.solve(np.atleast_2d(Vp), pv_))
        pWp = float(stats.chi2.sf(Wp, P))
    except Exception:
        Wp, pWp = np.nan, np.nan
    oke = np.all(np.isfinite(de), 1)
    ev = np.array(res["eff"])
    Ve = np.cov(de[oke].T)
    Ce = np.diff(np.eye(L), axis=0)
    try:
        We = float((Ce @ ev) @ np.linalg.solve(Ce @ Ve @ Ce.T, Ce @ ev))
        pWe = float(stats.chi2.sf(We, L - 1))
    except Exception:
        We, pWe = np.nan, np.nan
    diag = [N.vrow(f"Joint test that the {P} placebos are zero", Wp, pWp, f(stats.chi2.ppf(0.95, P), 3), "parallel pre-trends" if pWp >= 0.05 else "pre-trends differ",
                   "The design passes." if pWp >= 0.05 else "Switchers and controls were already diverging: interpret the effects with care.", dist="chi2", df=[P]),
            N.vrow(f"Test that the {L} effects are equal", We, pWe, f(stats.chi2.ppf(0.95, L - 1), 3), "effects change over time" if pWe < 0.05 else "constant effects not rejected",
                   "Report the dynamic profile." if pWe < 0.05 else "A single average effect summarises well.", dist="chi2", df=[L - 1]),
            N.vrow("Bootstrap draws used", f"{int(okp.sum())} of {B}", None, None, "", "Draws where a horizon had no switcher are dropped from that test.")]
    tabs.append(N.stage(5, N.vtable("Diagnostics", diag)))
    # ---------------------------------------------------------------- stage 6
    rob = [["Baseline", f(res["ate"], 4)] + [f(v, 4) for v in res["eff"][:3]]]
    r1 = _dcdh(Y, D, np.ones(G), L, P)
    rob.append(["Unweighted", f(r1["ate"], 4)] + [f(v, 4) for v in r1["eff"][:3]])
    big = w > np.quantile(w, 0.95)
    r2 = _dcdh(Y[~big], D[~big], w[~big], L, P)
    rob.append(["Without the 5% largest-weight units", f(r2["ate"], 4)] + [f(v, 4) for v in r2["eff"][:3]])
    # switchers whose treatment moves only once within the window
    once = np.array([len(np.unique(D[g_][np.isfinite(D[g_])])) <= 2 for g_ in range(G)])
    r3 = _dcdh(Y[once], D[once], w[once], L, P)
    rob.append(["Units with a single treatment change", f(r3["ate"], 4)] + [f(v, 4) for v in r3["eff"][:3]])
    r4 = _dcdh(Y, D, w, max(1, L - 2), P)
    rob.append([f"Fewer effects ({max(1, L - 2)})", f(r4["ate"], 4)] + [f(v, 4) for v in r4["eff"][:3]])
    tabs.append(N.stage(6, table("Robustness", ["Variant", "Average total effect per unit", "Effect 1", "Effect 2", "Effect 3"], rob)))
    # ---------------------------------------------------------------- stage 7
    ext = [["Two-way FE coefficient", f(bt, 4)], ["Heterogeneity-robust effect per unit of treatment", f(res["ate"], 4)],
           ["Ratio", f(bt / res["ate"], 3) if res["ate"] else None]]
    if y2:
        Y2 = mat(y2)
        rr2 = _dcdh(Y2, D, w, L, P)
        b2, s2, *_ = _twfe(Y2, D, w, cl)
        ext += [[f"Second outcome {y2}: effect per unit of treatment", f(rr2["ate"], 4)], [f"Second outcome {y2}: two-way FE", f(b2, 4)]]
        charts.append(chart(f"Event study of {y2}", [f"-{l}" for l in range(P, 0, -1)] + ["0"] + [str(l) for l in range(1, L + 1)],
                            [("estimate", list(rr2["plac"][::-1]) + [0.0] + list(rr2["eff"]))], "periods since the first change", y2))
    tabs.append(N.stage(7, table("Interpretation", ["Quantity", "Value"], ext,
                                 "A ratio far from one shows how much the two-way FE estimate is pulled by forbidden comparisons and negative weights.")))
    # ---------------------------------------------------------------- stage 8
    method = (f"We estimate dynamic effects of {dn} on {yn} with the heterogeneity-robust estimators of de Chaisemartin and D'Haultfoeuille (2024). Each unit whose treatment changes is compared, from the "
              f"period before its first change, with units that share its baseline treatment and have not changed yet. Effects are normalised by the cumulative change in treatment. Inference uses a "
              f"bootstrap over {'clusters' if cn else 'units'}; placebos before the change test parallel trends. We report two-way fixed effects and its weights for comparison.")
    results = (f"Two-way fixed effects gives {N.num(bt, 4)} (s.e. {N.num(set_, 4)}), and {nneg} of {ntr} treated cells receive negative weights. The average total effect per unit of treatment is "
               f"{N.num(res['ate'], 4)} (s.e. {N.num(se_a, 4)}); the first effect is {N.num(res['eff'][0], 4)} (s.e. {N.num(se_e[0], 4)}). The joint placebo test gives {N.pv(pWp)}.")
    limits = ("The estimator compares units with the same baseline treatment, so units whose baseline level has no not-yet-switching peers drop out. Effects far from the switch rest on few switchers; "
              "the bootstrap treats clusters as independent, and parallel trends can be tested only before the change.")
    referee = [("Why not two-way FE?", "Stage 2 negative weights and the Stage 7 ratio."), ("Are pre-trends parallel?", "Stage 5 placebo test and the event-study figure."),
               ("Who are the controls?", "Stage 4 counts of switchers and controls."), ("Is a large unit driving it?", "Stage 6 rows without the largest weights and unweighted."),
               ("How should the effect be scaled?", "Stage 4 normalised effects.")]
    exhibits = [("Table 1", "Two-way FE weights", "Stage 2"), ("Table 2", "Dynamic effects and placebos", "Stage 4"), ("Figure 1", "Event study", "Stage 4 chart"),
                ("Table 3", "Robustness", "Stage 6"), ("Table 4", "Comparison with two-way FE", "Stage 7")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("cdid", spec, seed)
    summary = [stat("Units", G), stat("Periods", T), stat("Two-way FE", bt, 4), stat("Effect per unit (DID)", res["ate"], 4), stat("Negative weights", nneg), stat("Placebo p", pWp, 3)]
    notes = ["Nine stages: design, two-way FE weights, estimator choice, dynamic effects, placebo and equality tests, robustness, comparison and second outcome, paper kit, reproducibility.",
             "References: de Chaisemartin and D'Haultfoeuille (2020), American Economic Review 110, 2964-2996; de Chaisemartin and D'Haultfoeuille (2024), Review of Economics and Statistics, "
             "doi:10.1162/rest_a_01414; Favara and Imbs (2015), American Economic Review 105, 958-992."]
    return result("cdid", f"DiD with a non-binary treatment: {yn}", int(np.isfinite(Y).sum()), summary, tabs, charts, notes)


# ==================================================================================================== 26 fuzzy DiD and changes-in-changes
def _qf(x, q):
    """Empirical quantile function (left-continuous inverse of the ECDF)."""
    xs = np.sort(x)
    idx = np.clip(np.ceil(np.asarray(q) * len(xs)).astype(int) - 1, 0, len(xs) - 1)
    return xs[idx]


def _ecdf(x, v):
    xs = np.sort(x)
    return np.searchsorted(xs, v, side="right") / len(xs)


def _cic(y00, y01, y10, y11, qs):
    """Athey-Imbens (2006) changes-in-changes for the treated group in the second period (continuous-outcome formula)."""
    cf = _qf(y01, _ecdf(y00, y10))            # counterfactual outcomes for the treated group without treatment
    mean = float(y11.mean() - cf.mean())
    qte = [float(_qf(y11, q) - _qf(cf, q)) for q in qs]
    return mean, qte, cf


def _cic_bounds(y00, y01, y10, y11):
    """Athey-Imbens bounds for a discrete outcome: lower uses F00(y) evaluated from the left."""
    xs = np.sort(y00)
    Fl = np.searchsorted(xs, y10, side="left") / len(xs)
    Fu = np.searchsorted(xs, y10, side="right") / len(xs)
    lo = float(y11.mean() - _qf(y01, np.clip(Fu, 1e-12, 1)).mean())
    hi = float(y11.mean() - _qf(y01, np.clip(Fl, 1e-12, 1)).mean())
    return min(lo, hi), max(lo, hi)


def fuzzy_did(df, spec):
    yn = need(spec, "y", "outcome")
    gn = need(spec, "group", "treated-group indicator (0/1)")
    pn = need(spec, "post", "post-period indicator (0/1)")
    dn = spec.get("treatment") or ""
    xs = as_list(spec.get("x"))
    sc, sv = spec.get("subset_col") or "", spec.get("subset_val")
    cols = [yn, gn, pn] + ([dn] if dn else []) + xs + ([sc] if sc else [])
    distinct([yn, gn, pn], ([dn] if dn else []) + xs)
    d = _cols(df, list(dict.fromkeys(cols))).dropna(subset=[yn, gn, pn] + ([dn] if dn else []))
    if sc:
        d = d[d[sc] == float(sv)]
    if not set(d[gn].unique()) <= {0, 1} or not set(d[pn].unique()) <= {0, 1}:
        raise OESError("The group and post indicators must be 0/1.")
    n = len(d)
    y, g, p = d[yn].to_numpy(float), d[gn].to_numpy(float), d[pn].to_numpy(float)
    cells = {(a, b): y[(g == a) & (p == b)] for a in (0, 1) for b in (0, 1)}
    if min(len(v) for v in cells.values()) < 20:
        raise OESError("Each group-by-period cell needs at least 20 observations.")
    B = int(spec.get("boot", 300) or 300)
    seed = N.seed_of(spec, 2006)
    rng = np.random.default_rng(seed)
    qs = [0.1, 0.25, 0.5, 0.75, 0.9]
    tabs, charts = [], []
    discrete = len(np.unique(y)) < 0.2 * n
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"What did the change that affected group {gn} = 1 after {pn} = 1 do to {yn}, on average and across its distribution" + (f", and per unit of {dn}?" if dn else "?"),
        [("Design", "repeated cross-sections in a two-group, two-period comparison", "Cell sizes: " + ", ".join(f"group {a}, period {b}: {len(v)}" for (a, b), v in cells.items())),
         ("Sharp or fuzzy", f"treatment intensity {dn} varies within cells" if dn else "treatment = group x post", "With a treatment that changes more in one group, the Wald-DiD scales the outcome DiD by the treatment DiD (de Chaisemartin and D'Haultfoeuille 2018)."),
         ("Changes-in-changes", "the untreated outcome is a monotone function of an unobservable whose distribution is stable within groups over time (Athey and Imbens 2006)",
          "Invariant to monotone transformations of the outcome, unlike DiD; gives the whole counterfactual distribution."),
         ("Outcome support", "discrete: CiC is reported with its bounds" if discrete else "continuous", "With a discrete outcome CiC is set-identified unless the unobservable is assumed independent of group.")],
        [(bool(sc), (f"Subsample {sc} = {sv}", f"{n} observations kept."))])))
    # ---------------------------------------------------------------- stage 2
    Xb = np.column_stack([np.ones(n), g, p, g * p])
    bD, VD, _ = _ols(y, Xb)
    pre = []
    if dn:
        dv = d[dn].to_numpy(float)
        bF, VF, _ = _ols(dv, Xb)
        Fst = (bF[3] / np.sqrt(VF[3, 3])) ** 2
        pre.append(N.vrow(f"First stage: DiD in {dn}", bF[3], float(2 * stats.norm.sf(np.sqrt(Fst))), None, f"F = {N.num(Fst, 1)}",
                          "Strong first stage: the Wald-DiD is well defined." if Fst > 10 else "Weak first stage: the Wald-DiD is unstable; report the reduced-form DiD.", dist="normal"))
    for x_ in xs:
        xv = d[x_].to_numpy(float)
        mx = np.isfinite(xv)
        bx, Vx, _ = _ols(xv[mx], Xb[mx])
        tx = bx[3] / np.sqrt(Vx[3, 3])
        pre.append(N.vrow(f"Composition: DiD in {x_}", bx[3], float(2 * stats.norm.sf(abs(tx))), "1.960", "stable" if abs(tx) < 1.96 else "composition changed",
                          "The comparison groups did not change in this characteristic." if abs(tx) < 1.96 else "Adjust for it (Stage 6) and discuss.", dist="normal"))
    lo00, hi00 = np.min(cells[(0, 0)]), np.max(cells[(0, 0)])
    sup = float(np.mean((cells[(1, 0)] >= lo00) & (cells[(1, 0)] <= hi00)))
    pre.append(N.vrow("Support: share of treated-group pre-period outcomes inside the control pre-period range", sup, None, None, N.pct(sup),
                      "CiC is identified for these observations." if sup > 0.99 else "Some treated outcomes lie outside the control support; CiC extrapolates there."))
    ks = stats.ks_2samp(cells[(0, 0)], cells[(1, 0)])
    pre.append(N.vrow("Kolmogorov-Smirnov: pre-period distributions of the two groups", ks.statistic, ks.pvalue, None, "different" if ks.pvalue < 0.05 else "similar",
                      "Groups differ in level and shape: DiD assumes an additive shift is enough, CiC does not." if ks.pvalue < 0.05 else "Groups start alike: DiD and CiC should agree."))
    tabs.append(N.stage(2, N.vtable("Pre-estimation checks", pre)))
    # ---------------------------------------------------------------- stage 3
    tree = [("Is the treatment sharp?", f"{'intensity ' + dn + ' given' if dn else 'binary exposure'}", "fuzzy" if dn else "sharp", "Wald-DiD = DiD(y) / DiD(treatment)" if dn else "DiD on the outcome")]
    tree.append(("Is the additive parallel-trends assumption credible?", f"pre-period KS {N.pv(ks.pvalue)}", "doubtful" if ks.pvalue < 0.05 else "plausible", "report CiC next to DiD"))
    tree.append(("Discrete outcome?", "yes" if discrete else "no", "", "CiC bounds" if discrete else "CiC point estimate"))
    tree.append(("Covariates", ", ".join(xs) if xs else "none", "", "regression-adjusted DiD in Stage 6"))
    tabs.append(N.stage(3, N.tree_table(tree)))
    # ---------------------------------------------------------------- stage 4
    cic_m, cic_q, cf = _cic(cells[(0, 0)], cells[(0, 1)], cells[(1, 0)], cells[(1, 1)], qs)
    qdid = [float((_qf(cells[(1, 1)], q) - _qf(cells[(1, 0)], q)) - (_qf(cells[(0, 1)], q) - _qf(cells[(0, 0)], q))) for q in qs]
    boots = []
    for _ in range(B):
        bc = {k_: v[rng.integers(0, len(v), len(v))] for k_, v in cells.items()}
        did_b = (bc[(1, 1)].mean() - bc[(1, 0)].mean()) - (bc[(0, 1)].mean() - bc[(0, 0)].mean())
        m_b, q_b, _ = _cic(bc[(0, 0)], bc[(0, 1)], bc[(1, 0)], bc[(1, 1)], qs)
        boots.append([did_b, m_b] + q_b)
    boots = np.array(boots)
    se_did_b, se_cic = boots[:, 0].std(ddof=1), boots[:, 1].std(ddof=1)
    se_q = boots[:, 2:].std(0, ddof=1)
    est = [_row("DiD (OLS with interaction, HC1)", bD[3], np.sqrt(VD[3, 3])), _row("Changes-in-changes, mean effect on the treated (bootstrap)", cic_m, se_cic)]
    wald = None
    if dn:
        dv = d[dn].to_numpy(float)
        dcells = {(a, b): dv[(g == a) & (p == b)] for a in (0, 1) for b in (0, 1)}
        wb = []
        for _ in range(B):
            ix = {k_: rng.integers(0, len(v), len(v)) for k_, v in cells.items()}
            num = (cells[(1, 1)][ix[(1, 1)]].mean() - cells[(1, 0)][ix[(1, 0)]].mean()) - (cells[(0, 1)][ix[(0, 1)]].mean() - cells[(0, 0)][ix[(0, 0)]].mean())
            den = (dcells[(1, 1)][ix[(1, 1)]].mean() - dcells[(1, 0)][ix[(1, 0)]].mean()) - (dcells[(0, 1)][ix[(0, 1)]].mean() - dcells[(0, 0)][ix[(0, 0)]].mean())
            wb.append(num / den)
        wald = bD[3] / bF[3]
        # 2SLS with group x post as the instrument gives the same point estimate and a delta-method standard error
        Z = np.column_stack([np.ones(n), g, p, g * p])
        Xs = np.column_stack([np.ones(n), g, p, dv])
        PzX = Z @ np.linalg.lstsq(Z, Xs, rcond=None)[0]
        b2 = np.linalg.lstsq(PzX, y, rcond=None)[0]
        e2 = y - Xs @ b2
        A = np.linalg.pinv(PzX.T @ PzX)
        V2 = A @ ((PzX * e2[:, None] ** 2).T @ PzX) @ A * n / (n - 4)
        est.append(_row(f"Wald-DiD per unit of {dn} (2SLS, HC1)", b2[3], np.sqrt(V2[3, 3])))
        est.append(_row(f"Wald-DiD per unit of {dn} (bootstrap s.e.)", wald, float(np.std(wb, ddof=1))))
    if discrete:
        lb_, ub_ = _cic_bounds(cells[(0, 0)], cells[(0, 1)], cells[(1, 0)], cells[(1, 1)])
        est.append(["CiC bounds for a discrete outcome (Athey-Imbens)", f"{N.num(lb_, 4)} to {N.num(ub_, 4)}", None, None, None, None])
    tabs.append(N.stage(4, table(f"Average effects on {yn}", EST_COLS, est, f"Bootstrap: {B} draws within cells (seed {seed}).")))
    qrows = [[f"{int(q * 100)}th", f(cq, 4), f(se_q[i], 4), f(qd, 4)] for i, (q, cq, qd) in enumerate(zip(qs, cic_q, qdid))]
    tabs.append(N.stage(4, table("Quantile effects on the treated", ["Quantile", "CiC", "Bootstrap s.e.", "Quantile DiD"], qrows,
                                 "CiC maps each treated pre-period outcome through the control group's change in distribution; quantile DiD subtracts quantile changes, which is not invariant to rescaling.")))
    charts.append(chart(f"Quantile effects on {yn}", [f"{int(q * 100)}th" for q in qs], [("changes-in-changes", cic_q), ("quantile DiD", qdid)], "quantile", "effect"))
    # ---------------------------------------------------------------- stage 5
    diag = []
    if xs:
        Xp = []
        for x_ in xs:
            xv = d[x_].to_numpy(float)
            mx = np.isfinite(xv)
            bx, Vx, _ = _ols(xv[mx], Xb[mx])
            Xp.append(bx[3] / np.sqrt(Vx[3, 3]))
        Wc = float(np.sum(np.array(Xp) ** 2))
        diag.append(N.vrow(f"Joint composition test over {len(xs)} covariates (sum of squared t, approximate)", Wc, float(stats.chi2.sf(Wc, len(xs))), f(stats.chi2.ppf(0.95, len(xs)), 3),
                           "stable" if stats.chi2.sf(Wc, len(xs)) >= 0.05 else "composition changed", "Treats the covariate tests as independent; a conservative summary.", dist="chi2", df=[len(xs)]))
    diag.append(N.vrow("Mean DiD against the CiC mean effect", float(bD[3]), None, None, f"CiC {N.num(cic_m, 3)}",
                       "Close values mean the additive model is not misleading here." if abs(bD[3] - cic_m) < 2 * se_cic else "The additive DiD and CiC disagree: the scale of the outcome matters."))
    diag.append(N.vrow("Bootstrap s.e. of DiD against the analytical HC1 s.e.", float(se_did_b), None, f(np.sqrt(VD[3, 3]), 4), "consistent" if abs(se_did_b / np.sqrt(VD[3, 3]) - 1) < 0.2 else "differ",
                       "Two ways of measuring uncertainty agree."))
    tabs.append(N.stage(5, N.vtable("Diagnostics", diag)))
    # ---------------------------------------------------------------- stage 6
    rob = [["Baseline DiD", f(bD[3], 4), f(np.sqrt(VD[3, 3]), 4)]]
    if xs:
        Xc = np.column_stack([Xb, d[xs].to_numpy(float)])
        mc = np.isfinite(Xc).all(1)
        bc, Vc, _ = _ols(y[mc], Xc[mc])
        rob.append([f"DiD with covariates ({int(mc.sum())} complete cases)", f(bc[3], 4), f(np.sqrt(Vc[3, 3]), 4)])
    cut = np.quantile(y, 0.99)
    k_ = y <= cut
    bt_, Vt_, _ = _ols(y[k_], Xb[k_])
    rob.append(["DiD without the top 1% of outcomes", f(bt_[3], 4), f(np.sqrt(Vt_[3, 3]), 4)])
    if sc:
        d_all = _cols(df, list(dict.fromkeys(cols))).dropna(subset=[yn, gn, pn])
        for v_ in sorted(d_all[sc].unique()):
            if v_ == float(sv):
                continue
            o = d_all[d_all[sc] == v_]
            if len(o) < 80:
                continue
            Xo = np.column_stack([np.ones(len(o)), o[gn], o[pn], o[gn] * o[pn]]).astype(float)
            bo, Vo, _ = _ols(o[yn].to_numpy(float), Xo)
            rob.append([f"Other subsample: {sc} = {N.num(v_, 0)}", f(bo[3], 4), f(np.sqrt(Vo[3, 3]), 4)])
    tabs.append(N.stage(6, table("Robustness of the DiD", ["Variant", "Estimate", "s.e."], rob)))
    # ---------------------------------------------------------------- stage 7
    means = [[f"group {a}, period {b}", len(cells[(a, b)]), f(cells[(a, b)].mean(), 4), f(np.median(cells[(a, b)]), 4)] for (a, b) in cells]
    means.append(["treated, period 1, counterfactual (CiC)", len(cf), f(cf.mean(), 4), f(np.median(cf), 4)])
    tabs.append(N.stage(7, table("Cell means and the CiC counterfactual", ["Cell", "n", f"Mean {yn}", f"Median {yn}"], means)))
    # ---------------------------------------------------------------- stage 8
    method = (f"We compare the change in {yn} for group {gn} = 1 with the change for group {gn} = 0 across the two periods. Beside the mean DiD we estimate the changes-in-changes model of Athey and Imbens (2006), "
              "which allows the effect of time to differ along the outcome distribution and is invariant to monotone transformations." +
              (f" Because the policy changed {dn} by different amounts, we also report the Wald-DiD of de Chaisemartin and D'Haultfoeuille (2018), the ratio of the outcome DiD to the treatment DiD." if dn else "") +
              f" Standard errors are heteroskedasticity-robust or bootstrapped within cells ({B} draws).")
    results = (f"The DiD estimate is {N.num(bD[3], 3)} (s.e. {N.num(np.sqrt(VD[3, 3]), 3)}) and the CiC mean effect on the treated is {N.num(cic_m, 3)} (s.e. {N.num(se_cic, 3)}). " +
               (f"Per unit of {dn}, the Wald-DiD is {N.num(wald, 3)}. " if dn else "") +
               f"CiC quantile effects range from {N.num(min(cic_q), 3)} to {N.num(max(cic_q), 3)} between the 10th and 90th percentiles.")
    limits = ("Both estimators assume that, absent the change, the treated group would have followed the control group: in means for DiD, in the mapping of ranks for CiC. "
              + ("The Wald-DiD further assumes the effect of the treatment is stable over time (or the same in both groups); with a continuous treatment it is a weighted average of marginal effects. " if dn else "")
              + ("The outcome is discrete, so CiC is set-identified; the point estimate uses the continuous formula." if discrete else ""))
    referee = [("Is the composition stable?", "Stage 2 covariate DiDs and Stage 5 joint test."), ("Why CiC as well as DiD?", "Stage 2 KS test of the pre-period distributions."),
               ("How strong is the first stage?", "Stage 2 first-stage row." if dn else "Not applicable: sharp design."), ("Does the effect differ across the distribution?", "Stage 4 quantile table and figure."),
               ("Is it the same elsewhere?", "Stage 6 other-subsample row.")]
    exhibits = [("Table 1", "Pre-checks", "Stage 2"), ("Table 2", "Average effects", "Stage 4"), ("Table 3", "Quantile effects", "Stage 4"), ("Figure 1", "Quantile effects", "Stage 4 chart"), ("Table 4", "Robustness", "Stage 6")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("fuzzy_did", spec, seed)
    summary = [stat("Observations", n), stat("DiD", float(bD[3]), 4), stat("CiC mean", cic_m, 4)] + ([stat(f"Wald-DiD per unit of {dn}", float(wald), 4)] if dn else [])
    notes = ["Nine stages: design, first stage and composition, estimator choice, DiD, Wald-DiD and changes-in-changes, diagnostics, robustness, counterfactual distribution, paper kit, reproducibility.",
             "References: Athey and Imbens (2006), Econometrica 74, 431-497; de Chaisemartin and D'Haultfoeuille (2018), Review of Economic Studies 85, 999-1028; "
             "Meyer, Viscusi and Durbin (1995), American Economic Review 85, 322-340; Wooldridge (2020), Introductory Econometrics, 7th ed., Example 13.4."]
    return result("fuzzy_did", f"Fuzzy DiD and changes-in-changes: {yn}", n, summary, tabs, charts, notes)


# ==================================================================================================== 27 difference-in-discontinuities
def _ik_bw(x, y, c=0.0):
    """Imbens and Kalyanaraman (2012) bandwidth for local linear RD with a triangular kernel (their section 4.2)."""
    x = x - c
    n = len(x)
    h1 = 1.84 * np.std(x, ddof=1) * n ** (-0.2)
    L, R = (x < 0) & (x >= -h1), (x >= 0) & (x <= h1)
    fhat = (L.sum() + R.sum()) / (2 * n * h1)
    s2l, s2r = np.var(y[L], ddof=1), np.var(y[R], ddof=1)
    Xg = np.column_stack([np.ones(n), (x >= 0), x, x ** 2, x ** 3])
    m3 = 6 * np.linalg.lstsq(Xg, y, rcond=None)[0][4]
    nl, nr = (x < 0).sum(), (x >= 0).sum()
    h2l = 3.56 * (s2l / (fhat * max(m3 ** 2, 1e-12))) ** (1 / 7) * nl ** (-1 / 7)
    h2r = 3.56 * (s2r / (fhat * max(m3 ** 2, 1e-12))) ** (1 / 7) * nr ** (-1 / 7)
    ml = (x < 0) & (x >= -h2l)
    mr = (x >= 0) & (x <= h2r)
    m2l = 2 * np.linalg.lstsq(np.column_stack([np.ones(ml.sum()), x[ml], x[ml] ** 2]), y[ml], rcond=None)[0][2]
    m2r = 2 * np.linalg.lstsq(np.column_stack([np.ones(mr.sum()), x[mr], x[mr] ** 2]), y[mr], rcond=None)[0][2]
    rl = 2160 * s2l / (ml.sum() * h2l ** 4)
    rr = 2160 * s2r / (mr.sum() * h2r ** 4)
    return float(3.4375 * ((s2l + s2r) / (fhat * ((m2r - m2l) ** 2 + rl + rr))) ** 0.2 * n ** (-0.2))


def _llr(x, y, h, kernel="triangular", poly=1, post=None, donut=0.0, cluster=None):
    """Local polynomial RD at 0. With post given, estimates jumps in both periods and their difference in one regression.
    Returns dict with the jump(s), robust s.e. and the effective sample."""
    m = (np.abs(x) <= h) & (np.abs(x) >= donut)
    xx, yy = x[m], y[m]
    w = np.clip(1 - np.abs(xx) / h, 0, None) if kernel == "triangular" else np.ones(m.sum())
    D = (xx >= 0).astype(float)
    cols = [np.ones(m.sum()), D] + [xx ** k for k in range(1, poly + 1)] + [D * xx ** k for k in range(1, poly + 1)]
    names = ["const", "jump"] + [f"x{k}" for k in range(1, poly + 1)] + [f"Dx{k}" for k in range(1, poly + 1)]
    if post is not None:
        P = post[m]
        cols += [P * c_ for c_ in cols]
        names += ["post_" + n_ for n_ in names]
    X = np.column_stack(cols)
    sw = np.sqrt(w)
    b, V, e = _ols(yy * sw, X * sw[:, None], cluster=None if cluster is None else cluster[m])
    out = {"n": int(m.sum()), "nl": int((xx < 0).sum()), "nr": int((xx >= 0).sum())}
    j = names.index("jump")
    out["jump"], out["se"] = float(b[j]), float(np.sqrt(V[j, j]))
    if post is not None:
        k = names.index("post_jump")
        out["djump"], out["dse"] = float(b[k]), float(np.sqrt(V[k, k]))
        g = np.zeros(len(b))
        g[j], g[k] = 1, 1
        out["jump_post"], out["se_post"] = float(g @ b), float(np.sqrt(g @ V @ g))
    return out


def diff_disc(df, spec):
    yn = need(spec, "y", "outcome")
    rn = need(spec, "running", "running variable")
    pn = need(spec, "post", "period indicator (0 before, 1 after)")
    c0 = float(spec.get("cutoff", 0) or 0)
    xs = as_list(spec.get("x"))
    distinct([yn, rn, pn], xs)
    d = _cols(df, [yn, rn, pn] + xs).dropna(subset=[yn, rn, pn])
    x = d[rn].to_numpy(float) - c0
    y = d[yn].to_numpy(float)
    P = d[pn].to_numpy(float)
    if not set(np.unique(P)) <= {0.0, 1.0}:
        raise OESError("The period indicator must be 0/1.")
    n = len(d)
    if (x < 0).sum() < 50 or (x >= 0).sum() < 50:
        raise OESError("Need at least 50 observations on each side of the cutoff.")
    kern = spec.get("kernel", "triangular")
    hb = spec.get("bandwidth")
    h0 = _ik_bw(x[P == 0], y[P == 0])
    h1 = _ik_bw(x[P == 1], y[P == 1])
    h = float(hb) if hb not in (None, "") else 0.5 * (h0 + h1)
    rv = np.unique(np.round(x, 8))
    discrete_rv = len(rv) < 0.05 * n
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"Did the change between the two periods alter the effect of crossing {rn} = {N.num(c0, 2)} on {yn}?",
        [("Design", f"a cutoff in {rn} at {N.num(c0, 2)} observed before ({int((P == 0).sum())} obs.) and after ({int((P == 1).sum())} obs.) a policy change", "The pre-period jump measures everything else that changes at the cutoff."),
         ("Estimand", "difference in discontinuities: jump after minus jump before", "Identifies the policy effect at the cutoff if the other cutoff effects did not change between the periods (Grembi, Nannicini and Troiano 2016)."),
         ("Estimator", f"local {'linear' if int(spec.get('poly', 1) or 1) == 1 else 'quadratic'} regression, {kern} kernel, bandwidth {N.num(h, 3)} (mean of the Imbens-Kalyanaraman bandwidths by period: {N.num(h0, 3)}, {N.num(h1, 3)})",
          "One regression with all terms interacted with the period gives the difference and its standard error."),
         ("Running variable", f"{len(rv)} distinct values" + ("; discrete" if discrete_rv else ""), "Discrete running variables limit how close to the cutoff one can compare (Kolesar and Rothe 2018).")])))
    # ---------------------------------------------------------------- stage 2
    pre = []
    for per in (0, 1):
        s_ = P == per
        bins = 0.1 * max(h, 1e-6)
        nl_ = int(((x[s_] < 0) & (x[s_] >= -bins)).sum())
        nr_ = int(((x[s_] >= 0) & (x[s_] < bins)).sum())
        bt = stats.binomtest(nr_, nl_ + nr_, 0.5) if nl_ + nr_ > 0 else None
        pre.append(N.vrow(f"Density at the cutoff, {'before' if per == 0 else 'after'}: counts just below / above (window {N.num(bins, 3)})", f"{nl_} / {nr_}", bt.pvalue if bt else None, None,
                          "no bunching" if bt and bt.pvalue >= 0.05 else "bunching", "Units do not sort across the cutoff." if bt and bt.pvalue >= 0.05 else "Sorting across the cutoff: a donut check is needed (Stage 6)."))
    for x_ in xs:
        xv = d[x_].to_numpy(float)
        mx = np.isfinite(xv)
        r_ = _llr(x[mx], xv[mx], h, kern, post=P[mx])
        tz = r_["djump"] / r_["dse"]
        pre.append(N.vrow(f"Covariate {x_}: difference in discontinuities", r_["djump"], float(2 * stats.norm.sf(abs(tz))), "1.960", "balanced" if abs(tz) < 1.96 else "imbalance",
                          "The composition at the cutoff did not change between periods." if abs(tz) < 1.96 else "Control for it and discuss.", dist="normal"))
    tabs.append(N.stage(2, N.vtable("Pre-estimation checks", pre, "Density check: a binomial test of equal counts in a narrow window either side of the cutoff (a simple version of McCrary 2008).")))
    # ---------------------------------------------------------------- stage 3
    rb = _llr(x[P == 0], y[P == 0], h, kern)
    tabs.append(N.stage(3, N.tree_table([
        ("Is there a jump before the change?", f"{N.num(rb['jump'], 3)} (s.e. {N.num(rb['se'], 3)})", "yes" if abs(rb["jump"] / rb["se"]) > 1.96 else "no",
         "a simple RD after the change would mix the policy with the pre-existing jump: use the difference" if abs(rb["jump"] / rb["se"]) > 1.96 else "the difference and the post-period RD should agree"),
        ("Bandwidth", f"IK by period {N.num(h0, 3)} and {N.num(h1, 3)}", f"common h = {N.num(h, 3)}", "same bandwidth in both periods so the difference compares like with like"),
        ("Polynomial and kernel", "local linear, triangular", "", "quadratic and uniform kernel in Stage 6"),
        ("Inference", "heteroskedasticity-robust" + (", running variable discrete" if discrete_rv else ""), "", "Stage 6 shows clustering by value of the running variable")])))
    # ---------------------------------------------------------------- stage 4
    poly = int(spec.get("poly", 1) or 1)
    r0 = _llr(x, y, h, kern, poly, post=P)
    rows = [_row("Jump before the change", r0["jump"], r0["se"]), _row("Jump after the change", r0["jump_post"], r0["se_post"]),
            _row("Difference in discontinuities", r0["djump"], r0["dse"])]
    tabs.append(N.stage(4, table(f"Estimates for {yn} at {rn} = {N.num(c0, 2)} (h = {N.num(h, 3)}, {r0['n']} observations in the window)", EST_COLS, rows)))
    # binned scatter for the figure
    edges = np.linspace(-h, h, 21)
    mids = 0.5 * (edges[1:] + edges[:-1])
    ser = []
    for per, lab in ((0, "before"), (1, "after")):
        s_ = P == per
        vals = [float(y[s_ & (x >= a) & (x < b_)].mean()) if (s_ & (x >= a) & (x < b_)).sum() else None for a, b_ in zip(edges[:-1], edges[1:])]
        ser.append((f"mean {yn}, {lab}", vals))
    charts.append(chart(f"{yn} around the cutoff, before and after", [f"{v + c0:.2f}" for v in mids], ser, rn, yn))
    # ---------------------------------------------------------------- stage 5
    pl = []
    for cc in (-0.5 * h, 0.5 * h, -h, h):
        side = x < 0 if cc < 0 else x >= 0
        xs_ = x[side] - cc
        rp = _llr(xs_, y[side], 0.5 * h, kern, post=P[side])
        tz = rp["djump"] / rp["dse"]
        pl.append(N.vrow(f"Placebo cutoff at {N.num(cc + c0, 2)}", rp["djump"], float(2 * stats.norm.sf(abs(tz))), "1.960", "no effect" if abs(tz) < 1.96 else "effect at a placebo cutoff",
                         "As expected away from the true cutoff." if abs(tz) < 1.96 else "Nonlinearity away from the cutoff: check the bandwidth.", dist="normal"))
    tabs.append(N.stage(5, N.vtable("Placebo cutoffs (difference in discontinuities, each side separately, half bandwidth)", pl)))
    # ---------------------------------------------------------------- stage 6
    rob = [["Baseline", f(r0["djump"], 4), f(r0["dse"], 4), r0["n"]]]
    for lab, kw in ((f"Half bandwidth ({N.num(0.5 * h, 3)})", dict(h=0.5 * h)), (f"Double bandwidth ({N.num(2 * h, 3)})", dict(h=2 * h)), ("Uniform kernel", dict(kernel="uniform")),
                    ("Local quadratic", dict(poly=2)), (f"Donut: drop |{rn} - cutoff| < {N.num(0.05 * h, 3)}", dict(donut=0.05 * h))):
        a = dict(h=h, kernel=kern, poly=poly, donut=0.0)
        a.update(kw)
        rr = _llr(x, y, a["h"], a["kernel"], a["poly"], post=P, donut=a["donut"])
        rob.append([lab, f(rr["djump"], 4), f(rr["dse"], 4), rr["n"]])
    rc = _llr(x, y, h, kern, poly, post=P, cluster=np.round(x, 8))
    rob.append(["Clustered by value of the running variable", f(rc["djump"], 4), f(rc["dse"], 4), rc["n"]])
    ly = spec.get("log_outcome", "yes") != "no" and (y > 0).all()
    if ly:
        rl = _llr(x, np.log(y), h, kern, poly, post=P)
        rob.append([f"log {yn}", f(rl["djump"], 4), f(rl["dse"], 4), rl["n"]])
    tabs.append(N.stage(6, table("Robustness of the difference in discontinuities", ["Variant", "Estimate", "s.e.", "Observations"], rob)))
    # ---------------------------------------------------------------- stage 7
    het = []
    for x_ in xs:
        xv = d[x_].to_numpy(float)
        u = np.unique(xv[np.isfinite(xv)])
        if len(u) == 2:
            for v_ in u:
                s_ = xv == v_
                rr = _llr(x[s_], y[s_], h, kern, poly, post=P[s_])
                het.append([f"{x_} = {N.num(v_, 0)}", f(rr["djump"], 4), f(rr["dse"], 4), rr["n"]])
    base = float(y[(P == 1) & (x < 0) & (x >= -h)].mean())
    het.append(["Mean outcome just below the cutoff after the change", f(base, 3), None, None])
    het.append(["Effect relative to that mean", N.pct(r0["djump"] / base), None, None])
    tabs.append(N.stage(7, table("Heterogeneity and scale", ["Group", "Difference in discontinuities", "s.e.", "Observations"], het)))
    # ---------------------------------------------------------------- stage 8
    method = (f"We estimate the change in the discontinuity of {yn} at {rn} = {N.num(c0, 2)} between the period before and the period after the policy change, by local {'linear' if poly == 1 else 'quadratic'} "
              f"regression with a {kern} kernel and a common bandwidth of {N.num(h, 3)}, the average of the Imbens and Kalyanaraman (2012) bandwidths in the two periods. All terms are interacted "
              "with the period, so the coefficient on the interaction of the cutoff indicator with the period is the difference in discontinuities (Grembi, Nannicini and Troiano 2016).")
    results = (f"The jump at the cutoff is {N.num(r0['jump'], 3)} before and {N.num(r0['jump_post'], 3)} after; the difference is {N.num(r0['djump'], 3)} (s.e. {N.num(r0['dse'], 3)}), "
               f"or {N.pct(r0['djump'] / base)} of the mean just below the cutoff. Estimates range from {N.num(min(float(r_[1]) for r_ in rob), 3)} to {N.num(max(float(r_[1]) for r_ in rob), 3)} across the robustness variants.")
    limits = ("The design assumes that whatever else changes at the cutoff had the same effect before and after the policy change. With a discrete running variable, comparisons rest on "
              "values near, not at, the cutoff; and sorting around the cutoff, which may itself respond to the policy, would bias the estimate.")
    referee = [("Is there sorting at the cutoff?", "Stage 2 density checks in both periods and the Stage 6 donut."), ("Why not a simple RD after the change?", "Stage 3 pre-period jump."),
               ("Is it the bandwidth?", "Stage 6 half and double bandwidth."), ("Placebo cutoffs?", "Stage 5."), ("Who drives the effect?", "Stage 7 subgroups.")]
    exhibits = [("Table 1", "Density and covariate checks", "Stage 2"), ("Table 2", "Jumps and their difference", "Stage 4"), ("Figure 1", "Binned means before and after", "Stage 4 chart"),
                ("Table 3", "Placebo cutoffs", "Stage 5"), ("Table 4", "Robustness", "Stage 6")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("diff_disc", spec, None)
    summary = [stat("Observations", n), stat("Bandwidth", h, 3), stat("Jump before", r0["jump"], 3), stat("Jump after", r0["jump_post"], 3), stat("Difference", r0["djump"], 3), stat("s.e.", r0["dse"], 3)]
    notes = ["Nine stages: design, density and covariate checks, bandwidth and specification, the two jumps and their difference, placebo cutoffs, robustness, heterogeneity, paper kit, reproducibility.",
             "References: Grembi, Nannicini and Troiano (2016), American Economic Journal: Applied Economics 8(3), 1-30; Imbens and Kalyanaraman (2012), Review of Economic Studies 79, 933-959; "
             "McCrary (2008), Journal of Econometrics 142, 698-714; Kolesar and Rothe (2018), American Economic Review 108, 2277-2304; Lalive (2008), Journal of Econometrics 142, 785-806."]
    return result("diff_disc", f"Difference in discontinuities: {yn}", n, summary, tabs, charts, notes)


# ==================================================================================================== 28 g-methods
def _design(d, xs, sq, cats):
    """Covariate matrix: continuous columns, their squares where requested, and dummies for categorical columns."""
    cols, names = [], []
    for x_ in xs:
        cols.append(d[x_].to_numpy(float))
        names.append(x_)
        if x_ in sq:
            cols.append(d[x_].to_numpy(float) ** 2)
            names.append(f"{x_}^2")
    for c_ in cats:
        lv = sorted(d[c_].dropna().unique())
        for v in lv[1:]:
            cols.append((d[c_] == v).to_numpy(float))
            names.append(f"{c_} = {N.num(v, 0)}")
    return np.column_stack(cols) if cols else np.zeros((len(d), 0)), names


def _logit_p(y, X, w=None):
    import statsmodels.api as sm
    m = sm.GLM(y, sm.add_constant(X, has_constant="add"), family=sm.families.Binomial(), freq_weights=w).fit()
    return m.predict(sm.add_constant(X, has_constant="add")), m


def _smd(x, a, w):
    m1, m0 = np.average(x[a == 1], weights=w[a == 1]), np.average(x[a == 0], weights=w[a == 0])
    v1, v0 = np.average((x[a == 1] - m1) ** 2, weights=w[a == 1]), np.average((x[a == 0] - m0) ** 2, weights=w[a == 0])
    return float((m1 - m0) / np.sqrt(0.5 * (v1 + v0))) if v1 + v0 > 0 else 0.0


def _gm_estimates(y, a, Xl, cens, inter_ix):
    """IPW of an MSM (stabilised, with censoring weights), the g-formula, g-estimation of a linear SNM and AIPW. Returns dict."""
    unc = cens == 0
    ps, _ = _logit_p(a, Xl)
    pa = a.mean()
    sw_a = np.where(a == 1, pa / ps, (1 - pa) / (1 - ps))
    # censoring weights: P(C=0 | A) / P(C=0 | A, L)
    if (cens == 1).any():
        pc_num, _ = _logit_p(1 - cens, a[:, None])
        pc_den, _ = _logit_p(1 - cens, np.column_stack([a, Xl]))
        sw_c = pc_num / pc_den
    else:
        sw_c = np.ones(len(y))
    W = (sw_a * sw_c)[unc]
    yu, au, Xu = y[unc], a[unc], Xl[unc]
    Xm = np.column_stack([np.ones(unc.sum()), au])
    bm = np.linalg.lstsq(Xm * np.sqrt(W)[:, None], yu * np.sqrt(W), rcond=None)[0]
    ipw = float(bm[1])
    # g-formula: outcome regression with treatment, covariates and treatment interactions; standardise over everyone
    inter = np.column_stack([au[:, None] * Xu[:, inter_ix]]) if inter_ix else np.zeros((len(au), 0))
    Xo = np.column_stack([np.ones(len(au)), au, Xu, inter])
    bo = np.linalg.lstsq(Xo, yu, rcond=None)[0]

    def pred(av):
        ii = np.column_stack([av * Xl[:, inter_ix]]) if inter_ix else np.zeros((len(y), 0))
        return np.column_stack([np.ones(len(y)), av * np.ones(len(y)), Xl, ii]) @ bo
    m1, m0 = pred(1), pred(0)
    gform = float(np.mean(m1 - m0))
    # g-estimation of psi in Y(0) = Y - psi A, closed form with censoring weights among the uncensored
    pu, _ = _logit_p(au, Xu, w=sw_c[unc])
    wc = sw_c[unc]
    gest = float(np.sum(wc * (au - pu) * yu) / np.sum(wc * (au - pu) * au))
    # AIPW over the uncensored, propensity re-estimated on them
    psu, _ = _logit_p(au, Xu)
    mu1, mu0 = m1[unc], m0[unc]
    aipw = float(np.mean(au * (yu - mu1) / psu + mu1 - (1 - au) * (yu - mu0) / (1 - psu) - mu0))
    naive = float(yu[au == 1].mean() - yu[au == 0].mean())
    Xr = np.column_stack([np.ones(len(au)), au, Xu])
    reg = float(np.linalg.lstsq(Xr, yu, rcond=None)[0][1])
    return dict(naive=naive, reg=reg, ipw=ipw, gform=gform, gest=gest, aipw=aipw, sw=sw_a * sw_c, sw_a=sw_a, ps=ps, unc=unc, m1=m1, m0=m0)


def gmethods(df, spec):
    yn = need(spec, "y", "outcome")
    an = need(spec, "treatment", "binary treatment")
    xs = as_list(spec.get("x"))
    sq = as_list(spec.get("squares"))
    cats = as_list(spec.get("categorical"))
    cn = spec.get("censored") or ""
    inter = as_list(spec.get("interact"))
    mod = spec.get("modifier") or ""
    distinct([yn, an], xs + cats + ([cn] if cn else []))
    cols = list(dict.fromkeys([yn, an] + xs + cats + ([cn] if cn else []) + ([mod] if mod else [])))
    d = _cols(df, cols).dropna(subset=[an] + xs + cats)
    a = d[an].to_numpy(float)
    if not set(np.unique(a)) <= {0.0, 1.0}:
        raise OESError("The treatment must be 0/1.")
    cens = (d[cn].to_numpy(float) if cn else np.zeros(len(d))).copy()
    cens = np.where(d[yn].isna().to_numpy(), 1.0, cens)
    y = d[yn].fillna(0).to_numpy(float)
    Xl, names = _design(d, xs, sq, cats)
    inter_ix = [names.index(v) for v in inter if v in names]
    n, nunc = len(d), int((cens == 0).sum())
    B = int(spec.get("boot", 200) or 200)
    seed = N.seed_of(spec, 2020)
    rng = np.random.default_rng(seed)
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"What would the average {yn} be if everyone had {an} = 1 rather than {an} = 0?",
        [("Design", f"observational, point treatment; {n} units, {nunc} with the outcome observed", "Exchangeability given the measured confounders, positivity and consistency are the identifying assumptions."),
         ("Confounders", ", ".join(xs + cats) + (f"; squares of {', '.join(sq)}" if sq else ""), "Chosen from subject-matter knowledge, not from the data; pre-treatment only."),
         ("Missing outcomes", f"{n - nunc} censored" + (f" ({cn})" if cn else ""), "Inverse probability of censoring weights assume censoring is ignorable given treatment and confounders."),
         ("Estimand", "average treatment effect E[Y(1)] - E[Y(0)]", "Three g-methods target it with different models: treatment (IPW, g-estimation), outcome (g-formula), or both (AIPW).")])))
    # ---------------------------------------------------------------- stage 2
    res = _gm_estimates(y, a, Xl, cens, inter_ix)
    ps = res["ps"]
    pre = []
    smd_raw = [(nm, _smd(Xl[:, j], a, np.ones(n))) for j, nm in enumerate(names) if "^2" not in nm]
    worst = max(smd_raw, key=lambda t_: abs(t_[1]))
    pre.append(N.vrow("Largest standardised mean difference before weighting", worst[1], None, "0.1", f"{worst[0]}", "Treated and untreated differ: confounding adjustment is needed." if abs(worst[1]) > 0.1 else "Groups are similar even before adjustment."))
    ov = float(np.mean((ps > ps[a == 1].min()) & (ps < ps[a == 0].max())))
    pre.append(N.vrow("Propensity score range, treated / untreated", f"{N.num(ps[a == 1].min(), 3)}-{N.num(ps[a == 1].max(), 3)} / {N.num(ps[a == 0].min(), 3)}-{N.num(ps[a == 0].max(), 3)}", None, None,
                      f"{N.pct(ov)} inside the common range", "Positivity holds in practice." if ov > 0.95 else "Some units have no comparable counterpart: trim in Stage 6."))
    if n > nunc:
        Xc = np.column_stack([np.ones(n), a])
        bc, Vc, _ = _ols(cens, Xc)
        pre.append(N.vrow("Censoring by treatment (difference in censoring rates)", bc[1], float(2 * stats.norm.sf(abs(bc[1] / np.sqrt(Vc[1, 1])))), "1.960", "differs" if abs(bc[1] / np.sqrt(Vc[1, 1])) > 1.96 else "similar",
                          "Censoring depends on treatment: censoring weights matter." if abs(bc[1] / np.sqrt(Vc[1, 1])) > 1.96 else "Censoring weights should change little.", dist="normal"))
    tabs.append(N.stage(2, N.vtable("Pre-estimation checks", pre)))
    # ---------------------------------------------------------------- stage 3
    tabs.append(N.stage(3, N.tree_table([
        ("Confounding?", f"largest SMD {N.num(worst[1], 2)} ({worst[0]})", "yes" if abs(worst[1]) > 0.1 else "weak", "adjust with g-methods"),
        ("Positivity?", f"{N.pct(ov)} in the common range", "yes" if ov > 0.95 else "limited", "stabilised weights; trimming in Stage 6"),
        ("Censoring?", f"{n - nunc} missing outcomes", "yes" if n > nunc else "no", "inverse probability of censoring weights" if n > nunc else "no censoring weights"),
        ("Which model to trust?", "treatment model, outcome model, or both", "report all", "agreement across IPW, g-formula, g-estimation and AIPW is the main robustness evidence")])))
    # ---------------------------------------------------------------- stage 4 with bootstrap
    keys = ["naive", "reg", "ipw", "gform", "gest", "aipw"]
    bs = []
    for _ in range(B):
        ix = rng.integers(0, n, n)
        try:
            rb = _gm_estimates(y[ix], a[ix], Xl[ix], cens[ix], inter_ix)
            bs.append([rb[k_] for k_ in keys])
        except Exception:
            pass
    bs = np.array(bs)
    lab = {"naive": "Unadjusted difference in means", "reg": "Outcome regression (treatment coefficient)", "ipw": "IP weighting of a marginal structural model (stabilised, censoring weights)",
           "gform": "Parametric g-formula (standardisation)", "gest": "G-estimation of a structural nested mean model", "aipw": "Augmented IPW (doubly robust)"}
    rows = []
    for j, k_ in enumerate(keys):
        se_ = float(bs[:, j].std(ddof=1))
        lo, hi = np.quantile(bs[:, j], [0.025, 0.975])
        rows.append([lab[k_], f(res[k_], 4), f(se_, 4), f(res[k_] / se_, 3), f(2 * stats.norm.sf(abs(res[k_] / se_)), 4), f"{N.num(lo, 3)} to {N.num(hi, 3)}"])
    tabs.append(N.stage(4, table(f"Average effect of {an} on {yn}", EST_COLS[:5] + ["Percentile 95% interval"], rows,
                                 f"Nonparametric bootstrap over units ({len(bs)} draws, seed {seed}); every step, including the weights, is re-estimated in each draw.")))
    # ---------------------------------------------------------------- stage 5
    sw = res["sw"][res["unc"]]
    au, Xu = a[res["unc"]], Xl[res["unc"]]
    bal = []
    for j, nm in enumerate(names):
        if "^2" in nm:
            continue
        bal.append([nm, f(_smd(Xu[:, j], au, np.ones(len(au))), 3), f(_smd(Xu[:, j], au, sw), 3)])
    tabs.append(N.stage(5, table("Covariate balance before and after weighting (standardised mean differences, uncensored units)", ["Covariate", "Unweighted", "Weighted"], bal,
                                 "After weighting every |SMD| should be below about 0.1.")))
    ess = float(sw.sum() ** 2 / (sw ** 2).sum())
    mx_after = max(abs(float(r_[2])) for r_ in bal)
    diag = [N.vrow("Mean of the stabilised weights", float(sw.mean()), None, "1", N.num(sw.mean(), 3), "Close to one, as stabilised weights should be." if abs(sw.mean() - 1) < 0.1 else "Far from one: the treatment model may be misspecified."),
            N.vrow("Largest stabilised weight", float(sw.max()), None, None, N.num(sw.max(), 2), "No unit dominates." if sw.max() < 10 else "A few units carry large weight: see trimming in Stage 6."),
            N.vrow("Effective sample size of the weighted sample", ess, None, None, f"{N.num(ess, 0)} of {len(sw)}", "Weighting costs little precision." if ess > 0.7 * len(sw) else "Weighting costs much precision."),
            N.vrow("Largest |SMD| after weighting", mx_after, None, "0.1", "balanced" if mx_after < 0.1 else "imbalance remains", "The treatment model balances the confounders." if mx_after < 0.1 else "Add interactions or squares to the treatment model.")]
    tabs.append(N.stage(5, N.vtable("Diagnostics of the weights", diag)))
    # ---------------------------------------------------------------- stage 6
    rob = [["Baseline IPW", f(res["ipw"], 4)]]
    lo_, hi_ = np.quantile(res["sw"], [0.01, 0.99])
    swt = np.clip(res["sw"], lo_, hi_)[res["unc"]]
    yu = y[res["unc"]]
    bt = np.linalg.lstsq(np.column_stack([np.ones(len(au)), au]) * np.sqrt(swt)[:, None], yu * np.sqrt(swt), rcond=None)[0][1]
    rob.append(["IPW with weights truncated at the 1st and 99th percentiles", f(bt, 4)])
    psu_, _ = _logit_p(au, Xu)
    swa = np.where(au == 1, au.mean() / psu_, (1 - au.mean()) / (1 - psu_))
    bt2 = np.linalg.lstsq(np.column_stack([np.ones(len(au)), au]) * np.sqrt(swa)[:, None], yu * np.sqrt(swa), rcond=None)[0][1]
    rob.append(["IPW on the uncensored units only, no censoring weights (treatment model fitted on them)", f(bt2, 4)])
    Xlin, _ = _design(d, xs, [], cats)
    rl = _gm_estimates(y, a, Xlin, cens, [])
    rob.append(["All methods without squared terms: IPW / g-formula / g-estimation", f"{N.num(rl['ipw'], 3)} / {N.num(rl['gform'], 3)} / {N.num(rl['gest'], 3)}"])
    keep = (ps > 0.05) & (ps < 0.95)
    rk = _gm_estimates(y[keep], a[keep], Xl[keep], cens[keep], inter_ix)
    rob.append([f"Propensity between 0.05 and 0.95 ({int(keep.sum())} units): IPW / AIPW", f"{N.num(rk['ipw'], 3)} / {N.num(rk['aipw'], 3)}"])
    tabs.append(N.stage(6, table("Robustness", ["Variant", "Estimate"], rob)))
    # ---------------------------------------------------------------- stage 7
    ext = []
    if mod and mod in d.columns:
        mv = d[mod].to_numpy(float)
        for v_ in sorted(np.unique(mv[np.isfinite(mv)])):
            s_ = (mv == v_) & res["unc"]
            Wv = res["sw"][s_]
            bvm = np.linalg.lstsq(np.column_stack([np.ones(s_.sum()), a[s_]]) * np.sqrt(Wv)[:, None], y[s_] * np.sqrt(Wv), rcond=None)[0][1]
            ext.append([f"{mod} = {N.num(v_, 0)}", int(s_.sum()), f(bvm, 4), f(float(np.mean((res['m1'] - res['m0'])[mv == v_])), 4)])
        tabs.append(N.stage(7, table(f"Effect modification by {mod}", ["Group", "Units", "IPW (MSM within the group)", "G-formula"], ext,
                                     "Weights come from the full treatment model; within-group MSMs are the saturated MSM with the modifier (Hernan and Robins, chapter 12.5).")))
    po = [["E[Y(1)] by the g-formula", f(res["m1"].mean(), 3)], ["E[Y(0)] by the g-formula", f(res["m0"].mean(), 3)],
          ["Spread of individual predicted effects (g-formula), 10th to 90th percentile", f"{N.num(np.quantile(res['m1'] - res['m0'], 0.1), 3)} to {N.num(np.quantile(res['m1'] - res['m0'], 0.9), 3)}"]]
    tabs.append(N.stage(7, table("Potential-outcome means", ["Quantity", "Value"], po)))
    charts.append(chart("Estimates by method", [lab[k_].split(" (")[0] for k_ in keys], [("estimate", [res[k_] for k_ in keys])], "", f"effect on {yn}", kind="bar"))
    # ---------------------------------------------------------------- stage 8
    method = (f"We estimate the average causal effect of {an} on {yn} with three g-methods (Robins 1986; Hernan and Robins 2020): inverse probability weighting of a marginal structural model with "
              f"stabilised treatment weights and inverse probability of censoring weights, the parametric g-formula by standardisation over the {n} units, and g-estimation of a linear structural nested "
              f"mean model. An augmented IPW estimator combines the treatment and outcome models. The models adjust for {', '.join(xs + cats)}. Confidence intervals come from {len(bs)} bootstrap draws.")
    results = (f"The unadjusted difference is {N.num(res['naive'], 2)}. Adjusted estimates agree closely: IPW {N.num(res['ipw'], 2)}, g-formula {N.num(res['gform'], 2)}, g-estimation {N.num(res['gest'], 2)} "
               f"and AIPW {N.num(res['aipw'], 2)}. After weighting, the largest standardised mean difference is {N.num(mx_after, 3)} and the stabilised weights average {N.num(sw.mean(), 3)}.")
    limits = ("All estimates rely on no unmeasured confounding given the covariates and on correctly specified parametric models; their agreement guards against model error, not against an "
              "omitted confounder. Censoring weights assume that missing outcomes are explained by the measured variables.")
    referee = [("Is there enough overlap?", "Stage 2 propensity ranges and Stage 6 trimming."), ("Do the weights balance the covariates?", "Stage 5 balance table."),
               ("Does the answer depend on the model?", "Stage 4 comparison across methods and Stage 6 without squares."), ("What about missing outcomes?", "Stage 2 censoring row and Stage 6 without censoring weights."),
               ("Is the effect the same for everyone?", "Stage 7 effect modification.")]
    exhibits = [("Table 1", "Balance before and after weighting", "Stage 5"), ("Table 2", "Effects by method", "Stage 4"), ("Figure 1", "Effects by method", "Stage 7 chart"),
                ("Table 3", "Robustness", "Stage 6"), ("Table 4", "Effect modification", "Stage 7")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("gmethods", spec, seed)
    summary = [stat("Units", n), stat("Uncensored", nunc), stat("Unadjusted", res["naive"], 3), stat("IPW", res["ipw"], 3), stat("G-formula", res["gform"], 3), stat("G-estimation", res["gest"], 3)]
    notes = ["Nine stages: design, confounding, overlap and censoring checks, method choice, four estimators with bootstrap intervals, balance and weight diagnostics, robustness, effect modification, paper kit, reproducibility.",
             "References: Robins (1986), Mathematical Modelling 7, 1393-1512; Robins, Hernan and Brumback (2000), Epidemiology 11, 550-560; Hernan and Robins (2020), Causal Inference: What If, chapters 12-14; "
             "Bang and Robins (2005), Biometrics 61, 962-973."]
    return result("gmethods", f"G-methods: effect of {an} on {yn}", n, summary, tabs, charts, notes)


# ==================================================================================================== 29 LATE diagnostics
def _wald(y, d, z):
    fs = d[z == 1].mean() - d[z == 0].mean()
    rf = y[z == 1].mean() - y[z == 0].mean()
    return rf / fs, fs, rf


def _tsls(y, X, Z):
    """2SLS with HC1 covariance; first column of X is the endogenous regressor's position given by the caller."""
    PzX = Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
    b = np.linalg.lstsq(PzX, y, rcond=None)[0]
    e = y - X @ b
    A = np.linalg.pinv(PzX.T @ PzX)
    n, k = X.shape
    V = A @ ((PzX * e[:, None] ** 2).T @ PzX) @ A * n / (n - k)
    return b, V, e


def _kitagawa(y, d, z, bins, rng, B=300):
    """Testable implications of IV validity with binary D and Z (Balke and Pearl 1997; Kitagawa 2015): for every interval
    of outcome bins, P(Y in A, D=1 | Z=1) >= P(Y in A, D=1 | Z=0) and P(Y in A, D=0 | Z=0) >= P(Y in A, D=0 | Z=1).
    Statistic: the largest standardised violation over intervals; p-value from a recentred bootstrap of the maximum."""
    edges = np.unique(np.quantile(y, np.linspace(0, 1, bins + 1)))
    cat = np.clip(np.searchsorted(edges, y, side="right") - 1, 0, len(edges) - 2)
    K = len(edges) - 1

    def moments(cz, dz, zz):
        out = []
        for dv, sgn in ((1, 1), (0, -1)):
            p1 = np.array([np.mean((cz == k) & (dz == dv) & (zz == 1)) / np.mean(zz == 1) for k in range(K)])
            p0 = np.array([np.mean((cz == k) & (dz == dv) & (zz == 0)) / np.mean(zz == 0) for k in range(K)])
            diff = sgn * (p0 - p1)          # should be <= 0
            c1 = np.cumsum(np.r_[0, diff])
            iv = np.array([c1[j] - c1[i] for i in range(K) for j in range(i + 1, K + 1)])
            out.append(iv)
        return np.concatenate(out)
    m0 = moments(cat, d, z)
    n = len(y)
    bs = []
    for _ in range(B):
        ix = rng.integers(0, n, n)
        bs.append(moments(cat[ix], d[ix], z[ix]))
    bs = np.array(bs)
    sd = bs.std(0, ddof=1)
    sd = np.where(sd > 0, sd, np.inf)
    tstat = float(np.max(m0 / sd))
    tb = np.max((bs - m0) / sd, 1)
    return tstat, float(np.mean(tb >= tstat)), K


def late_diag(df, spec):
    yn = need(spec, "y", "outcome")
    dn = need(spec, "treatment", "binary treatment")
    zn = need(spec, "instrument", "binary instrument")
    xs = as_list(spec.get("x"))
    y2 = spec.get("outcome2") or ""
    zalt = as_list(spec.get("alt_instruments"))
    distinct([yn, dn, zn], xs + zalt + ([y2] if y2 else []))
    d = _cols(df, list(dict.fromkeys([yn, dn, zn] + xs + zalt + ([y2] if y2 else [])))).dropna(subset=[yn, dn, zn] + xs)
    y, D, Z = d[yn].to_numpy(float), d[dn].to_numpy(float), d[zn].to_numpy(float)
    if not (set(np.unique(D)) <= {0.0, 1.0} and set(np.unique(Z)) <= {0.0, 1.0}):
        raise OESError("Treatment and instrument must both be 0/1.")
    n = len(d)
    X = d[xs].to_numpy(float) if xs else np.zeros((n, 0))
    B = int(spec.get("boot", 300) or 300)
    seed = N.seed_of(spec, 1997)
    rng = np.random.default_rng(seed)
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"What is the effect of {dn} on {yn} for the units whose {dn} is moved by {zn}, and is {zn} a valid instrument?",
        [("Design", f"binary treatment {dn}, binary instrument {zn}; {n} units", "With heterogeneous effects IV identifies the local average treatment effect for compliers (Imbens and Angrist 1994)."),
         ("Assumptions", "independence of Z, exclusion, monotonicity (no defiers), a first stage", "Independence and exclusion with monotonicity have testable implications on the joint distribution of (Y, D) given Z."),
         ("Controls", ", ".join(xs) if xs else "none", "Used for the covariate-adjusted 2SLS and to describe compliers with kappa weights (Abadie 2003)."),
         ("Strata", "always-takers, never-takers, compliers", "Their shares and the compliers' potential-outcome means are identified (Imbens and Rubin 1997).")])))
    # ---------------------------------------------------------------- stage 2
    Xf = np.column_stack([np.ones(n), Z, X])
    bF, VF, _ = _ols(D, Xf)
    Ffs = float((bF[1] / np.sqrt(VF[1, 1])) ** 2)
    pre = [N.vrow(f"First stage: {zn} on {dn} (robust F)", Ffs, float(stats.chi2.sf(Ffs, 1)), "10", "strong" if Ffs > 10 else "weak",
                  "IV is well behaved." if Ffs > 10 else "Weak instrument: use weak-IV-robust inference.", dist="F", df=[1, n - Xf.shape[1]])]
    if xs:
        Xb = np.column_stack([np.ones(n), X])
        bb_, Vb_, _ = _ols(Z, Xb)
        R = np.eye(len(bb_))[1:]
        Wb = float((R @ bb_) @ np.linalg.solve(R @ Vb_ @ R.T, R @ bb_))
        pre.append(N.vrow(f"Balance: {zn} on the controls (joint Wald)", Wb, float(stats.chi2.sf(Wb, len(xs))), f(stats.chi2.ppf(0.95, len(xs)), 3),
                          "as good as random" if stats.chi2.sf(Wb, len(xs)) >= 0.05 else "instrument related to controls", "Supports independence." if stats.chi2.sf(Wb, len(xs)) >= 0.05 else "Condition on the controls.",
                          dist="chi2", df=[len(xs)]))
    kt, kp, K = _kitagawa(y, D, Z, int(spec.get("bins", 10) or 10), rng, B)
    pre.append(N.vrow(f"Testable implications of IV validity (max standardised violation over {K} outcome bins)", kt, kp, None, "violated" if kp < 0.05 else "not rejected",
                      "Exclusion or monotonicity fails for some outcome values: the LATE interpretation is in doubt." if kp < 0.05 else "No evidence against validity; the test has power only against some violations."))
    pc = [D[Z == 0].mean(), 1 - D[Z == 1].mean()]
    share_c = D[Z == 1].mean() - D[Z == 0].mean()
    pre.append(N.vrow("Strata shares: always-takers / never-takers / compliers", f"{N.pct(pc[0])} / {N.pct(pc[1])} / {N.pct(share_c)}", None, None, "", "Compliers are the population the LATE describes."))
    tabs.append(N.stage(2, N.vtable("Pre-estimation tests", pre, "Validity test: a bootstrap version of Kitagawa (2015) on binned outcomes; the statistic is recentred so that the p-value is conservative where several constraints bind.")))
    # ---------------------------------------------------------------- stage 3
    tabs.append(N.stage(3, N.tree_table([
        ("Strong first stage?", f"F = {N.num(Ffs, 1)}", "yes" if Ffs > 10 else "no", "Wald / 2SLS" if Ffs > 10 else "report Anderson-Rubin inference"),
        ("Instrument as good as random?", "Stage 2 balance", "yes" if not xs or stats.chi2.sf(Wb, len(xs)) >= 0.05 else "conditional", "unconditional Wald and adjusted 2SLS should agree" if not xs or stats.chi2.sf(Wb, len(xs)) >= 0.05 else "use the covariate-adjusted 2SLS"),
        ("Validity implications hold?", f"max violation {N.num(kt, 2)}, {N.pv(kp)}", "yes" if kp >= 0.05 else "no", "interpret as LATE" if kp >= 0.05 else "report bounds or a different instrument"),
        ("Who are the compliers?", "kappa weights", "describe", "Stage 7 complier characteristics")])))
    # ---------------------------------------------------------------- stage 4
    bo, Vo, _ = _ols(y, np.column_stack([np.ones(n), D, X]))
    w0, fs0, rf0 = _wald(y, D, Z)
    b2, V2, _ = _tsls(y, np.column_stack([D, np.ones(n), X]), np.column_stack([Z, np.ones(n), X]))
    wb = []
    for _ in range(B):
        ix = rng.integers(0, n, n)
        wb.append(_wald(y[ix], D[ix], Z[ix])[0])
    rows = [_row("OLS with controls", bo[1], np.sqrt(Vo[1, 1])), _row("Wald estimator (no controls, bootstrap s.e.)", w0, float(np.std(wb, ddof=1))),
            _row("2SLS with controls (HC1)", b2[0], np.sqrt(V2[0, 0]))]
    # Anderson-Rubin interval for the Wald case
    grid = np.linspace(b2[0] - 8 * np.sqrt(V2[0, 0]), b2[0] + 8 * np.sqrt(V2[0, 0]), 2001)
    acc = []
    for g_ in grid:
        bA, VA, _ = _ols(y - g_ * D, Xf)
        if (bA[1] / np.sqrt(VA[1, 1])) ** 2 < 3.8415:
            acc.append(g_)
    rows.append(["Anderson-Rubin 95% set (2SLS with controls)", "", None, None, None, f"{N.num(min(acc), 4)} to {N.num(max(acc), 4)}" if acc else "empty"])
    if y2:
        yy2 = d[y2].to_numpy(float)
        m2 = np.isfinite(yy2)
        b22, V22, _ = _tsls(yy2[m2], np.column_stack([D, np.ones(n), X])[m2], np.column_stack([Z, np.ones(n), X])[m2])
        rows.append(_row(f"2SLS with controls, outcome {y2}", b22[0], np.sqrt(V22[0, 0])))
    tabs.append(N.stage(4, table(f"Effect of {dn} on {yn}", EST_COLS, rows, f"First stage {N.num(fs0, 4)}, reduced form {N.num(rf0, 4)}; Wald = reduced form / first stage.")))
    # ---------------------------------------------------------------- stage 5: compliers' potential outcomes (Imbens-Rubin)
    p1, p0 = D[Z == 1].mean(), D[Z == 0].mean()
    ey_d1z1, ey_d1z0 = y[(D == 1) & (Z == 1)].mean(), y[(D == 1) & (Z == 0)].mean()
    ey_d0z0, ey_d0z1 = y[(D == 0) & (Z == 0)].mean(), y[(D == 0) & (Z == 1)].mean()
    ey1_c = (p1 * ey_d1z1 - p0 * ey_d1z0) / (p1 - p0)
    ey0_c = ((1 - p0) * ey_d0z0 - (1 - p1) * ey_d0z1) / (p1 - p0)
    po = [["Always-takers: mean of Y(1)", f(ey_d1z0, 4)], ["Never-takers: mean of Y(0)", f(ey_d0z1, 4)], ["Compliers: mean of Y(1)", f(ey1_c, 4)], ["Compliers: mean of Y(0)", f(ey0_c, 4)],
          ["Compliers: Y(1) - Y(0) (= Wald)", f(ey1_c - ey0_c, 4)]]
    tabs.append(N.stage(5, table("Potential-outcome means by stratum (Imbens and Rubin 1997)", ["Quantity", "Value"], po,
                                 "If compliers' Y(0) differs from never-takers' Y(0), selection into treatment is on levels, and OLS is biased even if the effect were constant.")))
    hw = []
    if xs:
        bH, VH, _ = _ols(y, np.column_stack([np.ones(n), D, X]))
        hz = (b2[0] - bH[1]) ** 2 / max(V2[0, 0] - VH[1, 1], 1e-12)
        hw.append(N.vrow("Hausman test: 2SLS = OLS", hz, float(stats.chi2.sf(hz, 1)), "3.841", "differ" if stats.chi2.sf(hz, 1) < 0.05 else "do not differ",
                         "Treatment is endogenous (or the LATE differs from the OLS estimand)." if stats.chi2.sf(hz, 1) < 0.05 else "OLS and IV estimands are close.", dist="chi2", df=[1]))
    hw.append(N.vrow("Compliers' Y(0) against never-takers' Y(0)", float(ey0_c - ey_d0z1), None, None, N.num(ey0_c - ey_d0z1, 3), "Selection on untreated outcomes."))
    tabs.append(N.stage(5, N.vtable("Diagnostics", hw)))
    # ---------------------------------------------------------------- stage 6
    rob = [["Baseline 2SLS", f(b2[0], 4), f(np.sqrt(V2[0, 0]), 4)]]
    if zalt:
        Za = d[zalt].to_numpy(float)
        ma = np.isfinite(Za).all(1)
        bA, VA, eA = _tsls(y[ma], np.column_stack([D, np.ones(n), X])[ma], np.column_stack([Za, np.ones(n), X])[ma])
        PZ = np.column_stack([Za, np.ones(n), X])[ma]
        u_ = eA
        bj = np.linalg.lstsq(PZ, u_, rcond=None)[0]
        J = float(len(u_) * (1 - ((u_ - PZ @ bj) @ (u_ - PZ @ bj)) / ((u_ - u_.mean()) @ (u_ - u_.mean()))))
        rob.append([f"2SLS with {', '.join(zalt)} as separate instruments", f(bA[0], 4), f(np.sqrt(VA[0, 0]), 4)])
        rob.append([f"Sargan test (df {len(zalt) - 1}): statistic and p", f(J, 3), f(stats.chi2.sf(J, len(zalt) - 1), 4)])
    for x_ in xs:
        xv = d[x_].to_numpy(float)
        u = np.unique(xv)
        if len(u) == 2:
            for v_ in u:
                s_ = xv == v_
                if s_.sum() > 200:
                    w_, fs_, _ = _wald(y[s_], D[s_], Z[s_])
                    rob.append([f"Wald, {x_} = {N.num(v_, 0)} ({int(s_.sum())} units)", f(w_, 4), f"first stage {N.num(fs_, 3)}"])
    tabs.append(N.stage(6, table("Robustness and heterogeneity", ["Variant", "Estimate", "s.e. / note"], rob)))
    # ---------------------------------------------------------------- stage 7: Abadie kappa complier characteristics
    if xs:
        pz, _ = _logit_p(Z, X)
        kap = 1 - D * (1 - Z) / (1 - pz) - (1 - D) * Z / pz
        cc = []
        for j, x_ in enumerate(xs):
            mc = float(np.sum(kap * X[:, j]) / np.sum(kap))
            ma = float(X[:, j].mean())
            cc.append([x_, f(ma, 4), f(mc, 4), f(mc / ma, 3) if ma else None])
        tabs.append(N.stage(7, table("Who are the compliers? (Abadie 2003 kappa weights)", ["Characteristic", "Population mean", "Complier mean", "Ratio"], cc,
                                     "kappa = 1 - D(1 - Z)/(1 - P(Z=1|X)) - (1 - D)Z/P(Z=1|X); its weighted means describe compliers.")))
    charts.append(chart("Potential-outcome means by stratum", ["always-takers Y(1)", "compliers Y(1)", "compliers Y(0)", "never-takers Y(0)"],
                        [(yn, [ey_d1z0, ey1_c, ey0_c, ey_d0z1])], "", yn, kind="bar"))
    # ---------------------------------------------------------------- stage 8
    method = (f"We estimate the effect of {dn} on {yn} using {zn} as an instrument. With heterogeneous effects the IV estimand is the local average treatment effect for compliers (Imbens and Angrist 1994). "
              f"We test the joint testable implications of instrument validity and monotonicity (Kitagawa 2015), report the Wald and covariate-adjusted 2SLS estimates with Anderson-Rubin intervals, "
              f"identify the potential-outcome means of compliers (Imbens and Rubin 1997) and describe compliers with kappa weights (Abadie 2003).")
    results = (f"The first stage is {N.num(fs0, 3)} (F = {N.num(Ffs, 0)}); {N.pct(share_c)} of units are compliers. The 2SLS estimate is {N.num(b2[0], 3)} (s.e. {N.num(np.sqrt(V2[0, 0]), 3)}), against OLS {N.num(bo[1], 3)}. "
               f"The validity test gives {N.pv(kp)}. Compliers' mean of {yn} is {N.num(ey1_c, 3)} with treatment and {N.num(ey0_c, 3)} without.")
    limits = ("The LATE describes compliers only, a subgroup that cannot be identified individually. The validity test detects some, not all, violations of exclusion and monotonicity, and its "
              "power depends on the outcome binning.")
    referee = [("Is the instrument strong?", "Stage 2 first stage."), ("Is it as good as random?", "Stage 2 balance."), ("Could exclusion or monotonicity fail?", "Stage 2 testable implications."),
               ("Who are the compliers?", "Stage 7 kappa-weighted characteristics."), ("Why does IV differ from OLS?", "Stage 5 potential-outcome means and the Hausman test.")]
    exhibits = [("Table 1", "First stage, balance and validity", "Stage 2"), ("Table 2", "OLS, Wald and 2SLS", "Stage 4"), ("Table 3", "Strata potential outcomes", "Stage 5"),
                ("Table 4", "Complier characteristics", "Stage 7"), ("Figure 1", "Potential-outcome means by stratum", "Stage 7 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("late_diag", spec, seed)
    summary = [stat("Units", n), stat("First stage", fs0, 4), stat("Compliers", float(share_c), 3), stat("2SLS", float(b2[0]), 4), stat("OLS", float(bo[1]), 4), stat("Validity test p", kp, 3)]
    notes = ["Nine stages: design, first stage, balance and testable implications, estimator choice, Wald and 2SLS with Anderson-Rubin sets, strata potential outcomes, robustness and overidentification, complier profiles, paper kit, reproducibility.",
             "References: Imbens and Angrist (1994), Econometrica 62, 467-475; Angrist, Imbens and Rubin (1996), Journal of the American Statistical Association 91, 444-455; Imbens and Rubin (1997), Review of "
             "Economic Studies 64, 555-574; Abadie (2003), Journal of Econometrics 113, 231-263; Kitagawa (2015), Econometrica 83, 2043-2063; Angrist and Evans (1998), American Economic Review 88, 450-477."]
    return result("late_diag", f"LATE diagnostics: {dn} on {yn}", n, summary, tabs, charts, notes)


# ==================================================================================================== 30 many-instrument IV
def _kclass(y, x, W, Z, kappa):
    """k-class estimator for one endogenous regressor x, exogenous W, excluded instruments Z. Returns full coefficient vector (x first)."""
    X = np.column_stack([x, W])
    Zf = np.column_stack([Z, W])
    PX = Zf @ np.linalg.lstsq(Zf, X, rcond=None)[0]
    MX = X - PX
    A = X.T @ X - kappa * (MX.T @ MX)
    b = np.linalg.solve(A, X.T @ y - kappa * (MX.T @ (y - Zf @ np.linalg.lstsq(Zf, y, rcond=None)[0])))
    return b, X, Zf


def _liml_kappa(y, x, W, Z):
    Zf = np.column_stack([Z, W])
    Yb = np.column_stack([y, x])

    def resid(M, A):
        return A - M @ np.linalg.lstsq(M, A, rcond=None)[0]
    S1 = resid(W, Yb).T @ resid(W, Yb)
    S2 = resid(Zf, Yb).T @ resid(Zf, Yb)
    return float(np.min(np.real(np.linalg.eigvals(np.linalg.solve(S2, S1)))))


def _bekker_se(y, X, Zf, b):
    """Many-instrument (Bekker 1994) standard errors for LIML in the form of Hansen, Hausman and Newey (2008, section 3)."""
    n = len(y)
    u = y - X @ b
    PX = Zf @ np.linalg.lstsq(Zf, X, rcond=None)[0]
    Pu = Zf @ np.linalg.lstsq(Zf, u, rcond=None)[0]
    s2 = u @ u / (n - X.shape[1])
    alpha = (u @ Pu) / (u @ u)
    Xt = X - np.outer(u, (u @ X) / (u @ u))
    PXt = Zf @ np.linalg.lstsq(Zf, Xt, rcond=None)[0]
    H = X.T @ PX - alpha * (X.T @ X)
    Sig = s2 * ((1 - alpha) ** 2 * (Xt.T @ PXt) + alpha ** 2 * (Xt.T @ (Xt - PXt)))
    Hi = np.linalg.inv(H)
    return np.sqrt(np.diag(Hi @ Sig @ Hi))


def _jive1(y, x, W, Z):
    """JIVE1 of Angrist, Imbens and Krueger (1999): leave-one-out first-stage fitted values as the instrument."""
    Zf = np.column_stack([Z, W])
    X = np.column_stack([x, W])
    ZtZi = np.linalg.pinv(Zf.T @ Zf)
    h = np.einsum("ij,jk,ik->i", Zf, ZtZi, Zf)
    Xhat = Zf @ (ZtZi @ (Zf.T @ X))
    Xj = (Xhat - h[:, None] * X) / (1 - h)[:, None]
    b = np.linalg.solve(Xj.T @ X, Xj.T @ y)
    e = y - X @ b
    A = np.linalg.inv(Xj.T @ X)
    V = A @ ((Xj * e[:, None] ** 2).T @ Xj) @ A.T
    return b, np.sqrt(np.diag(V))


def _lasso_cd(X, y, lam, load, iters=2000, tol=1e-8):
    """Weighted lasso by coordinate descent: min (1/2n)||y - Xb||^2 + (lam/n) sum load_j |b_j| (X and y centred)."""
    n, p = X.shape
    b = np.zeros(p)
    r = y.copy()
    cs = (X ** 2).sum(0) / n
    for _ in range(iters):
        mx = 0.0
        for j in range(p):
            if cs[j] == 0:
                continue
            bj = b[j]
            rho = X[:, j] @ r / n + cs[j] * bj
            t_ = lam * load[j] / n
            nb = np.sign(rho) * max(abs(rho) - t_, 0) / cs[j]
            if nb != bj:
                r -= X[:, j] * (nb - bj)
                b[j] = nb
                mx = max(mx, abs(nb - bj))
        if mx < tol:
            break
    return b


def _bcch_select(x, Z, W):
    """Post-lasso first stage with the plug-in penalty and heteroskedasticity-robust loadings (Belloni, Chen, Chernozhukov and Hansen 2012)."""
    n, p = Z.shape

    def part(A):
        return A - W @ np.linalg.lstsq(W, A, rcond=None)[0]
    xr, Zr = part(x), part(Z)
    lam = 2 * 1.1 * np.sqrt(n) * stats.norm.ppf(1 - 0.1 / (2 * p * np.log(max(n, 3))))
    e = xr - xr.mean()
    sel = np.zeros(p, bool)
    for _ in range(15):
        load = np.sqrt(((Zr ** 2) * (e ** 2)[:, None]).mean(0))
        bl = _lasso_cd(Zr, xr, lam, load)
        sel_new = bl != 0
        if sel_new.any():
            bp = np.linalg.lstsq(Zr[:, sel_new], xr, rcond=None)[0]
            e = xr - Zr[:, sel_new] @ bp
        else:
            e = xr - xr.mean()
        if np.array_equal(sel_new, sel):
            break
        sel = sel_new
    return sel


def many_iv(df, spec):
    yn = need(spec, "y", "outcome")
    xn = need(spec, "endogenous", "endogenous regressor")
    zb = as_list(spec.get("instruments"))
    inter = as_list(spec.get("interact_with"))
    ws = as_list(spec.get("controls"))
    if not zb:
        raise OESError("Choose at least one instrument.")
    distinct([yn, xn], zb + ws + inter)
    d = _cols(df, list(dict.fromkeys([yn, xn] + zb + ws + inter))).dropna()
    n = len(d)
    y, x = d[yn].to_numpy(float), d[xn].to_numpy(float)
    W = np.column_stack([np.ones(n), d[ws].to_numpy(float)]) if ws else np.ones((n, 1))
    Zb = d[zb].to_numpy(float)
    zc, zn = [Zb[:, j] for j in range(len(zb))], list(zb)
    for c_ in inter:
        lv = sorted(d[c_].unique())
        for v in lv[1:]:
            dm = (d[c_] == v).to_numpy(float)
            for j, z_ in enumerate(zb):
                zc.append(Zb[:, j] * dm)
                zn.append(f"{z_} x {c_}={N.num(v, 0)}")
    # interaction main effects of the categorical variables enter as controls so the instruments are only the interactions
    for c_ in inter:
        if c_ not in ws:
            lv = sorted(d[c_].unique())
            W = np.column_stack([W] + [(d[c_] == v).to_numpy(float) for v in lv[1:]])
    Z = np.column_stack(zc)
    xr_ = x - W @ np.linalg.lstsq(W, x, rcond=None)[0]
    if xr_ @ xr_ < 1e-8 * ((x - x.mean()) @ (x - x.mean())):
        raise OESError(f"{xn} is an exact linear function of the controls (for example experience = age - schooling - 6 with age dummies); drop one of them.")
    keep = np.linalg.matrix_rank(np.column_stack([Z, W])) == Z.shape[1] + W.shape[1]
    if not keep:
        # drop collinear instruments
        Q, R = np.linalg.qr(np.column_stack([W, Z]))
        good = np.abs(np.diag(R))[W.shape[1]:] > 1e-8 * np.abs(np.diag(R)).max()
        Z = Z[:, good]
        zn = [z_ for z_, g_ in zip(zn, good) if g_]
    K = Z.shape[1]
    tabs, charts = [], []
    # ---------------------------------------------------------------- stage 1
    tabs.append(N.stage(1, N.design_table(f"What is the effect of {xn} on {yn} when {xn} is instrumented by {', '.join(zb)}" + (f" interacted with {', '.join(inter)}" if inter else "") + ", and do many instruments bias the answer?",
        [("Data", f"{n} observations; {len(ws)} controls" + (f" plus dummies for {', '.join(inter)}" if inter else ""), "Controls enter both stages."),
         ("Instruments", f"{K} excluded instruments" + (f" ({len(zb)} base instrument(s) and their interactions)" if inter else ""), "More instruments raise first-stage fit but pull 2SLS toward OLS when they are weak (Bound, Jaeger and Baker 1995)."),
         ("Estimators", "2SLS, LIML, Fuller (a = 1), JIVE1, split-sample IV, post-lasso IV", "LIML and JIVE are nearly median-unbiased with many instruments; Bekker standard errors keep their coverage."),
         ("Ratio K/n", N.num(K / n, 4), "Many-instrument asymptotics treat K/n as fixed; it matters when it is not tiny.")])))
    # ---------------------------------------------------------------- stage 2
    def fstat(Zs):
        bF, VF, _ = _ols(x, np.column_stack([Zs, W]))
        kk = Zs.shape[1]
        R = np.eye(len(bF))[:kk]
        return float((R @ bF) @ np.linalg.solve(R @ VF @ R.T, R @ bF) / kk)
    F_base = fstat(Zb)
    F_all = fstat(Z)
    # concentration parameter estimate (homoskedastic) mu^2 = (first-stage explained SS from Z) / sigma_v^2
    Zf = np.column_stack([Z, W])
    v = x - Zf @ np.linalg.lstsq(Zf, x, rcond=None)[0]
    xw = x - W @ np.linalg.lstsq(W, x, rcond=None)[0]
    Zw = Z - W @ np.linalg.lstsq(W, Z, rcond=None)[0]
    ess = float(((Zw @ np.linalg.lstsq(Zw, xw, rcond=None)[0]) ** 2).sum())
    mu2 = ess / (v @ v / (n - Zf.shape[1])) - K
    b2s, X2, Zf2 = _kclass(y, x, W, Z, 1.0)
    u2 = y - X2 @ b2s
    Jz = Zf2 @ np.linalg.lstsq(Zf2, u2, rcond=None)[0]
    Jstat = float(n * (Jz @ Jz) / (u2 @ u2))
    pJ = float(stats.chi2.sf(Jstat, K - 1)) if K > 1 else np.nan
    pre = [N.vrow(f"First-stage F, base instrument(s) {', '.join(zb)} (robust)", F_base, float(stats.f.sf(F_base, len(zb), n)), "10", "strong" if F_base > 10 else "weak",
                  "Just-identified IV is reliable." if F_base > 10 else "Weak even before interactions.", dist="F", df=[len(zb), n]),
           N.vrow(f"First-stage F, all {K} instruments (robust)", F_all, float(stats.f.sf(F_all, K, n)), "10", "strong" if F_all > 10 else "weak per instrument",
                  "Many instruments add little strength each: 2SLS bias toward OLS is likely." if F_all < 10 else "Instruments are jointly strong.", dist="F", df=[K, n]),
           N.vrow("Concentration parameter mu^2 - K (homoskedastic estimate) per instrument", mu2 / K, None, None, N.num(mu2 / K, 2),
                  "Below about 2 per instrument, 2SLS is badly biased and LIML or JIVE is preferred (Hahn and Hausman 2002)." if mu2 / K < 2 else "Each instrument carries information."),
           N.vrow(f"Sargan test of overidentifying restrictions (df {K - 1})", Jstat, pJ, f(stats.chi2.ppf(0.95, K - 1), 2) if K > 1 else None, "rejected" if pJ < 0.05 else "not rejected",
                  "Over-rejects when K is large relative to n; read with care." if K > 10 else "Instruments are mutually consistent.", dist="chi2", df=[K - 1])]
    tabs.append(N.stage(2, N.vtable("Instrument strength and validity", pre)))
    # ---------------------------------------------------------------- stage 3
    tabs.append(N.stage(3, N.tree_table([
        ("Are there many instruments?", f"K = {K}, K/n = {N.num(K / n, 4)}", "yes" if K > 10 else "few", "many-instrument estimators" if K > 10 else "2SLS and LIML are close"),
        ("Are they weak individually?", f"F = {N.num(F_all, 2)} with all instruments", "yes" if F_all < 10 else "no", "LIML or Fuller with Bekker standard errors; JIVE as a check" if F_all < 10 else "2SLS acceptable; LIML as a check"),
        ("Select instruments instead?", "post-lasso first stage", "compare", "lasso picks the informative instruments and keeps 2SLS bias small"),
        ("Main estimator", "", "LIML with Bekker standard errors", "report 2SLS beside it to show the bias")])))
    # ---------------------------------------------------------------- stage 4
    ols_b, ols_V, _ = _ols(y, np.column_stack([x, W]))
    b_just, V_just, _ = _tsls(y, np.column_stack([x, W]), np.column_stack([Zb, W]))
    b_2s, V_2s, _ = _tsls(y, np.column_stack([x, W]), np.column_stack([Z, W]))
    kap = _liml_kappa(y, x, W, Z)
    b_l, Xl, Zl = _kclass(y, x, W, Z, kap)
    se_bek = _bekker_se(y, Xl, Zl, b_l)
    ul = y - Xl @ b_l
    A = np.linalg.inv(Xl.T @ Xl - kap * ((Xl - Zl @ np.linalg.lstsq(Zl, Xl, rcond=None)[0]).T @ (Xl - Zl @ np.linalg.lstsq(Zl, Xl, rcond=None)[0])))
    se_lconv = float(np.sqrt(A[0, 0] * (ul @ ul) / (n - Xl.shape[1])))
    kf = kap - 1.0 / (n - Zl.shape[1])
    b_f, Xf_, Zf_ = _kclass(y, x, W, Z, kf)
    se_f = _bekker_se(y, Xf_, Zf_, b_f)
    b_j, se_j = _jive1(y, x, W, Z)
    # split-sample IV (Angrist and Krueger 1995) with the unbiased version
    seed = N.seed_of(spec, 1995)
    rng = np.random.default_rng(seed)
    half = rng.permutation(n) < n // 2
    Za = np.column_stack([Z, W])[half]
    pi = np.linalg.lstsq(Za, x[half], rcond=None)[0]
    xh = np.column_stack([Z, W])[~half] @ pi
    Xb_ = np.column_stack([xh, W[~half]])
    b_ss = np.linalg.lstsq(Xb_, y[~half], rcond=None)[0]
    lam_u = float(np.linalg.lstsq(np.column_stack([xh, W[~half]]), x[~half], rcond=None)[0][0])
    b_uss = b_ss[0] / lam_u
    # post-lasso IV
    sel = _bcch_select(x, Z, W)
    if sel.any():
        b_pl, V_pl, _ = _tsls(y, np.column_stack([x, W]), np.column_stack([Z[:, sel], W]))
    else:
        b_pl, V_pl = np.full(W.shape[1] + 1, np.nan), np.full((W.shape[1] + 1, W.shape[1] + 1), np.nan)
    B = int(spec.get("boot", 100) or 100)
    ssb = []
    for _ in range(B):
        ix = rng.integers(0, n, n)
        hh = rng.permutation(n) < n // 2
        Zi, Wi, xi, yi = np.column_stack([Z, W])[ix], W[ix], x[ix], y[ix]
        pii = np.linalg.lstsq(Zi[hh], xi[hh], rcond=None)[0]
        xhi = Zi[~hh] @ pii
        bb = np.linalg.lstsq(np.column_stack([xhi, Wi[~hh]]), yi[~hh], rcond=None)[0]
        ll = np.linalg.lstsq(np.column_stack([xhi, Wi[~hh]]), xi[~hh], rcond=None)[0][0]
        ssb.append(bb[0] / ll)
    rows = [_row("OLS (HC1)", ols_b[0], np.sqrt(ols_V[0, 0])), _row("2SLS, base instrument(s) only (HC1)", b_just[0], np.sqrt(V_just[0, 0])),
            _row(f"2SLS, all {K} instruments (HC1)", b_2s[0], np.sqrt(V_2s[0, 0])), _row("LIML, conventional s.e.", b_l[0], se_lconv),
            _row("LIML, Bekker (many-instrument) s.e.", b_l[0], se_bek[0]), _row("Fuller (a = 1), Bekker s.e.", b_f[0], se_f[0]),
            _row("JIVE1 (robust s.e.)", b_j[0], se_j[0]), _row(f"Unbiased split-sample IV (bootstrap s.e., {B} draws)", b_uss, float(np.std(ssb, ddof=1))),
            (_row(f"Post-lasso IV ({int(sel.sum())} instrument(s) selected)", b_pl[0], np.sqrt(V_pl[0, 0])) if sel.any() else
             ["Post-lasso IV: no instrument passes the plug-in penalty", "", None, None, None, "the first stage has no strong sparse signal"])]
    tabs.append(N.stage(4, table(f"Effect of {xn} on {yn}", EST_COLS, rows, f"LIML kappa = {N.num(kap, 5)}; Fuller kappa = kappa - 1/(n - L). Split-sample IV divides by the attenuation factor of the second half (Angrist and Krueger 1995).")))
    # ---------------------------------------------------------------- stage 5
    gap = b_2s[0] - b_l[0]
    olsgap = ols_b[0] - b_l[0]
    diag = [N.vrow("2SLS minus LIML (all instruments)", gap, None, None, N.num(gap, 4),
                   f"2SLS sits {N.pct(gap / olsgap if olsgap else np.nan, 0)} of the way from LIML to OLS: a sign of many-instrument bias." if olsgap and gap * olsgap > 0 else "No pull of 2SLS toward OLS."),
            N.vrow("Bekker s.e. relative to conventional LIML s.e.", float(se_bek[0] / se_lconv), None, None, N.num(se_bek[0] / se_lconv, 3), "Above one: conventional standard errors understate uncertainty with many instruments."),
            N.vrow("LIML minus JIVE1", float(b_l[0] - b_j[0]), None, None, N.num(b_l[0] - b_j[0], 4), "Two many-instrument estimators agree." if abs(b_l[0] - b_j[0]) < se_bek[0] else "They disagree: check heteroskedasticity, which biases LIML with many instruments (Hausman et al. 2012).")]
    tabs.append(N.stage(5, N.vtable("Diagnostics", diag)))
    # ---------------------------------------------------------------- stage 6: estimate against the number of instruments
    path, kk_list = [], []
    order = np.argsort(-np.abs([np.corrcoef(Zw[:, j], xw)[0, 1] if np.std(Zw[:, j]) > 0 else 0 for j in range(K)]))
    for kk in sorted(set([1, 2, 5, 10, 20, 40, K]) & set(range(1, K + 1))):
        Zs = Z[:, order[:kk]]
        b_t, _, _ = _tsls(y, np.column_stack([x, W]), np.column_stack([Zs, W]))
        kp_ = _liml_kappa(y, x, W, Zs)
        b_lk, _, _ = _kclass(y, x, W, Zs, kp_)
        path.append([str(kk), f(b_t[0], 4), f(b_lk[0], 4)])
        kk_list.append((kk, b_t[0], b_lk[0]))
    tabs.append(N.stage(6, table("Estimates as instruments are added (strongest first)", ["Instruments", "2SLS", "LIML"], path,
                                 "2SLS drifts toward OLS as weak instruments are added; LIML should stay put.")))
    charts.append(chart("2SLS and LIML as instruments are added", [str(k_) for k_, _, _ in kk_list], [("2SLS", [b_ for _, b_, _ in kk_list]), ("LIML", [c_ for _, _, c_ in kk_list]),
                                                                                                    ("OLS", [float(ols_b[0])] * len(kk_list))], "number of instruments", f"effect of {xn}"))
    # ---------------------------------------------------------------- stage 7
    ext = [["Reduced form: base instrument on the outcome", f(_ols(y, np.column_stack([Zb, W]))[0][0], 4)], ["First stage: base instrument on the endogenous regressor", f(_ols(x, np.column_stack([Zb, W]))[0][0], 4)],
           ["Instruments selected by lasso", ", ".join(z_ for z_, s_ in zip(zn, sel) if s_) or "none"]]
    tabs.append(N.stage(7, table("Interpretation", ["Quantity", "Value"], ext)))
    # ---------------------------------------------------------------- stage 8
    method = (f"We instrument {xn} with {K} instruments" + (f", {', '.join(zb)} and their interactions with {', '.join(inter)}" if inter else "") + ". Because many weak instruments bias 2SLS toward OLS, "
              "we report LIML and Fuller estimates with the many-instrument standard errors of Bekker (1994) in the form of Hansen, Hausman and Newey (2008), the jackknife IV estimator of Angrist, Imbens and Krueger (1999), "
              "unbiased split-sample IV (Angrist and Krueger 1995) and post-lasso IV with the plug-in penalty of Belloni, Chen, Chernozhukov and Hansen (2012).")
    results = (f"OLS gives {N.num(ols_b[0], 3)}. With the base instrument alone 2SLS gives {N.num(b_just[0], 3)} (s.e. {N.num(np.sqrt(V_just[0, 0]), 3)}); with all {K} instruments 2SLS gives {N.num(b_2s[0], 3)}, "
               f"LIML {N.num(b_l[0], 3)} (Bekker s.e. {N.num(se_bek[0], 3)}) and JIVE1 {N.num(b_j[0], 3)}. The first-stage F with all instruments is {N.num(F_all, 2)}.")
    limits = ("LIML is inconsistent with many instruments under heteroskedasticity; JIVE and the heteroskedasticity-robust many-instrument estimators guard against that. Interacted instruments "
              "assume the exclusion restriction holds in every cell, and lasso selection assumes a sparse first stage.")
    referee = [("Are the instruments weak?", "Stage 2 F statistics and concentration parameter."), ("Is 2SLS biased toward OLS?", "Stage 5 gap and the Stage 6 path."),
               ("Are the standard errors right with many instruments?", "Stage 4 Bekker against conventional."), ("What if only strong instruments are used?", "Stage 4 post-lasso and base-instrument rows."),
               ("Is heteroskedasticity a problem for LIML?", "Stage 5 LIML against JIVE1.")]
    exhibits = [("Table 1", "Instrument strength", "Stage 2"), ("Table 2", "Estimates", "Stage 4"), ("Table 3", "Diagnostics", "Stage 5"), ("Figure 1", "Estimates by number of instruments", "Stage 6 chart")]
    tabs += N.paper_kit(exhibits, method, results, limits, referee)
    tabs += N.reproducibility("many_iv", spec, seed)
    summary = [stat("Observations", n), stat("Instruments", K), stat("OLS", float(ols_b[0]), 4), stat("2SLS (all)", float(b_2s[0]), 4), stat("LIML", float(b_l[0]), 4), stat("First-stage F (all)", F_all, 2)]
    notes = ["Nine stages: design, instrument strength and overidentification, estimator choice, seven estimators, bias diagnostics, estimates by number of instruments, reduced form and selection, paper kit, reproducibility.",
             "References: Bekker (1994), Econometrica 62, 657-681; Angrist, Imbens and Krueger (1999), Journal of Applied Econometrics 14, 57-67; Angrist and Krueger (1995), Journal of Business and Economic Statistics 13, 225-235; "
             "Hansen, Hausman and Newey (2008), Journal of Business and Economic Statistics 26, 398-422; Belloni, Chen, Chernozhukov and Hansen (2012), Econometrica 80, 2369-2429; Fuller (1977), Econometrica 45, 939-953; "
             "Hahn and Hausman (2002), Econometrica 70, 163-189; Hausman, Newey, Woutersen, Chao and Swanson (2012), Quantitative Economics 3, 211-255; Card (1995), in Aspects of Labour Market Behaviour, University of Toronto Press, 201-222."]
    return result("many_iv", f"Many-instrument IV: {xn} on {yn}", n, summary, tabs, charts, notes)
