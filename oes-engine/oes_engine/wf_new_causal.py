"""Ten causal and panel paper workflows: gravity, modern DiD, kink, bunching and treatment-effect designs."""
import numpy as np
import pandas as pd
from scipy import optimize, stats

from .core import OESError, chart, coef_table, f, float_option, int_option, stat, table, test_row, tests_table
from .wf_core import descriptives
from .wf_kit import F, Fit, add_const, boot_se, data, demean, paper, pz, register, robust_table

MODELS = []
CI, PD = "Causal inference", "Panel data"


def _reps(s, default=199):
    return int_option(s, "reps", default, 20, 999, "Bootstrap replications")


# ------------------------------------------------------------------ 1. PPML gravity
def _ppml(y, X, fes, iters=100):
    """Poisson pseudo-maximum likelihood with high-dimensional fixed effects by iteratively reweighted least squares."""
    mu = (y + y.mean()) / 2
    eta = np.log(mu)
    b = np.zeros(X.shape[1])
    dev0 = np.inf
    for _ in range(iters):
        z = eta + (y - mu) / mu
        Xt = demean(X, fes, w=mu, tol=1e-9)
        zt = demean(z, fes, w=mu, tol=1e-9)
        r = np.sqrt(mu)
        b = np.linalg.lstsq(Xt * r[:, None], zt * r, rcond=None)[0]
        eta = z - (zt - Xt @ b)
        mu = np.exp(np.clip(eta, -30, 30))
        dev = 2 * float(np.sum(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu)))
        if abs(dev - dev0) < 1e-9 * (abs(dev) + 0.1):
            break
        dev0 = dev
    else:
        raise OESError("PPML did not converge; check for regressors that predict zero trade perfectly.")
    return b, Xt, mu, dev


def _ppml_fit(d, y, xs, fes, cluster):
    X = d[xs].to_numpy(float)
    b, Xt, mu, dev = _ppml(d[y].to_numpy(float), X, [d[c].to_numpy() for c in fes])
    bread = np.linalg.pinv(Xt.T @ (Xt * mu[:, None]))
    s = Xt * (d[y].to_numpy(float) - mu)[:, None]
    codes = pd.factorize(d[cluster])[0]
    g = np.zeros((codes.max() + 1, len(xs)))
    np.add.at(g, codes, s)
    V = bread @ (g.T @ g) @ bread * len(g) / (len(g) - 1)
    return b, np.sqrt(np.diag(V)), V, Xt, mu, dev


@register(MODELS, "ppml_gravity", PD, "PPML gravity with high-dimensional fixed effects",
          [F("y", "Trade flow (levels, zeros allowed)"), F("x", "Gravity variables", "cols"), F("exporter", "Exporter"),
           F("importer", "Importer"), F("time", "Year")])
def ppml_gravity(df, s):
    d = data(df, s, ["y", "x"], keep=("exporter", "importer", "time"))
    y, xs = s["y"], list(s["x"])
    if (d[y] < 0).any():
        raise OESError("Trade flows cannot be negative.")
    ex, im, t = s["exporter"], s["importer"], s["time"]
    d["_xt"] = d[ex].astype(str) + "|" + d[t].astype(str)
    d["_mt"] = d[im].astype(str) + "|" + d[t].astype(str)
    d["_pair"] = d[ex].astype(str) + "|" + d[im].astype(str)
    fes = ["_xt", "_mt"]
    for c in (ex, im, "_pair", "_xt", "_mt"):
        pos = d.groupby(c)[y].transform("sum") > 0
        if c != "_pair":
            d = d[pos].reset_index(drop=True)
    b, se, V, Xt, mu, dev = _ppml_fit(d, y, xs, fes, "_pair")
    pre = [descriptives(d, [y] + xs),
           table("Zero trade flows", ["Item", "Value"], [["Observations", len(d)], ["Share of zero flows", f((d[y] == 0).mean(), 4)],
                 ["Country pairs", d["_pair"].nunique()], ["Years", d[t].nunique()]],
                 "Zeros are kept: dropping them, as log-linear OLS must, changes the estimand (Santos Silva and Tenreyro 2006).")]
    pos = d[y] > 0
    lt = demean(np.column_stack([np.log(d.loc[pos, y]), d.loc[pos, xs]]), [d.loc[pos, c].to_numpy() for c in fes])
    ols = Fit(lt[:, 0], lt[:, 1:], cluster=d.loc[pos, "_pair"])
    spec = coef_table(xs, ols.b, ols.se, "Log-linear OLS on positive flows (benchmark)", dist="z",
                      note="Same fixed effects. Biased when the error variance depends on the regressors.")
    est = coef_table(xs, b, se, "PPML with exporter-year and importer-year fixed effects", dist="z",
                     note="Standard errors clustered by directed country pair. A coefficient on a dummy implies 100*(exp(b)-1) percent more trade.")
    yv = d[y].to_numpy(float)
    eta = np.log(mu)
    R = add_const(Xt, demean(eta ** 2, [d[c].to_numpy() for c in fes], w=mu))[:, 1:]
    wr = (yv - mu) / mu
    reset = Fit(wr, R, w=mu, cluster=d["_pair"])
    park = Fit(np.log(np.maximum((yv[pos] - mu[pos]) ** 2, 1e-12)), add_const(np.log(mu[pos])), cluster=d.loc[pos, "_pair"])
    diag = tests_table([test_row("RESET (added squared linear index)", reset.b[-1] / reset.se[-1], pz(reset.b[-1], reset.se[-1]), "H0: the conditional mean is correctly specified"),
                        test_row("Park test: variance elasticity equals 1", (park.b[1] - 1) / park.se[1], pz(park.b[1] - 1, park.se[1]),
                                 f"slope {park.b[1]:.3f}; near 1 favours PPML, near 2 favours Gamma PML")], "Specification tests")
    k = 0

    def fit_with(fe, frame=d):
        def go():
            r = _ppml_fit(frame, y, xs, fe, "_pair")
            return r[0][k], r[1][k]
        return go

    yrs = sorted(d[t].unique())
    rob = [("Baseline", lambda: (b[k], se[k])), ("Exporter, importer and year effects", fit_with([ex, im, t])),
           ("With pair effects (time-varying variables only)", fit_with(["_xt", "_mt", "_pair"])),
           ("Positive flows only", fit_with(fes, d[pos].reset_index(drop=True))),
           ("Drop the largest 1% of flows", fit_with(fes, d[d[y] <= d[y].quantile(0.99)].reset_index(drop=True))),
           ("First half of the years", fit_with(fes, d[d[t] <= yrs[len(yrs) // 2 - 1]].reset_index(drop=True)))]
    rb = robust_table(rob)
    rb["note"] = f"Coefficient on {xs[0]}."
    return paper("ppml_gravity", "PPML gravity", len(d), [stat(f"{xs[0]} (PPML)", b[0]), stat("Std. error", se[0]), stat("Zero share", (d[y] == 0).mean())],
                 pre, spec, est, diag, rb)


# ------------------------------------------------------------------ staggered-adoption helpers
def _panel(df, s, extra=()):
    d = data(df, s, ["y"] + list(extra), keep=("unit", "time"))
    u, t = s["unit"], s["time"]
    if d.duplicated([u, t]).any():
        raise OESError("Each unit must appear once per period.")
    d["_u"] = pd.factorize(d[u])[0]
    tv = sorted(d[t].unique())
    d["_t"] = d[t].map({v: i for i, v in enumerate(tv)}).astype(int)
    return d, tv


def _adoption(d, D):
    """First treated period of each unit (inf for never treated); treatment must be an absorbing 0/1 dummy."""
    v = d[D].to_numpy()
    if not np.isin(v, [0, 1]).all():
        raise OESError("The treatment must be a 0/1 dummy.")
    first = d[d[D] == 1].groupby("_u")["_t"].min()
    g = d["_u"].map(first).fillna(np.inf).to_numpy(float)
    if np.any((d["_t"].to_numpy() >= g) & (v == 0)):
        raise OESError("Treatment switches off for some units. Use the switching-treatment DiD instead.")
    return g


def _twfe(d, y, cols, mask=None):
    z = d if mask is None else d[mask]
    M = demean(z[[y] + cols].to_numpy(float), [z["_u"].to_numpy(), z["_t"].to_numpy()])
    return Fit(M[:, 0], M[:, 1:], cluster=z["_u"], absorbed=z["_t"].nunique())


# ------------------------------------------------------------------ 2. imputation DiD
def _impute(y, u, t, rel, H):
    """Borusyak-Jaravel-Spiess: fit unit and period effects on untreated observations, average y minus the fit."""
    u = pd.factorize(u)[0]
    t = pd.factorize(t, sort=True)[0]
    un = ~(rel >= 0)
    nu, nt = u.max() + 1, t.max() + 1
    a, b = np.zeros(nu), np.zeros(nt)
    cu, ct = np.bincount(u[un], minlength=nu), np.bincount(t[un], minlength=nt)
    for _ in range(5000):
        a_new = np.bincount(u[un], y[un] - b[t[un]], minlength=nu) / np.maximum(cu, 1)
        b_new = np.bincount(t[un], y[un] - a_new[u[un]], minlength=nt) / np.maximum(ct, 1)
        done = max(np.abs(a_new - a).max(), np.abs(b_new - b).max()) < 1e-10
        a, b = a_new, b_new
        if done:
            break
    ok = (cu[u] > 0) & (ct[t] > 0)
    tau = np.where((rel >= 0) & ok, y - a[u] - b[t], np.nan)
    if np.isfinite(tau).sum() == 0:
        raise OESError("No treated observation can be imputed: every unit needs untreated periods and every period untreated units.")
    out = [np.nanmean(tau)]
    for h in range(H + 1):
        m = (rel == h) & np.isfinite(tau)
        out.append(tau[m].mean() if m.any() else np.nan)
    return np.array(out)


@register(MODELS, "did_imputation", CI, "Imputation difference-in-differences (Borusyak-Jaravel-Spiess)",
          [F("y", "Outcome"), F("treat", "Treatment dummy (absorbing)"), F("unit", "Unit"), F("time", "Period"),
           F("horizon", "Event horizon", "num", 4), F("reps", "Bootstrap replications", "num", 199)])
def did_imputation(df, s):
    d, tv = _panel(df, s, ["treat"])
    y = d[s["y"]].to_numpy(float)
    g = _adoption(d, s["treat"])
    rel = d["_t"].to_numpy(float) - g
    H, reps = int_option(s, "horizon", 4, 0, 30, "Horizon"), _reps(s)
    u, t = d["_u"].to_numpy(), d["_t"].to_numpy()
    est = _impute(y, u, t, rel, H)
    se, _ = boot_se(lambda i: _cluster_call(i, d, lambda z, ui: _impute(z[0], ui, z[1], z[2], H), [y, t, rel]), len(d), reps, cluster=u)
    cohorts = pd.Series(g[~d["_u"].duplicated().to_numpy()]).replace(np.inf, -1).value_counts().sort_index()
    pre = [descriptives(d, [s["y"], s["treat"]]),
           table("Adoption cohorts", ["First treated period", "Units"], [["never" if k < 0 else str(tv[int(k)]), int(v)] for k, v in cohorts.items()])]
    d["_D"] = d[s["treat"]].astype(float)
    tw = _twfe(d, s["y"], ["_D"])
    spec = coef_table(["Treated"], tw.b, tw.se, "Two-way fixed-effects benchmark", dist="z",
                      note="With staggered adoption TWFE uses already-treated units as controls and can weight effects negatively.")
    labels = ["ATT (all treated observations)"] + [f"Effect {h} periods after adoption" for h in range(H + 1)]
    ok = np.isfinite(est)
    main = coef_table([l for l, k in zip(labels, ok) if k], est[ok], se[ok], "Imputation estimates", dist="z",
                      note=f"Unit and period effects come from untreated observations only. Unit bootstrap, {reps} replications.")
    leads = [k for k in range(2, 6) if (rel == -k).any()]
    cols = []
    for k in leads:
        d[f"_L{k}"] = (rel == -k).astype(float)
        cols.append(f"_L{k}")
    un = ~(rel >= 0)
    diag = []
    if cols:
        pt = _twfe(d, s["y"], cols, un)
        W, p = pt.wald(range(len(cols)))
        diag = [coef_table([f"{int(c[2:])} periods before" for c in cols], pt.b, pt.se, "Pre-trend coefficients (untreated observations only)", dist="z"),
                tests_table([test_row("Joint test of no pre-trends", W, p, f"chi2({len(cols)}); H0: parallel trends before adoption")])]
    else:
        diag = [table("Pre-trend test", ["Note"], [["Not available: fewer than two pre-treatment periods."]])]
    nev = ~np.isfinite(g)

    def sub(mask, shift=0):
        def go():
            r = rel[mask] + shift
            e = _impute(y[mask], u[mask], t[mask], r, 0)[0]
            sd, _ = boot_se(lambda i: _cluster_call(i, d[mask], lambda z, ui: _impute(z[0], ui, z[1], z[2], 0), [y[mask], t[mask], r]),
                            int(mask.sum()), min(reps, 99), cluster=u[mask])
            return e, sd[0]
        return go

    rob = [("Baseline imputation ATT", lambda: (est[0], se[0])), ("TWFE coefficient", lambda: (tw.b[0], tw.se[0])),
           ("Allow one period of anticipation", sub(np.ones(len(d), bool), shift=1)),
           ("Never-treated controls only", sub(nev | (rel >= 0) | (rel < 0))) if not nev.any() else ("Without never-treated units", sub(~nev)),
           ("Placebo: pretend adoption two periods early", sub(~(rel >= 0), shift=2))]
    k = np.arange(H + 1)[ok[1:]]
    ch = [chart("Effects by event time", [int(v) for v in k], [("Imputation", est[1:][ok[1:]])], "Periods since adoption", "Effect",
                band=(est[1:][ok[1:]] - 1.96 * se[1:][ok[1:]], est[1:][ok[1:]] + 1.96 * se[1:][ok[1:]]))]
    return paper("did_imputation", "Imputation difference-in-differences", len(d), [stat("ATT", est[0]), stat("Std. error", se[0]), stat("Treated units", int(len(set(u[np.isfinite(g)]))))],
                 pre, spec, main, diag, robust_table(rob), ch)


def _cluster_call(i, d, fn, arrays):
    """Apply fn to a unit-bootstrap sample, giving every drawn copy of a unit its own identifier."""
    size = d.groupby("_u").size()
    uu = d["_u"].to_numpy()
    base = uu[i]
    pos = d.groupby("_u").cumcount().to_numpy()[i]
    new = np.cumsum(pos == 0) - 1
    return fn([a[i] for a in arrays], new)


# ------------------------------------------------------------------ 3. continuous-treatment DiD
def _spline(x, knots):
    return np.column_stack([x, x ** 2] + [np.maximum(x - k, 0) ** 2 for k in knots])


@register(MODELS, "did_continuous", CI, "Difference-in-differences with a continuous treatment (dose response)",
          [F("y", "Outcome"), F("dose", "Dose (0 for untreated units)"), F("post", "Post-period dummy"), F("unit", "Unit"), F("time", "Period"),
           F("reps", "Bootstrap replications", "num", 199)])
def did_continuous(df, s):
    d, tv = _panel(df, s, ["dose", "post"])
    reps = _reps(s)
    y, D, P = s["y"], s["dose"], s["post"]
    if d.groupby("_u")[D].nunique().max() > 1:
        d[D] = d.groupby("_u")[D].transform("max")
    if not np.isin(d[P], [0, 1]).all() or d[P].nunique() < 2:
        raise OESError("The post dummy must be 0/1 and take both values.")

    def collapse(z):
        m = z.groupby(["_u", P])[y].mean().unstack()
        w = pd.DataFrame({"dy": m[1] - m[0], "dose": z.groupby("_u")[D].first()}).dropna()
        return w["dy"].to_numpy(), w["dose"].to_numpy()

    dy, dose = collapse(d)
    zero, pos = dose == 0, dose > 0
    if zero.sum() < 5 or pos.sum() < 20:
        raise OESError("This design needs untreated units (dose 0) and at least 20 treated units.")
    q = np.unique(np.quantile(dose[pos], [0.1, 0.25, 0.5, 0.75, 0.9]))
    knots = np.quantile(dose[pos], [1 / 3, 2 / 3])

    def curve(dy, dose, kn=knots):
        z, p = dose == 0, dose > 0
        base = dy[z].mean()
        X = add_const(_spline(dose[p], kn))
        b = np.linalg.lstsq(X, dy[p] - base, rcond=None)[0]
        att = add_const(_spline(q, kn)) @ b
        h = 1e-4
        acr = (add_const(_spline(q + h, kn)) - add_const(_spline(q - h, kn))) @ b / (2 * h)
        return np.concatenate([[dy[p].mean() - base, (dy[p].mean() - base) / dose[p].mean()], att, acr])

    est = curve(dy, dose)
    se, _ = boot_se(lambda i: curve(dy[i], dose[i]), len(dy), reps)
    n = len(q)
    pre = [descriptives(d, [y, D]), table("Units by dose group", ["Group", "Units", "Mean dose", "Mean change in outcome"],
                                          [["Untreated", int(zero.sum()), 0.0, f(dy[zero].mean(), 4)], ["Treated", int(pos.sum()), f(dose[pos].mean(), 4), f(dy[pos].mean(), 4)]])]
    d["_DP"] = d[D] * d[P]
    tw = _twfe(d, y, ["_DP"])
    spec = coef_table(["Dose x post"], tw.b, tw.se, "Linear TWFE benchmark", dist="z",
                      note="TWFE mixes level effects and causal responses with weights that can be hard to interpret under a continuous dose (Callaway, Goodman-Bacon and Sant'Anna).")
    names = ["ATT of being treated", "ATT per unit of dose"]
    main = [coef_table(names, est[:2], se[:2], "Overall effects", dist="z"),
            coef_table([f"dose = {v:.3g}" for v in q], est[2:2 + n], se[2:2 + n], "Level effect ATT(d) at dose quantiles", dist="z",
                       note="Quadratic spline in dose with two knots, relative to the mean change of untreated units."),
            coef_table([f"dose = {v:.3g}" for v in q], est[2 + n:], se[2 + n:], "Causal response: slope of ATT(d)", dist="z",
                       note="Reading slopes as causal responses needs strong parallel trends: no selection into dose on the gains.")]
    pre_d = d[d[P] == 0]
    cut = sorted(pre_d["_t"].unique())
    diag = []
    if len(cut) >= 2:
        d2 = pre_d.copy()
        d2["_Dt"] = d2[D] * d2["_t"]
        pt = _twfe(d2, y, ["_Dt"])
        diag = tests_table([test_row("Pre-period trend differs by dose", pt.b[0] / pt.se[0], pz(pt.b[0], pt.se[0]), "H0: no dose-specific linear trend before treatment")])
    else:
        diag = table("Pre-trend test", ["Note"], [["Needs at least two pre-treatment periods."]])

    def alt(mask=None, kn=knots):
        def go():
            a, b = (dy, dose) if mask is None else (dy[mask], dose[mask])
            e = curve(a, b, kn)[1]
            sd, _ = boot_se(lambda i: curve(a[i], b[i], kn), len(a), min(reps, 99))
            return e, sd[1]
        return go

    rob = [("Baseline ATT per unit of dose", lambda: (est[1], se[1])), ("Linear TWFE", lambda: (tw.b[0], tw.se[0])),
           ("One knot at the median", alt(kn=[np.median(dose[pos])])), ("Drop the top 5% of doses", alt(dose <= np.quantile(dose[pos], 0.95))),
           ("Drop the bottom 5% of positive doses", alt((dose == 0) | (dose >= np.quantile(dose[pos], 0.05))))]
    ch = [chart("Dose response ATT(d)", [float(v) for v in q], [("ATT(d)", est[2:2 + n])], "Dose", "Effect", band=(est[2:2 + n] - 1.96 * se[2:2 + n], est[2:2 + n] + 1.96 * se[2:2 + n]))]
    return paper("did_continuous", "Continuous-treatment difference-in-differences", len(d), [stat("ATT per unit of dose", est[1]), stat("Std. error", se[1])],
                 pre, spec, main, diag, robust_table(rob), ch)


# ------------------------------------------------------------------ 4. switching-treatment DiD
def _switch(Y, D, lag=0):
    """de Chaisemartin and D'Haultfoeuille DID_M from unit x period matrices; lag>0 gives the placebo."""
    num, n = 0.0, 0
    for t in range(1 + lag, Y.shape[1]):
        a, b = D[:, t - 1], D[:, t]
        hist = np.ones(len(a), bool)
        for k in range(1, lag + 1):
            hist &= D[:, t - 1 - k] == a
        dy = Y[:, t - lag] - Y[:, t - 1 - lag]
        ok = np.isfinite(dy) & hist
        for sign, frm in ((1, 0), (-1, 1)):
            sw = ok & (a == frm) & (b == 1 - frm)
            st = ok & (a == frm) & (b == frm)
            if sw.any() and st.any():
                num += sign * (dy[sw].mean() - dy[st].mean()) * sw.sum()
                n += sw.sum()
    if n == 0:
        raise OESError("No period has both switchers and stable controls.")
    return num / n


@register(MODELS, "did_switching", CI, "Difference-in-differences with treatment switching on and off (de Chaisemartin-D'Haultfoeuille)",
          [F("y", "Outcome"), F("treat", "Treatment dummy"), F("unit", "Unit"), F("time", "Period"), F("reps", "Bootstrap replications", "num", 199)])
def did_switching(df, s):
    d, tv = _panel(df, s, ["treat"])
    y, D = s["y"], s["treat"]
    if not np.isin(d[D], [0, 1]).all():
        raise OESError("The treatment must be a 0/1 dummy.")
    Y = d.pivot(index="_u", columns="_t", values=y).to_numpy(float)
    Dm = d.pivot(index="_u", columns="_t", values=D).to_numpy(float)
    reps = _reps(s)
    est = _switch(Y, Dm)
    se = boot_se(lambda i: _switch(Y[i], Dm[i]), len(Y), reps)[0][0]
    flows = []
    for t in range(1, Y.shape[1]):
        a, b = Dm[:, t - 1], Dm[:, t]
        flows.append([str(tv[t]), int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())])
    pre = [descriptives(d, [y, D]), table("Switching by period", ["Period", "Joiners", "Leavers", "Stay untreated", "Stay treated"], flows)]
    tw = _twfe(d, y, [D])
    res = demean(d[D].to_numpy(float), [d["_u"].to_numpy(), d["_t"].to_numpy()])
    w = res[d[D] == 1]
    spec = [coef_table([D], tw.b, tw.se, "Two-way fixed-effects benchmark", dist="z"),
            table("TWFE weights on treated observations", ["Item", "Value"], [["Treated observations", int(len(w))], ["With negative weight", int((w < 0).sum())],
                  ["Sum of negative weights", f(w[w < 0].sum() / w.sum(), 4)]], "Negative weights mean TWFE can have the wrong sign under heterogeneous effects.")]
    main = coef_table(["DID_M"], [est], [se], "Effect of switching, at the period of the switch", dist="z",
                      note=f"Switchers are compared with units whose treatment stayed at the same level. Unit bootstrap, {reps} replications.")

    def placebo(lag):
        e = _switch(Y, Dm, lag)
        return e, boot_se(lambda i: _switch(Y[i], Dm[i], lag), len(Y), min(reps, 99))[0][0]

    rows = []
    for lag in (1, 2):
        try:
            e, sd = placebo(lag)
            rows.append(test_row(f"Placebo {lag} period(s) before the switch", e / sd, pz(e, sd), f"estimate {e:.4f}; H0: parallel trends"))
        except OESError as err:
            rows.append([f"Placebo {lag}", None, None, str(err)])

    def sub(Yv, Dv):
        return lambda: (_switch(Yv, Dv), boot_se(lambda i: _switch(Yv[i], Dv[i]), len(Yv), min(reps, 99))[0][0])

    T = Y.shape[1]
    keep_join = np.where((Dm == np.maximum.accumulate(Dm, axis=1)).all(1))[0]
    rob = [("Baseline DID_M", lambda: (est, se)), ("TWFE", lambda: (tw.b[0], tw.se[0])), ("Without leavers (absorbing units only)", sub(Y[keep_join], Dm[keep_join])),
           ("First half of periods", sub(Y[:, :T // 2 + 1], Dm[:, :T // 2 + 1])), ("Second half of periods", sub(Y[:, T // 2:], Dm[:, T // 2:]))]
    return paper("did_switching", "Switching-treatment difference-in-differences", len(d), [stat("DID_M", est), stat("Std. error", se), stat("TWFE", tw.b[0])],
                 pre, spec, main, tests_table(rows, "Placebo tests"), robust_table(rob))


# ------------------------------------------------------------------ 5. regression kink design
def _local(y, x, h, order=2, side=1, kernel=True):
    m = (x >= 0 if side > 0 else x < 0) & (np.abs(x) <= h)
    if m.sum() < order + 8:
        raise OESError("Too few observations inside the bandwidth on one side of the cutoff.")
    X = np.column_stack([x[m] ** p for p in range(order + 1)])
    fit = Fit(y[m], X, w=np.maximum(1 - np.abs(x[m]) / h, 1e-6) if kernel else None)
    return fit


def _rk(y, b, x, h, order=2):
    r, l = _local(y, x, h, order, 1), _local(y, x, h, order, -1)
    kink = r.b[1] - l.b[1]
    se = np.hypot(r.se[1], l.se[1])
    if b is None:
        return kink, se
    br, bl = _local(b, x, h, order, 1), _local(b, x, h, order, -1)
    den = br.b[1] - bl.b[1]
    if abs(den) < 1e-8:
        raise OESError("The policy variable has no kink at the cutoff.")
    est = kink / den
    u = y - est * b
    rr, rl = _local(u, x, h, order, 1), _local(u, x, h, order, -1)
    return est, np.hypot(rr.se[1], rl.se[1]) / abs(den)


@register(MODELS, "rkd", CI, "Regression kink design",
          [F("y", "Outcome"), F("running", "Running variable"), F("policy", "Policy variable with the kink", required=False),
           F("cutoff", "Kink point", "num", 0), F("bandwidth", "Bandwidth (blank = automatic)", "num")])
def rkd(df, s):
    keys = ["y", "running"] + (["policy"] if s.get("policy") else [])
    d = data(df, s, keys, min_n=200)
    c = float_option(s, "cutoff", 0.0, "Kink point")
    y, x = d[s["y"]].to_numpy(float), d[s["running"]].to_numpy(float) - c
    b = d[s["policy"]].to_numpy(float) if s.get("policy") else None
    h = float_option(s, "bandwidth", None, "Bandwidth") or float(min(3.2 * np.std(x) * len(x) ** (-1 / 9), np.abs(x).max()))
    est, se = _rk(y, b, x, h)
    pre = [descriptives(d, [s["y"], s["running"]] + ([s["policy"]] if b is not None else []))]
    edges = np.linspace(-h, h, 21)
    mid = (edges[:-1] + edges[1:]) / 2
    means = [y[(x >= a) & (x < z)].mean() if ((x >= a) & (x < z)).any() else np.nan for a, z in zip(edges[:-1], edges[1:])]
    cnt = np.histogram(x, edges)[0].astype(float)
    dens = Fit(cnt, np.column_stack([np.ones(20), mid, np.maximum(mid, 0), mid ** 2]))
    spec = table("Design and bandwidth", ["Item", "Value"], [["Kink point", c], ["Bandwidth", f(h, 4)], ["Observations inside, below", int(((x < 0) & (x >= -h)).sum())],
                 ["Observations inside, above", int(((x >= 0) & (x <= h)).sum())]], "Local quadratic regression with a triangular kernel.")
    rows = [["Kink in outcome slope", f(_rk(y, None, x, h)[0], 4), f(_rk(y, None, x, h)[1], 4)]]
    if b is not None:
        bk = _rk(b, None, x, h)
        rows += [["Kink in policy slope (first stage)", f(bk[0], 4), f(bk[1], 4)]]
    rows += [["Regression kink estimate" if b is not None else "Reduced-form kink", f(est, 4), f(se, 4)]]
    main = table("Kink estimates", ["Quantity", "Estimate", "Std. err."], rows,
                 (f"p-value of the headline estimate: {pz(est, se):.4f}. " ) + ("The ratio identifies the marginal effect of the policy variable." if b is not None else "Without a policy variable this is the change in slope only."))
    checks = [test_row("Density slope changes at the kink", dens.b[2] / dens.se[2], pz(dens.b[2], dens.se[2]), "binned counts; H0: no manipulation of the running variable"),
              test_row("Density jumps at the kink (heaping)", (cnt[10] - cnt[9]) / np.sqrt(cnt[10] + cnt[9] + 1e-9), pz(cnt[10] - cnt[9], np.sqrt(cnt[10] + cnt[9])), "adjacent bins")]
    r, l = _local(y, x, h, 2, 1), _local(y, x, h, 2, -1)
    jump = r.b[0] - l.b[0]
    checks.append(test_row("Level jump in the outcome at the kink", jump / np.hypot(r.se[0], l.se[0]), pz(jump, np.hypot(r.se[0], l.se[0])), "H0: the outcome is continuous"))

    def v(hh=h, order=2, shift=0.0, mask=None):
        def go():
            m = np.ones(len(x), bool) if mask is None else mask
            return _rk(y[m], None if b is None else b[m], x[m] - shift, hh, order)
        return go

    rob = [("Baseline", v()), ("Half the bandwidth", v(h / 2)), ("1.5 times the bandwidth", v(1.5 * h)), ("Local linear", v(order=1)),
           ("Donut: drop the closest 2%", v(mask=np.abs(x) > np.quantile(np.abs(x), 0.02))),
           ("Placebo reduced-form kink below", lambda: _rk(y[x < 0], None, x[x < 0] + h / 2, h / 2)),
           ("Placebo reduced-form kink above", lambda: _rk(y[x >= 0], None, x[x >= 0] - h / 2, h / 2))]
    ch = [chart("Binned means around the kink", [float(m + c) for m in mid], [("Outcome", means)], s["running"], s["y"], kind="line")]
    return paper("rkd", "Regression kink design", len(d), [stat("Estimate", est), stat("Std. error", se), stat("Bandwidth", h)],
                 pre, spec, main, tests_table(checks, "Validity tests"), robust_table(rob), ch)


# ------------------------------------------------------------------ 6. bunching
def _bunch(z, kink, width, lo, hi, order, excl=None, iterate=True):
    """Chetty et al. (2011): polynomial counterfactual density outside the excluded window."""
    bins = np.arange(-40, 41)
    pos = np.round((z - kink) / width).astype(int)
    cnt = np.array([(pos == k).sum() for k in bins], float)
    if excl is not None:
        cnt = excl
    inw = (bins >= -lo) & (bins <= hi)
    above = bins > hi
    x = bins / 40.0
    P = np.column_stack([x ** p for p in range(order + 1)])
    D = np.column_stack([(bins == k).astype(float) for k in bins[inw]])
    scale = np.ones(len(bins))
    B = 0.0
    for _ in range(100):
        beta = np.linalg.lstsq(np.column_stack([P, D]), cnt * scale, rcond=None)[0]
        cf = P @ beta[:order + 1]
        Bn = float((cnt[inw] - cf[inw]).sum())
        if not iterate:
            B = Bn
            break
        new = np.where(above, 1 + max(Bn, 0) / max(cnt[above].sum(), 1), 1.0)
        done = abs(Bn - B) < 1e-6
        B, scale = Bn, new
        if done:
            break
    h0 = float(cf[inw].mean())
    if h0 <= 0:
        raise OESError("The counterfactual density at the kink is not positive; change the window or polynomial order.")
    return B, B / h0, bins, cnt, cf


@register(MODELS, "bunching", CI, "Bunching estimator at a kink",
          [F("z", "Taxable income or other running variable"), F("kink", "Kink point", "num", 0), F("binwidth", "Bin width", "num", 1),
           F("window", "Excluded bins on each side", "num", 3), F("order", "Polynomial order", "num", 7),
           F("t0", "Marginal tax rate below the kink", "num", 0.2), F("t1", "Marginal tax rate above the kink", "num", 0.3), F("reps", "Bootstrap replications", "num", 199)])
def bunching(df, s):
    d = data(df, s, ["z"], min_n=500)
    z = d[s["z"]].to_numpy(float)
    kink, width = float_option(s, "kink", 0.0, "Kink"), float_option(s, "binwidth", 1.0, "Bin width")
    W, order = int_option(s, "window", 3, 0, 15, "Window"), int_option(s, "order", 7, 1, 9, "Polynomial order")
    t0, t1 = float_option(s, "t0", 0.2, "Rate below"), float_option(s, "t1", 0.3, "Rate above")
    if not (width > 0 and kink > 0 and 0 <= t0 < t1 < 1):
        raise OESError("Need a positive kink and bin width, and rates with 0 <= t0 < t1 < 1.")
    reps = _reps(s)

    def calc(z, W=W, order=order, width=width, kink=kink, iterate=True):
        B, bm, *_ = _bunch(z, kink, width, W, W, order, iterate=iterate)
        dz = bm * width
        e = dz / kink / np.log((1 - t0) / (1 - t1))
        return np.array([B, bm, e])

    est = calc(z)
    se = boot_se(lambda i: calc(z[i]), len(z), reps)[0]
    B, bm, bins, cnt, cf = _bunch(z, kink, width, W, W, order)
    pre = [descriptives(d, [s["z"]]), table("Sample near the kink", ["Item", "Value"], [["Observations within 40 bins", int(cnt.sum())],
           ["Share inside the excluded window", f(cnt[np.abs(bins) <= W].sum() / max(cnt.sum(), 1), 4)]])]
    aic = []
    out = np.abs(bins) > W
    for p in range(1, 10):
        X = np.column_stack([(bins[out] / 40.0) ** k for k in range(p + 1)])
        e = cnt[out] - X @ np.linalg.lstsq(X, cnt[out], rcond=None)[0]
        aic.append([p, f(out.sum() * np.log(e @ e / out.sum()) + 2 * (p + 1), 3)])
    spec = table("Polynomial order: AIC outside the window", ["Order", "AIC"], aic, f"Used: order {order}.")
    main = coef_table(["Excess mass (observations)", "Normalised excess mass b", "Elasticity of taxable income"], est, se, "Bunching estimates", dist="z",
                      note=f"Elasticity uses the kink formula with net-of-tax rates {1 - t0:g} and {1 - t1:g}. It abstracts from optimization frictions.")
    res = (cnt - cf)[out]
    X2 = float(np.sum(res ** 2 / np.maximum(cf[out], 1)))
    df_ = int(out.sum() - order - 1)
    pl = []
    for off in (-20, 20):
        try:
            Bp, bp, *_ = _bunch(z, kink + off * width, width, W, W, order, iterate=False)
            sd = boot_se(lambda i: _bunch(z[i], kink + off * width, width, W, W, order, iterate=False)[1], len(z), min(reps, 99))[0][0]
            pl.append(test_row(f"Placebo bunching {off:+d} bins from the kink", bp / sd, pz(bp, sd), f"b = {bp:.3f}; H0: no excess mass"))
        except OESError as err:
            pl.append([f"Placebo {off:+d}", None, None, str(err)])
    diag = tests_table([test_row("Fit of the counterfactual outside the window", X2, float(stats.chi2.sf(X2, df_)), f"Pearson chi2({df_})")] + pl, "Diagnostics")

    def v(**kw):
        def go():
            e = calc(z, **kw)[1]
            sd = boot_se(lambda i: calc(z[i], **kw), len(z), min(reps, 99))[0][1]
            return e, sd
        return go

    rob = [("Baseline b", lambda: (est[1], se[1])), ("Order minus 2", v(order=max(order - 2, 1))), ("Order plus 2", v(order=min(order + 2, 9))),
           ("Window one bin narrower", v(W=max(W - 1, 0))), ("Window two bins wider", v(W=W + 2)), ("Bins 50% wider", v(width=width * 1.5)),
           ("Without the integration constraint", v(iterate=False))]
    ch = [chart("Observed and counterfactual density", [float(kink + k * width) for k in bins], [("Observed", cnt), ("Counterfactual", cf)], s["z"], "Count")]
    return paper("bunching", "Bunching at a kink", len(d), [stat("Excess mass b", est[1]), stat("Elasticity", est[2]), stat("Std. error", se[2])],
                 pre, spec, main, diag, robust_table(rob), ch)


# ------------------------------------------------------------------ 7. stacked DiD
def _stack(d, y, g, pre_k, post_k, not_yet=True):
    frames = []
    tt = d["_t"].to_numpy()
    T = tt.max() + 1
    for c in sorted(set(g[np.isfinite(g)])):
        if c - pre_k < 0 or c + post_k >= T:
            continue
        inwin = (tt >= c - pre_k) & (tt <= c + post_k)
        ctrl = (g > c + post_k) if not_yet else ~np.isfinite(g)
        m = inwin & ((g == c) | ctrl)
        z = d.loc[m, ["_u", "_t", y]].copy()
        z["_g"] = int(c)
        z["_treat"] = (g[m] == c).astype(float)
        z["_k"] = (z["_t"] - c).astype(int)
        if z["_treat"].nunique() == 2:
            frames.append(z)
    if not frames:
        raise OESError("No cohort has the full event window and clean controls; shorten the window.")
    return pd.concat(frames, ignore_index=True)


def _stack_fit(z, y, cols):
    a = z["_u"].astype(str) + "_" + z["_g"].astype(str)
    b = z["_t"].astype(str) + "_" + z["_g"].astype(str)
    M = demean(z[[y] + cols].to_numpy(float), [a.to_numpy(), b.to_numpy()])
    return Fit(M[:, 0], M[:, 1:], cluster=z["_u"], absorbed=b.nunique())


@register(MODELS, "did_stacked", CI, "Stacked event-study difference-in-differences",
          [F("y", "Outcome"), F("treat", "Treatment dummy (absorbing)"), F("unit", "Unit"), F("time", "Period"),
           F("pre", "Periods before", "num", 3), F("post", "Periods after", "num", 3)])
def did_stacked(df, s):
    d, tv = _panel(df, s, ["treat"])
    y = s["y"]
    g = _adoption(d, s["treat"])
    K, L = int_option(s, "pre", 3, 2, 20, "Periods before"), int_option(s, "post", 3, 0, 20, "Periods after")
    z = _stack(d, y, g, K, L)

    def pooled(z):
        z = z.copy()
        z["_DP"] = z["_treat"] * (z["_k"] >= 0)
        r = _stack_fit(z, y, ["_DP"])
        return r.b[0], r.se[0]

    ks = [k for k in range(-K, L + 1) if k != -1]
    for k in ks:
        z[f"_k{k}"] = z["_treat"] * (z["_k"] == k)
    ev = _stack_fit(z, y, [f"_k{k}" for k in ks])
    att, se = pooled(z)
    stacks = z.groupby("_g").agg(obs=(y, "size"), units=("_u", "nunique"), treated=("_treat", "mean"))
    pre = [descriptives(d, [y, s["treat"]]), table("Stacks (one per adoption cohort)", ["Adoption period", "Observations", "Units", "Treated share"],
                                                    [[str(tv[int(c)]), int(r.obs), int(r.units), f(r.treated, 3)] for c, r in stacks.iterrows()])]
    d["_D"] = d[s["treat"]].astype(float)
    tw = _twfe(d, y, ["_D"])
    spec = coef_table(["Treated"], tw.b, tw.se, "Two-way fixed-effects benchmark", dist="z")
    main = [coef_table(["Post x treated"], [att], [se], "Pooled stacked estimate", dist="z", note="Unit-by-stack and period-by-stack effects; clean controls are units not treated within the window."),
            coef_table([f"k = {k}" for k in ks], ev.b, ev.se, "Event study (reference k = -1)", dist="z", note="Clustered by unit, since controls repeat across stacks.")]
    leads = [i for i, k in enumerate(ks) if k < -1]
    W, p = ev.wald(leads)
    diag = tests_table([test_row("Joint test of leads", W, p, f"chi2({len(leads)}); H0: parallel pre-trends")])
    rob = [("Baseline", lambda: (att, se)), ("TWFE", lambda: (tw.b[0], tw.se[0])), ("Never-treated controls only", lambda: pooled(_stack(d, y, g, K, L, False))),
           ("Shorter window", lambda: pooled(_stack(d, y, g, max(K - 1, 1), max(L - 1, 0)))), ("Longer window", lambda: pooled(_stack(d, y, g, K + 1, L + 1))),
           ("Drop the period before adoption", lambda: pooled(z[z["_k"] != -1]))]
    full = list(range(-K, L + 1))
    b = np.array([0.0 if k == -1 else ev.b[ks.index(k)] for k in full])
    e = np.array([0.0 if k == -1 else ev.se[ks.index(k)] for k in full])
    ch = [chart("Stacked event study", full, [("Effect", b)], "Event time", "Effect", band=(b - 1.96 * e, b + 1.96 * e))]
    return paper("did_stacked", "Stacked difference-in-differences", len(z), [stat("ATT", att), stat("Std. error", se), stat("Stacks", len(stacks))],
                 pre, spec, main, diag, robust_table(rob), ch)


# ------------------------------------------------------------------ 8. changes-in-changes
def _cic(y00, y01, y10, y11, q):
    s00 = np.sort(y00)
    F00 = np.searchsorted(s00, y10, side="right") / len(s00)
    s01 = np.sort(y01)
    cf = s01[np.clip(np.ceil(F00 * len(s01)).astype(int) - 1, 0, len(s01) - 1)]
    return np.concatenate([[y11.mean() - cf.mean()], np.quantile(y11, q, method="inverted_cdf") - np.quantile(cf, q, method="inverted_cdf")])


@register(MODELS, "cic", CI, "Changes-in-changes (Athey-Imbens)",
          [F("y", "Outcome"), F("group", "Treated-group dummy"), F("post", "Post-period dummy"), F("reps", "Bootstrap replications", "num", 199)])
def cic(df, s):
    d = data(df, s, ["y", "group", "post"], min_n=80)
    y, G, P = (d[s[k]].to_numpy(float) for k in ("y", "group", "post"))
    if not (np.isin(G, [0, 1]).all() and np.isin(P, [0, 1]).all()):
        raise OESError("Group and post must be 0/1 dummies.")
    cells = [y[(G == a) & (P == b)] for a, b in ((0, 0), (0, 1), (1, 0), (1, 1))]
    if min(map(len, cells)) < 20:
        raise OESError("Each of the four group-period cells needs at least 20 observations.")
    q = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    reps = _reps(s)
    est = _cic(*cells, q)
    cell = G * 2 + P

    def draw(cs, fn, n_reps, seed=0):
        rng = np.random.default_rng(seed)
        out = np.array([fn(*[c[rng.integers(0, len(c), len(c))] for c in cs]) for _ in range(n_reps)])
        return out.std(0, ddof=1)

    se = draw(cells, lambda *c: _cic(*c, q), reps)
    did = Fit(y, add_const(G, P, G * P))
    pre = [descriptives(d, [s["y"]]), table("Group-period cells", ["Cell", "Obs.", "Mean", "Median", "Std. dev."],
           [[n, len(c), f(c.mean(), 4), f(np.median(c), 4), f(c.std(ddof=1), 4)] for n, c in zip(("Control, before", "Control, after", "Treated, before", "Treated, after"), cells)])]
    spec = coef_table(["Constant", "Treated group", "Post", "Treated x post"], did.b, did.se, "Standard difference-in-differences benchmark", dist="z")
    main = coef_table(["Mean effect on the treated"] + [f"Quantile {v:g} effect on the treated" for v in q], est, se, "Changes-in-changes estimates", dist="z",
                      note="The untreated outcome is assumed monotone in an unobservable whose distribution is stable within each group over time.")
    outside = float(np.mean((cells[2] < cells[0].min()) | (cells[2] > cells[0].max())))
    ks = stats.ks_2samp(cells[0], cells[2])
    diag = [tests_table([test_row("Treated and control differ before treatment (Kolmogorov-Smirnov)", ks.statistic, ks.pvalue, "informative only: CiC allows different distributions")]),
            table("Support condition", ["Item", "Value"], [["Share of treated pre-period outcomes outside the control support", f(outside, 4)]],
                  "Effects at quantiles that fall outside the control support are not point identified.")]

    def v(cs):
        return lambda: (_cic(*cs, q)[0], draw(cs, lambda *c: _cic(*c, q)[:1], min(reps, 99), 1)[0])

    lo, hi = np.quantile(y, [0.01, 0.99])
    rob = [("Baseline CiC mean effect", lambda: (est[0], se[0])), ("Difference-in-differences", lambda: (did.b[3], did.se[3])),
           ("Trim the outer 1% of outcomes", v([c[(c >= lo) & (c <= hi)] for c in cells])),
           ("Every other observation (A)", v([c[::2] for c in cells])), ("Every other observation (B)", v([c[1::2] for c in cells]))]
    ch = [chart("Quantile treatment effects", [float(v) for v in q], [("CiC", est[1:])], "Quantile", "Effect", band=(est[1:] - 1.96 * se[1:], est[1:] + 1.96 * se[1:]))]
    return paper("cic", "Changes-in-changes", len(d), [stat("Mean effect", est[0]), stat("Std. error", se[0]), stat("DiD", did.b[3])],
                 pre, spec, main, diag, robust_table(rob), ch)


# ------------------------------------------------------------------ 9. marginal treatment effects
def _probit(D, Z):
    def nll(b):
        q = (2 * D - 1) * (Z @ b)
        ll = stats.norm.logcdf(q)
        lam = (2 * D - 1) * np.exp(stats.norm.logpdf(q) - ll)
        return -ll.sum(), -Z.T @ lam
    res = optimize.minimize(nll, np.zeros(Z.shape[1]), jac=True, method="BFGS")
    return res.x, -res.fun


def _mte(y, D, X, Z, degree, us, trim=0.0):
    b, _ = _probit(D, Z)
    p = np.clip(stats.norm.cdf(Z @ b), 1e-4, 1 - 1e-4)
    k = (p >= trim) & (p <= 1 - trim)
    y, X, p = y[k], X[k], p[k]
    Xc = X - X.mean(0)
    powers = np.column_stack([p ** j for j in range(2, degree + 2)])
    R = np.column_stack([np.ones(len(y)), Xc, Xc * p[:, None], p, powers])
    c = np.linalg.lstsq(R, y, rcond=None)[0]
    m = Xc.shape[1]
    base = c[1 + 2 * m]
    poly = c[2 + 2 * m:]
    mte = np.array([base + sum((j + 2) * poly[j] * u ** (j + 1) for j in range(degree)) for u in us])
    ate = base + poly.sum()
    return ate, mte, p, poly


@register(MODELS, "mte", CI, "Marginal treatment effects (local instrumental variables)",
          [F("y", "Outcome"), F("treat", "Treatment dummy"), F("z", "Instruments", "cols"), F("x", "Controls", "cols"),
           F("degree", "Extra polynomial terms in the propensity score", "num", 2), F("reps", "Bootstrap replications", "num", 199)])
def mte(df, s):
    d = data(df, s, ["y", "treat", "z", "x"], min_n=200)
    y, D = d[s["y"]].to_numpy(float), d[s["treat"]].to_numpy(float)
    if not np.isin(D, [0, 1]).all() or D.mean() in (0, 1):
        raise OESError("The treatment must be a 0/1 dummy with both values.")
    X = d[list(s["x"])].to_numpy(float)
    Z = add_const(X, d[list(s["z"])].to_numpy(float))
    degree = int_option(s, "degree", 2, 1, 4, "Polynomial terms")
    reps = _reps(s)
    us = np.linspace(0.05, 0.95, 19)
    ate, curve, p, poly = _mte(y, D, X, Z, degree, us)
    se = boot_se(lambda i: np.concatenate([[(r := _mte(y[i], D[i], X[i], Z[i], degree, us))[0]], r[1]]), len(y), reps)[0]
    _, ll1 = _probit(D, Z)
    b, _ = _probit(D, Z)
    _, ll0 = _probit(D, add_const(X))
    LR = 2 * (ll1 - ll0)
    pre = [descriptives(d, [s["y"], s["treat"]] + list(s["z"]) + list(s["x"]))]
    spec = [coef_table(["Constant"] + list(s["x"]) + list(s["z"]), b, np.sqrt(np.diag(np.linalg.pinv((Z * (stats.norm.pdf(Z @ b) ** 2 / (p0 := np.clip(stats.norm.cdf(Z @ b), 1e-6, 1 - 1e-6)) / (1 - p0))[:, None]).T @ Z))),
                       "Selection equation (probit)", dist="z"),
            tests_table([test_row("Excluded instruments in the selection equation", LR, float(stats.chi2.sf(LR, len(s["z"]))), f"likelihood ratio chi2({len(s['z'])})")], "Instrument relevance")]
    Xh = add_const(X, stats.norm.cdf(Z @ b))

    def tsls(Zm):
        W = add_const(X, D)
        Pz = Zm @ np.linalg.lstsq(Zm, W, rcond=None)[0]
        c = np.linalg.lstsq(Pz, y, rcond=None)[0]
        e = y - W @ c
        V = np.linalg.pinv(Pz.T @ Pz)
        V = V @ (Pz * (e ** 2)[:, None]).T @ Pz @ V
        return c[-1], np.sqrt(V[-1, -1])

    ols = Fit(y, add_const(X, D))
    main = [coef_table(["Average treatment effect (ATE)"] + [f"MTE at u = {u:.2f}" for u in us[1::3]], np.concatenate([[ate], curve[1::3]]),
                       np.concatenate([[se[0]], se[1:][1::3]]), "Marginal treatment effects", dist="z",
                       note="u is the unobserved resistance to treatment. ATE extrapolates the polynomial over the whole unit interval."),
            coef_table(["OLS", "2SLS"], [ols.b[-1], tsls(Z)[0]], [ols.se[-1], tsls(Z)[1]], "Benchmarks", dist="z")]
    R = y
    Xc = X - X.mean(0)
    cols = np.column_stack([np.ones(len(y)), Xc, Xc * p[:, None], p] + [p ** j for j in range(2, degree + 2)])
    full = Fit(R, cols)
    W, pv = full.wald(range(cols.shape[1] - degree, cols.shape[1]))
    lo, hi = max(p[D == 1].min(), p[D == 0].min()), min(p[D == 1].max(), p[D == 0].max())
    diag = [tests_table([test_row("No essential heterogeneity (higher powers of p are zero)", W, pv, f"chi2({degree}); H0: MTE is flat in u")]),
            table("Common support of the propensity score", ["Group", "Min", "Max"], [["Treated", f(p[D == 1].min(), 4), f(p[D == 1].max(), 4)],
                  ["Untreated", f(p[D == 0].min(), 4), f(p[D == 0].max(), 4)]], f"Overlap: {lo:.3f} to {hi:.3f}. MTE outside this range rests on the functional form.")]

    def v(deg=degree, trim=0.0):
        def go():
            return (_mte(y, D, X, Z, deg, us, trim)[0],
                    boot_se(lambda i: _mte(y[i], D[i], X[i], Z[i], deg, us, trim)[0], len(y), min(reps, 99))[0][0])
        return go

    rob = [("Baseline ATE", lambda: (ate, se[0])), ("One polynomial term", v(1)), ("Three polynomial terms", v(3)), ("Trim propensity scores below 0.05 and above 0.95", v(trim=0.05)),
           ("2SLS (a local average effect, not the ATE)", lambda: tsls(Z))]
    ch = [chart("Marginal treatment effect curve", [float(u) for u in us], [("MTE", curve)], "Unobserved resistance u", "Effect", band=(curve - 1.96 * se[1:], curve + 1.96 * se[1:]))]
    return paper("mte", "Marginal treatment effects", len(d), [stat("ATE", ate), stat("Std. error", se[0])], pre, spec, main, diag, robust_table(rob), ch)


# ------------------------------------------------------------------ 10. difference-in-discontinuities
def _disc(y, x, P, h, order=1):
    m = np.abs(x) <= h
    y, x, P = y[m], x[m], P[m]
    A = (x >= 0).astype(float)
    base = [A] + [x ** p for p in range(1, order + 1)] + [A * x ** p for p in range(1, order + 1)]
    X = add_const(*base, P, *[P * c for c in base])
    fit = Fit(y, X, w=np.maximum(1 - np.abs(x) / h, 1e-6))
    j = 1 + len(base) + 1
    return fit.b[j], fit.se[j], fit


@register(MODELS, "diff_disc", CI, "Difference-in-discontinuities",
          [F("y", "Outcome"), F("running", "Running variable"), F("post", "Post-reform dummy"), F("cutoff", "Cutoff", "num", 0), F("bandwidth", "Bandwidth (blank = automatic)", "num")])
def diff_disc(df, s):
    d = data(df, s, ["y", "running", "post"], min_n=200)
    c = float_option(s, "cutoff", 0.0, "Cutoff")
    y, x, P = d[s["y"]].to_numpy(float), d[s["running"]].to_numpy(float) - c, d[s["post"]].to_numpy(float)
    if not np.isin(P, [0, 1]).all() or P.mean() in (0, 1):
        raise OESError("The post dummy must take both 0 and 1.")
    h = float_option(s, "bandwidth", None, "Bandwidth") or float(min(2.2 * np.std(x) * len(x) ** (-0.2), np.abs(x).max()))
    est, se, fit = _disc(y, x, P, h)
    pre = [descriptives(d, [s["y"], s["running"], s["post"]])]

    def rd(mask, hh=h):
        m = mask & (np.abs(x) <= hh)
        A = (x[m] >= 0).astype(float)
        r = Fit(y[m], add_const(A, x[m], A * x[m]), w=np.maximum(1 - np.abs(x[m]) / hh, 1e-6))
        return r.b[1], r.se[1]

    a, b = rd(P == 0), rd(P == 1)
    spec = table("Separate discontinuities", ["Period", "Jump at the cutoff", "Std. err.", "p-value"], [["Before", f(a[0], 4), f(a[1], 4), f(pz(*a), 4)], ["After", f(b[0], 4), f(b[1], 4), f(pz(*b), 4)]],
                 f"Local linear, triangular kernel, bandwidth {h:.3f}. A non-zero jump before the reform is what plain RD would wrongly attribute to the policy.")
    main = coef_table(["Change in the discontinuity"], [est], [se], "Difference-in-discontinuities", dist="z")
    rows = [test_row("Discontinuity before the reform", a[0] / a[1], pz(*a), "a confounding policy at the same cutoff if rejected")]
    for val in (0, 1):
        n1, n0 = ((x >= 0) & (x < h / 4) & (P == val)).sum(), ((x < 0) & (x >= -h / 4) & (P == val)).sum()
        z = (n1 - n0) / np.sqrt(max(n1 + n0, 1))
        rows.append(test_row(f"Density jump at the cutoff, {'after' if val else 'before'}", z, float(2 * stats.norm.sf(abs(z))), f"{n0} below, {n1} above"))

    def v(hh=h, order=1, shift=0.0, mask=None):
        def go():
            m = np.ones(len(x), bool) if mask is None else mask
            return _disc(y[m], x[m] - shift, P[m], hh, order)[:2]
        return go

    rob = [("Baseline", v()), ("Half the bandwidth", v(h / 2)), ("1.5 times the bandwidth", v(1.5 * h)), ("Local quadratic", v(order=2)),
           ("Donut: drop the closest 2%", v(mask=np.abs(x) > np.quantile(np.abs(x), 0.02))), ("Placebo cutoff below", v(h / 2, shift=-h / 2, mask=x < 0)), ("Placebo cutoff above", v(h / 2, shift=h / 2, mask=x >= 0))]
    return paper("diff_disc", "Difference-in-discontinuities", len(d), [stat("Estimate", est), stat("Std. error", se), stat("Bandwidth", h)],
                 pre, spec, main, tests_table(rows, "Validity tests"), robust_table(rob))
