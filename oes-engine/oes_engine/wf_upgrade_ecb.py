"""Full paper chains for the three methods from recent ECB working papers (added December 2026): Bayesian IV, the
threshold VAR with an endogenous threshold and Bayesian synthetic control.

Each model's own tables come first. After them come the econometric chain: step 1 pre-tests (descriptives, unit roots
for time series, instrument relevance, pre-treatment trends), step 4 diagnostics (residual tests of the estimated
equations and checks of each method's key assumption) and step 5 robustness (the model re-run with one change per row)."""
import numpy as np
import pandas as pd
from scipy import stats

from .core import test_row, tests_table
from .wf_upgrade import _as_list, alt, ts_pretests
from .wf_upgrade_bayes import _trim_ends
from .wf_upgrade_causal import _drop_one, _half_rows, panel_design_diag, panel_design_pre
from .wf_upgrade_micro import descriptives, summary_key
from .wf_upgrade_ts import resid_diag


# ------------------------------------------------------------------------------------------------ Bayesian IV
def biv_pre(df, s):
    from .ecb_methods import _biv_prep
    y, x, zs, cs = s["outcome"], s["treat"], _as_list(s.get("instruments")), _as_list(s.get("controls"))
    out = []
    if s.get("time") and s["time"] in df:
        out += ts_pretests(df, s, [y, x] + zs)
    else:
        out.append(descriptives(df, [y, x] + zs + cs))
    _, _, _, _, n, k, T, yv, xv, Z, C = _biv_prep(df, s)
    b = np.linalg.lstsq(Z, xv, rcond=None)[0]
    e = xv - Z @ b
    s2 = float(e @ e) / (T - k)
    V = np.linalg.inv(Z.T @ Z) * s2
    rows = []
    for j, z in enumerate(zs):
        t = b[j] / np.sqrt(V[j, j])
        rows.append(test_row(f"First stage: {z}", float(t), float(2 * stats.t.sf(abs(t), T - k)), f"coefficient {b[j]:.4g}; t-test of relevance"))
    F = float(b @ (Z.T @ Z) @ b) / k / s2
    rows.append(test_row("First stage: joint F of the excluded instruments", F, float(stats.f.sf(F, k, T - k)), f"F({k}, {T - k}); Staiger-Stock rule of thumb F > 10", dist="F", df=(k, T - k)))
    # heteroskedasticity-robust (HC1) Wald F
    XtXi = np.linalg.inv(Z.T @ Z)
    meat = (Z * (e ** 2)[:, None]).T @ Z
    Vr = XtXi @ meat @ XtXi * T / (T - k)
    Fr = float(b @ np.linalg.solve(Vr, b)) / k
    rows.append(test_row("First stage: heteroskedasticity-robust F (HC1)", Fr, float(stats.f.sf(Fr, k, T - k)), "Olea-Pflueger-type check: compare with the plain F", dist="F", df=(k, T - k)))
    sy = {1: 16.38, 2: 19.93, 3: 22.30, 4: 24.58, 5: 26.87, 6: 29.18, 7: 31.50, 8: 33.84, 9: 36.19, 10: 38.54}.get(k)
    if sy:
        rows.append([f"Stock-Yogo critical value (10% maximal 2SLS size distortion, {k} instrument(s))", sy, "", "the first-stage F above this value rules out a large size distortion of 2SLS"])
    out.append(tests_table(rows, "Instrument relevance (first stage)",
                           "Weak instruments are the case the Bayesian IV prior is built for: with a low F the flat prior on instrument strength widens the posterior, while 2SLS stays too narrow."))
    return out


def biv_diag(df, s, base):
    from .ecb_methods import _biv_prep
    y, x, zs, cs, n, k, T, yv, xv, Z, C = _biv_prep(df, s)
    PZ = Z @ np.linalg.solve(Z.T @ Z, Z.T)
    xh = PZ @ xv
    b2 = float(xh @ yv / (xh @ xv))
    u = yv - b2 * xv
    rows = []
    if k > 1:
        S = float(len(u) * (u @ PZ @ u) / (u @ u))
        rows.append(test_row("Sargan overidentification test", S, float(stats.chi2.sf(S, k - 1)), f"chi-squared({k - 1}); H0: all instruments are valid", dist="chi2", df=k - 1))
    v = xv - xh
    W = np.column_stack([xv, v])
    bb = np.linalg.lstsq(W, yv, rcond=None)[0]
    ee = yv - W @ bb
    se = np.sqrt(float(ee @ ee) / (T - 2) * np.linalg.inv(W.T @ W)[1, 1])
    tt = bb[1] / se
    rows.append(test_row("Durbin-Wu-Hausman endogeneity test (control-function t)", float(tt), float(2 * stats.t.sf(abs(tt), T - 2)),
                         "H0: the regressor is exogenous, so OLS would do; a rejection supports instrumenting", dist="t", df=T - 2))
    tab = resid_diag(u, [f"{y} (2SLS residual)"], "Residual diagnostics of the IV equation (2SLS residuals)", np.column_stack([np.ones(len(u)), xv]),
                     "The Bayesian IV likelihood assumes homoskedastic, serially uncorrelated errors; rejections here call for caution with time-series data.")
    tab["rows"] = rows + tab["rows"]
    return [tab]


def biv_variants(df, s):
    cap = dict(draws=min(int(s.get("draws") or 10000), 3000), burn=min(int(s.get("burn") or 2000), 500))
    sm = dict(s, **cap)
    out = [(l, d, dict(sv, **cap)) for l, d, sv in _drop_one(df, s, "instruments", 3) + _drop_one(df, s, "controls", 2)]
    if s.get("time") and s["time"] in df:
        out += [(l, d, sm) for l, d, _ in _trim_ends(df, s)]
        from .wf_upgrade import time_order
        dd = time_order(df, s["time"]).reset_index(drop=True)
        h = len(dd) // 2
        out += [("First half of the sample", dd.iloc[:h].reset_index(drop=True), sm), ("Second half of the sample", dd.iloc[h:].reset_index(drop=True), sm)]
    else:
        out += [(l, d, sm) for l, d, _ in _half_rows(df, s)]
    return out


def biv_key(r, s):
    lv = int(round(float(s.get("level") or 0.95) * 100))
    return summary_key(["Posterior median of beta", f"{lv}% credible interval, lower", f"{lv}% credible interval, upper", "2SLS estimate", "First-stage F"])(r, s)


# ------------------------------------------------------------------------------------------------ threshold VAR with an endogenous threshold
def _tvar_refit(df, s, base):
    from .bayes import lagmat
    from .ecb_methods import _ctrl
    from .timeseries import _series_frame
    names = _as_list(s.get("vars"))
    z = s["threshold_var"]
    sm = {x["label"]: x["value"] for x in base.get("summary", [])}
    p, dl = int(sm["VAR lags"]), float(sm["Threshold"])
    d, labels = _series_frame(df, s, names + [z])
    Y, X = lagmat(d[names].to_numpy(float), p)
    zz = d[z].to_numpy(float)[p:]
    kind = str(s.get("control") or "gaussian").lower()
    return names, Y, X, zz, dl, kind


def tvarc_diag(df, s, base):
    from .ecb_methods import _ctrl, _pit
    names, Y, X, z, dl, kind = _tvar_refit(df, s, base)
    out = []
    rows_c = []
    for nm, m in (("low", z <= dl), ("high", z > dl)):
        R = np.column_stack([X[m], _ctrl(z[m], kind)])
        E = Y[m] - R @ np.linalg.lstsq(R, Y[m], rcond=None)[0]
        out.append(resid_diag(E, names, f"Residual diagnostics, {nm} regime"))
        zs = _pit(z[m])
        for j, v in enumerate(names):
            rho, pv = stats.spearmanr(zs, E[:, j])
            rows_c.append(test_row(f"{nm.capitalize()} regime, {v}: rank correlation of the residual with the threshold variable", float(rho), float(pv),
                                   "after the copula control the residuals should be unrelated to the threshold variable"))
        if kind == "gaussian":
            Rh = np.column_stack([X[m], _ctrl(z[m], "hermite")])
            Bh = np.linalg.lstsq(Rh, Y[m], rcond=None)[0]
            Eh = Y[m] - Rh @ Bh
            ni, c = Rh.shape
            Sig = Eh.T @ Eh / (ni - c)
            Vh = np.linalg.pinv(Rh.T @ Rh)[-1:, -1:]
            Lm = Bh[-1:]
            Wh = float(np.trace(np.linalg.solve(Sig, Lm.T @ np.linalg.solve(Vh, Lm))))
            rows_c.append(test_row(f"{nm.capitalize()} regime: second Hermite term (non-Gaussian dependence)", Wh, float(stats.chi2.sf(Wh, len(names))),
                                   f"Wald, chi-squared({len(names)}); H0: the Gaussian copula is enough (the paper's sieve check)", dist="chi2", df=len(names)))
    out.append(tests_table(rows_c, "Checks of the copula control function",
                           "If the second Hermite term matters, re-run with the Hermite control; leftover rank correlation means the control has not removed the endogeneity."))
    return out


def tvarc_variants(df, s, base):
    sm = dict(s, boot=min(int(s.get("boot") or 199), 99))
    kind = str(s.get("control") or "gaussian").lower()
    out = []
    if kind != "none":
        out.append(alt(df, sm, "No control function (standard threshold VAR)", control="none"))
    if kind != "hermite":
        out.append(alt(df, sm, "Gaussian copula plus Hermite term", control="hermite"))
    out.append(alt(df, sm, "Trimming 15%", trim=0.15))
    p = int({x["label"]: x["value"] for x in base.get("summary", [])}.get("VAR lags") or 1)
    if p > 1:
        out.append(alt(df, sm, f"VAR({p - 1})", lags=p - 1))
    out.append(alt(df, sm, f"VAR({p + 1})", lags=p + 1))
    out += [(l, d, sm) for l, d, _ in _trim_ends(df, s)]
    return out


# ------------------------------------------------------------------------------------------------ Bayesian synthetic control
def bscm_diag(df, s, base):
    out = []
    try:
        out += panel_design_diag(df, s, base)
    except Exception:
        pass
    from . import _causal_core as C
    from .causal import _panel
    from .ecb_methods import _SpikeSlab
    P, G, _, treated = _panel(df, s)
    W = P["d"].pivot(index="_u", columns="_ti", values=P["y"])
    never = [u for u in G.index if not np.isfinite(G[u])]
    u = str(_as_list(s.get("treated_unit"))[0]) if s.get("treated_unit") else treated[0]
    T0 = int(G[u])
    y1 = W.loc[u].to_numpy(float)
    Y0 = W.loc[never].to_numpy(float).T
    m = _SpikeSlab(y1[:T0], Y0[:T0], float(s.get("g") or T0), float(s.get("incl_prob") or 0.5), float(s.get("prior_r2") or 0.85),
                   float(s.get("prior_df") or 10), int(max(1, min(len(never), T0 - 3))))
    _, CF, _, _ = m.run(400, 100, np.random.default_rng(int(s.get("seed") or 0)), Y0[:T0])
    e = y1[:T0] - CF.mean(0)
    out.append(resid_diag(e, [f"{u}, pre-treatment fit"], f"Pre-treatment residuals of {u}'s Bayesian synthetic control",
                          note="Autocorrelated pre-treatment residuals mean the counterfactual misses a persistent component, so post-treatment gaps can partly reflect it."))
    return out


def bscm_variants(df, s, base):
    sm = dict(s, placebos="no", draws=min(int(s.get("draws") or 3000), 800), burn=min(int(s.get("burn") or 500), 200))
    out = [alt(df, sm, "Prior R-squared 0.6", prior_r2=0.6), alt(df, sm, "Prior inclusion probability 0.25", incl_prob=0.25)]
    # without the donor with the highest inclusion probability
    tabs = [t for t in base.get("tables", []) if t["title"].endswith("donors (spike-and-slab selection)")]
    unit = s.get("unit")
    if tabs and tabs[0]["rows"] and unit in df:
        top = str(tabs[0]["rows"][0][0])
        out.append((f"Without the top donor ({top})", df[df[unit].astype(str) != top].reset_index(drop=True), sm))
    time = s.get("time")
    if time in df:
        ts = sorted(df[time].unique(), key=lambda v: (pd.to_numeric(pd.Series([v]), errors="coerce").iloc[0], str(v)))
        k = max(2, len(ts) // 6)
        out.append((f"Without the first {k} periods", df[df[time].isin(ts[k:])].reset_index(drop=True), sm))
    return out


CONFIG = {
    "bayes_iv": dict(pre=biv_pre, diag=biv_diag, variants=biv_variants, key=biv_key,
                     note="The posterior median and credible interval of the effect (with 2SLS and the first-stage F alongside) without one instrument or control and on parts of the sample (3,000 draws in the variants)."),
    "tvar_copula": dict(pre=lambda df, s: ts_pretests(df, s, _as_list(s.get("vars")) + [s["threshold_var"]]), diag=tvarc_diag, variants=tvarc_variants,
                        key=summary_key(["Threshold", "Threshold ignoring endogeneity", "High-regime share", "Linearity test p-value (bootstrap)", "Exogeneity test p-value"]),
                        note="The threshold, regime share and test p-values without the copula control, with an extra Hermite term, with more trimming, other lag lengths and without the first or last tenth of the sample (99 bootstrap draws in the variants)."),
    "bayes_scm": dict(pre=panel_design_pre, diag=bscm_diag, variants=bscm_variants,
                      key=lambda r, s: summary_key(["Average effect (posterior mean)", f"{int(round(float(s.get('level') or 0.9) * 100))}% interval, lower",
                                                    f"{int(round(float(s.get('level') or 0.9) * 100))}% interval, upper", "P(average effect > 0)", "Classic synthetic control gap"])(r, s),
                      note="The average post-treatment effect with a looser prior fit, a sparser prior, without the most important donor and with a shorter pre-period (800 draws, no placebos in the variants)."),
}

for _c in CONFIG.values():
    _c["add_only"] = True
