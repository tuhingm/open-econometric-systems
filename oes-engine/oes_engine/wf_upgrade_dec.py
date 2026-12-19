"""Full paper chains for TVP-VAR connectedness and the cross-quantilogram (added December 2026).

Each model's own tables come first. After them come the econometric chain: pre-tests on the series (descriptives,
unit roots, autocorrelation, normality and volatility clustering), residual diagnostics of the constant-parameter VAR
behind the connectedness table, a check of each series' own quantile hits for the cross-quantilogram, and a robustness
table that re-runs the model with one change per row."""
import numpy as np

from . import diagnostics as D
from .core import tests_table
from .wf_upgrade import _as_list, alt, lags_pm
from .wf_upgrade_bayes import _trim_ends
from .wf_upgrade_fin import returns_pre
from .wf_upgrade_micro import summary_key, table_rows_key
from .wf_upgrade_ts import _var_diag, _num_series


def tvp_diag(df, s, base):
    xs = _as_list(s.get("x"))
    p = None
    for x in base.get("summary", []):
        if x["label"] == "VAR lags":
            p = x["value"]
    out = _var_diag(df, s, xs, int(p or 1), title="Residual diagnostics of the constant-parameter VAR")
    out[0]["note"] = ("Autocorrelation, non-normality or ARCH in the constant VAR's residuals is a reason to let coefficients and the "
                      "covariance vary over time, which is what the TVP-VAR does.")
    return out


def cq_diag(df, s, base):
    """Does each series predict its own tail (the univariate quantilogram)? Strong own-tail dependence (volatility
    clustering) is what the bootstrap has to respect."""
    from .ts_connect import cq_rho
    d = _num_series(df, s, [s["y"], s["x"]])
    rows = []
    taus = [float(v) for v in str(s.get("quantiles") or "0.05,0.1,0.5,0.9,0.95").split(",") if v.strip()]
    T = len(d)
    for v in (s["y"], s["x"]):
        z = d[v].to_numpy(float)
        for a in (min(taus), max(taus)):
            r = [cq_rho(z, z, a, a, k) for k in range(1, 6)]
            Q = float(sum(T * (T + 2) / (T - k) * r[k - 1] ** 2 for k in range(1, 6)))
            from scipy import stats
            rows.append([f"{v}: own-tail quantilogram Q(5) at quantile {a:g}", round(Q, 4), round(float(stats.chi2.sf(Q, 5)), 4),
                         f"rho at lag 1 = {round(r[0], 4)}; chi-squared(5) p-value, a guide only (the hits are serially dependent under volatility clustering)"])
    return [tests_table(rows, "Own-tail dependence of each series",
                        "Clustered tail events in each series are why the cross-quantilogram uses a block (stationary) bootstrap rather than an i.i.d. one.")]


CONFIG = {
    "tvp_connectedness": dict(pre=returns_pre(lambda s: _as_list(s.get("x"))), diag=tvp_diag,
                              variants=lambda df, s: [alt(df, s, "Forgetting factor 0.98 (faster change)", kappa1=0.98), alt(df, s, "Covariance decay 0.96", kappa2=0.96),
                                                      alt(df, s, "Horizon 5", horizon=5)]
                              + ([alt(df, s, "VAR(2)" if int(s.get("lags") or 1) == 1 else "VAR(1)", lags=2 if int(s.get("lags") or 1) == 1 else 1)])
                              + _trim_ends(df, s),
                              key=lambda r, s: summary_key(["Average total connectedness (%)", "Peak connectedness (%)"])(r, s)
                              + [(f"Net, {rw[0]}", rw[3]) for tb in r["tables"][1:2] for rw in tb["rows"]],
                              note="Average total and net connectedness with other forgetting and decay factors, a shorter horizon, another lag length, and without the first or last tenth of the sample."),
    "cross_quantilogram": dict(pre=returns_pre(lambda s: [s["y"], s["x"]]), diag=cq_diag,
                               variants=lambda df, s: [(l, d, dict(sv, boot=min(int(sv.get("boot") or 200), 100))) for l, d, sv in
                                                       [alt(df, s, "Mean block length 20", block=20), alt(df, s, "Mean block length 5", block=5)] + _trim_ends(df, s)
                                                       + [("First half of the sample", df.iloc[:len(df) // 2].reset_index(drop=True), s),
                                                          ("Second half of the sample", df.iloc[len(df) // 2:].reset_index(drop=True), s)]],
                               key=lambda r, s: [(x["label"], x["value"]) for x in r.get("summary", []) if x["label"] not in ("Observations", "Lags")],
                               note="The lag-1 cross-quantilogram and the portmanteau p-values in both tails with other bootstrap block lengths, on each half of the sample and without the first or last tenth (100 replications in the variants)."),
}

for _c in CONFIG.values():
    _c["add_only"] = True
