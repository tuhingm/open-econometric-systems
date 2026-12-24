"""Decomposable forecasting model in the manner of Prophet (Taylor and Letham 2018): a piecewise linear trend, Fourier seasonal terms,
Easter and regressors, estimated by penalized maximum likelihood (the posterior mode). Written from the published model; the
Prophet package is not used.

    y(t) = trend(t) + seasonal(t) + regressors(t) + error          (additive)
    y(t) = trend(t) [1 + seasonal(t) + regressors(t)] + error       (multiplicative)
Slope changes have a Laplace prior, the other coefficients normal priors, as in the paper.
"""
import datetime as _dt
import math

import numpy as np
import pandas as pd
from scipy import optimize, stats

from . import wf_core as W
from . import wf_kit as K
from .core import OESError, as_list, chart, f, float_option, int_option, need, stat, table, tests_table, test_row
from .timeseries import _series_frame
from .wf_x11 import easter


def dates_of(labels):
    """Dates of the observations, or None."""
    s = [str(v).strip() for v in labels]
    try:
        if all(len(v) == 6 and v[4] in "Qq" for v in s):
            return pd.PeriodIndex([v.upper() for v in s], freq="Q").to_timestamp()
        if all(v.isdigit() and len(v) == 4 and 1500 <= int(v) <= 2200 for v in s):
            return pd.DatetimeIndex([f"{v}-01-01" for v in s])
        if all(any(c in v for c in "-/") for v in s):
            t = pd.to_datetime(pd.Series(s), format="mixed")
            return pd.DatetimeIndex(t)
    except (ValueError, TypeError):
        pass
    return None


def step_of(t):
    """Frequency of the dates: label, observations per year, function giving the next h dates."""
    g = np.median(np.diff(t.values).astype("timedelta64[h]").astype(float)) / 24
    if g < 0.9:
        raise OESError("Data within the day are not supported. Average them to days first.")
    if g < 1.5:
        wk = (t.dayofweek < 5).all()
        return ("business days" if wk else "days"), (260 if wk else 365), lambda h: pd.date_range(t[-1], periods=h + 1, freq="B" if wk else "D")[1:]
    if g < 10:
        return "weeks", 52, lambda h: pd.DatetimeIndex([t[-1] + pd.Timedelta(days=7 * (i + 1)) for i in range(h)])
    if g < 45:
        return "months", 12, lambda h: pd.DatetimeIndex([t[-1] + pd.DateOffset(months=i + 1) for i in range(h)])
    if g < 140:
        return "quarters", 4, lambda h: pd.DatetimeIndex([t[-1] + pd.DateOffset(months=3 * (i + 1)) for i in range(h)])
    return "years", 1, lambda h: pd.DatetimeIndex([t[-1] + pd.DateOffset(years=i + 1) for i in range(h)])


def fourier(days, period, order):
    x = 2 * np.pi * np.outer(days, np.arange(1, order + 1)) / period
    return np.column_stack([np.c_[np.sin(x[:, j]), np.cos(x[:, j])] for j in range(order)])


def lasso(H, g, lam, pen, th):
    """Minimum of t'Ht/2 - g't + lam sum|t[pen]| by feature-sign search (Lee, Battle, Raina and Ng 2007)."""
    n = len(g)
    isp = np.zeros(n, bool); isp[pen] = True
    t = th.copy(); t[isp & (np.abs(t) < 1e-9)] = 0
    sg = np.where(isp, np.sign(t), 0)
    val = lambda q: q @ H @ q / 2 - g @ q + lam * np.abs(q[isp]).sum()
    for _ in range(20 * n):
        on = ~isp | (sg != 0)
        w = np.zeros(n)
        w[on] = np.linalg.solve(H[np.ix_(on, on)] + 1e-12 * np.trace(H) / n * np.eye(on.sum()), g[on] - lam * sg[on])
        bad = isp & on & (np.sign(w) != sg)
        if bad.any():                                    # stop where a coefficient first changes sign
            cand, best = [w], None
            for j in np.flatnonzero(bad):
                r = t[j] / (t[j] - w[j]) if t[j] != w[j] else 0.0
                if 0 < r < 1:
                    q = t + r * (w - t); q[j] = 0; cand.append(q)
            best = min(cand, key=val)
            if val(best) >= val(t) - 1e-13 * abs(val(t)):
                j = np.flatnonzero(bad)[0]
                if t[j] == 0:
                    sg[j] = 0
                    grad = H @ t - g
                    if not (isp & (t == 0) & (np.abs(grad) > lam * (1 + 1e-9))).any():
                        return t
                    continue
            t = best
            sg = np.where(isp, np.sign(t), 0)
            continue
        t = w
        grad = H @ t - g
        out = np.where(isp & (sg == 0), np.abs(grad), 0)
        j = int(np.argmax(out))
        if out[j] <= lam * (1 + 1e-9):
            return t
        sg[j] = -np.sign(grad[j])
    return t


class Model:
    """Settings of one specification; fit() returns a fitted copy."""

    def __init__(self, seasons, mult=False, changes=25, tau=0.05, share=0.8, easter_days=0, step="days", growth="linear"):
        self.seasons, self.mult, self.changes, self.tau, self.share, self.easter_days, self.step, self.growth = seasons, mult, changes, tau, share, easter_days, step, growth

    def design(self, days, t, Z):
        cols, name = [], []
        for nm, per, order in self.seasons:
            cols.append(fourier(days, per, order)); name += [nm] * (2 * order)
        if self.easter_days and t is not None:
            cols.append(self.easter_share(t)[:, None]); name.append("Easter")
        if Z is not None and Z.shape[1]:
            cols.append(Z); name += [f"x{j}" for j in range(Z.shape[1])]
        return (np.column_stack(cols) if cols else np.zeros((len(days), 0))), name

    def easter_share(self, t):
        """Share of the days before Easter that fall in the period of each date (daily data: one on those days)."""
        w, out = self.easter_days, np.zeros(len(t))
        key = {"months": lambda x: (x.year, x.month), "quarters": lambda x: (x.year, (x.month - 1) // 3)}.get(self.step)
        E = {y: [easter(y) - _dt.timedelta(days=k) for k in range(1, w + 1)] for y in range(t[0].year - 1, t[-1].year + 2)}
        for i, x in enumerate(t):
            if key:
                out[i] = np.mean([key(q) == key(x) for q in E[x.year]])
            elif self.step == "weeks":
                out[i] = np.mean([0 <= (q - x.date()).days < 7 for q in E[x.year]])
            else:
                out[i] = float(x.date() in E[x.year])
        return out

    def fit(self, y, days, t=None, Z=None):
        m = Model(self.seasons, self.mult, self.changes, self.tau, self.share, self.easter_days, self.step, self.growth)
        n = len(y)
        m.t0, m.t1, m.scale = days[0], days[-1] - days[0], float(np.abs(y).max()) or 1.0
        s, v = (days - m.t0) / m.t1, y / m.scale
        q = 0 if self.growth == "flat" else min(self.changes, int(n * self.share) - 1)
        m.cp = s[np.unique(np.round(np.linspace(0, int(np.floor(n * self.share)) - 1, q + 1)).astype(int))[1:]] if q > 0 else np.array([])
        m.zm, m.zs = (Z.mean(0), np.where(Z.std(0) > 0, Z.std(0), 1)) if Z is not None and Z.shape[1] else (None, None)
        X, m.names = self.design(days, t, None if m.zm is None else (Z - m.zm) / m.zs)
        A = np.maximum(s[:, None] - m.cp, 0)
        J, P, flat = len(m.cp), X.shape[1], self.growth == "flat"
        i1 = int(np.argmax(s))
        k0 = 0.0 if flat else (v[i1] - v[0]) / (s[i1] - s[0])

        def unpack(u):
            return u[0], u[1], u[2:2 + J] - u[2 + J:2 + 2 * J], u[2 + 2 * J:2 + 2 * J + P], u[-1]

        def obj(u):
            k, c, dl, b, ls = unpack(u)
            sig = math.exp(ls)
            g = k * s + c + A @ dl
            sx = X @ b
            mu = g * (1 + sx) if self.mult else g + sx
            e = v - mu
            w = -e / sig ** 2
            wg = w * (1 + sx) if self.mult else w
            gd = A.T @ wg
            F = n * ls + e @ e / (2 * sig ** 2) + k * k / 50 + c * c / 50 + (u[2:2 + 2 * J]).sum() / self.tau + b @ b / 200 + sig ** 2 / 0.5
            G = np.r_[0.0 if flat else s @ wg + k / 25, wg.sum() + c / 25, gd + 1 / self.tau, -gd + 1 / self.tau, X.T @ (w * g if self.mult else w) + b / 100, n - e @ e / sig ** 2 + 4 * sig ** 2]
            return F, G
        # a short quasi-Newton run gives the starting point; exact steps on the penalized quadratic then finish the search
        u = np.r_[k0, v[0] - k0 * s[0], np.zeros(2 * J + P), math.log(max(v.std() / 4, 1e-4))]
        bd = [(None, None)] * 2 + [(0, None)] * (2 * J) + [(None, None)] * P + [(math.log(1e-6), 3)]
        u = optimize.minimize(obj, u, jac=True, method="L-BFGS-B", bounds=bd, options={"maxiter": 60}).x
        k, c, dl, b, ls = unpack(u)
        th, sig = np.r_[k, c, dl, b], math.exp(ls)
        prior = np.r_[1 / 25, 1 / 25, np.zeros(J), np.full(P, 1 / 100)]
        T = np.column_stack([np.zeros(n) if flat else s, np.ones(n), A])
        mean = lambda q: (T @ q[:2 + J]) * (1 + X @ q[2 + J:]) if self.mult else T @ q[:2 + J] + X @ q[2 + J:]
        value = lambda q, sg: n * math.log(sg) + float(((v - mean(q)) ** 2).sum()) / (2 * sg ** 2) + float(prior @ q ** 2) / 2 + np.abs(q[2:2 + J]).sum() / self.tau + 2 * sg ** 2
        F = value(th, sig)
        lin = np.column_stack([T, X])
        for _ in range(400):
            g = T @ th[:2 + J]
            D = np.column_stack([T * (1 + X @ th[2 + J:])[:, None], X * g[:, None]]) if self.mult else lin
            z = v - mean(th) + D @ th
            new = lasso(D.T @ D / sig ** 2 + np.diag(prior), D.T @ z / sig ** 2, 1 / self.tau, slice(2, 2 + J), th)
            step = 1.0
            while step > 1e-4 and value(th + step * (new - th), sig) > value(th, sig):
                step /= 2
            th = th + step * (new - th) if step > 1e-4 else th
            sse = float(((v - mean(th)) ** 2).sum())
            sig = max(math.sqrt((-n + math.sqrt(n * n + 16 * sse)) / 8), 1e-6)      # the noise that is best given the rest
            G = value(th, sig)
            if F - G < 1e-9 * (1 + abs(G)):
                F = G
                break
            F = G
        u = np.r_[th[:2 + J], np.zeros(J), th[2 + J:], math.log(sig)]
        m.k, m.c, m.dl, m.b, ls = unpack(u)
        m.sig, m.obj, m.n = math.exp(ls), F, n
        m.fitted, m.trend, m.sx = m.predict(days, t, Z)
        m.res = y - m.fitted
        return m

    def predict(self, days, t=None, Z=None):
        s = (days - self.t0) / self.t1
        X, _ = self.design(days, t, None if self.zm is None else (Z - self.zm) / self.zs)
        g = (self.k * s + self.c + np.maximum(s[:, None] - self.cp, 0) @ self.dl) * self.scale
        sx = X @ self.b
        return (g * (1 + sx) if self.mult else g + sx * self.scale), g, (sx if self.mult else sx * self.scale)

    def simulate(self, days, t, Z, reps, rng, level=(0.05, 0.95)):
        """Forecast intervals: future slope changes as frequent and as large on average as in the sample, plus the error."""
        s = (days - self.t0) / self.t1
        mu, g, sx = self.predict(days, t, Z)
        J, lam = len(self.cp), float(np.abs(self.dl).mean()) + 1e-8 if len(self.dl) else 0.0
        out = np.empty((reps, len(s)))
        H = max(s[-1] - 1, 1e-9)
        for r in range(reps):
            tr = g.copy()
            if J:
                c = rng.poisson(J * H)
                if c:
                    at = 1 + rng.uniform(0, H, c)
                    tr = tr + (np.maximum(s[:, None] - at, 0) @ rng.laplace(0, lam, c)) * self.scale
            out[r] = (tr * (1 + sx) if self.mult else tr + sx) + self.sig * self.scale * rng.standard_normal(len(s))
        return mu, np.quantile(out, level[0], axis=0), np.quantile(out, level[1], axis=0)

    def slopes(self):
        """Slope per time unit (day) in every segment."""
        return (self.k + np.r_[0.0, np.cumsum(self.dl)]) * self.scale / self.t1


def _naive(y, p, h):
    return np.array([y[len(y) - p + (i % p)] for i in range(h)]) if len(y) > p else np.full(h, y[-1])


def _ets(y, p, h):
    import warnings
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sea = p > 1 and p <= 24 and len(y) >= 2 * p + 3
        return np.asarray(ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal=("mul" if (y > 0).all() else "add") if sea else None, seasonal_periods=p if sea else None, initialization_method="estimated").fit().forecast(h))


def _arima(y, p, h):
    import warnings
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    lg = (y > 0).all()
    z = np.log(y) if lg else y
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = np.asarray(SARIMAX(z[-600:], order=(0, 1, 1), seasonal_order=(0, 1, 1, p) if 1 < p <= 24 and len(z) > 3 * p else (0, 0, 0, 0), trend=None if 1 < p <= 24 else "c").fit(disp=0, maxiter=60).forecast(h))
    return np.exp(q) if lg else q


MODES = [["auto", "Automatic (cross-validation)"], ["additive", "Additive"], ["multiplicative", "Multiplicative"]]


def prophet(df, spec):
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    y = need(spec, "y", "series")
    xs = as_list(spec.get("x"))
    d, labels = _series_frame(df, spec, [y] + xs)
    v, n = d[y].to_numpy(float), len(d)
    if n < 24:
        raise OESError(f"At least 24 observations are needed, and this series has {n}.")
    if np.ptp(v) == 0:
        raise OESError(f"{y} is constant.")
    Z = d[xs].to_numpy(float) if xs else None
    t = dates_of(labels) if spec.get("time") else None
    if t is not None and (np.diff(t.values).astype("timedelta64[h]").astype(float) <= 0).any():
        raise OESError("Two observations have the same date. Average them, or choose one series, first.")
    per = int_option(spec, "period", 0, 0, 400, "Seasonal period")
    if t is not None:
        name, ppy, ahead = step_of(t)
        days = (t - t[0]).days.to_numpy(float)
        seasons = []
        span = days[-1]
        if ppy >= 4 and span >= 700:
            seasons.append(("Yearly", 365.25, min(10, max(1, ppy // 2 - (1 if ppy == 4 else 0)), 5 if ppy == 12 else 10)))
        if name in ("days", "business days") and span >= 14:
            seasons.append(("Weekly", 7.0, 3 if name == "days" else 2))
        m0 = {"months": 12, "quarters": 4, "weeks": 52, "days": 7, "business days": 5, "years": 1}[name]
    else:
        name, days, ahead, ppy, m0 = "observations", np.arange(n, dtype=float), None, per or 1, per or 1
        seasons = [("Seasonal", float(per), min(10, max(1, per // 2 - (per % 2 == 0))))] if per > 1 and n >= 2 * per else []
    if per and t is not None:
        m0 = per
        seasons = [("Seasonal", days[-1] / (n - 1) * per, min(10, max(1, per // 2 - (per % 2 == 0))))] if per > 1 else []
    h = int_option(spec, "ahead", {"months": 12, "quarters": 8, "weeks": 26, "days": 30, "business days": 21, "years": 5}.get(name, 12), 1, 400, "Forecast horizon")
    growth, changes = spec.get("growth") or "linear", int_option(spec, "changes", 25, 0, 100, "Possible trend changes")
    if growth not in ("linear", "flat"):
        raise OESError("Unknown trend.")
    E = 0
    if spec.get("easter") == "yes":
        if t is None or name == "years":
            raise OESError("Easter effects need dates, such as 2005-01 or 2005-01-31.")
        E = 8
    tau, mode = spec.get("tau"), spec.get("mode") or "auto"
    tau = None if tau in (None, "", "auto") else float_option(spec, "tau", 0.05, "Flexibility of the trend")
    if tau is not None and tau <= 0:
        raise OESError("The flexibility of the trend must be positive.")
    if mode not in [m for m, _ in MODES]:
        raise OESError("Unknown seasonal form.")
    if mode == "multiplicative" and (v <= 0).any():
        raise OESError("A multiplicative model needs a positive series; choose additive.")
    make = lambda mult, ta, ch=changes, g=growth, ea=E, se=seasons: Model(se, mult, ch, ta, 0.8, ea, name, g)
    sub = lambda a, i: None if a is None else a[i]

    # 2. choose the seasonal form and the flexibility of the trend by rolling-origin cross-validation
    folds = min(int_option(spec, "folds", 5, 2, 20, "Cross-validation origins"), max(1, (n - max(2 * m0, 20)) // max(1, h)) + 3)
    first = max(int(n * 0.5), min(2 * m0 + 2, n - h - 1), 16)
    origins = sorted({int(o) for o in np.linspace(first, n - h, folds)}) if n - h > first else []
    modes = [False, True] if mode == "auto" and (v > 0).all() and seasons else [mode == "multiplicative"]
    taus = [0.01, 0.05, 0.5] if tau is None else [tau]

    def cv(mk, want=False):
        e, lo_hi = [], []
        for o in origins:
            m = mk.fit(v[:o], days[:o], sub(t, slice(0, o)), sub(Z, slice(0, o)))
            ix = slice(o, o + h)
            if want:
                mu, lo, hi = m.simulate(days[ix], sub(t, ix), sub(Z, ix), 300, np.random.default_rng(1))
                lo_hi.append((v[ix] >= lo) & (v[ix] <= hi))
            else:
                mu = m.predict(days[ix], sub(t, ix), sub(Z, ix))[0]
            e.append(v[ix] - mu)
        return np.array(e), np.array(lo_hi)
    specs, best = [], (modes[0], taus[len(taus) // 2])
    if origins and len(modes) * len(taus) > 1:
        sc = {(a, b): float(np.sqrt((cv(make(a, b))[0] ** 2).mean())) for a in modes for b in taus}
        best = min(sc, key=sc.get)
        specs.append(table("Choice of the seasonal form and the trend", ["Seasonal form", "Flexibility of the trend", "RMSE", "Used"], [["Multiplicative" if a else "Additive", b, f(q), "yes" if (a, b) == best else ""] for (a, b), q in sc.items()],
                           f"Forecasts {h} steps ahead from {len(origins)} earlier points of the sample. A larger flexibility allows larger changes in the slope of the trend."))
    mult, ta = best
    B = make(mult, ta)
    m = B.fit(v, days, t, Z)
    specs.append(table("Components of the model", ["Component", "Form", "Terms"],
                       [["Trend", "piecewise linear" if growth == "linear" else "constant", f"{len(m.cp)} possible changes" if growth == "linear" else "1"]] + [[a, "Fourier series", f"{2 * o}"] for a, _, o in seasons] + ([["Easter", "8 days before Easter", "1"]] if E else []) + ([["Regressors", ", ".join(xs), str(len(xs))]] if xs else []),
                       ("Seasonal terms multiply the trend." if mult else "Seasonal terms are added to the trend.") + f" The data are read as {name}."))

    # 3. estimates
    rows, sl = [], m.slopes()
    unit = 365.25 if t is not None else 1.0
    if growth == "linear":
        cpd = [min(int(np.searchsorted(days, m.t0 + c * m.t1)), n - 1) for c in m.cp]
        big = np.abs(m.dl) > max(0.01, 0.1 * np.abs(m.dl).max(initial=0))
        ed = [0] + [c for c, b in zip(cpd, big) if b] + [n - 1]
        ed = sorted(set(ed))
        for a, b in zip(ed, ed[1:]):
            g = (m.trend[b] - m.trend[a]) / (days[b] - days[a]) * unit
            rows.append([labels[a], labels[b], f(m.trend[a]), f(m.trend[b]), f(g), f(100 * g / abs(m.trend[a]), 2) if m.trend[a] else None])
        keep = sorted(range(len(rows)), key=lambda i: -(ed[i + 1] - ed[i]))[:25]
        rows = [rows[i] for i in sorted(keep)]
    est = [table("Trend by segment", ["From", "To", "Trend at start", "Trend at end", f"Change per {'year' if t is not None else 'period'}", "% of start"], rows, "Segments end where the slope of the trend changes noticeably. Dates are the nearest candidate dates, so they are approximate.")] if rows else []
    pos = 0
    for a, pr, o in seasons:
        nm = np.array(m.names) == a
        nn = {"Yearly": 12, "Weekly": 7}.get(a, int(per) if per else 4)
        if a == "Yearly" and name == "quarters":
            nn = 4
        if a == "Weekly":
            base = _dt.date(2024, 1, 1)
            dd = np.array([(pd.Timestamp(base) - t[0]).days + i for i in range(7)], float)
            lb = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            if name == "business days":
                dd, lb = dd[:5], lb[:5]
        elif a == "Yearly":
            mo = [1 + 12 // nn * i for i in range(nn)]
            dd = np.array([(pd.Timestamp(2023, q, 1 if name in ("months", "quarters") else 15) - t[0]).days for q in mo], float)
            lb = (["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"] if nn == 12 else [f"Quarter {i + 1}" for i in range(4)])
        else:
            dd, lb = np.arange(nn) * pr / nn, [f"Position {i + 1}" for i in range(nn)]
        ef = fourier(dd, pr, o) @ m.b[nm]
        est.append(table(f"{a} seasonal effect", ["Period", "Effect, % of the trend" if mult else "Effect"], [[q, f(100 * e if mult else e * m.scale, 3 if mult else 5)] for q, e in zip(lb, ef)], None))
    extra = [i for i, q in enumerate(m.names) if q == "Easter" or q[0] == "x" and q[1:].isdigit()]
    if extra:
        # approximate standard errors: least squares on the active terms
        rr = []
        for i in extra:
            nm, sdv = ("Easter (8 days before)", 1.0) if m.names[i] == "Easter" else (xs[int(m.names[i][1:])], m.zs[int(m.names[i][1:])])
            rr.append([nm, f(100 * m.b[i] / sdv if mult else m.b[i] * m.scale / sdv)])
        est.append(table("Regressors", ["Variable", "Effect of one unit, % of the trend" if mult else "Effect of one unit"], rr, "Penalized estimates; no standard errors are given, because the penalty shrinks them towards zero."))
    rng = np.random.default_rng(int_option(spec, "seed", 0, 0, 10 ** 9, "Random seed"))
    fc = None
    if xs:
        est.append(table("Forecasts", ["Step", "Forecast"], [["–", None]], "Future values of the regressors are not known, so no forecast beyond the sample is made. Remove the regressors to forecast."))
    else:
        ft = ahead(h) if ahead else None
        fd = (ft - t[0]).days.to_numpy(float) if ft is not None else np.arange(n, n + h, dtype=float)
        fl = [f"{x.year}Q{(x.month - 1) // 3 + 1}" if name == "quarters" else str(x.year) if name == "years" else x.strftime("%Y-%m" if name == "months" else "%Y-%m-%d") for x in ft] if ft is not None else [str(n + i + 1) for i in range(h)]
        fc = (*m.simulate(fd, ft, None, 1000, rng), fl)
        est.append(table("Forecasts", ["Date" if t is not None else "Step", "Forecast", "Lower 90%", "Upper 90%"], [[fl[i], f(fc[0][i]), f(fc[1][i]), f(fc[2][i])] for i in range(h)][:60],
                         "Intervals include the error and future changes of the trend, as frequent and as large as in the sample. They leave out the uncertainty of the estimates." + (" The first 60 steps are listed." if h > 60 else "")))

    # 4. diagnostics
    e = m.res
    L = min(max(m0 if m0 <= 60 else 10, 10), n // 5)
    lb_ = acorr_ljungbox(e, lags=[1, L], return_df=True)
    jb = stats.jarque_bera(e)
    diag = [tests_table([test_row(f"Ljung-Box test ({q} lag{'s' if q > 1 else ''})", float(lb_.lb_stat.iloc[i]), float(lb_.lb_pvalue.iloc[i]), "H0: no autocorrelation in the residuals", dist="chi2", df=q) for i, q in enumerate((1, L))] +
                        [test_row("ARCH LM test (5 lags)", *het_arch(e, nlags=5)[:2], "H0: constant residual variance", dist="chi2", df=5), test_row("Jarque-Bera test", float(jb[0]), float(jb[1]), "H0: normal residuals", dist="chi2", df=2)], "Residual diagnostics",
                        "The model has no autoregressive part. If the residuals are autocorrelated, short-term forecasts can be improved with ARIMA.")]
    rob = []
    if origins:
        bm, inside = cv(B, True)
        steps = sorted({1, max(1, h // 4), max(1, h // 2), h})
        diag.append(table("Accuracy of the forecasts by horizon", ["Steps ahead", "RMSE", "MAE", "Inside the 90% interval, %"], [[str(q), f(np.sqrt((bm[:, q - 1] ** 2).mean())), f(np.abs(bm[:, q - 1]).mean()), f(100 * inside[:, q - 1].mean(), 1)] for q in steps] +
                          [["All", f(np.sqrt((bm ** 2).mean())), f(np.abs(bm).mean()), f(100 * inside.mean(), 1)]], f"Forecasts from {len(origins)} earlier points of the sample, each estimated only with the data before it. A good interval contains about 90%."))
        # 5. against benchmarks, on the same origins
        mae0 = np.abs(v[m0:] - v[:-m0]).mean()
        cmp_, base = [], None
        rowsb = [("This model", bm)]
        for nm, fn in (("Seasonal naive" if m0 > 1 else "Last value", _naive), ("Exponential smoothing", _ets), ("ARIMA (0,1,1)" + ("(0,1,1)" if 1 < m0 <= 24 else ""), _arima)):
            try:
                rowsb.append((nm, np.array([v[o:o + h] - fn(v[:o], m0, h) for o in origins])))
            except Exception:
                continue
        for nm, q in rowsb:
            if np.isfinite(q).all():
                act = np.array([v[o:o + h] for o in origins])
                cmp_.append([nm, f(np.sqrt((q ** 2).mean())), f(np.abs(q).mean()), f(100 * np.abs(q / act).mean(), 2) if (act > 0).all() else None, f(np.abs(q).mean() / mae0, 3) if mae0 > 0 else None])
        rob.append(table("Forecasts against standard methods", ["Method", "RMSE", "MAE", "MAPE, %", "MASE"], cmp_, f"The same {len(origins)} starting points and {h} steps ahead for every method. MASE below 1 beats the {'seasonal ' if m0 > 1 else ''}naive forecast inside the sample."))
    al = [("Baseline", B), ("Stiffer trend (flexibility / 5)", make(mult, ta / 5)), ("More flexible trend (flexibility x 5)", make(mult, ta * 5)), ("10 possible trend changes", make(mult, ta, 10))]
    if seasons and (v > 0).all():
        al.append(("Additive seasonal terms" if mult else "Multiplicative seasonal terms", make(not mult, ta)))
    al.append(("Constant trend" if growth == "linear" else "Linear trend", make(mult, ta, g="flat" if growth == "linear" else "linear")))
    rr = []
    for lb, q in al:
        o = q.fit(v, days, t, Z)
        rr.append([lb, f(np.sqrt((o.res ** 2).mean())), f(np.sqrt((cv(q)[0] ** 2).mean())) if origins else None, f(float(o.predict(fd, ft, None)[0][-1])) if fc else None])
    rob.append(table("Robustness of the main results", ["Specification", "RMSE in the sample", "RMSE of the forecasts", f"Forecast, step {h}"], rr, "The forecast errors come from the same earlier starting points."))
    pre = [W.descriptives(d, [y] + xs, labels if spec.get("time") else None), W.unit_root_table(d, [y])[0]]
    if m0 > 1 and n > 3 * m0:
        g = np.arange(n) % m0
        k = np.ones(m0 + (m0 % 2 == 0)); k[[0, -1]] = 0.5 if m0 % 2 == 0 else 1
        k /= k.sum()
        dt = v - np.convolve(np.pad(v, len(k) // 2, mode="edge"), k, "valid")
        F, pF = stats.f_oneway(*[dt[g == j] for j in range(m0)])
        pre.append(tests_table([test_row("F test of seasonality", float(F), float(pF), f"H0: the same mean in all {m0} positions of the cycle, after removing the trend", dist="F", df=(m0 - 1, n - m0))], "Is there a seasonal pattern?"))
    allx = labels + (fc[3] if fc else [])
    pad = lambda a, b=None: list(a) + [None] * (len(allx) - len(a)) if b is None else [None] * n + list(b)
    c1 = chart(f"{y}: data and forecast", allx, [("data", pad(v)), ("model", list(m.fitted) + (list(fc[0]) if fc else []))], band=(([None] * n + list(fc[1])), ([None] * n + list(fc[2]))) if fc else None)
    ch = [c1, chart("Trend", labels, [("trend", m.trend), ("data", v)])]
    for q in est:
        if "seasonal effect" in q["title"]:
            ch.append(chart(q["title"], [r[0] for r in q["rows"]], [("effect", [r[1] for r in q["rows"]])]))
    ch.append(chart("Residuals", labels, [("residual", e)]))
    sm = [stat("Observations", n), stat("Data frequency", name), stat("Seasonal form", "multiplicative" if mult else "additive"), stat("Flexibility of the trend", ta, 3), stat("RMSE in the sample", float(np.sqrt((e ** 2).mean())))]
    if origins:
        sm.append(stat("RMSE of the forecasts", float(np.sqrt((bm ** 2).mean()))))
    return K.paper("prophet", f"Trend and seasonal forecasting: {y}", n, sm, pre, specs, est, diag, rob, ch,
                   ["This is an implementation of the published model of Taylor and Letham (2018), not the Prophet package itself.",
                    "Compare the table of standard methods before using the forecasts: this model is not always the most accurate one."])
