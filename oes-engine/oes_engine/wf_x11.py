"""Seasonal adjustment with the X-11 moving-average method and an ARIMA pre-adjustment.

Written from the published description of the method (Shiskin, Young and Musgrave 1967; Dagum 1980; Findley, Monsell, Bell, Otto
and Chen 1998; Ladiray and Quenneville 2001). It is not the X-13ARIMA-SEATS program of the U.S. Census Bureau.

1. regARIMA   airline model (0,1,1)(0,1,1) with trading-day, leap-year and Easter regressors; the model extends the series.
2. X-11       three passes (B, C, D) of trend, seasonal and irregular estimation, with down-weighting of extreme irregulars.
3. Checks     seasonality tests, quality measures, residual seasonality, sliding spans and revisions.
"""
import datetime as _dt
import math
import re

import numpy as np
from scipy import stats

from . import wf_core as W
from . import wf_kit as K
from .core import OESError, chart, f, float_option, int_option, need, stat, table, tests_table, test_row
from .timeseries import _series_frame


# ---------------------------------------------------------------- moving averages
def henderson(n):
    """Symmetric Henderson weights of n terms (n odd)."""
    m = (n - 1) // 2
    h = m + 2
    j = np.arange(-m, m + 1, dtype=float)
    num = 315 * ((h - 1) ** 2 - j ** 2) * (h ** 2 - j ** 2) * ((h + 1) ** 2 - j ** 2) * (3 * h ** 2 - 16 - 11 * j ** 2)
    return num / (8 * h * (h * h - 1) * (4 * h * h - 1) * (4 * h * h - 9) * (4 * h * h - 25))


def musgrave(w, k, ratio):
    """End weights that use only the first k of the len(w) terms, for a noise-to-trend ratio I/C (Musgrave 1964)."""
    N = len(w)
    D = 4 / (math.pi * max(ratio, 1e-3) ** 2)
    i = np.arange(1, N + 1)
    lost, mid = w[k:], (k + 1) / 2
    return w[:k] + lost.sum() / k + (i[:k] - mid) * D / (1 + k * (k - 1) * (k + 1) / 12 * D) * ((i[k:] - mid) * lost).sum()


def trend_filter(x, n, ratio):
    w, m, T = henderson(n), (n - 1) // 2, len(x)
    out = np.convolve(x, w[::-1], "same") if T >= n else np.full(T, np.nan)
    for s in range(m):                                    # s observations are available after (or before) the point
        q = musgrave(w, m + 1 + s, ratio)
        out[T - 1 - s] = q @ x[T - len(q):]
        out[s] = q @ x[: len(q)][::-1]
    return out


def centered(x, p):
    """2 x p moving average; the p/2 values at each end are missing."""
    w = np.r_[0.5, np.ones(p - 1), 0.5] / p
    out = np.full(len(x), np.nan)
    h = p // 2
    out[h: len(x) - h] = np.convolve(x, w, "valid")
    return out


# seasonal filters: symmetric weights, then the weights with 0, 1, 2 ... later years available (oldest year first)
SEASONAL = {
    "3x3": ([1 / 9, 2 / 9, 3 / 9, 2 / 9, 1 / 9], [[5 / 27, 11 / 27, 11 / 27], [3 / 27, 7 / 27, 10 / 27, 7 / 27]]),
    "3x5": ([1 / 15, 2 / 15, 3 / 15, 3 / 15, 3 / 15, 2 / 15, 1 / 15],
            [[9 / 60, 17 / 60, 17 / 60, 17 / 60], [4 / 60, 11 / 60, 15 / 60, 15 / 60, 15 / 60], [4 / 60, 8 / 60, 13 / 60, 13 / 60, 13 / 60, 9 / 60]]),
    "3x9": ([1 / 27, 2 / 27] + [3 / 27] * 7 + [2 / 27, 1 / 27],
            [[.051, .112, .173, .197, .221, .246], [.028, .092, .144, .160, .176, .192, .208], [.032, .079, .123, .133, .143, .154, .163, .173],
             [.034, .075, .113, .117, .123, .128, .132, .137, .141], [.034, .073, .111, .113, .114, .116, .117, .118, .120, .084]]),
}


def _season_ma(v, kind):
    """Moving average over the years of one month or quarter."""
    n = len(v)
    if kind == "stable":
        return np.full(n, v.mean())
    sym, ends = SEASONAL[kind]
    m, out = len(sym) // 2, np.empty(n)
    for i in range(n):
        a, b = i, n - 1 - i
        if a >= m and b >= m:
            out[i] = np.dot(sym, v[i - m: i + m + 1])
        elif a >= m:
            q = ends[b]; out[i] = np.dot(q, v[n - len(q):])
        elif b >= m:
            q = ends[a]; out[i] = np.dot(q, v[: len(q)][::-1])
        else:                                             # too few years on both sides: shorten the filter
            lo, hi = max(0, i - m), min(n, i + m + 1)
            q = np.array(sym)[lo - i + m: hi - i + m]; out[i] = np.dot(q / q.sum(), v[lo:hi])
    return out


def seasonal_filter(si, p, kinds):
    out = np.empty(len(si))
    for j in range(p):
        out[j::p] = _season_ma(si[j::p], kinds[j] if isinstance(kinds, (list, tuple)) else kinds)
    return out


# ---------------------------------------------------------------- the X-11 decomposition
class X11:
    """Decomposition of a complete series x. pos is the position of the first value in the year (0 = January or first quarter)."""

    def __init__(self, x, p, mult=True, seasonal="auto", trend="auto", lower=1.5, upper=2.5, pos=0, ahead=0):
        self.p, self.mult, self.lower, self.upper, self.pos = p, mult, lower, upper, pos
        self.one = 1.0 if mult else 0.0
        self.x, self.T, self.ahead = np.asarray(x, float), len(x), ahead
        self.last = self.T - ahead                         # observed values; the rest are forecasts
        self.year = (np.arange(self.T) + pos) // p
        self.run(seasonal, trend)

    def div(self, a, b):
        return a / b if self.mult else a - b

    def mul(self, a, b):
        return a * b if self.mult else a + b

    def norm(self, s):
        """Make the factors average one (or zero) over any year."""
        h, c = self.p // 2, centered(s, self.p)
        c[:h], c[-h:] = c[h], c[-h - 1]
        return self.div(s, c)

    def weights(self, irr):
        """Weight of each irregular: 1 inside the lower limit, 0 outside the upper limit (five-year moving standard deviation)."""
        dev = irr - self.one
        yrs = np.unique(self.year)
        full = [y for y in yrs if (self.year == y).sum() == self.p] or list(yrs)
        sd = np.empty(self.T)
        for y in yrs:
            lo = min(max(y - 2, full[0]), max(full[-1] - 4, full[0]))
            d = dev[(self.year >= lo) & (self.year <= lo + 4)]
            s = math.sqrt((d ** 2).mean())
            d = d[np.abs(d) <= 2.5 * s] if s > 0 else d
            sd[self.year == y] = math.sqrt((d ** 2).mean())
        sd = np.maximum(sd, 1e-12)
        return np.clip((self.upper - np.abs(dev) / sd) / (self.upper - self.lower), 0, 1)

    def replace(self, si, w):
        """Extreme SI values become the average of the weighted value and the nearest normal values of the same month."""
        out = si.copy()
        for t in np.flatnonzero(w < 1):
            same = np.arange(t % self.p, self.T, self.p)
            ok = same[(w[same] == 1)]
            a, b = ok[ok < t][-2:], ok[ok > t][:2]
            if len(a) < 2:
                b = ok[ok > t][: 4 - len(a)]
            if len(b) < 2:
                a = ok[ok < t][-(4 - len(b)):]
            near = np.r_[a, b]
            if len(near):
                out[t] = (w[t] * si[t] + si[near].sum()) / (w[t] + len(near))
        return out

    def first(self, x, w=None):
        """Preliminary trend, seasonal factors (3x3) and adjusted series. w: known weights of the extreme values."""
        h = self.p // 2
        si = self.div(x, centered(x, self.p))
        core = slice(h, self.T - h)
        full = si.copy()
        full[:h], full[-h:] = si[self.p: self.p + h], si[-self.p - h: -self.p]      # ends: same months of the next (previous) year
        s = self.norm(seasonal_filter(full, self.p, "3x3"))
        if w is None:
            w = self.weights(np.where(np.isfinite(si), self.div(full, s), self.one))
            full = self.replace(full, w)
            full[:h], full[-h:] = full[self.p: self.p + h], full[-self.p - h: -self.p]
            s = self.norm(seasonal_filter(full, self.p, "3x3"))
        return self.div(x, s)

    def trend(self, a, choice):
        """Henderson trend; the length follows from the noise-to-trend ratio of a first pass."""
        base = 13 if self.p == 12 else 5
        c = trend_filter(a, base, 3.5 if self.p == 12 else 1.0)
        self.ic = self.ratio(self.div(a, c)[: self.last], c[: self.last])
        if choice == "auto":
            n = (9 if self.ic < 1 else 13 if self.ic < 3.5 else 23) if self.p == 12 else (5 if self.ic < 1 else 7)
        else:
            n = int(choice)
        self.nt = n
        return trend_filter(a, n, {5: 0.1, 7: 4.5, 9: 1.0, 13: 3.5, 23: 4.5}.get(n, 3.5))

    def change(self, v, k=1):
        return float(np.mean(np.abs(v[k:] / v[:-k] - 1))) if self.mult else float(np.mean(np.abs(v[k:] - v[:-k])))

    def ratio(self, i, c):
        return self.change(i) / max(self.change(c), 1e-300)

    def moving_ratio(self, si):
        """Global moving seasonality ratio I/S by month, on complete years (Lothian 1984)."""
        top = bot = 0.0
        for j in range(self.p):
            v = si[j::self.p]
            e = np.r_[np.full(3, v[:3].mean()), v, np.full(3, v[-3:].mean())]
            s = np.convolve(e, np.ones(7) / 7, "valid")
            top += np.abs(np.diff(self.div(v, s))).sum(); bot += np.abs(np.diff(s)).sum()
        return top / max(bot, 1e-300)

    def choose(self, si):
        si = si[: self.last]
        n = len(si) // self.p
        self.msr = self.moving_ratio(si)
        for drop in range(6):
            m = n - drop
            if m < 5:
                break
            r = self.moving_ratio(si[: m * self.p])
            if r < 2.5:
                return "3x3"
            if 3.5 < r < 5.5:
                return "3x5"
            if r > 6.5:
                return "3x9"
        return "3x5"

    def run(self, seasonal, trend):
        yrs = self.T // self.p
        user = seasonal if seasonal != "auto" else None
        if yrs < 5 and not user:
            user = "stable"
        sec = user or "3x5"
        x = self.x
        clean = x
        for part in ("B", "C"):
            a = self.first(clean, None if part == "B" else 1)
            c = self.trend(a, trend)
            si = self.div(clean, c)
            if part == "B":
                s = self.norm(seasonal_filter(si, self.p, sec))
                si = self.replace(si, self.weights(self.div(si, s)))
            s = self.norm(seasonal_filter(si, self.p, sec))
            a = self.div(x, s)
            c = self.trend(self.div(clean, s), trend)
            irr = self.div(a, c)
            w = self.weights(irr)
            mod = 1 + w * (irr - 1) if self.mult else w * irr
            clean = self.mul(self.mul(c, s), mod)           # the series without its extreme irregulars
        self.w = w
        a = self.first(clean, 1)
        c = self.trend(a, trend)
        self.si = self.div(x, c)                            # unmodified seasonal-irregular ratios, used by the tests
        good = self.replace(self.si, w)
        self.good = good
        self.filter = user or self.choose(good)
        self.msr = getattr(self, "msr", None) or self.moving_ratio(good[: self.last])
        self.s = self.norm(seasonal_filter(good, self.p, self.filter))
        self.a = self.div(x, self.s)
        self.c = self.trend(self.div(clean, self.s), trend)
        self.i = self.div(self.a, self.c)


# ---------------------------------------------------------------- calendar
def parse_dates(labels, p):
    """(year, position) of every label, or None when the labels are not dates."""
    out = []
    for s in labels:
        s = str(s).strip()
        q = re.match(r"^(\d{4})[\s\-:]*[Qq]([1-4])$", s)
        m = re.match(r"^(\d{4})[\-/:.mM ]+(\d{1,2})(?:[\-/ T].*)?$", s)
        if q and p == 4:
            out.append((int(q[1]), int(q[2]) - 1))
        elif m and 1 <= int(m[2]) <= 12:
            out.append((int(m[1]), int(m[2]) - 1 if p == 12 else (int(m[2]) - 1) // 3))
        else:
            return None
    return out


def easter(y):
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    return _dt.date(y, (h + l - 7 * m + 114) // 31, (h + l - 7 * m + 114) % 31 + 1)


def _easter_share(y, j, p, w=8):
    e = easter(y)
    d = [e - _dt.timedelta(days=k) for k in range(1, w + 1)]
    return sum((t.month - 1 if p == 12 else (t.month - 1) // 3) == j for t in d) / w


def calendar(dates, p, which):
    """Trading-day (weekdays against weekends), leap-year and Easter regressors, each with a long-run mean of zero."""
    names, cols = [], []
    if which in ("td", "both"):
        td, ly = [], []
        for y, j in dates:
            ms = [j + 1] if p == 12 else [3 * j + 1, 3 * j + 2, 3 * j + 3]
            wk = we = 0
            for m in ms:
                n = ((_dt.date(y + (m == 12), m % 12 + 1, 1)) - _dt.date(y, m, 1)).days
                s = _dt.date(y, m, 1).weekday()
                k = sum((s + i) % 7 >= 5 for i in range(n)); we += k; wk += n - k
            leap = (y % 4 == 0 and y % 100 != 0) or y % 400 == 0
            td.append(wk - 2.5 * we)
            ly.append((0.75 if leap else -0.25) if 2 in ms else 0.0)
        names += ["Trading day (weekdays against weekends)", "Leap year"]; cols += [td, ly]
    if which in ("easter", "both"):
        mean = [np.mean([_easter_share(y, j, p) for y in range(1900, 2100)]) for j in range(p)]
        names.append("Easter (8 days before)"); cols.append([_easter_share(y, j, p) - mean[j] for y, j in dates])
    return names, np.array(cols, float).T if cols else np.empty((len(dates), 0))


# ---------------------------------------------------------------- airline model
def _dd(z, p):
    z = z[1:] - z[:-1]
    return z[p:] - z[:-p]


def airline(z, p, X=None, start=None, fixed=False):
    """(0,1,1)(0,1,1) model of z with regressors X, estimated on the differenced series."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    import warnings
    w = _dd(z, p)
    scale = w.std() or 1.0
    ex = _dd(X, p) if X is not None and X.shape[1] else None
    m = SARIMAX(w / scale, exog=ex, order=(0, 0, 1), seasonal_order=(0, 0, 1, p), trend=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.smooth(start) if fixed else m.fit(start_params=start, disp=0, maxiter=200)
    k = 0 if ex is None else ex.shape[1]
    # the likelihood is that of w / scale; return it to the units of w
    ll = float(r.llf) - len(w) * math.log(scale)
    return {"res": r, "k": k, "scale": scale, "ll": ll, "n": len(w), "params": np.asarray(r.params), "beta": np.asarray(r.params)[:k] * scale,
            "aicc": -2 * ll + 2 * (k + 3) * len(w) / (len(w) - k - 4)}


def extend(z, m, p, h):
    """h forecasts of the calendar-adjusted series z from the fitted model."""
    if not h:
        return z
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    q = SARIMAX(_dd(z, p) / m["scale"], order=(0, 0, 1), seasonal_order=(0, 0, 1, p)).filter(m["params"][m["k"]:])
    out = list(z)
    for v in np.asarray(q.forecast(h)) * m["scale"]:
        out.append(v + out[-1] + out[-p] - out[-p - 1])
    return np.array(out)


# ---------------------------------------------------------------- tests
def seasonality_tests(d):
    """Stable (one-way) and moving (two-way) seasonality tests on the SI ratios, and the combined measure M7."""
    p, si = d.p, d.si[: d.last]
    g = [si[j::p] for j in range(p)]
    F1, p1 = stats.f_oneway(*g)
    kw, pk = stats.kruskal(*g)
    s = (-d.pos) % p
    Y = np.abs(si[s: s + (len(si) - s) // p * p].reshape(-1, p) - d.one)
    N, J = Y.shape
    gm = Y.mean()
    ssy = J * ((Y.mean(1) - gm) ** 2).sum()
    sse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm) ** 2).sum()
    F2 = (ssy / (N - 1)) / (sse / ((N - 1) * (J - 1)))
    p2 = float(stats.f.sf(F2, N - 1, (N - 1) * (J - 1)))
    t1, t2 = 7 / F1, 3 * F2 / F1
    m7 = math.sqrt((t1 + t2) / 2)
    if p1 >= 0.001 or (p2 < 0.05 and m7 >= 1):
        v = "not present"
    elif t1 >= 1 or t2 >= 1 or pk >= 0.001:
        v = "probably not present"
    else:
        v = "present"
    return dict(F1=float(F1), p1=float(p1), d1=(p - 1, len(si) - p), kw=float(kw), pk=float(pk), F2=float(F2), p2=p2, d2=(N - 1, (N - 1) * (J - 1)), m7=m7, verdict=v)


def residual_season(a, p, log):
    """F test of period dummies and the QS test on the differenced series."""
    z = np.diff(np.log(a) if log else a)
    n, j = len(z), np.arange(len(z)) % p
    F, pf = stats.f_oneway(*[z[j == k] for k in range(p)])
    e = z - z.mean()
    r = [float((e[k:] * e[:-k]).sum() / (e * e).sum()) for k in (p, 2 * p)]
    qs = n * (n + 2) * (r[0] ** 2 / (n - p) + max(0, r[1]) ** 2 / (n - 2 * p)) if r[0] > 0 else 0.0
    return float(F), float(pf), (p - 1, n - p), qs, float(stats.chi2.sf(qs, 2))


def adc(i):
    s = np.sign(np.diff(i)); s = s[s != 0]
    return (len(s)) / (1 + np.count_nonzero(np.diff(s)))


# ---------------------------------------------------------------- the workflow
MODES = [["auto", "Automatic"], ["multiplicative", "Multiplicative"], ["additive", "Additive"]]
FILTERS = [["auto", "Automatic (I/S ratio)"], ["3x3", "3x3"], ["3x5", "3x5"], ["3x9", "3x9"], ["stable", "Stable (average of all years)"]]
CALENDAR = [["auto", "Automatic (AICc)"], ["none", "None"], ["td", "Trading day and leap year"], ["easter", "Easter"], ["both", "Trading day, leap year and Easter"]]


def x11(df, spec):
    y = need(spec, "y", "series")
    d, labels = _series_frame(df, spec, [y])
    x = d[y].to_numpy(float)
    n = len(x)
    p = int_option(spec, "period", 12, 4, 12, "Seasonal period")
    if p not in (4, 12):
        raise OESError("The X-11 method is for quarterly (4) or monthly (12) data. For another period use the STL decomposition.")
    if n < 4 * p + 1:
        raise OESError(f"The series is too short: X-11 needs more than four years ({4 * p + 1} observations), and this one has {n}.")
    if np.ptp(x) == 0:
        raise OESError(f"{y} is constant, so there is nothing to adjust.")
    dates = parse_dates(labels, p)
    if dates and any((b[0] * p + b[1]) - (a[0] * p + a[1]) != 1 for a, b in zip(dates, dates[1:])):
        gap = next(i for i, (a, b) in enumerate(zip(dates, dates[1:])) if (b[0] * p + b[1]) - (a[0] * p + a[1]) != 1)
        raise OESError(f"The dates are not consecutive {'months' if p == 12 else 'quarters'}: {labels[gap]} is followed by {labels[gap + 1]}. Fill missing periods first and check the seasonal period.")
    pos = dates[0][1] if dates else 0
    lower, upper = float_option(spec, "lower", 1.5, "Lower sigma limit"), float_option(spec, "upper", 2.5, "Upper sigma limit")
    if lower <= 0:
        raise OESError("The sigma limits must be positive.")
    if upper <= lower:
        raise OESError("The upper sigma limit must be larger than the lower one.")
    seas, trend = spec.get("seasonal") or "auto", str(spec.get("trend") or "auto")
    if seas not in [v for v, _ in FILTERS]:
        raise OESError("Unknown seasonal filter.")
    if trend != "auto" and trend not in ("5", "7", "9", "13", "23"):
        raise OESError("Unknown trend filter.")
    cal, h = spec.get("calendar") or "auto", int_option(spec, "ahead", p, 0, 36, "Forecasts used to extend the series")
    if cal not in [v for v, _ in CALENDAR]:
        raise OESError("Unknown calendar option.")
    if not dates and cal not in ("auto", "none"):
        raise OESError("Calendar effects need dates such as 2005-01 or 2005Q1 in the time column.")

    # multiplicative or additive: the likelihood of the airline model in logs and in levels
    mode, choice = spec.get("mode") or "auto", []
    if mode not in ("auto", "multiplicative", "additive"):
        raise OESError("Choose automatic, multiplicative or additive.")
    if mode == "multiplicative" and (x <= 0).any():
        raise OESError("A multiplicative adjustment needs a positive series; choose additive.")
    base = {}
    if (x > 0).all():
        base["multiplicative"] = airline(np.log(x), p)
        jac = 2 * np.log(x)[p + 1:].sum()                   # change of variable: likelihood of the level of the series
        base["multiplicative"]["aicc_x"] = base["multiplicative"]["aicc"] + jac
    base["additive"] = airline(x, p)
    base["additive"]["aicc_x"] = base["additive"]["aicc"]
    if mode == "auto":
        mode = min(base, key=lambda k: base[k]["aicc_x"] - (2 if k == "multiplicative" else 0))
    mult = mode == "multiplicative"
    spec_tabs = [table("Choice of decomposition", ["Decomposition", "AICc of the airline model", "Used"], [[k.capitalize(), f(base[k]["aicc_x"], 2), "yes" if k == mode else ""] for k in base],
                       "The AICc of the model in logs includes the change of variable, so both rows refer to the level of the series." + (" The logarithm is preferred unless the additive model is better by more than 2." if (spec.get("mode") or "auto") == "auto" else ""))]
    z = np.log(x) if mult else x

    # calendar effects
    fits = {"none": (base[mode], [], np.empty((n, 0)))}
    if dates and cal != "none":
        for k in (("td", "easter", "both") if cal == "auto" else (cal,)):
            nm, X = calendar(dates, p, k)
            ok = [j for j in range(X.shape[1]) if np.std(_dd(X[:, j], p)) > 1e-8]
            if ok:
                fits[k] = (airline(z, p, X[:, ok]), [nm[j] for j in ok], X[:, ok])
        if len(fits) > 1:
            lab = dict(CALENDAR)
            use = min(fits, key=lambda k: fits[k][0]["aicc"] - (2 if k == "none" else 0)) if cal == "auto" else cal
            spec_tabs.append(table("Choice of calendar effects", ["Regressors", "AICc", "Used"], [[lab[k], f(v[0]["aicc"], 2), "yes" if k == use else ""] for k, v in fits.items()], "Airline model with each set of calendar regressors; smaller is better." + (" Calendar effects are used only if they improve the AICc by more than 2." if cal == "auto" else "")))
        else:
            use = "none"
    else:
        use = "none"
    m, cnames, X = fits[use]
    cal_eff = X @ m["beta"] if cnames else np.zeros(n)
    unc = z - cal_eff
    back = np.exp if mult else (lambda v: v)

    def decompose(zz, seasonal=seas, ahead=h, model=m, start=pos, tf=trend):
        return X11(back(extend(zz, model, p, ahead)), p, mult, seasonal, tf, lower, upper, start, ahead)
    D = decompose(unc)
    cut = slice(0, n)
    adj, tr, irr = D.a[cut], D.c[cut], D.i[cut]

    # 3. estimation
    r = m["res"]
    lab_p = [*cnames, "Moving average (lag 1)", f"Seasonal moving average (lag {p})"]
    se = np.asarray(r.bse)
    rows = []
    for j, nm in enumerate(lab_p):
        sc = m["scale"] if j < m["k"] else 1.0
        b, s = float(m["params"][j]) * sc, float(se[j]) * sc
        t = b / s if s > 0 else float("nan")
        rows.append([nm, f(b, 5), f(s, 5), f(t, 3), f(2 * stats.norm.sf(abs(t)), 4)])
    est = [table("ARIMA model used to extend the series", ["Variable", "Coef.", "Std. err.", "z", "P>|z|"], rows,
                 f"Airline model (0,1,1)(0,1,1){p} of the {'logarithm of the ' if mult else ''}series, by maximum likelihood on the differenced data. {h} forecasts extend the series" + (", so that fewer one-sided averages are needed at its end." if h else ": no extension is used."))]
    names = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"] if p == 12 else ["Quarter 1", "Quarter 2", "Quarter 3", "Quarter 4"]
    if not dates:
        names = [f"Position {j + 1}" for j in range(p)]
    j_of = (np.arange(n) + pos) % p
    fut = D.s[n:n + p] if h >= p else None
    fj = (np.arange(n, n + p) + pos) % p
    est.append(table("Seasonal factors", ["Period", "Mean", "Minimum", "Maximum", "Last year"] + (["Next year"] if fut is not None else []),
                     [[names[j], f(D.s[cut][j_of == j].mean(), 4), f(D.s[cut][j_of == j].min(), 4), f(D.s[cut][j_of == j].max(), 4), f(D.s[cut][j_of == j][-1], 4)] + ([f(float(fut[fj == j][0]), 4)] if fut is not None else []) for j in range(p)],
                     f"{'Ratios to the trend: 1.10 means 10% above it' if mult else 'Differences from the trend, in units of the series'}. Seasonal filter {D.filter}, Henderson trend filter of {D.nt} terms."))
    ex = [t for t in np.argsort(D.w[cut]) if D.w[t] < 1]
    if ex:
        ex = sorted(ex[:15])
        est.append(table("Extreme values", ["Date", "Irregular", "Weight"], [[labels[t], f(irr[t], 4), f(D.w[t], 3)] for t in ex],
                         f"{int((D.w[cut] < 1).sum())} of {n} irregulars lie outside {lower:g} standard deviations and get a weight below 1 in the estimation of trend and seasonal factors" + ("; the 15 with the smallest weights are listed" if (D.w[cut] < 1).sum() > 15 else "") + ". They stay in the adjusted series."))

    # 4. diagnostics
    T = seasonality_tests(D)
    F, pf, df_, qs, pq = residual_season(adj, p, mult)
    F0, pf0, _, qs0, pq0 = residual_season(back(unc), p, mult)
    diag = [tests_table([test_row("Stable seasonality (F)", T["F1"], T["p1"], "H0: the seasonal-irregular ratios have the same mean in every period", dist="F", df=T["d1"]),
                         test_row("Stable seasonality (Kruskal-Wallis)", T["kw"], T["pk"], "H0: the ratios have the same distribution in every period", dist="chi2", df=p - 1),
                         test_row("Moving seasonality (F)", T["F2"], T["p2"], "H0: the size of the seasonal pattern is the same in every year", dist="F", df=T["d2"])], "Is there seasonality before the adjustment?",
                        f"Combined result: identifiable seasonality is {T['verdict']} (M7 = {T['m7']:.3f}; below 1 is acceptable)."),
            tests_table([test_row("F test of period dummies, adjusted series", F, pf, "H0: no seasonality left in the change of the adjusted series", dist="F", df=df_),
                         test_row("QS test, adjusted series", qs, pq, "H0: no positive autocorrelation at the seasonal lags", dist="chi2", df=2),
                         test_row("QS test, original series", qs0, pq0, "H0: no positive autocorrelation at the seasonal lags", dist="chi2", df=2)], "Is seasonality left after the adjustment?",
                        "The p-values are approximate, because the adjusted series is estimated.")]
    ov = np.array([D.change(v[cut], 3 if p == 12 else 1) ** 2 for v in (D.i, D.c, D.s)])
    ic, isr, ad = D.ratio(irr, tr), D.msr, adc(irr)
    N1 = n - 1
    m4 = abs(N1 / ad - 2 * N1 / 3) / math.sqrt((16 * n - 29) / 90) / 2.577
    q = [["M1", f"Irregular share of the change over {'3 months' if p == 12 else '1 quarter'}, % (limit 10)", 100 * ov[0] / ov.sum(), 10 * ov[0] / ov.sum()],
         ["M3", f"Irregular against trend change, I/C (limit {'3' if p == 12 else '1'})", ic, (ic - 1) / 2 if p == 12 else (ic - 1 / 3) / (2 / 3)],
         ["M4", "Average duration of run of the irregular (1.5 if random)", ad, m4],
         ["M6", "Irregular against seasonal change, I/S (limit 1.5 to 6.5; for the 3x5 filter)", isr, abs(isr - 4) / 2.5],
         ["M7", "Stable against moving seasonality", T["m7"], T["m7"]]]
    diag.append(table("Quality measures", ["Measure", "Meaning", "Value", "Index", "Below 1"], [[a, b, f(v, 3), f(min(3, max(0, i)), 3), "yes" if i < 1 else "no"] for a, b, v, i in q],
                      "Indexes between 0 and 3 in the definitions of Lothian and Morry (1978); values below 1 are acceptable. Only these five of the eleven published measures are computed, so no overall Q is given."))

    # 5. robustness: other settings, sliding spans, revisions
    def dist(o):
        a = o.a[cut] if isinstance(o, X11) else o
        v = 100 * np.abs(a / adj - 1) if mult else np.abs(a - adj)
        return a, float(v.mean()), float(v.max())
    un = "%" if mult else "units"
    alts = [("Baseline", lambda: D)] + [(f"Seasonal filter {k}", lambda k=k: decompose(unc, seasonal=k)) for k in ("3x3", "3x5", "3x9", "stable") if k != D.filter]
    if h:
        alts.append(("No forecast extension", lambda: decompose(unc, ahead=0)))
    if cnames:
        alts.append(("No calendar effects", lambda: decompose(z, model=base[mode])))

    def stl():
        from statsmodels.tsa.seasonal import STL
        return back(unc - np.asarray(STL(unc, period=p, robust=True).fit().seasonal))
    alts.append(("STL (robust)", stl))
    rr = []
    for lb, fn in alts:
        a, av, mx = dist(fn())
        R = residual_season(a, p, mult)
        rr.append([lb, f(av, 3), f(mx, 3), f(R[1], 4), f(R[4], 4)])
    rob = [table("Robustness of the main results", ["Specification", f"Mean difference, {un}", f"Largest difference, {un}", "Residual F, p", "QS, p"], rr,
                 "Absolute difference of the adjusted series from the baseline, and the two tests for seasonality left in it.")]
    notes = ["This is an implementation of the published X-11 method. It has not been compared with the output of X-13ARIMA-SEATS, the program that statistical agencies use, and small differences from it are expected.",
             "The irregular is not smoothed away: it stays in the adjusted series. Use the trend for a smoother line."]
    if T["verdict"] != "present":
        notes.insert(0, f"Identifiable seasonality is {T['verdict']} in this series: use the original series unless there is another reason to adjust it.")
    # sliding spans: four overlapping spans that start one year apart
    span = min((8 if D.filter in ("3x5", "auto") else 6 if D.filter == "3x3" else 11) * p, n - 3 * p)
    if span >= 5 * p:
        S, A = np.full((4, n), np.nan), np.full((4, n), np.nan)
        for k in range(4):
            a0 = n - span - (3 - k) * p
            o = decompose(unc[a0:a0 + span], start=(pos + a0) % p)
            S[k, a0:a0 + span], A[k, a0:a0 + span] = o.s[:span], o.a[:span]
        two = np.isfinite(S).sum(0) >= 2

        def spread(M):
            v = np.nanmax(M[:, two], 0), np.nanmin(M[:, two], 0)
            return 100 * (v[0] - v[1]) / v[1] if mult else (v[0] - v[1])
        if mult:
            g = A[:, 1:] / A[:, :-1]
            t2 = np.isfinite(g).sum(0) >= 2
            gm = 100 * (np.nanmax(g[:, t2], 0) - np.nanmin(g[:, t2], 0))
            s1 = spread(S)
            rob.append(table("Sliding spans", ["Estimate", "Compared", "Unstable, %", "Guide", "Largest difference, %"],
                             [["Seasonal factors", int(two.sum()), f(100 * (s1 > 3).mean(), 1), "below 15 good, above 25 poor", f(s1.max(), 2)],
                              [("Month" if p == 12 else "Quarter") + "-to-" + ("month" if p == 12 else "quarter") + " changes", int(t2.sum()), f(100 * (gm > 3).mean(), 1), "below 40", f(gm.max(), 2)]],
                             f"Four spans of {span // p} years that start one year apart are adjusted separately. An estimate is unstable if it differs by more than 3% between spans (Findley, Monsell, Shulman and Pugh 1990)."))
    # revisions: the first estimate of each recent value against the estimate from the full series
    back_n = min(3 * p, n - 5 * p)
    if back_n >= p:
        rv = {0: [], 1: [], p: []}
        ends = range(n - back_n, n)
        for e in ends:
            o = decompose(unc[: e + 1])
            for L in rv:
                if e - L >= n - back_n - L and e - L >= 0:
                    rv[L].append((100 * (D.a[e - L] / o.a[e - L] - 1)) if mult else D.a[e - L] - o.a[e - L])
        rob.append(table("Revisions of the adjusted series", ["Estimate made", f"Mean absolute revision, {un}", f"Mean revision, {un}", f"Largest, {un}"],
                         [[("In the same period" if L == 0 else "One period later" if L == 1 else "One year later"), f(np.mean(np.abs(v)), 3), f(np.mean(v), 3), f(np.max(np.abs(v)), 3)] for L, v in rv.items()],
                         f"Each of the last {back_n} periods is adjusted with the data available at the time (ARIMA coefficients of the full sample) and compared with the adjustment of the full series."))
    cols = ["Date", "Original", "Seasonal factor"] + (["Calendar effect"] if cnames else []) + ["Seasonally adjusted", "Trend", "Irregular"]
    ce = back(cal_eff)
    dig = 4 if mult else 5
    full = table("Adjusted series, all observations", cols, [[labels[t], f(x[t]), f(D.s[t], dig)] + ([f(ce[t], dig)] if cnames else []) + [f(adj[t]), f(tr[t]), f(irr[t], dig)] for t in range(n)],
                 "Use the CSV download to work with the adjusted series in other models.")
    est.append(full)
    pre = [W.descriptives(d, [y], labels if spec.get("time") else None)]
    ch = [chart(f"{y}: original and seasonally adjusted", labels, [("original", x), ("seasonally adjusted", adj)]),
          chart("Trend and seasonally adjusted series", labels, [("seasonally adjusted", adj), ("trend", tr)]),
          chart("Seasonal factors over time", labels, [("seasonal factor", D.s[cut])]),
          chart("Mean seasonal factor by period", names, [("factor", [D.s[cut][j_of == j].mean() for j in range(p)])], kind="line"),
          chart("Irregular", labels, [("irregular", irr)])]
    summ = [stat("Observations", n), stat("Decomposition", mode), stat("Seasonal filter", D.filter), stat("Trend filter", f"Henderson {D.nt}"), stat("M7", T["m7"], 3), stat("Seasonality", T["verdict"]), stat("Residual seasonality p-value", pf, 4)]
    return K.paper("x11", f"Seasonal adjustment (X-11): {y}", n, summ, pre, spec_tabs, est, diag, rob, ch, notes)
