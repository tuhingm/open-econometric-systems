#!/usr/bin/env python3
"""Simulate the example datasets of the 2027 workflows. TRUTH records the parameter each design should recover.

    python tools/make_examples_2027.py /path/to/website/oes/examples
"""
import pathlib
import sys

import numpy as np
import pandas as pd

GEN, TRUTH = {}, {}


def gen(mid, value=None):
    def deco(fn):
        GEN[mid] = fn
        if value is not None:
            TRUTH[mid] = value          # (label of the summary tile, true value, tolerance)
        return fn
    return deco


@gen("ppml_gravity", ("ln_dist (PPML)", -0.8, 0.08))
def _(r):
    C, T = 25, 6
    dist = np.abs(r.uniform(0, 10, C)[:, None] - r.uniform(0, 10, C)[None, :]) + r.uniform(0.2, 1, (C, C))
    fe_x, fe_m = r.normal(0, 0.7, (C, T)), r.normal(0, 0.7, (C, T))
    rta = r.random((C, C)) < 0.25
    rows = []
    for t in range(T):
        rta = rta | (r.random((C, C)) < 0.05)
        for i in range(C):
            for j in range(C):
                if i != j:
                    mu = np.exp(2 + fe_x[i, t] + fe_m[j, t] - 0.8 * np.log(dist[i, j]) + 0.3 * rta[i, j])
                    rows.append((f"C{i:02d}", f"C{j:02d}", 2000 + t, round(float(r.poisson(mu * r.gamma(2, 0.5))), 1), round(float(np.log(dist[i, j])), 5), int(rta[i, j])))
    return pd.DataFrame(rows, columns=["exporter", "importer", "year", "trade", "ln_dist", "rta"])


def _staggered(r, effect, N=150, T=12):
    g = r.choice([5, 7, 9, 99], N)
    a, lam = r.normal(0, 1, N), np.cumsum(r.normal(0.2, 0.2, T))
    rows = [(i, 2000 + t, round(float(a[i] + lam[t] + effect * (t >= g[i]) + r.normal(0, 0.7)), 5), int(t >= g[i])) for i in range(N) for t in range(T)]
    return pd.DataFrame(rows, columns=["unit", "year", "y", "d"])


@gen("did_imputation", ("ATT", 2.0, 0.2))
def _(r):
    return _staggered(r, 2.0)


@gen("did_stacked", ("ATT", 1.5, 0.2))
def _(r):
    return _staggered(r, 1.5)


@gen("did_switching", ("DID_M", 1.0, 0.2))
def _(r):
    N, T = 200, 10
    a, lam = r.normal(0, 1, N), r.normal(0, 0.5, T)
    rows = []
    for i in range(N):
        d = int(r.random() < 0.3)
        for t in range(T):
            if t and r.random() < 0.12:
                d = 1 - d
            rows.append((i, 2000 + t, round(float(a[i] + lam[t] + 1.0 * d + r.normal(0, 0.6)), 5), d))
    return pd.DataFrame(rows, columns=["unit", "year", "y", "d"])


@gen("did_continuous", ("ATT per unit of dose", 0.5, 0.12))
def _(r):
    N, T = 500, 4
    dose = np.where(r.random(N) < 0.3, 0.0, r.uniform(0.5, 4, N))
    a = r.normal(0, 1, N)
    rows = [(i, 2000 + t, round(float(a[i] + 0.3 * t + 0.5 * dose[i] * (t >= 2) + r.normal(0, 0.5)), 5), round(float(dose[i]), 4), int(t >= 2)) for i in range(N) for t in range(T)]
    return pd.DataFrame(rows, columns=["unit", "year", "y", "dose", "post"])


@gen("rkd", ("Estimate", 0.8, 0.35))
def _(r):
    n = 20000
    v = r.uniform(-1, 1, n)
    b = 2 + 1.5 * np.minimum(v, 0) + 0.2 * np.maximum(v, 0) + r.normal(0, 0.02, n)
    y = 1 + 0.8 * b + 0.4 * v + r.normal(0, 0.15, n)
    return pd.DataFrame({"v": v.round(5), "benefit": b.round(5), "y": y.round(5)})


@gen("bunching")
def _(r):
    n = 40000
    z = r.normal(105, 25, n)
    move = (z > 100) & (z < 104) & (r.random(n) < 0.8)
    z = np.where(move, 100 + r.normal(0, 0.7, n), z)
    return pd.DataFrame({"income": z.round(3), "id": np.arange(n)})


@gen("cic", ("Mean effect", 1.0, 0.15))
def _(r):
    n = 1500
    rows = []
    for g in (0, 1):
        for p in (0, 1):
            u = r.normal(0.4 * g, 1, n)
            y = 2 + 0.5 * p + (1 + 0.2 * p) * u + 1.0 * g * p
            rows += [(round(float(v), 5), g, p) for v in y]
    return pd.DataFrame(rows, columns=["y", "treated", "post"])


@gen("mte", ("ATE", 1.0, 0.35))
def _(r):
    n = 6000
    x, z, v = r.normal(0, 1, n), r.normal(0, 1.5, n), r.normal(0, 1, n)
    d = (0.3 * x + z - v > 0).astype(int)
    y = 0.5 * x + d * (1.0 - 0.5 * v) + 0.4 * v + r.normal(0, 0.5, n)
    return pd.DataFrame({"y": y.round(5), "d": d, "z": z.round(5), "x": x.round(5)})


@gen("diff_disc", ("Estimate", 1.0, 0.25))
def _(r):
    n = 8000
    v, p = r.uniform(-1, 1, n), r.integers(0, 2, n)
    y = 1 + 0.6 * v + 0.7 * (v >= 0) + 1.0 * p * (v >= 0) + 0.2 * p + r.normal(0, 0.5, n)
    return pd.DataFrame({"v": v.round(5), "post": p, "y": y.round(5)})


def _var2(r, E, A=np.array([[0.5, 0.1], [0.0, 0.6]])):
    y = np.zeros_like(E)
    for t in range(1, len(E)):
        y[t] = A @ y[t - 1] + E[t]
    return y


B0 = np.array([[1.0, 0.3], [0.5, 1.0]])


@gen("svar_het", ("Impact of shock 1 on b", 0.5, 0.12))
def _(r):
    n = 1200
    high = (np.arange(n) // 100) % 2
    e = r.normal(0, 1, (n, 2)) * np.where(high[:, None] == 1, [3.0, 1.3], [1.0, 1.0])
    y = _var2(r, e @ B0.T)
    return pd.DataFrame({"t": np.arange(n), "a": y[:, 0].round(5), "b": y[:, 1].round(5), "high": high})


@gen("svar_ica", ("Impact of shock 1 on b", 0.5, 0.2))
def _(r):
    n = 1200
    e = r.standard_t(4, (n, 2)) / np.sqrt(2)
    y = _var2(r, e @ B0.T)
    return pd.DataFrame({"t": np.arange(n), "a": y[:, 0].round(5), "b": y[:, 1].round(5)})


@gen("svar_hist")
def _(r):
    n = 300
    y = _var2(r, r.normal(0, 1, (n, 2)) @ np.linalg.cholesky([[1, 0.5], [0.5, 1]]).T)
    return pd.DataFrame({"t": np.arange(n), "a": y[:, 0].round(5), "b": y[:, 1].round(5)})


@gen("har", ("Persistence", 0.9, 0.08))
def _(r):
    n = 2500
    x = np.zeros(n)
    for t in range(22, n):
        x[t] = 0.1 * 0 + 0.4 * x[t - 1] + 0.3 * x[t - 5:t].mean() + 0.2 * x[t - 22:t].mean() + r.normal(0, 0.4)
    return pd.DataFrame({"t": np.arange(n), "rv": np.exp(x).round(6)})


@gen("garch_midas", ("alpha + beta", 0.93, 0.05))
def _(r):
    months, D = 180, 21
    rv, ret, g, z2 = [1.0 * D] * 12, [], 1.0, 1.0
    k = np.arange(1, 13) / 13
    w = (1 - k) ** 3
    w /= w.sum()
    for m in range(months):
        tau = 0.3 + 0.7 / D * float(w @ np.array(rv[-12:][::-1]))
        s = 0.0
        for _d in range(D):
            g = (1 - 0.08 - 0.85) + 0.08 * z2 + 0.85 * g
            e = r.normal()
            x = np.sqrt(tau * g) * e
            z2 = g * e * e
            ret.append((m, x))
            s += x * x
        rv.append(s)
    return pd.DataFrame({"t": np.arange(len(ret)), "month": [m for m, _ in ret], "ret": np.round([x for _, x in ret], 6)})


@gen("nkpc", ("Forward weight", 0.6, 0.2))
def _(r):
    n, gf, gb, k = 1200, 0.6, 0.35, 0.3
    p1, p2 = 1.3, -0.6          # an AR(2) activity variable: with AR(1) the forward weight is not identified
    x = np.zeros(n)
    for t in range(2, n):
        x[t] = p1 * x[t - 1] + p2 * x[t - 2] + r.normal()
    a = (1 - np.sqrt(1 - 4 * gf * gb)) / (2 * gf)
    D = 1 - gf * a
    c1 = k / (D - gf * p1 - gf ** 2 * p2 / D)
    c2 = gf * p2 * c1 / D
    pi = np.zeros(n)
    for t in range(2, n):
        pi[t] = a * pi[t - 1] + c1 * x[t] + c2 * x[t - 1] + r.normal(0, 0.4)
    return pd.DataFrame({"t": np.arange(n), "infl": pi.round(5), "gap": x.round(5)})


@gen("policy_rule", ("Long-run inflation response", 1.5, 0.3))
def _(r):
    n = 500
    pi, x, i = np.zeros(n), np.zeros(n), np.zeros(n)
    for t in range(1, n):
        pi[t] = 0.85 * pi[t - 1] + r.normal(0, 0.8)
        x[t] = 0.8 * x[t - 1] + r.normal(0, 0.8)
        i[t] = 0.8 * i[t - 1] + 0.2 * (1.5 * 0.85 * pi[t] + 0.5 * x[t]) + r.normal(0, 0.15)
    return pd.DataFrame({"t": np.arange(n), "rate": i.round(5), "infl": pi.round(5), "gap": x.round(5)})


@gen("fiscal_reaction", ("Response to debt", 0.05, 0.025))
def _(r):
    n = 200
    b, pb, x = np.full(n, 60.0), np.zeros(n), np.zeros(n)
    for t in range(1, n):
        x[t] = 0.6 * x[t - 1] + r.normal()
        pb[t] = -3 + 0.05 * b[t - 1] + 0.3 * x[t] + r.normal(0, 0.5)
        b[t] = 1.02 * b[t - 1] - pb[t] + 1.8 + r.normal(0, 2)
    return pd.DataFrame({"t": np.arange(n), "pb": pb.round(5), "debt": b.round(5), "gap": x.round(5)})


@gen("persistence", ("Sum of AR coefficients", 0.9, 0.08))
def _(r):
    n = 400
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.9 * x[t - 1] + r.normal()
    return pd.DataFrame({"t": np.arange(n), "rer": x.round(5)})


@gen("okun", ("Okun coefficient", -0.4, 0.06))
def _(r):
    n = 240
    g = np.zeros(n)
    for t in range(1, n):
        g[t] = 1.5 + 0.4 * g[t - 1] + r.normal(0, 1)
    du = np.zeros(n)
    for t in range(1, n):
        du[t] = 0.7 - 0.2 * g[t] - 0.08 * g[t - 1] + 0.3 * du[t - 1] + r.normal(0, 0.15)
    return pd.DataFrame({"t": np.arange(n), "unemp": (6 + np.cumsum(du - du.mean())).round(5), "growth": g.round(5)})


@gen("covar", ("Delta CoVaR", -0.0099, 0.0035))
def _(r):
    n = 2000
    bank = r.standard_t(8, n) * 0.012
    vix = np.abs(r.normal(0, 1, n))
    sys_ = 0.5 * bank + r.standard_t(8, n) * 0.006
    return pd.DataFrame({"t": np.arange(n), "sys": sys_.round(6), "bank": bank.round(6), "vix": vix.round(5)})


@gen("mes_srisk", ("MES", 0.0248, 0.004))
def _(r):
    n = 2500
    mkt = r.normal(0, 0.01, n)
    bank = 1.2 * mkt + r.normal(0, 0.008, n)
    return pd.DataFrame({"t": np.arange(n), "bank": bank.round(6), "mkt": mkt.round(6)})


@gen("predictive", ("IVX slope", 0.02, 0.02))
def _(r):
    n = 800
    e = r.multivariate_normal([0, 0], [[1, -0.8], [-0.8, 1]], n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.97 * x[t - 1] + e[t, 1] * 0.2
    ret = np.r_[0, 0.02 * x[:-1]] + e[:, 0] * 0.1
    return pd.DataFrame({"t": np.arange(n), "ret": ret.round(6), "dp": x.round(5)})


@gen("fin_event", ("CAR", 0.03, 0.008))
def _(r):
    rows = []
    for i in range(80):
        day = np.arange(-190, 31)
        mkt = r.normal(0.0003, 0.01, len(day))
        ret = 0.0001 + r.uniform(0.7, 1.3) * mkt + r.normal(0, 0.012, len(day)) + 0.03 * (day == 0)
        rows += [(f"F{i:02d}", int(k), round(float(a), 6), round(float(b), 6)) for k, a, b in zip(day, ret, mkt)]
    return pd.DataFrame(rows, columns=["firm", "day", "ret", "mkt"])


def _assets(r, N=100, T=120):
    size, value = r.normal(0, 1, N), r.normal(0, 1, N)
    rows = []
    for t in range(T):
        size = 0.95 * size + 0.3 * r.normal(0, 1, N)
        value = 0.9 * value + 0.43 * r.normal(0, 1, N)
        mkt = r.normal(0.005, 0.04)
        ret = mkt + 0.004 * value - 0.002 * size + r.normal(0, 0.06, N)
        rows += [(i, t, round(float(ret[i]), 6), round(float(size[i]), 5), round(float(value[i]), 5), round(float(mkt), 6)) for i in range(N)]
    return pd.DataFrame(rows, columns=["asset", "month", "ret", "size", "value", "mkt"])


@gen("fama_macbeth", ("Premium on size", -0.002, 0.0015))
def _(r):
    return _assets(r)


@gen("portfolio_sorts", ("High minus low", 0.0112, 0.004))
def _(r):
    return _assets(r)


@gen("uip", ("Beta", -1.0, 0.9))
def _(r):
    n = 360
    i = np.zeros(n)
    for t in range(1, n):
        i[t] = 0.95 * i[t - 1] + r.normal(0, 0.001)
    s = np.r_[0, np.cumsum(-1.0 * i[:-1] + r.normal(0, 0.005, n - 1))]
    return pd.DataFrame({"t": np.arange(n), "s": s.round(6), "idiff": i.round(6)})


@gen("convergence_clubs", ("Clubs", 2, 1))
def _(r):
    T, rows = 40, []
    for i in range(20):
        target = 40000 if i < 10 else 10000
        start = target * np.exp(r.uniform(-0.7, 0.7))
        for t in range(T):
            y = target * np.exp(np.log(start / target) * np.exp(-0.1 * t) + 0.02 * r.normal() / (t + 1) ** 0.5) * 1.015 ** t
            rows.append((f"R{i:02d}", 1980 + t, round(float(y), 2)))
    return pd.DataFrame(rows, columns=["region", "year", "income"])


@gen("saving_investment", ("FE coefficient", 0.4, 0.07))
def _(r):
    rows = []
    for i in range(30):
        a, sav = r.normal(14, 3), 0.0
        for t in range(35):
            sav = 0.7 * sav + r.normal(0, 2)
            rows.append((f"C{i:02d}", 1990 + t, round(float(a + 0.4 * (22 + sav) + r.normal(0, 1)), 4), round(float(22 + sav), 4)))
    return pd.DataFrame(rows, columns=["country", "year", "inv", "sav"])


@gen("early_warning")
def _(r):
    rows = []
    for i in range(30):
        c, res = 0.0, 0.0
        for t in range(30):
            c, res = 0.7 * c + r.normal(0, 3), 0.7 * res + r.normal(0, 1)
            p = 1 / (1 + np.exp(-(-2.6 + 0.3 * c - 0.5 * res)))
            rows.append((f"C{i:02d}", 1990 + t, int(r.random() < p), round(float(c), 4), round(float(res), 4)))
    return pd.DataFrame(rows, columns=["country", "year", "crisis", "credit_gap", "reserves"])


def _wages(r, n=3000):
    male = r.integers(0, 2, n)
    educ = r.normal(12 + 1.0 * male, 2, n)
    exper = r.uniform(0, 30, n)
    lw = 1 + 0.1 * educ + 0.01 * exper + 0.15 * male + r.normal(0, 0.4, n)
    return pd.DataFrame({"lwage": lw.round(5), "male": male, "educ": educ.round(3), "exper": exper.round(2)})


@gen("oaxaca", ("Unexplained", 0.15, 0.05))
def _(r):
    return _wages(r)


@gen("dfl", ("Remaining", 0.15, 0.05))
def _(r):
    return _wages(r)


@gen("rif", ("Median effect of educ", 0.1, 0.015))
def _(r):
    return _wages(r).drop(columns="male")


def _incomes(r, n=4000):
    reg = r.choice(["north", "south", "east"], n)
    year = r.choice([2015, 2025], n)
    mu = 4.2 + 0.4 * (reg == "north") - 0.2 * (reg == "east") + 0.2 * (year == 2025)
    return reg, year, np.exp(mu + r.normal(0, 0.6, n))


@gen("inequality", ("Gini", 0.352, 0.03))
def _(r):
    reg, year, y = _incomes(r)
    return pd.DataFrame({"income": y.round(3), "region": reg, "year": year})


@gen("poverty", ("Headcount", 0.3, 0.08))
def _(r):
    reg, year, y = _incomes(r)
    return pd.DataFrame({"cons": y.round(3), "region": reg, "year": year})


@gen("aids", ("Expenditure elasticity of w_food", 0.75, 0.06))
def _(r):
    n = 1500
    lp = r.normal(0, 0.25, (n, 3))
    lx = r.normal(0, 0.5, n)
    a, beta = np.array([0.4, 0.35, 0.25]), np.array([-0.1, 0.03, 0.07])
    G = np.array([[0.08, -0.04, -0.04], [-0.04, 0.07, -0.03], [-0.04, -0.03, 0.07]])
    P = lp @ a
    W = a + lp @ G + np.outer(lx - P, beta)
    e = r.normal(0, 0.02, (n, 3))
    W = W + e - e.mean(1)[:, None]
    d = pd.DataFrame(W.round(6), columns=["w_food", "w_housing", "w_other"])
    d["w_other"] = (1 - d.w_food - d.w_housing).round(6)
    d["p_food"], d["p_housing"], d["p_other"] = (np.exp(lp[:, j]).round(6) for j in range(3))
    d["x"] = np.exp(lx + 5).round(4)
    return d


@gen("blp_logit", ("Price coefficient", -1.0, 0.15))
def _(r):
    M, J = 150, 8
    rows = []
    for m in range(M):
        q, cost, xi = r.normal(1, 0.5, J), r.normal(2, 0.5, J), r.normal(0, 0.4, J)
        price = 1 + 0.8 * cost + 0.3 * q + 0.5 * xi + r.normal(0, 0.1, J)
        delta = 0.5 - 1.0 * price + 0.8 * q + xi
        sh = np.exp(delta) / (1 + np.exp(delta).sum())
        rows += [(m, j, round(float(sh[j]), 8), round(float(price[j]), 5), round(float(q[j]), 5), round(float(cost[j]), 5), round(float((q.sum() - q[j]) / (J - 1)), 5)) for j in range(J)]
    return pd.DataFrame(rows, columns=["market", "product", "share", "price", "quality", "cost", "rival_quality"])


def _firms(r, N=400, T=10, bl=0.6, bk=0.35):
    rows = []
    for i in range(N):
        w, k, lw = r.normal(0, 0.3), r.normal(3, 0.8), r.normal(0, 0.3)
        lwage = lw
        l_prev = None
        for t in range(T + 3):
            w_prev = w
            w = 0.7 * w + r.normal(0, 0.2)
            lwage = 0.6 * lwage + r.normal(0, 0.3)
            # labour is chosen before the last productivity innovation is known; materials after it
            l = 0.8 * (0.7 * w_prev) + 0.3 * k - 0.6 * lwage + r.normal(0, 0.1)
            m = 1.2 * w + 0.5 * k + 0.4 * l
            y = bl * l + bk * k + w + r.normal(0, 0.1)
            if t >= 3:
                share = bl / 1.3 / np.exp(y - (bl * l + bk * k + w))
                rows.append((i, 2000 + t, round(float(y), 5), round(float(l), 5), round(float(k), 5), round(float(m), 5), round(float(share), 5)))
            k = 0.9 * k + 0.25 * w + 0.3 + r.normal(0, 0.2)
    return pd.DataFrame(rows, columns=["firm", "year", "va", "l", "k", "m", "wshare"])


@gen("prodfn", ("Labour elasticity", 0.6, 0.08))
def _(r):
    return _firms(r).drop(columns="wshare")


@gen("markup", ("Median markup", 1.3, 0.2))   # sampling s.d. about 0.07 across simulations
def _(r):
    return _firms(r, N=800)


@gen("dev_accounting")
def _(r):
    rows = []
    for i in range(60):
        lk0, lh0, a0 = r.normal(10, 1.2), r.normal(0.8, 0.25), r.normal(2, 0.35)
        for t in range(10):
            lk, lh, a = lk0 + 0.03 * t + r.normal(0, 0.02), lh0 + 0.005 * t, a0 + 0.01 * t + r.normal(0, 0.02)
            rows.append((f"C{i:02d}", 2010 + t, round(float(np.exp(a + 0.33 * lk + 0.67 * lh)), 3), round(float(np.exp(lk)), 3), round(float(np.exp(lh)), 4)))
    return pd.DataFrame(rows, columns=["country", "year", "y", "k", "h"])


def _hetero(r, n=2000):
    x1, x2 = r.uniform(-2, 2, n), r.normal(0, 1, n)
    y = 1 + x1 + 0.5 * x2 + r.normal(0, 1, n) * (0.4 + 0.4 * np.abs(x1))
    return pd.DataFrame({"y": y.round(5), "x1": x1.round(5), "x2": x2.round(5)})


@gen("conformal", ("Coverage", 0.9, 0.04))
def _(r):
    return _hetero(r)


@gen("qrf", ("80% coverage", 0.8, 0.08))
def _(r):
    return _hetero(r, 1500)


@gen("forecast_race")
def _(r):
    n = 240
    z = r.normal(0, 1, (n, 3))
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.4 * y[t - 1] + 0.8 * z[t - 1, 0] + r.normal(0, 0.7)
    return pd.DataFrame({"t": np.arange(n), "y": y.round(5), "z1": z[:, 0].round(5), "z2": z[:, 1].round(5), "z3": z[:, 2].round(5)})


@gen("mcs", ("Models in the set", 2, 0))
def _(r):
    n = 300
    s = r.normal(0, 1, n)
    y = s + r.normal(0, 0.5, n)
    return pd.DataFrame({"t": np.arange(n), "actual": y.round(5), "good": (s + r.normal(0, 0.2, n)).round(5), "good2": (s + r.normal(0, 0.2, n)).round(5), "bad": (s + r.normal(0, 1.0, n)).round(5)})


@gen("forecast_comb")
def _(r):
    n = 300
    a, b, c = r.normal(0, 1, (3, n))
    y = a + b + c + r.normal(0, 0.5, n)
    return pd.DataFrame({"t": np.arange(n), "actual": y.round(5), "f1": (a + b + r.normal(0, 0.3, n)).round(5), "f2": (b + c + r.normal(0, 0.3, n)).round(5), "f3": (a + c + r.normal(0, 0.3, n)).round(5)})


@gen("manski")
def _(r):
    n = 3000
    z = r.integers(0, 3, n)
    u = r.normal(0, 1, n)
    d = (r.normal(0, 1, n) + u + 0.8 * z > 0.8).astype(int)
    y = (u + 0.8 * d + r.normal(0, 1, n) > 0.4).astype(int)
    return pd.DataFrame({"y": y, "d": d, "z": z})


@gen("sensitivity", ("Coefficient", 1.0, 0.1))
def _(r):
    n = 2000
    x1, x2 = r.normal(0, 1, (2, n))
    d = 0.5 * x1 + 0.3 * x2 + r.normal(0, 1, n)
    y = 1.0 * d + 0.8 * x1 + 0.5 * x2 + r.normal(0, 1, n)
    return pd.DataFrame({"y": y.round(5), "d": d.round(5), "x1": x1.round(5), "x2": x2.round(5)})


@gen("spec_curve", ("Median estimate", 0.5, 0.15))
def _(r):
    n = 1000
    x1, x2, x3 = r.normal(0, 1, (3, n))
    d = 0.3 * x1 + r.normal(0, 1, n)
    y = 0.5 * d + 0.4 * x1 + 0.3 * x2 + r.normal(0, 1, n)
    return pd.DataFrame({"y": y.round(5), "d": d.round(5), "x1": x1.round(5), "x2": x2.round(5), "x3": x3.round(5)})


@gen("lpdid", ("ATT", 2.0, 0.25))
def _(r):
    return _staggered(r, 2.0)


@gen("policy_tree", ("Share treated", 0.5, 0.08))
def _(r):
    n = 2000
    x1, x2 = r.uniform(-1, 1, (2, n))
    d = r.integers(0, 2, n)
    y = x2 + d * np.where(x1 > 0, 1.0, -1.0) + r.normal(0, 0.7, n)
    return pd.DataFrame({"y": y.round(5), "d": d, "x1": x1.round(5), "x2": x2.round(5)})


def make(mid):
    return GEN[mid](np.random.default_rng(2027 + sum(map(ord, mid))))


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1])
    for mid in GEN:
        make(mid).to_csv(out / f"{mid}.csv", index=False)
    print(len(GEN), "datasets written to", out)
