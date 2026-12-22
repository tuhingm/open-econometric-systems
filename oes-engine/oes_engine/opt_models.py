"""Twenty classical policy-optimisation workflows: data checks, specification, solution, optimality diagnostics, robustness."""
import itertools

import numpy as np
import pandas as pd
from scipy import linalg, optimize

from .core import OESError, chart, coef_table, f, float_option, int_option, stat, table, test_row, tests_table
from .wf_core import descriptives
from .wf_kit import F, Fit, add_const, boot_se, data, paper, register, robust_table

MODELS = []
G = "Policy optimisation"

MACRO = [F("unemp", "Unemployment rate (or output gap)"), F("inflation", "Inflation (annualised, quarterly)"), F("rate", "Policy interest rate"),
         F("activity", "The first variable is", "select", "unemp", [["unemp", "An unemployment rate"], ["gap", "An output gap"]]),
         F("time", "Date column", required=False), F("infl", "Inflation column is", "select", "quarterly", [["quarterly", "Quarterly, annualised (averaged over four quarters)"], ["annual", "Already a four-quarter rate"]]),
         F("lam", "Weight on the output gap", "num", 0.5), F("mu", "Weight on the interest rate", "num", 0.1),
         F("bcal", "Demand sensitivity to use if the data give the wrong sign", "num", 0.1)]


# ------------------------------------------------------------------ the estimated macro model shared by the rule problems
def _series(df, s, extra=()):
    d = data(df, s, ["unemp", "inflation", "rate"] + list(extra), keep=("time",), time="time", min_n=60)
    u = d[s["unemp"]].to_numpy(float)
    x = -(u - u.mean()) if s.get("activity", "unemp") == "unemp" else u - u.mean()
    p = pd.Series(d[s["inflation"]].to_numpy(float)).rolling(1 if s.get("infl") == "annual" else 4).mean().to_numpy()
    i = d[s["rate"]].to_numpy(float)
    return d, x, p - np.nanmean(p), i - p - np.nanmean(i - p), p, i


def _estimate(x, p, r, bcal, idx=None):
    t = np.arange(5, len(x)) if idx is None else idx
    IS = Fit(x[t], add_const(x[t - 1], x[t - 2], r[t - 1]), hac=4)
    PC = Fit(p[t], add_const(p[t - 1], x[t - 1]), hac=4)
    a1, a2, bhat = IS.b[1], IS.b[2], -IS.b[3]
    b = bhat if bhat > 0.01 else bcal
    m = dict(a1=a1, a2=a2, b=b, bhat=bhat, c=min(PC.b[1], 0.999), k=PC.b[2], IS=IS, PC=PC,
             Q=np.diag([PC.e.var(), IS.e.var(), 0.0]), used_cal=bhat <= 0.01)
    m["A"] = np.array([[m["c"], m["k"], 0], [0, a1, a2], [0, 1, 0]])
    m["B"] = np.array([0.0, -b, 0.0])
    return m


def _closed(m, phi):
    """Closed loop under i = phi_pi*pi + phi_x*x (+ rho*i_lag). Returns (A, rule vector) on the augmented state."""
    fp, fx = phi[0], phi[1]
    rho = phi[2] if len(phi) > 2 else 0.0
    A = np.zeros((4, 4))
    A[:3, :3] = m["A"]
    g = np.array([fp, fx, 0.0, rho])                 # nominal rate
    real = g - np.array([1.0, 0, 0, 0])
    A[1] += -m["b"] * real
    A[3] = g
    return A, g


def _moments(m, phi):
    A, g = _closed(m, phi)
    if max(abs(np.linalg.eigvals(A))) >= 0.995:
        return None
    Q = np.zeros((4, 4))
    Q[:3, :3] = m["Q"]
    S = linalg.solve_discrete_lyapunov(A, Q)
    d = g - np.array([0, 0, 0, 1.0])
    return dict(var_pi=S[0, 0], var_x=S[1, 1], var_i=g @ S @ g, var_di=d @ S @ d, rho=max(abs(np.linalg.eigvals(A))))


def _loss(m, phi, lam, mu, nu=0.0):
    v = _moments(m, phi)
    if v is None:
        return 1e4 + float(np.sum(np.square(phi)))
    return v["var_pi"] + lam * v["var_x"] + mu * v["var_i"] + nu * v["var_di"]


def _grad(fn, z, h=1e-5):
    return np.array([(fn(z + h * e) - fn(z - h * e)) / (2 * h) for e in np.eye(len(z))])


def _hess(fn, z, h=1e-4):
    H = np.array([(_grad(fn, z + h * e) - _grad(fn, z - h * e)) / (2 * h) for e in np.eye(len(z))])
    return (H + H.T) / 2


def _best(fn, start=(1.5, 0.5)):
    r = optimize.minimize(fn, np.array(start, float), method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-11, "maxiter": 4000, "maxfev": 4000})
    r2 = optimize.minimize(fn, r.x, method="BFGS")
    return (r2.x, r2.fun) if r2.fun < r.fun else (r.x, r.fun)


def _setup(df, s):
    d, x, p, r, plev, i = _series(df, s)
    lam, mu = float_option(s, "lam", 0.5, "Weight"), float_option(s, "mu", 0.1, "Weight")
    bcal = float_option(s, "bcal", 0.1, "Sensitivity")
    if lam < 0 or mu <= 0 or bcal <= 0:
        raise OESError("Weights must be non-negative (the rate weight positive) and the sensitivity positive.")
    m = _estimate(x, p, r, bcal)
    pre = [descriptives(d, [s["unemp"], s["inflation"], s["rate"]]),
           tests_table([test_row("Demand falls when the real rate rises (estimated sensitivity)", m["bhat"], float(Fit.wald(m["IS"], [3])[1]),
                                 "calibrated value used instead: wrong sign or near zero" if m["used_cal"] else "estimate used")], "Is the transmission channel identified?",
                       "Reduced-form estimates often fail to identify the effect of the policy rate, because the central bank raises rates when demand is strong.")]
    spec = [coef_table(["Constant", "Gap(-1)", "Gap(-2)", "Real rate(-1)"], m["IS"].b, m["IS"].se, "Demand equation", dist="z"),
            coef_table(["Constant", "Inflation(-1)", "Gap(-1)"], m["PC"].b, m["PC"].se, "Phillips curve (four-quarter inflation)", dist="z"),
            table("Objective", ["Item", "Value"], [["Loss", "var(inflation) + lambda var(gap) + mu var(rate)"], ["lambda", lam], ["mu", mu], ["Demand sensitivity used", m["b"]]])]
    notes = ["The data give a demand sensitivity with the wrong sign or near zero; the value you set (%.3g) is used. State this in any write-up." % bcal] if m["used_cal"] else []
    return d, x, p, r, lam, mu, bcal, m, pre, spec, notes


def _macro_robust(x, p, r, m, lam, mu, bcal, solve):
    """solve(model, lam, mu) -> scalar of interest; the standard variants."""
    n = len(x)
    half = (n + 5) // 2

    def v(mm=None, l=lam, u=mu):
        return lambda: (float(solve(mm() if callable(mm) else (mm or m), l, u)), None)

    def scaled(k):
        z = dict(m)
        z["b"] = m["b"] * k
        z["B"] = np.array([0.0, -z["b"], 0.0])
        return z

    return [("Baseline", v()), ("Weight on the gap halved", v(l=lam / 2)), ("Weight on the gap doubled", v(l=lam * 2)), ("Interest-rate weight doubled", v(u=mu * 2)),
            ("Demand sensitivity 50% larger", v(scaled(1.5))), ("Model estimated on the first half", v(lambda: _estimate(x, p, r, bcal, np.arange(5, half)))),
            ("Model estimated on the second half", v(lambda: _estimate(x, p, r, bcal, np.arange(half, n))))]


def _opt_table(m, phi, lam, mu, names=("Response to inflation", "Response to the gap")):
    v = _moments(m, phi)
    return table("Optimised policy", ["Quantity", "Value"], [[n, phi[j]] for j, n in enumerate(names)] + [["Loss", _loss(m, phi, lam, mu)], ["Var(inflation)", v["var_pi"]],
                 ["Var(gap)", v["var_x"]], ["Var(rate)", v["var_i"]], ["Largest eigenvalue modulus", v["rho"]]])


def _foc(fn, phi):
    g, H = _grad(fn, phi), _hess(fn, phi)
    e = np.linalg.eigvalsh(H)
    return tests_table([["First-order condition: gradient norm", f(np.linalg.norm(g), 6), None, "close to zero" if np.linalg.norm(g) < 1e-3 else "NOT close to zero"],
                        ["Second-order condition: smallest Hessian eigenvalue", f(e.min(), 6), None, "positive: a local minimum" if e.min() > 0 else "not positive"],
                        ["Condition number of the Hessian", f(e.max() / max(e.min(), 1e-12), 2), None, "large values mean a flat direction"]], "Optimality conditions")


def _surface_chart(fn, phi):
    g = np.linspace(phi[0] - 1, phi[0] + 1.5, 41)
    vals = [fn(np.r_[a, phi[1:]]) for a in g]
    return chart("Loss around the optimum", list(g), [("Loss", [v if v < 1e3 else np.nan for v in vals])], "Response to inflation", "Loss")


def _rule_paper(mid, title, d, x, p, r, lam, mu, bcal, m, pre, spec, notes, phi, fn, extra_est=(), extra_diag=(), summary=(), solve=None, charts=()):
    solve = solve or (lambda mm, l, u: _best(lambda z: _loss(mm, z, l, u), phi)[0][0])
    est = [_opt_table(m, phi, lam, mu)] + list(extra_est)
    rob = robust_table(_macro_robust(x, p, r, m, lam, mu, bcal, solve))
    rob["note"] = "The estimate is the optimal response to inflation under each variant."
    return paper(mid, title, len(d), [stat("Response to inflation", phi[0]), stat("Response to the gap", phi[1]), stat("Loss", _loss(m, phi, lam, mu))] + list(summary),
                 pre, spec, est, [_foc(fn, phi)] + list(extra_diag), rob, list(charts) or [_surface_chart(fn, phi)], notes)


def _current_rule(m, x, p, i, lam, mu, phi):
    t = np.arange(5, len(x))
    hist = Fit(i[t] - np.nanmean(i[t]), add_const(p[t], x[t]), hac=4)
    old = hist.b[1:]
    return table("Comparison with the rule that fits the historical data", ["Rule", "Inflation response", "Gap response", "Loss"],
                 [["Historical (OLS)", old[0], old[1], _loss(m, old, lam, mu) if _moments(m, old) else "unstable"], ["Optimised", phi[0], phi[1], _loss(m, phi, lam, mu)]])


# ------------------------------------------------------------------ effects of a sustained rate change (used by 1, 4)
def _multipliers(m, h):
    s = np.zeros(3)
    for _ in range(h):
        s = m["A"] @ s + m["B"] * (1.0 - s[0])      # nominal rate +1 point; real rate = 1 - inflation deviation
    return s[0], s[1]


def _one(df, s, floor=None):
    d, x, p, r, lam, mu, bcal, m, pre, spec, notes = _setup(df, s)
    h = int_option(s, "horizon", 8, 2, 20, "Horizon")
    pi_now = float(d[s["inflation"]].tail(1 if s.get("infl") == "annual" else 4).mean())
    x_now, i_now = float(x[-1]), float(d[s["rate"]].iloc[-1])
    return d, x, p, r, lam, mu, bcal, m, pre, spec, notes, h, pi_now, x_now, i_now


@register(MODELS, "opt_loss", G, "Unconstrained optimisation: the central bank's loss function", MACRO + [F("target", "Inflation target", "num", 2), F("horizon", "Horizon in quarters", "num", 8)])
def opt_loss(df, s):
    d, x, p, r, lam, mu, bcal, m, pre, spec, notes, h, pi_now, x_now, i_now = _one(df, s)
    tgt = float_option(s, "target", 2.0, "Target")
    gap0 = pi_now - tgt

    def solve(mm, l, u):
        a, c = _multipliers(mm, h)
        return -(gap0 * a + l * x_now * c) / (a * a + l * c * c + u)

    a, c = _multipliers(m, h)
    z = solve(m, lam, mu)
    fn = lambda v: (gap0 + a * v[0]) ** 2 + lam * (x_now + c * v[0]) ** 2 + mu * v[0] ** 2
    est = [table("Optimal rate change", ["Quantity", "Value"], [["Change in the policy rate (points)", z], ["Inflation after the horizon", tgt + gap0 + a * z],
                 ["Gap after the horizon", x_now + c * z], ["Loss with no change", fn([0])], ["Loss with the optimal change", fn([z])]]),
           table("Effect of a one-point sustained rise", ["Variable", "Effect after the horizon"], [["Inflation", a], ["Gap", c]])]
    num = optimize.minimize_scalar(lambda v: fn([v])).x
    diag = [_foc(fn, np.array([z])), tests_table([["Closed form equals numerical optimum", f(abs(num - z), 8), None, "difference"]], "Cross-check")]
    rob = _macro_robust(x, p, r, m, lam, mu, bcal, solve)
    g = np.linspace(z - 4, z + 4, 41)
    return paper("opt_loss", "Optimal rate change", len(d), [stat("Optimal rate change", z), stat("Loss", fn([z]))], pre, spec, est, diag, robust_table(rob),
                 [chart("Loss by size of the rate change", list(g), [("Loss", [fn([v]) for v in g])], "Rate change", "Loss")],
                 notes + ["Ceteris paribus calculation from the latest observation: it ignores future shocks."])


@register(MODELS, "opt_zlb", G, "Kuhn-Tucker conditions: the lower bound on interest rates",
          MACRO + [F("target", "Inflation target", "num", 2), F("horizon", "Horizon in quarters", "num", 8), F("shock", "Extra fall in the output gap (points)", "num", 6), F("floor", "Lowest possible rate", "num", 0)])
def opt_zlb(df, s):
    d, x, p, r, lam, mu, bcal, m, pre, spec, notes, h, pi_now, x_now, i_now = _one(df, s)
    tgt, shock, floor = float_option(s, "target", 2.0, "Target"), float_option(s, "shock", 6.0, "Shock"), float_option(s, "floor", 0.0, "Floor")
    g0, x0 = pi_now - tgt, x_now - shock

    def parts(mm, l, u, fl=floor):
        a, c = _multipliers(mm, h)
        free = -(g0 * a + l * x0 * c) / (a * a + l * c * c + u)
        z = max(free, fl - i_now)
        grad = 2 * (a * (g0 + a * z) + l * c * (x0 + c * z) + u * z)
        return a, c, free, z, grad

    a, c, free, z, grad = parts(m, lam, mu)
    bind = free < floor - i_now
    mult = grad if bind else 0.0
    fn = lambda v: (g0 + a * v) ** 2 + lam * (x0 + c * v) ** 2 + mu * v * v
    est = table("Constrained optimum", ["Quantity", "Value"], [["Rate wanted without the bound", i_now + free], ["Rate chosen", i_now + z], ["Binding?", "yes" if bind else "no"],
                ["Kuhn-Tucker multiplier", mult], ["Inflation after the horizon", tgt + g0 + a * z], ["Gap after the horizon", x0 + c * z], ["Loss cost of the bound", fn(z) - fn(free)]])
    diag = tests_table([["Primal feasibility: rate minus floor", f(i_now + z - floor, 6), None, "must be >= 0"], ["Dual feasibility: multiplier", f(mult, 6), None, "must be >= 0"],
                        ["Complementary slackness", f(mult * (i_now + z - floor), 8), None, "must be 0"], ["Stationarity: gradient minus multiplier", f(grad - mult, 8), None, "must be 0"]], "Kuhn-Tucker conditions")
    rob = [(lbl, fn_) for lbl, fn_ in _macro_robust(x, p, r, m, lam, mu, bcal, lambda mm, l, u: i_now + parts(mm, l, u)[3])]
    rob += [("Floor one point lower", lambda: (i_now + parts(m, lam, mu, floor - 1)[3], None))]
    g = np.linspace(min(free, z) - 2, z + 3, 41)
    return paper("opt_zlb", "Lower bound", len(d), [stat("Rate chosen", i_now + z), stat("Multiplier", mult)], pre, spec, est, diag, robust_table(rob),
                 [chart("Loss by interest rate", list(i_now + g), [("Loss", [fn(v) for v in g])], "Policy rate", "Loss")], notes)


@register(MODELS, "opt_soc", G, "Second-order conditions and convexity of the policy problem", MACRO)
def opt_soc(df, s):
    d, x, p, r, lam, mu, bcal, m, pre, spec, notes = _setup(df, s)
    fn = lambda z: _loss(m, z, lam, mu)
    starts = [(1.2, 0.2), (1.5, 0.5), (2.5, 1.0), (4.0, 2.0), (1.1, 1.5)]
    sols = [_best(fn, st) for st in starts]
    phi = min(sols, key=lambda a: a[1])[0]
    pts = [(a, b) for a in np.linspace(max(phi[0] - 0.8, 1.05), phi[0] + 0.8, 5) for b in np.linspace(max(phi[1] - 0.6, 0), phi[1] + 0.6, 5)]
    eig = [np.linalg.eigvalsh(_hess(fn, np.array(q))).min() for q in pts if _moments(m, q)]
    multi = table("Several starting points", ["Start", "Inflation response", "Gap response", "Loss"], [[str(st), z[0], z[1], v] for st, (z, v) in zip(starts, sols)])
    conv = tests_table([["Points with a positive definite Hessian", f(np.mean(np.array(eig) > 0), 3), None, f"share of {len(eig)} stable grid points"]], "Local convexity")
    return _rule_paper("opt_soc", "Second-order conditions", d, x, p, r, lam, mu, bcal, m, pre, spec, notes, phi, fn, [multi], [conv])


@register(MODELS, "opt_envelope", G, "Envelope theorem: how the best loss changes with preferences", MACRO)
def opt_envelope(df, s):
    d, x, p, r, lam, mu, bcal, m, pre, spec, notes = _setup(df, s)
    fn = lambda z: _loss(m, z, lam, mu)
    phi, _ = _best(fn)
    V = lambda l: _best(lambda z: _loss(m, z, l, mu), phi)[1]
    h = 0.01
    num, env = (V(lam + h) - V(lam - h)) / (2 * h), _moments(m, phi)["var_x"]
    ls = [lam * k for k in (0.25, 0.5, 1, 1.5, 2, 3)]
    vals = [V(l) for l in ls]
    extra = table("Value function", ["lambda", "Best loss", "Envelope approximation"], [[l, v, V(lam) + env * (l - lam)] for l, v in zip(ls, vals)])
    diag = tests_table([["dV/dlambda, numerical", f(num, 6), None, "re-optimising"], ["dV/dlambda, envelope theorem = var(gap)", f(env, 6), None, "no re-optimising"], ["Difference", f(num - env, 8), None, ""]], "Envelope theorem check")
    return _rule_paper("opt_envelope", "Envelope theorem", d, x, p, r, lam, mu, bcal, m, pre, spec, notes, phi, fn, [extra], [diag], [stat("dV/dlambda", env)],
                       charts=[chart("Best loss by weight on the gap", ls, [("Best loss", vals)], "lambda", "Loss")])


@register(MODELS, "opt_golden", G, "Line search: golden-section choice of one policy coefficient", MACRO + [F("phix", "Fixed response to the gap", "num", 0.5)])
def opt_golden(df, s):
    d, x, p, r, lam, mu, bcal, m, pre, spec, notes = _setup(df, s)
    fx = float_option(s, "phix", 0.5, "Response")
    fn1 = lambda a, mm=m, l=lam, u=mu: _loss(mm, [a, fx], l, u)

    def golden(fun, lo, hi, tol=1e-6):
        q, n, path = (5 ** 0.5 - 1) / 2, 0, []
        while hi - lo > tol:
            a, b = hi - q * (hi - lo), lo + q * (hi - lo)
            n += 2
            if fun(a) > fun(b):
                lo = a
            else:
                hi = b
            path.append([len(path) + 1, lo, hi, hi - lo])
        return (lo + hi) / 2, n, path

    def solve(mm, l, u, lo=0.0, hi=8.0):
        g = np.linspace(lo, hi, 71)
        k = int(np.argmin([fn1(a, mm, l, u) for a in g]))
        return golden(lambda a: fn1(a, mm, l, u), g[max(k - 1, 0)], g[min(k + 1, len(g) - 1)])[0]

    g = np.linspace(0.0, 8.0, 81)
    vals = [fn1(a) for a in g]
    k = int(np.argmin(vals))
    best, n, path = golden(fn1, g[max(k - 1, 0)], g[min(k + 1, 80)])
    phi = np.array([best, fx])
    est = [table("Search result", ["Method", "Response to inflation", "Loss", "Evaluations"], [["Coarse grid", g[k], vals[k], len(g)], ["Golden section", best, fn1(best), n]]),
           table("First ten golden-section steps", ["Step", "Lower", "Upper", "Width"], path[:10])]
    diag = _foc(lambda z: fn1(z[0]), np.array([best]))
    rob = _macro_robust(x, p, r, m, lam, mu, bcal, solve)
    return paper("opt_golden", "Line search", len(d), [stat("Response to inflation", best), stat("Loss", fn1(best))], pre, spec, est, diag, robust_table(rob),
                 [chart("Loss by response to inflation", list(g), [("Loss", [v if v < 1e3 else np.nan for v in vals])], "Response to inflation", "Loss")], notes)


def _descent(fn, z, method, tol=1e-6, maxit=3000):
    z = np.array(z, float)
    path = [(z.copy(), fn(z))]
    for it in range(maxit):
        g = _grad(fn, z)
        if np.linalg.norm(g) < tol:
            break
        if method == "newton":
            H = _hess(fn, z)
            tau = 0.0
            while np.linalg.eigvalsh(H + tau * np.eye(len(z))).min() <= 1e-8:
                tau = max(2 * tau, 0.1)
            dvec = -np.linalg.solve(H + tau * np.eye(len(z)), g)
        else:
            dvec = -g
        step = 1.0
        while fn(z + step * dvec) > fn(z) + 1e-4 * step * (g @ dvec) and step > 1e-10:
            step /= 2
        if step <= 1e-10:
            break
        z = z + step * dvec
        path.append((z.copy(), fn(z)))
    return z, path


def _algo(mid, title, method, df, s):
    d, x, p, r, lam, mu, bcal, m, pre, spec, notes = _setup(df, s)
    fn = lambda z: _loss(m, z, lam, mu)
    phi, path = _descent(fn, [1.5, 0.5], method)
    _, other = _descent(fn, [1.5, 0.5], "gradient" if method == "newton" else "newton")
    show = path[:8] + ([path[-1]] if len(path) > 8 else [])
    its = table("Iterations", ["Iteration", "Inflation response", "Gap response", "Loss"], [[j if j < 8 else len(path) - 1, q[0][0], q[0][1], q[1]] for j, q in enumerate(show)])
    names = {"newton": "Newton", "gradient": "Gradient descent"}
    cmp_ = table("Method comparison", ["Method", "Iterations", "Final loss"], [[names[method], len(path) - 1, path[-1][1]], [names["gradient" if method == "newton" else "newton"], len(other) - 1, other[-1][1]]])
    _, v2 = _descent(fn, [3.0, 2.0], method)
    start = tests_table([["Same loss from a second starting point (3, 2)", f(abs(v2[-1][1] - path[-1][1]), 8), None, "difference in loss"]], "Starting values")
    k = min(len(path), 30)
    return _rule_paper(mid, title, d, x, p, r, lam, mu, bcal, m, pre, spec, notes, phi, fn, [its, cmp_, _current_rule(m, x, p, d[s["rate"]].to_numpy(float), lam, mu, phi)], [start], [stat("Iterations", len(path) - 1)],
                       charts=[chart("Loss by iteration", list(range(k)), [("Loss", [q[1] for q in path[:k]])], "Iteration", "Loss"), _surface_chart(fn, phi)])


@register(MODELS, "opt_gd", G, "Gradient descent: optimising a policy rule", MACRO)
def opt_gd(df, s):
    return _algo("opt_gd", "Gradient descent", "gradient", df, s)


@register(MODELS, "opt_newton", G, "Newton's method: optimal Taylor-rule coefficients", MACRO)
def opt_newton(df, s):
    return _algo("opt_newton", "Newton's method", "newton", df, s)


@register(MODELS, "opt_bfgs", G, "Quasi-Newton (BFGS): a rule with interest-rate smoothing", MACRO + [F("nu", "Penalty on rate changes", "num", 0.5)])
def opt_bfgs(df, s):
    d, x, p, r, lam, mu, bcal, m, pre, spec, notes = _setup(df, s)
    nu = float_option(s, "nu", 0.5, "Penalty")
    fn3 = lambda z, mm=m, l=lam, u=mu, n=nu: _loss(mm, z, l, u, n)

    def solve3(mm, l, u, n=nu):
        a = optimize.minimize(fn3, [1.5, 0.5, 0.3], args=(mm, l, u, n), method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-10, "maxiter": 6000, "maxfev": 6000})
        b = optimize.minimize(fn3, a.x, args=(mm, l, u, n), method="BFGS")
        return (b if b.fun < a.fun else a), b

    best, b = solve3(m, lam, mu)
    phi = best.x
    two = _best(lambda z: _loss(m, z, lam, mu, nu))
    pure = optimize.minimize(fn3, [1.5, 0.5, 0.0], method="BFGS")
    v = _moments(m, phi)
    est = [table("Optimised rule with smoothing", ["Quantity", "Value"], [["Response to inflation", phi[0]], ["Response to the gap", phi[1]], ["Weight on last period's rate", phi[2]], ["Loss", best.fun], ["Var(change in rate)", v["var_di"]]]),
           table("Value of the extra term", ["Rule", "Loss"], [["Two coefficients", two[1]], ["With smoothing", best.fun]]),
           table("BFGS alone from (1.5, 0.5, 0)", ["Iterations", "Function evaluations", "Loss"], [[int(pure.nit), int(pure.nfev), pure.fun]])]
    rob = _macro_robust(x, p, r, m, lam, mu, bcal, lambda mm, l, u: solve3(mm, l, u)[0].x[0]) + [("No penalty on rate changes", lambda: (float(solve3(m, lam, mu, 0.0)[0].x[0]), None))]
    return paper("opt_bfgs", "BFGS", len(d), [stat("Response to inflation", phi[0]), stat("Smoothing", phi[2]), stat("Loss", best.fun)], pre, spec, est, _foc(fn3, phi), robust_table(rob),
                 [_surface_chart(fn3, phi)], notes)


@register(MODELS, "opt_nm", G, "Nelder-Mead: policy with a floor on the interest rate (simulated loss)", MACRO + [F("floor", "Floor, points below the average rate", "num", 5), F("persist", "Largest inflation persistence in the simulation", "num", 0.9)])
def opt_nm(df, s):
    d, x, p, r, lam, mu, bcal, m, pre, spec, notes = _setup(df, s)
    depth = float_option(s, "floor", 5.0, "Floor")
    cap_c = float_option(s, "persist", 0.9, "Persistence")
    if m["c"] > cap_c:
        notes = notes + [f"Estimated inflation persistence {m['c']:.3f} is capped at {cap_c:g}: near a unit root, a binding floor can start a deflation spiral in which no rule is stable."]
        m = dict(m, c=cap_c, A=np.array([[cap_c, m["k"], 0], [0, m["a1"], m["a2"]], [0, 1, 0]]))

    def make(seed, mm):
        sd = np.sqrt(np.diag(mm["Q"])[:2])
        return np.random.default_rng(seed).normal(0, 1, (300, 200, 2)) * sd

    def sim(z, mm, e, l, u, fl):
        pi = np.zeros(200)
        g = np.zeros(200)
        gl = np.zeros(200)
        tot = 0.0
        for t in range(300):
            i = np.maximum(-fl, z[0] * pi + z[1] * g)
            if t >= 40:
                tot += np.mean(pi * pi + l * g * g + u * i * i)
            pi, g, gl = mm["c"] * pi + mm["k"] * g + e[t, :, 0], mm["a1"] * g + mm["a2"] * gl - mm["b"] * (i - pi) + e[t, :, 1], g
            if np.abs(pi).max() > 1e3 or np.abs(g).max() > 1e3:
                return 1e6
        return tot / 260

    def solve(mm, l, u, fl=depth, seed=0):
        e = make(seed, mm)
        start = _best(lambda z: _loss(mm, z, l, u))[0]
        return optimize.minimize(sim, start, args=(mm, e, l, u, fl), method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-5, "maxiter": 120})

    res = solve(m, lam, mu)
    free = solve(m, lam, mu, 1e9)
    e2 = make(1, m)
    est = table("Rules with and without the floor", ["Case", "Inflation response", "Gap response", "Simulated loss"], [["No floor", free.x[0], free.x[1], free.fun], ["With floor", res.x[0], res.x[1], res.fun]])
    diag = tests_table([["Loss of the chosen rule on new random draws", f(sim(res.x, m, e2, lam, mu, depth), 4), None, f"search draws gave {res.fun:.4f}"],
                        ["Function evaluations", f(res.nfev, 0), None, "stopped by tolerance" if res.success else "stopped at the iteration limit"]], "Simulation checks")
    rob = [("Baseline", lambda: (res.x[0], None)), ("Another set of draws", lambda: (solve(m, lam, mu, seed=1).x[0], None)), ("Floor two points deeper", lambda: (solve(m, lam, mu, depth + 2).x[0], None)),
           ("Floor two points shallower", lambda: (solve(m, lam, mu, max(depth - 2, 0.5)).x[0], None)), ("Weight on the gap doubled", lambda: (solve(m, lam * 2, mu).x[0], None))]
    g = np.linspace(max(res.x[0] - 0.8, 1.05), res.x[0] + 0.8, 15)
    e0 = make(0, m)
    return paper("opt_nm", "Nelder-Mead", len(d), [stat("Response to inflation", res.x[0]), stat("Loss with floor", res.fun), stat("Loss without floor", free.fun)], pre, spec, est, diag, robust_table(rob),
                 [chart("Simulated loss around the optimum", list(g), [("Loss", [sim([a, res.x[1]], m, e0, lam, mu, depth) for a in g])], "Response to inflation", "Loss")], notes)


@register(MODELS, "opt_frontier", G, "Multi-objective optimisation: the inflation-output frontier", MACRO)
def opt_frontier(df, s):
    d, x, p, r, lam, mu, bcal, m, pre, spec, notes = _setup(df, s)
    lams = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
    rows, start = [], (1.5, 0.5)
    for l in lams:
        z = _best(lambda q: _loss(m, q, l, mu), start)[0]
        start = z
        v = _moments(m, z)
        rows.append([l, z[0], z[1], v["var_pi"], v["var_x"], v["var_i"]])
    fn = lambda z: _loss(m, z, lam, mu)
    phi = _best(fn)[0]
    front = table("Efficient rules", ["lambda", "Inflation response", "Gap response", "Var(inflation)", "Var(gap)", "Var(rate)"], rows)
    mono = all(rows[k][4] >= rows[k + 1][4] - 1e-6 for k in range(len(rows) - 1))
    chk = tests_table([["Var(gap) falls as its weight rises", None, None, "yes" if mono else "no: check the solutions"]], "Frontier check")
    return _rule_paper("opt_frontier", "Policy frontier", d, x, p, r, lam, mu, bcal, m, pre, spec, notes, phi, fn, [front, _current_rule(m, x, p, d[s["rate"]].to_numpy(float), lam, mu, phi)], [chk],
                       charts=[chart("Frontier", [round(q[3], 4) for q in rows], [("Var(gap)", [q[4] for q in rows])], "Var(inflation)", "Var(gap)")])


def _riccati(m, lam, mu, beta=0.99):
    A, B = m["A"], m["B"][:, None]
    pick = np.array([1.0, 0, 0])
    Q = np.diag([1.0, lam, 0.0])
    # control v = real rate = i - pi; loss on the nominal rate i = v + pi gives a cross term
    Qx = Q + mu * np.outer(pick, pick)
    N = mu * pick[:, None]
    R = np.array([[mu]])
    P = Qx.copy()
    for it in range(20000):
        K = np.linalg.solve(R + beta * B.T @ P @ B, beta * B.T @ P @ A + N.T)
        Pn = Qx + beta * A.T @ P @ A - (beta * A.T @ P @ B + N) @ K
        if np.max(np.abs(Pn - P)) < 1e-10:
            break
        P = Pn
    else:
        raise OESError("The Riccati equation did not converge.")
    g = pick - K[0]                      # nominal rate = pi + v
    return g, Pn, it


@register(MODELS, "opt_lqr", G, "Linear-quadratic regulator: optimal interest-rate feedback", MACRO + [F("beta", "Discount factor", "num", 0.99)])
def opt_lqr(df, s):
    d, x, p, r, lam, mu, bcal, m, pre, spec, notes = _setup(df, s)
    beta = float_option(s, "beta", 0.99, "Discount factor")
    if not 0.5 <= beta <= 1:
        raise OESError("The discount factor must be between 0.5 and 1.")
    g, P, it = _riccati(m, lam, mu, beta)
    Acl = m["A"] + np.outer(m["B"], g - np.array([1.0, 0, 0]))
    simple = _best(lambda z: _loss(m, z, lam, mu))[0]
    est = [table("Optimal feedback rule: i = sum of coefficient x state", ["State", "Coefficient"], [["Inflation", g[0]], ["Gap", g[1]], ["Gap, one quarter earlier", g[2]]]),
           table("Riccati matrix", ["", "Inflation", "Gap", "Gap(-1)"], [[n] + list(P[j]) for j, n in enumerate(["Inflation", "Gap", "Gap(-1)"])]),
           table("Against the best two-variable rule", ["Rule", "Inflation", "Gap"], [["Linear-quadratic optimum", g[0], g[1]], ["Optimised simple rule (long-run loss)", simple[0], simple[1]]])]
    K = g - np.array([1.0, 0, 0])
    res = np.max(np.abs(np.diag([1.0, lam, 0]) + beta * Acl.T @ P @ Acl + mu * np.outer(g, g) - P))
    diag = tests_table([["Bellman equation residual", f(res, 8), None, "should be near zero"], ["Largest closed-loop eigenvalue modulus", f(max(abs(np.linalg.eigvals(Acl))), 4), None, "below 1 is stable"],
                        ["Iterations", f(it, 0), None, ""]], "Optimality and stability")
    rob = _macro_robust(x, p, r, m, lam, mu, bcal, lambda mm, l, u: _riccati(mm, l, u, beta)[0][0]) + [("No discounting", lambda: (_riccati(m, lam, mu, 1.0)[0][0], None))]
    path, z = [], np.array([1.0, 0, 0])
    for _ in range(24):
        path.append((z[0], z[1], g @ z))
        z = Acl @ z
    return paper("opt_lqr", "Linear-quadratic regulator", len(d), [stat("Response to inflation", g[0]), stat("Response to the gap", g[1])], pre, spec, est, diag, robust_table(rob),
                 [chart("Response to a one-point inflation shock", list(range(24)), [("Inflation", [q[0] for q in path]), ("Gap", [q[1] for q in path]), ("Rate", [q[2] for q in path])], "Quarter", "Points")], notes)


@register(MODELS, "opt_control", G, "Optimal control: the best disinflation path (maximum principle)", MACRO + [F("start", "Starting inflation above target (points)", "num", 4), F("periods", "Quarters", "num", 24)])
def opt_control(df, s):
    d, x, p, r, lam, mu, bcal, m, pre, spec, notes = _setup(df, s)
    p0, T = float_option(s, "start", 4.0, "Starting inflation"), int_option(s, "periods", 24, 8, 80, "Quarters")

    def solve(mm, l, u, p0_=p0, T_=T):
        A, B = mm["A"], mm["B"]
        n = T_
        S = np.zeros((3 * n, n))
        free = np.zeros(3 * n)
        z = np.array([p0_, 0.0, 0.0])
        cols = np.zeros((3, n))
        for t in range(n):
            e = np.zeros(n)
            e[t] = 1
            cols = A @ cols + np.outer(B, e - cols[0])
            z = A @ z - B * z[0]
            S[3 * t:3 * t + 3], free[3 * t:3 * t + 3] = cols, z
        W = np.diag(np.tile([1.0, l, 0.0], n))
        H = S.T @ W @ S + u * np.eye(n)
        i = -np.linalg.solve(H, S.T @ W @ free)
        states = (free + S @ i).reshape(n, 3)
        return i, states, H @ i + S.T @ W @ free

    i, st, grad = solve(m, lam, mu)
    A, B = m["A"], m["B"]
    z = np.vstack([[p0, 0, 0], st])
    co = np.zeros((T + 1, 3))
    Acl = A - np.outer(B, [1.0, 0, 0])
    for t in range(T, 0, -1):
        co[t - 1] = 2 * np.diag([1.0, lam, 0]) @ z[t] + (Acl.T @ co[t] if t < T else 0)
    foc = max(abs(2 * mu * i[t] + B @ co[t]) for t in range(T))
    est = [table("Optimal path", ["Quarter", "Interest rate (deviation)", "Inflation", "Gap", "Costate of inflation"], [[t + 1, i[t], st[t, 0], st[t, 1], co[t, 0]] for t in range(min(T, 12))]),
           table("Summary", ["Quantity", "Value"], [["First-quarter rate", i[0]], ["Inflation at the end", st[-1, 0]], ["Total loss", float(np.sum(st[:, 0] ** 2 + lam * st[:, 1] ** 2 + mu * i ** 2))]])]
    diag = tests_table([["Maximum principle: largest violation of dH/di = 0", f(foc, 8), None, "should be near zero"], ["Gradient norm of the stacked problem", f(np.linalg.norm(2 * grad), 8), None, ""]], "Optimality conditions")
    rob = _macro_robust(x, p, r, m, lam, mu, bcal, lambda mm, l, u: solve(mm, l, u)[0][0]) + [("Twice the horizon", lambda: (solve(m, lam, mu, T_=2 * T)[0][0], None))]
    tb = robust_table(rob)
    tb["note"] = "The estimate is the first-quarter interest rate."
    return paper("opt_control", "Optimal disinflation path", len(d), [stat("First-quarter rate", i[0]), stat("Inflation at the end", st[-1, 0])], pre, spec, est, diag, tb,
                 [chart("Optimal path", list(range(1, T + 1)), [("Interest rate", i), ("Inflation", st[:, 0]), ("Gap", st[:, 1])], "Quarter", "Deviation, points")], notes)


@register(MODELS, "opt_qp", G, "Quadratic programming: two instruments and two targets",
          [F("unemp", "Unemployment rate (or output gap)"), F("inflation", "Inflation (annualised, quarterly)"), F("rate", "Policy interest rate"), F("spending", "Government spending growth"),
           F("activity", "The first variable is", "select", "unemp", [["unemp", "An unemployment rate"], ["gap", "An output gap"]]), F("time", "Date column", required=False), F("infl", "Inflation column is", "select", "quarterly", [["quarterly", "Quarterly, annualised"], ["annual", "Already a four-quarter rate"]]),
           F("target", "Inflation target", "num", 2), F("cost", "Cost of moving instruments", "num", 0.1), F("gmax", "Largest rise in spending growth", "num", 5),
           F("bcal", "Demand sensitivity to use if the data give the wrong sign", "num", 0.1), F("gcal", "Spending effect to use if the data give the wrong sign", "num", 0.05), F("horizon", "Horizon in quarters", "num", 8)])
def opt_qp(df, s):
    d, x, p, r, plev, i = _series(df, s, extra=("spending",))
    g = d[s["spending"]].to_numpy(float)
    g = g - g.mean()
    t = np.arange(5, len(x))
    IS = Fit(x[t], add_const(x[t - 1], x[t - 2], r[t - 1], g[t - 1]), hac=4)
    PC = Fit(p[t], add_const(p[t - 1], x[t - 1]), hac=4)
    bcal, gcal = float_option(s, "bcal", 0.1, "Sensitivity"), float_option(s, "gcal", 0.05, "Effect")
    b = -IS.b[3] if -IS.b[3] > 0.01 else bcal
    gam = IS.b[4] if IS.b[4] > 0.001 else gcal
    A = np.array([[min(PC.b[1], 0.999), PC.b[2], 0], [0, IS.b[1], IS.b[2]], [0, 1, 0]])
    h = int_option(s, "horizon", 8, 2, 20, "Horizon")
    tgt, cost, gmax = float_option(s, "target", 2.0, "Target"), float_option(s, "cost", 0.1, "Cost"), float_option(s, "gmax", 5.0, "Limit")
    base = np.array([float(d[s["inflation"]].tail(1 if s.get("infl") == "annual" else 4).mean()) - tgt, float(x[-1])])

    def mult(bb, gg):
        out = []
        for di, dg in ((1, 0), (0, 1)):
            z = np.zeros(3)
            for _ in range(h):
                z = A @ z + np.array([0, -bb * (di - z[0]) + gg * dg, 0])
            out.append(z[:2])
        return np.array(out).T

    def solve(bb=b, gg=gam, c=cost, gm=gmax):
        M = mult(bb, gg)
        obj = lambda u: float(np.sum((base + M @ u) ** 2) + c * u @ u)
        res = optimize.minimize(obj, [0, 0], method="SLSQP", jac=lambda u: 2 * M.T @ (base + M @ u) + 2 * c * u, bounds=[(None, None), (None, gm)], options={"ftol": 1e-13, "maxiter": 500})
        return res.x, M, obj

    u, M, obj = solve()
    e = base + M @ u
    grad = 2 * M.T @ e + 2 * cost * u
    bind = u[1] >= gmax - 1e-6
    pre = [descriptives(d, [s["unemp"], s["inflation"], s["rate"], s["spending"]]),
           tests_table([test_row("Demand falls when the real rate rises", -IS.b[3], float(IS.wald([3])[1]), "estimate used" if b == -IS.b[3] else "wrong sign or near zero: your value is used"),
                        test_row("Demand rises with government spending", IS.b[4], float(IS.wald([4])[1]), "estimate used" if gam == IS.b[4] else "wrong sign or near zero: your value is used")], "Are the instrument effects identified?")]
    spec = [coef_table(["Constant", "Gap(-1)", "Gap(-2)", "Real rate(-1)", "Spending growth(-1)"], IS.b, IS.se, "Demand equation", dist="z"),
            table("Effect of one unit of each instrument after the horizon", ["Target", "Interest rate", "Spending growth"], [["Inflation", M[0, 0], M[0, 1]], ["Gap", M[1, 0], M[1, 1]]])]
    est = table("Optimal policy mix", ["Quantity", "Value"], [["Change in the interest rate", u[0]], ["Change in spending growth", u[1]], ["Inflation minus target", e[0]], ["Gap", e[1]], ["Objective", obj(u)], ["Objective with no change", obj(np.zeros(2))]])
    diag = tests_table([["Stationarity of the interest rate", f(grad[0], 6), None, "should be 0"], ["Multiplier on the spending limit", f(-grad[1] if bind else 0, 6), None, "binding" if bind else "not binding"],
                        ["Rank of the instrument-effect matrix", f(np.linalg.matrix_rank(M), 0), None, "2: both targets can be hit; 1: the instruments work through one channel"], ["Condition number", f(np.linalg.cond(M), 2), None, "large values mean the instruments act alike"]], "Optimality and Tinbergen conditions")
    rob = [(l, (lambda kw=kw: (float(solve(**kw)[0][0]), None))) for l, kw in [("Baseline", {}), ("No cost of moving instruments", dict(c=1e-8, gm=1e9)), ("Cost tripled", dict(c=3 * cost)), ("Tighter spending limit", dict(gm=gmax / 2)),
                                                                                ("Interest-rate effect 50% larger", dict(bb=1.5 * b)), ("Spending effect 50% larger", dict(gg=1.5 * gam))]]
    tb = robust_table(rob)
    tb["note"] = "The estimate is the change in the interest rate."
    notes = ["Where an estimate has the wrong sign, your calibrated value replaces it; report this."] if (b == bcal or gam == gcal) else []
    if np.linalg.matrix_rank(M) < 2:
        notes = notes + ["In this model both instruments act only through demand, so they cannot steer inflation and the gap independently (Tinbergen's condition fails)."]
    g_ = np.linspace(u[0] - 3, u[0] + 3, 31)
    return paper("opt_qp", "Policy mix", len(d), [stat("Interest rate change", u[0]), stat("Spending growth change", u[1])], pre, spec, est, diag, tb,
                 [chart("Objective by interest rate change", list(g_), [("Objective", [obj(np.array([a, u[1]])) for a in g_])], "Rate change", "Objective")], notes)


# ------------------------------------------------------------------ allocation problems
@register(MODELS, "opt_lagrange", G, "Lagrange multipliers: allocating a public investment budget",
          [F("y", "Output"), F("public", "Types of public capital to fund", "cols"), F("controls", "Other inputs", "cols"), F("unit", "Unit (for the fixed-effects check)", required=False), F("budget", "Budget (0 = the current average total)", "num", 0)])
def opt_lagrange(df, s):
    d = data(df, s, ["y", "public", "controls"], keep=("unit",), min_n=60)
    pub, ctr = list(s["public"]), list(s["controls"])
    if len(pub) < 2:
        raise OESError("Choose at least two types of public capital.")
    V = d[[s["y"]] + pub + ctr].to_numpy(float)
    if (V <= 0).any():
        raise OESError("All variables must be positive: the model is in logs.")
    L = np.log(V)
    fit = Fit(L[:, 0], add_const(L[:, 1:]), cluster=d[s["unit"]] if s.get("unit") else None)
    beta = fit.b[1:1 + len(pub)]
    budget = float_option(s, "budget", 0.0, "Budget") or float(d[pub].mean().sum())
    if budget <= 0:
        raise OESError("The budget must be positive.")

    def alloc(bt, B=budget):
        w = np.maximum(bt, 0)
        if w.sum() <= 0:
            raise OESError("No type of capital has a positive estimated elasticity, so there is nothing to allocate.")
        return B * w / w.sum(), w.sum() / B

    a, mult = alloc(beta)
    cur = d[pub].mean().to_numpy()
    cur = cur * budget / cur.sum()
    pos = beta > 0
    gain = float(np.sum(beta[pos] * np.log(a[pos] / cur[pos])))
    pre = [descriptives(d, [s["y"]] + pub + ctr)]
    spec = coef_table(["Constant"] + [f"log {v}" for v in pub + ctr], fit.b, fit.se, "Cobb-Douglas production function (pooled)", dist="z")
    est = [table("Optimal allocation", ["Type", "Elasticity", "Current mix", "Optimal", "Marginal product per unit"], [[v, beta[j], cur[j], a[j], max(beta[j], 0) / a[j] if a[j] > 0 else None] for j, v in enumerate(pub)]),
           table("Summary", ["Quantity", "Value"], [["Budget", budget], ["Multiplier: proportional output gain per extra unit", mult], ["Proportional output gain from reallocating funded types", gain]])]
    num = optimize.minimize(lambda z: -np.sum(beta[pos] * np.log(z)), np.full(pos.sum(), budget / pos.sum()), method="SLSQP", bounds=[(budget * 1e-6, None)] * int(pos.sum()),
                            constraints={"type": "eq", "fun": lambda z: z.sum() - budget}, options={"ftol": 1e-14, "maxiter": 500})
    diag = tests_table([["Budget constraint: spent minus budget", f(a.sum() - budget, 6), None, "should be 0"], ["Closed form against numerical solver: largest gap", f(np.max(np.abs(num.x - a[pos])) / budget, 6), None, "share of budget"],
                        ["Types with a non-positive elasticity", f((~pos).sum(), 0), None, "they receive nothing: treat with caution"]], "Optimality checks")
    biggest = int(np.argmax(a))
    share = lambda bt: (alloc(bt)[0][biggest] / budget, None)

    def fe():
        if not s.get("unit"):
            raise OESError("No unit column chosen.")
        g = d[s["unit"]].to_numpy()
        M = pd.DataFrame(L).groupby(g).transform(lambda c: c - c.mean()).to_numpy()
        return share(Fit(M[:, 0], M[:, 1:], cluster=g, absorbed=len(np.unique(g))).b[:len(pub)])

    half = len(d) // 2
    rob = [("Baseline: share of the largest item", lambda: share(beta)), ("Unit fixed effects", fe), ("First half of the rows", lambda: share(Fit(L[:half, 0], add_const(L[:half, 1:])).b[1:1 + len(pub)])),
           ("Second half of the rows", lambda: share(Fit(L[half:, 0], add_const(L[half:, 1:])).b[1:1 + len(pub)])), ("Constant returns imposed", lambda: share(Fit(L[:, 0] - L[:, -1], add_const(L[:, 1:-1] - L[:, -1:])).b[1:1 + len(pub)]))]
    return paper("opt_lagrange", "Budget allocation", len(d), [stat("Largest item", pub[biggest]), stat("Its share", a[biggest] / budget)], pre, spec, est, diag, robust_table(rob),
                 [chart("Current and optimal allocation", pub, [("Current", cur), ("Optimal", a)], "", "Amount", kind="bar")],
                 ["Production-function elasticities are associations, not causal effects; the allocation is only as good as they are."])


def _lp_data(df, s):
    d = data(df, s, ["benefit", "resources"] + (["minimum"] if s.get("minimum") else []), keep=("name",), min_n=2)
    res = list(s["resources"])
    try:
        lim = np.array([float(v) for v in str(s.get("limits", "")).replace(";", ",").split(",") if v.strip()])
    except ValueError:
        raise OESError("Limits must be numbers separated by commas.")
    if len(lim) != len(res):
        raise OESError(f"Give one limit for each resource column ({len(res)}), in the same order.")
    c = d[s["benefit"]].to_numpy(float)
    A = d[res].to_numpy(float).T
    mins = d[s["minimum"]].to_numpy(float) if s.get("minimum") else np.zeros(len(d))
    names = d[s["name"]].astype(str).tolist() if s.get("name") else [f"item {j + 1}" for j in range(len(d))]
    return d, c, A, lim, mins, names, res


def _lp(c, A, lim, mins):
    r = optimize.linprog(-c, A_ub=A, b_ub=lim, bounds=[(m, None) for m in mins], method="highs")
    if not r.success:
        raise OESError("No feasible solution, or the problem is unbounded: check the limits and minimums.")
    return r


LP_FIELDS = [F("name", "Item names", required=False), F("benefit", "Benefit per unit"), F("resources", "Resource used per unit (one column each)", "cols"),
             F("limits", "Limit for each resource, comma-separated", "str", "12000, 400"), F("minimum", "Required minimum quantity (optional)", required=False)]


def _lp_paper(mid, title, df, s, dual_focus):
    d, c, A, lim, mins, names, res = _lp_data(df, s)
    r = _lp(c, A, lim, mins)
    z, val = r.x, -r.fun
    price = -r.ineqlin.marginals
    low = r.lower.marginals
    used = A @ z
    pre = [descriptives(d, [s["benefit"]] + res), table("Feasibility of the minimums", ["Resource", "Needed by the minimums", "Limit"], [[v, (A @ mins)[k], lim[k]] for k, v in enumerate(res)])]
    spec = table("The programme", ["Item", "Benefit"] + res + ["Minimum"], [[n, c[j]] + list(A[:, j]) + [mins[j]] for j, n in enumerate(names)], "Maximise total benefit subject to the limits: " + ", ".join(f"{v} <= {lim[k]:g}" for k, v in enumerate(res)))
    primal = table("Optimal quantities", ["Item", "Quantity", "Benefit", "Reduced cost"], [[n, z[j], c[j] * z[j], low[j]] for j, n in enumerate(names)], f"Total benefit {val:,.4g}.")
    shadow = table("Shadow prices", ["Resource", "Used", "Limit", "Binding", "Gain from one more unit"], [[v, used[k], lim[k], "yes" if abs(used[k] - lim[k]) < 1e-6 else "no", price[k]] for k, v in enumerate(res)])
    y = np.maximum(price, 0)
    dual_val = float(lim @ y + mins @ np.minimum(c - A.T @ y, 0))
    checks = [["Strong duality: primal minus dual value", f(val - dual_val, 6), None, "should be 0"], ["Complementary slackness", f(float(np.abs(y * (lim - used)).sum()), 6), None, "should be 0"]]
    one = []
    for k, v in enumerate(res):
        l2 = lim.copy()
        l2[k] += 1
        one.append([v, price[k], -_lp(c, A, l2, mins).fun - val])
    verify = table("Shadow price checked by re-solving", ["Resource", "Shadow price", "Actual gain from one more unit"], one)
    rob = [("Baseline value", lambda: (val, None))] + [(f"{v} 10% lower", (lambda k=k: (-_lp(c, A, lim * np.where(np.arange(len(lim)) == k, 0.9, 1), mins).fun, None))) for k, v in enumerate(res)]
    rob += [("All benefits of the largest item 10% lower", lambda: (-_lp(c * np.where(np.arange(len(c)) == int(np.argmax(c * z)), 0.9, 1), A, lim, mins).fun, None)), ("No minimum requirements", lambda: (-_lp(c, A, lim, mins * 0).fun, None))]
    tb = robust_table(rob)
    tb["note"] = "The estimate is the total benefit."
    k = int(np.argmax(price))
    g = np.linspace(0.6, 1.4, 17) * lim[k]
    ch = chart(f"Total benefit by the limit on {res[k]}", list(g), [("Benefit", [-_lp(c, A, np.where(np.arange(len(lim)) == k, v, lim), mins).fun if np.all(A @ mins <= np.where(np.arange(len(lim)) == k, v, lim)) else np.nan for v in g])], res[k], "Total benefit")
    est = [shadow, primal] if dual_focus else [primal, shadow]
    return paper(mid, title, len(d), [stat("Total benefit", val), stat("Highest shadow price", price.max())], pre, spec, est, [tests_table(checks, "Duality checks"), verify], tb, [ch],
                 ["Quantities may be fractions; use the integer-programming model if they must be whole."])


@register(MODELS, "opt_lp", G, "Linear programming: allocating limited resources", LP_FIELDS)
def opt_lp(df, s):
    return _lp_paper("opt_lp", "Linear programme", df, s, False)


@register(MODELS, "opt_dual", G, "Duality and shadow prices: which limit to relax", LP_FIELDS)
def opt_dual(df, s):
    return _lp_paper("opt_dual", "Shadow prices", df, s, True)


@register(MODELS, "opt_integer", G, "Integer programming: choosing public projects",
          [F("name", "Project names", required=False), F("benefit", "Benefit"), F("cost", "Cost"), F("budget", "Budget", "num", 100)])
def opt_integer(df, s):
    d = data(df, s, ["benefit", "cost"], keep=("name",), min_n=3)
    b, c = d[s["benefit"]].to_numpy(float), d[s["cost"]].to_numpy(float)
    n = len(d)
    if n > 500 or (c <= 0).any():
        raise OESError("Use at most 500 projects, all with positive cost.")
    names = d[s["name"]].astype(str).tolist() if s.get("name") else [f"project {j + 1}" for j in range(n)]
    B = float_option(s, "budget", 100.0, "Budget")

    def solve(ben=b, cost=c, budget=B):
        r = optimize.milp(-ben, constraints=optimize.LinearConstraint(cost, -np.inf, budget), integrality=np.ones(n), bounds=optimize.Bounds(0, 1))
        if not r.success:
            raise OESError("No solution was found.")
        return r.x.round().astype(int)

    x = solve()
    greedy, spent = np.zeros(n, int), 0.0
    for j in np.argsort(-b / c):
        if spent + c[j] <= B and b[j] > 0:
            greedy[j], spent = 1, spent + c[j]
    rel = optimize.linprog(-b, A_ub=c[None, :], b_ub=[B], bounds=[(0, 1)] * n, method="highs")
    pre = [descriptives(d, [s["benefit"], s["cost"]])]
    spec = table("Projects", ["Project", "Benefit", "Cost", "Benefit per unit of cost"], [[names[j], b[j], c[j], b[j] / c[j]] for j in range(n)][:60])
    est = [table("Chosen projects", ["Project", "Benefit", "Cost"], [[names[j], b[j], c[j]] for j in range(n) if x[j]]),
           table("Comparison", ["Method", "Total benefit", "Total cost"], [["Integer programme", b @ x, c @ x], ["Rank by benefit-cost ratio", b @ greedy, c @ greedy], ["Fractional relaxation (upper bound)", -rel.fun, c @ rel.x]])]
    diag = tests_table([["Budget used", f(c @ x, 4), None, f"of {B:g}"], ["Integrality gap", f(-rel.fun - b @ x, 4), None, "relaxation minus integer value"], ["Whole projects only", None, None, "yes" if set(x) <= {0, 1} else "no"]], "Solution checks")
    chosen = lambda v: (float(b @ v), None)
    rob = [("Baseline benefit", lambda: chosen(x)), ("Budget 10% lower", lambda: chosen(solve(budget=0.9 * B))), ("Budget 10% higher", lambda: chosen(solve(budget=1.1 * B))),
           ("Costs of chosen projects overrun by 10%", lambda: chosen(solve(cost=c * np.where(x == 1, 1.1, 1)))), ("Benefit of the largest chosen project halved", lambda: chosen(solve(ben=b * np.where(np.arange(n) == int(np.argmax(b * x)), 0.5, 1))))]
    tb = robust_table(rob)
    tb["note"] = "The estimate is the total benefit of the chosen set under each variant (baseline benefits)."
    gs = np.linspace(0.4, 1.6, 25) * B
    return paper("opt_integer", "Project selection", n, [stat("Total benefit", float(b @ x)), stat("Projects chosen", int(x.sum()))], pre, spec, est, diag, tb,
                 [chart("Best benefit by budget", list(gs), [("Benefit", [b @ solve(budget=g) for g in gs])], "Budget", "Benefit")])


@register(MODELS, "opt_nlp", G, "Nonlinear programming: energy policy with a cap on fuel",
          [F("cost", "Total cost"), F("output", "Output"), F("plabor", "Price of labour"), F("pcapital", "Price of capital"), F("pfuel", "Price of fuel"), F("cut", "Required cut in fuel use (%)", "num", 20)])
def opt_nlp(df, s):
    keys = ["cost", "output", "plabor", "pcapital", "pfuel"]
    d = data(df, s, keys, min_n=40)
    V = d[[s[k] for k in keys]].to_numpy(float)
    if (V <= 0).any():
        raise OESError("All variables must be positive.")
    C, y, pl, pk, pf = V.T
    ly = np.log(y)
    X = add_const(ly, ly ** 2 / 2, np.log(pl / pf), np.log(pk / pf))
    fit = Fit(np.log(C / pf), X)
    aL, aK = fit.b[3], fit.b[4]
    aF = 1 - aL - aK
    if min(aL, aK, aF) <= 0:
        raise OESError("The estimated cost shares are not all positive, so the technology cannot be inverted.")
    al = np.array([aL, aK, aF])
    price = np.array([np.median(pl), np.median(pk), np.median(pf)])
    q = np.median(y)
    lq = np.log(q)
    C0 = np.exp(fit.b @ [1, lq, lq ** 2 / 2, np.log(price[0] / price[2]), np.log(price[1] / price[2])]) * price[2]
    x0 = al * C0 / price
    cut = float_option(s, "cut", 20.0, "Cut") / 100
    if not 0 <= cut < 0.9:
        raise OESError("The cut must be between 0 and 90 per cent.")

    def solve(k=cut, pr=price, a=al):
        base = a * C0 / pr
        cap = (1 - k) * base[2]
        # z = log(x / base); keep output: a'z = 0; fuel cap: z_F <= log(1-k)
        w = pr * base / C0
        r = optimize.minimize(lambda z: w @ np.exp(z), np.zeros(3), jac=lambda z: w * np.exp(z), method="SLSQP", bounds=[(-5, 5), (-5, 5), (-5, np.log(1 - k))],
                              constraints={"type": "eq", "fun": lambda z: a @ z, "jac": lambda z: a}, options={"ftol": 1e-14, "maxiter": 500})
        if not r.success:
            raise OESError("The solver did not converge: " + r.message)
        x = base * np.exp(r.x)
        lam = w[0] * np.exp(r.x[0]) / a[0]
        tax = lam * a[2] * C0 / cap - pr[2]
        return x, float(pr @ x), float(tax), r

    x1, C1, tax, res = solve()
    pre = [descriptives(d, [s[k] for k in keys])]
    spec = coef_table(["Constant", "log output", "log output squared / 2", "log(labour price / fuel price)", "log(capital price / fuel price)"], fit.b, fit.se, "Cost function (price homogeneity imposed)", dist="z",
                      note=f"Implied cost shares: labour {aL:.3f}, capital {aK:.3f}, fuel {aF:.3f}.")
    est = table("Cost-minimising inputs for the median plant", ["Input", "No cap", "With fuel cap", "Change (%)"], [[n, x0[j], x1[j], 100 * (x1[j] / x0[j] - 1)] for j, n in enumerate(["Labour", "Capital", "Fuel"])] + [["Total cost", C0, C1, 100 * (C1 / C0 - 1)]])
    pol = table("Price instrument with the same effect", ["Quantity", "Value"], [["Fuel tax per unit", tax], ["As a share of the fuel price", tax / price[2]]])
    xt = al / (price + np.array([0, 0, tax]))
    xt = xt * np.exp(al @ np.log(x0 / xt))
    diag = tests_table([["Output constraint residual", f(al @ np.log(x1 / x0), 8), None, "should be 0"], ["Fuel cap residual", f(x1[2] - (1 - cut) * x0[2], 6), None, "should be 0 when binding"],
                        ["Inputs chosen under the tax against under the cap: largest gap", f(np.max(np.abs(xt / x1 - 1)), 6), None, "relative"]], "Kuhn-Tucker and equivalence checks")
    rob = [("Baseline fuel tax share", lambda: (tax / price[2], None)), ("Cut of half the size", lambda: (solve(cut / 2)[2] / price[2], None)), ("Cut 50% larger", lambda: (solve(min(1.5 * cut, 0.85))[2] / price[2], None)),
           ("Capital price 20% lower", lambda: (solve(pr=price * [1, 0.8, 1])[2] / price[2], None)), ("Small plants' estimates", None), ("Large plants' estimates", None)]

    def sub(mask):
        def go():
            f2 = Fit(np.log(C[mask] / pf[mask]), X[mask])
            a = np.array([f2.b[3], f2.b[4], 1 - f2.b[3] - f2.b[4]])
            if a.min() <= 0:
                raise OESError("non-positive cost share")
            return solve(a=a)[2] / price[2], None
        return go

    rob[4] = (rob[4][0], sub(y <= np.median(y)))
    rob[5] = (rob[5][0], sub(y > np.median(y)))
    tb = robust_table(rob)
    tb["note"] = "The estimate is the fuel tax as a share of the fuel price."
    ks = np.linspace(0, 0.5, 21)
    return paper("opt_nlp", "Fuel cap", len(d), [stat("Cost increase (%)", 100 * (C1 / C0 - 1)), stat("Equivalent fuel tax share", tax / price[2])], pre, spec, [est, pol], diag, tb,
                 [chart("Equivalent tax by size of the cut", list(100 * ks), [("Tax share of fuel price", [solve(k)[2] / price[2] for k in ks])], "Cut in fuel use (%)", "Tax share")],
                 ["Fuel is used as a stand-in for emissions. A Cobb-Douglas technology fixes the elasticity of substitution at one."])


@register(MODELS, "opt_barrier", G, "Penalty and interior-point methods: spending under a debt ceiling",
          [F("weight", "Social value weight of spending in each year"), F("revenue", "Revenue in each year (% of GDP)"), F("debt0", "Starting debt (% of GDP)", "num", 55), F("ceiling", "Debt ceiling (% of GDP)", "num", 60),
           F("growth", "Interest rate minus growth (%)", "num", 2), F("discount", "Discount factor", "num", 0.95), F("time", "Year column", required=False)])
def opt_barrier(df, s):
    d = data(df, s, ["weight", "revenue"], keep=("time",), time="time", min_n=3)
    T = len(d)
    if T > 40:
        raise OESError("Use at most 40 years.")
    w0, rev = d[s["weight"]].to_numpy(float), d[s["revenue"]].to_numpy(float)
    d0, cap = float_option(s, "debt0", 55.0, "Debt"), float_option(s, "ceiling", 60.0, "Ceiling")
    rg, beta = float_option(s, "growth", 2.0, "r - g") / 100, float_option(s, "discount", 0.95, "Discount")
    R = 1 + rg
    M = np.array([[R ** (t - k) if k <= t else 0 for k in range(T)] for t in range(T)])

    def base_of(rv, start):
        return np.array([start * R ** (t + 1) for t in range(T)]) - M @ rv

    def solve(cp=cap, start=d0, rv=rev, bt=beta, w=w0):
        ww = w * bt ** np.arange(T)
        k = base_of(rv, start)
        floor = 0.01 * rv.mean()
        if np.any(k + M @ np.full(T, floor) >= cp):
            raise OESError("The ceiling cannot be met even with almost no spending.")
        g = np.full(T, floor * 2)
        while np.any(k + M @ g >= cp):
            g = (g + floor) / 2
        path = []
        for tau in (10.0, 1.0, 0.1, 0.01, 1e-3, 1e-4, 1e-5):
            def val(z):
                sl = cp - k - M @ z
                return 1e12 if np.any(sl <= 0) or np.any(z <= 0) else -(ww @ np.log(z) + tau * np.log(sl).sum())
            for _ in range(100):
                sl = cp - k - M @ g
                gr = -ww / g + tau * M.T @ (1 / sl)
                H = np.diag(ww / g ** 2) + tau * M.T @ np.diag(1 / sl ** 2) @ M
                step = -np.linalg.solve(H, gr)
                dec = -gr @ step
                if dec < 1e-12:
                    break
                a = 1.0
                while val(g + a * step) > val(g) - 0.25 * a * dec and a > 1e-12:
                    a /= 2
                g = g + a * step
            path.append((tau, g.copy()))
        sl = cp - k - M @ g
        return g, k + M @ g, path[-1][0] / sl, path, ww

    g, debt, mults, path, ww = solve()
    k = base_of(rev, d0)
    pre = [descriptives(d, [s["weight"], s["revenue"]])]
    spec = table("Problem", ["Item", "Value"], [["Years", T], ["Starting debt", d0], ["Ceiling", cap], ["r - g", rg], ["Objective", "discounted sum of weight x log(spending)"]])
    labels = d[s["time"]].astype(str).tolist() if s.get("time") else [str(t + 1) for t in range(T)]
    est = table("Optimal plan", ["Year", "Spending", "Debt", "Shadow value of the ceiling"], [[labels[t], g[t], debt[t], mults[t]] for t in range(T)])
    pen = []
    for rho in (1.0, 100.0, 10000.0):
        r = optimize.minimize(lambda z: -(ww @ np.log(np.maximum(z, 1e-6))) + rho * np.sum(np.maximum(0, k + M @ z - cap) ** 2), g, method="BFGS")
        pen.append([rho, float(np.max(k + M @ r.x)), r.x[0]])
    hist = table("Barrier path", ["Barrier weight", "First-year spending", "Peak debt"], [[t, z[0], float(np.max(k + M @ z))] for t, z in path])
    pt = table("Penalty method (approaches from outside)", ["Penalty weight", "Peak debt", "First-year spending"], pen)
    stationarity = -ww / g + M.T @ mults
    diag = [tests_table([["Stationarity: largest residual", f(np.max(np.abs(stationarity)), 6), None, "should be near 0"], ["Largest debt minus ceiling", f(np.max(debt) - cap, 6), None, "must be <= 0"],
                         ["Largest complementary-slackness product", f(np.max(mults * (cap - debt)), 6), None, "equals the final barrier weight"]], "Kuhn-Tucker conditions"), pt]
    first = lambda **kw: (lambda: (float(solve(**kw)[0][0]), None))
    rob = [("Baseline first-year spending", lambda: (g[0], None)), ("Ceiling 5 points higher", first(cp=cap + 5)), ("Revenue 1 point lower", first(rv=rev - 1)), ("r - g 2 points higher", None),
           ("Discount factor 0.90", first(bt=0.90)), ("Equal weights", first(w=np.full(T, w0.mean())))]

    def higher():
        nonlocal R, M
        keep = R, M
        R = 1 + rg + 0.02
        M = np.array([[R ** (t - j) if j <= t else 0 for j in range(T)] for t in range(T)])
        try:
            return float(solve()[0][0]), None
        finally:
            R, M = keep

    rob[3] = (rob[3][0], higher)
    tb = robust_table(rob)
    tb["note"] = "The estimate is first-year spending."
    return paper("opt_barrier", "Debt ceiling", T, [stat("First-year spending", g[0]), stat("Peak debt", float(debt.max()))], pre, spec, [est, hist], diag, tb,
                 [chart("Spending and debt", labels, [("Spending", g), ("Debt", debt)], "Year", "% of GDP")])


@register(MODELS, "opt_dp", G, "Dynamic programming: a harvest rule for a renewable resource",
          [F("stock", "Stock at the start of each year"), F("catch", "Catch in each year"), F("time", "Year column", required=False), F("beta", "Discount factor", "num", 0.95), F("capacity", "Scale of the stock (0 = largest observed x 1.5)", "num", 0)])
def opt_dp(df, s):
    d = data(df, s, ["stock", "catch"], keep=("time",), time="time", min_n=20)
    st_, h_ = d[s["stock"]].to_numpy(float), d[s["catch"]].to_numpy(float)
    x = st_ - h_
    if (x <= 0).any() or (h_ < 0).any():
        raise OESError("Catches must be non-negative and smaller than the stock.")
    growth = st_[1:] - x[:-1]
    X = np.column_stack([x[:-1], x[:-1] ** 2])
    fit = Fit(growth, X)
    r, q = fit.b[0], -fit.b[1]
    if r <= 0 or q <= 0:
        raise OESError("The data do not show logistic growth (need a positive growth rate and a negative squared term).")
    K = r / q
    beta = float_option(s, "beta", 0.95, "Discount factor")
    if not 0.5 <= beta < 1:
        raise OESError("The discount factor must be between 0.5 and 1.")
    top = float_option(s, "capacity", 0.0, "Scale") or max(st_.max() * 1.5, K * 1.2)

    def solve(rr=r, KK=K, b=beta, n=240, util="sqrt"):
        S = np.linspace(top * 1e-3, top, n)
        Xg = np.linspace(0, top, 2 * n)
        nxt = np.maximum(Xg + rr * Xg * (1 - Xg / KK), 0)
        h = S[:, None] - Xg[None, :]
        u = np.where(h >= 0, np.sqrt(np.maximum(h, 0) / top) if util == "sqrt" else np.log(np.maximum(h, 0) / top + 0.01), -np.inf)
        V = np.zeros(n)
        pol = np.zeros(n, int)
        for it in range(3000):
            cont = b * np.interp(nxt, S, V)
            Q = u + cont[None, :]
            pol_new = Q.argmax(1)
            Vn = Q[np.arange(n), pol_new]
            for _ in range(20):                      # Howard policy improvement
                Vn = u[np.arange(n), pol_new] + b * np.interp(nxt[pol_new], S, Vn)
            err = np.max(np.abs(Vn - V))
            V, pol = Vn, pol_new
            if err < 1e-7:
                break
        return S, S - Xg[pol], V, it, err

    def steady(S, h, rr, KK, s0):
        z = s0
        for _ in range(400):
            left = z - np.interp(z, S, h)
            z = max(left + rr * left * (1 - left / KK), 0)
        return z, float(np.interp(z, S, h))

    S, h, V, it, err = solve()
    zs, hs = steady(S, h, r, K, st_[-1])
    msy = r * K / 4
    pre = [descriptives(d, [s["stock"], s["catch"]])]
    spec = coef_table(["Escapement", "Escapement squared"], fit.b, fit.se, "Logistic growth: next stock - escapement", dist="z", note=f"Implied growth rate {r:.3f} and carrying capacity {K:.4g}.")
    est = [table("Harvest control rule", ["Stock", "Optimal catch", "Share caught"], [[S[j], h[j], h[j] / S[j]] for j in range(23, len(S), 24)]),
           table("Long run under the optimal rule", ["Quantity", "Value"], [["Stock", zs], ["Yearly catch", hs], ["Maximum sustainable yield", msy], ["Latest observed stock", st_[-1]], ["Recommended catch now", float(np.interp(st_[-1], S, h))]])]
    diag = tests_table([["Bellman iteration: final change in the value function", f(err, 9), None, f"after {it + 1} iterations"], ["Catch rises with the stock", None, None, "yes" if np.all(np.diff(h) >= -top / 200) else "no"],
                        test_row("Density dependence (squared term is negative)", fit.b[1] / fit.se[1], float(fit.wald([1])[1]), "H0: no limit to growth")], "Solution checks")

    def cl(**kw):
        def go():
            S2, h2 = solve(**kw)[:2]
            return float(np.interp(st_[-1], S2, h2)), None
        return go

    rob = [("Baseline recommended catch", cl()), ("Finer grid", cl(n=360)), ("Growth 20% lower", cl(rr=0.8 * r)), ("Capacity 20% lower", cl(KK=0.8 * K)), ("Discount factor 0.85", cl(b=0.85)), ("Logarithmic value of catch", cl(util="log"))]
    tb = robust_table(rob)
    tb["note"] = "The estimate is the recommended catch at the latest stock."
    return paper("opt_dp", "Harvest rule", len(d), [stat("Recommended catch", float(np.interp(st_[-1], S, h))), stat("Long-run stock", zs)], pre, spec, est, diag, tb,
                 [chart("Harvest control rule", list(S[::6]), [("Optimal catch", h[::6])], "Stock", "Catch")], ["The growth curve is fitted by least squares without measurement error in the stock."])


for _m in MODELS:
    _m["name"] = _m["name"].removesuffix(" workflow")
    _m["guide"] = "optimisation-guide/%s.html" % _m["id"].removeprefix("opt_")

_MAC = dict(unemp="output_gap", inflation="inflation", rate="policy_rate", time="date", activity="gap", infl="annual")
SPECS = {m: dict(_MAC) for m in ("opt_loss", "opt_zlb", "opt_soc", "opt_envelope", "opt_golden", "opt_gd", "opt_newton", "opt_bfgs", "opt_nm", "opt_frontier", "opt_lqr", "opt_control")}
SPECS["opt_qp"] = dict(_MAC, spending="spending_growth")
SPECS["opt_nm"] = dict(_MAC, floor=3, persist=0.9)
SPECS["opt_zlb"] = dict(_MAC, shock=12)
SPECS["opt_control"] = dict(_MAC, mu=0.5)
SPECS["opt_lagrange"] = dict(y="gsp", public=["hwy", "water", "util"], controls=["pc", "emp"], unit="state")
SPECS["opt_lp"] = SPECS["opt_dual"] = dict(name="item", benefit="people_helped", resources=["money", "space"], limits="12000, 400", minimum="minimum")
SPECS["opt_integer"] = dict(name="project", benefit="benefit", cost="cost", budget=100)
SPECS["opt_nlp"] = dict(cost="cost", output="output", plabor="labor", pcapital="capital", pfuel="fuel")
SPECS["opt_barrier"] = dict(weight="weight", revenue="revenue", time="year")
SPECS["opt_dp"] = dict(stock="stock", catch="catch", time="year")
for _m in MODELS:
    _m["example"]["spec"] = dict(SPECS[_m["id"]])

_SIM = "The example data are simulated (a textbook economy with known coefficients), so you can see the method work. Upload your own data to study a real economy."
_NOTE = {m["id"]: _SIM for m in MODELS if SPECS[m["id"]].get("activity") == "gap"}
_NOTE.update({k: "The example numbers are illustrative, not real data." for k in ("opt_lp", "opt_dual", "opt_integer", "opt_barrier")})
_NOTE["opt_dp"] = "The example fishery data are simulated."
for _m in MODELS:
    if _m["id"] in _NOTE:
        _m["example"]["note"] = _NOTE[_m["id"]]

from .opt_explain import attach  # noqa: E402  - plain-language "why" and "answer" for every run
attach(MODELS)
