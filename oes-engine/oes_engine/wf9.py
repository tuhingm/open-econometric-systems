"""Shared machinery of the nine-stage research workflows.

A nine-stage workflow takes one dataset from the research question to a finished results section. Every table is
labelled with its stage, and every test table carries a verdict and the rule that sends the user to the next stage
or to an alternative branch:

    1 Research question and data design   (structure, T and N, frequency, sample-size warnings)
    2 Pre-estimation tests                 (properties of the data, breaks, dependence, endogeneity, selection)
    3 Model selection                      (a decision tree that chooses the estimator from the pre-tests)
    4 Estimation                           (the baseline and the tree's choice side by side)
    5 Post-estimation diagnostics
    6 Robustness                           (alternative estimators, samples, placebo or falsification, sensitivity)
    7 Extensions and interpretation        (impulse responses, marginal effects, forecasts, simulations)
    8 Paper kit                            (exhibits, method / results / limitations paragraphs, referee questions)
    9 Reproducibility                      (example data, seed, the replication script, package versions)
"""
import json
import re
import sys

import numpy as np

from .core import _TESTS, f, table

STAGES = {1: "Research question and data design", 2: "Pre-estimation tests", 3: "Model selection", 4: "Estimation",
          5: "Post-estimation diagnostics", 6: "Robustness", 7: "Extensions and interpretation", 8: "Paper kit", 9: "Reproducibility"}
STRIP = re.compile(r"^Stage \d+, [^:]+: ")
SITE = "https://tuhingm.github.io/almamun/"


def stage(n, tab):
    """Prefix a table title with its stage."""
    tab["title"] = f"Stage {n}, {STAGES[n].lower()}: {tab['title']}"
    return tab


def stages(n, tabs):
    return [stage(n, t) for t in tabs]


# ---------------------------------------------------------------------------------------------------- stage 1
def frequency_of(labels):
    """Guess the frequency from time labels such as 1960Q1, 1990-01, 2001-03-15 or 1990."""
    s = [str(v) for v in labels[:12]]
    if all(re.fullmatch(r"\d{4}[Qq]\d", v) for v in s):
        return "quarterly", 4
    if all(re.fullmatch(r"\d{4}[-/]\d{1,2}([-/]01)?", v) for v in s) or all(re.fullmatch(r"\d{4}[Mm]\d{1,2}", v) for v in s):
        return "monthly", 12
    if all(re.fullmatch(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", v) for v in s):
        return "daily", 252
    if all(re.fullmatch(r"\d{4}(\.0)?", v) for v in s):
        return "annual", 1
    if all(re.fullmatch(r"\d{4}\.(0|25|5|75)0*", v) for v in s):
        return "quarterly", 4
    return "not detected (labels are not dates)", None


def design_table(question, rows, warnings=()):
    """Stage 1. rows: (item, value, rule) triples. warnings: (condition, text) pairs; true conditions become rows."""
    out = [["Research question", question, "The rest of the workflow answers this question; restate it in the paper's introduction."]]
    out += [[a, b, c] for a, b, c in rows]
    for cond, text in warnings:
        if cond:
            out.append(["Warning", text[0], text[1]])
    return table("Research question and data design", ["Item", "Value", "Rule or implication"], out)


def ts_design(question, labels, T, k, need_T, extra=(), warnings=()):
    """Design rows for one time series sample: span, frequency, T and the observations per parameter."""
    freq, ppy = frequency_of(labels)
    rows = [("Data structure", f"time series, {k} variable(s)", "Single-country time series: inference rests on T, not on cross-section size."),
            ("Sample", f"{labels[0]} to {labels[-1]}", f"{T} observations" + (f", about {T / ppy:.0f} years" if ppy else "")),
            ("Frequency", freq, "Lags, seasonal terms and the robustness subsamples are set in periods of this frequency.")]
    rows += list(extra)
    w = [(T < need_T, (f"T = {T} is below {need_T}", "The asymptotic tests below may be unreliable; rely on the bootstrap or simulated critical values reported and widen the robustness checks."))]
    return design_table(question, rows, list(w) + list(warnings))


# ---------------------------------------------------------------------------------------------------- tests with verdicts
def vrow(test, statistic, p=None, cv=None, verdict="", rule="", nd=4, dist=None, df=None):
    """One row of a verdict table; the test is also recorded for the test report."""
    log = _TESTS.get()
    if log is not None and statistic is not None and p is not None:
        try:
            log.append({"name": test, "stat": float(statistic), "p": float(p), "detail": verdict, "dist": dist, "df": df, "h1": None})
        except (TypeError, ValueError):
            pass
    cvs = cv if isinstance(cv, str) or cv is None else f(cv, 3)
    stt = statistic if isinstance(statistic, str) else f(statistic, nd)
    return [test, stt, f(p, 4) if p is not None else None, cvs, verdict, rule]


def vtable(title, rows, note=None):
    return table(title, ["Test", "Statistic", "p-value", "Critical value (5%)", "Verdict", "Rule: what to do next"], rows, note)


def reject(p, cv=None, stat=None, side="lower", alpha=0.05):
    """True if the null is rejected at alpha, by p-value or by comparing the statistic with a critical value."""
    if p is not None and np.isfinite(p):
        return p < alpha
    if cv is None or stat is None:
        return False
    return stat < cv if side == "lower" else stat > cv


def tree_table(rows, note=None):
    """Stage 3: (question, evidence, answer, consequence) rows; the last row should state the chosen estimator."""
    return table("Model-selection tree", ["Question", "Evidence from the pre-tests", "Answer", "Consequence"], [list(r) for r in rows], note)


# ---------------------------------------------------------------------------------------------------- stage 8
def paper_kit(exhibits, method, results, limitations, referee):
    """Stage 8: the exhibits to report, three paragraphs written from the results, and referee questions with the
    place in the workflow that answers them."""
    t1 = table("Exhibits for the paper", ["Exhibit", "Content", "Source in this workflow"], [list(e) for e in exhibits])
    t2 = table("Text for the paper", ["Part", "Text"], [["Method paragraph", method], ["Results paragraph", results], ["Limitations paragraph", limitations]],
               "Generated from the estimates above; edit the wording, keep the numbers.")
    t3 = table("Questions a referee will ask", ["Question", "Where the workflow answers it"], [list(q) for q in referee])
    return [stage(8, t1), stage(8, t2), stage(8, t3)]


# ---------------------------------------------------------------------------------------------------- stage 9
def _versions(extra=()):
    out = [("Python", sys.version.split()[0])]
    for mod in ("numpy", "pandas", "scipy", "statsmodels") + tuple(extra):
        try:
            m = __import__(mod)
            out.append((mod, getattr(m, "__version__", "?")))
        except Exception:
            out.append((mod, "not installed"))
    return out


def reproducibility(model_id, spec, seed=None, extra_packages=(), note=None):
    """Stage 9: engine version, seed, example dataset, package versions and a replication script."""
    pkg = sys.modules.get(__package__)
    ver = getattr(pkg, "__version__", "?")
    ex = (getattr(pkg, "BY_ID", {}).get(model_id) or {}).get("example") or {}
    file = ex.get("file", "your_data.csv")
    clean = {k: v for k, v in spec.items() if k != "ops" and v not in (None, "", [])}
    rows = [["OES engine version", ver], ["Model id", model_id], ["Random seed", seed if seed is not None else "not used (deterministic)"],
            ["Example dataset", file]]
    if ex.get("file"):
        rows.append(["Download the example", SITE + file])
    rows += [[f"Package: {a}", b] for a, b in _versions(extra_packages)]
    t1 = table("Reproducibility record", ["Item", "Value"], rows,
               note or "The same code runs in the browser (Pyodide 0.27.2 packages) and in Python 3.12 with the versions shown; results match to rounding.")
    code = ["import json, oes_engine as oes", f'data = open("{file.split("/")[-1]}").read()', "spec = " + json.dumps(clean, default=str),
            f'r = oes.run("{model_id}", data, spec)', "oes.summary(r)", "oes.show(r)   # every table, stage by stage",
            'json.dump(r, open("' + model_id + '_results.json", "w"), indent=1)']
    t2 = table("Replication script (Python)", ["Code"], [[c] for c in code],
               "Install the engine with pip install -e oes-engine from the open-econometric-systems repository, put the CSV next to the script and run it.")
    return [stage(9, t1), stage(9, t2)]


def seed_of(spec, default):
    v = spec.get("seed", default)
    try:
        return int(v) if v not in (None, "") else default
    except (TypeError, ValueError):
        return default


def pct(x, nd=1):
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.{nd}f}%"


def num(x, nd=3):
    if x is None:
        return "n/a"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(x):
        return "n/a"
    return f"{x:.{nd}f}"


def pv(p):
    """p-value for text: p < 0.001 or p = 0.034."""
    if p is None or not np.isfinite(p):
        return "p not available"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
