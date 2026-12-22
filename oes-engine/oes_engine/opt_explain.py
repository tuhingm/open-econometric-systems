"""Plain-language explanation of every policy-optimization run: the question, why we optimize, and the answer."""
import numpy as np

from . import opt_models as om

RULE_WHY = ("A central bank that reacts too little lets inflation drift; one that reacts too much makes output and interest rates swing. "
            "The right strength of reaction cannot be read from a regression, because the regression describes what the bank did, not what it should do. ")

# id: (the policy question, why we optimize and why with this method)
WHY = {
 "opt_loss": ("Inflation is away from target today. By how much should the policy rate change?",
              "Every rate change has a benefit (inflation closer to target) and a cost (output and rate movements). Optimization finds the change where the last bit of benefit equals the last bit of cost. The loss is smooth and has no limits, so setting its slope to zero solves it exactly."),
 "opt_soc": ("We found a rule where the slope of the loss is zero. Is it really the best rule?",
             "A zero slope also occurs at a worst point or a saddle. The second-order condition checks that the loss curves upwards, so that moving away in any direction makes things worse. Do this before you recommend any optimum."),
 "opt_lagrange": ("The investment budget is fixed. How much should each type of public capital get?",
                  "Giving more to one type means giving less to another. The Lagrange method finds the split where one more unit of money raises output by the same proportion everywhere. If it did not, moving money would raise output."),
 "opt_zlb": ("A recession calls for a large rate cut, but the rate cannot fall below a floor. What should the bank do, and what does the floor cost?",
             "The ordinary rule 'slope equals zero' fails when the best choice is out of reach. Kuhn-Tucker conditions handle limits that may or may not bind, and the multiplier prices the limit: it shows how much loss one point of extra room would remove."),
 "opt_envelope": ("Policymakers disagree on how much output matters. How much does that change the best attainable loss?",
                  "Solving again for every opinion is slow. The envelope theorem says the best loss changes by the variance of the output gap for each unit of extra weight, without solving again. It tells you how sensitive a recommendation is to a value judgement."),
 "opt_lp": ("Money and storage space are limited. How many of each relief item should be bought to help the most people?",
            "Buying the item that helps most per unit uses up one resource while another sits idle. Linear programming weighs all the limits at once and finds the mix that no other feasible mix can beat."),
 "opt_dual": ("We can raise one limit. Should it be money or storage space, and what is it worth?",
              "Every constrained problem has a partner, the dual, whose solution is a price for each limit. These shadow prices say which limit holds the programme back and the most you should pay to relax it."),
 "opt_integer": ("Which projects should the city build with a fixed budget? A project is built fully or not at all.",
                 "The common shortcut ranks projects by benefit per unit of cost and buys down the list. It can leave money unused that no remaining project fits. Integer programming compares whole combinations and finds the best set."),
 "opt_qp": ("Inflation and output are both off target, and we have two instruments. How much should each one move?",
            "Each instrument affects both targets, so they cannot be set one at a time. A quadratic loss with a limit on spending gives one best mix, and shows when the limit stops you."),
 "opt_nlp": ("Fuel use must fall by a set share while output is kept. What is the cheapest way, and what fuel tax would achieve it?",
             "Firms can replace fuel with labour and capital, but not one for one. The trade-off is curved, so linear methods give the wrong mix. Nonlinear programming finds the cheapest inputs, and its multiplier gives the tax that does the same job as the cap."),
 "opt_golden": ("Only one coefficient of the rule is open: how strongly to react to inflation. What value is best?",
                RULE_WHY + "With one unknown, golden-section search narrows the interval that holds the best value, using only the loss itself and no derivatives."),
 "opt_gd": ("How strongly should the policy rate react to inflation and to the output gap?",
            RULE_WHY + "The loss has no formula you can solve by hand, so gradient descent starts from a guess and steps downhill until the slope is flat. It is the basic method behind most numerical optimization."),
 "opt_newton": ("How strongly should the policy rate react to inflation and to the output gap?",
                RULE_WHY + "Newton's method uses the curvature of the loss as well as its slope, so it reaches the best rule in a few steps where gradient descent needs many."),
 "opt_bfgs": ("Should the bank also move its rate gradually, keeping part of last quarter's rate?",
              "Sudden rate changes unsettle markets. Adding last quarter's rate gives a third coefficient. BFGS gets most of Newton's speed without computing second derivatives, which matters as the number of coefficients grows."),
 "opt_nm": ("What rule is best when the rate cannot go below a floor in bad times?",
            "The floor puts a kink in the loss and the loss has to be simulated, so slopes are unreliable. Nelder-Mead compares the loss at a few points and moves away from the worst one. It needs no derivatives."),
 "opt_barrier": ("The government wants to spend early, but debt must never pass a ceiling. What is the best spending plan?",
                 "The limit applies in every year, and spending today adds to debt in all later years. A barrier method adds a cost that grows steeply near the ceiling, solves the smooth problem, then shrinks that cost. The answer approaches the true optimum from inside the limit."),
 "opt_frontier": ("How much output stability must we give up to get more stable inflation?",
                  "There is no single best rule when people weigh the goals differently. Solving for many weights gives the frontier: every rule on it is efficient, and the choice between them is a political one."),
 "opt_dp": ("How much fish should be caught each year, given that today's catch changes tomorrow's stock?",
            "Catching everything now pays this year and ruins later years. Dynamic programming weighs today's catch against the value of the stock left behind and gives a rule for any stock level."),
 "opt_control": ("Inflation starts high. What path should the interest rate follow to bring it down?",
                 "A good first move depends on what will be done later. Optimal control chooses the whole path at once, so early tightening is balanced against the output lost along the way."),
 "opt_lqr": ("What is the best possible way to set the rate from everything we observe today?",
             "A two-coefficient rule ignores part of the information. When the economy is linear and the loss quadratic, the regulator gives the best feedback from all the state variables, and is the benchmark for judging simple rules."),
}


def _rows(r, suffix):
    return next(t for t in r["tables"] if t["title"].endswith(suffix))["rows"]


def _summ(r):
    return {x["label"]: x["value"] for x in r["summary"]}


def _historical(df, s, mid):
    """Loss under the rule the data describe, with the same model and weights as the optimization."""
    d, x, p, r, lam, mu, bcal, m = om._setup(df, s)[:8]
    t = np.arange(5, len(x))
    i = d[s["rate"]].to_numpy(float)
    old = om.Fit(i[t] - np.nanmean(i[t]), om.add_const(p[t], x[t]), hac=4).b[1:]
    nu = om.float_option(s, "nu", 0.5, "Penalty") if mid == "opt_bfgs" else 0.0
    if om._moments(m, old) is None:
        return old, None
    return old, om._loss(m, old, lam, mu, nu)


def _against(df, s, mid, best):
    old, loss = _historical(df, s, mid)
    rule = f"the rule in your data (inflation {old[0]:.2f}, gap {old[1]:.2f})"
    if loss is None:
        return f"In the estimated model, {rule} does not keep inflation stable."
    return f"Compared with {rule}, the loss falls from {loss:.3g} to {best:.3g}, or {100 * (1 - best / loss):.0f}% lower."


def answer(mid, r, df, s):
    """(what to do, what is gained by optimizing)"""
    u = _summ(r)
    if mid == "opt_loss":
        z = u["Optimal rate change"]
        rows = dict((a[0], a[1]) for a in _rows(r, "Optimal rate change"))
        return (f"{'Raise' if z > 0 else 'Cut'} the policy rate by {abs(z):.2f} points and hold it.",
                f"The loss falls from {rows['Loss with no change']:.3g} with no change to {rows['Loss with the optimal change']:.3g}.")
    if mid in ("opt_gd", "opt_newton", "opt_soc", "opt_frontier", "opt_envelope"):
        a, b = u["Response to inflation"], u["Response to the gap"]
        what = f"Raise the policy rate by {a:.2f} points for each point of inflation above average, and by {b:.2f} for each point of output gap."
        if mid == "opt_soc":
            what = "Yes, it is a minimum: the loss rises in every direction. " + what
        if mid == "opt_envelope":
            what = f"Each extra unit of weight on output adds about {u['dV/dlambda']:.3g} to the best loss. " + what
        if mid == "opt_frontier":
            rows = _rows(r, "Efficient rules")
            what = f"Going from weight {rows[0][0]:g} to {rows[-1][0]:g} on output moves inflation variance from {rows[0][3]:.3g} to {rows[-1][3]:.3g} and gap variance from {rows[0][4]:.3g} to {rows[-1][4]:.3g}. At your weight: " + what
        return what, _against(df, s, mid, u["Loss"])
    if mid == "opt_golden":
        return f"React by {u['Response to inflation']:.2f} points to each point of inflation, with the gap response fixed.", _against(df, s, mid, u["Loss"])
    if mid == "opt_bfgs":
        two, full = (row[1] for row in _rows(r, "Value of the extra term"))
        return (f"Put a weight of {u['Smoothing']:.2f} on last quarter's rate, with responses of {u['Response to inflation']:.2f} to inflation and {_rows(r, 'Optimized rule with smoothing')[1][1]:.2f} to the gap.",
                f"Smoothing lowers the loss from {two:.3g} to {full:.3g}. " + _against(df, s, mid, full))
    if mid == "opt_nm":
        rows = _rows(r, "Rules with and without the floor")
        return (f"With the floor, react by {rows[1][1]:.2f} to inflation and {rows[1][2]:.2f} to the gap (without it: {rows[0][1]:.2f} and {rows[0][2]:.2f}).",
                f"The floor raises the best simulated loss from {rows[0][3]:.3g} to {rows[1][3]:.3g}.")
    if mid == "opt_zlb":
        rows = dict((a[0], a[1]) for a in _rows(r, "Constrained optimum"))
        if rows["Binding?"] == "yes":
            return (f"Set the rate at the floor, {rows['Rate chosen']:.2f}. Without the floor the best rate would be {rows['Rate wanted without the bound']:.2f}.",
                    f"The floor costs {rows['Loss cost of the bound']:.3g} in loss. Other tools (fiscal policy, guidance) are worth up to that much.")
        return f"Set the rate at {rows['Rate chosen']:.2f}. The floor does not bind.", "The floor costs nothing in this case."
    if mid == "opt_lqr":
        rows = _rows(r, "Optimal feedback rule: i = sum of coefficient x state")
        return (f"Set the rate as {rows[0][1]:.2f} x inflation + {rows[1][1]:.2f} x gap {rows[2][1]:+.2f} x last quarter's gap (all as deviations from average).",
                "No other rule based on these variables gives a lower discounted loss in this model. Use it to judge how much a simpler rule gives up.")
    if mid == "opt_control":
        rows = _rows(r, "Optimal path")
        return (f"Start with the rate {rows[0][1]:.2f} points above normal and ease it gradually.",
                f"Inflation falls from {om.float_option(s, 'start', 4.0, 'Start'):g} points above target to {u['Inflation at the end']:.2f} by the last quarter.")
    if mid == "opt_qp":
        rows = dict((a[0], a[1]) for a in _rows(r, "Optimal policy mix"))
        a, b = rows["Change in the interest rate"], rows["Change in spending growth"]
        return (f"{'Raise' if a > 0 else 'Cut'} the interest rate by {abs(a):.2f} points and {'raise' if b > 0 else 'cut'} spending growth by {abs(b):.2f} points.",
                f"The loss falls from {rows['Objective with no change']:.3g} with no change to {rows['Objective']:.3g}. Both instruments work through demand, so both targets cannot be hit exactly.")
    if mid == "opt_lagrange":
        rows = _rows(r, "Optimal allocation")
        gain = _rows(r, "Summary")[2][1]
        return ("Split the budget: " + ", ".join(f"{a[0]} {100 * a[3] / sum(q[3] for q in rows):.0f}%" for a in rows) + ".",
                f"Compared with the current mix, the model predicts about {100 * (np.exp(gain) - 1):.1f}% more output from the same money. The elasticities are associations, so treat this as a direction, not a forecast.")
    if mid in ("opt_lp", "opt_dual"):
        q = _rows(r, "Optimal quantities")
        sh = _rows(r, "Shadow prices")
        _, c, A, lim, mins, names, res = om._lp_data(df, s)
        share = np.min((lim - A @ mins) / A.sum(axis=1))
        even = float(c @ (mins + max(share, 0)))
        what = "Buy " + ", ".join(f"{a[1]:.0f} of {a[0]}" for a in q if a[1] > 1e-6) + "."
        gain = f"This helps {u['Total benefit']:.0f}, against {even:.0f} if the spare resources were split into equal quantities of every item."
        if mid == "opt_dual":
            what = "One more unit of " + " and ".join(f"{a[0]} is worth {a[4]:.3g}" for a in sh) + " in benefit."
            gain = "Do not pay more than these prices to relax a limit. " + gain
        return what, gain
    if mid == "opt_integer":
        rows = dict((a[0], a[1]) for a in _rows(r, "Comparison"))
        chosen = ", ".join(a[0] for a in _rows(r, "Chosen projects"))
        ip, greedy = rows["Integer programme"], rows["Rank by benefit-cost ratio"]
        return f"Build: {chosen}.", (f"Total benefit is {ip:g}, against {greedy:g} from ranking by benefit per unit of cost." if ip > greedy + 1e-9 else f"Total benefit is {ip:g}; here the simple ranking reaches the same value.")
    if mid == "opt_nlp":
        return (f"Cut fuel by using more labour and capital. A fuel tax of {100 * u['Equivalent fuel tax share']:.0f}% of the fuel price would bring the same choice.",
                f"Total cost rises by {u['Cost increase (%)']:.1f}% at the old prices: the cheapest possible price of meeting the cap with this technology.")
    if mid == "opt_barrier":
        rows = _rows(r, "Optimal plan")
        hit = [a[0] for a in rows if a[3] > 0.01]
        return (f"Spend {rows[0][1]:.1f}% of GDP in {rows[0][0]} and {rows[-1][1]:.1f}% in {rows[-1][0]}.",
                f"Debt stays within the ceiling in every year{', and the ceiling binds from ' + str(hit[0]) if hit else ''}. The shadow values show in which years a higher ceiling would matter.")
    if mid == "opt_dp":
        rows = dict((a[0], a[1]) for a in _rows(r, "Long run under the optimal rule"))
        return (f"Catch about {rows['Recommended catch now']:.0f} now. In the long run the stock settles near {rows['Stock']:.0f} with a catch of {rows['Yearly catch']:.0f} a year.",
                f"The rule keeps the yearly catch close to the largest sustainable one ({rows['Maximum sustainable yield']:.0f}).")
    raise KeyError(mid)


def attach(models):
    for m in models:
        def run(df, s, _fn=m["fn"], _id=m["id"]):
            r = _fn(df, s)
            what, gain = answer(_id, r, df, s)
            q, why = WHY[_id]
            r["explain"] = [["The question", q], ["Why we optimize", why], ["The answer", what], ["What optimizing gains", gain]]
            return r
        m["fn"] = run
