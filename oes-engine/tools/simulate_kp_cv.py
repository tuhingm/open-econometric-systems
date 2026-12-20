"""Simulate 5% critical values of the Kejriwal-Perron type sup-F tests in oes_engine/_breaks_coint.py.

    python tools/simulate_kp_cv.py [reps] [T]        (writes the table to stdout)

Null: y = x'b + u with x independent driftless random walks and u iid N(0, 1); the tests break the constant and the
slopes (q = 1 + number of regressors), trimming 0.15, up to 5 breaks. The F statistics use the same long-run variance
scaling as the engine, so the table matches the statistic the engine computes."""
import sys, json
import numpy as np
sys.path.insert(0, __file__.rsplit("/tools/", 1)[0])
from oes_engine._breaks_coint import kp_tests

reps = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
T = int(sys.argv[2]) if len(sys.argv) > 2 else 400
q_list = [int(a) for a in sys.argv[3].split(",")] if len(sys.argv) > 3 else [2, 3, 4, 5]
rng = np.random.default_rng(20261220)
out = {}
for q in q_list:
    h = int(0.15 * T)
    M = 5
    sup, ud, seq = [], [], []
    for r in range(reps):
        X = np.cumsum(rng.standard_normal((T, q - 1)), 0)
        y = X.sum(1) + rng.standard_normal(T)
        W = np.column_stack([np.ones(T), X])
        res = kp_tests(y, W, np.zeros((T, 0)), M, h)
        sup.append(res["supf"]); ud.append(res["udmax"]); seq.append(res["seq"])
    sup, seq = np.array(sup), np.array(seq)
    out[q] = dict(supf=[float(v) for v in np.percentile(sup, 95, axis=0)], udmax=float(np.percentile(ud, 95)),
                  seq=[float(v) for v in np.percentile(seq, 95, axis=0)], supf10=[float(v) for v in np.percentile(sup, 90, axis=0)],
                  supf1=[float(v) for v in np.percentile(sup, 99, axis=0)], reps=reps, T=T)
    print(q, json.dumps(out[q]), flush=True)
