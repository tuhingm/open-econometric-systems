"""Run every 2027 workflow on its simulated data and compare with the truth: python tools/check_2027.py [ids]"""
import sys, time
sys.path[:0] = [".", "tools"]
import importlib
import make_examples_2027 as G
from oes_engine.wf_new_specs import SPECS
import oes_engine.wf_kit as K
mods = {}
for name in ("wf_new_causal", "wf_new_ts", "wf_new_fin", "wf_new_dist", "wf_new_ml"):
    try:
        mods.update({m["id"]: m for m in importlib.import_module("oes_engine." + name).MODELS})
    except ModuleNotFoundError:
        pass
bad = 0
for mid in (sys.argv[1:] or mods):
    t = time.time()
    try:
        r = mods[mid]["fn"](G.make(mid), dict(SPECS[mid]))
        tiles = {x["label"]: x["value"] for x in r["summary"]}
        steps = sorted({int(tb["title"][5]) for tb in r["tables"]})
        fails = [str(row[0]) + ": " + row[-1] for row in r["tables"][-1]["rows"] if str(row[-1]).startswith("not est")]
        msg = ""
        if mid in G.TRUTH:
            lab, val, tol = G.TRUTH[mid]
            ok = abs(tiles[lab] - val) <= tol
            bad += not ok
            msg = f"{'OK ' if ok else 'OFF'} truth {val} got {tiles[lab]}"
        assert steps == [1, 2, 3, 4, 5], steps
        print(f"{mid:18s} {time.time()-t:5.1f}s {msg}  {tiles}  {fails or ''}")
    except Exception as e:
        bad += 1
        import traceback
        print(mid, "FAILED", type(e).__name__, e, traceback.format_exc().splitlines()[-3])
print("problems:", bad)
