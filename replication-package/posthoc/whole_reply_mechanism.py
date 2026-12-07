"""Post hoc: at the primary setting, share of test key-rows (queried case-repeats) whose plan
hedges after a reply that shows the week as stored (asst = H at some arrival period), per-key and
whole-reply; and for Laya, which branch drives the loss difference."""
import sys, runpy, numpy as np
sys.argv = [sys.argv[0], sys.argv[1], "/dev/null"]
src = open(sys.argv[0].replace("whole_reply_mechanism.py", "whole_reply.py")).read().split("rows_out = []")[0]
g = {}; exec(compile(src, "whole_reply.py", "exec"), g)
ep, np = g["ep"], g["np"]
for name, rows, types in g["readers"]:
    prim = [r for r in rows if r["stratum"] != "cancel"]
    cal, test = ep.Keys(prim, "calibration"), ep.Keys(prim, "test")
    cal.mix = g["mix_weights"](cal.stratum, cal.change, np.ones(len(cal.change)), test.stratum, test.change, np.ones(len(test.change)))
    nat = float(test.change.mean()); st = g["PRIMARY"]; h = ep.h_fn(st["c"], st["shape"])
    est = ep.estimate(cal, st["lam"], nat, st["hedge"], types); P0 = g["p0_by_type"](cal, nat, types)
    tot = {False: 0, True: 0}; n = 0; flip = 0
    for t, sc in ep.cells(types):
        for k, tau in enumerate(ep.TAU):
            m = int(((test.type == t) & (test.S[:, k] == sc)).sum())
            if not m: continue
            n += m; pl = {wh: g["plan_w"](est[(t, sc, k)], int(tau), st["rho"], st["s"], h, P0[t], wh) for wh in (False, True)}
            for wh in (False, True): tot[wh] += m * any(v == "H" for v in pl[wh]["asst"].values())
            flip += m * (pl[False]["asst"] != pl[True]["asst"])
    print(f"{name:6s} key-rows hedging after a confirming reply: per-key {tot[False]/n:.1%}, whole {tot[True]/n:.1%}; key-rows whose post-reply choice changes {flip/n:.1%}")
