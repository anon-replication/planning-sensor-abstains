"""Post hoc (7 Dec 2026), stored replies only, no model calls: calibration cell occupancy for the
multi-epoch rule (contract B readers and Laya). Cell = (reply type, reply names the week, week)."""
import json, sys
from pathlib import Path
import numpy as np
RP = Path(sys.argv[1]); sys.path.insert(0, str(RP / "src"))
from dsoi.experiments import e2_epochs as ep
from dsoi.experiments.e2_decisions import LAYA_TYPES, TYPES
from dsoi.experiments.e1v2_run import load_replies
from dsoi.experiments.e2_notices import load
from dsoi.experiments.e2_score import score, score_laya_case
cases = load(RP / "data/e2/cases.jsonl")
lm = score(cases, load_replies(RP / "results/e2/replies-B.jsonl"), "B")
recs = {json.loads(x)["case_id"]: json.loads(x) for x in open(RP / "results/e2/replies-laya.jsonl")}
stored = json.loads((RP / "results/e2/analysis.json").read_text())["readers"]
readers = [("llama3.1:8b/B", "Llama", lm["llama3.1:8b"], TYPES), ("phi4/B", "Phi-4", lm["phi4"], TYPES),
           ("qwen2.5:7b-instruct/B", "Qwen", lm["qwen2.5:7b-instruct"], TYPES),
           ("laya", "Laya", [score_laya_case(c, recs[c.id]) for c in cases if c.id in recs], LAYA_TYPES)]
for key, name, rows, types in readers:
    prim = [r for r in rows if r["stratum"] != "cancel"]
    cal, test = ep.Keys(prim, "calibration"), ep.Keys(prim, "test")
    nw = len(ep.TAU); ncell = len(ep.cells(types)) * nw
    own = pooled_nonempty = empty = 0; own_sizes = []; own_changes = []; few_change = 0
    test_rows_own = test_rows_pooled = test_rows_empty = 0
    detail = []
    for t, sc in ep.cells(types):
        cellmask = (cal.type == t)[:, None] & (cal.S == sc)
        tmask = (test.type == t)[:, None] & (test.S == sc)
        ncell_rows = int(cellmask.sum())
        for k in range(nw):
            n = int(cellmask[:, k].sum()); nch = int((cellmask[:, k] & (cal.D[:, k] == 1)).sum())
            nt = int(tmask[:, k].sum())
            if n >= ep.MIN_KEY_ROWS:
                own += 1; own_sizes.append(n); own_changes.append(nch); test_rows_own += nt
                few_change += (0 < nch < 3)
            elif ncell_rows > 0:
                pooled_nonempty += 1; test_rows_pooled += nt
            else:
                empty += 1; test_rows_empty += nt
        detail.append(f"{t}/{'names' if sc else 'other'}: cal rows by week {[int(cellmask[:, k].sum()) for k in range(nw)]}")
    tot_t = test_rows_own + test_rows_pooled + test_rows_empty
    print(f"{name}: cells {ncell}; own {own} (stored {stored[key]['H2']['primary']['own_week_estimates']}); "
          f"pooled over weeks {pooled_nonempty}; no calibration rows at all {empty}. "
          f"Own-cell size median {int(np.median(own_sizes))}, min {min(own_sizes)}; own cells with 1-2 change rows {few_change}. "
          f"Test key-rows: own {test_rows_own/tot_t:.1%}, pooled {test_rows_pooled/tot_t:.1%}, empty-cell {test_rows_empty/tot_t:.1%} (n={tot_t})")
    for d in detail: print("   ", d)
