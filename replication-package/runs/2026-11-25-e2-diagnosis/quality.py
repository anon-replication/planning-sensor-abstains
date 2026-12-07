"""For delta replies: does the parser accept them, and do they match the truth for plant X?
Rough check: parsed (L1 contract), weeks covered exactly, point value within 5% of truth. AI-made diagnosis output."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
from dsoi.experiments.e1v2_run import parse
from dsoi.experiments.e2_contracts import kind_of
from dsoi.experiments.e2_notices import generate, seed_from_token, stratum
from dsoi.experiments.e2_world import messages, schema
from dsoi.types import Delta

HERE = Path(__file__).resolve().parent; R = HERE.parents[1]
tok = sys.argv[1] if len(sys.argv) > 1 else "e2-trial-2026-11-25-b"
cases = {c.id: c for c in generate(0, 1, seed_from_token(tok))}
STORED = {"e2-trial-2026-11-25": "e2_trial", "e2-trial-2026-11-25-b": "e2_trial2"}
def rows():
    if tok in STORED:
        for c in "AB":
            for l in open(R / "results" / STORED[tok] / f"replies-{c}.jsonl"): yield f"{c} (stored)", c, json.loads(l)
    for p in sorted((HERE / "replies" / tok).glob("*/*.jsonl")):
        if p.parent.name in ("A", "B"): continue
        for l in open(p): yield p.parent.name, p.parent.name.split("_")[0], json.loads(l)
out = defaultdict(Counter)
for v, base, r in rows():
    if kind_of(r, base) != "delta": continue
    case = cases[r["case_id"]]; i = int(r["message_id"].rsplit("-m", 1)[1])
    msg = messages(case)[i][0]
    res = parse(r, "x", msg, schema())
    key = (r["model"], v, "change" if stratum(case) in ("cut", "increase") else stratum(case))
    out[key]["delta"] += 1
    if not isinstance(res.output, Delta):
        out[key]["rejected"] += 1; continue
    truth = case.truth.get("plant:X", {})
    got = {}
    for op in res.output.ops:
        if op.s != "plant:X" or op.o is None: continue
        for w in range(int(op.vt[0]), int(op.vt[1])): got[w] = op.o.value
    if stratum(case) in ("cut", "increase") and i == 0 and case.category != "conflict":
        weeks_ok = set(got) == set(truth)
        val_ok = weeks_ok and all(abs(got[w] - truth[w]) <= 0.05 * truth[w] for w in truth)
        out[key]["weeks_ok"] += weeks_ok; out[key]["weeks+value_ok"] += val_ok
for k in sorted(out): print(k, dict(out[k]))
