"""Tabulate stored trial replies: kinds per model x stratum x contract, and A vs B per message.
Diagnosis only (AI-made). Reads results/e2_trial*/replies-*.jsonl; writes nothing outside this folder."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
from dsoi.experiments.e2_contracts import kind_of
from dsoi.experiments.e2_notices import generate, seed_from_token, stratum

R = Path(__file__).resolve().parents[2]
TRIALS = {"e2_trial": "e2-trial-2026-11-25", "e2_trial2": "e2-trial-2026-11-25-b"}
out = []
for d, tok in TRIALS.items():
    cases = {c.id: c for c in generate(0, 1, seed_from_token(tok))}
    for c in "AB":
        for l in open(R / "results" / d / f"replies-{c}.jsonl"):
            r = json.loads(l); case = cases[r["case_id"]]
            i = int(r["message_id"].rsplit("-m", 1)[1])
            p = json.loads(r["text"])
            out.append(dict(trial=d, contract=c, model=r["model"], case=r["case_id"], cat=case.category,
                            stratum=stratum(case), msg=r["message_id"], text=case.messages[i][1],
                            kind=kind_of(r, c), reason=p.get("reason", ""), ops=p.get("ops", []),
                            truth=case.truth))
json.dump(out, open(Path(__file__).parent / "stored_flat.json", "w"), indent=0)
tab = defaultdict(Counter)
for o in out:
    s = "cancel-m1" if o["stratum"] == "cancel" and o["msg"].endswith("m1") else o["stratum"]
    tab[(o["trial"], o["model"], o["contract"], s)][o["kind"]] += 1
for k in sorted(tab): print(k, dict(tab[k]))
