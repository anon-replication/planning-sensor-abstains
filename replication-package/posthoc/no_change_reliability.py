"""Post hoc: test case-repeats with a no-change report, and how many were on notices with a changed week.
Usage (from replication-package): python -I no_change_reliability.py <replication-package>"""
import sys
from pathlib import Path
RP = Path(sys.argv[1]); sys.path.insert(0, str(RP / "src"))
from dsoi.experiments import e2_epochs as ep
from dsoi.experiments.e1v2_run import load_replies
from dsoi.experiments.e2_notices import load
from dsoi.experiments.e2_score import score
lm = score(load(RP / "data/e2/cases.jsonl"), load_replies(RP / "results/e2/replies-B.jsonl"), "B")
for m in ["llama3.1:8b", "phi4", "qwen2.5:7b-instruct"]:
    t = ep.Keys([r for r in lm[m] if r["stratum"] != "cancel"], "test")
    nc = t.type == "no_change"; ch = t.D.max(axis=1) > 0
    print(f"{m:22s} no-change reports {nc.sum():3d}, on notices with a changed week {(nc & ch).sum():3d}")
