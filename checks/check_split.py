"""Check the exploratory split of no-readings in main.tex against the study's own replay.

    replication-package/.venv/bin/python -I checks/check_split.py   # from the repository root

Stored replies only, no model calls (about 30 s). Contract B, test notices, language models.
Exits 1 if any count or ratio in the text differs from the replay, or if the replay does not
reproduce the likelihood ratios stored in results/e2/analysis.json.
"""
import collections
import csv
import json
import sys
from pathlib import Path

RP = Path(__file__).resolve().parents[1] / "replication-package"
sys.path.insert(0, str(RP / "src"))
from dsoi.experiments.e1v2_run import load_replies  # noqa: E402
from dsoi.experiments.e2_notices import load  # noqa: E402
from dsoi.experiments.e2_score import score  # noqa: E402

# (change: abstain, refused; quiet: abstain, refused), of 182 change and 140 quiet case-repeats
EXPECTED = {"llama3.1:8b/B": (0, 43, 23, 12), "phi4/B": (0, 1, 27, 0), "qwen2.5:7b-instruct/B": (0, 9, 45, 2)}
RANGES = {"abstain": ("0.008", "0.016"), "refused": ("2.3", "2.9")}

meta = {c["id"]: c for c in map(json.loads, (RP / "data/e2/cases.jsonl").read_text().splitlines())}
rows = score(load(RP / "data/e2/cases.jsonl"), load_replies(RP / "results/e2/replies-B.jsonl"), "B")
stored = json.loads((RP / "results/e2/analysis.json").read_text())["readers"]
bad, lr = [], {"abstain": [], "refused": []}
split_lr = {}
ratio = lambda a, b, nc, nq: ((a + .5) / (nc + 1.5)) / ((b + .5) / (nq + 1.5))
for model, rs in rows.items():
    key = f"{model}/B"
    n, c = collections.Counter(), collections.Counter()
    for r in rs:
        m = meta[r["case_id"]]
        if m["split"] != "test" or m["category"] == "cancel":
            continue
        cls = "change" if m["expect"] == "change" else "quiet"
        n[cls] += 1
        if r["reply_type"] == "none":
            kinds = set(k for k in r["kinds"] if k in ("abstain", "invalid", "rejected"))
            c[(cls, "abstain" if kinds == {"abstain"} else "refused" if kinds == {"rejected"} else "other")] += 1
    got = (c[("change", "abstain")], c[("change", "refused")], c[("quiet", "abstain")], c[("quiet", "refused")])
    print(f"  {key:24s} change {n['change']}: abstain {got[0]}, refused {got[1]} | quiet {n['quiet']}: abstain {got[2]}, refused {got[3]}")
    if got != EXPECTED[key] or (n["change"], n["quiet"]) != (182, 140) or c[("change", "other")] or c[("quiet", "other")]:
        bad.append(f"{key} counts {got}")
    pooled = ratio(got[0] + got[1], got[2] + got[3], n["change"], n["quiet"])
    if f"{pooled:.4f}" != f"{stored[key]['measures']['likelihood_ratio']['none']:.4f}":
        bad.append(f"{key} replay does not reproduce the stored ratio")
    lr["abstain"].append(ratio(got[0], got[2], n["change"], n["quiet"]))
    lr["refused"].append(ratio(got[1], got[3], n["change"], n["quiet"]))
    split_lr[key] = (lr["abstain"][-1], lr["refused"][-1])
for k, (lo, hi) in RANGES.items():
    d = len(lo.split(".")[1])
    if (f"{min(lr[k]):.{d}f}", f"{max(lr[k]):.{d}f}") != (lo, hi):
        bad.append(f"{k} ratio range {min(lr[k]):.4f} to {max(lr[k]):.4f}")
# fig:lr data (figures/data/lr_by_cause.csv, made by lr_intervals.py): its point ratios equal the
# replay's, and the intervals the text quotes equal the file's.
FIG = Path(__file__).resolve().parents[1] / "figures" / "data" / "lr_by_cause.csv"
fig = {(r[0], r[1]): r[2:] for r in csv.reader(l for l in FIG.read_text().splitlines() if not l.startswith("#"))}
names = {"llama3.1:8b/B": "Llama 3.1 8B", "phi4/B": "Phi-4 14B", "qwen2.5:7b-instruct/B": "Qwen2.5 7B"}
for key in EXPECTED:
    name = names[key]
    a = fig[(name, "Explicit abstentions (exploratory)")][0]
    r = fig[(name, "Refused readings (exploratory)")][0]
    if (a, r) != (f"{split_lr[key][0]:.4f}", f"{split_lr[key][1]:.4f}"):
        bad.append(f"{key}: fig:lr data differ from the replay")
    pooled = fig[(name, "All missing readings (study)")][0]
    if pooled != f"{stored[key]['measures']['likelihood_ratio']['none']:.4f}":
        bad.append(f"{key}: fig:lr study ratio differs from analysis.json")
# Figure 4 prints the counts behind each ratio: they equal the replay's.
for key in EXPECTED:
    name = names[key]
    ac, rc, aq, rq = EXPECTED[key]
    for kind, (kc, kq) in (("Explicit abstentions (exploratory)", (ac, aq)), ("Refused readings (exploratory)", (rc, rq)),
                           ("All missing readings (study)", (ac + rc, aq + rq))):
        if fig[(name, kind)][3:] != [str(kc), "182", str(kq), "140"]:
            bad.append(f"fig:lr counts for {name}, {kind}: {fig[(name, kind)][3:]}")
if fig[("Laya", "All missing readings (study)")][3:] != ["11", "91", "0", "70"]:
    bad.append("fig:lr counts for Laya")
TEXT = {("Llama 3.1 8B", "Refused readings (exploratory)"): ("2.68", "1.56", "5.87"),
        ("Phi-4 14B", "Refused readings (exploratory)"): (None, "0.77", "5.40"),
        ("Qwen2.5 7B", "Refused readings (exploratory)"): (None, "0.77", "19.28")}
for k, want in TEXT.items():
    got = tuple(f"{float(x):.2f}" for x in fig[k])
    if any(w is not None and w != g for w, g in zip(want, got)):
        bad.append(f"text interval {k}: {got}")
print("MISMATCH:\n  " + "\n  ".join(bad) if bad else "every number matches")
sys.exit(1 if bad else 0)
