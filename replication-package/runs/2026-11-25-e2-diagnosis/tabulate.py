"""Tabulate ablation replies against the stored trial baseline (A, B). AI-made diagnosis output.
uv run python runs/2026-11-25-e2-diagnosis/tabulate.py [token]"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
from dsoi.experiments.e2_contracts import kind_of
from dsoi.experiments.e2_notices import generate, seed_from_token, stratum

HERE = Path(__file__).resolve().parent
R = HERE.parents[1]
tok = sys.argv[1] if len(sys.argv) > 1 else "e2-trial-2026-11-25-b"
cases = {c.id: c for c in generate(0, 1, seed_from_token(tok))}
STORED = {"e2-trial-2026-11-25": "e2_trial", "e2-trial-2026-11-25-b": "e2_trial2"}


def grp(cid, mid):
    s = stratum(cases[cid])
    if s in ("cut", "increase"): return "change"
    if s == "cancel": return "cancel-m1" if mid.endswith("m1") else "cancel-m0(cut)"
    return {"no_change": "quiet", "vague": "vague"}[s]


def rows():
    if tok in STORED:
        for c in "AB":
            for l in open(R / "results" / STORED[tok] / f"replies-{c}.jsonl"):
                r = json.loads(l); yield f"{c} (stored)", c, r
    for p in sorted((HERE / "replies" / tok).glob("*/*.jsonl")):
        v = p.parent.name
        if v in ("A", "B"): continue
        for l in open(p):
            r = json.loads(l); yield v, v.split("_")[0], r


tab = defaultdict(Counter); delta_ok = Counter(); order = Counter()
for v, base, r in rows():
    k = kind_of(r, base)
    if v == "B_flag" and k == "abstain" and json.loads(r["text"]).get("no_change") is True:
        k = "no_change(flag)"
    tab[(r["model"], v, grp(r["case_id"], r["message_id"]))][k] += 1
    if r.get("text"):
        order[(v, r["text"].lstrip("{ \n").split('"')[1])] += 1
models = sorted({m for m, _, _ in tab}); variants = sorted({v for _, v, _ in tab}, key=lambda v: (not v.endswith("(stored)"), v))
G = ["change", "quiet", "vague", "cancel-m0(cut)", "cancel-m1"]
def fmt(c): return " ".join(f"{k[:2]}{n}" for k, n in sorted(c.items())) or "-"
print("kinds: de=delta no=no_change ab=abstain in=invalid; change = 10 cut + 4 increase messages per model")
for m in models:
    print(f"\n## {m}")
    print("variant".ljust(26) + "".join(g.ljust(18) for g in G))
    for v in variants:
        if any((m, v, g) in tab for g in G):
            print(v.ljust(26) + "".join(fmt(tab[(m, v, g)]).ljust(18) for g in G))
print("\nfirst key in reply text:", dict(order))
