"""Exploratory, after the freeze: likelihood ratios of a missing reading, with 95% percentile
bootstrap intervals, for fig:lr. Stored replies only (no model calls). Test notices, primary
strata (cancel excluded); contract B for the language models; Laya's replies as stored.
Ratios add 0.5 to each reply-type count, as the protocol fixes (three types for the language
models, four for Laya); the split by cause uses the same three-type adjustment as the paper.
Bootstrap: 2,000 resamples of test notices within each primary stratum, a notice's two repeats
kept together, seed 20261128, as the study's decision bootstrap does (e2_decisions._boot).

    replication-package/.venv/bin/python -I lr_intervals.py <replication-package> <out dir>
"""
import csv, json, sys
from pathlib import Path
import numpy as np

RP, OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(RP / "src"))
from dsoi.experiments.e1v2_run import load_replies          # noqa: E402
from dsoi.experiments.e2_notices import load, stratum, PRIMARY  # noqa: E402
from dsoi.experiments.e2_score import score, score_laya_case  # noqa: E402

DRAWS, SEED = 2000, 20261128
cases = load(RP / "data/e2/cases.jsonl")
meta = {c["id"]: c for c in map(json.loads, (RP / "data/e2/cases.jsonl").read_text().splitlines())}
test = [c for c in cases if meta[c.id]["split"] == "test" and stratum(c) in PRIMARY]
ids = [c.id for c in test]
strat = np.array([stratum(c) for c in test])
change = np.array([meta[c.id]["expect"] == "change" for c in test])
rng = np.random.default_rng(SEED)
W = np.zeros((DRAWS, len(test)))
for st in PRIMARY:
    idx = np.flatnonzero(strat == st)
    W[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=DRAWS)

def per_notice(rows, kinds_of):
    """Per test notice: case-repeats n, and counts for each kind in kinds_of(row) -> set of labels."""
    pos = {cid: i for i, cid in enumerate(ids)}
    n = np.zeros(len(ids)); cnt = {}
    for r in rows:
        i = pos.get(r["case_id"])
        if i is None:
            continue
        n[i] += 1
        for k in kinds_of(r):
            cnt.setdefault(k, np.zeros(len(ids)))[i] += 1
    return n, cnt

def ratio(w, k, n, extra):
    a = (w @ (k * change) + .5) / (w @ (n * change) + extra)
    b = (w @ (k * ~change) + .5) / (w @ (n * ~change) + extra)
    return a / b

def counts(n, k):
    """Case-repeats of this kind on change and quiet test notices, and the totals."""
    return [int(k[change].sum()), int(n[change].sum()), int(k[~change].sum()), int(n[~change].sum())]

def summarise(n, k, extra):
    one = np.ones(len(ids))
    point = float(ratio(one, k, n, extra))
    boots = ratio(W.T if False else W, k, n, extra) if False else np.array([ratio(w, k, n, extra) for w in W])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)

rows_out = []
lm = score(cases, load_replies(RP / "results/e2/replies-B.jsonl"), "B")
names = {"llama3.1:8b": "Llama 3.1 8B", "phi4": "Phi-4 14B", "qwen2.5:7b-instruct": "Qwen2.5 7B"}
for model, rs in lm.items():
    def kinds(r):
        if r["reply_type"] != "none":
            return set()
        ks = set(x for x in r["kinds"] if x in ("abstain", "invalid", "rejected"))
        return {"all"} | ({"abstain"} if ks == {"abstain"} else {"refused"} if ks == {"rejected"} else {"other"})
    n, cnt = per_notice(rs, kinds)
    assert "other" not in cnt
    for cause, label in (("all", "All missing readings (study)"), ("abstain", "Explicit abstentions (exploratory)"),
                         ("refused", "Refused readings (exploratory)")):
        p, lo, hi = summarise(n, cnt.get(cause, np.zeros(len(ids))), 1.5)
        rows_out.append([names[model], label, f"{p:.4f}", f"{lo:.4f}", f"{hi:.4f}",
                         *counts(n, cnt.get(cause, np.zeros(len(ids))))])
recs = {json.loads(x)["case_id"]: json.loads(x) for x in open(RP / "results/e2/replies-laya.jsonl")}
lrows = [score_laya_case(c, recs[c.id]) for c in cases if c.id in recs]
n, cnt = per_notice(lrows, lambda r: {"all"} if r["reply_type"] == "none" else set())
p, lo, hi = summarise(n, cnt["all"], 2.0)
rows_out.append(["Laya", "All missing readings (study)", f"{p:.4f}", f"{lo:.4f}", f"{hi:.4f}", *counts(n, cnt["all"])])

OUT.mkdir(parents=True, exist_ok=True)
with (OUT / "lr_by_cause.csv").open("w", newline="") as f:
    f.write("# Exploratory (after the freeze): likelihood ratio of a missing reading, change vs quiet test notices,\n"
            "# 0.5 added per reply-type count; 95% percentile bootstrap over test notices within primary strata\n"
            f"# (2,000 resamples, seed {SEED}, repeats kept together). Laya: 0 of 70 quiet notices, so its ratio and\n"
            "# interval are set by the 0.5 adjustment. Made by lr_intervals.py from stored replies; no model calls.\n")
    w = csv.writer(f); w.writerow(["reader", "kind", "lr", "lo", "hi", "k_change", "n_change", "k_quiet", "n_quiet"]); w.writerows(rows_out)
for r in rows_out: print(r)
