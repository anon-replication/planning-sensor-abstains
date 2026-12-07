"""Exploratory export for the threshold-rule figure: each response's estimated expected loss after a
missing reading, on change (A) and quiet (B) notices, from the calibration notices, exactly as the
study's rule computes them (e2_decisions.fit, reply type none), at one one-step setting. Stored
replies only; no model calls. Verifies that the response with the least loss at the test share's
posterior is the rule's stored choice, and that the posterior equals the stored one.

    replication-package/.venv/bin/python -I threshold_losses.py <replication-package> <out csv>
"""
import csv, json, sys
from pathlib import Path
import numpy as np

RP, OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(RP / "src"))
from dsoi.experiments import e2_decisions as dec          # noqa: E402
from dsoi.experiments.e1v2_run import load_replies        # noqa: E402
from dsoi.experiments.e2_notices import load              # noqa: E402
from dsoi.experiments.e2_score import score, score_laya_case  # noqa: E402

S = (5.0, "costly", "optimistic")
SNAME = dec.setting_name(S)
cases = load(RP / "data/e2/cases.jsonl")
stored = json.loads((RP / "results/e2/analysis.json").read_text())["readers"]
lm = score(cases, load_replies(RP / "results/e2/replies-B.jsonl"), "B")
recs = {json.loads(x)["case_id"]: json.loads(x) for x in open(RP / "results/e2/replies-laya.jsonl")}
readers = [("llama3.1:8b/B", "Llama 3.1 8B", lm["llama3.1:8b"], dec.TYPES, dec.MENU),
           ("phi4/B", "Phi-4 14B", lm["phi4"], dec.TYPES, dec.MENU),
           ("qwen2.5:7b-instruct/B", "Qwen2.5 7B", lm["qwen2.5:7b-instruct"], dec.TYPES, dec.MENU),
           ("laya", "Laya", [score_laya_case(c, recs[c.id]) for c in cases if c.id in recs],
            dec.LAYA_TYPES, dec.LAYA_MENU)]
out = []
for key, name, rows, types, menu in readers:
    prim = [r for r in rows if r["stratum"] != "cancel"]
    sets = dec.settings()
    cal = dec.Table(prim, dec._ids(prim, "calibration"), sets, types, menu)
    test = dec.Table(prim, dec._ids(prim, "test"), sets, types, menu)
    cal.w = dec.mix_weights(cal.stratum, cal.change, cal.n, test.stratum, test.change, test.n)
    p = float(test.n[test.change].sum() / test.n.sum())
    rule = dec.fit(cal, S, p, menu)
    ch, qu, w = cal.change, ~cal.change, cal.w
    k_c, k_q = (w * cal.count["none"])[ch].sum(), (w * cal.count["none"])[qu].sum()
    loss = {}
    for a in menu["none"]:
        parts = []
        for mask, k in ((ch, k_c), (qu, k_q)):
            if k > 0:
                parts.append((w * cal.loss[("none", a, S)])[mask].sum() / k)
            elif cal.loss_none is not None:   # fit's fallback 1: case-repeats scored as abstentions
                parts.append((w * cal.loss_none[(a, S)])[mask].sum() / (w * cal.n)[mask].sum())
            else:   # fit's fallback 2: the response's loss pooled over the reply types that offer it
                pool_l = sum((w * cal.loss[(u, a, S)])[mask].sum() for u in types if (u, a, S) in cal.loss)
                pool_n = sum((w * cal.count[u])[mask].sum() for u in types if (u, a, S) in cal.loss)
                parts.append(pool_l / pool_n)
        loss[a] = parts
    pi = rule["pi"]["none"]
    best = min(menu["none"], key=lambda a: pi * loss[a][0] + (1 - pi) * loss[a][1])
    want = stored[key]["one_step"]["settings"][f"{SNAME},p=test"]["rule"]
    assert best == rule["choice"]["none"] == want["choice"]["none"], (name, best, want["choice"]["none"])
    assert abs(pi - want["pi"]["none"]) < 1e-4, (name, pi, want["pi"]["none"])
    for a in menu["none"]:
        out.append([name, a, f"{loss[a][0]:.4f}", f"{loss[a][1]:.4f}", f"{pi:.4f}", rule["choice"]["none"]])
    print(name, "pi", pi, "choice", best, {a: [round(x, 3) for x in v] for a, v in loss.items()})
with OUT.open("w", newline="") as f:
    f.write(f"# Exploratory export (after the freeze): estimated expected loss of each response after a missing\n"
            f"# reading, on change (A) and quiet (B) calibration notices, setting {SNAME}; pi_test is the rule's\n"
            "# posterior after a missing reading at the test share; choice is the rule's stored response.\n"
            "# Made by threshold_losses.py with the study's e2_decisions.fit; stored replies, no model calls.\n")
    wr = csv.writer(f); wr.writerow(["reader", "response", "A", "B", "pi_test", "choice"]); wr.writerows(out)
