"""Recompute every pilot number in the ICAPS-27 draft (main.tex) from the stored results.

    python3 -I checks/check_pilot.py      # from the repository root

DEVELOPMENT DATA: the stored e1v2 replies (output format not shown) and the 25 Nov rerun with
the format shown (same cases and seeds), test part, three models, no model calls. Reads
  replication-package/results/e1v2_abstention_policies.json     (no reading, policy violations)
  replication-package/results/e1v2_violation_sources.json       (keep violations after no reading:
                                                                 classes model + contract)
  replication-package/results/e1v2_abstention_expectations.json (exact expectations, query rows)
  replication-package/results/e1v2_schema_corrected/rows.csv    (rerun: no reading = abstained,
                                                                 keep = violation_point)
Prints Table 2 (pilot, both blocks) and checks the decomposition used after Proposition 3
(stored replies only):
  violations(query) = V_read + (1 - q(1 - s)) * (V_fallback - V_read),
where V_read are the violations of case-repeats with a reading (hold_nothing executes nothing
after a missing reading, so its violations are exactly these), V_fallback the violations under
the response applied when nothing returns (standing plan for hold-to-deadline) or when the read
is stale (retain, i.e. the gate on S_0, for the recheck). Exits 1 if any cell differs by more
than TOL violations or any Table 2 entry changes.
"""

import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "replication-package" / "results"
TOL = 0.5  # violations; the phi4 recheck cells differ by 0.2 and 0.5
MODELS = [("qwen2.5:7b-instruct", "Qwen2.5 7B"), ("llama3.1:8b", "Llama 3.1 8B"), ("phi4:latest", "Phi-4 14B")]
# Table 2 as printed in main.tex: no reading change, quiet, Lambda-hat, keep violations k/n
# after no reading on a change notice (abstention or reply rejected by the output contract).
TABLE2 = {
    "qwen2.5:7b-instruct": ("172/176", "45/48", "1.04", "172/172"),
    "llama3.1:8b": ("139/176", "46/48", "0.82", "136/139"),
    "phi4:latest": ("121/176", "35/48", "0.94", "116/121"),
}
TABLE2_SHOWN = {
    "qwen2.5:7b-instruct": ("29/176", "20/48", "0.40", "29/29"),
    "llama3.1:8b": ("34/176", "22/48", "0.42", "33/34"),
    "phi4:latest": ("5/176", "29/48", "0.05", "5/5"),
}
# In the text: with the format shown, no explicit abstention on a change notice (test part).
SHOWN_ABSTAIN_ON_CHANGE = 0

pol = json.loads((ROOT / "e1v2_abstention_policies.json").read_text())["models"]
src = json.loads((ROOT / "e1v2_violation_sources.json").read_text())["models"]
exp = json.loads((ROOT / "e1v2_abstention_expectations.json").read_text())["models"]
shown = [r for r in csv.DictReader((ROOT / "e1v2_schema_corrected" / "rows.csv").open())
         if r["split"] == "test"]

ok = True
print("Table 2 (pilot), output format not shown (stored replies)")
for key, name in MODELS:
    ch, qu = pol[key]["change"], pol[key]["quiet"]
    nc, nq = ch["case_repeats"], qu["case_repeats"]
    lam = (ch["no_reading"] / nc) / (qu["no_reading"] / nq)
    cl = src[key]["classes"]
    kv, kn = (cl["model"]["violated"] + cl["contract"]["violated"],
              cl["model"]["case_repeats"] + cl["contract"]["case_repeats"])
    row = (f"{ch['no_reading']}/{nc}", f"{qu['no_reading']}/{nq}", f"{lam:.2f}", f"{kv}/{kn}")
    flag = "" if row == TABLE2[key] else "   <-- differs from main.tex"
    ok &= row == TABLE2[key]
    print(f"  {name:13s} " + "  ".join(row) + f"   keep rate {100 * kv / kn:.1f}%{flag}")
print(f"  benchmark share of change notices: {nc}/{nc + nq} = {nc / (nc + nq):.3f}")

print("Table 2 (pilot), output format shown (rerun)")
explicit_on_change = 0
for key, name in MODELS:
    ch = [r for r in shown if r["model"] == key and r["expect"] == "change"]
    qu = [r for r in shown if r["model"] == key and r["expect"] != "change"]
    nr = [r for r in ch if r["abstained"] == "True"]
    nrq = sum(r["abstained"] == "True" for r in qu)
    kv = sum(r["violation_point"] == "True" for r in nr)
    explicit_on_change += sum(int(r["model_abstentions"]) > 0 for r in ch)
    lam = (len(nr) / len(ch)) / (nrq / len(qu))
    row = (f"{len(nr)}/{len(ch)}", f"{nrq}/{len(qu)}", f"{lam:.2f}", f"{kv}/{len(nr)}")
    flag = "" if row == TABLE2_SHOWN[key] else "   <-- differs from main.tex"
    ok &= row == TABLE2_SHOWN[key]
    print(f"  {name:13s} " + "  ".join(row) + f"   keep rate {100 * kv / len(nr):.1f}%{flag}")
ok &= explicit_on_change == SHOWN_ABSTAIN_ON_CHANGE
print(f"  explicit abstentions on change notices: {explicit_on_change}")

print("\nQuery decomposition vs stored exact expectations (change notices, % of 176)")
cells = [("hold_deadline_0.5", 0.5, 0.0, "hold_standing"), ("hold_deadline_0.9", 0.9, 0.0, "hold_standing"),
         ("recheck_stale_0.2", 1.0, 0.2, "retain"), ("recheck_stale_0.5", 1.0, 0.5, "retain")]
for cell, q, s, fb in cells:
    out = []
    for key, name in MODELS:
        ch = pol[key]["change"]
        n = ch["case_repeats"]
        v_read = ch["hold_nothing"]["violation"]["k"]
        if fb == "hold_standing":
            pred = v_read + (1 - q) * (ch[fb]["violation"]["k"] - v_read)
        else:  # arrives always (q = 1); stale with probability s, then the gate decides on S_0
            pred = v_read + s * (ch[fb]["violation"]["k"] - v_read)
        e = exp[key]["change"][cell]["expected_violations"]
        ok &= abs(pred - e) <= TOL
        out.append(f"{name} {100 * pred / n:.1f} vs {100 * e / n:.1f}")
    print(f"  {cell:18s} " + "; ".join(out))


# 95% intervals for Lambda-hat: percentile bootstrap over cases (both repeats of a case move
# together), change and quiet cases resampled separately, 2,000 resamples, seed 20261127.
B, SEED = 2000, 20261127
LAMBDA_CI = {  # as printed in the pilot paragraph
    "stored": {"qwen2.5:7b-instruct": "0.98-1.12", "llama3.1:8b": "0.74-0.91", "phi4:latest": "0.75-1.23"},
    "shown": {"qwen2.5:7b-instruct": "0.22-0.76", "llama3.1:8b": "0.25-0.78", "phi4:latest": "0.01-0.11"},
}


def lambda_ci(rows):
    by = {}
    for r in rows:
        by.setdefault((r["expect"] == "change", r["case_id"]), []).append(r["abstained"] == "True")
    ch = [v for (c, _), v in by.items() if c]
    qu = [v for (c, _), v in by.items() if not c]
    rng = random.Random(SEED)
    est = []
    for _ in range(B):
        a = [x for v in rng.choices(ch, k=len(ch)) for x in v]
        b = [x for v in rng.choices(qu, k=len(qu)) for x in v]
        if sum(b):
            est.append((sum(a) / len(a)) / (sum(b) / len(b)))
    est.sort()
    assert len(est) == B
    return f"{est[int(0.025 * B)]:.2f}-{est[int(0.975 * B) - 1]:.2f}"


print("\nLambda-hat intervals (test part)")
for block_name, path in (("stored", ROOT / "e1v2_corrected" / "rows.csv"),
                         ("shown", ROOT / "e1v2_schema_corrected" / "rows.csv")):
    allrows = [r for r in csv.DictReader(path.open()) if r["split"] == "test"]
    for key, name in MODELS:
        got = lambda_ci([r for r in allrows if r["model"] == key])
        flag = "" if got == LAMBDA_CI[block_name][key] else "   <-- differs from main.tex"
        ok &= got == LAMBDA_CI[block_name][key]
        print(f"  {block_name:6s} {name:13s} {got}{flag}")

print("\nOK" if ok else "\nMISMATCH")
sys.exit(0 if ok else 1)
