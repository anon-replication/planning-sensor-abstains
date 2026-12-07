"""Reshape the study's stored primary-setting differences into one CSV per comparator.
Values are copied as text (json parse_float=str); nothing is computed.
    python3 -I extract_primary.py <analysis.json> <out dir> [<claude analysis.json>]
With the hosted models' analysis file, their rows (extra analysis) follow the four study readers."""
import csv, json, sys
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
d = json.load(src.open(), parse_float=str, parse_int=str)["readers"]
if len(sys.argv) > 3:
    d.update(json.load(Path(sys.argv[3]).open(), parse_float=str, parse_int=str)["readers"])
READERS = [("llama3.1:8b/B", "Llama 3.1 8B"), ("phi4/B", "Phi-4 14B"),
           ("qwen2.5:7b-instruct/B", "Qwen2.5 7B"), ("laya", "Laya")]
if len(sys.argv) > 3:
    READERS += [("claude-haiku-5-5/B", "Haiku 5.5"), ("claude-sonnet-5-5/B", "Sonnet 5.5"), ("claude-opus-5-5/B", "Opus 5.5")]
for comp in ("keep", "always_hold", "confirm_wait"):
    p = out / f"primary_{comp}.csv"
    with p.open("w", newline="") as f:
        f.write(f"# ICAPS-27 study, contract B, test notices, primary several-epoch setting "
                f"(rho=0.5, s=0.2, c=0.002, kappa=0.05, lambda=5, test share).\n"
                f"# rule minus {comp}: point difference and paired 95% bootstrap interval "
                f"(2,000 resamples of test notices, repeats kept together, rule at its calibration estimates).\n"
                f"# Source: replication-package/results/e2/analysis.json, readers.*.H2.primary.rule_minus.{comp}; "
                f"reshaped by extract_primary.py (values copied as text).\n")
        w = csv.writer(f); w.writerow(["reader", "diff", "lo", "hi"])
        for key, name in READERS:
            r = d[key]["H2"]["primary"]["rule_minus"][comp]
            w.writerow([name, r["diff"], r["ci"][0], r["ci"][1]])
    print(p)
