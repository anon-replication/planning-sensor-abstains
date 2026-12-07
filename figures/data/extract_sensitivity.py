"""Reshape the study's stored rule-minus-always-hold differences over staleness s and arrival
probability rho (other settings at the primary values: c=0.002, kappa=0.05, lambda=5, domain
hedge, test share) into one CSV per reader. Values copied as text; nothing is computed.
    python3 -I extract_sensitivity.py <analysis.json> <out dir>"""
import csv, json, sys
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
d = json.load(src.open(), parse_float=str, parse_int=str)["readers"]
READERS = [("llama3.1:8b/B", "llama"), ("phi4/B", "phi4"), ("qwen2.5:7b-instruct/B", "qwen"), ("laya", "laya")]
for key, short in READERS:
    p = out / f"sens_hold_{short}.csv"
    with p.open("w", newline="") as f:
        f.write("# ICAPS-27 study, contract B, test notices: rule minus always-hold, several epochs, linear cost,\n"
                "# c=0.002, kappa=0.05, lambda=5, domain hedge, test share; s and rho varied. Paired 95% bootstrap\n"
                "# interval (2,000 resamples of test notices, repeats together, rule at calibration estimates).\n"
                f"# Source: replication-package/results/e2/analysis.json, readers.{key}.epochs.settings; "
                "reshaped by extract_sensitivity.py (values copied as text).\n")
        w = csv.writer(f); w.writerow(["staleness", "arrival", "diff", "lo", "hi"])
        for s, sl in (("0.0", "Stale 0"), ("0.2", "Stale 0.2"), ("0.5", "Stale 0.5")):
            for rho, rl in (("0.2", "Arrival 0.2"), ("0.5", "Arrival 0.5")):
                k = f"rho={rho},s={s},c=0.002,shape=linear,kappa=0.05,lam=5.0,hedge=domain,p=test"
                r = d[key]["epochs"]["settings"][k]["rule_minus"]["always_hold"]
                w.writerow([sl, rl, r["diff"], r["ci"][0], r["ci"][1]])
    print(p)
