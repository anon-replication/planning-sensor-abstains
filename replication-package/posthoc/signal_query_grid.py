"""Post hoc (7 Dec 2026), exploratory, stored replies only, no model calls.
Rule vs signal-query (always-hold unless the reply reports no change; Laya: unless 'low'), and
rule vs always-hold, on all 288 linear settings (96 settings x 3 change shares). Writes one CSV row
per reader x setting with the difference, a 95% bootstrap interval over test notices (calibration
fixed, as in the study), and the rule's query share."""
import csv, itertools, json, sys
from pathlib import Path
import numpy as np
RP = Path(sys.argv[1]); OUT = Path(sys.argv[2]); sys.path.insert(0, str(RP / "src"))
from dsoi.experiments import e2_epochs as ep
from dsoi.experiments.e2_decisions import mix_weights, LAYA_TYPES, TYPES
from dsoi.experiments.e1v2_run import load_replies
from dsoi.experiments.e2_notices import load
from dsoi.experiments.e2_score import score, score_laya_case
cases = load(RP / "data/e2/cases.jsonl")
lm = score(cases, load_replies(RP / "results/e2/replies-B.jsonl"), "B")
recs = {json.loads(x)["case_id"]: json.loads(x) for x in open(RP / "results/e2/replies-laya.jsonl")}
stored = json.loads((RP / "results/e2/analysis.json").read_text())["readers"]
readers = [("llama3.1:8b/B", "Llama", lm["llama3.1:8b"], TYPES), ("phi4/B", "Phi-4", lm["phi4"], TYPES),
           ("qwen2.5:7b-instruct/B", "Qwen", lm["qwen2.5:7b-instruct"], TYPES),
           ("laya", "Laya", [score_laya_case(c, recs[c.id]) for c in cases if c.id in recs], LAYA_TYPES)]
def summ(w, boot, d):
    x = (boot @ (w * d)) / (boot @ w)
    return float((w * d).sum() / w.sum()), float(np.quantile(x, .025)), float(np.quantile(x, .975))
rows_out = []
for key, name, rows, types in readers:
    prim = [r for r in rows if r["stratum"] != "cancel"]
    cal, test = ep.Keys(prim, "calibration"), ep.Keys(prim, "test")
    cal.mix = mix_weights(cal.stratum, cal.change, np.ones(len(cal.change)), test.stratum, test.change, np.ones(len(test.change)))
    nat = float(test.change.mean())
    boot = ep._boot(test, 2000, np.random.default_rng(20261125))
    quiet = ("no_change",) if types == TYPES else ("low",)
    sig = ~np.isin(test.type, quiet)
    nchk = 0
    for values in itertools.product(*ep.GRID.values()):
        st = dict(zip(ep.GRID, values))
        if st["shape"] != "linear": continue
        for pname, p in (("test", nat), ("0.1", 0.1), ("0.3", 0.3)):
            w = test.weights(p)
            ls = ep.losses(test, ep.estimate(cal, st["lam"], p, st["hedge"], types), st, types)
            sq = np.where(sig, ls["always_hold"], ls["keep"])
            name_key = ",".join(f"{k}={v}" for k, v in st.items()) + f",p={pname}"
            sk = stored[key]["epochs"]["settings"][name_key]
            assert abs(summ(w, boot, ls["rule"])[0] - sk["mean_loss"]["rule"]) < 6e-6; nchk += 1
            d = summ(w, boot, ls["rule"] - sq); a = summ(w, boot, ls["rule"] - ls["always_hold"])
            rows_out.append(dict(reader=name, **{k: st[k] for k in ("rho", "s", "c", "kappa", "lam", "hedge")}, p=pname,
                                 rule=summ(w, boot, ls["rule"])[0], signal_query=summ(w, boot, sq)[0],
                                 d_sq=d[0], lo_sq=d[1], hi_sq=d[2],
                                 d_ah=a[0], lo_ah=a[1], hi_ah=a[2],
                                 rule_query_share=round(float((w * ls["query"]).sum() / w.sum()), 4)))
    print(name, "settings", nchk, "rule loss matches stored analysis.json in all", flush=True)
with open(OUT, "w", newline="") as f:
    f.write("# Post hoc, exploratory (7 Dec 2026); stored replies only; AI-made computation (Claude). d = rule minus comparator; CI over test notices, calibration fixed.\n")
    wr = csv.DictWriter(f, fieldnames=list(rows_out[0])); wr.writeheader(); wr.writerows(rows_out)
