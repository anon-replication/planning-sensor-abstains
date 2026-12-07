"""Post hoc (7 Dec 2026), exploratory, stored replies only, no model calls.
(1) Pooling-threshold sensitivity: MIN_KEY_ROWS in {1, 5 (frozen), 10, 20, never split by week}.
(2) Simple reply-type policies without calibration, against the rule (contract B, Laya):
    abst-query: query-and-wait-keep (always-hold) on an abstention, keep otherwise
    signal-query: always-hold unless the reply is a no-change report (Laya: unless 'low')
    abst-hedge: hedge every week at once on an abstention, keep otherwise
Primary setting and the 288 linear settings (three change shares, as in the paper); 95% bootstrap over test notices,
calibration fixed, as in the study's primary analysis."""
import itertools, json, sys
from pathlib import Path
import numpy as np
RP = Path(sys.argv[1]); sys.path.insert(0, str(RP / "src"))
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
PRIMARY = dict(rho=0.5, s=0.2, c=0.002, shape="linear", kappa=0.05, lam=5.0, hedge="domain")
FROZEN = ep.MIN_KEY_ROWS
def summ(w, boot, d):
    den, db = w.sum(), boot @ w
    x = (boot @ (w * d)) / db
    return float((w * d).sum() / den), float(np.quantile(x, .025)), float(np.quantile(x, .975))
def heur(ls, types_arr, quiet):
    ab = types_arr == "none"; sig = ~np.isin(types_arr, quiet)
    return {"abst-query": np.where(ab, ls["always_hold"], ls["keep"]),
            "signal-query": np.where(sig, ls["always_hold"], ls["keep"]),
            "abst-hedge": np.where(ab, ls["hedge_now"], ls["keep"])}
for key, name, rows, types in readers:
    prim = [r for r in rows if r["stratum"] != "cancel"]
    cal, test = ep.Keys(prim, "calibration"), ep.Keys(prim, "test")
    cal.mix = mix_weights(cal.stratum, cal.change, np.ones(len(cal.change)), test.stratum, test.change, np.ones(len(test.change)))
    nat = float(test.change.mean()); w = test.weights(nat)
    boot = ep._boot(test, 2000, np.random.default_rng(20261125))
    quiet = ("no_change",) if types == TYPES else ("low",)
    print(f"== {name}  reply types in test: " + ", ".join(f"{t} {np.mean(test.type == t):.0%}" for t in types))
    for mk in (1, 5, 10, 20, 10**9):
        ep.MIN_KEY_ROWS = mk
        ls = ep.losses(test, ep.estimate(cal, PRIMARY["lam"], nat, "domain", types), PRIMARY, types)
        r = summ(w, boot, ls["rule"]); k = summ(w, boot, ls["rule"] - ls["keep"]); a = summ(w, boot, ls["rule"] - ls["always_hold"])
        tag = "frozen" if mk == FROZEN else ("no week split" if mk > 1000 else f"min {mk}")
        if mk == FROZEN: assert abs(r[0] - stored[key]["H2"]["primary"]["mean_loss"]["rule"]) < 6e-6, (r[0],)
        print(f"  pooling {tag:13s} rule {r[0]:.4f}  vs keep {k[0]:+.4f} [{k[1]:+.4f},{k[2]:+.4f}]  vs always-hold {a[0]:+.4f} [{a[1]:+.4f},{a[2]:+.4f}]")
    ep.MIN_KEY_ROWS = FROZEN
    ls = ep.losses(test, ep.estimate(cal, PRIMARY["lam"], nat, "domain", types), PRIMARY, types)
    for hn, hl in heur(ls, test.type, quiet).items():
        m = summ(w, boot, hl); d = summ(w, boot, ls["rule"] - hl)
        print(f"  primary {hn:12s} loss {m[0]:.4f}  rule minus it {d[0]:+.4f} [{d[1]:+.4f},{d[2]:+.4f}]")
    # grid
    cnt = {h: [0, 0] for h in ("abst-query", "signal-query", "abst-hedge")}; n = 0
    for values in itertools.product(*ep.GRID.values()):
        st = dict(zip(ep.GRID, values))
        if st.get("shape") != "linear": continue
        for p in (nat, 0.1, 0.3):
            n += 1; wp = test.weights(p)
            ls = ep.losses(test, ep.estimate(cal, st["lam"], p, st.get("hedge", "domain"), types), st, types)
            for hn, hl in heur(ls, test.type, quiet).items():
                d = summ(wp, boot, ls["rule"] - hl); cnt[hn][0] += d[2] < 0; cnt[hn][1] += d[1] > 0
    print(f"  grid ({n} linear settings): rule clearly below / above: " + "; ".join(f"{h} {b}/{a}" for h, (b, a) in cnt.items()), flush=True)
