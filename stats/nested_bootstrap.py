"""Exploratory (after the results were known): paired differences at the primary several-epoch
setting with intervals that also cover calibration uncertainty. Each draw resamples calibration
notices within primary strata (repeats kept together), refits the rule on them (estimate, with the
calibration mix weights recomputed), and resamples test notices as the study does; the rule's
losses on test follow from the refitted estimates. Comparators: keep, always-hold, confirm-and-wait,
hedge-now (the four the paper reports). Seeds fixed before any run: test draws use the study's
seed 20261125 (so they match its draws), calibration draws use 20261128. Stored replies only; no
model calls. First reproduces the stored differences and intervals with calibration held fixed.
    replication-package/.venv/bin/python -I nested_bootstrap.py <replication-package> <out csv> [draws]"""
import csv, json, sys, time
from pathlib import Path
import numpy as np

RP, OUT = Path(sys.argv[1]), Path(sys.argv[2])
DRAWS = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
sys.path.insert(0, str(RP / "src"))
from dsoi.experiments import e2_epochs as ep                    # noqa: E402
from dsoi.experiments.e2_decisions import mix_weights, LAYA_TYPES, TYPES  # noqa: E402
from dsoi.experiments.e1v2_run import load_replies              # noqa: E402
from dsoi.experiments.e2_notices import load                    # noqa: E402
from dsoi.experiments.e2_score import score, score_laya_case    # noqa: E402

SETTING = dict(rho=0.5, s=0.2, c=0.002, shape="linear", kappa=0.05, lam=5.0, hedge="domain")
KEY = "rho=0.5,s=0.2,c=0.002,shape=linear,kappa=0.05,lam=5.0,hedge=domain,p=test"
COMPS = ("keep", "always_hold", "confirm_wait", "hedge_now")


def take(keys, idx):
    """A Keys object holding the rows idx (repeated rows allowed)."""
    k = object.__new__(ep.Keys)
    k.rows = [keys.rows[i] for i in idx]
    for a in ("ids", "stratum", "change", "type", "D", "S"):
        setattr(k, a, getattr(keys, a)[idx])
    k.v = {p: x[idx] for p, x in keys.v.items()}
    k.d = {p: x[idx] for p, x in keys.d.items()}
    return k


def cal_draw(cal, rng):
    """Resample calibration notices within primary strata; return row indices (repeats together)."""
    notices = sorted(set(cal.ids))
    strat = {c: s for c, s in zip(cal.ids, cal.stratum, strict=True)}
    rows_of = {c: np.flatnonzero(cal.ids == c) for c in notices}
    out = []
    for st in ep.PRIMARY:
        ns = [c for c in notices if strat[c] == st]
        if ns:
            for c in rng.choice(ns, size=len(ns), replace=True):
                out.extend(rows_of[c])
    return np.array(out)


cases = load(RP / "data/e2/cases.jsonl")
stored = json.loads((RP / "results/e2/analysis.json").read_text())["readers"]
stored.update(json.loads((RP / "results/e2_claude/analysis.json").read_text())["readers"])
lm = score(cases, load_replies(RP / "results/e2/replies-B.jsonl"), "B")
cl = score(cases, load_replies(RP / "results/e2_claude/replies-B.jsonl"), "B")
recs = {json.loads(x)["case_id"]: json.loads(x) for x in open(RP / "results/e2/replies-laya.jsonl")}
readers = [("llama3.1:8b/B", "Llama 3.1 8B", lm["llama3.1:8b"], TYPES),
           ("phi4/B", "Phi-4 14B", lm["phi4"], TYPES),
           ("qwen2.5:7b-instruct/B", "Qwen2.5 7B", lm["qwen2.5:7b-instruct"], TYPES),
           ("laya", "Laya", [score_laya_case(c, recs[c.id]) for c in cases if c.id in recs], LAYA_TYPES)]
names = {"claude-haiku-5-5": "Haiku 5.5", "claude-sonnet-5-5": "Sonnet 5.5", "claude-opus-5-5": "Opus 5.5"}
for m, rows in sorted(cl.items()):
    readers.append((f"{m}/B", names.get(m, m), rows, TYPES))

out = []
for key, name, rows, types in readers:
    t0 = time.time()
    prim = [r for r in rows if r["stratum"] != "cancel"]
    cal, test = ep.Keys(prim, "calibration"), ep.Keys(prim, "test")
    ones_t = np.ones(len(test.change))
    cal.mix = mix_weights(cal.stratum, cal.change, np.ones(len(cal.change)), test.stratum, test.change, ones_t)
    p = float(test.change.mean())
    boot = ep._boot(test, DRAWS, np.random.default_rng(20261125))
    w = test.weights(p); denom_b = boot @ w
    # 1. calibration fixed: must reproduce the stored differences and intervals
    est = ep.estimate(cal, SETTING["lam"], p, SETTING["hedge"], types)
    ls = ep.losses(test, est, SETTING, types)
    fixed = {}
    for c in COMPS:
        d = w * (ls["rule"] - ls[c]); db = (boot @ d) / denom_b
        fixed[c] = (float(d.sum() / w.sum()), np.quantile(db, [0.025, 0.975]))
        if DRAWS == 2000:
            want = stored[key]["epochs"]["settings"][KEY]["rule_minus"][c]
            got = [round(fixed[c][0], 5), [round(float(x), 5) for x in fixed[c][1]]]
            assert got == [want["diff"], want["ci"]], (name, c, got, want)
    # 2. nested: refit the rule on a calibration resample for each test resample
    rng_c = np.random.default_rng(20261128)
    nested = {c: np.empty(DRAWS) for c in COMPS}
    for b in range(DRAWS):
        cb = take(cal, cal_draw(cal, rng_c))
        cb.mix = mix_weights(cb.stratum, cb.change, np.ones(len(cb.change)), test.stratum, test.change, ones_t)
        lb = ep.losses(test, ep.estimate(cb, SETTING["lam"], p, SETTING["hedge"], types), SETTING, types)
        for c in COMPS:
            nested[c][b] = (boot[b] @ (w * (lb["rule"] - lb[c]))) / denom_b[b]
    for c in COMPS:
        lo, hi = np.quantile(nested[c], [0.025, 0.975])
        out.append([name, c, f"{fixed[c][0]:.5f}", f"{fixed[c][1][0]:.5f}", f"{fixed[c][1][1]:.5f}",
                    f"{lo:.5f}", f"{hi:.5f}", f"{float(np.mean(nested[c] < 0)):.4f}"])
        print(f"{name:12s} {c:12s} diff {fixed[c][0]:+.4f}  study [{fixed[c][1][0]:+.4f}, {fixed[c][1][1]:+.4f}]"
              f"  nested [{lo:+.4f}, {hi:+.4f}]", flush=True)
    print(f"  ({time.time() - t0:.0f} s)", flush=True)

with OUT.open("w", newline="") as f:
    f.write("# Exploratory (after the results were known): rule minus comparator at the primary several-epoch\n"
            "# setting; 'study' = the paper's interval (calibration fixed, reproduced exactly); 'nested' = calibration\n"
            f"# notices also resampled within strata and the rule refitted each draw ({DRAWS} draws; test seed 20261125,\n"
            "# calibration seed 20261128). share_below_0 = share of nested draws with the rule lower.\n"
            "# Made by nested_bootstrap.py from stored replies (AI-made: every reply is a model's); no model calls.\n")
    wr = csv.writer(f)
    wr.writerow(["reader", "comparator", "diff", "study_lo", "study_hi", "nested_lo", "nested_hi", "share_below_0"])
    wr.writerows(out)
