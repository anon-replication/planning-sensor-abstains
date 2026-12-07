"""Check the exploratory timing comparison in main.tex (Results, Several epochs) against a replay.

    replication-package/.venv/bin/python -I checks/check_timing.py   # from the repository root

Stored replies only, no model calls (about a minute). Contract B and Laya, test notices. The full
rule is compared with the same rule forced to wait to the lock time whenever it sends the query:
same calibration estimates, same query decision, same responses after a reply, and the rule's own
keep-or-hedge choice at the lock. Exits 1 if
  - the replay does not reproduce the study's rule loss at the primary setting (analysis.json);
  - at the primary setting, any reader's loss differs from the always-wait rule's at three decimals;
  - any week the rule hedges at once at the primary setting is one a reading names, or has a
    hedge outcome other than keep's;
  - the largest difference over the 288 linear settings, rounded to three decimals, is not 0.025.
Exploratory: written after the results were known (30 Nov 2026, a reviewer's request).
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

RP = Path(__file__).resolve().parents[1] / "replication-package"
sys.path.insert(0, str(RP / "src"))
from dsoi.experiments import e2_epochs as ep  # noqa: E402
from dsoi.experiments.e1v2_run import load_replies  # noqa: E402
from dsoi.experiments.e2_decisions import LAYA_TYPES, TYPES, mix_weights  # noqa: E402
from dsoi.experiments.e2_notices import load  # noqa: E402
from dsoi.experiments.e2_score import score, score_laya_case  # noqa: E402

PRIMARY = dict(rho=0.5, s=0.2, c=0.002, shape="linear", kappa=0.05, lam=5.0, hedge="domain")
PRINTED_MAX = 0.025


def pair(test, est, st, types):
    """Per case-repeat losses of the full rule and of the always-wait rule, and per case-repeat
    the share of weeks hedged at once, plus whether each such week's hedge outcome equals keep's."""
    rho, s, lam, kappa = st["rho"], st["s"], st["lam"], st["kappa"]
    h = ep.h_fn(st["c"], st["shape"])
    hp = ep.HEDGE_PART[st["hedge"]]
    K, H, E, D = (test.key_loss("default", lam), test.key_loss(hp, lam),
                  test.key_loss("exact", lam), test.D)
    n = len(test.type)
    plans = {(t, sc, int(tau)): ep.plan(est[(t, sc, k)], int(tau), rho, s, h)
             for t, sc in ep.cells(types) for k, tau in enumerate(ep.TAU)}
    save = np.zeros(n)
    for j in range(n):
        for k, tau in enumerate(ep.TAU):
            pl = plans[(test.type[j], int(test.S[j, k]), int(tau))]
            save[j] += pl["no_query"] - min(pl["F"][0], pl["F"][-1])
    q = save > kappa
    full, wait, same = np.zeros(n), np.zeros(n), True
    for (t, sc) in ep.cells(types):
        for k, tau in enumerate(ep.TAU):
            tau = int(tau)
            idx = np.flatnonzero((test.type == t) & (test.S[:, k] == sc))
            if not len(idx):
                continue
            pl = plans[(t, sc, tau)]
            Kk, Hk, Ek, Dk = K[idx, k], H[idx, k], E[idx, k], D[idx, k]
            nq = Kk if pl["no_query_choice"] == "K" else Hk + h(0)
            T = 0 if pl["F"][0] < pl["F"][-1] else tau
            a = ep._realised(Kk, Hk, Ek, Dk, T, tau, pl["asst"], pl["lock"], rho, s, h)
            b = ep._realised(Kk, Hk, Ek, Dk, tau, tau, pl["asst"], pl["lock"], rho, s, h)
            full[idx] += np.where(q[idx], a, nq)
            wait[idx] += np.where(q[idx], b, nq)
            # weeks hedged at once: after a query (T = 0), or without one (no-query choice H)
            sel = np.concatenate([idx[q[idx]] if T == 0 else idx[:0],
                                  idx[~q[idx]] if pl["no_query_choice"] == "H" else idx[:0]])
            if len(sel):
                same &= t == "reading" and sc == 0     # weeks the reading did not name
                same &= bool(np.allclose(test.v[hp][sel, k], test.v["default"][sel, k])
                             and np.allclose(test.d[hp][sel, k], test.d["default"][sel, k]))
    return full + kappa * q, wait + kappa * q, same


cases = load(RP / "data/e2/cases.jsonl")
lm = score(cases, load_replies(RP / "results/e2/replies-B.jsonl"), "B")
recs = {json.loads(x)["case_id"]: json.loads(x) for x in open(RP / "results/e2/replies-laya.jsonl")}
stored = json.loads((RP / "results/e2/analysis.json").read_text())["readers"]
readers = [("llama3.1:8b/B", lm["llama3.1:8b"], TYPES), ("phi4/B", lm["phi4"], TYPES),
           ("qwen2.5:7b-instruct/B", lm["qwen2.5:7b-instruct"], TYPES),
           ("laya", [score_laya_case(c, recs[c.id]) for c in cases if c.id in recs], LAYA_TYPES)]
bad, largest = [], 0.0
grid = dict(ep.GRID, shape=("linear",))
for key, rows, types in readers:
    prim = [r for r in rows if r["stratum"] != "cancel"]
    cal, test = ep.Keys(prim, "calibration"), ep.Keys(prim, "test")
    cal.mix = mix_weights(cal.stratum, cal.change, np.ones(len(cal.change)), test.stratum,
                          test.change, np.ones(len(test.change)))
    nat = float(test.change.mean())
    w = test.weights(nat)
    full, wait, same = pair(test, ep.estimate(cal, PRIMARY["lam"], nat, PRIMARY["hedge"], types),
                            PRIMARY, types)
    if round(float((w * full).sum() / w.sum()), 5) != stored[key]["H2"]["primary"]["mean_loss"]["rule"]:
        bad.append(f"{key}: replay does not reproduce the study's rule loss")
    d = float((w * (full - wait)).sum() / w.sum())
    if round(d, 3) != 0:
        bad.append(f"{key}: primary difference {d:.5f} is not 0 at three decimals")
    if not same:
        bad.append(f"{key}: a week hedged at once is named by the reading or differs from keep")
    worst = 0.0
    for vals in itertools.product(*grid.values()):
        st = dict(zip(grid, vals))
        for p in (None, 0.1, 0.3):
            pp = nat if p is None else p
            f2, w2, _ = pair(test, ep.estimate(cal, st["lam"], pp, st["hedge"], types), st, types)
            ww = test.weights(pp)
            worst = max(worst, abs(float((ww * (f2 - w2)).sum() / ww.sum())))
    largest = max(largest, worst)
    print(f"  {key:24s} primary full - always-wait {d:+.6f}; hedged-now weeks equal keep: {same};"
          f" largest |difference| over 288 settings {worst:.5f}")
if round(largest, 3) != PRINTED_MAX:
    bad.append(f"largest difference over the grid {largest:.5f}, printed {PRINTED_MAX}")
print("MISMATCH:\n  " + "\n  ".join(bad) if bad else "every number matches")
sys.exit(1 if bad else 0)
