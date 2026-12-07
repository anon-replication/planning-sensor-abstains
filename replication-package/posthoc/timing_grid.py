"""Exploratory (after results were known; reviewer request 30 Nov): value of allowing an immediate
hedge. Full rule vs 'rule-wait': same fitted estimates, same query decision (the full rule's),
same responses after a reply; when the query is sent every week waits to its lock time and takes
the rule's lock choice (keep or hedge). Without a query both act the same. Stored replies only."""
import itertools, json, sys, time
from pathlib import Path
import numpy as np
RP = Path(sys.argv[1]); DRAWS = 2000
sys.path.insert(0, str(RP / "src"))
from dsoi.experiments import e2_epochs as ep
from dsoi.experiments.e2_decisions import mix_weights, LAYA_TYPES, TYPES
from dsoi.experiments.e1v2_run import load_replies
from dsoi.experiments.e2_notices import load
from dsoi.experiments.e2_score import score, score_laya_case
sys.path.insert(0, str(Path(sys.argv[2]).parent)); 
PRIMARY = dict(rho=0.5, s=0.2, c=0.002, shape="linear", kappa=0.05, lam=5.0, hedge="domain")

def pair(test, est, st, types):
    rho, s, lam, kappa = st["rho"], st["s"], st["lam"], st["kappa"]
    h = ep.h_fn(st["c"], st["shape"])
    K, H, E, D = (test.key_loss("default", lam), test.key_loss(ep.HEDGE_PART[st["hedge"]], lam),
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
    full, wait, differ = np.zeros(n), np.zeros(n), np.zeros(n)
    for (t, sc) in ep.cells(types):
        for k, tau in enumerate(ep.TAU):
            tau = int(tau); idx = np.flatnonzero((test.type == t) & (test.S[:, k] == sc))
            if not len(idx): continue
            pl = plans[(t, sc, tau)]
            Kk, Hk, Ek, Dk = K[idx, k], H[idx, k], E[idx, k], D[idx, k]
            nq = Kk if pl["no_query_choice"] == "K" else Hk + h(0)
            T = 0 if pl["F"][0] < pl["F"][-1] else tau
            a = ep._realised(Kk, Hk, Ek, Dk, T, tau, pl["asst"], pl["lock"], rho, s, h)
            b = ep._realised(Kk, Hk, Ek, Dk, tau, tau, pl["asst"], pl["lock"], rho, s, h)
            full[idx] += np.where(q[idx], a, nq); wait[idx] += np.where(q[idx], b, nq)
            differ[idx] += np.where(q[idx], float(T == 0), 0.0)
    full += kappa * q; wait += kappa * q
    return full, wait, differ / len(ep.TAU)

cases = load(RP / "data/e2/cases.jsonl")
lm = score(cases, load_replies(RP / "results/e2/replies-B.jsonl"), "B")
recs = {json.loads(x)["case_id"]: json.loads(x) for x in open(RP / "results/e2/replies-laya.jsonl")}
stored = json.loads((RP / "results/e2/analysis.json").read_text())["readers"]
readers = [("llama3.1:8b/B", "Llama", lm["llama3.1:8b"], TYPES), ("phi4/B", "Phi-4", lm["phi4"], TYPES),
           ("qwen2.5:7b-instruct/B", "Qwen", lm["qwen2.5:7b-instruct"], TYPES),
           ("laya", "Laya", [score_laya_case(c, recs[c.id]) for c in cases if c.id in recs], LAYA_TYPES)]
import importlib.util
spec = importlib.util.spec_from_file_location("nb_take", sys.argv[2]); 
for key, name, rows, types in readers:
    t0 = time.time()
    prim = [r for r in rows if r["stratum"] != "cancel"]
    cal, test = ep.Keys(prim, "calibration"), ep.Keys(prim, "test")
    ones = np.ones(len(test.change))
    cal.mix = mix_weights(cal.stratum, cal.change, np.ones(len(cal.change)), test.stratum, test.change, ones)
    nat = float(test.change.mean())
    boot = ep._boot(test, DRAWS, np.random.default_rng(20261125))
    # primary, with a check that 'full' reproduces the study's rule loss
    est = ep.estimate(cal, PRIMARY["lam"], nat, PRIMARY["hedge"], types)
    full, wait, differ = pair(test, est, PRIMARY, types)
    w = test.weights(nat); den = w.sum(); db = boot @ w
    ref = stored[key]["H2"]["primary"]["mean_loss"]["rule"]
    assert round(float((w * full).sum() / den), 5) == ref, (name, (w*full).sum()/den, ref)
    d = w * (full - wait); diff = d.sum() / den; ci = np.quantile((boot @ d) / db, [0.025, 0.975])
    share = float((w * differ).sum() / den)
    # nested: refit on calibration resamples (same procedure and seeds as stats/nested_bootstrap.py)
    rng_c = np.random.default_rng(20261128); nest = np.empty(DRAWS)
    notices = sorted(set(cal.ids)); strat = dict(zip(cal.ids, cal.stratum))
    rows_of = {c: np.flatnonzero(cal.ids == c) for c in notices}
    def take(keys, idx):
        k = object.__new__(ep.Keys); k.rows = [keys.rows[i] for i in idx]
        for a in ("ids", "stratum", "change", "type", "D", "S"): setattr(k, a, getattr(keys, a)[idx])
        k.v = {p: x[idx] for p, x in keys.v.items()}; k.d = {p: x[idx] for p, x in keys.d.items()}; return k
    for bb in range(0):
        idx = []
        for stt in ep.PRIMARY:
            ns = [c for c in notices if strat[c] == stt]
            if ns:
                for c in rng_c.choice(ns, size=len(ns), replace=True): idx.extend(rows_of[c])
        cb = take(cal, np.array(idx))
        cb.mix = mix_weights(cb.stratum, cb.change, np.ones(len(cb.change)), test.stratum, test.change, ones)
        f2, w2, _ = pair(test, ep.estimate(cb, PRIMARY["lam"], nat, PRIMARY["hedge"], types), PRIMARY, types)
        nest[bb] = (boot[bb] @ (w * (f2 - w2))) / db[bb]
    nlo, nhi = np.quantile(nest, [0.025, 0.975])
    # grid: 288 linear settings
    below = above = 0; maxgain = 0.0; maxloss = 0.0; kap_ab = {0.0: 0, 0.05: 0}; kap_be = {0.0: 0, 0.05: 0}
    g = {k: v for k, v in ep.GRID.items()}; g["shape"] = ("linear",)
    for vals in itertools.product(*g.values()):
        st = dict(zip(g, vals))
        for p in (None, 0.1, 0.3):
            pp = nat if p is None else p
            f3, w3, _ = pair(test, ep.estimate(cal, st["lam"], pp, st["hedge"], types), st, types)
            ww = test.weights(pp); dd = ww * (f3 - w3)
            lo, hi = np.quantile((boot @ dd) / (boot @ ww), [0.025, 0.975])
            below += hi < 0; above += lo > 0; maxgain = min(maxgain, dd.sum() / ww.sum()); maxloss = max(maxloss, dd.sum() / ww.sum()); kap_ab[st["kappa"]] += lo > 0; kap_be[st["kappa"]] += hi < 0
    print(f"{name:6s} primary full-wait {diff:+.4f} study [{ci[0]:+.4f}, {ci[1]:+.4f}] nested [{nlo:+.4f}, {nhi:+.4f}]"
          f"  weeks acting differently {share:.3f}  | grid below {below}/288 above {above}/288, largest gain {maxgain:+.4f} largest loss {maxloss:+.4f} below by kappa {kap_be} above by kappa {kap_ab}  ({time.time()-t0:.0f} s)", flush=True)
