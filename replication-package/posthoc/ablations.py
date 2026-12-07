"""Post hoc controlled ablations (7 Dec 2026), stored replies only, no model calls. AI-drafted (Claude).
Policies (per case-repeat, contract B readers and Laya, the study's estimates and replay conventions):
  KEEP  keep, no query                     AH  always-hold (query all, wait, keep at the lock)
  SQ    always-hold unless a no-change report, then keep (no calibration)
  RU    the study's rule                    RQ  rule, but query every case-repeat
  RS    rule responses, query iff the reply is not a no-change report (Laya: not 'low')
  RW    rule, but never hedge at once after querying (wait to the lock)
  WH    rule with whole-reply responses (P0 by reply type, see whole-reply-method.md)
Contrasts (negative = first policy better):
  selective vs unconditional query  RU - RQ      calibrated responses vs fixed ones  RQ - AH
  calibrated vs reply-type query    RU - RS      reply-type selectivity alone        SQ - AH
  immediate hedge vs waiting        RU - RW      whole reply vs per key              WH - RU
  rule vs calibration-free policy   RU - SQ
Uncertainty: 95% bootstrap over test notices within strata (2,000 draws), the SAME draws for every setting,
so averages over settings carry the dependence between settings. Averages: over the 144 paid (kappa=0.05)
and 144 free settings (all three change shares). Nested: calibration notices resampled and the rule refitted
(--nested N draws, primary setting only).
"""
import itertools, json, sys, importlib.util
from pathlib import Path
import numpy as np
RP = Path(sys.argv[1]); OUT = Path(sys.argv[2]); NEST = int(sys.argv[3]) if len(sys.argv) > 3 else 0
sys.path.insert(0, str(RP / "src"))
from dsoi.experiments import e2_epochs as ep
from dsoi.experiments.e2_decisions import mix_weights, LAYA_TYPES, TYPES
from dsoi.experiments.e1v2_run import load_replies
from dsoi.experiments.e2_notices import load
from dsoi.experiments.e2_score import score, score_laya_case
spec = importlib.util.spec_from_file_location("wr", Path(__file__).resolve().parent / "whole_reply.py")
src = open(spec.origin).read().split("cases = load(")[0]; WR = {}; exec(compile(src, "whole_reply.py", "exec"), WR)

def variants(test, est, st, types, quiet, P0):
    rho, s, kappa, lam = st["rho"], st["s"], st["kappa"], st["lam"]; h = ep.h_fn(st["c"], st["shape"])
    K, H, E, D = (test.key_loss("default", lam), test.key_loss(ep.HEDGE_PART[st["hedge"]], lam), test.key_loss("exact", lam), test.D)
    n = len(test.type); plans = {(t, sc, int(tau)): ep.plan(est[(t, sc, k)], int(tau), rho, s, h) for t, sc in ep.cells(types) for k, tau in enumerate(ep.TAU)}
    save = np.zeros(n)
    for j in range(n):
        for k, tau in enumerate(ep.TAU):
            pl = plans[(test.type[j], int(test.S[j, k]), int(tau))]; save[j] += pl["no_query"] - min(pl["F"][0], pl["F"][-1])
    q_rule = save > kappa; q_all = np.ones(n, bool); q_sig = ~np.isin(test.type, quiet)
    out = {k: np.zeros(n) for k in ("RU", "RQ", "RS", "RW")}
    for t, sc in ep.cells(types):
        for k, tau in enumerate(ep.TAU):
            tau = int(tau); idx = np.flatnonzero((test.type == t) & (test.S[:, k] == sc))
            if not len(idx): continue
            pl = plans[(t, sc, tau)]; Kk, Hk, Ek, Dk = K[idx, k], H[idx, k], E[idx, k], D[idx, k]
            nq = Kk if pl["no_query_choice"] == "K" else Hk + h(0)
            T = 0 if pl["F"][0] < pl["F"][-1] else tau
            wv = ep._realised(Kk, Hk, Ek, Dk, T, tau, pl["asst"], pl["lock"], rho, s, h)
            ww = ep._realised(Kk, Hk, Ek, Dk, tau, tau, pl["asst"], pl["lock"], rho, s, h)
            out["RU"][idx] += np.where(q_rule[idx], wv, nq); out["RQ"][idx] += wv
            out["RS"][idx] += np.where(q_sig[idx], wv, nq); out["RW"][idx] += np.where(q_rule[idx], ww, nq)
    out["RU"] += kappa * q_rule; out["RQ"] += kappa; out["RS"] += kappa * q_sig; out["RW"] += kappa * q_rule
    ls = ep.losses(test, est, st, types)
    assert np.allclose(out["RU"], ls["rule"], atol=1e-12)
    out["KEEP"], out["AH"] = ls["keep"], ls["always_hold"]
    out["SQ"] = np.where(q_sig, ls["always_hold"], ls["keep"])
    out["WH"] = WR["rule_loss"](test, est, st, types, P0, whole=True)[0]
    return out

CON = [("selective vs unconditional query", "RU", "RQ"), ("calibrated vs fixed responses", "RQ", "AH"),
       ("calibrated vs reply-type query", "RU", "RS"), ("reply-type selectivity alone", "SQ", "AH"),
       ("immediate hedge vs waiting", "RU", "RW"), ("whole reply vs per key", "WH", "RU"),
       ("rule vs calibration-free policy", "RU", "SQ"), ("rule vs keep", "RU", "KEEP")]
cases = load(RP / "data/e2/cases.jsonl")
lm = score(cases, load_replies(RP / "results/e2/replies-B.jsonl"), "B")
recs = {json.loads(x)["case_id"]: json.loads(x) for x in open(RP / "results/e2/replies-laya.jsonl")}
readers = [("Llama", lm["llama3.1:8b"], TYPES), ("Phi-4", lm["phi4"], TYPES), ("Qwen", lm["qwen2.5:7b-instruct"], TYPES),
           ("Laya", [score_laya_case(c, recs[c.id]) for c in cases if c.id in recs], LAYA_TYPES)]
PRIM = dict(rho=0.5, s=0.2, c=0.002, shape="linear", kappa=0.05, lam=5.0, hedge="domain")
rows = []
for name, rws, types in readers:
    prim = [r for r in rws if r["stratum"] != "cancel"]
    cal, test = ep.Keys(prim, "calibration"), ep.Keys(prim, "test")
    cal.mix = mix_weights(cal.stratum, cal.change, np.ones(len(cal.change)), test.stratum, test.change, np.ones(len(test.change)))
    nat = float(test.change.mean()); boot = ep._boot(test, 2000, np.random.default_rng(20261125))
    quiet = ("no_change",) if types == TYPES else ("low",)
    acc = {g: {c[0]: [] for c in CON} for g in ("paid", "free")}; accb = {g: {c[0]: [] for c in CON} for g in ("paid", "free")}
    for values in itertools.product(*ep.GRID.values()):
        st = dict(zip(ep.GRID, values))
        if st["shape"] != "linear": continue
        for pn, p in (("test", nat), ("0.1", 0.1), ("0.3", 0.3)):
            w = test.weights(p); est = ep.estimate(cal, st["lam"], p, st["hedge"], types)
            out = variants(test, est, st, types, quiet, WR["p0_by_type"](cal, p, types))
            g = "paid" if st["kappa"] > 0 else "free"
            for cname, a, b in CON:
                d = w * (out[a] - out[b]); pt = float(d.sum() / w.sum()); bd = (boot @ d) / (boot @ w)
                acc[g][cname].append(pt); accb[g][cname].append(bd)
                rows.append(dict(reader=name, **{k: st[k] for k in ("rho", "s", "c", "kappa", "lam", "hedge")}, p=pn, contrast=cname,
                                 diff=pt, lo=float(np.quantile(bd, .025)), hi=float(np.quantile(bd, .975))))
                if st == PRIM and pn == "test":
                    print(f"{name:6s} primary  {cname:34s} {pt:+.4f} [{np.quantile(bd,.025):+.4f}, {np.quantile(bd,.975):+.4f}]", flush=True)
    for g in ("paid", "free"):
        for cname, _, _ in CON:
            m = np.mean(acc[g][cname]); mb = np.mean(accb[g][cname], axis=0)
            lo, hi = np.quantile(mb, [.025, .975])
            print(f"{name:6s} mean {g:4s} {cname:34s} {m:+.4f} [{lo:+.4f}, {hi:+.4f}]  (settings clearly below/above: "
                  f"{sum(1 for r in rows if r['reader']==name and r['contrast']==cname and (r['kappa']>0)==(g=='paid') and r['hi']<0)}/"
                  f"{sum(1 for r in rows if r['reader']==name and r['contrast']==cname and (r['kappa']>0)==(g=='paid') and r['lo']>0)})", flush=True)
    if NEST:
        rng = np.random.default_rng(20261128); notices = sorted(set(cal.ids)); strat = dict(zip(cal.ids, cal.stratum))
        rows_of = {c: np.flatnonzero(cal.ids == c) for c in notices}; w = test.weights(nat); res = {c[0]: [] for c in CON}
        def take(keys, idx):
            k = object.__new__(ep.Keys); k.rows = [keys.rows[i] for i in idx]
            for a in ("ids", "stratum", "change", "type", "D", "S"): setattr(k, a, getattr(keys, a)[idx])
            k.v = {pp: x[idx] for pp, x in keys.v.items()}; k.d = {pp: x[idx] for pp, x in keys.d.items()}; return k
        for bb in range(NEST):
            idx = []
            for stt in ep.PRIMARY:
                ns = [c for c in notices if strat[c] == stt]
                for c in rng.choice(ns, size=len(ns), replace=True): idx.extend(rows_of[c])
            cb = take(cal, np.array(idx)); cb.mix = mix_weights(cb.stratum, cb.change, np.ones(len(cb.change)), test.stratum, test.change, np.ones(len(test.change)))
            out = variants(test, ep.estimate(cb, PRIM["lam"], nat, "domain", types), PRIM, types, quiet, WR["p0_by_type"](cb, nat, types))
            for cname, a, b in CON:
                res[cname].append((boot[bb] @ (w * (out[a] - out[b]))) / (boot[bb] @ w))
        for cname, _, _ in CON:
            lo, hi = np.quantile(res[cname], [.025, .975])
            print(f"{name:6s} nested   {cname:34s} [{lo:+.4f}, {hi:+.4f}]  ({NEST} draws: calibration and test resampled)", flush=True)
import csv
with open(OUT, "w", newline="") as f:
    f.write("# Post hoc ablations (7 Dec 2026); stored replies only; AI-made computation. diff = first minus second policy of the contrast; CI over test notices, calibration fixed.\n")
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
