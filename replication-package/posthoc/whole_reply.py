"""Post hoc (7 Dec 2026), exploratory: whole-reply replay. Method and assumptions in
whole-reply-method.md (written before results). Stored replies only, no model calls."""
import csv, itertools, json, sys
from pathlib import Path
import numpy as np
RP = Path(sys.argv[1]); OUT = Path(sys.argv[2]); sys.path.insert(0, str(RP / "src"))
from dsoi.experiments import e2_epochs as ep
from dsoi.experiments.e2_decisions import mix_weights, LAYA_TYPES, TYPES
from dsoi.experiments.e1v2_run import load_replies
from dsoi.experiments.e2_notices import load
from dsoi.experiments.e2_score import score, score_laya_case

def plan_w(e, tau, rho, s, h, P0, whole):
    """As ep.plan, with the whole-reply R (whole=False: per-key, must equal ep.plan)."""
    pi, A, B = e["pi"], e["A"], e["B"]
    P0 = min(P0, 1 - pi) if whole else 1 - pi
    Q = s + (1 - s) * P0
    LK, LH = pi * A["K"] + (1 - pi) * B["K"], pi * A["H"] + (1 - pi) * B["H"]
    asst, R = {}, {}
    for d in range(1, tau + 1):
        keep_v = s * pi * A["K"] + (Q - s * pi) * B["K"]
        hedge_v = s * pi * A["H"] + (Q - s * pi) * B["H"] + Q * h(d)
        asst[d] = "K" if keep_v <= hedge_v else "H"
        R[d] = pi * (1 - s) * (A["E"] + h(d)) + (1 - s) * (1 - pi - P0) * B["K"] + min(keep_v, hedge_v)
    lock = "K" if LK <= LH + h(tau) else "H"
    F, alive, acc = [], 1.0, 0.0
    for T in range(tau + 1):
        end = min(LK, LH + h(tau)) if T == tau else LH + h(T)
        F.append(acc + alive * end)
        if T < tau:
            acc += alive * rho * R[T + 1]; alive *= 1 - rho
    return {"F": F, "asst": asst, "lock": lock, "no_query": min(LK, LH + h(0)),
            "no_query_choice": "K" if LK <= LH + h(0) else "H"}

def realised_w(K, H, E, D, anyD, T, tau, asst, lock, rho, s, h, whole):
    acc, alive = 0.0, 1.0
    for d in range(1, T + 1):
        a = K if asst[d] == "K" else H + h(d)
        if whole:
            fresh = np.where(anyD, D * (E + h(d)) + (1 - D) * K, a)
        else:
            fresh = D * (E + h(d)) + (1 - D) * a
        acc = acc + alive * rho * ((1 - s) * fresh + s * a)
        alive *= 1 - rho
    end = (H + h(T)) if T < tau else (K if lock == "K" else H + h(tau))
    return acc + alive * end

def p0_by_type(cal, p, types):
    w = cal.weights(p); none = cal.D.max(axis=1) == 0
    return {t: (float((w * ((cal.type == t) & none)).sum() / (w * (cal.type == t)).sum())
                if (w * (cal.type == t)).sum() else 1.0) for t in types}

def rule_loss(test, est, st, types, P0, whole):
    rho, s, kappa = st["rho"], st["s"], st["kappa"]; h = ep.h_fn(st["c"], st["shape"])
    lam = st["lam"]
    K, H, E, D = (test.key_loss("default", lam), test.key_loss(ep.HEDGE_PART[st["hedge"]], lam),
                  test.key_loss("exact", lam), test.D)
    anyD = (D.max(axis=1) > 0).astype(float)
    n = len(test.type)
    plans = {(t, sc, int(tau)): plan_w(est[(t, sc, k)], int(tau), rho, s, h, P0[t], whole)
             for t, sc in ep.cells(types) for k, tau in enumerate(ep.TAU)}
    save = np.zeros(n)
    for j in range(n):
        for k, tau in enumerate(ep.TAU):
            pl = plans[(test.type[j], int(test.S[j, k]), int(tau))]
            save[j] += pl["no_query"] - min(pl["F"][0], pl["F"][-1])
    q = save > kappa; out = np.zeros(n)
    for t, sc in ep.cells(types):
        for k, tau in enumerate(ep.TAU):
            tau = int(tau); idx = np.flatnonzero((test.type == t) & (test.S[:, k] == sc))
            if not len(idx): continue
            pl = plans[(t, sc, tau)]
            Kk, Hk, Ek, Dk = K[idx, k], H[idx, k], E[idx, k], D[idx, k]
            nq = Kk if pl["no_query_choice"] == "K" else Hk + h(0)
            T = 0 if pl["F"][0] < pl["F"][-1] else tau
            wv = realised_w(Kk, Hk, Ek, Dk, anyD[idx], T, tau, pl["asst"], pl["lock"], rho, s, h, whole)
            out[idx] += np.where(q[idx], wv, nq)
    return out + kappa * q, q

def summ(w, boot, d):
    x = (boot @ (w * d)) / (boot @ w)
    return float((w * d).sum() / w.sum()), float(np.quantile(x, .025)), float(np.quantile(x, .975))

cases = load(RP / "data/e2/cases.jsonl")
lm = score(cases, load_replies(RP / "results/e2/replies-B.jsonl"), "B")
recs = {json.loads(x)["case_id"]: json.loads(x) for x in open(RP / "results/e2/replies-laya.jsonl")}
readers = [("Llama", lm["llama3.1:8b"], TYPES), ("Phi-4", lm["phi4"], TYPES),
           ("Qwen", lm["qwen2.5:7b-instruct"], TYPES),
           ("Laya", [score_laya_case(c, recs[c.id]) for c in cases if c.id in recs], LAYA_TYPES)]
PRIMARY = dict(rho=0.5, s=0.2, c=0.002, shape="linear", kappa=0.05, lam=5.0, hedge="domain")
rows_out = []
for name, rows, types in readers:
    prim = [r for r in rows if r["stratum"] != "cancel"]
    cal, test = ep.Keys(prim, "calibration"), ep.Keys(prim, "test")
    cal.mix = mix_weights(cal.stratum, cal.change, np.ones(len(cal.change)), test.stratum, test.change, np.ones(len(test.change)))
    nat = float(test.change.mean()); boot = ep._boot(test, 2000, np.random.default_rng(20261125))
    quiet = ("no_change",) if types == TYPES else ("low",); sig = ~np.isin(test.type, quiet)
    for values in itertools.product(*ep.GRID.values()):
        st = dict(zip(ep.GRID, values))
        if st["shape"] != "linear": continue
        for pname, p in (("test", nat), ("0.1", 0.1), ("0.3", 0.3)):
            w = test.weights(p); est = ep.estimate(cal, st["lam"], p, st["hedge"], types)
            ls = ep.losses(test, est, st, types)
            P0 = p0_by_type(cal, p, types)
            per, _ = rule_loss(test, est, st, types, P0, whole=False)
            assert np.allclose(per, ls["rule"], atol=1e-12), "per-key path does not reproduce the study"
            wh, qw = rule_loss(test, est, st, types, P0, whole=True)
            sq = np.where(sig, ls["always_hold"], ls["keep"])
            r = {"reader": name, **{k: st[k] for k in ("rho", "s", "c", "kappa", "lam", "hedge")}, "p": pname,
                 "P0": ";".join(f"{t}={v:.3f}" for t, v in P0.items()),
                 "per_key": summ(w, boot, per)[0], "whole": summ(w, boot, wh)[0],
                 "query_share_per_key": round(float((w * ls["query"]).sum() / w.sum()), 4),
                 "query_share_whole": round(float((w * qw).sum() / w.sum()), 4)}
            for cname, cmp in (("per_key", per), ("keep", ls["keep"]), ("always_hold", ls["always_hold"]), ("signal_query", sq)):
                d = summ(w, boot, wh - cmp); r[f"d_{cname}"], r[f"lo_{cname}"], r[f"hi_{cname}"] = (x for x in d)
            rows_out.append(r)
    print(name, "done; per-key path reproduces the study's rule in all 288 settings", flush=True)
with open(OUT, "w", newline="") as f:
    f.write("# Post hoc, exploratory (7 Dec 2026); whole-reply replay, method in whole-reply-method.md; stored replies only; AI-made computation (Claude). d_X = whole-reply rule minus X; 95% CI over test notices, calibration fixed.\n")
    wr = csv.DictWriter(f, fieldnames=list(rows_out[0])); wr.writeheader(); wr.writerows(rows_out)
