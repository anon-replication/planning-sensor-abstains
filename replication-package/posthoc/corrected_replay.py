"""Post hoc (7 Dec 2026) sensitivity of the several-epoch results to allowing keep after a fresh reply that
shows a change (the corrected model). Stored replies only. Frozen replay = the study (exact release forced).
Corrected replay: realised loss min(K, E + h(d)) on a fresh change for every policy that queries; the rule's
plan uses, per cell, the calibration mean of min(K, E + h(d)) over changed weeks (state-level term, with the
study's own/cell/pooled fallback). Recomputes every several-epoch number printed in the paper."""
import itertools, json, sys
from pathlib import Path
import numpy as np
RP = Path(sys.argv[1]); sys.path.insert(0, str(RP / "src"))
from dsoi.experiments import e2_epochs as ep
from dsoi.experiments.e2_decisions import mix_weights, LAYA_TYPES, TYPES
from dsoi.experiments.e1v2_run import load_replies
from dsoi.experiments.e2_notices import load
from dsoi.experiments.e2_score import score, score_laya_case
orig_real, orig_plan, orig_losses = ep._realised, ep.plan, ep.losses
def real_keep(K, H, E, D, T, tau, asst, lock, rho, s, h):
    acc, alive = 0.0, 1.0
    for d in range(1, T + 1):
        a = K if asst[d] == "K" else H + h(d)
        acc = acc + alive * rho * (D * ((1 - s) * np.minimum(K, E + h(d)) + s * a) + (1 - D) * a)
        alive *= 1 - rho
    end = (H + h(T)) if T < tau else (K if lock == "K" else H + h(tau))
    return acc + alive * end
CTX = {}
def mterm(t, sc, k, d, h):
    """Calibration mean of min(K, E + h(d)) over changed weeks, with the study's fallback chain."""
    cal, w, K, E, types = CTX["cal"], CTX["w"], CTX["K"], CTX["E"], CTX["types"]
    D1 = cal.D == 1
    def mean(mask):
        ww = w * mask; tot = ww.sum()
        return float((ww * np.minimum(K, E + h(d))).sum() / tot) if tot else None
    cell = (cal.type == t)[:, None] & (cal.S == sc)
    key = np.zeros_like(cell); key[:, k] = cell[:, k]
    if key[:, k].sum() >= ep.MIN_KEY_ROWS:
        v = mean(key & D1)
        if v is not None: return v
    v = mean(cell & D1)
    return v if v is not None else (mean(D1) or 0.0)
def plan_state(e, tau, rho, s, h, cellkey=None):
    out = orig_plan(e, tau, rho, s, h)
    pi, A, B = e["pi"], e["A"], e["B"]
    LK, LH = pi * A["K"] + (1 - pi) * B["K"], pi * A["H"] + (1 - pi) * B["H"]
    R = {}
    for d in range(1, tau + 1):
        keep_v = pi * s * A["K"] + (1 - pi) * B["K"]
        hedge_v = pi * s * A["H"] + (1 - pi) * B["H"] + (pi * s + 1 - pi) * h(d)
        R[d] = pi * (1 - s) * mterm(*cellkey, d, h) + min(keep_v, hedge_v)
    F, alive, acc = [], 1.0, 0.0
    for T in range(tau + 1):
        end = min(LK, LH + h(tau)) if T == tau else LH + h(T)
        F.append(acc + alive * end)
        if T < tau: acc += alive * rho * R[T + 1]; alive *= 1 - rho
    out["F"] = F; return out
def losses_corrected(test, est, setting, types=TYPES):
    """ep.losses with the plan dictionary built by plan_state (cell-aware) and keep-after-fresh realisation."""
    h = ep.h_fn(setting["c"], setting["shape"])
    saved = ep.plan
    def plan_dispatch(e, tau, rho, s, hh):
        return plan_state(e, tau, rho, s, hh, CTX["iter"].pop(0))
    CTX["iter"] = [(t, sc, k) for t, sc in ep.cells(types) for k, tau in enumerate(ep.TAU)]
    ep.plan = plan_dispatch; ep._realised = real_keep
    try: return orig_losses(test, est, setting, types)
    finally: ep.plan = saved; ep._realised = orig_real
cases = load(RP / "data/e2/cases.jsonl")
lm = score(cases, load_replies(RP / "results/e2/replies-B.jsonl"), "B")
recs = {json.loads(x)["case_id"]: json.loads(x) for x in open(RP / "results/e2/replies-laya.jsonl")}
readers = [("Llama", lm["llama3.1:8b"], TYPES), ("Phi-4", lm["phi4"], TYPES), ("Qwen", lm["qwen2.5:7b-instruct"], TYPES),
           ("Laya", [score_laya_case(c, recs[c.id]) for c in cases if c.id in recs], LAYA_TYPES)]
PRIM = (0.5, 0.2, 0.002, "linear", 0.05, 5.0, "domain")
def summ(w, boot, d):
    x = (boot @ (w * d)) / (boot @ w); return float((w * d).sum() / w.sum()), float(np.quantile(x, .025)), float(np.quantile(x, .975))
for name, rows, types in readers:
    prim = [r for r in rows if r["stratum"] != "cancel"]
    cal, test = ep.Keys(prim, "calibration"), ep.Keys(prim, "test")
    cal.mix = mix_weights(cal.stratum, cal.change, np.ones(len(cal.change)), test.stratum, test.change, np.ones(len(test.change)))
    nat = float(test.change.mean()); boot = ep._boot(test, 2000, np.random.default_rng(20261125))
    quiet = ("no_change",) if types == TYPES else ("low",); sig = ~np.isin(test.type, quiet)
    res = {}; maxchange = 0.0
    for mode in ("frozen", "corrected"):
        c = dict(below_keep=0, above_keep=0, below_keep_free=0, below_keep_paid=0, above_keep_max=0.0, ah_below=0, ah_above=0,
                 ah_below_free=0, cw_below=0, hn_below=0, sq_below=0, sq_above=0, sq_above_free=0, sq_below_free=0)
        for values in itertools.product(*ep.GRID.values()):
            st = dict(zip(ep.GRID, values))
            if st["shape"] != "linear": continue
            for pn, p in (("test", nat), ("0.1", 0.1), ("0.3", 0.3)):
                w = test.weights(p); est = ep.estimate(cal, st["lam"], p, st["hedge"], types)
                if mode == "frozen": ls = orig_losses(test, est, st, types)
                else:
                    CTX.update(cal=cal, w=cal.weights(p)[:, None] * np.ones_like(cal.D), K=cal.key_loss("default", st["lam"]),
                               E=cal.key_loss("exact", st["lam"]), types=types)
                    ls = losses_corrected(test, est, st, types)
                sq = np.where(sig, ls["always_hold"], ls["keep"])
                dk = summ(w, boot, ls["rule"] - ls["keep"]); da = summ(w, boot, ls["rule"] - ls["always_hold"])
                dc = summ(w, boot, ls["rule"] - ls["confirm_wait"]); dh = summ(w, boot, ls["rule"] - ls["hedge_now"]); ds = summ(w, boot, ls["rule"] - sq)
                free = st["kappa"] == 0
                c["below_keep"] += dk[2] < 0; c["above_keep"] += dk[1] > 0; c["below_keep_free"] += free and dk[2] < 0; c["below_keep_paid"] += (not free) and dk[2] < 0
                if dk[1] > 0: c["above_keep_max"] = max(c["above_keep_max"], dk[0])
                c["ah_below"] += da[2] < 0; c["ah_above"] += da[1] > 0; c["ah_below_free"] += free and da[2] < 0
                c["cw_below"] += dc[2] < 0; c["hn_below"] += dh[2] < 0; c["sq_below"] += ds[2] < 0; c["sq_above"] += ds[1] > 0; c["sq_above_free"] += free and ds[1] > 0; c["sq_below_free"] += free and ds[2] < 0
                key = (values, pn)
                mean_rule = float((w * ls["rule"]).sum() / w.sum())
                if mode == "frozen": res[key] = {k: float((w * ls[k]).sum() / w.sum()) for k in ("rule", "always_hold", "confirm_wait", "keep")}
                else: maxchange = max(maxchange, *(abs(float((w * ls[k]).sum() / w.sum()) - res[key][k]) for k in ("rule", "always_hold", "confirm_wait")))
                if values == PRIM and pn == "test":
                    hn = float((w * ls["hedged_now_keys"]).sum() / w.sum() / len(ep.TAU)); wt = float((w * ls["waiting_keys"]).sum() / w.sum() / len(ep.TAU))
                    print(f"{name:6s} {mode:9s} primary: rule {mean_rule:.4f}; vs keep {dk[0]:+.4f} [{dk[1]:+.4f},{dk[2]:+.4f}]; vs always-hold {da[0]:+.4f} [{da[1]:+.4f},{da[2]:+.4f}]; "
                          f"vs calibration-free {ds[0]:+.4f} [{ds[1]:+.4f},{ds[2]:+.4f}]; hedged now {hn:.1%}, waiting {wt:.1%}", flush=True)
        print(f"{name:6s} {mode:9s} grid: below/above keep {c['below_keep']}/{c['above_keep']} (free {c['below_keep_free']}, paid {c['below_keep_paid']}, above by at most {c['above_keep_max']:.4f}); "
              f"always-hold {c['ah_below']}/{c['ah_above']} (free below {c['ah_below_free']}); confirm-wait below {c['cw_below']}; hedge-now below {c['hn_below']}; "
              f"calibration-free {c['sq_below']}/{c['sq_above']} (free above {c['sq_above_free']}, free below {c['sq_below_free']})", flush=True)
    print(f"{name:6s} largest change in a mean loss (rule, always-hold, confirm-wait) over 288 settings: {maxchange:.4f}", flush=True)
