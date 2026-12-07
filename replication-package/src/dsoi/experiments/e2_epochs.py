"""E2 protocol v2, sections 8 and 10 (H2): the multi-epoch replay on stored replies. DRAFT,
written and tested on mock replies before the freeze; no model calls.

Each planning week w of plant X is a key that locks at period tau_w = w - 39. A key's loss is
(lam * violation of that week + 1 - delivered share of that week) / 10, so the ten keys of a
case-repeat add up to the scale of the one-step loss. Per key, from `e2_score` rows
(`weekly`): K, the default release (the reading's own release, or keep); H, the hedge; E, the
exact re-read; D, whether the state the default planned on misses the truth in that week.

One confirmation, sent at period 0 if the policy sends it, costs kappa; it returns in period d
with probability rho (1 - rho)^(d - 1), fresh with probability 1 - s (reveals the truth), else
stale (confirms the stored state, as a fresh reply does when the stored state is right).
Changing a key's release at period t costs h(t): linear c * t, or convex c * 10 * (t / 10)^3.
The hedge plans on the declared domain [0, 1,500] ("domain", primary) or, as a sensitivity
analysis decided by the authors on 25 Nov, on a declared minimum of half the nominal capacity
[500, 1,500] ("floor"). The generator's deepest cut leaves 500.25, so the floor hedge never
violates on these notices; that is a property of the generator, stated in the protocol.
The default is free and executes at the lock time if nothing replaces it.

Estimates on calibration, per reply type, at a deployment share p of change notices (case-
repeats reweighted so change notices make up p): pi = P(D = 1), and the mean key losses of K, H
and E given D = 1 (A_*) and D = 0 (B_*), pooled over keys. Policies per key:

  rule        Propositions 3 and 4: hedge at period 0 or wait (act on a reply; at the lock
              time, keep or hedge by the one-step threshold), whichever has the lower estimated
              loss; send the query only if its estimated saving over all keys exceeds kappa
  dp          the same, but the hedge time T may be any period 0..tau (the exact optimum of
              the estimated model; differs from rule only where Proposition 4 fails)
  keep        the default, no query
  hedge_now   hedge every key at period 0, no query
  always_hold query; act on a fresh reply that shows a change; otherwise the default
  confirm_wait query; as always_hold, but hedge at the lock time if no reply came
  oracle      the truth known at period 0 (a bound): the cheapest of K, H + h(0), E + h(0)

Realised losses are exact expectations over the reply's arrival and staleness (sums over d).
"""

from __future__ import annotations

import itertools

import numpy as np

from dsoi.experiments.e1v2_notices import HORIZON
from dsoi.experiments.e2_decisions import TYPES, mix_weights
from dsoi.experiments.e2_notices import PRIMARY

TAU = np.array([w - 39 for w in HORIZON])                 # lock period of each key
# GRID and PRIMARY_SETTING: protocol v2, section 8 (decided by the authors, 26 Nov 2026)
GRID = {"rho": (0.2, 0.5), "s": (0.0, 0.2, 0.5), "c": (0.002, 0.01),
        "shape": ("linear", "convex"), "kappa": (0.0, 0.05), "lam": (1.0, 5.0),
        "hedge": ("domain", "floor")}
PRIMARY_SETTING = {"rho": 0.5, "s": 0.2, "c": 0.002, "shape": "linear", "kappa": 0.05,
                   "lam": 5.0, "hedge": "domain"}
HEDGE_PART = {"domain": "hedge", "floor": "hedge_floor"}   # floor: authors, 25 Nov
POLICIES = ("rule", "dp", "keep", "hedge_now", "always_hold", "confirm_wait", "oracle")


def h_fn(c: float, shape: str):
    if shape == "linear":
        return lambda t: c * t
    return lambda t: c * 10 * (t / 10) ** 3


class Keys:
    """Per case-repeat and key arrays for one split (rows of the primary strata)."""

    def __init__(self, rows: list[dict], split: str):
        rs = [r for r in rows if r["split"] == split and r["stratum"] in PRIMARY]
        self.rows = rs
        self.ids = np.array([r["case_id"] for r in rs])
        self.stratum = np.array([r["stratum"] for r in rs])
        self.change = np.array([bool(r["change"]) for r in rs])
        self.type = np.array([r["reply_type"] for r in rs])
        wk = [r["weekly"] for r in rs]

        def arr(part, field):
            return np.array([w[part][field] for w in wk], float).reshape(len(rs), len(HORIZON))
        parts = ("default", "hedge", "hedge_floor", "exact")
        self.v = {k: arr(k, "week_violation") for k in parts}
        self.d = {k: arr(k, "week_delivered") for k in parts}
        self.D = np.array([w["differs"] for w in wk], float).reshape(len(rs), len(HORIZON))
        self.S = np.array([w["in_scope"] for w in wk], float).reshape(len(rs), len(HORIZON))

    def key_loss(self, part: str, lam: float) -> np.ndarray:
        return (lam * self.v[part] + 1.0 - self.d[part]) / 10.0

    def weights(self, p: float) -> np.ndarray:
        n_ch, n_qu = self.change.sum(), (~self.change).sum()
        return np.where(self.change, p / n_ch if n_ch else 0.0,
                        (1 - p) / n_qu if n_qu else 0.0) * len(self.change) * self.mix

    mix = 1.0       # calibration: set by `evaluate` to e2_decisions.mix_weights


def cells(types=TYPES) -> tuple:
    """(reply type, does the reply point at the key) for every type."""
    return tuple((t, sc) for t in types for sc in (1, 0))


CELLS = cells()


MIN_KEY_ROWS = 5     # case-repeats a (cell, week) needs for its own estimate, else the cell's


def estimate(cal: Keys, lam: float, p: float, hedge: str = "domain", types=TYPES) -> dict:
    """Per cell (reply type, and whether the reply points at the key) and per week: pi and the
    A_* / B_* key losses at share p. A (cell, week) with fewer than MIN_KEY_ROWS calibration
    case-repeats uses its cell's values pooled over weeks; a class (D = 1 or D = 0) missing from
    a cell uses the values pooled over all cells. Weeks are estimated apart because a notice's
    chance of changing a week depends on the week (in the generator, weeks 40 and 49 never
    change), and pooling them misjudges the weeks that lock first."""
    w = cal.weights(p)[:, None] * np.ones_like(cal.D)
    L = {k: cal.key_loss(part, lam) for k, part in (("K", "default"), ("H", HEDGE_PART[hedge]),
                                                     ("E", "exact"))}

    def means(mask, fallback=None):
        out = {}
        for cls, m in (("A", cal.D == 1), ("B", cal.D == 0)):
            mm = mask & m
            tot = (w * mm).sum()
            out[cls] = {k: float((w * mm * L[k]).sum() / tot) if tot else None for k in L}
            for k in L:
                if out[cls][k] is None:
                    out[cls][k] = (fallback[cls][k] if fallback is not None
                                   and fallback[cls][k] is not None else 0.0)
        return out

    def pi_of(mask):
        tot = (w * mask).sum()
        return (float((w * mask * cal.D).sum() / tot) if tot else 0.0), bool(tot)

    pooled = means(np.ones_like(cal.D, bool))
    est = {}
    for t, sc in cells(types):
        cell = (cal.type == t)[:, None] & (cal.S == sc)
        cell_m = means(cell, pooled)
        cell_pi, present = pi_of(cell)
        est[(t, sc)] = {"pi": cell_pi, "A": cell_m["A"], "B": cell_m["B"], "present": present}
        for k in range(len(TAU)):
            key = np.zeros_like(cell)
            key[:, k] = cell[:, k]
            if key[:, k].sum() >= MIN_KEY_ROWS:
                pi, _ = pi_of(key)
                m = means(key, cell_m)
                est[(t, sc, k)] = {"pi": pi, "A": m["A"], "B": m["B"], "own": True}
            else:
                est[(t, sc, k)] = {**est[(t, sc)], "own": False}
    return est


def plan(e: dict, tau: int, rho: float, s: float, h) -> dict:
    """The estimated model for one key: F(T) for T = 0..tau, the choice after a reply that
    confirms the stored state at each period, and the choice at the lock time."""
    pi, A, B = e["pi"], e["A"], e["B"]
    LK, LH = pi * A["K"] + (1 - pi) * B["K"], pi * A["H"] + (1 - pi) * B["H"]
    asst, R = {}, {}
    for d in range(1, tau + 1):
        keep_v = pi * s * A["K"] + (1 - pi) * B["K"]
        hedge_v = pi * s * A["H"] + (1 - pi) * B["H"] + (pi * s + 1 - pi) * h(d)
        asst[d] = "K" if keep_v <= hedge_v else "H"
        R[d] = pi * (1 - s) * (A["E"] + h(d)) + min(keep_v, hedge_v)
    lock = "K" if LK <= LH + h(tau) else "H"
    F, alive, acc = [], 1.0, 0.0
    for T in range(tau + 1):
        end = min(LK, LH + h(tau)) if T == tau else LH + h(T)
        F.append(acc + alive * end)
        if T < tau:
            acc += alive * rho * R[T + 1]
            alive *= 1 - rho
    no_query = min(LK, LH + h(0))
    return {"F": F, "asst": asst, "lock": lock, "no_query": no_query,
            "no_query_choice": "K" if LK <= LH + h(0) else "H"}


def _realised(K, H, E, D, T, tau, asst, lock, rho, s, h):
    """Expected loss of 'hedge at T unless a reply came first' on realised key losses."""
    acc, alive = 0.0, 1.0
    for d in range(1, T + 1):
        a = K if asst[d] == "K" else H + h(d)
        acc = acc + alive * rho * (D * ((1 - s) * (E + h(d)) + s * a) + (1 - D) * a)
        alive *= 1 - rho
    end = (H + h(T)) if T < tau else (K if lock == "K" else H + h(tau))
    return acc + alive * end


def losses(test: Keys, est: dict, setting: dict, types=TYPES) -> dict[str, np.ndarray]:
    """Per test case-repeat, each policy's loss (keys summed, query cost included). Each key
    is planned from the estimates of its cell (reply type, whether the reply points at it)."""
    rho, s, lam, kappa = setting["rho"], setting["s"], setting["lam"], setting["kappa"]
    h = h_fn(setting["c"], setting["shape"])
    K, H, E, D = (test.key_loss("default", lam),
                  test.key_loss(HEDGE_PART[setting.get("hedge", "domain")], lam),
                  test.key_loss("exact", lam), test.D)
    n = len(test.type)
    out = {p: np.zeros(n) for p in POLICIES}
    out["hedged_now_keys"] = np.zeros(n)
    out["waiting_keys"] = np.zeros(n)     # a query sent and the key left to its lock time
    out["query"] = np.zeros(n)
    plans = {(t, sc, int(tau)): plan(est[(t, sc, k)], int(tau), rho, s, h)
             for t, sc in cells(types) for k, tau in enumerate(TAU)}
    always = {d: "K" for d in range(1, 11)}
    # the query decision of each case-repeat: estimated saving summed over its keys
    save_rule, save_dp = np.zeros(n), np.zeros(n)
    for j in range(n):
        for k, tau in enumerate(TAU):
            pl = plans[(test.type[j], int(test.S[j, k]), int(tau))]
            save_rule[j] += pl["no_query"] - min(pl["F"][0], pl["F"][-1])
            save_dp[j] += pl["no_query"] - min(pl["F"])
    q_rule, q_dp = save_rule > kappa, save_dp > kappa
    for (t, sc) in cells(types):
        for k, tau in enumerate(TAU):
            tau = int(tau)
            idx = np.flatnonzero((test.type == t) & (test.S[:, k] == sc))
            if not len(idx):
                continue
            pl = plans[(t, sc, tau)]
            Kk, Hk, Ek, Dk = K[idx, k], H[idx, k], E[idx, k], D[idx, k]
            nq = Kk if pl["no_query_choice"] == "K" else Hk + h(0)
            T_rule = 0 if pl["F"][0] < pl["F"][-1] else tau
            # on ties prefer the later hedge time (waiting is never worse in the estimated
            # model when the values are equal), as the rule does
            T_dp = int(np.flatnonzero(np.asarray(pl["F"]) <= min(pl["F"]) + 1e-12)[-1])
            wait_rule = _realised(Kk, Hk, Ek, Dk, T_rule, tau, pl["asst"], pl["lock"], rho, s, h)
            wait_dp = _realised(Kk, Hk, Ek, Dk, T_dp, tau, pl["asst"], pl["lock"], rho, s, h)
            out["rule"][idx] += np.where(q_rule[idx], wait_rule, nq)
            out["dp"][idx] += np.where(q_dp[idx], wait_dp, nq)
            out["keep"][idx] += Kk
            out["hedge_now"][idx] += Hk + h(0)
            out["always_hold"][idx] += _realised(Kk, Hk, Ek, Dk, tau, tau, always, "K", rho, s, h)
            out["confirm_wait"][idx] += _realised(Kk, Hk, Ek, Dk, tau, tau, always, "H",
                                                  rho, s, h)
            out["oracle"][idx] += np.minimum(Kk, np.minimum(Hk + h(0), Ek + h(0)))
            out["hedged_now_keys"][idx] += np.where(
                q_rule[idx], float(T_rule == 0), float(pl["no_query_choice"] == "H"))
            out["waiting_keys"][idx] += np.where(q_rule[idx], float(T_rule == tau), 0.0)
    out["query"] = q_rule.astype(float)
    out["rule"] += kappa * q_rule
    out["dp"] += kappa * q_dp
    out["always_hold"] += kappa
    out["confirm_wait"] += kappa
    return out


def _boot(keys: Keys, draws: int, rng):
    """Bootstrap weights per case-repeat: notices resampled within each primary stratum."""
    notices = sorted(set(keys.ids))
    pos = {c: i for i, c in enumerate(notices)}
    strat = {c: s for c, s in zip(keys.ids, keys.stratum, strict=True)}
    nw = np.zeros((draws, len(notices)))
    for st in PRIMARY:
        idx = [pos[c] for c in notices if strat[c] == st]
        if idx:
            nw[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=draws)
    return nw[:, [pos[c] for c in keys.ids]]


def evaluate(rows: list[dict], ps=(None, 0.1, 0.3), grid: dict | None = None,
             draws: int = 2000, seed: int = 20261125, types=TYPES) -> dict:
    """H2 for one reader and contract. p = None means the test part's own change share."""
    grid = grid or GRID
    cal, test = Keys(rows, "calibration"), Keys(rows, "test")
    # within each truth class, calibration strata weighted to their test shares (section 7)
    cal.mix = mix_weights(cal.stratum, cal.change, np.ones(len(cal.change)), test.stratum,
                          test.change, np.ones(len(test.change)))
    natural = float(test.change.mean()) if len(test.change) else 0.0
    boot = _boot(test, draws, np.random.default_rng(seed))
    out = {"test_change_share": round(natural, 4), "settings": {}}
    for values in itertools.product(*grid.values()):
        setting = dict(zip(grid, values, strict=True))
        for p in ps:
            pp = natural if p is None else p
            est = estimate(cal, setting["lam"], pp, setting.get("hedge", "domain"), types)
            ls = losses(test, est, setting, types)
            w = test.weights(pp)
            denom, denom_b = w.sum(), boot @ w
            mean = {pol: round(float((w * ls[pol]).sum() / denom), 5) for pol in POLICIES}
            diffs = {}
            for pol in ("keep", "hedge_now", "always_hold", "confirm_wait", "dp"):
                d = w * (ls["rule"] - ls[pol])
                db = (boot @ d) / denom_b
                diffs[pol] = {"diff": round(float(d.sum() / denom), 5),
                              "ci": [round(float(np.quantile(db, 0.025)), 5),
                                     round(float(np.quantile(db, 0.975)), 5)],
                              "rule_lower": bool(np.quantile(db, 0.975) < 0)}
            name = ",".join(f"{k}={v}" for k, v in setting.items())
            out["settings"][f"{name},p={'test' if p is None else p}"] = {
                "p": round(pp, 4), "mean_loss": mean, "rule_minus": diffs,
                "rule_query_share": round(float((w * ls["query"]).sum() / denom), 4),
                "rule_keys_hedged_now": round(float((w * ls["hedged_now_keys"]).sum()
                                                    / denom / len(TAU)), 4),
                "rule_keys_waiting": round(float((w * ls["waiting_keys"]).sum()
                                                 / denom / len(TAU)), 4),
                "estimates": {f"{t}/{'in' if sc else 'out'}": {"pi": round(e["pi"], 4),
                                                                 "present": e["present"]}
                              for (t, sc), e in ((k, v) for k, v in est.items()
                                                 if len(k) == 2)},
                "own_week_estimates": sum(bool(v.get("own")) for k, v in est.items()
                                          if len(k) == 3)}
    return out
