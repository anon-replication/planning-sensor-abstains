"""E2 protocol v2, sections 7 and 10 (H1): the one-step release rule per reply type. DRAFT,
written and tested on mock replies before the freeze; no model calls.

Rows come from `e2_score.score` (one per case-repeat, with `reply_type` and `decisions`). Only
the primary strata (cut, increase, no_change, vague) enter; cancel is reported apart elsewhere.

Settings. λ (cost of a violation), the query-cost scenario, and the environment of the
queries: the chance q that a confirmation arrives in time and the chance s that a recheck is
stale are properties of the supplier and the system of record, not choices, so each setting
fixes one pair (ENVIRONMENTS) and the menu holds one `confirm` and one `recheck` response.

Rule (fixed on calibration, point estimates). For reply type r and response a: ℓ_c(r, a) and
ℓ_q(r, a), the mean loss on change and on quiet case-repeats of type r; P(r | change) and
P(r | quiet) with 0.5 added to each count. At a deployment share p of change notices,
π_r = p P(r|c) / (p P(r|c) + (1 − p) P(r|q)) (Lemma 1) and the rule picks
argmin_a π_r ℓ_c(r, a) + (1 − π_r) ℓ_q(r, a) (Proposition 2). Where calibration has no
case-repeat of type r in a truth class (authors, 26 Nov 2026; both cases are recorded):
- r = ⊥ (language-model readers): the response's mean loss over that class's calibration
  case-repeats scored as if every reply had been an abstention (`decisions_as_none`, exact on
  one-message notices);
- otherwise: the same response's loss pooled over the reply types whose menu holds it; if none
  has a case-repeat in the class, the nearest response to ⊥ (accept: keep) scored as above.

Evaluation on test: case-repeats reweighted so change notices make up p; losses of the rule
and of the fixed baselines; differences with 95% intervals from a bootstrap that resamples
notices within each primary stratum (`draws`, seeded); the best assignment of responses to
reply types on test, chosen in hindsight.
"""

from __future__ import annotations

import itertools
from collections import defaultdict

import numpy as np

from dsoi.experiments.e2_notices import PRIMARY

TYPES = ("reading", "no_change", "none")
COSTS = {"free": {"confirm": 0.0, "recheck": 0.0},
         "costly": {"confirm": 0.05, "recheck": 0.02}}        # protocol decision 3
ENVIRONMENTS = {"optimistic": {"q": 0.9, "s": 0.2},           # protocol section 6 (authors, 26 Nov)
                "pessimistic": {"q": 0.5, "s": 0.5}}
LAMBDAS = (1.0, 5.0)
MENU = {"reading": ("accept", "hedge", "confirm"),
        "no_change": ("accept", "hedge", "confirm"),
        "none": ("keep", "hold_nothing", "hold_standing", "hedge", "confirm", "recheck")}
BASELINES = {
    "accept_keep": {"reading": "accept", "no_change": "accept", "none": "keep"},
    "accept_hold": {"reading": "accept", "no_change": "accept", "none": "hold_standing"},
    "accept_confirm": {"reading": "accept", "no_change": "accept", "none": "confirm"},
    "confirm_all": {"reading": "confirm", "no_change": "confirm", "none": "confirm"},
}
# fit's last fallback for a reading or no_change response: the nearest response to ⊥
NEAREST_TO_NONE = {"accept": "keep", "hedge": "hedge", "confirm": "confirm"}
# The typed reader (protocol v2, sections 4 and 5): abstention, or r binned low / middle / high.
LAYA_TYPES = ("low", "middle", "high", "none")
LAYA_MENU = {t: ("keep", "hedge", "confirm") for t in LAYA_TYPES}


def laya_cutoff(row: dict) -> str:
    """Protocol v2, section 7: the fixed cut-off rule for Laya, hedge if r > 0.5, else keep
    (keep on an abstention, which has no r)."""
    return "hedge" if row["reply_type"] != "none" and row["read"]["r"] > 0.5 else "keep"


# Section 7's fixed policies for Laya. A baseline is a response per reply type, or a function
# of the row (the cut-off rule, which splits the middle bin at r = 0.5).
LAYA_BASELINES = {
    "keep_all": {t: "keep" for t in LAYA_TYPES},
    "hedge_all": {t: "hedge" for t in LAYA_TYPES},
    "confirm_all": {t: "confirm" for t in LAYA_TYPES},
    "cutoff_0.5": laya_cutoff,
}
# The baselines H1 compares the rule with (section 10): the usual pipeline and the fixed
# alternative, per reader type.
H1_BASELINES = ("accept_keep", "accept_hold")
LAYA_H1_BASELINES = ("keep_all", "cutoff_0.5")


def mix_weights(cal_stratum, cal_change, cal_n, test_stratum, test_change, test_n):
    """Protocol v2, section 7 (authors, 26 Nov 2026): weights on calibration items so that,
    within each truth class, the strata make up the shares they have on test (the calibration
    quiet notices are a third vague, the test ones a fifth). Weights average 1 within a class,
    so the class totals, and with them the share p, are unchanged."""
    cal_stratum, test_stratum = np.asarray(cal_stratum), np.asarray(test_stratum)
    cal_change, test_change = np.asarray(cal_change, bool), np.asarray(test_change, bool)
    cal_n, test_n = np.asarray(cal_n, float), np.asarray(test_n, float)
    w = np.ones(len(cal_stratum))
    for cls in (True, False):
        cm, tm = cal_change == cls, test_change == cls
        c_tot, t_tot = cal_n[cm].sum(), test_n[tm].sum()
        if not c_tot or not t_tot:
            continue
        for st in set(cal_stratum[cm]):
            c_share = cal_n[cm & (cal_stratum == st)].sum() / c_tot
            t_share = test_n[tm & (test_stratum == st)].sum() / t_tot
            w[cm & (cal_stratum == st)] = t_share / c_share
        # a test stratum absent from this calibration class: keep the class total anyway
        w[cm] *= c_tot / (w[cm] * cal_n[cm]).sum()
    return w


def settings():
    return [(lam, cost, env) for lam in LAMBDAS for cost in COSTS for env in ENVIRONMENTS]


def setting_name(s) -> str:
    return f"lambda={s[0]:g},cost={s[1]},env={s[2]}"


def _outcome(row: dict, resp: str, env: str, key: str = "decisions") -> dict:
    d = row[key]
    if resp == "confirm":
        return d[f"confirm_{ENVIRONMENTS[env]['q']}"]
    if resp == "recheck":
        return d[f"recheck_{ENVIRONMENTS[env]['s']}"]
    return d[resp]


def loss(row: dict, resp: str, s, key: str = "decisions") -> float:
    lam, cost, env = s
    o = _outcome(row, resp, env, key)
    return lam * o["violation"] + (1.0 - o["delivered_share"]) + COSTS[cost].get(resp, 0.0)


class Table:
    """Per-notice sums on one split, aligned to `ids`: counts per (reply type, truth class) and
    loss sums per (reply type, response, setting)."""

    def __init__(self, rows: list[dict], ids: list[str], sets, types=TYPES, menu=None):
        menu = menu or MENU
        self.types = types
        by = defaultdict(list)
        for r in rows:
            by[r["case_id"]].append(r)
        g = [by.get(i, []) for i in ids]
        self.ids = ids
        self.groups = g
        self.w = np.ones(len(g))       # per-notice weights in `fit` (calibration: mix_weights)
        self.stratum = np.array([rs[0]["stratum"] if rs else "" for rs in g])
        self.change = np.array([bool(rs[0]["change"]) if rs else False for rs in g])
        self.n = np.array([len(rs) for rs in g], float)
        self.count = {t: np.array([sum(r["reply_type"] == t for r in rs) for rs in g], float)
                      for t in types}
        self.loss = {(t, a, s): np.array([sum(loss(r, a, s) for r in rs if r["reply_type"] == t)
                                          for rs in g], float)
                     for t in types for a in menu[t] for s in sets}
        # every case-repeat scored as if all its replies were abstentions (fit's fallback)
        self.loss_none = None
        if rows and all("decisions_as_none" in r for r in rows):
            self.loss_none = {(a, s): np.array([sum(loss(r, a, s, "decisions_as_none")
                                                    for r in rs) for rs in g], float)
                              for a in MENU["none"] for s in sets}


def _ids(rows: list[dict], split: str) -> list[str]:
    return sorted({r["case_id"] for r in rows if r["split"] == split and r["stratum"] in PRIMARY})


def fit(cal: Table, s, p: float, menu=None) -> dict:
    """The rule from calibration for setting s at deployment share p."""
    menu, TYPES_ = menu or MENU, cal.types
    ch, qu = cal.change, ~cal.change
    w = cal.w
    n_ch, n_qu = (w * cal.n)[ch].sum(), (w * cal.n)[qu].sum()
    out = {"pi": {}, "choice": {}, "pooled": [], "as_abstention": []}
    for t in TYPES_:
        k_c, k_q = (w * cal.count[t])[ch].sum(), (w * cal.count[t])[qu].sum()
        pr_c = (k_c + 0.5) / (n_ch + 0.5 * len(TYPES_))
        pr_q = (k_q + 0.5) / (n_qu + 0.5 * len(TYPES_))
        pi = p * pr_c / (p * pr_c + (1 - p) * pr_q)
        expected = {}
        for a in menu[t]:
            parts = []
            for mask, k, label in ((ch, k_c, "change"), (qu, k_q, "quiet")):
                if k > 0:
                    parts.append((w * cal.loss[(t, a, s)])[mask].sum() / k)
                elif t == "none" and cal.loss_none is not None:
                    # no case-repeat with no reading in this class: score the class's
                    # case-repeats as abstentions
                    parts.append((w * cal.loss_none[(a, s)])[mask].sum()
                                 / (w * cal.n)[mask].sum())
                    out["as_abstention"].append(f"{t}/{label}")
                else:                     # no calibration case-repeat of this type and class
                    pool_l = sum((w * cal.loss[(u, a, s)])[mask].sum() for u in TYPES_
                                 if (u, a, s) in cal.loss)
                    pool_n = sum((w * cal.count[u])[mask].sum() for u in TYPES_
                                 if (u, a, s) in cal.loss)
                    if pool_n:
                        parts.append(pool_l / pool_n)
                        out["pooled"].append(f"{t}/{label}")
                    elif cal.loss_none is not None:
                        near = NEAREST_TO_NONE[a]
                        parts.append((w * cal.loss_none[(near, s)])[mask].sum()
                                     / (w * cal.n)[mask].sum())
                        out["as_abstention"].append(f"{t}/{label}:{near}")
                    else:
                        raise ValueError(f"no calibration data for {t}/{label}/{a}")
            expected[a] = pi * parts[0] + (1 - pi) * parts[1]
        out["pi"][t] = round(float(pi), 4)
        out["choice"][t] = min(menu[t], key=lambda a: expected[a])
    out["pooled"] = sorted(set(out["pooled"]))
    out["as_abstention"] = sorted(set(out["as_abstention"]))
    return out


def _weights(test: Table, p: float) -> np.ndarray:
    """Per-notice weights so change case-repeats make up p of the weighted test part."""
    n_ch, n_qu = test.n[test.change].sum(), test.n[~test.change].sum()
    w = np.where(test.change, p / n_ch if n_ch else 0.0, (1 - p) / n_qu if n_qu else 0.0)
    return w * (n_ch + n_qu)


def _boot(stratum: np.ndarray, draws: int, rng) -> np.ndarray:
    b = np.zeros((draws, len(stratum)))
    for st in PRIMARY:
        idx = np.flatnonzero(stratum == st)
        if len(idx):
            b[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=draws)
    return b


def _policy_sum(test: Table, policy, s) -> np.ndarray:
    """Per-notice loss sums of a policy: a response per reply type, or a function of the row."""
    if callable(policy):
        return np.array([sum(loss(r, policy(r), s) for r in rs) for rs in test.groups], float)
    return sum(test.loss[(t, policy[t], s)] for t in test.types)


def evaluate(cal_rows: list[dict], test_rows: list[dict], ps=(None, 0.1, 0.3),
             draws: int = 2000, seed: int = 20261125, types=TYPES, menu=None,
             baselines=None) -> dict:
    """H1 for one reader and contract. p = None means the test part's own change share.
    `types`, `menu`, `baselines` default to the language-model readers'; pass LAYA_* for Laya."""
    menu, baselines = menu or MENU, baselines or BASELINES
    sets = settings()
    cal = Table(cal_rows, _ids(cal_rows, "calibration"), sets, types, menu)
    test = Table(test_rows, _ids(test_rows, "test"), sets, types, menu)
    cal.w = mix_weights(cal.stratum, cal.change, cal.n, test.stratum, test.change, test.n)
    natural = float(test.n[test.change].sum() / test.n.sum())
    boot = _boot(test.stratum, draws, np.random.default_rng(seed))
    out = {"test_change_share": round(natural, 4), "settings": {}}
    combos = list(itertools.product(*(menu[t] for t in types)))
    for s in sets:
        for p in ps:
            pp = natural if p is None else p
            rule = fit(cal, s, pp, menu)
            w = _weights(test, pp)
            denom, denom_b = (w * test.n).sum(), boot @ (w * test.n)
            policies = {"rule": rule["choice"], **baselines}
            mean = {k: float((w * _policy_sum(test, pol, s)).sum() / denom)
                    for k, pol in policies.items()}
            r_sum = w * _policy_sum(test, rule["choice"], s)
            diffs = {}
            for k in baselines:
                d = r_sum - w * _policy_sum(test, baselines[k], s)
                db = (boot @ d) / denom_b
                diffs[k] = {"diff": round(float(d.sum() / denom), 4),
                            "ci": [round(float(np.quantile(db, 0.025)), 4),
                                   round(float(np.quantile(db, 0.975)), 4)],
                            "rule_lower": bool(np.quantile(db, 0.975) < 0)}
            best = min(combos, key=lambda c: float(
                (w * _policy_sum(test, dict(zip(types, c, strict=True)), s)).sum()))
            best_pol = dict(zip(types, best, strict=True))
            out["settings"][f"{setting_name(s)},p={'test' if p is None else p}"] = {
                "p": round(pp, 4), "rule": rule,
                "mean_loss": {k: round(v, 4) for k, v in mean.items()},
                "rule_minus": diffs,
                "best_in_hindsight": {"policy": best_pol, "mean_loss": round(float(
                    (w * _policy_sum(test, best_pol, s)).sum() / denom), 4)},
                "reply_type_share": {t: round(float((w * test.count[t]).sum() / denom), 4)
                                     for t in types}}
    return out


def analyse(rows_by_contract: dict[str, dict[str, list[dict]]], draws: int = 2000) -> dict:
    """H1 for every reader under every contract (rows_by_contract[contract][model])."""
    return {c: {m: evaluate(rows, rows, draws=draws) for m, rows in by_model.items()}
            for c, by_model in rows_by_contract.items()}
