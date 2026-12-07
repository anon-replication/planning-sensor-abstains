"""E2 study analysis (protocol v2, sections 7 to 10) on rows from `e2_score`. No model calls.
Written and tested on mock replies before the freeze.

For each language-model reader under each contract, and for Laya:
- measures (section 9), on test notices: reply-type shares per stratum; the likelihood ratio
  P(r | change) / P(r | quiet) per reply type, with 0.5 added to every count; the false
  no_change rate (change case-repeats whose reply type is no_change); readings that miss the
  truth in some week (wrong week, or an interval without the true value); per policy at the
  test share, violation rate, delivered share and loss;
- H1 (section 10): `e2_decisions.evaluate` at every one-step setting and share p; supported in
  a setting when the interval of the rule's loss minus each H1 baseline lies below 0 (language
  models: accept_keep and accept_hold; Laya: keep_all and the cut-off rule);
- H2: `e2_epochs.evaluate` over section 8's grid; at each linear-cost setting, whether the
  interval of the rule minus keep lies below 0; always_hold, hedge_now and confirm_wait beside
  it without a claim; under convex cost, the gap between the rule and the exact optimum (dp);
- descriptive: case-repeats with no reading where holding while the standing plan runs ends
  like keep (Proposition 1(b)); the cancel stratum on its own.
The vague-truth sensitivity (section 6.4) repeats H1 and H2 on rows scored against
`vague_variant`. The 10% Laya repeat sample is compared with the first replies.

The unit of analysis is the notice; every interval is a 95% bootstrap over notices within each
primary stratum (`draws` resamples, seeded), as in `e2_decisions` and `e2_epochs`.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from dsoi.experiments import e2_decisions as dec
from dsoi.experiments import e2_epochs as ep
from dsoi.experiments.e2_notices import PRIMARY

PRIMARY_EPOCHS = ",".join(f"{k}={v}" for k, v in ep.PRIMARY_SETTING.items()) + ",p=test"


def _test(rows):
    return [r for r in rows if r["split"] == "test" and r["stratum"] in PRIMARY]


def _policy_resp(policy, row):
    return policy(row) if callable(policy) else policy[row["reply_type"]]


def measures(rows: list[dict], types) -> dict:
    """Section 9 on the test part (primary strata), unweighted: reply types, likelihood ratios,
    false no_change readings, readings that miss the truth. Per policy: `policy_measures`."""
    test = _test(rows)
    by_stratum = defaultdict(Counter)
    for r in test:
        by_stratum[r["stratum"]][r["reply_type"]] += 1
    shares = {st: {t: round(c[t] / sum(c.values()), 4) for t in types}
              for st, c in sorted(by_stratum.items())}
    ch = [r for r in test if r["change"]]
    qu = [r for r in test if not r["change"]]
    lr = {}
    for t in types:
        a = (sum(r["reply_type"] == t for r in ch) + 0.5) / (len(ch) + 0.5 * len(types))
        b = (sum(r["reply_type"] == t for r in qu) + 0.5) / (len(qu) + 0.5 * len(types))
        lr[t] = round(a / b, 4)
    out = {"case_repeats": len(test), "change": len(ch), "quiet": len(qu),
           "reply_type_share_by_stratum": shares, "likelihood_ratio": lr}
    if "no_change" in types:
        out["false_no_change_rate"] = (round(sum(r["reply_type"] == "no_change" for r in ch)
                                             / len(ch), 4) if ch else None)
    if "reading" in types:
        reads = [r for r in test if r["reply_type"] == "reading"]
        miss = sum(any(r["weekly"]["differs"]) for r in reads)
        out["readings_missing_truth"] = {"readings": len(reads), "missing": miss,
                                         "share": round(miss / len(reads), 4) if reads else None}
    return out


def _ci(boot, num, den):
    v = (boot @ num) / (boot @ den)
    return [round(float(np.quantile(v, 0.025)), 4), round(float(np.quantile(v, 0.975)), 4)]


def policy_measures(rows: list[dict], one_step: dict, baselines: dict, draws: int,
                    seed: int = 20261126) -> dict:
    """Section 9, per policy (the rule as fixed for the setting, and every baseline), at each
    one-step setting and the test share: violation rate (all test case-repeats and change
    ones), delivered share, loss; 95% intervals from the bootstrap over notices within each
    primary stratum."""
    test = _test(rows)
    by = defaultdict(list)
    for r in test:
        by[r["case_id"]].append(r)
    ids = sorted(by)
    g = [by[i] for i in ids]
    strata = np.array([rs[0]["stratum"] for rs in g])
    n = np.array([len(rs) for rs in g], float)
    n_ch = np.array([sum(r["change"] for r in rs) for rs in g], float)
    boot = dec._boot(strata, draws, np.random.default_rng(seed))
    out = {}
    for s in dec.settings():
        name = dec.setting_name(s)
        rule = one_step["settings"][f"{name},p=test"]["rule"]["choice"]
        res = {}
        for pname, policy in {"rule": rule, **baselines}.items():
            o = [[dec._outcome(r, _policy_resp(policy, r), s[2]) for r in rs] for rs in g]
            viol = np.array([sum(x["violation"] for x in os_) for os_ in o])
            viol_ch = np.array([sum(x["violation"] for x, r in zip(os_, rs, strict=True)
                                    if r["change"]) for os_, rs in zip(o, g, strict=True)])
            deliv = np.array([sum(x["delivered_share"] for x in os_) for os_ in o])
            lss = np.array([sum(dec.loss(r, _policy_resp(policy, r), s) for r in rs)
                            for rs in g])
            res[pname] = {
                "violation_rate": [round(float(viol.sum() / n.sum()), 4), _ci(boot, viol, n)],
                "violation_rate_change": [round(float(viol_ch.sum() / n_ch.sum()), 4),
                                          _ci(boot, viol_ch, n_ch)] if n_ch.sum() else None,
                "delivered_share": [round(float(deliv.sum() / n.sum()), 4), _ci(boot, deliv, n)],
                "loss": [round(float(lss.sum() / n.sum()), 4), _ci(boot, lss, n)]}
        out[name] = res
    return out


def h1(one_step: dict, baselines) -> dict:
    """Per one-step setting, whether the rule's interval lies below every H1 baseline."""
    per = {k: all(v["rule_minus"][b]["rule_lower"] for b in baselines)
           for k, v in one_step["settings"].items()}
    return {"baselines": list(baselines), "settings": len(per),
            "supported": sum(per.values()), "supported_settings": sorted(k for k, v in per.items()
                                                                          if v)}


def h2(epochs: dict) -> dict:
    lin = {k: v for k, v in epochs["settings"].items() if "shape=linear" in k}
    conv = {k: v for k, v in epochs["settings"].items() if "shape=convex" in k}
    beside = {b: sum(v["rule_minus"][b]["rule_lower"] for v in lin.values())
              for b in ("always_hold", "hedge_now", "confirm_wait")}
    prim = epochs["settings"].get(PRIMARY_EPOCHS)
    return {"primary_rule_below_keep": (bool(prim["rule_minus"]["keep"]["rule_lower"])
                                        if prim else None),
            "primary_share_keys_hedged_now": prim["rule_keys_hedged_now"] if prim else None,
            # waiting: a query sent and the key left to its lock time (Proposition 4's
            # other regime); the rest are kept without a query
            "primary_share_keys_waiting": prim["rule_keys_waiting"] if prim else None,
            "linear_settings": len(lin),
            "rule_below_keep": sum(v["rule_minus"]["keep"]["rule_lower"] for v in lin.values()),
            "rule_below_keep_settings": sorted(k for k, v in lin.items()
                                               if v["rule_minus"]["keep"]["rule_lower"]),
            "beside_no_claim_rule_below": beside,
            "primary": prim,
            "convex_gap_rule_minus_dp": {k: v["rule_minus"]["dp"] for k, v in conv.items()},
            "descriptive": {"settings_with_keys_hedged_now": sum(v["rule_keys_hedged_now"] > 0
                                                                 for v in lin.values()),
                            "settings_with_keys_waiting": sum(v["rule_keys_waiting"] > 0
                                                              for v in lin.values()),
                            "settings_with_both_regimes": sum(
                                v["rule_keys_hedged_now"] > 0 and v["rule_keys_waiting"] > 0
                                for v in lin.values()),
                            "settings_with_queries": sum(v["rule_query_share"] > 0
                                                         for v in lin.values())}}


def prop1b(rows: list[dict]) -> dict:
    """Test case-repeats with no reading where hold_standing ends exactly like keep."""
    none = [r for r in _test(rows) if r["reply_type"] == "none"]
    same = [r for r in none if all(abs(r["decisions"]["hold_standing"][k]
                                       - r["decisions"]["keep"][k]) < 1e-9
                                   for k in ("violation", "delivered_share"))]
    by = Counter(r["category"] for r in same)
    return {"no_reading": len(none), "hold_equals_keep": len(same), "by_category": dict(by)}


def quality(rows: list[dict], expected: int | None) -> dict:
    """Checks on the scored rows: case-repeats against those planned, failed calls (stored, read
    as ⊥; section 11's rerun decision), cycles ending in an error,
    replays whose snapshot differs from the stored one, hedges L1's checks refused, and hedged
    readings that changed what a later message saw (counterfactual)."""
    return {"case_repeats": len(rows), "expected": expected,
            "missing": (expected - len(rows)) if expected is not None else None,
            "failed_calls": sum(r.get("call_errors", 0) for r in rows),
            "case_repeats_with_failed_calls": sum(bool(r.get("call_errors")) for r in rows),
            "error_cycles": sum(bool(r.get("error")) for r in rows),
            "snapshot_mismatches": sum(not r.get("snapshot_ok", True) for r in rows),
            "hedge_failed": sum(r.get("hedge_failed", 0) for r in rows),
            "hedge_floor_failed": sum(r.get("hedge_floor_failed", 0) for r in rows),
            "counterfactual_hedge": sum(bool(r.get("counterfactual_hedge")) for r in rows)}


def hedge_oracle(rows: list[dict]) -> dict:
    """Section 6.2: on test case-repeats with no reading, the hedge over the scope read from the
    text beside the same hedge over the true scope (a bound no rule may choose)."""
    none = [r for r in _test(rows) if r["reply_type"] == "none" and "reference" in r]
    if not none:
        return {"case_repeats": 0}

    def mean(key, part):
        return round(sum(part(r)[key] for r in none) / len(none), 4)
    return {"case_repeats": len(none),
            "hedge": {k: mean(k, lambda r: r["decisions"]["hedge"])
                      for k in ("violation", "delivered_share")},
            "hedge_oracle": {k: mean(k, lambda r: r["reference"]["hedge_oracle"])
                             for k in ("violation", "delivered_share")}}


def cancel(rows: list[dict]) -> dict:
    """The cancel stratum, scored apart: reply types and the default release's outcome."""
    cs = [r for r in rows if r["stratum"] == "cancel" and r["split"] == "test"]
    if not cs:
        return {"case_repeats": 0}
    return {"case_repeats": len(cs),
            "reply_types": dict(Counter(r["reply_type"] for r in cs)),
            "default_violation_rate": round(sum(r["weekly"]["default"]["violation"]
                                                for r in cs) / len(cs), 4),
            "default_delivered_share": round(sum(r["weekly"]["default"]["delivered_share"]
                                                 for r in cs) / len(cs), 4)}


def reader(rows: list[dict], laya: bool = False, draws: int = 2000, grid=None,
           expected: int | None = None) -> dict:
    """Everything sections 7 to 10 report for one reader (and contract)."""
    primary = [r for r in rows if r["stratum"] != "cancel"]
    if laya:
        types, menu, base, h1b = (dec.LAYA_TYPES, dec.LAYA_MENU, dec.LAYA_BASELINES,
                                  dec.LAYA_H1_BASELINES)
    else:
        types, menu, base, h1b = dec.TYPES, dec.MENU, dec.BASELINES, dec.H1_BASELINES
    one = dec.evaluate(primary, primary, draws=draws, types=types, menu=menu, baselines=base)
    epo = ep.evaluate(primary, draws=draws, types=types, grid=grid)
    out = {"measures": measures(rows, types),
           "policy_measures": policy_measures(primary, one, base, draws),
           "one_step": one, "H1": h1(one, h1b),
           "epochs": epo, "H2": h2(epo), "cancel": cancel(rows),
           "quality": quality(rows, expected)}
    if not laya:
        out["prop1b"] = prop1b(rows)
        out["hedge_oracle"] = hedge_oracle(rows)
    return out


def sensitivity(rows: list[dict], laya: bool = False, draws: int = 2000, grid=None) -> dict:
    """H1 and H2 on rows scored against the vague-truth variant (section 6.4)."""
    r = reader(rows, laya, draws, grid)
    return {"H1": r["H1"], "H2": r["H2"]}


def laya_repeat(first: dict[str, dict], again: dict[str, dict]) -> dict:
    """The 10% repeat sample: notices whose reading differs from the first reply."""
    def key(read):
        if read["kind"] == "abstain":
            return ("abstain",)
        return ("r", round(read["r"], 4), tuple(read["scope"]))
    differ = sorted(c for c, rec in again.items() if key(rec["read"]) != key(first[c]["read"]))
    return {"repeated": len(again), "differ": len(differ), "differing_notices": differ}
