"""Score an E2 trial with protocol v2's code (no model calls) and check the go / no-go criteria.

    uv run python tools/e2_trial_score.py --token e2-trial-2026-11-25-d --per-category 2 \
        --out results/e2_trial4

Trial notices are all one draw, so a pseudo split stands in for the study's: the first notice
of each category ("-000") calibrates, the others test. Development data, not evidence.
Writes <out>/v2_summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

from dsoi.experiments import e2_decisions as dec
from dsoi.experiments import e2_epochs as ep
from dsoi.experiments.e1v2_run import load_replies
from dsoi.experiments.e2_notices import generate, seed_from_token, stratum, vague_variant
from dsoi.experiments.e2_score import score, score_laya_case

ROOT = Path(__file__).resolve().parents[1]
# Trial 4 was scored with these Laya baselines (before the study's cut-off rule was coded); kept
# so its summary reproduces. The study uses e2_decisions.LAYA_BASELINES.
TRIAL_LAYA_BASELINES = {
    "keep_all": {t: "keep" for t in dec.LAYA_TYPES},
    "hedge_all": {t: "hedge" for t in dec.LAYA_TYPES},
    "confirm_all": {t: "confirm" for t in dec.LAYA_TYPES},
    "hedge_high": {"low": "keep", "middle": "keep", "high": "hedge", "none": "hedge"},
}
# trial summary only; the study tests H1 at every setting (protocol section 10)
PRIMARY_ONE_STEP = "lambda=5,cost=costly,env=pessimistic,p=test"


def linear(grid_key: str) -> bool:
    return "shape=linear" in grid_key


def summarise(rows, types=dec.TYPES, menu=None, baselines=None, draws=300):
    one = dec.evaluate(rows, rows, draws=draws, types=types, menu=menu, baselines=baselines)
    epo = ep.evaluate(rows, draws=draws, types=types)
    base = "accept_keep" if types == dec.TYPES else "keep_all"
    hold = "accept_hold" if types == dec.TYPES else "hedge_high"
    beats = [k for k, v in one["settings"].items()
             if v["rule_minus"][base]["rule_lower"] and v["rule_minus"][hold]["rule_lower"]
             and v["rule"]["choice"] != (dec.BASELINES if types == dec.TYPES
                                         else TRIAL_LAYA_BASELINES)[base]]
    lin = {k: v for k, v in epo["settings"].items() if linear(k)}
    regimes = {}
    for hedge in ("domain", "floor"):
        sel = {k: v for k, v in lin.items() if f"hedge={hedge}" in k}
        regimes[hedge] = {
            "settings": len(sel),
            "some_keys_hedged_now": sum(v["rule_keys_hedged_now"] > 0 for v in sel.values()),
            "some_keys_waiting": sum(v["rule_query_share"] > 0 for v in sel.values()),
            "both_in_one_setting": sum(v["rule_keys_hedged_now"] > 0 and v["rule_query_share"] > 0
                                       for v in sel.values()),
            "rule_beats_always_hold": sum(v["rule_minus"]["always_hold"]["rule_lower"]
                                          for v in sel.values())}
    prim = one["settings"].get(PRIMARY_ONE_STEP)
    pk = ",".join(f"{k}={v}" for k, v in ep.PRIMARY_SETTING.items()) + ",p=test"
    return {"one_step_primary": prim, "one_step_settings_rule_beats_both": len(beats),
            "one_step_settings": len(one["settings"]), "one_step_beats_examples": beats[:5],
            "epochs_primary": epo["settings"].get(pk), "epochs_regimes": regimes}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--token", required=True)
    ap.add_argument("--per-category", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--draws", type=int, default=300)
    a = ap.parse_args(argv)
    out = ROOT / a.out
    cases = generate(0, a.per_category, seed_from_token(a.token))
    cases = [replace(c, split="calibration" if c.id.endswith("-000") else "test") for c in cases]
    variant = [vague_variant(c, seed_from_token(a.token)) for c in cases]
    res: dict = {"token": a.token, "pseudo_split": "first notice per category calibrates",
                 "readers": {}, "checks": {}}
    for contract in "AB":
        store = out / f"replies-{contract}.jsonl"
        if not store.exists():
            continue
        replies = load_replies(store)
        need = sum(len(c.messages) for c in cases)
        have = Counter(k[0] for k in replies)
        partial = sorted(m for m, n in have.items() if n < need)
        if partial:
            res.setdefault("partial_skipped", {})[contract] = {m: have[m] for m in partial}
            replies = {k: v for k, v in replies.items() if k[0] not in partial}
        for label, cs in (("primary", cases), ("vague_variant", variant)):
            for model, rows in score(cs, replies, contract).items():
                rows = [r for r in rows if r["stratum"] != "cancel"]
                key = f"{model}/{contract}/{label}"
                quiet_nc = sum(r["reply_type"] == "no_change" for r in rows if not r["change"])
                res["checks"][key] = {
                    "rows": len(rows), "reply_types": dict(Counter(r["reply_type"] for r in rows)),
                    "no_change_on_quiet": quiet_nc,
                    "snapshot_mismatches": sum(not r["snapshot_ok"] for r in rows),
                    "errors": sum(r["error"] for r in rows)}
                res["readers"][key] = summarise(rows, draws=a.draws)
                print(key, "done", flush=True)
    lstore = out / "replies-laya.jsonl"
    if lstore.exists():
        recs = {json.loads(line)["case_id"]: json.loads(line) for line in open(lstore)}
        for label, cs in (("primary", cases), ("vague_variant", variant)):
            rows = [score_laya_case(c, recs[c.id]) for c in cs
                    if c.id in recs and stratum(c) != "cancel"]
            key = f"laya/-/{label}"
            res["checks"][key] = {"rows": len(rows),
                                  "reply_types": dict(Counter(r["reply_type"] for r in rows))}
            res["readers"][key] = summarise(rows, dec.LAYA_TYPES, dec.LAYA_MENU,
                                            TRIAL_LAYA_BASELINES, draws=a.draws)
            print(key, "done", flush=True)
    prim = {k: v for k, v in res["readers"].items() if k.endswith("/primary")}
    res["go_no_go"] = {
        "a_no_change_on_quiet_under_B": {k: v["no_change_on_quiet"]
                                         for k, v in res["checks"].items()
                                         if "/B/primary" in k},
        "b_readers_where_rule_beats_both_somewhere": [k for k, v in prim.items()
                                                      if v["one_step_settings_rule_beats_both"]],
        "c_readers_with_both_regimes": {h: [k for k, v in prim.items()
                                            if v["epochs_regimes"][h]["both_in_one_setting"]
                                            or (v["epochs_regimes"][h]["some_keys_hedged_now"]
                                                and v["epochs_regimes"][h]["some_keys_waiting"])]
                                        for h in ("domain", "floor")}}
    (out / "v2_summary.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps(res["go_no_go"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
