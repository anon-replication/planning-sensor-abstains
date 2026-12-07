"""E2 trial run before the freeze: one notice per category, outside the study draw. NOT STUDY DATA.

    cd replication-package && uv run python tools/e2_trial.py [--models ...] [--summary-only] \
        [--token TOKEN --out results/NAME]

Trials: `e2-trial-2026-11-25` -> results/e2_trial (contract B's 22 Nov wording, commit 9a0017c);
`e2-trial-2026-11-25-b` -> results/e2_trial2 (the 25 Nov wording);
`e2-trial-2026-11-25-c --per-category 2` -> results/e2_trial3 (output schema shown to the model,
commit 05fcb5f; the first two trials ran without it).

Purpose (data/e2/PROTOCOL_DRAFT.md, section 11): check that the local models use contract B's
no_change reply, how often they misuse it, that every reply parses, and the real time per
reply, before the protocol is frozen. The notices come from `e2_notices.generate` with a seed
from the token TRIAL_TOKEN; the study's seed comes from the freeze commit, which does not exist
yet, so these notices are not the study's (identical draws are possible only by chance). The
replies are AI-made (see PROVENANCE.md in the output folder) and are never pooled with study
replies: the manifest is marked "trial".

Order: model by model (fastest first), contract A then B, one repeat, and each model is
unloaded from the Ollama server when its turn ends so only one model is in memory. A stored
reply is never requested again, so a stopped trial resumes where it stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from dsoi.experiments.e1v2_run import load_replies
from dsoi.experiments.e2_contracts import NO_CHANGE_RULE, kind_of
from dsoi.experiments.e2_notices import generate, seed_from_token, stratum
from dsoi.experiments.e2_run import E2OllamaBackend, run
from dsoi.layers import l1_ollama

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "e2_trial"
TRIAL_TOKEN = "e2-trial-2026-11-25"         # defaults: the first trial; main() can override both
MODELS = ("llama3.1:8b", "phi4", "qwen2.5:7b-instruct")    # fastest first (e1v2 pace)
CONTRACTS = ("A", "B")


PER_CATEGORY = 1


def cases():
    return generate(0, PER_CATEGORY, seed_from_token(TRIAL_TOKEN))   # 1: 20 notices, 22 messages


def manifest() -> str:
    text = (ROOT / "data" / "e2" / "PROTOCOL_DRAFT.md").read_bytes()
    return "trial:" + hashlib.sha256(text).hexdigest()[:16]


def unload(model: str) -> None:
    body = json.dumps({"model": model, "keep_alive": 0}).encode()
    base = l1_ollama.OLLAMA_URL.rsplit("/api/", 1)[0]      # OLLAMA_URL is /api/chat
    req = urllib.request.Request(f"{base}/api/generate", body,
                                 {"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=60).read()
    except Exception as exc:                       # an unload failure must not stop the trial
        print(f"unload {model}: {exc}", flush=True)


def store(contract: str) -> Path:
    return OUT / f"replies-{contract}.jsonl"


def planned_ids(cs, models) -> list[str]:
    return [f"{c}|{m}|{case.id}|1|{msg_id}" for m in models for c in CONTRACTS for case in cs
            for msg_id in (f"{case.id}-m{i}" for i in range(len(case.messages)))]


def write_ids(cs, models) -> None:
    """Files for the experiment-runs resume check: planned ids, and one id per stored line."""
    (OUT / "planned_ids.txt").write_text("\n".join(planned_ids(cs, models)) + "\n")
    with open(OUT / "output_ids.jsonl", "w") as fh:
        for c in CONTRACTS:
            if store(c).exists():
                for line in store(c).read_text().splitlines():
                    r = json.loads(line)
                    fh.write(json.dumps({"id": f"{c}|{r['model']}|{r['case_id']}|{r['repeat']}|"
                                               f"{r['message_id']}"}) + "\n")


def summary(cs) -> dict:
    by_id = {c.id: c for c in cs}
    out: dict = {"trial_token": TRIAL_TOKEN, "per_category": PER_CATEGORY,
                 "manifest": manifest(), "models": {},
                 "contract_B_rule": NO_CHANGE_RULE.strip()}
    for c in CONTRACTS:
        for (model, cid, _, mid), r in load_replies(store(c)).items():
            m = out["models"].setdefault(model, {}).setdefault(c, {
                "replies": 0, "seconds": [], "stop_reasons": Counter(), "errors": 0,
                "kinds_by_stratum": defaultdict(Counter), "cancel_message_kinds": Counter(),
                "no_change_on_change": 0, "change_replies": 0})
            k = kind_of(r, c)
            s = stratum(by_id[cid])
            m["replies"] += 1
            m["stop_reasons"][r.get("stop_reason")] += 1
            m["errors"] += bool(r.get("error"))
            if r.get("seconds") is not None:
                m["seconds"].append(r["seconds"])
            m["kinds_by_stratum"][s][k] += 1
            if s == "cancel" and mid.endswith("-m1"):
                m["cancel_message_kinds"][k] += 1
            if s in ("cut", "increase"):
                m["change_replies"] += 1
                m["no_change_on_change"] += k == "no_change"
    for model in out["models"].values():
        for m in model.values():
            secs = m.pop("seconds")
            m["seconds_median"] = round(statistics.median(secs), 1) if secs else None
            m["seconds_total"] = round(sum(secs), 1)
            m["kinds_by_stratum"] = {s: dict(v) for s, v in m["kinds_by_stratum"].items()}
            m["stop_reasons"] = dict(m["stop_reasons"])
            m["cancel_message_kinds"] = dict(m["cancel_message_kinds"])
    return out


def main(argv=None) -> None:
    global OUT, TRIAL_TOKEN, PER_CATEGORY
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--token", default=TRIAL_TOKEN)
    ap.add_argument("--per-category", type=int, default=PER_CATEGORY)
    ap.add_argument("--out", default=None, help="output folder (default results/e2_trial)")
    args = ap.parse_args(argv)
    TRIAL_TOKEN, PER_CATEGORY = args.token, args.per_category
    if args.out:
        OUT = (ROOT / args.out).resolve()
    cs = cases()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "PROVENANCE.md").write_text(
        "# E2 trial replies: AI-made, not study data\n\n"
        f"Every reply in `replies-*.jsonl` was made by a local language model (made_by: the "
        f"`model` and `nu_i` fields of each record, with the Ollama digest in "
        f"`runtime_metadata`) through `tools/e2_trial.py`, on notices drawn with the token "
        f"`{TRIAL_TOKEN}`. No person wrote or edited them. They are a pre-freeze trial "
        f"(protocol section 11) and must not be pooled with study replies.\n")
    write_ids(cs, args.models)
    if not args.summary_only:
        for model in args.models:
            for c in CONTRACTS:
                n = run(cs, E2OllamaBackend(contract=c), [model], 1, store(c), manifest(),
                        progress=lambda s: print(s, flush=True))
                print(f"{model} contract {c}: {n} new replies", flush=True)
            unload(model)
        write_ids(cs, args.models)
    s = summary(cs)
    (OUT / "summary.json").write_text(json.dumps(s, indent=1, sort_keys=True) + "\n")
    print(json.dumps(s, indent=1, sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
