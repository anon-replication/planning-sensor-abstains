"""Rerun e1v2's local models with the output schema shown to the model. NOT the original study.

    cd replication-package && uv run python tools/e1v2_rerun_schema.py check   # reproduction
    cd replication-package && uv run python tools/e1v2_rerun_schema.py run     # the rerun

Why: e1v2's requests never showed the model its output schema (Ollama's `format` only
constrains decoding) and no prompt named the kind "delta" (runs/2026-11-25-e2-diagnosis). This
rerun sends the same cases, models, temperature, repeats and seeds as e1v2, with one change:
`OllamaBackend(show_schema=True)`, which appends the schema to the system prompt. Replies go to
results/e1v2_schema/, apart from e1v2's stored replies, which are never touched.

`check` first replays one single-message test case from each of five categories per model
with the ORIGINAL request (show_schema=False) into results/e1v2_schema/reproduction/ and
compares each reply's text with the stored e1v2 reply byte for byte (pass: all but one
identical, and any mismatch keeps the reply kind; relaxed on 25 Nov, see the run's plan.md).
e1v2's records do not hold the model digests, so this is the only check that today's tags
serve the weights e1v2 used; the paired comparison is valid only if it passes. The replies
are AI-made (PROVENANCE.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

from dsoi.experiments.e1v2_notices import load
from dsoi.experiments.e1v2_run import OllamaBackend, load_replies, run

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/e1v2.yaml").read_text())
CASES = ROOT / "data/e1v2/cases.jsonl"
STORED = ROOT / "results/e1v2/replies.jsonl"
OUT = ROOT / "results/e1v2_schema"


def manifest(tag: str) -> str:
    code = (ROOT / "src/dsoi/layers/l1_ollama.py").read_bytes()
    return f"{tag}:" + hashlib.sha256(code).hexdigest()[:16]


def provenance() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "PROVENANCE.md").write_text(
        "# e1v2 rerun with the schema shown: AI-made, not the original study\n\n"
        "Every reply here was made by a local language model served by Ollama (the `model` "
        "and `nu_i` fields of each record) through `tools/e1v2_rerun_schema.py`, on e1v2's "
        "cases (`data/e1v2/cases.jsonl`) with e1v2's seeds. No person wrote or edited them. "
        "`replies.jsonl` shows the model its output schema (nu_i ends `@schema-shown`); "
        "`reproduction/` replays a few replies with e1v2's original request.\n")


def check_cases(cases):
    """The first single-message test case of each of the first five categories (by id)."""
    first: dict = {}
    for c in sorted(cases, key=lambda c: c.id):
        if c.split == "test" and len(c.messages) == 1:
            first.setdefault(c.id.rsplit("-", 1)[0], c)
    return [first[k] for k in sorted(first)[:5]]


def _kind(reply: dict):
    try:
        return json.loads(reply["text"])["kind"]
    except Exception:
        return None


def check(models) -> int:
    cases = check_cases(load(CASES))
    store = OUT / "reproduction" / "replies.jsonl"
    run(cases, OllamaBackend(CFG["temperature"]), models, 1, store, manifest("reproduction"),
        progress=lambda s: print(s, flush=True))
    stored, new = load_replies(STORED), load_replies(store)
    rows, same, kinds_kept = [], 0, True
    for key, r in sorted(new.items()):
        old = stored.get(key)
        ok = old is not None and old.get("text") == r.get("text")
        same_kind = old is not None and _kind(old) == _kind(r)
        same += ok
        kinds_kept &= ok or same_kind
        rows.append({"key": "|".join(map(str, key)), "identical": ok, "same_kind": same_kind})
    # Relaxed rule, approved by the authors on 25 Nov after the strict rule (all identical)
    # failed on one phi4 reply (same kind and reason, one op fewer): at least all but one
    # identical, and every mismatch keeps the reply kind.
    verdict = "PASS" if rows and same >= len(rows) - 1 and kinds_kept else "FAIL"
    rule = "identical >= compared - 1 and every mismatch keeps its kind"
    out = {"verdict": verdict, "rule": rule,
           "identical": same, "compared": len(rows), "rows": rows}
    (OUT / "reproduction" / "check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"reproduction {verdict}: {same} of {len(rows)} identical", flush=True)
    return 0 if verdict == "PASS" else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["check", "run"])
    ap.add_argument("--models", nargs="+", default=CFG["local_models"])
    args = ap.parse_args(argv)
    provenance()
    if args.command == "check":
        return check(args.models)
    n = run(load(CASES), OllamaBackend(CFG["temperature"], show_schema=True), args.models,
            CFG["repeats"], OUT / "replies.jsonl", manifest("rerun-schema"),
            progress=lambda s: print(s, flush=True), workers=1)
    print(f"requested {n} replies", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
