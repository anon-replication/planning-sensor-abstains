"""E2 amendment 1: three Claude models as added readers, through the Message Batches API.

    uv run python tools/e2_claude_reader.py plan   [--pilot]    worst case, no API call
    uv run python tools/e2_claude_reader.py check  [--pilot]    free API checks, nothing billed
    uv run python tools/e2_claude_reader.py pilot --cap 40 --yes
    uv run python tools/e2_claude_reader.py study --cap 40 --yes
    uv run python tools/e2_claude_reader.py status [--pilot]    completeness, no API call
    uv run python tools/e2_claude_reader.py analyse              the frozen analysis, no API call

Guards (as in an earlier study's run harness): nothing is billed without `--cap` and `--yes`, given
only after the person paying approves the run. A paid run first repeats the free checks (key,
model ids, counted input tokens of sample requests against the worst case the cap assumes),
then sends one real request per model (the canary, a few cents) and stops unless each ends
normally and parses. A request the API rejects stops the run and is not stored (it is not
billed); a failure on the service's side (expired, overloaded, server error) is retried, up
to three attempts, then stored as a failed call. `status` reports missing replies, stop
reasons, refusals, truncations, errors and retries.

Nothing frozen is edited. Each request carries exactly the text a local model receives
(`l1_ollama.build_request` with the contract's system prompt and the schema shown, as in
`e2_run.E2OllamaBackend`); the frozen parser and scorer read the replies, and the frozen
analysis (`e2_cli.analyse`) runs on the folder this tool writes. What differs from the local
readers, and is recorded in every reply and in the amendment:

- no temperature or seed: these models reject sampling settings, so each samples at its own
  default; the two repeats are two independent samples;
- thinking off where the model allows it (Haiku 5.5 `disabled`, Sonnet 5.5 `between_tools`);
  Opus 5.5 cannot turn it off and runs at the lowest effort; effort `low` for all three;
- decoding is constrained to the contract's output schema through structured outputs, as
  Ollama's `format` constrains the local models; the API does not take `maxLength`, so the
  300-character bound on `reason` is dropped from the constraint (it is still in the schema the
  model reads in its system prompt);
- `max_tokens` 1024 as the local `num_predict`, 2048 for Opus 5.5 (its thinking counts).

Runs proceed in rounds: a batch never holds a message whose snapshot depends on a reply still
in that batch (the second message of a two-message notice). A batch is submitted only if its
worst case (every request at the worst input and full `max_tokens`) fits in what is left of the
cap; the ledger records each batch before it is submitted, and a restart collects a submitted
batch's results instead of sending it again. Cost is counted from the usage the API reports.

`pilot` uses trial 4's practice notices (40 notices, 44 messages, one repeat) and writes
results/e2_claude_pilot, scored with tools/e2_trial_score.py. `study` uses the frozen study
notices and refuses unless the frozen files are unchanged apart from deviations recorded in
DEVIATIONS.md, the cases match CASES.json, and data/e2/AMENDMENT-1.json is committed, pushed,
and matches this file, the amended protocol and the settings; it writes results/e2_claude.

The API key is read from ANTHROPIC_API_KEY, or from replication-package/.env if that is unset;
it is never printed or stored. Replies are AI-made (PROVENANCE.md in the output folder).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dsoi.experiments import e2_freeze as fz  # noqa: E402
from dsoi.experiments.e1v2_run import load_replies, parse  # noqa: E402
from dsoi.experiments.e2_contracts import CONTRACTS  # noqa: E402
from dsoi.experiments.e2_notices import generate, load, seed_from_token  # noqa: E402
from dsoi.experiments.e2_world import messages, pipeline, sha, snapshot_text  # noqa: E402
from dsoi.layers import l1_ollama  # noqa: E402
from dsoi.layers.l5_gate import NominalGate  # noqa: E402

PILOT_TOKEN = "e2-trial-2026-11-25-d"          # trial 4's notices
PILOT_OUT = ROOT / "results" / "e2_claude_pilot"
STUDY_OUT = ROOT / "results" / "e2_claude"
AMENDMENT = fz.DATA / "AMENDMENT-1.json"

EFFORT = "low"
BATCH_DISCOUNT = 0.5
WORST_INPUT_TOKENS = 2200       # counted 26 Nov: up to 1,682 (prompt ~1,040 + ~640 for the
                                # structured-output constraint); margin for second messages
PRICES_SOURCE = ("USD per million tokens, standard rates before the batch discount, from "
                 "https://platform.claude.com/docs/en/about-claude/pricing (read 26 Nov 2026; "
                 "Haiku 5.5 at its rate for prompts up to 100,000 tokens)")
MODELS = {   # cheapest first, so a cap stops the dearest model
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "max_tokens": 1024,
                         "thinking": {"type": "disabled"}},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "max_tokens": 1024,
                          "thinking": {"type": "between_tools"}},
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "max_tokens": 2048,
                        "thinking": None},          # cannot be turned off; lowest effort
}
UNSUPPORTED = ("maxLength", "minLength", "minimum", "maximum", "exclusiveMinimum",
               "exclusiveMaximum", "multipleOf")


class BudgetExceeded(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def api_schema(fmt: dict) -> tuple[dict, list[str]]:
    """The output schema without the keywords structured outputs do not take, and their
    paths (so the record says what was dropped)."""
    out, dropped = copy.deepcopy(fmt), []

    def walk(node, path):
        if isinstance(node, dict):
            for k in UNSUPPORTED:
                if k in node:
                    dropped.append(f"{path}/{k}")
                    del node[k]
            for k, v in node.items():
                walk(v, f"{path}/{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}/{i}")
    walk(out, "")
    return out, dropped


def thinking_mode(model: str) -> str:
    t = MODELS[model]["thinking"]
    return t["type"] if t else "adaptive"


def nu_i(model: str, contract: str) -> str:
    return f"claude:{model}@effort-{EFFORT}@thinking-{thinking_mode(model)}@contract-{contract}"


def request(message, schema, snapshot: str, model: str, contract: str) -> tuple[dict, dict]:
    """Batch params with exactly the local readers' text, and the record of what was sent."""
    c = CONTRACTS[contract]
    req = l1_ollama.build_request(message, schema, model, snapshot, 0.0, 0, system=c.system,
                                  fmt=c.format(schema), show_schema=True)
    (sys_msg, user_msg) = req["messages"]
    constraint, dropped = api_schema(req["format"])
    spec = MODELS[model]
    params = {"model": model, "max_tokens": spec["max_tokens"], "system": sys_msg["content"],
              "messages": [{"role": "user", "content": user_msg["content"]}],
              "output_config": {"effort": EFFORT,
                                "format": {"type": "json_schema", "schema": constraint}}}
    if spec["thinking"]:
        params["thinking"] = dict(spec["thinking"])
    record = {"contract": contract, "request_messages": req["messages"],
              "sampling_options": {"max_tokens": spec["max_tokens"], "effort": EFFORT,
                                   "thinking": thinking_mode(model),
                                   "temperature": "model default (not accepted)",
                                   "seed": "not sent"},
              "constraint_dropped": dropped}
    return params, record


class _Stop(Exception):
    pass


class Collector:
    """L1 for planning a round (E2's pipeline): stored replies are replayed; the first message
    of a notice without one is recorded with the snapshot it will be given, and the notice
    stops there."""

    def __init__(self, model, contract, case, repeat, done, out):
        self.model, self.contract, self.case, self.repeat = model, contract, case, repeat
        self.done, self.out, self.p = done, out, None
        self.times = {m.message_id: t for m, t in messages(case)}

    def interpret(self, message, schema):
        key = (self.model, self.case.id, self.repeat, message.message_id)
        if key in self.done:
            return parse(self.done[key], nu_i(self.model, self.contract), message, schema)
        self.out.append({"model": self.model, "contract": self.contract, "case": self.case,
                         "repeat": self.repeat, "message": message, "schema": schema,
                         "snapshot": snapshot_text(self.p, self.times[message.message_id])})
        raise _Stop


def pending(cases, model: str, contract: str, repeats: int, done: dict) -> list[dict]:
    out: list[dict] = []
    for case in cases:
        for repeat in range(1, repeats + 1):
            col = Collector(model, contract, case, repeat, done, out)
            _, p = pipeline(case, NominalGate(), col, nu_i(model, contract))
            col.p = p
            try:
                for message, t in messages(case):
                    p.ingest_message(message, t)
            except _Stop:
                pass
    return out


def cost(model: str, usage: dict) -> float:
    p = MODELS[model]
    usd = ((usage.get("input_tokens") or 0) * p["input"]
           + (usage.get("cache_creation_input_tokens") or 0) * p["input"] * 1.25
           + (usage.get("cache_read_input_tokens") or 0) * p["input"] * 0.1
           + (usage.get("output_tokens") or 0) * p["output"]) / 1e6
    return usd * BATCH_DISCOUNT


def worst_case(model: str, n: int) -> float:
    return n * cost(model, {"input_tokens": WORST_INPUT_TOKENS,
                            "output_tokens": MODELS[model]["max_tokens"]})


def custom_id(model: str, contract: str, message_id: str, repeat: int) -> str:
    short = model.replace("claude-", "").split("-")[0]
    return f"{short}-{contract}-{message_id}-r{repeat}"


def store_path(out: Path, contract: str) -> Path:
    return out / f"replies-{contract}.jsonl"


# A failed request is retried only when the failure is the service's (no model output, not
# billed); a request the API rejects is a setup error: nothing is stored and the run stops.
RETRYABLE = {"expired", "canceled", "api_error", "overloaded_error", "rate_limit_error",
             "timeout_error"}
MAX_ATTEMPTS = 3


class SetupError(RuntimeError):
    pass


def failure_type(result) -> str | None:
    """None for a success; else the result type, or the API error type of an errored one."""
    r = result.result
    if r.type == "succeeded":
        return None
    if r.type != "errored":
        return r.type
    err = getattr(r, "error", None)
    inner = getattr(err, "error", err)
    return getattr(inner, "type", None) or "errored"


def _record(item, result, batch_id, submitted_at, ended_at, manifest, attempts=1) -> dict:
    model, contract, message = item["model"], item["contract"], item["message"]
    _, sent = request(message, item["schema"], item["snapshot"], model, contract)
    kind = failure_type(result)
    if kind is None:
        msg = result.result.message
        usage = msg.usage.to_dict()
        details = getattr(msg, "stop_details", None)
        reply = {"text": next((b.text for b in msg.content if b.type == "text"), None),
                 "stop_reason": msg.stop_reason, "served_model": msg.model,
                 "refusal_category": getattr(details, "category", None),
                 "usage": usage, "cost_usd": cost(model, usage)}
    else:
        reply = {"text": None, "stop_reason": f"error:{kind}",
                 "error": f"batch result {kind} after {attempts} attempts", "usage": {},
                 "cost_usd": 0.0}
    return {"backend": "claude-batch", "model": model, "nu_i": nu_i(model, contract),
            "case_id": item["case"].id, "repeat": item["repeat"],
            "message_id": message.message_id, "seed": None,
            "snapshot_sha": sha(item["snapshot"]), "manifest": manifest, "batch_id": batch_id,
            "queried_at": submitted_at, "batch_ended_at": ended_at, "attempts": attempts,
            "made_by": model, "sdk": _sdk_version(), **sent, **reply}


def _sdk_version() -> str | None:
    try:
        import anthropic
        return anthropic.__version__
    except ImportError:
        return None


def run_host() -> dict:
    """Where and from which code a run started (checklist item 23): commit, uncommitted changes
    under src/ and tools/, machine, OS, Python and SDK."""
    import platform

    def git(*a):
        r = subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    return {"at": _now(), "commit": git("rev-parse", "HEAD"),
            "uncommitted": git("status", "--porcelain", "--", "src", "tools") or "",
            "machine": platform.machine(), "os": platform.platform(),
            "python": platform.python_version(), "sdk": _sdk_version()}


def _write_ledger(path: Path, ledger: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ledger, indent=1) + "\n")
    tmp.replace(path)


def load_ledger(out: Path, cap: float) -> dict:
    path = out / "ledger.json"
    ledger = (json.loads(path.read_text()) if path.exists()
              else {"spent_usd": 0.0, "prices": PRICES_SOURCE, "batches": [], "canary": [],
                    "attempts": {}, "setup_errors": []})
    for k, v in (("canary", []), ("attempts", {}), ("setup_errors", [])):
        ledger.setdefault(k, v)
    ledger["cap_usd"] = cap
    # what is stored was billed: a crash between storing replies and writing the ledger must
    # not let that spend drop out of the cap
    ledger["spent_usd"] = max(ledger["spent_usd"], stored_spend(out, ledger))
    return ledger


def stored_spend(out: Path, ledger: dict) -> float:
    """Cost of every stored reply plus every canary, from the reported usage."""
    total = sum(c.get("cost_usd", 0.0) for c in ledger.get("canary", []))
    for c in ("A", "B"):
        path = store_path(out, c)
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    try:
                        total += json.loads(line).get("cost_usd", 0.0)
                    except json.JSONDecodeError:
                        pass                       # a half-written line: check_store refuses it
    return total


def _no_retry(client):
    """The client without automatic retries, for the one call that is not safe to repeat."""
    return client.with_options(max_retries=0) if hasattr(client, "with_options") else client


def reconcile(entry: dict, client, known: set, progress=print) -> None:
    """A batch whose submission ended without an answer: adopt it if the account's batch list
    holds exactly one batch created after `submitted_at` with the same number of requests;
    otherwise stop and ask the person to check the Console."""
    since = datetime.fromisoformat(entry["submitted_at"])
    if (datetime.now(UTC) - since).total_seconds() < 300:
        raise SystemExit("a batch submission ended without an answer less than 5 minutes ago; "
                         "run again after that, so the account's batch list is complete")
    found = []
    for b in client.messages.batches.list(limit=100):
        created = b.created_at if b.created_at.tzinfo else b.created_at.replace(tzinfo=UTC)
        if created < since:
            break                                   # listed newest first
        counts = b.request_counts
        n = (counts.processing + counts.succeeded + counts.errored + counts.canceled
             + counts.expired)
        if n == entry["requests"] and b.id not in known:
            found.append(b.id)
    if len(found) == 1:
        entry.update({"id": found[0], "status": "submitted", "reconciled": True})
        progress(f"batch {found[0]} found in the account's batch list and adopted")
    elif not found:
        entry["status"] = "not created: absent from the batch list"
        progress(f"no batch from {entry['submitted_at']} in the account's batch list")
    else:
        raise SystemExit(f"{len(found)} batches could be the one submitted at "
                         f"{entry['submitted_at']} ({found}); check the Console's batch list "
                         "and cancel the extra one before running again")


def spent_elsewhere(out: Path) -> float:
    """Spend recorded in the other output folder (pilot or study): one cap covers both."""
    other = STUDY_OUT if out.resolve() == PILOT_OUT.resolve() else PILOT_OUT
    path = other / "ledger.json"
    ledger = json.loads(path.read_text()) if path.exists() else {"spent_usd": 0.0}
    return max(ledger["spent_usd"], stored_spend(other, ledger))


def run(cases, models, contracts, repeats: int, out: Path, manifest: str, cap: float, client,
        poll_seconds: float = 30.0, progress=print, sleep=time.sleep,
        other: float = 0.0) -> float:
    """Rounds of batches per model (both contracts in one batch); returns the total spent."""
    out.mkdir(parents=True, exist_ok=True)
    ledger_path = out / "ledger.json"
    ledger = load_ledger(out, cap)
    ledger.setdefault("runs", []).append(run_host())
    _write_ledger(ledger_path, ledger)
    done = {c: load_replies(store_path(out, c)) for c in contracts}

    def collect(entry, by_id):
        polls = 0
        while client.messages.batches.retrieve(entry["id"]).processing_status != "ended":
            polls += 1
            if polls % 20 == 0:
                progress(f"batch {entry['id']} still processing ({polls} checks)")
            sleep(poll_seconds)
        ended, setup = _now(), []
        for result in client.messages.batches.results(entry["id"]):
            item = by_id.get(result.custom_id)
            if item is None:
                continue
            key = (item["model"], item["case"].id, item["repeat"], item["message"].message_id)
            if key in done[item["contract"]]:
                continue
            kind = failure_type(result)
            n = ledger["attempts"].get(result.custom_id, 0) + 1
            ledger["attempts"][result.custom_id] = n
            if kind is not None and kind not in RETRYABLE:
                setup.append(f"{result.custom_id}: {kind}")
                continue
            if kind is not None and n < MAX_ATTEMPTS:
                continue                              # retried in the next round
            rec = _record(item, result, entry["id"], entry["submitted_at"], ended, manifest, n)
            with open(store_path(out, item["contract"]), "a") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
            done[item["contract"]][key] = rec
            entry["cost_usd"] = entry.get("cost_usd", 0.0) + rec["cost_usd"]
            ledger["spent_usd"] += rec["cost_usd"]
        entry["status"] = "stored"
        entry["ended_at"] = ended
        if setup:
            ledger["setup_errors"].append({"batch": entry["id"], "requests": setup[:20],
                                           "count": len(setup)})
        _write_ledger(ledger_path, ledger)
        progress(f"batch {entry['id']} stored, ${entry.get('cost_usd', 0.0):.4f}; "
                 f"${ledger['spent_usd']:.4f} spent of ${cap:.2f}")
        if setup:
            raise SetupError(f"{len(setup)} requests rejected by the API (not billed, not "
                             f"stored), e.g. {setup[0]}; fix the setup before running again")

    def items_for(model):
        items = [it for c in contracts for it in pending(cases, model, c, repeats, done[c])]
        return {custom_id(it["model"], it["contract"], it["message"].message_id,
                          it["repeat"]): it for it in items}

    for entry in [e for e in ledger["batches"] if e.get("status") == "submitting"]:
        reconcile(entry, client, {e.get("id") for e in ledger["batches"]}, progress)
        _write_ledger(ledger_path, ledger)
    for model in models:
        # a batch submitted before a stop: collect it, never send it again
        for entry in ledger["batches"]:
            if entry["model"] == model and entry.get("status") == "submitted":
                collect(entry, items_for(model))
        while by_id := items_for(model):
            worst = worst_case(model, len(by_id))
            if other + ledger["spent_usd"] + worst > cap:
                raise BudgetExceeded(f"{model}: {len(by_id)} requests could cost up to "
                                     f"${worst:.2f}; "
                                     f"${cap - other - ledger['spent_usd']:.2f} left")
            reqs = [{"custom_id": cid, "params": request(it["message"], it["schema"],
                                                         it["snapshot"], model,
                                                         it["contract"])[0]}
                    for cid, it in by_id.items()]
            entry = {"model": model, "requests": len(reqs), "worst_case_usd": round(worst, 4),
                     "cost_usd": 0.0, "status": "submitting", "submitted_at": _now()}
            ledger["batches"].append(entry)
            _write_ledger(ledger_path, ledger)
            try:
                batch = _no_retry(client).messages.batches.create(requests=reqs)
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                if status is not None and 400 <= status < 500:     # refused: no batch exists
                    entry["status"] = f"not created: {type(exc).__name__} {status}"
                    _write_ledger(ledger_path, ledger)
                raise                       # otherwise unknown: reconciled on the next start
            entry.update({"id": batch.id, "status": "submitted"})
            _write_ledger(ledger_path, ledger)
            progress(f"{model}: batch {batch.id} with {len(reqs)} requests submitted "
                     f"(worst case ${worst:.2f})")
            collect(entry, by_id)
    return ledger["spent_usd"]


# -- checks before spending ----------------------------------------------------------------

def sample_requests(cases, model: str, contracts, k: int = 12) -> list[dict]:
    """First-message requests with the longest prompts, plus the first notice of each kind."""
    items = [it for c in contracts for it in pending(cases, model, c, 1, {})]
    longest = sorted(items, key=lambda it: -len(request(it["message"], it["schema"],
                                                        it["snapshot"], model,
                                                        it["contract"])[0]["system"]
                                                + it["message"].text))[:k]
    seen, first = set(), []
    for it in items:
        kind = it["case"].id.rsplit("-", 1)[0]
        if kind not in seen:
            seen.add(kind)
            first.append(it)
    return list({id(it): it for it in longest + first}.values())


def check(cases, models, contracts, client, progress=print) -> dict:
    """Free: the key works, each model exists, and the counted input tokens of sample requests
    (exact params) stay under the worst case the cap assumes."""
    out = {}
    for model in models:
        info = client.models.retrieve(model)
        counts = []
        for it in sample_requests(cases, model, contracts):
            params, _ = request(it["message"], it["schema"], it["snapshot"], model,
                                it["contract"])
            params = {k: v for k, v in params.items() if k != "max_tokens"}
            counts.append(client.messages.count_tokens(**params).input_tokens)
        out[model] = {"id": getattr(info, "id", model), "sampled": len(counts),
                      "max_input_tokens": max(counts), "mean_input_tokens":
                      round(sum(counts) / len(counts), 1)}
        progress(f"{model}: available; input tokens on {len(counts)} sample requests "
                 f"mean {out[model]['mean_input_tokens']}, max {max(counts)}")
        if max(counts) * 1.15 > WORST_INPUT_TOKENS:
            raise SetupError(f"{model}: a request counts {max(counts)} input tokens; raise "
                             f"WORST_INPUT_TOKENS above {WORST_INPUT_TOKENS} first")
    return out


def canary(cases, models, out: Path, cap: float, client, progress=print,
           other: float = 0.0) -> float:
    """Costs a few cents: one real request per model (contract B, the first notice), checked to
    end normally and parse; recorded in the ledger, not stored as a reply."""
    from dsoi.experiments.e2_contracts import kind_of
    out.mkdir(parents=True, exist_ok=True)
    ledger = load_ledger(out, cap)
    for model in models:
        if any(c["model"] == model and c["ok"] for c in ledger["canary"]):
            continue
        worst = worst_case(model, 1) / BATCH_DISCOUNT
        if other + ledger["spent_usd"] + worst > cap:
            raise BudgetExceeded(f"{model}: the canary could cost ${worst:.2f}")
        it = pending(cases, model, "B", 1, {})[0]
        params, _ = request(it["message"], it["schema"], it["snapshot"], model, "B")
        msg = client.messages.create(**params)
        usage = msg.usage.to_dict()
        usd = cost(model, usage) / BATCH_DISCOUNT          # not a batch: full price
        text = next((b.text for b in msg.content if b.type == "text"), None)
        kind = kind_of({"text": text, "stop_reason": msg.stop_reason}, "B")
        ok = msg.stop_reason == "end_turn" and kind != "invalid"
        ledger["canary"].append({"model": model, "served_model": msg.model, "ok": ok,
                                 "stop_reason": msg.stop_reason, "kind": kind, "usage": usage,
                                 "cost_usd": usd, "case_id": it["case"].id, "at": _now()})
        ledger["spent_usd"] += usd
        _write_ledger(out / "ledger.json", ledger)
        progress(f"{model}: canary {msg.stop_reason}, reply kind {kind}, "
                 f"{usage.get('input_tokens')} in / {usage.get('output_tokens')} out, ${usd:.4f}")
        if not ok:
            raise SetupError(f"{model}: the canary did not end normally or did not parse")
    return ledger["spent_usd"]


def status(cases, models, contracts, repeats: int, out: Path) -> dict:
    """Completeness and quality of the stored replies; no API call."""
    from collections import Counter

    from dsoi.experiments.e2_contracts import kind_of
    planned = sum(len(list(messages(c))) for c in cases) * repeats
    res = {}
    for c in contracts:
        replies = load_replies(store_path(out, c)) if store_path(out, c).exists() else {}
        for m in models:
            rs = [r for (model, *_), r in replies.items() if model == m]
            if not rs:
                continue
            outs = [r.get("usage", {}).get("output_tokens") or 0 for r in rs]
            res[f"{m}/{c}"] = {
                "stored": len(rs), "planned": planned, "missing": planned - len(rs),
                "stop_reasons": dict(Counter(r["stop_reason"] for r in rs)),
                "kinds": dict(Counter(kind_of(r, c) for r in rs)),
                "refusals": sum(r["stop_reason"] == "refusal" for r in rs),
                "truncated": sum(r["stop_reason"] == "max_tokens" for r in rs),
                "errors": sum(bool(r.get("error")) for r in rs),
                "retried": sum((r.get("attempts") or 1) > 1 for r in rs),
                "mean_output_tokens": round(sum(outs) / len(outs), 1),
                "max_output_tokens": max(outs),
                "cost_usd": round(sum(r.get("cost_usd", 0.0) for r in rs), 4)}
    return res


def provenance(out: Path, notices: str) -> None:
    (out / "PROVENANCE.md").write_text(
        "# Claude replies: AI-made\n\n`replies-A.jsonl` and `replies-B.jsonl` hold replies of "
        f"Anthropic's Claude models ({', '.join(MODELS)}) through the Message Batches API, to "
        f"{notices}, sent by `tools/e2_claude_reader.py`. Each record names the model the API "
        "returned (`served_model`, `made_by`), the request sent, the settings and the batch. "
        "No person wrote or edited them. Cost per reply is computed from the usage the API "
        f"reported ({PRICES_SOURCE}).\n")


def _committed(path: Path) -> bool:
    out = subprocess.run(["git", "status", "--porcelain", "--", str(path)], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], cwd=ROOT,
                             capture_output=True, text=True).returncode == 0
    return tracked and not out.strip()


def check_amendment(path: Path = AMENDMENT, tool: Path = Path(__file__),
                    protocol: Path = fz.DATA / "PROTOCOL.md", remote: bool = True) -> dict:
    """AMENDMENT-1.json must be committed and pushed, and match this file, the amended
    protocol and the settings in MODELS and EFFORT."""
    if not path.exists() or not _committed(path):
        raise SystemExit("data/e2/AMENDMENT-1.json must be written and committed before the "
                         "study run")
    rec = json.loads(path.read_text())
    rel = str(tool.resolve().relative_to(ROOT))
    if rec.get("files", {}).get(rel) != fz.sha256(tool):
        raise SystemExit(f"{rel} differs from the SHA-256 in AMENDMENT-1.json")
    if not _committed(tool):
        raise SystemExit(f"{rel} has uncommitted changes")
    if rec.get("protocol_sha256_amended") != fz.sha256(protocol):
        raise SystemExit("PROTOCOL.md differs from the amended SHA-256 in AMENDMENT-1.json")
    st = rec.get("settings", {})
    if (rec.get("models") != list(MODELS) or st.get("effort") != EFFORT
            or st.get("max_tokens") != {m: v["max_tokens"] for m, v in MODELS.items()}
            or set(st.get("thinking", {})) != set(MODELS)
            or any(not st["thinking"][m].startswith(thinking_mode(m)) for m in MODELS)):
        raise SystemExit("the models or settings differ from AMENDMENT-1.json")
    if remote:
        commit = subprocess.run(["git", "log", "-1", "--format=%H", "--", str(path)], cwd=ROOT,
                                capture_output=True, text=True, check=True).stdout.strip()
        if not commit or not fz.on_remote(commit, cwd=ROOT):
            raise SystemExit("push the amendment commit to the private remote before the "
                             "study run")
    return rec


class RunLock:
    """One run per output folder: a second process would submit the same round again."""

    def __init__(self, out: Path):
        self.path = out / ".run.lock"

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            try:
                pid = int(self.path.read_text().strip())
                os.kill(pid, 0)
            except (ValueError, ProcessLookupError):
                self.path.unlink()             # left by a run that no longer exists
            else:
                raise SystemExit(f"another run (process {pid}) is using {self.path.parent}")
        fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return self

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)


def _client():
    """The key from ANTHROPIC_API_KEY, else from replication-package/.env; never printed."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        env = ROOT / ".env"
        if env.exists():
            for line in env.read_text().splitlines():
                k, _, v = line.partition("=")
                if k.strip() == "ANTHROPIC_API_KEY" and v.strip():
                    os.environ["ANTHROPIC_API_KEY"] = v.strip().strip("'\"")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("no ANTHROPIC_API_KEY in the environment or replication-package/.env; "
                         "nothing was sent")
    for var in ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"):
        if os.environ.get(var):
            raise SystemExit(f"unset {var}: the run bills the API key in .env only")
    import anthropic
    return anthropic.Anthropic(max_retries=4)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "check", "status"):
        p = sub.add_parser(name)
        p.add_argument("--pilot", action="store_true")
        p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    a = sub.add_parser("analyse", help="the frozen e2_cli.analyse on results/e2_claude")
    a.add_argument("--draws", type=int, default=2000)
    for name in ("pilot", "study"):
        r = sub.add_parser(name)
        r.add_argument("--cap", type=float, required=True, help="hard cap in USD")
        r.add_argument("--yes", action="store_true",
                       help="only after the person paying has approved this run and its cap")
        r.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    args = ap.parse_args(argv)

    f = fz.frozen(strict=True)
    pilot = args.cmd == "pilot" or (args.cmd in ("plan", "check", "status") and args.pilot)
    token = None
    if pilot:
        cases, repeats, out = generate(0, 2, seed_from_token(PILOT_TOKEN)), 1, PILOT_OUT
        notices = f"trial 4's practice notices (seed token {PILOT_TOKEN})"
    else:
        token = fz.check_cases(git_token=f["seed_token"])["seed_token"]
        cases, repeats, out = load(fz.DATA / "cases.jsonl"), f["repeats"], STUDY_OUT
        notices = f"the study notices of data/e2/cases.jsonl (seed token {token})"
    contracts, models = f["contracts"], getattr(args, "models", list(MODELS))

    if args.cmd == "analyse":          # extra analysis (amendment 1): the frozen code, no calls
        from dsoi.experiments.e2_cli import analyse
        res = analyse(cases, out, args.draws, token, repeats=repeats)
        res.update({"amendment": 1, "role": "extra analysis, not part of H1 or H2",
                    "protocol_sha256": f["protocol_sha256"], "seed_token": token,
                    "changed_since_freeze": f["changed_since_freeze"],
                    "recorded_deviations": f["recorded_deviations"],
                    "status": status(cases, list(MODELS), contracts, repeats, out)})
        (out / "analysis.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
        for k, v in res["readers"].items():
            print(k, "H1", v["H1"]["supported"], "of", v["H1"]["settings"],
                  "| H2", v["H2"]["rule_below_keep"], "of", v["H2"]["linear_settings"])
        return 0

    if args.cmd == "plan":
        total = 0.0
        for m in models:
            n = sum(len(list(messages(c))) for c in cases) * repeats * len(contracts)
            w = worst_case(m, n)
            total += w
            print(f"{m}: {n} requests, worst case ${w:.2f}")
        print(f"all: worst case ${total:.2f} ({PRICES_SOURCE})")
        return 0
    if args.cmd == "status":
        print(json.dumps(status(cases, models, contracts, repeats, out), indent=1))
        return 0
    if args.cmd in ("pilot", "study") and not args.yes:
        raise SystemExit("Nothing was sent. Pass --yes only after the person paying has "
                         "approved this run and its cap.")
    client = _client()
    if args.cmd == "check":
        try:
            res = check(cases, models, contracts, client)
        except SetupError as exc:
            print(f"check failed: {exc}", flush=True)
            return 2
        out.mkdir(parents=True, exist_ok=True)
        (out / "check.json").write_text(
            json.dumps({"at": _now(), "sdk": _sdk_version(), "models": res}, indent=1) + "\n")
        print("check passed: nothing was spent", flush=True)
        return 0
    if args.cmd == "study":
        check_amendment()
    provenance(out, notices)
    for c in contracts:
        if store_path(out, c).exists():
            from dsoi.experiments.e2_cli import check_store
            check_store(store_path(out, c))
    try:
        with RunLock(out):
            check(cases, models, contracts, client)
            other = spent_elsewhere(out)
            canary(cases, models, out, args.cap, client, other=other)
            spent = run(cases, models, contracts, repeats, out, f["protocol_sha256"], args.cap,
                        client, progress=lambda s: print(s, flush=True), other=other)
    except (BudgetExceeded, SetupError) as exc:
        print(f"stopped: {exc}", flush=True)
        return 2
    print(f"done: ${spent:.4f} spent here, ${spent + other:.4f} with the "
          f"{'study' if pilot else 'pilot'}, of a ${args.cap:.2f} cap", flush=True)
    print(json.dumps(status(cases, models, contracts, repeats, out), indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
