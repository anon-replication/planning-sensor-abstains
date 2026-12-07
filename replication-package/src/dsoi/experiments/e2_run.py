"""E2 (ICAPS-27 study) runner: every case's messages to each local model, under one output
contract, with the raw replies and the full prompt stored. DRAFT, not frozen.

The run loop is e1v2's (`e1v2_run`): before each message L1 receives the snapshot of the
state committed so far; each reply is stored raw with the snapshot's hash, the sampling seed
and the hash of the frozen protocol (manifest); a stored reply is never requested again. Two
things differ: the case pipeline is E2's (`e2_world`, demand 1,200), and the backend sends the
contract's system prompt and output schema (`e2_contracts`). The contract is part of nu_i, so
replies under A and B can never be mixed in one store.

Backends: `E2OllamaBackend` (local models, no cost) and `E2MockBackend` (dry runs and tests).
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from dsoi.experiments.e1v2_run import OllamaBackend, Recorder, load_replies
from dsoi.experiments.e2_contracts import CONTRACTS
from dsoi.experiments.e2_notices import Case
from dsoi.experiments.e2_world import messages, pipeline
from dsoi.layers import l1_ollama
from dsoi.layers.l5_gate import NominalGate

CAPACITY_DOMAIN = (0.0, 1500.0)   # declared domain of a weekly capacity value in E2


def _now() -> str:
    """UTC time of a query, stored with every reply (ICAPS-27 asks for query dates)."""
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class E2OllamaBackend(OllamaBackend):
    contract: str = "A"
    # E2 shows the model its contract's output schema (decided 25 Nov 2026 after the
    # diagnosis); the two pre-freeze trials ran without it (commits 9a0017c, fb98808).
    show_schema: bool = True

    def nu_i(self, model: str) -> str:
        return f"{super().nu_i(model)}@contract-{self.contract}"

    def send(self, message, schema, snapshot, model, seed, case) -> dict:
        c = CONTRACTS[self.contract]
        req = l1_ollama.build_request(message, schema, model, snapshot, self.temperature, seed,
                                      system=c.system, fmt=c.format(schema),
                                      show_schema=self.show_schema)
        pinned = self.metadata[model]
        # the full prompt and settings are stored with every reply, failed calls included
        # (protocol v2, section 4); a failed call is stored, not retried (section 11)
        record = {"runtime_metadata": pinned, "sampling_options": req["options"],
                  "contract": self.contract, "queried_at": _now(),
                  "request_messages": req["messages"]}
        self._check_digest(model, pinned, "before the call")
        try:
            reply = l1_ollama.call(req, self.url)
        except Exception as exc:
            if _server_gone(exc):
                raise RunStop(f"Ollama server unreachable: {exc}") from exc
            return {"text": None, "stop_reason": f"error:{type(exc).__name__}",
                    "error": str(exc), **record}
        self._check_digest(model, pinned, "during inference")
        return {**reply, **record}

    def _check_digest(self, model, pinned, when) -> None:
        try:
            digest = l1_ollama.model_metadata(model, self.url)["model_digest"]
        except Exception as exc:
            if _server_gone(exc):
                raise RunStop(f"Ollama server unreachable: {exc}") from exc
            raise RunStop(f"{model}: model metadata unreadable {when}: {exc}") from exc
        if digest != pinned["model_digest"]:
            raise RunStop(f"{model}: model digest changed {when}")


class RunStop(BaseException):
    """Stops the run instead of storing a reply: the server is gone or the model changed.
    A BaseException, so e1v2's Recorder (which stores any Exception as a failed call, and whose
    file belongs to the frozen e1v2 study) lets it through."""


def _server_gone(exc: Exception) -> bool:
    """A refused or reset connection (the server is not there). A timeout or an HTTP error is
    a failed call and is stored."""
    reason = getattr(exc, "reason", exc)
    return isinstance(exc, ConnectionError) or isinstance(reason, ConnectionError)


def unload(model: str, url: str = l1_ollama.OLLAMA_URL) -> None:
    """Ask the Ollama server to drop a model from memory (keep_alive 0), so only one model is
    loaded at a time. A failure is printed and does not stop the run."""
    import urllib.request
    base = url.rsplit("/api/", 1)[0]                   # OLLAMA_URL is .../api/chat
    req = urllib.request.Request(f"{base}/api/generate",
                                 json.dumps({"model": model, "keep_alive": 0}).encode(),
                                 {"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=60).read()
    except Exception as exc:
        print(f"unload {model}: {exc}", flush=True)


@dataclass
class E2MockBackend:
    """A stand-in reader that cheats by construction: it reads the case's truth and adds a
    point error, an interval, and abstains with probability `abstain` on change notices and
    always on vague ones. On a no-change notice it abstains under contract A and answers
    "no_change" under B, except with probability `false_change`, when it asserts the nominal
    value as a delta. For dry runs and tests only."""

    contract: str = "A"
    point_sd: float = 30.0
    half_width: float = 50.0
    abstain: float = 0.2
    false_change: float = 0.1
    name: str = "mock"

    def nu_i(self, model: str) -> str:
        return f"mock:{model}@contract-{self.contract}"

    def send(self, message, schema, snapshot, model, seed, case) -> dict:
        rng = np.random.default_rng(seed + int(message.message_id[-1]))
        out = {"stop_reason": "end_turn", "served_model": model, "contract": self.contract,
               "queried_at": _now()}
        if case.expect == "abstain" or (case.expect == "change" and rng.random() < self.abstain):
            return {**out, "text": json.dumps({"kind": "abstain", "reason": "mock", "ops": []})}
        if case.expect == "no_change":
            if self.contract == "B" and rng.random() >= self.false_change:
                return {**out, "text": json.dumps({"kind": "no_change", "reason": "mock",
                                                   "ops": []})}
            if self.contract == "A":
                return {**out, "text": json.dumps({"kind": "abstain", "reason": "mock",
                                                   "ops": []})}
            truth = {"plant:X": {41: 1000.0}}
        else:
            truth = case.truth
        lo_d, hi_d = CAPACITY_DOMAIN
        ops = []
        for entity, weeks in truth.items():
            ws = sorted(weeks)
            value = float(np.clip(weeks[ws[0]] + rng.normal(0, self.point_sd), lo_d, hi_d))
            ops.append({"op": "supersede", "subject": entity, "predicate": "capacity",
                        "value": value, "lo": max(lo_d, value - self.half_width),
                        "hi": min(hi_d, value + self.half_width), "unit": "units/week",
                        "valid_from": ws[0], "valid_to": ws[-1] + 1,
                        "span_text": message.text[: min(len(message.text), 20)]})
        return {**out, "text": json.dumps({"kind": "delta", "reason": "mock", "ops": ops})}


def _one(backend, model, case, repeats, store, manifest, done) -> None:
    for repeat in range(1, repeats + 1):
        rec = Recorder(backend, model, case, repeat, store, manifest, done)
        _, p = pipeline(case, NominalGate(), rec, backend.nu_i(model))
        rec.p = p
        for message, t in messages(case):        # a case's messages stay in order
            p.ingest_message(message, t)


def run(cases: list[Case], backend, models: list[str], repeats: int, store: Path,
        manifest: str, progress=None, workers: int = 1) -> int:
    """Request every missing reply under the backend's contract; return how many were
    requested. One store holds one contract: a stored reply under another contract or other
    weights stops the run."""
    store.parent.mkdir(parents=True, exist_ok=True)
    done = load_replies(store)
    if isinstance(backend, E2OllamaBackend):
        backend.prepare(models)
    for (model, *_), reply in done.items():
        if model in models and reply["nu_i"] != backend.nu_i(model):
            raise ValueError(f"{model}: stored replies use another contract or other weights; "
                             "start a new result store rather than mixing runs")
    before = len(done)
    for model in models:
        if workers <= 1:            # the study's setting: one case at a time, a stop is exact
            for k, c in enumerate(cases):
                _one(backend, model, c, repeats, store, manifest, done)
                if progress:
                    progress(f"{model} contract {backend.contract}: {k + 1}/{len(cases)} cases")
            continue
        pool = ThreadPoolExecutor(workers)
        try:
            futures = [pool.submit(_one, backend, model, c, repeats, store, manifest, done)
                       for c in cases]
            for k, f in enumerate(futures):
                f.result()
                if progress:
                    progress(f"{model} contract {backend.contract}: {k + 1}/{len(cases)} cases")
        except BaseException:
            # a stop (RunStop) or a crash: drop the queued cases instead of running them
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        pool.shutdown(wait=True)
    return len(done) - before
