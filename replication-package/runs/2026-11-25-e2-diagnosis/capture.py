"""Capture the exact requests E2OllamaBackend.send would build, without calling a model.
Diagnosis only (AI-made). Usage: uv run python runs/2026-11-25-e2-diagnosis/capture.py TOKEN OUT.jsonl"""
import json, sys
from dsoi.experiments.e1v2_run import Recorder, seed_for
from dsoi.experiments.e2_contracts import CONTRACTS
from dsoi.experiments.e2_notices import generate, seed_from_token, stratum
from dsoi.experiments.e2_world import messages, pipeline
from dsoi.layers import l1_ollama
from dsoi.layers.l5_gate import NominalGate


class Capture:
    name = "capture"
    def __init__(self, contract, sink, replies=None):
        self.contract, self.sink, self.replies = contract, sink, replies or {}
    def nu_i(self, model): return f"capture@{self.contract}"
    def send(self, message, schema, snapshot, model, seed, case):
        c = CONTRACTS[self.contract]
        req = l1_ollama.build_request(message, schema, model, snapshot, 0.7, seed, system=c.system)
        req["format"] = c.format(schema)
        self.sink.append({"contract": self.contract, "case_id": case.id, "category": case.category,
                          "stratum": stratum(case), "message_id": message.message_id,
                          "seed": seed, "truth": {k: {str(w): v for w, v in d.items()} for k, d in case.truth.items()},
                          "expect": case.expect, "request": req, "snapshot": snapshot})
        # replay the stored reply if given so the second message sees the trial's state
        r = self.replies.get((case.id, message.message_id))
        if r: return {k: r[k] for k in ("text", "stop_reason")}
        return {"text": json.dumps({"kind": "abstain", "reason": "capture", "ops": []}), "stop_reason": "stop"}


def main(token, out, model="llama3.1:8b"):
    cases = generate(0, 1, seed_from_token(token))
    rows = []
    for contract in ("A", "B"):
        be = Capture(contract, rows)
        for case in cases:
            rec = Recorder(be, model, case, 1, "/dev/null", "capture", {})
            rec.store = "/dev/null"
            _, p = pipeline(case, NominalGate(), rec, be.nu_i(model))
            rec.p = p
            for m, t in messages(case):
                p.ingest_message(m, t)
    with open(out, "w") as fh:
        for r in rows: fh.write(json.dumps(r) + "\n")
    print(len(rows), "requests captured")

if __name__ == "__main__":
    main(*sys.argv[1:])
