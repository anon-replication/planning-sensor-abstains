"""E2 (ICAPS-27 study) output contracts for the reader. DRAFT, not frozen.

Contract A is the e1v2 contract unchanged: `kind` is "delta" or "abstain", with e1v2's system
prompt. Under it a reader has no way to report "no change" as such: the parser turns a delta
without operations into an abstention ("empty delta", `l1_interpreter.parse_output`). It can
only re-assert the recorded value as a delta, which the prompt does not suggest and which needs
a supporting span in the message (a notice that never mentions capacity has none).

Contract B adds `kind` = "no_change", with one added rule in the system prompt. A "no_change"
reply is a reading that the state stays as it is: it is not an abstention. In the live pipeline
it is passed on as an abstention record, because both leave the store unchanged and the state
each later message sees is the same; scoring reads the raw `kind` from the stored reply, so the
two are told apart offline.

`kind_of` classifies a stored reply: delta (with at least one operation), no_change, abstain,
or invalid (truncated, not JSON, unknown kind, empty delta, or an error). Whether an invalid
reply counts as a missing reading is the parser's decision, as in e1v2: it does.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from dsoi.layers.l1_claude import SYSTEM_PROMPT
from dsoi.layers.l1_interpreter import InterpreterSchema
from dsoi.layers.l1_ollama import local_schema

# Wording decided 25 Nov 2026 after the first trial (runs/2026-11-25-e2-trial/report.md), where
# the 22 Nov wording ("If the message concerns an allowed subject but changes none of the
# allowed predicates in any planning week, ...", commit 9a0017c) was used on 41 of 42 change
# messages. The new rule judges from the message, not the current state, and rules out
# no_change for a reported change; it still adds no push towards deltas beyond contract A.
NO_CHANGE_RULE = (
    "\n- If the message reports no change to an allowed predicate (it is about something "
    "else, or it confirms a value already recorded), return kind=\"no_change\" with a reason "
    "and no operations. Judge from the message, not from the current state. If the message "
    "reports a change, even an approximate or partial one, do not use no_change.")
_ABSTAIN_AT = SYSTEM_PROMPT.index("\n- If the message is out of scope")


@dataclass(frozen=True)
class Contract:
    name: str
    kinds: tuple[str, ...]
    system: str

    def format(self, schema: InterpreterSchema) -> dict:
        out = local_schema(schema)
        out["properties"]["kind"] = {"type": "string", "enum": list(self.kinds)}
        return out


CONTRACTS = {
    "A": Contract("A", ("delta", "abstain"), SYSTEM_PROMPT),
    "B": Contract("B", ("delta", "no_change", "abstain"),
                  SYSTEM_PROMPT[:_ABSTAIN_AT] + NO_CHANGE_RULE + SYSTEM_PROMPT[_ABSTAIN_AT:]),
}


def kind_of(reply: dict, contract: str) -> str:
    """The raw outcome of a stored reply under a contract."""
    if reply.get("stop_reason") not in (None, "stop", "end_turn") or reply.get("text") is None:
        return "invalid"
    try:
        payload = json.loads(reply["text"])
    except (json.JSONDecodeError, TypeError):
        return "invalid"
    kind = payload.get("kind") if isinstance(payload, dict) else None
    if kind not in CONTRACTS[contract].kinds:
        return "invalid"
    if kind == "delta" and not payload.get("ops"):
        return "invalid"
    return kind
