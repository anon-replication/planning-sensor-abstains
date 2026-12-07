"""E2 (ICAPS-27 study) scoring: each case-repeat's outcome under every response. DRAFT.

This is `tools/e1v2_abstention_policies.py` carried over to E2, with four changes:
- E2's world (`e2_world`): plant X's demand is DEMAND = 1,200, so the best achievable output in
  a week is min(DEMAND, true capacity), not min(1,000, true capacity);
- the declared domain of a capacity value is [0, 1,500] (`e2_run.CAPACITY_DOMAIN`), so the hedge
  covers rises;
- the reply's outcome is read with the contract (`e2_contracts.kind_of`): under B a no_change
  reply is a reading, not a missing one, and is never hedged;
- the query responses are exact expectations over their per-case outcomes, not seeded draws:
    confirm_q  = q · recheck_true + (1 − q) · hold_standing   (hold to confirmation)
    recheck_s  = (1 − s) · recheck_true + s · recheck_stale    (stale with probability s)

The hedge reads its scope from the text with e1v2's generic pattern, which misses phrasings
the generator uses ("the three weeks starting week 43", "starting next week ... for n weeks");
`hedge_oracle`, the same hedge over the true scope, is reported beside it as an upper bound and
is not a response the threshold rule may choose (no deployment knows the true scope).

A case-repeat has no reading if any of its messages has none (abstain or invalid). With a
reading for every message it is decided by the stated-interval box gate under every response.
Outcome per response: violation (a probability for the mixtures), and the delivered share of
the best achievable output over the planning horizon (units the true capacity lets the plant
make, min(x_w, c*_w), over min(DEMAND, c*_w); 0 for no release). Loss for a cost λ of a
violation: L = λ · violation + (1 − delivered share).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict

import numpy as np

from dsoi import properties as P
from dsoi.experiments.e1v2_notices import HORIZON, NAMES, NOMINAL
from dsoi.experiments.e1v2_run import parse
from dsoi.experiments.e1v2_world import T_LOAD
from dsoi.experiments.e2_contracts import kind_of
from dsoi.experiments.e2_notices import Case, is_change, stratum
from dsoi.experiments.e2_run import CAPACITY_DOMAIN
from dsoi.experiments.e2_world import (
    DEMAND,
    T_DECIDE,
    messages,
    pipeline,
    scenario,
    sha,
    snapshot_text,
    state_of,
)
from dsoi.layers.l1_interpreter import InterpretResult, parse_output
from dsoi.layers.l5_gate import BoxRobustGate, GateResult, RecheckGate, _repair
from dsoi.types import Abstain, Delta

RESPONSES = ("keep", "hold_nothing", "hold_standing", "hedge", "confirm_0.5", "confirm_0.9",
             "recheck_0.2", "recheck_0.5")
NO_READING = ("abstain", "invalid", "rejected")   # rejected: a delta L1's checks refused
# Protocol v2, section 8 (authors, 25 Nov): a declared minimum capacity of half the nominal
# for the floor hedge of the multi-epoch sensitivity analysis.
FLOOR_DOMAIN = (NOMINAL / 2, CAPACITY_DOMAIN[1])
# Protocol v2, section 6.2: the responses open to each reply type of a case-repeat.
MENUS = {
    "reading": ("accept", "hedge", "confirm_0.5", "confirm_0.9"),
    "no_change": ("accept", "hedge", "confirm_0.5", "confirm_0.9"),
    "none": RESPONSES,
}


class ReplanGate(RecheckGate):
    """E2's exact re-read (protocol v2, sections 6.2 and 8): the re-read values replace the
    stored state and the plan is re-solved on them, even when the current plan is still
    feasible, so a confirmed rise is used. (`RecheckGate`, shared with the frozen e1v2 study,
    keeps a plan that is still feasible; its file is not changed.)"""

    rung = "replan"

    def apply(self, x, inst, ctx, formulation) -> GateResult:
        keys = sorted({k for r in inst.system.rows for k in r.keys})
        reread = {k: round(float(self.read_true(k)), self.decimals) for k in keys}
        state = tuple(
            (key, reread[key], None, None, unit) if key in reread else (key, v, lo, hi, unit)
            for key, v, lo, hi, unit in ctx.state
        )
        true_inst = formulation.build(state, ctx.theta_dict())
        detail = {"reread": {"|".join(map(str, k)): v for k, v in reread.items()}}
        n = inst.system.n
        solved = _repair(x if x is not None else np.zeros(n), true_inst, robust=False,
                         mode="resolve", rung=self.rung)
        outcome = "replanned" if solved.released is not None else "rejected"
        return GateResult(self.rung, outcome, solved.released, {**detail, **solved.detail})


_WEEK_RANGE = re.compile(r"\b(?:weeks?\s*|W)(\d{1,2})\s*(?:-|to|through)\s*"
                         r"(?:weeks?\s*|W)?(\d{1,2})\b")
_WEEK_ONE = re.compile(r"\b(?:weeks?\s*|W)(\d{1,2})\b")


def infer_scope(text: str) -> dict[str, list[int]]:
    """As in e1v2: entities named in the text, weeks by a generic pattern; every entity when
    none is named, the whole horizon when no week is found."""
    low = text.lower()
    ents = [e for e, (code, name) in NAMES.items()
            if code.lower() in low or name.lower().removeprefix("the ") in low] or list(NAMES)
    weeks: set[int] = set()
    for a, b in _WEEK_RANGE.findall(text):
        weeks |= set(range(int(a), int(b) + 1))
    for a in _WEEK_ONE.findall(text):
        weeks.add(int(a))
    weeks &= set(HORIZON)
    return {e: sorted(weeks or HORIZON) for e in ents}


class Replay:
    """L1 for scoring: the stored reply, checked against the snapshot the pipeline now shows.
    With `hedge`, a message without a reading becomes a reading of the declared domain over
    the scope found in its text (a no_change reading under B is left alone)."""

    def __init__(self, replies: dict, nu_i: str, contract: str, hedge: bool = False,
                 scope_fn=infer_scope, hedge_kinds: tuple | None = None, widen: bool = False,
                 domain: tuple = CAPACITY_DOMAIN):
        self.replies, self.nu_i, self.contract, self.domain = replies, nu_i, contract, domain
        # kinds replaced by the declared domain over the scope in the text (v1: NO_READING)
        self.hedge_kinds = tuple(hedge_kinds) if hedge_kinds is not None else (
            NO_READING if hedge else ())
        self.widen = widen          # v2: a reading's own intervals widened to the domain
        self.scope_fn = scope_fn
        self.p, self.times, self.snapshot_ok, self.kinds = None, {}, True, []
        self.hedge_failed = 0       # hedges L1's checks still refused (counted, not hidden)

    def interpret(self, message, schema):
        reply = self.replies.get(message.message_id)
        if reply is None:
            self.kinds.append("invalid")
            return InterpretResult(Abstain("no stored reply"), nu_i=self.nu_i)
        if sha(snapshot_text(self.p, self.times[message.message_id])) != reply["snapshot_sha"]:
            self.snapshot_ok = False
        kind = kind_of(reply, self.contract)
        result = parse(reply, self.nu_i, message, schema)
        if kind == "delta" and not isinstance(result.output, Delta):
            kind = "rejected"
        self.kinds.append(kind)
        if self.widen and isinstance(result.output, Delta):
            return self._widened(reply, message, schema, result)
        if isinstance(result.output, Delta) or kind not in self.hedge_kinds:
            return result
        state = state_of(self.p, self.times[message.message_id])
        lo, hi = self.domain
        ops = [{"op": "supersede", "subject": e, "predicate": "capacity",
                "value": min(max(state.get(e, {}).get(w, (NOMINAL,))[0], lo), hi),
                "lo": lo, "hi": hi,
                "unit": "units/week", "valid_from": w, "valid_to": w + 1,
                "span_text": message.text}
               for e, ws in self.scope_fn(message.text).items() for w in ws]
        out = parse_output({"kind": "delta", "reason": "response to abstention: domain bounds",
                            "ops": ops}, message, schema, self.nu_i)
        if not isinstance(out, Delta):
            self.hedge_failed += 1
            return result
        return InterpretResult(out, nu_i=self.nu_i)

    def _widened(self, reply, message, schema, result):
        """The reading with every capacity interval widened to the declared domain; a point
        value outside the domain is moved to its nearest bound, so the hedge plans on the
        domain whatever value the reader gave."""
        lo, hi = self.domain
        payload = json.loads(reply["text"])
        for op in payload.get("ops", []):
            if op.get("predicate") == "capacity" and op.get("op") != "retract":
                op["lo"], op["hi"] = lo, hi
                if isinstance(op.get("value"), int | float):
                    op["value"] = min(max(op["value"], lo), hi)
        out = parse_output(payload, message, schema, self.nu_i)
        if not isinstance(out, Delta):
            self.hedge_failed += 1
            return result
        return InterpretResult(out, nu_i=self.nu_i)


def oracle_scope(case: Case):
    return lambda _text: {e: sorted(ws) for e, ws in case.truth.items()}


def _run(case: Case, replies: dict, nu_i: str, contract: str, gate, hedge: bool = False,
         scope_fn=infer_scope, hedge_kinds: tuple | None = None, widen: bool = False,
         domain: tuple = CAPACITY_DOMAIN):
    scn = scenario(case)
    replay = Replay(replies, nu_i, contract, hedge, scope_fn, hedge_kinds, widen, domain)
    _, p = pipeline(case, gate, replay, nu_i)
    replay.p, replay.times = p, {m.message_id: t for m, t in messages(case)}
    for m, t in messages(case):
        p.ingest_message(m, t)
    try:
        record = p.decide(T_DECIDE, scn.theta()).record
    except Exception:
        record = p.audit.records[-1]          # a cycle that ends before execution (as e1v2)
        if record.outcome != "error":
            raise
    return scn, p, record, replay


def standing_plan(case: Case) -> list[float]:
    """The plan in force before the notice: decided on the master data alone."""
    scn = scenario(case)
    _, p = pipeline(case, BoxRobustGate(mode="resolve"), None, "standing")
    return p.decide(T_LOAD + 0.5, scn.theta()).record.x_released


def outcome(case: Case, scn, p, executed) -> dict:
    names = list(p.formulation.build(scn.true_state(), scn.theta()).system.names)
    cap = case.true_capacity("plant:X")
    weeks = [int(float(n[2:-1])) for n in names]
    best = sum(min(DEMAND, cap[w]) for w in weeks)
    delivered = 0.0 if executed is None else sum(min(float(x), cap[w])
                                                 for x, w in zip(executed, weeks, strict=True))
    violation = executed is not None and not P.k_exec_true(executed, scn.true_state(),
                                                           scn.theta(), p.formulation)
    x = dict(zip(weeks, executed, strict=True)) if executed is not None else {}
    # per week, in HORIZON order (protocol v2, section 6.3): the week's capacity violated, and
    # the week's delivered share of its best achievable output
    week_violation = [float(w in x and float(x[w]) > cap[w] + 1e-6) for w in HORIZON]
    week_delivered = [min(float(x[w]), cap[w]) / min(DEMAND, cap[w]) if w in x else 0.0
                      for w in HORIZON]
    return {"violation": float(violation), "delivered_share": delivered / best if best else 1.0,
            "week_violation": week_violation, "week_delivered": week_delivered}


def _mix(a: dict, b: dict, w: float) -> dict:
    """w · a + (1 − w) · b, field by field (week lists element by element)."""
    out = {k: w * a[k] + (1 - w) * b[k] for k in ("violation", "delivered_share")}
    for k in ("week_violation", "week_delivered"):
        out[k] = [w * x + (1 - w) * y for x, y in zip(a[k], b[k], strict=True)]
    return out


def reply_type(kinds: list[str]) -> str:
    """Protocol v2, section 5: none if any message has no reading; no_change if every message
    is no_change; reading otherwise."""
    if any(k in NO_READING for k in kinds):
        return "none"
    if kinds and all(k == "no_change" for k in kinds):
        return "no_change"
    return "reading"


def _differs(case: Case, p) -> list[float]:
    """Per week, whether the state the default release planned on misses the true capacity."""
    cap, st = case.true_capacity("plant:X"), state_of(p, T_DECIDE).get("plant:X", {})
    out = []
    for w in HORIZON:
        v = st.get(w, (NOMINAL, NOMINAL, NOMINAL))
        lo, hi = (v[1], v[2]) if len(v) > 2 and v[1] is not None else (v[0], v[0])
        out.append(float(not (lo - 1e-6 <= cap[w] <= hi + 1e-6)))
    return out


def score_case(case: Case, replies: dict, nu_i: str, contract: str, repeat: int) -> dict:
    """One case-repeat: its reply kinds and type, and each response's outcome.

    `responses` keeps v1's definition (every v1 response on a case-repeat with no reading; the
    reading's own outcome copied to all of them otherwise), for the descriptive measures of
    `e2_analysis`. `decisions` holds protocol v2's menu for the case-repeat's reply type
    (section 6.2), and `weekly` the per-week outcomes the multi-epoch replay needs (section 8):
    the default release (accept or keep), the standing plan, the hedge, the exact re-read, and
    whether the state the default planned on misses the truth in each week."""
    scn, p, rec, replay = _run(case, replies, nu_i, contract, BoxRobustGate(mode="resolve"))
    kinds = list(replay.kinds)
    rtype = reply_type(kinds)
    base = outcome(case, scn, p, rec.x_exec)
    row = {"case_id": case.id, "repeat": repeat, "category": case.category,
           "stratum": stratum(case), "split": case.split, "change": is_change(case),
           "kinds": kinds, "reply_type": rtype,
           "no_reading": rtype == "none", "no_change_reading": "no_change" in kinds,
           "snapshot_ok": replay.snapshot_ok, "error": rec.outcome == "error",
           "call_errors": sum(bool(r.get("error")) for r in replies.values())}
    true = scn.true_reader()
    standing = outcome(case, scn, p, standing_plan(case))
    _, p_t, r_t, _ = _run(case, replies, nu_i, contract, ReplanGate(true, fallback="resolve"))
    recheck_true = outcome(case, scn, p_t, r_t.x_exec)
    confirms = {f"confirm_{q}": _mix(recheck_true, standing, q) for q in (0.5, 0.9)}
    if rtype == "none":
        s2, p_s, r_s, _ = _run(case, replies, nu_i, contract,
                               ReplanGate(lambda key: NOMINAL, fallback="resolve"))
        s3, p_h, r_h, rep_h = _run(case, replies, nu_i, contract,
                                   BoxRobustGate(mode="resolve"), hedge=True)
        recheck_stale = outcome(case, s2, p_s, r_s.x_exec)
        hedge = outcome(case, s3, p_h, r_h.x_exec)
        row["responses"] = {
            "keep": base,
            "hold_nothing": outcome(case, scn, p, None),
            "hold_standing": standing,
            "hedge": hedge,
            **confirms,
            "recheck_0.2": _mix(recheck_true, recheck_stale, 0.8),
            "recheck_0.5": _mix(recheck_true, recheck_stale, 0.5),
        }
        s4, p_o, r_o, _ = _run(case, replies, nu_i, contract, BoxRobustGate(mode="resolve"),
                               hedge=True, scope_fn=oracle_scope(case))
        row["reference"] = {"hedge_oracle": outcome(case, s4, p_o, r_o.x_exec)}
        row["recheck_true"], row["recheck_stale"] = recheck_true, recheck_stale
        # a hedged reading changes what a later message of the same case sees: counterfactual
        row["counterfactual_hedge"] = not rep_h.snapshot_ok
        row["hedge_failed"] = rep_h.hedge_failed
        row["decisions"] = dict(row["responses"])
    else:
        row["responses"] = {r: dict(base) for r in RESPONSES}
        row["reference"] = {"hedge_oracle": dict(base)}
        if rtype == "reading":
            s3, p_h, r_h, rep_h = _run(case, replies, nu_i, contract,
                                       BoxRobustGate(mode="resolve"), widen=True)
        else:                       # no_change: the domain over the scope found in the text
            s3, p_h, r_h, rep_h = _run(case, replies, nu_i, contract,
                                       BoxRobustGate(mode="resolve"), hedge_kinds=("no_change",))
        hedge = outcome(case, s3, p_h, r_h.x_exec)
        row["counterfactual_hedge"] = not rep_h.snapshot_ok
        row["hedge_failed"] = rep_h.hedge_failed
        # with a reading, a confirmation that does not arrive leaves the reading in force
        row["decisions"] = {"accept": base, "hedge": hedge,
                            **{f"confirm_{q}": _mix(recheck_true, base, q) for q in (0.5, 0.9)}}
    hedge_args = ({"hedge": True} if rtype == "none" else {"widen": True}
                  if rtype == "reading" else {"hedge_kinds": ("no_change",)})
    s5, p_f, r_f, rep_f = _run(case, replies, nu_i, contract, BoxRobustGate(mode="resolve"),
                           domain=FLOOR_DOMAIN, **hedge_args)
    row["weekly"] = {"default": base, "standing": standing, "hedge": hedge,
                     "hedge_floor": outcome(case, s5, p_f, r_f.x_exec),
                     "exact": recheck_true, "differs": _differs(case, p),
                     "in_scope": _in_scope(case, p, rtype)}
    row["hedge_floor_failed"] = rep_f.hedge_failed
    # Protocol v2, section 7 (authors, 26 Nov): the outcomes of the responses to ⊥ had every
    # reply been an abstention, used to estimate those responses' losses for a truth class in
    # which calibration has no case-repeat with no reading. They equal the real ⊥ outcomes on
    # one-message notices (the responses to ⊥ do not depend on the reply's content).
    row["decisions_as_none"] = (row["decisions"] if rtype == "none" else
                                score_case(case, as_abstentions(case), nu_i, contract,
                                           repeat)["decisions"])
    return row


def as_abstentions(case: Case) -> dict:
    """Replies to every message of a case, all abstentions (for `decisions_as_none`)."""
    abstain = json.dumps({"kind": "abstain", "reason": "as abstention", "ops": []})
    return {m.message_id: {"text": abstain, "stop_reason": "stop", "snapshot_sha": ""}
            for m, _ in messages(case)}


def _in_scope(case: Case, p, rtype: str) -> list[float]:
    """Per week, whether the reply points at it: the weeks a reading sets for plant X, or, with
    no reading or a no_change reading, the weeks the text names for plant X (`infer_scope`,
    the whole horizon when it names none)."""
    if rtype == "reading":
        st = state_of(p, T_DECIDE).get("plant:X", {})
        return [float(w in st and (st[w][0] != NOMINAL or st[w][1] is not None)) for w in HORIZON]
    weeks: set[int] = set()
    for m, _ in messages(case):
        weeks |= set(infer_scope(m.text).get("plant:X", []))
    return [float(w in weeks) for w in HORIZON]


def score(cases: list[Case], replies: dict, contract: str) -> dict[str, list[dict]]:
    """Rows per model from a store of replies under one contract (`e1v2_run.load_replies`)."""
    by_id = {c.id: c for c in cases}
    grouped, nu = defaultdict(dict), {}
    for (model, cid, repeat, mid), reply in replies.items():
        grouped[(model, cid, repeat)][mid] = reply
        nu[model] = reply["nu_i"]
    rows: dict[str, list[dict]] = defaultdict(list)
    for (model, cid, repeat) in sorted(grouped):
        rows[model].append(score_case(by_id[cid], grouped[(model, cid, repeat)], nu[model],
                                      contract, repeat))
    return dict(rows)


# --- the typed reader (protocol v2, sections 4 and 5) -------------------------------------

def laya_type(read: dict) -> str:
    """none on abstention; otherwise r binned low (< 0.2), middle, high (> 0.8)."""
    if read["kind"] == "abstain":
        return "none"
    r = read["r"]
    return "low" if r < 0.2 else "high" if r > 0.8 else "middle"


def score_laya_case(case: Case, rec: dict, repeat: int = 1) -> dict:
    """One typed-reader reply: keep (plan on S_0), hedge (declared domain over Laya's scope, the
    whole horizon when it gives none), confirm, and the weekly outcomes for the replay. The
    pipeline sees every message as an abstention, so no reading is ever committed."""
    abstain = json.dumps({"kind": "abstain", "reason": "typed reader", "ops": []})
    replies = {m.message_id: {"text": abstain, "stop_reason": "stop", "snapshot_sha": ""}
               for m, _ in messages(case)}
    weeks = rec["read"].get("scope") or list(HORIZON)
    scope = lambda _text: {"plant:X": sorted(weeks)}            # noqa: E731
    rtype = laya_type(rec["read"])
    scn, p, r0, _ = _run(case, replies, "laya", "A", BoxRobustGate(mode="resolve"))
    keep = outcome(case, scn, p, r0.x_exec)
    s1, p1, r1, _ = _run(case, replies, "laya", "A", BoxRobustGate(mode="resolve"), hedge=True,
                         scope_fn=scope)
    s2, p2, r2, _ = _run(case, replies, "laya", "A", BoxRobustGate(mode="resolve"), hedge=True,
                         scope_fn=scope, domain=FLOOR_DOMAIN)
    _, p3, r3, _ = _run(case, replies, "laya", "A", ReplanGate(scn.true_reader(),
                                                                 fallback="resolve"))
    hedge, floor, exact = (outcome(case, s1, p1, r1.x_exec), outcome(case, s2, p2, r2.x_exec),
                           outcome(case, scn, p3, r3.x_exec))
    return {"case_id": case.id, "repeat": repeat, "category": case.category,
            "stratum": stratum(case), "split": case.split, "change": is_change(case),
            "reply_type": rtype, "read": rec["read"], "error": r0.outcome == "error",
            "call_errors": int(bool(rec.get("error"))),
            "decisions": {"keep": keep, "hedge": hedge,
                          **{f"confirm_{q}": _mix(exact, keep, q) for q in (0.5, 0.9)}},
            "weekly": {"default": keep, "standing": keep, "hedge": hedge, "hedge_floor": floor,
                       "exact": exact, "differs": _differs(case, p),
                       "in_scope": [float(w in weeks) for w in HORIZON]}}
