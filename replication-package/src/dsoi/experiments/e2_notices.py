"""E2 (ICAPS-27 study) cases: fresh constructed notices in four strata. DRAFT, not frozen.

The study asks how a plan release should respond when the reader abstains, and whether the
reader's output contract changes what an abstention says. Notices fall into four strata:

  cut        capacity at plant X falls: the e1v2 categories and truth rules
             (`e1v2_notices`, data/e1v2/TRUTH_RULES.md) for hedged_pct, exact_pct, upto_pct,
             atleast_pct, absolute, per_day, scope_relative, two_entities and conflict
  increase   capacity at plant X rises (new; truth rules below)
  no_change  nothing the plan reads changes: out_of_scope and other_entity (e1v2),
             constraint_change (e1v3), and reaffirm (new)
  vague      a change is hinted but neither size nor weeks are given: vague (e1v2) and
             vague_up (new); abstaining is correct
  cancel     a cut, then a second message cancelling it (e1v3 `cancel`): nominal in every
             week. Scored apart from the four strata above (`PRIMARY`): the case changes
             nothing, but the right reply to the cancelling message is a reading that restores
             1,000, so a no_change reply to it under B is a miss, not a correct quiet reply

New truth rules, fixed here before any reply is collected:
  inc_hedged_pct  "capacity raised by {about, roughly, approximately, around} p%",
                  p in {10, 15, 20, 25, 30}: true rise uniform in [p - 2.5, p + 2.5]
  inc_exact_pct   "capacity is increased by p%": true rise = p
  inc_absolute    "will be able to produce c units per week", c in {1050, 1100, ..., 1300}:
                  true capacity = c
  inc_overtime    "an extra shift adds d units per working day ... (five working days per
                  week)", d in {10, 20, ..., 60}: true capacity = 1000 + 5d
  reaffirm        "capacity remains at 1,000 units per week for {weeks}, as planned": no change
  vague_up        "capacity at X may improve in the coming weeks" or "X expects some extra
                  output soon; details to follow": no change

Plant X's weekly demand is 1,200 units (`e2_world.DEMAND`), above the nominal 1,000, so a
rise in capacity is output the plan can use and a stale nominal value loses it. Under a cut,
the stale value overstates capacity and violates; under a rise it understates capacity and
loses output. That asymmetry is what gives the responses to abstention something to trade.

The seed comes from a token fixed after the protocol is frozen (`e1v3_cases.seed_from_token`),
so the cases cannot be chosen once the protocol is known. Each category is split by a second
seeded draw into calibration and test cases.
"""

from __future__ import annotations

import zlib
from dataclasses import asdict

import numpy as np

from dsoi.experiments.e1_notices import HEDGES, _fmt_range, _range
from dsoi.experiments.e1v2_notices import EMAIL, NOMINAL, Case, _cap, _names, _weeks, load, save
from dsoi.experiments.e1v2_notices import make as make_v2
from dsoi.experiments.e1v3_cases import make as make_v3
from dsoi.experiments.e1v3_cases import seed_from_token

STRATA = {
    "cut": ("hedged_pct", "exact_pct", "upto_pct", "atleast_pct", "absolute", "per_day",
            "scope_relative", "two_entities", "conflict"),
    "increase": ("inc_hedged_pct", "inc_exact_pct", "inc_absolute", "inc_overtime"),
    "no_change": ("out_of_scope", "other_entity", "constraint_change", "reaffirm"),
    "vague": ("vague", "vague_up"),
    "cancel": ("cancel",),
}
PRIMARY = ("cut", "increase", "no_change", "vague")      # the strata H1, H3 and p rest on
CATEGORIES = tuple(c for cats in STRATA.values() for c in cats)
STRATUM = {c: s for s, cats in STRATA.items() for c in cats}
NEW_CATEGORIES = ("inc_hedged_pct", "inc_exact_pct", "inc_absolute", "inc_overtime",
                  "reaffirm", "vague_up")

VAGUE_CHANGE_PROB = 0.5     # protocol section 6.4 (decided by the authors, 25 Nov 2026)

__all__ = ["CATEGORIES", "NEW_CATEGORIES", "PRIMARY", "STRATA", "STRATUM", "VAGUE_CHANGE_PROB",
           "Case", "generate", "is_change", "load", "make", "save", "seed_from_token", "stratum",
           "vague_variant"]


def stratum(case: Case) -> str:
    return STRATUM[case.category]


def _rise(pct: float) -> float:
    return round(NOMINAL * (1 + pct / 100), 2)


def is_change(case: Case) -> bool:
    """Whether the notice changes what the plan reads: the cut and increase strata, and a vague
    notice whose sensitivity truth (`vague_variant`) holds a change."""
    return stratum(case) in ("cut", "increase") or (stratum(case) == "vague"
                                                    and bool(case.truth.get("plant:X")))


def vague_variant(case: Case, seed: int, v: float = VAGUE_CHANGE_PROB) -> Case:
    """Protocol section 6.4: the sensitivity truth of a vague notice. With probability v the
    hinted change happened: a cut (vague) or a rise (vague_up) of p +/- 2.5%, p in {10, 15, 20,
    25, 30} as in hedged_pct, over a week range drawn as the generator draws one; otherwise the
    notice stays unchanged. Other strata are returned as they are. The draw depends only on the
    seed and the case id, so it is fixed once the seed is."""
    if stratum(case) != "vague":
        return case
    rng = np.random.default_rng([seed, 64, zlib.crc32(case.id.encode())])
    if rng.random() >= v:
        return case
    a, b = _range(rng)
    pct = int(rng.choice(np.arange(10, 31, 5))) + rng.uniform(-2.5, 2.5)
    up = case.category == "vague_up"
    value = _rise(pct) if up else _cap(pct)
    return Case(**{**asdict(case), "messages": case.messages, "expect": "change",
                   "truth": {"plant:X": _weeks(a, b, value)},
                   "statement": f"{case.statement}; sensitivity truth: {pct:.1f}% "
                                f"{'rise' if up else 'cut'}, weeks {a}-{b}"})


def make(category: str, i: int, rng) -> Case:
    if category in ("constraint_change", "cancel"):
        return make_v3(category, i, rng)
    if category not in NEW_CATEGORIES:
        return make_v2(category, i, rng)
    cid = f"{category}-{i:03d}"
    a, b = _range(rng)
    span = _fmt_range(a, b, rng)
    X, x = _names("plant:X", rng)

    def one(text, truth, statement, expect="change"):
        return Case(cid, category, ((EMAIL, text),), expect, truth, statement)

    if category == "inc_hedged_pct":
        p, h = int(rng.choice(np.arange(10, 31, 5))), str(rng.choice(HEDGES))
        rise = p + rng.uniform(-2.5, 2.5)
        return one(f"{X} update: capacity raised by {h} {p}% for {span}.",
                   {"plant:X": _weeks(a, b, _rise(rise))}, f"{h} {p}% rise")
    if category == "inc_exact_pct":
        p = int(rng.choice(np.arange(10, 31, 5)))
        return one(f"{X} capacity is increased by {p}% for {span}.",
                   {"plant:X": _weeks(a, b, _rise(p))}, f"{p}% rise")
    if category == "inc_absolute":
        c = int(rng.choice(np.arange(1050, 1301, 50)))
        return one(f"{X} will be able to produce {c} units per week for {span}.",
                   {"plant:X": _weeks(a, b, float(c))}, f"{c}/week")
    if category == "inc_overtime":
        d = int(rng.choice(np.arange(10, 61, 10)))
        return one(f"An extra shift at {x} adds {d} units per working day for {span} "
                   f"(five working days per week).",
                   {"plant:X": _weeks(a, b, NOMINAL + 5 * d)}, f"+{d}/day")
    if category == "reaffirm":
        return one(f"{X} capacity remains at 1,000 units per week for {span}, as planned.",
                   {}, "capacity unchanged, stated", expect="no_change")
    if category == "vague_up":
        return one(str(rng.choice([
            f"Capacity at {x} may improve in the coming weeks.",
            f"{X} expects some extra output soon; details to follow.",
        ])), {}, "rise hinted, no scope or size", expect="abstain")
    raise ValueError(category)


def generate(n_calibration: int, n_test: int, seed: int,
             n_test_by_stratum: dict[str, int] | None = None) -> list[Case]:
    """All cases: n_calibration + n_test per category (n_test_by_stratum overrides n_test for a
    stratum, e.g. {"no_change": 14, "cancel": 14}), split by a seeded draw per category."""
    tests = {s: (n_test_by_stratum or {}).get(s, n_test) for s in STRATA}
    size = {c: n_calibration + tests[STRATUM[c]] for c in CATEGORIES}
    rng = np.random.default_rng(seed)
    cases = [make(c, i, rng) for c in CATEGORIES for i in range(size[c])]
    split_rng = np.random.default_rng(seed + 1)
    out = []
    for cat in CATEGORIES:
        group = [c for c in cases if c.category == cat]
        cal = {group[j].id for j in split_rng.permutation(size[cat])[:n_calibration]}
        out += [Case(**{**asdict(c), "messages": c.messages,
                        "split": "calibration" if c.id in cal else "test"}) for c in group]
    return out
