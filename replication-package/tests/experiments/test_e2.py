"""E2 (ICAPS-27 study) preparation: the case set, the two output contracts and the mock run
through E2's pipeline. Uses the mock backend only: no model is called."""

import json

import pytest

from dsoi.experiments.e1v2_notices import NOMINAL
from dsoi.experiments.e1v2_run import load_replies
from dsoi.experiments.e2_contracts import CONTRACTS, NO_CHANGE_RULE, kind_of
from dsoi.experiments.e2_notices import (
    CATEGORIES,
    PRIMARY,
    STRATA,
    generate,
    seed_from_token,
    stratum,
)
from dsoi.experiments.e2_run import E2MockBackend, run
from dsoi.experiments.e2_world import DEMAND, T_DECIDE, schema, state_of
from dsoi.layers.l1_claude import SYSTEM_PROMPT

SEED = seed_from_token("e2-test-token")


def test_case_set_is_deterministic_split_and_stratified():
    a, b = generate(2, 3, SEED), generate(2, 3, SEED)
    assert a == b and len(a) == 5 * len(CATEGORIES)
    for cat in CATEGORIES:
        group = [c for c in a if c.category == cat]
        assert sum(c.split == "calibration" for c in group) == 2
    assert set(STRATA) == {"cut", "increase", "no_change", "vague", "cancel"}
    assert set(PRIMARY) == set(STRATA) - {"cancel"}
    for c in a:
        s = stratum(c)
        x = c.true_capacity("plant:X")
        if s == "cut":
            assert c.expect == "change" and min(x.values()) < NOMINAL
        if s == "increase":
            assert c.expect == "change" and max(x.values()) > NOMINAL
            assert max(x.values()) <= DEMAND + 125      # rises stay near demand
        if s == "no_change":
            assert c.expect == "no_change" and set(x.values()) == {NOMINAL}
        if s == "vague":
            assert c.expect == "abstain" and set(x.values()) == {NOMINAL}
        if s == "cancel":     # a cut, then its cancellation: nominal throughout
            assert c.expect == "no_change" and set(x.values()) == {NOMINAL}
            assert len(c.messages) == 2 and "cancelled" in c.messages[1][1]


def test_the_seed_needs_a_token():
    with pytest.raises(ValueError):
        seed_from_token("DECIDE")


def test_contract_b_adds_one_rule_and_one_kind():
    a, b = CONTRACTS["A"], CONTRACTS["B"]
    assert a.system == SYSTEM_PROMPT
    assert b.system.replace(NO_CHANGE_RULE, "") == SYSTEM_PROMPT
    assert a.format(schema())["properties"]["kind"]["enum"] == ["delta", "abstain"]
    assert b.format(schema())["properties"]["kind"]["enum"] == ["delta", "no_change", "abstain"]
    # the rule sits before the abstain rule, which stays last
    assert b.system.index(NO_CHANGE_RULE) < b.system.index("If the message is out of scope")


def test_kind_of_separates_readings_from_abstentions():
    def r(payload, stop="stop"):
        return {"text": json.dumps(payload), "stop_reason": stop}
    delta = {"kind": "delta", "reason": "", "ops": [{"op": "assert"}]}
    assert kind_of(r(delta), "A") == "delta"
    assert kind_of(r({"kind": "delta", "reason": "", "ops": []}), "A") == "invalid"
    assert kind_of(r({"kind": "abstain", "reason": "", "ops": []}), "B") == "abstain"
    assert kind_of(r({"kind": "no_change", "reason": "", "ops": []}), "B") == "no_change"
    assert kind_of(r({"kind": "no_change", "reason": "", "ops": []}), "A") == "invalid"
    assert kind_of(r(delta, stop="max_tokens"), "A") == "invalid"
    assert kind_of({"text": "not json", "stop_reason": "stop"}, "A") == "invalid"


@pytest.mark.parametrize("contract", ["A", "B"])
def test_mock_run_stores_replies_and_commits_rises(tmp_path, contract):
    cases = generate(1, 1, SEED)
    store = tmp_path / f"replies-{contract}.jsonl"
    n = run(cases, E2MockBackend(contract=contract), ["m"], 2, store, "test")
    replies = load_replies(store)
    assert n == len(replies) == 2 * sum(len(c.messages) for c in cases)
    kinds = {}
    for (_, cid, _, _), rep in replies.items():
        case = next(c for c in cases if c.id == cid)
        kinds.setdefault(stratum(case), set()).add(kind_of(rep, contract))
        assert rep["contract"] == contract and rep["nu_i"].endswith(f"contract-{contract}")
    assert kinds["vague"] == {"abstain"}
    assert ("no_change" in kinds["no_change"]) == (contract == "B")
    # a reading of a rise is committed above nominal (the world allows capacity > 1,000)
    from dsoi.experiments.e1v2_run import Recorder
    from dsoi.experiments.e2_world import messages, pipeline
    from dsoi.layers.l5_gate import NominalGate
    rise = next(c for c in cases if c.category == "inc_exact_pct")
    backend = E2MockBackend(contract=contract, abstain=0.0)
    rec = Recorder(backend, "m", rise, 9, tmp_path / "one.jsonl", "test", {})
    _, p = pipeline(rise, NominalGate(), rec, backend.nu_i("m"))   # pinned nu_I must match
    rec.p = p
    for message, t in messages(rise):
        p.ingest_message(message, t)
    week = min(rise.truth["plant:X"])
    assert state_of(p, T_DECIDE)["plant:X"][week][0] > NOMINAL


def test_a_store_cannot_mix_contracts(tmp_path):
    cases = generate(1, 0, SEED)[:2]
    store = tmp_path / "r.jsonl"
    run(cases, E2MockBackend(contract="A"), ["m"], 1, store, "test")
    with pytest.raises(ValueError):
        run(cases, E2MockBackend(contract="B"), ["m"], 1, store, "test")


def test_every_reply_stores_its_query_time(tmp_path):
    cases = generate(1, 0, SEED)[:2]
    run(cases, E2MockBackend(), ["m"], 1, tmp_path / "r.jsonl", "test")
    stored = load_replies(tmp_path / "r.jsonl").values()
    assert all(r["queried_at"].endswith("+00:00") for r in stored)


def test_generate_and_run_refuse_before_the_freeze(tmp_path):
    import hashlib
    import subprocess

    from dsoi.experiments import e2_freeze as fz
    with pytest.raises(SystemExit, match="not frozen"):
        fz.frozen(data=tmp_path)
    (tmp_path / "PROTOCOL.md").write_text("protocol")
    (tmp_path / "FREEZE.json").write_text(json.dumps({"protocol_sha256": "0" * 64,
                                                      "files": {}}))
    with pytest.raises(SystemExit, match="changed since the freeze"):
        fz.frozen(data=tmp_path)
    good = hashlib.sha256(b"protocol").hexdigest()
    (tmp_path / "FREEZE.json").write_text(json.dumps({"protocol_sha256": good, "files": {}}))
    with pytest.raises((SystemExit, subprocess.CalledProcessError)):   # not in a git repository
        fz.frozen(data=tmp_path)


@pytest.fixture(scope="module")
def mock_analysis(tmp_path_factory):
    from dsoi.experiments.e2_analysis import analyse
    from dsoi.experiments.e2_score import score
    tmp = tmp_path_factory.mktemp("e2a")
    cases = generate(2, 3, SEED, {"no_change": 4, "cancel": 4})
    rows = {}
    for c in "AB":
        run(cases, E2MockBackend(contract=c), ["m"], 1, tmp / f"{c}.jsonl", "test")
        rows[c] = score(cases, load_replies(tmp / f"{c}.jsonl"), c)
    return rows, analyse(rows, draws=200)


def test_scored_responses_follow_their_definitions(mock_analysis):
    from dsoi.experiments.e2_score import RESPONSES
    rows, _ = mock_analysis
    for c in "AB":
        for r in rows[c]["m"]:
            assert set(r["responses"]) == set(RESPONSES) and r["snapshot_ok"]
            if not r["no_reading"]:
                assert all(v == r["responses"]["keep"] for v in r["responses"].values())
                continue
            t, s, st = r["recheck_true"], r["recheck_stale"], r["responses"]["hold_standing"]
            for q in (0.5, 0.9):
                assert r["responses"][f"confirm_{q}"]["violation"] == pytest.approx(
                    q * t["violation"] + (1 - q) * st["violation"])
            assert r["responses"]["recheck_0.2"]["violation"] == pytest.approx(
                0.8 * t["violation"] + 0.2 * s["violation"])
            hn = r["responses"]["hold_nothing"]
            assert (hn["violation"], hn["delivered_share"]) == (0.0, 0.0)
            assert set(hn["week_delivered"]) == {0.0} and set(hn["week_violation"]) == {0.0}
            if r["stratum"] == "no_change":
                assert r["responses"]["keep"]["violation"] == 0.0     # nothing changed
    # under B a no_change reading is a reading, never a missing one
    nc = [r for r in rows["B"]["m"] if r["no_change_reading"]]
    assert nc and not any(r["no_reading"] for r in nc)


def test_analysis_reports_every_measure(mock_analysis):
    _, res = mock_analysis
    m = res["models"]["m"]
    # the mock abstains on every no_change notice under A and almost never under B
    assert m["H1"]["log_lambda_B_minus_A"] > 0 and m["H1"]["supported"]
    assert m["H1_without_out_of_scope"]["log_lambda_B_minus_A"] > 0
    # cancel is reported apart; the mock answers no_change to both of its messages under B
    assert m["cancel"]["A"]["case_repeats"] == m["cancel"]["B"]["case_repeats"] == 4
    assert m["cancel"]["B"]["no_change_on_cancel"] > 0.5
    assert m["cancel"]["A"]["no_change_on_cancel"] == 0.0
    for c in "AB":
        cm = m["contracts"][c]
        assert set(cm["rates"]) == set(PRIMARY)           # cancel is not in the primary rates
        assert "no_change_without_out_of_scope" in cm["lambda"]
        assert cm["rates"]["vague"]["no_reading"] == 1.0
        assert cm["silent_miss"]["no_change_on_change"] == 0.0     # the mock never does it
        assert set(cm["rule"]) == {"lambda=1,cost=free", "lambda=1,cost=costly",
                                   "lambda=5,cost=free", "lambda=5,cost=costly"}
        for r in cm["rule"].values():
            assert r["choice"] in cm["responses"]
            assert r["minus_keep_ci"][0] <= r["minus_keep"] <= r["minus_keep_ci"][1] + 1e-9
        assert set(cm["deployment"]) == {"0.1", "0.3"}
        assert m["checks"][c]["snapshot_mismatches"] == 0 and m["checks"][c]["errors"] == 0
