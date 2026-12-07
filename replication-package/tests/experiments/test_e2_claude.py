"""E2 amendment 1, the Claude reader (tools/e2_claude_reader.py), against a stand-in batch
service: no request leaves the machine."""

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import e2_claude_reader as R  # noqa: E402

from dsoi.experiments.e1v2_run import load_replies  # noqa: E402
from dsoi.experiments.e2_contracts import CONTRACTS, kind_of  # noqa: E402
from dsoi.experiments.e2_notices import generate, seed_from_token  # noqa: E402
from dsoi.experiments.e2_run import E2OllamaBackend  # noqa: E402
from dsoi.experiments.e2_score import score  # noqa: E402
from dsoi.experiments.e2_world import messages  # noqa: E402
from dsoi.layers import l1_ollama  # noqa: E402

ABSTAIN = json.dumps({"kind": "abstain", "reason": "stand-in", "ops": []})


def _cases():
    cs = generate(0, 1, seed_from_token("claude-test"))
    keep = {"hedged_pct-000", "conflict-000", "reaffirm-000", "cancel-000"}
    return [c for c in cs if c.id in keep]


class FakeBatches:
    """Answers every request at once; `outcome(custom_id)` picks the result type."""

    def __init__(self, outcome=lambda cid: "succeeded", text=lambda cid: ABSTAIN,
                 stop=lambda cid: "end_turn"):
        self.created, self.outcome, self.text, self.stop = [], outcome, text, stop
        self.store = {}

    def create(self, requests):
        bid = f"msgbatch_{len(self.created)}"
        self.created.append([r["custom_id"] for r in requests])
        self.store[bid] = requests
        self.when = getattr(self, "when", {})
        self.when[bid] = datetime.now(UTC)
        return SimpleNamespace(id=bid)

    def list(self, limit=100):
        """Newest first, as the API lists them."""
        for bid in sorted(self.store, key=lambda b: self.when.get(b), reverse=True):
            n = len(self.store[bid])
            yield SimpleNamespace(id=bid, created_at=self.when[bid], request_counts=SimpleNamespace(
                processing=0, succeeded=n, errored=0, canceled=0, expired=0))

    def retrieve(self, bid):
        return SimpleNamespace(processing_status="ended")

    def results(self, bid):
        for r in self.store[bid]:
            cid, kind = r["custom_id"], self.outcome(r["custom_id"])
            if kind == "succeeded":
                usage = {"input_tokens": 700, "output_tokens": 120}
                msg = SimpleNamespace(
                    content=[SimpleNamespace(type="text", text=self.text(cid))],
                    stop_reason=self.stop(cid), model=r["params"]["model"], stop_details=None,
                    usage=SimpleNamespace(to_dict=lambda u=usage: dict(u)))
                yield SimpleNamespace(custom_id=cid,
                                      result=SimpleNamespace(type="succeeded", message=msg))
            else:
                yield SimpleNamespace(custom_id=cid,
                                      result=SimpleNamespace(type=kind, error="stand-in"))


def _client(**kw):
    return SimpleNamespace(messages=SimpleNamespace(batches=FakeBatches(**kw)))


def test_the_request_carries_the_local_readers_text():
    case = _cases()[0]
    message, _ = next(iter(messages(case)))
    from dsoi.experiments.e2_world import schema
    s = schema()
    for contract in ("A", "B"):
        params, rec = R.request(message, s, "snapshot text", "claude-haiku-5-5", contract)
        local = l1_ollama.build_request(message, s, "llama3.1:8b", "snapshot text", 0.7, 1,
                                        system=CONTRACTS[contract].system,
                                        fmt=CONTRACTS[contract].format(s),
                                        show_schema=E2OllamaBackend.show_schema)
        assert params["system"] == local["messages"][0]["content"]
        assert params["messages"] == [{"role": "user",
                                       "content": local["messages"][1]["content"]}]
        assert rec["request_messages"] == local["messages"]
        assert "temperature" not in params and "seed" not in params
        enum = params["output_config"]["format"]["schema"]["properties"]["kind"]["enum"]
        assert enum == list(CONTRACTS[contract].kinds)


def test_only_unsupported_keywords_are_dropped_from_the_constraint():
    from dsoi.experiments.e2_world import schema
    fmt = CONTRACTS["B"].format(schema())
    out, dropped = R.api_schema(fmt)
    assert dropped == ["/properties/reason/maxLength"]
    assert "maxLength" in fmt["properties"]["reason"]          # the original is untouched
    fmt["properties"]["reason"].pop("maxLength")
    assert out == fmt


def test_thinking_settings_per_model():
    from dsoi.experiments.e2_world import schema
    message, _ = next(iter(messages(_cases()[0])))
    got = {m: R.request(message, schema(), "s", m, "A")[0].get("thinking") for m in R.MODELS}
    assert got == {"claude-haiku-5-5": {"type": "disabled"},
                   "claude-sonnet-5-5": {"type": "between_tools"}, "claude-opus-5-5": None}
    assert all(R.request(message, schema(), "s", m, "A")[0]["output_config"]["effort"] == "low"
               for m in R.MODELS)


def test_rounds_never_put_a_dependent_message_in_the_same_batch(tmp_path):
    cases, client = _cases(), _client()
    R.run(cases, ["claude-haiku-5-5"], ["A", "B"], 2, tmp_path, "m", 40.0, client,
          progress=lambda s: None)
    created = client.messages.batches.created
    n = sum(len(list(messages(c))) for c in cases) * 2 * 2
    assert sum(map(len, created)) == n and len(created) == 2
    assert all(cid.split("-")[-2] == "m0" for cid in created[0])
    assert all(cid.split("-")[-2] == "m1" for cid in created[1])
    assert len({c for b in created for c in b}) == n            # nothing sent twice
    for contract in ("A", "B"):
        replies = load_replies(tmp_path / f"replies-{contract}.jsonl")
        assert len(replies) == n // 2
        r = next(iter(replies.values()))
        assert r["made_by"] == "claude-haiku-5-5" and r["contract"] == contract
        assert r["nu_i"].endswith(f"@contract-{contract}") and r["cost_usd"] > 0
        rows = score(cases, replies, contract)["claude-haiku-5-5"]
        assert len(rows) == len(cases) * 2
    ledger = json.loads((tmp_path / "ledger.json").read_text())
    assert all(b["status"] == "stored" for b in ledger["batches"])
    assert ledger["spent_usd"] == pytest.approx(sum(b["cost_usd"] for b in ledger["batches"]))
    # a second run finds nothing to send
    R.run(cases, ["claude-haiku-5-5"], ["A", "B"], 2, tmp_path, "m", 40.0, client,
          progress=lambda s: None)
    assert len(client.messages.batches.created) == 2


def test_the_cap_stops_before_a_batch_is_sent(tmp_path):
    client = _client()
    with pytest.raises(R.BudgetExceeded):
        R.run(_cases(), ["claude-opus-5-5"], ["A"], 2, tmp_path, "m", 0.01, client,
              progress=lambda s: None)
    assert client.messages.batches.created == []


def test_a_submitted_batch_is_collected_not_sent_again(tmp_path):
    cases, client = _cases(), _client()
    batches = client.messages.batches
    by_id = {R.custom_id(it["model"], it["contract"], it["message"].message_id, it["repeat"]): it
             for it in R.pending(cases, "claude-haiku-5-5", "A", 1, {})}
    reqs = [{"custom_id": cid, "params": R.request(it["message"], it["schema"], it["snapshot"],
                                                  "claude-haiku-5-5", "A")[0]}
            for cid, it in by_id.items()]
    bid = batches.create(reqs).id
    (tmp_path / "ledger.json").write_text(json.dumps(
        {"cap_usd": 40.0, "spent_usd": 0.0, "batches": [
            {"id": bid, "model": "claude-haiku-5-5", "requests": len(reqs), "cost_usd": 0.0,
             "status": "submitted", "submitted_at": "t"}]}))
    R.run(cases, ["claude-haiku-5-5"], ["A"], 1, tmp_path, "m", 40.0, client,
          progress=lambda s: None)
    sent = [c for b in batches.created for c in b]
    assert len(sent) == len(set(sent))                         # no custom_id sent twice


def _submitting(tmp_path, ago_s, requests):
    at = (datetime.now(UTC) - timedelta(seconds=ago_s)).isoformat(timespec="seconds")
    (tmp_path / "ledger.json").write_text(json.dumps(
        {"cap_usd": 40.0, "spent_usd": 0.0, "batches": [
            {"model": "claude-haiku-5-5", "requests": requests, "status": "submitting",
             "submitted_at": at}]}))
    return at


def _first_round(cases):
    items = R.pending(cases, "claude-haiku-5-5", "A", 1, {})
    return [{"custom_id": R.custom_id(it["model"], it["contract"], it["message"].message_id,
                                      it["repeat"]),
             "params": R.request(it["message"], it["schema"], it["snapshot"],
                                 "claude-haiku-5-5", "A")[0]} for it in items]


def test_a_recent_unconfirmed_submission_waits(tmp_path):
    _submitting(tmp_path, 10, 5)
    with pytest.raises(SystemExit, match="5 minutes"):
        R.run(_cases(), ["claude-haiku-5-5"], ["A"], 1, tmp_path, "m", 40.0, _client(),
              progress=lambda s: None)


def test_an_unconfirmed_submission_found_in_the_batch_list_is_adopted(tmp_path):
    cases, client = _cases(), _client()
    reqs = _first_round(cases)
    at = _submitting(tmp_path, 600, len(reqs))
    batches = client.messages.batches
    batches.create(reqs)                                 # the batch the lost answer created
    batches.when["msgbatch_0"] = datetime.fromisoformat(at) + timedelta(seconds=2)
    R.run(cases, ["claude-haiku-5-5"], ["A"], 1, tmp_path, "m", 40.0, client,
          progress=lambda s: None)
    sent = [c for b in batches.created for c in b]
    assert len(sent) == len(set(sent))                   # adopted, not sent again
    ledger = json.loads((tmp_path / "ledger.json").read_text())
    assert ledger["batches"][0]["id"] == "msgbatch_0" and ledger["batches"][0]["reconciled"]


def test_an_unconfirmed_submission_absent_from_the_list_is_sent_again(tmp_path):
    cases, client = _cases(), _client()
    _submitting(tmp_path, 600, len(_first_round(cases)))
    R.run(cases, ["claude-haiku-5-5"], ["A"], 1, tmp_path, "m", 40.0, client,
          progress=lambda s: None)
    ledger = json.loads((tmp_path / "ledger.json").read_text())
    assert ledger["batches"][0]["status"].startswith("not created")
    assert load_replies(tmp_path / "replies-A.jsonl")


def test_two_candidate_batches_stop_the_run(tmp_path):
    cases, client = _cases(), _client()
    reqs = _first_round(cases)
    at = _submitting(tmp_path, 600, len(reqs))
    batches = client.messages.batches
    for i in range(2):
        batches.create(reqs)
        batches.when[f"msgbatch_{i}"] = datetime.fromisoformat(at) + timedelta(seconds=i + 1)
    with pytest.raises(SystemExit, match="cancel the extra"):
        R.run(cases, ["claude-haiku-5-5"], ["A"], 1, tmp_path, "m", 40.0, client,
              progress=lambda s: None)


def test_a_lost_answer_on_submit_leaves_the_entry_for_reconciling(tmp_path):
    client = _client()

    def lost(requests):
        raise ConnectionError("connection reset")
    client.messages.batches.create = lost
    with pytest.raises(ConnectionError):
        R.run(_cases(), ["claude-haiku-5-5"], ["A"], 1, tmp_path, "m", 40.0, client,
              progress=lambda s: None)
    assert json.loads((tmp_path / "ledger.json").read_text())["batches"][0]["status"] == \
        "submitting"


def test_submit_is_sent_without_automatic_retries():
    seen = {}

    class C:
        def with_options(self, **kw):
            seen.update(kw)
            return self
    R._no_retry(C())
    assert seen == {"max_retries": 0}


def test_stored_replies_count_against_the_cap_after_a_crash(tmp_path):
    cases = _cases()
    R.run(cases, ["claude-haiku-5-5"], ["A"], 1, tmp_path, "m", 40.0, _client(),
          progress=lambda s: None)
    ledger = json.loads((tmp_path / "ledger.json").read_text())
    spent = ledger["spent_usd"]
    ledger["spent_usd"] = 0.0                         # as if the crash came before the write
    (tmp_path / "ledger.json").write_text(json.dumps(ledger))
    assert R.load_ledger(tmp_path, 40.0)["spent_usd"] == pytest.approx(spent)


def test_a_second_run_on_the_same_folder_is_refused(tmp_path):
    with R.RunLock(tmp_path):
        with pytest.raises(SystemExit, match="another run"):
            with R.RunLock(tmp_path):
                pass
    (tmp_path / ".run.lock").write_text("999999")       # a run that no longer exists
    with R.RunLock(tmp_path):
        pass
    assert not (tmp_path / ".run.lock").exists()


def _err(kind):
    """An errored result as the SDK gives it: result.error.error.type."""
    return SimpleNamespace(error=SimpleNamespace(type=kind, message="stand-in"))


class ErrBatches(FakeBatches):
    """`fail(cid, attempt)` returns None (success), a result type, or an API error type."""

    def __init__(self, fail, **kw):
        super().__init__(**kw)
        self.fail, self.seen = fail, {}

    def results(self, bid):
        for res in super().results(bid):
            n = self.seen[res.custom_id] = self.seen.get(res.custom_id, 0) + 1
            kind = self.fail(res.custom_id, n)
            if kind in ("expired", "canceled"):
                res = SimpleNamespace(custom_id=res.custom_id, result=SimpleNamespace(type=kind))
            elif kind:
                res = SimpleNamespace(custom_id=res.custom_id,
                                      result=SimpleNamespace(type="errored", error=_err(kind)))
            yield res


def _err_client(fail, **kw):
    return SimpleNamespace(messages=SimpleNamespace(batches=ErrBatches(fail, **kw)))


def test_a_rejected_request_stops_the_run_and_is_not_stored(tmp_path):
    cases = _cases()
    client = _err_client(lambda cid, n: "invalid_request_error" if "hedged" in cid else None)
    with pytest.raises(R.SetupError):
        R.run(cases, ["claude-haiku-5-5"], ["B"], 1, tmp_path, "m", 40.0, client,
              progress=lambda s: None)
    replies = load_replies(tmp_path / "replies-B.jsonl")
    assert replies and not [r for r in replies.values() if r["case_id"] == "hedged_pct-000"]
    ledger = json.loads((tmp_path / "ledger.json").read_text())
    assert ledger["setup_errors"][0]["count"] == 1


def test_service_failures_are_retried_then_stored_as_failed_calls(tmp_path):
    cases = _cases()
    # hedged fails once (overloaded), then succeeds; reaffirm expires every time
    def fail(cid, n):
        return ("overloaded_error" if "hedged" in cid and n == 1
                else "expired" if "reaffirm" in cid else None)
    client = _err_client(fail)
    R.run(cases, ["claude-haiku-5-5"], ["B"], 1, tmp_path, "m", 40.0, client,
          progress=lambda s: None)
    replies = load_replies(tmp_path / "replies-B.jsonl")
    h = [r for r in replies.values() if r["case_id"] == "hedged_pct-000"]
    assert h and all(r["attempts"] == 2 and r["stop_reason"] == "end_turn" for r in h)
    a = [r for r in replies.values() if r["case_id"] == "reaffirm-000"]
    assert a and all(r["attempts"] == R.MAX_ATTEMPTS and r["stop_reason"] == "error:expired"
                     and r["error"] for r in a)
    rows = score(cases, replies, "B")["claude-haiku-5-5"]
    assert sum(r["call_errors"] for r in rows) == len(a)
    st = R.status(cases, ["claude-haiku-5-5"], ["B"], 1, tmp_path)["claude-haiku-5-5/B"]
    assert st["missing"] == 0 and st["errors"] == len(a) and st["retried"] == len(h) + len(a)


def test_refusals_are_stored_and_read_as_invalid(tmp_path):
    cases = _cases()
    client = _client(stop=lambda cid: "refusal" if "reaffirm" in cid else "end_turn")
    R.run(cases, ["claude-haiku-5-5"], ["B"], 1, tmp_path, "m", 40.0, client,
          progress=lambda s: None)
    replies = load_replies(tmp_path / "replies-B.jsonl")
    ref = [r for r in replies.values() if r["case_id"] == "reaffirm-000"]
    assert ref and all(kind_of(r, "B") == "invalid" for r in ref)
    st = R.status(cases, ["claude-haiku-5-5"], ["B"], 1, tmp_path)["claude-haiku-5-5/B"]
    assert st["refusals"] == len(ref)


def test_a_create_rejected_by_the_api_is_not_left_unconfirmed(tmp_path):
    client = _client()

    def boom(requests):
        exc = RuntimeError("bad request")
        exc.status_code = 400
        raise exc
    client.messages.batches.create = boom
    with pytest.raises(RuntimeError):
        R.run(_cases(), ["claude-haiku-5-5"], ["A"], 1, tmp_path, "m", 40.0, client,
              progress=lambda s: None)
    ledger = json.loads((tmp_path / "ledger.json").read_text())
    assert ledger["batches"][0]["status"].startswith("not created")
    # so a rerun is not blocked as "submitting"
    client.messages.batches = FakeBatches()
    R.run(_cases(), ["claude-haiku-5-5"], ["A"], 1, tmp_path, "m", 40.0, client,
          progress=lambda s: None)


def _api(count=700, stop="end_turn", text=ABSTAIN):
    usage = {"input_tokens": count, "output_tokens": 90}
    msg = SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=stop,
                          model="m", usage=SimpleNamespace(to_dict=lambda: dict(usage)))
    sent = []

    def create(**params):
        sent.append(params)
        return msg
    return SimpleNamespace(
        models=SimpleNamespace(retrieve=lambda m: SimpleNamespace(id=m)),
        messages=SimpleNamespace(count_tokens=lambda **p: SimpleNamespace(input_tokens=count),
                                 create=create, batches=FakeBatches())), sent


def test_check_is_free_and_refuses_prompts_beyond_the_worst_case():
    client, sent = _api(count=800)
    res = R.check(_cases(), ["claude-haiku-5-5"], ["A", "B"], client, progress=lambda s: None)
    assert res["claude-haiku-5-5"]["max_input_tokens"] == 800 and sent == []
    big, _ = _api(count=R.WORST_INPUT_TOKENS)
    with pytest.raises(R.SetupError):
        R.check(_cases(), ["claude-haiku-5-5"], ["A"], big, progress=lambda s: None)


def test_the_canary_sends_one_request_per_model_and_stops_on_a_bad_reply(tmp_path):
    client, sent = _api()
    R.canary(_cases(), list(R.MODELS), tmp_path, 40.0, client, progress=lambda s: None)
    assert len(sent) == 3
    R.canary(_cases(), list(R.MODELS), tmp_path, 40.0, client, progress=lambda s: None)
    assert len(sent) == 3                                      # passed once: not sent again
    bad, _ = _api(stop="max_tokens")
    with pytest.raises(R.SetupError):
        R.canary(_cases(), ["claude-haiku-5-5"], tmp_path / "b", 40.0, bad,
                 progress=lambda s: None)


def test_paid_commands_need_yes_before_the_key_is_read(monkeypatch):
    monkeypatch.setattr(R, "_client", lambda: pytest.fail("key read without --yes"))
    monkeypatch.setattr(R.fz, "frozen", lambda strict=True: {"contracts": ["A", "B"]})
    with pytest.raises(SystemExit, match="Nothing was sent"):
        R.main(["pilot", "--cap", "40"])


def test_the_study_run_needs_the_committed_amendment(tmp_path):
    with pytest.raises(SystemExit):
        R.check_amendment(tmp_path / "AMENDMENT-1.json")


def test_the_amendment_must_match_the_protocol_and_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "_committed", lambda p: True)
    tool, proto = tmp_path / "tool.py", tmp_path / "PROTOCOL.md"
    tool.write_text("x"), proto.write_text("p")
    monkeypatch.setattr(R, "ROOT", tmp_path)
    good = {"files": {"tool.py": R.fz.sha256(tool)},
            "protocol_sha256_amended": R.fz.sha256(proto), "models": list(R.MODELS),
            "settings": {"effort": R.EFFORT,
                         "max_tokens": {m: v["max_tokens"] for m, v in R.MODELS.items()},
                         "thinking": {"claude-haiku-5-5": "disabled",
                                      "claude-sonnet-5-5": "between_tools",
                                      "claude-opus-5-5": "adaptive (cannot be turned off)"}}}
    path = tmp_path / "AMENDMENT-1.json"

    def chk(rec):
        path.write_text(json.dumps(rec))
        return R.check_amendment(path, tool, proto, remote=False)
    assert chk(good)
    for bad in ({**good, "protocol_sha256_amended": "0" * 64},
                {**good, "settings": {**good["settings"], "effort": "high"}},
                {**good, "models": list(R.MODELS)[:2]}):
        with pytest.raises(SystemExit):
            chk(bad)


def test_one_cap_covers_the_pilot_and_the_study(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "PILOT_OUT", tmp_path / "pilot")
    monkeypatch.setattr(R, "STUDY_OUT", tmp_path / "study")
    (tmp_path / "pilot").mkdir()
    (tmp_path / "pilot" / "ledger.json").write_text(json.dumps({"spent_usd": 39.99}))
    other = R.spent_elsewhere(tmp_path / "study")
    assert other == 39.99 and R.spent_elsewhere(tmp_path / "pilot") == 0.0
    client = _client()
    with pytest.raises(R.BudgetExceeded):
        R.run(_cases(), ["claude-sonnet-5-5"], ["A"], 1, tmp_path / "study", "m", 40.0,
              client, progress=lambda s: None, other=other)
    assert client.messages.batches.created == []


def test_each_run_records_its_commit_and_host(tmp_path):
    R.run(_cases(), ["claude-haiku-5-5"], ["A"], 1, tmp_path, "m", 40.0, _client(),
          progress=lambda s: None)
    host = json.loads((tmp_path / "ledger.json").read_text())["runs"][0]
    assert len(host["commit"]) == 40 and host["python"] and "uncommitted" in host
