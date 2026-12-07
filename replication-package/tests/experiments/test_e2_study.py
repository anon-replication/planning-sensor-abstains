"""E2 study tools (protocol v2): the freeze checks, the study sample, the analysis on mock
replies, the Laya cut-off baseline and the Laya repeat sample. No model calls."""

import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from dsoi.experiments import e2_decisions as dec
from dsoi.experiments import e2_epochs as ep
from dsoi.experiments import e2_freeze as fz
from dsoi.experiments.e1v2_run import load_replies
from dsoi.experiments.e2_cli import analyse, planned_ids
from dsoi.experiments.e2_notices import generate, save, seed_from_token, stratum
from dsoi.experiments.e2_run import E2MockBackend, run

ROOT = Path(__file__).resolve().parents[2]
SEED = seed_from_token("e2-test-token-study")
ONE = {k: (v,) for k, v in ep.PRIMARY_SETTING.items()}


def test_study_sample_matches_the_protocol():
    s = fz.STUDY
    cases = generate(s["n_calibration"], s["n_test"], SEED, s["n_test_by_stratum"])
    msgs = sum(len(c.messages) for c in cases)
    assert (len(cases), msgs) == (275, 306)                      # section 3
    test = [c for c in cases if c.split == "test"]
    assert sum(stratum(c) in ("cut", "increase") for c in test) == 91
    assert sum(stratum(c) in ("no_change", "vague") for c in test) == 70
    ids = planned_ids(cases, s["models"], s["contracts"], s["repeats"])
    assert len(ids) == len(set(ids)) == 3672                     # section 4


def _laya_recs(cases, seed=3):
    """Mock typed-reader readings: high r on change notices, low on quiet ones, some abstain."""
    rng = np.random.default_rng(seed)
    out = {}
    for c in cases:
        if rng.random() < 0.1:
            read = {"kind": "abstain"}
        else:
            hi = c.expect == "change"
            r = float(np.clip(rng.normal(0.85 if hi else 0.3, 0.2), 0, 1))
            weeks = sorted(c.truth.get("plant:X", {})) or [40]
            read = {"kind": "probabilities", "r": r, "scope": weeks}
        out[c.id] = {"case_id": c.id, "read": read}
    return out


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    out = tmp_path_factory.mktemp("e2study")
    cases = generate(3, 3, SEED, {"no_change": 4, "cancel": 2})
    for c in "AB":
        run(cases, E2MockBackend(contract=c), ["m"], 2, out / f"replies-{c}.jsonl", "test")
    recs = _laya_recs(cases)
    with open(out / "replies-laya.jsonl", "w") as f:
        for r in recs.values():
            f.write(json.dumps(r) + "\n")
    again = dict(list(recs.items())[:4])
    first = next(iter(again))
    flipped = ({"kind": "probabilities", "r": 0.5, "scope": [40]}
               if again[first]["read"]["kind"] == "abstain" else {"kind": "abstain"})
    again[first] = {**again[first], "read": flipped}
    with open(out / "replies-laya-repeat.jsonl", "w") as f:
        for r in again.values():
            f.write(json.dumps(r) + "\n")
    return cases, out, analyse(cases, out, 100, "e2-test-token-study", ONE)


def test_analysis_reports_every_reader_and_hypothesis(study):
    cases, _, res = study
    assert set(res["readers"]) == {"m/A", "m/B", "laya"} == set(res["vague_variant"])
    n_one = len(dec.settings()) * 3
    for key, r in res["readers"].items():
        assert r["H1"]["settings"] == n_one
        assert 0 <= r["H1"]["supported"] <= n_one
        assert r["H2"]["linear_settings"] == 3                   # one setting, three shares
        assert r["H2"]["primary"] is not None
        m = r["measures"]
        for shares in m["reply_type_share_by_stratum"].values():
            assert sum(shares.values()) == pytest.approx(1.0, abs=1e-3)
        assert all(v > 0 for v in m["likelihood_ratio"].values())
        assert r["cancel"]["case_repeats"] > 0
        if key == "laya":
            assert r["H1"]["baselines"] == ["keep_all", "cutoff_0.5"]
            assert "cutoff_0.5" in next(iter(r["one_step"]["settings"].values()))["mean_loss"]
        else:
            assert r["H1"]["baselines"] == ["accept_keep", "accept_hold"]
            assert r["prop1b"]["hold_equals_keep"] <= r["prop1b"]["no_reading"]
            miss = m["readings_missing_truth"]
            assert miss["missing"] <= miss["readings"]
    assert "false_no_change_rate" in res["readers"]["m/B"]["measures"]
    assert res["laya_repeat"] == {"repeated": 4, "differ": 1,
                                  "differing_notices": [next(iter(_laya_recs(cases)))]}


def test_laya_cutoff_rule_splits_on_r():
    assert dec.laya_cutoff({"reply_type": "middle", "read": {"r": 0.6}}) == "hedge"
    assert dec.laya_cutoff({"reply_type": "middle", "read": {"r": 0.4}}) == "keep"
    assert dec.laya_cutoff({"reply_type": "none", "read": {"kind": "abstain"}}) == "keep"


def test_cutoff_baseline_loss_equals_its_row_by_row_sum(study):
    cases, out, _ = study
    from dsoi.experiments.e2_score import score_laya_case
    recs = {json.loads(x)["case_id"]: json.loads(x) for x in open(out / "replies-laya.jsonl")}
    rows = [score_laya_case(c, recs[c.id]) for c in cases if stratum(c) != "cancel"]
    s = (5.0, "costly", "pessimistic")
    test = dec.Table(rows, dec._ids(rows, "test"), [s], dec.LAYA_TYPES, dec.LAYA_MENU)
    by_hand = sum(dec.loss(r, dec.laya_cutoff(r), s) for r in rows if r["split"] == "test")
    assert dec._policy_sum(test, dec.laya_cutoff, s).sum() == pytest.approx(by_hand)


def _git(d, *args):
    subprocess.run(["git", *args], cwd=d, check=True, capture_output=True)


def test_freeze_refuses_until_committed_and_unchanged(tmp_path):
    data = tmp_path / "e2"
    data.mkdir()
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.invalid")
    _git(tmp_path, "config", "user.name", "t")
    (data / "PROTOCOL.md").write_text("protocol\n")
    digests = {m: f"sha256:{i}" for i, m in enumerate(fz.STUDY["models"])}
    f = fz.write_freeze(digests, "0.0", data=data, root=ROOT)
    assert f["protocol_sha256"] == fz.sha256(data / "PROTOCOL.md")
    assert set(f["files"]) == set(fz.frozen_files(ROOT)) and f["model_digests"] == digests
    for rel in ("src/dsoi/layers/l1_claude.py", "src/dsoi/layers/l1_interpreter.py",
                "src/dsoi/layers/l5_gate.py", "uv.lock", "configs/versions.yaml"):
        assert rel in f["files"]                     # prompts, parser, gates, solver versions
    with pytest.raises(SystemExit):
        fz.write_freeze(digests, "0.0", data=data, root=ROOT)        # written once
    with pytest.raises(SystemExit):
        fz.frozen(data=data, root=ROOT)                              # not committed
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "freeze")
    token = subprocess.run(["git", "log", "-1", "--format=%H"], cwd=tmp_path,
                           capture_output=True, text=True).stdout.strip()
    assert fz.frozen(data=data, root=ROOT)["seed_token"] == token
    # cases: generated from the token, recorded, committed
    cases = generate(1, 1, seed_from_token(token))
    save(cases, data / "cases.jsonl")
    fz.write_cases_record(token, data)
    with pytest.raises(SystemExit):
        fz.check_cases(data)                                         # not committed
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "cases")
    rec = fz.check_cases(data, git_token=token)
    assert rec["cases_sha256"] == fz.sha256(data / "cases.jsonl")
    assert rec["seed_token"] == token and rec["token_matches_history"]
    # a rewritten history gives another token; the recorded one stays in force
    assert not fz.check_cases(data, git_token="0" * 40)["token_matches_history"]
    # a change to the protocol after the freeze
    (data / "PROTOCOL.md").write_text("protocol, edited\n")
    _git(tmp_path, "commit", "-qam", "edit")
    with pytest.raises(SystemExit, match="not in data/e2/DEVIATIONS.md"):
        fz.frozen(data=data, root=ROOT)
    assert fz.frozen(strict=False, data=data, root=ROOT)["changed_since_freeze"] == [
        "data/e2/PROTOCOL.md"]
    # a recorded deviation lets the run go on, and is reported
    (data / "DEVIATIONS.md").write_text("2026-11-30: data/e2/PROTOCOL.md, a typo fixed.\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "deviation")
    g = fz.frozen(data=data, root=ROOT)
    assert g["recorded_deviations"] == ["data/e2/PROTOCOL.md"] and g["seed_token"] == token


def test_laya_repeat_sample_is_seeded_and_ten_percent():
    spec = importlib.util.spec_from_file_location("e2_laya_study",
                                                  ROOT / "tools/e2_laya_study.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ids = [f"c{i:03d}" for i in range(275)]
    a = mod.repeat_sample(ids, "tok", 0.1)
    assert a == mod.repeat_sample(ids, "tok", 0.1) and len(a) == 28 and len(set(a)) == 28
    assert a != mod.repeat_sample(ids, "other", 0.1)


def test_reply_records_keep_the_full_prompt(monkeypatch, tmp_path):
    from dsoi.experiments import e2_run
    from dsoi.layers import l1_ollama
    meta = {"model_digest": "sha256:x"}
    monkeypatch.setattr(l1_ollama, "model_metadata", lambda m, url=None: meta)
    monkeypatch.setattr(l1_ollama, "call", lambda req, url=None: {"text": "{}",
                                                                  "stop_reason": "stop"})
    b = e2_run.E2OllamaBackend(contract="B")
    b.metadata = {"m": meta}
    cases = generate(0, 1, SEED)[:1]
    run(cases, b, ["m"], 1, tmp_path / "r.jsonl", "test")
    rec = next(iter(load_replies(tmp_path / "r.jsonl").values()))
    assert [m["role"] for m in rec["request_messages"]] == ["system", "user"]


def test_exact_reread_replans_so_a_confirmed_rise_is_used():
    from dsoi.experiments.e2_score import as_abstentions, score_case
    cases = [c for c in generate(1, 1, SEED) if c.category in ("inc_absolute", "exact_pct")]
    for c in cases:
        row = score_case(c, as_abstentions(c), "x", "B", 1)
        exact = row["weekly"]["exact"]
        assert exact["violation"] == 0.0 and exact["delivered_share"] == pytest.approx(1.0)
        if c.category == "inc_absolute":            # keep cannot use the rise; exact does
            assert row["decisions"]["keep"]["delivered_share"] < exact["delivered_share"] - 1e-6


def test_rule_estimates_missing_abstention_costs_from_rows_scored_as_abstentions(study):
    from dsoi.experiments.e2_score import score
    cases, out, _ = study
    rows = [r for r in score(cases, load_replies(out / "replies-B.jsonl"), "B")["m"]
            if r["stratum"] != "cancel"]
    # remove every calibration case-repeat with no reading on change notices
    cal = [r for r in rows if not (r["split"] == "calibration" and r["change"]
                                   and r["reply_type"] == "none")]
    s = (5.0, "costly", "pessimistic")
    t = dec.Table(cal, dec._ids(cal, "calibration"), [s])
    rule = dec.fit(t, s, 0.5)
    assert "none/change" in rule["as_abstention"]
    ch = t.change
    keep_c = t.loss_none[("keep", s)][ch].sum() / t.n[ch].sum()
    assert keep_c > 0                       # keep is not free on change notices any more
    for r in rows:
        if r["reply_type"] == "none":
            assert r["decisions_as_none"] == r["decisions"]


def test_a_failed_call_keeps_its_record(monkeypatch, tmp_path):
    from dsoi.experiments import e2_run
    from dsoi.layers import l1_ollama
    meta = {"model_digest": "sha256:x"}
    monkeypatch.setattr(l1_ollama, "model_metadata", lambda m, url=None: meta)

    def boom(req, url=None):
        raise TimeoutError("no reply")
    monkeypatch.setattr(l1_ollama, "call", boom)
    b = e2_run.E2OllamaBackend(contract="A")
    b.metadata = {"m": meta}
    run(generate(0, 1, SEED)[:1], b, ["m"], 1, tmp_path / "r.jsonl", "test")
    rec = next(iter(load_replies(tmp_path / "r.jsonl").values()))
    assert rec["stop_reason"] == "error:TimeoutError" and rec["text"] is None
    for k in ("request_messages", "sampling_options", "runtime_metadata", "queried_at"):
        assert k in rec


def test_server_loss_or_model_change_stops_the_run(monkeypatch, tmp_path):
    import urllib.error

    from dsoi.experiments import e2_run
    from dsoi.layers import l1_ollama
    meta = {"model_digest": "sha256:x"}
    monkeypatch.setattr(l1_ollama, "model_metadata", lambda m, url=None: meta)

    def refused(req, url=None):
        raise urllib.error.URLError(ConnectionRefusedError(61, "refused"))
    monkeypatch.setattr(l1_ollama, "call", refused)
    b = e2_run.E2OllamaBackend(contract="A")
    store = tmp_path / "r.jsonl"
    with pytest.raises(e2_run.RunStop):
        run(generate(0, 1, SEED)[:3], b, ["m"], 1, store, "test")
    assert not store.exists() or not store.read_text().strip()      # nothing stored
    monkeypatch.setattr(l1_ollama, "call", lambda req, url=None: {"text": "{}",
                                                                  "stop_reason": "stop"})
    calls = iter([meta, meta, {"model_digest": "sha256:other"}])
    monkeypatch.setattr(l1_ollama, "model_metadata", lambda m, url=None: next(calls))
    with pytest.raises(e2_run.RunStop, match="digest changed"):
        run(generate(0, 1, SEED)[:3], e2_run.E2OllamaBackend(contract="A"), ["m"], 1,
            tmp_path / "r2.jsonl", "test")


def test_freeze_helpers_see_uncommitted_code_and_unpushed_commits(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.invalid")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "a.py").write_text("x = 1\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "a")
    assert fz.uncommitted(["a.py"], tmp_path) == []
    (tmp_path / "a.py").write_text("x = 2\n")
    assert fz.uncommitted(["a.py"], tmp_path) == ["a.py"]
    token = subprocess.run(["git", "log", "-1", "--format=%H"], cwd=tmp_path,
                           capture_output=True, text=True).stdout.strip()
    assert not fz.on_remote(token, tmp_path)


def test_deviations_must_name_the_exact_path():
    text = "2026-11-30: src/dsoi/experiments/e2_score.py, fix.\n"
    assert fz._named("src/dsoi/experiments/e2_score.py", text)
    assert not fz._named("e2_score.py", text)                       # part of a longer path
    assert not fz._named("src/dsoi/experiments/e2_score", text)


def test_calibration_strata_are_weighted_to_the_test_mix():
    s = fz.STUDY
    cases = generate(s["n_calibration"], s["n_test"], SEED, s["n_test_by_stratum"])
    prim = [c for c in cases if stratum(c) != "cancel"]
    cal = [c for c in prim if c.split == "calibration"]
    test = [c for c in prim if c.split == "test"]
    w = dec.mix_weights([stratum(c) for c in cal], [c.expect == "change" for c in cal],
                        np.ones(len(cal)), [stratum(c) for c in test],
                        [c.expect == "change" for c in test], np.ones(len(test)))
    by = {stratum(c): round(float(x), 4) for c, x in zip(cal, w, strict=True)}
    assert by["no_change"] == pytest.approx(1.2) and by["vague"] == pytest.approx(0.6)
    quiet = np.array([stratum(c) in ("no_change", "vague") for c in cal])
    assert w[quiet].sum() == pytest.approx(quiet.sum())      # class total unchanged
    assert w[~quiet] == pytest.approx(1.0)                    # cut / increase mix already equal


def test_a_stop_drops_the_queued_cases(monkeypatch, tmp_path):
    import urllib.error

    from dsoi.experiments import e2_run
    from dsoi.layers import l1_ollama
    meta = {"model_digest": "sha256:x"}
    monkeypatch.setattr(l1_ollama, "model_metadata", lambda m, url=None: meta)
    calls = {"n": 0}

    def once_refused(req, url=None):
        calls["n"] += 1
        if calls["n"] == 3:
            raise urllib.error.URLError(ConnectionRefusedError(61, "refused"))
        return {"text": "{}", "stop_reason": "stop"}
    monkeypatch.setattr(l1_ollama, "call", once_refused)
    store = tmp_path / "r.jsonl"
    with pytest.raises(e2_run.RunStop):
        run(generate(0, 1, SEED), e2_run.E2OllamaBackend(contract="A"), ["m"], 1, store, "t")
    assert calls["n"] == 3                                    # nothing after the stop
    assert len(store.read_text().splitlines()) == 2


def test_store_with_a_half_written_last_line_is_refused(tmp_path):
    from dsoi.experiments.e2_cli import check_store
    p = tmp_path / "r.jsonl"
    p.write_text('{"a": 1}\n{"b": 2}\n')
    check_store(p)
    p.write_text('{"a": 1}\n{"b": ')
    with pytest.raises(SystemExit, match="incomplete"):
        check_store(p)


def test_deviation_paths_in_common_forms():
    path = "src/dsoi/experiments/e2_score.py"
    for text in (f"Changed {path}.", f"- replication-package/{path}: fix", f"(./{path})",
                 f"`{path}`, a fix"):
        assert fz._named(path, text), text
    assert not fz._named(path, f"{path}x") and not fz._named(path, f"{path}.bak")


def test_mix_weights_keep_class_totals_when_a_stratum_is_missing():
    w = dec.mix_weights(["no_change"] * 4 + ["vague"] * 2, [False] * 6, np.ones(6),
                        ["no_change"] * 3, [False] * 3, np.ones(3))
    assert w.sum() == pytest.approx(6.0)
