"""E2 (ICAPS-27 study) command line, protocol v2. No step here runs before the authors freeze.

    uv run python -m dsoi.experiments.e2_cli dry-run       # mock readers, no model call
    uv run python -m dsoi.experiments.e2_cli freeze        # writes FREEZE.json (authors commit)
    uv run python -m dsoi.experiments.e2_cli generate      # cases.jsonl + CASES.json
    uv run python -m dsoi.experiments.e2_cli run           # every model under A and B (Ollama)
    .venv-laya/bin/python tools/e2_laya_study.py           # Laya, in its own environment
    uv run python -m dsoi.experiments.e2_cli analyse       # -> results/e2/analysis.json

`freeze` needs data/e2/PROTOCOL.md (the draft renamed) and a running Ollama server with the
three models pulled; it reads their digests (no model call) and writes FREEZE.json once
(`e2_freeze`). `generate` needs the freeze committed: the seed token is that commit's hash,
written with the cases file's SHA-256 to CASES.json. `run` needs the cases committed, and
refuses if the protocol, a frozen file (unless named in DEVIATIONS.md), the cases, or a
model's digest differs from what was frozen; every step after `generate` takes the token from
CASES.json. Replies are appended to results/e2/replies-{A,B}.jsonl, one model at a time (A,
then B, then the model is unloaded); a stored reply is never requested again, so a stopped run
resumes. `analyse` reports every file changed since the freeze.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from dsoi.experiments import e2_epochs as ep
from dsoi.experiments import e2_freeze as fz
from dsoi.experiments import e2_study as st
from dsoi.experiments.e1v2_run import load_replies
from dsoi.experiments.e2_notices import (
    generate,
    load,
    save,
    seed_from_token,
    stratum,
    vague_variant,
)
from dsoi.experiments.e2_run import E2MockBackend, E2OllamaBackend, RunStop, run, unload
from dsoi.experiments.e2_score import score, score_laya_case

RESULTS = fz.RESULTS


def planned_ids(cases, models, contracts, repeats) -> list[str]:
    return [f"{c}|{m}|{case.id}|{k}|{case.id}-m{i}" for m in models for c in contracts
            for case in cases for k in range(1, repeats + 1) for i in range(len(case.messages))]


def check_store(path: Path) -> None:
    """A store's last line must be a whole record: a hard stop in the middle of a write would
    leave half a line, which the resume cannot read. The run then stops for the authors, who
    move the line aside as a recorded deviation (section 11)."""
    if not path.exists() or not path.stat().st_size:
        return
    with open(path, "rb") as fh:
        fh.seek(max(0, path.stat().st_size - (1 << 16)))
        tail = fh.read().decode("utf-8", "replace").splitlines()
    try:
        json.loads(tail[-1])
    except (ValueError, IndexError):
        raise SystemExit(f"{path}: the last line is incomplete; move it aside (a recorded "
                         "deviation) before the run resumes") from None


def write_ids(out: Path, cases, models, contracts, repeats) -> None:
    """Files for the resume check: the planned ids, and one id per stored reply."""
    (out / "planned_ids.txt").write_text(
        "\n".join(planned_ids(cases, models, contracts, repeats)) + "\n")
    with open(out / "output_ids.jsonl", "w") as fh:
        for c in contracts:
            store = out / f"replies-{c}.jsonl"
            if store.exists():
                for line in store.read_text().splitlines():
                    r = json.loads(line)
                    fh.write(json.dumps({"id": f"{c}|{r['model']}|{r['case_id']}|{r['repeat']}|"
                                               f"{r['message_id']}"}) + "\n")


def provenance(out: Path, token: str) -> None:
    (out / "PROVENANCE.md").write_text(
        "# E2 study replies: AI-made\n\n"
        "Every reply in `replies-A.jsonl` and `replies-B.jsonl` was made by a local language "
        "model (made_by: the `model` and `nu_i` fields of each record, with the Ollama digest in "
        "`runtime_metadata`) through `dsoi.experiments.e2_cli run`, on the notices of "
        f"`data/e2/cases.jsonl` (seed token {token}). No person wrote or edited "
        "them. `replies-laya*.jsonl` (if present) hold replies of the typed reader Laya; see "
        "`PROVENANCE-laya.md`.\n")


def analyse(cases, out: Path, draws: int, token: str, grid=None, repeats: int = 2) -> dict:
    """Score every store in `out` and run the study analysis (no model calls). `token` seeds
    the vague-truth variant (section 6.4): the seed token of the freeze."""
    variant = [vague_variant(c, seed_from_token(token)) for c in cases]
    res: dict = {"readers": {}, "vague_variant": {}}
    for contract in ("A", "B"):
        path = out / f"replies-{contract}.jsonl"
        if not path.exists():
            continue
        replies = load_replies(path)
        for model, rows in score(cases, replies, contract).items():
            key = f"{model}/{contract}"
            res["readers"][key] = st.reader(rows, draws=draws, grid=grid,
                                            expected=len(cases) * repeats)
            vrows = score(variant, replies, contract)[model]
            res["vague_variant"][key] = st.sensitivity(vrows, draws=draws, grid=grid)
            print(key, "done", flush=True)
    lpath = out / "replies-laya.jsonl"
    if lpath.exists():
        recs = {json.loads(x)["case_id"]: json.loads(x) for x in open(lpath)}
        rows = [score_laya_case(c, recs[c.id]) for c in cases if c.id in recs]
        res["readers"]["laya"] = st.reader(rows, laya=True, draws=draws, grid=grid,
                                           expected=len(cases))
        vrows = [score_laya_case(c, recs[c.id]) for c in variant if c.id in recs]
        res["vague_variant"]["laya"] = st.sensitivity(vrows, laya=True, draws=draws, grid=grid)
        rpath = out / "replies-laya-repeat.jsonl"
        if rpath.exists():
            again = {json.loads(x)["case_id"]: json.loads(x) for x in open(rpath)}
            res["laya_repeat"] = st.laya_repeat(recs, again)
        print("laya done", flush=True)
    res["cases"] = {"notices": len(cases), "by_stratum": {s: sum(stratum(c) == s for c in cases)
                                                         for s in sorted({stratum(c)
                                                                          for c in cases})}}
    return res


def dry_run(draws: int = 50) -> dict:
    """Mock readers on a small draw, through scoring and the analysis, in a temporary folder."""
    cases = generate(1, 1, seed_from_token("e2-dry-run"), {"no_change": 2, "cancel": 1})
    grid = {k: (v,) for k, v in ep.PRIMARY_SETTING.items()}
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        for contract in ("A", "B"):
            n = run(cases, E2MockBackend(contract=contract), ["mock"], 1,
                    out / f"replies-{contract}.jsonl", "dry-run")
            print(f"contract {contract}: {n} mock replies")
        return analyse(cases, out, draws, "e2-dry-run", grid, repeats=1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dry-run")
    sub.add_parser("freeze")
    sub.add_parser("generate")
    r = sub.add_parser("run")
    r.add_argument("--models", nargs="+", default=None)
    r.add_argument("--contracts", nargs="+", default=None, choices=["A", "B"])
    a = sub.add_parser("analyse")
    a.add_argument("--draws", type=int, default=2000)
    args = ap.parse_args(argv)

    if args.cmd == "dry-run":
        res = dry_run()
        print(json.dumps({k: v["H1"] for k, v in res["readers"].items()}, indent=1))
        return 0

    if args.cmd == "freeze":
        from dsoi.layers import l1_ollama
        digests = {m: l1_ollama.model_metadata(m)["model_digest"] for m in fz.STUDY["models"]}
        try:
            import urllib.request
            base = l1_ollama.OLLAMA_URL.rsplit("/api/", 1)[0]
            version = json.loads(urllib.request.urlopen(f"{base}/api/version",
                                                        timeout=10).read())["version"]
        except Exception:
            version = None
        dirty = fz.uncommitted(fz.frozen_files())
        if dirty:
            raise SystemExit("commit these frozen files before the freeze: " + ", ".join(dirty))
        f = fz.write_freeze(digests, version)
        print(json.dumps(f, indent=1, sort_keys=True))
        print("Next: the authors commit data/e2/PROTOCOL.md and FREEZE.json and push that "
              "commit; then `generate`.")
        return 0

    f = fz.frozen(strict=args.cmd != "analyse")
    cases_file = fz.DATA / "cases.jsonl"
    if args.cmd == "generate":
        if cases_file.exists():
            raise SystemExit("data/e2/cases.jsonl exists; it is generated once")
        if not fz.on_remote(f["seed_token"]):
            raise SystemExit("push the freeze commit first: the cases are drawn from a commit "
                             "that is already public to the repository's remote")
        cases = generate(f["n_calibration"], f["n_test"], seed_from_token(f["seed_token"]),
                         f.get("n_test_by_stratum"))
        save(cases, cases_file)
        rec = fz.write_cases_record(f["seed_token"])
        print(f"seed token (freeze commit) {f['seed_token']}")
        print(f"{len(cases)} cases, sha256 {rec['cases_sha256']}")
        print("Next: commit data/e2/cases.jsonl and CASES.json; then `run`.")
        return 0

    rec = fz.check_cases(git_token=f["seed_token"])
    token = rec["seed_token"]
    if not rec["token_matches_history"]:
        print(f"note: the git history now gives {f['seed_token']}; CASES.json's token {token} "
              "is used", flush=True)
    cases = load(cases_file)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.cmd == "analyse":
        res = analyse(cases, RESULTS, args.draws, token, repeats=f["repeats"])
        res.update({"protocol_sha256": f["protocol_sha256"], "seed_token": token,
                    "token_matches_history": rec["token_matches_history"],
                    "cases_sha256": rec["cases_sha256"],
                    "changed_since_freeze": f["changed_since_freeze"],
                    "recorded_deviations": f["recorded_deviations"]})
        (RESULTS / "analysis.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
        for k, v in res["readers"].items():
            print(k, "H1", v["H1"]["supported"], "of", v["H1"]["settings"],
                  "| H2", v["H2"]["rule_below_keep"], "of", v["H2"]["linear_settings"])
        return 0

    models = args.models or f["models"]
    contracts = args.contracts or f["contracts"]
    for c in contracts:
        check_store(RESULTS / f"replies-{c}.jsonl")
    provenance(RESULTS, token)
    write_ids(RESULTS, cases, models, contracts, f["repeats"])
    for model in models:
        for c in contracts:
            backend = E2OllamaBackend(contract=c, temperature=f["temperature"])
            backend.prepare([model])
            if backend.metadata[model]["model_digest"] != f["model_digests"][model]:
                raise SystemExit(f"{model}: Ollama digest differs from FREEZE.json")
            try:
                n = run(cases, backend, [model], f["repeats"], RESULTS / f"replies-{c}.jsonl",
                        f["protocol_sha256"], progress=lambda s: print(s, flush=True))
            except RunStop as stop:
                write_ids(RESULTS, cases, models, contracts, f["repeats"])
                print(f"run stopped, nothing stored for the current message: {stop}", flush=True)
                return 2
            print(f"{model} contract {c}: {n} new replies", flush=True)
            write_ids(RESULTS, cases, models, contracts, f["repeats"])
        unload(model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
