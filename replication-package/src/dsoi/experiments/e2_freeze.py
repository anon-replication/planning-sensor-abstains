"""E2 freeze: write and check data/e2/FREEZE.json (protocol v2, section 3). Standard library only,
so the Laya environment can import it too.

FREEZE.json holds the SHA-256 of PROTOCOL.md and of every file that makes, reads or scores the
study's data (`frozen_files`: all of src/dsoi, the scenario files, configs/versions.yaml, the
dependency lock, and the Laya tools), the sample sizes, the models with their Ollama digests,
the contracts, the repeats, the Laya reader, and the host. The seed token is the full hash of
the commit that last changed FREEZE.json: it cannot be known when the protocol is written, and
anyone with the repository can check it with `git log -1 --format=%H -- data/e2/FREEZE.json`.
`generate` draws the cases from that token once and writes CASES.json (the cases file's SHA-256
and the token), committed before any model call; every later step reads the token from
CASES.json, so a rewrite of the git history cannot change the vague-truth draw or the Laya
repeat sample (a token that no longer matches the history is reported).

Checks: `run` refuses when PROTOCOL.md, a frozen file or the cases file differs from what was
frozen, unless the changed path is named in DEVIATIONS.md (protocol section 11), where each
change after the freeze is recorded with its date and reason; FREEZE.json itself is never
edited after its commit. `analyse` reports every difference instead of refusing.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import platform
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # replication-package
DATA = ROOT / "data" / "e2"
RESULTS = ROOT / "results" / "e2"

# Besides all of src/dsoi and the scenario files: what the run and the analysis also read.
EXTRA_FILES = ("configs/versions.yaml", "pyproject.toml", "uv.lock", "tools/e2_laya_study.py",
               "tools/e2_laya_trial.py", "tools/laya_conformance.py",
               "tools/laya_requirements.txt")


def frozen_files(root: Path = ROOT) -> list[str]:
    """Every file whose content can change the notices, the prompts, the parsing, the
    scoring or the analysis, relative to `root`."""
    files = [p for p in (root / "src" / "dsoi").rglob("*.py") if "__pycache__" not in p.parts]
    files += [p for p in (root / "scenarios").rglob("*") if p.is_file()
              and "__pycache__" not in p.parts and p.name != ".DS_Store"]
    files += [root / rel for rel in EXTRA_FILES]
    return sorted(str(p.relative_to(root)) for p in files)

# Protocol v2 values (sections 3, 4 and 12), written into FREEZE.json by `write_freeze`.
STUDY = {
    "n_calibration": 5, "n_test": 7, "n_test_by_stratum": {"no_change": 14, "cancel": 14},
    "models": ["llama3.1:8b", "phi4", "qwen2.5:7b-instruct"], "contracts": ["A", "B"],
    "repeats": 2, "temperature": 0.7,
    "laya": {"package": "laya==0.4.1", "repo": "convaiinnovations/laya",
             "subfolder": "typed-decisions",
             "revision": "55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851",
             "repeats": 1, "repeat_check_share": 0.1},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git(*args, cwd: Path = DATA) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                          check=True).stdout.strip()


def _host(ollama_version: str | None) -> dict:
    def sysctl(key):
        try:
            return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except Exception:
            return None
    return {"machine": sysctl("hw.model"), "chip": sysctl("machdep.cpu.brand_string"),
            "memory_bytes": sysctl("hw.memsize"), "os": platform.platform(),
            "python": platform.python_version(), "ollama": ollama_version}


def write_freeze(model_digests: dict[str, str], ollama_version: str | None,
                 data: Path = DATA, root: Path = ROOT) -> dict:
    """Write FREEZE.json once. The authors commit it; that commit's hash is the seed token."""
    path, protocol = data / "FREEZE.json", data / "PROTOCOL.md"
    if path.exists():
        raise SystemExit("data/e2/FREEZE.json exists; the protocol is frozen once")
    if not protocol.exists():
        raise SystemExit("data/e2/PROTOCOL.md is needed (the draft renamed at the freeze)")
    missing = sorted(set(STUDY["models"]) - set(model_digests))
    if missing:
        raise SystemExit(f"no Ollama digest for {missing}")
    f = {"frozen": dt.date.today().isoformat(), "protocol_sha256": sha256(protocol),
         "files": {rel: sha256(root / rel) for rel in frozen_files(root)},
         **STUDY, "model_digests": {m: model_digests[m] for m in STUDY["models"]},
         "host": _host(ollama_version)}
    path.write_text(json.dumps(f, indent=1, sort_keys=True) + "\n")
    return f


def uncommitted(files: list[str], root: Path = ROOT) -> list[str]:
    """Frozen files with changes git has not committed (the freeze must hash committed code)."""
    out = _git("status", "--porcelain", "--", *files, cwd=root)
    return sorted(line.split(maxsplit=1)[1] for line in out.splitlines() if line.strip())


def on_remote(token: str, cwd: Path = DATA) -> bool:
    """Whether the freeze commit is on a remote branch, so it cannot be amended unseen before
    the cases are drawn from it."""
    return bool(_git("branch", "-r", "--contains", token, cwd=cwd))


def freeze_commit(data: Path = DATA) -> str:
    """The hash of the commit that last changed FREEZE.json; it and PROTOCOL.md must be
    unchanged since."""
    if _git("status", "--porcelain", "--", "FREEZE.json", "PROTOCOL.md", cwd=data):
        raise SystemExit("FREEZE.json or PROTOCOL.md has uncommitted changes; "
                         "commit the freeze first")
    token = _git("log", "-1", "--format=%H", "--", "FREEZE.json", cwd=data)
    if not token:
        raise SystemExit("FREEZE.json is not committed; commit the freeze first")
    return token


def differences(f: dict, data: Path = DATA, root: Path = ROOT) -> list[str]:
    """Files whose SHA-256 differs from FREEZE.json (PROTOCOL.md first)."""
    out = []
    if sha256(data / "PROTOCOL.md") != f["protocol_sha256"]:
        out.append("data/e2/PROTOCOL.md")
    out += [rel for rel, d in f["files"].items()
            if not (root / rel).exists() or sha256(root / rel) != d]
    return out


def recorded_deviations(data: Path = DATA) -> str:
    """DEVIATIONS.md's text; it must be committed to count."""
    path = data / "DEVIATIONS.md"
    if not path.exists():
        return ""
    if _git("status", "--porcelain", "--", "DEVIATIONS.md", cwd=data):
        raise SystemExit("commit data/e2/DEVIATIONS.md first")
    return path.read_text()


def _named(path: str, text: str) -> bool:
    """Whether DEVIATIONS.md names this exact path (not as part of a longer path), relative to
    replication-package, optionally written from the repository root or with ./, and possibly
    followed by punctuation."""
    pat = (rf"(?<![\w./-])(?:replication-package/|\./)?{re.escape(path)}"
           rf"(?![\w/-]|\.\w)")
    return re.search(pat, text) is not None


OVERRIDES = ("DSOI_SCENARIOS", "DSOI_VERSIONS")     # would point away from the frozen files


def frozen(strict: bool = True, data: Path = DATA, root: Path = ROOT) -> dict:
    """FREEZE.json with the seed token from git. strict (for runs): refuse on a difference
    that DEVIATIONS.md does not name; always return the differences (`changed_since_freeze`)
    and the recorded ones (`recorded_deviations`)."""
    path = data / "FREEZE.json"
    if not path.exists() or not (data / "PROTOCOL.md").exists():
        raise SystemExit("protocol not frozen: data/e2/PROTOCOL.md and FREEZE.json are needed")
    f = json.loads(path.read_text())
    set_vars = [v for v in OVERRIDES if os.environ.get(v)]
    if strict and set_vars:
        raise SystemExit(f"unset {', '.join(set_vars)}: the run reads the frozen files only")
    changed = differences(f, data, root)
    dev = recorded_deviations(data)
    unrecorded = [c for c in changed if not _named(c, dev)]
    if strict and unrecorded:
        raise SystemExit("changed since the freeze and not in data/e2/DEVIATIONS.md: "
                         + ", ".join(unrecorded))
    return {**f, "seed_token": freeze_commit(data), "changed_since_freeze": changed,
            "recorded_deviations": [c for c in changed if _named(c, dev)]}


def write_cases_record(token: str, data: Path = DATA) -> dict:
    rec = {"cases_sha256": sha256(data / "cases.jsonl"), "seed_token": token}
    (data / "CASES.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    return rec


def check_cases(data: Path = DATA, git_token: str | None = None) -> dict:
    """The cases file must match the committed CASES.json; returns that record, with
    `token_matches_history` when the token from git is given."""
    cases, rec_path = data / "cases.jsonl", data / "CASES.json"
    if not cases.exists() or not rec_path.exists():
        raise SystemExit("data/e2/cases.jsonl and CASES.json are needed (run `generate`)")
    if _git("status", "--porcelain", "--", "cases.jsonl", "CASES.json", cwd=data):
        raise SystemExit("commit data/e2/cases.jsonl and CASES.json before any model call")
    rec = json.loads(rec_path.read_text())
    if sha256(cases) != rec["cases_sha256"]:
        raise SystemExit("data/e2/cases.jsonl differs from CASES.json")
    if git_token is not None:
        rec = {**rec, "token_matches_history": git_token == rec["seed_token"]}
    return rec
