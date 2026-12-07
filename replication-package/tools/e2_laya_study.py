"""E2 study: the typed reader Laya on the study notices (protocol v2, section 4). Runs only
after the freeze, in Laya's own environment:

    .venv-laya/bin/python tools/e2_laya_study.py [--out results/e2]

Refuses unless the protocol is frozen and unchanged (`e2_freeze.frozen`), the cases file
matches the committed CASES.json, and the installed Laya and its pinned revision are those in
FREEZE.json. Laya answers the three typed questions of `tools/e2_laya_trial.py` (the original
wording; the yes/no question of 26 Nov failed its trial and is not used) once per notice, with
all its messages together, and is read as in that tool. Then a repeat sample of 10% of the
notices (rounded up), drawn with the seed token, is answered again by a freshly loaded model, to
check that the replies repeat. Replies are appended to <out>/replies-laya.jsonl and
<out>/replies-laya-repeat.jsonl; a restart skips notices already stored. AI-made
(<out>/PROVENANCE-laya.md).
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dsoi.experiments import e2_freeze as fz  # noqa: E402
from dsoi.experiments.e2_notices import load, seed_from_token  # noqa: E402

_spec = importlib.util.spec_from_file_location("e2_laya_trial", ROOT / "tools/e2_laya_trial.py")
lt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lt)
lc = lt.lc


def repeat_sample(case_ids: list[str], token: str, share: float) -> list[str]:
    """The notices answered twice: ceil(share * n), drawn with the seed token."""
    rng = np.random.default_rng([seed_from_token(token), 4110])
    k = math.ceil(share * len(case_ids))
    return sorted(rng.choice(sorted(case_ids), size=k, replace=False).tolist())


def answer(agent, cases, store: Path, token: str, meta: dict) -> int:
    done = {json.loads(x)["case_id"] for x in open(store)} if store.exists() else set()
    n = 0
    with open(store, "a") as f:
        for case in cases:
            if case.id in done:
                continue
            qs, options = lc.requests(lt.as_dict(case))["base"]
            rec = {"case_id": case.id, "message_ids": [m for m, _ in case.messages],
                   "token": token, **meta, "condition": "base", "questions": qs,
                   "options": options, "queried_at": dt.datetime.now(dt.UTC).isoformat()}
            try:
                rec["reply"] = agent.predict(lc.state_of(lt.as_dict(case)), qs)
                rec["read"] = lt.read(rec)
            except Exception as exc:     # stored, not retried (protocol section 11): ⊥
                rec.update({"reply": None, "error": f"{type(exc).__name__}: {exc}",
                            "read": {"kind": "abstain", "error": True}})
            f.write(json.dumps(rec, sort_keys=True) + "\n")
            f.flush()
            n += 1
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/e2")
    args = ap.parse_args(argv)
    f = fz.frozen(strict=True)
    token = fz.check_cases(git_token=f["seed_token"])["seed_token"]
    import laya
    import torch
    spec = f["laya"]
    if (f"laya=={laya.__version__}" != spec["package"]
            or laya.PINNED_REVISIONS[spec["repo"]] != spec["revision"]
            or lc.REPO != spec["repo"] or lc.SUBFOLDER != spec["subfolder"]
            or lc.REVISION != spec["revision"]):
        raise SystemExit("laya version, checkpoint or revision differs from FREEZE.json")
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    cases = load(fz.DATA / "cases.jsonl")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    meta = {"model": f"laya:{lc.REPO}/{lc.SUBFOLDER}", "revision": lc.REVISION,
            "laya": laya.__version__, "torch": torch.__version__, "device": device,
            "manifest": f["protocol_sha256"]}
    agent = laya.load(lc.REPO, subfolder=lc.SUBFOLDER, revision=lc.REVISION, device=device)
    n1 = answer(agent, cases, out / "replies-laya.jsonl", token, meta)
    del agent
    ids = set(repeat_sample([c.id for c in cases], token, spec["repeat_check_share"]))
    again = laya.load(lc.REPO, subfolder=lc.SUBFOLDER, revision=lc.REVISION, device=device)
    n2 = answer(again, [c for c in cases if c.id in ids], out / "replies-laya-repeat.jsonl",
                token, meta)
    (out / "PROVENANCE-laya.md").write_text(
        "# Laya replies: AI-made\n\n`replies-laya.jsonl` and `replies-laya-repeat.jsonl` hold "
        f"replies of the typed-decision model Laya ({lc.REPO}, subfolder {lc.SUBFOLDER}, "
        f"revision {lc.REVISION}, package laya {laya.__version__}, device {device}) to the "
        f"notices of `data/e2/cases.jsonl` (seed token {token}), through "
        "`tools/e2_laya_study.py`. No person wrote or edited them.\n")
    print(f"laya: {n1} new replies, {n2} new repeat replies ({len(ids)} in the repeat sample)",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
