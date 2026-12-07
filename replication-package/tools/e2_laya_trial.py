"""E2 pre-freeze trial: the typed reader Laya on trial notices (not the study draw). DRAFT.

    .venv-laya/bin/python tools/e2_laya_trial.py --token e2-trial-2026-11-25-d \
        --per-category 2 --out results/e2_trial4 [--questions yesno]

Laya (package laya 0.4.1, checkpoint convaiinnovations/laya, subfolder typed-decisions,
revision 55cf4c4, zero-shot) answers, per notice (all its messages together), the three typed
questions of the earlier conformance study at the canonical candidate order
(`tools/laya_conformance.requests(...)["base"]`): `start` (no change, or the week a change
to Plant X's capacity begins), `end` (the week it ends) and `cant_tell` (a yes/no companion).
Read as in protocol v2, section 4: no reading (abstention) if P(cant_tell) > 0.5; otherwise the
change probability r = 1 - P(start = "no change") and the scope from the top start to the top
end week. With `--questions yesno` (one-attempt trial of 26 Nov,
`runs/2026-11-26-e2-laya-yesno/plan.md`) a fourth question, CHANGED_Q, asks directly whether the
messages change Plant X's weekly capacity, and r = P(changed = yes); the week questions then give
only the scope. One repeat. Replies are appended to <out>/replies-laya.jsonl; a restart skips
notices already stored. AI-made (PROVENANCE.md in the output folder). Fresh replies only:
nothing from the earlier Laya study is reused.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dsoi.experiments.e2_notices import generate, seed_from_token  # noqa: E402

_spec = importlib.util.spec_from_file_location("laya_conformance",
                                               ROOT / "tools/laya_conformance.py")
lc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lc)


# Fixed before the one-attempt trial (26 Nov 2026); worded like contract B's no_change rule.
CHANGED_Q = {
    "type": "noul",
    "instructions": "Do the messages change Plant X's weekly capacity in any of weeks 40 to 49?",
    "criteria": {
        "false": "No. The messages are about something else, or they confirm the capacity "
                 "already in force.",
        "true": "Yes. At least one message changes Plant X's weekly capacity, even "
                "approximately or in part.",
    },
}


def as_dict(case) -> dict:
    return {"id": case.id, "messages": [list(m) for m in case.messages]}


def read(rec: dict) -> dict:
    """Protocol v2, section 4: abstain, or r and a scope."""
    a = rec["reply"]["answers"]
    if a["cant_tell"]["noul"] > lc.NULL_THRESHOLD:
        return {"kind": "abstain"}
    if "changed" in a:                      # --questions yesno
        r = float(a["changed"]["noul"])
    else:
        r = 1 - float(a["start"]["probabilities"].get(lc.NO_CHANGE, 0.0))
    start, end = a["start"]["choice"], a["end"]["choice"]
    weeks: list[int] = []
    if start != lc.NO_CHANGE:
        s, e = int(start.split()[-1]), int(end.split()[-1])
        weeks = list(range(s, max(s, e) + 1))
    return {"kind": "probabilities", "r": round(r, 6), "scope": weeks}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--token", required=True)
    ap.add_argument("--per-category", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--questions", choices=("base", "yesno"), default="base")
    args = ap.parse_args(argv)
    if not args.token.startswith("e2-trial-"):
        raise SystemExit("trial tokens only before the freeze")
    import laya
    import torch
    if laya.__version__ != "0.4.1" or laya.PINNED_REVISIONS[lc.REPO] != lc.REVISION:
        raise SystemExit("laya version or pinned revision differs from the protocol")
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    store = out / "replies-laya.jsonl"
    done = {json.loads(line)["case_id"] for line in open(store)} if store.exists() else set()
    cases = generate(0, args.per_category, seed_from_token(args.token))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    agent = laya.load(lc.REPO, subfolder=lc.SUBFOLDER, revision=lc.REVISION, device=device)
    n = 0
    with open(store, "a") as f:
        for case in cases:
            if case.id in done:
                continue
            qs, options = lc.requests(as_dict(case))["base"]
            if args.questions == "yesno":
                qs = {**qs, "changed": CHANGED_Q}
            reply = agent.predict(lc.state_of(as_dict(case)), qs)
            rec = {"case_id": case.id, "message_ids": [m for m, _ in case.messages],
                   "token": args.token, "model": f"laya:{lc.REPO}/{lc.SUBFOLDER}",
                   "revision": lc.REVISION, "laya": laya.__version__, "torch": torch.__version__,
                   "device": device,
                   "condition": "base" if args.questions == "base" else "base+changed",
                   "questions": qs, "options": options, "reply": reply,
                   "queried_at": dt.datetime.now(dt.UTC).isoformat()}
            rec["read"] = read(rec)
            f.write(json.dumps(rec, sort_keys=True) + "\n")
            f.flush()
            n += 1
    (out / "PROVENANCE-laya.md").write_text(
        "# Laya replies: AI-made\n\n`replies-laya.jsonl` holds replies of the typed-decision "
        f"model Laya ({lc.REPO}, subfolder {lc.SUBFOLDER}, revision {lc.REVISION}, package "
        f"laya {laya.__version__}) to trial notices from token `{args.token}`, through "
        "`tools/e2_laya_trial.py`. No person wrote or edited them. Pre-freeze trial data, not "
        "study data.\n")
    print(f"laya: {n} new replies, {len(done) + n} stored", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
