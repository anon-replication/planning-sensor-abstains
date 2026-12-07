"""Pass rule of the one-attempt Laya yes/no trial (plan.md), written before any reply exists.

    uv run python runs/2026-11-26-e2-laya-yesno/check.py

Quiet notices = the no_change stratum; change notices = the cut and increase strata. Among the
notices Laya reads (no abstention):
  PASS iff more than half of the quiet notices have r < 0.8 AND more than half of the change
  notices have r > 0.8, AND Laya abstains on at most half of each group.
Otherwise FAIL. Vague and cancel notices are reported, not judged. Also reported: r from the
original wording (1 - P(start = "no change")), from the same replies.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from dsoi.experiments.e2_notices import generate, seed_from_token, stratum  # noqa: E402

TOKEN, PER_CATEGORY = "e2-trial-2026-11-26-laya-yesno", 5
STORE = ROOT / "results/e2_laya_yesno/replies-laya.jsonl"
HIGH = 0.8


def main() -> int:
    cases = {c.id: c for c in generate(0, PER_CATEGORY, seed_from_token(TOKEN))}
    recs = [json.loads(line) for line in open(STORE)]
    assert {r["case_id"] for r in recs} == set(cases), "replies do not cover the planned notices"
    by = {}
    for r in recs:
        st = stratum(cases[r["case_id"]])
        base_r = 1 - float(r["reply"]["answers"]["start"]["probabilities"].get("no change", 0.0))
        by.setdefault(st, []).append((r["read"], base_r))
    out = {}
    for st, rows in sorted(by.items()):
        read = [x["r"] for x, _ in rows if x["kind"] == "probabilities"]
        out[st] = {"notices": len(rows), "abstained": len(rows) - len(read),
                   "r_below_0.8": sum(v < HIGH for v in read),
                   "r_above_0.8": sum(v > HIGH for v in read),
                   "mean_r_yesno": round(sum(read) / len(read), 4) if read else None,
                   "mean_r_original_wording": round(sum(b for _, b in rows) / len(rows), 4)}
    q, ch = out["no_change"], {k: sum(out[s][k] for s in ("cut", "increase"))
                               for k in ("notices", "abstained", "r_above_0.8")}
    q_read, ch_read = q["notices"] - q["abstained"], ch["notices"] - ch["abstained"]
    tests = {
        "quiet: more than half of read notices r < 0.8": q["r_below_0.8"] > q_read / 2,
        "change: more than half of read notices r > 0.8": ch["r_above_0.8"] > ch_read / 2,
        "quiet: abstentions at most half": q["abstained"] <= q["notices"] / 2,
        "change: abstentions at most half": ch["abstained"] <= ch["notices"] / 2,
    }
    verdict = "PASS" if all(tests.values()) else "FAIL"
    res = {"token": TOKEN, "per_category": PER_CATEGORY, "by_stratum": out, "tests": tests,
           "verdict": verdict}
    (STORE.parent / "check.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
