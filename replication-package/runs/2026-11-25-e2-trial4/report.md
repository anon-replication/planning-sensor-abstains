# E2 trial run 4, 25 to 26 Nov 2026: report

Plan: `plan.md`. The go / no-go trial of protocol v2, approved by the authors with a 60-minute
cap. Pre-freeze trial data, AI-made (`results/e2_trial4/PROVENANCE.md`,
`PROVENANCE-laya.md`), not study data.

## What ran

- **Run 1**, 26 Nov 2026, 01:41 to 01:51 UTC (10 minutes). Stopped by the watchdog at
  01:51:41 UTC: swap grew by 4,563 MB (limit 4,096) while phi4 (9.1 GB) answered under contract
  B, with Docker's virtual machine (8 GB) running alongside. 139 of 264 replies stored. The
  stop note is kept in `STOPPED-run1.txt`. As agreed, nothing restarted until the authors
  were back.
- **Run 2**, 26 Nov 2026, 04:20 to 04:30 UTC (9 minutes), after the authors approved quitting
  Docker (its six containers from other projects were stopped with it). Same script, which
  resumed from the stored replies: phase 1 resume test (stopped on purpose after 90 s, 149
  replies), phase 2 to 264 of 264, `resume_check.py`: PASS (264 of 264 planned ids, no
  duplicates), then Laya: 40 of 40 notices.
- Both runs: Apple M4 Pro, AC power, `caffeinate -i -s`, Ollama 0.40.3, token
  `e2-trial-2026-11-25-d`, 40 notices, 44 messages, models llama3.1:8b, phi4,
  qwen2.5:7b-instruct under contracts A and B, one repeat. Run 2: thermal state 0 on 8 checks
  and 1 on 10, never serious; no `pmset` warning; swap fell from 13,776 to 10,788 MB.
- Replies: every one ended with stop reason `stop`; none empty; no call errors. Laya printed
  a package warning that one temperature in the checkpoint is out of range and was clipped to
  0.5, so its confidence on the affected entries is uncalibrated.

## Scoring (no model calls; `tools/e2_trial_score.py`, `results/e2_trial4/v2_summary.json`)

Pseudo split: the first notice of each category calibrates, the second tests (19 test notices
per reader once cancel is set aside). Intervals: bootstrap over notices, 300 draws. One
calibration notice per category: every interval below is wide, and the trial was designed to
test the pipeline and the go / no-go criteria, not to estimate effects.

**One step, primary setting** (λ = 5, costly queries, pessimistic environment q = 0.5, s = 0.5,
p = the test share): mean loss per test case-repeat.

| Reader | Rule's choice (reading / no_change / none) | Rule | accept_keep | accept_hold | confirm_all |
|---|---|---|---|---|---|
| llama3.1, A | confirm / confirm / hold_nothing | 0.68 | 1.15 | 1.15 | 0.66 |
| llama3.1, B | confirm / confirm / keep | 0.87 | 1.10 | 1.36 | 0.75 |
| phi4, A | confirm / confirm / keep | 0.19 | 0.29 | 0.29 | 0.21 |
| phi4, B | hedge / accept / keep | 0.17 | 0.55 | 0.55 | 0.34 |
| qwen2.5, A | hedge / hedge / hedge | 0.41 | 0.66 | 0.66 | 0.44 |
| qwen2.5, B | hedge / hedge / keep | 0.55 | 0.56 | 0.56 | 0.34 |

The rule is below accept_keep and accept_hold for all six, but every interval of the
difference includes 0. It is not reliably below confirm_all: confirm_all is lower for llama3.1
A and B and for qwen2.5 B (0.34 against 0.55).

Laya (types low / middle / high / none): the rule confirms every type, loss 1.24, against
keep_all 2.38 and hedge_all 2.16 (difference −0.92, [−1.41, −0.43]). Laya's change probability
r was at least 0.85 on all 38 notices it read (2 abstentions) and its top start answer was
never "no change", quiet notices included; the earlier conformance study found the same (no
"no change" answer on its 28 quiet cases). So every Laya reading falls in the "high" bin and
the per-type rule reduces to one response.

**Several epochs, primary setting** (ρ = 0.5, s = 0.2, linear c = 0.002, κ = 0.05, λ = 5,
zero-output hedge): mean loss per key.

| Reader | Rule | keep | always_hold | oracle | rule − always_hold |
|---|---|---|---|---|---|
| llama3.1, A | 0.270 | 0.338 | 0.213 | 0.068 | +0.057 [−0.008, 0.179] |
| llama3.1, B | 0.224 | 0.238 | 0.146 | 0.040 | +0.077 [−0.024, 0.240] |
| phi4, A | 0.073 | 0.103 | 0.092 | 0.020 | −0.018 [−0.026, −0.011] |
| phi4, B | 0.134 | 0.128 | 0.106 | 0.020 | +0.028 [−0.049, 0.156] |
| qwen2.5, A | 0.243 | 0.420 | 0.247 | 0.123 | −0.004 [−0.018, 0.010] |
| qwen2.5, B | 0.152 | 0.186 | 0.122 | 0.024 | +0.030 [−0.028, 0.115] |
| Laya | 0.278 | 0.666 | 0.221 | 0.008 | +0.057 [−0.013, 0.183] |

The rule is below keep for six of seven (phi4 B is the exception, +0.006 [0.000, 0.013]). It is
below always_hold only for phi4 A, ties it for qwen2.5 A, and is above it, within noise, for
the other five. Across the 144 multi-epoch settings, the rule beats always_hold in 26 (Laya)
to 63 (phi4 A). **This is the main warning from the trial for H2**: in the primary setting
waiting is cheap and a confirmation usually arrives before the lock time, so always_hold is
hard to beat, and with one calibration notice per category the rule sometimes skips a query
where waiting paid.

## Go / no-go (criteria stated before the trial)

| Criterion | Result |
|---|---|
| (a) under B, no_change on quiet notices | met: llama3.1 6, phi4 7, qwen2.5 3 |
| (b) rule differs from the baseline and beats accept_keep and accept_hold somewhere | met for all seven primary readers (six language-model sets and Laya) |
| (c) both "hedge now" and "wait" at the linear settings | zero-output hedge: llama3.1 A, qwen2.5 A and B, Laya; floor hedge: all seven |

All three criteria are met. Two warnings for the authors before the freeze: the multi-epoch
rule does not beat always_hold in the primary setting for most readers (H2), and Laya's
readings carry no change signal on these notices.

## Fixes made during scoring (after run 1)

- `e2_epochs`: the exact optimum (`dp`) broke ties between hedging now and waiting toward
  hedging now while the rule waits; both now prefer waiting on ties, and they then agree
  exactly at linear cost, as Proposition 4 says.
- `tools/e2_trial_score.py`: readers with an incomplete reply set are skipped and listed.

## Outputs

- `results/e2_trial4/replies-A.jsonl`, `replies-B.jsonl`, `replies-laya.jsonl` (AI-made),
  `planned_ids.txt`, `output_ids.jsonl`, `v2_summary.json`; this folder: `run.log`,
  `telemetry.csv`, `STOPPED-run1.txt`, `resume_check.txt`.

## Reproduce

    cd replication-package/runs/2026-11-25-e2-trial4 && caffeinate -i -s bash run.sh
    cd replication-package && uv run python tools/e2_trial_score.py \
        --token e2-trial-2026-11-25-d --per-category 2 --out results/e2_trial4
