# E2 trial run 3, 25 Nov 2026: plan

Third pre-freeze trial, after the diagnosis (`../2026-11-25-e2-diagnosis/report.md`): the
local models now see their contract's output schema in the system prompt (commit 05fcb5f).
Contract A = e1v2's system prompt + schema; contract B = A + the 25 Nov no_change rule +
schema. The authors approved this plan on 25 Nov. Not study data.

## What runs

- Notices: `generate(0, 2, seed_from_token("e2-trial-2026-11-25-c"))`, two per category, 40
  notices, 44 messages; no message text shared with the first two trials.
- Calls: 44 messages × 2 contracts × 3 models × 1 repeat = **264 replies**, through
  `tools/e2_trial.py --token e2-trial-2026-11-25-c --per-category 2 --out results/e2_trial3`.
- Models, order, driver, watchdog, stopping conditions and resume test as in trial 2.

## Estimate

Cost none. Time: trials 1 and 2 took 8 minutes for 132 replies; with schemas shown, replies
with deltas are longer (contract A's pace, about 3 to 6 s): **about 15 to 25 minutes**.

## Purpose

Rates under both contracts with the schema shown, per model and stratum: abstention, delta and
no_change on change and quiet notices; false deltas on quiet notices; cancelling message. These
rates feed a re-run of the H1 power simulation (`tools/e2_power.py`, no model calls) before the
freeze. Development data, not evidence.
