# One-attempt trial: Laya asked directly whether capacity changed (26 Nov 2026)

Approved by the authors on 26 Nov 2026 ("set up the one-attempt Laya trial"). Written and
committed before any reply exists. Pre-freeze trial data, AI-made, not study data.

## Why

In trial 4 Laya's change probability r = 1 − P(start = "no change") was at least 0.85 on every
notice, quiet ones included, and its top start answer was never "no change" (the earlier
conformance study: none on 28 quiet cases). The start question presupposes a change ("In which
week does the change to Plant X's weekly capacity begin?"), so the wording may cause this. The
language-model readers got the parallel fix in contract B (no_change as a real answer).

## What changes

One added question, `changed`, Laya's yes/no type (`noul`, which returns P(yes)), fixed in
`tools/e2_laya_trial.py` as CHANGED_Q:

- instructions: "Do the messages change Plant X's weekly capacity in any of weeks 40 to 49?"
- no: "No. The messages are about something else, or they confirm the capacity already in
  force."
- yes: "Yes. At least one message changes Plant X's weekly capacity, even approximately or in
  part."

Reading: abstain if P(cant_tell) > 0.5, as before; otherwise r = P(changed = yes); the scope
still comes from the start and end questions, which are unchanged.

## Run

- Fresh token `e2-trial-2026-11-26-laya-yesno`, 5 notices per category: 100 notices (cut 45,
  increase 20, no_change 20, vague 10, cancel 5). None of trial 4's notices is reused as the
  test of the fix.
- Laya 0.4.1, `convaiinnovations/laya`, subfolder typed-decisions, revision 55cf4c4, Apple GPU
  (mps), one repeat. Under a minute of compute; no paid service; `nice -n 10`.
- `.venv-laya/bin/python tools/e2_laya_trial.py --token e2-trial-2026-11-26-laya-yesno
  --per-category 5 --out results/e2_laya_yesno --questions yesno`

## Pass rule (fixed now; `check.py`)

Quiet = the no_change stratum; change = the cut and increase strata. Among notices Laya reads:
PASS iff more than half of the quiet notices have r < 0.8 AND more than half of the change
notices have r > 0.8, AND Laya abstains on at most half of each group. Otherwise FAIL.

## What follows

- **One attempt.** No second wording, threshold or bin is tried whatever the result.
- PASS: E2 uses the four questions and r = P(changed = yes); protocol sections 4 and 5 are
  updated and the change is recorded with this trial as its reason.
- FAIL: E2 uses the original three questions as decided on 26 Nov (option 1), and the paper
  reports that Laya carried no change signal even when asked directly.
- Either way the result goes into the protocol's trial record and the papers say the E2 Laya
  questions were chosen after a trial.
