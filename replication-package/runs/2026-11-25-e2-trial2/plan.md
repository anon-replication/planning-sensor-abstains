# E2 trial run 2, 25 Nov 2026: plan

Second pre-freeze trial (protocol section 11, item 4): contract B's 25 Nov wording (option 1,
chosen by the authors from three drafts) on fresh notices. Not study data.

## What runs

- Notices: `generate(0, 1, seed_from_token("e2-trial-2026-11-25-b"))`, one per category, 20
  notices, 22 messages; none has the same message text as the first trial's notices.
- Calls: 22 messages × 2 contracts × 3 models × 1 repeat = **132 replies**. Contract A is rerun
  on the new notices so A and B are compared on the same notices.
- Contract B's rule: "If the message reports no change to an allowed predicate (it is about
  something else, or it confirms a value already recorded), return kind="no_change" with a
  reason and no operations. Judge from the message, not from the current state. If the message
  reports a change, even an approximate or partial one, do not use no_change."
- Models, order, runner, driver and watchdog as in the first trial (`../2026-11-25-e2-trial/`),
  output to `results/e2_trial2/`.

## Estimate

- Cost: none (local models).
- Time: the first trial took 8 minutes (3.5 s per reply). If B now yields deltas, B's replies
  get longer, towards contract A's pace: about 8 to 12 minutes.

## Stopping conditions and gate

As in the first trial's plan: thermal state critical, or serious twice in a row; any `pmset`
warning; swap growing more than 4 GB from the start of the whole run; free disk below 10 GB;
more than 90 minutes in a phase; 5 or more call errors in the last 10 replies. The resume test
(stop after 90 s, restart, `resume_check.py`) is repeated. At the end Ollama is quit.

## What to look at

Under B, per model: no_change share on change notices (cut, increase) against the first
trial's 41 of 42; deltas on change notices; no_change and abstain on the quiet notices; the
reply to the cancelling message. One draw of 20 notices: development data, not evidence.
