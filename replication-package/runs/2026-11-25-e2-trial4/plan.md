# E2 trial run 4, 25 Nov 2026: plan

Fourth pre-freeze trial, the go / no-go trial of protocol v2 (`data/e2/PROTOCOL_DRAFT.md`,
section 13, item 2), run on 25 Nov instead of 27 Nov. Approved by the authors on 25 Nov
("yes, run the trial, 60-minute cap"). Not study data.

## What runs

- Notices: `generate(0, 2, seed_from_token("e2-trial-2026-11-25-d"))`, two per category, 40
  notices, 44 messages. Three message texts repeat earlier trials (fixed template sentences).
  Token `e2-trial-2026-11-25-d` instead of the protocol's `e2-trial-2026-11-27` (run earlier).
- Language-model readers: llama3.1:8b, phi4, qwen2.5:7b-instruct (digests as trial 3), output
  schema shown, contracts A and B, 1 repeat: 44 × 2 × 3 = **264 replies**
  (`tools/e2_trial.py --token e2-trial-2026-11-25-d --per-category 2 --out results/e2_trial4`).
- Typed reader: Laya 0.4.1, revision 55cf4c4, on the Mac's GPU (mps), one call per notice:
  **40 replies** (`tools/e2_laya_trial.py`, same token).
- Scoring afterwards (no model calls): `e2_score`, `e2_decisions`, `e2_epochs` with a pseudo
  split (the first notice of each category calibrates, the second tests).

## Gate

1. Pilot: this trial is the pilot. 2. Hard cap: no spend; **60 minutes of wall time for the
whole run** (the watchdog of each phase gets the minutes left), plus the usual stops on heat
(thermal state serious twice, or critical), swap growth over 4,096 MB from the start, free disk
under 10 GB, 5 or more call errors in the last 10 replies. 3. Resume test: phase 1 stopped after
90 s and restarted; resume check on the 264 language-model replies. 4. Smoke check: in the
report. 5. Provenance: model digests or revision, options, seeds, UTC times; PROVENANCE files
mark all replies AI-made.

## Estimate

Trial 3 took 21 minutes for 264 replies; Laya about 0.2 s per call. **About 25 minutes.**

## Go / no-go (protocol v2, section 13, item 2, stated before the trial)

Go if (a) under B no_change replies appear on quiet notices; (b) the rule chooses something other
than the baseline for at least one reader and change share, with lower loss than both
`accept_keep` and `accept_hold` there; (c) the multi-epoch replay shows both "hedge now" and
"wait" at section 8's linear settings. No-go if the rule coincides with `accept_keep` for every
reader and share, or if (c) needs settings outside section 8.
