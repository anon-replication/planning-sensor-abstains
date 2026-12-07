# E2 trial run, 25 Nov 2026: plan

Pre-freeze trial (protocol section 11) and the pilot for the full E2 run. Not study data.

## What runs

- Notices: `generate(0, 1, seed_from_token("e2-trial-2026-11-25"))`, one per category:
  absolute-000, atleast_pct-000, cancel-000, conflict-000, constraint_change-000, exact_pct-000,
  hedged_pct-000, inc_absolute-000, inc_exact_pct-000, inc_hedged_pct-000, inc_overtime-000,
  other_entity-000, out_of_scope-000, per_day-000, reaffirm-000, scope_relative-000,
  two_entities-000, upto_pct-000, vague-000, vague_up-000. 20 notices, 22 messages (conflict and
  cancel have two each).
- Calls: 22 messages × 2 contracts × 3 models × 1 repeat = **132 replies**.
- Models (local Ollama, digests pinned per call): llama3.1:8b, phi4, qwen2.5:7b-instruct, in
  that order, one at a time, each unloaded when its turn ends.
- Code: `tools/e2_trial.py` through `e2_run.run` (the study's runner); driver `run.sh`, wrapped
  in `caffeinate -i -s`; watchdog `watchdog.py`.
- Output: `results/e2_trial/` (replies-A.jsonl, replies-B.jsonl, summary.json, PROVENANCE.md).

## Estimate

- Cost: none (local models).
- Time: e1v2's measured medians on this Mac (results/e1v2/replies.jsonl) are 24 s (qwen2.5),
  6 s (llama3.1) and 11 s (phi4) per reply: 44 × (25.5 + 5.4 + 12.1) s mean ≈ 32 min, plus model
  loading and the 90 s resume test: **about 35 to 40 minutes**. Not yet measured for E2's
  prompts (contract B's prompt is one rule longer).
- Left out: model load times, any slowdown from heat.

## Stopping conditions (watchdog, every 30 s)

- macOS thermal state critical (3), or serious (2) on two checks in a row;
- any thermal or performance warning recorded by `pmset -g therm`;
- swap in use growing by more than 4 GB from the start (8.7 GB in use at the start);
- free disk below 10 GB (37.7 GB free at the start);
- more than 90 minutes in a phase;
- 5 or more call errors among the last 10 replies.

On a stop: the trial is ended, the models are unloaded, Ollama is quit, and the reason is
written to `STOPPED.txt`. At the end in every case, Ollama is quit (it was not running before).

## Gate (for the full run; the trial is the pilot)

1. Pilot: this trial; the ids are listed above. Done once `summary.json` exists.
2. Hard cap: no money is spent; the caps are the wall time and the stops above, in code.
3. Resume test: phase 1 is stopped on purpose after 90 s and restarted; `resume_check.py` must
   pass (`resume_check.txt`).
4. Smoke check: from `summary.json`: parse failures (invalid), errors, truncations, and the
   reply kinds per stratum and contract.
5. Provenance: every record holds the model, nu_i with the digest, the Ollama metadata, the
   sampling options and seed, the manifest (hash of PROTOCOL_DRAFT.md, marked "trial"), the
   contract and the UTC query time; `PROVENANCE.md` marks the replies as AI-made.

## Machine

Apple M4 Pro, 24 GB memory, on AC power, lid open.
