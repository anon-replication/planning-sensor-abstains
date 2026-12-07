# E2 study run: plan (written 26 Nov 2026, before the freeze)

Nothing here runs until the authors freeze the protocol, the cases are generated and committed,
and the authors give a yes that names the wall-time cap. Protocol: `data/e2/PROTOCOL.md`. The folder is renamed to `runs/<date>-e2-study/` on the day it runs.

## Calls

- Language models: 306 messages × 2 repeats × 2 contracts × 3 models = **3,672 replies**
  (`e2_cli.planned_ids`; tested in `tests/experiments/test_e2_study.py`).
- Laya: 275 notices + a repeat sample of 28 (10%, rounded up) = **303 calls**.
- Paid services: none. Local Ollama 0.40.3 and Laya on the Apple GPU. Cost: $0 (electricity).

## Time

Trial 4's measured pace on this machine (26 Nov, all three models, both contracts): 115
replies in 7 minutes in run 2 (3.7 s per reply) and 139 in 10 minutes in run 1 (4.3 s, with
Docker open). At 3.7 to 4.3 s: **3.8 to 4.4 hours** for the language models; Laya about
2 minutes plus two model loads. Proposed cap: **360 minutes** (`CAP_MIN=360`), for the authors
to approve. Not in the estimate: a slower thermal state over a longer run, and the extra
length of the 2-message notices.

## Gate (experiment-runs)

| Item | Status | Evidence |
|---|---|---|
| Pilot | done on trial notices | trial 4 (264 replies, both contracts, all models, `runs/2026-11-25-e2-trial4/`) and the Laya trials, same backend and scoring code; the study runner adds only the frozen-input checks and the stored prompt (tested) |
| Hard cap | wall time, not money | no spend; the watchdog stops at the cap, on heat, swap growth over 4 GB, free disk under 10 GB, or 5 call errors in the last 10 replies |
| Resume test | in the run itself | phase 1 stops the run after 90 s and restarts it; `resume_check.py` after phase 2 |
| Smoke check | done in the trials | trial 4: 264 of 264 replies ended with `stop`, none empty, no call errors |
| Provenance | in every record | model, Ollama digest, sampling options, seed, protocol hash (manifest), UTC time, the full prompt (`request_messages`); `PROVENANCE.md` and `PROVENANCE-laya.md` mark the replies AI-made |

## Machine

AC power; lid open; `caffeinate -i -s`; Docker and other large programs closed (trial 4 run 1
stopped on swap growth with Docker's 8 GB virtual machine open); free disk at least 10 GB
(29 GB free on 26 Nov).

## Steps after the authors' yes

1. `uv run python -m dsoi.experiments.e2_cli freeze`, then the authors commit `PROTOCOL.md` and
   `FREEZE.json` (the commit's hash is the seed token).
2. `uv run python -m dsoi.experiments.e2_cli generate`, then commit `cases.jsonl` and
   `CASES.json`.
3. `cd runs/<date>-e2-study && CAP_MIN=360 caffeinate -i -s bash run.sh`
4. `uv run python -m dsoi.experiments.e2_cli analyse` (no model calls), then `report.md`.
