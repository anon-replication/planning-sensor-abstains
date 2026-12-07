# E2 trial run, 25 Nov 2026: report

Plan: `plan.md`. Pre-freeze trial and pilot for the full E2 run. Not study data.

## What ran

- 25 Nov 2026, 07:12 to 07:20 UTC (8 minutes), Apple M4 Pro, 24 GB, AC power, under
  `caffeinate -i -s`; Ollama 0.40.3.
- 20 notices (one per category, token `e2-trial-2026-11-25`), 22 messages, 3 models
  (llama3.1:8b, phi4, qwen2.5:7b-instruct), contracts A and B, 1 repeat: 132 replies.
- Cost: none (local models).

## Gate

| Item | Status | Evidence |
|---|---|---|
| Pilot | done | 132 of 132 replies, `results/e2_trial/summary.json` |
| Hard cap | done | no spend; watchdog stops on heat, swap, disk, time, errors; none fired |
| Resume test | done | phase 1 stopped after 90 s with 37 replies stored; restart requested none of them again; `resume_check.txt`: PASS (132 of 132, no duplicates) |
| Smoke check | done | 0 call errors, 0 truncations (every stop reason "stop"), 0 replies that failed to parse as a contract kind; but see "Finding" |
| Provenance | done | each record: model, nu_i with digest, Ollama metadata, sampling options, seed, manifest `trial:691046c97faf5760`, contract, UTC query time; `results/e2_trial/PROVENANCE.md` marks all replies AI-made |

## Time per reply

| Model | Contract A median (s) | Contract B median (s) |
|---|---|---|
| llama3.1:8b | 3.0 | 1.0 |
| phi4 | 6.0 | 3.6 |
| qwen2.5:7b-instruct | 2.2 | 1.7 |

457 s of model time for 132 replies, 3.5 s per reply on average, well below the e1v2 medians
(6 to 24 s) the plan used. The full run (3,672 replies) would take about 3.5 to 4 hours at this
pace, not 15. Short replies make the pace fast: under B most replies were a one-line no_change.
If B is changed so that models write deltas, the pace moves toward contract A's.

## Finding: contract B's no_change is used as a catch-all

Reply kinds on change notices (10 cut and 4 increase messages per model):

| Model | A: delta / abstain | B: no_change / delta / abstain |
|---|---|---|
| llama3.1:8b | 4 / 10 | 14 / 0 / 0 |
| phi4 | 8 / 6 | 13 / 0 / 1 |
| qwen2.5:7b-instruct | 0 / 14 | 14 / 0 / 0 |

Under B, 41 of 42 change-notice replies were no_change: a silent miss, where the plan keeps the
old capacity and no response to abstention can catch it. No model wrote a single delta under
B. The cancelling message of the cancel notice also got no_change from all three models (the
cut then stays in force). The system prompt the runner sends is contract B's as the protocol states it
(printed from the code; requests themselves are not stored); reasons given include "Capacity reduction not yet applied to Plant X" and "Message
does not affect allowed predicates in any planning week".

Consequence for the study: with B as worded, H1 cannot be tested in the way the protocol
intends (B removes abstentions on change and quiet notices alike), and H2 would report a
silent-miss rate near 100%. This is a result about this wording, on 14 change messages per
model and one draw; it is development data, not evidence.

## Machine

- Thermal state: 0 (nominal) on 6 checks, 1 (fair) on 10, never 2 (serious); `pmset` recorded
  no thermal or performance warning.
- Swap in use: 8,731 MB at the start, 12,859 MB at its peak, a rise of 4,128 MB. The watchdog's
  limit was a 4,096 MB rise, but it measured from the start of each phase (10,051 MB at the
  restart), so it did not stop the run. Fixed after the run: `run.sh` now passes the swap at the
  start of the whole run (`--swap-baseline-mb`). Swap was already high before the trial (other
  applications), and stays at about 12.6 GB after it.
- Free disk: 37.6 GB at the start, 34.4 GB at the end.
- Ollama: `osascript` quit was refused (the app answers with a dialog), so the server stayed up,
  idle with no model loaded, until its processes were ended by hand at about 07:30 UTC. Fixed:
  `run.sh` now ends the processes directly.

## Deviations from the plan

- Duration 8 minutes, not 35 to 40 (faster replies).
- The swap stop was measured per phase, not from the start (above).

## Outputs

- `results/e2_trial/replies-A.jsonl`, `replies-B.jsonl` (AI-made), `summary.json`,
  `planned_ids.txt`, `output_ids.jsonl`, `PROVENANCE.md`.
- `runs/2026-11-25-e2-trial/run.log`, `telemetry.csv`, `resume_check.txt`.

## Reproduce

    cd replication-package/runs/2026-11-25-e2-trial
    swiftc -O thermal.swift -o bin/thermal
    caffeinate -i -s bash run.sh

Contract B's rule was reworded later on 25 Nov (trial 2, `../2026-11-25-e2-trial2/`), so this
trial reproduces only from commit 9a0017c, which has the 22 Nov wording. A rerun skips stored replies; to repeat the trial from scratch, move `results/e2_trial/` aside
first (outputs are never deleted).
