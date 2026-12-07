# E2 trial run 2, 25 Nov 2026: report

Plan: `plan.md`. Second pre-freeze trial: contract B's 25 Nov wording (option 1) on fresh
notices (token `e2-trial-2026-11-25-b`; no message text shared with the first trial). Not
study data.

## What ran

- 25 Nov 2026, 12:51 to 12:59 UTC (8 minutes), same machine, `caffeinate -i -s`, Ollama 0.40.3.
- 20 notices, 22 messages, 3 models (llama3.1:8b, phi4, qwen2.5:7b-instruct), contracts A and
  B, 1 repeat: 132 replies, all AI-made (`results/e2_trial2/PROVENANCE.md`). Cost: none.

## Gate

| Item | Status | Evidence |
|---|---|---|
| Pilot | done | 132 of 132 replies, `results/e2_trial2/summary.json` |
| Hard cap | done | no spend; watchdog as in trial 1 (swap measured from the start of the run); no stop fired |
| Resume test | done | phase 1 stopped after 90 s with 41 replies; `resume_check.txt`: PASS (132 of 132) |
| Smoke check | done | 0 call errors, 0 truncations, 0 unparsed replies |
| Provenance | done | as in trial 1; `summary.json` also records contract B's rule text |

## Finding: the new wording did not stop no_change being used on change notices

Reply kinds on change notices (10 cut and 4 increase messages per model):

| Model | A: delta / abstain | B: no_change / delta / abstain |
|---|---|---|
| llama3.1:8b | 5 / 9 | 14 / 0 / 0 |
| phi4 | 9 / 5 | 11 / 0 / 3 |
| qwen2.5:7b-instruct | 0 / 14 | 14 / 0 / 0 |

Under B, 39 of 42 change-notice replies were no_change (first trial, 22 Nov wording: 41 of
42), and again no model wrote a delta under B. All three models gave no_change to the
cancelling message. On the quiet notices B did what it is for: no_change on 4 of 4 (llama3.1,
phi4) and 2 of 4 (qwen2.5), where A gave abstain on 3, 3 and 4 of 4.

The request is as intended: contract B's system prompt and output schema are built by
`E2OllamaBackend.send`, and every reply is valid JSON in that schema. The reasons still compare
the message with the current state ("capacity is already recorded at nominal for every week
including 48"), against the rule's "Judge from the message, not from the current state", and
some misread the weeks ("W41, which is outside ... weeks 40-49"). In every reply `kind` is the
first field generated, so the kind is chosen before the reason is written; this holds under
both contracts.

Two wordings on two draws of 20 notices give the same result. Development data, not evidence.

## Machine

Thermal state 0 or 1 (peak "fair"), no `pmset` warning; swap 11,186 MB at the start, 11,852 MB
at its peak (+666 MB); free disk 34.3 to 35.1 GB; Ollama quit at the end by the script.

## Reproduce

    cd replication-package/runs/2026-11-25-e2-trial2
    swiftc -O thermal.swift -o bin/thermal
    caffeinate -i -s bash run.sh
