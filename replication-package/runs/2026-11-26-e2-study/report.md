# E2 study run, local readers and Laya: report (26 to 27 Nov 2026)

## What ran

`CAP_MIN=360 caffeinate -i -s bash run.sh` in this folder (authors' yes: "yes, local run with a
6-hour cap"), after a restart of the Mac. Protocol v2 (`data/e2/PROTOCOL.md`, amendment 1
recorded in `data/e2/DEVIATIONS.md`), seed token 16dfcda, cases drawn at 40e4035 (275 notices,
306 messages). Readers: llama3.1:8b, phi4, qwen2.5:7b-instruct (Ollama, pinned by digest),
contracts A and B, 2 repeats; Laya, one repeat plus the 10% repeat sample.

- Start 2026-11-27T04:23:10Z; language-model replies done 08:55:04Z; Laya done 08:56:07Z.
  Wall time 4 h 33 min of the 6 h cap. Start delayed about 4 minutes after the yes until the
  load after the restart settled (`prestart.log`).
- Resume test (phase 1 stopped on purpose after 90 s, 24 replies stored, then restarted):
  `resume_check.py` VERDICT: PASS (3672 of 3672 planned ids done); no reply stored twice.
- Pace: llama about 3.3 s per reply, phi4 about 8 s, qwen about 3.3 s. The plan's estimate
  (3.8 to 4.4 h) used trial 4's average across models; phi4 alone was about twice that average.

## Completeness and data checks

| | Replies | Notes |
|---|---|---|
| Language models | 3,672 of 3,672 | 612 per model and contract; 3,671 `stop`, 1 `max_tokens` (llama, A, per_day-005-m0, repeat 2, stored as is); 0 call errors |
| Laya | 275 + 28 repeat | repeat sample: 0 of 28 differ |

Data checks from `analyse` (per reader and contract, 550 case-repeats each; Laya 275): none
missing, 0 failed calls, 0 snapshot mismatches, 0 refused hedges. Cycles ending before execution
(as in e1v2, counted not dropped): llama A 19, B 13; phi4 A 0, B 4; qwen A 102, B 97; Laya 0.
Counterfactual hedges (a hedged reading changed what a later message saw): 28 to 62 per
language-model reader-contract.

Files changed since the freeze: `data/e2/PROTOCOL.md` only, recorded in `DEVIATIONS.md`
(amendment 1). Seed token matches the history.

## Machine

AC power throughout. macOS thermal state "fair" (1) for all but the first five readings, never
"serious" or "critical"; no thermal or performance warning recorded by `pmset`. Swap 0 MB at the
start, at most about 234 MB during the run (stop limit: 4 GB growth). Free disk about 50 GB.
`telemetry.csv` holds every 30 s reading.

## Difference from the frozen host record (for the authors)

`FREEZE.json` records Ollama 0.40.3. The Ollama app updated itself during the restart before the
run (its Info.plist dated 26 Nov 23:19), and the run used **Ollama 0.40.18** (`run.log`: "Ollama
up"). Model digests are unchanged (each record's `nu_i` carries the frozen digest). The protocol
pins models by digest and stops on a digest change; it does not pin the server version, so the
run did not refuse. Trial 4 ran on 0.40.3. A newer server can change sampled replies at the same
seed. Proposed: a `DEVIATIONS.md` entry stating this (authors' decision; not written).

## Headline results (`results/e2/analysis.json`, frozen analysis)

H1 (one step; primary under contract B, and Laya): settings where the rule's loss is below both
baselines (interval of the difference below 0), of 24:

| Reader | B (primary) | A (secondary) |
|---|---|---|
| llama3.1:8b | 24 | 23 |
| phi4 | 19 | 15 |
| qwen2.5:7b-instruct | 21 | 21 |
| Laya (baselines keep_all, cut-off rule) | 24 | |

H2 (several epochs; primary under B): rule minus `keep` at the primary setting, with 95%
case-clustered interval, and the number of the 288 linear-cost settings where the rule is below
`keep`:

| Reader | Rule − keep (primary) | Settings below keep | Beside, no claim: rule below always_hold |
|---|---|---|---|
| llama3.1:8b B | −0.120 [−0.163, −0.078] | 216 | 110 |
| phi4 B | −0.040 [−0.078, −0.007] | 168 | 144 |
| qwen2.5:7b-instruct B | −0.105 [−0.159, −0.059] | 234 | 274 |
| Laya | −0.351 [−0.387, −0.314] | 210 | 58 |
| llama3.1:8b A | −0.102 [−0.140, −0.066] | 196 | 87 |
| phi4 A | −0.033 [−0.071, −0.001] | 142 | 139 |
| qwen2.5:7b-instruct A | −0.140 [−0.213, −0.079] | 236 | 151 |

At the primary setting, the rule is below `always_hold` for phi4 (A, B) and qwen B; not below it
for llama (A, B), qwen A and Laya (Laya: +0.007 [0.003, 0.010]). Share of keys hedged now under
the rule: 0 (Laya, phi4 A) to 0.16; keys waiting: 0.29 to 1.0. The rule equals the exact optimum
(`dp`) at the primary setting for every reader.

Secondary and descriptive measures (vague-truth variant, convex-cost gaps, per-stratum reply
shares, likelihood ratios, cancel) are in `analysis.json`; not summarized here.

## Outputs (AI-made)

`results/e2/`: `replies-A.jsonl`, `replies-B.jsonl` (AI-made by the three local models;
`PROVENANCE.md`), `replies-laya.jsonl`, `replies-laya-repeat.jsonl` (made by Laya;
`PROVENANCE-laya.md`), `output_ids.jsonl`, `planned_ids.txt`, `analysis.json`.

## Deviations from the plan

- Ollama server 0.40.18 instead of the recorded 0.40.3 (above).
- Wall time 4 h 33 min against the 3.8 to 4.4 h estimate (phi4 slower than the trial average);
  inside the cap.
- None other.

## Reproduce

    cd runs/2026-11-26-e2-study && CAP_MIN=360 caffeinate -i -s bash run.sh
    uv run python -m dsoi.experiments.e2_cli analyse
