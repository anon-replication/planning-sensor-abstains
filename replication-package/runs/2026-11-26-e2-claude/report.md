# E2 amendment 1: Claude readers, pilot report (26 Nov 2026)

## What ran

`tools/e2_claude_reader.py pilot --cap 40 --yes` (author's yes: "yes, pilot with a $40 cap"), on
trial 4's practice notices (token `e2-trial-2026-11-25-d`: 40 notices, 44 messages), one repeat,
contracts A and B, three models through the Message Batches API: claude-haiku-5-5,
claude-sonnet-5-5, claude-opus-5-5 (settings in `plan.md`). Preflight before any spend:
`preflight.json` (free checks, verdict pass) and `preflight-comparison.md` (26-item checklist and
an earlier study's run harness; gaps 7, 8 and 23 put to the author before the study).

Run 1 (`pilot-1.log`): free checks, one canary per model, Haiku's first batch submitted, then the
run was stopped on purpose. Run 2 (`pilot-2.log`): restarted; it collected the batch already
submitted (same id, `msgbatch_018ssBL2E6thGFEZ8A646Zpu`) and sent no batch twice (6 batch ids in
the ledger, all distinct), then finished all three models in two rounds each (80 first
messages, 8 second messages).

## Cost

| | Replies | Cost (batch, from reported usage) | Per reply |
|---|---|---|---|
| Canaries (3, full price) | 3 | $0.0153 | |
| Haiku 5.5 | 88 | $0.0110 | $0.00013 |
| Sonnet 5.5 | 88 | $0.2134 | $0.0024 |
| Opus 5.5 | 88 | $0.4257 | $0.0048 |
| **Total** | 267 | **$0.6654** of the $40 cap | |

Estimate before the run: pilot under $1, worst case $2.87. Output tokens per reply (thinking
included): mean 155 to 180, max 386; Opus at effort low thinks little. **Study projection** at the
pilot's cost per reply, 1,224 replies per model: Haiku $0.15, Sonnet $2.97, Opus $5.92, about
**$9.05**, plus three canaries (about $0.02). Charged amounts are on the Console's billing page;
not checked here.

## Completeness and quality (`status --pilot`)

264 of 264 replies stored (44 per model and contract), none missing; every reply `end_turn`;
0 refusals, 0 truncations, 0 errors, 0 retries; 0 setup errors. Each record's `served_model`
matches its model; no message got the same text from all three models. Reply types:

| | A: delta / abstain | B: delta / no_change / abstain |
|---|---|---|
| Haiku | 34 / 10 | 34 / 6 / 4 |
| Sonnet | 35 / 9 | 34 / 6 / 4 |
| Opus | 35 / 9 | 34 / 6 / 4 |

Sonnet and Opus agree on the reply type of 42 of 44 messages under A and 44 of 44 under B.

## Go / no-go (trial 4's criteria, `tools/e2_trial_score.py`, `results/e2_claude_pilot/v2_summary.json`)

- (a) no_change on quiet notices under B: met for all three (6 each).
- (b) the rule beats both baselines somewhere: met for all six reader-contracts.
- (c) the multi-epoch replay shows both "hedge now" and "wait": **not met for any**. No Claude
  reader is hedged now in any of the 144 settings (`some_keys_hedged_now` 0); keys wait in 36 to
  94 settings. In trial 4, llama (A), qwen (A, B) and Laya showed both at both hedges, and
  phi4 (A, B) and llama (B) at the floor hedge.

Descriptive, not a criterion: the multi-epoch rule is below always_hold in 92 to 108 of 144
settings for the Claude readers, against 26 to 63 for the local readers and Laya in trial 4.

By the rule stated in `plan.md` before the pilot ("a Claude model counts in H1 and H2 only if
it meets trial 4's criteria (a) to (c); otherwise it is reported as an extra analysis"), all
three models go to the extra analysis. The decision is the authors'.

## Outputs (AI-made)

`results/e2_claude_pilot/`: `replies-A.jsonl`, `replies-B.jsonl` (AI-made by the three Claude
models; `PROVENANCE.md`), `ledger.json`, `check.json`, `v2_summary.json`. Practice notices only:
development data, not study evidence.

## Deviations

None from `plan.md`. The canary is the reader's own (allowed by the preflight skill's step 5).

## Code changed after the pilot

The committed reader is not byte-identical to the one that ran the pilot. Changes after it,
from an independent AI review and the preflight comparison: each run records its commit and
machine; an `analyse` command; the batch submitted without automatic retries, and an unanswered
submission matched against the account's batch list; spend recounted from the stored replies on
every start; one run per output folder (lock); the study run checks the amendment's protocol
hash, settings and push; records store no seed (the pilot's records hold a seed that was never
sent). Request building, the settings and the parsing are unchanged, so the pilot's replies and
scores stand.

## Reproduce

    uv run python tools/e2_claude_reader.py pilot --cap 40 --yes
    uv run python tools/e2_claude_reader.py status --pilot
    uv run python tools/e2_trial_score.py --token e2-trial-2026-11-25-d --per-category 2 --out results/e2_claude_pilot

---

# Study run (27 Nov 2026)

## What ran

`tools/e2_claude_reader.py study --cap 40 --yes` (author's yes: "yes, study with a $40 cap",
after the push of b2f0833), on the 275 study notices (306 messages), contracts A and B,
2 repeats, three models, through the Message Batches API; settings as in amendment 1
(`data/e2/AMENDMENT-1.json`). Three runs:

- `study-1.log` (17:57 to 18:10 UTC): free checks, three canaries (all `end_turn`),
  five batches stored; canaries $0.0150; then the submission of Opus's second-message batch (124 requests) ended
  in a connection error (`APIConnectionError`, SSL bad record MAC) with no answer. The ledger
  held it as `submitting`.
- `study-2.log`: restarted within 5 minutes; the reader stopped by design ("less than 5 minutes
  ago") so the account's batch list would be complete.
- `study-3.log` (after 18:15:30 UTC): the batch list held no batch from that submission; the
  entry was marked "not created: absent from the batch list" and the batch was sent once
  (`msgbatch_012JpQ4RZAXTrH69X5UDNWhf`), then stored. Six batches stored, all ids distinct.

## Cost

| | Requests | Cost (batch, from reported usage) |
|---|---|---|
| Canaries | 3 | $0.0150 |
| Haiku 5.5 | 1,224 | $0.1536 |
| Sonnet 5.5 | 1,224 | $2.9478 |
| Opus 5.5 | 1,224 | $5.9028 |
| **Study total** | | **$9.0192** |
| With the pilot ($0.6654) | | **$9.6846** of the $40 cap |

Projection from the pilot: about $9.05 plus canaries. Charged amounts are on the Console's
billing page; not checked here.

## Completeness (`status`)

3,672 of 3,672 replies (612 per model and contract), none missing; every reply `end_turn`;
0 refusals, 0 truncations, 0 errors, 0 retries; 0 setup errors.

## Extra analysis (`analyse`, `results/e2_claude/analysis.json`; counts toward no hypothesis)

The frozen analysis of `e2_cli`, run on the Claude replies. Data checks: 550 case-repeats per
model and contract, none missing; cycles ending before execution 0 to 6.

| Reader | H1-style settings, rule below both baselines (of 24) | Rule − keep, primary H2 setting | Rule below keep (of 288) | Rule − always_hold, primary |
|---|---|---|---|---|
| Haiku B | 12 | 0.000 [0.000, 0.000] | 0 | −0.048 [−0.050, −0.044] |
| Sonnet B | 12 | 0.000 [0.000, 0.000] | 0 | −0.050 [−0.050, −0.050] |
| Opus B | 12 | +0.003 [−0.001, 0.004] | 0 | −0.046 [−0.046, −0.045] |
| Haiku A | 12 | −0.003 [−0.020, 0.007] | 36 | −0.034 [−0.044, −0.021] |
| Sonnet A | 12 | 0.000 [0.000, 0.000] | 0 | −0.050 [−0.050, −0.050] |
| Opus A | 15 | 0.000 [0.000, 0.000] | 0 | −0.029 [−0.045, −0.005] |

Descriptive: under `keep` the Claude readers' primary-setting loss is 0.011 to 0.041 (local
readers: 0.087 to 0.382). The rule queries in 0 to 12% of keys and hedges none at once, so it
mostly coincides with `keep`; it is below `always_hold` at the primary setting for all six.
The one-step settings where the rule is below both baselines are the free-query settings (12),
plus three costly ones for Opus A. Abstentions point to quiet notices (likelihood ratio of
`none` 0.004 to 0.068). Per section 14 this is reported as an extra analysis.

## Outputs (AI-made)

`results/e2_claude/`: `replies-A.jsonl`, `replies-B.jsonl` (AI-made by the three Claude models;
`PROVENANCE.md`), `ledger.json`, `check.json`, `analysis.json`.

## Deviations

None from the amendment. The connection error and the single resend are recorded above and in
the ledger.

## Reproduce

    uv run python tools/e2_claude_reader.py study --cap 40 --yes
    uv run python tools/e2_claude_reader.py status
    uv run python tools/e2_claude_reader.py analyse
