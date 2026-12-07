# E2 amendment 1: Claude readers, plan (26 Nov 2026)

Tool: `tools/e2_claude_reader.py` (tests: `tests/experiments/test_e2_claude.py`, 25 pass after the review fixes;
full suite rerun before the commit). No frozen file is edited. Nothing is sent until the authors give a yes that
names the cap, and the study run also needs the committed amendment (`data/e2/AMENDMENT-1.json`).

## Models and settings

| Model | Thinking | Effort | max_tokens |
|---|---|---|---|
| claude-haiku-5-5 | disabled | low | 1024 |
| claude-sonnet-5-5 | between_tools (off) | low | 1024 |
| claude-opus-5-5 | adaptive (cannot be turned off) | low | 2048 |

Same text as the local readers (system prompt with the schema shown, user prompt), decoding
constrained to the contract's schema through structured outputs (`maxLength` on `reason` dropped
from the constraint: the API does not take it). No temperature or seed: the models reject them.

## Calls (from the files)

- Pilot: trial 4's notices, 44 messages × 1 repeat × 2 contracts = 88 per model, 264 in all.
- Study: 306 messages × 2 repeats × 2 contracts = 1,224 per model, 3,672 in all.

## Measured before spending (free checks, 26 Nov 2026)

`check --pilot` and `check` (models.retrieve and count_tokens, nothing billed): the key works and
all three model ids exist. Counted input tokens on 32 sample requests per model: mean about 1,605,
max 1,690 (pilot and study alike). Of a typical 1,673: about 1,037 for the prompt text and about
636 for the structured-output constraint. The first estimate (700 to 900) was too low; the worst
case now assumes 2,200 input tokens per request. Dry run of the whole pilot path with a stand-in
service and the frozen mock reader: 88 of 88 replies stored per model, none missing, scored by
`tools/e2_trial_score.py` (go / no-go computed).

## Cost

Prices read 26 Nov 2026 from https://platform.claude.com/docs/en/about-claude/pricing: Haiku 5.5
$0.10 / $0.50, Sonnet 5.5 $2 / $10, Opus 5.5 $4 / $20 per million input / output tokens; the
Batch API halves both. Worst case (every request at 2,200 input tokens and full max_tokens),
from `plan`: pilot $2.87, study $39.86. Expected at the measured 1,610 input tokens: Haiku
$0.14 to $0.30, Sonnet $2.89 to $5.95, Opus $5.78 to $11.90 (150 to 650 output tokens a reply;
Opus thinking is billed as output and is what the pilot measures), so the study is about $9 to
$18 and the pilot under $1. Hard cap: **$40** for the pilot and the study together (one cap over
both ledgers; credit $50, expires about 10 Dec 2026). Backstop: auto-reload off in the Console,
so the account cannot be charged past its balance.

## Gate (experiment-runs)

| Item | Status | Evidence |
|---|---|---|
| Pilot | not done | `pilot --cap 40` on trial 4's notices, all three models, both contracts |
| Hard cap | in code | nothing billed without `--cap` and `--yes`; a batch is sent only if spend so far (pilot and study) + its worst case fits the cap; cost from reported usage; ledger written before each submit (tested) |
| Setup checks | done (free) | key, model ids, counted input tokens (above); repeated at the start of every paid run |
| Canary | in each paid run | one real request per model (a few cents) must end normally and parse before any batch |
| Failures | in code | a request the API rejects stops the run and is not stored (not billed); expired, overloaded or server-side failures are retried, up to 3 attempts, then stored as failed calls; `status` reports missing replies (tested) |
| Resume test | in tests; repeat in the pilot | a submitted batch is collected on restart, never sent again; an unconfirmed submit stops the run (tested). In the pilot: stop the tool while it waits on the first batch, restart, check no batch is sent twice |
| Smoke check | in the pilot | every reply `end_turn`, parsed by the frozen parser; counts of refusals, truncations (`max_tokens`), errors |
| Provenance | in every record | `made_by`, `served_model`, request sent, settings, batch id, submit and end times, protocol hash; PROVENANCE.md marks the replies AI-made |

## Go / no-go for the pilot (trial 4's criteria, decided before the pilot)

`uv run python tools/e2_trial_score.py --token e2-trial-2026-11-25-d --per-category 2 --out results/e2_claude_pilot`

A Claude model counts in H1 and H2 only if it meets trial 4's criteria (a) to (c); otherwise it is
reported as an extra analysis. The authors decide this before the amendment is committed.

## Steps

1. The authors add `ANTHROPIC_API_KEY` to `replication-package/.env` (not committed; never printed).
2. Pilot after a yes naming the cap; report the measured tokens and cost.
3. The authors decide per model: main tests or extra analysis.
4. Write `PROTOCOL.md` amendment section, `DEVIATIONS.md` entry and `AMENDMENT-1.json`; commit and
   push before any study reply exists.
5. Study: `uv run python tools/e2_claude_reader.py study --cap 40 --yes` after the authors' yes
   naming the cap, alongside the local run.
6. Analysis: frozen `e2_cli.analyse` on `results/e2_claude`.
