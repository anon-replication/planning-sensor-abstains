# Preflight comparison: E2 Claude reader (26 Nov 2026)

Run: `tools/e2_claude_reader.py` (pilot, then study). Checklist:
`avoid-wasted-runs/references/checklist.md` (26 items). Earlier project read: an earlier study's run harness (its spending guard, runner, restart
wrapper and run notes), read on 26 Nov; not named here, for double-blind review. Free check: `preflight.json` (verdict pass). Canary: the reader's own (step 5 of
the skill allows it), run at the start of the pilot.

| # | Item | New run | Status | Evidence |
|---|---|---|---|---|
| 1 | Estimate before sending | `plan` from the files; counted tokens | present | `plan`, `check` commands |
| 2 | Hard cap in code | worst case of each batch checked before submit; cost from reported usage | present | `run()`, `BudgetExceeded`; test `the_cap_stops_before_a_batch_is_sent` |
| 3 | Confirmation flag | `--yes`, checked before the key is read | present | test `paid_commands_need_yes_before_the_key_is_read` |
| 4 | One record for the study | cap counts pilot and study ledgers together | present | `spent_elsewhere`; test `one_cap_covers_the_pilot_and_the_study` |
| 5 | Worst case uses counted tokens | assumes 2,200; counted max 1,683 | present | `preflight.json`; `WORST_INPUT_TOKENS` |
| 6 | Parallel calls reserve their worst case | a whole batch's worst case is reserved before it is sent | present (batch form) | `run()` |
| 7 | Cost drift stops the run | not implemented | missing | the earlier study: 1.5x after 20 episodes |
| 8 | Backstop outside the code | Console auto-reload not checked | warn | cannot be checked by code |
| 9 | Prices with the date read | pricing page read 26 Nov 2026 | present | `PRICES_SOURCE` |
| 10 | Account errors stop at once | an API error on submit or on the canary ends the run | present | `run()` re-raises; `canary()` |
| 11 | Rejected request = setup error | not stored; run stops | present | `SetupError`; test `a_rejected_request_stops_the_run_and_is_not_stored` |
| 12 | Bounded retries | expired, overloaded, server errors: 3 attempts, then a failed call | present | `RETRYABLE`, `MAX_ATTEMPTS`; test `service_failures_are_retried...` |
| 13 | Consecutive failures = outage | no streak rule; bounded per request | not applicable in this form | batches fail per request |
| 14 | Failures marked | `error` field, `stop_reason error:*` | present | `_record` |
| 15 | Append-only, keyed, half line refused | per contract store; `check_store` | present | `main()` |
| 16 | Batch recorded before submit; collected on restart | ledger `submitting` / `submitted` | present | tests `a_submitted_batch_is_collected...`, `an_unconfirmed_submission_stops_the_run` |
| 17 | Dependent requests in rounds | second messages wait for the first reply | present | test `rounds_never_put_a_dependent_message...` |
| 18 | Interruption tested on the real service | in this pilot | to do | pilot step |
| 19 | Only the intended key billed | `.env` key; refuses `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_BASE_URL` | present | `_client()` |
| 20 | Models pinned | exact ids; `served_model` recorded | present | `_record` |
| 21 | Rejected settings known and recorded | no temperature; thinking per model | present | `sampling_options` in every record |
| 22 | Request text frozen | exact local-reader text | present | test `the_request_carries_the_local_readers_text` |
| 23 | Run host recorded | SDK version per reply; commit, uncommitted changes, machine, OS, Python per run (added after the pilot) | present | `run_host()`; test `each_run_records_its_commit_and_host` |
| 24 | Machine stays up | batches run on the service; the laptop only waits and collects on restart | not needed | item 16 |
| 25 | Status before use | `status` | present | test `service_failures...` |
| 26 | AI-made labelled | `made_by`, PROVENANCE.md | present | `_record`, `provenance()` |

## Gaps

- **7, cost drift.** The cap holds in code whatever the cost per reply. Drift matters for the
  study's approval: the study gets a new yes with the pilot's measured cost per reply.
- **8, backstop.** Auto-reload in the Anthropic Console: only the author can check it.
- **23, host.** Fixed after the pilot: each run records its commit and machine in the ledger.

## Decisions

- 26 Nov 2026, author: "yes, pilot with a $40 cap". The pilot's worst case is $2.87 with the cap
  in code, so gaps 7, 8 and 23 do not change the pilot. They are put to the author before the
  study run.
