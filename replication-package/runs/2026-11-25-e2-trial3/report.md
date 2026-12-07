# E2 trial run 3, 25 Nov 2026: report

Plan: `plan.md`. Output schema shown to the model (commit 05fcb5f); token
`e2-trial-2026-11-25-c`, 2 notices per category (40 notices, 44 messages), 3 models,
contracts A and B, 1 repeat: 264 replies, AI-made (`results/e2_trial3/PROVENANCE.md`). Not
study data.

## Run

13:42 to 14:04 UTC (21 minutes). Gate: 264 of 264 stored, resume check PASS (phase 1 stopped
after 90 s with 16 replies), 0 call errors, 0 truncations, every nu_i marked `@schema-shown`.
Medians per reply: llama3.1 3.0 / 3.1 s, phi4 7.1 / 6.9 s, qwen2.5 3.4 / 3.7 s (A / B).
Thermal state at most 1 (fair), no pmset warning; swap 11,682 MB at the start, 12,941 MB at
the peak (+1,259 MB); no watchdog stop; Ollama quit by the script.

## Finding: with the schema shown, no model abstains on a change notice

Change notices (10 cut + 4 increase messages per notice draw, 28 per model): delta on 28 of
28 for every model under both contracts. Cancelling messages: delta on 2 of 2 for every model
under A; under B, delta except one llama3.1 no_change.

Quiet and vague notices, all three models together (6 replies per category and contract):

| Category | A | B |
|---|---|---|
| other_entity | delta 6 (plant Y, correct) | delta 6 |
| reaffirm | delta 6 (re-asserts 1,000) | no_change 6 |
| out_of_scope | abstain 6 | no_change 4, abstain 2 |
| constraint_change | delta 4, abstain 2 | delta 4, no_change 2 |
| vague | abstain 6 | abstain 5, no_change 1 |
| vague_up | delta 3, abstain 3 | delta 4, abstain 2 |

Consequences for the protocol draft:
- a_c = 0 of 28 per model under both contracts, so Λ̂ = a_c / a_q = 0 under both: an
  abstention now comes only from quiet or vague notices. H1 (Λ̂_B > Λ̂_A) cannot be tested as
  drafted, and the power simulation built on e1v2's rates no longer applies.
- Contract B mainly relabels quiet-notice abstentions as no_change; it did not reduce the
  false deltas on constraint_change (4 under each contract).
- The risk on these notices moves from abstention to readings: deltas on constraint_change
  (no capacity change) and on vague_up (a guessed amount). Delta accuracy on change notices is
  not scored here.

One draw of 2 notices per category and 1 repeat; development data, not evidence.

## Reproduce

    cd replication-package/runs/2026-11-25-e2-trial3
    swiftc -O thermal.swift -o bin/thermal
    caffeinate -i -s bash run.sh
