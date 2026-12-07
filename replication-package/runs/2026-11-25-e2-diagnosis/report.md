# E2 contract B diagnosis, 25 Nov 2026: report

Written by a Claude subagent (Opus 5.5) and saved here by the main session, which re-checked
cause 1 against the code: `l1_claude.user_prompt` and both contracts' system prompts never name
"delta" or show the output schema, and stored replies' input token counts (about 366 under A)
fit the prompt text alone. Ollama's `format` constrains decoding only. Development data from
one draw of 20 trial notices (token `e2-trial-2026-11-25-b`) and 1 repeat; not evidence. All
replies are AI-made (`PROVENANCE.md`).

## Causes, ranked

1. **The model never sees the schema, and "delta" appears nowhere in the prompt.** The system
   prompt says "Output JSON that matches the schema" but gives none. A's text names only
   `abstain`; B's names `no_change` and `abstain`; `kind` is decoded first, so the model picks
   among the names it has read. Seeded calls reproduce stored replies (6 of 6). B's enum with
   A's prompt (`B_noRule`) matched stored A byte for byte in 64 of 66 replies: the enum has no
   effect, the rule text is the whole A/B difference. One line naming the three kinds
   (`B_kindsListed`) gave delta on 42 of 42 change messages; the schema in the prompt gave 28
   of 28. A is hit too: with the schema in A's prompt, deltas rose from 5 to 14 of 14 (llama)
   and from 0 to 14 of 14 (qwen).
2. **`kind` is decoded before `reason`** (secondary, model-dependent). Reason first raised
   deltas to 12/14 (qwen) and 7/14 (phi4); llama stayed at 0/14.
3. **Misreadings shared by A and B** (comparing with the current state, misread week ranges,
   single weeks given valid_to 50). They limit delta quality but do not cause B's failure.
   Across 84 stored A/B pairs, 58 of 58 A abstentions and 22 of 26 A deltas became no_change.

Ruled out: the state lines (`B_noState`: 27 of 28 still no_change), the enum contents, B's
wording (41 and 39 of 42). Untested: enum order, a two-step format, reason first plus named
kinds, fresh notices, repeats, the Claude backend.

## Ablations (per model: change 14, quiet 4, vague 2, cancelling message 1)

| Variant | Models, calls | Change | Quiet | Vague | Cancel m1 |
|---|---|---|---|---|---|
| B as is (stored) | 3, 0 | no 39, ab 3 | no 10, ab 2 | no 2, ab 4 | no 3 |
| B_noRule (A's prompt, B's enum) | 3, 66 | ab 28, de 13, no 1 | ab 9, de 2, no 1 | ab 6 | ab 2, de 1 |
| B_kindsListed | 3, 66 | de 42 | no 6, de 4, ab 2 | ab 4, de 1, no 1 | de 3 |
| B_schemaInPrompt | llama, qwen, 44 | de 28 | de 4, no 4 | de 3, ab 1 | de 2 |
| B_reasonFirst | 3, 66 | de 19, no 18, ab 5 | no 7, ab 3, de 2 | ab 6 | no 3 |
| B_noState | llama, qwen, 44 | no 27, ab 1 | no 7, ab 1 | ab 3, no 1 | no 2 |
| B_flag (no_change as a boolean) | llama, qwen, 44 | ab 11, de 1, flag 16 | flag 6, ab 2 | flag 2, ab 2 | ab 1, flag 1 |
| A_schemaInPrompt | llama, qwen, 44 | de 28 (stored A: 5) | de 6, ab 2 | de 2, ab 2 | de 2 |

Delta accuracy under B_kindsListed, of 12 scorable messages (weeks exact / value within 5%):
phi4 12 / 9 (stored A: 8 / 6), llama 8 / 5, qwen 3 / 3.

## Redesign options (subagent's)

1. B only: add a neutral line naming the kinds. B then differs from A in two ways, so H1 no
   longer isolates no_change.
2. Show the schema (or name the kinds) in both A and B, keeping e1v2's A as a third arm A0.
   Clean A1/B contrast and a link to e1v2; about 50% more calls; A1 abstains far less, so the
   power simulation built on e1v2's rates may not hold.
3. B only: reason first plus the kinds line (untested combination).
Not recommended: no_change as a flag.

## Consequence beyond E2

e1v2's local-model runs used the same request, so cause 1 probably lowered contract A's delta
rates (raised abstention) there. Those results are reported elsewhere.

## Machine

380 calls (6 reproduction checks, 374 ablations), cap 400; heat peak 1 (fair); swap +353 MB;
models unloaded and Ollama closed.
