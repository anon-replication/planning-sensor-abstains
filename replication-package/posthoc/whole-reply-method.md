# Whole-reply replay: method (written 7 Dec 2026, before any result was computed)

**Status:** post hoc and exploratory. The frozen protocol fixed per-key responses, and the paper says "The study did not evaluate whole-reply responses." Stored replies only, no model calls. AI-made design and code (Claude), for the author to review.

## What changes from the study's per-key rule

The study's replay (`e2_epochs.py`) gives each key (plant-week) the reply's value for that week only. After a reply that shows the week as stored, the key's posterior is s·π/(s·π + 1 − π).

The whole-reply rule (Corollary 1, `theory/check_whole_reply.py`) reads every week of the reply:
- **The reply shows a difference on some week.** Only a fresh reply can, so the reply is fresh and reveals every week. A week that differs gets the exact release (loss E + h(d)). A week that does not differ is kept (loss K).
- **The reply shows every week as stored.** This happens with probability Q = s + (1 − s)·P0, where P0 is the probability that no week differs. The week's posterior is s·π/Q, which is lower than under per-key reading. Keep or hedge by the same comparison as the study.

Expected loss of key k on a reply at period d, from calibration estimates:

R_k(d) = π(1−s)(A_E + h(d)) + (1−s)(1−π−P0)·B_K + min{ sπA_K + (Q−sπ)B_K , sπA_H + (Q−sπ)B_H + Q·h(d) }.

This reduces to the theory check's formula when B_K = 0. Hedge time (0 or the lock), lock choice, query decision (summed estimated savings over keys greater than κ) and everything else follow the study's rule unchanged.

## Estimating the joint probability P0

- The joint model enters only through P0 (Corollary 1). Every other estimate is the study's own, per (reply type, names the week, week) cell, with the frozen pooling.
- **Estimate:** P0 per reply type, from calibration: the weighted share of calibration case-repeats of that type in which no week differs (`differs` = 0 in all ten weeks). The weights are the study's (deployment change share p, strata mixed to the test shares).
- **Feasibility:** a valid joint model needs P0 ≤ 1 − π_k for each key. Cell estimates π_k are conditioned more finely than P0 (on the week and on whether the reply names it), so the estimates can be inconsistent. Each key uses min(P0, 1 − π_k). When the clip binds, that key gets no benefit from the whole reply, which is the conservative direction.

## Realised loss on test case-repeats

The stored data hold, for each test case-repeat, whether each of the ten weeks differs. So "the reply would show a difference somewhere" is known exactly: anyD = max_k D_k. For an arrival at d, the realised loss of key k is

(1−s)·[anyD ? (D_k(E_k + h(d)) + (1−D_k)K_k) : a_d] + s·a_d,

where a_d is the realised loss of the stored-branch choice (keep K or hedge H + h(d)). It is computed as an exact expectation over arrival and staleness, as in the study.

## Assumptions

1. Staleness is one event for the whole reply: a stale reply repeats every stored week. This is the paper's model.
2. A fresh reply is exact for every week, including weeks the reading did not name. The study makes the same assumption per week.
3. P0 depends on the reply type only, not on which weeks the reply names or on the reader's other outputs.
4. Calibration and test splits, pooling, weights, bootstrap (test notices resampled within strata, calibration fixed) and grid are the study's.

## Limitations, stated before the results

- **Post hoc.** The rule's form was fixed by the theory, not tuned on test; but the choice to run this comparison, and the P0 estimator, were made after the results were known.
- **Generated notices.** "Differs" comes from the generator's ground truth. The reliability of "no difference shown" depends on generated notices, and in this data no-change reports were never wrong.
- **Coarse P0.** P0 by reply type ignores week structure. A finer joint model could gain more, or could overfit the small cells.
- **No real replies.** A real authoritative system might not return every week, or might return them at different times. The replay assumes one reply covering all ten weeks.
- **Checks:** with P0 forced to 1 − π_k and the fresh-change branch switched off, the code must reproduce the study's per-key rule loss exactly. Done in the script (assert).

## Correction (added 7 Dec 2026, after the results)
The second bullet above says the posterior s·π/Q "is lower than under per-key reading". That is wrong. P0 ≤ 1 − π gives Q ≤ sπ + 1 − π, so the whole-reply posterior after an all-stored reply is **at least** the per-key one. An all-stored reply is more likely to be stale when other weeks could have changed. In the paper's two-week example it is 0.4 against 1/3. The gain from the whole reply comes from the branch where a change is shown, which reveals every week. The code implements the formula, not the sentence, so no result is affected. This error was found while explaining why Laya's post-reply choices hedge more under the whole reply (`whole_reply_mechanism.out`).
