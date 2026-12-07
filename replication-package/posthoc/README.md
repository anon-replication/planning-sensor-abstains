# Post hoc analyses (added after the results were known)

None of these analyses is in the frozen protocol (`data/e2/PROTOCOL.md`). All use the stored replies only, with no model calls. They were designed and coded with an AI assistant (Claude) and reviewed by the authors. Each script asserts that it reproduces the study's stored rule loss before it computes anything new. Run from the replication package root with its environment, for example `python -I posthoc/signal_query_grid.py . posthoc/signal_query_grid.csv`.

| Script | Output | What it shows |
|---|---|---|
| `signal_query_grid.py`, `summarize_signal_query.py` | `signal_query_grid.csv`, `signal_query_breakdown.out` | Rule vs a policy without calibration (always-hold, but keep on a no-change report), all 288 linear settings |
| `no_change_reliability.py` | `no_change_reliability.out` | No-change reports on notices with a changed week (none in this sample) |
| `baselines_sensitivity.py` | `baselines_sensitivity.out` | Pooling threshold 1/5/10/20/no week split; abstention-only policies |
| `cell_counts.py` | `cell_counts.out` | Calibration cell occupancy |
| `timing_grid.py` | `timing_grid.out` | Full rule vs forced waiting after a query |
| `whole_reply.py`, `whole_reply_mechanism.py` | `whole_reply_grid.csv`, `whole_reply_summary.out`, `whole_reply_mechanism.out` | Whole-reply responses (method in `whole-reply-method.md`, written before the results, with a dated correction) |

Intervals are classified at full precision (7 Dec 2026; earlier drafts rounded to five decimals first, which moved Phi-4's free-confirmation count from 8 to 9). Intervals are 95% bootstrap intervals over test notices, with calibration fixed as in the study. "Inconclusive" means the interval includes zero; equivalence was not tested.

## Rule vs the policy without calibration (paper, Results, "Several epochs")

Primary setting, rule minus policy:

| Reader | Difference [95% CI] |
|---|---|
| Llama | +0.013 [+0.007, +0.019] |
| Phi-4 | −0.008 [−0.015, +0.002], inconclusive |
| Qwen | −0.007 [−0.016, +0.004], inconclusive |

For Laya the policy is identical to always-hold, because Laya never reported "low".

Settings where the rule had lower / inconclusive / higher loss:

| Reader | Paid confirmation (144) | Free confirmation (144) | All 288 |
|---|---|---|---|
| Llama | 90 / 33 / 21 | 0 / 36 / 108 | 90 / 69 / 129 |
| Phi-4 | 131 / 13 / 0 | 0 / 135 / 9 | 131 / 148 / 9 |
| Qwen | 136 / 8 / 0 | 130 / 14 / 0 | 266 / 22 / 0 |
| Laya | 58 / 32 / 54 | 0 / 81 / 63 | 58 / 113 / 117 |

These comparisons do not isolate calibration from the rest of the rule (query decision, hedge timing, lock choice). No ablation separating them was run.

## Whole-reply responses

Primary setting, whole-reply minus per-key rule:

| Reader | Difference [95% CI] |
|---|---|
| Llama | −0.0008 [−0.0020, 0.0000] |
| Phi-4 | 0.0000 |
| Qwen | 0.0000 |
| Laya | +0.0071 [+0.0019, +0.0128] |

Over the 288 settings (lower / inconclusive / higher): Llama 5/278/5, Phi-4 0/288/0, Qwen 0/286/2, Laya 24/216/48. The largest relative reduction was 1.2–4.5%.

The per-key rule rarely hedged after a reply showing the week as stored, which leaves little for the whole reply to change. For Laya, the per-type estimate of P0 led to extra hedging that lost. A finer joint model was not tried.

## Frozen replay vs corrected model (added 7 Dec 2026)

The registered results are `results/e2/analysis.json`. They are produced by the frozen replay, which re-releases a key after every fresh reply that shows a change. The paper's corrected model lets the planner keep instead when keeping costs less in the revealed state: the fresh-change term is E[min{h(t), ℓ_K} | change].

`corrected_replay.py` → `corrected_replay.out` reruns the several-epoch analysis under that model:
- the realised loss on a fresh change is min(K, E + h(d)) for every policy that queries;
- the rule plans with the calibration mean of min(K, E + h(d)) over changed weeks.

The frozen numbers are printed beside the corrected ones, and the registered file is unchanged. Results:
- No primary-setting conclusion changes.
- The largest change in a mean loss is 0.009.
- Qwen's free-confirmation settings in which the rule is below always-hold fall from 130 to 63. Against the calibration-free policy they also fall from 130 to 63.

## Controlled ablations (added 7 Dec 2026)

`ablations.py` → `ablations.csv`, `ablations.out` (frozen replay). Each contrast changes one component of the rule:
- selective vs unconditional querying;
- calibrated vs fixed post-query responses;
- calibrated vs reply-type query choice;
- reply-type selectivity alone;
- hedging at once vs waiting;
- whole reply vs per key;
- the rule vs the calibration-free policy and vs keep.

How the intervals are computed:
- Settings averages (144 paid, 144 free) use the same test-notice bootstrap draws for every setting, so their intervals carry the dependence between settings.
- "Nested" lines resample calibration notices and refit the rule (500 draws, primary setting).

`variance_split.py` → `variance_split.out` gives the share of each contrast's variation explained by reader, fee and the other setting factors.

Headline: averaged over the 144 paid settings, choosing which case-repeats to confirm lowered loss by 0.010 to 0.040 against confirming all, and every interval excluded zero. With free confirmation it made no clear difference. After calibration refitting, the primary-setting intervals included zero for Phi-4, Qwen and Laya.
