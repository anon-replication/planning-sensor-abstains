# One-attempt Laya yes/no trial, 26 Nov 2026: report

Plan and pass rule: `plan.md`, `check.py`, committed before any reply (2ed842a). AI-made trial
data (`results/e2_laya_yesno/PROVENANCE-laya.md`), not study data.

## What ran

26 Nov 2026, token `e2-trial-2026-11-26-laya-yesno`, 100 notices (5 per category), Laya 0.4.1,
revision 55cf4c4, Apple GPU, one repeat, with the added `changed` question. 100 of 100
replies; 5 abstentions (3 cut, 2 increase). Laya printed the known warning that one temperature
in the checkpoint (an 11-option choice head, the start question) is clipped to 0.5. Swap
unchanged (9,498 MB before and after).

## Result: FAIL

| Stratum | Notices | Abstained | r < 0.8 | r > 0.8 | mean r, yes/no | mean r, original wording |
|---|---|---|---|---|---|---|
| no_change (quiet) | 20 | 0 | 20 | 0 | 0.510 | 0.967 |
| cut | 45 | 3 | 42 | 0 | 0.635 | 0.989 |
| increase | 20 | 2 | 18 | 0 | 0.581 | 0.989 |
| vague | 10 | 0 | 10 | 0 | 0.583 | 0.991 |
| cancel | 5 | 0 | 5 | 0 | 0.724 | 0.957 |

Quiet notices: all below 0.8 (passes). Change notices: none above 0.8 (fails). Abstentions:
within the limit for both groups.

Descriptive, not part of the pass rule: the chance that a change notice gets a higher r than a
quiet notice (AUC) is 0.74 with the direct question (change 0.38 to 0.74, quiet 0.24 to 0.69)
and 0.43 with the original wording (change 0.978 to 0.998, quiet 0.862 to 0.998). Asked
directly, Laya ranks change notices above quiet ones more often than not, but never with
r > 0.8; asked through the start question, its ranking is worse than chance.

## What follows (as fixed in the plan)

E2 uses the original three questions (the authors' decision of 26 Nov, option 1). No second
wording, threshold or bin is tried. The papers report that the E2 Laya questions were chosen
after this trial, and that asked directly Laya separated quiet from change notices only weakly
and never with high confidence. Under the protocol's bins (0.2, 0.8) both wordings put nearly
every reading in one bin, so the per-bin rule cannot use Laya's readings either way.
