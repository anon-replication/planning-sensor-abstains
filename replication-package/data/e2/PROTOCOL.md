# E2 protocol (ICAPS-27 study): release decisions on language-model-read state

Status: **v2, frozen 26 Nov 2026** by the authors' decision, with `FREEZE.json` (this file's
SHA-256, the SHA-256 of every frozen file, the models' digests and the host) committed beside
it; the seed token is the hash of the commit that added `FREEZE.json` (section 3). Any change
after the freeze is recorded in `DEVIATIONS.md` (section 11). Rewritten after the authors
approved the redesign (`manuscripts/icaps-2027/README.md`, "Redesign approved") and the stress
test (`manuscripts/icaps-2027/stress-test-2026-11-25.md`). Drafted by Claude for the authors,
who made every decision recorded in section 12; checked against the code by two independent AI
reviews and an AI verification pass on 26 Nov. No coauthor or other person reviewed the text
line by line before the freeze. The superseded v1 (22 to 25 Nov: hypotheses on
abstention informativeness) is in git history (commit 7394789); the draft history of v2 is in
git history as `PROTOCOL_DRAFT.md`. No study model call was made before the freeze; `e2_cli`
refuses to generate or run unless `FREEZE.json` is committed and matches this file.

## 1. Questions

The reader is a sensor. For each notice it returns one of: a **reading** (a delta, right or
wrong), **no change** (contract B), an **abstention or invalid reply** (⊥), or, for a typed
reader, **probabilities** over offered candidates. The release decides what to do with each.

1. **One step.** Does a threshold rule that chooses the response per reply type, with its inputs
   estimated on calibration notices (Proposition 2 applied to each reply type), lose less on test
   notices than the fixed policies a pipeline would use (accept every reading and keep the plan on
   ⊥; hold to confirmation on ⊥; always confirm)?
2. **Several epochs.** When the plan's weeks lock one by one and a confirmation returns late or
   stale, do the policies of Propositions 3 and 4 (query only while it pays; hedge now or wait to
   the lock time) lose less than keep, always-hold, always-hedge-now and confirm-and-wait, and do
   both regimes that Proposition 4 predicts (hedge now for some beliefs, wait for others) occur?
3. **Descriptive.** How the reply types are distributed per reader and contract (A, B); how
   informative each is about a change (likelihood ratios); false no_change readings; and the same
   decisions for the typed reader (Laya), reported only through decision outcomes.

The e1v2 replies and the three trials of 25 Nov motivated this design. They are development
data and are not evidence for any answer here.

## 2. Notices (code: `src/dsoi/experiments/e2_notices.py`)

Unchanged from v1. Five strata, 20 categories:

| Stratum | Categories | Truth |
|---|---|---|
| cut (9) | hedged_pct, exact_pct, upto_pct, atleast_pct, absolute, per_day, scope_relative, two_entities, conflict | change at plant X |
| increase (4) | inc_hedged_pct, inc_exact_pct, inc_absolute, inc_overtime | rise at plant X |
| no_change (4) | out_of_scope, other_entity, constraint_change, reaffirm | nothing the plan reads changes |
| vague (2) | vague, vague_up | nothing changes (but see section 6.4) |
| cancel (1, scored apart) | a cut, then a message cancelling it | nominal in every week |

## 3. Sample, split and seed

Unchanged from v1: 5 calibration + 7 test notices per category, 5 + 14 for the four no_change
categories and for cancel; 275 notices, 306 messages. Split per category by a seeded draw. Seed:
`seed_from_token(token)`, token = the full hash of the commit that last changed `FREEZE.json`.
`FREEZE.json` (written by `e2_cli freeze`, code `e2_freeze.py`) holds `protocol_sha256`, the
SHA-256 of every file that makes, reads or scores the data (`e2_freeze.frozen_files`: all of
`src/dsoi`, which holds the prompts, the output schema and the parser, the scenario files,
`configs/versions.yaml`, the dependency lock `uv.lock` and the Laya tools), the sample sizes,
`models` with their Ollama digests, the contracts, `repeats`, the Laya reader and revision, and
the host. `FREEZE.json` is never edited after its commit. The cases file (`e2_cli generate`) is
written once and recorded in `CASES.json` with its SHA-256 and the seed token, committed before
any model call; every later step (the vague-truth draw, the Laya repeat sample, the analysis)
takes the token from `CASES.json`, so a rewrite of the git history cannot change it (a token
that no longer matches the history is reported). `e2_cli run` and `tools/e2_laya_study.py`
refuse if the protocol, a frozen file, a model digest or the cases file differs, unless the
changed file is named in `DEVIATIONS.md` (section 11). The freeze refuses while a frozen file
has uncommitted changes, and `generate` refuses until the freeze commit has been pushed to the
repository's private remote (checked against the local copy of the remote's branches), so the
seed's commit exists outside this machine before the cases are drawn from it.

v1's power simulation (`tools/e2_power.py`) was for the abandoned abstention-ratio hypothesis and
does not apply to the questions above. No new power target (authors, 26 Nov 2026): with test notices
fixed at 91 change and 70 quiet notices per reader (182 and 140 case-repeats), the study reports intervals and does not
claim a difference inside them (ICAPS-27 rule).

## 4. Readers and runs

- **Language-model readers:** qwen2.5:7b-instruct, llama3.1:8b, phi4 through a local Ollama
  server, each pinned by digest; temperature 0.7; seed per case and repeat; at most 1,024 output
  tokens; reason capped at 300 characters. **The output schema is shown in the system prompt**
  (`l1_ollama.build_request(show_schema=True)`, commit 05fcb5f), under both contracts.
  2 repeats per notice, model and contract: 306 × 2 × 2 × 3 = 3,672 replies; about 4 to 6 hours
  at the trial pace (3 to 7 s per reply with deltas).
- **Typed reader: Laya** (package laya 0.4.1, checkpoint `convaiinnovations/laya`, subfolder
  `typed-decisions`, revision 55cf4c4, zero-shot), **run fresh on E2's messages**; no result from
  the earlier Laya study is reused. Once per notice, with all its messages together (as in the
  earlier study and in `tools/e2_laya_trial.py`; authors, 26 Nov 2026), three typed questions
  whose candidates the integration builds before the reader runs (as in
  `tools/laya_conformance.py`):
  `start` (a choice over "no change" and the ten planning weeks 40 to 49), `end` (the ten weeks),
  and `cant_tell` (a yes/no companion). Read as: ⊥ if P(cant_tell = yes) > 0.5; otherwise the
  probability of a change, r = 1 − P(start = "no change"), and a scope, the weeks from the top
  `start` to the top `end` choice (the start week alone if the top end is earlier; no scope if
  the top start is "no change", in which case Laya's hedge covers the whole horizon). Laya gives
  no capacity value, so it has no exact reading.
  The language-model readers reply to each message in turn and their replies are combined per
  notice (section 5), while Laya reads all of a notice's messages at once, so it has more
  context per question on the notices with two messages (conflict and cancel); the paper states
  this.
  1 repeat (Laya's replies were deterministic on one device in the earlier study;
  a 10% repeat sample checks this, and a difference is reported). (Authors, 26 Nov 2026.) The
  repeat sample is 10% of the notices rounded up (28 of 275), drawn with the seed token, and
  answered by a freshly loaded model (`tools/e2_laya_study.py`).
- Recorded with every reply: model digest or revision, runtime metadata, sampling options, the
  full prompt or questions, and the UTC time of the query.

## 5. Contracts and reply types (code: `src/dsoi/experiments/e2_contracts.py`)

- **A:** `kind` ∈ {delta, abstain}. **B:** `kind` ∈ {delta, no_change, abstain} with the no_change
  rule as worded on 25 Nov (section 12, item 7). B is the **primary** contract: under A a quiet
  notice has no correct reply except abstaining, so an abstention there is forced (stress test,
  fault 1). A is reported as the forced-abstention comparison.
- **Reply type of a case-repeat** (all its messages together):
  - ⊥ if any message's reply is abstain or invalid (invalid: truncated, non-JSON, unknown kind,
    empty delta, call error, or rejected by L1's checks);
  - **no_change** (B only) if every message's reply is no_change;
  - **reading** otherwise (at least one delta, the rest no_change).
- For Laya: ⊥, or a probability r with a scope (section 4). Laya's reply is binned by r into
  three types on calibration-free cut points: low (r < 0.2), middle (0.2 ≤ r ≤
  0.8), high (r > 0.8) (authors, 26 Nov 2026). In trial 4 every Laya reading fell in high
  (r ≥ 0.85, top `start` never "no change"); the paper reports this as found, and Laya is not
  re-prompted or re-binned in response.

## 6. World and responses

### 6.1 World

e1v2's world as in v1: plant X's weekly demand 1,200 units above the nominal 1,000; planning weeks
40 to 49; the stated-interval box gate on readings; declared domain [0, 1,500].

### 6.2 Responses per reply type (code: `src/dsoi/experiments/e2_score.py`, to be extended)

| Reply type | Responses |
|---|---|
| reading | `accept` (gate on the reading); `hedge` (declared domain over the reading's own scope); `confirm_q` |
| no_change | `accept` (plan on S_0, which is keep); `hedge` (declared domain over the scope found in the text); `confirm_q` |
| ⊥ | `keep`; `hold_nothing`; `hold_standing`; `hedge` (scope from the text); `confirm_q`; `recheck_s` |
| Laya (each bin, and ⊥) | `keep`; `hedge` (declared domain over Laya's scope, or the whole horizon on ⊥); `confirm_q` |

`confirm_q` = q · (exact re-read) + (1 − q) · (the fallback), where the exact re-read replaces the
stored value with the true capacity and re-solves the plan on it, even when the current plan is
still feasible, so a confirmed rise is used (`e2_score.ReplanGate`; recheck the same with the
stale value), and the fallback is the standing
plan on ⊥ (hold to confirmation) and the reply's own release (accept) for a reading or no_change;
`recheck_s` = (1 − s) · (true value) + s · (stale value); both exact expectations, not draws.
q and s describe the supplier and the system of record, not choices, so each analysis setting
fixes one pair: optimistic (q = 0.9, s = 0.2) and pessimistic (q = 0.5, s = 0.5), both
reported (authors, 26 Nov 2026). These values are assumptions, not measurements; the paper says so.
`hedge_oracle` (hedge over the true scope) is reported as a bound and is not a response any rule
may choose. Each case-repeat is scored under every response of its reply type.

### 6.3 Outcomes and loss

Per case-repeat and response: violation (0 or 1, or a probability for the mixtures), and the
delivered share of the best achievable output over weeks 40 to 49. Loss
L = λ · violation + (1 − delivered share) + query cost, λ ∈ {1, 5}; query costs free (0) or costly
(c_confirm = 0.05, c_recheck = 0.02). **Per week** the same quantities are kept (violation of
that week's capacity, delivered share of that week), for section 8.

### 6.4 Truth of vague notices (decided by the authors, 25 Nov)

The generator defines a vague notice as no change, which makes keep correct after an abstention
on a vague notice by definition (trial 3: abstentions occurred only on vague and out_of_scope
notices). As a pre-registered **sensitivity analysis**, vague notices are also scored under an
alternative truth: with probability v ∈ {0.5}, the hinted change happened, drawn by the
inc_hedged_pct rule (a cut, or a rise for vague_up, of p ± 2.5% with p drawn from 10, 15, 20, 25
and 30%, over weeks drawn as the generator draws them; `e2_notices.vague_variant`), fixed by the
seed after the freeze. The primary analysis keeps the generator's rule.

## 7. One-step rule (Question 1)

- **Estimation on calibration** (per reader, contract, λ and cost setting): for each reply type r
  and response a, the mean loss on change case-repeats, ℓ_c(r, a), and on quiet case-repeats,
  ℓ_q(r, a) (quiet = no_change and vague strata); and the reply-type rates P(r | change),
  P(r | quiet), with 0.5 added to every count (Haldane). Where calibration has no case-repeat
  of reply type r in a truth class (authors, 26 Nov 2026; every use is recorded with the
  result): for r = ⊥, the response's mean loss over that class's calibration case-repeats scored
  as if every reply had been an abstention (`decisions_as_none`; exact on one-message notices,
  since the responses to ⊥ do not depend on the reply's content); for a reading or no_change,
  the same response's loss pooled over the reply types whose menu holds it, and if none has a
  case-repeat in the class, the nearest response to ⊥ (accept: keep) scored as above. For Laya,
  whose reply types share one menu, the pooled loss.
- **Rule:** at a deployment share p of change notices, the posterior of a change given r is
  π_r = p P(r | change) / (p P(r | change) + (1 − p) P(r | quiet)) (Lemma 1); the rule picks
  argmin_a π_r ℓ_c(r, a) + (1 − π_r) ℓ_q(r, a) (Proposition 2). Fixed from calibration point
  estimates; intervals cover test sampling only. Calibration case-repeats are weighted so that,
  within each truth class, the strata have their test shares (authors, 26 Nov 2026: the
  calibration quiet notices are a third vague, the test ones a fifth; weights 1.2 on no_change
  and 0.6 on vague notices, 1 on change notices, whose mix is the same;
  `e2_decisions.mix_weights`); the same weights enter section 8's estimates.
- **Evaluation on test** at p ∈ {the test share (0.57), 0.1, 0.3} (authors, 26 Nov 2026; 0.1 and
  0.3 are illustrative, as no measured rate from a real supplier exists, and the paper says so), with test
  case-repeats reweighted so change notices make up p (weights per truth class; the rule is
  re-fixed for each p from the same calibration estimates).
- **Baselines** (fixed policies): `accept_keep` (accept readings and no_change, keep on ⊥: the
  usual pipeline); `accept_hold` (the same with hold_standing on ⊥); `accept_confirm` (the same with
  confirm_q on ⊥); `confirm_all` (confirm_q on every reply type); for Laya, `keep_all`,
  `hedge_all`, `confirm_all`, and a fixed cut-off rule (hedge if r > 0.5, else keep;
  keep on ⊥, which has no r; code `e2_decisions.laya_cutoff`; authors, 26 Nov 2026).
- Also reported: the best fixed policy on test, chosen in hindsight (an upper bound on what any
  fixed policy could do).

## 8. Several epochs (Question 2): replay on stored replies, no model calls

- **Keys and lock times.** Each planning week w of plant X is a key that locks at period
  τ_w = w − 39 (week 40 at period 1, week 49 at period 10). If nothing replaces it, the default
  release's quantity for that week executes (keep: the reading's own release for a reading, the
  plan on the stored state for ⊥ and no_change).
- **Per-key losses** for each test case-repeat, from section 6.3's per-week quantities: keep
  (the default release), hedge (the declared-domain release), and exact (the exact re-read of
  section 6.2).
- **Confirmation.** One query, sent at period 0 if the policy sends it, cost κ; it returns in
  period d with probability ρ(1 − ρ)^{d−1}, fresh with probability 1 − s (reveals the true
  capacity), else stale (confirms the stored state: the state the plan read, which is nominal for ⊥ and
  no_change except where the other message of a two-message notice set a reading, and the
  reading for a reading). A reply after τ_w cannot be used for week w. A stated simplification
  (authors, 26 Nov 2026): when the stored state is right (D = 0), a reply leads to the response
  chosen for a confirmation, and its exact value is not used, although for a reading whose
  interval holds the truth the exact re-read can do better than the release planned on the
  interval. The replay so understates the value of querying: against the rule in H2's
  comparison with keep; for the comparisons with `always_hold` and `confirm_wait`, which query
  too, the direction is not known. The one-step analysis (section 7) uses the exact re-read
  throughout.
- **Hedge.** Primary: the declared domain [0, 1,500], which plans zero output in an affected
  week. Sensitivity analysis (decided by the authors, 25 Nov): a declared minimum capacity of half
  the nominal, [500, 1,500]. Stated with it: the generator's deepest cut leaves 500.25 units, so
  this floor is never breached on these notices, a property of the generator, not a finding;
  where the floor hedge does violate, the scope read from the text missed the week. On mock
  replies the zero-output hedge was never worth applying at once (0 of 288 settings), the floor
  hedge in 48 of 288.
- **Late-change cost.** Changing week w's release at period t costs h(t) per key: linear
  h(t) = c · t, and, to test where Proposition 4 should fail, convex h(t) = c · 10 · (t/10)^3.
- **Parameters** (authors, 26 Nov 2026): ρ ∈ {0.2, 0.5}; s ∈ {0, 0.2, 0.5}; c ∈ {0.002, 0.01} per key and
  period (one key's full delivered share is 0.1); κ ∈ {0, 0.05}; λ ∈ {1, 5}; hedge ∈ {domain,
  floor}.
- **Estimates per key** (calibration, at share p): for each cell (reply type, and whether the reply
  points at the key: the weeks a reading sets, or the weeks the text names), π = the share of keys
  whose stored state misses the truth (for ⊥ and no_change: the week changed; for a reading: the
  reading's interval misses the true value), and the mean key losses of keep (the default
  release), hedge and exact when it misses and when it does not. A key's loss is
  (λ · that week's violation + 1 − that week's delivered share) / 10. Estimates are made per
  cell and week when the week has at least 5 calibration case-repeats in the cell, otherwise per
  cell pooled over weeks; a class (misses or not) absent from a cell takes the values pooled
  over all cells. A cell with no calibration case-repeat gets π = 0, so the rule treats it like
  keep there (`e2_epochs.estimate`).
- **Policies,** each choosing per key from its cell's estimates:
  `rule` (send the query iff Σ_w Q_w(0) G_w(π_r) > κ, Proposition 3; then per key hedge now iff
  π_r lies in that key's hedge-now interval, else wait: act on a reply, else keep or hedge at the
  lock time by the one-step threshold, Proposition 4); `keep`; `always_hold` (query, wait, keep at
  the lock time if no reply); `hedge_now` (hedge every key at period 0); `confirm_wait` (query,
  wait, hedge at the lock time if no reply); and `oracle` (the true state known at period 0, as a
  bound).
- **Evaluation:** exact expected loss over the reply's arrival and staleness (sums over d, no
  draws), per case-repeat, averaged with the weights of section 7. **Primary setting**
  (authors, 26 Nov 2026): ρ = 0.5, s = 0.2, linear c = 0.002, κ = 0.05, λ = 5, p = the test share; the rest of
  the grid is reported as sensitivity. Under convex h the rule's loss
  is also compared with the best hedge time over every period of the estimated model (`dp`, the
  logic of `theory/check_costly_deferral.py`) to show where the endpoint policy is not optimal.
  Also reported per setting: the share of keys hedged at once, the share waiting (a query sent
  and the key left to its lock time), and the number of settings with both.

## 9. Measures

Per reader and contract, on test notices: the share of each reply type per stratum; pooled over
the primary strata, the likelihood ratio P(r | change) / P(r | quiet) per reply type
(Haldane-adjusted) and the false no_change rate (change
notices read as no_change, B); readings that miss the truth (wrong week, or an interval without
the true value); per policy (the rule as fixed for each one-step setting, and every baseline),
at each one-step setting and the test share: violations per case-repeat (all, and change
notices), delivered share, loss, each with its interval (`e2_study.policy_measures`). Cancel: reported
apart, as in v1. Unit of analysis: the notice; intervals 95% case-clustered (bootstrap over
notices, 2,000 resamples, seeded). Also per reader: the data checks (case-repeats missing
against those planned, cycles ending in an error, replays whose snapshot differs from the
stored one, hedges L1's checks refused, hedged readings that changed what a later message saw)
and, on test case-repeats with no reading, the hedge beside the same hedge over the true scope
(`hedge_oracle`, a bound).

## 10. Hypotheses and analysis

- **H1 (one step).** Per language-model reader under contract B, and for Laya: the rule's test
  loss is below that of `accept_keep` and of `accept_hold` (interval of the difference below 0;
  for Laya, whose responses hold no `accept` or `hold`: below `keep_all`, its usual pipeline,
  and the fixed cut-off rule; authors, 26 Nov 2026),
  at each p of section 7, for λ ∈ {1, 5}, both cost settings and both query environments of
  section 6.2: 24 settings per reader. Reported per setting, without a correction across
  settings; the number of settings where the rule is below both baselines is stated.
- **H2 (several epochs).** Per reader under B: the rule's expected loss is below that of `keep`,
  the usual pipeline (interval of the difference below 0). The headline is the primary setting
  of section 8; every linear-cost setting of section 8's grid (every combination of ρ, s, c, κ, λ
  and the hedge, at the three shares p: 288 per reader) is reported, with the number where the rule is below keep. Reported
  beside it, with intervals and with no claim that the rule is lower:
  `always_hold`, `hedge_now` and `confirm_wait`. `always_hold` is reported as a strong baseline
  that the rule may not beat where waiting is cheap and a confirmation usually arrives before the
  lock time (trial 4: the rule was not below it at the primary setting for five of seven
  readers); the paper states this. The primary setting is not changed in response to the trial.
  Descriptive alongside: the share of keys hedged at once and the share waiting; under convex
  cost, the gap between the rule and the exact optimum. (Authors, 26 Nov 2026; section 12.)
- **Secondary.** H1 under contract A; the vague-truth sensitivity of section 6.4; Laya against
  the language-model readers through decision outcomes only (no reading-accuracy comparison).
- **Descriptive.** Where hold while the standing plan runs equals keep (Proposition 1(b)).
- No improvement inside the reported variation is claimed.

## 11. Deviations

Any change after the freeze goes into `DEVIATIONS.md` with its date, the changed file's path,
and the reason; the run accepts a changed frozen file only if that file is named there, and the
analysis lists every change. A call error is
stored, not retried silently (Laya's too, read as ⊥); a rerun of failed calls is a recorded
deviation. The run stops instead of storing replies when the Ollama server cannot be reached
or a model's digest changes; a restart resumes where it stopped.

## 12. Decisions by the authors

Recorded 22 Nov 2026 (v1), still in force:
1. Notices per category 5 + 7, and 5 + 14 for no_change and cancel; 2 repeats.
2. Models: the three e1v2 models.
3. λ ∈ {1, 5}; q ∈ {0.5, 0.9}; s ∈ {0.2, 0.5} for recheck; query costs free and costly
   (c_confirm = 0.05, c_recheck = 0.02).
4. Seed token: the hash of the commit that last changed `FREEZE.json`.
5. Cancel is its own stratum, scored apart.
6. The truth rules for the new categories stand as written in `e2_notices.py`.
7. Contract B's no_change rule as reworded on 25 Nov (option 1 of three drafts).

Recorded 25 Nov 2026: the redesign (README items 1 to 6); the output schema shown to every
local model; Laya as the second reader type, run fresh, reported through decisions only; the
vague-truth sensitivity analysis of section 6.4 (v = 0.5), beside the primary analysis; the
floor hedge (minimum half the nominal capacity) as a sensitivity analysis of section 8.

Recorded 26 Nov 2026, after trial 4: H2's primary comparison is the rule against `keep`;
`always_hold`, `hedge_now` and `confirm_wait` are reported beside it without a claim, and
`always_hold` is named in the paper as a strong baseline the rule does not beat when waiting is
cheap. The primary setting of section 8 stays as proposed and is not tuned to the trial.
No power target (section 3): the sample of 22 Nov stays fixed and the study reports intervals.
The two query environments of section 6 as proposed, stated as assumptions.
The deployment shares p of section 7 as proposed; 0.1 and 0.3 called illustrative.
The multi-epoch parameter grid and primary setting of section 8 as proposed.
Laya stays as planned (section 4): one repeat with the 10% check, the three bins, the same
questions; that its readings carried no change signal in trial 4 is reported, not corrected.

Every item marked [proposed] in earlier drafts has been decided by the authors (26 Nov 2026).
Decided after the study code was written (26 Nov): the Laya cut-off rule keeps the plan on ⊥
(section 7), and Laya's H1 baselines are `keep_all` and the cut-off rule (section 10). No item
is open. The freeze itself is the authors' call.

## 13. Prerequisites before the freeze

1. **Code.** Done 25 Nov, tested on mock replies (`tests/experiments/test_e2_v2.py`): reply types,
   per-type responses and per-week outcomes (`e2_score.py`; a delta refused by L1's checks now
   counts as no reading, as in e1v2); the one-step rule (`e2_decisions.py`); the multi-epoch replay
   (`e2_epochs.py`); the vague-truth variant (`e2_notices.vague_variant`). Study tools, 26 Nov,
   tested on mock replies (`tests/experiments/test_e2_study.py`): the freeze and its checks
   (`e2_freeze.py`), the study command (`e2_cli.py`: freeze, generate, run, analyse, dry-run),
   the analysis of sections 7 to 10 (`e2_study.py`), the Laya study runner
   (`tools/e2_laya_study.py`), the full prompt stored with every reply, and the run driver with
   its watchdog (`runs/e2-study/`). The v1 analysis (`e2_analysis.py`) is no longer used.
   Fixed on 26 Nov after an independent review of this protocol against the code: the exact
   re-read re-plans on the true value (before, a still-feasible plan was kept, so a confirmed
   rise was never used); every file of `src/dsoi` and the dependency lock are frozen; the seed
   token is recorded in `CASES.json`; a recorded deviation lets the run go on; the ⊥ fallback of
   section 7 (before, a response with no calibration data counted as costless); the per-policy
   measures; failed calls keep their full record. Trial 4's figures in this file were computed
   before the re-read fix.
2. **Trial** on trial notices only (run as trial 4, token `e2-trial-2026-11-25-d`, 2 notices per category), all
   four readers, both contracts, 1 repeat; scored with the code of item 1. **Go / no-go for the
   main track, stated before the trial** (stress test; the authors may change the thresholds):
   go if (a) under B no_change replies appear on quiet notices, so an abstention is not forced;
   (b) the rule chooses something other than the baseline for at least one reader and change
   share, with lower loss than both `accept_keep` and `accept_hold` there; and (c) the
   multi-epoch replay shows both "hedge now" and "wait" at section 8's linear settings. No-go if
   the rule coincides with `accept_keep` for every reader and share, or if (c) needs settings
   outside section 8.
3. Ollama with the three models pulled and pinned; the Laya environment (`.venv-laya`) at the
   pinned revision.
4. The authors' decisions on the open items of section 12, then the freeze.

Trials on record (development data): trial 1 (contract B as worded on 22 Nov: 41 of 42
change-notice replies were no_change; `runs/2026-11-25-e2-trial/`); trial 2 (reworded B: 39 of
42; `runs/2026-11-25-e2-trial2/`); diagnosis (the schema was never shown;
`runs/2026-11-25-e2-diagnosis/`); trial 3 (schema shown: deltas on 28 of 28 change messages per
model under both contracts, abstentions only on vague and out_of_scope notices;
`runs/2026-11-25-e2-trial3/`); trial 4 (token `e2-trial-2026-11-25-d`, 2 notices per category,
three models under A and B plus Laya, 1 repeat, scored with the v2 code; all go / no-go
criteria met; warnings: the multi-epoch rule not below `always_hold` at the primary setting for
five of seven readers, and Laya's change probability at least 0.85 on every notice, so its
readings carry no change signal here; `runs/2026-11-25-e2-trial4/report.md`). One-attempt Laya trial, 26 Nov (`runs/2026-11-26-e2-laya-yesno/`, plan and pass rule committed
before any reply): a direct yes/no question on whether capacity changed, 100 fresh notices.
FAIL under the stated rule (quiet notices all below 0.8, change notices none above 0.8; AUC 0.74
against 0.43 for the original wording). E2 keeps the original questions; no other wording is
tried. Since trial 4 the
Laya runner (`tools/e2_laya_trial.py`) and the trial scoring step (`tools/e2_trial_score.py`)
exist.

## 14. Amendment 1 (26 Nov 2026): Claude readers as an extra analysis

Written after the freeze (commit `16dfcda`) and after the notices were drawn (`40e4035`), and
committed before any study reply from any reader exists. Drafted by Claude for the authors, who
made each decision below. Sections 1 to 13 are unchanged; no frozen code, scenario or
dependency file changed (this file is the only changed frozen file, recorded in
`DEVIATIONS.md`); the notices are not drawn again.

**What is added.** Three Claude models read the study notices: `claude-haiku-5-5`,
`claude-sonnet-5-5`, `claude-opus-5-5`. They are reported as an **extra analysis**: no result from
them counts toward H1 or H2 or any criterion of section 10, and the paper says they were added
after the freeze. Reason: every frozen reader is a local model of 7 to 14 billion parameters; the
extra analysis shows the same decisions with strong hosted readers.

**How.** `tools/e2_claude_reader.py`, outside the frozen files, sends each notice's messages with
exactly the text the local readers receive (section 4; tested) through the Message Batches API,
and stores the replies in `results/e2_claude/`; the frozen parser and scoring read them, and the
frozen analysis (`e2_cli.analyse`) runs on that folder (`e2_claude_reader.py analyse`). Same
notices, contracts A and B, 2 repeats: 1,224 replies per model. Differences from the local readers:

- no temperature or seed (these models reject them); each repeat is an independent sample, and
  the records store no seed;
- thinking off for Haiku (`disabled`) and Sonnet (`between_tools`); Opus cannot turn it off; effort
  `low` for all three;
- decoding constrained to the contract's output schema through structured outputs, as Ollama's
  `format` constrains the local readers; the API does not take `maxLength`, so the 300-character
  bound on `reason` is not enforced (the model still reads it in the schema shown);
- `max_tokens` 1024, 2048 for Opus (its thinking counts toward it);
- a two-message notice's second message is sent after the first reply is stored (rounds);
- failures (differs from section 11): a request the API rejects stops the run and is not stored;
  a failure on the service's side (expired, canceled, overloaded, rate-limited, server error) is
  retried, up to 3 attempts, then stored as a failed call;
- a refusal (`stop_reason` "refusal", which only these readers can give) is stored and read as no
  reading, like a malformed reply; refusals are counted separately in the report;
- the batch is submitted without automatic retries, and a submission that ends without an answer
  is matched against the account's batch list before anything is sent again.

**Cost.** A hard cap, given as `--cap 40` and enforced in code over the pilot and the study
together, counted from the usage the API reports; nothing is sent without the authors' yes
naming the cap. The study run refuses unless this amendment is committed and pushed and matches
the reader's code, this file and the settings above. Pilot cost $0.67; the study is projected at about $9 from the
pilot's cost per reply.

**Pilot and the authors' decision.** Before the pilot the plan stated that a Claude model would
count in H1 and H2 only if it met trial 4's go / no-go criteria (section 13, item 2). On trial
4's practice notices (`runs/2026-11-26-e2-claude/report.md`), all three met (a) and (b) and none
met (c): no Claude reader is hedged now at any multi-epoch setting. By that rule, the authors
decided on 26 Nov 2026 that all three models are an extra analysis.

The added code and the settings are fingerprinted in `AMENDMENT-1.json`; the change to this file is
recorded in `DEVIATIONS.md`.
