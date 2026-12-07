# Prospective study of the corrected pipeline: pre-registration draft

Draft by Claude, 4 November 2026 (fourth external review, point 1), from
`PROSPECTIVE_VALIDATION.md`. **Not registered, not frozen, nothing run.** Lines marked
**DECIDE** need the authors. Once every DECIDE is settled and the steps under "Before
registration" are done, this file, the code commit and the case set are hashed and the
hashes deposited with an outside timestamp (OSF registration or a Zenodo record). The
authors' own files do not serve as that timestamp.

## Questions

- **Q1 (replication).** On fresh notices, does the corrected pipeline reproduce the
  pattern of the corrected replay: frequent abstention, low resolved-state coverage and a
  widened gate that lowers violations only slightly?
- **Q2 (interface).** How much of the abstention is caused by the interface rather than
  the model?
- **Q3 (monitors).** Do the frozen monitors (`tools/e1v2_monitors.py`) stay silent where
  the pipeline is correct, and do they fire on the faults of the blind trial
  (`FAULT_TRIAL.md`)?

No hypothesis about superiority of the architecture is tested.

## Before registration

1. The outside reader completes the 30-notice packet, and the authors settle every truth
   rule they dispute. Rules that remain ambiguous are scored under each acceptable reading.
   The alternatives in `tools/e1v2_truth_sensitivity.py` are the default set.
2. The source-precedence freeze tests of `PROSPECTIVE_VALIDATION.md` step 9 pass.
   **DECIDE:** what happens when the master is corrected after a notice for the same
   weeks (recommended: the later transaction wins for a source of equal or higher
   authority, which needs a change to L3's ranking and a test).
3. The fault trial's monitors and harness are frozen. The trial itself can run before or
   after the study.

## Design

- **Models:** qwen2.5:7b-instruct, llama3.1:8b and phi4, pinned by weight digest.
  **DECIDE:** whether to add one larger model. That needs a bigger local machine or a
  hosted model, which would be a paid run.
- **Interface factors (2 × 2, within cases).** Factor A: the abstain instruction, present
  or absent. Factor B, **DECIDE**, one of:
  - the state snapshot sent with the message or not. This tests anchoring, which the
    reviewer names. Without a snapshot, plant names need a fixed glossary in the prompt.
    Recommended.
  - schema field order (kind before or after reason), as in the current plan.

  The original prompt is the reference arm: abstain instruction present and snapshot sent.
- **Sampling:** temperature 0, one reply per case and arm. Re-run a 10% random subset to
  measure serving nondeterminism.
- **Cases:** a new seed (**DECIDE**, drawn after registration by a stated procedure, for
  example the first block hash after the registration date). 14 categories, with 6
  calibration and 10 test cases each, giving 84 calibration and 140 test cases, of which
  110 test cases are change notices.
  - Precision: a single rate over 140 independent cases has a 95% Wilson half-width of at
    most about 8 points.
  - Paired arm differences use the same cases.
- **Volume:** 3 models × 4 arms × 224 cases ≈ 2,700 model calls (conflict cases have two
  messages). At the stored median call times of 5.6 to 24 s, that is roughly 8 to 12 hours
  of local inference. It is heavy, sustained load on a laptop, so plan it for a machine
  with cooling headroom or in batches.
- **Pipeline:** the corrected pipeline at a tagged commit (corrected source priority, the
  margin applied in the L5 gate), with the frozen monitors run on every case.

## Margin

Split-conformal on the calibration cases, with every calibration change case contributing
a score, including cases where the model abstained or left weeks unchanged (score = the
nominal capacity). Calibration and test cases come from the same generator by the same
seeded procedure, so they are exchangeable with respect to the generator. The coverage
guarantee is then relative to that distribution only and is stated that way. This differs
from the historical selection rule, which is retained only as a sensitivity analysis.

## Primary outcomes (per model and arm, test part)

1. Abstention on change notices.
2. Resolved-state coverage on change notices.
3. Violations under the widened box gate, per opportunity.

Secondary: emitted-value coverage, scope and entity accuracy, quiet-notice preservation,
release and violation given release for nominal, stated, widened, recheck and hold, error
cycles, feasible cost, monitor counts.

## Analysis

- Units are cases. Intervals: Wilson for single rates (one reply per case). For paired arm
  differences, Newcombe's paired-proportion interval or the exact McNemar test.
  Percentile bootstraps are not used at rates below 10% or above 90%, where the
  simulation in `tools/e1v2_interval_coverage.py` found them too narrow.
- Q2 is answered by the main effects and interaction of the 2 × 2 on abstention, per model.
  No pooling across models.
- Every outcome is also scored under each alternative truth rule settled before
  registration.
- Not used as evidence: rates at a split other than the test part, and any arm or measure
  not listed here.

## Reporting and deviations

Every raw reply, the frozen manifest, the monitor output and this file go into the
versioned release. A departure from this plan is listed with its reason. The results
are reported whatever they show.
