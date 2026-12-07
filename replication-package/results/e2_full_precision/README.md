# Full-precision recount (post hoc, 7 Dec 2026)

`analysis.json` holds the several-epoch (linear-cost) and one-step settings of the registered analysis, recomputed by the registered code (`dsoi.experiments.e2_cli.analyse`) on the stored replies with Python's `round()` disabled in the analysis modules. No model was called, and the registered files `results/e2/analysis.json` and `results/e2_claude/analysis.json` are unchanged.

**Why.** The registered files store intervals rounded to four or five decimals. The protocol does not ask for rounding before an interval is classified. "Below" was always computed at full precision (`rule_lower`), but counts of intervals above zero, and of ties, had been taken from the rounded values.

**What changes at full precision.** Every other classification is identical:
- Phi-4, rule above keep: 6 → 12 of the 288 linear settings (the extra six lower bounds lie between 0 and 0.000005).
- Phi-4, rule above always-hold: 8 → 9.
- Qwen's largest difference above keep: 0.0039 → 0.0038.

The paper reports the full-precision counts. `checks/check_e2.py` reads this file for those classifications.

Reproduce (slow; one core, no model calls): `python -I tools/full_precision_recount.py . out.json`.
