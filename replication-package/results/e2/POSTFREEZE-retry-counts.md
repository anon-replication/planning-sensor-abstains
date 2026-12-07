# Post-freeze, exploratory: a retry on the second stored repeat (not in the paper)

Post-freeze analysis, computed 30 Nov 2026 after the study was frozen and run, from the stored contract-B replies (results/e2/replies-B.jsonl) with the study's own scoring (dsoi.experiments.e2_score.score); no model calls. Test notices in the primary strata that changed the state. For each open-weight model: the notices whose first repeat had no reading (an abstention or a reply rejected by the output contract), and the reply type of the second repeat.

| Model | First repeat no reading | Second repeat gave a reading |
|---|---|---|
| Llama 3.1 8B | 19 | 9 |
| Phi-4 14B | 1 | 1 |
| Qwen2.5 7B | 4 | 2 |

The second repeat is a fresh sample of the same model with its own seed at temperature 0.7, so it is a retry of the same reader, not an independent check. Readings it returns can be wrong. Exploratory; not part of the frozen protocol.
