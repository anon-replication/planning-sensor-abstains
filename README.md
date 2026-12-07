# Planning When the Sensor Abstains: artifact for review

Code, notices, model replies and results for the anonymous ICAPS 2027 submission "Planning When the Sensor Abstains: Release Policies Under Uncertain Language Model Readings". Prepared for double-blind review.

## Layout

```
checks/               scripts that recompute the paper's study numbers from the stored results
theory/               full proofs (proofs.pdf) and numerical checks of the propositions, the theorem and the corollary
stats/                nested bootstrap of the calibration (output CSV included)
figures/              figure scripts (figures/scripts/) and the data behind each figure (figures/data/)
replication-package/  the Python project: frozen protocol, notices, stored replies, results and code
```

`replication-package/README.md` describes the project in detail.

## Install

Python 3.11 or later and [uv](https://docs.astral.sh/uv/):

```
cd replication-package && uv sync && cd ..
```

No command below calls a model.

## Checking the paper (from this folder)

| Paper | Command | Expected last line |
|---|---|---|
| Study table (Table 3), H1/H2 counts, grid counts, intervals, Figure 2 data | `python3 -I checks/check_e2.py` | every number matches |
| Pilot numbers (development replay) | `python3 -I checks/check_pilot.py` | OK |
| Causes of missing readings (Figure 4) | `replication-package/.venv/bin/python -I checks/check_split.py` | every number matches |
| Always-wait comparison | `replication-package/.venv/bin/python -I checks/check_timing.py` | every number matches |
| Full proofs of Proposition 1, Lemma 1, Propositions 2-4, Theorem 1 and Corollary 1 | read `theory/proofs.pdf` (source `theory/proofs.tex`) | n/a |
| Proposition 3 | `python3 -I theory/check_multi_epoch.py` | summary counts |
| Proposition 4 | `python3 -I theory/check_costly_deferral.py` | summary counts |
| Corollary 1, per-key responses; convex counterexample | `python3 -I theory/check_shared_query.py` | OK |
| Corollary 1, whole-reply responses; two-week example | `python3 -I theory/check_whole_reply.py` | OK |
| Theorem 1 | `python3 -I theory/check_decomposition.py` | OK |
| Table 2 (joint benchmark) | `python3 -I theory/benchmark_joint_planner.py` | writes `theory/benchmark_joint_planner.csv` |
| Timing sweep | `python3 -I theory/check_timing_sweep.py` | OK |
| Proposition 4, Theorem 1 and Corollary 1 against an independent state-level solver | `python3 -I theory/check_state_level.py` | summary counts |

The theory scripts use only the Python standard library.

A fresh confirmation that reveals a change may be answered by exact release or by keep, whichever costs less in the revealed state; the theory scripts include this. The frozen study replay re-releases after every fresh change, as registered. `replication-package/posthoc/corrected_replay.py` reports the study under the corrected model beside it.

The joint benchmark CSV gives both absolute and relative loss gaps; Table 2 reports the relative excess loss as a percentage of the exact optimum.

## Post hoc analyses

Analyses added after the results were known (ablations, a calibration-free policy, whole-reply responses, the corrected-model replay) are in `replication-package/posthoc/`, with their own README. Run them from `replication-package/`, for example `.venv/bin/python -I posthoc/corrected_replay.py .`. All use the stored replies only.

## Rerunning the study

The commands are in the header of `replication-package/src/dsoi/experiments/e2_cli.py`. Collecting replies needs:
- an Ollama server with the frozen models;
- Laya in its own environment;
- for the hosted models, a paid API (`replication-package/tools/e2_claude_reader.py`).

`analyse` also compares the frozen files with the repository history, which this copy does not include. `replication-package/results/e2/analysis.json` is the file the paper reports.

## Provenance

Every reply was produced by a model: three open-weight models through Ollama, Laya, and three hosted models. No person wrote or edited a reply. See the `PROVENANCE*.md` files next to the replies.

## License

MIT (`LICENSE`), held by the anonymous authors during review.
