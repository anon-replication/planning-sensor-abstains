# Replication package

The Python package (`src/dsoi`), the prospective study's frozen protocol, notices, stored model replies and results for the anonymous ICAPS 2027 submission. The commands that check the paper's numbers are in the README one folder up.

## Install

Python 3.11 or later and [uv](https://docs.astral.sh/uv/). From this folder:

```
uv sync
```

No check calls a model. For the unit tests of the study code, run `uv sync --extra dev`, then `uv run pytest tests`, in a git clone: one test records the checkout's commit, so it fails in an unzipped copy.

## Contents

- `data/e2/`: the frozen protocol (`PROTOCOL.md`, `FREEZE.json`, `AMENDMENT-1.json`, `DEVIATIONS.md`) and the 275 generated notices (`cases.jsonl`, `CASES.json`).
- `results/e2/`: the open-weight models' and Laya's stored replies, and `analysis.json`, the registered results the paper reports.
- `results/e2_claude/`: the hosted models' replies and analysis (extra analysis, amendment 1).
- `results/e2_full_precision/`: a post hoc recount of the registered analysis without rounding. The paper uses it for counts of intervals above zero (see its README).
- `results/e2_trial*`, `results/e2_design`, `results/e2_laya_yesno`, `results/e2_claude_pilot`: the development trials and pilots described in the protocol.
- `results/e1v2*`, `data/e1v2`, `tools/e1v2_*`: the development pilot (see below).
- `runs/`: run logs and reports, one folder per run.
- `posthoc/`: analyses added after the results were known, including the replay under the corrected model beside the frozen replay. See `posthoc/README.md`.
- `src/dsoi/experiments/e2_*.py`: notice generation, scoring, the one-step rule and the multi-epoch replay. `e2_cli.py` lists the commands for rerunning the study.
- `tools/`: the readers' runners (`e2_claude_reader.py`, `e2_laya_*.py`, `laya_conformance.py`) and the full-precision recount.
- `tests/experiments/`: unit tests for the study code.

The package also holds earlier development code (the rest of `src/dsoi/`, `configs/` and `scenarios/`), which the study code imports. Only the commands in the README one folder up reproduce the paper.

## Development pilot

The results/e1v2* directories contain previously collected model responses used for the development pilot. Their provenance is documented in the manuscript. The prospective evaluation uses newly generated notices and independently collected responses.

`data/e1v2` holds the pilot's notices (`cases.jsonl`) and records, and `tools/e1v2_*` the scripts that score its stored responses.

## Provenance

Every reply was produced by a model: three open-weight models through Ollama, Laya, and three hosted models. No person wrote or edited a reply. See the `PROVENANCE*.md` files next to the replies.

## License

MIT, see `LICENSE`.
