# E2 contract-B diagnosis, 25 Nov 2026: AI-made, not study data

Everything in this folder was made by AI, and no person wrote or edited any of it.

- Scripts (`capture.py`, `analyse_stored.py`, `diag.py`, `tabulate.py`, `quality.py`), tables
  (`table.txt`, `quality.txt`), `request-example.txt`, `report.md` and the logs were written by
  Claude (Claude Code, model claude-opus-5-5) as a diagnosis requested by the authors.
- Every reply in `replies/**.jsonl` was made by a local language model served by Ollama 0.40.3
  (llama3.1:8b, phi4, qwen2.5:7b-instruct; the model and digest are in each record's `model`,
  `nu_i` and `runtime_metadata` fields), at temperature 0.7 with the trial seeds
  (`e1v2_run.seed_for(case_id, 1)`). Each record also stores the full request it was given.
- Notices: trial token `e2-trial-2026-11-25-b` only (the notices of `results/e2_trial2`). No
  study notices were used and no seed was derived from a commit hash.
- 380 model calls in all. Nothing in `results/` or `src/` was written or changed.
- These replies are development data from one draw of 20 notices and one repeat. They must not
  be pooled with study replies or cited as evidence.
