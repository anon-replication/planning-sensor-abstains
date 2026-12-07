"""Full-precision recount (7 Dec 2026). Runs the registered analysis (e2_cli.analyse) on the stored replies
with Python's round() disabled inside the analysis modules, so every interval and mean keeps full precision.
The registered analysis.json files are not touched; output goes to the path given. No model calls.
The vague-notice sensitivity variant is skipped (its counts use the full-precision 'rule_lower' flag already)."""
import json, sys
from pathlib import Path
RP = Path(sys.argv[1]); OUT = Path(sys.argv[2]); sys.path.insert(0, str(RP / "src"))
import builtins
from dsoi.experiments import e2_cli, e2_epochs, e2_decisions, e2_study
for mod in (e2_cli, e2_epochs, e2_decisions, e2_study):
    mod.round = lambda x, n=None: x
e2_cli.st.sensitivity = lambda *a, **k: {}
from dsoi.experiments.e2_notices import load
cases = load(RP / "data/e2/cases.jsonl")
token = json.loads((RP / "data/e2/CASES.json").read_text())["seed_token"]
res = {}
for name, d in (("local", RP / "results/e2"), ("hosted", RP / "results/e2_claude")):
    res[name] = e2_cli.analyse(cases, d, 2000, token, repeats=2)
OUT.write_text(json.dumps(res))
