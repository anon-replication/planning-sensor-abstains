"""E2 contract-B diagnosis: ablations of the reader request on TRIAL notices only. AI-made, not study data.

    uv run python runs/2026-11-25-e2-diagnosis/diag.py --model M --variants V1 V2 ... [--token T] [--cases ...]

Each variant changes one thing in the request E2OllamaBackend.send builds (system prompt, user prompt or
`format` schema). The case pipeline (e2_world) drives the state between a case's messages, exactly as in the
trials (`e1v2_run.Recorder`), with the trial seeds (`seed_for(case_id, 1)`) and temperature 0.7.
Replies go to replies/<token>/<variant>/<model>.jsonl in this folder. A hard cap on total calls is enforced.
"""
import argparse, json, re, subprocess, sys
from pathlib import Path
from dsoi.experiments.e1v2_run import Recorder, load_replies
from dsoi.experiments.e2_contracts import CONTRACTS, NO_CHANGE_RULE
from dsoi.experiments.e2_notices import generate, seed_from_token, stratum
from dsoi.experiments.e2_world import messages, pipeline
from dsoi.layers import l1_ollama
from dsoi.layers.l5_gate import NominalGate

HERE = Path(__file__).resolve().parent
CAP = 400
ALLOWED = ("e2-trial-2026-11-25", "e2-trial-2026-11-25-b")
SWAP_LIMIT_MB = 11739.5 + 4096          # swap at the start of the diagnosis + 4 GB
KINDS_LINE = ('\n- Reply kinds: "delta" when the message changes an allowed predicate (list the '
              'operations in ops), "no_change" and "abstain" as described below.')

FLAG_RULE = ('\n- Set no_change=true only if the message reports no change to an allowed predicate (it is '
             'about something else, or it confirms a value already recorded); then return kind="abstain" '
             'with no operations. Judge from the message, not from the current state. Otherwise set '
             'no_change=false.')


def reorder(fmt, first):
    props = fmt["properties"]
    fmt["properties"] = {k: props[k] for k in first + [k for k in props if k not in first]}
    fmt["required"] = list(fmt["properties"])
    return fmt


def strip_state(user):
    return "\n".join(l for l in user.split("\n") if "currently recorded" not in l)


def variant_request(v, req):
    """Apply variant v to a request built under its base contract (in place)."""
    sysmsg, usermsg = req["messages"]
    if v.endswith("_reasonFirst"):
        reorder(req["format"], ["reason", "kind", "ops"])
    if v.endswith("_noState"):
        usermsg["content"] = strip_state(usermsg["content"])
    if v.endswith("_schemaInPrompt"):
        sysmsg["content"] += "\n\nOutput JSON schema:\n" + json.dumps(req["format"])
    if v.endswith("_kindsListed"):
        i = sysmsg["content"].index("\n- If the message reports no change")
        sysmsg["content"] = sysmsg["content"][:i] + KINDS_LINE + sysmsg["content"][i:]
    if v == "B_noRule":                      # B's enum, A's system prompt
        sysmsg["content"] = CONTRACTS["A"].system
    if v == "B_flag":                        # A's kinds and prompt; no_change as a flag on the reply
        sysmsg["content"] = CONTRACTS["A"].system.replace(
            "\n- If the message is out of scope", FLAG_RULE + "\n- If the message is out of scope")
        req["format"]["properties"]["kind"] = {"type": "string", "enum": ["delta", "abstain"]}
        req["format"]["properties"]["no_change"] = {"type": "boolean"}
        req["format"]["required"] = list(req["format"]["properties"])
    if v.endswith("_noConfirmClause"):
        sysmsg["content"] = sysmsg["content"].replace(
            " (it is about something else, or it confirms a value already recorded)", " (it is about something else)")
    return req


def base_of(v):
    return v.split("_", 1)[0]


def total_calls():
    return sum(sum(1 for _ in open(p)) for p in (HERE / "replies").rglob("*.jsonl"))


def machine_ok():
    t = int(subprocess.run([str(HERE.parent / "2026-11-25-e2-trial/bin/thermal")], capture_output=True, text=True).stdout.strip())
    s = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    used = float(re.search(r"used = ([0-9.]+)M", s).group(1))
    with open(HERE / "machine.log", "a") as fh:
        fh.write(json.dumps({"thermal": t, "swap_used_mb": used, "calls_so_far": total_calls()}) + "\n")
    return t < 2 and used < SWAP_LIMIT_MB, t, used


class Diag:
    name = "ollama-diag"
    def __init__(self, variant, meta):
        self.variant, self.meta = variant, meta
        self.contract = base_of(variant)
    def nu_i(self, model):
        return f"ollama:{model}@{self.meta['model_digest']}@t0.7@diag-{self.variant}"
    def send(self, message, schema, snapshot, model, seed, case):
        if total_calls() >= CAP:
            raise SystemExit("call cap reached")
        c = CONTRACTS[self.contract]
        req = l1_ollama.build_request(message, schema, model, snapshot, 0.7, seed, system=c.system)
        req["format"] = c.format(schema)
        variant_request(self.variant, req)
        reply = l1_ollama.call(req)
        return {**reply, "variant": self.variant, "contract_base": self.contract,
                "sampling_options": req["options"], "runtime_metadata": self.meta,
                "request": req}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--token", default="e2-trial-2026-11-25-b")
    ap.add_argument("--cases", nargs="*", default=None, help="case ids (default: all)")
    a = ap.parse_args()
    if not (a.token in ALLOWED or a.token.startswith("e2-diag-")):
        sys.exit("only trial or e2-diag- tokens")
    cases = generate(0, 1, seed_from_token(a.token))
    if a.cases:
        cases = [c for c in cases if c.id in a.cases]
    meta = l1_ollama.model_metadata(a.model)
    for v in a.variants:
        ok, t, used = machine_ok()
        print(f"{v} {a.model}: thermal {t}, swap {used} MB, calls so far {total_calls()}", flush=True)
        if not ok:
            sys.exit("machine check failed: stop")
        store = HERE / "replies" / a.token / v / f"{a.model}.jsonl"
        store.parent.mkdir(parents=True, exist_ok=True)
        done = load_replies(store)
        be = Diag(v, meta)
        for case in cases:
            rec = Recorder(be, a.model, case, 1, store, f"diag:{a.token}", done)
            _, p = pipeline(case, NominalGate(), rec, be.nu_i(a.model))
            rec.p = p
            for m, t_ in messages(case):
                p.ingest_message(m, t_)
        print(f"{v} {a.model}: done, calls so far {total_calls()}", flush=True)


if __name__ == "__main__":
    main()
