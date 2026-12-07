#!/bin/bash
# E2 trial driver. Run as: caffeinate -i -s bash run.sh   (keeps the Mac awake on AC power)
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R="$(cd "$D/../.." && pwd)"                       # replication-package
cd "$R"
PY="$R/.venv/bin/python"
OUT="$R/results/e2_trial3"
LOG="$D/run.log"
WD=(python3 -B -I "$D/watchdog.py" --thermal "$D/bin/thermal" --stores "$OUT/replies-A.jsonl"
    "$OUT/replies-B.jsonl" --log "$D/telemetry.csv" --stopfile "$D/STOPPED.txt")
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
lines() { cat "$OUT"/replies-*.jsonl 2>/dev/null | wc -l | tr -d ' '; }
finish() {
  "$PY" - <<'PY' 2>/dev/null
import json, urllib.request
try:
    ps = json.loads(urllib.request.urlopen("http://localhost:11434/api/ps", timeout=10).read())
    for m in ps.get("models", []):
        req = urllib.request.Request("http://localhost:11434/api/generate",
              json.dumps({"model": m["name"], "keep_alive": 0}).encode(),
              {"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=60).read()
except Exception:
    pass
PY
  # Ollama.app answers an AppleScript quit with a dialog, so end its processes directly
  pkill -TERM -f "/Applications/Ollama.app/Contents/" 2>/dev/null; sleep 3
  pgrep -f "/Applications/Ollama.app/Contents/" >/dev/null && say "Ollama still running"
  say "Ollama quit; $1"
}

SWAP0=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/')
WD+=(--swap-baseline-mb "$SWAP0")
say "start; power: $(pmset -g batt | head -1); swap in use ${SWAP0} MB"
open -a Ollama
for i in $(seq 1 60); do curl -s -m 2 http://localhost:11434/api/version >/dev/null && break; sleep 2; done
curl -s -m 2 http://localhost:11434/api/version >/dev/null || { say "Ollama server did not start"; exit 1; }
say "Ollama up: $(curl -s http://localhost:11434/api/version)"

set -m                                            # each background job gets its own process group
# phase 1: the resume test. Stop the trial after 90 s, then restart it; nothing may repeat.
nice -n 10 "$PY" tools/e2_trial.py --token e2-trial-2026-11-25-c --per-category 2 --out results/e2_trial3 >> "$LOG" 2>&1 &
P=$!; "${WD[@]}" --pid $P --max-minutes 90 & W=$!
sleep 90
if kill -0 $P 2>/dev/null; then kill -TERM -- -$P; say "resume test: phase 1 stopped on purpose"; fi
wait $P 2>/dev/null; wait $W 2>/dev/null
say "after phase 1: $(lines) replies stored"
[ -f "$D/STOPPED.txt" ] && { finish "watchdog stop in phase 1: $(cat "$D/STOPPED.txt")"; exit 2; }

# phase 2: the rest of the trial, from where phase 1 stopped
nice -n 10 "$PY" tools/e2_trial.py --token e2-trial-2026-11-25-c --per-category 2 --out results/e2_trial3 >> "$LOG" 2>&1 &
P=$!; "${WD[@]}" --pid $P --max-minutes 90 & W=$!
wait $P; RC=$?; wait $W 2>/dev/null
say "phase 2 exit $RC; $(lines) replies stored"
if [ -f "$D/STOPPED.txt" ]; then finish "watchdog stop: $(cat "$D/STOPPED.txt")"; exit 2; fi

python3 -B -I "$HOME/.claude/skills/experiment-runs/scripts/resume_check.py" \
  "$OUT/output_ids.jsonl" "$OUT/planned_ids.txt" > "$D/resume_check.txt" 2>&1
say "resume check: $(head -1 "$D/resume_check.txt")"
finish "trial complete"
