#!/bin/bash
# E2 study driver (protocol v2). Only after the freeze, the cases commit, and the authors' yes
# with a wall-time cap. Run as: caffeinate -i -s bash run.sh   (keeps the Mac awake on AC power)
# Docker (or any other large program) should be closed: phi4 needs about 9 GB.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R="$(cd "$D/../.." && pwd)"                       # replication-package
cd "$R"
PY="$R/.venv/bin/python"
LPY="$R/.venv-laya/bin/python"
OUT="$R/results/e2"
LOG="$D/run.log"
CAP_MIN=${CAP_MIN:?set CAP_MIN, the wall-time cap in minutes the authors approved}
T0=$(date +%s)
left() { echo $(( CAP_MIN - ( $(date +%s) - T0 ) / 60 )); }
WD=(python3 -B -I "$D/watchdog.py" --thermal "$D/bin/thermal" --stores "$OUT/replies-A.jsonl"
    "$OUT/replies-B.jsonl" --log "$D/telemetry.csv" --stopfile "$D/STOPPED.txt")
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
lines() { cat "$OUT"/replies-[AB].jsonl 2>/dev/null | wc -l | tr -d ' '; }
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
  pkill -TERM -f "/Applications/Ollama.app/Contents/" 2>/dev/null; sleep 3
  say "Ollama quit; $1"
}

[ -f "$D/STOPPED.txt" ] && { say "STOPPED.txt present: rename it after reading it, then rerun"; exit 2; }
SWAP0=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/')
WD+=(--swap-baseline-mb "$SWAP0")
say "start; power: $(pmset -g batt | head -1); swap in use ${SWAP0} MB; cap ${CAP_MIN} min"
open -a Ollama
for i in $(seq 1 60); do curl -s -m 2 http://localhost:11434/api/version >/dev/null && break; sleep 2; done
curl -s -m 2 http://localhost:11434/api/version >/dev/null || { say "Ollama server did not start"; exit 1; }
say "Ollama up: $(curl -s http://localhost:11434/api/version)"

set -m
# phase 1: the resume test, only on a fresh start. Stop after 90 s, then restart; nothing may repeat.
if [ "$(lines)" = "0" ]; then
  nice -n 10 "$PY" -m dsoi.experiments.e2_cli run >> "$LOG" 2>&1 &
  P=$!; "${WD[@]}" --pid $P --max-minutes "$(left)" & W=$!
  sleep 90
  if kill -0 $P 2>/dev/null; then kill -TERM -- -$P; say "resume test: phase 1 stopped on purpose"; fi
  wait $P 2>/dev/null; wait $W 2>/dev/null
  say "after phase 1: $(lines) replies stored"
  [ -f "$D/STOPPED.txt" ] && { finish "watchdog stop in phase 1: $(cat "$D/STOPPED.txt")"; exit 2; }
fi

# phase 2: every language-model reply
nice -n 10 "$PY" -m dsoi.experiments.e2_cli run >> "$LOG" 2>&1 &
P=$!; "${WD[@]}" --pid $P --max-minutes "$(left)" & W=$!
wait $P; RC=$?; wait $W 2>/dev/null
say "phase 2 exit $RC; $(lines) replies stored"
if [ -f "$D/STOPPED.txt" ]; then finish "watchdog stop: $(cat "$D/STOPPED.txt")"; exit 2; fi
python3 -B -I "$HOME/.claude/skills/experiment-runs/scripts/resume_check.py" \
  "$OUT/output_ids.jsonl" "$OUT/planned_ids.txt" > "$D/resume_check.txt" 2>&1
say "resume check: $(head -1 "$D/resume_check.txt")"
finish "language-model replies done"
[ "$RC" = "0" ] || { say "phase 2 failed; Laya not started"; exit 1; }

# phase 3: Laya (no Ollama needed)
if [ "$(left)" -lt 5 ]; then say "cap reached before Laya; Laya skipped"; exit 3; fi
nice -n 10 "$LPY" tools/e2_laya_study.py >> "$LOG" 2>&1 &
P=$!; python3 -B -I "$D/watchdog.py" --thermal "$D/bin/thermal" --stores "$OUT/replies-laya.jsonl" \
  --log "$D/telemetry.csv" --stopfile "$D/STOPPED.txt" --swap-baseline-mb "$SWAP0" \
  --pid $P --max-minutes "$(left)" & W=$!
wait $P; RC=$?; wait $W 2>/dev/null
say "laya exit $RC; $(wc -l < "$OUT/replies-laya.jsonl" 2>/dev/null | tr -d ' ') Laya replies"
[ -f "$D/STOPPED.txt" ] && { say "watchdog stop in Laya: $(cat "$D/STOPPED.txt")"; exit 2; }
say "study replies complete"
