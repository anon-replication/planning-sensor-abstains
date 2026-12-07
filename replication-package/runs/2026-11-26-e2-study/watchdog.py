"""Watch a running job and stop it on heat, memory, disk, time or call errors. Standard library.

    python3 -B -I watchdog.py --pid PID --thermal ./bin/thermal --stores A.jsonl B.jsonl \
        --log telemetry.csv --stopfile STOPPED.txt [--max-minutes 90]

Every 30 s it logs one row and checks, in order:
- macOS thermal state (ProcessInfo.thermalState, no admin rights needed: 0 nominal, 1 fair,
  2 serious = the system is throttling, 3 critical): stop at 3 at once, or at 2 on two
  checks in a row;
- `pmset -g therm`: stop if a thermal or performance warning level has been recorded;
- swap in use more than SWAP_GROWTH_MB above its level when the run began
  (--swap-baseline-mb, so a restart does not reset it);
- free disk below MIN_FREE_GB;
- wall time above --max-minutes;
- 5 or more call errors among the last 10 stored replies.
On a stop it sends SIGTERM to the job's process group (SIGKILL 15 s later if needed), unloads
every model from the Ollama server so the GPU goes idle, and writes the reason to --stopfile.
"""

import argparse
import csv
import json
import os
import re
import shutil
import signal
import subprocess
import time
import urllib.request
from datetime import UTC, datetime

SWAP_GROWTH_MB = 4096
MIN_FREE_GB = 10
OLLAMA = "http://localhost:11434"


def thermal(probe):
    try:
        return int(subprocess.run([probe], capture_output=True, text=True, timeout=10).stdout)
    except Exception:
        return -1


def pmset_warning():
    out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout
    return [ln.strip() for ln in out.splitlines()
            if re.search(r"(thermal|performance) warning level", ln, re.I)
            and "No " not in ln]


def swap_used_mb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", out)
    return float(m.group(1)) if m else -1.0


def free_gb(path):
    return shutil.disk_usage(path).free / 2**30


def recent_errors(stores, n=10):
    """Call errors among the last n replies written: the last lines of the store written most
    recently (file order, not timestamps, so a record without a time cannot hide)."""
    live = [s for s in stores if os.path.exists(s) and os.path.getsize(s)]
    if not live:
        return 0, 0
    latest = max(live, key=os.path.getmtime)
    flags = []
    with open(latest) as fh:
        for ln in fh:
            try:
                flags.append(bool(json.loads(ln).get("error")))
            except ValueError:        # a line still being written: skip it
                continue
    last = flags[-n:]
    return sum(last), len(last)


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def unload_all():
    try:
        ps = json.loads(urllib.request.urlopen(f"{OLLAMA}/api/ps", timeout=10).read())
        for m in ps.get("models", []):
            body = json.dumps({"model": m["name"], "keep_alive": 0}).encode()
            req = urllib.request.Request(f"{OLLAMA}/api/generate", body,
                                         {"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=60).read()
    except Exception:
        pass


def stop(pid, reason, stopfile):
    with open(stopfile, "w") as fh:
        fh.write(f"{datetime.now(UTC).isoformat(timespec='seconds')} STOPPED: {reason}\n")
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except OSError:
        pass
    for _ in range(15):
        if not alive(pid):
            break
        time.sleep(1)
    else:
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except OSError:
            pass
    unload_all()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--thermal", required=True)
    ap.add_argument("--stores", nargs="+", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--stopfile", required=True)
    ap.add_argument("--max-minutes", type=float, default=90)
    ap.add_argument("--interval", type=float, default=30)
    ap.add_argument("--swap-baseline-mb", type=float, default=None,
                    help="swap in use when the whole run began (default: now)")
    a = ap.parse_args()
    swap0 = a.swap_baseline_mb if a.swap_baseline_mb is not None else swap_used_mb()
    t0, serious = time.time(), 0
    new = not os.path.exists(a.log)
    with open(a.log, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["utc", "minutes", "thermal_state", "swap_used_mb", "free_gb",
                        "errors_last10"])
        while alive(a.pid):
            th, sw = thermal(a.thermal), swap_used_mb()
            fg, (err, n) = free_gb("."), recent_errors(a.stores)
            mins = (time.time() - t0) / 60
            w.writerow([datetime.now(UTC).isoformat(timespec="seconds"), round(mins, 1), th,
                        round(sw), round(fg, 1), f"{err}/{n}"])
            fh.flush()
            serious = serious + 1 if th == 2 else 0
            reason = None
            if th >= 3:
                reason = f"thermal state critical ({th})"
            elif serious >= 2:
                reason = "thermal state serious (2) on two checks in a row"
            elif warn := pmset_warning():
                reason = "pmset: " + "; ".join(warn)
            elif swap0 >= 0 and sw - swap0 > SWAP_GROWTH_MB:
                reason = f"swap grew by {sw - swap0:.0f} MB (limit {SWAP_GROWTH_MB})"
            elif fg < MIN_FREE_GB:
                reason = f"free disk {fg:.1f} GB (limit {MIN_FREE_GB})"
            elif mins > a.max_minutes:
                reason = f"wall time {mins:.0f} min (limit {a.max_minutes:g})"
            elif n >= 10 and err >= 5:
                reason = f"{err} call errors in the last {n} replies"
            if reason:
                stop(a.pid, reason, a.stopfile)
                break
            time.sleep(a.interval)


if __name__ == "__main__":
    main()
