#!/usr/bin/env bash
# Heartbeat for Modal runs: poll every $INTERVAL s and print ONE line per event worth acting on.
# Used as a Claude Code Monitor command (each stdout line = a notification).
#
# Emits:
#   CONTAINERS n=<k> apps=<ids>     whenever the set of running containers changes
#   LONG-RUNNING <app> <min>        a container alive longer than $MAX_MIN minutes (cost guard)
#   LOG-ERROR <file>: <line>        new failure signatures in results/*/*.log (crash loops etc.)
#   ALIVE <time> n=<k>              every $ALIVE_EVERY polls, so silence never means "dead monitor"
#
# Usage: infra/modal_heartbeat.sh [INTERVAL=60] [MAX_MIN=60]
set -u
cd "$(dirname "$0")/.."
INTERVAL=${1:-60}
MAX_MIN=${2:-60}
ALIVE_EVERY=${ALIVE_EVERY:-10}
MODAL=.venv/bin/modal
SIG='failed during startup|Runner failed|Traceback|ModuleNotFoundError|CUDA out of memory|OutOfMemory|Error: |FAILED|Killed'
declare -A seen_lines
prev=""
i=0
# Remember failure lines already present so only NEW ones are reported.
for f in results/*/*.log; do
  [ -f "$f" ] || continue
  case "$f" in *.server.log) continue;; esac   # server logs end with a benign EngineDeadError
  while IFS= read -r l; do seen_lines["$f:$l"]=1; done < <(grep -E "$SIG" "$f" 2>/dev/null | cut -c1-200)
done

while true; do
  js=$($MODAL container list --json 2>/dev/null || echo "[]")
  cur=$(python3 - "$js" "$MAX_MIN" <<'EOF'
import json, sys, datetime as dt
try:
    cs = json.loads(sys.argv[1])
except Exception:
    cs = []
max_min = float(sys.argv[2])
apps = sorted({c.get("App ID") or c.get("app_id") or "?" for c in cs})
print(f"n={len(cs)} apps={','.join(apps) or '-'}")
now = dt.datetime.now(dt.timezone.utc)
for c in cs:
    start = c.get("Start Time") or c.get("start_time") or c.get("Started At")
    try:
        age = (now - dt.datetime.fromisoformat(str(start))).total_seconds() / 60
    except Exception:
        continue
    if age > max_min:
        print(f"LONG {c.get('App ID') or c.get('app_id')} {age:.0f}")
EOF
)
  state=$(echo "$cur" | head -1)
  if [ "$state" != "$prev" ]; then
    echo "CONTAINERS $state"
    prev=$state
  fi
  echo "$cur" | grep '^LONG ' | sed 's/^LONG /LONG-RUNNING /' | while IFS= read -r l; do echo "$l min (> ${MAX_MIN})"; done
  for f in results/*/*.log; do
    [ -f "$f" ] || continue
    case "$f" in *.server.log) continue;; esac
    while IFS= read -r l; do
      key="$f:$l"
      if [ -z "${seen_lines[$key]+x}" ]; then
        seen_lines["$key"]=1
        echo "LOG-ERROR $f: $l"
      fi
    done < <(grep -E "$SIG" "$f" 2>/dev/null | cut -c1-200 | sort -u | tail -5)
  done
  i=$((i + 1))
  if [ $((i % ALIVE_EVERY)) -eq 0 ]; then
    echo "ALIVE $(date +%H:%M) $state"
  fi
  sleep "$INTERVAL"
done
