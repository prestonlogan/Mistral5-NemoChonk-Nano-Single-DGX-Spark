#!/usr/bin/env bash
# Stop the server started by start.sh.
set -euo pipefail
cd "$(dirname "$0")"
STATE="${STATE_DIR:-}"
if [ -z "$STATE" ] && [ -f .env ]; then STATE="$(sed -n 's/^STATE_DIR=//p' .env | tail -n 1)"; fi
STATE="${STATE:-~/.cache/nemochonk-hibana}"; STATE="${STATE/#\~/$HOME}"
PIDFILE="$STATE/server.pid"
[ -f "$PIDFILE" ] || { echo "stop.sh: not running"; exit 0; }
pid="$(cat "$PIDFILE")"
if grep -qs serve.py "/proc/$pid/cmdline"; then
  kill -TERM "$pid"
  for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  if kill -0 "$pid" 2>/dev/null; then echo "stop.sh: pid $pid is still running after 60 s" >&2; exit 1; fi
fi
rm -f "$PIDFILE"
echo "stop.sh: stopped"
