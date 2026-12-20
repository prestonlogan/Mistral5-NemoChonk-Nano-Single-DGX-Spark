#!/usr/bin/env bash
# Stop the server before the Spark runs out of memory and freezes.
# Usage: watchdog.sh <server pid> <floor GiB> <stats file>
set -uo pipefail
pid="${1:?pid}"; floor=$(( ${2:?floor GiB} * 1024 * 1024 )); stats="${3:?stats file}"
total=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)
min=$total; low=0
while kill -0 "$pid" 2>/dev/null; do
  avail=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  if [ "$avail" -lt "$min" ]; then
    min=$avail
    awk -v t="$total" -v m="$min" 'BEGIN {printf "peak used %.2f GiB, lowest available %.2f GiB\n", (t-m)/1048576, m/1048576}' >"$stats"
  fi
  if [ "$avail" -lt "$floor" ]; then low=$((low + 1)); else low=0; fi
  if [ "$low" -ge 2 ]; then
    echo "$(date '+%Y-%m-%d %H:%M:%S') stopped the server: only $((avail / 1024)) MiB available" >>"$stats"
    kill -TERM "$pid"; sleep 5; kill -KILL "$pid" 2>/dev/null
    exit 1
  fi
  sleep 1
done
