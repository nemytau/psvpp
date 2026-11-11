#!/usr/bin/env bash
# Background machine monitor of a run (Linux). Costs well under 0.1% of one core.
#
#   scripts/server/monitor.sh <output dir> &        # e.g. logs/<run>_machine
#
# Writes, appending:
#   vmstat.log   `vmstat -t 60`: CPU user/system/idle and "st" = CPU time stolen by the hypervisor (should stay ~0)
#   memory.log   every minute: number of experiment tasks, their summed and largest resident memory, and the PEAK resident
#                memory any task has reached so far (VmHWM), plus free memory of the machine
# Stop it with `kill %1` / when the tmux session ends.
set -euo pipefail

OUT="${1:?usage: monitor.sh <output dir>}"
mkdir -p "$OUT"
vmstat -t 60 >> "$OUT/vmstat.log" &
VMSTAT_PID=$!
trap 'kill "$VMSTAT_PID" 2>/dev/null || true' EXIT

while true; do
  ts="$(date -Is)"
  n=0; sum=0; max=0; peak=0
  for pid in $(pgrep -f 'scripts/run_experiment_' || true); do
    rss=$(awk '/^VmRSS/ {print $2}' "/proc/$pid/status" 2>/dev/null || true)
    hwm=$(awk '/^VmHWM/ {print $2}' "/proc/$pid/status" 2>/dev/null || true)
    [ -n "${rss:-}" ] || continue
    n=$((n + 1)); sum=$((sum + rss))
    [ "$rss" -gt "$max" ] && max=$rss
    [ "${hwm:-0}" -gt "$peak" ] && peak=$hwm
  done
  free_mb=$(free -m | awk '/^Mem:/ {print $7}')
  printf '%s tasks=%d rss_sum_mb=%d rss_max_mb=%d peak_rss_mb=%d available_mb=%d\n' \
    "$ts" "$n" $((sum / 1024)) $((max / 1024)) $((peak / 1024)) "$free_mb" >> "$OUT/memory.log"
  sleep 60
done
