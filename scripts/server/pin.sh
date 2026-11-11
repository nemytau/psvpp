#!/usr/bin/env bash
# Run a command (and everything it starts) on one hardware thread per physical core.
#   scripts/server/pin.sh python scripts/run_exp8_rerun.py --workers 4 ...
# Use --workers <number of physical cores>: the queue keeps exactly that many CPU-bound processes busy
# (workers plus fillers), which is the load the CPU-time budgets are defined under.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPUS="$("$HERE/cpu_layout.sh")"
echo "pin.sh: CPUs $CPUS ($(awk -F, '{print NF}' <<<"$CPUS") physical cores)" >&2
exec taskset -c "$CPUS" "$@"
