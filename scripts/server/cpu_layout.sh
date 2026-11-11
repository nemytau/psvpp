#!/usr/bin/env bash
# Print the first hardware thread of every physical core as a comma list (e.g. "0,1,2,3").
#
# A cloud "vCPU" is one hardware thread. Two busy processes on the two threads of one core slow each other down,
# and the experiments' CPU-time budgets then depend on who sits next to whom. So the queue is pinned to one thread per
# physical core (scripts/server/pin.sh) and the sibling threads stay idle.
set -euo pipefail
lscpu -p=CPU,CORE,SOCKET | grep -v '^#' \
  | awk -F, '!seen[$3 "," $2]++ { printf "%s%s", sep, $1; sep = "," } END { print "" }'
