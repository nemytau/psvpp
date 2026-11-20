#!/usr/bin/env bash
# Wait until a tmux session has ended, then start `launch_exp11.sh runq <name> <queue args...>` as soon as the machine is idle (written 2026-11-13).
# Run it ON THE SERVER, in its own tmux session, e.g.:
#   tmux new-session -d -s waitchain "bash $HOME/psvpp/scripts/server/wait_then_runq.sh exp12 all --exp12 --arms g1 ... --then --exp11 --sampled-reeval --no-controls"
# usage: wait_then_runq.sh <tmux session to wait for> <chain name> <queue arguments of runq...>
# The preflight of runq refuses a busy machine (load average, running experiment processes), so it is retried every minute for up to 30 minutes after the session ended.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
WAIT_FOR="${1:?usage: wait_then_runq.sh <tmux session to wait for> <chain name> <queue arguments...>}"
NAME="${2:?chain name missing}"
shift 2
mkdir -p logs/runq
LOG="logs/runq/wait_$NAME.log"
echo "waiting for tmux session '$WAIT_FOR' to end, since $(date -Is)" | tee -a "$LOG"
while tmux has-session -t "=$WAIT_FOR" 2>/dev/null; do sleep 30; done
echo "session '$WAIT_FOR' ended at $(date -Is); last queue event: $(grep 'QUEUE END' logs/exp12_queue/events.log 2>/dev/null | tail -1)" | tee -a "$LOG"
for i in $(seq 1 30); do
  sleep 60
  if scripts/server/launch_exp11.sh runq "$NAME" "$@" >> "$LOG" 2>&1; then
    echo "chain '$NAME' started at $(date -Is) (attempt $i)" | tee -a "$LOG"
    exit 0
  fi
  echo "attempt $i did not start at $(date -Is) (preflight output above)" >> "$LOG"
done
echo "gave up after 30 attempts at $(date -Is)" | tee -a "$LOG"
exit 1
