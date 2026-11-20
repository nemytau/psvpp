#!/usr/bin/env bash
# Chained follow-up of Experiment 11 stage 2 for an unattended night (written 2026-11-11). Run it ON THE SERVER, in the repo:
#
#   tmux new-session -d -s exp11c "bash $HOME/psvpp/scripts/server/launch_exp11_overnight.sh"
#
# It WAITS until the stage 2 queue (tmux session exp11b) has exited, then runs two resumable queues of the same Experiment 11 protocol
# (same data, same frozen references, same 4 pinned workers, finished tasks are skipped):
#   3a  more training seeds: RL main and ASt (alns_score_time_v1) on small and medium get seeds 45,46 (5 seeds each in total),
#       RL main on large gets seeds 43,44 (3 in total)
#   3b  ASt on large, seed 42
# Nothing here changes the code or the data of the running experiment; `launch_exp11.sh status` shows the progress as usual.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
# shellcheck disable=SC1091
. scripts/server/env.sh
LOG=logs/exp11_queue/queue.log
WORKERS=4
note() { echo "$*" | tee -a "$LOG"; }

note "overnight chain waiting for stage 2 (tmux session exp11b) since $(date -Is)"
until ! tmux has-session -t exp11b 2>/dev/null && grep -q "stage 2 queue exited with" "$LOG"; do sleep 30; done
note "stage 2 ended: $(grep 'stage 2 queue exited with' "$LOG" | tail -1); $(grep 'QUEUE END' logs/exp11_queue/events.log | tail -1)"
sleep 20

mkdir -p logs/exp11_machine_stage3
scripts/server/provenance.sh logs/exp11_machine_stage3/provenance.txt
scripts/server/monitor.sh logs/exp11_machine_stage3 &
MON=$!

rc_a=0
note "stage 3a (more seeds) starts $(date -Is)"
scripts/server/pin.sh python scripts/run_exp8_rerun.py --exp11 --alt-sizes small,medium \
  --train-seeds 42,43,44,45,46 --large-train-seeds 42,43,44 --alt-seeds 42,43,44,45,46 --workers "$WORKERS" >> "$LOG" 2>&1 || rc_a=$?
note "stage 3a queue exited with $rc_a at $(date -Is)"

rc_b=0
note "stage 3b (ASt on large, seed 42) starts $(date -Is)"
scripts/server/pin.sh python scripts/run_exp8_rerun.py --exp11 --alt-sizes large --alt-seeds 42 --workers "$WORKERS" >> "$LOG" 2>&1 || rc_b=$?
note "stage 3b queue exited with $rc_b at $(date -Is)"

kill "$MON" 2>/dev/null || true
note "overnight chain finished $(date -Is) (3a rc=$rc_a, 3b rc=$rc_b)"
