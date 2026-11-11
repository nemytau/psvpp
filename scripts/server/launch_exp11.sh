#!/usr/bin/env bash
# Launcher of Experiment 11 on the server (see scripts/server/README.md). Run it on the server, in the repo:
#
#   scripts/server/launch_exp11.sh check     # preflight only: cores, idle machine, disk, data, extension, tests
#   scripts/server/launch_exp11.sh start     # preflight, then the queue in tmux session "exp11" (provenance + monitor + pinned queue)
#   scripts/server/launch_exp11.sh status    # sessions, last events, status table, memory/steal monitor
#
# The queue is resumable: after a crash or a reboot, `start` again continues where it stopped (finished chunks, trainings and
# evaluation shards are never redone). Everything of the experiment must run on this one machine with 4 workers.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
SESSION=exp11
WORKERS=4          # = physical cores of the CCX33; the CPU-time budgets assume this constant load

preflight() {
  # shellcheck disable=SC1091
  . scripts/server/env.sh
  local ok=1
  cores=$(scripts/server/cpu_layout.sh | awk -F, '{print NF}')
  if [ "$cores" -eq "$WORKERS" ]; then echo "ok    physical cores: $cores = workers"; else echo "FAIL  $cores physical cores but WORKERS=$WORKERS"; ok=0; fi
  busy=$( (pgrep -f 'scripts/run_experiment_|scripts/run_exp8_rerun' || true) | wc -l | tr -d ' ')
  load=$(cut -d' ' -f1 /proc/loadavg)
  if [ "$busy" -eq 0 ] && awk "BEGIN {exit !($load < 0.5)}"; then echo "ok    machine idle (load $load, no experiment processes)"; else echo "FAIL  machine not idle (load $load, $busy experiment processes)"; ok=0; fi
  if tmux has-session -t "$SESSION" 2>/dev/null; then echo "FAIL  tmux session '$SESSION' already exists"; ok=0; else echo "ok    no tmux session '$SESSION'"; fi
  free_gb=$(df -BG --output=avail "$REPO" | tail -1 | tr -dc '0-9')
  if [ "$free_gb" -ge 50 ]; then echo "ok    disk free: ${free_gb} GB"; else echo "FAIL  only ${free_gb} GB free"; ok=0; fi
  if [ -f data/exp11/DATA_MANIFEST.json ] && [ -d data/exp11/processed/alns/medium/test ]; then echo "ok    data/exp11 present ($(ls data/exp11/processed/alns/small/test | wc -l) small, $(ls data/exp11/processed/alns/medium/test | wc -l) medium, $(ls data/exp11/processed/alns/large/test | wc -l) large test instances generated)"; else echo "FAIL  data/exp11 missing: python scripts/run_exp8_rerun.py --exp11 --prepare-data-only"; ok=0; fi
  if python -c "import rust_alns_py, inspect; rust_alns_py.RustALNSInterface().initialize_alns" 2>/dev/null \
     && python - <<'EOF' 2>/dev/null
import glob, os, rust_alns_py
inst = sorted(glob.glob("data/exp11/processed/alns/small/test/*/"))[0]
rust_alns_py.RustALNSInterface().initialize_alns(inst.rstrip("/"), 42, max_iterations=300, fuel_price=13500.0)
EOF
  then echo "ok    extension takes max_iterations and fuel_price"; else echo "FAIL  extension is older than the horizon / fuel-price parameters: rebuild (setup_server.sh)"; ok=0; fi
  if PSVPP_PROCESSED_ROOT="$REPO/data/exp11/processed/alns" python -m unittest tests.test_trajectory_log tests.test_engine_horizon tests.test_cost_model >/tmp/exp11_preflight_tests.log 2>&1; then echo "ok    tests pass"; else echo "FAIL  tests (see /tmp/exp11_preflight_tests.log)"; ok=0; fi
  [ "$ok" -eq 1 ]
}

case "${1:-check}" in
  check)
    preflight && echo "PREFLIGHT OK"
    ;;
  start)
    preflight || { echo "preflight failed: not starting"; exit 1; }
    mkdir -p logs/exp11_queue logs/exp11_machine
    tmux new-session -d -s "$SESSION" "bash '$REPO/scripts/server/launch_exp11.sh' _run"
    echo "started tmux session '$SESSION' at $(date -Is); watch with: scripts/server/launch_exp11.sh status  (tmux attach -t $SESSION)"
    ;;
  _run)   # inside tmux
    # shellcheck disable=SC1091
    . scripts/server/env.sh
    scripts/server/provenance.sh logs/exp11_machine/provenance.txt
    scripts/server/monitor.sh logs/exp11_machine &
    MON=$!
    rc=0
    scripts/server/pin.sh python scripts/run_exp8_rerun.py --exp11 --workers "$WORKERS" >> logs/exp11_queue/queue.log 2>&1 || rc=$?
    echo "queue exited with $rc at $(date -Is)" >> logs/exp11_queue/queue.log
    kill "$MON" 2>/dev/null || true
    ;;
  status)
    # shellcheck disable=SC1091
    . scripts/server/env.sh
    tmux ls 2>/dev/null || echo "no tmux sessions"
    echo "--- last events"; tail -8 logs/exp11_queue/events.log 2>/dev/null || echo "no events yet"
    echo "--- status table"; python scripts/run_exp8_rerun.py --exp11 --status 2>/dev/null | head -40
    echo "--- machine monitor"; tail -2 logs/exp11_machine/memory.log 2>/dev/null; tail -2 logs/exp11_machine/vmstat.log 2>/dev/null
    ;;
  *)
    echo "usage: $0 check|start|status"; exit 2
    ;;
esac
