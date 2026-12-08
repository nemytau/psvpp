#!/usr/bin/env bash
# Launcher of the final experiment (Experiment 13, docs/PAPER1_FINAL_EXPERIMENT.md). Run on the server, in the repo,
# after scripts/server/deploy.sh (with --data, or rsync data/exp13 separately) and scripts/server/setup_server.sh:
#
#   scripts/server/launch_exp13.sh check    # preflight: cores, idle machine, disk, data, engine build, tests
#   scripts/server/launch_exp13.sh smoke    # 2 small instances, 3k training steps, end to end (a few minutes)
#   scripts/server/launch_exp13.sh start    # preflight, then the full queue in tmux session "exp13"
#   scripts/server/launch_exp13.sh status   # last events, status table, machine monitor
#
# The queue is resumable: after a crash or reboot, `start` continues where it stopped. Everything runs on this one machine
# with 4 workers (the CPU-time budgets assume that constant load).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
SESSION=exp13
WORKERS=4

preflight() {
  # shellcheck disable=SC1091
  . scripts/server/env.sh
  local ok=1 cores busy load free_gb
  cores=$(scripts/server/cpu_layout.sh | awk -F, '{print NF}')
  if [ "$cores" -eq "$WORKERS" ]; then echo "ok    physical cores: $cores = workers"; else echo "FAIL  $cores physical cores but WORKERS=$WORKERS"; ok=0; fi
  busy=$( (pgrep -f 'scripts/run_experiment_|scripts/run_exp8_rerun' || true) | wc -l | tr -d ' ')
  load=$(cut -d' ' -f1 /proc/loadavg)
  if [ "$busy" -eq 0 ] && awk "BEGIN {exit !($load < 0.5)}"; then echo "ok    machine idle (load $load)"; else echo "FAIL  machine not idle (load $load, $busy experiment processes)"; ok=0; fi
  if tmux has-session -t "$SESSION" 2>/dev/null; then echo "FAIL  tmux session '$SESSION' already exists"; ok=0; else echo "ok    no tmux session '$SESSION'"; fi
  free_gb=$(df -BG --output=avail "$REPO" | tail -1 | tr -dc '0-9')
  if [ "$free_gb" -ge 50 ]; then echo "ok    disk free: ${free_gb} GB"; else echo "FAIL  only ${free_gb} GB free"; ok=0; fi
  if [ -f data/exp13/DATA_MANIFEST.json ] && [ "$(ls data/exp13/processed/alns/large/test | wc -l)" -eq 50 ] \
     && [ "$(ls data/exp13/processed/alns/large/train | wc -l)" -eq 165 ]; then
    echo "ok    data/exp13 present"
  else
    echo "FAIL  data/exp13 missing: rsync it from the Mac (python scripts/generate_exp13_datasets.py creates it there)"; ok=0
  fi
  if python - <<'EOF' >/tmp/exp13_engine_check.log 2>&1
import glob, rust_alns_py
e = rust_alns_py.RustALNSInterface()
e.initialize_alns(sorted(glob.glob("data/exp13/processed/alns/small/test/*"))[0], 42, max_iterations=300, fuel_price=13500.0)
assert "vessels_by_class" in e.extract_solution_metrics(), "extension predates the final experiment: cd rust_alns && maturin develop --release"
EOF
  then echo "ok    engine build matches the sources"; else echo "FAIL  engine check (see /tmp/exp13_engine_check.log)"; ok=0; fi
  if ( cd rust_alns && cargo test --release --locked ) >/tmp/exp13_cargo_test.log 2>&1; then echo "ok    engine tests pass"; else echo "FAIL  engine tests (see /tmp/exp13_cargo_test.log)"; ok=0; fi
  if python -m unittest tests.test_trajectory_log tests.test_engine_horizon tests.test_cost_model tests.test_gain_time_family >/tmp/exp13_python_test.log 2>&1; then
    echo "ok    python tests pass"
  else
    echo "FAIL  python tests (see /tmp/exp13_python_test.log)"; ok=0
  fi
  [ "$ok" -eq 1 ]
}

case "${1:-check}" in
  check)
    preflight && echo "PREFLIGHT OK"
    ;;
  smoke)
    # shellcheck disable=SC1091
    . scripts/server/env.sh
    mkdir -p logs/exp13smoke_queue
    scripts/server/pin.sh python scripts/run_exp8_rerun.py --exp13 --smoke --workers "$WORKERS" 2>&1 | tee logs/exp13smoke_queue/queue.log | tail -3
    tail -3 logs/exp13smoke_queue/events.log
    ;;
  start)
    preflight || { echo "preflight failed: not starting"; exit 1; }
    mkdir -p logs/exp13_queue logs/exp13_machine
    tmux new-session -d -s "$SESSION" "bash '$REPO/scripts/server/launch_exp13.sh' _run"
    echo "started tmux session '$SESSION' at $(date -Is); watch with: scripts/server/launch_exp13.sh status"
    ;;
  _run)   # inside tmux
    # shellcheck disable=SC1091
    . scripts/server/env.sh
    scripts/server/provenance.sh logs/exp13_machine/provenance.txt
    scripts/server/monitor.sh logs/exp13_machine &
    MON=$!
    rc=0
    scripts/server/pin.sh python scripts/run_exp8_rerun.py --exp13 --workers "$WORKERS" >> logs/exp13_queue/queue.log 2>&1 || rc=$?
    echo "queue exited with $rc at $(date -Is)" >> logs/exp13_queue/queue.log
    kill "$MON" 2>/dev/null || true
    ;;
  status)
    # shellcheck disable=SC1091
    . scripts/server/env.sh
    tmux ls 2>/dev/null || echo "no tmux sessions"
    echo "--- last events"; tail -8 logs/exp13_queue/events.log 2>/dev/null || echo "no events yet"
    echo "--- status table"; python scripts/run_exp8_rerun.py --exp13 --status 2>/dev/null | head -50
    echo "--- machine monitor"; tail -2 logs/exp13_machine/memory.log 2>/dev/null; tail -2 logs/exp13_machine/vmstat.log 2>/dev/null
    ;;
  *)
    echo "usage: $0 check|smoke|start|status"; exit 2
    ;;
esac
