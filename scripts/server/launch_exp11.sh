#!/usr/bin/env bash
# Launcher of Experiment 11 on the server (see scripts/server/README.md). Run it on the server, in the repo:
#
#   scripts/server/launch_exp11.sh check     # preflight only: cores, idle machine, disk, data, extension, tests
#   scripts/server/launch_exp11.sh start     # preflight, then the queue in tmux session "exp11" (provenance + monitor + pinned queue)
#   scripts/server/launch_exp11.sh status    # sessions, last events, status table, memory/steal monitor
#   scripts/server/launch_exp11.sh stage2    # after stage 1: the second reward (alns_score_time_v1), 3 seeds on small + medium
#   scripts/server/launch_exp11.sh exp12     # after stage 2 (deploy first): rebuild the extension, then Experiment 12 (docs/EXPERIMENTS.md)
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
  if PSVPP_PROCESSED_ROOT="$REPO/data/exp11/processed/alns" python -m unittest tests.test_trajectory_log tests.test_engine_horizon tests.test_cost_model ${PREFLIGHT_EXTRA:-} >/tmp/exp11_preflight_tests.log 2>&1; then echo "ok    tests pass"; else echo "FAIL  tests (see /tmp/exp11_preflight_tests.log)"; ok=0; fi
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
  stage2)  # second reward (alns_score_time_v1), 3 seeds on small and medium, after stage 1: reuses the frozen references and the data
    last=$(grep "QUEUE END" logs/exp11_queue/events.log 2>/dev/null | tail -1 || true)
    if [ -z "$last" ]; then echo "stage 1 has not finished (no QUEUE END in logs/exp11_queue/events.log)"; exit 1; fi
    done_n=$(sed -E 's/.*done=([0-9]+)\/([0-9]+).*/\1/' <<<"$last"); total_n=$(sed -E 's/.*done=([0-9]+)\/([0-9]+).*/\2/' <<<"$last")
    if [ "$done_n" != "$total_n" ]; then echo "stage 1 ended with $last: finish it first (launch_exp11.sh start resumes)"; exit 1; fi
    echo "stage 1 finished: $last"
    SESSION=exp11b
    preflight || { echo "preflight failed: not starting"; exit 1; }
    mkdir -p logs/exp11_queue logs/exp11_machine_stage2
    tmux new-session -d -s "$SESSION" "bash '$REPO/scripts/server/launch_exp11.sh' _run2"
    echo "started tmux session '$SESSION' at $(date -Is) (stage 2: second reward, 3 seeds, small + medium)"
    ;;
  _run2)  # inside tmux
    # shellcheck disable=SC1091
    . scripts/server/env.sh
    scripts/server/provenance.sh logs/exp11_machine_stage2/provenance.txt
    scripts/server/monitor.sh logs/exp11_machine_stage2 &
    MON=$!
    rc=0
    scripts/server/pin.sh python scripts/run_exp8_rerun.py --exp11 --alt-sizes small,medium --workers "$WORKERS" >> logs/exp11_queue/queue.log 2>&1 || rc=$?
    echo "stage 2 queue exited with $rc at $(date -Is)" >> logs/exp11_queue/queue.log
    kill "$MON" 2>/dev/null || true
    ;;
  exp12)  # Experiment 12, right after stage 2 of Experiment 11: rebuild the extension (new optional improvement_sequence parameter), then the queue
    grep -q "stage 2 queue exited with 0" logs/exp11_queue/queue.log 2>/dev/null \
      || { echo "stage 2 of Experiment 11 has not finished (no 'stage 2 queue exited with 0' in logs/exp11_queue/queue.log)"; exit 1; }
    last=$(grep "QUEUE END" logs/exp11_queue/events.log | tail -1)
    done_n=$(sed -E 's/.*done=([0-9]+)\/([0-9]+).*/\1/' <<<"$last"); total_n=$(sed -E 's/.*done=([0-9]+)\/([0-9]+).*/\2/' <<<"$last")
    [ "$done_n" = "$total_n" ] || { echo "the last Experiment 11 queue ended with $last: finish it first"; exit 1; }
    grep -q -- "--exp12" scripts/run_exp8_rerun.py || { echo "the Experiment 12 sources are not here: run scripts/server/deploy.sh on the Mac first"; exit 1; }
    # shellcheck disable=SC1091
    . scripts/server/env.sh
    echo "Experiment 11 finished: $last"
    echo "rebuilding the Rust extension (adds the optional improvement_sequence parameter; every other path is unchanged)"
    ( cd rust_alns && maturin develop --release 2>&1 | tail -3 )
    SESSION=exp12
    PREFLIGHT_EXTRA=tests.test_improvement_library preflight || { echo "preflight failed: not starting"; exit 1; }
    mkdir -p logs/exp12_queue logs/exp12_machine
    tmux new-session -d -s "$SESSION" "bash '$REPO/scripts/server/launch_exp11.sh' _run3"
    echo "started tmux session '$SESSION' at $(date -Is) (Experiment 12)"
    ;;
  _run3)  # inside tmux
    # shellcheck disable=SC1091
    . scripts/server/env.sh
    scripts/server/provenance.sh logs/exp12_machine/provenance.txt
    scripts/server/monitor.sh logs/exp12_machine &
    MON=$!
    rc=0
    scripts/server/pin.sh python scripts/run_exp8_rerun.py --exp12 --workers "$WORKERS" >> logs/exp12_queue/queue.log 2>&1 || rc=$?
    echo "Experiment 12 queue exited with $rc at $(date -Is)" >> logs/exp12_queue/queue.log
    kill "$MON" 2>/dev/null || true
    ;;
  *)
    echo "usage: $0 check|start|status|stage2|exp12"; exit 2
    ;;
esac
