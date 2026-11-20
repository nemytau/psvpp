#!/usr/bin/env bash
# Launcher of Experiment 11 on the server (see scripts/server/README.md). Run it on the server, in the repo:
#
#   scripts/server/launch_exp11.sh check     # preflight only: cores, idle machine, disk, data, extension, tests
#   scripts/server/launch_exp11.sh start     # preflight, then the queue in tmux session "exp11" (provenance + monitor + pinned queue)
#   scripts/server/launch_exp11.sh status    # sessions, last events, status table, memory/steal monitor
#   scripts/server/launch_exp11.sh stage2    # after stage 1: the second reward (alns_score_time_v1), 3 seeds on small + medium
#   scripts/server/launch_exp11.sh exp12 [queue args]   # after stage 2 (deploy first): rebuild the extension, then Experiment 12, e.g. exp12 --arms r1 --train-seeds 42,43,44
#   scripts/server/launch_exp11.sh validate  # Experiment 12 development on data/exp12_validation (rsync it first): 200k steps, then 1M steps; own references
#   scripts/server/launch_exp11.sh revalidate [tag]   # R1 only, 1M steps, validation instances (after the train split changed)
#   scripts/server/launch_exp11.sh vstatus   # status tables of the validation runs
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
    [ -f data/exp12/TRAIN_GRID_MANIFEST.json ] \
      || { echo "data/exp12 (train split of 165 per size + Experiment 11's test) is missing here: on the Mac run  rsync -aL -e 'ssh -i ~/.ssh/hetzner_psvpp' data/exp12/ psvpp@<ip>:psvpp/data/exp12/"; exit 1; }
    # shellcheck disable=SC1091
    . scripts/server/env.sh
    echo "Experiment 11 finished: $last"
    echo "rebuilding the Rust extension (adds the optional improvement_sequence parameter; every other path is unchanged)"
    ( cd rust_alns && maturin develop --release 2>&1 | tail -3 )
    SESSION=exp12
    PREFLIGHT_EXTRA=tests.test_improvement_library preflight || { echo "preflight failed: not starting"; exit 1; }
    mkdir -p logs/exp12_queue logs/exp12_machine
    tmux new-session -d -s "$SESSION" "bash '$REPO/scripts/server/launch_exp11.sh' _run3 ${*:2}"
    echo "started tmux session '$SESSION' at $(date -Is) (Experiment 12)"
    ;;
  _run3)  # inside tmux
    # shellcheck disable=SC1091
    . scripts/server/env.sh
    scripts/server/provenance.sh logs/exp12_machine/provenance.txt
    scripts/server/monitor.sh logs/exp12_machine &
    MON=$!
    rc=0
    shift   # the arguments given to `exp12` (for example: --arms r1 --train-seeds 42,43,44)
    scripts/server/pin.sh python scripts/run_exp8_rerun.py --exp12 "$@" --workers "$WORKERS" >> logs/exp12_queue/queue.log 2>&1 || rc=$?
    echo "Experiment 12 queue exited with $rc at $(date -Is)" >> logs/exp12_queue/queue.log
    kill "$MON" 2>/dev/null || true
    ;;
  exp12cfg)  # Experiment 12 fallback design: train on Experiment 11's 65 instances per size, test on fresh replicates of the same 13 configs (data/exp12_cfg), own references
    [ -f data/exp12_cfg/CFG_TEST_MANIFEST.json ] \
      || { echo "data/exp12_cfg is missing here: on the Mac run  rsync -aL -e 'ssh -i ~/.ssh/hetzner_psvpp' data/exp12_cfg/ psvpp@<ip>:psvpp/data/exp12_cfg/"; exit 1; }
    grep -q -- "--cfg-test" scripts/run_exp8_rerun.py || { echo "the sources are not here: run scripts/server/deploy.sh on the Mac first"; exit 1; }
    # shellcheck disable=SC1091
    . scripts/server/env.sh
    SESSION=exp12c
    PREFLIGHT_EXTRA=tests.test_improvement_library preflight || { echo "preflight failed: not starting"; exit 1; }
    mkdir -p logs/exp12cfg_queue logs/exp12cfg_machine
    tmux new-session -d -s "$SESSION" "bash '$REPO/scripts/server/launch_exp11.sh' _run4 ${*:2}"
    echo "started tmux session '$SESSION' at $(date -Is) (Experiment 12, config-matched fallback design)"
    ;;
  _run4)  # inside tmux
    # shellcheck disable=SC1091
    . scripts/server/env.sh
    scripts/server/provenance.sh logs/exp12cfg_machine/provenance.txt
    scripts/server/monitor.sh logs/exp12cfg_machine &
    MON=$!
    rc=0
    shift   # the arguments given to `exp12cfg` (for example: --arms r1 --train-seeds 42,43,44 --sizes small,medium,large)
    scripts/server/pin.sh python scripts/run_exp8_rerun.py --exp12 --cfg-test "$@" --workers "$WORKERS" >> logs/exp12cfg_queue/queue.log 2>&1 || rc=$?
    echo "Experiment 12 (config-matched) queue exited with $rc at $(date -Is)" >> logs/exp12cfg_queue/queue.log
    kill "$MON" 2>/dev/null || true
    ;;
  runq)  # generic queue launcher (2026-11-13): runq <name> <queue arguments> [--then <queue arguments> ...]
         # every queue is `python scripts/run_exp8_rerun.py <arguments> --workers 4` under pin.sh, one after the other (a failing queue does not stop the next one);
         # tmux session q_<name>, log logs/runq/<name>.log (the queues keep their own event logs under logs/<prefix>_queue/). Examples:
         #   runq g1ext --exp12 --arms g1 --train-seeds 42,43,44,45,46 --large-train-seeds 42,43,44 --sizes small,medium,large --sampled-eval \
         #        --then --exp12 --extra-large --arms g1 --large-train-seeds 42,43,44 --sampled-eval
         #   runq triple --exp12 --action-space op_triple_v2 --arms g1 --train-seeds 42,43,44 --sizes small,medium --sampled-eval
         #   runq refseeds --exp12 --baseline-seed 43 --then --exp12 --baseline-seed 44
         #   runq reeval --exp11 --sampled-reeval --no-controls
    name="${2:?usage: $0 runq <name> <queue arguments> [--then <queue arguments> ...]}"
    [ $# -ge 3 ] || { echo "no queue arguments given"; exit 1; }
    grep -q -- "--baseline-seed" scripts/run_exp8_rerun.py || { echo "the sources are not here: run scripts/server/deploy.sh on the Mac first"; exit 1; }
    last=$(grep "QUEUE END" logs/exp12_queue/events.log 2>/dev/null | tail -1 || true)
    echo "last queue of logs/exp12_queue: ${last:-none yet}"
    # shellcheck disable=SC1091
    . scripts/server/env.sh
    SESSION="q_$name"
    PREFLIGHT_EXTRA="tests.test_improvement_library tests.test_gain_time_family" preflight || { echo "preflight failed: not starting"; exit 1; }
    mkdir -p logs/runq
    tmux new-session -d -s "$SESSION" "bash '$REPO/scripts/server/launch_exp11.sh' _runq $name ${*:3}"
    echo "started tmux session '$SESSION' at $(date -Is); log logs/runq/$name.log"
    ;;
  _runq)  # inside tmux
    # shellcheck disable=SC1091
    . scripts/server/env.sh
    name="$2"; shift 2
    mkdir -p logs/runq "logs/runq_${name}_machine"
    scripts/server/provenance.sh "logs/runq_${name}_machine/provenance.txt"
    scripts/server/monitor.sh "logs/runq_${name}_machine" &
    MON=$!
    LOG="logs/runq/$name.log"
    echo "chain $name starts $(date -Is)" >> "$LOG"
    qargs=()
    for a in "$@" "--then"; do
      if [ "$a" = "--then" ]; then
        if [ ${#qargs[@]} -gt 0 ]; then
          echo "queue [${qargs[*]}] starts $(date -Is)" >> "$LOG"
          rc=0
          scripts/server/pin.sh python scripts/run_exp8_rerun.py "${qargs[@]}" --workers "$WORKERS" >> "$LOG" 2>&1 || rc=$?
          echo "queue [${qargs[*]}] exited with $rc at $(date -Is)" >> "$LOG"
        fi
        qargs=()
      else
        qargs+=("$a")
      fi
    done
    echo "chain $name finished $(date -Is)" >> "$LOG"
    kill "$MON" 2>/dev/null || true
    ;;
  exp12more)  # after the final Experiment 12 run: (1) more seeds (small/medium 45,46 -> 5 seeds; large 43,44 -> 3 seeds) on the final run's test instances,
              # (2) the other 40 of the 50 large test instances (own references, prefix exp12x) for every large model and the control. Resumable, sampled evaluation.
    grep -q "QUEUE END done=62/62" logs/exp12_queue/events.log 2>/dev/null || { echo "the final Experiment 12 run has not finished (no 'QUEUE END done=62/62' in logs/exp12_queue/events.log)"; exit 1; }
    grep -q -- "--extra-large" scripts/run_exp8_rerun.py || { echo "the sources are not here: run scripts/server/deploy.sh on the Mac first"; exit 1; }
    # shellcheck disable=SC1091
    . scripts/server/env.sh
    SESSION=exp12m
    PREFLIGHT_EXTRA=tests.test_improvement_library preflight || { echo "preflight failed: not starting"; exit 1; }
    mkdir -p logs/exp12_queue logs/exp12x_queue logs/exp12more_machine
    tmux new-session -d -s "$SESSION" "bash '$REPO/scripts/server/launch_exp11.sh' _run5"
    echo "started tmux session '$SESSION' at $(date -Is) (Experiment 12: more seeds, then the other 40 large test instances)"
    ;;
  _run5)  # inside tmux
    # shellcheck disable=SC1091
    . scripts/server/env.sh
    scripts/server/provenance.sh logs/exp12more_machine/provenance.txt
    scripts/server/monitor.sh logs/exp12more_machine &
    MON=$!
    echo "more seeds start $(date -Is)" >> logs/exp12_queue/queue.log
    rc1=0
    scripts/server/pin.sh python scripts/run_exp8_rerun.py --exp12 --arms v2 --train-seeds 42,43,44,45,46 --large-train-seeds 42,43,44 \
      --sizes small,medium,large --sampled-eval --workers "$WORKERS" >> logs/exp12_queue/queue.log 2>&1 || rc1=$?
    echo "more seeds queue exited with $rc1 at $(date -Is)" >> logs/exp12_queue/queue.log
    echo "extra large instances start $(date -Is)" >> logs/exp12x_queue/queue.log
    rc2=0
    scripts/server/pin.sh python scripts/run_exp8_rerun.py --exp12 --extra-large --arms v2 --large-train-seeds 42,43,44 \
      --sampled-eval --workers "$WORKERS" >> logs/exp12x_queue/queue.log 2>&1 || rc2=$?
    echo "extra large queue exited with $rc2 at $(date -Is)" >> logs/exp12x_queue/queue.log
    kill "$MON" 2>/dev/null || true
    ;;
  validate)  # Experiment 12 development runs on the validation instances (never the test set): 200k steps, then 1M steps, own references
    [ -f data/exp12_validation/VALIDATION_MANIFEST.json ] \
      || { echo "data/exp12_validation is missing here: on the Mac run  rsync -a -e 'ssh -i ~/.ssh/hetzner_psvpp' data/exp12_validation/ psvpp@<ip>:psvpp/data/exp12_validation/"; exit 1; }
    grep -q -- "--validation" scripts/run_exp8_rerun.py || { echo "the Experiment 12 sources are not here: run scripts/server/deploy.sh on the Mac first"; exit 1; }
    # shellcheck disable=SC1091
    . scripts/server/env.sh
    echo "rebuilding the Rust extension (adds the optional improvement_sequence parameter; every other path is unchanged)"
    ( cd rust_alns && maturin develop --release 2>&1 | tail -3 )
    SESSION=exp12v
    PREFLIGHT_EXTRA=tests.test_improvement_library preflight || { echo "preflight failed: not starting"; exit 1; }
    mkdir -p logs/exp12val_machine
    tmux new-session -d -s "$SESSION" "bash '$REPO/scripts/server/launch_exp11.sh' _runv"
    echo "started tmux session '$SESSION' at $(date -Is) (Experiment 12 validation: 200k, then 1M steps)"
    ;;
  _runv)  # inside tmux
    # shellcheck disable=SC1091
    . scripts/server/env.sh
    scripts/server/provenance.sh logs/exp12val_machine/provenance.txt
    scripts/server/monitor.sh logs/exp12val_machine &
    MON=$!
    CHAIN=logs/exp12val_machine/chain.log
    rc_a=0
    echo "validation 200k starts $(date -Is)" >> "$CHAIN"
    scripts/server/pin.sh python scripts/run_exp8_rerun.py --exp12 --validation 200k --workers "$WORKERS" >> "$CHAIN" 2>&1 || rc_a=$?
    echo "validation 200k exited with $rc_a at $(date -Is)" >> "$CHAIN"
    rc_b=0
    echo "validation 1m starts $(date -Is)" >> "$CHAIN"
    scripts/server/pin.sh python scripts/run_exp8_rerun.py --exp12 --validation 1m --train-timesteps 1000000 --workers "$WORKERS" >> "$CHAIN" 2>&1 || rc_b=$?
    echo "validation 1m exited with $rc_b at $(date -Is)" >> "$CHAIN"
    kill "$MON" 2>/dev/null || true
    ;;
  revalidate)  # R1 only, 1M steps, on the validation instances, trained on whatever data/exp12_validation/.../train holds now (tag = $2, default 1m_t165)
    tag="${2:-1m_t165}"
    [ -f data/exp12_validation/VALIDATION_MANIFEST.json ] || { echo "data/exp12_validation is missing here"; exit 1; }
    # shellcheck disable=SC1091
    . scripts/server/env.sh
    SESSION=exp12v
    PREFLIGHT_EXTRA=tests.test_improvement_library preflight || { echo "preflight failed: not starting"; exit 1; }
    mkdir -p logs/exp12val_machine
    tmux new-session -d -s "$SESSION" "bash '$REPO/scripts/server/launch_exp11.sh' _runv2 $tag ${*:3}"
    echo "started tmux session '$SESSION' at $(date -Is) (validation $tag: ${*:3} 1M steps)"
    ;;
  _runv2)  # inside tmux
    # shellcheck disable=SC1091
    . scripts/server/env.sh
    tag="${2:-1m_t165}"
    shift 2   # what is left (default: --arms r1) goes to the queue
    [ $# -gt 0 ] || set -- --arms r1
    scripts/server/provenance.sh "logs/exp12val_machine/provenance_$tag.txt"
    scripts/server/monitor.sh logs/exp12val_machine &
    MON=$!
    CHAIN=logs/exp12val_machine/chain.log
    rc=0
    echo "validation $tag (R1 only) starts $(date -Is)" >> "$CHAIN"
    scripts/server/pin.sh python scripts/run_exp8_rerun.py --exp12 --validation "$tag" "$@" --train-timesteps 1000000 --workers "$WORKERS" >> "$CHAIN" 2>&1 || rc=$?
    echo "validation $tag exited with $rc at $(date -Is)" >> "$CHAIN"
    kill "$MON" 2>/dev/null || true
    ;;
  vstatus)
    # shellcheck disable=SC1091
    . scripts/server/env.sh
    tmux ls 2>/dev/null || echo "no tmux sessions"
    tail -4 logs/exp12val_machine/chain.log 2>/dev/null
    for tag in 200k 1m 1m_t165; do echo "--- validation $tag"; tail -3 "logs/exp12val_${tag}_queue/events.log" 2>/dev/null || echo "not started"; python scripts/run_exp8_rerun.py --exp12 --validation "$tag" --status 2>/dev/null | head -30; done
    ;;
  *)
    echo "usage: $0 check|start|status|stage2|exp12|exp12more|runq|exp12cfg|validate|revalidate|vstatus"; exit 2
    ;;
esac
