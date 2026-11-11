# Running PSVPP experiments on a rented Linux server

Written 2026-11-11 for a Hetzner Cloud CCX33 (8 dedicated vCPU = 4 physical cores x 2 threads, 32 GB, Ubuntu 24.04).
A cloud vCPU is one hardware thread, so the queue is pinned to ONE thread per physical core and `--workers` equals the
number of physical cores (4 here). The CPU-time budgets are only comparable on one machine under a constant load: never
split one experiment over two servers or change the worker count in the middle of it.

## Workflow

```bash
# on the Mac
PSVPP_SSH_KEY=~/.ssh/hetzner_psvpp scripts/server/deploy.sh psvpp@<ip> --data   # sources (+ data/); writes GIT_COMMIT there

# on the server, once
ssh -i ~/.ssh/hetzner_psvpp psvpp@<ip>
cd psvpp && scripts/server/setup_server.sh          # apt, Rust 1.82.0, venv (pinned), maturin build, check (~10 min)

# every session / run (inside tmux, so it survives the connection)
tmux new -s run
. scripts/server/env.sh                              # venv, PSVPP_PYTHON, 1 thread per process
scripts/server/provenance.sh logs/<run>_machine/provenance.txt
scripts/server/monitor.sh logs/<run>_machine &       # vmstat (CPU steal) + peak memory of the tasks
scripts/server/pin.sh python scripts/run_exp8_rerun.py --workers 4 \
    --operator-log-restarts 20 --control-log-restarts 3 --trajectory-log   # + the experiment's own flags
```

Detach with `Ctrl-b d`, come back with `tmux attach -t run`. Status: `python scripts/run_exp8_rerun.py --status`.

## Experiment 11 (corrected engine, new cost model, fresh data under data/exp11)

```bash
python scripts/run_exp8_rerun.py --exp11 --list --workers 4        # plan + predicted durations (Mac-calibrated: an upper bound here)
scripts/server/pin.sh python scripts/run_exp8_rerun.py --exp11 --workers 4
python scripts/run_exp8_rerun.py --exp11 --status
#   --sizes small,medium   restrict;   --train-seeds 42,43,44   --large-train-seeds 42   override the seeds
#   --exp11 --smoke        2 small instances, 2 seeds, 3k training steps: end-to-end check of this configuration
```

Test sets: 50 small, 50 medium, 10 large (every 5th of the sorted 50: time-window levels 0/25/50/75/100, delay factors 1 and 3).
Models: 3 training seeds on small and medium, 1 on large; evaluation seed 42 for all (= the seed in the reference cache keys).
Controls: fixed FCR (action 29) and fixed VNR (action 28) on every size. The instances are Experiment 10's instances except for
`vessels.csv` (consumption 0.575 / 0.22 t/h).

### References are computed once and kept

The references (Kisialiou original + adaptive baseline, 5 restarts x 300 iterations of Kisialiou define every instance's CPU budget) run
first and are written, per size, to
- `runs/baseline_kisialiou_cache/exp11_v1/cache_<size>_seed42.json`: the cache the evaluations read (key `<dataset>__seed42`, so it does not
  depend on any path), with every restart row of both methods;
- `runs/baseline_kisialiou_cache/exp11_v1/frozen/`: a read-only copy made before any evaluation starts, with `FROZEN_MANIFEST.json`
  (SHA-256, machine, commit). The end of the queue checks that the live cache still equals it;
- `output/exp11__reference__<size>/`: `results.csv`, `restart_results.csv`, `summary.json`, manifest (the standard result files).

A finished reference chunk is never redone (the queue is resumable). The budgets are CPU seconds measured on THIS machine type under 4
busy processes: later arms (e.g. another reward, a budget-split arm) can reuse the caches with the same data and a machine of the same
kind; on a different machine the budgets would not be comparable.

## Logs kept (decision 2026-11-11)

Always, in full: results, restart summaries (with action histograms), manifests, models, reference caches, training logs.
Per-iteration operator logs only for the first 20 restarts of each evaluation episode (3 for the fixed-action controls); the
references run about 5 restarts, so the cap never cuts them. `--trajectory-log` keeps a compact cost trace of EVERY restart
(`trajectory_*.jsonl.gz`, read with `rl.trajectory_log.read_trajectories`). Experiment 10 wrote 124 GB without a cap.

## Getting the results home (no `logs/` of other runs, no models you do not need)

```bash
rsync -a -e "ssh -i ~/.ssh/hetzner_psvpp" psvpp@<ip>:psvpp/output/   <local output dir>/
rsync -a -e "ssh -i ~/.ssh/hetzner_psvpp" psvpp@<ip>:psvpp/runs/     <local runs dir>/
rsync -a -e "ssh -i ~/.ssh/hetzner_psvpp" psvpp@<ip>:psvpp/logs/     <local logs dir>/    # capped logs, a few GB
```

Then **delete the server in the Hetzner console** (a stopped server is still billed).

## Experiment 12 (RL chooses improvement sequences; queued after stage 2)

```bash
# on the Mac, after Experiment 11's stage 2 has finished on the server:
PSVPP_SSH_KEY=~/.ssh/hetzner_psvpp scripts/server/deploy.sh psvpp@<ip>
# on the server:
scripts/server/launch_exp11.sh exp12      # checks stage 2 is done, rebuilds the Rust extension (new optional improvement_sequence argument), preflight incl. tests, then the queue in tmux "exp12"
```

Do NOT deploy or rebuild while an Experiment 11 stage is running (the queue starts new tasks from the files on disk and the CPU-time budgets assume an
unchanged machine). Experiment 12 reuses Experiment 11's frozen references; `run_exp8_rerun.py --exp12` refuses to start without them. Development and
reward-weight tuning happen on the Mac with `data/exp12_validation` (`scripts/generate_validation_set.py`), never on the test instances.
