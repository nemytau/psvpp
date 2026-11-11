# Experiments 11 and 12 — runbook (written 2026-11-11, 13:30 UTC)

Read this first in a new session. Design and rationale: `docs/EXPERIMENTS.md` (sections "Experiment 11", "Experiment 12"); server workflow:
`scripts/server/README.md`. Code is committed (`525f5c1` Exp 11 queue + server tooling, `6c483df` Exp 12 + stage 2 preparation), nothing is pushed.

## 1. Where things are

| what | where |
|---|---|
| rented server | Hetzner Cloud CCX33 `psvpp-pilot`, 77.42.127.252, Helsinki; 4 physical cores x 2 threads, 32 GB; **billed about EUR 0.236/h until it is DELETED in the console** (power-off still bills) |
| login | `ssh -i ~/.ssh/hetzner_psvpp psvpp@77.42.127.252` (key has a passphrase; `ssh-add --apple-use-keychain ~/.ssh/hetzner_psvpp` once per Mac restart) |
| Exp 11 queue | tmux session `exp11`, 4 workers pinned to CPUs 0,2,4,6; `scripts/server/launch_exp11.sh status`; status file `EXP11_STATUS.md`; logs `logs/exp11_queue/`, monitor `logs/exp11_machine/` |
| data | `data/exp11` (Experiment 10's instances, only `vessels.csv` differs: sailing 0.575, waiting 0.22 t/h); identical on the Mac and the server (SHA-256 checked) |
| references (computed once) | `runs/baseline_kisialiou_cache/exp11_v1/` (+ `frozen/` read-only with SHA-256), `output/exp11__reference__<size>/` |
| validation instances (Exp 12 tuning) | `data/exp12_validation` on the Mac (`scripts/generate_validation_set.py`); train split = Exp 11's, test split = fresh draw |

## 2. State

- **Exp 11 stage 1** (75 tasks: references, 3 seeds of RL main on small/medium + 1 on large, FCR and VNR controls, 50/50/10 test instances) started
  2026-11-11 11:58 UTC. At 13:27 UTC: 9/75 done, 4 running (large references and the large training), 0 failed, CPU steal 0%, speed probe stable
  (0.85-0.94 s for identical work), peak memory of a task 355 MB (so 16 GB RAM would have been enough).
- **Speed vs the queue's Mac-calibrated predictions** (actual/predicted): medium references 0.19, large reference 0.15, medium training 0.37; the
  evaluations (about 70% of the total) are not measured yet. The plan is 205 process-hours Mac-calibrated; my guess is 10-20 h wall in total, to be
  refined when the first evaluations finish.
- **Exp 12** is built and tested on the Mac (31 tests pass, `--exp12 --smoke` 35/35); nothing of it runs on the server yet.
- **Pending decision/trigger:** the user will notify when the Mac is idle (evening of 2026-11-11) for validation stage A (section 4).

## 3. Server sequence (do in this order; never deploy or rebuild while a stage is running)

1. Stage 1 finishes: `launch_exp11.sh status` shows `QUEUE END done=75/75`; `events.log` has `REFERENCE CHECK ...: identical to the frozen copy` for every size.
   Then **pull the results to the Mac** (`rsync` commands in `scripts/server/README.md`: `output/`, `runs/`, `logs/`) and verify.
2. Deploy from the Mac: `PSVPP_SSH_KEY=~/.ssh/hetzner_psvpp scripts/server/deploy.sh psvpp@77.42.127.252` (also required for stage 2: ALT_SEEDS).
3. Stage 2 (second reward `alns_score_time_v1`, 3 seeds, small + medium; about 44 process-hours Mac-calibrated = upper bound):
   `ssh ... 'cd psvpp && scripts/server/launch_exp11.sh stage2'` (refuses unless stage 1 ended with every task done).
4. Experiment 12 (1 seed per arm, R1/R2/R3, 1M steps, small + medium, about 137 process-hours Mac-calibrated; evaluated against Exp 11's frozen references):
   first apply the tuned reward constants (section 4), commit, deploy again, then `ssh ... 'cd psvpp && scripts/server/launch_exp11.sh exp12'`
   (checks stage 2 is finished, rebuilds the Rust extension, preflight incl. `tests/test_improvement_library.py`, tmux session `exp12`).
   More seeds later: `run_exp8_rerun.py --exp12 --train-seeds 42,43,44` (resumable). Large: `--sizes small,medium,large`.
5. Analyse per dataset with ONE named denominator (adapt `scripts/analyze_exp10.py` to the `exp11`/`exp12` prefixes; the restart-selection replay
   `scripts/simulate_restart_selection.py` likewise), then **ask the user to delete the server** after everything is downloaded and verified.

Cautions: Exp 11 and Exp 12 budgets are CPU seconds of THIS machine type under 4 busy processes, so all arms that are compared must run on the same kind of
server with 4 workers; a new CCX33 may sit on different hardware: compare the speed probe first. Do not run `run_exp8_rerun.py --list` on the server during a
stage (it replaces the queue manifest). The Mac's installed Rust extension is still the OLD build.

## 4. Exp 12 development on the Mac (validation set, never the test set)

Preconditions: the Mac otherwise idle (the queue keeps 4 processes busy with fillers; other load distorts the CPU-time budgets) and the NEW extension:
`cd rust_alns && maturin develop --release` (replaces the installed one), or the x86_64 scratch build on `PYTHONPATH`
(`CARGO_TARGET_DIR=<dir> PYO3_PYTHON=<conda py312> cargo build --release --target x86_64-apple-darwin`, copy `librust_alns_py.dylib` as
`rust_alns_py.cpython-312-darwin.so` into a folder on PYTHONPATH; the conda Python is x86_64 under Rosetta, an arm64 build will not import).

| stage | command | cost (Mac-calibrated) |
|---|---|---|
| A | `python scripts/run_exp8_rerun.py --exp12 --validation 200k --workers 4` (3 arms, 200k steps, small, 50 validation instances, references computed here) | 6.6 process-hours, about 2.2 h wall |
| B | `... --exp12 --validation 1m --train-timesteps 1000000 --workers 4` (references reused) | 8.6 process-hours, about 2.9 h |
| C | weight sweep of R2 / R3 (7 models at 200k): needs the weights as environment overrides in the queue (not built yet) | about 10 process-hours, 3 h |

What to decide from them: does 1M steps beat 200k; which arm (R1 dense / R2 + bonus / R3 end-of-restart only) is best on validation; the constants
`TERMINAL_WEIGHT` (20), `TIME_PENALTY_PER_MS` (0.002), `MAX_TIME_PENALTY` (10) in `rl/modules/reward.py` are placeholders. Medium is not tuned on the Mac (evaluations
about 20 h per model Mac-calibrated). Compare arms per validation dataset with one denominator; one seed means differences of about 1% are noise-level, so
treat a clear loser as out and keep the rest for the test-set run.

## 5. Decisions made (2026-11-11)

- Exp 11 = Exp 10 queue with the corrected engine horizon and the new cost model; 50 / 50 / 10 test instances (large: every 5th of the sorted 50); 3 seeds on
  small/medium, 1 on large; controls FCR (29) and VNR (28); no second reward in stage 1; logs capped at 20 restarts (controls 3) + compact cost trace of every restart;
  references frozen. ASt (the time-aware reward) runs as stage 2 with 3 seeds on small + medium because it is the arm that learned the FCR-then-VNR rule.
- Exp 12 = RL picks an improvement sequence from a library of 11, destroy + repair fixed to random + first-fit (no adaptive roulette: weights have no floor and
  collapse, and it confounds attribution); 3 reward arms R1/R2/R3 (user's idea of an end-of-restart reward is arm R3, kept as a fair test; R2 is my expected winner);
  1M steps; **1 seed per arm first**; controls only for FCR>VNR, VNR>reloc and Kisialiou's chain (library fcr/vnr equal Exp 11's controls).
- Do not copy Kisialiou's sequence as a method; the portfolio ("Kisialiou block + cheap tail", offline estimate 1.0041 / 1.0102 / 1.0052 vs Kisialiou 1.0106 /
  1.0338 / 1.0071) is the baseline any restart-level RL has to beat, and Kisialiou's chain is one option in the library.

## 6. Parked ideas / TODO

- Ablations of the fixed pair: a random-favouring destroy mixture (random 70 / Shaw 15 / worst 15), the engine roulette; two fixed controls Shaw+first-fit+FCR (action 13)
  vs random+first-fit+FCR (29) to see whether the opening Shaw/worst destroy mattered.
- Library with intensity levels; autoregressive sequence builder (needs masks for no-change repeats, a stop action charged for time, one reward per sequence, warm
  start from the library: `improvement_chain_v2` failed by chaining one idempotent operator).
- Fuel/charter-ratio test (`PSVPP_FUEL_PRICE=7583.33` for the original ratio) if the policies collapse onto VNR again.
- Hybrid evaluation: reconstruct portfolios from Exp 11/12 restart tapes, then confirm with a real budget-split run.
- Paper framing: keep "RL rediscovers reduce-first-then-polish" (Exp 9 finding 7); the Exp 9 win over the reference was the missing first-fit (old-pool ablation);
  first-fit in the pool is worth 6-10%; compare only against the first-fit references.
- Housekeeping: `CLAUDE.md` "Active plan" paragraph is stale (2026-07-30); mirror this plan in Notion if needed; push the branch when the user says so.
