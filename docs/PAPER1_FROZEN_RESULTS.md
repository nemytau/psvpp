# Paper 1 — frozen result: RL-enforced ALNS with the `op_triple_v2` action space (frozen 2026-11-20)

> **2026-11-27: published as is, known bugs deferred.** These results were produced with bugs that are to be fixed after Paper 1, among them: the departure spread is not enforced after construction, and the insertion cost is wrong. See `docs/KNOWN_BUGS.md`; the definition of the experiment is `docs/PAPER1_FROZEN_EXPERIMENT.md`.

This is the result Paper 1 reports. Git tag **`paper1-triple-v1`** marks the commit that contains the code, the analysis and this record. Nothing below is to be re-run or re-tuned for the paper;
a changed number needs a new tag and a new entry here, and the old one stays.

## What is frozen

- **Arm**: PPO (Stable-Baselines3) choosing, at every ALNS iteration, one of 48 triples (3 destroy x 4 repair x 4 improvement operators) = action space `op_triple_v2`; state `features_improvement_v3`; reward `gain_time_v1` (g1);
  1M training steps, entropy coefficient 0.01, 300 iterations per restart, matched 165-instance training set per size, **sampled** (not greedy) evaluation.
- **Baselines**: Kisialiou original ALNS and the adaptive weighted ALNS (pool of 3 destroy x 4 repair with first-fit), 3 evaluation seeds each (42 = frozen reference, 43, 44). Also in the master denominator: the library arms `v2` / `g1`, the fixed fcr>reloc control and Experiment 11's models and controls (`docs/EXP12_CHAIN_ANALYSIS.md` section 0).
- **Protocol**: unit = the dataset (50 test instances per size; large = 10 original + 40 extra); every method gets the CPU time of the frozen Kisialiou reference run on that instance (5 restarts x 300 iterations) as its budget; the Python decision overhead is charged at 6.64 us per decision (corrected 2026-11-26; 5.7 us was the library arms' charge);
  all ratio tables use ONE denominator, the **new master denominator** (cheapest final cost of any run of any method on the dataset, including every triple run); 1.0000 = best.
- **Seeds**: triple small and medium 42-46, large 42-44 (50 instances). Seeds 42-44 of small and medium were trained and evaluated on the first rented server (2026-11-13 chain), everything else on the second (2026-11-16/17); same machine type (CCX33, 4 pinned workers), the second 1-3% faster on the speed probe (about 0.02% in cost).

## The numbers (mean ratio to the best; seed-mean cost per dataset; `docs/paper1_frozen/report_triple.md`, `docs/EXP12_CHAIN_ANALYSIS.md` section 12)

| method | small | medium | large | overall (150) |
|---|---|---|---|---|
| Kisialiou original, 3 seeds | 1.0256 | 1.0750 | 1.0318 | 1.0441 |
| Adaptive, 3 seeds | 1.0246 | 1.0873 | 1.0931 | 1.0683 |
| v2 library, 5 / 5 / 3 seeds | 1.0228 | 1.0572 | 1.0366 | 1.0389 |
| g1 library, 5 / 5 / 3 seeds | 1.0132 | 1.0566 | 1.0398 | 1.0366 |
| **triple (`op_triple_v2`), 5 / 5 / 3 seeds** | **1.0070** | **1.0408** | **1.0318** | **1.0265** |

Geometric mean cost triple / Kisialiou per dataset: 0.9840 (95% CI 0.9677..0.9965) small, 0.9697 (0.9556..0.9832) medium, 1.0002 (0.9930..1.0065) large; against the adaptive baseline 0.9846 / 0.9590 / 0.9448 (cheaper on 48 / 50 / 50 datasets, p < 0.0001).
**Qualification that must travel with these numbers**: the mean advantage comes from vessel-saving events (fewer / equal / more vessels than Kisialiou in 44/705/1, 139/605/6, 33/401/16 run x dataset pairs); at equal fleet the triple is slightly dearer (1.0005 / 1.0031 / 1.0058), and on the typical large dataset Kisialiou is cheaper (triple cheaper on 8 of 50, Wilcoxon p 0.0019). Report the means together with the per-dataset tests and the equal-fleet comparison.

## Derived for Paper 1: the ratio against the three compared methods (2026-11-23)

The paper reports three methods, so a ratio against the master denominator would divide by
the cost of runs it never describes, and no method would reach 1.0000 on more than a few
datasets. It therefore uses a second, derived denominator: on each dataset the cheapest
seed-mean cost of **the three methods it compares** (Kisialiou original = ALNS-FI, adaptive
= ALNS, triple = the RL-enhanced variant). The frozen tables above are unchanged; this is an
additional denominator, not a replacement.

| method | small | medium | large |
|---|---|---|---|
| ALNS (adaptive, 3 seeds) | 1.0173 | 1.0465 | 1.0678 |
| ALNS-FI (Kisialiou, 3 seeds) | 1.0184 | 1.0347 | 1.0076 |
| RL-enhanced (triple, 5/5/3 seeds) | 1.0005 | 1.0022 | 1.0076 |

Computed by `code/frozen_results.py` in the paper repository, which imports
`scripts/analyze_exp12*.py` and calls their loaders, so the run selection and every cost
come from the code above. Its `--validate` reproduces, from the same files: the mean ratios
of section 1 under the master denominator, the mean restart counts of section 3 (23.3 / 54.9
/ 202.2 and 5), the operator shares of section 6, and the adaptive layer's selection shares
in `output/exp12_analysis/policies_weights/report.md`. All agree to the published decimals.

## Where everything is

- **Code**: scripts `scripts/run_exp8_rerun.py` (queue; `--exp12 --action-space op_triple_v2`, `--extra-large`), `scripts/run_experiment_rl_improvement_mvp.py` (training / evaluation), `rl/modules/reward.py` (`gain_time_v1`), server tooling `scripts/server/`.
- **Launch commands** (queue prefixes `exp12t`, `exp12tx`):
  - first server: `--exp12 --action-space op_triple_v2 --arms g1 --train-seeds 42,43,44 --sizes small,medium --sampled-eval` (queue 6 of `scripts/server/chain_20261113.sh`);
  - second server: `scripts/server/launch_exp11.sh runq triple_large --exp12 --action-space op_triple_v2 --arms g1 --train-seeds 45,46 --large-train-seeds 42,43,44 --sizes small,medium,large --sampled-eval --then --exp12 --extra-large --action-space op_triple_v2 --arms g1 --large-train-seeds 42,43,44 --sampled-eval`
    (111 tasks, 2026-11-16 13:14 - 2026-11-17 00:21 UTC, 0 failures, reference check identical to the frozen copy);
  - one training job: `scripts/run_experiment_rl_improvement_mvp.py --sizes <size> --eval-seeds 42 --max-iterations 300 --seed <s> --baseline-action-module adaptive_weighted_v2 --datasets-per-size 50 --action-module op_triple_v2 --state-module features_improvement_v3 --reward-module gain_time_v1 --train-timesteps 1000000 --ent-coef 0.01`.
- **Results and models** (on the SSD, `output/` is a symlink to `/Volumes/TimSSD/psvpp/output/`; NOT in git): `output/exp12t__g1__gain_time_v1__{small,medium}__s42..46`, `output/exp12t__...__large__s42..44` (first 10 large instances), `output/exp12tx__...__large__s42..44` (the other 40), `output/exp12tx__reference__large`, trained policies `output/exp12t__g1__gain_time_v1__<size>__s<seed>__train/model/ppo_rl_improvement_mvp.zip`; evaluation logs under `logs/exp12t*`, `logs/exp12tx*` (2.6 GB, operator usage and trajectories).
  **The SSD holds the only copy** (both rented servers are gone): keep a second copy of `output/exp12*`, `output/exp11*`, `runs/baseline_kisialiou_cache/` and `logs/exp12t*` somewhere else.
- **Pins** (`docs/paper1_frozen/`): `inputs.sha256` (448 result files the analysis reads: results.csv, restart_results.csv, summary.json, run_manifest.json of every job), `models.sha256` (the 13 trained policies and their manifests), `report_triple.md` and `ratio_table_per_dataset_new_master.csv` (the final analysis output), `environment.txt`.
  Verify the SSD against the pins: `python scripts/freeze_paper1_results.py --check` (exit code 1 on any change or missing file).
- **Analysis**: `python scripts/analyze_exp12_triple.py` regenerates `report_triple.md` and the per-dataset table (fixed bootstrap seed; the output is identical to the frozen copy); background and the earlier sections in `docs/EXP12_CHAIN_ANALYSIS.md`.

## Not part of the frozen claim

Time-to-target and operator-weight analyses for the new runs, a non-RL selection baseline over the same action space, a null-state PPO ablation, and Experiment 8-10 greedy results (void, see `docs/EXP12_CHAIN_ANALYSIS.md` section 4) are open items, not results.
