# Experiment 12 — analysis of the 2026-11-13 server chain (written 2026-11-16)

Results of the nine queues that ran on the rented Hetzner server from 2026-11-13 11:52 UTC to 2026-11-14 19:52 UTC (about 32 h, 0 failures, every reference check identical to the frozen copy):
pilot with a doubled budget, tax sweep (validation), `g1` extension, Experiment 11 sampled re-evaluation, controlled action-space run, two more evaluation seeds of the baselines.
Design and rationale: `docs/EXP11_12_RUNBOOK.md`, `docs/PAPER1_ACTION_SPACE_PLAN.md`. Everything below is computed by the scripts listed in section 10 (all uncommitted).

## 0. Protocol, unit, denominators

- **Unit of analysis = the dataset**: the final best cost of the whole consecutive search on that instance. Restarts are parts of one search, never a unit. 50 test instances per size (large: 10 original + 40 extra).
- **Budget**: CPU seconds of the Kisialiou reference run (5 restarts x 300 iterations), identical for every method on a dataset (checked again: CPU of every new run / Kisialiou CPU = 1.000, max 1.0045). Wall time of learned runs is 1.35-2.8x the CPU budget (Python policy overhead is charged only at the calibrated 5.7 us per decision for the library arms, 6.64 us for the triple arm).
- **Learned arms**: 11 improvement sequences, destroy and repair fixed to random + first-fit (the "library"); reward `v2` = `alns_score_time_v2`, `g1` = `gain_time_v1`; 1M PPO steps, matched 165-instance training set per size, **sampled** evaluation. Seeds: 5 / 5 / 3 (small / medium / large) for both arms.
- **Baselines**: Kisialiou original ALNS and the adaptive ALNS without improvement operators, now with **three evaluation seeds** (42 = the frozen reference, 43 and 44 from the baseline-seed queues); the fixed fcr>reloc control has one run.
- **One denominator for every ratio table below (the "master denominator")**: on each dataset, the cheapest final cost of ANY run of ANY method of the 5-restart protocol: Kisialiou and adaptive (3 seeds each), fcr>reloc, v2 and g1 (every seed), g1 with the `op_triple_v2` action space (3 seeds), Experiment 11's models with greedy and with sampled evaluation (5 seeds), Experiment 11's two fixed controls. 1.0000 = best. Rows "mean of n seeds" use the mean cost of the seeds per dataset. Adding runs lowers the denominator, so every ratio is higher than in the 2026-11-13 report (v2 only, denominator of fewer runs): by about 0.008 on small, 0.03 on medium and 0.016 on large, for all methods alike (extra baseline seeds, `g1`, the triple arm and the Exp 11 runs found cheaper solutions on some datasets).
  Exceptions, each named where used: the validation sweep (section 1, different instances), the pilot (section 6, doubled budget), and **paired comparisons**, which are explicit pairs (geometric mean of cost A / cost B per dataset, bootstrap interval resampling datasets, exact Wilcoxon on the log ratios, sign test).
- Experiment 11's models were evaluated on the first 10 large instances only (every 5th); large averages over those 10 are NOT comparable with the 50-dataset averages (they flatter the learned arms).

## 1. Tax sweep (validation set) and the pre-declared rule: **g1 stays**

Rule fixed on 2026-11-13 before any result existed, never applied to the test set: candidate `g2` = the arm with the lowest mean over (small seed-mean, medium) of the geometric-mean cost ratio against Kisialiou, among the arms whose minimum-fleet count is not below `g1`'s; if no arm beats `g1` by more than the seed spread (`g1` seed 42 against 43 on small), `g1` stays.

Denominator of this table: Kisialiou's final cost on the same validation dataset (as pre-declared); 50 small and 50 medium validation instances; small 2 seeds, medium 1 seed; geometric mean over datasets, below 1.0000 = cheaper than Kisialiou.

| arm (tax per ms, late bonus) | small, seed-mean | medium | score = mean of the two | min-fleet datasets small / medium | restarts per dataset small / medium |
|---|---|---|---|---|---|
| **g1 (3e-3)** | **0.9630** | 0.9875 | **0.9752** | 49.5 / 48 | 94 / 292 |
| 3e-4 | 0.9668 | 0.9854 | 0.9761 | 48.5 / 48 | 38 / 54 |
| 1e-4 | 0.9672 | 0.9960 | 0.9816 | 48.5 / 45 | 18 / 38 |
| 3e-5 | 0.9957 | 1.0025 | 0.9991 | 45.5 / 43 | 10 / 10 |
| 0 (no tax) | 0.9702 | 0.9893 | 0.9798 | 48.0 / 47 | 12 / 45 |
| 3e-4 + late bonus 10 | 0.9714 | 0.9858 | 0.9786 | 48.5 / 48 | 23 / 54 |
| 1e-3 (small only) | 0.9638 | — | — | 49 / — | 62 / — |
| 3e-3 + late bonus 10 (small only) | 0.9716 | — | — | 48.5 / — | 58 / — |

Seed spread of `g1` on small (0.9595 vs 0.9660): **0.0065**. No arm has a lower score than `g1` (best challenger 3e-4: +0.0009), so the rule, read strictly or loosely, keeps **`g1`; no `g2` run on the test set**. Findings behind it: the response is flat between tax 3e-3 and 3e-4 (differences below the seed spread; 1e-4 is slightly worse on medium) and deteriorates at 3e-5 and below, where the policy picks heavy sequences and completes 2-30x fewer restarts; the late-iteration bonus does not help. The earlier estimate that the tax is 50-10000x too high (from opportunity cost along the anytime curves) did **not** translate into a better policy. Report: `output/exp12_analysis/sweep/report.md`, figure `sweep_tax_vs_cost.png`.

## 2. Master table (test set, master denominator, mean ratio to the best; 1.0000 = best)

| method | small (50) | medium (50) | large (50) | overall (150) |
|---|---|---|---|---|
| Kisialiou, mean of 3 seeds | 1.0256 | 1.0671 | 1.0318 | 1.0415 |
| Adaptive (no chain), mean of 3 seeds | 1.0246 | 1.0793 | 1.0931 | 1.0657 |
| fixed fcr>reloc (1 run) | 1.0259 | 1.0629 | 1.0563 | 1.0484 |
| v2 library, mean of 5 / 5 / 3 seeds | 1.0228 | 1.0492 | 1.0366 | 1.0362 |
| g1 library, mean of 5 / 5 / 3 seeds | 1.0132 | 1.0487 | 1.0398 | 1.0339 |
| g1 with `op_triple_v2` (controlled run), mean of 3 seeds | 1.0082 | 1.0347 | not run | — |
| Exp 11 main (`delta_cost_v9`, triples), **sampled**, mean of 5 / 5 / 3 seeds | 1.0222 | 1.0573 | 1.0498 (10 inst.) | — |
| Exp 11 ASt (`alns_score_time_v1`, triples), **sampled** | 1.0238 | 1.0495 | 1.0224 (10 inst., 1 seed) | — |
| Exp 11 main, greedy (as originally evaluated) | 1.1049 | 1.1158 | 1.0769 (10 inst.) | — |
| Exp 11 ASt, greedy (as originally evaluated) | 1.1931 | 1.2964 | 1.0759 (10 inst., 1 seed) | — |

Per-dataset table in the Kisialiou-paper style (rows = datasets, columns = methods, size-group and overall average rows): `output/exp12_analysis/chain/master_table_per_dataset.csv`; every run separately: `master_table_per_run.csv`; the main report with all per-size tables: `output/exp12_analysis/v2_g1/report.md`.
Datasets on which a run uses as few vessels as the best run of any method (mean over seeds, of 50): small Kisialiou 46.3, adaptive 47, fcr>reloc 47, v2 47, g1 48.4, triple 49; medium Kisialiou 35.7, adaptive 35, fcr>reloc 38, v2 40.2, g1 40.6, triple 44; large Kisialiou 38.7, adaptive 25, fcr>reloc 35, v2 38, g1 36.7.

## 3. Learned arms against the baselines (seed-mean against seed-mean)

Both sides use their mean cost per dataset (learned arms 5 / 5 / 3 seeds, Kisialiou and adaptive 3 seeds). Geometric mean of cost A / cost B per dataset; A cheaper / equal / dearer on that many datasets.

| size | A | B | geometric mean A/B (95% CI) | A cheaper / equal / dearer | Wilcoxon p | sign p |
|---|---|---|---|---|---|---|
| small | v2 | Kisialiou | 0.9973 (0.9883..1.0087) | 17/16/17 | 0.83 | 1.00 |
| small | g1 | Kisialiou | 0.9892 (0.9796..0.9971) | 17/14/19 | 0.56 | 0.87 |
| small | g1 | adaptive | 0.9899 | 45/1/4 | <0.0001 | <0.0001 |
| small | g1 | fcr>reloc | 0.9895 | 40/7/3 | <0.0001 | <0.0001 |
| medium | v2 | Kisialiou | 0.9834 (0.9717..0.9943) | 20/2/28 | 0.61 | 0.31 |
| medium | g1 | Kisialiou | 0.9829 (0.9710..0.9941) | 19/2/29 | 0.96 | 0.19 |
| medium | g1 | adaptive | 0.9720 | 50/0/0 | <0.0001 | <0.0001 |
| medium | g1 | fcr>reloc | 0.9876 | 36/0/14 | <0.0001 | 0.0026 |
| large | v2 | Kisialiou | 1.0046 (0.9956..1.0135) | 5/0/45 | <0.0001 | <0.0001 |
| large | g1 | Kisialiou | 1.0078 (0.9986..1.0171) | 6/0/44 | 0.0001 | <0.0001 |
| large | g1 | adaptive | 0.9520 | 50/0/0 | <0.0001 | <0.0001 |
| small | v2 | g1 | 1.0081 (1.0001..1.0208) | 19/13/18 | 0.53 | 1.00 |
| medium | v2 | g1 | 1.0005 (0.9960..1.0053) | 38/3/9 | 0.0004 | <0.0001 |
| large | v2 | g1 | 0.9968 (0.9910..1.0029) | 31/0/19 | 0.27 | 0.12 |

- **Learned arms beat the adaptive baseline and the best fixed sequence (fcr>reloc) on every size**, per dataset: cheaper than adaptive on 43-50 of 50 datasets and than fcr>reloc on 36-44 of 50 (all p <= 0.0026). This part of the 2026-11-13 conclusion stands.
- **Small and medium: no per-dataset difference to Kisialiou.** The geometric-mean gain (1-2%) comes from a few datasets on which a learned run saves a vessel (small: `g1` fewer vessels than the frozen Kisialiou run in 17 of 250 run x dataset pairs, never more; medium 38 fewer, 5 more). At equal fleet, Kisialiou is at least as good: small gm 1.0001 (cheaper/equal/dearer 57/118/58), medium `g1` 1.0017 (25/20/162), `v2` 1.0006 (54/31/122).
- **Large: Kisialiou is ahead on the typical dataset** (seed-mean against seed-mean it is cheaper on 44-45 of 50 datasets, p < 0.0001 for both arms); at equal fleet the learned runs are dearer in 113-122 of 125-132 pairs (gm 1.0037-1.0039).
- **`g1` and `v2` are indistinguishable** overall: `g1` is ahead on small by the fleet effect, `v2` is cheaper on 38 of 50 medium datasets by a negligible margin, large equal.
- **The frozen single Kisialiou run was unlucky on small**: ratios of its three runs 1.0340 / 1.0163 / 1.0265 (SD 0.0088; medium 1.0712 / 1.0600 / 1.0700; large 1.0358 / 1.0372 / 1.0223). Against its 3-seed mean the frozen run is 0.67% dearer on small (sign test p = 0.024). The adaptive baseline is stable (SD 0.0004 small). Every earlier comparison against the single frozen run overstated the learned arms' margin on small.
- Seed spread of the learned arms (SD of the mean ratio between seeds): v2 0.0082 / 0.0035 / 0.0081, g1 0.0043 / 0.0036 / 0.0064 (small / medium / large); the learned policies are again fixed, seed-specific mixes of sequences (different dominant sequence per seed, persistence 0.61 / 0.69 / 0.65 against 0.46 / 0.58 / 0.50 for independent draws): `report_sequences.md`.

## 4. The greedy evaluation was an artifact: Experiment 11 models re-evaluated with sampled actions

Same trained models (`op_triple_v2`, 200k steps, old 65-instance training set; rewards `delta_cost_v9` = "main" and `alns_score_time_v1` = "ASt"), same frozen references; only the evaluation differs (queue `exp11s`). Denominator: master.

| comparison (seed-mean of the same models, per dataset) | small | medium | large (10 inst.) |
|---|---|---|---|
| main: sampled / greedy, geometric mean (cheaper on) | 0.9278 (50/50) | 0.9496 (48/50) | 0.9746 (9/10) |
| ASt: sampled / greedy | 0.8637 (50/50) | 0.8112 (50/50) | 0.9516 (10/10) |
| main sampled / Kisialiou (frozen) | 0.9899 (14/14/22) | 0.9885 (12/2/36) | 1.0074 (1/0/9) |
| ASt sampled / Kisialiou (frozen) | 0.9916 (12/20/18) | 0.9809 (21/5/24) | 0.9821 (2/0/8) |
| main greedy / Kisialiou (the earlier result) | 1.0670 | 1.0410 | 1.0337 |
| ASt greedy / Kisialiou (the earlier result) | 1.1481 | 1.2092 | 1.0321 |

- **Every Exp 11 model improves with sampling**; the models that looked 4-21% worse than Kisialiou are at parity with it on small and medium (Wilcoxon p 0.17-0.78) and beat the adaptive baseline and both fixed controls on most datasets.
- **The greedy policies were degenerate**: every greedy model plays a single triple for all decisions on medium (top share 1.00), and the different seeds collapse onto the same few actions: on small main s42-s45 give the same mean ratio (1.0529) and the same win/tie/loss counts (s44 and s45 identical on every dataset), on medium all five ASt models give 1.2964-1.2965 and main s42 = s46. That is the "seed oddity" left open for Exp 11; the previous-action feedback in the state was thought to make argmax repeat its first choice (note 2026-11-26: not established; the frozen triple policies hardly react to those features, see docs/PAPER1_FROZEN_EXPERIMENT.md section 7). No two sampled models are identical. The sampled policies are mixtures (top triple 0.24-0.90, 2-18 triples above 1%).
- **Exp 8-11 conclusions that rest on greedy evaluation (collapse onto one fixed action, "RL does not beat Kisialiou") are void** until re-evaluated; only Exp 11 has been re-evaluated so far.
- **After the correction the Exp 11 models are as good as the Exp 12 library arms** (library / Exp 11 sampled, seed-mean: g1 vs main 0.9927 small, 0.9915 medium, 0.9878 large; g1 vs ASt 0.9910 / 0.9992 / 1.0132; v2 vs ASt 0.9990 / 0.9997 / 1.0114). The 7-19% gap reported on 2026-11-13 between Exp 12 and Exp 11 (geometric mean, v2 against Exp 11 main / ASt) was the evaluation, not the action space or the package.

## 5. Controlled action-space comparison: `op_triple_v2` against the improvement library (g1 reward, 1M steps, matched seeds 42-44)

Same reward, steps, training set, sampled evaluation and references; the triple arm chooses destroy, repair and one improvement operator (48 triples), the library arm fixes random + first-fit. Denominator: master.

| | small | medium |
|---|---|---|
| mean ratio, triple seeds 42 / 43 / 44 | 1.0091 / 1.0012 / 1.0144 | 1.0426 / 1.0374 / 1.0240 |
| mean ratio, library seeds 42 / 43 / 44 | 1.0168 / 1.0163 / 1.0158 | 1.0476 / 1.0472 / 1.0467 |
| triple (3-seed mean) / library (3-seed mean), geometric mean (95% CI) | 0.9932 (0.9783..1.0036) | 0.9894 (0.9786..0.9982) |
| triple cheaper / equal / dearer; Wilcoxon p; sign p | 10/11/29; 0.020; 0.0034 | 19/3/28; 0.22; 0.24 |
| triple / Kisialiou (3-seed mean) | 0.9850 (0.9685..0.9970), 13/12/25 | 0.9709 (0.9566..0.9843), 24/3/23 |
| datasets at the minimum fleet (triple seeds; library seeds) | 49, 50, 48; 48, 48, 48 | 43, 43, 46; 41, 41, 41 |
| fewer / equal / more vessels, triple vs library (3 seeds x 50) | 4/145/1; at equal fleet gm 1.0004 | 9/141/0; at equal fleet gm 1.0009 |
| restarts completed per dataset | 19.7 (library 89.8) | 68.2 (library 321) |

- **The triple arm is ahead in all three matched seeds on both sizes** (mean ratio), the margin 0.7% (small) and 1.1% (medium) in geometric mean.
- **It comes entirely from the fleet size**: the triple arm saves a vessel in 4 (small) / 9 (medium) of 150 run x dataset pairs and never needs more on medium; at equal fleet it is slightly dearer (1.0004 / 1.0009; dearer on most pairs) because its heavier operators allow 4-5x fewer restarts. On the typical dataset the triple arm is dearer (29 of 39 non-tied small datasets).
- **What it chooses**: improvement mostly fcr (62% small, 65% medium), vnr 15-26%, reloc 7-15%, swap 1-8%; repair mostly first-fit (57-65%); destroy differs by seed (small: worst-removal 64%; medium: shaw 38%, random 34%, worst 28%, individual seeds 0.38-0.77 on one operator). So the policy does use destroy and repair choices, but first-fit repair and fcr dominate, i.e. the fixed pair of the library arm plus fcr.
- Three seeds and two sizes only: treat as evidence that restricting the action space to improvement sequences (Exp 12's design choice) neither helps nor costs much, not as a ranking of action spaces.

## 6. Pilot: Kisialiou with 10 restarts instead of 5 (small, 50 instances, 3 seeds of each learned arm)

- **Reference check passed**: the first 5 restarts of the 10-restart Kisialiou run reproduce the frozen run on 50/50 datasets (adaptive: all complete restarts, 50/50); the final cost is never worse; budget 2.023x.
- **Kisialiou gains almost nothing from the doubled budget** (restarts 6-10 improved 8 of 50 datasets; gm 0.9998), adaptive 0.9989, fcr>reloc 0.9993; **the learned arms gain more**: v2 0.9974 (cheaper on 31/50), g1 0.9931 (28/50).
- Against the frozen Kisialiou run at the same budget (geometric mean, 3-seed means): v2 0.9874 (budget 5) -> 0.9851 (budget 10); g1 0.9852 -> 0.9787 (CI 0.9579..0.9954). Mean ratio (denominator: cheapest of the 9 runs listed at that budget; Kisialiou 1.0337 -> 1.0336, v2 1.0186 -> 1.0156, g1 1.0161 -> 1.0081). The ranking does not change; the learned arms' margin grows slightly with budget. Report both budgets (5 = frozen main, 10 = sensitivity), as pre-declared. Caveat: the single Kisialiou run is the frozen seed 42, the worst of its three runs on small.

## 7. Completion time (anytime performance, restarts concatenated)

Mean ratio of the best cost found by a fraction of the dataset's CPU budget (master denominator; 1.0000 = best; seed-means):

| size | method | 10% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|---|
| small | Kisialiou (3 seeds) | 1.1362 | 1.0633 | 1.0455 | 1.0310 | 1.0257 |
| small | adaptive (3 seeds) | 1.0851 | 1.0562 | 1.0376 | 1.0298 | 1.0270 |
| small | v2 (5 seeds) | 1.1033 | 1.0540 | 1.0280 | 1.0262 | 1.0228 |
| small | g1 (5 seeds) | 1.0825 | 1.0369 | 1.0222 | 1.0134 | 1.0132 |
| medium | Kisialiou | 1.1655 | 1.0975 | 1.0812 | 1.0703 | 1.0671 |
| medium | adaptive | 1.1359 | 1.1073 | 1.0891 | 1.0821 | 1.0793 |
| medium | v2 | 1.0743 | 1.0651 | 1.0550 | 1.0531 | 1.0492 |
| medium | g1 | 1.0730 | 1.0610 | 1.0537 | 1.0508 | 1.0487 |
| large | Kisialiou | 1.1041 | 1.0596 | 1.0439 | 1.0358 | 1.0318 |
| large | adaptive | 1.1327 | 1.1161 | 1.1050 | 1.0998 | 1.0938 |
| large | v2 (3 seeds) | 1.0624 | 1.0499 | 1.0406 | 1.0389 | 1.0366 |
| large | g1 (3 seeds) | 1.0619 | 1.0501 | 1.0476 | 1.0421 | 1.0398 |

- The learned arms are ahead of Kisialiou early on every size (at 10% of the budget by 0.03-0.09 on small and medium, 0.04 on large); the lead shrinks over time on small and medium and turns into a small deficit at the end on large.
- **Time to the frozen Kisialiou final cost**: reached by v2 on 33-42 / 19-33 / 4-9 of 50 small / medium / large datasets and by `g1` on 36-42 / 12-19 / 5-15; the other two Kisialiou runs reach it on 41-43 / 28-32 / 21-24. So on small and medium the learned arms are in the range of Kisialiou's own seed variation, on large they fall short. To within +1% of that cost the learned arms are as fast as or faster than Kisialiou on about half of the datasets (median share of the budget 0.003-0.009 small, 0.005-0.039 medium against 0.011 / 0.013 for Kisialiou).
- **Time to %best (added 2026-11-16, report `report_time.md`, figure `time_to_target.png`).** The Kisialiou-final-cost target above is one dataset-specific mixture of loose and tight targets and a poor summary of convergence speed. Better: the time to reach a cost <= tau x the master denominator (tau = 1.05 / 1.02 / 1.01 / 1.005) on the CPU clock of the budgets; every (seed, dataset) search is one run; time in % of the dataset's budget; a run that does not reach the target counts as 100% in the mean. Median time over the runs (in brackets the share of runs that reach the target inside the budget, `-` = fewer than half) and mean time:

| size | method | median, tau 1.02 | median, tau 1.005 | mean, tau 1.02 | mean, tau 1.005 |
|---|---|---|---|---|---|
| small | Kisialiou (3 seeds) | 3.4% (93%) | 6.3% (85%) | 16% | 25% |
| small | adaptive (3) | 3.1% (91%) | 42% (67%) | 15% | 50% |
| small | fixed fcr>reloc (1) | 0.2% (92%) | 7.2% (80%) | 13% | 31% |
| small | v2 (5) | 0.2% (94%) | 2.6% (87%) | 11% | 22% |
| small | g1 (5) | 0.2% (97%) | 5.0% (91%) | 8.4% | 20% |
| medium | Kisialiou | 20% (71%) | 22% (69%) | 40% | 43% |
| medium | adaptive | 61% (54%) | - (9%) | 55% | 94% |
| medium | fixed | 8.8% (76%) | - (36%) | 30% | 74% |
| medium | v2 | 3.6% (80%) | 11% (73%) | 25% | 38% |
| medium | g1 | 2.4% (80%) | 47% (58%) | 24% | 54% |
| large | Kisialiou | 18% (77%) | 21% (76%) | 37% | 41% |
| large | adaptive | - (15%) | - (0%) | 90% | 100% |
| large | fixed | 15% (70%) | - (18%) | 39% | 87% |
| large | v2 (3) | 4.1% (74%) | - (48%) | 33% | 62% |
| large | g1 (3) | 6.3% (73%) | - (45%) | 35% | 66% |

  Per dataset (mean over the seeds of the capped time, exact sign test), datasets on which `g1` is faster / slower than Kisialiou at tau 1.05 / 1.02 / 1.01 / 1.005: small 42/8, 41/9, 38/12, 32/17 (p < 0.001, < 0.001, < 0.001, 0.044); medium 41/4, 39/6, 29/16, 14/30 (p < 0.001, < 0.001, 0.072, **0.023 with Kisialiou faster**); large 35/13, 33/15, 23/25, 12/35 (p 0.002, 0.013, 0.885, **0.001 with Kisialiou faster**). `v2`: small 40/10, 37/13, 40/10, 33/16; medium 39/5, 37/7, 34/10, 29/15 (p 0.049 at 1.005); large 34/12, 31/15, 18/28, 10/36 (Kisialiou faster at 1.005, p < 0.001).
- **The early lead is not specific to learning on small.** The fixed fcr>reloc control (no learning) is as fast as `g1` per dataset at every tau on small (`g1` faster / slower 28/22, 26/24, 27/23, 29/19; all p >= 0.19) and faster than `v2` at tau 1.05 (v2 17/32, p 0.044). On medium and large `g1` is faster than the fixed control at tau 1.05 (30/13 and 32/12, p <= 0.014; `v2` 31/12 on large, p 0.005, but only 28/15 on medium, p 0.066) and both arms are faster at tau 1.005 (`g1` 30/9 medium, 35/6 large; `v2` 37/6 and 30/7; p <= 0.001); at 1.02 and 1.01 they tie (exception: `v2` on medium at 1.01, 37/6, p < 0.001). The adaptive baseline (no improvement operators) is not faster than Kisialiou at tau <= 1.02 (equal on small, slower on medium 8/33 and large 0/44), so the lead is not simply "no improvement chain".
- **Wall clock (stress test, every second counted).** The learned runs' wall time exceeds their search CPU time: total wall / total CPU `g1` 2.00 / 1.45 / 1.21, `v2` 1.40 / 1.21 / 1.10, adaptive 1.36 / 1.11 / 1.03, Kisialiou 1.05 / 1.01 / 1.00 (small / medium / large). Wall = a + b x CPU with b close to 1 (`g1` 1.32 / 1.16 / 1.07) and a fixed part per run a = 6.7 / 20 / 54 s for `g1` (3.2 / 12 / 31 s `v2`, 0.4-0.6 s Kisialiou); a divided by the mean number of restarts is 0.08-0.13 s for `g1`, `v2` and Kisialiou, and the learned runs complete about 4-180 times as many restarts as Kisialiou's 5 (mean restarts per dataset: `v2` 18-38 / 87-159 / 223-535, `g1` 61-102 / 154-419 / 381-888 on small / medium / large). With every run's time axis stretched by its own wall / CPU factor on that dataset (uniform stretch assumed; part of the excess is trace logging that a deployed run would not pay, so this is a worst case): medium keeps the lead (`g1` mean time to tau 1.02 29% against 40%, ratio at 100% of the budget 1.0533 against 1.0671), small loses it (17% against 16%; ratio at 100% 1.0325 against 1.0257; the fixed part is as large as the whole budget), large is level at tau 1.02 (35% / 38% for `v2` / `g1` against 37%) and Kisialiou is ahead at 100% (1.0318 against 1.0388 / 1.0438). Figure `time_to_target_wallclock.png`.
- **Conclusion (revised 2026-11-16).** "RL reaches near-best solutions sooner than Kisialiou" is supported on the budget's CPU clock for loose and moderate targets (tau 1.05 and 1.02: median 0.1-0.2% / 1.6-3.6% / 3.0-6.3% of the budget on small / medium / large against 3.4% / 20% / 18%; faster per dataset on 31-42 of 50, p <= 0.026). It is not supported for the tightest target on medium (`g1`) and large, where Kisialiou is faster per dataset (p 0.023 / 0.001); it is shared with the non-learning fixed control on small; and it shrinks under the wall-clock stress test (medium keeps it, small loses it). "Time to Kisialiou's own final cost" (previous bullet) is not better, which fits: the learned arms lead early and that target is a late, tight one. Figures: `convergence_curves.png` (mean gap, median gap, share within 1%), `time_to_target.png`; report `report_time.md`, all in `output/exp12_analysis/v2_g1/`.

## 8. What this changes for Paper 1

1. **Evaluation protocol is a finding of its own**: greedy evaluation of policies whose state carries the previous action collapses to one action (the link to the previous action is not established, note 2026-11-26); sampled evaluation is needed. All Exp 8-11 statements based on greedy evaluation are void; Exp 11 is re-evaluated (section 4).
2. **Learned selection of improvement sequences is at Kisialiou's level on small and medium and clearly ahead of the adaptive baseline and of the best fixed sequence; behind Kisialiou on large**, at the same CPU budget, with the baselines averaged over three seeds (section 3).
3. **The action-space question is open again**: Exp 11's triples (sampled) equal the library; the controlled run puts the triple arm slightly ahead via fleet size (section 5). The Exp 12 premise that destroy and repair can be fixed is supported as "no loss", not as an improvement.
4. **The reward question is closed for now**: `g1` stays, the tax is not the lever (section 1); `v2` and `g1` are tied.
5. The mean-ratio differences between methods on small and medium are driven by a few datasets on which one run saves a vessel; per-dataset sign tests mostly show no difference. Report both the means and the sign tests, and the equal-fleet comparison.
6. **Convergence speed is a defined, qualified claim** (section 7, time to %best): the learned arms reach loose and moderate targets (within 5% / 2% of the best known cost) much sooner than Kisialiou on the CPU clock of the budgets, on every size; at the tightest target (0.5%) Kisialiou is as fast or faster on medium (`g1`) and large; on small the non-learning fixed fcr>reloc control is as fast; counting wall-clock overhead the lead survives on medium only. State the clock, the targets and the per-dataset tests together.
7. **The baselines' weights and the learned policies are different kinds of learner** (section 11): the baselines' weights are an online, within-restart, instance-dependent learner whose reward is dominated by cost-identical candidates (nothing collapses on average; Shaw removal gets switched off, random removal and first-fit are favoured); the learned arms play static, seed-specific mixes with almost no restart-phase or instance dependence. Two questions about the update rule (divisor, payment for cost-identical candidates) are open.

## 9. Caveats and open items

- Triple arm: 3 seeds, small and medium only (superseded by section 12: 5 / 5 / 3 seeds on all three sizes); Exp 11 sampled: large only 10 instances; the pilot: small only, one Kisialiou seed.
- Seeds of one arm share the training set and the evaluation seed 42; the datasets are the replication.
- Weights (section 11): the replay of the weight update leaves 1,529 of 6.75 million logged weights unexplained (14 files, not traced); whether the divisor (rewarded uses) and the payment for cost-identical candidates match Kisialiou et al. (2018) is not checked.
- No non-RL selection baseline over the same library (uniform random, best fixed mixture, bandit) and no null-state PPO ablation yet: without them the contribution of the learning cannot be separated from the library itself.
- Synthetic instances only; Kisialiou's re-implementation is not verified against the original paper; Exp 8-10 greedy results not re-evaluated.
- Nothing is committed or pushed (scripts below, queue code, rewards); `docs/EXPERIMENTS.md` and the runbook do not yet describe the matched training set, sampled evaluation, `v2`/`g1`, the greedy finding or the new queue modes.

## 10. Reproduce

```bash
python scripts/analyze_exp12_sweep.py                                          # validation sweep + decision rule -> output/exp12_analysis/sweep/
python scripts/analyze_exp12.py --arms v2,g1 --out output/exp12_analysis/v2_g1 --plots   # per-size reports (master denominator, baseline seeds 42,43,44)
python scripts/analyze_exp12_time.py --arms v2,g1 --out output/exp12_analysis/v2_g1      # anytime curves and time to target (about 3 min)
python scripts/analyze_exp12_sequences.py --arm g1 --out output/exp12_analysis/v2_g1     # which sequences the policies play
python scripts/analyze_exp12_chain.py                                          # master table, pilot, Exp 11 re-evaluation, controlled action-space run -> output/exp12_analysis/chain/
python scripts/analyze_policies_weights.py collect-baselines                    # replay of the baselines' weights from the reference logs (about 1 min)
python scripts/analyze_policies_weights.py collect-learned --arms g1,v2         # sequences played by the learned arms (about 4 min)
python scripts/analyze_policies_weights.py collect-triple                       # op_triple_v2 arm (about 1 min)
python scripts/analyze_policies_weights.py report                               # tables and figures -> output/exp12_analysis/policies_weights/ (section 11)
```
All results and logs are on the SSD (`output/`, `logs/`, `runs/`); the training logs of the chain stayed on the server (not pulled).

## 11. Operator weights in the baselines and what the learned arms play (added 2026-11-16)

Descriptive: shares of logged decisions, no cost comparison. Sources: the operator-usage logs of the frozen references (`logs/exp11__reference__*`, `exp12x__reference__*`, `exp12r43__reference__*`, `exp12r44__reference__*`: seeds 42 / 43 / 44, 50 instances per size, Kisialiou's 5 restarts and the adaptive ALNS's first 20 restarts), of the `g1` / `v2` evaluation runs and of the controlled triple run. The instance is the unit of the dependence tests (whole restarts shuffled across the datasets of the same size and seed). Script `scripts/analyze_policies_weights.py`, full report `output/exp12_analysis/policies_weights/report.md`, figures `baseline_weights_by_block.png` and `learned_sequence_mix.png` in the same folder.

### 11.1 How the baselines' weights work

- Pool `adaptive_weighted_v2`: 3 destroy operators (random, Shaw, worst removal; Kisialiou-calibrated) x 4 repair operators (first-fit, deep greedy, 2-regret, 3-regret), picked by roulette wheel over weights. Kisialiou's ALNS additionally runs its fixed 6-step improvement chain after every repair (no weights there); the adaptive ALNS has no improvement operators.
- Weights start at 1.0 in **every restart** (checked in the logs: the first 49 iterations of every logged restart carry weight 1.0) and are updated every **50 iterations** (`rl/rl_alns_environment.py`: 50 for restarts below 500 iterations, Kisialiou et al. 2018 Table 1; the Rust default of 10 is overridden). A 300-iteration restart therefore uses six weight vectors, the first one uniform; the update after iteration 300 is never used.
- w <- 0.4 w + 0.6 x score / count. Score 25 for a new best, 15 for a candidate better than the current solution, 20 for any other accepted candidate; from iteration 256 (aggressive phase, factor 0.85) only a new best is rewarded; no weight floor. The values follow Kisialiou et al. (2018) Table 1 according to `docs/PAPER1_ACTION_SPACE_PLAN.md` section 7.
- A candidate that costs exactly what the current solution costs is accepted (simulated annealing, probability exp(0) = 1) and paid 20; the engine has no check for solutions seen before.
- **The count is incremented only when an operator is rewarded** (`reward_operator`, `rust_alns/src/alns/context.rs`), so score / count is the mean score per rewarded use, not per use; an operator without any reward in a segment keeps 40% of its weight. Weights are bounded by 25; the smallest value in the logs is 0.4^5 = 0.01024.
- The logged `operator_weight` is the weight of the picked operator after that iteration's update. Replaying the rules above on the logged outcomes reproduces 99.98% of the 6,750,000 logged weights to 1e-6 (1,529 mismatches in 14 of 900 files, largest relative deviation 22%, cause not traced), which gives the full weight vectors below.

### 11.2 What the weights look like

Mean selection probability (= normalised weight) per operator, iterations 51-300, mean over 50 instances x 3 seeds x logged restarts (uniform would be 0.333 destroy, 0.250 repair):

| size | method | destroy: random | destroy: shaw | destroy: worst | repair: first-fit | repair: greedy | repair: regret-2 | repair: regret-3 |
|---|---|---|---|---|---|---|---|---|
| small | Kisialiou | 0.409 | 0.327 | 0.263 | 0.370 | 0.205 | 0.213 | 0.212 |
| small | Adaptive | 0.473 | 0.238 | 0.289 | 0.575 | 0.135 | 0.144 | 0.146 |
| medium | Kisialiou | 0.419 | 0.324 | 0.257 | 0.359 | 0.211 | 0.219 | 0.211 |
| medium | Adaptive | 0.486 | 0.176 | 0.337 | 0.503 | 0.159 | 0.166 | 0.172 |
| large | Kisialiou | 0.464 | 0.305 | 0.232 | 0.428 | 0.179 | 0.197 | 0.196 |
| large | Adaptive | 0.456 | 0.134 | 0.409 | 0.569 | 0.139 | 0.147 | 0.145 |

Concentration, block 2 (iterations 51-100) -> block 6 (251-300): effective number of operators 1 / sum p^2 (uniform: 3 destroy, 4 repair) and the largest probability, mean over restarts:

| size | method | destroy N_eff | destroy top p | repair N_eff | repair top p |
|---|---|---|---|---|---|
| small | Kisialiou | 2.87 -> 2.45 | 0.37 -> 0.48 | 3.59 -> 2.99 | 0.32 -> 0.43 |
| small | Adaptive | 2.60 -> 1.83 | 0.44 -> 0.67 | 2.90 -> 2.12 | 0.45 -> 0.67 |
| medium | Kisialiou | 2.86 -> 2.35 | 0.38 -> 0.51 | 3.64 -> 3.15 | 0.31 -> 0.40 |
| medium | Adaptive | 2.52 -> 1.70 | 0.46 -> 0.72 | 3.08 -> 2.56 | 0.42 -> 0.57 |
| large | Kisialiou | 2.81 -> 2.04 | 0.39 -> 0.60 | 3.46 -> 2.71 | 0.33 -> 0.51 |
| large | Adaptive | 2.31 -> 1.58 | 0.51 -> 0.76 | 2.77 -> 2.24 | 0.48 -> 0.66 |

- Both baselines sharpen from uniform towards **random removal and first-fit** during a restart; the adaptive ALNS far more than Kisialiou's.
- Nothing collapses on average (effective number of destroy operators by block 6: 1.6-1.8 adaptive, 2.0-2.5 Kisialiou, of 3; repair 2.1-2.6 and 2.7-3.15, of 4). What disappears is **Shaw removal**: its selection probability is below 2% in 28 / 39 / 49% of the adaptive baseline's restart-blocks on small / medium / large (Kisialiou 5 / 6 / 9%), and greedy and the regret operators are switched off in 29-40% of them (adaptive). The "Shaw-removal-only collapse" feared in the plan is not what the current protocol shows: Shaw is the operator that gets switched off.
- Switching off is permanent: an operator that is off in one block is off in the next with probability 0.98-0.99 (0.02-0.07 for operators that are on); 39-47% (adaptive) and 20-30% (Kisialiou) of the (operator, block) pairs have no reward at all.
- The pattern is a property of the algorithm and the instance set, not of a seed: the SD of an operator's mean probability over the three seeds is at most 0.020.

### 11.3 What earns the weights

Outcome of the iterations an operator took part in (iterations 1-250, share of its selections, three sizes pooled):

| method | operator | new best (score 25) | better than current (15) | accepted, worse (20) | accepted, same cost (20) | rejected (0) |
|---|---|---|---|---|---|---|
| Kisialiou | random | 0.041 | 0.008 | 0.014 | 0.429 | 0.509 |
| Kisialiou | shaw | 0.037 | 0.007 | 0.013 | 0.106 | 0.838 |
| Kisialiou | worst | 0.035 | 0.006 | 0.008 | 0.113 | 0.839 |
| Kisialiou | first-fit | 0.077 | 0.013 | 0.023 | 0.329 | 0.558 |
| Kisialiou | greedy | 0.015 | 0.004 | 0.006 | 0.190 | 0.786 |
| Kisialiou | regret-2 | 0.019 | 0.003 | 0.006 | 0.176 | 0.795 |
| Kisialiou | regret-3 | 0.016 | 0.004 | 0.006 | 0.189 | 0.786 |
| Adaptive | random | 0.036 | 0.002 | 0.008 | 0.316 | 0.639 |
| Adaptive | shaw | 0.036 | 0.002 | 0.006 | 0.020 | 0.936 |
| Adaptive | worst | 0.050 | 0.001 | 0.003 | 0.022 | 0.924 |
| Adaptive | first-fit | 0.072 | 0.002 | 0.009 | 0.113 | 0.804 |
| Adaptive | greedy | 0.013 | 0.001 | 0.003 | 0.179 | 0.805 |
| Adaptive | regret-2 | 0.013 | 0.001 | 0.003 | 0.173 | 0.809 |
| Adaptive | regret-3 | 0.012 | 0.001 | 0.003 | 0.173 | 0.811 |

Share of the rewarded events and of the score mass that goes to cost-identical candidates:

| method | size | share of rewarded events that are a new best or an improvement | share of rewarded events that are same-cost candidates | share of the score mass paid as 'accepted' (20) |
|---|---|---|---|---|
| Kisialiou | small | 0.106 | 0.850 | 0.885 |
| Kisialiou | medium | 0.137 | 0.827 | 0.843 |
| Kisialiou | large | 0.234 | 0.724 | 0.728 |
| Adaptive | small | 0.212 | 0.747 | 0.753 |
| Adaptive | medium | 0.193 | 0.782 | 0.772 |
| Adaptive | large | 0.261 | 0.716 | 0.695 |

- 70-89% of the score mass is the accepted-move score 20 and 72-85% of all rewarded events are candidates that cost the same as the current solution; new bests and improvements are 11-26% of them.
- Random removal returns such a candidate in 32% (adaptive) / 43% (Kisialiou) of its selections, Shaw and worst removal in 2% / 11%, while the new-best rates per selection of random / Shaw / worst removal are 3.6 / 3.6 / 5.0% (adaptive) and 4.1 / 3.7 / 3.5% (Kisialiou). The weights reward leaving the solution unchanged, not finding improvements: the preference for random removal is not a preference for the operator that finds the most new bests. For the repair pool the preference for first-fit is backed by improvement as well: 7.2% (adaptive) / 7.7% (Kisialiou) new bests per selection against 1.2-1.3% / 1.5-1.9% for greedy and the regret operators.
- The weights react to the instance, mostly in the repair pool (demand level df1 = small demand, frequent visits ... df5 = large demand, rare visits; three sizes pooled):

| | df1 | df2 | df3 | df4 | df5 |
|---|---|---|---|---|---|
| Adaptive: first-fit selection probability, iterations 251-300 | 0.894 | 0.888 | 0.681 | 0.375 | 0.259 |
| Adaptive: share of iterations 1-250 that return a cost-identical candidate | 0.015 | 0.019 | 0.080 | 0.217 | 0.395 |
| Kisialiou: first-fit selection probability, iterations 251-300 | 0.608 | 0.621 | 0.438 | 0.293 | 0.257 |
| Kisialiou: share of iterations 1-250 that return a cost-identical candidate | 0.101 | 0.107 | 0.202 | 0.314 | 0.454 |

  On df5 about 40-45% of all iterations return a cost-identical candidate; every repair operator is then rewarded in 39-70% of its selections (only 2% of the repair operator-blocks have no reward), so the repair weights saturate (mean 19.2-20.2 in iterations 251-300 in both baselines) and carry no information there, while the destroy pool still discriminates (adaptive: random removal 19.8, Shaw 10.2, worst removal 8.6). Time-window level matters little (report). Against the permutation null the dependence on the instance is 3.4-4.0 times the null for the adaptive baseline's repair pool, 1.6-2.3 for its destroy pool and 1.3-1.8 for Kisialiou's pools (p <= 0.015 in every case).

### 11.4 What the learned arms play

Library arms (11 improvement sequences; destroy and repair fixed to random removal + first-fit), all logged decisions, iterations 1-300. phase TV = total-variation distance between the mixes of iterations 1-100 and 201-300; df range = largest minus smallest share of the seed's most played sequence over the five demand levels (iterations 101-300):

| arm | size | most played sequence per seed (share of the seed's decisions) | phase TV | df range | share of decisions with reloc or swap |
|---|---|---|---|---|---|
| g1 | small | s42 fcr 0.69, s43 vnr 0.63, s44 vnr 0.60, s45 none 0.65, s46 none 0.65 | 0.026-0.032 | 0.136-0.202 (mean 0.158) | 0.059-0.194 |
| g1 | medium | s42 fcr 0.72, s43 none 0.56, s44 none 0.72, s45 none 0.78, s46 vnr>fcr 0.84 | 0.031-0.045 | 0.044-0.115 (mean 0.078) | 0.022-0.117 |
| g1 | large | s42 none 0.51, s43 fcr 0.88, s44 fcr 0.37 | 0.046-0.144 | 0.115-0.184 (mean 0.153) | 0.005-0.056 |
| v2 | small | s42 vnr>fcr 0.59, s43 fcr>reloc 0.70, s44 reloc 0.38, s45 fcr 0.45, s46 vnr 0.50 | 0.016-0.097 | 0.078-0.181 (mean 0.142) | 0.143-0.912 |
| v2 | medium | s42 vnr>fcr 0.66, s43 vnr 0.53, s44 none 0.46, s45 none 0.68, s46 fcr>vnr 0.85 | 0.024-0.209 | 0.058-0.130 (mean 0.088) | 0.053-0.159 |
| v2 | large | s42 vnr 0.32, s43 vnr 0.83, s44 fcr 0.66 | 0.052-0.088 | 0.101-0.140 (mean 0.124) | 0.023-0.040 |

- Every seed plays its own mix: the top sequence takes 0.32-0.88 of the decisions, the effective number of sequences is 1.3-5.0 of 11, the dominant sequence differs by seed and size (`none` dominates in 2 of 5 small and 3 of 5 medium `g1` seeds).
- The mixes hardly change during the restart (phase TV 0.02-0.10; exceptions `g1` large s44 0.14 and `v2` medium s44 0.21) and depend only weakly on the demand level (df range 0.04-0.20 per seed, mean 0.08-0.16 per arm and size, against 0.56-0.59 for the adaptive repair weights).
- Controlled `op_triple_v2` arm (g1, small and medium, seeds 42-44; the only learned arm that also picks destroy and repair), iterations 101-300:

| size | seed | destroy: random | destroy: shaw | destroy: worst | repair: first-fit | repair: greedy | repair: regret-2 | repair: regret-3 | improvement: vnr | improvement: fcr | improvement: reloc | improvement: swap | top triple | N_eff (triples) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small | s42 | 0.239 | 0.105 | 0.656 | 0.664 | 0.175 | 0.077 | 0.084 | 0.101 | 0.668 | 0.177 | 0.054 | worst / first-fit / fcr 0.53 | 3.3 |
| small | s43 | 0.245 | 0.239 | 0.516 | 0.659 | 0.214 | 0.075 | 0.052 | 0.224 | 0.610 | 0.066 | 0.100 | worst / first-fit / fcr 0.45 | 4.3 |
| small | s44 | 0.069 | 0.128 | 0.803 | 0.712 | 0.077 | 0.131 | 0.081 | 0.109 | 0.662 | 0.166 | 0.063 | worst / first-fit / fcr 0.62 | 2.6 |
| medium | s42 | 0.149 | 0.788 | 0.063 | 0.690 | 0.091 | 0.094 | 0.125 | 0.176 | 0.753 | 0.061 | 0.010 | shaw / first-fit / fcr 0.60 | 2.7 |
| medium | s43 | 0.377 | 0.247 | 0.376 | 0.403 | 0.258 | 0.194 | 0.145 | 0.301 | 0.616 | 0.067 | 0.017 | worst / greedy / fcr 0.16 | 13.6 |
| medium | s44 | 0.512 | 0.121 | 0.367 | 0.627 | 0.237 | 0.066 | 0.070 | 0.316 | 0.613 | 0.062 | 0.009 | worst / first-fit / fcr 0.26 | 7.9 |
| small | all | 0.188 | 0.157 | 0.655 | 0.677 | 0.158 | 0.093 | 0.072 | 0.144 | 0.647 | 0.137 | 0.072 |  |  |
| medium | all | 0.346 | 0.385 | 0.269 | 0.573 | 0.195 | 0.118 | 0.113 | 0.264 | 0.661 | 0.063 | 0.012 |  |  |

  The destroy choice differs by seed and size (small: worst removal 0.52-0.80 in every seed, the opposite of the adaptive weights' favourite; medium: Shaw 0.79 for s42, random / Shaw / worst 0.38 / 0.25 / 0.38 for s43, random 0.51 for s44); repair is mostly first-fit (0.40-0.71; adaptive weights 0.53-0.61 in the same iterations); improvement is mostly `fcr` (0.61-0.75).

### 11.5 Side by side

Pooled mix of iterations 101-300 (largest share, effective number of options), phase TV between iterations 1-100 and 201-300, df / tw range = largest minus smallest share of the policy's most played option over the five demand / time-window levels, instance ratio = D / null of the permutation test (1.0 = no dependence on the instance). Options: 3 destroy or 4 repair operators for the baselines (their first 50 iterations are uniform by construction), 11 sequences for the library arms, 3 / 4 operators for the triple arm's marginals; for the learned arms the largest share is the seed's own most played option.

| size | policy | largest share | N_eff | phase TV | df range | tw range | instance ratio |
|---|---|---|---|---|---|---|---|
| small | Kisialiou destroy | random 0.43 | 2.83 | 0.128 | 0.18 | 0.06 | 1.51 |
| small | Kisialiou repair | first-fit 0.39 | 3.61 | 0.141 | 0.25 | 0.05 | 1.42 |
| small | Adaptive destroy | random 0.50 | 2.65 | 0.222 | 0.09 | 0.07 | 1.63 |
| small | Adaptive repair | first-fit 0.61 | 2.36 | 0.306 | 0.57 | 0.10 | 3.42 |
| small | RL g1 (mean of 5 seeds) | 0.65 (range 0.60-0.70) | 2.25 | 0.030 | 0.16 | 0.13 | 1.57 |
| small | RL v2 (mean of 5 seeds) | 0.53 (range 0.40-0.69) | 3.04 | 0.052 | 0.14 | 0.10 | 1.46 |
| small | RL op_triple_v2 destroy (mean of 3 seeds) | 0.66 (range 0.52-0.80) | 2.04 | 0.041 | 0.11 | 0.09 | 2.20 |
| small | RL op_triple_v2 repair (mean of 3 seeds) | 0.68 (range 0.66-0.71) | 1.99 | 0.085 | 0.11 | 0.11 | 1.98 |
| medium | Kisialiou destroy | random 0.44 | 2.80 | 0.146 | 0.20 | 0.05 | 1.31 |
| medium | Kisialiou repair | first-fit 0.38 | 3.67 | 0.125 | 0.28 | 0.12 | 1.50 |
| medium | Adaptive destroy | random 0.52 | 2.51 | 0.243 | 0.11 | 0.07 | 1.94 |
| medium | Adaptive repair | first-fit 0.53 | 2.83 | 0.223 | 0.56 | 0.07 | 3.99 |
| medium | RL g1 (mean of 5 seeds) | 0.73 (range 0.57-0.85) | 1.79 | 0.037 | 0.08 | 0.15 | 1.52 |
| medium | RL v2 (mean of 5 seeds) | 0.63 (range 0.39-0.84) | 2.57 | 0.074 | 0.09 | 0.17 | 1.46 |
| medium | RL op_triple_v2 destroy (mean of 3 seeds) | 0.56 (range 0.38-0.79) | 2.29 | 0.027 | 0.05 | 0.05 | 1.51 |
| medium | RL op_triple_v2 repair (mean of 3 seeds) | 0.57 (range 0.40-0.69) | 2.54 | 0.020 | 0.09 | 0.04 | 1.40 |
| large | Kisialiou destroy | random 0.50 | 2.64 | 0.217 | 0.18 | 0.05 | 1.33 |
| large | Kisialiou repair | first-fit 0.46 | 3.23 | 0.209 | 0.39 | 0.17 | 1.76 |
| large | Adaptive destroy | random 0.48 | 2.46 | 0.205 | 0.22 | 0.11 | 2.30 |
| large | Adaptive repair | first-fit 0.60 | 2.43 | 0.275 | 0.59 | 0.03 | 3.86 |
| large | RL g1 (mean of 3 seeds) | 0.60 (range 0.39-0.87) | 2.50 | 0.090 | 0.15 | 0.08 | 1.63 |
| large | RL v2 (mean of 3 seeds) | 0.61 (range 0.33-0.85) | 2.55 | 0.073 | 0.12 | 0.08 | 1.48 |

- The baselines' weights are an **online learner inside one restart**: uniform at the start, 0.13-0.31 total-variation distance between the first and the last 100 iterations, and strongly instance-dependent in the repair pool (df range 0.56-0.59). The learned arms (library and triple) are an **offline-trained, seed-specific constant**: phase TV 0.02-0.09 on average and df range 0.05-0.16. The learned arms' lead over the adaptive baseline therefore does not come from more instance-specific operator selection.

### 11.6 Open points

1. **Divisor of the update.** The usual ALNS update (Ropke and Pisinger 2006) divides the segment score by the number of uses of the operator in the segment; here it is divided by the number of rewarded uses. What Kisialiou et al. do was not checked. With the usual divisor the weights would follow success rates instead of reward occurrence; changing it changes both baselines and therefore the frozen references (new references, new server run). Not tested.
2. **Payment for cost-identical candidates.** As recalled (not re-verified), Ropke and Pisinger pay the scores for improving and accepted solutions only if the solution has not been accepted before (hash table); the engine has no such check, and 72-85% of the rewards go to candidates identical in cost to the current solution. The passages could not be retrieved to confirm either detail; check both against Ropke and Pisinger (2006) and Kisialiou et al. (2018).
3. sigma3 = 20 is larger than sigma2 = 15 (Table 1 values per the plan); numerically irrelevant here because "better than the current solution but not a new best" is rare (0.1-1% of the selections).
4. 1,529 replayed weights (0.02%) do not match the log (14 files); not traced, negligible for the tables.
5. The old-pool study (Exp 6, `output/exp6_adaptive_weights/`) found the same qualitative pattern (random removal consistently strong, Shaw and worst variable, minima near zero); the numbers here are for the first-fit pool and the current protocol.

## 12. The triple arm (`op_triple_v2`, g1 reward) on all three sizes against the previous best (added 2026-11-20)

Queues `exp12t` / `exp12tx` of 2026-11-16/17 on a second CCX33 (111 tasks, 0 failures, reference check identical to the frozen copy): small and medium seeds 45-46 added to the 42-44 of section 5, large seeds 42-44 on all 50 instances (10 in `exp12t`, 40 in `exp12tx`). Every new run used 1.0000-1.0052 of its CPU budget (same protocol as section 0). Script `scripts/analyze_exp12_triple.py` (reuses the loaders of `analyze_exp12_chain.py`, leaves the 2026-11-16 outputs untouched); output `output/exp12_analysis/triple/` (`report_triple.md`, `ratio_table_per_dataset_new_master.csv`).
**Denominator of this whole section: the NEW master denominator = the master denominator of section 0 plus every triple run.** It differs from section 2 on 1 small, 2 medium and 1 large dataset; Kisialiou's mean ratio moves by +0.0000 / +0.0079 / +0.0000 (small / medium / large). The script reproduces the section 2 numbers to four decimals under the old denominator (continuity check in the report). Compare rows inside one table only.

**Mean ratio to the best (1.0000 = best; seed-mean cost per dataset; 50 datasets per size)**

| method | small | medium | large | overall (150) |
|---|---|---|---|---|
| Kisialiou original, 3 seeds | 1.0256 | 1.0750 | 1.0318 | 1.0441 |
| Adaptive, 3 seeds | 1.0246 | 1.0873 | 1.0931 | 1.0683 |
| fixed fcr>reloc, 1 run | 1.0259 | 1.0709 | 1.0563 | |
| v2 library, 5 / 5 / 3 seeds | 1.0228 | 1.0572 | 1.0366 | 1.0389 |
| g1 library, 5 / 5 / 3 seeds | 1.0132 | 1.0566 | 1.0398 | 1.0366 |
| triple, seeds 42-44 (first server; the previous best) | 1.0082 | 1.0426 | not run | |
| triple, seeds 45-46 (second server) | 1.0052 | 1.0381 | not run | |
| **triple, all seeds (5 / 5 / 3)** | **1.0070** | **1.0408** | **1.0318** | **1.0265** |

- **The triple is the best learned arm on every size**: against the previous best learned arm -0.0012 (small, its own 42-44 seeds), -0.0018 (medium), -0.0048 (large, against `v2`). The new seeds agree with the old ones: seeds 45-46 against 42-44, geometric mean 0.9972 (p 0.51) small and 0.9962 (p 0.31) medium, so the two servers and the two seed batches are consistent. Seed spread (SD of the seed mean ratios): 0.0057 / 0.0088 / 0.0048.
- **Against Kisialiou (seed-mean against seed-mean, geometric mean cost triple / Kisialiou, 95% CI over datasets; cheaper / equal / dearer; Wilcoxon p):** small 0.9840 (0.9677..0.9965), 14/12/24, p 0.65; medium 0.9697 (0.9556..0.9832), 24/2/24, p 0.067; **large 1.0002 (0.9930..1.0065), 8/0/42, p 0.0019**. The large mean ratio equals Kisialiou's (1.0318 both) but only because of the fleet effect below: on the typical large dataset Kisialiou is cheaper (median ratio 1.0011 against 1.0083; triple cheaper on 8 of 50).
- **Against the previous best RL arm (g1 library):** small 0.9947 (0.9819..1.0025) but cheaper on 9 and dearer on 32 datasets (Wilcoxon p 0.0072); medium 0.9866 (0.9761..0.9955), 24/1/25, p 0.99; large 0.9925 (0.9807..1.0030), 14/0/36, sign test p 0.0026. The mean advantage is a few large gains, not a typical-dataset advantage.
- **Against the adaptive baseline** the triple is cheaper on 48 / 50 / 50 datasets (geometric mean 0.9846 / 0.9590 / 0.9448, all p < 0.0001); against fcr>reloc 0.9842 / 0.9743 / 0.9784 (p 0.0012 / 0.0073 / 0.20).

**Where the mean advantage comes from: fleet size.** Triple against Kisialiou, run x dataset pairs with fewer / equal / more vessels: small 44/705/1, medium 139/605/6, large 33/401/16 (min-fleet datasets, mean over seeds: triple 49.2 / 43.2 / 40.3 of 50, Kisialiou 46.3 / 34.7 / 38.7, g1 library 48.4 / 39.6 / 36.7). At equal fleet the triple is slightly dearer than Kisialiou in the geometric mean: 1.0005 (small), 1.0031 (medium), 1.0058 (large; dearer in 391 of 401 pairs). Same pattern as section 3: the learned arm finds an extra vessel saving on some datasets and polishes less. Triple against the library, same seed: fewer vessels in 6 / 19 / 19 pairs, more in 2 / 1 / 9, at equal fleet 1.0004 / 1.0010 / 1.0023.
Search effort inside the same CPU budget (restarts of 300 iterations per dataset): triple 23.3 / 54.9 / 202.2, g1 library 80.4 / 262.4 / 679.2, Kisialiou 5.

**What the triple policies play** (logged restarts, sampled decisions; `report_triple.md` section 6): improvement `fcr` 62-75% of the decisions (all seeds: 0.66 / 0.62 / 0.75 small / medium / large), then `vnr` 15-28%, reloc 6-13%, swap 1-7%; repair first-fit 59-71%; destroy differs by seed (small: worst-removal 0.56; medium: shaw 0.37, random 0.35, worst 0.29; large: shaw 0.44, random 0.43, worst 0.13; individual seeds up to 0.86 on one operator). The policies are static mixes: effective number of triples (of 48) 2.5-12.7 small, 2.8-14.0 medium, 1.6-10.4 large. On large the best seed is the most concentrated one (s44, random + first-fit + fcr, top triple 0.80, mean ratio 1.0272), the middle one the most diffuse (s43, 1.0313) and the worst a concentrated one (s42, 1.0368): three seeds cannot separate concentration from luck.

**Reading for Paper 1.** (1) With the triple format the learned arm is ahead of Kisialiou in the geometric mean on small and medium (1.6% and 3.0%) and level on large, ahead of the adaptive baseline everywhere, and ahead of the library arm in the mean; (2) every one of these gains is a vessel-saving effect: on the typical dataset (median, sign test) the triple is not better than Kisialiou, and on large clearly worse, and at equal fleet it is slightly dearer; (3) this is the same qualified claim as sections 3 and 8, now for the paper's own action space on three sizes. Descriptive breakdown by demand factor and time-window level (`report_triple.md` section 5, 3-17 datasets per cell, no tests): on large the triple is dearer than Kisialiou on all 10 datasets of demand factor df3 (1.0117) and ahead only at df5 (0.9865).
Caveats: large 3 seeds; seeds 42-44 of small/medium come from the first server, everything else from the second (same type; the second was 1-3% faster on the speed probe, about 0.02% in cost); the CPU-time budget excludes Python policy overhead except for the calibrated 6.64 us per decision (corrected 2026-11-26) (wall time of learned runs 1.05-2.6x the CPU time); sections 7 (time to target) and 11 (weights) are not recomputed for the new runs.
Reproduce: `python scripts/analyze_exp12_triple.py` (about 4 min with the operator mix; `--no-mix` about 20 s).
