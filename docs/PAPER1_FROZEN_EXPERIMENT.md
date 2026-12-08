# Paper 1: what the frozen experiment is

Written 2026-11-26 from the code at tag `paper1-triple-v1`, the run manifests and the result files. **This file defines the experiment for the paper.** Other documents, plans and chat notes describe other experiments or contain slips; when one disagrees with this file, check the code.

## Status: published as is, known bugs deferred (2026-11-27)

Paper 1 uses these results as they are; the bugs found on 2026-11-26/27 are to be fixed afterwards. Nothing has been fixed or rerun. Full descriptions, evidence and fixes: **`docs/KNOWN_BUGS.md`**.

What the paper text must keep in mind:

- **D1:** the departure spread is not enforced after construction, so reported schedules can put two departures to an installation on one day. Do not write that the schedules satisfy it.
- **D2:** insertions are ranked by added hours plus the voyage's departure time.
- **D3:** service-time fuel uses the next installation's service time (costs low by 0.2-0.4 %, median).
- **D4:** the state is not normalised and several inputs are constant (section 7).
- **D5, S1:** k-regret skips visits with fewer than k options (negligible); the baselines' weight update may differ from the usual rule (not verified).

## 1. In one paragraph

An adaptive large neighbourhood search (ALNS) for the periodic supply vessel planning problem in which a PPO policy chooses, in every iteration, one of 48 (destroy, repair, improvement) triples. It is compared with two non-learned baselines, the adaptive ALNS without improvement operators (**ALNS**) and Kisialiou et al.'s ALNS with a full improvement phase (**ALNS-FI**), on 50 test instances in each of three sizes, under the same processor-time budget per instance.

## 2. What counts

| in the paper | |
|---|---|
| methods | **ALNS** (code mode `baseline`, action module `adaptive_weighted_v2`) · **ALNS-FI** (mode `kisialiou`) · **RL-enhanced ALNS** (mode `rl_improvement_mvp`: `op_triple_v2` + `features_improvement_v3` + `gain_time_v1`) |
| RL runs | `output/exp12t__g1__gain_time_v1__{small,medium}__s42..46`, `...__large__s42..44` (10 large instances) and `output/exp12tx__g1__gain_time_v1__large__s42..44` (the other 40) |
| baseline runs | seed 42 inside the same result files; seeds 43 and 44 in `output/exp12r43__reference__*`, `output/exp12r44__reference__*` |
| ratio tables | per instance, relative to the cheapest seed-mean cost **among the three methods** (the "three-way" denominator, used by the paper since 2026-11-23) |

**Not part of the experiment.** Never describe these as the method or report their results as its results:

- the improvement-library action space (`improvement_library_v1`, the "v2" and "g1 library" arms) and the fixed FCR>relocation control;
- Experiment 11's arms (rewards `delta_cost_v9` and `alns_score_time_v1`, 200k steps) and its fixed FCR and VNR controls;
- the reward-penalty sweep, the 10-restart pilot, all validation runs and every greedy (argmax) evaluation;
- Experiments 1 to 10, including Experiment 8 (the old draft's results);
- the old-pool ablation (explains why Experiment 8's lead disappeared; if cited, cite it as a separate ablation under the older protocol);
- the time-to-target analysis (done on the library arms only);
- ratios against the "master denominator" (includes runs of the arms above; kept in the frozen record as a check).

Names: "Experiment 12" in repository documents mostly means the library arms. The frozen arm is the triple action space run in Experiment 12's setup (file prefixes `exp12t`, `exp12tx`).

## 3. Problem as implemented

- Weekly cyclic horizon of 7 days. One base. A voyage departs at 16:00 on its departure day.
- Base open 08:00 to 16:00; the 8 h preparation of a returned vessel starts at the next 08:00, so it can sail again from 16:00 that day.
- Each installation has a weekly visit frequency and a deck demand per visit. Service time = demand / the installation's deck handling rate. It is open 24 h or 07:00 to 19:00; service must be completed inside the window, and an early vessel waits.
- Spread of departures: minimum cyclic gap in days between departures to the same installation (0 or 1 day). **Intended, but not enforced after construction (D1).**
- Enforced: all visits served; an installation at most once per voyage; deck capacity 100 per voyage; voyages of one vessel do not overlap (cyclically).
- No limit on installations per voyage (a constant of 5 exists in the code and is never applied) and no explicit maximum voyage duration.
- Identical vessels: 12 knots, 0.575 t/h sailing, 0.22 t/h waiting and servicing, 1,750,000 NOK per vessel and week. 9 available (small, medium) or 18 (large); only vessels used are paid. Great-circle distances in nautical miles.
- Cost: charter of the vessels used + 13,500 NOK/t × (0.575 × sailing hours + 0.22 × (waiting at installations + service hours)); see D3 for the service hours. Time at the base costs nothing.

## 4. Instances

**Test, 50 per size:** full factorial of 5 time-window levels (0, 25, 50, 75, 100 % of installations restricted to 07:00-19:00) × 5 demand-frequency levels × 2 replicates.

| level | deck demand, drilling / production, normal (mean, sd) | visits per week (probabilities) | spread, days |
|---|---|---|---|
| DF1 | (18, 4) / (14, 3) | 3, 4 (0.4, 0.6) | 0 |
| DF2 | (24, 5) / (19, 4) | 2, 3, 4 (0.2, 0.3, 0.5) | 0 |
| DF3 | (30, 7) / (24, 5) | 1, 2, 3 (0.2, 0.4, 0.4) | 1 |
| DF4 | (37, 8) / (30, 7) | 1, 2, 3 (0.4, 0.4, 0.2) | 1 |
| DF5 | (45, 10) / (38, 9) | 1, 2 (0.7, 0.3) | 1 |

| | small | medium | large |
|---|---|---|---|
| installations | 6-12 | 12-20 | 20-39 (DF1 and DF2 at most 28) |
| visits per week | 7-42 | 15-73 | 27-104 |
| deck handling rate, drilling / production, units per hour | 9 / 10 | 8 / 9 | 7 / 8 |

About 35 % of installations are drilling units. Positions come from a fixed list of North Sea coordinates (60.3-61.4° N, 1.8-4.8° E); base at 60.79° N, 5.06° E.

**Training, 165 per size, disjoint from the test set:** 65 = 13 configurations × 5 (3 base, 5 time-window levels, 5 demand levels; handling rates vary slightly, a few have 10 vessels) + 100 further draws of the test design (seed bases 770000 and 660000; test seeds from 880000). Files: `data/exp12/processed/alns/<size>/{train,test}`.

## 5. Search framework (all three methods)

- A search is a series of restarts of ρ = 300 iterations; the result is the cheapest schedule found in any restart.
- Restart r with evaluation seed s uses seed s + 1009 r for construction and search. With the same s, all methods start restart r from the same schedule.
- Construction: random departure days per installation respecting the spread; per day, random packing into voyages by deck capacity; smallest available vessel; each route solved by branch-and-bound TSP; up to 500 attempts. The fleet is never extended.
- Iteration: destroy, repair, improvement (differs by method), acceptance. A candidate with unassigned visits or a violated (checked) constraint is discarded.
- After construction, routes are **not** re-optimised: a visit is inserted at the best position of a voyage and the order of the others is kept.
- Acceptance, in this order: a new best of the restart is accepted; else, from iteration 256 (0.85 ρ, "aggressive phase"), the candidate is rejected and the current schedule is reset to the restart's best; else a candidate cheaper than the current one is accepted; else it is accepted with probability exp(−Δ/T) (equal cost: always).
- Temperature: T0 = 10,385 NOK, multiplied by 1 − θ/ρ (θ = 7) after every iteration.

**Destroy.** Removal share ξ is uniform on [0.18, 0.23] for the small size and [0.13, 0.18] for medium and large (set by size class, not by instance).

| operator | rule |
|---|---|
| Shaw (SR) | Random seed visit; repeatedly remove the visit most related to those removed. Relatedness = 0.6 × distance + 0.4 × difference of departure days (stale, D1) + 0.3 × difference of demand, smallest over the removed visits; rank chosen as ⌊u^100 × n⌋. Removes ξ × all visits. |
| Worst (WR) | Repeatedly remove the visit whose removal saves most (rank ⌊u^100 × n⌋). Removes ξ × all visits. |
| Random (RVR) | Choose ⌈ξmax × number of voyages⌉ voyages at random; from each remove round(ξ' × its visits) random visits, ξ' uniform on [ξmin, ξmax]. About one visit per chosen voyage. |

**Repair.** Candidate voyages include empty ones (every day of one unused vessel, the free days of used vessels). "Cost" of an insertion = added voyage time in hours, not NOK, plus the D2 offset.

| operator | rule |
|---|---|
| Deep greedy (DGI) | Repeatedly insert the unassigned visit with the cheapest feasible insertion. |
| 2-, 3-regret | Insert the visit with the largest difference between its k-th cheapest and cheapest insertion; visits with fewer than k feasible voyages are not selected (the repair fails if none can be). |
| First-fit (FFI) | Voyages in random order, non-empty before empty; each visit goes into the first feasible one. |

**Improvement.** Each runs to its own stopping rule.

| operator | rule |
|---|---|
| Voyage number reduction (VNR) | Repeatedly empty the voyage whose visits can be moved elsewhere at the smallest increase, **also if the cost rises**, while some voyage can be emptied. |
| Fleet and cost reduction (FCR) | Take the used vessel whose voyages overlap least in time with other vessels' (total below 35 h); move its voyages to the least-overlapping vessels, reinsert displaced visits by 2-regret; keep if cheaper and repeat, else stop. |
| Deep relocation (DR) | Apply the best cost-reducing move of one visit to another voyage until there is none. |
| Deep swap (DS) | Apply the best cost-reducing exchange of two visits to different installations until there is none. |

## 6. The three methods

| | ALNS | ALNS-FI | RL-enhanced ALNS |
|---|---|---|---|
| destroy and repair chosen by | adaptive roulette wheel | adaptive roulette wheel | policy |
| improvement per iteration | none | one pass of VNR, FCR, DR, FCR, DS, FCR | the one operator chosen by the policy |
| operator pool | 3 destroy × 4 repair | same + the four improvement operators | same (48 triples) |
| restarts per instance (small / medium / large) | until budget: 111 / 216 / 334 | exactly 5 | until budget: 23 / 55 / 202 |

Adaptive layer: destroy and repair drawn independently with probability proportional to weight; weights start at 1 in every restart; every 50 iterations w ← 0.4 w + 0.6 × π / n, where π is the sum of scores in the segment and n the number of times the operator scored (at least 1). Scores: 25 new best, 15 cheaper than current, 20 otherwise accepted (including equal cost); in the aggressive phase only new bests score. No lower bound on weights.

ALNS-FI is a Rust re-implementation of Kisialiou et al. (2018); agreement with the original code is not verified.

## 7. The RL component

**Decision process.** One step = one iteration; one episode = one restart of 300 steps. 48 actions = 3 destroy × 4 repair × 4 improvement; there is no "no improvement" action.

**Reward** (`gain_time_v1`): r = 20 × max(0, best before − best after) / initial cost of the restart − min(0.003 × t, 1.0), with t the processor milliseconds of the iteration.

**State: 45 values, fed to the network without a normalisation layer.**

| # | content | scaling |
|---|---|---|
| 1-3 | cost of the current, best and initial schedule | **raw NOK, about 10^6 to 10^7** |
| 4-6 | current / initial, best / initial, (initial − best) / initial | ratios |
| 7-10 | temperature, iterations since the last improvement, iteration, iteration / 300 | first three raw |
| 11-16 | voyages, empty voyages, vessels used, mean voyage utilisation, feasible flag, complete flag | raw |
| 17-22 | "success rates" of three destroy and three repair slots | five are constant 0.5 (they point to operators the policy cannot choose); one is deep greedy's mean score in the current segment |
| 23-25 | recent rewards | always 0 (never filled) |
| 26-30 | vessel load utilisation (mean, max, min), time utilisation (mean, max) | raw |
| 31-35 | improvement applied; previous improvement operator (index, type); iterations since improvement / 300; previous reward / 20 clipped to [−1, 1] | scaled |
| 36-41 | installations / 120, visits / 300, vessels / 60, deck demand / 6000, mean distance / 600, max distance / 800 | clipped to [0, 1] |
| 42-45 | previous candidate accepted; one-hot: accepted as improvement, by annealing, rejected | flags |

**What the trained policies react to** (`scripts/analyze_state_dependence.py`). Because raw costs enter a tanh network, every first-layer unit is saturated in all 13 policies, and the action probabilities depend on the three raw costs essentially alone: resampling all other features changes them by at most 0.0012 in mean total-variation distance (0.0001 with temperature also held). Over states visited in evaluation, 10 of 13 policies do vary (mean distance from the policy's own average 0.22-0.51), mostly early in a restart; medium seed 44 and large seed 44 are static, large seed 42 nearly so (0.06).

**Training.** PPO, Stable-Baselines3 2.7.0, separate actor and critic with two tanh layers of 64; learning rate 3·10⁻⁴; 2,048 steps per update; minibatch 64; 10 epochs; discount 0.99; GAE 0.95; clip 0.2; entropy coefficient 0.01; value coefficient 0.5; gradient norm 0.5; one environment; 1,001,472 steps (about 3,300 episodes); no observation or reward normalisation. Each episode draws one of the 165 training instances at random. **All episodes on an instance start from the same schedule and engine seed** (the training seed). One policy per size and training seed: 42-46 (small, medium), 42-44 (large).

## 8. Evaluation protocol

- **Budget per instance:** processor time of the search (construction included) of ALNS-FI's 5 restarts with evaluation seed 42. Median 5.6 s, 31.7 s, 314 s (small, medium, large).
- ALNS and RL start restarts until their own search time reaches the budget; it is checked after every iteration and the last restart is cut. RL is charged 6.64 µs per decision (4.64 µs measured native forward pass + 2.0 µs estimated state construction); other Python overhead is not counted (wall time of RL runs is 1.05-2.6 times the processor time). Every run used 1.0000-1.0052 of its budget.
- RL actions are **sampled** from the policy (generator seeded with the training seed when the model is loaded).
- **Seeds:** ALNS and ALNS-FI, evaluation seeds 42, 43, 44 (for 43 and 44, ALNS gets that seed's ALNS-FI time, 0.74-1.18 times the seed-42 budget of the instance, median about 1.0). RL: each trained policy once, evaluation seed 42. A method's value on an instance is the mean of the best costs of its runs.
- **Machine:** Hetzner CCX33 (AMD EPYC Milan), 4 processes pinned to 4 physical cores, Ubuntu 24.04, Python 3.12.3, PyTorch 2.2.2 (CPU), Gymnasium 1.0.0, NumPy 1.26.4, Rust engine in release mode. Two servers of this type: small and medium seeds 42-44 and all baseline runs on the first (2026-11-11 to 14); seeds 45-46 and all large RL runs on the second (2026-11-16/17; 1-3 % faster).
- **Code:** tag `paper1-triple-v1` (no run-relevant file changed after deployment). Run manifests record command, arguments and package versions, but no commit hash.

## 9. Results

Mean ratio to the three-way best (1.0000 = best):

| method | small | medium | large | all 150 |
|---|---|---|---|---|
| ALNS | 1.0173 | 1.0465 | 1.0678 | 1.0439 |
| ALNS-FI | 1.0184 | 1.0347 | 1.0076 | 1.0202 |
| RL-enhanced | 1.0005 | 1.0022 | 1.0076 | 1.0035 |
| instances where best (ALNS / ALNS-FI / RL) | 2 / 36 / 25 | 0 / 26 / 26 | 0 / 42 / 8 | |

Per instance, geometric mean of RL cost / baseline cost (95 % bootstrap interval); RL cheaper / equal / dearer; Wilcoxon p. These do not depend on a "best found".

| RL against | small | medium | large |
|---|---|---|---|
| ALNS-FI | 0.9840 (0.9677-0.9965); 14/12/24; 0.65 | 0.9697 (0.9556-0.9832); 24/2/24; 0.067 | 1.0002 (0.9930-1.0065); 8/0/42; 0.0019 |
| ALNS | 0.9846; 48/0/2; <0.0001 | 0.9590; 50/0/0; <0.0001 | 0.9448; 50/0/0; <0.0001 |

Fleet, RL against ALNS-FI, run × instance pairs with fewer / equal / more vessels: 44/705/1, 139/605/6, 33/401/16. At equal fleet the cost ratio is 1.0005, 1.0031, 1.0058.

Operator use (sampled decisions in the logged restarts, at most the first 20 of each run): improvement FCR 66 / 62 / 75 %, repair first-fit 61 / 59 / 71 %.

## 10. Claims these results can and cannot carry

(All obtained with the bugs listed under Status.)

- Supported: RL has the lowest mean ratio on small and medium and ties ALNS-FI on large; it is cheaper than ALNS on almost every instance; its geometric-mean cost is below ALNS-FI's on small and medium.
- Must travel with it: the advantage over ALNS-FI comes from instances where RL saves a vessel. At equal fleet RL is slightly dearer on every size, and on large ALNS-FI is cheaper on 42 of 50 instances.
- Not supported: "better on the typical instance than ALNS-FI"; "adapts to the search state" beyond the cost level; "applies one fixed operator combination" (the old draft's finding); any convergence-speed claim (not analysed for these runs); why RL improved over earlier experiments (training length, training set, reward and evaluation mode changed together).

## 11. Statements that are wrong for this experiment

| wrong | right |
|---|---|
| State features are normalised, costs relative to the initial cost | raw costs are inputs; no normalisation (section 7) |
| Random removal removes ξ × all visits | per-voyage rule (section 5) |
| Modified voyages are re-optimised by solving the TSP | only at construction |
| If no feasible initial schedule exists, a vessel is added | the fleet is fixed; 500 attempts |
| ALNS-FI repeats its improvement sequence while the schedule improves | one pass per iteration; each operator has its own stopping rule, and VNR may raise the cost |
| (aggressive phase not mentioned) | iterations 256-300 (section 5) |
| Removal share depends on whether an instance has fewer than 15 installations | it is set by size class |
| 10, 20 and 40 installations, 1 to 3 visits, spread of one day | section 4 |
| 0.43 / 0.26 t/h, charter 150,000 | 0.575 / 0.22 t/h, 1,750,000 (the old cost model is Experiment 8's) |
| 5.7 µs per decision | 6.64 µs (5.7 µs belongs to the library arms) |
| The methods start from different schedules | identical per restart at evaluation seed 42; averages over seeds 42-44 differ |
| Greedy evaluation fails because the state contains the previous action | cause not established; the frozen policies hardly react to those features |
| The schedules satisfy the spread of departures | they need not (D1) |
| The rewards of a restart sum to 20 × the relative improvement obtained over it | only the gain term does; the total is that minus the time penalties. Averages per evaluation restart of the frozen policies, small / medium / large: gain term 5.28 / 4.79 / 4.04, penalties 1.27 / 4.29 / 9.66 (full restarts in the evaluation logs) |
| Removing a vessel cuts cost by a tenth or more and is worth 2 or more, so the penalty cap of 1 is never more than half of it | a step removing one vessel earned a median 4.4 / 3.1 / 1.9, and less than 2 in 0 / 5 / 60 % of cases (`scripts/checks/vessel_reward_check.py`: exact replays of restart 0, seed 42; 42 / 44 / 48 such steps) |
| The state includes recent success rates of the destroy and repair operators and recent rewards | five of the six rates are constant and the recent rewards are always 0 (section 7) |

## 12. Files

- Frozen record and numbers: `docs/PAPER1_FROZEN_RESULTS.md`; pins `docs/paper1_frozen/`; check with `python scripts/freeze_paper1_results.py --check`.
- Known bugs: `docs/KNOWN_BUGS.md`.
- Analyses: `scripts/analyze_exp12_triple.py` (paired tests, fleet, seeds, operator mix; reports the master denominator), `scripts/analyze_state_dependence.py`, `scripts/check_departure_spread.py`, `scripts/checks/insertion_cost_check.rs`, `scripts/checks/state_inputs_check.py`, `scripts/checks/vessel_reward_check.py`.
- Paper tables and figures: `code/frozen_results.py` and `code/make_tables.py` in the paper repository.
