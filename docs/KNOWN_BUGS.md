# Known bugs in the engine and the RL state

**Status, 2026-12-08: fixed on branch `exp13-final`** for the final experiment (`docs/PAPER1_FINAL_EXPERIMENT.md`), with tests in `rust_alns/tests/model_rules.rs`. Every frozen result (tag `paper1-triple-v1`) was produced with all of them. File and line references below are valid for that tag.

| id | bug | hits | importance |
|---|---|---|---|
| D1 | Departure spread is not enforced after the initial schedule | all three methods | high: schedules can break a stated constraint |
| D2 | Insertion cost includes the voyage's departure time | all three methods | high: repair and part of the improvement search are misguided |
| D3 | Service time is taken from the wrong installation | all three methods | low |
| D4 | RL state: unscaled inputs and dead inputs | RL-enhanced only | medium: the policy reacts to three raw costs only |
| D5 | k-regret never picks a visit that has fewer than k options | all three methods | negligible now, grows once D1 is fixed |
| S1 | Adaptive weights: divisor and rewards for unchanged schedules (**confirmed** 2026-12-08) | ALNS and ALNS-FI only | unknown |
| D6 | Service may end after the installation's time window closes | all three methods | medium: schedules can break a stated constraint |
| D7 | Voyage-number reduction gives up when the cheapest insertion is the voyage being removed | ALNS-FI and RL | low to medium |

D1, D2, D3 and D5 are in the shared engine. Shared does not mean equal: the methods use the affected operators in different proportions (ALNS has no improvement operators, ALNS-FI runs its whole sequence every iteration, the RL policies mostly chose fleet and cost reduction, 62-75 %, and first-fit, 59-71 %). D4 and S1 each hit one side of the comparison. **No bug's effect on the comparison has been measured**; the nearest evidence is the split by demand level under D1.

Rust paths are relative to `rust_alns/src/`.

## D1. Departure spread is not enforced after the initial schedule

**Intended.** Two departures to one installation are at least `departure_spread` days apart (cyclically). The instance data use 0 or 1; 1 means no two voyages to that installation on the same day.

**What happens.** After construction the rule never rejects anything. Two vessels can leave for the same installation on the same day.

**Cause.** `visit.departure_day` is assigned in one place only, at construction (`operators/initial_solution.rs:41`). Moving a visit to another voyage does not update it:

```rust
// structs/visit.rs:34
pub fn assign_to_voyage(&mut self, voyage_id: usize) {
    self.assigned_voyage_id = Some(voyage_id);
    self.is_assigned = true;                    // departure_day keeps its construction value
}
```

Both checks compare these construction-time days, which satisfy the rule by definition, so they cannot fail:

- `structs/solution.rs:368` `visit_insertion_is_possible` takes the visit's `departure_day` (line 390) as the day of the insertion, instead of the target voyage's day, and compares it with the other visits' `departure_day` (line 419).
- `structs/solution.rs:81` `is_fully_feasible` builds its spread check from `visit.departure_day` (line 195).

The only rule that still works is "an installation at most once per voyage" (line 394).

**Also affected.** `operators/destroy/shaw_removal.rs:105-106` uses `departure_day` in the relatedness measure, so it measures closeness in the initial schedule, not the current one.

**Example (exact reproduction of a frozen restart).** `small_test_tw000_df5_01`, ALNS, restart 0, seed 42, final cost 6,060,633 NOK: installation 7 (2 visits, spread 1) is served by vessel 1 (route 7→2) and by vessel 2 (route 7→8), both leaving on day 1 (days counted from 0).

**How often.** `scripts/check_departure_spread.py`: restart 0, seed 42, instances where the rule applies (ALNS and ALNS-FI: 30 small, 8 medium and 3 large instances; RL: the 30 small ones). Output in `output/exp12_analysis/triple/departure_spread_check.md`.

| method | runs | final schedules breaking the rule | among exact reproductions of frozen restarts | installations breaking it |
|---|---|---|---|---|
| ALNS | 41 | 20 | 14 of 29 | 36 of 276 |
| ALNS-FI | 41 | 20 | 11 of 30 | 56 of 276 |
| RL-enhanced (logged actions replayed) | 30 | 13 | 12 of 25 | 27 of 154 |

No initial schedule breaks it (0 of 82). Capacity and vessel overlap held in the ALNS and ALNS-FI schedules (checked separately on 2026-11-26).

**Effect on the frozen results.** On the affected instances the search solves a looser problem than the stated one, and reported schedules can be infeasible. How much costs would change with the rule enforced is not known.

**Where it cannot act.** The rule applies on the 30 instances per size with demand levels DF3-DF5. On DF1-DF2 (20 per size) every spread in the data is 0, so D1 cannot break anything there. Geometric mean over instances of RL cost / baseline cost (below 1 = RL cheaper), then the number of instances where RL is cheaper / equal / dearer:

| RL against | instances | small | medium | large | all |
|---|---|---|---|---|---|
| ALNS-FI | all | 0.9840 (14/12/24) | 0.9697 (24/2/24) | 1.0002 (8/0/42) | 0.9845 (46/14/90) |
| ALNS-FI | DF3-DF5, rule applies | 0.9960 (9/12/9) | 0.9657 (15/2/13) | 1.0002 (5/0/25) | 0.9872 (29/14/47) |
| ALNS-FI | DF1-DF2, rule cannot be broken | 0.9662 (5/0/15) | 0.9758 (9/0/11) | 1.0001 (3/0/17) | 0.9806 (17/0/43) |
| ALNS | all | 0.9846 (48/0/2) | 0.9590 (50/0/0) | 0.9448 (50/0/0) | 0.9627 (148/0/2) |
| ALNS | DF3-DF5 | 0.9912 (28/0/2) | 0.9529 (30/0/0) | 0.9363 (30/0/0) | 0.9598 (88/0/2) |
| ALNS | DF1-DF2 | 0.9750 (20/0/0) | 0.9682 (20/0/0) | 0.9578 (20/0/0) | 0.9670 (60/0/0) |

The overall pattern (mean cost below ALNS-FI on small and medium, level on large, cheaper than ALNS almost everywhere) is also there where D1 cannot act, including the fact that the lead over ALNS-FI comes from a minority of instances. This does not predict the results after a fix: the two groups differ in demand, and D2, D3, D5 and S1 act on both. Computed on 2026-11-27 from the run results with the loaders of `scripts/analyze_exp12_triple.py`.

**Fix.**
1. In `visit_insertion_is_possible`, take the day of the inserted visit from the **target voyage**, and the days of the other visits from the voyages that currently hold them.
2. In `is_fully_feasible`, collect the days per installation from the voyages in the same way.
3. Either set `departure_day` in `assign_to_voyage` and clear it in `unassign`, or remove the field and derive the day everywhere, including Shaw removal. A voyage's departure day never changes after the voyage is created (fleet reduction changes only the vessel), so deriving is safe.

**Check after fixing.** Unit test: moving a visit onto a day already used for that installation (spread 1) is rejected. `scripts/check_departure_spread.py` reports 0 violations. Expect more failed repairs (see D5).

## D2. Insertion cost includes the voyage's departure time

**Intended.** The cost of inserting a visit is the increase of the voyage's duration.

**What happens.** The engine gets that increase **plus the voyage's departure time**: 16 h on day 0, 40 h on day 1, up to 160 h on day 6.

**Cause.** `structs/voyage.rs:181`:

```rust
pub fn added_cost_from_result(&self, new_result: &TSPResult, context: &Context) -> f64 {
    let old_cost = self.objective_cost(context);   // arrival - start: a duration
    let new_cost = new_result.arrival_time;        // BUG: a time of the week, not a duration
    new_cost - old_cost
}
```

The correct helper, `objective_cost_from_result`, is a few lines below.

**Where it acts.** Through `top_k_visit_insertion_costs` (`structs/solution.rs:359`): deep greedy repair (`operators/repair/deep_greedy_insertion.rs:29`), 2- and 3-regret (`operators/repair/k_regret_insertion.rs:31`), voyage number reduction (`operators/improvement/voyage_number_reduction.rs:41`) and the regret repair inside fleet and cost reduction (`operators/improvement/fleet_and_cost_reduction.rs:647`). Not used by first-fit, deep relocation, deep swap or the destroy operators.

**Evidence.** `scripts/checks/insertion_cost_check.rs`, re-run 2026-11-27 on `small_test_tw000_df3_01`:

| voyage before | departure day | cost the engine uses (h) | true increase (h) |
|---|---|---|---|
| empty | 0 | 29.17 | 13.17 |
| empty | 3 | 101.17 | 13.17 |
| empty | 6 | 173.17 | 13.17 |
| one visit | 0 | 21.59 | 5.59 |
| one visit | 3 | 93.59 | 5.59 |
| one visit | 6 | 165.59 | 5.59 |

**Effect.**
- Between two days, the later one wins only if it saves more than 24 h per day of distance between them. In the table, opening a new voyage on day 0 (29.17) beats extending an existing voyage on day 3 (93.59), although the extension adds less than half the time.
- The same offsets decide which visit deep greedy inserts first, and they distort the regret values.
- Within one day the ranking is correct.
- How often it changes the chosen voyage in real runs has not been measured. First-fit does not use this cost, so part of its strength may come from this bug (untested).

**Fix.** `let new_cost = self.objective_cost_from_result(new_result, context);`
Decide separately whether to rank in NOK instead of hours: duration ignores that sailing and waiting burn fuel at different rates, and that the first voyage of an unused vessel adds its weekly charter.

**Check after fixing.** The harness shows a difference of 0.00 in every row; keep that as a unit test.

## D3. Service time is taken from the wrong installation

**Cause.** Installation ids start at 1, the vector at 0:

```rust
// structs/solution.rs:774, cost_breakdown_with_context
context.problem.installations
    .get(v.installation_id())                 // BUG: this is installation id + 1
    .map(|inst| inst.get_service_time())
    .unwrap_or(0.0)                           // so the last installation gets 0
```

The same pattern is at lines 841 and 870, in `cost_without_visit_fast`, which nothing calls. Correct: `get_installation_by_id` (`structs/problem_data.rs:80`) or `v.service_time()`.

**Effect.**
- Complete schedules: each instance's costs are shifted by a fixed amount. Reported costs are low by 0.42 / 0.31 / 0.20 % of the best cost (median, small / medium / large; at most 1.0 %). Differences between complete schedules of one instance are exact, so acceptance, best tracking and rankings are unchanged; ratios move very slightly.
- Worst removal compares the cost with and without a visit, so the error does not cancel: the visit is valued with the next installation's service time. The error per visit is the difference in service hours × 0.22 t/h × 13,500 NOK/t. That difference is 0.71 h at the median (about 2,100 NOK), 2.25 h at the 90th percentile (6,700 NOK) and 6.38 h at most (19,000 NOK). Worst removal is nearly deterministic (p = 100), so this can change which visit it removes; how often is not measured.

**Fix.** Use `v.service_time()` in `cost_breakdown_with_context`; fix or delete `cost_without_visit_fast`.

**Check after fixing.** Compare the cost of a small hand-computed schedule. All reference costs change.

## D4. RL state: unscaled inputs and dead inputs

Encoder `features_improvement_v3` (`rl/modules/state.py`; its first 30 inputs come from the class at line 44). Input numbers start at 0.

### D4a. No scaling

There is no observation normalisation, and these enter the network raw:

| inputs | content | typical size |
|---|---|---|
| 0-2 | cost of the current, best and initial schedule (NOK) | 10^6 to 10^7 |
| 6 | temperature | up to 10,385 |
| 7-8 | iterations since the last improvement, iteration | up to 300 |
| 10-12 | voyages, empty voyages, vessels used | counts |

**Effect** (`scripts/analyze_state_dependence.py`, output `output/exp12_analysis/triple/state_dependence.md`). In all 13 frozen policies the first-layer tanh units are saturated (share with |output| > 0.999 on synthetic states from realistic ranges: 1.000). The action probabilities depend essentially on inputs 0-2 alone: resampling all other inputs changes them by at most 0.0012 (mean total-variation distance). Over states visited in evaluation, 10 of the 13 policies still vary (0.22-0.51 from their own average, mostly early in a restart); medium seed 44 and large seed 44 are static, large seed 42 nearly so.

**Why the raw costs dominate** (arithmetic, 2026-12-08). Stable-Baselines3's `MlpPolicy` defaults to tanh with orthogonal initialisation at gain sqrt(2), so with 45 inputs the first-layer weights are about 0.21. (Measured: root mean square 0.18, mean absolute value 0.14; the 0.21 above assumes orthonormal rows.) One cost input alone then contributes about 9x10^5 to a pre-activation, and tanh of that is 1 to machine precision; on a realistic state vector all 64 units of the first layer saturate, the smallest pre-activation being about 3x10^4. Two things follow. The first layer gets almost no gradient: in the frozen policies no weight moved by more than 0.019 from its initial value (`docs/PAPER1_POLICY_REVIEW.md`, section 3), though that was enough to move some switch points. And it acts as a sign function whose signs only the costs can flip: against a cost term of 9x10^5 the iteration counter contributes about 63, vessels used about 1.5, and a ratio or a flag about 0.2. Simulating the layer, a cost fall of 0.5 % or 2 % over a restart flips no sign at all, 10 % flips one of the 64 and 30 % flips two. That is the mechanism behind the measured result above, and why the policies vary mostly early in a restart.

### D4b. Dead or mislabelled inputs

| inputs | meant as | actual value |
|---|---|---|
| 14-15 | schedule is feasible, complete | always 1 |
| 16-18 | success rates of destroy operators | always 0.5: they describe the first three operators of the engine's full list (`shaw_removal_v1` to `v3`), which the policy cannot choose |
| 19 | success rate of a repair operator | deep greedy only: 0.5, or its mean score per rewarded use (15-25); not a rate |
| 20-21 | success rates of two more repair operators | always 0.5 (`deep_greedy_rank_2`, `_3`); 2-regret, 3-regret and first-fit never appear |
| 22-24 | recent rewards | always 0: `add_cost_history` (`alns/context.rs:109`) is never called |

**Cause.** `rl/modules/state.py:93-106` takes the first three entries (`[:3]`) of lists that the engine builds with one entry per operator in its full list (`alns/engine.rs:1130-1164`).

**Evidence.** `scripts/checks/state_inputs_check.py` (engine run, 2026-11-27).

**Fix.** Add a new encoder version and keep v3, so the frozen models still load. Drop the raw costs (inputs 3-5 already give them relative to the initial cost); scale temperature by its start value and counters by the restart length or instance size; take operator statistics from the operators in the action pool and divide by uses; fill the recent rewards or remove them. Retrain all models. If `VecNormalize` is used, save its statistics with each model and load them in evaluation.

**Check after fixing.** Every input varies, or is removed, and stays in a range of order 1; no saturated first layer.

## D5. k-regret never picks a visit that has fewer than k options

**Cause.** `operators/repair/k_regret_insertion.rs:32`:

```rust
if costs.len() < self.k { continue; }     // fewer than k feasible voyages: not considered
```

In standard regret insertion such a visit is the most urgent and goes first. Here it is not selected while it has too few options, and options normally only shrink as other visits are placed. The repair can then end with the visit unassigned, and the candidate is discarded although a place had been available.

**Evidence.** ALNS-FI reference logs, evaluation seeds 43 and 44 (300 files), counted as iterations whose improvement rows have no cost: the repair left visits unassigned in 0 of 93,439 deep greedy calls, 6 of 163,119 first-fit calls, 8 of 96,733 2-regret calls and 29 of 96,709 3-regret calls (greedy and first-fit do not have this rule). Individual cases were not traced.

**Where it acts.** Both regret repairs, and the 2-regret step inside fleet and cost reduction (a failure there aborts the reassignment).

**Fix.** Give visits with 1 to k-1 options priority (for example fewest options first, then cheapest); fail only when a visit has none.

**Check after fixing.** Unit test: a visit with exactly one feasible voyage is inserted.

## S1. Adaptive weight update (confirmed against Kisialiou et al. 2018, section 3.7, on 2026-12-08)

**What the code does** (`alns/context.rs:31-77`, `alns/engine.rs:1063-1085`):

1. Every 50 iterations w ← 0.4 w + 0.6 π / n, where n counts **only the uses that earned a score** (`reward_operator` is the only place that increments it).
2. Before the final aggressive phase, a candidate with **the same cost** as the current schedule is always accepted (`alns/acceptance.rs:11`, probability exp(0) = 1) and earns the "accepted" score of 20. There is no check whether a schedule was seen before.

**The rule of Kisialiou et al. (2018), section 3.7** (read 2026-12-08): the divisor is the number of times the operator was **selected** in the segment; the second score is given only for an improvement not accepted before, the third only when a **worse** solution is accepted. Ropke and Pisinger (2006), section 3.4, do the same and require both the second and third scores to be for unvisited solutions.

**Why it matters.** With (1), an operator that scores once in twenty uses can get the same weight as one that scores every time. With (2), 72-85 % of all rewarded events in the reference runs were candidates of unchanged cost, so the weights largely reward leaving the schedule unchanged (`docs/EXP12_CHAIN_ANALYSIS.md`, section 11). Only the two baselines use these weights. Whether a fix would make them better or worse is not known.

## D6. Service may end after the window closes (found 2026-12-08)

`compute_wait_time` (`utils/tsp_solver.rs:479`) only asked whether the vessel **arrives** inside the window, so service could run past closing time, although the formulation requires completion inside it. Every service time in the data fits its window (at most 0.8 of it), so the rule can be enforced; at the base the old rule is kept, which allows the same next departure.

## D7. Voyage-number reduction misses removals (found 2026-12-08)

`operators/improvement/voyage_number_reduction.rs:41` ranked the `search_k` = 1 cheapest insertion and only then excluded the voyage being removed, so whenever that voyage (now empty) was the cheapest, the removal was reported impossible. Kisialiou et al. relocate into the **other** voyages, with deep greedy insertion (cheapest visit first); both are now done.

## Found with the heterogeneous fleet (no effect on the frozen, homogeneous runs)

Fleet reduction moved voyages onto other vessels without checking their capacity; it lacked the paper's last step (move a vessel's voyages to a cheaper idle vessel); the idle vessel offered during repair was the first unused one by id, not the largest as in the paper; the feasibility check did not test capacity.

## Smaller points to decide on (not established as bugs)

- Voyage number reduction applies its best voyage removal even when the cost rises: **kept** (user, 2026-12-08; also Kisialiou's rule).
- RL training: episodes now start from different initial schedules and engine seeds (decided 2026-12-08).
- Run manifests record the commit, also on servers without git (`GIT_COMMIT` written by `deploy.sh`).
- The `rust_alns_py` installed in the Mac's `py312` environment is an old build (2026-10-22); rebuild before running anything locally.

## Planned changes (decided, 2026-12-08)

These are changes we have decided to make. They are not corrections of wrong behaviour,
except where they point at a bug above.

### P1. Restore route re-optimisation during the search, with a cache

**Now.** The travelling salesman problem is solved only while the initial schedule is
built. `optimize_voyage_route` is called from `operators/initial_solution.rs:80` alone,
and `assign_smallest_available_vessel` (the only caller of `solve_and_get_end_time`) only
from `operators/initial_solution.rs:79`. The one other call to `optimize_voyage_route`,
`structs/solution.rs:497`, is commented out inside `optimal_insert_visit`, whose whole
body is commented out and which nothing calls. During the search all three repair
operators evaluate an insertion with `evaluate_greedy_insertion`
(`utils/tsp_solver.rs:112`), which tries each position for the new visit and keeps the
order of the others, so a voyage drifts away from its optimal sequence as it is modified.

**Change.** Re-optimise the sequence of a voyage after it is modified, as the paper
already describes.

**Why a cache is needed with it.** `top_k_visit_insertion_costs`
(`structs/solution.rs:329`) calls `evaluate_greedy_insertion` once per candidate voyage
per unassigned visit, every iteration, and deep greedy and k-regret both go through it.
Solving a TSP in that loop instead of evaluating one sequence would multiply the cost of
a repair by the solve time, and Table A7 of the paper already shows repair at 0.085 to
0.95 ms per call. Cache the solved sequences instead. `solve_internal`
(`utils/tsp_solver.rs:166`) depends on the visit set, the vessel speed and the voyage
start time; the fleet is homogeneous and a voyage departs at a fixed time on its day, so
in practice the key is the set of visits plus the departure day. The same voyage
composition then costs one solve however often it is evaluated.

**Effect on Paper 1.** Section 2.3 and Appendix D of the paper say that modified voyages
are re-optimised, and they have been kept on the strength of this change. They are wrong
for the frozen runs and become right only once this lands and the experiments are rerun
under a new tag. Section 2.2 says neither way.

### P2. Scale every input of the RL state

Fix D4a, by the recipe in D4's **Fix** paragraph: drop the raw costs, which inputs 3-5
already carry relative to the initial cost, scale the temperature by its start value and
the counters by the restart length or the instance size, and either fill the recent
rewards or remove them. New encoder version, keeping `features_improvement_v3` so the
frozen models still load. All models retrained.

## When fixing

1. Work on a branch from `paper1-triple-v1`. Leave the tag, the frozen outputs and `features_improvement_v3` untouched.
2. Suggested order: D2 and D3 (a few lines each); then D1 together with D5; then S1 after reading the sources; then D4 as a new encoder.
3. After each fix, rerun the baselines on a few instances to see what it changes.
4. Engine fixes change the search, so the pipeline's identical-reference checks will fail by design. Then: new baseline references, retrain the RL models, re-evaluate all three methods under a new tag. Rough estimate for that last step: 1 to 1.5 days on one CCX33, about €6-9.

## What this means for the Paper 1 text

- The formulation and experiments sections state a minimum spread between departures; the schedules do not guarantee it (D1). The text gives one day for all installations, while the data use 0 for DF1-DF2.
- The RL section says the state features are normalised; they are not (D4).
- The weight update is worded as "average score" with the third score for "worse but accepted"; see S1.

A limitation sentence for D1, if wanted:

> In the current implementation, the minimum spread between departures to the same installation is enforced when the initial schedule is constructed, but it is not correctly checked when visits are moved during the search. Reported schedules may therefore contain two departures to an installation on the same day. This affects all compared methods.

Other places where the draft differs from what was run (text errors, not bugs) are listed in `docs/PAPER1_FROZEN_EXPERIMENT.md`, section 11.
