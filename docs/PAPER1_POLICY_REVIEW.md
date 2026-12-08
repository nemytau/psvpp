# Paper 1: what the 13 frozen triple policies play (written 2026-11-27)

Read-only analysis of the frozen runs (evaluation logs, result files, policy networks); nothing was re-run or re-trained.
All tables and definitions: `docs/paper1_policy_review/tables.md`. Reproduce: `python scripts/analyze_policy_review.py` (about 2 minutes, needs the SSD).

Operators: SR Shaw removal, RVR random visit removal, WR worst removal; DGI deep greedy insertion, 2-RI, 3-RI regret insertion, FFI first-fit insertion;
VNR voyage number reduction, FCR fleet and cost reduction, DR deep relocation, DS deep swap. Shares are computed per dataset and averaged over the 50 datasets of a size.

## In short

1. FFI is the most used repair operator and FCR the most used improvement operator in all 13 policies. The destroy choice and the concentration of the mix differ strongly between seeds.
2. 11 of the 13 policies play differently early and late in a restart. The change follows the cost, not the iteration number: a policy switches when the cost has fallen a certain fraction below that of the restart's starting schedule, which in practice happens with the first saved vessel. Medium seed 44 and large seed 44 are static.
3. Across the search (later restarts against earlier ones) nothing changes.
4. Nothing shows that the switching improves the result.

## 1. By size and training seed (whole search)

| size | seed | destroy SR / RVR / WR | FFI | FCR | effective triples (of 48) | switches at (% below the starting cost) |
|---|---|---|---|---|---|---|
| small | 42 | 0.12 / 0.25 / 0.63 | 0.63 | 0.64 | 3.8 | 18.6, 40.4 |
| small | 43 | 0.25 / 0.25 / 0.50 | 0.61 | 0.59 | 5.1 | 13.8, 16.6, 27.9 |
| small | 44 | 0.15 / 0.08 / 0.77 | 0.66 | 0.60 | 3.2 | 21.5, 41.4 |
| small | 45 | 0.50 / 0.27 / 0.23 | 0.40 | 0.70 | 12.7 | 9.8 |
| small | 46 | 0.20 / 0.11 / 0.69 | 0.70 | 0.68 | 2.7 | 14.6, 36.6 |
| medium | 42 | 0.77 / 0.15 / 0.08 | 0.68 | 0.74 | 2.9 | 7.1, 29.4 |
| medium | 43 | 0.25 / 0.37 / 0.38 | 0.41 | 0.61 | 14.1 | 9.8, 13.8 |
| medium | 44 | 0.12 / 0.51 / 0.37 | 0.63 | 0.61 | 7.9 | none |
| medium | 45 | 0.44 / 0.37 / 0.19 | 0.71 | 0.51 | 7.5 | 9.8 |
| medium | 46 | 0.26 / 0.32 / 0.42 | 0.53 | 0.61 | 8.6 | 23.0, 33.1 |
| large | 42 | 0.72 / 0.24 / 0.04 | 0.76 | 0.90 | 2.2 | 0.1, 7.9, 29.4 |
| large | 43 | 0.54 / 0.18 / 0.29 | 0.44 | 0.42 | 10.4 | 6.1, 22.7 |
| large | 44 | 0.08 / 0.86 / 0.06 | 0.93 | 0.91 | 1.6 | none |

- Size means point to less WR on larger instances (0.56, 0.29, 0.13 for small, medium, large) and more SR (0.24, 0.37, 0.44) and RVR (0.19, 0.34, 0.43).
- Seeds scatter widely around them. Two policies of one size differ by 0.56 in total-variation distance (TV) on average, two of different sizes by 0.69. With 3-5 seeds the size trends are weak evidence.

## 2. Beginning against end of a restart

Mean over the seeds of a size, first iteration against iterations 201-300:

| operator | small | medium | large |
|---|---|---|---|
| FFI | 0.26 → 0.62 | 0.46 → 0.59 | 0.94 → 0.71 |
| FCR | 0.33 → 0.66 | 0.43 → 0.62 | 0.88 → 0.73 |
| VNR | 0.17 → 0.15 | 0.16 → 0.29 | 0.04 → 0.19 |
| DR | 0.32 → 0.13 | 0.26 → 0.05 | 0.02 → 0.07 |
| DS | 0.18 → 0.06 | 0.16 → 0.03 | 0.05 → 0.01 |
| WR | 0.35 → 0.58 | 0.52 → 0.28 | 0.64 → 0.12 |
| SR | 0.42 → 0.23 | 0.20 → 0.37 | 0.06 → 0.46 |

The mix moves fastest in the first 10-30 iterations and is nearly stationary after about 100 (figure `paper1_policy_review/policy_by_iteration.png`).

### Why: the switch follows the cost

- Each switching policy changes its action probabilities in sharp steps, at fixed ratios of cost to starting cost that are the same for every instance (figure `policy_by_cost_drop.png`).
- When the first vessel is saved, the cost is a median 24 % (small), 17-18 % (medium) and 11-12 % (large) below the start. At least 99.9 % of the decisions past a policy's first switch point are taken with a vessel saved; conversely, in 9 of the 11 switching policies at least 99.7 % of the decisions with a saved vessel are past it (small seed 44: 95 %, medium seed 46: 56 %). Large seed 42 also reacts to any improvement at all (the 0.1 in the table), which is left out of this comparison.
- Mix before against after the first saved vessel: TV 0.59-0.94 in ten switching policies, 0.32 in medium seed 46, at most 0.02 in the two static ones.
- At the same fleet state, iterations 2-30 and 101-300 differ by at most 0.06. The exceptions are three policies after the saving (medium 42: 0.12, medium 46: 0.11, large 43: 0.21), which switch again further down, and large 42 before it (0.09, on 18 datasets).
- A network given only the three costs (current, best, starting) reproduces the played mix at every position of a restart, to within 0.02 of what sampling noise alone gives. The iteration counter, the temperature and the other features play no visible part.

### What changes at the switch

| policies | before the first saved vessel | after it |
|---|---|---|
| small 42, 43, 44, 46 | broad (9-15 effective triples), DR + DS in 0.50-0.78 of the decisions | WR + FFI + FCR dominate (1.7-2.7 effective triples), DR + DS 0.05-0.16 |
| medium 42, 43, 45 | DR + DS in 0.57-0.76 | FCR and VNR (DR + DS 0.01-0.04); 42 concentrates on SR + FFI + FCR, 43 broadens |
| small 45, medium 46 | no heavy use of DR + DS | milder shifts; 45 and 46 become broader |
| large 42 | WR + FFI + FCR 0.69 | SR + FFI + FCR 0.69: only the destroy operator changes |
| large 43 | WR + FFI + FCR 0.73 (1.8 effective triples) | broad mix with VNR and regret repair (10.1) |
| medium 44, large 44 | static | static |

## 3. Why the seeds differ

- Raw costs saturate the first network layer (defect D4 in `docs/KNOWN_BUGS.md`), and that layer hardly trains: no first-layer weight moved by more than 0.019 from its initial value, while the largest change in each later layer is 0.5-1.5; the first-layer biases stayed at zero (at most 3·10⁻⁶).
- 13 of the 22 switch points lie where the untrained network of that seed already had a boundary, for example 13.8 % for seed 43, 9.8 % for seed 45 and 29.4 % for seed 42, each in policies of two sizes. The other 9 moved by 6-17 points.
- Seed 44's untrained network has only three boundaries below a 65 % drop. The small policy switches at two of them. The medium and large policies make (almost) no difference across them: the largest change of the mix is 0.20 for medium, at a 44 % drop that is rarely reached, and 0.003 for large. That is why they are static.
- So training chose what to play on each side of a boundary, and only partly where the boundary lies.

## 4. Across the search

- Restarts are independent: each builds a new engine, and nothing in the state carries over.
- Second half against first half of each dataset's search: no operator share changes by more than 0.04 (9 of 13 policies: at most 0.012).
- The first 20 restarts, the only ones with per-iteration logs, represent the whole search (TV at most 0.024).
- Policies differ in cost per iteration and so in restarts per dataset (large: seed 43 runs 45, seed 44 runs 425).

## 5. Does the switching help?

Geometric mean over datasets of cost / ALNS-FI (below 1 = cheaper); switch strength = TV before against after the saving.

| size | seed 42 | seed 43 | seed 44 | seed 45 | seed 46 |
|---|---|---|---|---|---|
| small | 0.9854 (0.80) | 0.9788 (0.91) | 0.9900 (0.65) | 0.9788 (0.59) | 0.9853 (0.77) |
| medium | 0.9774 (0.94) | 0.9728 (0.93) | 0.9610 (0.02) | 0.9731 (0.85) | 0.9607 (0.32) |
| large | 1.0046 (0.81) | 0.9995 (0.89) | 0.9958 (0.01) | | |

- The static medium policy (44) is level with the best medium seed and cheaper than the three strong switchers (42, 43, 45, mean cost) on 40 of 50 datasets, dearer on 7.
- The static large policy is the best large seed; against the mean of 42 and 43 it is cheaper on 26 of 50 datasets (the confidence interval of the mean ratio includes 1).
- Small has no static policy and shows no pattern between switch strength and cost.
- One static policy per size, picked after seeing the results: this is no test of switching. It does mean the paper has nothing to support a claim that switching is what helps.

## 6. Against the paper draft (repository at commit eb76a05)

| draft | what the data show |
|---|---|
| Discussion and conclusions (orange): the policies are static, one triple, no state dependence | false for 11 of 13 |
| Results, policy subsection: the policies rank the four improvement operators in the order FCR, VNR, DR, DS at all three sizes | true for the size means over the whole search; true for 6 of the 13 policies. FCR is first in all 13. Before the first saved vessel the small and medium means rank DR second |
| Results: where worst removal is not affordable the policies fall back on the cheaper destroy operators | large seeds 42 and 43 use WR in 78 % and 89 % of the decisions before the first saved vessel and 1 % and 28 % after it, so cost per call alone does not explain the low large-size share (0.13) |
| Table of operator shares: 4.8 / 10.7 / 5.5 effective triples | these pool the seeds of a size; single policies range 2.7-12.7, 2.9-14.1 and 1.6-10.4 |
| `REWORK.md`: state dependence is measured in `policies_weights/report.md`, section 2 | that section measures dependence on the instance, for the library arms; use this file and `scripts/analyze_state_dependence.py` |

A paragraph that matches the data:

> Eleven of the thirteen policies change their operator selection during a restart. The change follows the cost rather than the iteration count: once the cost has fallen far enough below that of the starting schedule, which in practice happens when a vessel is released, the policy moves to a different mix. At the small and medium sizes most of these policies move from deep relocation and deep swap towards the operators that reduce the fleet. The other two policies apply the same mix throughout. Only the cost features drive this behaviour, and we find no evidence that the policies which switch obtain better schedules than those which do not.

## Limits

- Position within a restart comes from the first 20 restarts of each search.
- Switch points are located on the network with current cost equal to best cost (they shift when the two differ), between 0 and 65 % cost drop (the largest drop met is 64 %).
- 3-5 training seeds per size.

This replaces the shorter statements that the policies are static mixes (`docs/EXP12_CHAIN_ANALYSIS.md` section 12) and that large seed 42 is nearly static (`docs/PAPER1_FROZEN_EXPERIMENT.md` section 7): large seed 42 switches at the first saved vessel, which comes so early that most of its decisions lie after it.
