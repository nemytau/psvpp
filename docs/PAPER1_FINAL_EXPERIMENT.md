# Paper 1: the final experiment (Experiment 13) — definition

**Status 2026-12-08: running** on a CCX33 since 11:45 UTC. Branch `exp13-final`. The deployed sources are those of the commit
that adds this file (only this status note differs); the server's run manifests name the parent commit `56043e4` plus
uncommitted changes, because the commit was made after the start.
The frozen experiment (`docs/PAPER1_FROZEN_EXPERIMENT.md`, tag `paper1-triple-v1`) stays as it was; its results are not comparable
with these (different engine rules, fleet, state, seeds and budget).

## Problem and data

- Instances: Experiment 12's (installations, demands, frequencies, spreads, time windows and base copied byte for byte), 50 test and
  165 training instances per size, in `data/exp13` (`scripts/generate_exp13_datasets.py`).
- Heterogeneous fleet (`py_alns/fleet.py`), 50 % more vessels than before (9 → 14, 10 → 15, 18 → 27):

| class | deck units | charter, NOK/week | fuel sailing / standby, t/h | vessels (of 14 / 15 / 27) |
|---|---|---|---|---|
| small | 80 | 1,530,000 | 0.495 / 0.189 | 4 / 5 / 9 |
| medium | 100 | 1,750,000 | 0.575 / 0.220 | 5 / 5 / 9 |
| large | 120 | 1,950,000 | 0.650 / 0.249 | 5 / 5 / 9 |

  Charter ∝ capacity^0.6, fuel ∝ capacity^0.67, all at 12 knots. Fuel price 13,500 NOK/t as before.
- Rules now enforced: capacity of the vessel actually sailing the voyage; minimum spread between departures (checked on the voyages'
  own days); service completed inside the installation's time window; each voyage sequenced optimally after every change.

## Methods

- **ALNS-FI** (`kisialiou`): destroy and repair chosen by adaptive weights; then voyage-number reduction, fleet reduction, relocation,
  fleet reduction, swap, fleet reduction, **repeated while the pass improves the schedule** (Kisialiou et al. 2018, Algorithm 2).
- **ALNS** (`baseline`): the same without the improvement phase.
- **RL**: PPO choosing one of 48 (destroy, repair, improvement) triples per iteration (`op_triple_v2`); state `features_v4` (64 inputs,
  all of order one, none constant); reward `gain_time_v1`; 1M training steps, entropy 0.01, **one training seed (42) per size**;
  every training episode starts from a new initial schedule.
- **Controls**: *fixed mix* — each policy's average action mix on 60 training instances, played without looking at the state
  (`scripts/estimate_action_mix.py`); *uniform random* — each of the 48 triples with equal probability.

Adaptive weights (both baselines) follow Kisialiou et al. section 3.7: score per selection; σ1 = 25 new best, σ2 = 15 improvement of a
schedule not accepted before, σ3 = 20 accepted worse schedule; an operator unused in a segment keeps its weight.

Insertions are ranked by the change of total cost (fuel of the re-sequenced voyage, plus the weekly charter when an unused vessel is
opened). The idle vessel offered during repair is the largest unused one; fleet reduction ends by moving work to cheaper idle vessels.

## Evaluation

- Every method (ALNS-FI, ALNS, RL, both controls) with **evaluation seeds 42, 43, 44** on all 50 test instances per size.
- Budget per instance and seed: the search CPU time of **10 ALNS-FI restarts** (300 iterations each) with that seed; other methods
  start restarts until they reach it. RL pays 6.95 µs per decision (4.95 µs native forward pass, measured for 64 inputs, + 2 µs state).
- RL actions are sampled from the policy.
- One CCX33, 4 pinned workers, constant load. Reference results are frozen before any evaluation reads them.

## Running it

```bash
# on the Mac, with a new server (see scripts/server/README.md); --data sends all of data/ (87 MB, data/exp13 included)
PSVPP_SSH_KEY=~/.ssh/hetzner_psvpp scripts/server/deploy.sh psvpp@<ip> --data
# on the server, in ~/psvpp
scripts/server/setup_server.sh
scripts/server/launch_exp13.sh smoke
scripts/server/launch_exp13.sh start      # status: launch_exp13.sh status
```

Results: `output/exp13__*`, `runs/baseline_kisialiou_cache/exp13_v1/`, `logs/exp13*`. Expected wall time 6-9 hours.

## Differences from Kisialiou et al. that remain

- When fleet reduction creates an overlap, the whole latest-starting voyage is emptied and reinserted; the paper removes single visits
  (worst removal) from the earlier voyages.
- Shaw removal compares departure days, not arrival times.
- Daily departure relocation is absent: with one departure time per day it has nothing to move.
- The initial construction packs voyages to the median vessel capacity.
- The destroy/repair pool includes first-fit insertion (as in the frozen experiment).

## Seen in the local trial (single seed, a few instances; not a result)

- ALNS-FI is 9-19× faster per restart than the frozen engine; typical 10-restart budgets: 3.5 s small, 16 s medium, 60 s large.
- Plain ALNS keeps more vessels than ALNS-FI on medium instances (one extra on all five tried): with vessel types the initial schedule
  spreads over more small vessels, and ALNS has no operator that moves whole voyages between vessels.
- Uniform random choice of triples was often as good as ALNS-FI.

## Text of the manuscript that this experiment changes

Heterogeneous fleet table and fleet size; data section (same instances, new fleet); spread and time-window rules now hold; route
re-optimisation now true (sections 2.3, appendix D); weight update as above; state description (`features_v4`); one training seed,
three evaluation seeds for every method; budget of 10 restarts; the two controls; every number.
