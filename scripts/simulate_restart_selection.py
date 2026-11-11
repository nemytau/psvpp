#!/usr/bin/env python3
"""Offline simulation of restart-level selection from Experiment 10's recorded restarts (2026-11-11).

Question: instead of choosing one action per ITERATION (the RL policies) or one configuration for the whole search (the fixed controls),
choose a configuration per RESTART, rewarded by what the evaluation scores: the best cost found within the dataset's CPU budget.

Restarts are independent runs (fresh engine, seed, weights), so each method's recorded restarts form a "tape" of (search CPU seconds, best
cost) outcomes that can be replayed in any order; every method's tape holds about one budget of CPU time, so any split of the budget fits.
A policy decides which tape to read next; the loop is the evaluation loop's: restarts run until the spent CPU time reaches the budget (the
last restart may overshoot; the first always runs). Tapes are shuffled R times (permutation, no bootstrap) to average over the order.

Arms: the cheap-restart methods (Fixed FCR, [Fixed reloc on small], RL main = the learned policy, which collapsed to one action, RL ASt)
and Kisialiou (only 5 long restarts per dataset, so it is used as a block with a share of the budget). Denominator of every ratio: the
cheapest final cost of any ACTUAL Experiment 10 method on that dataset (as in docs/EXP10_RESULTS.md), so simulated policies can fall
below 1.0000.

    python scripts/simulate_restart_selection.py [--sizes small medium large] [--reps 30]
"""

from __future__ import annotations

import argparse
import bisect
import importlib.util
import math
import random
import statistics
import sys
import zlib
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("analyze_exp10", REPO / "scripts" / "analyze_exp10.py")
a10 = importlib.util.module_from_spec(_spec)
sys.modules["analyze_exp10"] = a10
_spec.loader.exec_module(a10)

Tape = List[Tuple[float, float]]  # (search CPU seconds, best cost) per restart


class Sim:
    """One replay: tapes (already ordered), budget, spent CPU, incumbent best, per-arm pointers and observations."""

    def __init__(self, tapes: Dict[str, Tape], budget: float):
        self.tapes, self.budget = tapes, budget
        self.pos = {a: 0 for a in tapes}
        self.spent = 0.0
        self.best = math.inf
        self.cpu_by_arm = {a: 0.0 for a in tapes}
        self.obs = {a: [] for a in tapes}      # sorted observed costs
        self.n = {a: 0 for a in tapes}
        self.steps = 0

    def available(self) -> List[str]:
        return [a for a in self.tapes if self.pos[a] < len(self.tapes[a])]

    def pull(self, arm: str) -> None:
        cpu, cost = self.tapes[arm][self.pos[arm]]
        self.pos[arm] += 1
        self.spent += cpu
        self.cpu_by_arm[arm] += cpu
        self.best = min(self.best, cost)
        bisect.insort(self.obs[arm], cost)
        self.n[arm] += 1
        self.steps += 1

    def done(self) -> bool:
        return (self.steps > 0 and self.spent >= self.budget) or not self.available()


def run(policy: Callable[[Sim], str], tapes: Dict[str, Tape], budget: float) -> float:
    sim = Sim(tapes, budget)
    while not sim.done():
        arm = policy(sim)
        if sim.pos[arm] >= len(sim.tapes[arm]):  # the chosen arm's recorded restarts are used up (its real run ended there too)
            break
        sim.pull(arm)
    return sim.best


# ----------------------------------------------------------------------------- policies
def fixed(arm: str) -> Callable[[Sim], str]:
    return lambda sim: arm


def equal_time(arms: Sequence[str]) -> Callable[[Sim], str]:
    """Round robin by CPU time: always the arm that has had the least CPU so far."""
    def choose(sim: Sim) -> str:
        pool = [a for a in arms if a in sim.available()] or sim.available()
        return min(pool, key=lambda a: sim.cpu_by_arm[a])
    return choose


def block_then(block: str, share: float, then: Callable[[Sim], str]) -> Callable[[Sim], str]:
    """The first `share` of the budget goes to `block` (whole restarts), the rest to the inner policy."""
    def choose(sim: Sim) -> str:
        if sim.spent < share * sim.budget and sim.pos[block] < len(sim.tapes[block]):
            return block
        return then(sim)
    return choose


def expected_min(sorted_costs: List[float], draws: float) -> float:
    """Bootstrap estimate of the expected best of `draws` restarts drawn from the observed ones (smallest 200 matter)."""
    n = len(sorted_costs)
    m = max(draws, 1.0)
    total = 0.0
    for i in range(1, min(n, 200) + 1):
        total += sorted_costs[i - 1] * (((n - i + 1) / n) ** m - ((n - i) / n) ** m)
    return total


def plug_in(arms: Sequence[str], warm: float = 0.15, eps: float = 0.05, refresh: int = 10, seed: int = 0,
            min_obs: int = 3) -> Callable[[Sim], str]:
    """Warm up with equal CPU time, then play the arm with the lowest estimated expected best-of-the-remaining-restarts
    (empirical cost distribution of the arm in THIS dataset, remaining CPU / mean CPU per restart of the arm), epsilon-random."""
    rng = random.Random(seed)
    state = {"choice": None, "at": -1}
    warmup = equal_time(arms)

    def choose(sim: Sim) -> str:
        pool = [a for a in arms if a in sim.available()] or sim.available()
        if sim.spent < warm * sim.budget or any(sim.n[a] < min_obs for a in pool):
            return warmup(sim)
        if rng.random() < eps:
            return rng.choice(pool)
        if state["choice"] not in pool or sim.steps - state["at"] >= refresh:
            remaining = max(sim.budget - sim.spent, 1e-9)
            scores = {a: expected_min(sim.obs[a], remaining / (sim.cpu_by_arm[a] / sim.n[a])) for a in pool}
            state["choice"], state["at"] = min(scores, key=scores.get), sim.steps
        return state["choice"]
    return choose


# ----------------------------------------------------------------------------- data
def load(size: str):
    loaded = {m: a10.load_method(size, m) for m in a10.METHODS}
    methods = [m for m in a10.METHODS if loaded[m][0]]
    rows, _ = a10.collect(size)
    return loaded, methods, rows


def tapes_for(loaded, methods: Sequence[str], d: str) -> Dict[str, Tape]:
    return {m: [(cpu, cost) for (_, cpu, cost, _, _) in loaded[m][1][d]] for m in methods}


def shuffled(tapes: Dict[str, Tape], rng: random.Random) -> Dict[str, Tape]:
    out = {}
    for a, t in tapes.items():
        t = list(t)
        rng.shuffle(t)
        out[a] = t
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", nargs="*", default=["small", "medium", "large"])
    parser.add_argument("--reps", type=int, default=30, help="random orders of every tape")
    parser.add_argument("--csv", type=Path, default=None, help="optional per-dataset csv of the mean ratios")
    args = parser.parse_args()

    csv_rows: List[Dict] = []
    for size in args.sizes:
        loaded, methods, rows = load(size)
        cheap = [m for m in ("Fixed FCR", "Fixed reloc", "RL main", "RL ASt") if m in methods]
        datasets = sorted(rows)
        policies: Dict[str, Callable[[], Callable[[Sim], str]]] = {}
        for m in cheap:
            policies[f"{m} alone"] = (lambda m=m: fixed(m))
        policies["equal time, all cheap arms"] = lambda: equal_time(cheap)
        policies["selection (plug-in), all cheap arms"] = lambda: plug_in(cheap)
        policies["Kisialiou 40% + equal time"] = lambda: block_then("Kisialiou", 0.4, equal_time(cheap))
        policies["Kisialiou 40% + selection"] = lambda: block_then("Kisialiou", 0.4, plug_in(cheap))
        policies["Kisialiou 60% + Fixed FCR"] = lambda: block_then("Kisialiou", 0.6, fixed("Fixed FCR"))

        per_policy: Dict[str, List[float]] = {p: [] for p in policies}
        actual: Dict[str, List[float]] = {m: [] for m in methods}
        oracle: List[float] = []
        wins_k = {p: 0 for p in policies}
        for d in datasets:
            recs = rows[d]
            best = min(r["cost"] for r in recs.values())
            base_tapes = tapes_for(loaded, methods, d)
            budget = recs["Kisialiou"]["budget"]
            for m in methods:
                actual[m].append(recs[m]["cost"] / best)
            rng = random.Random(zlib.crc32(f"{size}/{d}".encode()))  # stable across runs (str hash() is randomised)
            means: Dict[str, float] = {}
            for p, make in policies.items():
                vals = []
                for rep in range(args.reps):
                    vals.append(run(make(), shuffled(base_tapes, rng), budget))
                means[p] = statistics.mean(vals) / best
                per_policy[p].append(means[p])
                wins_k[p] += means[p] < recs["Kisialiou"]["cost"] / best - 1e-12
            oracle.append(min(means[f"{m} alone"] for m in cheap))
            csv_rows.append({"size": size, "dataset": d, **{p: round(v, 5) for p, v in means.items()},
                             "oracle_best_single_arm": round(oracle[-1], 5),
                             **{f"actual {m}": round(actual[m][-1], 5) for m in methods}})

        n = len(datasets)
        print(f"\n=== {size}: {n} datasets, {args.reps} random orders of every tape; arms {cheap}; Kisialiou as a block")
        print(f"mean ratio to the cheapest actual final cost on the dataset (1.0000 = as good as the best of the 6 actual methods)")
        print(f"{'method / policy':44s} {'mean':>8s} {'median':>8s} {'worst':>8s} {'beats Kisialiou':>16s}")
        for m in methods:
            v = actual[m]
            print(f"{'ACTUAL ' + m:44s} {statistics.mean(v):8.4f} {statistics.median(v):8.4f} {max(v):8.4f} "
                  f"{sum(1 for x, k in zip(v, actual['Kisialiou']) if x < k - 1e-12):>9d}/{n}")
        for p, v in per_policy.items():
            print(f"{'sim ' + p:44s} {statistics.mean(v):8.4f} {statistics.median(v):8.4f} {max(v):8.4f} {wins_k[p]:>9d}/{n}")
        print(f"{'sim oracle: best single arm per dataset':44s} {statistics.mean(oracle):8.4f} {statistics.median(oracle):8.4f} {max(oracle):8.4f}")

    if args.csv and csv_rows:
        import csv
        with args.csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nper-dataset means written to {args.csv}")


if __name__ == "__main__":
    main()
