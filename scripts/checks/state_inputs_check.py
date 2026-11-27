#!/usr/bin/env python3
"""Defect check D4b (docs/KNOWN_BUGS.md): which engine metrics behind the RL state inputs 14-24 ever change?

Runs 300 iterations of random (destroy, repair, improvement) actions from the frozen pool on one small and one large test
instance and prints the distinct values of what `features_improvement_v3` reads: the first three destroy and repair
"success rates", the recent rewards, and the feasible / complete flags.
Needs the engine built from the current source (see scripts/check_departure_spread.py for how):

    python scripts/checks/state_inputs_check.py --ext <folder holding rust_alns_py...so>
"""
from __future__ import annotations

import argparse
import collections
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ext", type=Path, help="folder holding a freshly built rust_alns_py extension")
    args = ap.parse_args()
    if args.ext:
        sys.path.insert(0, str(args.ext))
    import rust_alns_py

    for size, bucket in (("small", "small"), ("large", "large")):
        path = sorted((REPO / "data" / "exp12" / "processed" / "alns" / size / "test").glob("*_df3_01"))[0]
        engine = rust_alns_py.RustALNSInterface()
        engine.initialize_alns(problem_instance=str(path), seed=42, temperature=500 * 13500 / 650, theta=7.0, weight_update_interval=50,
                               aggressive_search_factor=0.85, algorithm_mode="baseline", kisialiou_improvement_sequence=None,
                               max_iterations=300, fuel_price=13500.0)
        destroy = [f"{k}_kisialiou_{bucket}_v1" for k in ("shaw_removal", "random_visit_removal", "worst_visit_removal")]
        repair = ["deep_greedy_rank_1", "k_regret_2", "k_regret_3", "first_fit_insertion_v1"]
        engine.restrict_operators(destroy, repair)
        info = engine.get_operator_info()
        d_idx = [info["destroy_operators"].index(x) for x in destroy]
        r_idx = [info["repair_operators"].index(x) for x in repair]
        i_idx = [info["improvement_operators"].index(x) for x in ("voyage_number_reduction_v3", "deep_swap_v10")]
        rng = random.Random(0)
        seen = collections.defaultdict(set)
        for it in range(300):
            result = engine.execute_iteration(iteration=it, destroy_operator_idx=rng.choice(d_idx), repair_operator_idx=rng.choice(r_idx),
                                              improvement_operator_idx=rng.choice(i_idx), mode="explicit")
            m = result["solution_metrics"]
            for k in range(3):
                seen[f"input {16 + k}: destroy slot {k} = {info['destroy_operators'][k]}"].add(round(m["destroy_success_rates"][k], 3))
                seen[f"input {19 + k}: repair slot {k} = {info['repair_operators'][k]}"].add(round(m["repair_success_rates"][k], 3))
            seen["inputs 22-24: number of recent rewards supplied"].add(len(m["recent_rewards"]))
            seen["input 14: feasible"].add(m["is_feasible"])
            seen["input 15: complete"].add(m["is_complete"])
        print(f"{size}: {path.name}")
        for key in sorted(seen):
            print(f"   {key}: {sorted(seen[key])}")


if __name__ == "__main__":
    main()
