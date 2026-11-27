#!/usr/bin/env python3
"""Defect check (2026-11-26): do the engine's final schedules respect the departure spread on the days the voyages actually leave?

Replays restart 0 (evaluation seed 42, 300 iterations) of the frozen experiment on test instances with a spread of >= 1 day:
  ALNS and ALNS-FI by running the engine as the frozen runs did; the RL-enhanced variant by replaying the logged actions of the s42 policy.
A run counts as an exact reproduction when its initial and final cost equal the frozen restart's (restart_results.csv) to 0.001 NOK.
Needs the engine built from the current source (the installed extension may be older), e.g.
  cd rust_alns && PYO3_PYTHON=<py312> CARGO_TARGET_DIR=/tmp/t cargo build --release --locked --target x86_64-apple-darwin
  mkdir /tmp/ext && cp /tmp/t/x86_64-apple-darwin/release/librust_alns_py.dylib /tmp/ext/rust_alns_py.cpython-312-darwin.so
  python scripts/check_departure_spread.py --ext /tmp/ext
Writes output/exp12_analysis/triple/departure_spread_check.md; schedules go to a temporary folder.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
POOL_D = ("shaw_removal", "random_visit_removal", "worst_visit_removal")
POOL_R = ["deep_greedy_rank_1", "k_regret_2", "k_regret_3", "first_fit_insertion_v1"]


def check_schedule(instance: Path, schedule: Path):
    """(all visits present, installations violating the spread, installations with spread >= 1 and 2+ visits)"""
    inst = pd.read_csv(instance / "installations.csv").set_index("idx")
    days = collections.defaultdict(list)
    for v in json.loads(schedule.read_text())["voyages"]:
        if v["Start"] == 0.0 or not v["Route"]:      # the second half of a voyage that wraps around the week
            continue
        for i in v["Route"].split("→"):
            days[int(i)].append(int((v["Start"] - 16) // 24))
    complete = all(len(days[i]) == inst.visit_frequency[i] for i in inst.index)
    bad = checked = 0
    for i in inst.index:
        d, spread = days[i], inst.departure_spread[i]
        if len(d) < 2 or spread < 1:
            continue
        checked += 1
        bad += min(min(abs(a - b), 7 - abs(a - b)) for k, a in enumerate(d) for b in d[k + 1:]) < spread
    return complete, int(bad), checked


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ext", type=Path, help="folder holding a freshly built rust_alns_py extension")
    args = ap.parse_args()
    if args.ext:
        sys.path.insert(0, str(args.ext))
    import rust_alns_py

    frozen = {}
    for size in ("small", "medium", "large"):
        for pre in ("exp12t", "exp12tx") if size == "large" else ("exp12t",):
            d = pd.read_csv(REPO / "output" / f"{pre}__g1__gain_time_v1__{size}__s42" / "restart_results.csv")
            for r in d[d.restart_id == 0].itertuples():
                frozen[(r.dataset, r.mode)] = (r.initial_cost, r.best_cost, r.iterations)
    test = REPO / "data" / "exp12" / "processed" / "alns"
    small = sorted(glob.glob(str(test / "small" / "test" / "*_df[345]_*")))
    cases = [("small", Path(p)) for p in small] + [("medium", Path(p)) for p in sorted(glob.glob(str(test / "medium" / "test" / "*_df[345]_01")))[:8]] \
        + [("large", Path(p)) for p in sorted(glob.glob(str(test / "large" / "test" / "*_tw050_df[345]_01")))]
    tmp = Path(tempfile.mkdtemp(prefix="spread_"))
    results = collections.defaultdict(list)

    def engine(path: Path, size: str, mode: str):
        e = rust_alns_py.RustALNSInterface()
        init = e.initialize_alns(problem_instance=str(path), seed=42, temperature=500 * 13500 / 650, theta=7.0, weight_update_interval=50,
                                 aggressive_search_factor=0.85, algorithm_mode=mode, kisialiou_improvement_sequence=None, max_iterations=300, fuel_price=13500.0)
        return e, init["total_cost"]

    def record(label: str, name: str, key: str, path: Path, e, init_cost: float):
        out = tmp / f"{name}_{label}.json"
        e.export_solution(str(out))
        cost = json.loads(out.read_text())["cost"]
        fz = frozen.get((name, key))
        exact = fz is not None and fz[2] == 300 and abs(init_cost - fz[0]) < 1e-3 and abs(cost - fz[1]) < 1e-3
        results[label].append((exact,) + check_schedule(path, out))

    initial_bad = 0
    for size, path in cases:
        name, bucket = path.name, "small" if size == "small" else "large"
        for label, mode, key in (("ALNS", "baseline", "baseline"), ("ALNS-FI", "kisialiou", "kisialiou")):
            e, init_cost = engine(path, size, mode)
            e.restrict_operators([f"{k}_kisialiou_{bucket}_v1" for k in POOL_D], POOL_R)
            e.export_solution(str(tmp / "initial.json"))
            initial_bad += check_schedule(path, tmp / "initial.json")[1] > 0
            for it in range(300):
                e.execute_iteration(iteration=it, mode="weighted")
            record(label, name, key, path, e, init_cost)
    for path in map(Path, small):
        logs = glob.glob(str(REPO / "logs" / "exp12t__g1__gain_time_v1__small__s42__sh*" / f"operator_usage_rl_improvement_mvp__small__{path.name}__seed42.csv"))
        if not logs:
            continue
        log = pd.read_csv(logs[0], usecols=["restart_id", "iteration", "operator_type", "operator_name"], low_memory=False)
        log = log[(log.restart_id == 0) & log.operator_type.isin(["destroy", "repair", "improvement"])]
        ops = log.pivot_table(index="iteration", columns="operator_type", values="operator_name", aggfunc="first").sort_index()
        e, init_cost = engine(path, "small", "baseline")
        info = e.get_operator_info()
        for it, row in ops.iterrows():
            e.execute_iteration(iteration=int(it) - 1, destroy_operator_idx=info["destroy_operators"].index(row.destroy),
                                repair_operator_idx=info["repair_operators"].index(row.repair),
                                improvement_operator_idx=info["improvement_operators"].index(row.improvement), mode="explicit")
        record("RL-enhanced (replayed)", path.name, "rl_improvement_mvp", path, e, init_cost)

    lines = ["# Departure spread on the actual voyage days: frozen engine, restart 0, seed 42", "",
             f"Initial schedules violating the spread: {initial_bad} of {2 * len(cases)}.", "",
             "| method | runs | final schedules violating | exact reproductions of the frozen restart | of these violating | installations violating (spread >= 1) | incomplete |",
             "|---|---|---|---|---|---|---|"]
    for label, rows in results.items():
        lines.append(f"| {label} | {len(rows)} | {sum(r[2] > 0 for r in rows)} | {sum(r[0] for r in rows)} | {sum(r[0] and r[2] > 0 for r in rows)} | "
                     f"{sum(r[2] for r in rows)} of {sum(r[3] for r in rows)} | {sum(not r[1] for r in rows)} |")
    out = REPO / "output" / "exp12_analysis" / "triple" / "departure_spread_check.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
