#!/usr/bin/env python3
"""What did a vessel removal earn under the frozen reward?  See docs/PAPER1_FROZEN_EXPERIMENT.md, section 11.

Replays restart 0 of the frozen seed-42 RL policy on every test instance from the logged actions and records the gain term
(20 x reduction of the restart's best cost / initial cost) of every new best, split by whether it uses fewer vessels.
Only exact reproductions of the frozen restart (initial and best cost) enter the summary. Takes about 5 minutes.
Needs the engine built from the current source (see scripts/check_departure_spread.py for how). Run from the repository root:

    python scripts/checks/vessel_reward_check.py <folder holding rust_alns_py...so> <events.csv to write>
"""
import glob, sys, time
sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd, rust_alns_py
rows, other, runs = [], [], []
for size in ("small", "medium", "large"):
    frozen = pd.concat(pd.read_csv(f) for f in glob.glob(f"output/exp12t*__g1__gain_time_v1__{size}__s42/restart_results.csv"))
    frozen = frozen[(frozen["mode"] == "rl_improvement_mvp") & (frozen.restart_id == 0)].set_index("dataset")
    for name, fz in sorted(frozen.iterrows()):
        logs = glob.glob(f"logs/exp12t*__g1__gain_time_v1__{size}__s42__sh*/operator_usage_rl_improvement_mvp__{size}__{name}__seed42.csv")
        assert len(logs) == 1, (name, logs)
        d = pd.read_csv(logs[0], usecols=["restart_id", "iteration", "operator_type", "operator_name"], low_memory=False)
        d = d[(d.restart_id == 0) & d.operator_type.isin(["destroy", "repair", "improvement"])]
        ops = d.pivot_table(index="iteration", columns="operator_type", values="operator_name", aggfunc="first").sort_index()
        e = rust_alns_py.RustALNSInterface()
        init = e.initialize_alns(problem_instance=f"data/exp12/processed/alns/{size}/test/{name}", seed=42, temperature=500 * 13500 / 650, theta=7.0,
                                 weight_update_interval=50, aggressive_search_factor=0.85, algorithm_mode="baseline", kisialiou_improvement_sequence=None,
                                 max_iterations=300, fuel_price=13500.0)
        info = e.get_operator_info()
        c0 = best = init["total_cost"]
        fleet = init["num_vessels_used"]
        mine = []
        for it, r in ops.iterrows():
            res = e.execute_iteration(iteration=int(it) - 1, destroy_operator_idx=info["destroy_operators"].index(r.destroy),
                                      repair_operator_idx=info["repair_operators"].index(r.repair),
                                      improvement_operator_idx=info["improvement_operators"].index(r.improvement), mode="explicit")
            if res["best_cost"] < best - 1e-6:
                gain = 20 * (best - res["best_cost"]) / c0
                now = res["solution_metrics"]["num_vessels_used"]
                mine.append((size, name, int(it), fleet - now, gain, best - res["best_cost"]))
                best, fleet = res["best_cost"], now
        exact = len(ops) == 300 and abs(c0 - fz.initial_cost) < 1e-3 and abs(best - fz.best_cost) < 1e-3
        runs.append((size, name, exact))
        rows += [m + (exact,) for m in mine]
    print(size, "done", time.strftime("%H:%M:%S"), flush=True)
d = pd.DataFrame(rows, columns=["size", "dataset", "iteration", "vessels_removed", "gain_term", "saving_nok", "exact"])
d.to_csv(sys.argv[2], index=False)
r = pd.DataFrame(runs, columns=["size", "dataset", "exact"])
for size in ("small", "medium", "large"):
    x = d[(d["size"] == size) & d.exact]
    v, o = x[x.vessels_removed >= 1], x[x.vessels_removed == 0]
    one = v[v.vessels_removed == 1]
    print(f"{size:6} exact replays {int(r[r['size']==size].exact.sum())}/{int((r['size']==size).sum())} | steps removing a vessel {len(v)} (exactly one: {len(one)}): "
          f"gain term median {one.gain_term.median():.2f}, 10-90% {one.gain_term.quantile(.1):.2f}-{one.gain_term.quantile(.9):.2f}, below 2: {(one.gain_term < 2).mean():.2f}, "
          f"saving NOK median {one.saving_nok.median():,.0f} | other new bests {len(o)}: gain term median {o.gain_term.median():.3f}, 90% {o.gain_term.quantile(.9):.3f}, "
          f"| steps where the fleet grew: {(x.vessels_removed < 0).sum()}")
