#!/usr/bin/env python3
"""What the 13 frozen triple policies actually react to (written 2026-11-26). Read-only: policy files and evaluation logs; no engine needed.

The state (features_improvement_v3) feeds the current, best and initial cost in NOK (about 1e6-1e7) into a tanh network without observation
normalisation. Three checks:
  1. saturation: share of first-layer units with |tanh| > 0.999 over synthetic states drawn from realistic ranges of all 45 features;
  2. which features matter: mean total-variation (TV) change of the action probabilities when features are resampled, keeping fixed only
     (a) the 3 raw costs, (b) costs + temperature;
  3. states actually visited in the logged evaluation (first 10 log files per policy, restarts 0-4), reconstructed from the logged costs,
     temperature, iteration and stagnation (all other features set to 0): agreement of the predicted with the played action frequencies
     (this validates the reconstruction), TV distance of each state's probabilities from the policy's average, and TV between the first 10
     and the last 100 iterations of a restart.

    python scripts/analyze_state_dependence.py [--out output/exp12_analysis/triple/state_dependence.md]
"""
from __future__ import annotations

import argparse
import glob
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
SEEDS = {"small": range(42, 47), "medium": range(42, 47), "large": range(42, 45)}
START_COST = {"small": (4e6, 1.2e7), "medium": (7e6, 1.8e7), "large": (1.1e7, 3.0e7)}
T0 = 10384.6
DESTROY = ["shaw_removal", "random_visit_removal", "worst_visit_removal"]                       # order of the action index (d*16 + r*4 + i)
REPAIR = ["deep_greedy", "k_regret_2", "k_regret_3", "first_fit"]
IMPROVE = ["voyage_number_reduction", "fleet_and_cost", "deep_relocation", "deep_swap"]


def load(size: str, seed: int) -> dict:
    path = REPO / "output" / f"exp12t__g1__gain_time_v1__{size}__s{seed}__train" / "model" / "ppo_rl_improvement_mvp.zip"
    with zipfile.ZipFile(path) as z:
        return torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu")


def forward(w: dict, x: torch.Tensor):
    h1 = torch.tanh(x @ w["mlp_extractor.policy_net.0.weight"].T + w["mlp_extractor.policy_net.0.bias"])
    h2 = torch.tanh(h1 @ w["mlp_extractor.policy_net.2.weight"].T + w["mlp_extractor.policy_net.2.bias"])
    return h1, torch.softmax(h2 @ w["action_net.weight"].T + w["action_net.bias"], dim=1)


def synthetic(rng: np.random.Generator, size: str, n: int) -> torch.Tensor:
    """All 45 features drawn from realistic ranges, in the encoder's order (rl/modules/state.py)."""
    init = rng.uniform(*START_COST[size], n)
    best = init * rng.uniform(0.55, 1.0, n)
    cur = best * rng.uniform(1.0, 1.25, n)
    it = rng.integers(0, 301, n)
    cols = [cur, best, init, cur / init, best / init, (init - best) / init, rng.uniform(10, T0, n), rng.integers(0, 300, n), it, it / 300,
            rng.integers(4, 80, n), rng.integers(0, 6, n), rng.integers(2, 19, n), rng.uniform(.3, 1, n), np.ones(n), np.ones(n)]
    cols += [rng.uniform(0, 1, n) for _ in range(6)] + [rng.uniform(-1, 1, n) for _ in range(3)] + [rng.uniform(.2, 1, n) for _ in range(5)]
    cols += [np.ones(n), rng.integers(0, 4, n) / 3, rng.integers(0, 5, n) / 10, rng.uniform(0, 1, n), rng.uniform(-0.05, 0.1, n)]
    cols += [rng.uniform(0.02, 0.6, n) for _ in range(6)]
    kind = rng.integers(0, 3, n)
    cols += [(kind < 2).astype(float)] + [(kind == k).astype(float) for k in range(3)]
    assert len(cols) == 45
    return torch.from_numpy(np.stack(cols, axis=1).astype(np.float32))


def visited(size: str, seed: int):
    """States and played actions from the evaluation logs of the policy's own run."""
    files = sorted(glob.glob(str(REPO / "logs" / f"exp12t__g1__gain_time_v1__{size}__s{seed}__sh*" / "operator_usage_rl_improvement_mvp__*.csv")))[:10]
    states, actions, iterations = [], [], []
    index = lambda name, group: next(k for k, p in enumerate(group) if name.startswith(p))
    for f in files:
        d = pd.read_csv(f, usecols=["restart_id", "iteration", "operator_type", "operator_name", "cost_current", "cost_best", "temperature",
                                    "iterations_since_last_best"], low_memory=False)
        d = d[d.restart_id < 5]
        steps = d.drop_duplicates(["restart_id", "iteration"], keep="last").set_index(["restart_id", "iteration"]).sort_index()
        ops = d[d.operator_type.isin(["destroy", "repair", "improvement"])].pivot_table(
            index=["restart_id", "iteration"], columns="operator_type", values="operator_name", aggfunc="first").dropna()
        for rid, g in steps.groupby(level=0):
            g = g.droplevel(0)
            o = ops.loc[rid]
            it = o.index.values
            prev = g.loc[it - 1]                      # the observation of decision i is built from the result of iteration i - 1
            cur, best, init = prev.cost_current.values, prev.cost_best.values, g.cost_current.iloc[0]
            x = np.zeros((len(it), 45), dtype=np.float32)
            x[:, 0], x[:, 1], x[:, 2] = cur, best, init
            x[:, 3], x[:, 4], x[:, 5] = cur / init, best / init, (init - best) / init
            x[:, 6] = np.where(it == 1, T0, prev.temperature.values)
            x[:, 7], x[:, 8], x[:, 9] = prev.iterations_since_last_best.values, it - 1, (it - 1) / 300
            states.append(np.nan_to_num(x))
            iterations.append(it)
            actions.append(np.array([index(a, DESTROY) * 16 + index(b, REPAIR) * 4 + index(c, IMPROVE) for a, b, c in zip(o.destroy, o.repair, o.improvement)]))
    return torch.from_numpy(np.vstack(states)), np.concatenate(actions), np.concatenate(iterations)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO / "output" / "exp12_analysis" / "triple" / "state_dependence.md")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    rng = np.random.default_rng(20261126)
    synth = {size: (synthetic(rng, size, 20000), synthetic(rng, size, 20000)) for size in SEEDS}
    lines = ["# What the frozen triple policies react to", "",
             "TV = total-variation distance between action-probability vectors (0 = identical, 1 = disjoint). Method: scripts/analyze_state_dependence.py.", "",
             "| size | seed | saturated first-layer units | TV change, all but 3 raw costs resampled | TV change, all but costs + temperature resampled "
             "| predicted vs played frequencies (TV) | visited states: TV from policy average, mean | 95th percentile | first 10 vs last 100 iterations (TV) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for size, seeds in SEEDS.items():
        a, b = synth[size]
        for seed in seeds:
            w = load(size, seed)
            h1, pa = forward(w, a)
            change = []
            for keep in ([0, 1, 2], [0, 1, 2, 6]):
                mix = b.clone()
                mix[:, keep] = a[:, keep]
                change.append(float((0.5 * (forward(w, mix)[1] - pa).abs().sum(1)).mean()))
            x, played, it = visited(size, seed)
            p = forward(w, x)[1].numpy()
            avg = p.mean(0)
            tv = 0.5 * np.abs(p - avg).sum(1)
            match = 0.5 * np.abs(avg - np.bincount(played, minlength=48) / len(played)).sum()
            early_late = 0.5 * np.abs(p[it <= 10].mean(0) - p[it > 200].mean(0)).sum()
            lines.append(f"| {size} | {seed} | {float((h1.abs() > 0.999).float().mean()):.3f} | {change[0]:.4f} | {change[1]:.4f} | {match:.3f} | {tv.mean():.3f} | "
                         f"{np.percentile(tv, 95):.3f} | {early_late:.3f} |")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
