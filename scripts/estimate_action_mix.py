#!/usr/bin/env python3
"""A trained policy's average action mix on TRAINING instances, for the fixed-mix control (--policy mix).

Runs one restart on each of --episodes training instances (drawn with --seed) with sampled actions and averages the
policy's action probabilities over all states visited. The control then samples every action from this single
distribution, whatever the state, so the comparison with the policy itself measures what conditioning on the state adds.

    PSVPP_PROCESSED_ROOT=data/exp13/processed/alns python scripts/estimate_action_mix.py \
        --model output/<train run>/model/ppo_rl_improvement_mvp.zip --size small --out <model dir>/action_mix.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from rl.rl_alns_environment import ALNSEnvironment  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--size", choices=("small", "medium", "large"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-iterations", type=int, default=300)
    parser.add_argument("--action-module", default="op_triple_v2")
    parser.add_argument("--state-module", default="features_v4")
    parser.add_argument("--reward-module", default="gain_time_v1")
    args = parser.parse_args()
    torch.set_num_threads(1)

    root = Path(os.environ.get("PSVPP_PROCESSED_ROOT", REPO / "data" / "exp13" / "processed" / "alns"))
    instances = sorted(p for p in (root / args.size / "train").iterdir() if p.is_dir())
    if not instances:
        raise SystemExit(f"no training instances in {root / args.size / 'train'}")
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(len(instances), size=min(args.episodes, len(instances)), replace=False)

    torch.manual_seed(args.seed)
    model = PPO.load(str(args.model), device="cpu")
    total = None
    states = 0
    for k, index in enumerate(sorted(chosen)):
        env = ALNSEnvironment(
            problem_instance=str(instances[index]),
            max_iterations=args.max_iterations,
            seed=args.seed + 1009 * k,
            problem_instance_paths=[str(instances[index])],
            action_module=args.action_module,
            state_module=args.state_module,
            reward_module=args.reward_module,
            algorithm_mode="baseline",
            size_bucket="small" if args.size == "small" else "large",
            enable_operator_logging=False,
        )
        obs, _ = env.reset(seed=args.seed + 1009 * k, options={"problem_path": str(instances[index])})
        done = False
        while not done:
            with torch.no_grad():
                tensor, _ = model.policy.obs_to_tensor(obs)
                probabilities = model.policy.get_distribution(tensor).distribution.probs[0].numpy().astype(float)
            total = probabilities if total is None else total + probabilities
            states += 1
            action, _ = model.predict(obs, deterministic=False)
            obs, _, terminated, truncated, _ = env.step(int(action))
            done = terminated or truncated
        env.close()

    mix = total / states
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "probabilities": (mix / mix.sum()).tolist(),
        "model": str(args.model), "size": args.size, "episodes": int(len(chosen)), "states": states, "seed": args.seed,
        "instances": [instances[i].name for i in sorted(chosen)], "created_at": datetime.now().isoformat(),
    }, indent=2))
    top = np.argsort(mix)[::-1][:3]
    print(f"{states} states; top actions {[(int(a), round(float(mix[a]), 3)) for a in top]} -> {args.out}")


if __name__ == "__main__":
    main()
