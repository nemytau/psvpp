#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import platform
import shlex
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from stable_baselines3 import PPO

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.dataset_manager import GeneratedDatasetManager
from rl.rl_alns_environment import ALNSEnvironment
from rl.train_alns_rl import train_ppo_agent
from rl import cost_model
from rl import episode_runner as _episode_runner
from rl.episode_runner import (
    EpisodeSummary,
    log_restart,
    _restart_seed,
    _time_to_best,
    _time_to_best_search,
    _budget_reached,
    _episode_time_to_best,
    _episode_time_to_best_search,
    _episode_vessel_stats,
    _episode_structure_stats,
    _cache_key,
    _episode_summary_to_cache,
    _episode_summary_from_cache,
    run_baseline_episode,
    run_kisialiou_episode,
    run_policy_and_baseline_episodes,
)

# Canonical shared location for the baseline/Kisialiou cache: one file, reused across every
# RL experiment/model comparison, so baseline and Kisialiou are computed once (via
# --baseline-kisialiou-only) rather than re-run per experiment. Cache keys already encode
# dataset filename + eval seed (see _cache_key), and dataset filenames are unique across
# sizes, so a single shared file safely covers small/medium/large together.
DEFAULT_BASELINE_KISIALIOU_CACHE_RELPATH = "runs/baseline_kisialiou_cache/cache.json"


def parse_size_list(size_arg: str) -> List[str]:
    sizes = [item.strip().lower() for item in str(size_arg).split(",") if item.strip()]
    deduped: List[str] = []
    seen = set()
    for size in sizes:
        if size not in seen:
            deduped.append(size)
            seen.add(size)
    return deduped


def infer_dataset_size_label(dataset_path: str) -> str:
    path = Path(dataset_path)
    try:
        return path.parent.parent.name or "unknown"
    except Exception:
        return "unknown"


def _build_exact_command() -> str:
    return " ".join([shlex.quote(sys.executable), *[shlex.quote(token) for token in sys.argv]])


def _write_command_file(out_dir: Path, command: str) -> None:
    (out_dir / "run_command.txt").write_text(command + "\n", encoding="utf-8")


def _collect_training_operator_usage(log_dir: Path) -> Dict[str, Any]:
    usage_dir = log_dir / "operator_usage"
    csv_paths = sorted(usage_dir.glob("operator_usage_train_*.csv"))
    if not csv_paths:
        csv_paths = sorted(log_dir.glob("operator_usage_train_*.csv"))

    operator_name_counts: Counter[str] = Counter()
    operator_type_counts: Counter[str] = Counter()
    source_files: List[str] = []

    for csv_path in csv_paths:
        source_files.append(str(csv_path))
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                operator_name = str(row.get("operator_name") or "")
                operator_type = str(row.get("operator_type") or "")
                if operator_name:
                    operator_name_counts[operator_name] += 1
                if operator_type:
                    operator_type_counts[operator_type] += 1

    return {
        "source_files": source_files,
        "operator_name_counts": dict(sorted(operator_name_counts.items())),
        "operator_type_counts": dict(sorted(operator_type_counts.items())),
        "unique_operator_names": sorted(operator_name_counts),
        "unique_operator_types": sorted(operator_type_counts),
        "total_operator_events": int(sum(operator_name_counts.values())),
    }


def _collect_action_space_trace(*, train_env: ALNSEnvironment) -> Dict[str, Any]:
    # NOTE: reads from action_impl (the actual restricted operator set the
    # action space uses), not train_env (the full unrestricted engine
    # catalog) -- these differ for every action module except the
    # deliberately-unrestricted adaptive_weighted_full_v1. Falling back to
    # train_env here previously made this trace misleadingly report e.g. 36
    # destroy operators for op_pair_v1, which only ever uses 3.
    action_impl = train_env.action_impl

    def _pick(attr: str) -> list:
        impl_value = getattr(action_impl, attr, None)
        if impl_value is not None:
            return list(impl_value)
        return list(getattr(train_env, attr, []))

    destroy_operators = _pick("destroy_operators")
    repair_operators = _pick("repair_operators")
    improvement_operators = _pick("improvement_operators")
    action_space: Dict[str, Any] = {
        "module": getattr(train_env, "action_module_name", None),
        "version": getattr(action_impl, "version", None),
        "space_n": int(action_impl.n()),
        "num_destroy": len(destroy_operators),
        "num_repair": len(repair_operators),
        "num_improvement": len(improvement_operators),
        "destroy_operators": destroy_operators,
        "repair_operators": repair_operators,
        "improvement_operators": improvement_operators,
    }
    if hasattr(action_impl, "num_pairs"):
        action_space["num_pairs"] = int(action_impl.num_pairs())
    if hasattr(action_impl, "first_improvement_action"):
        action_space["first_improvement_action"] = action_impl.first_improvement_action()
    return action_space


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Traceable RL experiment runner for final model comparisons"
    )
    parser.add_argument("--size", default="small", help="Dataset size to run (default: small)")
    parser.add_argument(
        "--sizes",
        default=None,
        help="Comma-separated dataset sizes to include for joint train/eval (overrides --size)",
    )
    parser.add_argument("--datasets-per-size", type=int, default=5)
    parser.add_argument(
        "--dataset-start",
        type=int,
        default=0,
        help="Skip this many test datasets per size before taking --datasets-per-size (parallel chunks)",
    )
    parser.add_argument(
        "--dataset-indices",
        default=None,
        help=(
            "Comma-separated indices into the (name-sorted) test datasets of the run's size; "
            "overrides --dataset-start/--datasets-per-size. Used to split a test set into "
            "cost-balanced parallel shards."
        ),
    )
    parser.add_argument(
        "--operator-log-restarts",
        type=int,
        default=None,
        help=(
            "Write per-iteration operator-usage logs only for the first N restarts of every "
            "evaluation episode (default: all). Every restart still gets its summary row in "
            "restart_results.csv. A full large-instance evaluation under the search-CPU-time "
            "protocol would produce ~250 GB of per-iteration rows."
        ),
    )
    parser.add_argument("--train-timesteps", type=int, default=30000)
    parser.add_argument("--max-iterations", type=int, default=200)
    parser.add_argument(
        "--eval-runtime-mode",
        choices=("iterations", "match_kisialiou"),
        default="match_kisialiou",
        help="Evaluation stopping rule: fixed iterations or wall-time matched to Kisialiou per dataset/seed",
    )
    parser.add_argument(
        "--eval-max-iterations",
        type=int,
        default=None,
        help="Iteration cap used during evaluation (defaults to --max-iterations, or a larger cap in match_kisialiou mode)",
    )
    parser.add_argument(
        "--eval-restart-max-iterations",
        type=int,
        default=300,
        help="Maximum iterations per single restart during evaluation before moving to next restart",
    )
    parser.add_argument(
        "--progress-horizon",
        type=int,
        default=None,
        help=(
            "Denominator for the policy's progress/normalized_stagnation state features "
            "(rl/modules/state.py), shared identically between training and eval so the same "
            "raw iteration count means the same thing in both contexts -- training episodes "
            "(--max-iterations) and match_kisialiou eval restarts (--eval-restart-max-iterations) "
            "legitimately run to different lengths, but previously each env normalized against "
            "its own max_iterations, corrupting the feature across that mismatch (see "
            "docs/PAPER1_ACTION_SPACE_PLAN.md section 10). Defaults to "
            "--eval-restart-max-iterations."
        ),
    )
    parser.add_argument(
        "--eval-runtime-reference-restarts",
        type=int,
        default=5,
        help="In match_kisialiou mode, number of Kisialiou restarts used to define runtime reference",
    )
    parser.add_argument(
        "--eval-fixed-restarts",
        type=int,
        default=None,
        help="If set, run exactly this many restarts per dataset/seed for all evaluation modes",
    )
    parser.add_argument(
        "--eval-runtime-budget-seconds",
        type=float,
        default=None,
        help=(
            "In match_kisialiou mode, cap the Kisialiou reference run's own wall time at this "
            "many seconds (in addition to --eval-runtime-reference-restarts), so a slow "
            "operator mix (e.g. large instances) can't silently blow up total eval time. "
            "Baseline/RL still match whatever wall time Kisialiou actually took, so this stays "
            "a genuine wall-time comparison -- it just bounds the reference measurement itself. "
            "Default (None) preserves the old unbounded-reference behavior."
        ),
    )
    parser.add_argument("--eval-seeds", default="42,43,44,45,46")
    parser.add_argument(
        "--baseline-kisialiou-cache",
        default=None,
        help=(
            "Path to a baseline_kisialiou_cache.json (produced by --baseline-kisialiou-only, or "
            "automatically written to <out_dir>/baseline_kisialiou_cache.json by any prior "
            "--run-eval invocation). Defaults to the canonical shared path "
            f"'{DEFAULT_BASELINE_KISIALIOU_CACHE_RELPATH}' under the repo root when unset. Baseline "
            "and Kisialiou eval episodes are loaded from this file instead of recomputed -- only "
            "the RL model's episodes run fresh, by default (see --recompute-baseline-kisialiou). "
            "Cached entries are keyed by dataset filename + eval seed, so the cache is reusable "
            "across different RL models/experiments as long as --eval-seeds and the test set are "
            "unchanged."
        ),
    )
    parser.add_argument(
        "--recompute-baseline-kisialiou",
        action="store_true",
        help=(
            "Opt out of cache-only comparison: recompute any baseline/Kisialiou episode missing "
            "from the cache instead of raising an error, and write the merged result back to the "
            "cache file (in addition to <out_dir>/baseline_kisialiou_cache.json). Without this "
            "flag (the default), a cache miss is a hard error -- baseline/Kisialiou must be "
            "generated once via --baseline-kisialiou-only and never silently re-run per RL "
            "experiment, so results stay directly comparable and the two code paths that run a "
            "Kisialiou episode can't drift apart again (see docs/PAPER1_ACTION_SPACE_PLAN.md)."
        ),
    )
    parser.add_argument(
        "--baseline-kisialiou-only",
        action="store_true",
        help=(
            "Run ONLY the baseline+Kisialiou benchmark loop across the resolved test datasets x "
            "--eval-seeds (no PPO training, no model loading, no RL episodes) and write/update the "
            "baseline/Kisialiou cache at --baseline-kisialiou-cache (or the canonical default path). "
            "This is the intended 'run it once' entry point -- run this after growing the test set "
            "or changing --eval-seeds, then every subsequent RL experiment's --run-eval reads from "
            "the resulting cache instead of recomputing baseline/Kisialiou for itself."
        ),
    )
    parser.add_argument(
        "--action-module",
        default="op_pair_v1",
        help="Action space registry key for train/eval environments",
    )
    parser.add_argument(
        "--baseline-action-module",
        default="adaptive_weighted_v1",
        help="Baseline action space key (default: adaptive_weighted_v1 = adaptive weighted ALNS)",
    )
    parser.add_argument(
        "--state-module",
        default="features_improvement_v1",
        help="State encoder registry key for train/eval environments",
    )
    parser.add_argument(
        "--reward-module",
        default="delta_cost_v4",
        help="Reward function registry key for train/eval environments",
    )
    parser.add_argument(
        "--baseline-state-module",
        default="features_v3",
        help="Baseline state encoder key (independent from RL policy state module)",
    )
    parser.add_argument(
        "--chain-max-consecutive-improvements",
        type=int,
        default=3,
        help="For improvement_chain_v1, force a backbone step after this many consecutive improvement-only actions",
    )
    parser.add_argument(
        "--anti-repeat-penalty",
        type=float,
        default=0.0,
        help="Reward penalty applied when the same improvement operator is repeated without finding a new best",
    )
    parser.add_argument(
        "--ent-coef",
        type=float,
        default=None,
        help=(
            "PPO entropy-bonus coefficient (SB3 default: 0.0, no exploration bonus). "
            "Operator-usage analysis found policy entropy collapsing to near-zero early "
            "in training regardless of action space, causing the policy to commit to one "
            "action per restart and never reconsider it. A small positive value (e.g. "
            "0.01) keeps exploration alive longer during training. Default (None) "
            "preserves SB3's own default."
        ),
    )
    parser.add_argument(
        "--sample-actions",
        action="store_true",
        help=(
            "Evaluate the RL policy with SAMPLED actions as its main result (mode rl_improvement_mvp). The state holds the previous "
            "improvement and reward, so a greedy (argmax) policy repeats whatever it picks at the first step of a restart (Experiment 12 "
            "validation, 2026-11-12: swap-only play for most models); sampling evaluates the distribution the policy was trained as."
        ),
    )
    parser.add_argument(
        "--stochastic-check",
        action="store_true",
        help="Also evaluate RL policy with stochastic action sampling (deterministic=False)",
    )
    parser.add_argument("--run-tag", default="exp1_id1_op_pair_v1_features_improvement_v1_delta_cost_v4_train_only")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--force-overwrite",
        action="store_true",
        help="Allow overwriting an existing output/log folder if it already exists",
    )
    parser.add_argument(
        "--run-eval",
        action="store_true",
        help="Also run evaluation episodes after training",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip PPO training and load an existing model for evaluation-only runs",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Path to existing PPO zip model (required with --skip-training)",
    )
    parser.add_argument(
        "--policy",
        choices=("ppo", "random", "fixed", "mix"),
        default="ppo",
        help=(
            "Non-learned control policies evaluated through the exact same RL eval loop: "
            "'random' samples a uniform action each step, 'fixed' always plays --fixed-action, 'mix' samples every step "
            "from the state-independent probabilities in --mix-path (a trained policy's average mix). "
            "All skip training and need no --model-path."
        ),
    )
    parser.add_argument("--mix-path", default=None, help="JSON with the action probabilities of --policy mix")
    parser.add_argument(
        "--fixed-action",
        type=int,
        default=None,
        help="Action index played every step when --policy fixed",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Eval results are checkpointed after every dataset/seed (partial_rows.jsonl, "
            "partial_restart_rows.jsonl, progress.json in the output dir). With --resume, "
            "dataset/seed pairs already in partial_rows.jsonl are skipped instead of re-run."
        ),
    )
    parser.add_argument(
        "--skip-cache-copy",
        action="store_true",
        help="Do not write a copy of the full baseline/Kisialiou cache into the output dir",
    )
    return parser.parse_args()


class _ControlPolicy:
    """Stand-in for a PPO model exposing only `predict`, for random / fixed / fixed-mix control policies."""

    def __init__(self, kind: str, n_actions: int, fixed_action: Optional[int], seed: int, mix_path: Optional[str] = None) -> None:
        self.kind = kind
        self.n_actions = int(n_actions)
        self.fixed_action = fixed_action
        self._rng = np.random.default_rng(seed)
        if kind == "fixed" and (fixed_action is None or not 0 <= fixed_action < self.n_actions):
            raise RuntimeError(f"--fixed-action must be in [0, {self.n_actions}) for --policy fixed")
        self.probabilities = None
        if kind == "mix":
            if not mix_path:
                raise RuntimeError("--policy mix needs --mix-path (scripts/estimate_action_mix.py)")
            probabilities = np.asarray(json.loads(Path(mix_path).read_text())["probabilities"], dtype=float)
            if probabilities.shape != (self.n_actions,) or abs(probabilities.sum() - 1.0) > 1e-6:
                raise RuntimeError(f"{mix_path}: expected {self.n_actions} probabilities summing to 1")
            self.probabilities = probabilities / probabilities.sum()

    def predict(self, obs, deterministic: bool = True):
        if self.kind == "fixed":
            return np.array(self.fixed_action), None
        if self.kind == "mix":
            return np.array(int(self._rng.choice(self.n_actions, p=self.probabilities))), None
        return np.array(int(self._rng.integers(self.n_actions))), None


def parse_seed_list(raw: str) -> List[int]:
    seeds: List[int] = []
    for item in str(raw).split(","):
        val = item.strip()
        if not val:
            continue
        seeds.append(int(val))
    if not seeds:
        raise ValueError("At least one eval seed must be provided")
    return seeds


def run_policy_episode(
    *,
    model: PPO,
    dataset_path: str,
    seed: int,
    max_iterations: int,
    log_dir: Path,
    mode_label: str,
    size_label: str,
    action_module: str,
    state_module: str,
    reward_module: str,
    restart_max_iterations: int,
    chain_max_consecutive_improvements: Optional[int] = None,
    anti_repeat_penalty: float = 0.0,
    policy_deterministic: bool = True,
    target_runtime_seconds: Optional[float] = None,
    restart_limit: Optional[int] = None,
    progress_horizon: Optional[int] = None,
    collect_snapshots: bool = True,
    decision_cost_seconds: float = 0.0,
) -> tuple[EpisodeSummary, List[object], List[Dict[str, object]]]:
    restart_cap = max(1, min(int(restart_max_iterations), int(max_iterations)))
    effective_restart_limit = max(1, int(restart_limit)) if restart_limit is not None else int(max_iterations)
    solver_elapsed_ms_total = 0.0
    total_solver_runtime_seconds = 0.0
    total_wall_runtime_seconds = 0.0
    total_search_seconds = 0.0
    initial_cost: Optional[float] = None
    best_candidates: List[float] = []
    restart_snapshots: List[object] = []
    restart_records: List[Dict[str, object]] = []
    restart_idx = 0

    while restart_idx < effective_restart_limit:
        if restart_idx > 0 and _budget_reached(total_search_seconds, target_runtime_seconds):
            break

        restart_seed = _restart_seed(seed, restart_idx)
        restart_wall_start = time.perf_counter()

        env = ALNSEnvironment(
            problem_instance=dataset_path,
            max_iterations=restart_cap,
            progress_horizon=progress_horizon,
            seed=restart_seed,
            problem_instance_paths=[dataset_path],
            problem_sampling_strategy="round_robin",
            enable_operator_logging=log_restart(restart_idx),
            operator_logging_mode="reinforcement_learning",
            operator_logging_mode_label=mode_label,
            operator_logging_size=size_label,
            operator_logging_dataset_name=f"{Path(dataset_path).name}__seed{seed}",
            operator_logging_restart_id=restart_idx,
            operator_logging_stable_filename=True,
            operator_logging_dir=str(log_dir),
            action_module=action_module,
            state_module=state_module,
            reward_module=reward_module,
            chain_max_consecutive_improvements=chain_max_consecutive_improvements,
            anti_repeat_penalty=anti_repeat_penalty,
            algorithm_mode="baseline",
            size_bucket="small" if size_label == "small" else "large",
        )

        obs, _ = env.reset(seed=restart_seed, options={"problem_path": dataset_path})
        env.decision_charge_ns_per_iteration = int(round(decision_cost_seconds * 1e9))
        # Snapshotting clones the whole engine state per restart; skip it when the caller
        # (e.g. a cached-baseline dataset, or the stochastic-check sanity run) has no use
        # for matched-restart snapshots -- on large instances this is the main memory cost
        # of this loop, and collecting up to `effective_restart_limit` of them for nothing
        # is what OOM-killed the 2026-09-06 large-size eval run.
        if collect_snapshots:
            restart_snapshots.append(env.get_initial_snapshot())

        done = False
        truncated = False
        steps = 0
        restart_elapsed_ms = 0.0
        # Compact record of how the policy used its actions in this restart (does it switch
        # operators, or commit to one?) -- far cheaper to analyse than the per-iteration
        # operator-usage CSVs.
        action_counts: Counter = Counter()
        action_switches = 0
        previous_action: Optional[int] = None
        while not done and not truncated and steps < restart_cap:
            action_raw, _ = model.predict(obs, deterministic=policy_deterministic)
            action = int(action_raw.item()) if hasattr(action_raw, "item") else int(action_raw)
            action_counts[action] += 1
            if previous_action is not None and action != previous_action:
                action_switches += 1
            previous_action = action
            obs, _, done, truncated, info = env.step(action)
            step_info = info.get("step_info", {}) if isinstance(info, dict) else {}
            step_ms = float(step_info.get("operator_elapsed_ms", step_info.get("elapsed_ms", 0.0)) or 0.0)
            restart_elapsed_ms += step_ms
            solver_elapsed_ms_total += step_ms
            steps += 1
            if _budget_reached(
                total_search_seconds + env.search_cpu_seconds + steps * decision_cost_seconds,
                target_runtime_seconds,
            ):
                break

        stats = env.get_episode_statistics()
        engine_search_seconds = env.search_cpu_seconds
        decision_charge_seconds = steps * decision_cost_seconds
        restart_search_seconds = engine_search_seconds + decision_charge_seconds
        env.close()

        restart_initial = float(stats.get("initial_cost") or 0.0)
        restart_best = float(stats.get("best_cost") or restart_initial)
        restart_initial_vessels = stats.get("initial_num_vessels_used")
        restart_best_vessels = stats.get("best_num_vessels_used")
        restart_initial_voyages = stats.get("initial_num_voyages")
        restart_best_voyages = stats.get("best_num_voyages")
        restart_initial_load_util = stats.get("initial_avg_vessel_load_utilization")
        restart_best_load_util = stats.get("best_avg_vessel_load_utilization")
        if initial_cost is None:
            initial_cost = restart_initial
        best_candidates.append(restart_best)

        elapsed_seq = stats.get("elapsed_seconds") or []
        restart_solver_runtime = float(elapsed_seq[-1]) if elapsed_seq else (restart_elapsed_ms / 1000.0)
        restart_wall_runtime = time.perf_counter() - restart_wall_start
        total_solver_runtime_seconds += restart_solver_runtime
        total_wall_runtime_seconds += restart_wall_runtime
        total_search_seconds += restart_search_seconds
        ttb_solver, ttb_iters = _time_to_best(stats)
        restart_records.append(
            {
                "restart_id": restart_idx,
                "seed": seed,
                "restart_seed": restart_seed,
                "solver_runtime_seconds": restart_solver_runtime,
                "wall_runtime_seconds": restart_wall_runtime,
                "search_cpu_seconds": restart_search_seconds,
                "engine_search_cpu_seconds": engine_search_seconds,
                "decision_charge_seconds": decision_charge_seconds,
                "time_to_best_search_seconds": (
                    _time_to_best_search(stats) + (ttb_iters + 1) * decision_cost_seconds
                    if stats.get("best_cost_history") else 0.0
                ),
                "time_to_best_solver_seconds": ttb_solver,
                "iterations_to_best": ttb_iters,
                "initial_cost": restart_initial,
                "best_cost": restart_best,
                "initial_num_vessels_used": restart_initial_vessels,
                "best_num_vessels_used": restart_best_vessels,
                "initial_num_voyages": restart_initial_voyages,
                "best_num_voyages": restart_best_voyages,
                "initial_avg_vessel_load_utilization": restart_initial_load_util,
                "best_avg_vessel_load_utilization": restart_best_load_util,
                "iterations": int(stats.get("total_iterations", steps)),
                "dataset_path": dataset_path,
                "mode_label": mode_label,
                "size_label": size_label,
                "algorithm_mode": "baseline",
                "policy_steps": steps,
                "distinct_actions": len(action_counts),
                "action_switches": action_switches,
                "action_hist": json.dumps(dict(action_counts)),
            }
        )

        restart_idx += 1
        if target_runtime_seconds is None:
            break

    if initial_cost is None:
        initial_cost = 0.0
    global_best = min(best_candidates) if best_candidates else 0.0

    return (
        EpisodeSummary(
            initial_cost=float(initial_cost),
            best_cost=float(global_best),
            solver_runtime_seconds=float(total_solver_runtime_seconds),
            wall_runtime_seconds=float(total_wall_runtime_seconds),
            search_cpu_seconds=float(total_search_seconds),
        ),
        restart_snapshots,
        restart_records,
    )


# RL's essential per-decision cost in an optimised (compiled) implementation, charged to RL's
# search time so it is budgeted like the comparison methods' own selection logic (which runs
# inside the engine and is already part of their search time). Forward pass of the PPO actor
# measured natively (arm64, compiled Rust, 2026-10-09, scripts/timing/mlp_decision_cost.rs),
# keyed by (observation dim, number of actions); state construction estimated at 2 us (0 for the
# constant no-state encoder). See docs/EXPERIMENTS.md, "Timing protocol and RL decision overhead".
NATIVE_FORWARD_US = {
    (45, 48): 4.64,   # features_improvement_v3 + op_triple_v2
    (64, 48): 4.95,   # features_v4 + op_triple_v2 (measured 2026-12-08; (45, 48) re-measured at 4.67)
    (45, 5): 3.59,    # improvement_chain_v2
    (45, 288): 9.84,  # op_triple_many_v1
    (1, 48): 3.15,    # features_null_v1
    (11, 48): 3.58,   # features_instance_v1
    (34, 48): 3.89,   # features_search_v1
    (15, 48): 3.79,   # features_solution_v1
    (60, 48): 5.03,   # features_all_v1
}
STATE_CONSTRUCTION_US = 2.0


def _decision_cost_seconds(model: Any, policy_kind: str, state_module: str) -> float:
    """Per-decision charge for a trained policy; 0 for the random / fixed control policies."""
    if policy_kind != "ppo":
        return 0.0
    import torch

    layers = [m for m in model.policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]
    layers.append(model.policy.action_net)
    obs_dim, n_actions = layers[0].in_features, layers[-1].out_features
    hidden = tuple(layer.out_features for layer in layers[:-1])
    forward = NATIVE_FORWARD_US.get((obs_dim, n_actions)) if hidden == (64, 64) else None
    if forward is None:
        # Linear fit to the measurements above: ~1.07 us + 0.345 ns per multiply-add.
        forward = 1.07 + 0.345e-3 * sum(layer.in_features * layer.out_features for layer in layers)
    state = 0.0 if state_module == "features_null_v1" else STATE_CONSTRUCTION_US
    return (forward + state) * 1e-6


def _kisialiou_search_budget(kisialiou_stats: EpisodeSummary) -> float:
    """Time budget for RL / baseline: the search CPU time Kisialiou needed on this dataset/seed."""
    if kisialiou_stats.search_cpu_seconds <= 0.0:
        raise RuntimeError(
            "Cached Kisialiou result has no search_cpu_seconds -- it predates search-CPU-time "
            "budgets (2026-10-09). Regenerate the baseline/Kisialiou cache with "
            "--baseline-kisialiou-only before evaluating against it."
        )
    return float(kisialiou_stats.search_cpu_seconds)


def _safe_git_output(repo: Path, args: List[str]) -> Optional[str]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo),
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()
    except Exception:
        return None


def _collect_git_metadata(repo: Path) -> Dict[str, Any]:
    commit = _safe_git_output(repo, ["rev-parse", "HEAD"])
    branch = _safe_git_output(repo, ["rev-parse", "--abbrev-ref", "HEAD"])
    status = _safe_git_output(repo, ["status", "--porcelain"])
    deployed = repo / "GIT_COMMIT"   # written by scripts/server/deploy.sh: the server has no .git
    if commit is None and deployed.exists():
        text = deployed.read_text()
        return {"commit": text.split()[1] if text.startswith("commit:") else None, "branch": None,
                "is_dirty": "uncommitted changes:\n  none" not in text, "status_porcelain": [], "deploy_record": text}
    return {
        "commit": commit,
        "branch": branch,
        "is_dirty": bool(status) if status is not None else None,
        "status_porcelain": status.splitlines() if status else [],
    }


def _collect_runtime_metadata() -> Dict[str, Any]:
    package_versions: Dict[str, Optional[str]] = {
        "numpy": getattr(np, "__version__", None),
    }
    try:
        import gymnasium as gymn

        package_versions["gymnasium"] = getattr(gymn, "__version__", None)
    except Exception:
        package_versions["gymnasium"] = None

    try:
        import stable_baselines3 as sb3

        package_versions["stable_baselines3"] = getattr(sb3, "__version__", None)
    except Exception:
        package_versions["stable_baselines3"] = None

    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "package_versions": package_versions,
    }


def _build_run_manifest(
    *,
    args: argparse.Namespace,
    repo: Path,
    run_id: str,
    out_dir: Path,
    log_dir: Path,
    eval_seeds: List[int],
    eval_iteration_cap: int,
    train_paths: List[str],
    test_paths: List[str],
    exact_command: str,
    action_space_trace: Dict[str, Any],
    training_operator_usage: Dict[str, Any],
    progress_horizon: int,
) -> Dict[str, Any]:
    train_env_kwargs = {
        "problem_sampling_strategy": "random",
        "action_module": args.action_module,
        "state_module": args.state_module,
        "reward_module": args.reward_module,
        "algorithm_mode": "baseline",
        "chain_max_consecutive_improvements": args.chain_max_consecutive_improvements,
        "anti_repeat_penalty": args.anti_repeat_penalty,
    }
    rl_eval_env_kwargs = {
        "action_module": args.action_module,
        "state_module": args.state_module,
        "reward_module": args.reward_module,
        "algorithm_mode": "baseline",
        "chain_max_consecutive_improvements": args.chain_max_consecutive_improvements,
        "anti_repeat_penalty": args.anti_repeat_penalty,
        "restart_max_iterations": args.eval_restart_max_iterations,
    }
    baseline_eval_env_kwargs = {
        "action_module": args.baseline_action_module,
        "state_module": args.baseline_state_module,
        "reward_module": args.reward_module,
        "algorithm_mode": "baseline",
        "force_baseline_improvement": False,
        "baseline_improvement_idx": None,
        "chain_max_consecutive_improvements": None,
        "anti_repeat_penalty": 0.0,
        "restart_max_iterations": args.eval_restart_max_iterations,
        "policy": "random_destroy_repair_pair_only_v1",
    }
    kisialiou_eval_env_kwargs = {
        "action_module": args.action_module,
        "state_module": args.state_module,
        "reward_module": args.reward_module,
        "algorithm_mode": "kisialiou",
        "chain_max_consecutive_improvements": args.chain_max_consecutive_improvements,
        "restart_max_iterations": args.eval_restart_max_iterations,
    }

    return {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(),
        "command": exact_command,
        "repo_root": str(repo),
        "output_dir": str(out_dir),
        "log_dir": str(log_dir),
        "cli_args": vars(args),
        "experiment_label": {
            "action_module": args.action_module,
            "state_module": args.state_module,
            "reward_module": args.reward_module,
            "tag": args.run_tag,
        },
        "resolved": {
            "skip_training": bool(args.skip_training),
            "model_path": args.model_path,
            "eval_seeds": eval_seeds,
            "eval_iteration_cap": eval_iteration_cap,
            "eval_restart_max_iterations": args.eval_restart_max_iterations,
            "progress_horizon": progress_horizon,
            "train_paths": train_paths,
            "test_paths": test_paths,
            "train_env_kwargs": train_env_kwargs,
            "rl_eval_env_kwargs": rl_eval_env_kwargs,
            "baseline_eval_env_kwargs": baseline_eval_env_kwargs,
            "kisialiou_eval_env_kwargs": kisialiou_eval_env_kwargs,
            "training_action_space": action_space_trace,
            "training_operator_usage": training_operator_usage,
            "runtime_matching": {
                "mode": args.eval_runtime_mode,
                "target_source": (
                    "fixed_restart_count"
                    if args.eval_fixed_restarts is not None
                    else "kisialiou_runtime_seconds_per_dataset_seed"
                ),
                "reference_restarts": args.eval_runtime_reference_restarts,
                "reference_runtime_budget_seconds": args.eval_runtime_budget_seconds,
                "fixed_restarts": args.eval_fixed_restarts,
                "minimum_seconds": 1e-6,
            },
        },
        "git": _collect_git_metadata(repo),
        "runtime": _collect_runtime_metadata(),
    }


def _write_partial_outputs(out_dir: Path, rows: List[Dict]) -> None:
    """Refresh results_partial.csv / summary_partial.json after every finished instance, so a long
    evaluation shows its results as it goes instead of only at the end (the final files are
    written once all instances are done; summary.json stays the completion marker)."""
    if not rows:
        return
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    tmp = out_dir / "results_partial.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out_dir / "results_partial.csv")
    tmp_summary = out_dir / "summary_partial.json.tmp"
    tmp_summary.write_text(json.dumps(compute_summary(rows), indent=2), encoding="utf-8")
    tmp_summary.replace(out_dir / "summary_partial.json")


def _provenance_sections(
    *, args: argparse.Namespace, train_paths: List[str], test_paths: List[str], size_bucket: str
) -> Dict[str, Any]:
    """Run-manifest sections that pin down what the numbers mean: cost model, data roots, pools."""
    import hashlib
    import os

    import rust_alns_py

    charter, consumption = set(), set()
    for path in list(train_paths) + list(test_paths):
        with open(Path(path) / "vessels.csv", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                charter.add(float(row["cost"]))
                consumption.add((float(row["fcs"]), float(row["fcw"])))

    generated_root = Path(os.environ.get("PSVPP_GENERATED_ROOT", "data/generated"))
    design = generated_root / "test_set_v2_design.csv"
    design_info = None
    if design.exists():
        design_info = {"path": str(design.resolve()), "sha256": hashlib.sha256(design.read_bytes()).hexdigest()}

    pool_env = ALNSEnvironment(
        problem_instance=train_paths[0],
        max_iterations=1,
        seed=0,
        problem_instance_paths=[train_paths[0]],
        enable_operator_logging=False,
        action_module=args.baseline_action_module,
        state_module=args.baseline_state_module,
        reward_module=args.reward_module,
        algorithm_mode="baseline",
        size_bucket=size_bucket,
    )
    baseline_pool = {
        "module": args.baseline_action_module,
        "destroy_operators": list(getattr(pool_env.action_impl, "destroy_operators", [])),
        "repair_operators": list(getattr(pool_env.action_impl, "repair_operators", [])),
        "used_by": "adaptive baseline and Kisialiou ALNS (same pool)",
    }
    pool_env.close()

    return {
        "cost_model": {
            "currency": "NOK",
            "charter_cost_per_vessel_week_in_datasets": sorted(charter),
            "fuel_consumption_t_per_h_sailing_waiting_in_datasets": sorted(consumption),
            **cost_model.describe(),
            "PSVPP_FUEL_PRICE": os.environ.get("PSVPP_FUEL_PRICE"),
            "engine_default_fuel_price_nok_per_tonne": rust_alns_py.fuel_price_nok_per_tonne(),
            "note": (
                "sa_initial_temperature = 500 * fuel_price / 650: the original cost model (fuel 650/t, charter 150,000/week) was "
                "calibrated with 500; temperature is in cost units. The environment hands the fuel price below to the engine "
                "(rl/cost_model.py). Experiment 10 ran fuel 13,500 (1.78 x the original fuel-to-charter ratio); since 2026-11-03 the main "
                "line uses 13,500 again (7,583 would keep the original ratio). ratio_relative_to_original_model: 1.0 = original."
            ),
        },
        "data_roots": {
            "PSVPP_GENERATED_ROOT": os.environ.get("PSVPP_GENERATED_ROOT"),
            "PSVPP_PROCESSED_ROOT": os.environ.get("PSVPP_PROCESSED_ROOT"),
            "generated_root": str(generated_root.resolve()),
            "test_set_design": design_info,
        },
        "baseline_action_space": baseline_pool,
        "engine_horizon": {
            "PSVPP_ENGINE_HORIZON": os.environ.get("PSVPP_ENGINE_HORIZON"),
            "effective_iterations": (
                int(os.environ["PSVPP_ENGINE_HORIZON"])
                if os.environ.get("PSVPP_ENGINE_HORIZON")
                else "the restart length: --max-iterations in training, --eval-restart-max-iterations in evaluation"
            ),
            "restart_length_training": args.max_iterations,
            "restart_length_evaluation": args.eval_restart_max_iterations,
            "note": (
                "iterations the engine's cooling schedule (mu = 1 - theta / horizon) and aggressive phase "
                "(from 0.85 x horizon) are defined for. Experiments 8-10 ran 300-iteration restarts against a hard-coded "
                "horizon of 1000 (PSVPP_ENGINE_HORIZON=1000 reproduces them); since 2026-11-03 the default is the restart length."
            ),
        },
        "operator_logging": {
            "operator_log_restarts": args.operator_log_restarts,
            "note": "None = per-iteration operator-usage rows for every restart; N = first N restarts per episode only",
        },
        "dataset_selection": {
            "dataset_indices": args.dataset_indices,
            "dataset_start": args.dataset_start,
            "datasets_per_size": args.datasets_per_size,
            "num_test_datasets": len(test_paths),
            "num_train_datasets": len(train_paths),
        },
    }


def _run_baseline_kisialiou_only(
    *,
    args: argparse.Namespace,
    repo: Path,
    test_paths: List[str],
    eval_seeds: List[int],
    eval_iteration_cap: int,
    log_dir: Path,
    progress_horizon: int,
) -> None:
    """Run only the baseline+Kisialiou benchmark loop (no PPO training/model, no RL episodes).

    This is the intended 'run it once' entry point: --run-eval invocations of this script
    default to cache-only comparison (see --baseline-kisialiou-cache/--recompute-baseline-
    kisialiou), so baseline/Kisialiou results must already exist here for every dataset/seed
    an RL experiment will later evaluate against.
    """
    cache_path = Path(args.baseline_kisialiou_cache) if args.baseline_kisialiou_cache else Path(DEFAULT_BASELINE_KISIALIOU_CACHE_RELPATH)
    if not cache_path.is_absolute():
        cache_path = (repo / cache_path).resolve()
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    bk_cache_out: Dict[str, Any] = {}
    if cache_path.exists():
        bk_cache_out = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"Extending existing cache at {cache_path} ({len(bk_cache_out)} entries already present).")

    total = len(test_paths) * len(eval_seeds)
    done = 0
    for dataset_path in test_paths:
        dataset_size_label = infer_dataset_size_label(dataset_path)
        for seed in eval_seeds:
            done += 1
            cache_key = _cache_key(dataset_path, seed)
            if cache_key in bk_cache_out:
                print(f"[{done}/{total}] baseline+kisialiou size={dataset_size_label} dataset={Path(dataset_path).name} seed={seed} -- already cached, skipping")
                continue
            print(f"[{done}/{total}] baseline+kisialiou size={dataset_size_label} dataset={Path(dataset_path).name} seed={seed}")

            kisialiou_stats, kisialiou_restart_rows = run_kisialiou_episode(
                dataset_path=dataset_path,
                seed=seed,
                max_iterations=eval_iteration_cap,
                restart_max_iterations=args.eval_restart_max_iterations,
                log_dir=log_dir,
                mode_label="kisialiou",
                size_label=dataset_size_label,
                action_module=args.baseline_action_module,
                state_module=args.baseline_state_module,
                reward_module=args.reward_module,
                target_runtime_seconds=(
                    args.eval_runtime_budget_seconds
                    if args.eval_fixed_restarts is None and args.eval_runtime_mode == "match_kisialiou"
                    else None
                ),
                chain_max_consecutive_improvements=args.chain_max_consecutive_improvements,
                reference_restarts=(
                    max(1, int(args.eval_fixed_restarts))
                    if args.eval_fixed_restarts is not None
                    else (
                        max(1, int(args.eval_runtime_reference_restarts))
                        if args.eval_runtime_mode == "match_kisialiou"
                        else None
                    )
                ),
                progress_horizon=progress_horizon,
            )

            runtime_target_seconds: Optional[float] = None
            if args.eval_runtime_mode == "match_kisialiou" and args.eval_fixed_restarts is None:
                runtime_target_seconds = _kisialiou_search_budget(kisialiou_stats)

            baseline_stats, baseline_restart_rows = run_baseline_episode(
                dataset_path=dataset_path,
                seed=seed,
                max_iterations=eval_iteration_cap,
                restart_max_iterations=args.eval_restart_max_iterations,
                log_dir=log_dir,
                mode_label="baseline",
                size_label=dataset_size_label,
                initial_snapshots=None,
                action_module=args.baseline_action_module,
                state_module=args.baseline_state_module,
                reward_module=args.reward_module,
                target_runtime_seconds=runtime_target_seconds,
                restart_limit=args.eval_fixed_restarts,
                progress_horizon=progress_horizon,
            )

            bk_cache_out[cache_key] = {
                "kisialiou": _episode_summary_to_cache(kisialiou_stats, kisialiou_restart_rows),
                "baseline": _episode_summary_to_cache(baseline_stats, baseline_restart_rows),
            }
            # Write after every dataset/seed pair, not just at the end -- this loop can run
            # for hours across small/medium/large, and a crash partway through should not
            # lose already-computed entries.
            cache_path.write_text(json.dumps(bk_cache_out, indent=2), encoding="utf-8")

    print(f"Wrote baseline/Kisialiou cache to {cache_path} ({len(bk_cache_out)} dataset/seed entries).")


def compute_summary(rows: List[Dict]) -> Dict[str, Dict]:
    """Per-mode summary statistics and RL-vs-reference paired records of an evaluation's dataset rows.

    Shared by the end of an evaluation run and by the shard merge of the Experiment 8 rerun queue.
    """
    by_mode: Dict[str, List[Dict]] = {}
    for row in rows:
        by_mode.setdefault(str(row["mode"]), []).append(row)

    summary: Dict[str, Dict] = {}
    for mode, mode_rows in by_mode.items():
        total_improvement_pct = float(sum(float(r["improvement_pct"]) for r in mode_rows))
        total_wall_runtime = float(sum(float(r["wall_runtime_seconds"]) for r in mode_rows))
        total_solver_runtime = float(sum(float(r["solver_runtime_seconds"]) for r in mode_rows))
        improvement_per_wall_second = total_improvement_pct / max(total_wall_runtime, 1e-12)
        improvement_per_solver_second = total_improvement_pct / max(total_solver_runtime, 1e-12)
        total_search_runtime = float(sum(float(r.get("search_cpu_seconds") or 0.0) for r in mode_rows))
        improvement_per_search_second = total_improvement_pct / max(total_search_runtime, 1e-12)
        baseline_gap_values = [float(r["baseline_gap_pct"]) for r in mode_rows if mode != "baseline"]
        kisialiou_gap_values = [float(r["kisialiou_gap_pct"]) for r in mode_rows if mode != "kisialiou"]
        charge = float(sum(float(r.get("decision_charge_seconds") or 0.0) for r in mode_rows))
        summary[mode] = {
            "decision_cost_us": float(mode_rows[0].get("decision_cost_us") or 0.0),
            "decision_charge_share_of_search": charge / max(total_search_runtime, 1e-12),
            "improvement_pct_per_wall_second": improvement_per_wall_second,
            "improvement_pct_per_solver_second": improvement_per_solver_second,
            "improvement_pct_per_search_second": improvement_per_search_second,
            "mean_baseline_gap_pct": float(np.mean(baseline_gap_values)) if baseline_gap_values else 0.0,
            "mean_kisialiou_gap_pct": float(np.mean(kisialiou_gap_values)) if kisialiou_gap_values else 0.0,
            "num_samples": len(mode_rows),
        }

    def _row_key(row: Dict[str, Any]) -> Optional[tuple[str, int]]:
        dataset_val = row.get("dataset")
        seed_val = row.get("seed")
        if dataset_val is None or seed_val is None:
            return None
        try:
            return str(dataset_val), int(seed_val)
        except (TypeError, ValueError):
            return None

    rl_rows = [row for row in rows if str(row.get("mode")) == "rl_improvement_mvp"]
    baseline_lookup: Dict[tuple[str, int], Dict] = {}
    kisialiou_lookup: Dict[tuple[str, int], Dict] = {}
    for row in rows:
        key = _row_key(row)
        if key is None:
            continue
        mode = str(row.get("mode"))
        if mode == "baseline":
            baseline_lookup[key] = row
        elif mode == "kisialiou":
            kisialiou_lookup[key] = row

    def _paired_record(comparator_lookup: Dict[tuple[str, int], Dict], key_name: str) -> Dict[str, float]:
        wins = losses = ties = 0
        gaps: List[float] = []
        for row in rl_rows:
            key = _row_key(row)
            if key is None:
                continue
            other = comparator_lookup.get(key)
            if other is None:
                continue
            rl_best = float(row.get("best_cost", 0.0))
            other_best = float(other.get("best_cost", 0.0))
            diff = rl_best - other_best
            if abs(diff) <= 1e-9:
                ties += 1
            elif diff < 0.0:
                wins += 1
            else:
                losses += 1
            if other_best > 1e-12:
                gaps.append(((other_best - rl_best) / other_best) * 100.0)
        total = wins + losses + ties
        return {
            f"wins_vs_{key_name}": wins,
            f"losses_vs_{key_name}": losses,
            f"ties_vs_{key_name}": ties,
            f"win_rate_vs_{key_name}": (wins / total) if total > 0 else 0.0,
            f"median_gap_vs_{key_name}_pct": statistics.median(gaps) if gaps else 0.0,
        }

    if "rl_improvement_mvp" in summary:
        summary["rl_improvement_mvp"].update(_paired_record(baseline_lookup, "baseline"))
        summary["rl_improvement_mvp"].update(_paired_record(kisialiou_lookup, "kisialiou"))
    return summary


def main() -> None:
    args = parse_args()
    _episode_runner.OPERATOR_LOG_RESTARTS = args.operator_log_restarts
    repo = Path(__file__).resolve().parents[1]
    sizes = parse_size_list(args.sizes if args.sizes else args.size)
    if not sizes:
        raise RuntimeError("No dataset sizes were provided")

    eval_seeds = parse_seed_list(args.eval_seeds)
    eval_iteration_cap = int(args.eval_max_iterations) if args.eval_max_iterations is not None else int(args.max_iterations)
    if (
        args.eval_runtime_mode == "match_kisialiou"
        and args.eval_max_iterations is None
        and args.eval_fixed_restarts is None
    ):
        eval_iteration_cap = max(eval_iteration_cap, 200000)

    # Allow the caller to provide an explicit run id via environment (useful for
    # grouping or consistent timestamps when calling from shell wrappers).
    env_run_id = None
    try:
        import os

        env_run_id = os.environ.get("RL_RUN_ID")
    except Exception:
        env_run_id = None

    if env_run_id:
        run_id = env_run_id
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"rl_improvement_mvp_{ts}__{args.run_tag}"
    out_dir = repo / "output" / run_id
    log_dir = repo / "logs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    manager = GeneratedDatasetManager()
    train_paths: List[str] = []
    test_paths: List[str] = []
    for size in sizes:
        splits = manager.prepare_size(size)
        train_paths.extend(splits.get("train", []))
        all_test = splits.get("test", [])
        if args.dataset_indices:
            test_paths.extend(all_test[int(i)] for i in str(args.dataset_indices).split(",") if i.strip())
        else:
            test_paths.extend(all_test[args.dataset_start : args.dataset_start + args.datasets_per_size])

    if not train_paths or not test_paths:
        raise RuntimeError("Dataset manager returned empty train/test paths")

    if not args.baseline_kisialiou_only and sizes != ["small"] and "small" in sizes:
        raise RuntimeError(
            "size_bucket (Kisialiou-calibrated destroy-operator variants) is fixed per training "
            "run and only correct for a single-size run; a joint run mixing 'small' with "
            "medium/large would need size_bucket resolved dynamically per-episode, which is not "
            "implemented. Train small separately, or extend size_bucket handling before mixing sizes. "
            "(--baseline-kisialiou-only is exempt: it resolves size_bucket per dataset/seed episode "
            "internally, so mixing sizes in one invocation is safe there.)"
        )
    size_bucket = "small" if sizes == ["small"] else "large"

    # Shared training/eval normalization horizon for progress/normalized_stagnation state
    # features -- see the --progress-horizon flag's help text and
    # docs/PAPER1_ACTION_SPACE_PLAN.md section 10. Computed once so training and every eval
    # episode function below use the identical value.
    progress_horizon = (
        int(args.progress_horizon) if args.progress_horizon is not None else int(args.eval_restart_max_iterations)
    )

    if args.baseline_kisialiou_only:
        ref_command = _build_exact_command()
        ref_manifest_path = out_dir / "run_manifest.json"
        ref_manifest: Dict[str, Any] = {
            "run_id": run_id,
            "kind": "baseline_kisialiou_reference",
            "created_at": datetime.now().isoformat(),
            "command": ref_command,
            "repo_root": str(repo),
            "output_dir": str(out_dir),
            "log_dir": str(log_dir),
            "cli_args": vars(args),
            "resolved": {
                "eval_seeds": eval_seeds,
                "eval_iteration_cap": eval_iteration_cap,
                "eval_restart_max_iterations": args.eval_restart_max_iterations,
                "progress_horizon": progress_horizon,
                "test_paths": list(test_paths),
                "runtime_matching": {
                    "mode": args.eval_runtime_mode,
                    "reference_restarts": args.eval_runtime_reference_restarts,
                    "budget": "search CPU time of Kisialiou's reference restarts; baseline (and later RL) get the same",
                },
            },
            "git": _collect_git_metadata(repo),
            "runtime": _collect_runtime_metadata(),
        }
        ref_manifest["resolved"].update(
            _provenance_sections(args=args, train_paths=list(train_paths), test_paths=list(test_paths), size_bucket=size_bucket)
        )
        ref_manifest_path.write_text(json.dumps(ref_manifest, indent=2), encoding="utf-8")
        _write_command_file(out_dir, ref_command)
        _write_command_file(log_dir, ref_command)
        _run_baseline_kisialiou_only(
            args=args,
            repo=repo,
            test_paths=test_paths,
            eval_seeds=eval_seeds,
            eval_iteration_cap=eval_iteration_cap,
            log_dir=log_dir,
            progress_horizon=progress_horizon,
        )
        ref_manifest["finished_at"] = datetime.now().isoformat()
        ref_manifest_path.write_text(json.dumps(ref_manifest, indent=2), encoding="utf-8")
        return

    if args.run_eval and not args.recompute_baseline_kisialiou:
        # Fail fast, before spending training time: cache-only comparison is the default, so
        # there is no point training a model only to discover at eval time that no
        # baseline/Kisialiou cache exists yet.
        precheck_cache_path = Path(args.baseline_kisialiou_cache) if args.baseline_kisialiou_cache else Path(DEFAULT_BASELINE_KISIALIOU_CACHE_RELPATH)
        if not precheck_cache_path.is_absolute():
            precheck_cache_path = (repo / precheck_cache_path).resolve()
        if not precheck_cache_path.exists():
            raise RuntimeError(
                f"Cache-only comparison is the default (see docs/PAPER1_ACTION_SPACE_PLAN.md) and "
                f"no baseline/Kisialiou cache was found at {precheck_cache_path}. Generate it once "
                "with --baseline-kisialiou-only (covering every size/dataset/seed you plan to "
                "evaluate) before training, or pass --recompute-baseline-kisialiou to compute "
                "everything fresh for this run instead."
            )

    exact_command = _build_exact_command()
    reference_train_env = ALNSEnvironment(
        problem_instance=train_paths[0],
        max_iterations=int(args.max_iterations),
        progress_horizon=progress_horizon,
        seed=int(args.seed),
        problem_instance_paths=list(train_paths),
        problem_sampling_strategy="random",
        enable_operator_logging=False,
        action_module=args.action_module,
        state_module=args.state_module,
        reward_module=args.reward_module,
        algorithm_mode="baseline",
        chain_max_consecutive_improvements=args.chain_max_consecutive_improvements,
        anti_repeat_penalty=args.anti_repeat_penalty,
        size_bucket=size_bucket,
    )
    action_space_trace = _collect_action_space_trace(train_env=reference_train_env)
    reference_train_env.close()

    manifest = _build_run_manifest(
        args=args,
        repo=repo,
        run_id=run_id,
        out_dir=out_dir,
        log_dir=log_dir,
        eval_seeds=eval_seeds,
        eval_iteration_cap=eval_iteration_cap,
        train_paths=list(train_paths),
        test_paths=list(test_paths),
        exact_command=exact_command,
        action_space_trace=action_space_trace,
        training_operator_usage={},
        progress_horizon=progress_horizon,
    )
    manifest["resolved"].update(
        _provenance_sections(args=args, train_paths=train_paths, test_paths=test_paths, size_bucket=size_bucket)
    )
    manifest_path = out_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _write_command_file(out_dir, exact_command)
    _write_command_file(log_dir, exact_command)

    model_base_path = out_dir / "model" / "ppo_rl_improvement_mvp"
    model_base_path.parent.mkdir(parents=True, exist_ok=True)

    if args.policy != "ppo":
        model = _ControlPolicy(
            args.policy,
            n_actions=int(action_space_trace["space_n"]),
            fixed_action=args.fixed_action,
            seed=int(args.seed),
            mix_path=args.mix_path,
        )
    elif args.skip_training:
        if not args.model_path:
            raise RuntimeError("--model-path is required when --skip-training is set")
        model_path = Path(args.model_path)
        if not model_path.is_absolute():
            model_path = (repo / model_path).resolve()
        if not model_path.exists():
            raise RuntimeError(f"Model path not found: {model_path}")
        model = PPO.load(str(model_path))
    else:
        model, vec_env = train_ppo_agent(
            total_timesteps=args.train_timesteps,
            learning_rate=3e-4,
            log_dir=str(log_dir / "train"),
            model_save_path=str(model_base_path),
            seed=args.seed,
            train_instance_paths=train_paths,
            max_iterations=args.max_iterations,
            progress_horizon=progress_horizon,
            sampling_strategy="random",
            action_module=args.action_module,
            state_module=args.state_module,
            reward_module=args.reward_module,
            enable_operator_logging=True,
            algorithm_mode="baseline",
            chain_max_consecutive_improvements=args.chain_max_consecutive_improvements,
            anti_repeat_penalty=args.anti_repeat_penalty,
            size_bucket=size_bucket,
            ent_coef=args.ent_coef,
        )
        vec_env.close()

    manifest["resolved"]["training_operator_usage"] = _collect_training_operator_usage(log_dir)
    if not args.run_eval:
        manifest["finished_at"] = datetime.now().isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if not args.run_eval:
        return

    cache_path = Path(args.baseline_kisialiou_cache) if args.baseline_kisialiou_cache else Path(DEFAULT_BASELINE_KISIALIOU_CACHE_RELPATH)
    if not cache_path.is_absolute():
        cache_path = (repo / cache_path).resolve()

    bk_cache_in: Optional[Dict[str, Any]] = None
    if cache_path.exists():
        bk_cache_in = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"Loaded baseline/Kisialiou cache from {cache_path} ({len(bk_cache_in)} dataset/seed entries).")
    elif not args.recompute_baseline_kisialiou:
        raise RuntimeError(
            f"Cache-only comparison is the default (see docs/PAPER1_ACTION_SPACE_PLAN.md) and no "
            f"baseline/Kisialiou cache was found at {cache_path}. Generate it once with "
            "--baseline-kisialiou-only (covering every size/dataset/seed you plan to evaluate), "
            "then re-run this command -- or pass --recompute-baseline-kisialiou to compute "
            "everything fresh for this run instead and seed the cache for next time."
        )
    else:
        print(f"No cache found at {cache_path}; --recompute-baseline-kisialiou is set, computing everything fresh.")
        bk_cache_in = {}

    bk_cache_out: Dict[str, Any] = dict(bk_cache_in) if bk_cache_in else {}
    decision_cost_seconds = _decision_cost_seconds(model, args.policy, args.state_module)
    print(f"RL decision charge: {decision_cost_seconds * 1e6:.2f} us per decision")
    manifest["resolved"]["rl_decision_charge"] = {
        "us_per_decision": decision_cost_seconds * 1e6,
        "applied_to_search_budget": True,
        "policy": args.policy,
        "what": (
            "Per-decision cost of an optimised (compiled) RL implementation -- native forward "
            "pass of the PPO actor (NATIVE_FORWARD_US, measured with "
            "scripts/timing/mlp_decision_cost.rs) + state construction (STATE_CONSTRUCTION_US, "
            "estimate; 0 for features_null_v1); 0 for random/fixed control policies. Added to "
            "RL's engine search CPU time for the budget check and time-to-best."
        ),
        "where_recorded": (
            "results.csv: decision_cost_us, decision_charge_seconds, engine_search_cpu_seconds "
            "(search_cpu_seconds = engine + charge); restart_results.csv: the same per restart; "
            "operator-usage logs: decision_charge_ns_per_iteration"
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    rows: List[Dict] = []
    # Restart-level rows are streamed to partial_restart_rows.jsonl after every dataset/seed
    # instead of accumulating for the whole run (RAM), and dataset-level rows are
    # checkpointed to partial_rows.jsonl so a crashed eval can --resume where it stopped.
    restart_rows: List[Dict[str, object]] = []
    partial_rows_path = out_dir / "partial_rows.jsonl"
    partial_restart_path = out_dir / "partial_restart_rows.jsonl"
    progress_path = out_dir / "progress.json"
    completed_keys: set = set()
    if args.resume and partial_rows_path.exists():
        for line in partial_rows_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows.append(row)
                completed_keys.add(_cache_key(str(row["dataset_path"]), int(row["seed"])))
        print(f"Resuming: {len(completed_keys)} dataset/seed pairs already evaluated.")
    else:
        for stale in (partial_rows_path, partial_restart_path):
            if stale.exists():
                stale.unlink()
    eval_started = time.time()
    total_pairs = len(test_paths) * len(eval_seeds)
    for dataset_path in test_paths:
        dataset_size_label = infer_dataset_size_label(dataset_path)
        for seed in eval_seeds:
            cache_key = _cache_key(dataset_path, seed)
            if cache_key in completed_keys:
                continue
            rows_mark = len(rows)
            cached_entry = bk_cache_in.get(cache_key) if bk_cache_in is not None else None

            if cached_entry is None and not args.recompute_baseline_kisialiou:
                raise RuntimeError(
                    f"No cached baseline/Kisialiou entry for '{cache_key}' in {cache_path}. "
                    "Cache-only comparison is the default -- regenerate the cache with "
                    "--baseline-kisialiou-only so it covers this dataset/seed, or pass "
                    "--recompute-baseline-kisialiou to compute missing entries on the fly."
                )

            if cached_entry is not None:
                kisialiou_stats, kisialiou_restart_rows = _episode_summary_from_cache(cached_entry["kisialiou"])
            else:
                kisialiou_stats, kisialiou_restart_rows = run_kisialiou_episode(
                    dataset_path=dataset_path,
                    seed=seed,
                    max_iterations=eval_iteration_cap,
                    restart_max_iterations=args.eval_restart_max_iterations,
                    log_dir=log_dir,
                    mode_label="kisialiou",
                    size_label=dataset_size_label,
                    action_module=args.baseline_action_module,
                    state_module=args.baseline_state_module,
                    reward_module=args.reward_module,
                    target_runtime_seconds=(
                        args.eval_runtime_budget_seconds
                        if args.eval_fixed_restarts is None and args.eval_runtime_mode == "match_kisialiou"
                        else None
                    ),
                    chain_max_consecutive_improvements=args.chain_max_consecutive_improvements,
                    reference_restarts=(
                        max(1, int(args.eval_fixed_restarts))
                        if args.eval_fixed_restarts is not None
                        else (
                            max(1, int(args.eval_runtime_reference_restarts))
                            if args.eval_runtime_mode == "match_kisialiou"
                            else None
                        )
                    ),
                    progress_horizon=progress_horizon,
                )
            restart_rows.extend(
                {
                    **row,
                    "dataset_path": dataset_path,
                    "dataset": Path(dataset_path).name,
                    "size": dataset_size_label,
                    "seed": seed,
                    "mode": "kisialiou",
                }
                for row in kisialiou_restart_rows
            )

            runtime_target_seconds: Optional[float] = None
            if args.eval_runtime_mode == "match_kisialiou" and args.eval_fixed_restarts is None:
                runtime_target_seconds = _kisialiou_search_budget(kisialiou_stats)

            if cached_entry is not None:
                # Baseline is already cached, so it will never consume RL's per-restart
                # snapshots -- skip collecting them (collect_snapshots=False) rather than
                # deep-cloning the engine state for up to `effective_restart_limit`
                # restarts and then throwing every one of them away unused. This was the
                # actual cause of the 2026-09-06 large-size eval OOM: that run's baseline
                # results were already cached, so run_baseline_episode below was never
                # even going to be called, yet the RL loop was still building the full
                # snapshot list for nothing.
                rl_stats, _snapshot, rl_restart_rows = run_policy_episode(
                    model=model,
                    dataset_path=dataset_path,
                    seed=seed,
                    max_iterations=eval_iteration_cap,
                    restart_max_iterations=args.eval_restart_max_iterations,
                    log_dir=log_dir,
                    mode_label="rl_improvement_mvp",
                    size_label=dataset_size_label,
                    action_module=args.action_module,
                    state_module=args.state_module,
                    reward_module=args.reward_module,
                    chain_max_consecutive_improvements=args.chain_max_consecutive_improvements,
                    anti_repeat_penalty=args.anti_repeat_penalty,
                    policy_deterministic=not args.sample_actions,
                    target_runtime_seconds=runtime_target_seconds,
                    restart_limit=args.eval_fixed_restarts,
                    progress_horizon=progress_horizon,
                    collect_snapshots=False,
                    decision_cost_seconds=decision_cost_seconds,
                )
                baseline_stats, baseline_restart_rows = _episode_summary_from_cache(cached_entry["baseline"])
            else:
                # No cached baseline: baseline restart i needs RL restart i's matched
                # initial snapshot, so run the two restart loops interleaved (one RL
                # restart, then immediately its matched baseline restart) instead of the
                # full RL sweep followed by the full baseline sweep -- that way at most
                # one duplicated engine snapshot is ever live in memory, instead of one
                # per restart held for the whole RL sweep. Restart counts/budgets for
                # each mode are unchanged; only the memory lifetime of the snapshots is.
                rl_stats, rl_restart_rows, baseline_stats, baseline_restart_rows = run_policy_and_baseline_episodes(
                    model=model,
                    dataset_path=dataset_path,
                    seed=seed,
                    max_iterations=eval_iteration_cap,
                    restart_max_iterations=args.eval_restart_max_iterations,
                    log_dir=log_dir,
                    size_label=dataset_size_label,
                    action_module=args.action_module,
                    state_module=args.state_module,
                    reward_module=args.reward_module,
                    baseline_action_module=args.baseline_action_module,
                    baseline_state_module=args.baseline_state_module,
                    chain_max_consecutive_improvements=args.chain_max_consecutive_improvements,
                    anti_repeat_penalty=args.anti_repeat_penalty,
                    policy_deterministic=not args.sample_actions,
                    target_runtime_seconds=runtime_target_seconds,
                    restart_limit=args.eval_fixed_restarts,
                    progress_horizon=progress_horizon,
                    decision_cost_seconds=decision_cost_seconds,
                )
            restart_rows.extend(
                {
                    **row,
                    "dataset_path": dataset_path,
                    "dataset": Path(dataset_path).name,
                    "size": dataset_size_label,
                    "seed": seed,
                    "mode": "rl_improvement_mvp",
                }
                for row in rl_restart_rows
            )
            restart_rows.extend(
                {
                    **row,
                    "dataset_path": dataset_path,
                    "dataset": Path(dataset_path).name,
                    "size": dataset_size_label,
                    "seed": seed,
                    "mode": "baseline",
                }
                for row in baseline_restart_rows
            )

            bk_cache_out[cache_key] = {
                "kisialiou": _episode_summary_to_cache(kisialiou_stats, kisialiou_restart_rows),
                "baseline": _episode_summary_to_cache(baseline_stats, baseline_restart_rows),
            }

            baseline_gap = (
                ((baseline_stats.best_cost - rl_stats.best_cost) / baseline_stats.best_cost) * 100.0
                if baseline_stats.best_cost > 1e-12
                else 0.0
            )
            kisialiou_gap = (
                ((kisialiou_stats.best_cost - rl_stats.best_cost) / kisialiou_stats.best_cost) * 100.0
                if kisialiou_stats.best_cost > 1e-12
                else 0.0
            )
            baseline_vs_kisialiou_gap = (
                ((kisialiou_stats.best_cost - baseline_stats.best_cost) / kisialiou_stats.best_cost) * 100.0
                if kisialiou_stats.best_cost > 1e-12
                else 0.0
            )
            kisialiou_vs_baseline_gap = (
                ((baseline_stats.best_cost - kisialiou_stats.best_cost) / baseline_stats.best_cost) * 100.0
                if baseline_stats.best_cost > 1e-12
                else 0.0
            )

            restart_records_for_row = rl_restart_rows
            rows.append(
                {
                    "dataset_path": dataset_path,
                    "dataset": Path(dataset_path).name,
                    "size": dataset_size_label,
                    "seed": seed,
                    "mode": "rl_improvement_mvp",
                    "initial_cost": rl_stats.initial_cost,
                    "best_cost": rl_stats.best_cost,
                    "solver_runtime_seconds": rl_stats.solver_runtime_seconds,
                    "wall_runtime_seconds": rl_stats.wall_runtime_seconds,
                    "search_cpu_seconds": rl_stats.search_cpu_seconds,
                    "decision_cost_us": decision_cost_seconds * 1e6,
                    "decision_charge_seconds": sum(float(r.get("decision_charge_seconds", 0.0)) for r in rl_restart_rows),
                    "engine_search_cpu_seconds": sum(float(r.get("engine_search_cpu_seconds", 0.0)) for r in rl_restart_rows),
                    "runtime_seconds": rl_stats.runtime_seconds,
                    "improvement_pct": rl_stats.improvement_pct,
                    "improvement_pct_per_wall_second": rl_stats.improvement_pct / max(rl_stats.wall_runtime_seconds, 1e-12),
                    "improvement_pct_per_solver_second": rl_stats.improvement_pct / max(rl_stats.solver_runtime_seconds, 1e-12),
                    "baseline_gap_pct": baseline_gap,
                    "kisialiou_gap_pct": kisialiou_gap,
                    "runtime_target_seconds": runtime_target_seconds if runtime_target_seconds is not None else float(eval_iteration_cap),
                    "time_to_best_solver_seconds": _episode_time_to_best(restart_records_for_row),
                    "time_to_best_search_seconds": _episode_time_to_best_search(restart_records_for_row),
                    "initial_num_vessels_used": _episode_vessel_stats(restart_records_for_row)[0],
                    "best_num_vessels_used": _episode_vessel_stats(restart_records_for_row)[1],
                    **_episode_structure_stats(restart_records_for_row),
                }
            )

            if args.stochastic_check:
                rl_stochastic_stats, _, rl_stochastic_restart_rows = run_policy_episode(
                    model=model,
                    dataset_path=dataset_path,
                    seed=seed,
                    max_iterations=eval_iteration_cap,
                    restart_max_iterations=args.eval_restart_max_iterations,
                    log_dir=log_dir,
                    mode_label="rl_improvement_mvp_stochastic",
                    size_label=dataset_size_label,
                    action_module=args.action_module,
                    state_module=args.state_module,
                    reward_module=args.reward_module,
                    chain_max_consecutive_improvements=args.chain_max_consecutive_improvements,
                    anti_repeat_penalty=args.anti_repeat_penalty,
                    policy_deterministic=False,
                    target_runtime_seconds=runtime_target_seconds,
                    restart_limit=args.eval_fixed_restarts,
                    progress_horizon=progress_horizon,
                    collect_snapshots=False,
                    decision_cost_seconds=decision_cost_seconds,
                )
                restart_rows.extend(
                    {
                        **row,
                        "dataset_path": dataset_path,
                        "dataset": Path(dataset_path).name,
                        "size": dataset_size_label,
                        "seed": seed,
                        "mode": "rl_improvement_mvp_stochastic",
                    }
                    for row in rl_stochastic_restart_rows
                )
                baseline_gap_stochastic = (
                    ((baseline_stats.best_cost - rl_stochastic_stats.best_cost) / baseline_stats.best_cost) * 100.0
                    if baseline_stats.best_cost > 1e-12
                    else 0.0
                )
                kisialiou_gap_stochastic = (
                    ((kisialiou_stats.best_cost - rl_stochastic_stats.best_cost) / kisialiou_stats.best_cost) * 100.0
                    if kisialiou_stats.best_cost > 1e-12
                    else 0.0
                )
                restart_records_for_row = rl_stochastic_restart_rows
                rows.append(
                    {
                        "dataset_path": dataset_path,
                        "dataset": Path(dataset_path).name,
                        "size": dataset_size_label,
                        "seed": seed,
                        "mode": "rl_improvement_mvp_stochastic",
                        "initial_cost": rl_stochastic_stats.initial_cost,
                        "best_cost": rl_stochastic_stats.best_cost,
                        "solver_runtime_seconds": rl_stochastic_stats.solver_runtime_seconds,
                        "wall_runtime_seconds": rl_stochastic_stats.wall_runtime_seconds,
                    "search_cpu_seconds": rl_stochastic_stats.search_cpu_seconds,
                        "runtime_seconds": rl_stochastic_stats.runtime_seconds,
                        "improvement_pct": rl_stochastic_stats.improvement_pct,
                        "improvement_pct_per_wall_second": rl_stochastic_stats.improvement_pct / max(rl_stochastic_stats.wall_runtime_seconds, 1e-12),
                        "improvement_pct_per_solver_second": rl_stochastic_stats.improvement_pct / max(rl_stochastic_stats.solver_runtime_seconds, 1e-12),
                        "baseline_gap_pct": baseline_gap_stochastic,
                        "kisialiou_gap_pct": kisialiou_gap_stochastic,
                        "runtime_target_seconds": runtime_target_seconds if runtime_target_seconds is not None else float(eval_iteration_cap),
                    "time_to_best_solver_seconds": _episode_time_to_best(restart_records_for_row),
                    "time_to_best_search_seconds": _episode_time_to_best_search(restart_records_for_row),
                    "initial_num_vessels_used": _episode_vessel_stats(restart_records_for_row)[0],
                    "best_num_vessels_used": _episode_vessel_stats(restart_records_for_row)[1],
                    **_episode_structure_stats(restart_records_for_row),
                    }
                )
            restart_records_for_row = baseline_restart_rows
            rows.append(
                {
                    "dataset_path": dataset_path,
                    "dataset": Path(dataset_path).name,
                    "size": dataset_size_label,
                    "seed": seed,
                    "mode": "baseline",
                    "initial_cost": baseline_stats.initial_cost,
                    "best_cost": baseline_stats.best_cost,
                    "solver_runtime_seconds": baseline_stats.solver_runtime_seconds,
                    "wall_runtime_seconds": baseline_stats.wall_runtime_seconds,
                    "search_cpu_seconds": baseline_stats.search_cpu_seconds,
                    "runtime_seconds": baseline_stats.runtime_seconds,
                    "improvement_pct": baseline_stats.improvement_pct,
                    "improvement_pct_per_wall_second": baseline_stats.improvement_pct / max(baseline_stats.wall_runtime_seconds, 1e-12),
                    "improvement_pct_per_solver_second": baseline_stats.improvement_pct / max(baseline_stats.solver_runtime_seconds, 1e-12),
                    "baseline_gap_pct": 0.0,
                    "kisialiou_gap_pct": baseline_vs_kisialiou_gap,
                    "runtime_target_seconds": runtime_target_seconds if runtime_target_seconds is not None else float(eval_iteration_cap),
                    "time_to_best_solver_seconds": _episode_time_to_best(restart_records_for_row),
                    "time_to_best_search_seconds": _episode_time_to_best_search(restart_records_for_row),
                    "initial_num_vessels_used": _episode_vessel_stats(restart_records_for_row)[0],
                    "best_num_vessels_used": _episode_vessel_stats(restart_records_for_row)[1],
                    **_episode_structure_stats(restart_records_for_row),
                }
            )
            restart_records_for_row = kisialiou_restart_rows
            rows.append(
                {
                    "dataset_path": dataset_path,
                    "dataset": Path(dataset_path).name,
                    "size": dataset_size_label,
                    "seed": seed,
                    "mode": "kisialiou",
                    "initial_cost": kisialiou_stats.initial_cost,
                    "best_cost": kisialiou_stats.best_cost,
                    "solver_runtime_seconds": kisialiou_stats.solver_runtime_seconds,
                    "wall_runtime_seconds": kisialiou_stats.wall_runtime_seconds,
                    "search_cpu_seconds": kisialiou_stats.search_cpu_seconds,
                    "runtime_seconds": kisialiou_stats.runtime_seconds,
                    "improvement_pct": kisialiou_stats.improvement_pct,
                    "improvement_pct_per_wall_second": kisialiou_stats.improvement_pct / max(kisialiou_stats.wall_runtime_seconds, 1e-12),
                    "improvement_pct_per_solver_second": kisialiou_stats.improvement_pct / max(kisialiou_stats.solver_runtime_seconds, 1e-12),
                    "baseline_gap_pct": kisialiou_vs_baseline_gap,
                    "kisialiou_gap_pct": 0.0,
                    "runtime_target_seconds": runtime_target_seconds if runtime_target_seconds is not None else float(eval_iteration_cap),
                    "time_to_best_solver_seconds": _episode_time_to_best(restart_records_for_row),
                    "time_to_best_search_seconds": _episode_time_to_best_search(restart_records_for_row),
                    "initial_num_vessels_used": _episode_vessel_stats(restart_records_for_row)[0],
                    "best_num_vessels_used": _episode_vessel_stats(restart_records_for_row)[1],
                    **_episode_structure_stats(restart_records_for_row),
                }
            )

            with partial_restart_path.open("a", encoding="utf-8") as handle:
                for restart_row in restart_rows:
                    handle.write(json.dumps(restart_row, default=str) + "\n")
            restart_rows.clear()
            with partial_rows_path.open("a", encoding="utf-8") as handle:
                for row in rows[rows_mark:]:
                    handle.write(json.dumps(row, default=str) + "\n")
            completed_keys.add(cache_key)
            rl_done = [r for r in rows if r.get("mode") == "rl_improvement_mvp"]
            progress = {
                "done": len(completed_keys),
                "total": total_pairs,
                "last": cache_key,
                "elapsed_seconds_this_session": round(time.time() - eval_started, 1),
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "rl_mean_kisialiou_gap_pct": (
                    statistics.fmean(float(r["kisialiou_gap_pct"]) for r in rl_done) if rl_done else None
                ),
                "rl_wins_vs_kisialiou": sum(1 for r in rl_done if float(r["kisialiou_gap_pct"]) > 1e-9),
                "rl_losses_vs_kisialiou": sum(1 for r in rl_done if float(r["kisialiou_gap_pct"]) < -1e-9),
            }
            tmp_progress = progress_path.with_suffix(".json.tmp")
            tmp_progress.write_text(json.dumps(progress, indent=2), encoding="utf-8")
            tmp_progress.replace(progress_path)
            _write_partial_outputs(out_dir, rows)

    if not args.skip_cache_copy:
        bk_cache_path = out_dir / "baseline_kisialiou_cache.json"
        bk_cache_path.write_text(json.dumps(bk_cache_out, indent=2), encoding="utf-8")
    if args.recompute_baseline_kisialiou:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(bk_cache_out, indent=2), encoding="utf-8")
        print(f"Updated baseline/Kisialiou cache at {cache_path} with any freshly recomputed entries.")

    results_json = out_dir / "results.json"
    results_csv = out_dir / "results.csv"
    restart_csv = out_dir / "restart_results.csv"
    results_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    with results_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if partial_restart_path.exists():
        # Two streaming passes over the jsonl (union of keys, then rows) so the full
        # restart table is never held in memory at once.
        fieldnames: List[str] = []
        seen_fields: set = set()
        with partial_restart_path.open(encoding="utf-8") as handle:
            for line in handle:
                for key in json.loads(line):
                    if key not in seen_fields:
                        seen_fields.add(key)
                        fieldnames.append(key)
        with restart_csv.open("w", newline="", encoding="utf-8") as out_handle, partial_restart_path.open(encoding="utf-8") as handle:
            writer = csv.DictWriter(out_handle, fieldnames=fieldnames)
            writer.writeheader()
            for line in handle:
                writer.writerow(json.loads(line))

    summary = compute_summary(rows)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_lines = [
        "RL Improvement-only MVP Report",
        "==============================",
        f"run_id: {run_id}",
        f"sizes: {', '.join(sizes)}",
        f"datasets_per_size: {args.datasets_per_size}",
        f"eval_seeds: {eval_seeds}",
        f"action_module: {args.action_module}",
        f"state_module: {args.state_module}",
        f"baseline_action_module: {args.baseline_action_module}",
        f"baseline_state_module: {args.baseline_state_module}",
        f"baseline_policy: {args.baseline_action_module}",
        f"chain_max_consecutive_improvements: {args.chain_max_consecutive_improvements}",
        f"anti_repeat_penalty: {args.anti_repeat_penalty}",
        f"stochastic_check: {args.stochastic_check}",
        f"eval_runtime_mode: {args.eval_runtime_mode}",
        f"eval_iteration_cap: {eval_iteration_cap}",
        f"eval_restart_max_iterations: {args.eval_restart_max_iterations}",
        f"progress_horizon: {progress_horizon}",
        f"eval_runtime_reference_restarts: {args.eval_runtime_reference_restarts}",
        f"eval_runtime_budget_seconds: {args.eval_runtime_budget_seconds}",
        f"eval_fixed_restarts: {args.eval_fixed_restarts}",
        f"run_manifest: {manifest_path}",
        "",
        "Metrics:",
        "- improvement_pct_per_wall_second",
        "- improvement_pct_per_solver_second",
        "- mean_baseline_gap_pct",
        "- mean_kisialiou_gap_pct",
        "",
    ]
    for mode, stats in sorted(summary.items()):
        report_lines.append(f"- {mode}:")
        report_lines.append(f"    improvement_pct_per_wall_second: {stats['improvement_pct_per_wall_second']:.6f}")
        report_lines.append(f"    improvement_pct_per_solver_second: {stats['improvement_pct_per_solver_second']:.6f}")
        report_lines.append(f"    mean_baseline_gap_pct: {stats['mean_baseline_gap_pct']:.6f}")
        report_lines.append(f"    mean_kisialiou_gap_pct: {stats['mean_kisialiou_gap_pct']:.6f}")
        report_lines.append(f"    num_samples: {stats['num_samples']}")
        if mode == "rl_improvement_mvp":
            report_lines.append(f"    wins_vs_baseline: {stats.get('wins_vs_baseline', 0)}")
            report_lines.append(f"    losses_vs_baseline: {stats.get('losses_vs_baseline', 0)}")
            report_lines.append(f"    ties_vs_baseline: {stats.get('ties_vs_baseline', 0)}")
            report_lines.append(f"    win_rate_vs_baseline: {stats.get('win_rate_vs_baseline', 0.0):.6f}")
            report_lines.append(f"    median_gap_vs_baseline_pct: {stats.get('median_gap_vs_baseline_pct', 0.0):.6f}")
            report_lines.append(f"    wins_vs_kisialiou: {stats.get('wins_vs_kisialiou', 0)}")
            report_lines.append(f"    losses_vs_kisialiou: {stats.get('losses_vs_kisialiou', 0)}")
            report_lines.append(f"    ties_vs_kisialiou: {stats.get('ties_vs_kisialiou', 0)}")
            report_lines.append(f"    win_rate_vs_kisialiou: {stats.get('win_rate_vs_kisialiou', 0.0):.6f}")
            report_lines.append(f"    median_gap_vs_kisialiou_pct: {stats.get('median_gap_vs_kisialiou_pct', 0.0):.6f}")

    report_path = out_dir / "report.txt"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    manifest["finished_at"] = datetime.now().isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Run complete: {run_id}")
    print(f"Results: {results_json}")
    print(f"Summary: {summary_path}")
    print(f"Report: {report_path}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
