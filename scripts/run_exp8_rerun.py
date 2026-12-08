"""Experiment 10 (2026-10; the Experiment 10): RL vs. adaptive baseline vs. Kisialiou, small / medium / large.

What changed relative to Experiment 8 (docs/EXPERIMENTS.md, "Experiment 10"):
  1. time budgets are search CPU time (Python overhead excluded) and RL is charged its native
     per-decision cost (rl/episode_runner.py, scripts/run_experiment_rl_improvement_mvp.py);
  2. the adaptive baseline and Kisialiou's ALNS get first-fit insertion in their repair pool
     (--baseline-action-module adaptive_weighted_v2) and their reference is regenerated;
  3. cost model in NOK: charter 7 x 250,000 per vessel and week, fuel price per tonne
     (rust_alns/src/structs/constants.rs), SA start temperature scaled with it;
  4. diversified test sets, 50 instances per size, every instance its own configuration
     (scripts/generate_test_set_v2.py); one training seed and one evaluation seed (42).

Work graph (every task is a separate process; tags in brackets):
    reference chunks   Kisialiou (5 reference restarts) + adaptive baseline on a cost-balanced
                       slice of the test set; merged per size into the cache the evaluations read
    train              PPO, op_triple_v2 / features_improvement_v3 / 200k steps / ent_coef 0.01 / ph300:
                       main = delta_cost_v9 (Exp 8 reward); alt = alns_score_time_v1 (Exp 9's best medium reward)
    eval shards        each trained model on cost-balanced slices of the 50 test instances, merged afterwards
    controls           fixed triple (random removal + first-fit + FCR / relocation) through the same loop

Time-fairness: the CPU time a fixed amount of work costs depends on machine load on the M1
(identical work: 2.37 s alone, ~3.9 s with 4 busy processes), so every reference/evaluation task
runs while exactly --workers CPU-bound processes are busy (filler processes cover gaps; they exit
by themselves if this runner dies). The machine should otherwise be idle.

Layout (everything under the repo's output/ and logs/, which live on the external SSD):
    data/rerun26/{generated,processed/alns}/...        datasets of this experiment (+ DATA_MANIFEST.json)
    runs/baseline_kisialiou_cache/rerun26_v1/          reference parts + merged caches
    output/rerun26__<tag>[__train|__shNN]/             per task: run_manifest.json, run_command.txt, results, model
    logs/rerun26__<tag>[...]/                          per task: operator-usage logs, training logs
    logs/rerun26_queue/                                events.log, queue.log, one log per task and phase
    output/rerun26__QUEUE_MANIFEST.json                the whole plan (commands, shards, predictions, outcomes)
    RERUN26_STATUS.md                                  refreshed every minute

Resumable at every level: finished reference chunks, trainings, evaluation shards and merges are
never redone; an interrupted evaluation shard / reference chunk resumes after its last finished
instance. A failed task is retried once.

Engine horizon: Experiment 10 ran 300-iteration restarts against an engine horizon of 1000 (cooling schedule and aggressive phase).
Since 2026-11-03 the horizon is the restart length by default, so a new run of this queue is NOT comparable with Experiment 10;
the old-pool ablation sets PSVPP_ENGINE_HORIZON=1000 to stay comparable.

Experiment 11 (--exp11, 2026-11-11): the same queue on the main line, i.e. with the corrected engine horizon (restart length), the
market fuel price (13,500 NOK/t) and the new consumption rates of newly generated datasets (sailing 0.575, waiting/service 0.22 t/h),
on freshly generated data (data/exp11). Differences to Experiment 10: 3 training seeds per model on small and medium (1 on large),
fixed controls FCR and VNR on every size, no second reward, 50 / 50 / 10 test instances (large: every 5th of the sorted 50, which
covers all five time-window levels), operator logs capped (20 restarts; controls 3) with a compact cost trace of every restart, and
every reference result exported and frozen (frozen/ next to the cache, with SHA-256) so that it is never computed twice.
Everything of one experiment must run on ONE machine with a constant worker count (CPU-time budgets); on a server use
scripts/server/pin.sh. `--exp11 --smoke` is the tiny end-to-end check of this configuration (2 small instances, 2 seeds).

Old-pool ablation (--oldpool-ablation, 2026-11-03): only the reference chunks, with the baselines'
ORIGINAL repair pool (--baseline-action-module adaptive_weighted_v1, no first-fit), on Experiment 10's own
150 test instances, engine, cost model, budget definition and 4-process load. It isolates what
first-fit insertion did to the references. Own prefix (rerun26oldpool), own cache folder and status
file; scripts/analyze_oldpool_ablation.py compares the result with Experiment 10 and with the RL models.

    nohup caffeinate -is python scripts/run_exp8_rerun.py --workers 4 --alt-sizes small,medium,large \\
        > logs/rerun26_queue/queue.log 2>&1 &
    python scripts/run_exp8_rerun.py --list          # plan with predicted durations, no execution
    python scripts/run_exp8_rerun.py --status
    python scripts/run_exp8_rerun.py --smoke         # tiny end-to-end check (own prefix, 2 small instances)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import shutil
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
# interpreter every task is started with: $PSVPP_PYTHON (scripts/server/env.sh), else the one running this script
PY = os.environ.get("PSVPP_PYTHON") or sys.executable
SIZES = ("large", "medium", "small")  # scheduling order: the longest chain first
SEED = 42
TIMESTEPS = 200_000
BASELINE_MODULE = "adaptive_weighted_v2"
REF = dict(action="op_triple_v2", state="features_improvement_v3")
# op_triple_v2 index = d*16 + r*4 + i; d (shaw, random, worst), r (greedy, regret2, regret3,
# first-fit), i (VNR, FCR, relocation, swap): the triples Exp 8/9 policies collapsed to.
FIXED_TRIPLES = {"fcr": 29, "reloc": 30, "vnr": 28,
                 # Experiment 12: ids of rl/modules/actions.py IMPROVEMENT_LIBRARY_V1 (library "fcr" and "vnr" are exactly Experiment 11's
                 # FCR and VNR controls, checked in tests/test_improvement_library.py, so only the new sequences need controls)
                 "fcr_vnr": 3, "vnr_reloc": 6, "kisialiou_chain": 10, "vnr_fcr": 4, "fcr_reloc": 7}
CONTROLS = {"small": ("fcr", "reloc"), "medium": ("fcr",), "large": ("fcr",)}
REFERENCE_CHUNKS = {"small": 2, "medium": 5, "large": 12}
EVAL_SHARDS = {"small": 1, "medium": 3, "large": 6}
# Per-iteration operator-usage rows of the reference and learned-policy runs: all restarts for every
# size (decision 2026-10-22: the SSD has the room; expected ~300 GB in total, ~200 GB of it large).
# None = log everything; N = only the first N restarts per episode.
OPERATOR_LOG_RESTARTS = {"small": None, "medium": None, "large": None}
# Fixed-configuration controls play one triple forever, so their per-iteration rows carry no
# information beyond the first restarts; the restart summaries are complete.
CONTROL_LOG_RESTARTS = {"small": None, "medium": 20, "large": 20}
# --operator-log-restarts N / --control-log-restarts N override both dicts for every size (server runs: 20 and 3).
# --trajectory-log additionally keeps a compact cost trace of EVERY restart (rl/trajectory_log.py, ~2 KB per restart),
# so capping the per-iteration rows no longer loses the search trajectories.
TRAJECTORY_LOG = False
N_TEST = 50
# Experiment 11 structure (defaults reproduce Experiment 10's: one seed, all N_TEST instances, every instance).
EXP11 = False
EVAL_SEED = SEED          # evaluation seed of every task = the seed in the keys of the reference caches
EVAL_SEEDS: tuple = ()    # several evaluation seeds per task (Experiment 13); empty = (EVAL_SEED,)
EXP13 = False             # the final experiment (see _configure_exp13)
MIX_CONTROL = False       # per trained model: a state-independent control playing its average action mix
RANDOM_CONTROL = False    # per size: uniform random choice over the same action space
TRAIN_SEEDS = {"small": (SEED,), "medium": (SEED,), "large": (SEED,)}  # one trained model per seed (the model is the replication unit)
ALT_SEEDS: Dict[str, tuple] = {}      # training seeds of the second reward (alns_score_time_v1) per size; default: (SEED,)
EXP12 = False                         # Experiment 12: improvement library, three reward arms (see _configure_exp12)
VALIDATION = False                    # Experiment 12 development run on data/exp12_validation (own prefix, own references)
# opt-in arms (only with --arms): fix attempts after R1 collapsed onto swap-only play on the 165-instance train split (2026-11-12): v2 = stronger time
# tax, g1 = reward proportional to the size of the gain; the "o" arms train on data/exp12_validation_t65 (Experiment 11's 65 training instances only,
# validation runs only) and are the fallback if the new split cannot be fixed
EXTRA_ARMS = [("v2", "alns_score_time_v2"), ("g1", "gain_time_v1"), ("r1o", "alns_score_time_v1"), ("g1o", "gain_time_v1"),
              # tax sweep (2026-11-13, validation only): gain_time_v1 with the per-ms tax varied (tx<level>: 1e3 = 1e-3 ... 0) and with a late bonus (lb<level>: late bonus 10)
              ("tx1e3", "gain_time_tax1e-3_late0_v2"), ("tx3e4", "gain_time_tax3e-4_late0_v2"), ("tx1e4", "gain_time_tax1e-4_late0_v2"),
              ("tx3e5", "gain_time_tax3e-5_late0_v2"), ("tx0", "gain_time_tax0_late0_v2"),
              ("lb3e3", "gain_time_tax3e-3_late10_v2"), ("lb3e4", "gain_time_tax3e-4_late10_v2")]
REF_RESTARTS = None                   # --reference-restarts N: Kisialiou's reference run (and with it every method's CPU budget) uses N restarts instead of 5
REFS_SEEDS_ONLY = False               # --baseline-seed S: only the Kisialiou and adaptive references with evaluation seed S, on all 50/50/50 test instances
TRAIN_PREFIX = ""                     # --extra-large: models live under the exp12 prefix, the queue itself runs under exp12x
EXTRA_TEST = False                    # --extra-large: the test positions NOT in the stride set (large: the other 40 of the 50 instances)
SAMPLED_EVAL = False                  # --sampled-eval: the trained policy's MAIN result (mode rl_improvement_mvp) is evaluated with sampled actions
STOCHASTIC_EVAL = False               # --stochastic-eval: every trained model is also evaluated with sampled actions (mode rl_improvement_mvp_stochastic)
OLD_TRAIN_AXES = {"r1o", "g1o"}      # validation fix attempts that train on Experiment 11's 65 training instances only (data/exp12_validation_t65)
OLD_TRAIN_SEED_OFFSET = {"r1o": 1}   # r1o = the original R1 on the old split with seed 43 (seed 42 was run before)
MAIN_REWARDS = [("main", "delta_cost_v9")]  # (axis, reward module) of the models trained per training seed
CONTROL_PREFIX = "fixed_rnd_ff"       # control job names: control__<prefix>_<name>__<size>__s<seed>
N_TEST_BY_SIZE: Dict[str, int] = {}   # per-size override of N_TEST
TEST_STRIDE: Dict[str, int] = {}      # use every k-th instance of the sorted test set of that size
EXPORT_REFERENCES = False             # write results.csv / restart_results.csv of the references and freeze their caches

# ----------------------------------------------------------------------------- paths / config
PREFIX = "rerun26"
DATA_ROOT = REPO / "data" / "rerun26"
GENERATED = DATA_ROOT / "generated"
PROCESSED = DATA_ROOT / "processed" / "alns"
QUEUE_DIR = REPO / "logs" / "rerun26_queue"
STATUS_PATH = REPO / "RERUN26_STATUS.md"
EVENTS_PATH = QUEUE_DIR / "events.log"
CACHE_DIR = REPO / "runs" / "baseline_kisialiou_cache" / "rerun26_v1"
QUEUE_MANIFEST = REPO / "output" / "rerun26__QUEUE_MANIFEST.json"
SMOKE = False
REFS_ONLY = False  # old-pool ablation: reference chunks only (no training / evaluation / controls)
RERUN_EVENTS = REPO / "logs" / "rerun26_queue" / "events.log"  # observed chunk durations of Experiment 10 (ETA)
SIZE_RANK = {"small": 0, "medium": 1, "large": 2}  # reference-only queue: cheap sizes (and their results) first
# Engine iteration horizon of Experiment 10 (see rl/rl_alns_environment.py, ENGINE_HORIZON_ENV): it ran 300-iteration restarts
# against a hard-coded 1000. The old-pool ablation must reproduce that engine to stay comparable with it.
LEGACY_ENGINE_HORIZON = "1000"
LEGACY_FUEL_PRICE = "13500"  # NOK/t of Experiment 10; the main line's default is the same 13,500 (rl/cost_model.py)
RERUN_CACHE_DIR = REPO / "runs" / "baseline_kisialiou_cache" / "rerun26_v1"  # Experiment 10's (first-fit) references
DATA_CHECK: Dict = {}   # result of verify_data_manifest() (ablation)
ENGINE_INFO: Dict = {}  # fingerprint of the installed Rust extension (ablation)


def _configure_oldpool(smoke: bool = False) -> None:
    """Old-pool ablation: Kisialiou + adaptive baseline WITHOUT first-fit on Experiment 10's test instances.

    Everything but the baselines' repair pool is Experiment 10's reference run: same data root, engine,
    cost model, chunking, budget (search CPU of Kisialiou's 5 reference restarts) and 4-process load."""
    global PREFIX, QUEUE_DIR, STATUS_PATH, EVENTS_PATH, CACHE_DIR, QUEUE_MANIFEST, BASELINE_MODULE
    global REFS_ONLY, SIZES, REFERENCE_CHUNKS, N_TEST, SMOKE
    REFS_ONLY = True
    BASELINE_MODULE = "adaptive_weighted_v1"
    PREFIX = "rerun26oldpool" + ("smoke" if smoke else "")
    QUEUE_DIR = REPO / "logs" / f"{PREFIX}_queue"
    STATUS_PATH = REPO / f"{PREFIX.upper()}_STATUS.md"
    EVENTS_PATH = QUEUE_DIR / "events.log"
    CACHE_DIR = REPO / "runs" / "baseline_kisialiou_cache" / ("rerun26_oldpool_smoke" if smoke else "rerun26_oldpool_v1")
    QUEUE_MANIFEST = REPO / "output" / f"{PREFIX}__QUEUE_MANIFEST.json"
    if smoke:
        SMOKE = True
        SIZES = ("small",)
        REFERENCE_CHUNKS = {"small": 2}
        N_TEST = 2
    else:
        SIZES = ("small", "medium", "large")


def _configure_smoke() -> None:
    """Tiny end-to-end variant: own prefix/dirs, 2 small instances, 3k training steps, sharded."""
    global PREFIX, QUEUE_DIR, STATUS_PATH, EVENTS_PATH, CACHE_DIR, QUEUE_MANIFEST, SMOKE
    global SIZES, TIMESTEPS, REFERENCE_CHUNKS, EVAL_SHARDS, N_TEST, OPERATOR_LOG_RESTARTS, CONTROL_LOG_RESTARTS
    SMOKE = True
    PREFIX = "rerun26smoke"
    QUEUE_DIR = REPO / "logs" / "rerun26smoke_queue"
    STATUS_PATH = REPO / "RERUN26SMOKE_STATUS.md"
    EVENTS_PATH = QUEUE_DIR / "events.log"
    CACHE_DIR = REPO / "runs" / "baseline_kisialiou_cache" / "rerun26smoke"
    QUEUE_MANIFEST = REPO / "output" / "rerun26smoke__QUEUE_MANIFEST.json"
    SIZES = ("small",)
    TIMESTEPS = 3_000
    REFERENCE_CHUNKS = {"small": 2}
    EVAL_SHARDS = {"small": 2}
    OPERATOR_LOG_RESTARTS = {"small": 3}
    CONTROL_LOG_RESTARTS = {"small": 3}
    N_TEST = 2


def _configure_exp11(smoke: bool = False) -> None:
    """Experiment 11 (see the module docstring); with smoke: 2 small instances, 3k training steps, 2 seeds, on Experiment 10's data."""
    global PREFIX, DATA_ROOT, GENERATED, PROCESSED, QUEUE_DIR, STATUS_PATH, EVENTS_PATH, CACHE_DIR, QUEUE_MANIFEST
    global EXP11, SMOKE, SIZES, TIMESTEPS, REFERENCE_CHUNKS, EVAL_SHARDS, N_TEST, N_TEST_BY_SIZE, TEST_STRIDE, TRAIN_SEEDS, ALT_SEEDS
    global CONTROLS, OPERATOR_LOG_RESTARTS, CONTROL_LOG_RESTARTS, TRAJECTORY_LOG, EXPORT_REFERENCES, MIN_FREE_GB, BASELINE_MODULE
    EXP11 = True
    PREFIX = "exp11" + ("smoke" if smoke else "")
    QUEUE_DIR = REPO / "logs" / f"{PREFIX}_queue"
    STATUS_PATH = REPO / f"{PREFIX.upper()}_STATUS.md"
    EVENTS_PATH = QUEUE_DIR / "events.log"
    CACHE_DIR = REPO / "runs" / "baseline_kisialiou_cache" / f"{PREFIX}_v1"
    QUEUE_MANIFEST = REPO / "output" / f"{PREFIX}__QUEUE_MANIFEST.json"
    BASELINE_MODULE = "adaptive_weighted_v2"          # first-fit in the baselines' pool, as in Experiment 10
    EXPORT_REFERENCES = True
    TRAJECTORY_LOG = True
    MIN_FREE_GB = 20.0                                # a rented server's disk, not the 120 GB guard of the SSD
    all_sizes = ("small", "medium", "large")
    CONTROLS = {s: ("fcr", "vnr") for s in all_sizes}
    OPERATOR_LOG_RESTARTS = {s: 20 for s in all_sizes}
    CONTROL_LOG_RESTARTS = {s: 3 for s in all_sizes}
    if smoke:
        SMOKE = True
        SIZES = ("small",)
        TIMESTEPS = 3_000
        REFERENCE_CHUNKS = {"small": 2}
        EVAL_SHARDS = {"small": 2}
        TRAIN_SEEDS = {"small": (SEED, SEED + 1)}
        ALT_SEEDS = {"small": (SEED, SEED + 1)}
        N_TEST = 2
    else:
        DATA_ROOT = REPO / "data" / "exp11"
        GENERATED = DATA_ROOT / "generated"
        PROCESSED = DATA_ROOT / "processed" / "alns"
        TRAIN_SEEDS = {"small": (SEED, SEED + 1, SEED + 2), "medium": (SEED, SEED + 1, SEED + 2), "large": (SEED,)}
        ALT_SEEDS = dict(TRAIN_SEEDS)  # stage 2: the time-aware reward alns_score_time_v1, same seeds (python scripts/run_exp8_rerun.py --exp11 --alt-sizes small,medium)
        N_TEST_BY_SIZE = {"small": 50, "medium": 50, "large": 10}
        TEST_STRIDE = {"large": 5}


def _configure_exp12(smoke: bool = False, validation_tag: str = "", cfg_test: bool = False, extra_large: bool = False) -> None:
    """Experiment 12 (docs/EXPERIMENTS.md): RL picks an improvement SEQUENCE from a library of 11, destroy + repair fixed to random +
    first-fit, trained with three reward arms (R1 alns_score_time, R2 + end-of-restart bonus, R3 end-of-restart only), 1M steps, 1 seed per arm
    first (more with --train-seeds), small and medium (large only with --sizes), evaluated on Experiment 11's test instances against Experiment 11's FROZEN references
    (no reference is recomputed), with fixed controls for the library sequences Experiment 11 did not cover. Same machine type as Experiment 11."""
    global EXP12, REF, MAIN_REWARDS, CONTROL_PREFIX, DATA_ROOT, GENERATED, PROCESSED, CACHE_DIR, EXPORT_REFERENCES
    global PREFIX, QUEUE_DIR, STATUS_PATH, EVENTS_PATH, QUEUE_MANIFEST, CONTROLS, TIMESTEPS, SIZES, TRAIN_SEEDS, VALIDATION, N_TEST_BY_SIZE, TEST_STRIDE
    _configure_exp11(smoke=smoke)
    EXP12 = True
    PREFIX = "exp12" + ("smoke" if smoke else "")
    QUEUE_DIR = REPO / "logs" / f"{PREFIX}_queue"
    STATUS_PATH = REPO / f"{PREFIX.upper()}_STATUS.md"
    EVENTS_PATH = QUEUE_DIR / "events.log"
    QUEUE_MANIFEST = REPO / "output" / f"{PREFIX}__QUEUE_MANIFEST.json"
    DATA_ROOT = REPO / "data" / "exp11"               # the same instances as Experiment 11, also for the smoke run
    GENERATED = DATA_ROOT / "generated"
    PROCESSED = DATA_ROOT / "processed" / "alns"
    REF = dict(action="improvement_library_v1", state="features_improvement_v3")
    MAIN_REWARDS = [("r1", "alns_score_time_v1"), ("r2", "alns_score_time_terminal_v1"), ("r3", "terminal_time_v1")]
    CONTROL_PREFIX = "fixed_lib"
    # user's decision 2026-11-12: ONE fixed control, fcr>reloc (reduce the fleet, then polish), next to the two baselines every evaluation already carries:
    # Kisialiou's original ALNS (its own improvement chain) and the adaptive ALNS without any improvement operator (adaptive_weighted_v2)
    CONTROLS = {s: ("fcr_reloc",) for s in ("small", "medium", "large")}
    if smoke:
        CACHE_DIR = REPO / "runs" / "baseline_kisialiou_cache" / f"{PREFIX}_v1"   # tiny references of its own
    else:
        # Experiment 11's test instances (byte-identical, so the frozen references apply) and a train split of 165 instances per size: Experiment 11's 65
        # + 100 fresh draws of the test grid (scripts/generate_train_grid.py), so that training covers the design the test is drawn from
        DATA_ROOT = REPO / "data" / "exp12"
        GENERATED = DATA_ROOT / "generated"
        PROCESSED = DATA_ROOT / "processed" / "alns"
        CACHE_DIR = REPO / "runs" / "baseline_kisialiou_cache" / "exp11_v1"       # Experiment 11's references, never recomputed
        EXPORT_REFERENCES = False
        TIMESTEPS = 1_000_000
        SIZES = ("medium", "small")                                               # large: --sizes small,medium,large
        TRAIN_SEEDS = {"small": (SEED,), "medium": (SEED,), "large": (SEED,)}     # 1 seed per arm first; add seeds later: --train-seeds 42,43,44 (resumable)
    if validation_tag:
        # development run: train on the usual training instances, judge on data/exp12_validation (a fresh draw of the test design), references of
        # its own (computed here, under this machine's load), no controls; one prefix per setting so that 200k and 1M steps never share models
        VALIDATION = True
        PREFIX = f"exp12val_{validation_tag}"
        QUEUE_DIR = REPO / "logs" / f"{PREFIX}_queue"
        STATUS_PATH = REPO / f"{PREFIX.upper()}_STATUS.md"
        EVENTS_PATH = QUEUE_DIR / "events.log"
        QUEUE_MANIFEST = REPO / "output" / f"{PREFIX}__QUEUE_MANIFEST.json"
        DATA_ROOT = REPO / "data" / "exp12_validation"
        GENERATED = DATA_ROOT / "generated"
        PROCESSED = DATA_ROOT / "processed" / "alns"
        CACHE_DIR = REPO / "runs" / "baseline_kisialiou_cache" / "exp12val_v1"
        EXPORT_REFERENCES = True
        SIZES = ("small",)
        N_TEST_BY_SIZE = {"small": 50, "medium": 50}   # --sizes small,medium also validates on medium (its references are computed on first use, 2026-11-13)
        TEST_STRIDE = {}
        CONTROLS = {s: () for s in ("small", "medium", "large")}
        TIMESTEPS = 200_000
    if extra_large:
        # the other 40 of the 50 large test instances (the final run used every 5th: 10), 2026-11-12: references computed here under this machine's
        # constant 4-process load into a cache of their own (Experiment 11's 10 frozen references are untouched), models and training seeds as in
        # the final run (same output folders, prefix exp12), evaluation tasks under the prefix exp12x
        global TRAIN_PREFIX, EXTRA_TEST, EVAL_SHARDS, REFERENCE_CHUNKS
        VALIDATION = True
        TRAIN_PREFIX = "exp12"
        EXTRA_TEST = True
        PREFIX = "exp12x"
        QUEUE_DIR = REPO / "logs" / f"{PREFIX}_queue"
        STATUS_PATH = REPO / f"{PREFIX.upper()}_STATUS.md"
        EVENTS_PATH = QUEUE_DIR / "events.log"
        QUEUE_MANIFEST = REPO / "output" / f"{PREFIX}__QUEUE_MANIFEST.json"
        CACHE_DIR = REPO / "runs" / "baseline_kisialiou_cache" / "exp12x_v1"
        EXPORT_REFERENCES = True
        TIMESTEPS = 1_000_000
        SIZES = ("large",)
        N_TEST_BY_SIZE = {"large": 40}
        TEST_STRIDE = {"large": 5}
        EVAL_SHARDS = {"large": 12}
        REFERENCE_CHUNKS = {"large": 12}
    if cfg_test:
        # fallback design (2026-11-12): train on Experiment 11's 65 instances per size, test on fresh replicates of the same 13 configs
        # (scripts/generate_config_test_set.py -> data/exp12_cfg), references computed here (the frozen ones belong to the grid test set)
        VALIDATION = True
        PREFIX = "exp12cfg"
        QUEUE_DIR = REPO / "logs" / f"{PREFIX}_queue"
        STATUS_PATH = REPO / f"{PREFIX.upper()}_STATUS.md"
        EVENTS_PATH = QUEUE_DIR / "events.log"
        QUEUE_MANIFEST = REPO / "output" / f"{PREFIX}__QUEUE_MANIFEST.json"
        DATA_ROOT = REPO / "data" / "exp12_cfg"
        GENERATED = DATA_ROOT / "generated"
        PROCESSED = DATA_ROOT / "processed" / "alns"
        CACHE_DIR = REPO / "runs" / "baseline_kisialiou_cache" / "exp12cfg_v1"
        EXPORT_REFERENCES = True
        TIMESTEPS = 1_000_000
        SIZES = ("large", "medium", "small")
        N_TEST_BY_SIZE = {"small": 52, "medium": 52, "large": 13}
        TEST_STRIDE = {}


def _eval_seeds() -> tuple:
    return EVAL_SEEDS or (EVAL_SEED,)


def _configure_exp13(smoke: bool = False) -> None:
    """The final experiment (2026-12): corrected engine, heterogeneous fleet (data/exp13), state features_v4, one training seed per
    size, every method evaluated with seeds 42-44 (references, RL with sampled actions, and a fixed-mix control per model).
    Every method's CPU budget is the search time of 10 ALNS-FI restarts (user's setting 2026-12-08; 5 before)."""
    global PREFIX, DATA_ROOT, GENERATED, PROCESSED, QUEUE_DIR, STATUS_PATH, EVENTS_PATH, CACHE_DIR, QUEUE_MANIFEST
    global EXP13, MIX_CONTROL, RANDOM_CONTROL, REF, MAIN_REWARDS, TRAIN_SEEDS, EVAL_SEEDS, TIMESTEPS, SIZES, N_TEST, N_TEST_BY_SIZE, TEST_STRIDE
    global CONTROLS, SAMPLED_EVAL, REFERENCE_CHUNKS, EVAL_SHARDS, SMOKE, EXPORT_REFERENCES, REF_RESTARTS
    _configure_exp11(smoke=smoke)
    EXP13 = True
    REF_RESTARTS = 10
    _set_prefix("exp13smoke" if smoke else "exp13")
    DATA_ROOT = REPO / "data" / "exp13"
    GENERATED = DATA_ROOT / "generated"
    PROCESSED = DATA_ROOT / "processed" / "alns"
    CACHE_DIR = REPO / "runs" / "baseline_kisialiou_cache" / f"{PREFIX}_v1"
    EXPORT_REFERENCES = True
    REF = dict(action="op_triple_v2", state="features_v4")
    MAIN_REWARDS[:] = [("g1", "gain_time_v1")]
    MIX_CONTROL = True
    RANDOM_CONTROL = True
    SAMPLED_EVAL = True
    CONTROLS = {s: () for s in ("small", "medium", "large")}
    TRAIN_SEEDS = {s: (SEED,) for s in ("small", "medium", "large")}
    TEST_STRIDE = {}
    if smoke:
        SMOKE = True
        SIZES = ("small",)
        TIMESTEPS = 3_000
        EVAL_SEEDS = (42, 43)
        N_TEST = 2
        N_TEST_BY_SIZE = {}
        REFERENCE_CHUNKS = {"small": 2}
        EVAL_SHARDS = {"small": 2}
    else:
        SIZES = ("large", "medium", "small")
        TIMESTEPS = 1_000_000
        EVAL_SEEDS = (42, 43, 44)
        N_TEST_BY_SIZE = {"small": 50, "medium": 50, "large": 50}


def _set_prefix(prefix: str) -> None:
    global PREFIX, QUEUE_DIR, STATUS_PATH, EVENTS_PATH, QUEUE_MANIFEST
    PREFIX = prefix
    QUEUE_DIR = REPO / "logs" / f"{PREFIX}_queue"
    STATUS_PATH = REPO / f"{PREFIX.upper()}_STATUS.md"
    EVENTS_PATH = QUEUE_DIR / "events.log"
    QUEUE_MANIFEST = REPO / "output" / f"{PREFIX}__QUEUE_MANIFEST.json"


def _apply_action_space(name: str) -> None:
    """Controlled action-space comparison (2026-11-13): the Experiment 12 package (reward arm from --arms, 1M steps, the 165 training instances, features_improvement_v3,
    SAMPLED evaluation, Experiment 11's frozen references and test instances) with ANOTHER action space instead of the improvement library, e.g. op_triple_v2
    (RL picks destroy x repair x improvement, Experiment 11's space). The fixed library controls do not apply (no controls)."""
    global REF, CONTROLS, TRAIN_PREFIX
    REF = dict(REF, action=name)
    base = "exp12" + {"op_triple_v2": "t", "op_pair_v2": "p", "improvement_chain_v2": "c"}.get(name, "_" + name)
    if EXTRA_TEST:   # combined with --extra-large (2026-11-16): the other 40 large instances, evaluated with the models of this action space (trained under the prefix `base`)
        TRAIN_PREFIX = base
        _set_prefix(base + "x")
    else:
        _set_prefix(base)
    CONTROLS = {s: () for s in ("small", "medium", "large")}


def _apply_reference_restarts(n: int) -> None:
    """Budget sensitivity (2026-11-13): Kisialiou's reference run uses N restarts instead of 5, which defines N/5 times the CPU budget of every method. Own references (they
    contain the first 5 restarts of the frozen ones as a prefix when the restart seeds are deterministic), the models of the final run, results under the prefix exp12b<N>."""
    global VALIDATION, TRAIN_PREFIX, CACHE_DIR, EXPORT_REFERENCES, REF_RESTARTS, TIMESTEPS
    VALIDATION = True
    TRAIN_PREFIX = "exp12"
    REF_RESTARTS = n
    _set_prefix(f"exp12b{n}")
    CACHE_DIR = REPO / "runs" / "baseline_kisialiou_cache" / f"exp12b{n}_v1"
    EXPORT_REFERENCES = True
    TIMESTEPS = 1_000_000


def _apply_baseline_seed(seed: int) -> None:
    """More runs of the two baselines (2026-11-13): Kisialiou and the adaptive ALNS with evaluation seed `seed` on all 50/50/50 test instances (the first run of every
    reference used seed 42). Nothing is trained or evaluated; the caches live in exp12r<seed>_v1 and never touch the frozen ones."""
    global EVAL_SEED, VALIDATION, CACHE_DIR, EXPORT_REFERENCES, SIZES, N_TEST_BY_SIZE, TEST_STRIDE, REFS_SEEDS_ONLY
    EVAL_SEED = seed
    VALIDATION = True
    REFS_SEEDS_ONLY = True
    _set_prefix(f"exp12r{seed}")
    CACHE_DIR = REPO / "runs" / "baseline_kisialiou_cache" / f"exp12r{seed}_v1"
    EXPORT_REFERENCES = True
    SIZES = ("large", "medium", "small")
    N_TEST_BY_SIZE = {"small": 50, "medium": 50, "large": 50}
    TEST_STRIDE = {}


def _apply_sampled_reeval() -> None:
    """Experiment 11's trained models evaluated AGAIN with sampled actions (2026-11-13; greedy evaluation of a policy whose state holds the previous action repeats its
    first choice): the models, test instances and frozen references of Experiment 11, results under the prefix exp11s. Seeds as in Experiment 11's final state."""
    global TRAIN_PREFIX, SAMPLED_EVAL, EXPORT_REFERENCES, CONTROLS, TRAIN_SEEDS, ALT_SEEDS
    TRAIN_PREFIX = "exp11"
    SAMPLED_EVAL = True
    EXPORT_REFERENCES = False
    CONTROLS = {s: () for s in ("small", "medium", "large")}
    TRAIN_SEEDS = {"small": (42, 43, 44, 45, 46), "medium": (42, 43, 44, 45, 46), "large": (42, 43, 44)}
    ALT_SEEDS = {"small": (42, 43, 44, 45, 46), "medium": (42, 43, 44, 45, 46), "large": (42,)}
    _set_prefix("exp11s")


def task_env(run_id: str, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONPATH=os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")])),
        RL_RUN_ID=run_id,
        PSVPP_GENERATED_ROOT=str(GENERATED),
        PSVPP_PROCESSED_ROOT=str(PROCESSED),
        **({"PSVPP_ENGINE_HORIZON": LEGACY_ENGINE_HORIZON, "PSVPP_FUEL_PRICE": LEGACY_FUEL_PRICE} if REFS_ONLY else {}),
        **({"PSVPP_TRAJECTORY_LOG": "1"} if TRAJECTORY_LOG else {}),
    )
    env.update(extra or {})   # per-task overrides (the arms that train on another data root)
    return env


# ----------------------------------------------------------------------------- cost model
# Predicted durations (minutes) for ordering and ETA only; calibrated on Exp 8 caches (old test
# sets, alone) and Exp 9's queue (small/medium evaluations under the 4-process load).
LOAD = 1.37  # CPU time of fixed work with 4 busy processes vs alone
OLD_REF = {"small": (17.2, 11.1, 2.9), "medium": (40.2, 127.7, 3.3), "large": (82.3, 2020.5, 3.85)}
PY_RL, PY_CTRL = 1.03, 0.55  # ms of Python per decision under load (with / without policy inference)
E_REF = {"medium": (0.23, 40.2), "large": (0.59, 82.3)}  # FCR triple ms/step at reference visits
E_EXP = 1.3
REF_RATIO = {"small": 3.2, "medium": 2.3, "large": 2.1}
TRAIN_MIN = {("small", "main"): 21, ("small", "alt"): 33, ("medium", "main"): 58, ("medium", "alt"): 71,
             ("large", "main"): 480, ("large", "alt"): 576}


# Measured / predicted Kisialiou search CPU on 10 of the new instances under the 4-process load
# (2026-10-22, scripts/timing/calibrate_reference_cost.py): small 0.7-1.3 (mean 1.0), medium 1.4-1.6,
# large 0.95-1.54 (all-tight-window instances are the slow ones).
K_CORRECTION = {"small": 1.0, "medium": 1.3, "large": 1.3}


def predicted_kisialiou_seconds(size: str, visits: int) -> float:
    v_ref, k_ref, p = OLD_REF[size]
    return k_ref * (visits / v_ref) ** p * LOAD * K_CORRECTION[size]


def eval_ratio(size: str, visits: int, kind: str) -> float:
    if size == "small":
        # measured on Exp 9's small evaluations under the 4-process load (wall / search CPU)
        return {"main": 1.7, "alt": 1.6, "ctrl": 6.7, "ctrl_reloc": 1.4}[kind]
    e_ref, v_ref = E_REF[size]
    e = e_ref * (visits / v_ref) ** E_EXP
    if kind == "alt":
        e *= 2.2
    py = PY_CTRL if kind.startswith("ctrl") else PY_RL
    return 1 + py / e


# ----------------------------------------------------------------------------- data
@dataclass
class SizeData:
    size: str
    names: List[str]          # test instance directory names of this run (sorted)
    visits: List[int]
    orig: List[int] = field(default_factory=list)  # position of each name in the full sorted test set (what --dataset-indices takes)

    def predicted_k(self) -> List[float]:
        return [predicted_kisialiou_seconds(self.size, v) for v in self.visits]


def _generate_data() -> None:
    env = dict(os.environ, PYTHONPATH=str(REPO), PSVPP_GENERATED_ROOT=str(GENERATED), PSVPP_PROCESSED_ROOT=str(PROCESSED))
    GENERATED.mkdir(parents=True, exist_ok=True)
    for cmd in (
        [PY, "scripts/generate_datasets.py", "--samples", "5", "--sizes", "small", "medium", "large",
         "--only-split", "train", "--output-root", str(GENERATED)],
        [PY, "scripts/generate_test_set_v2.py", "--output-root", str(GENERATED)],
    ):
        _event("DATA " + " ".join(cmd[1:]))
        subprocess.run(cmd, cwd=REPO, env=env, check=True, stdout=subprocess.DEVNULL)
    code = ("from rl.dataset_manager import GeneratedDatasetManager as M\n"
            "m = M()\n"
            "for s in ('small', 'medium', 'large'):\n"
            "    p = m.prepare_size(s)\n"
            "    print(s, len(p['train']), len(p['test']))\n")
    out = subprocess.run([PY, "-c", code], cwd=REPO, env=env, check=True, capture_output=True, text=True).stdout
    _event("DATA converted " + out.replace("\n", "; "))


def ensure_data() -> Dict[str, SizeData]:
    needed = [PROCESSED / s / "test" for s in ("small", "medium", "large")]
    complete = all(p.is_dir() and len(list(p.iterdir())) >= 50 for p in needed) and (GENERATED / "test_set_v2_design.csv").exists()
    if EXP13 and not complete:
        raise SystemExit("data/exp13 is incomplete: run scripts/generate_exp13_datasets.py (never generate it here)")
    if not complete:
        _generate_data()
    data: Dict[str, SizeData] = {}
    for size in SIZES:
        all_names = sorted(d.name for d in (PROCESSED / size / "test").iterdir() if d.is_dir())
        stride = TEST_STRIDE.get(size, 1)
        if EXTRA_TEST:   # the positions the stride set leaves out
            orig = [i for i in range(len(all_names)) if i % stride != 0][:N_TEST_BY_SIZE.get(size, N_TEST)]
        else:
            orig = list(range(0, len(all_names), stride))[:N_TEST_BY_SIZE.get(size, N_TEST)]
        names = [all_names[i] for i in orig]
        visits = []
        for name in names:
            with open(PROCESSED / size / "test" / name / "installations.csv", newline="") as handle:
                visits.append(sum(int(r["visit_frequency"]) for r in csv.DictReader(handle)))
        data[size] = SizeData(size, names, visits, orig)
    return data


def _split_entry(size: str, split: str) -> Dict:
    """Instance count and one SHA-256 over the names and bytes of every csv of a size/split."""
    dirs = sorted(d for d in (PROCESSED / size / split).iterdir() if d.is_dir())
    h = hashlib.sha256()
    for f in (f for d in dirs for f in sorted(d.glob("*.csv"))):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return {"instances": len(dirs), "sha256_of_all_csv": h.hexdigest()}


def write_data_manifest(data: Dict[str, SizeData]) -> None:
    info = {"created_at": datetime.now().isoformat(), "generated_root": str(GENERATED),
            "processed_root": str(PROCESSED), "git": _git(), "sizes": {}}
    for size in ("small", "medium", "large"):
        info["sizes"][size] = {split: _split_entry(size, split) for split in ("train", "test")}
    design = GENERATED / "test_set_v2_design.csv"
    info["test_set_design_csv"] = {"path": str(design), "sha256": hashlib.sha256(design.read_bytes()).hexdigest()}
    target = DATA_ROOT / "DATA_MANIFEST.json"
    if target.exists():   # keep the earlier manifest (created_at, deployed commit) next to the new one, like the queue manifests
        stamp = datetime.fromtimestamp(target.stat().st_mtime).strftime("%Y%m%d_%H%M%S")
        keep = DATA_ROOT / f"DATA_MANIFEST.prev_{stamp}.json"
        if not keep.exists():
            target.replace(keep)
    target.write_text(json.dumps(info, indent=2))


def engine_fingerprint() -> Dict:
    """Which compiled Rust engine runs the ablation (Experiment 10's engine must be the same build)."""
    code = ("import rust_alns_py, os, glob, hashlib, json, time\n"
            "d = os.path.dirname(rust_alns_py.__file__)\n"
            "libs = sorted(glob.glob(os.path.join(d, '*.so')) + glob.glob(os.path.join(d, '*.dylib')))\n"
            "print(json.dumps([{'path': f, 'sha256': hashlib.sha256(open(f, 'rb').read()).hexdigest(), "
            "'modified': time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(os.path.getmtime(f)))} for f in libs]))\n")
    out = subprocess.run([PY, "-c", code], cwd=REPO, env=task_env("fingerprint"), capture_output=True, text=True)
    try:
        libs = json.loads(out.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        libs = [{"error": out.stderr.strip()[-300:]}]
    return {"rust_alns_py_libraries": libs, "fuel_price_nok_per_tonne_and_sa_t0": _cost_model_constants()}


def _cost_model_constants() -> Dict:
    """Effective cost model of the processes this queue starts (rl/cost_model.py, with the queue's environment)."""
    out = subprocess.run([PY, "-c", "import json; from rl import cost_model as c; print(json.dumps(c.describe()))"],
                         cwd=REPO, env=task_env("fingerprint"), capture_output=True, text=True).stdout.strip().splitlines()
    try:
        return json.loads(out[-1])
    except (ValueError, IndexError):
        return {}


def verify_data_manifest() -> Dict:
    """The ablation must run on exactly Experiment 10's instances: compare every size/split with the manifest the
    Exp 10 wrote when it launched (data/rerun26/DATA_MANIFEST.json). Raises when anything differs."""
    recorded = json.loads((DATA_ROOT / "DATA_MANIFEST.json").read_text())
    checked: Dict[str, Dict] = {}
    for size in ("small", "medium", "large"):
        for split in ("train", "test"):
            now = _split_entry(size, split)
            was = recorded["sizes"][size][split]
            if now != was:
                raise RuntimeError(f"data changed since Experiment 10: {size}/{split} {now} != {was}")
            checked[f"{size}/{split}"] = {"instances": now["instances"], "sha256_prefix": now["sha256_of_all_csv"][:16]}
    return {"manifest": str(DATA_ROOT / "DATA_MANIFEST.json"), "written_by_commit": recorded["git"]["commit"],
            "all_splits_identical": True, "splits": checked}


def balanced_groups(costs: List[float], n: int) -> List[List[int]]:
    """Split instance indices into n groups of near-equal predicted cost (longest first)."""
    n = max(1, min(n, len(costs)))
    bins = [[0.0, []] for _ in range(n)]
    for idx in sorted(range(len(costs)), key=lambda i: -costs[i]):
        b = min(bins, key=lambda x: x[0])
        b[0] += costs[idx]
        b[1].append(idx)
    return [sorted(b[1]) for b in bins]


# ----------------------------------------------------------------------------- disk guard
MIN_FREE_GB = 120.0  # do not start new tasks below this (running ones continue); the queue resumes by itself


def free_gb() -> float:
    """Free space of the volume holding output/ and logs/ (the external SSD); 0 if it is not reachable."""
    try:
        return shutil.disk_usage(REPO / "output").free / 1e9
    except OSError:
        return 0.0


# ----------------------------------------------------------------------------- tasks
@dataclass
class Task:
    kind: str                      # ref | train | eval | merge
    tag: str
    size: str
    minutes: float                 # predicted duration (ordering / ETA only)
    deps: List[str] = field(default_factory=list)
    optional: bool = False
    command: List[str] = field(default_factory=list)
    run_id: str = ""
    out_dir: Optional[Path] = None
    done_file: Optional[Path] = None
    meta: Dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.kind}:{self.tag}"

    def done(self) -> bool:
        return bool(self.done_file and self.done_file.exists())


def _common(size: str, indices: Optional[List[int]] = None, train_seed: int = SEED) -> List[str]:
    """Shared command line. `indices` are positions in the full sorted test set (SizeData.orig), `train_seed` the model's seed;
    the evaluation seed is always EVAL_SEED, the seed in the keys of the reference caches."""
    cmd = [PY, "scripts/run_experiment_rl_improvement_mvp.py", "--sizes", size,
           "--eval-seeds", ",".join(str(s) for s in _eval_seeds()), "--max-iterations", "300", "--seed", str(train_seed),
           "--baseline-action-module", BASELINE_MODULE, "--force-overwrite"]
    if indices is None:
        cmd += ["--datasets-per-size", str(N_TEST_BY_SIZE.get(size, N_TEST))]
    else:
        cmd += ["--dataset-indices", ",".join(str(i) for i in indices)]
    return cmd


def _observed_ref_minutes() -> Dict[str, float]:
    """Durations of Experiment 10's reference chunks (same chunking, same 4-process load): a far better ETA for the
    ablation than the cost model, which overestimated the large chunks by ~1.6x."""
    try:
        text = RERUN_EVENTS.read_text()
    except OSError:
        return {}
    return {m.group(1): float(m.group(2))
            for m in re.finditer(r"END\s+ref\s+(reference__\S+)\s+rc=0\s+([\d.]+)min", text)}


def build_tasks(data: Dict[str, SizeData], alt_sizes: List[str], controls: bool) -> List[Task]:
    tasks: List[Task] = []
    observed = _observed_ref_minutes() if REFS_ONLY and not SMOKE else {}
    for size in SIZES:
        sd = data[size]
        k = sd.predicted_k()
        cap = OPERATOR_LOG_RESTARTS[size]
        cap_args = ["--operator-log-restarts", str(cap)] if cap is not None else []
        merged_cache = CACHE_DIR / f"cache_{size}_seed{EVAL_SEED}.json"

        def orig(group: List[int], sd: SizeData = sd) -> List[int]:
            return [sd.orig[i] for i in group]

        # reference chunks (Kisialiou + adaptive baseline)
        ref_tags = []
        for ci, group in enumerate(balanced_groups([x * REF_RATIO[size] / 60 for x in k], REFERENCE_CHUNKS[size])):
            tag = f"reference__{size}__c{ci + 1:02d}"
            part = CACHE_DIR / f"{size}_part{ci + 1:02d}.json"
            cmd = _common(size, orig(group)) + ["--baseline-kisialiou-only", "--baseline-kisialiou-cache", str(part),
                                          "--run-tag", tag] + cap_args + (["--eval-runtime-reference-restarts", str(REF_RESTARTS)] if REF_RESTARTS else [])
            minutes = observed.get(tag, sum(k[i] * REF_RATIO[size] for i in group) / 60)
            tasks.append(Task("ref", tag, size, minutes, [], False, cmd,
                              f"{PREFIX}__{tag}", REPO / "output" / f"{PREFIX}__{tag}", part,
                              {"instances": [sd.names[i] for i in group], "part": str(part), "merged_cache": str(merged_cache)}))
            ref_tags.append(f"ref:{tag}")
        if REFS_ONLY or REFS_SEEDS_ONLY:
            continue

        # trained models: main (Exp 8 reward) and alt (Exp 9 best reward)
        variants = [(axis, reward, False, ts) for axis, reward in MAIN_REWARDS for ts in TRAIN_SEEDS[size]]  # one model per reward arm and training seed
        if size in alt_sizes:
            variants += [("alt", "alns_score_time_v1", True, ts) for ts in ALT_SEEDS.get(size, (SEED,))]
        for axis, reward, optional, tseed in variants:
            tseed += OLD_TRAIN_SEED_OFFSET.get(axis, 0)
            jtag = f"{axis}__{reward}__{size}__s{tseed}"
            train_dir = REPO / "output" / f"{TRAIN_PREFIX or PREFIX}__{jtag}__train"
            cmd = _common(size, None, tseed) + ["--action-module", REF["action"], "--state-module", REF["state"],
                                   "--reward-module", reward, "--train-timesteps", str(TIMESTEPS),
                                   "--ent-coef", "0.01", "--run-tag", f"{jtag}__train"]
            tasks.append(Task("train", f"{jtag}__train", size,
                              TRAIN_MIN[(size, "alt" if axis == "alt" else "main")] * TIMESTEPS / 200_000 if not SMOKE else 3, [], optional,
                              cmd, f"{TRAIN_PREFIX or PREFIX}__{jtag}__train", train_dir,
                              train_dir / "model" / "ppo_rl_improvement_mvp.zip",
                              {"reward": reward, **({"env": {"PSVPP_GENERATED_ROOT": str(REPO / "data" / "exp12_validation_t65" / "generated"),
                                                             "PSVPP_PROCESSED_ROOT": str(REPO / "data" / "exp12_validation_t65" / "processed" / "alns")}}
                                                    if axis in OLD_TRAIN_AXES else {})}))
            model = train_dir / "model" / "ppo_rl_improvement_mvp.zip"
            ratio_kind = "alt" if axis == "alt" else "main"
            shard_tags = []
            for si, group in enumerate(balanced_groups([k[i] * eval_ratio(size, sd.visits[i], ratio_kind) / 60
                                                         for i in range(len(k))], EVAL_SHARDS[size])):
                stag = f"{jtag}__sh{si + 1:02d}"
                sdir = REPO / "output" / f"{PREFIX}__{stag}"
                cmd = _common(size, orig(group), tseed) + ["--action-module", REF["action"], "--state-module", REF["state"],
                                              "--reward-module", reward, "--run-eval", "--resume", "--skip-cache-copy",
                                              "--baseline-kisialiou-cache", str(merged_cache), "--skip-training",
                                              "--model-path", str(model), "--run-tag", stag] + cap_args + (["--stochastic-check"] if STOCHASTIC_EVAL else []) + (["--sample-actions"] if SAMPLED_EVAL else [])
                mins = sum(k[i] * eval_ratio(size, sd.visits[i], ratio_kind) for i in group) / 60
                tasks.append(Task("eval", stag, size, mins, ref_tags + [f"train:{jtag}__train"], optional, cmd,
                                  f"{PREFIX}__{stag}", sdir, sdir / "summary.json",
                                  {"instances": [sd.names[i] for i in group], "job": jtag}))
                shard_tags.append(f"eval:{stag}")
            tasks.append(Task("merge", jtag, size, 1.0, shard_tags, optional, [], f"{PREFIX}__{jtag}",
                              REPO / "output" / f"{PREFIX}__{jtag}", REPO / "output" / f"{PREFIX}__{jtag}" / "summary.json",
                              {"shards": shard_tags}))

        # fixed-mix control per model: its average action mix on training instances, played without looking at the state
        for axis, reward, optional, tseed in (variants if MIX_CONTROL and controls else []):
            jtag = f"{axis}__{reward}__{size}__s{tseed}"
            model = REPO / "output" / f"{TRAIN_PREFIX or PREFIX}__{jtag}__train" / "model" / "ppo_rl_improvement_mvp.zip"
            mix = model.with_name("action_mix.json")
            tasks.append(Task("mix", f"{jtag}__mix", size, 5.0, [f"train:{jtag}__train"], False,
                              [PY, "scripts/estimate_action_mix.py", "--model", str(model), "--size", size, "--seed", str(tseed),
                               "--episodes", "4" if SMOKE else "60", "--out", str(mix)],
                              f"{PREFIX}__{jtag}__mix", mix.parent, mix, {}))
            ctag = f"control__mix__{size}__s{tseed}"
            shard_tags = []
            for si, group in enumerate(balanced_groups([k[i] * eval_ratio(size, sd.visits[i], "ctrl") / 60
                                                         for i in range(len(k))], EVAL_SHARDS[size])):
                stag = f"{ctag}__sh{si + 1:02d}"
                sdir = REPO / "output" / f"{PREFIX}__{stag}"
                cmd = _common(size, orig(group), tseed) + ["--action-module", REF["action"], "--state-module", REF["state"],
                                              "--reward-module", reward, "--run-eval", "--resume", "--skip-cache-copy",
                                              "--baseline-kisialiou-cache", str(merged_cache), "--policy", "mix",
                                              "--mix-path", str(mix), "--run-tag", stag] + cap_args
                mins = sum(k[i] * eval_ratio(size, sd.visits[i], "ctrl") for i in group) / 60
                tasks.append(Task("eval", stag, size, mins, ref_tags + [f"mix:{jtag}__mix"], False, cmd, f"{PREFIX}__{stag}",
                                  sdir, sdir / "summary.json", {"instances": [sd.names[i] for i in group], "job": ctag}))
                shard_tags.append(f"eval:{stag}")
            tasks.append(Task("merge", ctag, size, 1.0, shard_tags, False, [], f"{PREFIX}__{ctag}",
                              REPO / "output" / f"{PREFIX}__{ctag}", REPO / "output" / f"{PREFIX}__{ctag}" / "summary.json",
                              {"shards": shard_tags}))

        # uniform random control: the same action space and loop, no learning
        if RANDOM_CONTROL and controls:
            ctag = f"control__random__{size}__s{SEED}"
            shard_tags = []
            for si, group in enumerate(balanced_groups([k[i] * eval_ratio(size, sd.visits[i], "ctrl") / 60
                                                         for i in range(len(k))], EVAL_SHARDS[size])):
                stag = f"{ctag}__sh{si + 1:02d}"
                sdir = REPO / "output" / f"{PREFIX}__{stag}"
                cmd = _common(size, orig(group)) + ["--action-module", REF["action"], "--state-module", REF["state"],
                                              "--reward-module", MAIN_REWARDS[0][1], "--run-eval", "--resume", "--skip-cache-copy",
                                              "--baseline-kisialiou-cache", str(merged_cache), "--policy", "random",
                                              "--run-tag", stag] + cap_args
                mins = sum(k[i] * eval_ratio(size, sd.visits[i], "ctrl") for i in group) / 60
                tasks.append(Task("eval", stag, size, mins, ref_tags, False, cmd, f"{PREFIX}__{stag}", sdir,
                                  sdir / "summary.json", {"instances": [sd.names[i] for i in group], "job": ctag}))
                shard_tags.append(f"eval:{stag}")
            tasks.append(Task("merge", ctag, size, 1.0, shard_tags, False, [], f"{PREFIX}__{ctag}",
                              REPO / "output" / f"{PREFIX}__{ctag}", REPO / "output" / f"{PREFIX}__{ctag}" / "summary.json",
                              {"shards": shard_tags}))

        # fixed-configuration controls: RL's collapsed triples without RL
        for ctl in (CONTROLS[size] if controls else ()):
            jtag = f"control__{CONTROL_PREFIX}_{ctl}__{size}__s{EVAL_SEED}"
            shard_tags = []
            ckind = "ctrl_reloc" if ctl == "reloc" else "ctrl"
            for si, group in enumerate(balanced_groups([k[i] * eval_ratio(size, sd.visits[i], ckind) / 60
                                                         for i in range(len(k))], EVAL_SHARDS[size])):
                stag = f"{jtag}__sh{si + 1:02d}"
                sdir = REPO / "output" / f"{PREFIX}__{stag}"
                cmd = _common(size, orig(group)) + ["--action-module", REF["action"], "--state-module", REF["state"],
                                              "--reward-module", "delta_cost_v9", "--run-eval", "--resume", "--skip-cache-copy",
                                              "--baseline-kisialiou-cache", str(merged_cache), "--policy", "fixed",
                                              "--fixed-action", str(FIXED_TRIPLES[ctl]), "--run-tag", stag,
                                              ] + (["--operator-log-restarts", str(CONTROL_LOG_RESTARTS[size])]
                                                   if CONTROL_LOG_RESTARTS[size] is not None else [])
                mins = sum(k[i] * eval_ratio(size, sd.visits[i], ckind) for i in group) / 60
                tasks.append(Task("eval", stag, size, mins, ref_tags, False, cmd, f"{PREFIX}__{stag}", sdir,
                                  sdir / "summary.json", {"instances": [sd.names[i] for i in group], "job": jtag}))
                shard_tags.append(f"eval:{stag}")
            tasks.append(Task("merge", jtag, size, 1.0, shard_tags, False, [], f"{PREFIX}__{jtag}",
                              REPO / "output" / f"{PREFIX}__{jtag}", REPO / "output" / f"{PREFIX}__{jtag}" / "summary.json",
                              {"shards": shard_tags}))
    return tasks


# ----------------------------------------------------------------------------- execution state
_lock = threading.Lock()
_state: Dict[str, Dict] = {}   # task name -> {phase, started, finished, attempt}
_started = time.time()


def _event(text: str) -> None:
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    with _lock:
        with EVENTS_PATH.open("a") as fh:
            fh.write(f"{datetime.now().isoformat(timespec='seconds')} {text}\n")


def _git() -> Dict:
    deployed = REPO / "GIT_COMMIT"   # written by scripts/server/deploy.sh: the server has no .git
    if not (REPO / ".git").exists() and deployed.exists():
        text = deployed.read_text()
        return {"commit": text.split()[1] if text.startswith("commit:") else None, "deploy_record": text}
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()
    info = {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "status_porcelain": run("status", "--porcelain").splitlines()}
    deployed = REPO / "GIT_COMMIT"  # a server copy has no .git: scripts/server/deploy.sh writes this file next to the sources
    if not info["commit"] and deployed.exists():
        lines = deployed.read_text().splitlines()
        match = re.match(r"commit: (\w+) \((.*)\)", lines[0]) if lines else None
        if match:
            info["commit"], info["branch"] = match.group(1), match.group(2)
        info["status_porcelain"] = lines[lines.index("uncommitted changes:") + 1:] if "uncommitted changes:" in lines else []
        info["source"] = "GIT_COMMIT file of a deployed copy (no .git)"
    return info


def _set(name: str, **kw) -> None:
    with _lock:
        _state.setdefault(name, {}).update(kw)


def _running_pids(task: Task) -> List[int]:
    """Processes of this task started by an earlier queue (a restarted runner must not duplicate them)."""
    out = subprocess.run(["pgrep", "-f", "--", f"--run-tag {task.tag}( |$)"], capture_output=True, text=True).stdout
    return [int(x) for x in out.split() if int(x) != os.getpid()]


def run_subprocess_task(task: Task) -> bool:
    log_path = QUEUE_DIR / f"{task.tag}.log"
    pids = _running_pids(task)
    if pids:
        _set(task.name, phase="run", started=time.time(), attempt=1)
        _event(f"ADOPT {task.kind:5s} {task.tag}: already running (pids {pids}); waiting for it to finish")
        while _running_pids(task):
            time.sleep(30)
        if _task_complete(task):
            _event(f"END   {task.kind:5s} {task.tag} (adopted process)")
            return True
        _event(f"FAIL  {task.kind:5s} {task.tag}: adopted process ended without a result; starting it again")
    for attempt in (1, 2):
        _set(task.name, phase="run", started=time.time(), attempt=attempt)
        _event(f"START {task.kind:5s} {task.tag} attempt={attempt}")
        with log_path.open("a") as log:
            log.write(f"\n===== {datetime.now().isoformat(timespec='seconds')} attempt {attempt}: {' '.join(task.command)}\n")
            log.flush()
            rc = subprocess.call(task.command, cwd=REPO, env=task_env(task.run_id, task.meta.get("env")), stdout=log, stderr=subprocess.STDOUT)
        ok = rc == 0 and _task_complete(task)
        _event(f"{'END  ' if ok else 'FAIL '} {task.kind:5s} {task.tag} rc={rc} "
               f"{(time.time() - _state[task.name]['started']) / 60:.1f}min")
        if ok:
            return True
    return False


def _task_complete(task: Task) -> bool:
    if task.kind == "train":
        manifest = task.out_dir / "run_manifest.json"
        try:
            return task.done() and "finished_at" in json.loads(manifest.read_text())
        except (OSError, ValueError):
            return False
    if task.kind == "ref":
        try:
            return len(json.loads(task.done_file.read_text())) >= len(task.meta["instances"]) * len(_eval_seeds())
        except (OSError, ValueError):
            return False
    return task.done()


_export_lock = threading.Lock()


def merge_reference(size: str, tasks: List[Task]) -> None:
    chunks = [t for t in tasks if t.kind == "ref" and t.size == size]
    target = Path(chunks[0].meta["merged_cache"])
    merged_instances = None
    with _lock:  # _event() takes this lock too: no events inside the block
        if not all(_task_complete(c) for c in chunks):
            return
        if not target.exists():
            merged: Dict[str, object] = {}
            for c in chunks:
                merged.update(json.loads(c.done_file.read_text()))
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(merged))
            tmp.replace(target)
            merged_instances = len(merged)
    if merged_instances is not None:
        _event(f"REFERENCE {size} merged: {merged_instances} instances -> {target}")
    if REFS_ONLY or EXPORT_REFERENCES:
        with _export_lock:
            if not (REPO / "output" / f"{PREFIX}__reference__{size}" / "summary.json").exists():
                try:
                    export_reference_results(size, json.loads(target.read_text()), chunks)
                except Exception as exc:  # noqa: BLE001 -- the merged cache is the source of truth; never fail the task over the export
                    _event(f"FAIL  export of {size} reference results: {exc!r}")
            if EXPORT_REFERENCES:
                try:
                    freeze_reference(size, target)
                except Exception as exc:  # noqa: BLE001
                    _event(f"FAIL  freezing the {size} reference cache: {exc!r}")


def freeze_reference(size: str, target: Path) -> None:
    """Pristine read-only copy of a merged reference cache plus its SHA-256 and provenance, in frozen/ next to the cache.

    The evaluation tasks read the merged cache in place; the frozen copy (made before any evaluation starts, since they depend
    on the references) is what later experiments and the thesis refer to, and a difference to the merged cache shows an
    accidental change (checked at the end of the queue). The reference results are the budget of every instance: with the same
    data, machine type and engine they never need to be computed again."""
    frozen = CACHE_DIR / "frozen"
    frozen.mkdir(parents=True, exist_ok=True)
    copy = frozen / target.name
    manifest_path = frozen / "FROZEN_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if copy.exists() and target.name in manifest:
        return
    if copy.exists():
        copy.chmod(0o644)
    shutil.copy2(target, copy)
    content = json.loads(copy.read_text())
    manifest[target.name] = {
        "size": size, "instances": len(content), "eval_seed": list(_eval_seeds()), "baseline_action_module": BASELINE_MODULE,
        "sha256": hashlib.sha256(copy.read_bytes()).hexdigest(), "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "machine": {"platform": platform.platform(), "cpu_count": os.cpu_count()}, "git_commit": _git()["commit"],
        "note": "budget of every instance = search CPU seconds of Kisialiou's reference run on THIS machine type under "
                f"{PREFIX}'s constant load; reuse only with the same data, engine and a comparable machine",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    copy.chmod(0o444)
    _event(f"FROZEN {size}: {copy} (sha256 {manifest[target.name]['sha256'][:16]}..., {len(content)} instances)")


def check_frozen_references() -> None:
    """End of the queue: the caches the evaluations read must still equal the frozen copies."""
    manifest_path = CACHE_DIR / "frozen" / "FROZEN_MANIFEST.json"
    if not manifest_path.exists():
        return
    for name in json.loads(manifest_path.read_text()):
        live, frozen = CACHE_DIR / name, CACHE_DIR / "frozen" / name
        try:
            same = json.loads(live.read_text()) == json.loads(frozen.read_text())
        except (OSError, ValueError):
            same = False
        _event(f"REFERENCE CHECK {name}: {'identical to the frozen copy' if same else 'DIFFERS from the frozen copy -- use frozen/'}")


def export_reference_results(size: str, merged: Dict[str, object], chunks: List[Task]) -> None:
    """Standard result files of the reference-only run (old-pool ablation), one folder per size:
    results.csv (one row per instance and method), restart_results.csv, summary.json, run_manifest.json."""
    out = REPO / "output" / f"{PREFIX}__reference__{size}"
    out.mkdir(parents=True, exist_ok=True)
    rows: List[Dict] = []
    restart_rows: List[Dict] = []
    for key in sorted(merged):
        dataset, seed = key.rsplit("__seed", 1)
        entry = merged[key]
        budget = float(entry["kisialiou"]["search_cpu_seconds"])
        for mode in ("kisialiou", "baseline"):
            e = entry[mode]
            rr = e["restart_rows"]
            best = min(rr, key=lambda r: float(r["best_cost"]))
            before = sum(float(r["search_cpu_seconds"]) for r in rr[:rr.index(best)])
            rows.append({
                "dataset": dataset, "size": size, "seed": int(seed), "mode": mode, "action_module": BASELINE_MODULE,
                "initial_cost": e["initial_cost"], "best_cost": e["best_cost"],
                "improvement_pct": (e["initial_cost"] - e["best_cost"]) / e["initial_cost"] * 100.0,
                "search_cpu_seconds": e["search_cpu_seconds"], "solver_runtime_seconds": e["solver_runtime_seconds"],
                "wall_runtime_seconds": e["wall_runtime_seconds"], "runtime_target_seconds": budget, "restarts": len(rr),
                "initial_num_vessels_used": best["initial_num_vessels_used"], "best_num_vessels_used": best["best_num_vessels_used"],
                "best_num_voyages": best["best_num_voyages"],
                "time_to_best_search_seconds": before + float(best["time_to_best_search_seconds"]),
            })
            for r in rr:
                restart_rows.append({"dataset": dataset, "seed": int(seed), "mode": mode,
                                     **{k: v for k, v in r.items() if k != "dataset_path"}})
    for name, data_rows in (("results.csv", rows), ("restart_results.csv", restart_rows)):
        with (out / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data_rows[0]))
            writer.writeheader()
            writer.writerows(data_rows)
    (out / "results.json").write_text(json.dumps(rows, indent=2))
    summary = {}
    for mode in ("kisialiou", "baseline"):
        m_rows = [r for r in rows if r["mode"] == mode]
        summary[mode] = {"instances": len(m_rows),
                         "mean_improvement_pct": sum(r["improvement_pct"] for r in m_rows) / len(m_rows),
                         "mean_restarts": sum(r["restarts"] for r in m_rows) / len(m_rows),
                         "mean_search_cpu_seconds": sum(float(r["search_cpu_seconds"]) for r in m_rows) / len(m_rows),
                         "mean_best_vessels": sum(float(r["best_num_vessels_used"]) for r in m_rows) / len(m_rows)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    manifests = []
    for c in chunks:
        try:
            m = json.loads((c.out_dir / "run_manifest.json").read_text())
        except (OSError, ValueError):
            m = {}
        manifests.append({"run_id": c.run_id, "output_dir": str(c.out_dir), "log_dir": str(REPO / "logs" / c.run_id),
                          "command": m.get("command"), "created_at": m.get("created_at"),
                          "finished_at": m.get("finished_at"), "instances": c.meta["instances"]})
    (out / "run_manifest.json").write_text(json.dumps({
        "kind": "merged_reference_oldpool_ablation" if REFS_ONLY else "merged_reference", "size": size, "created_at": datetime.now().isoformat(),
        "baseline_action_module": BASELINE_MODULE, "rows": len(rows), "instances": len(merged),
        "merged_cache": chunks[0].meta["merged_cache"], "chunks": manifests, "git": _git()}, indent=2))
    _event(f"EXPORT {size}: {len(rows)} result rows, {len(restart_rows)} restart rows -> {out}")


def _load_experiment_script():
    spec = importlib.util.spec_from_file_location("exp_script", REPO / "scripts" / "run_experiment_rl_improvement_mvp.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO))
    spec.loader.exec_module(module)
    return module


def merge_shards(task: Task) -> bool:
    """Combine the evaluation shards of one job into a standard output folder (results, summary, manifest)."""
    out = task.out_dir
    out.mkdir(parents=True, exist_ok=True)
    shard_dirs = [REPO / "output" / f"{PREFIX}__{s.split(':', 1)[1]}" for s in task.meta["shards"]]
    rows: List[Dict] = []
    for d in shard_dirs:
        rows.extend(json.loads((d / "results.json").read_text()))
    rows.sort(key=lambda r: (str(r["dataset"]), str(r["mode"]), int(r.get("seed", 0) or 0)))
    (out / "results.json").write_text(json.dumps(rows, indent=2))
    with (out / "results.csv").open("w", newline="") as handle:
        fields: List[str] = []
        for r in rows:
            for key in r:
                if key not in fields:
                    fields.append(key)
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    # restart rows: union of columns, streamed
    fields = []
    for d in shard_dirs:
        with (d / "restart_results.csv").open(newline="") as handle:
            for key in next(csv.reader(handle)):
                if key not in fields:
                    fields.append(key)
    with (out / "restart_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for d in shard_dirs:
            with (d / "restart_results.csv").open(newline="") as src:
                for row in csv.DictReader(src):
                    writer.writerow(row)
    module = _load_experiment_script()
    summary = module.compute_summary(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    manifests = []
    for d in shard_dirs:
        m = json.loads((d / "run_manifest.json").read_text())
        manifests.append({"run_id": m.get("run_id"), "output_dir": str(d), "log_dir": m.get("log_dir"),
                          "command": m.get("command"), "created_at": m.get("created_at"),
                          "finished_at": m.get("finished_at"), "instances": len(m["resolved"]["test_paths"])})
    first = json.loads((shard_dirs[0] / "run_manifest.json").read_text())
    merged_manifest = {
        "kind": "merged_evaluation", "job": task.tag, "created_at": datetime.now().isoformat(),
        "rows": len(rows), "instances": len({r["dataset"] for r in rows}),
        "shards": manifests,
        "cli_args_of_first_shard": first.get("cli_args"),
        "resolved_of_first_shard": {k: v for k, v in first.get("resolved", {}).items() if k != "test_paths"},
        "git": first.get("git"), "runtime": first.get("runtime"),
    }
    (out / "run_manifest.json").write_text(json.dumps(merged_manifest, indent=2))
    _event(f"MERGE {task.tag}: {len(rows)} rows from {len(shard_dirs)} shards")
    return True


def run_task(task: Task, all_tasks: List[Task]) -> None:
    if _task_complete(task):
        if task.kind == "ref":
            merge_reference(task.size, all_tasks)
        _set(task.name, phase="done", finished=time.time())
        return
    if task.kind == "merge":
        _set(task.name, phase="run", started=time.time())
        try:
            ok = merge_shards(task)
        except Exception as exc:  # noqa: BLE001
            _event(f"FAIL  merge {task.tag}: {exc!r}")
            ok = False
        _set(task.name, phase="done" if ok else "failed", finished=time.time())
        return
    ok = run_subprocess_task(task)
    if ok and task.kind == "ref":
        merge_reference(task.size, all_tasks)  # before "done": evaluations wait on the merged cache
    _set(task.name, phase="done" if ok else "failed", finished=time.time())


# ----------------------------------------------------------------------------- load fillers
FILLER_CODE = "import os\np = os.getppid()\nwhile os.getppid() == p:\n    sum(range(200000))"
_fillers: List[subprocess.Popen] = []


def _busy_job_processes() -> int:
    out = subprocess.run(["ps", "-Ao", "stat=,command="], capture_output=True, text=True).stdout
    return sum(1 for line in out.splitlines()
               if ("run_experiment_rl_improvement_mvp.py" in line or "estimate_action_mix.py" in line)
               and not line.lstrip().startswith("T"))


def _budgeted_running() -> bool:
    with _lock:
        return any(st.get("phase") == "run" and (n.startswith("ref:") or n.startswith("eval:")) for n, st in _state.items())


def filler_loop(stop: threading.Event, workers: int) -> None:
    while not stop.is_set():
        want = max(0, workers - _busy_job_processes()) if _budgeted_running() else 0
        _fillers[:] = [f for f in _fillers if f.poll() is None]
        while len(_fillers) < want:
            _fillers.append(subprocess.Popen([PY, "-c", FILLER_CODE], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        while len(_fillers) > want:
            _fillers.pop().kill()
        stop.wait(3)
    for f in _fillers:
        f.kill()


def probe_loop(stop: threading.Event, interval_s: int = 1800) -> None:
    """Log the CPU time of a fixed piece of search work every 30 min (machine-speed drift record)."""
    path = QUEUE_DIR / "speed_probe.csv"
    if not path.exists():
        header = subprocess.run([PY, "scripts/timing/speed_probe.py", "--header"], cwd=REPO, capture_output=True, text=True).stdout
        path.write_text(header)
    while not stop.is_set():
        busy = _busy_job_processes() + len([f for f in _fillers if f.poll() is None])
        out = subprocess.run([PY, "scripts/timing/speed_probe.py", "--busy", str(busy)], cwd=REPO,
                             env=task_env("probe"), capture_output=True, text=True).stdout.strip()
        if out:
            with path.open("a") as fh:
                fh.write(out.splitlines()[-1] + "\n")
        stop.wait(interval_s)


# ----------------------------------------------------------------------------- status
def _tail(path: Path, nbytes: int = 30000) -> str:
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(fh.tell() - nbytes, 0))
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _progress(task: Task) -> str:
    if task.kind == "train":
        hits = re.findall(r"total_timesteps\s*\|\s*(\d+)", _tail(QUEUE_DIR / f"{task.tag}.log"))
        return f"{min(int(hits[-1]) / TIMESTEPS, 1.0) * 100:.0f}% of {TIMESTEPS // 1000}k steps" if hits else "starting"
    if task.kind == "eval":
        try:
            p = json.loads((task.out_dir / "progress.json").read_text())
            return f"{p.get('done')}/{p.get('total')} instances"
        except (OSError, ValueError):
            return "starting"
    if task.kind == "ref":
        try:
            return f"{len(json.loads(task.done_file.read_text()))}/{len(task.meta['instances'])} instances"
        except (OSError, ValueError):
            return "starting"
    return ""


def _partial_results_rows(tasks: List[Task]) -> List[str]:
    """One row per evaluation job from the shards' partial_rows.jsonl (written after every instance)."""
    jobs: Dict[str, List[Task]] = {}
    for t in tasks:
        if t.kind == "eval":
            jobs.setdefault(t.meta["job"], []).append(t)
    out: List[str] = []
    modes = ("rl_improvement_mvp", "baseline", "kisialiou")
    for job, shards in sorted(jobs.items()):
        by: Dict[str, Dict[str, float]] = {}
        for t in shards:
            try:
                text = (t.out_dir / "partial_rows.jsonl").read_text()
            except OSError:
                continue
            for line in text.splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue  # a line being written right now
                by.setdefault(str(r["dataset"]), {})[str(r["mode"])] = float(r["best_cost"])
        full = [d for d in by.values() if all(m in d for m in modes)]
        total = sum(len(t.meta["instances"]) for t in shards)
        if not full:
            out.append(f"| {job} | 0/{total} | | | | | |")
            continue
        ratio = {m: sum(d[m] / min(d[x] for x in modes) for d in full) / len(full) for m in modes}

        def wtl(other: str) -> str:
            w = sum(1 for d in full if d[modes[0]] < d[other] - 1e-9)
            lo = sum(1 for d in full if d[modes[0]] > d[other] + 1e-9)
            return f"{w}/{len(full) - w - lo}/{lo}"

        out.append(f"| {job} | {len(full)}/{total} | {ratio[modes[0]]:.4f} | {ratio[modes[1]]:.4f} | {ratio[modes[2]]:.4f} | "
                   f"{wtl('kisialiou')} | {wtl('baseline')} |")
    return out


def _oldpool_status_lines() -> List[str]:
    """Ablation table for the status file, computed by the analysis script from the part caches (memoised by mtime)."""
    try:
        module = sys.modules.get("analyze_oldpool_ablation")
        if module is None:
            spec = importlib.util.spec_from_file_location("analyze_oldpool_ablation", REPO / "scripts" / "analyze_oldpool_ablation.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules["analyze_oldpool_ablation"] = module
            spec.loader.exec_module(module)
        return module.status_lines(CACHE_DIR)
    except Exception as exc:  # noqa: BLE001 -- the status file must never take the queue down
        return [f"(results table unavailable: {exc!r})"]


def write_status(tasks: List[Task], workers: int) -> None:
    with _lock:
        states = {n: dict(s) for n, s in _state.items()}
    counts = {"done": 0, "run": 0, "failed": 0}
    rows, remaining = [], 0.0
    for t in tasks:
        st = states.get(t.name, {})
        phase = st.get("phase", "queued")
        if phase in counts:
            counts[phase] += 1
        if phase == "run" and t.kind != "merge":
            elapsed = (time.time() - st["started"]) / 60
            rows.append(f"| {t.name} | {t.size} | running (attempt {st.get('attempt', 1)}) | {elapsed:.0f} min | {_progress(t)} |")
            remaining += max(t.minutes - elapsed, 0.0)
        elif phase not in ("done", "failed"):
            remaining += t.minutes
    eta_h = remaining / max(workers, 1) / 60
    lines = [f"# Experiment {12 if EXP12 else 11 if EXP11 else 10} — status ({PREFIX})", "",
             f"Updated {datetime.now():%Y-%m-%d %H:%M:%S} · queue running {(time.time() - _started) / 3600:.1f} h · "
             f"**{counts['done']}/{len(tasks)} tasks done**, {counts['run']} running, "
             f"{len(tasks) - sum(counts.values())} queued, {counts['failed']} failed", "",
             f"SSD free: {free_gb():.0f} GB (new tasks pause below {MIN_FREE_GB:.0f} GB)", "",
             f"Rough ETA for everything: ~{eta_h:.1f} h (≈ {(datetime.now() + timedelta(hours=eta_h)):%a %d %b %H:%M}) from "
             f"predicted task durations / {workers} workers; refines as tasks finish.", "",
             "## Running", "", "| task | size | state | elapsed | progress |", "|---|---|---|---|---|"]
    lines += rows or ["| — | | | | |"]
    if REFS_ONLY:
        lines += ["", "## Results so far (old pool = this run; first-fit pool = Experiment 10's references; finished instances only)", ""]
        lines += _oldpool_status_lines()
    else:
        lines += ["", "## Results so far (finished instances of every evaluation job, updated as instances finish)", "",
                  "Mean ratio to the best of the three methods on each finished instance (1.0000 = best); policy = the job's "
                  "trained model or fixed control. W/T/L = per-instance best-cost wins/ties/losses of the policy.", "",
                  "| job | instances | policy | baseline | Kisialiou | W/T/L vs Kisialiou | W/T/L vs baseline |", "|---|---|---|---|---|---|---|"]
        lines += _partial_results_rows(tasks)
    failed = [t.name for t in tasks if states.get(t.name, {}).get("phase") == "failed"]
    lines += ["", "## Failures", "", ", ".join(failed) if failed else "none", "",
              f"Event log: `{EVENTS_PATH.relative_to(REPO)}` · per-task logs: `{QUEUE_DIR.relative_to(REPO)}/`"]
    STATUS_PATH.write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------- scheduler
def schedule(tasks: List[Task], workers: int) -> None:
    by_name = {t.name: t for t in tasks}
    children: Dict[str, List[str]] = {t.name: [] for t in tasks}
    for t in tasks:
        for d in t.deps:
            children[d].append(t.name)
    level: Dict[str, float] = {}

    def lv(n: str) -> float:
        if n not in level:
            level[n] = by_name[n].minutes + max((lv(c) for c in children[n]), default=0.0)
        return level[n]

    for t in tasks:
        lv(t.name)
    stop = threading.Event()
    threading.Thread(target=filler_loop, args=(stop, workers), daemon=True).start()
    threading.Thread(target=probe_loop, args=(stop, 120 if SMOKE else 1800), daemon=True).start()
    threads: Dict[str, threading.Thread] = {}
    last_status = 0.0
    low_disk_reported = False
    try:
        while True:
            with _lock:
                phases = {n: s.get("phase") for n, s in _state.items()}
            running = [n for n, th in threads.items() if th.is_alive()]
            pending = [t for t in tasks if t.name not in threads]
            if not pending and not running:
                break
            ready = []
            for t in pending:
                dep_phases = [phases.get(d) for d in t.deps]
                if any(p == "failed" for p in dep_phases):
                    _set(t.name, phase="failed")
                    _event(f"BLOCKED {t.name}: a dependency failed")
                    threads[t.name] = threading.Thread(target=lambda: None)
                    threads[t.name].start()
                elif all(p == "done" for p in dep_phases):
                    ready.append(t)
            # required work first, then optional work, each by highest level first
            ready.sort(key=lambda t: (t.optional, SIZE_RANK[t.size] if REFS_ONLY else 0, -level[t.name]))
            free = workers - len([n for n in running if by_name[n].kind != "merge"])
            disk_ok = free_gb() >= MIN_FREE_GB
            if not disk_ok and not low_disk_reported:
                _event(f"PAUSED: only {free_gb():.0f} GB free on the SSD (< {MIN_FREE_GB:.0f}); no new tasks until space is freed")
                low_disk_reported = True
            elif disk_ok and low_disk_reported:
                _event(f"RESUMED: {free_gb():.0f} GB free on the SSD")
                low_disk_reported = False
            for t in ready:
                if t.kind != "merge" and (free <= 0 or not disk_ok):
                    continue
                th = threading.Thread(target=run_task, args=(t, tasks), daemon=True)
                threads[t.name] = th
                _set(t.name, phase="run", started=time.time())
                th.start()
                if t.kind != "merge":
                    free -= 1
            if time.time() - last_status > 60:
                write_status(tasks, workers)
                last_status = time.time()
            time.sleep(5)
    finally:
        write_status(tasks, workers)
        stop.set()


def write_queue_manifest(tasks: List[Task], args: argparse.Namespace, data: Dict[str, SizeData]) -> None:
    if QUEUE_MANIFEST.exists():  # a later stage (e.g. the second reward) must not overwrite the record of the earlier one
        QUEUE_MANIFEST.replace(QUEUE_MANIFEST.with_name(f"{QUEUE_MANIFEST.stem}.prev_{datetime.now():%Y%m%d_%H%M%S}.json"))
    manifest = {
        "kind": "experiment_13_queue" if EXP13 else "experiment_12_queue" if EXP12 else "experiment_11_queue" if EXP11 else "experiment_8_rerun_queue", "prefix": PREFIX, "created_at": datetime.now().isoformat(),
        "arguments": vars(args), "git": _git(),
        "machine": {"platform": platform.platform(), "python": PY, "cpu_count": os.cpu_count(), "workers": args.workers},
        "protocol": {
            "time_budget": f"search CPU time of Kisialiou's {REF_RESTARTS or 5} reference restarts (x 300 iterations); RL charged native per-decision cost",
            "baseline_action_module": BASELINE_MODULE,
            "constant_load": f"{args.workers} busy processes whenever a reference/evaluation task runs",
            "seed": SEED, "train_seeds": TRAIN_SEEDS, "eval_seeds": list(_eval_seeds()), "train_timesteps": TIMESTEPS, "ent_coef": 0.01,
            "progress_horizon": 300, "experiment_11": EXP11, "experiment_12": EXP12, "action_module": REF["action"],
            "state_module": REF["state"], "main_rewards": MAIN_REWARDS, "action_module": REF["action"], "mix_control": MIX_CONTROL, "random_control": RANDOM_CONTROL, "reference_restarts": REF_RESTARTS or 5, "train_prefix": TRAIN_PREFIX or PREFIX,
            "policy_eval": "sampled actions" if SAMPLED_EVAL else "greedy" + (" + sampled (mode rl_improvement_mvp_stochastic)" if STOCHASTIC_EVAL else ""), "n_test_by_size": N_TEST_BY_SIZE, "test_stride": TEST_STRIDE,
            "export_and_freeze_references": EXPORT_REFERENCES,
            "operator_log_restarts": OPERATOR_LOG_RESTARTS, "n_test_per_size": N_TEST,
            "control_log_restarts": CONTROL_LOG_RESTARTS, "trajectory_log": TRAJECTORY_LOG,
            "controls": {s: list(CONTROLS[s]) for s in CONTROLS} if not args.no_controls else {},
            "alt_sizes": args.alt_sizes,
        },
        "data": {"generated_root": str(GENERATED), "processed_root": str(PROCESSED),
                 "manifest": str(DATA_ROOT / "DATA_MANIFEST.json")},
        "tasks": [{"name": t.name, "kind": t.kind, "size": t.size, "optional": t.optional, "deps": t.deps,
                   "predicted_minutes": round(t.minutes, 1), "run_id": t.run_id,
                   "output_dir": str(t.out_dir) if t.out_dir else None,
                   "log_dir": str(REPO / "logs" / t.run_id), "command": " ".join(t.command), "meta": t.meta}
                  for t in tasks],
    }
    if REFS_ONLY:
        manifest["kind"] = "experiment_8_rerun_oldpool_ablation_queue"
        manifest["protocol"] = {
            "purpose": "isolate what first-fit insertion did to the references: Kisialiou ALNS + adaptive baseline with the "
                       "ORIGINAL repair pool (no first-fit) on Experiment 10's instances",
            "baseline_action_module": BASELINE_MODULE,
            "pool": "3 destroy x 3 repair (deep_greedy_rank_1, k_regret_2, k_regret_3), shared by the adaptive baseline and Kisialiou",
            "time_budget": "the original reference protocol, unchanged: Kisialiou runs 5 restarts x 300 iterations and its search "
                           "CPU time is the budget of the plain adaptive ALNS baseline (no improvement operators) on that instance. "
                           "No reference to the RL runs: the old pool defines its own (shorter or longer) budget",
            "constant_load": f"{args.workers} busy processes whenever a reference chunk runs",
            "engine_horizon": f"PSVPP_ENGINE_HORIZON={LEGACY_ENGINE_HORIZON}: the horizon Experiment 10 ran with (300-iteration restarts "
                              "against 1000); the engine takes the restart length by default since 2026-11-03",
            "fuel_price": f"PSVPP_FUEL_PRICE={LEGACY_FUEL_PRICE} NOK/t: the price of Experiment 10; the main line's default is the original "
                          "fuel-to-charter ratio at the current charter (rl/cost_model.py)",
            "seed": SEED, "n_test_per_size": N_TEST, "operator_log_restarts": OPERATOR_LOG_RESTARTS,
            "compare_with": {"first_fit_references": str(RERUN_CACHE_DIR), "rl_models": "output/rerun26__main__delta_cost_v9__<size>__s42",
                             "analysis": "python scripts/analyze_oldpool_ablation.py"},
        }
        manifest["data_verification"] = DATA_CHECK
        manifest["engine"] = ENGINE_INFO
    QUEUE_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    QUEUE_MANIFEST.write_text(json.dumps(manifest, indent=2))


def simulate(tasks: List[Task], workers: int, scale: float = 1.0) -> tuple:
    """List-schedule the predicted durations (the runner's own priority rule): (finish days, process hours)."""
    by_name = {t.name: t for t in tasks}
    children = {t.name: [] for t in tasks}
    for t in tasks:
        for d in t.deps:
            children[d].append(t.name)
    level: Dict[str, float] = {}

    def lv(n: str) -> float:
        if n not in level:
            level[n] = by_name[n].minutes + max((lv(c) for c in children[n]), default=0.0)
        return level[n]

    done, running, now, free = {}, [], 0.0, workers
    pending = {t.name for t in tasks}
    busy = sum(t.minutes for t in tasks if t.kind != "merge") * scale
    while pending or running:
        ready = sorted((n for n in pending if all(d in done for d in by_name[n].deps)),
                       key=lambda n: (by_name[n].optional, -lv(n)))
        for n in ready:
            if by_name[n].kind != "merge" and free <= 0:
                continue
            pending.discard(n)
            heapq.heappush(running, (now + by_name[n].minutes * scale, n))
            if by_name[n].kind != "merge":
                free -= 1
        if not running:
            break
        now, n = heapq.heappop(running)
        done[n] = now
        if by_name[n].kind != "merge":
            free += 1
    return now / 60 / 24, busy / 60


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--alt-sizes", default="", help="sizes that also train/evaluate the alns_score_time_v1 model (comma list)")
    parser.add_argument("--no-controls", action="store_true", help="skip the fixed-configuration controls")
    parser.add_argument("--smoke", action="store_true", help="tiny end-to-end check with its own prefix")
    parser.add_argument("--list", action="store_true", help="print the plan and predicted durations, execute nothing")
    parser.add_argument("--status", action="store_true", help="print the status file")
    parser.add_argument("--prepare-data-only", action="store_true")
    parser.add_argument("--oldpool-ablation", action="store_true",
                        help="reference chunks only, with the baselines' original repair pool (adaptive_weighted_v1, no first-fit), "
                             "on Experiment 10's test instances; with --smoke: 2 small instances under its own prefix")
    parser.add_argument("--exp11", action="store_true",
                        help="Experiment 11: corrected engine and new cost model on fresh data (data/exp11), 3 training seeds on small/medium, "
                             "FCR and VNR controls, 50/50/10 test instances, capped operator logs + cost traces, frozen references; "
                             "with --smoke: 2 small instances under its own prefix")
    parser.add_argument("--exp13", action="store_true",
                        help="the final experiment: corrected engine, heterogeneous fleet, features_v4, 1 training seed, evaluation seeds "
                             "42-44 for references, RL and the fixed-mix control; with --smoke: 2 small instances")
    parser.add_argument("--exp12", action="store_true",
                        help="Experiment 12: RL picks an improvement sequence from a library of 11 (destroy + repair fixed to random + first-fit), "
                             "three reward arms, 1M steps, evaluated against Experiment 11's frozen references; with --smoke: 2 small instances")
    parser.add_argument("--sampled-eval", action="store_true",
                        help="evaluate the trained policies with sampled actions instead of greedy ones; the result stays in mode rl_improvement_mvp "
                             "(recorded in the queue manifest). The observation holds the previous improvement and reward, so a greedy policy repeats "
                             "whatever it picks at the first step of a restart: validation 2026-11-12 gave swap-only play for most models")
    parser.add_argument("--stochastic-eval", action="store_true",
                        help="evaluate every trained model twice, greedy (mode rl_improvement_mvp) and with sampled actions (rl_improvement_mvp_stochastic): "
                             "the observation holds the previous improvement and reward, so a greedy policy repeats whatever it picks at the first step of a restart")
    parser.add_argument("--extra-large", action="store_true",
                        help="with --exp12: the other 40 of the 50 large test instances (own references, prefix exp12x), evaluated with the models of the final run "
                             "(training seeds from --large-train-seeds; a missing model is trained into the exp12 folders)")
    parser.add_argument("--action-space", default="",
                        help="with --exp12: another action space (e.g. op_triple_v2) instead of the improvement library, everything else as in the Experiment 12 package "
                             "(controlled action-space comparison; prefix exp12t for op_triple_v2, no fixed controls); with --extra-large: the other 40 large instances for "
                             "the models of that action space (queue prefix exp12tx, models under exp12t)")
    parser.add_argument("--reference-restarts", type=int, default=0,
                        help="with --exp12: Kisialiou's reference run uses N restarts instead of 5, i.e. N/5 times the CPU budget for every method; own references, "
                             "prefix exp12b<N>, the trained models of the final run")
    parser.add_argument("--baseline-seed", type=int, default=0,
                        help="with --exp12: ONLY the Kisialiou and adaptive references with this evaluation seed on all 50/50/50 test instances (prefix exp12r<seed>)")
    parser.add_argument("--sampled-reeval", action="store_true",
                        help="with --exp11: evaluate the trained models of Experiment 11 again with sampled actions (prefix exp11s, Experiment 11's models and frozen references)")
    parser.add_argument("--cfg-test", action="store_true",
                        help="with --exp12: the fallback design, train on Experiment 11's 65 instances per size and test on fresh replicates of the same 13 configs "
                             "(data/exp12_cfg, small 52 / medium 52 / large 13), own references, prefix exp12cfg")
    parser.add_argument("--validation", default="", metavar="TAG",
                        help="with --exp12: development run on data/exp12_validation (small, 1 seed, own references, no controls), prefix exp12val_<TAG>; "
                             "e.g. --validation 200k, then --validation 1m --train-timesteps 1000000 (the references are shared)")
    parser.add_argument("--train-timesteps", type=int, default=0, help="PPO training steps of every model (default: the configuration's)")
    parser.add_argument("--sizes", default="", help="restrict to these sizes (comma list), e.g. small,medium")
    parser.add_argument("--train-seeds", default="", help="training seeds of the small and medium models (comma list)")
    parser.add_argument("--large-train-seeds", default="", help="training seeds of the large model (comma list)")
    parser.add_argument("--arms", default="", help="with --exp12: train only these reward arms (comma list of r1, r2, r3; default all)")
    parser.add_argument("--alt-seeds", default="", help="training seeds of the second reward's models (all sizes in --alt-sizes; comma list)")
    parser.add_argument("--operator-log-restarts", type=int, default=None,
                        help="per-iteration operator logs only for the first N restarts of every reference/evaluation episode, all sizes "
                             "(default: the per-size tables above). Restart summaries are always complete")
    parser.add_argument("--control-log-restarts", type=int, default=None,
                        help="the same for the fixed-configuration controls (default: the per-size table above)")
    parser.add_argument("--trajectory-log", action="store_true",
                        help="keep a compact cost trace of every restart (trajectory_*.jsonl.gz next to the operator logs)")
    args = parser.parse_args()
    if args.exp13:
        _configure_exp13(smoke=args.smoke)
    elif args.oldpool_ablation:
        _configure_oldpool(smoke=args.smoke)
    elif args.exp12:
        _configure_exp12(smoke=args.smoke, validation_tag=args.validation, cfg_test=args.cfg_test, extra_large=args.extra_large)
        modes = [bool(args.validation), bool(args.cfg_test), bool(args.extra_large) or bool(args.action_space), bool(args.reference_restarts), bool(args.baseline_seed)]
        if sum(modes) > 1:
            parser.error("--validation, --cfg-test, --extra-large / --action-space, --reference-restarts and --baseline-seed exclude each other (--extra-large and --action-space can be combined)")
        if args.action_space:
            _apply_action_space(args.action_space)
        if args.reference_restarts:
            _apply_reference_restarts(args.reference_restarts)
        if args.baseline_seed:
            _apply_baseline_seed(args.baseline_seed)
    elif args.exp11:
        _configure_exp11(smoke=args.smoke)
        if args.sampled_reeval:
            _apply_sampled_reeval()
            args.alt_sizes = args.alt_sizes or "small,medium,large"
    elif args.smoke:
        _configure_smoke()
        args.alt_sizes = args.alt_sizes or "small"
    global TRAJECTORY_LOG, SIZES, TIMESTEPS, STOCHASTIC_EVAL, SAMPLED_EVAL
    STOCHASTIC_EVAL = bool(args.stochastic_eval)
    SAMPLED_EVAL = bool(args.sampled_eval) or bool(args.sampled_reeval) or EXP13
    if (args.validation or args.cfg_test or args.extra_large or args.action_space or args.reference_restarts or args.baseline_seed) and not args.exp12:
        parser.error("--validation, --cfg-test, --extra-large, --action-space, --reference-restarts and --baseline-seed belong to --exp12")
    if args.sampled_reeval and not args.exp11:
        parser.error("--sampled-reeval belongs to --exp11")
    if sum(bool(x) for x in (args.validation, args.cfg_test, args.extra_large)) > 1:
        parser.error("--validation, --cfg-test and --extra-large exclude each other")
    TRAJECTORY_LOG = TRAJECTORY_LOG or bool(args.trajectory_log)
    if args.train_timesteps:
        TIMESTEPS = args.train_timesteps
    if EXP12 and not SMOKE and not VALIDATION and not (args.list or args.status or args.prepare_data_only) \
            and not (CACHE_DIR / "frozen" / "FROZEN_MANIFEST.json").exists():
        parser.error(f"Experiment 12 reuses Experiment 11's frozen references, not found: {CACHE_DIR / 'frozen'} (run Experiment 11 first, "
                     "on the same machine type)")
    if args.sizes:
        wanted = [s for s in args.sizes.split(",") if s]
        if any(s not in ("small", "medium", "large") for s in wanted):
            parser.error("--sizes takes small, medium, large")
        # keeps the scheduling order (longest chain first); Experiment 12 starts with small and medium only, --sizes may widen it to large
        pool = ('large', 'medium', 'small') if (EXP12 and not SMOKE and not VALIDATION) else (("medium", "small") if PREFIX.startswith("exp12val_") else SIZES)
        SIZES = tuple(s for s in pool if s in wanted)
    for key, raw in (("small", args.train_seeds), ("medium", args.train_seeds), ("large", args.large_train_seeds)):
        if raw:
            TRAIN_SEEDS[key] = tuple(int(x) for x in raw.split(",") if x)
    if args.arms:
        wanted_arms = [a for a in args.arms.split(",") if a]
        known = MAIN_REWARDS + EXTRA_ARMS
        if not EXP12 or any(a not in [axis for axis, _ in known] for a in wanted_arms):
            parser.error("--arms belongs to --exp12 and takes " + ", ".join(axis for axis, _ in known))
        MAIN_REWARDS[:] = [m for m in known if m[0] in wanted_arms]
    if args.alt_seeds:
        for key in ("small", "medium", "large"):
            ALT_SEEDS[key] = tuple(int(x) for x in args.alt_seeds.split(",") if x)
    for caps, value in ((OPERATOR_LOG_RESTARTS, args.operator_log_restarts), (CONTROL_LOG_RESTARTS, args.control_log_restarts)):
        if value is not None:
            if value < 0:
                parser.error("log restart caps must be >= 0")
            for size in caps:
                caps[size] = value
    if args.status:
        print(STATUS_PATH.read_text() if STATUS_PATH.exists() else "no status file yet")
        return
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    data = ensure_data()
    if REFS_ONLY:
        DATA_CHECK.update(verify_data_manifest())
        ENGINE_INFO.update(engine_fingerprint())
    elif not args.list:   # a dry run (--list) must not overwrite the manifest of a running or finished queue
        write_data_manifest(data)
    if args.prepare_data_only:
        print("data ready:", {s: len(d.names) for s, d in data.items()})
        return
    alt_sizes = [s for s in args.alt_sizes.split(",") if s]
    tasks = build_tasks(data, alt_sizes, controls=not args.no_controls)
    if not args.list:
        write_queue_manifest(tasks, args, data)
    if args.list:
        for t in tasks:
            print(f"{t.name:70s} {t.size:6s} {t.minutes / 60:7.2f} h  {'optional' if t.optional else ''}")
        for scale in (0.8, 1.0, 1.4):
            days, hours = simulate(tasks, args.workers, scale)
            print(f"scale x{scale}: process-hours {hours:.0f}, scheduled finish {days:.2f} days")
        return
    _event(f"QUEUE START workers={args.workers} tasks={len(tasks)} prefix={PREFIX} alt={alt_sizes} controls={not args.no_controls}")
    schedule(tasks, args.workers)
    states = {t.name: _state.get(t.name, {}).get("phase") for t in tasks}
    manifest = json.loads(QUEUE_MANIFEST.read_text())
    manifest["finished_at"] = datetime.now().isoformat()
    manifest["outcome"] = states
    QUEUE_MANIFEST.write_text(json.dumps(manifest, indent=2))
    if EXPORT_REFERENCES:
        check_frozen_references()
    _event(f"QUEUE END done={sum(1 for v in states.values() if v == 'done')}/{len(tasks)}")


if __name__ == "__main__":
    main()
