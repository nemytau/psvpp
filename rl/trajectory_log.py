"""Compact cost traces of ALNS restarts (added 2026-11-11).

The per-iteration operator-usage CSVs (rl/operator_usage_logger.py) write three rows of 31 columns per iteration and
reached 124 GB for Experiment 10, so long runs cap them to the first N restarts of every episode
(`--operator-log-restarts`). This module keeps what is cheap and still wanted for EVERY restart: the cost trajectory.

One gzip member (one JSON line) is appended per restart to
    <operator_logging_dir>/trajectory_<mode_label>__<size>__<dataset_name>.jsonl.gz
with   restart, n, initial, cost[], best[], cpu[], vessels[]   (one entry per iteration):
    cost     cost of the current solution after the iteration
    best     cost of the best solution of the restart after the iteration
    cpu      cumulative search CPU seconds of the restart after the iteration (the clock the budgets use)
    vessels  vessels used by the current solution
A restart costs about 2 KB compressed (a 300-iteration restart), i.e. under 1% of its operator-usage rows.

Switched on by PSVPP_TRAJECTORY_LOG=1 (scripts/run_exp8_rerun.py --trajectory-log sets it for its tasks). Off by default.
The trace is written by ALNSEnvironment.close(), after the restart's search, so it is not part of any measured search time.
Read it with `read_trajectories(path)`.
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

TRAJECTORY_LOG_ENV = "PSVPP_TRAJECTORY_LOG"

# files this process has already started: the first write truncates (an instance interrupted by a crash is redone from its
# first restart), later writes append one more gzip member.
_STARTED: set = set()


def enabled() -> bool:
    return os.environ.get(TRAJECTORY_LOG_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def trajectory_path(output_dir: Any, mode_label: Optional[str], size: Optional[str], dataset_name: Optional[str]) -> Optional[Path]:
    """File of one (mode, size, dataset) combination; None when the caller gave no identity (e.g. training environments)."""
    if not (mode_label and size and dataset_name):
        return None
    return Path(output_dir) / f"trajectory_{mode_label}__{size}__{dataset_name}.jsonl.gz"


def build_record(restart_id: Optional[int], initial_cost: float, steps: Sequence[Dict[str, Any]], init_search_cpu_ns: int = 0) -> Dict[str, Any]:
    """Trace of one restart from the environment's episode_history (one dict per iteration)."""
    cumulative_ns = int(init_search_cpu_ns or 0)
    cpu: List[float] = []
    for step in steps:
        cumulative_ns += int(step.get("search_cpu_ns", 0) or 0)
        cpu.append(round(cumulative_ns / 1e9, 4))
    vessels = [step.get("num_vessels_used") for step in steps]
    return {
        "restart": restart_id,
        "n": len(steps),
        "initial": round(float(initial_cost), 1),
        "cost": [round(float(step["current_cost"]), 1) for step in steps],
        "best": [round(float(step["best_cost"]), 1) for step in steps],
        "cpu": cpu,
        "vessels": [int(v) if v is not None else None for v in vessels],
    }


def append_restart(path: Path, record: Dict[str, Any]) -> None:
    key = str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "ab" if key in _STARTED else "wb", compresslevel=6) as handle:
        handle.write((json.dumps(record, separators=(",", ":")) + "\n").encode("utf-8"))
    _STARTED.add(key)


def read_trajectories(path: Any) -> Iterator[Dict[str, Any]]:
    """Yield the restart records of a trajectory file (gzip reads the appended members as one stream)."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)
