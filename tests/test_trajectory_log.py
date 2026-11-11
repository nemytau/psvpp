#!/usr/bin/env python3
"""Tests for the compact restart cost traces (rl/trajectory_log.py, added 2026-11-11).

The file-format tests need nothing. The environment tests need the Rust extension built from this commit
(`cd rust_alns && maturin develop --release`) and a processed small test instance (data/processed/alns or $PSVPP_PROCESSED_ROOT):

    python tests/test_trajectory_log.py        (or: python -m unittest tests.test_trajectory_log)
"""

import glob
import gzip
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rl import trajectory_log  # noqa: E402


def _steps(n, start=1000.0):
    best = start
    steps = []
    for i in range(n):
        current = start - i * 3.0 + (7.0 if i % 4 == 0 else 0.0)
        best = min(best, current)
        steps.append({"current_cost": current, "best_cost": best, "search_cpu_ns": 2_000_000, "num_vessels_used": 3 + (i % 2)})
    return steps


class FileFormatTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        trajectory_log._STARTED.clear()

    def tearDown(self):
        self._tmp.cleanup()
        os.environ.pop(trajectory_log.TRAJECTORY_LOG_ENV, None)

    def test_record_has_one_entry_per_iteration_and_a_running_cpu_clock(self):
        rec = trajectory_log.build_record(3, 1234.56, _steps(5), init_search_cpu_ns=1_000_000)
        self.assertEqual((rec["restart"], rec["n"], rec["initial"]), (3, 5, 1234.6))
        for key in ("cost", "best", "cpu", "vessels"):
            self.assertEqual(len(rec[key]), 5)
        self.assertEqual(rec["cpu"], [0.003, 0.005, 0.007, 0.009, 0.011])  # init 1 ms, then +2 ms per iteration
        self.assertTrue(all(a >= b for a, b in zip(rec["best"], rec["best"][1:])))

    def test_members_append_and_read_back_in_order_and_the_first_write_truncates(self):
        path = trajectory_log.trajectory_path(self.dir, "mode", "small", "inst__seed42")
        self.assertEqual(path.name, "trajectory_mode__small__inst__seed42.jsonl.gz")
        path.write_bytes(gzip.compress(b'{"stale": true}\n'))  # left behind by a crashed earlier attempt
        for restart in (5, 6, 7):
            trajectory_log.append_restart(path, trajectory_log.build_record(restart, 10.0, _steps(4)))
        self.assertEqual([r["restart"] for r in trajectory_log.read_trajectories(path)], [5, 6, 7])  # stale line gone

    def test_no_identity_no_file_and_the_switch(self):
        self.assertIsNone(trajectory_log.trajectory_path(self.dir, None, "small", "x"))
        self.assertIsNone(trajectory_log.trajectory_path(self.dir, "m", "small", None))
        self.assertFalse(trajectory_log.enabled())
        for on in ("1", "true", "YES"):
            os.environ[trajectory_log.TRAJECTORY_LOG_ENV] = on
            self.assertTrue(trajectory_log.enabled())
        os.environ[trajectory_log.TRAJECTORY_LOG_ENV] = "0"
        self.assertFalse(trajectory_log.enabled())

    def test_a_restart_is_small(self):
        path = self.dir / "t.jsonl.gz"
        trajectory_log.append_restart(path, trajectory_log.build_record(0, 5e6, _steps(300, start=5e6)))
        self.assertLess(path.stat().st_size, 6000)  # 300 iterations x 4 series, gzip


def _instance():
    for root in filter(None, [os.environ.get("PSVPP_PROCESSED_ROOT"), str(ROOT / "data" / "processed" / "alns")]):
        hits = sorted(glob.glob(os.path.join(root, "small", "test", "*", "")))
        if hits:
            return hits[0].rstrip("/")
    raise unittest.SkipTest("no processed small test instance found")


class EnvironmentTraceTest(unittest.TestCase):
    ITERATIONS = 30

    def setUp(self):
        try:
            import rust_alns_py  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest(f"rust_alns_py not importable: {exc}")
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        trajectory_log._STARTED.clear()

    def tearDown(self):
        self._tmp.cleanup()
        os.environ.pop(trajectory_log.TRAJECTORY_LOG_ENV, None)

    def _restart(self, restart_id, *, logging=False):
        from rl.rl_alns_environment import ALNSEnvironment

        path = _instance()
        env = ALNSEnvironment(
            problem_instance=path, max_iterations=self.ITERATIONS, seed=42 + restart_id, problem_instance_paths=[path],
            problem_sampling_strategy="round_robin", enable_operator_logging=logging, operator_logging_mode="reinforcement_learning",
            operator_logging_mode_label="mode", operator_logging_size="small", operator_logging_dataset_name="inst__seed42",
            operator_logging_restart_id=restart_id, operator_logging_stable_filename=True, operator_logging_dir=str(self.dir),
        )
        env.reset(seed=42 + restart_id, options={"problem_path": path})
        for _ in range(self.ITERATIONS):
            _, _, done, truncated, _ = env.step(0)
            if done or truncated:
                break
        stats = env.get_episode_statistics()
        env.close()
        return stats

    def test_trace_matches_the_environments_own_statistics_for_every_restart(self):
        os.environ[trajectory_log.TRAJECTORY_LOG_ENV] = "1"
        stats = [self._restart(0), self._restart(1)]
        files = sorted(self.dir.glob("trajectory_*.jsonl.gz"))
        self.assertEqual([f.name for f in files], ["trajectory_mode__small__inst__seed42.jsonl.gz"])
        records = list(trajectory_log.read_trajectories(files[0]))
        self.assertEqual([r["restart"] for r in records], [0, 1])
        for rec, st in zip(records, stats):
            self.assertEqual(rec["n"], st["total_iterations"])
            self.assertEqual(len(rec["cost"]), rec["n"])
            self.assertAlmostEqual(rec["best"][-1], st["best_cost"], delta=0.06)
            self.assertAlmostEqual(rec["cost"][0], st["cost_history"][0], delta=0.06)
            self.assertAlmostEqual(rec["cpu"][-1], st["search_cpu_seconds"][-1], delta=1e-4)
            self.assertTrue(all(a >= b for a, b in zip(rec["best"], rec["best"][1:])))
            self.assertTrue(all(a <= b for a, b in zip(rec["cpu"], rec["cpu"][1:])))
            self.assertTrue(all(isinstance(v, int) for v in rec["vessels"]))

    def test_off_by_default_and_it_does_not_change_the_search(self):
        plain = self._restart(0)
        self.assertEqual(list(self.dir.glob("trajectory_*")), [])
        os.environ[trajectory_log.TRAJECTORY_LOG_ENV] = "1"
        traced = self._restart(0)
        self.assertEqual(len(list(self.dir.glob("trajectory_*"))), 1)
        self.assertEqual(plain["cost_history"], traced["cost_history"])
        self.assertEqual(plain["best_cost_history"], traced["best_cost_history"])

    def test_restarts_with_operator_logging_are_traced_too(self):
        os.environ[trajectory_log.TRAJECTORY_LOG_ENV] = "1"
        self._restart(0, logging=True)
        self.assertEqual(len(list(self.dir.glob("trajectory_*.jsonl.gz"))), 1)
        self.assertEqual(len(list(self.dir.glob("operator_usage_*.csv"))), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
