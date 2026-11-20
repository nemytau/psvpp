#!/usr/bin/env python3
"""Tests of the gain-size reward family of the tax sweep (rl/modules/reward.py, 2026-11-13). No Rust extension needed.

    python -m unittest tests.test_gain_time_family
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from rl.modules import reward as R  # noqa: E402
from rl.registries import REWARD_REGISTRY  # noqa: E402


def env(iteration=0, horizon=300, initial=1000.0, prev_best=900.0):
    return SimpleNamespace(initial_cost=initial, last_best_cost=prev_best, iteration=iteration, progress_horizon=horizon, max_iterations=horizon)


def result(best=890.0, ms=3.5):
    return {"best_cost": best, "search_cpu_ns": int(ms * 1e6)}


class GainTimeFamilyTests(unittest.TestCase):
    def test_tax_3e3_without_bonus_is_gain_time_v1(self):
        for it in (0, 150, 299):
            for best, ms in ((890.0, 3.5), (900.0, 3.5), (600.0, 0.0), (899.0, 40.0)):
                a = REWARD_REGISTRY["gain_time_v1"]().compute(result(best, ms), env(it))
                b = REWARD_REGISTRY[R.gain_time_family_name("3e-3", 0)]().compute(result(best, ms), env(it))
                self.assertAlmostEqual(a, b, places=12)

    def test_late_bonus_scales_the_gain_by_the_phase(self):
        r0 = REWARD_REGISTRY[R.gain_time_family_name("0", 0)]()
        r10 = REWARD_REGISTRY[R.gain_time_family_name("0", 10)]()
        base = r0.compute(result(890.0, 0.0), env(iteration=299))
        self.assertAlmostEqual(base, 20.0 * 10.0 / 1000.0, places=12)
        self.assertAlmostEqual(r10.compute(result(890.0, 0.0), env(iteration=299)), base * 11.0, places=12)      # phase 1.0
        self.assertAlmostEqual(r10.compute(result(890.0, 0.0), env(iteration=149)), base * (1.0 + 10.0 * 150 / 300), places=12)
        self.assertAlmostEqual(r10.compute(result(890.0, 0.0), env(iteration=0)), base * (1.0 + 10.0 / 300), places=12)

    def test_no_gain_no_bonus_and_the_tax_is_per_ms(self):
        r = REWARD_REGISTRY[R.gain_time_family_name("1e-3", 10)]()
        self.assertAlmostEqual(r.compute(result(900.0, 5.0), env(iteration=299)), -1e-3 * 5.0, places=12)
        self.assertAlmostEqual(REWARD_REGISTRY[R.gain_time_family_name("0", 10)]().compute(result(900.0, 500.0), env(iteration=299)), 0.0, places=12)

    def test_tax_is_capped(self):
        r = REWARD_REGISTRY[R.gain_time_family_name("3e-3", 0)]()
        self.assertAlmostEqual(r.compute(result(900.0, 1e6), env()), -1.0, places=12)

    def test_phase_uses_the_shared_horizon_not_the_episode_length(self):
        e = env(iteration=149, horizon=300)
        e.max_iterations = 200000      # an evaluation environment: the cap is huge, the restart is 300 iterations
        r = REWARD_REGISTRY[R.gain_time_family_name("0", 10)]()
        self.assertAlmostEqual(r.compute(result(890.0, 0.0), e), 0.2 * (1.0 + 10.0 * 150 / 300), places=12)

    def test_every_sweep_arm_of_the_queue_resolves(self):
        import run_exp8_rerun as q
        for axis, reward in q.EXTRA_ARMS:
            self.assertIn(reward, REWARD_REGISTRY, f"arm {axis}: reward {reward} is not registered")
        axes = [a for a, _ in q.EXTRA_ARMS]
        self.assertEqual(len(axes), len(set(axes)), "duplicate arm names")


if __name__ == "__main__":
    unittest.main()
