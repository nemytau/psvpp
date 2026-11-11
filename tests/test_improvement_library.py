#!/usr/bin/env python3
"""Tests for the improvement library (Experiment 12, added 2026-11-11): engine hook, action space, environment wiring.

Needs the Rust extension built from this commit (`cd rust_alns && maturin develop --release`) and a processed small test instance
(data/processed/alns or $PSVPP_PROCESSED_ROOT):

    python tests/test_improvement_library.py        (or: python -m unittest tests.test_improvement_library)
"""

import glob
import os
import sys
import unittest
from pathlib import Path

import rust_alns_py  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rl.modules.actions import IMPROVEMENT_LIBRARY_V1, ImprovementLibraryV1ActionSpace  # noqa: E402
from rl.rl_alns_environment import ALNSEnvironment  # noqa: E402


def _instance() -> str:
    for root in filter(None, [os.environ.get("PSVPP_PROCESSED_ROOT"), str(ROOT / "data" / "processed" / "alns")]):
        hits = sorted(glob.glob(os.path.join(root, "small", "test", "*", "")))
        if hits:
            return hits[0].rstrip("/")
    raise unittest.SkipTest("no processed small test instance found")


def _interface():
    iface = rust_alns_py.RustALNSInterface()
    iface.initialize_alns(_instance(), 42)
    return iface


def _action_space() -> ImprovementLibraryV1ActionSpace:
    info = _interface().get_operator_info()
    return ImprovementLibraryV1ActionSpace(
        destroy_operators=info["destroy_operators"], repair_operators=info["repair_operators"],
        improvement_operators=info["improvement_operators"], size_bucket="small",
    )


def _costs(iterations: int, **kwargs):
    iface = _interface()
    info = iface.get_operator_info()
    fcr = info["improvement_operators"].index("fleet_and_cost_reduction_kisialiou_v1")
    out = []
    for i in range(iterations):
        result = iface.execute_iteration(
            iteration=i, destroy_operator_idx=1, repair_operator_idx=0, mode="explicit",
            **{k: ([fcr if x == "fcr" else x for x in v] if isinstance(v, list) else fcr if v == "fcr" else v) for k, v in kwargs.items()},
        )
        out.append((result["current_cost"], result["best_cost"]))
    return out


class EngineHookTest(unittest.TestCase):
    def test_no_sequence_is_the_old_behaviour(self):
        self.assertEqual(_costs(15, improvement_operator_idx="fcr"), _costs(15, improvement_operator_idx="fcr", improvement_sequence=None))

    def test_a_one_operator_sequence_equals_the_single_operator(self):
        self.assertEqual(_costs(15, improvement_operator_idx="fcr"), _costs(15, improvement_sequence=["fcr"]))

    def test_the_whole_sequence_runs_in_order_and_an_empty_one_runs_nothing(self):
        iface = _interface()
        names = iface.get_operator_info()["improvement_operators"]
        vnr, fcr = names.index("voyage_number_reduction_v1"), names.index("fleet_and_cost_reduction_kisialiou_v1")
        r = iface.execute_iteration(iteration=0, destroy_operator_idx=1, repair_operator_idx=0, mode="explicit",
                                    improvement_sequence=[vnr, fcr, vnr])
        self.assertEqual(list(r["improvement_sequence"]), [vnr, fcr, vnr])
        r = iface.execute_iteration(iteration=1, destroy_operator_idx=1, repair_operator_idx=0, mode="explicit",
                                    improvement_operator_idx=fcr, improvement_sequence=[])  # the sequence wins, even when empty
        self.assertEqual(list(r["improvement_sequence"]), [])

    def test_an_invalid_index_is_rejected(self):
        iface = _interface()
        with self.assertRaises(RuntimeError):
            iface.execute_iteration(iteration=0, destroy_operator_idx=1, repair_operator_idx=0, mode="explicit", improvement_sequence=[10_000])


class ActionSpaceTest(unittest.TestCase):
    def test_eleven_actions_fixed_pair_and_the_sequences(self):
        space = _action_space()
        self.assertEqual(space.n(), len(IMPROVEMENT_LIBRARY_V1))
        self.assertEqual(space.n(), 11)
        pairs = {space.id_to_action(a)[:2] for a in range(space.n())}
        self.assertEqual(len(pairs), 1)  # destroy and repair never change
        self.assertEqual(space.sequence_for(0), [])
        self.assertEqual(len(space.sequence_for(10)), 6)  # Kisialiou's chain
        for a, (_, names) in enumerate(IMPROVEMENT_LIBRARY_V1):
            self.assertEqual(len(space.sequence_for(a)), len(names))
        self.assertIsNone(space.id_to_action(0)[2])
        self.assertEqual(space.id_to_action(10)[2], space.sequence_for(10)[-1])  # last operator of the sequence

    def test_single_operator_entries_round_trip_and_the_rest_is_rejected(self):
        space = _action_space()
        d, r, _ = space.id_to_action(1)
        for a in (0, 1, 2, 5, 8):
            self.assertEqual(space.action_to_id(d, r, space.id_to_action(a)[2]), a)
        with self.assertRaises(ValueError):
            space.action_to_id(d + 1, r, None)
        with self.assertRaises(ValueError):
            space.sequence_for(11)


class EnvironmentWiringTest(unittest.TestCase):
    ITERATIONS = 30

    def _trajectory(self, module: str, action: int):
        path = _instance()
        env = ALNSEnvironment(problem_instance=path, max_iterations=self.ITERATIONS, seed=42, action_module=module,
                              problem_instance_paths=[path], enable_operator_logging=False, size_bucket="small")
        env.reset(seed=42, options={"problem_path": path})
        for _ in range(self.ITERATIONS):
            env.step(action)
        stats = env.get_episode_statistics()
        env.close()
        return stats["cost_history"], stats["best_cost_history"]

    def test_library_vnr_and_fcr_are_exactly_the_triples_random_firstfit_vnr_and_fcr(self):
        # op_triple_v2 index = destroy*16 + repair*4 + improvement; random = 1, first-fit = 3; VNR = 0, FCR = 1
        self.assertEqual(self._trajectory("improvement_library_v1", 2), self._trajectory("op_triple_v2", 1 * 16 + 3 * 4 + 0))
        self.assertEqual(self._trajectory("improvement_library_v1", 1), self._trajectory("op_triple_v2", 1 * 16 + 3 * 4 + 1))

    def test_every_library_action_runs_and_its_whole_sequence_is_handed_to_the_engine(self):
        class Spy:
            """Forwards everything to the real engine interface and records the arguments of execute_iteration."""

            def __init__(self, inner):
                self._inner, self.calls = inner, []

            def execute_iteration(self, **kwargs):
                self.calls.append(kwargs)
                return self._inner.execute_iteration(**kwargs)

            def __getattr__(self, name):
                return getattr(self._inner, name)

        path = _instance()
        env = ALNSEnvironment(problem_instance=path, max_iterations=self.ITERATIONS, seed=42, action_module="improvement_library_v1",
                              problem_instance_paths=[path], enable_operator_logging=False, size_bucket="small")
        env.reset(seed=42, options={"problem_path": path})
        env.alns = spy = Spy(env.alns)
        for action in range(env.action_space.n):
            _, reward, _, _, _ = env.step(action)
            self.assertTrue(hasattr(reward, "__float__"))
            call = spy.calls[-1]
            expected = env.action_impl.sequence_for(action)
            self.assertEqual(list(call["improvement_sequence"]), expected, f"action {action}")
            self.assertEqual(call["improvement_operator_idx"], expected[-1] if expected else None, f"action {action}")
            self.assertEqual(call["mode"], "explicit")
        env.close()

    def test_other_action_modules_do_not_pass_a_sequence(self):
        path = _instance()
        env = ALNSEnvironment(problem_instance=path, max_iterations=5, seed=42, action_module="op_triple_v2",
                              problem_instance_paths=[path], enable_operator_logging=False, size_bucket="small")
        env.reset(seed=42, options={"problem_path": path})
        seen = []
        real = env.alns.execute_iteration

        class Spy:
            def __init__(self, inner):
                self._inner = inner

            def execute_iteration(self, **kwargs):
                seen.append(kwargs)
                return self._inner.execute_iteration(**kwargs)

            def __getattr__(self, name):
                return getattr(self._inner, name)

        env.alns = Spy(env.alns)
        env.step(29)
        self.assertNotIn("improvement_sequence", seen[0])
        env.close()


class RewardArmsTest(unittest.TestCase):
    """Experiment 12's end-of-restart rewards (rl/modules/reward.py)."""

    ITERATIONS = 20

    def _episode(self, reward_module: str, action: int = 3):
        path = _instance()
        env = ALNSEnvironment(problem_instance=path, max_iterations=self.ITERATIONS, seed=42, action_module="improvement_library_v1",
                              reward_module=reward_module, problem_instance_paths=[path], enable_operator_logging=False,
                              size_bucket="small")
        env.reset(seed=42, options={"problem_path": path})
        rewards = []
        for _ in range(self.ITERATIONS):
            _, reward, done, _, _ = env.step(action)
            rewards.append(float(reward))
        stats = env.get_episode_statistics()
        gain = (env.initial_cost - stats["best_cost"]) / env.initial_cost
        restart_ms = (env.search_cpu_ns - env._init_search_cpu_ns) / 1e6
        env.close()
        return rewards, gain, restart_ms, done

    def test_terminal_arm_pays_only_at_the_last_step(self):
        from rl.modules.reward import TerminalTimeReward

        rewards, gain, restart_ms, done = self._episode("terminal_time_v1")
        self.assertTrue(done)
        self.assertEqual(rewards[:-1], [0.0] * (self.ITERATIONS - 1))
        expected = TerminalTimeReward.TERMINAL_WEIGHT * gain - min(TerminalTimeReward.TIME_PENALTY_PER_MS * restart_ms,
                                                                    TerminalTimeReward.MAX_TIME_PENALTY)
        self.assertAlmostEqual(rewards[-1], expected, places=6)
        self.assertGreater(gain, 0.0)

    def test_bonus_arm_is_the_score_reward_plus_a_bonus_on_the_last_step_only(self):
        from rl.modules.reward import AlnsScoreTimeTerminalReward

        base, _, _, _ = self._episode("alns_score_time_v1")
        arm, gain, _, _ = self._episode("alns_score_time_terminal_v1")
        for a, b in zip(base[:-1], arm[:-1]):
            self.assertAlmostEqual(a, b, delta=0.02)  # same search; the time tax differs only by CPU-timer noise
        self.assertAlmostEqual(arm[-1] - base[-1], AlnsScoreTimeTerminalReward.TERMINAL_WEIGHT * gain, delta=0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
