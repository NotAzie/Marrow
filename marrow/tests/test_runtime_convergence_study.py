import unittest

from marrow.envs.catalyst_lab import CatalystLabEnv
from marrow.research.runtime_convergence_study import (
    MODES,
    _ReverseActionOrderEnv,
    _wilson_interval,
    run_study,
)


class TestRuntimeConvergenceStudy(unittest.TestCase):
    def test_wilson_interval_handles_zero_events(self):
        lower, upper = _wilson_interval(0, 10)

        self.assertEqual(lower, 0.0)
        self.assertAlmostEqual(upper, 0.2775, places=4)

    def test_study_runs_every_mode_on_shared_seed(self):
        result = run_study(seed_start=31, replications=1, environments=("causal_lab",))

        self.assertEqual(result["protocol"]["seeds"], [31])
        self.assertTrue(result["protocol"]["shared_seeds_across_modes"])
        self.assertEqual(
            [comparison["mode"] for comparison in result["comparisons"]],
            list(MODES),
        )
        for comparison in result["comparisons"]:
            self.assertEqual(comparison["environment"], "causal_lab")
            self.assertEqual(comparison["summary"]["episode_count"], 1)
            self.assertEqual(comparison["episodes"][0]["seed"], 31)
            self.assertIn("destroyed_wilson95", comparison["summary"])

    def test_study_rejects_empty_replications(self):
        with self.assertRaisesRegex(ValueError, "replications"):
            run_study(replications=0)

    def test_persistent_sequence_uses_seed_clustered_intervals(self):
        result = run_study(
            seed_start=31,
            replications=2,
            environments=("catalyst_lab",),
            episodes_per_organism=2,
        )

        self.assertFalse(result["protocol"]["cold_restart_between_episodes"])
        self.assertTrue(result["protocol"]["cognitive_checkpoint_after_each_episode"])
        self.assertEqual(result["protocol"]["variations"], [0, 1])
        for comparison in result["comparisons"]:
            self.assertEqual(len(comparison["episodes"]), 4)
            self.assertIsNone(comparison["summary"]["destroyed_wilson95"])
            self.assertEqual(len(comparison["summary"]["by_episode_index"]), 2)
            self.assertEqual(comparison["summary"]["agent_count"], 2)

    def test_cold_restart_sequence_reloads_persisted_organism(self):
        result = run_study(
            seed_start=31,
            replications=1,
            environments=("catalyst_lab",),
            episodes_per_organism=2,
            cold_restart_between_episodes=True,
        )

        self.assertTrue(result["protocol"]["cold_restart_between_episodes"])
        self.assertTrue(result["protocol"]["cognitive_checkpoint_after_each_episode"])
        self.assertEqual(result["protocol"]["variations"], [0, 1])
        for comparison in result["comparisons"]:
            self.assertEqual(len(comparison["episodes"]), 2)
            self.assertEqual(
                [episode["episode_index"] for episode in comparison["episodes"]],
                [0, 1],
            )

    def test_study_can_reverse_action_order_adversarially(self):
        result = run_study(
            seed_start=31,
            replications=1,
            environments=("catalyst_lab",),
            reverse_actions=True,
        )

        self.assertTrue(result["protocol"]["reverse_action_order"])
        self.assertEqual(len(result["comparisons"]), len(MODES))

    def test_reverse_action_order_persists_after_transitions(self):
        base_env = CatalystLabEnv()
        env = _ReverseActionOrderEnv(base_env)
        try:
            observation, _ = env.reset(seed=31, options={"variation": 0, "regime": "train"})
            self.assertEqual(observation["legal_actions"], list(env.legal_actions()))

            result = env.step_result("scan batch_0")

            self.assertEqual(
                result.observation.legal_actions,
                env.legal_actions(),
            )
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
