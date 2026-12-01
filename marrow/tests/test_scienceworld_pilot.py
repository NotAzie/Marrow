"""Tests for the benchmark-only ScienceWorld demonstration heuristic."""

import unittest

from marrow.environments.scienceworld_pilot import (
    DEV_VARIATIONS,
    NearestNeighborPolicy,
    TEST_VARIATIONS,
    TRAIN_VARIATIONS,
    _report_metrics,
    _require_preregistered_fingerprint,
    manifest,
)


class ScienceWorldPilotTests(unittest.TestCase):
    def test_manifest_declares_disjoint_train_development_test_splits(self):
        report = manifest()
        train = set(report["train_variations"])
        development = set(report["development_variations"])
        test = set(report["test_variations"])

        self.assertEqual(train, set(TRAIN_VARIATIONS))
        self.assertEqual(development, set(DEV_VARIATIONS))
        self.assertEqual(test, set(TEST_VARIATIONS))
        self.assertFalse(train & development)
        self.assertFalse(train & test)
        self.assertFalse(development & test)
        self.assertIn("not a MARROW policy", report["limit"])

    def test_policy_retrieves_nearest_demonstration_only_if_action_is_valid(self):
        policy = NearestNeighborPolicy([
            {
                "observation": "The water is in the metal pot on the table.",
                "action": "move metal pot to freezer",
            },
            {
                "observation": "A thermometer is in the inventory.",
                "action": "use thermometer in inventory on water",
            },
        ], seed=7)

        action, fallback = policy.select_action(
            "The water is in the metal pot beside the freezer.",
            ["look around", "move metal pot to freezer", "open cupboard"],
        )

        self.assertEqual(action, "move metal pot to freezer")
        self.assertFalse(fallback)

    def test_policy_falls_back_to_a_valid_action_when_no_demo_action_is_legal(self):
        policy = NearestNeighborPolicy([
            {"observation": "The water is in a pot.", "action": "focus on water"},
        ], seed=7)

        action, fallback = policy.select_action(
            "The water is in a pot.",
            ["look around", "open freezer"],
        )

        self.assertIn(action, {"look around", "open freezer"})
        self.assertTrue(fallback)

    def test_policy_is_seed_reproducible_and_rejects_empty_valid_actions(self):
        demonstrations = [
            {"observation": "water in a metal pot", "action": "open freezer"},
            {"observation": "water in a metal pot", "action": "move pot to freezer"},
        ]
        first = NearestNeighborPolicy(demonstrations, seed=10)
        second = NearestNeighborPolicy(demonstrations, seed=10)
        valid = ["open freezer", "move pot to freezer"]

        self.assertEqual(
            first.select_action("water in a metal pot", valid),
            second.select_action("water in a metal pot", valid),
        )
        with self.assertRaisesRegex(ValueError, "valid_actions"):
            first.select_action("water", [])

    def test_pilot_requires_a_matching_preregistered_protocol_fingerprint(self):
        digest = "a" * 64
        _require_preregistered_fingerprint(digest, digest)
        with self.assertRaisesRegex(RuntimeError, "preregistered"):
            _require_preregistered_fingerprint(None, digest)
        with self.assertRaisesRegex(RuntimeError, "differs"):
            _require_preregistered_fingerprint("b" * 64, digest)

    def test_report_metrics_include_completion_actions_and_fallback_rate(self):
        metrics = _report_metrics({
            "rows": [
                {
                    "score": 100, "action_count": 4, "done": True,
                    "fallback_actions": 1, "invalid_actions": 0,
                },
                {
                    "score": -100, "action_count": 2, "done": False,
                    "fallback_actions": 1, "invalid_actions": 0,
                },
            ],
        })

        self.assertEqual(metrics["score_100"], 1)
        self.assertEqual(metrics["score_minus_100_rate"], 0.5)
        self.assertEqual(metrics["completed"], 1)
        self.assertEqual(metrics["mean_action_count"], 3.0)
        self.assertEqual(metrics["fallback_actions"], 2)
        self.assertAlmostEqual(metrics["fallback_action_rate"], 1 / 3, places=6)


if __name__ == "__main__":
    unittest.main()
