"""Unit tests for the pinned ScienceWorld compatibility wrapper."""

import io
import json
import os
import random
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from drrn_compat import (
    SCIENCEWORLD_VERSION,
    ScienceWorldEnv,
    load_development_variations,
    seed_rngs,
    worker_seed,
    write_development_results,
)


class ScienceWorldCompatTests(unittest.TestCase):
    def setUp(self):
        self.environment = mock.MagicMock()
        self.environment.taskName = "example-task"
        self.process = mock.MagicMock()
        self.process.stdin = io.StringIO()
        self.environment._gateway.java_process = self.process
        self.factory = mock.patch(
            "drrn_compat._ScienceWorldEnv", return_value=self.environment,
        )
        self.scienceworld = self.factory.start()
        self.addCleanup(self.factory.stop)

    def test_legacy_constructor_drops_thread_id_and_proxies_api(self):
        wrapper = ScienceWorldEnv("task", "server.jar", 75, 12)

        self.scienceworld.assert_called_once_with("task", "server.jar", 74)
        self.assertIs(wrapper.getTaskNames, self.environment.getTaskNames)

    def test_constructor_rejects_nonpositive_step_limit(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            ScienceWorldEnv("task", "server.jar", 0, 12)

    def test_reset_with_variation_loads_task_then_resets(self):
        wrapper = ScienceWorldEnv("", None, 100, 12)
        self.environment.reset.return_value = ("observation", {"score": 0})

        record = wrapper.resetWithVariation(8, "easy")

        self.environment.load.assert_called_once_with(
            "example-task", 8, "easy",
        )
        self.environment.reset.assert_called_once_with()
        self.assertEqual(record, ("observation", {"score": 0}))

    def test_shutdown_waits_and_is_idempotent(self):
        wrapper = ScienceWorldEnv("", None, 100, 12)

        wrapper.shutdown()
        wrapper.shutdown()

        self.environment.close.assert_called_once_with()
        self.process.wait.assert_called_once_with(timeout=10)
        self.assertTrue(self.process.stdin.closed)
        self.environment._obj_tree_tempdir.cleanup.assert_called_once_with()

    def test_reset_with_variation_requires_a_loaded_task(self):
        self.environment.taskName = ""
        wrapper = ScienceWorldEnv("", None, 100, 12)

        with self.assertRaisesRegex(RuntimeError, "load a task"):
            wrapper.resetWithVariation(1)

        self.environment.load.assert_not_called()
        self.environment.reset.assert_not_called()


class ReproducibilityTests(unittest.TestCase):
    def test_seed_rngs_repeats_python_numpy_and_torch_sequences(self):
        seed_rngs(731)
        expected = (
            random.random(),
            np.random.random(),
            torch.rand(1).item(),
        )

        seed_rngs(731)
        actual = (
            random.random(),
            np.random.random(),
            torch.rand(1).item(),
        )

        self.assertEqual(actual, expected)

    def test_seed_rngs_rejects_invalid_seeds(self):
        for seed in (-1, 2 ** 32, True, 1.5):
            with self.subTest(seed=seed):
                with self.assertRaises((TypeError, ValueError)):
                    seed_rngs(seed)

    def test_worker_seeds_are_distinct_and_wrap_at_numpy_limit(self):
        self.assertEqual(worker_seed(12, 0), 13)
        self.assertEqual(worker_seed(12, 1), 14)
        self.assertEqual(worker_seed(2 ** 32 - 1, 0), 0)

    def test_development_protocol_must_match_task_version_and_complete_split(self):
        protocol = {
            "scienceworld_version": SCIENCEWORLD_VERSION,
            "task_name": "task",
            "variations": [300, 301],
        }
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as file:
            json.dump(protocol, file)
            file.flush()
            self.assertEqual(
                load_development_variations(file.name, "task", [300, 301]),
                [300, 301],
            )
            with self.assertRaisesRegex(ValueError, "complete official dev split"):
                load_development_variations(file.name, "task", [300, 301, 302])
            with self.assertRaisesRegex(ValueError, "wrong task"):
                load_development_variations(file.name, "other-task")


class DevelopmentResultsTests(unittest.TestCase):
    def test_writes_ordered_episode_rows_and_declared_metrics(self):
        variations = [300, 301]
        episodes = [
            {
                "variation": 300,
                "score": 100,
                "environment_done": True,
                "steps": 5,
            },
            {
                "variation": 301,
                "score": 50,
                "environment_done": False,
                "steps": 100,
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "development_scores.json")
            result = write_development_results(
                path,
                "task",
                731,
                8,
                100,
                variations,
                episodes,
                {"steps_per_worker": 10000, "priority_fraction": 0.0},
            )

            with open(path, encoding="utf-8") as results_file:
                written = json.load(results_file)

        self.assertEqual(written, result)
        self.assertEqual(written["evaluation_set"], "dev")
        self.assertEqual(written["evaluation_variation_count"], 2)
        self.assertEqual(written["episodes"], episodes)
        self.assertEqual(written["summary"]["mean_score"], 75)
        self.assertEqual(written["summary"]["full_score_success_count"], 1)
        self.assertEqual(written["summary"]["full_score_success_rate"], 0.5)
        self.assertEqual(written["summary"]["environment_done_rate"], 0.5)
        self.assertEqual(written["summary"]["at_step_limit_rate"], 0.5)

    def test_accepts_the_documented_negative_failure_score(self):
        with tempfile.TemporaryDirectory() as directory:
            result = write_development_results(
                os.path.join(directory, "development_scores.json"),
                "task",
                731,
                8,
                100,
                [300],
                [{
                    "variation": 300,
                    "score": -100,
                    "environment_done": True,
                    "steps": 10,
                }],
                {},
            )

        self.assertEqual(result["summary"]["mean_score"], -100)

    def test_rejects_incomplete_or_invalid_episode_records(self):
        episodes = [
            {
                "variation": 300,
                "score": 50,
                "environment_done": False,
                "steps": 10,
            },
            {
                "variation": 301,
                "score": 50,
                "environment_done": False,
                "steps": 10,
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "development_scores.json")
            arguments = (
                path, "task", 731, 8, 100, [300, 301], episodes, {},
            )
            with self.assertRaisesRegex(ValueError, "one result"):
                write_development_results(*arguments[:6], episodes[:1], {})

            invalid_episodes = [dict(episode) for episode in episodes]
            invalid_episodes[1]["score"] = float("nan")
            with self.assertRaisesRegex(ValueError, "finite"):
                write_development_results(
                    path, "task", 731, 8, 100, [300, 301],
                    invalid_episodes, {},
                )


if __name__ == "__main__":
    unittest.main()
