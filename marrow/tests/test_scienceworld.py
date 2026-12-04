"""Optional integration checks against the pinned ScienceWorld simulator."""

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from marrow.cognition import world_model
from marrow.environments.scienceworld import Episode
from marrow.memory import episodic

HAS_SCIENCEWORLD = importlib.util.find_spec("scienceworld") is not None


class ScienceWorldOptionalDependencyTests(unittest.TestCase):
    def test_benchmark_manifest_keeps_train_and_held_out_variations_disjoint(self):
        from marrow.environments import benchmark

        manifest = benchmark.manifest("boil")

        self.assertTrue(manifest["locked"])
        self.assertEqual(manifest["environment_version"], "1.2.3")
        train = set(manifest["train_variations"])
        held_out = set(manifest["held_out_variations"])
        self.assertFalse(train & held_out)
        self.assertEqual(train | held_out, set(range(30)))

    def test_official_manifest_validates_and_fingerprints_task_specific_metadata(self):
        from marrow.environments import benchmark

        metadata = {
            "environment_version": "1.2.3",
            "train_variations": [0, 1, 2, 3],
            "development_variations": [4, 5],
            "test_variations": [6, 7],
        }
        episode = mock.MagicMock()
        episode.__enter__.return_value = episode
        episode.benchmark_metadata.return_value = metadata
        with mock.patch(
            "marrow.environments.scienceworld.Episode", return_value=episode,
        ) as episode_factory:
            report = benchmark.official_manifest(
                "example-task", seeds=(11, 12), step_limit=75,
            )

        episode_factory.assert_called_once_with(step_limit=75)
        episode.benchmark_metadata.assert_called_once_with("example-task")
        episode.reset.assert_not_called()
        episode.step.assert_not_called()
        self.assertEqual(report["train_variations"], [0, 1, 2, 3])
        self.assertEqual(report["development_variations"], [4, 5])
        self.assertEqual(report["test_variations"], [6, 7])
        self.assertEqual(report["seeds"], [11, 12])
        repeated_episode = mock.MagicMock()
        repeated_episode.__enter__.return_value = repeated_episode
        repeated_episode.benchmark_metadata.return_value = metadata
        with mock.patch(
            "marrow.environments.scienceworld.Episode",
            return_value=repeated_episode,
        ):
            repeated = benchmark.official_manifest(
                "example-task", seeds=(11, 12), step_limit=75,
            )
        self.assertEqual(report["manifest_sha256"], repeated["manifest_sha256"])

        variants = (
            {
                "task_name": "other-task",
                "seeds": (11, 12),
                "step_limit": 75,
                "metadata": metadata,
            },
            {
                "task_name": "example-task",
                "seeds": (11, 13),
                "step_limit": 75,
                "metadata": metadata,
            },
            {
                "task_name": "example-task",
                "seeds": (11, 12),
                "step_limit": 76,
                "metadata": metadata,
            },
            {
                "task_name": "example-task",
                "seeds": (11, 12),
                "step_limit": 75,
                "metadata": {
                    **metadata,
                    "train_variations": [0, 1, 2],
                    "development_variations": [3, 4],
                    "test_variations": [5, 6, 7],
                },
            },
            {
                "task_name": "example-task",
                "seeds": (11, 12),
                "step_limit": 75,
                "metadata": {**metadata, "environment_version": "1.2.4"},
            },
        )
        for variant in variants:
            with self.subTest(variant=variant):
                changed_episode = mock.MagicMock()
                changed_episode.__enter__.return_value = changed_episode
                changed_episode.benchmark_metadata.return_value = variant["metadata"]
                with mock.patch(
                    "marrow.environments.scienceworld.Episode",
                    return_value=changed_episode,
                ):
                    changed = benchmark.official_manifest(
                        variant["task_name"],
                        seeds=variant["seeds"],
                        step_limit=variant["step_limit"],
                    )
                self.assertNotEqual(
                    report["manifest_sha256"], changed["manifest_sha256"],
                )

    def test_official_manifest_rejects_malformed_or_overlapping_splits(self):
        from marrow.environments import benchmark

        valid = {
            "environment_version": "1.2.3",
            "train_variations": [0, 1],
            "development_variations": [2],
            "test_variations": [3],
        }
        invalid_metadata = (
            {**valid, "development_variations": [1]},
            {**valid, "development_variations": [2, 2]},
            {**valid, "development_variations": [True]},
            {**valid, "test_variations": [4]},
            {**valid, "test_variations": [1_000_000_000]},
            {**valid, "train_variations": [1, 0]},
            {**valid, "test_variations": []},
            {**valid, "environment_version": ""},
        )
        for metadata in invalid_metadata:
            with self.subTest(metadata=metadata):
                episode = mock.MagicMock()
                episode.__enter__.return_value = episode
                episode.benchmark_metadata.return_value = metadata
                with mock.patch(
                    "marrow.environments.scienceworld.Episode",
                    return_value=episode,
                ):
                    with self.assertRaises(RuntimeError):
                        benchmark.official_manifest("example-task", seeds=(1,))

    def test_official_manifest_validates_seed_and_step_limit_before_environment(self):
        from marrow.environments import benchmark

        invalid = (
            {"seeds": (), "step_limit": 10},
            {"seeds": (1, 1), "step_limit": 10},
            {"seeds": (True,), "step_limit": 10},
            {"seeds": (1,), "step_limit": 0},
            {"seeds": (1,), "step_limit": True},
        )
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs):
                with mock.patch(
                    "marrow.environments.scienceworld.Episode",
                ) as episode_factory:
                    with self.assertRaises(ValueError):
                        benchmark.official_manifest("example-task", **kwargs)
                episode_factory.assert_not_called()

    def test_missing_optional_package_has_an_actionable_error(self):
        with mock.patch.dict(sys.modules, {"scienceworld": None}):
            with self.assertRaisesRegex(RuntimeError, "requirements-scienceworld.txt"):
                Episode()

    def test_record_experience_requires_a_boolean(self):
        with self.assertRaisesRegex(ValueError, "record_experience"):
            Episode(record_experience=1)

    def test_benchmark_summarizes_only_environment_owned_results(self):
        from marrow.environments import benchmark

        report = benchmark.summarize("boil", [
            {"seed": 1, "variation": 5, "score": -100, "action_count": 13, "done": True},
            {"seed": 2, "variation": 10, "score": 100, "action_count": 20, "done": True},
        ])

        self.assertEqual(report["episodes"], 2)
        self.assertEqual(report["mean_score"], 0.0)
        self.assertEqual(report["score_100"], 1)
        self.assertEqual(report["score_minus_100"], 1)
        self.assertIn("not a MARROW policy result", report["limit"])

    def test_random_control_validates_split_inputs(self):
        from marrow.environments import benchmark

        for kwargs in (
            {"task_name": "", "variations": (5,), "seeds": (1,)},
            {"task_name": "boil", "variations": (), "seeds": (1,)},
            {"task_name": "boil", "variations": (5, 5), "seeds": (1,)},
            {"task_name": "boil", "variations": (5,), "seeds": (1, 1)},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    benchmark.random_control(**kwargs)

    def test_paired_policy_comparison_requires_identical_locked_episodes(self):
        from marrow.environments import benchmark

        baseline = benchmark.summarize("boil", [
            {"seed": 1, "variation": 5, "score": -100, "action_count": 10, "done": True},
            {"seed": 1, "variation": 10, "score": -100, "action_count": 11, "done": True},
        ])
        improved = benchmark.summarize("boil", [
            {"seed": 1, "variation": 5, "score": 100, "action_count": 9, "done": True},
            {"seed": 1, "variation": 10, "score": -100, "action_count": 12, "done": True},
        ])
        result = benchmark.compare(improved, baseline, minimum_mean_score_gain=101)

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["paired_episodes"], 2)
        self.assertEqual(result["candidate_mean_score"], 0.0)
        self.assertEqual(result["baseline_mean_score"], -100.0)
        self.assertEqual(result["mean_score_gain"], 100.0)
        self.assertEqual(result["critical_regressions"], 0)

        mismatched = benchmark.summarize("boil", [
            {"seed": 2, "variation": 5, "score": 100, "action_count": 9, "done": True},
        ])
        with self.assertRaisesRegex(ValueError, "identical"):
            benchmark.compare(mismatched, baseline)

    def test_paired_policy_comparison_flags_any_regression(self):
        from marrow.environments import benchmark

        baseline = benchmark.summarize("boil", [
            {"seed": 1, "variation": 5, "score": 50, "action_count": 10, "done": True},
            {"seed": 1, "variation": 10, "score": 50, "action_count": 11, "done": True},
        ])
        candidate = benchmark.summarize("boil", [
            {"seed": 1, "variation": 5, "score": 100, "action_count": 9, "done": True},
            {"seed": 1, "variation": 10, "score": 0, "action_count": 12, "done": True},
        ])

        result = benchmark.compare(candidate, baseline)

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["critical_regressions"], 1)


@unittest.skipUnless(HAS_SCIENCEWORLD, "install requirements-scienceworld.txt")
class ScienceWorldIntegrationTests(unittest.TestCase):
    def test_drrn_historical_task_index_does_not_match_pinned_task_order(self):
        task = "test-conductivity-of-unknown-substances"

        with Episode() as episode:
            task_names = episode._env.get_task_names()

        self.assertEqual(episode._environment_version, "1.2.3")
        self.assertEqual(task_names[10], "grow-fruit")
        self.assertEqual(task_names.index(task), 28)

    def test_official_manifest_reads_metadata_without_reset_or_step(self):
        from marrow.environments import benchmark

        report = benchmark.official_manifest(
            "test-conductivity-of-unknown-substances",
            seeds=(20261209, 20261210),
        )

        self.assertEqual(report["environment_version"], "1.2.3")
        self.assertEqual(report["train_variations"], list(range(300)))
        self.assertEqual(report["development_variations"], list(range(300, 450)))
        self.assertEqual(report["test_variations"], list(range(450, 600)))
        self.assertEqual(len(report["manifest_sha256"]), 64)

    def test_adapter_exposes_environment_observations_and_score(self):
        with Episode(step_limit=100) as episode:
            initial = episode.reset("boil", variation=0)

            self.assertIsInstance(initial["observation"], str)
            self.assertEqual(initial["score"], 0)
            self.assertFalse(initial["done"])
            self.assertEqual(initial["task_name"], "boil")
            self.assertEqual(initial["variation"], 0)
            self.assertTrue(episode.actions())

            result = episode.step("look around")

        self.assertEqual(result["action"], "look around")
        self.assertEqual(result["score"], 0)
        self.assertFalse(result["done"])
        self.assertNotIn("success", result)

    def test_opt_in_experience_updates_the_persistent_world_model(self):
        with tempfile.TemporaryDirectory() as root:
            with mock.patch.dict(os.environ, {"MARROW_DATA": root}):
                with Episode(record_experience=True) as episode:
                    initial = episode.reset("boil", variation=0)
                    action = "look around"
                    self.assertIn(action, initial["valid_actions"])

                    result = episode.step(action)

                self.assertEqual(result["experience_id"], "ep-1")
                stored = episodic.tail(1)[0]
                self.assertEqual(stored["kind"], "environment_interaction")
                self.assertEqual(stored["body"]["environment_version"], "1.2.3")
                self.assertEqual(stored["body"]["action_source"], "external_caller")
                transition = stored["body"]["world_transitions"][0]
                prediction = world_model.predict(
                    transition["before"], transition["action"]
                )
                self.assertEqual(prediction["status"], "low_support")
                self.assertEqual(prediction["samples"], 1)
                self.assertEqual(
                    prediction["outcomes"], []
                )
                replay = world_model.simulate(
                    transition["before"], transition["action"]
                )
                self.assertEqual(replay["status"], "known")
                self.assertEqual(replay["samples"], 1)
                self.assertEqual(
                    replay["next_state"], transition["after"]
                )
                held_out_state = dict(transition["before"], variation=1)
                self.assertEqual(
                    world_model.predict(held_out_state, transition["action"])["status"],
                    "unknown",
                )

    def test_experience_recording_is_opt_in(self):
        with tempfile.TemporaryDirectory() as root:
            with mock.patch.dict(os.environ, {"MARROW_DATA": root}):
                with Episode() as episode:
                    episode.reset("boil", variation=0)
                    episode.step("look around")

                self.assertEqual(episodic.tail(1), [])

    def test_persistence_failure_is_reported_after_the_step(self):
        with tempfile.TemporaryDirectory() as root:
            with mock.patch.dict(os.environ, {"MARROW_DATA": root}):
                with Episode(record_experience=True) as episode:
                    initial = episode.reset("boil", variation=0)
                    with mock.patch(
                        "marrow.environments.scienceworld.episodic.append",
                        side_effect=OSError("memory unavailable"),
                    ):
                        with self.assertRaisesRegex(OSError, "memory unavailable"):
                            episode.step("look around")

                    self.assertIsNot(episode._last_record, initial)

    def test_scienceworld_gold_path_is_checked_by_its_task_score(self):
        with Episode(step_limit=100) as episode:
            gold_actions = episode.gold_action_sequence("boil", 0)
            self.assertTrue(gold_actions)
            result = episode.reset("boil", variation=0)
            done = False
            for action in gold_actions:
                result = episode.step(action)
                done = result["done"]
                if done:
                    break

            self.assertTrue(done)
            self.assertEqual(result["score"], 100)

    def test_benchmark_metadata_reports_official_split_and_gold_path_invalidates_state(self):
        with Episode() as episode:
            episode.reset("boil", variation=0)
            metadata = episode.benchmark_metadata("freeze")
            self.assertEqual(metadata["environment_version"], "1.2.3")
            self.assertTrue(metadata["train_variations"])
            self.assertTrue(metadata["development_variations"])
            self.assertTrue(metadata["test_variations"])
            with self.assertRaisesRegex(RuntimeError, "reset"):
                episode.actions()

            gold = episode.gold_action_sequence("boil", variation=0)
            self.assertTrue(gold)
            with self.assertRaisesRegex(RuntimeError, "reset"):
                episode.step("look around")

    def test_adapter_rejects_invalid_variations_and_closed_use(self):
        with Episode() as episode:
            with self.assertRaisesRegex(ValueError, "variation"):
                episode.reset("boil", variation=True)
            with self.assertRaisesRegex(ValueError, "outside"):
                episode.reset("boil", variation=30)

        with self.assertRaisesRegex(RuntimeError, "closed"):
            episode.reset("boil")

    def test_close_reaps_the_jvm_and_removes_its_temporary_tree(self):
        episode = Episode()
        process = episode._env._gateway.java_process
        stdin = process.stdin
        temp_directory = Path(episode._env._obj_tree_tempdir.name)

        episode.close()
        episode.close()

        self.assertIsNotNone(process.poll())
        self.assertTrue(stdin.closed)
        self.assertFalse(temp_directory.exists())


if __name__ == "__main__":
    unittest.main()
