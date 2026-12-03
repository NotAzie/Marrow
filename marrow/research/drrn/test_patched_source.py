"""Verify the task-name guard in the patched reference without running an episode."""

import unittest
from types import SimpleNamespace
from unittest import mock

import vec_env


class TaskNameGuardTests(unittest.TestCase):
    def test_mismatched_index_fails_before_loading_a_task(self):
        environment = mock.MagicMock()
        environment.get_task_names.return_value = [
            "task-a", "grow-fruit", "task-c",
        ]
        args = SimpleNamespace(
            env_step_limit=100,
            simplification_str="",
            task_idx=1,
            task_name="test-conductivity-of-unknown-substances",
        )

        with mock.patch.object(
            vec_env, "ScienceWorldEnv", return_value=environment,
        ):
            with self.assertRaisesRegex(ValueError, "does not resolve"):
                vec_env.initializeEnv(12, args)

        environment.shutdown.assert_called_once_with()
        environment.load.assert_not_called()
        environment.reset.assert_not_called()

    def test_matching_name_and_index_are_used(self):
        task_name = "test-conductivity-of-unknown-substances"
        environment = mock.MagicMock()
        environment.get_task_names.return_value = ["other-task", task_name]
        environment.get_simplifications_used.return_value = ""
        environment.resetWithVariation.return_value = ("observation", {})
        args = SimpleNamespace(
            env_step_limit=100,
            simplification_str="",
            task_idx=1,
            task_name=task_name,
        )

        with mock.patch.object(
            vec_env, "ScienceWorldEnv", return_value=environment,
        ):
            result = vec_env.initializeEnv(12, args)

        self.assertIs(result, environment)
        environment.load.assert_called_once_with(task_name, 0, "")
        environment.resetWithVariation.assert_called_once_with(0, "")


class VariationSelectionTests(unittest.TestCase):
    def test_training_variations_use_seeded_python_selection(self):
        environment = mock.MagicMock()
        environment.get_variations_train.return_value = [0, 1, 2]
        environment.resetWithVariation.return_value = ("observation", {})

        with mock.patch.object(vec_env.random, "choice", return_value=2) as choice:
            vec_env.resetWithVariationTrain(environment, "")

        choice.assert_called_once_with([0, 1, 2])
        environment.resetWithVariation.assert_called_once_with(2, "")

    def test_development_reset_requires_listed_variation(self):
        environment = mock.MagicMock()
        environment.get_variations_dev.return_value = [300, 301]
        environment.resetWithVariation.return_value = ("observation", {})

        with self.assertRaisesRegex(ValueError, "outside"):
            vec_env.resetWithVariationDev(environment, "", 302)

        environment.reset.assert_not_called()
        environment.resetWithVariation.assert_not_called()

        vec_env.resetWithVariationDev(environment, "", 301)
        environment.resetWithVariation.assert_called_once_with(301, "")


if __name__ == "__main__":
    unittest.main()
