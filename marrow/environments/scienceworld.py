"""Optional adapter to the externally maintained ScienceWorld simulator."""

import subprocess
import time
from importlib.metadata import version

from marrow.cognition import world_model
from marrow.memory import episodic


class Episode:
    """Run one explicit task variation without reimplementing its dynamics."""

    def __init__(self, step_limit=100, server_path=None, record_experience=False):
        if isinstance(step_limit, bool) or not isinstance(step_limit, int) or step_limit < 1:
            raise ValueError("step_limit must be an int >= 1")
        if server_path is not None and (
            not isinstance(server_path, str) or not server_path.strip()
        ):
            raise ValueError("server_path must be a non-empty string or None")
        if not isinstance(record_experience, bool):
            raise ValueError("record_experience must be a bool")
        try:
            from scienceworld import ScienceWorldEnv
        except ImportError as exc:
            raise RuntimeError(
                "ScienceWorld is optional; install requirements-scienceworld.txt"
            ) from exc

        self._step_limit = step_limit
        self._record_experience = record_experience
        self._environment_version = version("scienceworld")
        options = {"envStepLimit": step_limit}
        if server_path is not None:
            options["serverPath"] = server_path
        self._env = ScienceWorldEnv("", **options)
        self._closed = False
        self._started = False
        self._done = False
        self._last_record = None
        self._task_name = None
        self._variation = None
        self._simplifications = ""

    def reset(self, task_name, variation=0, simplifications=""):
        """Load a fixed task variation and return its initial observation."""
        self._ensure_open()
        if not isinstance(task_name, str) or not task_name.strip():
            raise ValueError("task_name must be a non-empty string")
        if isinstance(variation, bool) or not isinstance(variation, int) or variation < 0:
            raise ValueError("variation must be an int >= 0")
        if not isinstance(simplifications, str):
            raise ValueError("simplifications must be a string")

        self._started = False
        self._done = False
        self._last_record = None
        maximum = self._env.get_max_variations(task_name)
        if variation >= maximum:
            raise ValueError(
                f"variation {variation} outside {maximum} variations for {task_name!r}"
            )
        self._env.load(task_name, variation, simplifications)
        observation, info = self._env.reset()
        self._task_name = task_name
        self._variation = variation
        self._simplifications = simplifications
        self._started = True
        self._last_record = self._record(None, observation, info["reward"], False, info)
        return self._last_record

    def benchmark_metadata(self, task_name):
        """Return the pinned simulator version and its official task split."""
        self._ensure_open()
        if not isinstance(task_name, str) or not task_name.strip():
            raise ValueError("task_name must be a non-empty string")
        self._invalidate_episode()
        self._env.load(task_name, 0, "")
        return {
            "environment_version": self._environment_version,
            "train_variations": list(self._env.get_variations_train()),
            "development_variations": list(self._env.get_variations_dev()),
            "test_variations": list(self._env.get_variations_test()),
        }

    def gold_action_sequence(self, task_name, variation=0, simplifications=""):
        """Return the simulator's reference actions for an explicit variation."""
        self._ensure_open()
        if not isinstance(task_name, str) or not task_name.strip():
            raise ValueError("task_name must be a non-empty string")
        if isinstance(variation, bool) or not isinstance(variation, int) or variation < 0:
            raise ValueError("variation must be an int >= 0")
        if not isinstance(simplifications, str):
            raise ValueError("simplifications must be a string")
        self._invalidate_episode()
        maximum = self._env.get_max_variations(task_name)
        if variation >= maximum:
            raise ValueError(
                f"variation {variation} outside {maximum} variations for {task_name!r}"
            )
        self._env.load(task_name, variation, simplifications, generateGoldPath=True)
        return list(self._env.get_gold_action_sequence())

    def actions(self):
        """Return the simulator's current valid action strings."""
        self._ensure_active()
        return list(self._env.get_valid_action_object_combinations())

    def step(self, action):
        """Apply one command and preserve the simulator's score and done flag."""
        self._ensure_active()
        if self._done:
            raise RuntimeError("episode is done; reset it before taking another step")
        if not isinstance(action, str) or not action.strip():
            raise ValueError("action must be a non-empty string")

        before = self._last_record
        observation, reward, done, info = self._env.step(action)
        self._done = done
        record = self._record(action, observation, reward, done, info)
        self._last_record = record
        if self._record_experience:
            record["experience_id"] = self._store_experience(before, action, record)
        return record

    def close(self):
        """Shut down the simulator process; repeated calls are harmless."""
        if self._closed:
            return
        process = self._env._gateway.java_process
        try:
            self._env.close()
        finally:
            if process.stdin is not None and not process.stdin.closed:
                process.stdin.close()
            self._env._obj_tree_tempdir.cleanup()
            self._closed = True
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("episode adapter is closed")

    def _ensure_active(self):
        self._ensure_open()
        if not self._started:
            raise RuntimeError("call reset before using the episode")

    def _invalidate_episode(self):
        self._started = False
        self._done = False
        self._last_record = None

    def _store_experience(self, before, action, after):
        before_state = self._model_state(before)
        after_state = self._model_state(after)
        transition = world_model.observe(
            before_state,
            {"op": "scienceworld_action", "args": {"command": action}},
            after_state,
            {
                "effect": "ScienceWorld simulator step",
                "ok": action in before["valid_actions"],
            },
        )
        return episodic.append({
            "t": time.time(),
            "kind": "environment_interaction",
            "body": {
                "environment": "ScienceWorld",
                "environment_version": self._environment_version,
                "action_source": "external_caller",
                "task_name": self._task_name,
                "variation": self._variation,
                "world_transitions": [transition],
            },
        })

    def _model_state(self, record):
        return {
            "environment": "ScienceWorld",
            "environment_version": self._environment_version,
            "task_name": self._task_name,
            "variation": self._variation,
            "simplifications": self._simplifications,
            "step_limit": self._step_limit,
            "observation": record["observation"],
            "valid_actions": list(record["valid_actions"]),
            "reward": record["reward"],
            "score": record["score"],
            "moves": record["moves"],
            "done": record["done"],
        }

    @staticmethod
    def _record(action, observation, reward, done, info):
        return {
            "action": action,
            "observation": observation,
            "reward": reward,
            "done": done,
            "score": info["score"],
            "moves": info["moves"],
            "task_name": info["taskName"],
            "variation": info["variationIdx"],
            "task_description": info["taskDesc"],
            "valid_actions": list(info["valid"]),
        }
