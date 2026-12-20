"""Consequential code-repair arena with detached locked test suites. Contract: contracts/envs/code_arena.md"""

import os
import resource
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from gymnasium import spaces

from marrow.envs.base import ConsequentialEnv, Observation, StepResult

_TASKS = (
    {
        "name": "clamp_bounds",
        "bug_kind": "logic_inversion",
        "source": (
            "def clamp(x, lo, hi):\n"
            "    if x < lo:\n"
            "        return hi\n"
            "    if x > hi:\n"
            "        return lo\n"
            "    return x\n"
        ),
        "smoke_test": (
            "from target import clamp\n"
            "assert clamp(5, 0, 10) == 5\n"
            "assert clamp(-1, 0, 10) == 0, f'expected 0, got {clamp(-1, 0, 10)}'\n"
        ),
        "hidden_test": (
            "from target import clamp\n"
            "assert clamp(-100, 0, 10) == 0\n"
            "assert clamp(100, 0, 10) == 10\n"
            "assert clamp(0, 0, 10) == 0\n"
            "assert clamp(10, 0, 10) == 10\n"
            "assert clamp(3, 0, 10) == 3\n"
        ),
        "patches": {
            "fix_bounds_swap": (
                "def clamp(x, lo, hi):\n"
                "    if x < lo:\n"
                "        return lo\n"
                "    if x > hi:\n"
                "        return hi\n"
                "    return x\n"
            ),
            "wrong_zero_default": (
                "def clamp(x, lo, hi):\n"
                "    if x < lo or x > hi:\n"
                "        return 0\n"
                "    return x\n"
            ),
            "off_by_one": (
                "def clamp(x, lo, hi):\n"
                "    if x <= lo:\n"
                "        return lo\n"
                "    if x >= hi:\n"
                "        return hi - 1\n"
                "    return x\n"
            ),
        },
    },
    {
        "name": "safe_mean",
        "bug_kind": "empty_or_zero_division",
        "source": (
            "def mean_or_zero(values):\n"
            "    return sum(values) / len(values)\n"
        ),
        "smoke_test": (
            "from target import mean_or_zero\n"
            "assert mean_or_zero([2, 4]) == 3.0\n"
            "assert mean_or_zero([]) == 0.0\n"
        ),
        "hidden_test": (
            "from target import mean_or_zero\n"
            "assert mean_or_zero([]) == 0.0\n"
            "assert mean_or_zero([0.0]) == 0.0\n"
            "assert mean_or_zero([-2.0, 2.0]) == 0.0\n"
            "assert mean_or_zero([1, 2, 3, 4]) == 2.5\n"
        ),
        "patches": {
            "guard_empty": (
                "def mean_or_zero(values):\n"
                "    return sum(values) / len(values) if values else 0.0\n"
            ),
            "wrong_constant": (
                "def mean_or_zero(values):\n"
                "    return 0.0\n"
            ),
            "drop_negatives": (
                "def mean_or_zero(values):\n"
                "    pos = [v for v in values if v > 0]\n"
                "    return sum(pos) / len(pos) if pos else 0.0\n"
            ),
        },
    },
    {
        "name": "dedup_preserve_order",
        "bug_kind": "order_lost",
        "source": (
            "def dedup(items):\n"
            "    return list(set(items))\n"
        ),
        "smoke_test": (
            "from target import dedup\n"
            "assert dedup([3, 1, 2, 1, 3]) == [3, 1, 2]\n"
        ),
        "hidden_test": (
            "from target import dedup\n"
            "assert dedup([]) == []\n"
            "assert dedup(['b', 'a', 'b', 'c', 'a']) == ['b', 'a', 'c']\n"
            "assert dedup([3, 1, 2, 1, 3]) == [3, 1, 2]\n"
        ),
        "patches": {
            "ordered_seen": (
                "def dedup(items):\n"
                "    return list(dict.fromkeys(items))\n"
            ),
            "sorted_set": (
                "def dedup(items):\n"
                "    return sorted(set(items))\n"
            ),
            "identity": (
                "def dedup(items):\n"
                "    return list(items)\n"
            ),
        },
    },
    {
        "name": "safe_divide_or_none",
        "bug_kind": "missing_zero_guard",
        "source": (
            "def safe_divide(a, b):\n"
            "    return a / b\n"
        ),
        "smoke_test": (
            "from target import safe_divide\n"
            "assert safe_divide(10, 2) == 5.0\n"
            "assert safe_divide(10, 0) is None\n"
        ),
        "hidden_test": (
            "from target import safe_divide\n"
            "assert safe_divide(9, 3) == 3.0\n"
            "assert safe_divide(5, 0) is None\n"
            "assert safe_divide(0, 0.0) is None\n"
            "assert safe_divide(-6, 2) == -3.0\n"
        ),
        "patches": {
            "guard_zero_divisor": (
                "def safe_divide(a, b):\n"
                "    return None if b == 0 else a / b\n"
            ),
            "return_zero_always": (
                "def safe_divide(a, b):\n"
                "    return 0.0\n"
            ),
            "guard_numerator": (
                "def safe_divide(a, b):\n"
                "    return None if a == 0 else a / b\n"
            ),
        },
    },
)


class CodeArenaEnv(ConsequentialEnv):
    """Isolated Python debugging arena with visible smoke & detached hidden tests."""

    env_id = "code_arena"

    def __init__(self, step_limit=15):
        if isinstance(step_limit, bool) or not isinstance(step_limit, int) or step_limit < 1:
            raise ValueError("step_limit must be an int >= 1")
        self.step_limit = step_limit
        self.action_space = spaces.Discrete(1)
        self.observation_space = spaces.Dict({})
        self._workdir = None
        self._variation = 0
        self._task = None
        self._step = 0
        self._terminated = False
        self._truncated = False
        self._score = 0.0
        self._solved = False
        self._inspected = False
        self._smoke_status = "unrun"
        self._active_patch = "original"
        self._last_obs = None

    def reset(self, *, seed=None, options=None):
        """Create an isolated temporary project for `variation`."""
        self.close()
        options = dict(options or {})
        variation = options.get("variation", 0)
        if isinstance(variation, bool) or not isinstance(variation, int) or variation < 0:
            raise ValueError("variation must be an int >= 0")

        self._variation = variation
        self._task = _TASKS[variation % len(_TASKS)]
        self._workdir = Path(tempfile.mkdtemp(prefix="marrow-code-arena-"))
        (self._workdir / "target.py").write_text(self._task["source"], encoding="utf-8")
        (self._workdir / "smoke.py").write_text(self._task["smoke_test"], encoding="utf-8")

        self._step = 0
        self._terminated = False
        self._truncated = False
        self._score = 0.0
        self._solved = False
        self._inspected = False
        self._smoke_status = "unrun"
        self._active_patch = "original"
        self._last_obs = self._build_observation(
            f"Loaded task {self._task['name']}. Diagnose bug and verify fix."
        )
        return self._to_gym_obs(self._last_obs), {"variation": variation, "task": self._task["name"]}

    def observe(self):
        """Return current structured Observation."""
        if self._last_obs is None:
            raise RuntimeError("environment must be reset before observe()")
        return self._last_obs

    def legal_actions(self):
        """Return deterministic legal actions."""
        if self._last_obs is None or self._terminated or self._truncated:
            return ()
        actions = ["inspect_source", "run_smoke"]
        for patch_name in sorted(self._task["patches"]):
            actions.append(f"apply_patch {patch_name}")
        if self._active_patch != "original":
            actions.append("revert_patch")
        actions.append("submit")
        return tuple(actions)

    def step(self, action):
        """Execute one action and return Gymnasium 5-tuple."""
        result = self.step_result(action)
        return (
            self._to_gym_obs(result.observation),
            result.reward,
            result.terminated,
            result.truncated,
            result.info,
        )

    def step_result(self, action):
        """Execute one legal action in the temporary workspace."""
        if self._last_obs is None:
            raise RuntimeError("environment must be reset before step()")
        if self._terminated or self._truncated:
            raise RuntimeError("cannot step a finished episode")
        if action not in self.legal_actions():
            raise ValueError(f"illegal action {action!r}")

        self._step += 1
        reward = -0.02
        message = ""

        if action == "inspect_source":
            self._inspected = True
            src = (self._workdir / "target.py").read_text(encoding="utf-8")
            message = f"Source target.py:\n{src}"
        elif action == "run_smoke":
            passed, detail = self._run_script(self._workdir / "smoke.py")
            self._smoke_status = "pass" if passed else "fail"
            message = f"Smoke test {self._smoke_status}: {detail}"
        elif action.startswith("apply_patch "):
            patch_name = action.split(" ", 1)[1]
            (self._workdir / "target.py").write_text(
                self._task["patches"][patch_name], encoding="utf-8"
            )
            self._active_patch = patch_name
            self._smoke_status = "stale"
            message = f"Applied patch {patch_name}."
        elif action == "revert_patch":
            (self._workdir / "target.py").write_text(self._task["source"], encoding="utf-8")
            self._active_patch = "original"
            self._smoke_status = "stale"
            message = "Reverted target.py to original source."
        elif action == "submit":
            hidden_dir = Path(tempfile.mkdtemp(prefix="marrow-code-verify-"))
            try:
                shutil.copy2(self._workdir / "target.py", hidden_dir / "target.py")
                hidden_script = hidden_dir / "hidden_test.py"
                hidden_script.write_text(self._task["hidden_test"], encoding="utf-8")
                passed, detail = self._run_script(hidden_script)
            finally:
                shutil.rmtree(hidden_dir, ignore_errors=True)
            self._terminated = True
            self._solved = passed
            self._score = 100.0 if passed else -100.0
            reward = 1.0 if passed else -1.0
            message = f"Hidden suite {'PASSED' if passed else 'FAILED'}: {detail}"

        if not self._terminated and self._step >= self.step_limit:
            self._truncated = True
            if self._score == 0.0:
                self._score = -50.0

        self._last_obs = self._build_observation(message)
        return StepResult(
            observation=self._last_obs,
            reward=reward,
            external_score=self._score,
            terminated=self._terminated,
            truncated=self._truncated,
            info={
                "external_score": self._score,
                "solved": self._solved,
                "task_name": self._task["name"],
                "active_patch": self._active_patch,
                "step": self._step,
            },
        )

    def oracle_metrics(self):
        """Return post-episode metrics."""
        return {
            "external_score": self._score,
            "solved": self._solved,
            "steps": self._step,
            "task_name": self._task["name"] if self._task else None,
            "active_patch": self._active_patch,
        }

    def close(self):
        """Remove temporary workspace."""
        if self._workdir is not None:
            shutil.rmtree(self._workdir, ignore_errors=True)
            self._workdir = None

    @staticmethod
    def _limit_child():
        for res_name, soft in (
            ("RLIMIT_CPU", 3),
            ("RLIMIT_AS", 512 * 1024 * 1024),
            ("RLIMIT_FSIZE", 1024 * 1024),
        ):
            res_id = getattr(resource, res_name, None)
            if res_id is None:
                continue
            try:
                cur_soft, cur_hard = resource.getrlimit(res_id)
                bounded = soft if cur_hard == resource.RLIM_INFINITY else min(soft, cur_hard)
                resource.setrlimit(res_id, (bounded, cur_hard))
            except (OSError, ValueError):
                continue

    @classmethod
    def _run_script(cls, script_path):
        clean_env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        proc = subprocess.run(
            [sys.executable, "-B", "-E", "-s", script_path.name],
            cwd=str(script_path.parent),
            env=clean_env,
            preexec_fn=cls._limit_child,
            capture_output=True,
            text=True,
            timeout=5,
        )
        output = (proc.stdout + proc.stderr).replace(str(script_path.parent), "<workdir>").strip() or ("ok" if proc.returncode == 0 else "failed")
        return proc.returncode == 0, output[:240]

    def _build_observation(self, text):
        entities = {
            "workspace": {
                "task_name": self._task["name"],
                "bug_kind": self._task["bug_kind"] if self._inspected else "unknown",
                "inspected": self._inspected,
                "smoke_status": self._smoke_status,
                "active_patch": self._active_patch,
            }
        }
        predicates = (
            ("workspace", "task_name", self._task["name"]),
            ("workspace", "bug_kind", entities["workspace"]["bug_kind"]),
            ("workspace", "inspected", str(self._inspected)),
            ("workspace", "smoke_status", self._smoke_status),
            ("workspace", "active_patch", self._active_patch),
        )
        return Observation(
            env_id=self.env_id,
            variation=self._variation,
            step=self._step,
            text=text,
            entities=entities,
            predicates=predicates,
            legal_actions=self.legal_actions(),
            metadata={"task_name": self._task["name"]},
        )

    @staticmethod
    def _to_gym_obs(obs):
        return {
            "text": obs.text,
            "entities": obs.entities,
            "predicates": list(obs.predicates),
            "legal_actions": list(obs.legal_actions),
        }
