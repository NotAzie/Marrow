"""Compatibility wrapper for the pinned DRRN source and ScienceWorld 1.2.3."""

import json
import math
import os
import random
import subprocess

import numpy as np
import torch
from scienceworld import ScienceWorldEnv as _ScienceWorldEnv


SCIENCEWORLD_VERSION = "1.2.3"
MAX_SEED = 2 ** 32


def seed_rngs(seed):
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if seed < 0 or seed >= MAX_SEED:
        raise ValueError("seed must be in [0, 2**32)")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def worker_seed(base_seed, worker_index):
    return (base_seed + 1 + worker_index) % MAX_SEED


def load_development_variations(path, task_name, available_variations=None):
    with open(path, encoding="utf-8") as protocol_file:
        protocol = json.load(protocol_file)

    if not isinstance(protocol, dict):
        raise ValueError("development evaluation protocol must be a JSON object")
    if protocol.get("scienceworld_version") != SCIENCEWORLD_VERSION:
        raise ValueError("development evaluation protocol has the wrong version")
    if protocol.get("task_name") != task_name:
        raise ValueError("development evaluation protocol has the wrong task")

    variations = protocol.get("variations")
    if (
        not isinstance(variations, list)
        or not variations
        or any(type(variation) is not int for variation in variations)
        or variations != sorted(set(variations))
    ):
        raise ValueError("development variations must be unique sorted integers")
    if (
        available_variations is not None
        and variations != list(available_variations)
    ):
        raise ValueError("protocol must list the complete official dev split")
    return variations


def write_development_results(
    path,
    task_name,
    seed,
    num_envs,
    env_step_limit,
    variations,
    episodes,
    training_config,
):
    if not isinstance(task_name, str) or not task_name:
        raise ValueError("task_name must be a non-empty string")
    if type(seed) is not int or seed < 0 or seed >= MAX_SEED:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if type(num_envs) is not int or num_envs <= 0:
        raise ValueError("num_envs must be a positive integer")
    if type(env_step_limit) is not int or env_step_limit <= 0:
        raise ValueError("env_step_limit must be a positive integer")
    if (
        not isinstance(variations, list)
        or not variations
        or any(type(variation) is not int for variation in variations)
        or variations != sorted(set(variations))
    ):
        raise ValueError("variations must be unique sorted integers")
    if not isinstance(episodes, list) or len(episodes) != len(variations):
        raise ValueError("one result is required for every evaluation variation")
    if not isinstance(training_config, dict):
        raise ValueError("training_config must be a JSON object")

    scores = []
    completed_count = 0
    step_limit_count = 0
    for variation, episode in zip(variations, episodes):
        if not isinstance(episode, dict) or set(episode) != {
            "variation", "score", "environment_done", "steps",
        }:
            raise ValueError("each episode must have the declared result fields")
        if episode["variation"] != variation:
            raise ValueError("episode results must match the ordered variation list")
        score = episode["score"]
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or score < -100
            or score > 100
        ):
            raise ValueError("episode score must be finite and in [-100, 100]")
        if type(episode["environment_done"]) is not bool:
            raise ValueError("environment_done must be a boolean")
        steps = episode["steps"]
        if type(steps) is not int or steps < 0 or steps > env_step_limit:
            raise ValueError("episode steps must be within the configured step limit")

        scores.append(float(score))
        completed_count += int(episode["environment_done"])
        step_limit_count += int(steps == env_step_limit)

    result = {
        "task_name": task_name,
        "scienceworld_version": SCIENCEWORLD_VERSION,
        "seed": seed,
        "num_envs": num_envs,
        "env_step_limit": env_step_limit,
        "training_config": training_config,
        "evaluation_set": "dev",
        "evaluation_variation_count": len(variations),
        "episodes": episodes,
        "summary": {
            "mean_score": sum(scores) / len(scores),
            "full_score_success_count": sum(score == 100 for score in scores),
            "full_score_success_rate": (
                sum(score == 100 for score in scores) / len(scores)
            ),
            "environment_done_count": completed_count,
            "environment_done_rate": completed_count / len(scores),
            "at_step_limit_count": step_limit_count,
            "at_step_limit_rate": step_limit_count / len(scores),
        },
    }
    with open(path, "w", encoding="utf-8") as results_file:
        json.dump(result, results_file, indent=2, sort_keys=True, allow_nan=False)
        results_file.write("\n")
    return result


class ScienceWorldEnv:
    """Adapt legacy calls and offset 1.2.3's ``moves > envStepLimit`` check."""

    def __init__(self, task_name="", server_path=None, step_limit=100, thread_num=0):
        del thread_num
        if type(step_limit) is not int or step_limit <= 0:
            raise ValueError("step_limit must be a positive integer")
        self._env = _ScienceWorldEnv(task_name, server_path, step_limit - 1)
        self._closed = False

    def __getattr__(self, name):
        return getattr(self._env, name)

    def resetWithVariation(self, variation, simplifications=""):
        if not self._env.taskName:
            raise RuntimeError("load a task before selecting a variation")
        self._env.load(self._env.taskName, variation, simplifications)
        return self._env.reset()

    def shutdown(self):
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
