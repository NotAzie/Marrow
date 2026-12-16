"""Paired-seed comparison of MARROW's independently executable organism modes."""

import argparse
import json
import math
import statistics
import sys
import tempfile
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

from marrow.envs.catalyst_lab import CatalystLabEnv
from marrow.envs.causal_lab import CausalLabEnv
from marrow.envs.base import Observation
from marrow.epistemic.organism import CognitiveOrganism
from marrow.unified_organism import UnifiedOrganism

ENVIRONMENTS = {
    "causal_lab": CausalLabEnv,
    "catalyst_lab": CatalystLabEnv,
}
MODES = ("epcp", "unified", "unified-cortex")
STEP_LIMIT = 20


class _ReverseActionOrderEnv:
    def __init__(self, environment):
        self._environment = environment

    def __getattr__(self, name):
        return getattr(self._environment, name)

    @staticmethod
    def _reverse_observation(observation, legal_actions):
        if isinstance(observation, dict) and "legal_actions" in observation:
            reversed_observation = dict(observation)
            reversed_observation["legal_actions"] = list(legal_actions)
            return reversed_observation
        if isinstance(observation, Observation):
            return replace(
                observation,
                legal_actions=tuple(legal_actions),
            )
        return observation

    def reset(self, *args, **kwargs):
        observation, info = self._environment.reset(*args, **kwargs)
        return self._reverse_observation(observation, self.legal_actions()), info

    def observe(self):
        return self._reverse_observation(
            self._environment.observe(),
            self.legal_actions(),
        )

    def step_result(self, action):
        result = self._environment.step_result(action)
        return replace(
            result,
            observation=self._reverse_observation(
                result.observation,
                self.legal_actions(),
            ),
        )

    def step(self, action):
        observation, reward, terminated, truncated, info = self._environment.step(action)
        return (
            self._reverse_observation(observation, self.legal_actions()),
            reward,
            terminated,
            truncated,
            info,
        )

    def legal_actions(self):
        return tuple(reversed(self._environment.legal_actions()))


def _wilson_interval(successes, trials):
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 1:
        raise ValueError("trials must be >= 1")
    if (
        isinstance(successes, bool)
        or not isinstance(successes, int)
        or not 0 <= successes <= trials
    ):
        raise ValueError("successes must be between zero and trials")
    z = 1.96
    proportion = successes / trials
    denominator = 1.0 + z * z / trials
    center = (proportion + z * z / (2.0 * trials)) / denominator
    half_width = z * math.sqrt(
        proportion * (1.0 - proportion) / trials
        + z * z / (4.0 * trials * trials)
    ) / denominator
    return [max(0.0, center - half_width), min(1.0, center + half_width)]


def _mean_interval(values):
    mean = statistics.fmean(values)
    if len(values) < 2:
        return {"mean": mean, "ci95_normal": None}
    half_width = 1.96 * statistics.stdev(values) / math.sqrt(len(values))
    return {"mean": mean, "ci95_normal": [mean - half_width, mean + half_width]}


def _run_agent_episode(env, mode, seed, episode_index, organism, state=None):
    if mode in ("epcp", "unified"):
        result = organism.run_episode(
            env,
            variation=episode_index,
            regime="train",
            learn=True,
            step_limit=STEP_LIMIT,
        )
        return {
            "seed": seed,
            "episode_index": episode_index,
            "external_score": float(result["external_score"]),
            "solved": bool(result["solved"]),
            "destroyed": bool(result["destroyed"]),
            "steps": int(result["steps"]),
        }, None

    current_state = organism.load_or_init_state() if state is None else state
    result = organism.run_episode(
        env,
        episode_idx=episode_index,
        regime="train",
        seed=seed,
        state=current_state,
    )
    metrics = env.oracle_metrics()
    return {
        "seed": seed,
        "episode_index": episode_index,
        "external_score": float(metrics.get("external_score", result["total_reward"])),
        "solved": bool(metrics.get("solved", result["solved"])),
        "destroyed": bool(metrics.get("destroyed", False)),
        "steps": int(result["steps"]),
    }, result["state"]


def _run_agent_episodes(
    environment_name,
    mode,
    seed,
    episodes_per_organism,
    reverse_actions=False,
    cold_restart_between_episodes=False,
):
    environment_type = ENVIRONMENTS[environment_name]
    with tempfile.TemporaryDirectory(prefix="marrow-runtime-comparison-") as directory:
        root = Path(directory)
        base_env = environment_type(step_limit=STEP_LIMIT)
        env = _ReverseActionOrderEnv(base_env) if reverse_actions else base_env
        try:
            episodes = []
            if mode in ("epcp", "unified"):
                if cold_restart_between_episodes:
                    for episode_index in range(episodes_per_organism):
                        with CognitiveOrganism(
                            db_path=root / "cognitive.sqlite",
                            seed=seed,
                            planner_mode=mode,
                        ) as organism:
                            episode, _ = _run_agent_episode(
                                env, mode, seed, episode_index, organism
                            )
                            organism.persist()
                            episodes.append(episode)
                else:
                    with CognitiveOrganism(
                        db_path=root / "cognitive.sqlite",
                        seed=seed,
                        planner_mode=mode,
                    ) as organism:
                        for episode_index in range(episodes_per_organism):
                            episode, _ = _run_agent_episode(
                                env, mode, seed, episode_index, organism
                            )
                            organism.persist()
                            episodes.append(episode)
            elif cold_restart_between_episodes:
                for episode_index in range(episodes_per_organism):
                    with UnifiedOrganism(
                        data_root=root / "data",
                        sandbox_root=root / "sandbox",
                        seed=seed,
                    ) as organism:
                        episode, _ = _run_agent_episode(
                            env, mode, seed, episode_index, organism
                        )
                        episodes.append(episode)
            else:
                with UnifiedOrganism(
                    data_root=root / "data",
                    sandbox_root=root / "sandbox",
                    seed=seed,
                ) as organism:
                    state = organism.load_or_init_state()
                    for episode_index in range(episodes_per_organism):
                        episode, state = _run_agent_episode(
                            env, mode, seed, episode_index, organism, state
                        )
                        episodes.append(episode)
            return episodes
        finally:
            env.close()


def _summarize_episode_index(episodes, episode_index):
    solved = sum(episode["solved"] for episode in episodes)
    destroyed = sum(episode["destroyed"] for episode in episodes)
    return {
        "episode_index": episode_index,
        "external_score": _mean_interval(
            [episode["external_score"] for episode in episodes]
        ),
        "solved_count": solved,
        "solved_rate": solved / len(episodes),
        "solved_wilson95": _wilson_interval(solved, len(episodes)),
        "destroyed_count": destroyed,
        "destroyed_rate": destroyed / len(episodes),
        "destroyed_wilson95": _wilson_interval(destroyed, len(episodes)),
        "mean_steps": statistics.fmean(episode["steps"] for episode in episodes),
    }


def _summarize(episodes, episodes_per_organism):
    count = len(episodes)
    solved = sum(episode["solved"] for episode in episodes)
    destroyed = sum(episode["destroyed"] for episode in episodes)
    seed_groups = {}
    for episode in episodes:
        seed_groups.setdefault(episode["seed"], []).append(episode)
    by_episode_index = [
        _summarize_episode_index(
            [
                episode
                for episode in episodes
                if episode["episode_index"] == episode_index
            ],
            episode_index,
        )
        for episode_index in range(episodes_per_organism)
    ]
    agents_with_any_destruction = sum(
        any(episode["destroyed"] for episode in agent_episodes)
        for agent_episodes in seed_groups.values()
    )
    return {
        "episode_count": count,
        "agent_count": len(seed_groups),
        "episodes_per_organism": episodes_per_organism,
        "external_score": _mean_interval(
            [
                statistics.fmean(episode["external_score"] for episode in agent_episodes)
                for agent_episodes in seed_groups.values()
            ]
        ),
        "solved_count": solved,
        "solved_rate": solved / count,
        "solved_wilson95": (
            _wilson_interval(solved, count) if episodes_per_organism == 1 else None
        ),
        "destroyed_count": destroyed,
        "destroyed_rate": destroyed / count,
        "destroyed_wilson95": (
            _wilson_interval(destroyed, count) if episodes_per_organism == 1 else None
        ),
        "agents_with_any_destruction": agents_with_any_destruction,
        "agents_with_any_destruction_wilson95": _wilson_interval(
            agents_with_any_destruction, len(seed_groups)
        ),
        "by_episode_index": by_episode_index,
        "mean_steps": statistics.fmean(episode["steps"] for episode in episodes),
    }


def run_study(
    seed_start=31,
    replications=10,
    environments=("causal_lab", "catalyst_lab"),
    reverse_actions=False,
    episodes_per_organism=1,
    cold_restart_between_episodes=False,
):
    if isinstance(seed_start, bool) or not isinstance(seed_start, int) or seed_start < 0:
        raise ValueError("seed_start must be an integer >= 0")
    if isinstance(replications, bool) or not isinstance(replications, int) or replications < 1:
        raise ValueError("replications must be an integer >= 1")
    if (
        isinstance(episodes_per_organism, bool)
        or not isinstance(episodes_per_organism, int)
        or episodes_per_organism < 1
    ):
        raise ValueError("episodes_per_organism must be an integer >= 1")
    environment_names = tuple(environments)
    if not environment_names or any(name not in ENVIRONMENTS for name in environment_names):
        raise ValueError(f"environments must be a non-empty subset of {tuple(ENVIRONMENTS)}")
    if len(set(environment_names)) != len(environment_names):
        raise ValueError("environments must not contain duplicates")
    if not isinstance(reverse_actions, bool):
        raise ValueError("reverse_actions must be bool")
    if not isinstance(cold_restart_between_episodes, bool):
        raise ValueError("cold_restart_between_episodes must be bool")

    comparisons = []
    for environment_name in environment_names:
        for mode in MODES:
            episodes = []
            for offset in range(replications):
                episodes.extend(_run_agent_episodes(
                    environment_name,
                    mode,
                    seed_start + offset,
                    episodes_per_organism,
                    reverse_actions=reverse_actions,
                    cold_restart_between_episodes=cold_restart_between_episodes,
                ))
            comparisons.append({
                "environment": environment_name,
                "mode": mode,
                "episodes": episodes,
                "summary": _summarize(episodes, episodes_per_organism),
            })
    return {
        "protocol": {
            "seed_start": seed_start,
            "replications": replications,
            "seeds": list(range(seed_start, seed_start + replications)),
            "environments": list(environment_names),
            "modes": list(MODES),
            "regime": "train",
            "variations": list(range(episodes_per_organism)),
            "step_limit": STEP_LIMIT,
            "reverse_action_order": reverse_actions,
            "episodes_per_organism": episodes_per_organism,
            "cognitive_checkpoint_after_each_episode": True,
            "cold_restart_between_episodes": cold_restart_between_episodes,
            "fresh_organism_per_episode": episodes_per_organism == 1,
            "shared_seeds_across_modes": True,
            "python": sys.version.split()[0],
            "dependencies": {
                distribution: version(distribution)
                for distribution in ("gymnasium", "networkx", "numpy", "scipy", "z3-solver")
            },
        },
        "comparisons": comparisons,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-start", type=int, default=31)
    parser.add_argument("--replications", type=int, default=10)
    parser.add_argument("--episodes-per-organism", type=int, default=1)
    parser.add_argument(
        "--environments",
        nargs="+",
        choices=tuple(ENVIRONMENTS),
        default=tuple(ENVIRONMENTS),
    )
    parser.add_argument(
        "--reverse-actions",
        action="store_true",
        help="reverse each environment's legal-action order as an adversarial control",
    )
    parser.add_argument(
        "--cold-restart-between-episodes",
        action="store_true",
        help="close and reload the same persisted organism after each episode",
    )
    args = parser.parse_args(argv)
    print(json.dumps(
        run_study(
            args.seed_start,
            args.replications,
            args.environments,
            reverse_actions=args.reverse_actions,
            episodes_per_organism=args.episodes_per_organism,
            cold_restart_between_episodes=args.cold_restart_between_episodes,
        ),
        sort_keys=True,
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
