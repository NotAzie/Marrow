"""Compare verified-success UCB with mature bandit baselines offline."""

import argparse
import json
import math
import statistics
from importlib.metadata import PackageNotFoundError, version

import numpy as np

from marrow.cognition.goals import _verified_success_ucb
from marrow.core.rng import Rng

ARM_COUNT = 6
HORIZON = 300
CHANGE_POINT = HORIZON // 2
PILOT_REPLICATIONS = 100
CONFIRMATORY_REPLICATIONS = 300
CONFIRMATORY_SEED_OFFSET = 1_000_000
MABWISER_VERSION = "2.7.4"
BASE_MEANS = np.linspace(0.15, 0.65, ARM_COUNT)
ARM_FEEDBACK_COVERAGE = np.array([0.35, 0.95, 0.55, 0.85, 0.45, 0.75])
POLICIES = (
    "marrow_verified_ucb",
    "mabwiser_ucb1",
    "mabwiser_thompson",
    "uniform_random",
)
SCENARIOS = (
    "stationary_full_feedback",
    "stationary_arm_dependent_feedback",
    "reversal_arm_dependent_feedback",
)


def _environment(seed, scenario):
    scenario_index = SCENARIOS.index(scenario)
    generator = np.random.default_rng(np.random.SeedSequence([seed, scenario_index]))
    means = np.tile(BASE_MEANS, (HORIZON, 1))
    if scenario == "reversal_arm_dependent_feedback":
        means[CHANGE_POINT:] = BASE_MEANS[::-1]
    if scenario == "stationary_full_feedback":
        coverage = np.ones(ARM_COUNT)
    else:
        coverage = ARM_FEEDBACK_COVERAGE

    rewards = generator.random((HORIZON, ARM_COUNT)) < means
    observed = generator.random((HORIZON, ARM_COUNT)) < coverage
    return means, rewards, observed


def _new_mabwiser(policy, seed):
    from mabwiser.mab import LearningPolicy, MAB

    try:
        installed_version = version("mabwiser")
    except PackageNotFoundError as exc:
        raise RuntimeError(
            "install requirements-bandits.txt for this study"
        ) from exc
    if installed_version != MABWISER_VERSION:
        raise RuntimeError(
            f"this study requires MABWiser {MABWISER_VERSION}, "
            f"found {installed_version}"
        )

    if policy == "mabwiser_ucb1":
        learning_policy = LearningPolicy.UCB1(alpha=1)
    elif policy == "mabwiser_thompson":
        learning_policy = LearningPolicy.ThompsonSampling()
    else:
        raise ValueError(f"unsupported MABWiser policy: {policy}")
    return MAB(
        arms=list(range(ARM_COUNT)),
        learning_policy=learning_policy,
        seed=seed,
        n_jobs=1,
    )


def _run_policy(policy, means, rewards, observed, policy_seed):
    action_rng = Rng(policy_seed)
    mab = _new_mabwiser(policy, policy_seed) if policy.startswith("mabwiser_") else None
    exposures = [0] * ARM_COUNT
    attempts = [0] * ARM_COUNT
    successes = [0] * ARM_COUNT
    feedback_count = 0
    selected = []
    model_fitted = False

    for tick in range(HORIZON):
        unmeasured_arms = [
            arm for arm in range(ARM_COUNT) if attempts[arm] == 0
        ]
        if unmeasured_arms:
            least_exposed = min(exposures[arm] for arm in unmeasured_arms)
            choices = [
                arm for arm in unmeasured_arms
                if exposures[arm] == least_exposed
            ]
            arm = action_rng.choice(choices)
        elif policy == "marrow_verified_ucb":
            scores = [
                _verified_success_ucb(
                    {
                        "task_attempts": attempts[arm],
                        "task_successes": successes[arm],
                    },
                    feedback_count,
                )
                for arm in range(ARM_COUNT)
            ]
            best = max(scores)
            choices = [arm for arm, score in enumerate(scores) if score == best]
            arm = action_rng.choice(choices)
        elif policy == "uniform_random":
            arm = action_rng.choice(tuple(range(ARM_COUNT)))
        elif model_fitted and mab is not None:
            prediction = mab.predict()
            if (
                isinstance(prediction, bool)
                or not isinstance(prediction, int)
                or not 0 <= prediction < ARM_COUNT
            ):
                raise ValueError("MABWiser must predict one registered arm")
            arm = prediction
        else:
            arm = action_rng.choice(tuple(range(ARM_COUNT)))

        selected.append(arm)
        exposures[arm] += 1
        if not observed[tick, arm]:
            continue

        reward = int(rewards[tick, arm])
        attempts[arm] += 1
        successes[arm] += reward
        feedback_count += 1
        if mab is not None:
            if model_fitted:
                mab.partial_fit([arm], [reward])
            else:
                mab.fit([arm], [reward])
                model_fitted = True

    selected_array = np.asarray(selected, dtype=np.int64)
    chosen_means = means[np.arange(HORIZON), selected_array]
    chosen_rewards = rewards[np.arange(HORIZON), selected_array]
    return {
        "expected_regret": float(np.mean(np.max(means, axis=1) - chosen_means)),
        "realized_reward_rate": float(np.mean(chosen_rewards)),
        "feedback_coverage": feedback_count / HORIZON,
        "pull_fractions": (
            np.bincount(selected_array, minlength=ARM_COUNT) / HORIZON
        ).tolist(),
    }


def _mean_interval(values):
    mean = statistics.fmean(values)
    standard_error = statistics.stdev(values) / math.sqrt(len(values))
    return {
        "mean": mean,
        "ci95_normal": [mean - 1.96 * standard_error, mean + 1.96 * standard_error],
    }


def _run_scenario(scenario, seed_offset, replications):
    per_policy = {policy: [] for policy in POLICIES}
    for replication in range(replications):
        seed = seed_offset + replication
        means, rewards, observed = _environment(seed, scenario)
        for policy_index, policy in enumerate(POLICIES):
            policy_seed = seed + (policy_index + 1) * 100_000
            per_policy[policy].append(_run_policy(
                policy,
                means,
                rewards,
                observed,
                policy_seed,
            ))

    marrow_regret = [
        row["expected_regret"] for row in per_policy["marrow_verified_ucb"]
    ]
    summaries = {}
    for policy, rows in per_policy.items():
        regrets = [row["expected_regret"] for row in rows]
        summaries[policy] = {
            "expected_regret": _mean_interval(regrets),
            "realized_reward_rate": _mean_interval([
                row["realized_reward_rate"] for row in rows
            ]),
            "feedback_coverage": _mean_interval([
                row["feedback_coverage"] for row in rows
            ]),
            "mean_pull_fraction_by_arm": [
                statistics.fmean([
                    row["pull_fractions"][arm] for row in rows
                ])
                for arm in range(ARM_COUNT)
            ],
        }
        summaries[policy]["paired_expected_regret_difference_vs_marrow"] = (
            _mean_interval([
                regret - baseline
                for regret, baseline in zip(regrets, marrow_regret)
            ])
        )
    return summaries


def run_study(phase):
    if phase == "pilot":
        replications = PILOT_REPLICATIONS
        seed_offset = 0
    elif phase == "confirmatory":
        replications = CONFIRMATORY_REPLICATIONS
        seed_offset = CONFIRMATORY_SEED_OFFSET
    else:
        raise ValueError("phase must be 'pilot' or 'confirmatory'")

    return {
        "phase": phase,
        "protocol_version": 2,
        "configuration": {
            "arms": ARM_COUNT,
            "horizon": HORIZON,
            "change_point": CHANGE_POINT,
            "replications": replications,
            "seed_offset": seed_offset,
            "feedback_rule": (
                "Only observed binary rewards update policies; reward "
                "observation is independent of outcome conditional on arm. "
                "All policies share a round-robin warm start until each arm "
                "has one measured reward, or the horizon ends."
            ),
            "mabwiser_ucb1_alpha": 1,
            "mabwiser_thompson_prior": "library default",
            "mabwiser_version": MABWISER_VERSION,
            "production_action_gates_included": False,
        },
        "scenarios": {
            scenario: _run_scenario(scenario, seed_offset, replications)
            for scenario in SCENARIOS
        },
        "decision": (
            "Synthetic results compare the reward index only; they do not "
            "justify replacing the production selector."
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "confirmatory"))
    args = parser.parse_args(argv)
    print(json.dumps(run_study(args.phase), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
