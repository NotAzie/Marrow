"""One-step, train-split-only ScienceWorld adapter smoke test."""

import json

from drrn_compat import SCIENCEWORLD_VERSION, ScienceWorldEnv, seed_rngs


TASK_NAME = "test-conductivity-of-unknown-substances"
TASK_INDEX = 28
TRAIN_VARIATION = 0
ENVIRONMENT_COUNT = 2
SEED = 20261202


def main():
    if SCIENCEWORLD_VERSION != "1.2.3":
        raise RuntimeError("smoke test requires ScienceWorld 1.2.3")
    seed_rngs(SEED)
    environments = []
    try:
        for thread_num in range(ENVIRONMENT_COUNT):
            environment = ScienceWorldEnv("", None, 2, thread_num)
            environments.append(environment)
            task_names = list(environment.get_task_names())
            if task_names[TASK_INDEX] != TASK_NAME:
                raise RuntimeError("pinned task name/index mapping changed")
            environment.load(TASK_NAME, TRAIN_VARIATION, "")
            if TRAIN_VARIATION not in list(environment.get_variations_train()):
                raise RuntimeError("smoke variation is outside the train split")

            environment.reset()
            observation, info = environment.resetWithVariation(
                TRAIN_VARIATION, "",
            )
            legal_actions = list(info["valid"])
            if not isinstance(observation, str) or not legal_actions:
                raise RuntimeError("reset returned an invalid observation/action set")
            next_observation, reward, done, next_info = environment.step(
                legal_actions[0],
            )
            if (
                not isinstance(next_observation, str)
                or not isinstance(reward, (int, float))
                or not isinstance(done, bool)
                or not next_info
            ):
                raise RuntimeError("step returned an invalid response")
    finally:
        for environment in reversed(environments):
            environment.shutdown()

    print(json.dumps({
        "environment_instances": ENVIRONMENT_COUNT,
        "task": TASK_NAME,
        "train_variation": TRAIN_VARIATION,
        "steps_per_instance": 1,
        "score_or_reward_reported": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
