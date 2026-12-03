"""One-step, train-split-only DRRN worker-vector smoke test."""

import contextlib
import io
import json
from types import SimpleNamespace

from drrn_compat import seed_rngs
from vec_env import VecEnv


TASK_NAME = "test-conductivity-of-unknown-substances"
TASK_INDEX = 28
WORKER_COUNT = 2
SEED = 20261202


def main():
    seed_rngs(SEED)
    args = SimpleNamespace(
        env_step_limit=2,
        seed=SEED,
        task_name=TASK_NAME,
        task_idx=TASK_INDEX,
        simplification_str="",
    )

    with contextlib.redirect_stdout(io.StringIO()):
        environments = VecEnv(WORKER_COUNT, args)
        try:
            observations, infos = environments.reset()
            if len(observations) != WORKER_COUNT or len(infos) != WORKER_COUNT:
                raise RuntimeError("worker reset response count mismatch")
            actions = []
            for info in infos:
                legal_actions = info.get("valid", [])
                if not legal_actions:
                    raise RuntimeError("worker reset returned no legal actions")
                actions.append(legal_actions[0])

            next_observations, _, _, next_infos = environments.step(actions)
            if (
                len(next_observations) != WORKER_COUNT
                or len(next_infos) != WORKER_COUNT
            ):
                raise RuntimeError("worker step response count mismatch")
        finally:
            environments.close_extras()

    print(json.dumps({
        "workers": WORKER_COUNT,
        "train_only": True,
        "steps_per_worker": 1,
        "result_values_reported": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
