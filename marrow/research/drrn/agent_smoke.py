"""One-step, train-split-only DRRN inference smoke test; performs no learning."""

import json
from types import SimpleNamespace

from drrn import DRRN_Agent
from drrn_compat import ScienceWorldEnv, seed_rngs


TASK_NAME = "test-conductivity-of-unknown-substances"
TASK_INDEX = 28
TRAIN_VARIATION = 0
SEED = 20261202


def main():
    seed_rngs(SEED)
    agent_args = SimpleNamespace(
        gamma=0.9,
        batch_size=64,
        spm_path="/opt/source/spm_models/unigram_8k.model",
        embedding_dim=128,
        hidden_dim=128,
        memory_size=10000,
        priority_fraction=0.0,
        seed=SEED,
        output_dir="/tmp/marrow-drrn-agent-smoke",
        clip=5.0,
        learning_rate=0.0001,
    )
    agent = DRRN_Agent(agent_args)
    environment = ScienceWorldEnv("", None, 2, 0)
    try:
        task_names = list(environment.get_task_names())
        if task_names[TASK_INDEX] != TASK_NAME:
            raise RuntimeError("pinned task name/index mapping changed")
        environment.load(TASK_NAME, TRAIN_VARIATION, "")
        observation, info = environment.resetWithVariation(TRAIN_VARIATION, "")
        legal_actions = list(info["valid"])
        if not legal_actions:
            raise RuntimeError("reset returned no legal actions")

        state = agent.build_state([observation], [info])[0]
        encoded_actions = agent.encode(legal_actions)
        _, action_indices, _ = agent.act(
            [state], [encoded_actions], sample=False,
        )
        action_index = action_indices[0]
        if not 0 <= action_index < len(legal_actions):
            raise RuntimeError("DRRN selected an action outside the legal set")

        next_observation, reward, done, next_info = environment.step(
            legal_actions[action_index],
        )
        if (
            not isinstance(next_observation, str)
            or not isinstance(reward, (int, float))
            or not isinstance(done, bool)
            or not next_info
        ):
            raise RuntimeError("step returned an invalid response")
    finally:
        environment.shutdown()

    print(json.dumps({
        "task": TASK_NAME,
        "train_variation": TRAIN_VARIATION,
        "untrained_drrn_action_valid": True,
        "learning_updates": 0,
        "score_or_reward_reported": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
