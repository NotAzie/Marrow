"""Measure UnifiedWorldModel recovery as replayable experience history grows."""

import argparse
import json
import platform
import sqlite3
import statistics
import tempfile
import time
from pathlib import Path

from marrow.envs.catalyst_lab import CatalystLabEnv
from marrow.epistemic.organism import CognitiveOrganism
from marrow.memory.sqlite_store import open_store


def _episode_counts(value):
    try:
        counts = tuple(int(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("episode counts must be comma-separated integers") from exc
    if not counts or any(count < 1 for count in counts):
        raise argparse.ArgumentTypeError("episode counts must all be >= 1")
    if len(set(counts)) != len(counts):
        raise argparse.ArgumentTypeError("episode counts must not contain duplicates")
    return counts


def _seed_experience(db_path, seed):
    with CatalystLabEnv(step_limit=20) as env:
        with CognitiveOrganism(
            db_path=db_path,
            seed=seed,
            planner_mode="unified",
        ) as organism:
            organism.run_episode(env, variation=0, regime="train", learn=True)
    with open_store(db_path) as store:
        return store.query_experiences(planner_mode="unified")[0]


def _replicate_experience(store, source, index):
    action_count = max(1, len(source["trajectory"]))
    store.log_experience({
        "session_id": source["session_id"],
        "planner_mode": "unified",
        "episode_id": f"replay-study-{index}",
        "env_id": source["env_id"],
        "variation": index,
        "final_tick": (index + 1) * action_count,
        "solved": source["solved"],
        "oracle": source["oracle"],
        "trajectory": source["trajectory"],
    })


def run_study(episode_counts=(1, 10, 100, 1000), repeats=5, seed=91):
    """Return recovery timings for controlled replay volumes."""
    counts = tuple(episode_counts)
    if not counts or any(isinstance(count, bool) or not isinstance(count, int) or count < 1 for count in counts):
        raise ValueError("episode_counts must contain positive integers")
    if len(set(counts)) != len(counts):
        raise ValueError("episode_counts must not contain duplicates")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be an integer >= 1")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    with tempfile.TemporaryDirectory(prefix="marrow-replay-recovery-") as directory:
        root = Path(directory)
        source = _seed_experience(root / "source.sqlite", seed)
        transitions_per_episode = len(source["trajectory"])
        results = []

        for count in counts:
            db_path = root / f"replay-{count}.sqlite"
            with open_store(db_path) as store:
                with store.transaction():
                    for index in range(count):
                        _replicate_experience(store, source, index)

            samples = []
            for _ in range(repeats):
                started = time.perf_counter()
                with CognitiveOrganism(
                    db_path=db_path,
                    seed=seed,
                    planner_mode="unified",
                ):
                    pass
                samples.append(time.perf_counter() - started)

            database_bytes = sum(
                path.stat().st_size
                for path in root.glob(f"{db_path.name}*")
                if path.is_file()
            )
            results.append({
                "experience_count": count,
                "transition_count": count * transitions_per_episode,
                "median_recovery_seconds": statistics.median(samples),
                "sample_recovery_seconds": samples,
                "database_bytes": database_bytes,
            })

    return {
        "study": "unified_experience_replay_recovery",
        "seed": seed,
        "repeats": repeats,
        "source_environment": "catalyst_lab",
        "transitions_per_replicated_episode": transitions_per_episode,
        "method": (
            "One real learned CatalystLab episode supplies a fixed trajectory, "
            "replicated into isolated SQLite journals; each timing opens a fresh "
            "CognitiveOrganism and replays all experience rows. Process and OS "
            "filesystem caches are not forcibly cleared."
        ),
        "python_version": platform.python_version(),
        "sqlite_version": sqlite3.sqlite_version,
        "results": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--episode-counts",
        type=_episode_counts,
        default=(1, 10, 100, 1000),
        help="comma-separated replay sizes (default: 1,10,100,1000)",
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=91)
    args = parser.parse_args(argv)
    report = run_study(args.episode_counts, repeats=args.repeats, seed=args.seed)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
