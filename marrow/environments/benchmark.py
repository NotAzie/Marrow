"""Frozen benchmark helpers for optional environment-policy comparisons."""

import hashlib
import json

DEFAULT_HELD_OUT_VARIATIONS = (5, 10, 15, 20, 25)
DEFAULT_HELD_OUT_SEEDS = (20261203, 20261204, 20261205)
DEFAULT_TRAIN_VARIATIONS = tuple(index for index in range(30) if index not in DEFAULT_HELD_OUT_VARIATIONS)


# Contract signature: manifest(task_name) -> report
def manifest(task_name):
    """Return a detached immutable benchmark split description."""
    if not isinstance(task_name, str) or not task_name.strip():
        raise ValueError("task_name must be a non-empty string")
    return {
        "task_name": task_name,
        "environment": "ScienceWorld",
        "environment_version": "1.2.3",
        "train_variations": list(DEFAULT_TRAIN_VARIATIONS),
        "held_out_variations": list(DEFAULT_HELD_OUT_VARIATIONS),
        "held_out_seeds": list(DEFAULT_HELD_OUT_SEEDS),
        "step_limit": 100,
        "locked": True,
        "limit": "Split disclosure does not prove independence or transfer validity.",
    }


# Contract signature: official_manifest(task_name, seeds, step_limit=100) -> report
def official_manifest(task_name, seeds, step_limit=100):
    """Fingerprint a validated task-specific split from the official adapter."""
    if not isinstance(task_name, str) or not task_name.strip():
        raise ValueError("task_name must be a non-empty string")
    if not isinstance(seeds, (list, tuple)) or not seeds:
        raise ValueError("seeds must be a non-empty list or tuple")
    normalized_seeds = []
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("every seed must be an int")
        normalized_seeds.append(seed)
    if len(set(normalized_seeds)) != len(normalized_seeds):
        raise ValueError("seeds must be unique")
    if isinstance(step_limit, bool) or not isinstance(step_limit, int) or step_limit < 1:
        raise ValueError("step_limit must be a positive int")

    from marrow.environments.scienceworld import Episode

    with Episode(step_limit=step_limit) as episode:
        metadata = episode.benchmark_metadata(task_name)
    if not isinstance(metadata, dict):
        raise RuntimeError("official benchmark metadata must be an object")
    version = metadata.get("environment_version")
    if not isinstance(version, str) or not version.strip():
        raise RuntimeError("official benchmark metadata has no environment version")

    split_names = {
        "train_variations": "train_variations",
        "development_variations": "development_variations",
        "test_variations": "test_variations",
    }
    splits = {}
    seen = set()
    for output_name, metadata_name in split_names.items():
        values = metadata.get(metadata_name)
        if not isinstance(values, list) or not values:
            raise RuntimeError(
                f"official {metadata_name} must be a non-empty list"
            )
        normalized = []
        for variation in values:
            if (
                isinstance(variation, bool)
                or not isinstance(variation, int)
                or variation < 0
            ):
                raise RuntimeError(
                    f"official {metadata_name} contains an invalid variation"
                )
            normalized.append(variation)
        if len(set(normalized)) != len(normalized):
            raise RuntimeError(f"official {metadata_name} contains duplicates")
        if normalized != sorted(normalized):
            raise RuntimeError(f"official {metadata_name} is not ordered")
        if seen.intersection(normalized):
            raise RuntimeError("official variation splits overlap")
        seen.update(normalized)
        splits[output_name] = normalized

    if seen != set(range(len(seen))):
        raise RuntimeError("official variation splits do not cover a contiguous task")

    report = {
        "task_name": task_name,
        "environment": "ScienceWorld",
        "environment_version": version,
        **splits,
        "seeds": normalized_seeds,
        "step_limit": step_limit,
        "split_source": "pinned ScienceWorld adapter official API",
        "limit": (
            "A canonical split fingerprint supports reproducibility; it does "
            "not establish evaluator independence or policy competence."
        ),
    }
    canonical = {
        key: report[key]
        for key in (
            "task_name",
            "environment",
            "environment_version",
            "train_variations",
            "development_variations",
            "test_variations",
            "seeds",
            "step_limit",
        )
    }
    report["manifest_sha256"] = hashlib.sha256(
        json.dumps(
            canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()
    return report


# Contract signature: random_control(task_name, variations, seeds, step_limit=100) -> report
def random_control(
    task_name,
    variations=DEFAULT_HELD_OUT_VARIATIONS,
    seeds=DEFAULT_HELD_OUT_SEEDS,
    step_limit=100,
):
    """Run the official weak random-action pattern through the environment adapter."""
    if not isinstance(task_name, str) or not task_name.strip():
        raise ValueError("task_name must be a non-empty string")
    if not isinstance(variations, (list, tuple)) or not variations:
        raise ValueError("variations must be a non-empty list or tuple")
    if not isinstance(seeds, (list, tuple)) or not seeds:
        raise ValueError("seeds must be a non-empty list or tuple")
    if isinstance(step_limit, bool) or not isinstance(step_limit, int) or step_limit < 1:
        raise ValueError("step_limit must be a positive int")
    normalized_variations = []
    for variation in variations:
        if isinstance(variation, bool) or not isinstance(variation, int) or variation < 0:
            raise ValueError("every variation must be a non-negative int")
        normalized_variations.append(variation)
    if len(set(normalized_variations)) != len(normalized_variations):
        raise ValueError("variations must be unique")
    normalized_seeds = []
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("every seed must be an int")
        normalized_seeds.append(seed)
    if len(set(normalized_seeds)) != len(normalized_seeds):
        raise ValueError("seeds must be unique")

    from marrow.environments.scienceworld import Episode
    from marrow.core.rng import Rng

    episodes = []
    for seed in normalized_seeds:
        for variation in normalized_variations:
            rng = Rng((seed << 8) | variation)
            with Episode(step_limit=step_limit) as episode:
                record = episode.reset(task_name, variation=variation)
                action_count = 0
                if "look around" in record["valid_actions"]:
                    record = episode.step("look around")
                    action_count += 1
                while not record["done"] and action_count < step_limit:
                    valid = record["valid_actions"]
                    if not valid:
                        break
                    record = episode.step(rng.choice(valid))
                    action_count += 1
            episodes.append({
                "seed": seed,
                "variation": variation,
                "score": record["score"],
                "action_count": action_count,
                "done": record["done"],
            })
    return summarize(task_name, episodes)


# Contract signature: summarize(task_name, episodes) -> report
def summarize(task_name, episodes):
    """Summarize one or more environment episodes with explicit limitations."""
    if not isinstance(task_name, str) or not task_name.strip():
        raise ValueError("task_name must be a non-empty string")
    if not isinstance(episodes, (list, tuple)) or not episodes:
        raise ValueError("episodes must be a non-empty list or tuple")

    scores = []
    action_counts = []
    completed = 0
    for episode in episodes:
        if not isinstance(episode, dict):
            raise ValueError("episode must be an object")
        if (
            isinstance(episode.get("seed"), bool)
            or not isinstance(episode.get("seed"), int)
            or isinstance(episode.get("variation"), bool)
            or not isinstance(episode.get("variation"), int)
            or isinstance(episode.get("score"), bool)
            or not isinstance(episode.get("score"), (int, float))
            or isinstance(episode.get("action_count"), bool)
            or not isinstance(episode.get("action_count"), int)
            or episode["action_count"] < 0
            or not isinstance(episode.get("done"), bool)
        ):
            raise ValueError("episode report has malformed fields")
        scores.append(float(episode["score"]))
        action_counts.append(episode["action_count"])
        completed += int(episode["done"])

    return {
        "task_name": task_name,
        "episodes": len(episodes),
        "mean_score": round(sum(scores) / len(scores), 6),
        "score_100": sum(score == 100 for score in scores),
        "score_minus_100": sum(score == -100 for score in scores),
        "completed": completed,
        "mean_action_count": round(sum(action_counts) / len(action_counts), 6),
        "rows": [dict(row) for row in episodes],
        "limit": (
            "Descriptive weak-control evidence only; not a MARROW policy result "
            "and not evidence of held-out competence."
        ),
    }


# Contract signature: compare(candidate, baseline, minimum_mean_score_gain=0.0) -> report
def compare(candidate, baseline, minimum_mean_score_gain=0.0):
    """Compare candidate and baseline rows on the identical locked split."""
    if not isinstance(candidate, dict) or not isinstance(baseline, dict):
        raise ValueError("candidate and baseline must be reports")
    if (
        isinstance(minimum_mean_score_gain, bool)
        or not isinstance(minimum_mean_score_gain, (int, float))
        or minimum_mean_score_gain < 0
    ):
        raise ValueError("minimum_mean_score_gain must be a non-negative number")
    if candidate.get("task_name") != baseline.get("task_name"):
        raise ValueError("candidate and baseline must use the same task")
    for name, report in (("candidate", candidate), ("baseline", baseline)):
        if not isinstance(report.get("rows"), list) or not report["rows"]:
            raise ValueError(f"{name} report rows must be a non-empty list")
        for row in report["rows"]:
            if (
                not isinstance(row, dict)
                or isinstance(row.get("seed"), bool)
                or not isinstance(row.get("seed"), int)
                or isinstance(row.get("variation"), bool)
                or not isinstance(row.get("variation"), int)
                or isinstance(row.get("score"), bool)
                or not isinstance(row.get("score"), (int, float))
            ):
                raise ValueError(f"{name} report contains a malformed episode")
    candidate_rows = {
        (row["seed"], row["variation"]): row
        for row in candidate["rows"]
    }
    baseline_rows = {
        (row["seed"], row["variation"]): row
        for row in baseline["rows"]
    }
    if set(candidate_rows) != set(baseline_rows):
        raise ValueError("candidate and baseline must cover identical held-out episodes")
    if len(candidate_rows) != len(candidate["rows"]) or len(baseline_rows) != len(baseline["rows"]):
        raise ValueError("episode identity must be unique")

    differences = []
    critical_regressions = 0
    for identity in sorted(candidate_rows):
        candidate_row = candidate_rows[identity]
        baseline_row = baseline_rows[identity]
        difference = float(candidate_row["score"]) - float(baseline_row["score"])
        differences.append(difference)
        if difference < 0:
            critical_regressions += 1

    candidate_mean = sum(
        float(row["score"]) for row in candidate_rows.values()
    ) / len(candidate_rows)
    baseline_mean = sum(
        float(row["score"]) for row in baseline_rows.values()
    ) / len(baseline_rows)
    mean_gain = round(candidate_mean - baseline_mean, 6)
    improved = (
        mean_gain >= float(minimum_mean_score_gain)
        and critical_regressions == 0
    )
    return {
        "status": "passed" if improved else "failed",
        "task_name": candidate["task_name"],
        "paired_episodes": len(differences),
        "candidate_mean_score": round(candidate_mean, 6),
        "baseline_mean_score": round(baseline_mean, 6),
        "mean_score_gain": mean_gain,
        "minimum_mean_score_gain": float(minimum_mean_score_gain),
        "critical_regressions": critical_regressions,
        "limit": (
            "Descriptive paired held-out comparison only; passing does not "
            "prove statistical significance, causal transfer, or MARROW competence."
        ),
    }
