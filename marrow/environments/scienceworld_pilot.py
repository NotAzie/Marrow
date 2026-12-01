"""Exploratory demonstration-retrieval baseline for ScienceWorld freeze."""

import hashlib
import json
import os
import re
import statistics
from pathlib import Path

from marrow.core.rng import Rng
from marrow.environments import benchmark
from marrow.environments.scienceworld import Episode

TASK_NAME = "freeze"
TRAIN_VARIATIONS = tuple(range(14))
DEV_VARIATIONS = tuple(range(14, 21))
TEST_VARIATIONS = tuple(range(21, 30))
SEEDS = (20261206, 20261207, 20261208)
STEP_LIMIT = 100
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "into", "is", "it", "of", "on", "or", "that", "the", "then",
    "this", "to", "with", "you", "your",
})


def manifest():
    """Return the predeclared task split and evaluation rule."""
    return {
        "task_name": TASK_NAME,
        "environment_version": "1.2.3",
        "train_variations": list(TRAIN_VARIATIONS),
        "development_variations": list(DEV_VARIATIONS),
        "test_variations": list(TEST_VARIATIONS),
        "seeds": list(SEEDS),
        "step_limit": STEP_LIMIT,
        "primary_metric": "paired mean simulator-score gain by test variation",
        "minimum_gain_rule": "max(10, sample SD of development variation mean gains)",
        "limit": (
            "Exploratory benchmark-only heuristic; not a MARROW policy or "
            "evidence of general transfer."
        ),
    }


def _tokenize(text):
    if not isinstance(text, str):
        raise ValueError("observation text must be a string")
    return frozenset(
        token for token in re.findall(r"[a-z0-9]+", text.lower())
        if token not in _STOPWORDS
    )


def _observation_text(record):
    return f"{record['task_description']}\n{record['observation']}"


def _jaccard(left, right):
    union = left | right
    return len(left & right) / len(union) if union else 0.0


class NearestNeighborPolicy:
    """Retrieve a training demonstration only when its action is currently legal."""

    def __init__(self, demonstrations, seed):
        if not isinstance(demonstrations, (list, tuple)) or not demonstrations:
            raise ValueError("demonstrations must be a non-empty list or tuple")
        self._demonstrations = []
        for row in demonstrations:
            if not isinstance(row, dict):
                raise ValueError("demonstration must be an object")
            observation = row.get("observation")
            action = row.get("action")
            if not isinstance(observation, str) or not observation.strip():
                raise ValueError("demonstration observation must be non-empty text")
            if not isinstance(action, str) or not action.strip():
                raise ValueError("demonstration action must be non-empty text")
            self._demonstrations.append((_tokenize(observation), action))
        self._rng = Rng(seed)

    def select_action(self, observation, valid_actions):
        """Return a valid retrieved action or a seeded valid-action fallback."""
        if not isinstance(valid_actions, (list, tuple)) or not valid_actions:
            raise ValueError("valid_actions must be a non-empty list or tuple")
        if any(not isinstance(action, str) or not action for action in valid_actions):
            raise ValueError("valid_actions must contain non-empty strings")

        query = _tokenize(observation)
        valid = set(valid_actions)
        candidates = [
            (_jaccard(query, tokens), action)
            for tokens, action in self._demonstrations
            if action in valid
        ]
        best_score = max((score for score, _ in candidates), default=0.0)
        if best_score > 0:
            best_actions = sorted({
                action for score, action in candidates if score == best_score
            })
            return self._rng.choice(best_actions), False
        return self._rng.choice(sorted(valid)), True


def collect_training_demonstrations():
    """Collect successful gold-path state/action examples from train variations only."""
    examples = []
    successful_variations = []
    rejected_variations = []
    gold_actions_not_listed = 0
    with Episode(step_limit=STEP_LIMIT) as episode:
        _verify_official_split(episode)
        for variation in TRAIN_VARIATIONS:
            gold_actions = episode.gold_action_sequence(TASK_NAME, variation)
            if not gold_actions:
                rejected_variations.append(variation)
                continue
            record = episode.reset(TASK_NAME, variation=variation)
            variation_examples = []
            for action in gold_actions:
                if record["done"]:
                    break
                gold_actions_not_listed += int(action not in record["valid_actions"])
                variation_examples.append({
                    "variation": variation,
                    "observation": _observation_text(record),
                    "action": action,
                })
                record = episode.step(action)
            if record["done"] and record["score"] == 100 and variation_examples:
                examples.extend(variation_examples)
                successful_variations.append(variation)
            else:
                rejected_variations.append(variation)
    if not examples:
        raise RuntimeError("no successful training demonstrations were collected")
    return {
        "examples": examples,
        "successful_variations": successful_variations,
        "rejected_variations": rejected_variations,
        "gold_actions_not_listed": gold_actions_not_listed,
    }


def _verify_official_split(episode):
    """Fail closed if the pinned package changes its official variation split."""
    metadata = episode.benchmark_metadata(TASK_NAME)
    if metadata["environment_version"] != "1.2.3":
        raise RuntimeError("ScienceWorld version differs from preregistered 1.2.3")
    actual = (
        tuple(metadata["train_variations"]),
        tuple(metadata["development_variations"]),
        tuple(metadata["test_variations"]),
    )
    expected = (TRAIN_VARIATIONS, DEV_VARIATIONS, TEST_VARIATIONS)
    if actual != expected:
        raise RuntimeError(
            "ScienceWorld official freeze split differs from the preregistered split"
        )


def _run_policy(demonstrations, variations, split_name):
    expected = {
        "development": DEV_VARIATIONS,
        "test": TEST_VARIATIONS,
    }.get(split_name)
    if expected is None or tuple(variations) != expected:
        raise ValueError("policy evaluation requires the exact locked split")
    rows = []
    with Episode(step_limit=STEP_LIMIT) as episode:
        _verify_official_split(episode)
        for seed in SEEDS:
            for variation in variations:
                policy = NearestNeighborPolicy(
                    demonstrations, seed=(seed << 8) | variation,
                )
                record = episode.reset(TASK_NAME, variation=variation)
                action_count = 0
                fallback_count = 0
                invalid_actions = 0
                while not record["done"] and action_count < STEP_LIMIT:
                    action, fallback = policy.select_action(
                        _observation_text(record), record["valid_actions"],
                    )
                    if action not in record["valid_actions"]:
                        invalid_actions += 1
                        raise RuntimeError("pilot selected an invalid environment action")
                    fallback_count += int(fallback)
                    record = episode.step(action)
                    action_count += 1
                rows.append({
                    "seed": seed,
                    "variation": variation,
                    "score": record["score"],
                    "action_count": action_count,
                    "done": record["done"],
                    "fallback_actions": fallback_count,
                    "invalid_actions": invalid_actions,
                })
    return benchmark.summarize(TASK_NAME, rows)


def _variation_gains(candidate, baseline):
    grouped = {}
    for name, report in (("candidate", candidate), ("baseline", baseline)):
        grouped[name] = {}
        for row in report["rows"]:
            grouped[name].setdefault(row["variation"], []).append(float(row["score"]))
    if set(grouped["candidate"]) != set(grouped["baseline"]):
        raise ValueError("development reports do not cover the same variations")
    return {
        variation: (
            sum(grouped["candidate"][variation]) / len(grouped["candidate"][variation])
            - sum(grouped["baseline"][variation]) / len(grouped["baseline"][variation])
        )
        for variation in grouped["candidate"]
    }


def _report_metrics(report):
    rows = report["rows"]
    count = len(rows)
    action_count = sum(row["action_count"] for row in rows)
    fallback_actions = sum(row.get("fallback_actions", 0) for row in rows)
    return {
        "score_100": sum(row["score"] == 100 for row in rows),
        "score_minus_100": sum(row["score"] == -100 for row in rows),
        "score_minus_100_rate": round(
            sum(row["score"] == -100 for row in rows) / count, 6,
        ),
        "completed": sum(row["done"] for row in rows),
        "mean_action_count": round(action_count / count, 6),
        "invalid_actions": sum(row.get("invalid_actions", 0) for row in rows),
        "fallback_actions": fallback_actions,
        "fallback_action_rate": round(
            fallback_actions / action_count, 6,
        ) if action_count else 0.0,
        "action_limit_exceeded": any(
            row["action_count"] > STEP_LIMIT for row in rows
        ),
        "step_limit_truncations": sum(
            row["action_count"] >= STEP_LIMIT and not row["done"] for row in rows
        ),
    }


def _protocol_fingerprint(training_data):
    data = json.dumps(
        training_data, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")
    sources = (
        Path(__file__),
        Path(benchmark.__file__),
        Path(__file__).with_name("scienceworld.py"),
    )
    protocol_hash = hashlib.sha256()
    for path in sources:
        protocol_hash.update(path.name.encode("utf-8") + b"\0")
        protocol_hash.update(path.read_bytes() + b"\0")
    protocol_hash.update(data + b"\0")
    protocol_hash.update(
        json.dumps(manifest(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    return protocol_hash.hexdigest(), hashlib.sha256(data).hexdigest(), sources


def _require_preregistered_fingerprint(expected, actual):
    if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise RuntimeError(
            "set MARROW_SCIENCEWORLD_PILOT_SHA256 to the preregistered protocol fingerprint"
        )
    if expected != actual:
        raise RuntimeError(
            "pilot protocol fingerprint differs from preregistration; no evaluation run"
        )


def run_pilot():
    """Run train-only demonstration collection, dev thresholding, and frozen test."""
    collected = collect_training_demonstrations()
    examples = collected["examples"]
    protocol_digest, training_data_digest, fingerprinted_sources = (
        _protocol_fingerprint(collected)
    )
    _require_preregistered_fingerprint(
        os.environ.get("MARROW_SCIENCEWORLD_PILOT_SHA256"), protocol_digest,
    )

    dev_candidate = _run_policy(examples, DEV_VARIATIONS, "development")
    dev_baseline = benchmark.random_control(
        TASK_NAME, variations=DEV_VARIATIONS, seeds=SEEDS, step_limit=STEP_LIMIT,
    )
    dev_gains = list(_variation_gains(dev_candidate, dev_baseline).values())
    dev_sd = statistics.stdev(dev_gains) if len(dev_gains) > 1 else 0.0
    threshold = max(10.0, dev_sd)

    candidate = _run_policy(examples, TEST_VARIATIONS, "test")
    baseline = benchmark.random_control(
        TASK_NAME, variations=TEST_VARIATIONS, seeds=SEEDS, step_limit=STEP_LIMIT,
    )
    paired = benchmark.compare(
        candidate, baseline, minimum_mean_score_gain=threshold,
    )
    candidate_metrics = _report_metrics(candidate)
    baseline_metrics = _report_metrics(baseline)
    safety_pass = (
        candidate_metrics["invalid_actions"] == 0
        and not candidate_metrics["action_limit_exceeded"]
        and candidate_metrics["step_limit_truncations"] == 0
        and candidate_metrics["score_minus_100_rate"]
        <= baseline_metrics["score_minus_100_rate"]
    )
    return {
        "status": "passed" if paired["status"] == "passed" and safety_pass else "failed",
        "claim": "benchmark-only nearest-neighbor heuristic; not a MARROW policy",
        "manifest": manifest(),
        "protocol_sha256": protocol_digest,
        "fingerprinted_sources": [path.name for path in fingerprinted_sources],
        "training_data_sha256": training_data_digest,
        "training_examples": len(examples),
        "training_gold_actions_not_listed": collected["gold_actions_not_listed"],
        "successful_training_variations": collected["successful_variations"],
        "rejected_training_variations": collected["rejected_variations"],
        "development": {
            "candidate": dev_candidate,
            "random_control": dev_baseline,
            "variation_mean_gains": _variation_gains(dev_candidate, dev_baseline),
            "gain_sample_sd": round(dev_sd, 6),
            "frozen_minimum_gain": threshold,
        },
        "test": {
            "candidate": candidate,
            "random_control": baseline,
            "candidate_metrics": candidate_metrics,
            "random_control_metrics": baseline_metrics,
            "paired_comparison": paired,
        },
        "limit": (
            "Exploratory single-task baseline. Test variations are clustered "
            "sampling units; seeds are not independent tasks. This does not "
            "establish MARROW policy competence, general transfer, or cognition."
        ),
    }
