"""Empirical sandbox transition model. Contract: contracts/cognition/world_model.md"""

import hashlib
import json
import math
from bisect import insort

from marrow.body import budget
from marrow.hands import sandbox
from marrow.memory import episodic, semantic

MAX_HISTORY = 2000
MAX_DIRECTORY_ENTRIES = 128
MIN_SUPPORT_EPISODES = 3
MIN_RELIABLE_SUPPORT = MIN_SUPPORT_EPISODES
PATH_FIELDS = ("path", "source", "destination", "left", "right", "directory")
KNOWLEDGE_STATE_OPS = frozenset({"assert_belief", "contradict_belief", "rest"})
RESOURCE_STATE_OPS = frozenset({
    "write", "append", "mkdir", "delete", "move", "fetch_url", "fetch_paper",
    "assert_belief", "compose_file", "split_file", "journal", "ask_user", "rest",
})


# Contract signature: capture(step) -> state
def capture(step):
    """Read a compact, confined snapshot of the paths an action can affect."""
    op, args = _action(step)
    root = sandbox.confine(".")
    paths = {}
    for field in PATH_FIELDS:
        value = args.get(field)
        if not isinstance(value, str):
            continue
        path = sandbox.confine(value)
        relative = path.relative_to(root).as_posix() or "."
        if not path.exists():
            fact = {"kind": "missing"}
        elif path.is_file():
            digest = hashlib.sha256()
            size = 0
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    size += len(chunk)
                    digest.update(chunk)
            fact = {
                "kind": "file",
                "size": size,
                "sha256": digest.hexdigest(),
            }
        elif path.is_dir():
            names = []
            count = 0
            for child in path.iterdir():
                count += 1
                name = child.name
                insort(names, name)
                if len(names) > MAX_DIRECTORY_ENTRIES:
                    names.pop()
            fact = {
                "kind": "directory",
                "children_count": count,
                "children": names,
                "children_truncated": count > MAX_DIRECTORY_ENTRIES,
            }
        else:
            fact = {"kind": "other"}
        paths[field] = {"path": relative, **fact}
    state = {"paths": paths}
    if op in KNOWLEDGE_STATE_OPS:
        state["beliefs"] = semantic.fingerprint()
    if op in RESOURCE_STATE_OPS:
        state["resources"] = {"budget_units": budget.remaining()}
    return state


# Contract signature: observe(before, action, after, outcome) -> transition
def observe(before, action, after, outcome):
    """Construct one validated transition record for its caller's episode."""
    before = _json_object(before, "before")
    after = _json_object(after, "after")
    op, args = _action(action)
    outcome = _json_object(outcome, "outcome")
    effect = outcome.get("effect")
    ok = outcome.get("ok")
    if not isinstance(effect, str) or not effect.strip():
        raise ValueError("outcome.effect must be a non-empty string")
    if not isinstance(ok, bool):
        raise ValueError("outcome.ok must be a bool")
    normalized_action = {"op": op, "args": args}
    return {
        "key": _key(before, normalized_action),
        "action": normalized_action,
        "before": before,
        "after": after,
        "effect": effect,
        "ok": ok,
    }


# Contract signature: predict(before, action) -> report
def predict(before, action):
    """Return empirical one-step outcomes for an exact state/action pair."""
    before = _json_object(before, "before")
    op, args = _action(action)
    key = _key(before, {"op": op, "args": args})
    matches = _matching_episode_transitions(key)
    return _prediction_from_matches(matches)


def _prediction_from_matches(matches):
    if not matches:
        return {"status": "unknown", "samples": 0, "outcomes": [], "outcome_entropy_bits": None}

    samples = len(matches)
    if samples < MIN_SUPPORT_EPISODES:
        return {
            "status": "low_support",
            "samples": samples,
            "outcomes": [],
            "outcome_entropy_bits": None,
            "minimum_support": MIN_SUPPORT_EPISODES,
        }
    grouped = {}
    for source, transition in matches:
        identity = _canonical({
            "effect": transition["effect"],
            "ok": transition["ok"],
            "after": transition["after"],
        })
        row = grouped.setdefault(
            identity,
            {
                "effect": transition["effect"],
                "ok": transition["ok"],
                "next_state": transition["after"],
                "count": 0,
                "sources": [],
            },
        )
        row["count"] += 1
        if source not in row["sources"]:
            row["sources"].append(source)

    samples = len(matches)
    outcomes = sorted(grouped.values(), key=lambda row: (-row["count"], row["effect"], _canonical(row["next_state"])))
    entropy = 0.0
    for row in outcomes:
        row["probability"] = row["count"] / samples
        probability = row["probability"]
        entropy -= probability * math.log2(probability)
    return {
        "status": "known",
        "samples": samples,
        "outcomes": outcomes,
        "outcome_entropy_bits": round(entropy, 6),
    }


# Contract signature: simulate(before, action, sample=0) -> transition
def simulate(before, action, sample=0):
    """Replay one observed successor; unknown transitions stay unknown."""
    if isinstance(sample, bool) or not isinstance(sample, int) or sample < 0:
        raise ValueError("sample must be an int >= 0")
    before = _json_object(before, "before")
    op, args = _action(action)
    matches = _matching_transitions(_key(before, {"op": op, "args": args}))
    return _simulate_from_matches(matches, sample)


def _simulate_from_matches(matches, sample):
    if not matches:
        return {
            "kind": "observed_replay",
            "status": "unknown",
            "samples": 0,
            "next_state": None,
            "source": None,
        }
    if sample >= len(matches):
        raise ValueError(f"sample {sample} outside {len(matches)} observed transitions")
    source, transition = matches[sample]
    return {
        "kind": "observed_replay",
        "status": "known",
        "samples": len(matches),
        "next_state": _copy(transition["after"]),
        "effect": transition["effect"],
        "ok": transition["ok"],
        "source": source,
    }


# Contract signature: rollout(before, actions, max_branches=64) -> report
def rollout(before, actions, max_branches=64):
    """Compose supported transitions into bounded, provenance-bearing scenarios."""
    return _rollout(before, actions, max_branches, transition_index=None)


def _rollout_from_index(before, actions, transition_index, max_branches=64):
    return _rollout(before, actions, max_branches, transition_index)


def _build_transition_index(include_all=True, include_episodes=True):
    all_matches = {}
    episode_matches = {}
    for entry in episodic.tail(MAX_HISTORY):
        body = entry.get("body", {})
        transitions = body.get("world_transitions", []) if isinstance(body, dict) else []
        if not isinstance(transitions, list):
            continue
        seen_in_episode = set()
        for transition in transitions:
            stored = _validate_stored_transition(transition)
            if stored is None:
                continue
            key = stored["key"]
            if include_all:
                all_matches.setdefault(key, []).append((entry["id"], stored))
            if include_episodes and key not in seen_in_episode:
                episode_matches.setdefault(key, []).append((entry["id"], stored))
                seen_in_episode.add(key)
    return {
        "all": all_matches,
        "episodes": episode_matches,
    }


def _predict_from_index(before, action, transition_index):
    before = _json_object(before, "before")
    op, args = _action(action)
    key = _key(before, {"op": op, "args": args})
    return _prediction_from_matches(
        transition_index["episodes"].get(key, [])
    )


def _simulate_from_index(before, action, sample, transition_index):
    if isinstance(sample, bool) or not isinstance(sample, int) or sample < 0:
        raise ValueError("sample must be an int >= 0")
    before = _json_object(before, "before")
    op, args = _action(action)
    key = _key(before, {"op": op, "args": args})
    return _simulate_from_matches(
        transition_index["all"].get(key, []), sample
    )


def _rollout(before, actions, max_branches, transition_index):
    if not isinstance(actions, (list, tuple)):
        raise ValueError("actions must be an ordered list or tuple")
    if (
        isinstance(max_branches, bool) or not isinstance(max_branches, int)
        or not 1 <= max_branches <= 256
    ):
        raise ValueError("max_branches must be an int from 1 through 256")
    initial = _json_object(before, "before")
    normalized = [_action(action) for action in actions]
    normalized = [{"op": op, "args": args} for op, args in normalized]
    frontier = [{
        "probability": 1.0,
        "state": initial,
        "transitions": [],
        "status": "active",
    }]
    truncated_probability = 0.0
    step_reports = []

    for index, action in enumerate(normalized):
        expanded = []
        for branch in frontier:
            if branch["status"] != "active":
                expanded.append(branch)
                continue
            if transition_index is None:
                prediction = predict(branch["state"], action)
            else:
                prediction = _predict_from_index(
                    branch["state"], action, transition_index
                )
            if prediction["status"] in {"unknown", "low_support"}:
                stopped = _copy(branch)
                stopped["status"] = "unknown"
                stopped["abstention"] = prediction["status"]
                stopped["stopped_at"] = index
                expanded.append(stopped)
                continue
            for outcome in prediction["outcomes"]:
                next_branch = _copy(branch)
                next_state = _copy(outcome["next_state"])
                next_branch["probability"] *= outcome["probability"]
                next_branch["state"] = next_state
                next_branch["transitions"].append({
                    "op": action["op"],
                    "args": _copy(action["args"]),
                    "effect": outcome["effect"],
                    "ok": outcome["ok"],
                    "next_state": next_state,
                    "sources": list(outcome["sources"]),
                })
                expanded.append(next_branch)

        expanded.sort(key=lambda branch: (
            -branch["probability"],
            _canonical(branch["state"]),
            _canonical(branch["transitions"]),
        ))
        if len(expanded) > max_branches:
            dropped = expanded[max_branches:]
            truncated_probability += math.fsum(item["probability"] for item in dropped)
            expanded = expanded[:max_branches]
        frontier = expanded
        step_reports.append({
            "index": index,
            "branches": len(frontier),
            "unknown_probability": round(math.fsum(
                branch["probability"] for branch in frontier
                if branch["status"] == "unknown"
            ), 12),
            "truncated_probability": round(truncated_probability, 12),
        })

    for branch in frontier:
        if branch["status"] == "active":
            branch["status"] = "known"
    unknown_probability = math.fsum(
        branch["probability"] for branch in frontier if branch["status"] == "unknown"
    )
    known_probability = math.fsum(
        branch["probability"] for branch in frontier if branch["status"] == "known"
    )
    if unknown_probability == 0.0 and truncated_probability == 0.0:
        status = "known"
    elif known_probability > 0.0 or truncated_probability > 0.0 or any(
        branch["transitions"] for branch in frontier
    ):
        status = "partial"
    else:
        status = "unknown"
    return {
        "status": status,
        "horizon": len(normalized),
        "steps": step_reports,
        "branches": frontier,
        "known_probability": round(known_probability, 12),
        "unknown_probability": round(unknown_probability, 12),
        "truncated_probability": round(truncated_probability, 12),
    }


# Contract signature: scope(before, action) -> report
def scope(before, action):
    """Describe exact-key support and abstention without predicting unseen states."""
    before = _json_object(before, "before")
    op, args = _action(action)
    key = _key(before, {"op": op, "args": args})
    matches = _matching_episode_transitions(key)
    samples = len(matches)
    if samples == 0:
        status = "unknown"
    elif samples < MIN_SUPPORT_EPISODES:
        status = "low_support"
    else:
        status = "exact_support"
    return {
        "status": status,
        "samples": samples,
        "minimum_support": MIN_SUPPORT_EPISODES,
        "generalizes": False,
        "counterfactuals": False,
        "limit": "Exact-key evidence only; no abstraction or causal intervention support.",
    }


# Contract signature: calibrate() -> report
def calibrate():
    """Score historical forecasts prequentially, never training on the event being scored."""
    counts_by_key = {}
    forecasts = []
    for entry in episodic.tail(MAX_HISTORY):
        body = entry.get("body", {})
        transitions = body.get("world_transitions", []) if isinstance(body, dict) else []
        if not isinstance(transitions, list):
            continue
        episode_keys = set()
        for transition in transitions:
            stored = _validate_stored_transition(transition)
            if stored is None:
                continue
            key = stored["key"]
            effect = stored["effect"]
            ok = stored["ok"]
            after = stored["after"]
            if key in episode_keys:
                continue
            episode_keys.add(key)
            identity = _canonical({"effect": effect, "ok": ok, "after": after})
            counts = counts_by_key.setdefault(key, {})
            if counts:
                total = sum(row["count"] for row in counts.values())
                classes = set(counts)
                classes.add(identity)
                predicted = min(
                    counts,
                    key=lambda item: (
                        -counts[item]["count"],
                        counts[item]["effect"],
                        _canonical(counts[item]["after"]),
                    ),
                )
                brier = math.fsum(
                    ((counts[item]["count"] / total) - (item == identity)) ** 2
                    if item in counts else 1.0
                    for item in classes
                )
                forecasts.append({
                    "brier": brier,
                    "confidence": counts[predicted]["count"] / total,
                    "correct": predicted == identity,
                })
            row = counts.setdefault(identity, {"count": 0, "effect": effect, "after": after})
            row["count"] += 1

    if not forecasts:
        return {
            "status": "insufficient_data",
            "sampling_unit": "episode_per_state_action_key",
            "forecasts": 0,
            "brier_score": None,
            "top_label_ece": None,
            "bins": [],
        }

    bins = {}
    for forecast in forecasts:
        index = min(9, int(forecast["confidence"] * 10))
        row = bins.setdefault(index, {"count": 0, "confidence": 0.0, "correct": 0})
        row["count"] += 1
        row["confidence"] += forecast["confidence"]
        row["correct"] += int(forecast["correct"])

    bin_reports = []
    ece = 0.0
    for index in sorted(bins):
        row = bins[index]
        mean_confidence = row["confidence"] / row["count"]
        accuracy = row["correct"] / row["count"]
        gap = abs(mean_confidence - accuracy)
        ece += row["count"] / len(forecasts) * gap
        bin_reports.append({
            "lower": round(index / 10, 1),
            "upper": round((index + 1) / 10, 1),
            "count": row["count"],
            "mean_confidence": round(mean_confidence, 6),
            "accuracy": round(accuracy, 6),
            "gap": round(gap, 6),
        })
    return {
        "status": "measured",
        "sampling_unit": "episode_per_state_action_key",
        "forecasts": len(forecasts),
        "brier_score": round(math.fsum(item["brier"] for item in forecasts) / len(forecasts), 6),
        "top_label_ece": round(ece, 6),
        "bins": bin_reports,
    }


# Contract signature: hypothesize(action, min_support=2) -> report
def hypothesize(action, min_support=2):
    """Generate competing observational hypotheses from same-action episodes."""
    op, args = _action(action)
    if (
        isinstance(min_support, bool) or not isinstance(min_support, int)
        or not 2 <= min_support <= 50
    ):
        raise ValueError("min_support must be an int from 2 through 50")
    normalized_action = {"op": op, "args": args}
    records = []
    for entry in episodic.tail(MAX_HISTORY):
        body = entry.get("body", {})
        transitions = body.get("world_transitions", []) if isinstance(body, dict) else []
        if not isinstance(transitions, list):
            continue
        for transition in transitions:
            stored = _validate_stored_transition(transition)
            if stored is None:
                continue
            if _canonical(stored["action"]) != _canonical(normalized_action):
                continue
            records.append({
                "source": entry.get("id"),
                "before": stored["before"],
                "outcome": _canonical({"effect": stored["effect"], "ok": stored["ok"]}),
                "effect": stored["effect"],
                "ok": stored["ok"],
            })
            break

    if len(records) < min_support * 2:
        return _hypothesis_report("insufficient_evidence", normalized_action, records, [])

    feature_groups = {}
    for record in records:
        for feature, value in _flatten_features(record["before"]).items():
            value_key = _canonical(value)
            group = feature_groups.setdefault(feature, {}).setdefault(value_key, {
                "value": value, "records": [],
            })
            group["records"].append(record)

    outcome_counts = _count_outcomes(records)
    baseline_entropy = _entropy_counts(outcome_counts)
    candidates = []
    for feature, groups in feature_groups.items():
        supported = [
            (value_key, group) for value_key, group in groups.items()
            if len(group["records"]) >= min_support
        ]
        if len(supported) < 2:
            continue
        distributions = [_distribution(group["records"]) for _, group in supported]
        if all(distribution == distributions[0] for distribution in distributions[1:]):
            continue
        total = sum(len(group["records"]) for _, group in supported)
        supported_records = [
            record for _, group in supported for record in group["records"]
        ]
        supported_entropy = _entropy_counts(_count_outcomes(supported_records))
        conditional_entropy = math.fsum(
            len(group["records"]) / total
            * _entropy_counts(_count_outcomes(group["records"]))
            for _, group in supported
        )
        gain = max(0.0, supported_entropy - conditional_entropy)
        source_ids = []
        for _, group in supported:
            for record in group["records"]:
                source = record["source"]
                if isinstance(source, str) and source not in source_ids:
                    source_ids.append(source)
        values = [{
            "value": group["value"],
            "support": len(group["records"]),
            "outcomes": distributions[index],
        } for index, (_, group) in enumerate(supported)]
        candidates.append({
            "kind": "observational_association",
            "action": _copy(normalized_action),
            "feature": feature,
            "values": values,
            "baseline_outcomes": _distribution(supported_records),
            "information_gain_bits": round(gain, 6),
            "sources": source_ids,
            "discriminating_observation": {
                "action": _copy(normalized_action),
                "feature": feature,
                "measure": "the before-state feature and observed effect/ok outcome",
                "minimum_additional_per_value": 1,
            },
            "limit": "This association is observational, not causal.",
        })
    candidates.sort(key=lambda item: (-item["information_gain_bits"], item["feature"]))
    candidates = candidates[:32]
    status = "candidates" if candidates else "insufficient_evidence"
    return _hypothesis_report(status, normalized_action, records, candidates, baseline_entropy)


# Contract signature: select_experiment(hypothesis_report) -> report
def select_experiment(hypothesis_report):
    """Select the highest-information discriminating observation without executing it."""
    if not isinstance(hypothesis_report, dict):
        raise ValueError("hypothesis_report must be a dict")
    hypotheses = hypothesis_report.get("hypotheses")
    if not isinstance(hypotheses, list):
        raise ValueError("hypothesis_report hypotheses must be a list")
    ranked = []
    for hypothesis in hypotheses:
        if not isinstance(hypothesis, dict):
            raise ValueError("hypothesis candidate must be a dict")
        try:
            validated = _validate_hypothesis(hypothesis)
        except ValueError as exc:
            raise ValueError(f"malformed hypothesis candidate: {exc}") from exc
        gain = hypothesis.get("information_gain_bits")
        if (
            isinstance(gain, bool)
            or not isinstance(gain, (int, float))
            or not _is_finite_number(gain)
            or gain < 0
        ):
            raise ValueError("hypothesis information_gain_bits must be non-negative")
        values = validated["values"]
        derived_gain = _hypothesis_information_gain(
            values, validated["baseline_outcomes"],
        )
        if not math.isclose(gain, derived_gain, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError("hypothesis information gain does not match reported counts")
        discriminator = _validate_discriminating_observation(
            hypothesis.get("discriminating_observation"),
            validated["action"],
            validated["feature"],
        )
        support = [row["support"] for row in values]
        weakest_support = min(support)
        ranked.append({
            "rank": 0,
            "feature": validated["feature"],
            "action": validated["action"],
            "information_gain_bits": derived_gain,
            "weakest_value_support": weakest_support,
            "discriminating_observation": discriminator,
            "sources": list(validated["sources"]),
        })
    ranked.sort(
        key=lambda row: (
            -row["information_gain_bits"],
            row["weakest_value_support"],
            row["feature"],
        )
    )
    for index, row in enumerate(ranked, 1):
        row["rank"] = index
    return {
        "status": "experiment_ready" if ranked else "insufficient_evidence",
        "selected": ranked[0] if ranked else None,
        "ranked": ranked[:32],
        "limit": (
            "Ranking prioritizes observations, not truth; it does not execute "
            "experiments or establish causality."
        ),
    }


def _validate_discriminating_observation(observation, action, feature):
    if not isinstance(observation, dict):
        raise ValueError("hypothesis requires a discriminating observation")
    try:
        op, args = _action(observation.get("action"))
    except ValueError as exc:
        raise ValueError("discriminating observation action is malformed") from exc
    expected_action = _canonical(action)
    if _canonical({"op": op, "args": args}) != expected_action:
        raise ValueError("discriminating observation action must match hypothesis action")
    if observation.get("feature") != feature:
        raise ValueError("discriminating observation feature must match hypothesis feature")
    if observation.get("measure") != "the before-state feature and observed effect/ok outcome":
        raise ValueError("discriminating observation measure is unsupported")
    minimum = observation.get("minimum_additional_per_value")
    if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum != 1:
        raise ValueError("discriminating observation minimum must be one per value")
    return {
        "action": _copy(action),
        "feature": feature,
        "measure": "the before-state feature and observed effect/ok outcome",
        "minimum_additional_per_value": 1,
    }


# Contract signature: evaluate_hypothesis(hypothesis) -> report
def evaluate_hypothesis(hypothesis):
    """Compare a candidate and its unconditional baseline on later episodes."""
    candidate = _validate_hypothesis(hypothesis)
    source_numbers = [int(source[3:]) for source in candidate["sources"]]
    cutoff = max(source_numbers)
    action_key = _canonical(candidate["action"])
    value_distributions = {
        _canonical(row["value"]): _probability_map(row["outcomes"])
        for row in candidate["values"]
    }
    baseline = _probability_map(candidate["baseline_outcomes"])
    history = episodic.tail(MAX_HISTORY)
    if not _matches_training_evidence(candidate, action_key, history):
        return {
            "status": "insufficient_data",
            "reason": "training_evidence_unavailable",
            "training_sources": list(candidate["sources"]),
            "held_out_sources": [],
            "held_out_samples": 0,
            "candidate_brier": None,
            "baseline_brier": None,
            "improvement": None,
            "supported": None,
        }
    candidate_scores = []
    baseline_scores = []
    held_out_sources = []
    for entry in history:
        source = entry.get("id")
        if not isinstance(source, str) or not source.startswith("ep-"):
            continue
        suffix = source[3:]
        if not suffix.isdigit() or int(suffix) <= cutoff:
            continue
        body = entry.get("body", {})
        transitions = body.get("world_transitions", []) if isinstance(body, dict) else []
        if not isinstance(transitions, list):
            continue
        source_used = False
        for transition in transitions:
            stored = _validate_stored_transition(transition)
            if stored is None:
                continue
            if _canonical(stored["action"]) != action_key:
                continue
            before = stored["before"]
            effect = stored["effect"]
            ok = stored["ok"]
            features = _flatten_features(before)
            value_key = _canonical(features[candidate["feature"]]) if candidate["feature"] in features else None
            predicted = value_distributions.get(value_key)
            if predicted is not None:
                actual = _canonical({"effect": effect, "ok": ok})
                candidate_scores.append(_brier(predicted, actual))
                baseline_scores.append(_brier(baseline, actual))
                source_used = True
            break
        if source_used and source not in held_out_sources:
            held_out_sources.append(source)

    common = {
        "training_sources": list(candidate["sources"]),
        "held_out_sources": held_out_sources,
        "held_out_samples": len(candidate_scores),
    }
    if not candidate_scores:
        return {
            "status": "insufficient_data", **common,
            "candidate_brier": None, "baseline_brier": None,
            "improvement": None, "supported": None,
        }
    candidate_brier = math.fsum(candidate_scores) / len(candidate_scores)
    baseline_brier = math.fsum(baseline_scores) / len(baseline_scores)
    return {
        "status": "evaluated", **common,
        "candidate_brier": round(candidate_brier, 6),
        "baseline_brier": round(baseline_brier, 6),
        "improvement": round(baseline_brier - candidate_brier, 6),
        "supported": candidate_brier < baseline_brier,
    }


# Contract signature: assess_intervention(action, min_support=2) -> report
def assess_intervention(action, min_support=2):
    """Summarize episode-level observational evidence without identifying causality."""
    op, args = _action(action)
    if (
        isinstance(min_support, bool)
        or not isinstance(min_support, int)
        or not 2 <= min_support <= 50
    ):
        raise ValueError("min_support must be an int from 2 through 50")
    normalized = {"op": op, "args": args}
    records = []
    for entry in episodic.tail(MAX_HISTORY):
        body = entry.get("body", {})
        transitions = body.get("world_transitions", []) if isinstance(body, dict) else []
        if not isinstance(transitions, list):
            continue
        for transition in transitions:
            stored = _validate_stored_transition(transition)
            if stored is None:
                continue
            if _canonical(stored["action"]) != _canonical(normalized):
                continue
            records.append({
                "source": entry.get("id"),
                "before": stored["before"],
                "ok": stored["ok"],
            })
            break

    if len(records) < min_support:
        return {
            "status": "insufficient_data",
            "action": normalized,
            "samples": len(records),
            "causal_status": "not_identified",
            "support": "observational",
            "confounding_status": "not_assessed",
            "varying_before_features": [],
            "limitations": [
                "The records are not a randomized or explicitly controlled intervention.",
                "No causal effect is identified from correlated action outcomes.",
            ],
        }

    exact_states = {}
    for record in records:
        state_key = _canonical(record["before"])
        row = exact_states.setdefault(state_key, {"before": record["before"], "ok": [], "sources": []})
        row["ok"].append(record["ok"])
        if record["source"] not in row["sources"]:
            row["sources"].append(record["source"])

    controlled = [
        {
            "before": row["before"],
            "samples": len(row["ok"]),
            "success_rate": round(sum(row["ok"]) / len(row["ok"]), 6),
            "sources": row["sources"],
        }
        for row in exact_states.values()
        if len(row["ok"]) >= min_support
    ]
    feature_support = {}
    for record in records:
        for feature, value in _flatten_features(record["before"]).items():
            feature_support.setdefault(feature, set()).add(_canonical(value))
    varying_features = sorted(
        feature for feature, values in feature_support.items() if len(values) >= 2
    )
    return {
        "status": "assessed",
        "action": normalized,
        "samples": len(records),
        "causal_status": "not_identified",
        "support": "observational",
        "confounding_status": "not_assessed",
        "varying_before_features": varying_features[:64],
        "controlled_before_states": controlled,
        "limitations": [
            "Repeated outcomes at the same exact before-state are descriptive support only.",
            "Alternative explanations and hidden confounders have not been ruled out.",
            "No randomized intervention or matched no-action counterfactual was measured.",
        ],
    }


def _validate_hypothesis(hypothesis):
    if not isinstance(hypothesis, dict) or hypothesis.get("kind") != "observational_association":
        raise ValueError("hypothesis must be an observational_association candidate")
    op, args = _action(hypothesis.get("action"))
    feature = hypothesis.get("feature")
    values = hypothesis.get("values")
    sources = hypothesis.get("sources")
    if not isinstance(feature, str) or not feature or not isinstance(values, list) or len(values) < 2:
        raise ValueError("hypothesis requires a feature and at least two values")
    if not isinstance(sources, list) or not sources:
        raise ValueError("hypothesis requires source episode ids")
    if any(not isinstance(source, str) or not source.startswith("ep-") or not source[3:].isdigit() for source in sources):
        raise ValueError("hypothesis sources must be episodic ids")
    if len(set(sources)) != len(sources):
        raise ValueError("hypothesis sources must be unique")
    seen = set()
    total_support = 0
    for row in values:
        if not isinstance(row, dict) or "value" not in row:
            raise ValueError("hypothesis values require a value and positive support")
        support = row.get("support")
        if isinstance(support, bool) or not isinstance(support, int) or support <= 0:
            raise ValueError("hypothesis values require a value and positive support")
        key = _canonical(row["value"])
        if key in seen:
            raise ValueError("hypothesis feature values must be unique")
        seen.add(key)
        _probability_map(row.get("outcomes"))
        if sum(_validated_outcome_counts(row["outcomes"], support).values()) != support:
            raise ValueError("hypothesis outcome counts must match value support")
        total_support += support
    if total_support != len(sources):
        raise ValueError("hypothesis source count must match supported observations")
    _probability_map(hypothesis.get("baseline_outcomes"))
    return {
        "action": {"op": op, "args": args}, "feature": feature,
        "values": values, "sources": sources,
        "baseline_outcomes": hypothesis["baseline_outcomes"],
    }


def _matches_training_evidence(candidate, action_key, history):
    entries = {
        entry.get("id"): entry
        for entry in history
        if isinstance(entry.get("id"), str)
    }
    if any(source not in entries for source in candidate["sources"]):
        return False

    expected_values = {
        _canonical(row["value"]): row for row in candidate["values"]
    }
    grouped = {key: [] for key in expected_values}
    represented_sources = set()
    for source in candidate["sources"]:
        entry = entries[source]
        body = entry.get("body", {})
        transitions = body.get("world_transitions", []) if isinstance(body, dict) else []
        if not isinstance(transitions, list):
            continue
        for transition in transitions:
            stored = _validate_stored_transition(transition)
            if stored is None:
                continue
            if _canonical(stored["action"]) != action_key:
                continue
            before = stored["before"]
            effect = stored["effect"]
            ok = stored["ok"]
            features = _flatten_features(before)
            feature = candidate["feature"]
            if feature not in features:
                break
            value_key = _canonical(features[feature])
            if value_key in grouped:
                grouped[value_key].append({
                    "outcome": _canonical({"effect": effect, "ok": ok}),
                    "effect": effect,
                    "ok": ok,
                })
                represented_sources.add(source)
            break

    if represented_sources != set(candidate["sources"]):
        return False
    supported_records = []
    for value_key, records in grouped.items():
        expected = expected_values[value_key]
        if (
            len(records) != expected["support"]
            or _canonical(_distribution(records)) != _canonical(expected["outcomes"])
        ):
            raise ValueError("hypothesis values do not match their source episodes")
        supported_records.extend(records)
    if _canonical(_distribution(supported_records)) != _canonical(candidate["baseline_outcomes"]):
        raise ValueError("hypothesis baseline does not match its source episodes")
    return True


def _probability_map(outcomes):
    if not isinstance(outcomes, list) or not outcomes:
        raise ValueError("outcome distribution must be a non-empty list")
    probabilities = {}
    for row in outcomes:
        if not isinstance(row, dict) or not isinstance(row.get("effect"), str) or not isinstance(row.get("ok"), bool):
            raise ValueError("outcome distribution row is malformed")
        probability = row.get("probability")
        if (
            isinstance(probability, bool)
            or not isinstance(probability, (int, float))
            or not _is_finite_number(probability)
            or probability < 0
            or probability > 1
        ):
            raise ValueError("outcome probability must be finite and between zero and one")
        identity = _canonical({"effect": row["effect"], "ok": row["ok"]})
        probabilities[identity] = probability
    if not math.isclose(math.fsum(probabilities.values()), 1.0, rel_tol=0.0, abs_tol=1e-5):
        raise ValueError("outcome probabilities must sum to one")
    return probabilities


def _is_finite_number(value):
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _validated_outcome_counts(outcomes, expected_total):
    counts = {}
    for row in outcomes:
        count = row.get("count")
        probability = row["probability"]
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError("outcome count must be a positive int")
        if not math.isclose(
            probability, count / expected_total, rel_tol=0.0, abs_tol=1e-5,
        ):
            raise ValueError("outcome probability does not match its count")
        identity = _canonical({"effect": row["effect"], "ok": row["ok"]})
        if identity in counts:
            raise ValueError("outcome distribution contains duplicate outcomes")
        counts[identity] = count
    return counts


def _hypothesis_information_gain(values, baseline_outcomes):
    total = sum(row["support"] for row in values)
    baseline_counts = _validated_outcome_counts(baseline_outcomes, total)
    grouped_counts = []
    pooled_counts = {}
    for row in values:
        counts = _validated_outcome_counts(row["outcomes"], row["support"])
        grouped_counts.append((row["support"], counts))
        for outcome, count in counts.items():
            pooled_counts[outcome] = pooled_counts.get(outcome, 0) + count
    if pooled_counts != baseline_counts:
        raise ValueError("hypothesis baseline counts do not match value counts")
    gain = _entropy_counts(pooled_counts) - math.fsum(
        support / total * _entropy_counts(counts)
        for support, counts in grouped_counts
    )
    return round(max(0.0, gain), 6)


def _brier(probabilities, actual):
    identities = set(probabilities)
    identities.add(actual)
    return math.fsum((probabilities.get(identity, 0.0) - (identity == actual)) ** 2 for identity in identities)


def _flatten_features(value, prefix="", depth=0):
    """Flatten at most four mapping levels into deterministic categorical features."""
    if depth >= 4 or not isinstance(value, dict):
        return {prefix: value} if prefix else {}
    flattened = {}
    for key in sorted(value):
        name = f"{prefix}.{key}" if prefix else key
        item = value[key]
        if isinstance(item, dict) and depth < 3:
            flattened.update(_flatten_features(item, name, depth + 1))
        else:
            flattened[name] = item
        if len(flattened) >= 64:
            break
    return flattened


def _count_outcomes(records):
    counts = {}
    for record in records:
        counts[record["outcome"]] = counts.get(record["outcome"], 0) + 1
    return counts


def _distribution(records):
    counts = _count_outcomes(records)
    total = len(records)
    return [
        {
            "effect": json.loads(outcome)["effect"],
            "ok": json.loads(outcome)["ok"],
            "count": count,
            "probability": round(count / total, 6),
        }
        for outcome, count in sorted(counts.items())
    ]


def _entropy_counts(counts):
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    return -math.fsum(
        (count / total) * math.log2(count / total)
        for count in counts.values() if count
    )


def _hypothesis_report(status, action, records, hypotheses, baseline_entropy=0.0):
    return {
        "status": status,
        "action": _copy(action),
        "samples": len(records),
        "baseline_outcome_entropy_bits": round(baseline_entropy, 6),
        "hypotheses": hypotheses,
    }


def _validate_stored_transition(transition):
    if not isinstance(transition, dict):
        raise ValueError("stored world transition must be a dict")
    key = transition.get("key")
    before = transition.get("before")
    after = transition.get("after")
    effect = transition.get("effect")
    ok = transition.get("ok")
    if not isinstance(key, str) or not key:
        raise ValueError("stored world transition has invalid key")
    if not isinstance(effect, str) or not effect.strip():
        raise ValueError("stored world transition has invalid effect")
    if not isinstance(ok, bool):
        raise ValueError("stored world transition has invalid ok")
    before = _json_object(before, "stored transition before")
    after = _json_object(after, "stored transition after")
    if "action" not in transition:
        return None
    op, args = _action(transition.get("action"))
    action = {"op": op, "args": args}
    expected_key = _key(before, action)
    if key != expected_key:
        raise ValueError("stored world transition key does not match before state and action")
    return {
        "key": key,
        "action": action,
        "before": before,
        "after": after,
        "effect": effect,
        "ok": ok,
    }


def _matching_transitions(key):
    return _build_transition_index(include_episodes=False)["all"].get(key, [])


def _matching_episode_transitions(key):
    """Use at most one matching transition per episode for support estimates."""
    return _build_transition_index(include_all=False)["episodes"].get(key, [])


def _action(action):
    if not isinstance(action, dict):
        raise ValueError("action must be a step dict")
    op = action.get("op")
    args = action.get("args", {})
    if not isinstance(op, str) or not op.strip() or not isinstance(args, dict):
        raise ValueError("action requires a non-empty op and args dict")
    normalized = {key: value for key, value in args.items() if key != "subject_ref"}
    normalized = _json_object(normalized, "action.args")
    return op, normalized


def _key(before, action):
    return hashlib.sha256(_canonical({"before": before, "action": action}).encode("utf-8")).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _json_object(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON-native dict")
    copied = _copy(value)
    return copied


def _copy(value):
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"transition data is not JSON-native: {exc}") from exc
