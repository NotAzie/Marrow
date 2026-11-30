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
    matches = _matching_transitions(key)
    if not matches:
        return {"status": "unknown", "samples": 0, "outcomes": [], "outcome_entropy_bits": None}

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
    if not matches:
        return {"status": "unknown", "samples": 0, "next_state": None, "source": None}
    if sample >= len(matches):
        raise ValueError(f"sample {sample} outside {len(matches)} observed transitions")
    source, transition = matches[sample]
    return {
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
            prediction = predict(branch["state"], action)
            if prediction["status"] == "unknown":
                stopped = _copy(branch)
                stopped["status"] = "unknown"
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
        for transition in transitions:
            if not isinstance(transition, dict):
                raise ValueError("stored world transition must be a dict")
            key = transition.get("key")
            effect = transition.get("effect")
            ok = transition.get("ok")
            after = transition.get("after")
            if (
                not isinstance(key, str) or not key
                or not isinstance(effect, str) or not effect.strip()
                or not isinstance(ok, bool) or not isinstance(after, dict)
            ):
                raise ValueError("stored world transition has invalid key/effect/ok/after")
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
        "forecasts": len(forecasts),
        "brier_score": round(math.fsum(item["brier"] for item in forecasts) / len(forecasts), 6),
        "top_label_ece": round(ece, 6),
        "bins": bin_reports,
    }


def _matching_transitions(key):
    found = []
    for entry in episodic.tail(MAX_HISTORY):
        body = entry.get("body", {})
        transitions = body.get("world_transitions", []) if isinstance(body, dict) else []
        if not isinstance(transitions, list):
            continue
        for transition in transitions:
            if isinstance(transition, dict) and transition.get("key") == key:
                found.append((entry["id"], transition))
    return found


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
