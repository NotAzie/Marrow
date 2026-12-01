"""The organism's model of itself. Contract: contracts/self/model.md"""

import hashlib
import json
import math
import os
from pathlib import Path
import re

DEFAULT_STORE = Path(__file__).resolve().parents[1] / "data"

PROVENANCE_FIELDS = ("source", "episode")

_EMPTY = {
    "observations": 0,
    "updated": None,
    "kinds": {},
    "last": {},
    "source": None,
    "last_kind": None,
    "skills": {},
    "procedures": [],
    "procedure_examples": [],
    "goal_last_selected": {},
    "research": {"sources": []},
    "prediction_errors": 0,
    "last_prediction_error_tick": None,
    "prediction_error_ticks": [],
    "goal_ledger": {"goals": {}, "counts": {}},
    "adaptive_values": {
        "curiosity": 1.0,
        "competence": 1.0,
        "safety": 1.0,
    },
    "drive_conflict": None,
    "identity_snapshots": [],
}


# Contract signature: update(observation)
def update(observation):
    """Fold one observation of my own behaviour in; returns the new model."""
    _check_observation(observation)
    model = _load()
    kind = observation["kind"]

    _learn_outcomes(model, observation.get("outcomes", []), observation.get("tick", 0))
    _learn_values(model, observation.get("outcomes", []))
    _learn_procedure(model, observation.get("external_task"), _provenance(observation))
    _learn_research(model, observation.get("research"))
    visits = observation.get("goal_last_selected")
    if isinstance(visits, dict):
        model["goal_last_selected"] = visits
    ledger = observation.get("goal_ledger")
    if isinstance(ledger, dict):
        model["goal_ledger"] = ledger
    conflict = observation.get("drive_conflict")
    if isinstance(conflict, dict):
        model["drive_conflict"] = conflict

    model["observations"] += 1
    model["kinds"][kind] = model["kinds"].get(kind, 0) + 1
    model["last"][kind] = _copy(observation)
    model["last_kind"] = kind
    model["source"] = _provenance(observation)
    tick = observation.get("tick", observation.get("t"))
    if isinstance(tick, (int, float)) and not isinstance(tick, bool):
        model["updated"] = tick if model["updated"] is None else max(model["updated"], tick)

    _save(model)
    return _copy(model)


def describe():
    """A first-person summary of the current model; changes nothing."""
    model = _load()
    if model["observations"] == 0:
        return "I have no model of myself yet: nothing has been observed."

    counts = ", ".join(
        f"{kind} ({model['kinds'][kind]})" for kind in sorted(model["kinds"])
    )
    when = (
        "before my first recorded tick"
        if model["updated"] is None
        else f"up to tick {model['updated']}"
    )
    latest = model["last_kind"]
    text = (
        f"I have recorded {model['observations']} observations of myself {when}: "
        f"{counts}. My latest observation ({latest}) came from {model['source']}."
    )
    last_tick = model["last"].get("tick", {})
    goal = last_tick.get("goal") if isinstance(last_tick, dict) else None
    if goal:
        text += f" I am currently working on {goal}."
    skills = model.get("skills", {})
    if skills:
        weakest_name, weakest = min(
            skills.items(), key=lambda item: (item[1]["accuracy"], item[0])
        )
        text += (
            f" My weakest tested operation-effect prediction is {weakest_name} at "
            f"{weakest['accuracy']:.0%} accuracy. Its latest verified task-learning "
            f"progress was {weakest['learning_progress']:+.2f} per measured task attempt."
        )
    procedures = model.get("procedures", [])
    if procedures:
        known = ", ".join(item["id"] for item in procedures if isinstance(item, dict)
                           and isinstance(item.get("id"), str))
        text += f" I have learned {len(procedures)} parameterized task procedure(s): {known}."
    return text


# Contract signature: procedures() -> list[dict]
def procedures():
    """Return detached routines induced from independently goal-verified tasks."""
    model = _load()
    rows = model.get("procedures", [])
    if not isinstance(rows, list):
        return []
    return _copy([row for row in rows if isinstance(row, dict)
                  and isinstance(row.get("id"), str)
                  and isinstance(row.get("template"), list)
                  and isinstance(row.get("slots"), dict)])


# Contract signature: capabilities() -> report
def capabilities():
    """Summarize observed capability bounds and prediction uncertainty."""
    model = _load()
    skills = model.get("skills", {})
    rows = []
    for name in sorted(skills):
        skill = skills[name]
        if not isinstance(skill, dict):
            continue
        task_attempts = skill.get("task_attempts", 0)
        task_successes = skill.get("task_successes", 0)
        rate = (
            task_successes / task_attempts
            if isinstance(task_attempts, int)
            and not isinstance(task_attempts, bool)
            and task_attempts > 0
            and isinstance(task_successes, int)
            and not isinstance(task_successes, bool)
            else None
        )
        rows.append({
            "operation": name,
            "prediction_accuracy": skill.get("accuracy", 0.0),
            "task_attempts": task_attempts,
            "task_success_rate": rate,
            "status": (
                "measured" if rate is not None and task_attempts >= 2
                else "insufficient_data"
            ),
        })
    return {
        "status": "measured" if rows else "insufficient_data",
        "observations": model.get("observations", 0),
        "capabilities": rows,
        "limitations": [
            "Task success is measured only for operations with independent criteria.",
            "No broad transfer or unseen-domain competence is inferred.",
        ],
    }


# Contract signature: identity_report() -> report
def identity_report():
    """Compare persisted identity claims and commitments without declaring consistency fact."""
    model = _load()
    ledger = model.get("goal_ledger", {})
    ledger_goals = ledger.get("goals", {}) if isinstance(ledger, dict) else {}
    active = sorted(
        goal_id
        for goal_id, row in ledger_goals.items()
        if isinstance(row, dict) and row.get("status") == "active"
    )
    recent = model.get("last", {}).get("tick", {}) if isinstance(model.get("last"), dict) else {}
    goal = recent.get("goal") if isinstance(recent, dict) else None
    contradictions = []
    if isinstance(goal, str) and goal not in active and active:
        contradictions.append({
            "kind": "selected_goal_not_active",
            "goal": goal,
        })
    return {
        "status": "consistent" if not contradictions else "review_required",
        "observations": model.get("observations", 0),
        "active_goals": active,
        "selected_goal": goal,
        "contradictions": contradictions,
        "limitations": [
            "No long-horizon autobiographical identity test establishes coherence.",
            "A narrative consistency check does not verify truth or subjective continuity.",
        ],
    }


# Contract signature: identity_snapshot(label="manual") -> snapshot
def identity_snapshot(label="manual"):
    """Persist a detached commitment and capability digest."""
    if not isinstance(label, str) or not label.strip():
        raise ValueError("identity snapshot label must be a non-empty string")
    model = _load()
    ledger = model.get("goal_ledger", {})
    ledger_goals = ledger.get("goals", {}) if isinstance(ledger, dict) else {}
    active_goals = sorted(
        goal_id
        for goal_id, row in ledger_goals.items()
        if isinstance(row, dict) and row.get("status") == "active"
    )
    procedures = sorted(
        row["id"]
        for row in model.get("procedures", [])
        if isinstance(row, dict) and isinstance(row.get("id"), str)
    )
    skills = sorted(
        name
        for name in model.get("skills", {})
        if isinstance(name, str)
    )
    values = model.get("adaptive_values", {})
    values = dict(sorted(values.items())) if isinstance(values, dict) else {}
    commitment = {
        "active_goals": active_goals,
        "adaptive_values": values,
        "procedures": procedures,
        "skill_domains": skills,
        "updated_tick": model.get("updated"),
    }
    digest = hashlib.sha256(
        json.dumps(
            commitment,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    snapshot = {
        "label": label.strip(),
        "observations": model.get("observations", 0),
        "commitment": commitment,
        "digest": digest,
    }
    snapshots = model.get("identity_snapshots")
    if not isinstance(snapshots, list):
        snapshots = []
    snapshots.append(snapshot)
    model["identity_snapshots"] = snapshots[-20:]
    _save(model)
    return _copy(snapshot)


# Contract signature: identity_audit() -> report
def identity_audit():
    """Compare persisted identity snapshots for detectable commitment drift."""
    model = _load()
    snapshots = model.get("identity_snapshots")
    if not isinstance(snapshots, list):
        snapshots = []
    if len(snapshots) < 2:
        return {
            "status": "insufficient_data",
            "snapshots": len(snapshots),
            "drifts": [],
            "limitations": [
                "No identity continuity or subjective continuity is established.",
                "One snapshot cannot distinguish stable identity from slow drift.",
            ],
        }

    drifts = []
    for previous, current in zip(snapshots, snapshots[1:]):
        before = previous.get("commitment")
        after = current.get("commitment")
        if not isinstance(before, dict) or not isinstance(after, dict):
            drifts.append({"kind": "malformed_snapshot", "labels": [previous, current]})
            continue
        for field in ("active_goals", "adaptive_values", "procedures", "skill_domains"):
            if before.get(field) != after.get(field):
                drifts.append({
                    "kind": "commitment_drift",
                    "field": field,
                    "before": previous.get("label"),
                    "after": current.get("label"),
                })
    return {
        "status": "drift_detected" if drifts else "no_detected_drift",
        "snapshots": len(snapshots),
        "drifts": drifts,
        "first_digest": snapshots[0].get("digest"),
        "latest_digest": snapshots[-1].get("digest"),
        "limitations": [
            "Detected drift is an operational commitment comparison.",
            "No autobiographical identity, narrative truth, or subjective continuity is established.",
        ],
    }


# Contract signature: _learn_procedure(model, task, episode) -> None
def _learn_procedure(model, task, episode):
    """Induce routines only from verified, catalog-authorized tick records."""
    if (
        not isinstance(task, dict)
        or task.get("goal_verified") is not True
        or task.get("evaluation_authority") != "curated_catalog"
    ):
        return
    source_id = task.get("source_id")
    steps = task.get("steps")
    if (
        not isinstance(source_id, str) or not source_id.strip()
        or not isinstance(episode, str) or not episode.strip()
        or not isinstance(steps, list) or not steps
        or any(not isinstance(step, dict) or not isinstance(step.get("op"), str)
               or not isinstance(step.get("args"), dict) for step in steps)
    ):
        return
    try:
        detached_steps = _copy(steps)
        shape = [{"op": step["op"], "args": _value_shape(step["args"])}
                 for step in detached_steps]
        signature = _canonical(shape)
    except (TypeError, ValueError):
        return
    groups = model.setdefault("procedure_examples", [])
    if not isinstance(groups, list):
        groups = []
        model["procedure_examples"] = groups
    group = next((row for row in groups if isinstance(row, dict) and row.get("signature") == signature), None)
    if group is None:
        group = {"signature": signature, "examples": []}
        groups.append(group)
    examples = group.get("examples")
    if not isinstance(examples, list):
        examples = []
        group["examples"] = examples
    if any(row.get("source_id") == source_id or row.get("episode") == episode
           for row in examples if isinstance(row, dict)):
        return
    examples.append({"source_id": source_id, "episode": episode, "steps": detached_steps})
    del examples[:-20]
    del groups[:-64]
    previous_procedures = {
        row["id"]: row
        for row in model.get("procedures", [])
        if isinstance(row, dict) and isinstance(row.get("id"), str)
    }
    procedures = _induce_procedures(groups)
    for procedure in procedures:
        previous = previous_procedures.get(procedure["id"])
        if isinstance(previous, dict):
            procedure["verified_uses"] = previous.get("verified_uses", 0)
            procedure["verified_successes"] = previous.get("verified_successes", 0)
    procedure_id = task.get("procedure_id")
    if isinstance(procedure_id, str):
        for procedure in procedures:
            if procedure.get("id") == procedure_id:
                procedure["verified_uses"] = procedure.get("verified_uses", 0) + 1
                if task.get("goal_verified") is True:
                    procedure["verified_successes"] = procedure.get("verified_successes", 0) + 1
                break
    model["procedures"] = procedures


# Contract signature: _value_shape(value) -> shape
def _value_shape(value):
    if isinstance(value, dict):
        return {key: _value_shape(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_value_shape(item) for item in value]
    if value is None:
        return {"$scalar": "null"}
    if isinstance(value, bool):
        return {"$scalar": "bool"}
    if isinstance(value, int):
        return {"$scalar": "int"}
    if isinstance(value, float):
        return {"$scalar": "float"}
    if isinstance(value, str):
        return {"$scalar": "str"}
    raise ValueError("procedure examples must contain JSON-native values")


# Contract signature: _induce_procedures(groups) -> list[dict]
def _induce_procedures(groups):
    induced = []
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("examples"), list):
            continue
        examples = group["examples"]
        if len(examples) < 2:
            continue
        try:
            template, slots = _procedure_template(
                [example["steps"] for example in examples], ["step"]
            )
        except (KeyError, TypeError, ValueError):
            continue
        if not slots:
            continue
        digest = hashlib.sha256(group["signature"].encode("utf-8")).hexdigest()[:16]
        induced.append({
            "id": f"proc-{digest}",
            "template": template,
            "slots": slots,
            "examples": len(examples),
            "verified_uses": 0,
            "verified_successes": 0,
            "sources": [{"source_id": item["source_id"], "episode": item["episode"]}
                        for item in examples],
        })
    induced.sort(key=lambda row: row["id"])
    return induced


# Contract signature: _procedure_template(examples, path) -> (template, slots)
def _procedure_template(examples, path):
    first = examples[0]
    if any(_value_shape(example) != _value_shape(first) for example in examples[1:]):
        raise ValueError("procedure examples have different structures")
    slots = {}

    def build(values, parts):
        exemplar = values[0]
        if isinstance(exemplar, dict):
            return {key: build([value[key] for value in values], parts + [key])
                    for key in sorted(exemplar)}
        if isinstance(exemplar, list):
            return [build([value[index] for value in values], parts + [str(index + 1)])
                    for index in range(len(exemplar))]
        encoded = {_canonical(value) for value in values}
        if len(encoded) == 1:
            return _copy(exemplar)
        slot = re.sub(r"[^A-Za-z0-9]+", "_", "_".join(parts)).strip("_").lower()
        if not slot or slot in slots:
            raise ValueError("procedure slot names are not unique")
        slots[slot] = {
            "type": _procedure_type(exemplar),
            "examples": len(values),
        }
        return {"$slot": slot}

    return build(examples, path), slots


# Contract signature: _procedure_type(value) -> str
def _procedure_type(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    raise ValueError("procedure slots must be scalar")


# Contract signature: _canonical(value) -> str
def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _provenance(observation):
    for field in PROVENANCE_FIELDS:
        value = observation.get(field)
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    raise ValueError(
        "observation names no source; carry 'source' or 'episode'"
    )


def _store_path():
    root = Path(os.environ.get("MARROW_DATA", DEFAULT_STORE))
    return root / "self_model.json"


def _load():
    path = _store_path()
    if not path.exists():
        return _copy(_EMPTY)
    with path.open("r", encoding="utf-8") as handle:
        try:
            model = json.load(handle)
        except ValueError as exc:
            raise ValueError(f"corrupt self-model store {path}: {exc}") from exc
    if not isinstance(model, dict):
        raise ValueError(f"corrupt self-model store {path}: expected an object")
    merged = _copy(_EMPTY)
    merged.update(model)
    return merged


def _save(model):
    path = _store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + ".tmp")
    with staging.open("w", encoding="utf-8") as handle:
        json.dump(model, handle, sort_keys=True, allow_nan=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(staging, path)


def _copy(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _check_observation(observation):
    if not isinstance(observation, dict):
        raise ValueError("observation must be a JSON-native dict")
    _require_json(observation, "observation")
    kind = observation.get("kind")
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError("observation must carry a non-empty 'kind'")
    _provenance(observation)
    outcomes = observation.get("outcomes", [])
    if not isinstance(outcomes, list):
        raise ValueError("observation.outcomes must be a list")
    for index, outcome in enumerate(outcomes):
        if not isinstance(outcome, dict):
            raise ValueError(f"observation.outcomes[{index}] must be a dict")
        op = outcome.get("op")
        if not isinstance(op, str) or not op.strip():
            raise ValueError(f"observation.outcomes[{index}].op must be a non-empty string")
        for field in ("predicted", "observed"):
            value = outcome.get(field)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"observation.outcomes[{index}].{field} must be a string or None")
        if not isinstance(outcome.get("ok"), bool):
            raise ValueError(f"observation.outcomes[{index}].ok must be a bool")
        for field in ("task_measured", "task_verified", "task_success"):
            if not isinstance(outcome.get(field), bool):
                raise ValueError(f"observation.outcomes[{index}].{field} must be a bool")
        if outcome["task_success"] and not outcome["task_verified"]:
            raise ValueError(f"observation.outcomes[{index}].task_success requires task_verified")
        if outcome["task_verified"] and not outcome["task_measured"]:
            raise ValueError(f"observation.outcomes[{index}].task_verified requires task_measured")


def _learn_outcomes(model, outcomes, tick=0):
    # Contract signature: _learn_outcomes(model, outcomes, tick=0)
    for outcome in outcomes:
        op = outcome["op"]
        skill = model["skills"].setdefault(
            op,
            {
                "attempts": 0,
                "correct": 0,
                "accuracy": 0.0,
                "prediction_progress": 0.0,
                "learning_progress": 0.0,
                "last_correct": False,
                "task_attempts": 0,
                "task_successes": 0,
                "task_accuracy": None,
                "last_task_success": None,
            },
        )
        skill.setdefault("prediction_progress", 0.0)
        skill.setdefault("task_attempts", 0)
        skill.setdefault("task_successes", 0)
        skill.setdefault("task_accuracy", None)
        skill.setdefault("last_task_success", None)
        previous_accuracy = skill["accuracy"]
        correct = outcome["ok"] and outcome["predicted"] == outcome["observed"]
        skill["attempts"] += 1
        skill["correct"] += int(correct)
        skill["accuracy"] = skill["correct"] / skill["attempts"]
        skill["prediction_progress"] = round(skill["accuracy"] - previous_accuracy, 6)
        skill["last_correct"] = correct
        skill["learning_progress"] = 0.0
        skill["last_task_success"] = None
        if outcome["task_measured"]:
            prior_attempts = skill["task_attempts"]
            prior_successes = skill["task_successes"]
            prior_accuracy = prior_successes / prior_attempts if prior_attempts else 0.0
            skill["task_attempts"] += 1
            task_success = outcome["task_success"] and outcome["task_verified"]
            skill["task_successes"] += int(task_success)
            skill["task_accuracy"] = skill["task_successes"] / skill["task_attempts"]
            skill["learning_progress"] = round(skill["task_accuracy"] - prior_accuracy, 6)
            skill["last_task_success"] = task_success
            if skill["learning_progress"] != 0:
                skill["last_progress_tick"] = tick if isinstance(tick, int) else 0
        if outcome["ok"] and outcome["predicted"] != outcome["observed"]:
            model["prediction_errors"] += 1
            model["last_prediction_error_tick"] = tick
            error_ticks = model["prediction_error_ticks"]
            error_ticks.append(tick)
            model["prediction_error_ticks"] = error_ticks[-10:]


def _learn_values(model, outcomes):
    """Bounded, experience-gated revision of the adaptive value weights."""
    from marrow.core import drives

    weights = model.get("adaptive_values")
    if not isinstance(weights, dict):
        weights = {
            "curiosity": 1.0,
            "competence": 1.0,
            "safety": 1.0,
        }
    model["adaptive_values"] = drives.revise(weights, outcomes)


def _learn_research(model, report):
    """Keep every attempted source in the durable self-model ledger."""
    if report is None:
        return
    if not isinstance(report, dict):
        raise ValueError("observation.research must be a report dict or None")
    source = report.get("source")
    if not isinstance(source, str) or not source.strip():
        return
    ledger = model.get("research")
    if not isinstance(ledger, dict):
        raise ValueError("self-model research ledger is corrupt")
    sources = ledger.get("sources")
    if not isinstance(sources, list) or any(
        not isinstance(item, str) or not item.strip() for item in sources
    ):
        raise ValueError("self-model research sources are corrupt")
    if source not in sources:
        sources.append(source)


def _require_json(value, path):
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} is not a finite JSON number")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _require_json(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(
                    f"{path} has a non-string key {key!r}; JSON would coerce it"
                )
            _require_json(item, f"{path}.{key}")
        return
    raise ValueError(f"{path} is {type(value).__name__}, not a JSON-native value")
