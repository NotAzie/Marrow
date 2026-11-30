"""The organism's model of itself. Contract: contracts/self/model.md"""

import json
import math
import os
from pathlib import Path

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
    "goal_last_selected": {},
    "research": {"sources": []},
    "prediction_errors": 0,
    "last_prediction_error_tick": None,
    "prediction_error_ticks": [],
    "goal_ledger": {"goals": {}, "counts": {}},
}


# Contract signature: update(observation)
def update(observation):
    """Fold one observation of my own behaviour in; returns the new model."""
    _check_observation(observation)
    model = _load()
    kind = observation["kind"]

    _learn_outcomes(model, observation.get("outcomes", []), observation.get("tick", 0))
    _learn_research(model, observation.get("research"))
    visits = observation.get("goal_last_selected")
    if isinstance(visits, dict):
        model["goal_last_selected"] = visits
    ledger = observation.get("goal_ledger")
    if isinstance(ledger, dict):
        model["goal_ledger"] = ledger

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
    return text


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
