"""Organism state. Contract: contracts/core/state.md"""

import json
import math


class State:
    """State(drives, memory_ref, self_model, goal_queue, tick, seed).

    Each field is stored as a JSON-native deep copy, so the instance round-trips
    through `json.dumps`/`json.loads` and never aliases the caller's objects.
    """

    def __init__(self, drives, memory_ref, self_model, goal_queue, tick, seed):
        self.drives = _json_copy(drives, "drives")
        self.memory_ref = _json_copy(memory_ref, "memory_ref")
        self.self_model = _json_copy(self_model, "self_model")
        self.goal_queue = _json_copy(goal_queue, "goal_queue")
        self.tick = _json_copy(tick, "tick")
        self.seed = _json_copy(seed, "seed")
        _check_state(self)


def _json_copy(value, field, path="value"):
    """Validate and deep-copy JSON-native structures in one pass."""
    if value is None or type(value) is bool or type(value) is int or type(value) is str:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"State.{field}: {path} is not a finite JSON number")
        return value
    if type(value) is list:
        return [_json_copy(item, field, f"{path}[{i}]") for i, item in enumerate(value)]
    if type(value) is dict:
        out = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(
                    f"State.{field}: {path} has a non-string key {key!r}; JSON would coerce it"
                )
            out[str(key)] = _json_copy(item, field, f"{path}.{key}")
        return out
    # Subclasses (e.g. IntEnum or custom str/list/dict) fall back to strict validation + JSON copy.
    _require_json(value, field, path)
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"State.{field} is not JSON-serializable: {exc}") from exc


def _require_json(value, field, path="value"):
    """Reject anything JSON would drop, coerce, or extend (keys, NaN, objects)."""
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"State.{field}: {path} is not a finite JSON number")
        return
    if isinstance(value, list):
        for i, item in enumerate(value):
            _require_json(item, field, f"{path}[{i}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(
                    f"State.{field}: {path} has a non-string key {key!r}; JSON would coerce it"
                )
            _require_json(item, field, f"{path}.{key}")
        return
    raise ValueError(
        f"State.{field}: {path} is {type(value).__name__}, not a JSON-native value"
    )


def _check_state(state):
    if not isinstance(state.drives, dict):
        raise ValueError("State.drives must be a dict[str, float]")
    for name, level in state.drives.items():
        if isinstance(level, bool) or not isinstance(level, (int, float)):
            raise ValueError(f"State.drives[{name!r}] must be a number")
        if not 0.0 <= level <= 1.0:
            raise ValueError(f"State.drives[{name!r}] = {level} outside [0.0, 1.0]")
    if not isinstance(state.memory_ref, str) or not state.memory_ref:
        raise ValueError("State.memory_ref must be a non-empty str")
    if not isinstance(state.self_model, dict):
        raise ValueError("State.self_model must be a dict")
    if not isinstance(state.goal_queue, list):
        raise ValueError("State.goal_queue must be a list")
    if isinstance(state.tick, bool) or not isinstance(state.tick, int) or state.tick < 0:
        raise ValueError("State.tick must be an int >= 0")
    if isinstance(state.seed, bool) or not isinstance(state.seed, int):
        raise ValueError("State.seed must be an int")
