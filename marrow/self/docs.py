"""Generated documentation. Contract: contracts/self/docs.md"""

import json
import math

from marrow.self import narrative
from marrow.self.capabilities import render as render_capabilities

REQUIRED_FIELDS = ("drives", "memory_ref", "self_model", "goal_queue", "tick", "seed")


# Contract signature: render(state) -> md
def render(state):
    """Render the whole document from `state`; writes nothing."""
    fields = _fields(state)
    lines = [f"# Marrow at tick {fields['tick']}", ""]
    lines += ["Generated from the organism's state; nothing here is hand-written.", ""]
    lines += _drives_section(fields["drives"]) + [""]
    lines += _goals_section(fields["goal_queue"]) + [""]
    lines += _self_model_section(fields["self_model"]) + [""]
    lines += _narration_section(fields["memory_ref"]) + [""]
    lines += ["## Capability evidence", ""]
    lines += render_capabilities().splitlines()[2:]
    lines.append("")
    return "\n".join(lines)


def _drives_section(drives):
    lines = ["## Drives", "", "| drive | level |", "| --- | --- |"]
    for name in sorted(drives):
        lines.append(f"| {name} | {_number(drives[name])} |")
    if not drives:
        lines = ["## Drives", "", "_No drives are recorded._"]
    return lines


def _goals_section(goal_queue):
    lines = ["## Goals", ""]
    if not goal_queue:
        return lines + ["_Nothing is queued, so the organism is idle._"]
    for goal in goal_queue:
        lines.append(
            f"- `{goal['id']}` — {goal['rationale']} "
            f"(progress {_number(goal['progress'])}, "
            f"reversibility {_number(goal['reversibility'])}, "
            f"cost {_number(goal['cost'])}, "
            f"last progress at tick {goal['last_progress']})"
        )
    return lines


def _self_model_section(self_model):
    lines = ["## Self-model", ""]
    if not self_model:
        return lines + ["_It has no model of itself yet._"]
    body = json.dumps(self_model, sort_keys=True, allow_nan=False, indent=2)
    return lines + ["```json", body, "```"]


def _narration_section(memory_ref):
    lines = ["## Narration", ""]
    entries = narrative.read_recent()
    if not entries:
        return lines + [f"_No narration yet; memory is `{memory_ref}`._"]
    for entry in entries:
        lines.append(f"- **t={entry['t']}** ({entry['kind']}): {entry['text']}")
    return lines


def _number(value):
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def _fields(state):
    """The state fields the document needs, validated as JSON-native."""
    fields = {}
    for name in REQUIRED_FIELDS:
        if not hasattr(state, name):
            raise ValueError(f"state is missing {name!r}")
        fields[name] = getattr(state, name)
    _require_json(fields, "state")
    if not isinstance(fields["drives"], dict):
        raise ValueError("state.drives must be a dict")
    if not isinstance(fields["goal_queue"], list):
        raise ValueError("state.goal_queue must be a list")
    if not isinstance(fields["self_model"], dict):
        raise ValueError("state.self_model must be a dict")
    for goal in fields["goal_queue"]:
        if not isinstance(goal, dict):
            raise ValueError("every queued goal must be a dict")
        for name in ("id", "rationale", "progress", "reversibility", "cost", "last_progress"):
            if name not in goal:
                raise ValueError(f"queued goal is missing {name!r}")
    return fields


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
