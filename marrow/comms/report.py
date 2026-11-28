"""Digest for the human. Contract: contracts/comms/report.md"""

import math

LOW_DRIVE = 0.3

REQUIRED_FIELDS = ("drives", "self_model", "goal_queue", "tick", "seed")


def digest(state):
    """A short plain-language summary of `state`; writes nothing anywhere."""
    fields = _fields(state)
    lines = [f"Marrow is at tick {fields['tick']}."]
    lines += [f"Doing: {_doing(fields['goal_queue'])}"]
    lines += [f"Drives: {_drives(fields['drives'])}"]
    lines += [f"Recent: {_recent(fields['goal_queue'], fields['tick'])}"]
    lines += [f"Attention: {_attention(fields)}"]
    return "\n".join(lines)


def _doing(goal_queue):
    if not goal_queue:
        return "nothing — no goal is queued."
    goal = goal_queue[0]
    behind = len(goal_queue) - 1
    tail = "" if behind == 0 else f", with {behind} more queued"
    return (
        f"`{goal['id']}` — {goal['rationale']} "
        f"(progress {_number(goal['progress'])}){tail}."
    )


def _drives(drives):
    if not drives:
        return "none recorded."
    return ", ".join(
        f"{name} {_number(drives[name])}" for name in sorted(drives)
    ) + "."


def _recent(goal_queue, tick):
    if not goal_queue:
        return f"it is idle at tick {tick}, working on nothing."
    goal = goal_queue[0]
    since = tick - goal["last_progress"]
    return (
        f"`{goal['id']}` last progressed at tick {goal['last_progress']}, "
        f"{since} tick{'s' if since != 1 else ''} ago."
    )


def _attention(fields):
    notes = []
    for name in sorted(fields["drives"]):
        level = fields["drives"][name]
        if level < LOW_DRIVE:
            notes.append(f"{name} is low ({_number(level)})")
    if not fields["goal_queue"]:
        notes.append("it has nothing queued and will idle")
    else:
        finished = [g["id"] for g in fields["goal_queue"] if g["progress"] >= 1.0]
        if finished:
            notes.append("finished but still queued: " + ", ".join(f"`{i}`" for i in finished))
    if not fields["self_model"]:
        notes.append("it has no model of itself yet")
    if not notes:
        return "nothing needs you right now."
    return "; ".join(notes) + "."


def _number(value):
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def _fields(state):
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
        for name in ("id", "rationale", "progress", "last_progress"):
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
