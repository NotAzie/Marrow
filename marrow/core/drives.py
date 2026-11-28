"""Drive dynamics. Contract: contracts/core/drives.md"""

import math

# Fraction of a drive's level lost per second of passive decay.
DECAY_PER_SECOND = 0.1

# The closed vocabulary `affect` returns; see contracts/core/drives.md.
AFFECT_LABELS = ("content", "curious", "anxious", "frustrated", "bored")


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_vec(vec):
    if not isinstance(vec, dict) or not vec:
        raise ValueError("drives vector must be a non-empty dict")
    for name, level in vec.items():
        if not _is_number(level):
            raise ValueError(f"drive {name!r} is not a number: {level!r}")
        if not 0.0 <= level <= 1.0:
            raise ValueError(f"drive {name!r} = {level} outside [0.0, 1.0]")


def decay(vec, dt):
    """Passively decay every drive level over `dt` seconds; returns a new dict."""
    _check_vec(vec)
    if not _is_number(dt) or dt < 0:
        raise ValueError("dt must be a number >= 0")
    factor = math.exp(-DECAY_PER_SECOND * dt)
    return {name: min(1.0, max(0.0, level * factor)) for name, level in vec.items()}


def satisfy(vec, drive, amount):
    """Reduce `drive` by `amount` (a met need lowers the level), clamped to [0, 1]."""
    _check_vec(vec)
    if drive not in vec:
        raise KeyError(drive)
    if not _is_number(amount):
        raise ValueError("amount must be a number")
    out = dict(vec)
    out[drive] = min(1.0, max(0.0, vec[drive] - amount))
    return out


def affect(vec):
    """Label the drive vector; pure, deterministic, no I/O."""
    _check_vec(vec)
    levels = list(vec.values())
    mean = sum(levels) / len(levels)
    spread = max(levels) - min(levels)
    if mean >= 0.75:
        return "frustrated"
    if spread >= 0.5:
        return "anxious"
    if mean >= 0.5:
        return "curious"
    if mean >= 0.25:
        return "content"
    return "bored"


def demote_stalled(goals, n):
    """Move goals at least `n` ticks behind the freshest goal to the back.

    Tick is not passed, so the newest `last_progress` in the batch stands in for
    the current tick. Goal records are returned unchanged; only order moves.
    """
    if not _is_number(n) or n < 0:
        raise ValueError("n must be a number >= 0")
    if not isinstance(goals, list):
        raise ValueError("goals must be a list")
    if not goals:
        return []
    newest = max(goal["last_progress"] for goal in goals)
    fresh = []
    stalled = []
    for goal in goals:
        if newest - goal["last_progress"] >= n:
            stalled.append(goal)
        else:
            fresh.append(goal)
    return fresh + stalled
