"""Drive dynamics. Contract: contracts/core/drives.md"""

import math

# Fraction of a drive's level lost per second of passive decay.
DECAY_PER_SECOND = 0.1

# The closed vocabulary `affect` returns; see contracts/core/drives.md.
AFFECT_LABELS = ("content", "curious", "anxious", "frustrated", "bored")
MIN_VALUE_WEIGHT = 0.5
MAX_VALUE_WEIGHT = 1.5


def _is_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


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
    if not _is_number(amount) or amount < 0:
        raise ValueError("amount must be a finite number >= 0")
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


# Contract signature: revise(weights, outcomes) -> weights
def revise(weights, outcomes):
    """Revise bounded value weights from independently measured task outcomes."""
    if not isinstance(weights, dict) or not weights:
        raise ValueError("weights must be a non-empty dict")
    if not isinstance(outcomes, list):
        raise ValueError("outcomes must be a list")
    revised = {}
    for name, weight in weights.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or not _is_number(weight)
        ):
            raise ValueError("value weights must be named finite numbers")
        revised[name] = min(
            MAX_VALUE_WEIGHT,
            max(MIN_VALUE_WEIGHT, float(weight)),
        )

    for outcome in outcomes:
        if not isinstance(outcome, dict):
            raise ValueError("outcome must be a dict")
        if outcome.get("task_measured") is not True:
            continue
        success = outcome.get("task_success")
        if not isinstance(success, bool):
            continue
        op = outcome.get("op")
        target = None
        if success:
            if op in {"read", "grep", "diff", "run_test", "search_papers", "fetch_paper"}:
                target = "curiosity"
            elif op in {"write", "append", "compose_file", "split_file"}:
                target = "competence"
        else:
            target = "safety"
        if target in revised:
            delta = 0.05 if success else 0.02
            revised[target] = min(
                MAX_VALUE_WEIGHT,
                max(MIN_VALUE_WEIGHT, revised[target] + delta),
            )
    return revised


# Contract signature: resolve_conflict(vec, weights=None) -> report
def resolve_conflict(vec, weights=None):
    """Arbitrate competing unmet needs using deficits, weights, and safety floor."""
    _check_vec(vec)
    if weights is None:
        weights = {name: 1.0 for name in vec}
    if not isinstance(weights, dict):
        raise ValueError("weights must be a dict")

    safety_floor = 0.55
    ranked = []
    for name, level in vec.items():
        weight = weights.get(name, 1.0)
        if (
            not _is_number(weight)
        ):
            raise ValueError("value weights must be finite numbers")
        weight = min(MAX_VALUE_WEIGHT, max(MIN_VALUE_WEIGHT, float(weight)))
        # Higher drive level = higher unmet need (matching satisfy/goals/lifecycle).
        deficit = float(level)
        priority = deficit * weight
        if name == "safety" and level >= safety_floor:
            priority += (level - safety_floor) * 2.0
        ranked.append({
            "drive": name,
            "level": level,
            "deficit": round(deficit, 6),
            "weight": round(weight, 6),
            "priority": round(priority, 6),
        })
    ranked.sort(
        key=lambda row: (-row["priority"], row["drive"]),
    )
    return {
        "status": "resolved",
        "selected": ranked[0]["drive"] if ranked else None,
        "ranking": ranked,
        "safety_floor": safety_floor,
        "limit": "This is a bounded hand-authored arbitration policy, not adaptive value formation or subjective affect.",
    }


def demote_stalled(goals, n):
    """Move goals at least `n` ticks behind the freshest goal to the back.

    Tick is not passed, so the newest `last_progress` in the batch stands in for
    the current tick. Goal records are returned unchanged; only order moves.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("n must be an int >= 0")
    if not isinstance(goals, list):
        raise ValueError("goals must be a list")
    if not goals:
        return []
    for goal in goals:
        if (
            not isinstance(goal, dict)
            or isinstance(goal.get("last_progress"), bool)
            or not isinstance(goal.get("last_progress"), int)
            or goal["last_progress"] < 0
        ):
            raise ValueError(
                "each goal must be a dict with a nonnegative integer last_progress"
            )
    newest = max(goal["last_progress"] for goal in goals)
    fresh = []
    stalled = []
    for goal in goals:
        if newest - goal["last_progress"] >= n:
            stalled.append(goal)
        else:
            fresh.append(goal)
    return fresh + stalled
