"""Goal generation and scoring. Contract: contracts/cognition/goals.md"""

import math

from marrow.core.rng import Rng
from marrow.core.drives import affect

# A drive at or above this level is treated as an unmet need worth a goal.
NEED_THRESHOLD = 0.5
ACTION_OPS = (
    "read", "write", "append", "delete", "move", "list", "grep", "fetch_url",
    "search_papers", "fetch_paper", "extract_claims", "assert_belief",
    "contradict_belief", "run_shell", "run_test", "compose_file", "split_file",
    "diff", "journal", "ask_user", "rest",
)
_NETWORK_ACTIONS = frozenset({"fetch_url", "search_papers", "fetch_paper"})
_TICK_ACTIONS = tuple(op for op in ACTION_OPS if op not in _NETWORK_ACTIONS and op != "rest")
_AFFECT_ACTIONS = {
    "curious": frozenset({"read", "grep", "diff", "run_test"}),
    "anxious": frozenset({"read", "run_test", "diff", "list"}),
    "frustrated": frozenset({"list", "move", "compose_file", "split_file"}),
    "content": frozenset({"journal", "write", "append", "compose_file"}),
    "bored": frozenset({"split_file", "grep", "run_test", "delete"}),
}


def generate(state):
    # Contract signature: generate(state) -> candidates
    """One refreshed candidate per unmet drive, in drive-name order."""
    action = _least_attempted_action(state)
    skill = state.self_model.get("skills", {}).get(action, {})
    task_attempts = skill.get("task_attempts", 0) if isinstance(skill, dict) else 0
    progress = (
        skill.get("learning_progress", 0.0)
        if isinstance(task_attempts, int) and not isinstance(task_attempts, bool) and task_attempts > 0
        else 0.0
    )
    if (
        isinstance(progress, bool)
        or not isinstance(progress, (int, float))
        or not _is_finite_number(progress)
        or not -1.0 <= progress <= 1.0
    ):
        progress = 0.0
    else:
        progress = float(progress)
    last_progress = skill.get("last_progress_tick", 0) if isinstance(skill, dict) else 0
    if isinstance(last_progress, bool) or not isinstance(last_progress, int) or last_progress < 0:
        last_progress = 0
    candidates = []
    ledger = state.self_model.get("goal_ledger", {})
    ledger_goals = ledger.get("goals", {}) if isinstance(ledger, dict) else {}

    for name in sorted(state.drives):
        level = state.drives[name]
        goal_id = f"goal-{name}"
        record = ledger_goals.get(goal_id, {}) if isinstance(ledger_goals, dict) else {}
        cooling_down = (
            isinstance(record, dict) and record.get("status") == "abandoned"
            and state.tick - record.get("abandoned_tick", state.tick) < 20
        )
        if level < NEED_THRESHOLD or cooling_down:
            continue

        cost = 5.0 if action in _NETWORK_ACTIONS else 1.0
        candidates.append(
            {
                "id": goal_id,
                "progress": progress,
                "reversibility": 1.0,
                "cost": cost,
                # A goal proposed now has just been looked at, so the queue's
                # records are complete: demote_stalled and report read this.
                "last_progress": last_progress,
                "action": action,
                "deficit": float(level),
                "rationale": (
                    f"drive {name} deficit {level:.2f}; {action} measured "
                    f"success-rate change {progress:+.3f}; action is checkpoint reversible"
                ),
            }
        )
    return candidates


def score(g, state):
    # Contract signature: score(g, state) -> float
    """`progress * reversibility / cost`, exactly, with the inputs validated."""
    progress, reversibility, cost = _fields(g)
    result = progress * reversibility / cost
    if not math.isfinite(result):
        raise ValueError("goal score is not representable as a finite float")
    return result


def queue(candidates, k):
    # Contract signature: queue(candidates, k) -> queue
    """The top `k` candidates by score, highest first; ties keep their input order."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be an int > 0, got {k!r}")
    if not isinstance(candidates, (list, tuple)):
        raise ValueError("candidates must be a list of goal records")

    ranked = sorted(
        candidates,
        key=lambda g: (score(g, None), _deficit(g)),
        reverse=True,
    )
    return ranked[:k]


def _fields(g):
    if not isinstance(g, dict):
        raise ValueError("a goal record must be a dict")

    values = []
    for name in ("progress", "reversibility", "cost"):
        value = g.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"goal {name} must be a number, got {value!r}")
        if not _is_finite_number(value):
            raise ValueError(f"goal {name} must be finite, got {value!r}")
        values.append(value)

    progress, reversibility, cost = values
    if not -1.0 <= progress <= 1.0:
        raise ValueError(f"goal progress = {progress} outside [-1.0, 1.0]")
    for name, value in (("reversibility", reversibility),):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"goal {name} = {value} outside [0.0, 1.0]")
    if cost <= 0.0:
        raise ValueError(f"goal cost = {cost} must be > 0")
    return progress, reversibility, cost


def _least_attempted_action(state):
    # Contract signature: _least_attempted_action(state) -> action
    """Choose a feasible action by verified success, bounded exploration, and seeded ties."""
    available = list(_TICK_ACTIONS)
    from marrow.memory import semantic
    if not semantic.query(["intrinsic", "motivation", "continual", "learning", "open-ended", "active", "inference"], 100):
        available.remove("assert_belief")
    if not isinstance(state.self_model.get("source"), str):
        available.remove("contradict_belief")
    skills = state.self_model.get("skills", {})
    attempts = {action: _action_attempts(skills.get(action)) if isinstance(skills, dict) else 0
                for action in available}
    least = min(attempts.values())
    # Keep every action within two attempts of the least-exposed action eligible.
    # This exploration band prevents a successful operation from monopolizing
    # selection while still allowing verified outcomes to alter behavior.
    candidates = [action for action in available if attempts[action] <= least + 2]
    total_task_attempts = sum(
        _verified_task_counts(skills.get(action))[0]
        for action in _TICK_ACTIONS
    ) if isinstance(skills, dict) else 0
    scores = {
        action: _verified_success_ucb(
            skills.get(action) if isinstance(skills, dict) else None,
            total_task_attempts,
        )
        for action in candidates
    }
    best = max(scores.values())
    candidates = [action for action in candidates if scores[action] == best]
    rng = Rng(state.seed + state.tick)
    audit_weight = _audit_weight(state)
    mood = affect(state.drives)
    favored = _AFFECT_ACTIONS[mood]
    weights = [
        (3.0 if action in favored else 1.0)
        * (audit_weight if action == "contradict_belief" else 1.0)
        for action in candidates
    ]
    return rng.weighted(candidates, weights)


# Contract signature: _verified_success_ucb(skill, attempts, total_attempts) -> score
def _verified_success_ucb(skill, total_task_attempts):
    """Estimate verified task success using verified observations for its bonus."""
    task_attempts, task_successes = _verified_task_counts(skill)
    if (
        isinstance(total_task_attempts, bool)
        or not isinstance(total_task_attempts, int)
        or total_task_attempts < 0
    ):
        raise ValueError("total_task_attempts must be a non-negative integer")
    success_rate = (task_successes + 1) / (task_attempts + 2)
    try:
        exploration = math.sqrt(
            2.0 * math.log(total_task_attempts + 1) / (task_attempts + 1.0)
        )
    except OverflowError:
        # Keep arbitrary-precision counts in log space instead of converting them to float.
        log_total = math.log(total_task_attempts + 1)
        log_exploration = 0.5 * (
            math.log(2.0 * log_total) - math.log(task_attempts + 1)
        )
        exploration = math.exp(log_exploration)
    return success_rate + exploration


def _verified_task_counts(skill):
    """Return measured task attempts and successes, or neutral counts if invalid."""
    task_attempts = skill.get("task_attempts", 0) if isinstance(skill, dict) else 0
    task_successes = skill.get("task_successes", 0) if isinstance(skill, dict) else 0
    if (
        isinstance(task_attempts, bool) or not isinstance(task_attempts, int)
        or task_attempts < 0 or isinstance(task_successes, bool)
        or not isinstance(task_successes, int) or not 0 <= task_successes <= task_attempts
    ):
        return 0, 0
    return task_attempts, task_successes


def _is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


# Contract signature: _action_attempts(skill) -> attempts
def _action_attempts(skill):
    """Read a non-negative recorded operation count, treating invalid data as unseen."""
    value = skill.get("attempts", 0) if isinstance(skill, dict) else 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _audit_weight(state):
    # Contract signature: _audit_weight(state) -> float
    """Increase memory-review sampling with recorded experience, up to a fixed ceiling."""
    observations = state.self_model.get("observations", 0)
    if isinstance(observations, bool) or not isinstance(observations, int) or observations < 0:
        observations = 0
    excess = observations - 50
    if excess >= 300:
        return 4.0
    return 1.0 + max(0, excess) / 100.0


def _research_spike(state):
    ticks = state.self_model.get("prediction_error_ticks", [])
    return sum(1 for tick in ticks if isinstance(tick, int) and 0 <= state.tick - tick <= 5) >= 2


def _deficit(goal):
    value = goal.get("deficit", 0.0) if isinstance(goal, dict) else 0.0
    if not _is_finite_number(value):
        return 0.0
    return min(1.0, max(0.0, value))
