"""The tick loop. Contract: contracts/core/tick.md"""

import hashlib
import math
import copy
import os

from marrow.body import watchdog
from marrow.body import budget
from marrow.cognition import critic, goals, plan, tasks, verify, world_model
from marrow.core import clock, drives
from marrow.core.state import State
from marrow.hands import checkpoint, exec as hands_exec, rollback, sandbox
from marrow.memory import episodic
from marrow.self import model
from marrow.senses import user

# The fixed stage order. Never reordered, never skipped.
STAGES = (
    "perceive",
    "appraise",
    "plan",
    "dry_run",
    "act",
    "observe",
    "verify",
    "commit_or_rollback",
    "log",
)

TICK_TIMEOUT_SECONDS = 5.0
GOAL_QUEUE_SIZE = 8
STALL_GOAL_TICKS = 5
NOVELTY_FLOOR_TICKS = 8

# Drives decay by a fixed step per tick, not by the wall-clock time the tick
# happened to take: state evolution must be a function of seed and state alone,
# so the same seed and state produce the same tick. The clock is still measured,
# but only for the timeout.
TICK_DECAY_SECONDS = 1.0
CURIOSITY_HOMEOSTASIS_GAIN = 0.1

_DEFAULT_CRITERIA = (
    {"kind": "exists", "name": "the tick produced an artifact"},
    {"kind": "json_native", "name": "the artifact is JSON-native"},
)
_TASK_CRITERION_KINDS = {
    "write": "file_content",
    "compose_file": "file_content",
    "append": "file_content",
    "delete": "filesystem_effect",
    "move": "filesystem_effect",
    "mkdir": "filesystem_effect",
    "read": "filesystem_observation",
    "list": "filesystem_observation",
    "grep": "filesystem_observation",
    "diff": "filesystem_observation",
    "split_file": "file_split",
    "run_test": "filesystem_checks",
    "extract_claims": "source_claims",
}


# Contract signature: run_tick(state) -> state
def run_tick(state, action_executor=None):
    """Run one full cycle and return the successor state."""
    if watchdog._stop is not None:
        raise RuntimeError(
            f"organism is stopped ({watchdog._stop['reason']}); re-arm it before the next tick"
        )

    started = clock.now()
    watchdog.arm()
    checkpoints = [checkpoint.save(state)]
    self_model = state.self_model

    try:
        perceived = user.pending()                                    # 1 perceive
        external_task, rejected_tasks = tasks.dequeue(perceived)
        _check_timeout(started, "perceive")

        levels = _appraise(state)                                       # 2 appraise
        mood = drives.affect(levels)
        weights = state.self_model.get("adaptive_values")
        conflict = drives.resolve_conflict(
            levels,
            weights if isinstance(weights, dict) else None,
        )
        _check_timeout(started, "appraise")

        planning_state = State(
            drives=levels,
            memory_ref=state.memory_ref,
            self_model=state.self_model,
            goal_queue=state.goal_queue,
            tick=state.tick,
            seed=state.seed,
        )
        candidates = goals.generate(planning_state)
        if budget.remaining() <= 3:
            for candidate in candidates:
                candidate["action"] = "read"
        queue = _queue(planning_state, candidates, conflict) # 3 plan
        selected_goal = (
            f"task-{external_task['id']}" if external_task is not None
            else queue[0]["id"] if queue else None
        )
        goal_streak = _goal_streak(state, selected_goal)
        repeated_action = False
        steps = (
            copy.deepcopy(external_task["steps"])
            if external_task is not None
            else plan.expand(queue[0], planning_state) if queue else []
        )
        _check_timeout(started, "plan")

        trace = plan.dry_run(steps, planning_state)                   # 4 dry_run
        _check_timeout(started, "dry_run")

        results = []                                                  # 5 act
        world_transitions = []
        pre_action_sources = {}
        pre_action_file_bytes = {}
        pre_action_move_bytes = {}
        pre_action_digests = {}
        for index, step in enumerate(steps):
            if step.get("op") == "split_file":
                try:
                    source_path = sandbox.confine(step.get("args", {}).get("path"))
                    pre_action_sources[index] = source_path.read_text(encoding="utf-8")
                except (OSError, UnicodeError, TypeError, ValueError):
                    pre_action_sources[index] = None
            if step.get("op") == "append":
                try:
                    append_path = sandbox.confine(step.get("args", {}).get("path"))
                    pre_action_file_bytes[index] = append_path.read_bytes() if append_path.is_file() else b""
                except (OSError, TypeError, ValueError):
                    pre_action_file_bytes[index] = None
            if step.get("op") == "move":
                try:
                    move_source = sandbox.confine(step.get("args", {}).get("source"))
                    pre_action_move_bytes[index] = move_source.read_bytes()
                except (OSError, TypeError, ValueError):
                    pre_action_move_bytes[index] = None
            if step.get("op") == "extract_claims":
                try:
                    source_path = sandbox.confine(step.get("args", {}).get("path"))
                    pre_action_digests[index] = hashlib.sha256(source_path.read_bytes()).hexdigest()
                except (OSError, TypeError, ValueError):
                    pre_action_digests[index] = None
            try:
                before_world = world_model.capture(step)
            except PermissionError:
                before_world = {"capture": "outside_sandbox"}
            if action_executor is None:
                result = hands_exec.run(step, state)
            else:
                action_id = f"tick:{state.seed}:{state.tick}:{index}"
                result = hands_exec.run(
                    step,
                    state,
                    action_executor=action_executor,
                    action_id=action_id,
                )
            if result["checkpoint_id"] is not None:
                if result["ok"] or index < 3:
                    checkpoints.append(result["checkpoint_id"])
                else:
                    # Optional research/action failures are recorded, while
                    # that action alone is rolled back so unreachable sources
                    # do not prevent the organism from continuing its cycle.
                    rollback.undo(result["checkpoint_id"])
            try:
                after_world = world_model.capture(step)
            except PermissionError:
                after_world = {"capture": "outside_sandbox"}
            world_transitions.append(
                world_model.observe(
                    before_world,
                    step,
                    after_world,
                    {
                        "effect": result["observed"].get("effect", "action failed"),
                        "ok": result["ok"],
                    },
                )
            )
            results.append(result)
        _check_timeout(started, "act")

        observed = [result["observed"] for result in results]         # 6 observe
        outcomes = [
            {
                "op": step["op"],
                "subject": _action_subject(step.get("args", {})),
                "context": step.get("args", {}).get("subject_ref"),
                "predicted": trace[index].get("predicted_effect"),
                "observed": result["observed"].get("effect"),
                "ok": result["ok"],
                "task_measured": index == len(steps) - 1 and step["op"] in _TASK_CRITERION_KINDS,
                "task_verified": False,
                "task_success": False,
            }
            for index, (step, result) in enumerate(zip(steps, results))
        ]
        if external_task is not None and outcomes:
            for outcome in outcomes:
                outcome["task_measured"] = False
        artifact = {
            "observed": observed,
            "ok": all(result["ok"] for result in results)
                  if external_task is not None else all(result["ok"] for result in results[:3]),
            "perceived": perceived,
        }
        _check_timeout(started, "observe")

        criteria = (
            copy.deepcopy(external_task["acceptance"])
            if external_task is not None else list(_DEFAULT_CRITERIA)
        )
        for index, step in enumerate(steps if external_task is None else ()):
            if step.get("op") == "split_file" and results[index]["ok"]:
                args = step.get("args", {})
                criteria.append({
                    "kind": "file_split",
                    "name": "split preserves ordered source lines",
                    "source": args.get("path"),
                    "directory": args.get("directory"),
                    "source_before": pre_action_sources.get(index),
                    "lines_per_file": args.get("lines_per_file", 20),
                })
            elif step.get("op") == "run_test" and results[index]["ok"]:
                checks = copy.deepcopy(step.get("args", {}).get("checks"))
                criteria.append({
                    "kind": "filesystem_checks",
                    "name": "run_test checks match actual files",
                    "checks": checks,
                })
            elif (index == len(steps) - 1
                  and step.get("op") in {"write", "compose_file", "append"}
                  and results[index]["ok"]):
                args = step.get("args", {})
                text = args.get("text")
                if isinstance(text, str):
                    expected = text.encode("utf-8")
                    if step["op"] == "append":
                        before = pre_action_file_bytes.get(index)
                        expected = None if before is None else before + expected
                    if expected is not None:
                        criteria.append({
                            "kind": "file_content",
                            "name": f"{step['op']} content matches actual sandbox bytes",
                            "op": step["op"],
                            "path": args.get("path"),
                            "expected": expected,
                        })
            if step.get("op") == "mkdir" and results[index]["ok"]:
                criteria.append({
                    "kind": "filesystem_effect",
                    "name": "mkdir outcome matches actual sandbox state",
                    "op": "mkdir",
                    "path": step.get("args", {}).get("path"),
                })
            elif index == len(steps) - 1 and step.get("op") == "delete" and results[index]["ok"]:
                criteria.append({
                    "kind": "filesystem_effect",
                    "name": "delete outcome matches actual sandbox state",
                    "op": "delete",
                    "path": step.get("args", {}).get("path"),
                })
            elif index == len(steps) - 1 and step.get("op") == "move" and results[index]["ok"]:
                args = step.get("args", {})
                criteria.append({
                    "kind": "filesystem_effect",
                    "name": "move outcome matches actual sandbox state",
                    "op": "move",
                    "source": args.get("source"),
                    "destination": args.get("destination"),
                    "expected": pre_action_move_bytes.get(index),
                })
            if (index == len(steps) - 1
                    and step.get("op") in {"read", "list", "grep", "diff"}
                    and results[index]["ok"]):
                args = step.get("args", {})
                observation = {key: args.get(key) for key in ("path", "pattern", "left", "right")
                               if key in args}
                criteria.append({
                    "kind": "filesystem_observation",
                    "name": f"{step['op']} observation matches current sandbox",
                    "op": step["op"],
                    **observation,
                })
            if index == len(steps) - 1 and step.get("op") == "extract_claims" and results[index]["ok"]:
                criteria.append({
                    "kind": "source_claims",
                    "name": "extracted claims remain grounded in source",
                    "path": step.get("args", {}).get("path"),
                    "sha256": pre_action_digests.get(index),
                })
        verdict = verify.check(artifact, criteria)                    # 7 verify
        for index, outcome in enumerate(outcomes):
            if external_task is not None:
                break
            if not outcome["task_measured"]:
                continue
            criterion_present = _task_criterion_present(criteria, outcome["op"])
            outcome["task_verified"] = bool(
                results[index]["ok"] and criterion_present and verdict.pass_
            )
            outcome["task_success"] = outcome["task_verified"]

        # 8 commit_or_rollback: committing is doing nothing, so the only work
        # here is deciding; the failure path rolls back in the handler below.
        committed = verdict.pass_ and artifact["ok"]
        if not committed:
            note = "" if verdict.pass_ else f": {verdict.reason}"
            raise RuntimeError(f"tick {state.tick + 1} did not commit{note}")

        notes = critic.review(trace, {"verdict": verdict, "observed": [result["observed"].get("effect") for result in results]})
        action_result = None
        action_op = queue[0].get("action") if queue else None
        action_index = next((index for index, step in enumerate(steps[3:], 3)
                             if step["op"] == action_op), None)
        if action_index is not None:
            action_result = {
                "op": steps[action_index]["op"], "ok": results[action_index]["ok"],
                "predicted": trace[action_index].get("predicted_effect"),
                "observed": results[action_index]["observed"].get("effect"),
                "task_measured": outcomes[action_index]["task_measured"],
                "task_verified": outcomes[action_index]["task_verified"],
                "task_success": outcomes[action_index]["task_success"],
            }
        goal_ledger, goal_events = _goal_lifecycle(
            state, queue, selected_goal, levels, action_result, state.tick + 1
        )
        research_reports = [result["observed"].get("research") for result in results
                            if isinstance(result.get("observed"), dict)
                            and result["observed"].get("research") is not None]
        research_report = research_reports[-1] if research_reports else None

        if repeated_action:
            claim_statement = (
                f"I stopped before making a third identical attempt at {selected_goal}."
            )
        else:
            claim_statement = (
                f"At tick {state.tick + 1}, the {selected_goal or 'work'} plan produced verified effects: "
                f"{', '.join(item.get('effect', 'unknown') for item in observed)}."
            )

        episode_id = episodic.append(                               # 9 log
            {
                "t": state.tick + 1,
                "kind": "tick",
                "body": {
                    "goal": selected_goal,
                    "external_task": ({
                        "id": external_task["id"],
                        "source_id": external_task["source_id"],
                        "goal": copy.deepcopy(external_task["goal"]),
                        "goal_verified": bool(artifact["ok"] and verdict.pass_),
                        "evaluation_authority": external_task.get(
                            "evaluation_authority", "sender_supplied_goal"
                        ),
                        **({"evaluation_catalog": external_task["evaluation_catalog"],
                            "evaluation_case": external_task["evaluation_case"]}
                           if external_task.get("evaluation_authority") == "curated_catalog"
                           else {}),
                        **({"project_id": external_task["project_id"],
                           "milestone": copy.deepcopy(external_task["milestone"])}
                           if external_task.get("project_id") is not None else {}),
                        **({"procedure_id": external_task["procedure_id"]}
                           if external_task.get("procedure_id") is not None else {}),
                    } if external_task is not None else None),
                    "rejected_tasks": rejected_tasks,
                    "goal_events": goal_events,
                    "research": research_report,
                    "stop_reason": "repeated_action" if repeated_action else None,
                    "affect": mood,
                    "steps": len(steps),
                    "effects": [result["observed"].get("effect") for result in results],
                    "outcomes": outcomes,
                    "world_transitions": world_transitions,
                    "committed": committed,
                    "verdict": verdict.reason,
                    "claims": [{
                        "statement": claim_statement,
                        "confidence": 0.9,
                    }],
                    "notes": [note["kind"] for note in notes],
                    "checkpoints": list(checkpoints),
                    "perceived": len(perceived),
                },
            }
        )
        # The successor's self_model mirrors the store just written, so the
        # state is not a stale copy of what the organism believes about itself.
        self_model = model.update(
            {
                "kind": "tick",
                "tick": state.tick + 1,
                "episode": episode_id,
                "steps": len(steps),
                "committed": committed,
                "goal": selected_goal,
                "goal_last_selected": _record_goal_visit(state.self_model, selected_goal, state.tick + 1),
                "goal_ledger": goal_ledger,
                "research": research_report,
                "goal_streak": goal_streak,
                "drive_conflict": conflict,
                "outcomes": outcomes,
                "external_task": ({
                    "id": external_task["id"],
                    "source_id": external_task["source_id"],
                    "goal": copy.deepcopy(external_task["goal"]),
                    "goal_verified": bool(artifact["ok"] and verdict.pass_),
                    "evaluation_authority": external_task.get(
                        "evaluation_authority", "sender_supplied_goal"
                    ),
                    **({"evaluation_catalog": external_task["evaluation_catalog"],
                        "evaluation_case": external_task["evaluation_case"]}
                       if external_task.get("evaluation_authority") == "curated_catalog"
                       else {}),
                    "steps": copy.deepcopy(external_task["steps"]),
                    **({"project_id": external_task["project_id"],
                       "milestone": copy.deepcopy(external_task["milestone"])}
                       if external_task.get("project_id") is not None else {}),
                    **({"procedure_id": external_task["procedure_id"]}
                       if external_task.get("procedure_id") is not None else {}),
                } if external_task is not None else None),
            }
        )
    except BaseException as exc:
        _rollback(checkpoints, original=exc)
        raise

    return State(
        drives=levels,
        memory_ref=state.memory_ref,
        self_model=self_model,
        goal_queue=queue,
        tick=state.tick + 1,
        seed=state.seed,
    )


def _queue(state, candidates, conflict=None):
    """Rank by learning yield, with an eight-tick maximum neglect interval."""
    by_id = {}
    ledger = state.self_model.get("goal_ledger", {})
    ledger_goals = ledger.get("goals", {}) if isinstance(ledger, dict) else {}
    for goal in state.goal_queue:
        drive_name = goal["id"].removeprefix("goal-")
        record = ledger_goals.get(goal["id"], {}) if isinstance(ledger_goals, dict) else {}
        cooling_down = (
            isinstance(record, dict) and record.get("status") == "abandoned"
            and state.tick - record.get("abandoned_tick", state.tick) < 20
        )
        if state.drives.get(drive_name, 0.0) >= goals.NEED_THRESHOLD and not (
            cooling_down
        ):
            by_id[goal["id"]] = goal
    for goal in candidates:
        by_id[goal["id"]] = goal
    ranked = goals.queue(list(by_id.values()), GOAL_QUEUE_SIZE)
    if conflict is None:
        conflict = state.self_model.get("drive_conflict")
    selected_drive = (
        conflict.get("selected")
        if isinstance(conflict, dict) and isinstance(conflict.get("selected"), str)
        else None
    )
    conflict_goal = f"goal-{selected_drive}" if selected_drive else None
    if conflict_goal in {goal["id"] for goal in ranked}:
        selected_goal_record = next(goal for goal in ranked if goal["id"] == conflict_goal)
        ranked.remove(selected_goal_record)
        ranked.insert(0, selected_goal_record)
    visits = state.self_model.get("goal_last_selected", {})
    visits = visits if isinstance(visits, dict) else {}
    neglected = [g for g in ranked if state.tick - visits.get(g["id"], 0) >= NOVELTY_FLOOR_TICKS]
    if neglected:
        neglected.sort(key=lambda g: (visits.get(g["id"], 0), -g.get("deficit", 0.0), g["id"]))
        winner = neglected[0]
        ranked.remove(winner)
        ranked.insert(0, winner)
    else:
        clock_goal = {"id": None, "last_progress": state.tick}
        ranked = [goal for goal in drives.demote_stalled(ranked + [clock_goal], STALL_GOAL_TICKS) if goal is not clock_goal]
    return ranked


def _record_goal_visit(model_state, goal_id, tick):
    visits = model_state.get("goal_last_selected", {})
    visits = dict(visits) if isinstance(visits, dict) else {}
    if goal_id:
        visits[goal_id] = tick
    return visits


def _goal_lifecycle(state, candidates, selected_goal, levels, action_result, tick):
    # Contract signature: _goal_lifecycle(state, candidates, selected_goal, levels, action_result, tick)
    ledger = state.self_model.get("goal_ledger", {})
    ledger = {"goals": dict(ledger.get("goals", {})),
              "counts": dict(ledger.get("counts", {}))} if isinstance(ledger, dict) else {"goals": {}, "counts": {}}
    events = []
    candidate_map = {goal["id"]: goal for goal in candidates}
    for goal_id, goal in candidate_map.items():
        record = ledger["goals"].get(goal_id)
        if (record is None or record.get("status") == "completed"
                or (record.get("status") == "abandoned" and tick - record.get("abandoned_tick", tick) >= 20)):
            lifetime_peak = _learning_progress_peak(
                record.get("learning_progress_peak", 0.0)
                if isinstance(record, dict) else 0.0
            )
            ledger["goals"][goal_id] = {"status": "active", "created_tick": tick,
                                        "last_progress_tick": tick, "attempts": 0, "stalled": 0,
                                        "learning_progress_peak": lifetime_peak}
            _goal_event(ledger, events, goal_id, "created")
        else:
            record["learning_progress_peak"] = max(
                _learning_progress_peak(record.get("learning_progress_peak", 0.0)),
                _learning_progress_peak(goal.get("progress", 0.0)),
            )
    for goal_id, record in ledger["goals"].items():
        drive_name = goal_id.removeprefix("goal-")
        if record.get("status") == "active" and levels.get(drive_name, 0.0) < goals.NEED_THRESHOLD:
            record["status"] = "completed"
            _goal_event(ledger, events, goal_id, "completed")
    if selected_goal and action_result is not None:
        record = ledger["goals"].get(selected_goal)
        if record and record.get("status") == "active":
            record["attempts"] += 1
            progress = _observed_progress(state, action_result)
            record["learning_progress_peak"] = max(
                _learning_progress_peak(record.get("learning_progress_peak", 0.0)),
                progress,
            )
            if progress > 0:
                record["stalled"] = 0
                record["last_progress_tick"] = tick
                events.append({"goal": selected_goal, "event": "progress", "progress": progress})
            else:
                record["stalled"] += 1
            if record["stalled"] >= 20:
                record["status"] = "abandoned"
                record["abandoned_tick"] = tick
                record["abandoned_at_drive"] = levels.get(selected_goal.removeprefix("goal-"), 0.0)
                _goal_event(ledger, events, selected_goal, "abandoned")
    return ledger, events


def _observed_progress(state, outcome):
    # Contract signature: _observed_progress(state, outcome) -> float
    if not isinstance(outcome, dict) or not isinstance(outcome.get("op"), str):
        return 0.0
    if outcome.get("task_measured") is not True:
        return 0.0
    skill = state.self_model.get("skills", {}).get(outcome["op"], {})
    attempts = skill.get("task_attempts", 0) if isinstance(skill, dict) else 0
    successes = skill.get("task_successes", 0) if isinstance(skill, dict) else 0
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 0:
        attempts = 0
    if (isinstance(successes, bool) or not isinstance(successes, int)
            or successes < 0 or successes > attempts):
        successes = 0
    prior = successes / attempts if attempts else 0.0
    success = outcome.get("task_success") is True and outcome.get("task_verified") is True
    after = (successes + int(success)) / (attempts + 1)
    return round(after - prior, 6)


# Contract signature: _task_criterion_present(criteria, op) -> bool
def _task_criterion_present(criteria, op):
    """Require the operation-specific predicate appropriate for a task attempt."""
    kind = _TASK_CRITERION_KINDS.get(op)
    if kind is None:
        return False
    return any(
        isinstance(criterion, dict)
        and criterion.get("kind") == kind
        and (criterion.get("op") is None or criterion.get("op") == op)
        for criterion in criteria
    )


def _goal_event(ledger, events, goal_id, kind):
    events.append({"goal": goal_id, "event": kind})
    ledger["counts"][kind] = ledger["counts"].get(kind, 0) + 1


def _action_subject(args):
    for field in ("path", "query", "id", "url", "command", "question", "statement"):
        value = args.get(field) if isinstance(args, dict) else None
        if isinstance(value, str) and value:
            return value
    if isinstance(args, dict) and ("source" in args or "left" in args):
        return f"{args.get('source', args.get('left'))}->{args.get('destination', args.get('right', ''))}"
    return "organism-state"


def _appraise(state):
    """Decay drives, then regulate curiosity from repeated verified task progress."""
    multiplier = _dt_multiplier()
    elapsed = TICK_DECAY_SECONDS * multiplier
    decaying = {
        name: level for name, level in state.drives.items()
        if name not in {"energy", "curiosity"}
    }
    levels = drives.decay(decaying, elapsed) if decaying else {}
    if "safety" in levels:
        levels["safety"] = max(0.55, levels["safety"])
    if "energy" in state.drives:
        levels["energy"] = min(1.0, state.drives["energy"] + 0.15)
    skills = state.self_model.get("skills", {})
    progress = []
    for skill in skills.values():
        if not isinstance(skill, dict):
            continue
        attempts = skill.get("task_attempts")
        value = skill.get("learning_progress", 0.0)
        if (
            isinstance(attempts, int)
            and not isinstance(attempts, bool)
            and attempts >= 2
            and _is_finite_number(value)
            and -1.0 <= value <= 1.0
        ):
            progress.append(float(value))
    if "curiosity" in state.drives:
        mean_progress = sum(progress) / len(progress) if progress else 0.0
        learned = min(1.0, max(0.0, mean_progress))
        target = min(
            1.0,
            max(
                0.0,
                CURIOSITY_HOMEOSTASIS_GAIN / drives.DECAY_PER_SECOND
                * (1.0 - learned),
            ),
        )
        decay_factor = math.exp(-drives.DECAY_PER_SECOND * elapsed)
        levels["curiosity"] = min(
            1.0,
            max(
                0.0,
                target
                + (state.drives["curiosity"] - target) * decay_factor,
            ),
        )
    errors = state.self_model.get("prediction_error_ticks", [])
    recent_errors = [tick for tick in errors if isinstance(tick, int) and 0 <= state.tick - tick <= 5]
    if len(recent_errors) >= 2:
        levels["research"] = 1.0
    elif "research" in levels:
        levels["research"] = 0.0
    return levels


def _is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _learning_progress_peak(value):
    if not _is_finite_number(value) or not 0.0 <= value <= 1.0:
        return 0.0
    return float(value)


def _dt_multiplier():
    raw = os.environ.get("MARROW_DT_MULTIPLIER", "1")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"MARROW_DT_MULTIPLIER must be a finite number >= 1, got {raw!r}") from exc
    if not math.isfinite(value) or value < 1:
        raise ValueError(f"MARROW_DT_MULTIPLIER must be a finite number >= 1, got {raw!r}")
    return value


def _goal_streak(state, selected_goal):
    """Count consecutive ticks selecting this same goal from persisted history."""
    if selected_goal is None:
        return 0
    last = state.self_model.get("last")
    previous = last.get("tick") if isinstance(last, dict) else None
    if not isinstance(previous, dict) or previous.get("goal") != selected_goal:
        return 1
    count = previous.get("goal_streak", 1)
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        return 2
    return count + 1


def _check_timeout(started, stage):
    if clock.elapsed(started) >= TICK_TIMEOUT_SECONDS:
        record = watchdog.trip("tick_timeout")
        raise RuntimeError(
            f"watchdog tripped during {stage} after {clock.elapsed(started):.3f}s ({record['reason']})"
        )


def _rollback(checkpoints, original=None):
    """Undo this tick's checkpoints, newest first; never hides a rollback failure."""
    remaining = []
    for checkpoint_id in reversed(checkpoints):
        try:
            rollback.undo(checkpoint_id)
        except KeyError:
            continue  # already undone by an earlier branch
        except Exception as exc:
            remaining.append(f"{checkpoint_id}: {exc}")
    if remaining:
        raise RuntimeError(
            "rollback left checkpoints behind: " + "; ".join(remaining)
        ) from original
