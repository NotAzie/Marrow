"""Plan expansion and dry run. Contract: contracts/cognition/plan.md"""

import re

from marrow.body import budget
from marrow.core.rng import Rng
from marrow.cognition import world_model
from marrow.hands import sandbox

_SAFE = re.compile(r"[^a-z0-9._-]+")

# Budget units charged by hands/exec.py for each operation.
_COSTS = {op: (1 if op in {"write", "append", "mkdir", "delete", "move", "fetch_url", "fetch_paper", "assert_belief", "compose_file", "split_file", "journal", "ask_user", "rest"} else 0) for op in ("read", "write", "append", "mkdir", "delete", "move", "list", "grep", "fetch_url", "search_papers", "fetch_paper", "extract_claims", "assert_belief", "contradict_belief", "run_shell", "run_test", "compose_file", "split_file", "diff", "journal", "ask_user", "rest")}

# Predicted effects, in the exact vocabulary hands/exec.py reports as observed,
# so `cognition/critic.py` compares like with like. The path lives in args.
_EFFECTS = {
    "read": "file read",
    "write": "file created",
    "append": "file appended",
    "mkdir": "directory ensured",
}
_FIXED_EFFECTS = {
    "read": "file read",
    "write": "file created", "append": "file appended",
    "delete": "file deleted", "move": "file moved", "list": "directory listed",
    "grep": "file searched", "fetch_url": "file created", "search_papers": "papers searched",
    "fetch_paper": "file created", "extract_claims": "claims extracted",
    "assert_belief": "belief asserted", "contradict_belief": "beliefs checked",
    "run_shell": "safe command executed", "run_test": "checks passed",
    "compose_file": "file created", "split_file": "file split", "diff": "files compared",
    "journal": "journal appended", "ask_user": "question queued", "rest": "rest completed",
}
_REFUSED = "refused: outside the sandbox"


def expand(goal, state):
    # Contract signature: expand(goal, state) -> steps
    """The ordered steps that make progress on `goal`, inside the sandbox."""
    _check_goal(goal)

    name = _SAFE.sub("-", str(goal.get("id") or "goal").lower()).strip("-") or "goal"
    rng = Rng(state.seed + state.tick)
    episode_ids = _episodic_sources(state)
    subject_ref = rng.choice(episode_ids) if episode_ids else None
    observations = state.self_model.get("observations", state.tick)
    refinement = min(7, max(0, int(observations) // 50))
    cadence = 8 - refinement
    cycle = ((state.tick + 1) // cadence) % 64
    directory = f"goals/{name}/cycle-{cycle:02d}"
    note = f"{directory}/note.md"
    steps = [
        {"op": "mkdir", "args": {"path": directory, "subject_ref": subject_ref}, "effect": _EFFECTS["mkdir"]},
        {"op": "write", "args": {"path": note, "text": _note_text(goal, subject_ref),
                                     "subject_ref": subject_ref}, "effect": _EFFECTS["write"]},
        {"op": "read", "args": {"path": note, "subject_ref": subject_ref}, "effect": _EFFECTS["read"]},
    ]
    action = goal.get("action")
    if action:
        if action not in _FIXED_EFFECTS:
            raise ValueError(f"goal action {action!r} is not in the sandbox action catalog")
        topic = ("intrinsic motivation", "continual learning", "open-ended learning", "active inference")[state.tick % 4]
        topic_slug = _SAFE.sub("-", topic).strip("-")
        scratch = f"workbench/{name}/{topic_slug}.md"
    research = state.self_model.get("research", {}).get("sources", [])
    sources = list(dict.fromkeys(source for source in research
                                 if isinstance(source, str) and source.strip())) if isinstance(research, list) else []
    source = rng.choice(sources) if sources else None
    if action:
        if action == "fetch_paper" and source is None:
            raise ValueError("fetch_paper requires a source id in the durable research source ledger")
        sentence = f"Goal {goal.get('id')} investigates {topic} at tick {state.tick}."
        contradiction_statement = None
        if action == "contradict_belief":
            from marrow.memory import episodic
            source_id = state.self_model.get("source")
            for episode in reversed(episodic.tail(100)):
                if episode.get("kind") != "tick":
                    continue
                claims = episode.get("body", {}).get("claims", [])
                claim = next((item.get("statement") for item in claims
                              if isinstance(item, dict) and isinstance(item.get("statement"), str)
                              and item.get("statement").strip()), None)
                if claim:
                    contradiction_statement = claim
                    break
            if contradiction_statement is None:
                raise ValueError(f"contradict_belief requires a prior tick claim (latest source {source_id!r})")
        belief_facts = []
        if action == "assert_belief":
            from marrow.memory import semantic
            belief_facts = semantic.query(
                ["intrinsic", "motivation", "continual", "learning", "open-ended", "active", "inference"], 100
            )
            if not belief_facts:
                raise ValueError("assert_belief requires an existing sourced semantic fact")
        fact = rng.choice(belief_facts) if belief_facts else None
        args = {
            "read": {"path": note},
            "write": {"path": scratch, "text": sentence},
            "append": {"path": note, "text": "\n" + sentence},
            "delete": {"path": scratch},
            "move": {"source": note, "destination": scratch},
            "list": {"path": directory},
            "grep": {"path": note, "pattern": "goal"},
            "fetch_url": {"url": "https://arxiv.org/abs/" + source if source else "https://arxiv.org/", "path": scratch},
            "search_papers": {"query": topic},
            "fetch_paper": {"id": source, "path": scratch} if source else {},
            "extract_claims": {"path": note},
            "assert_belief": {"statement": fact["statement"], "source": fact["source"], "confidence": fact["confidence"]} if fact else {},
            "contradict_belief": {"statement": contradiction_statement} if contradiction_statement else {"statement": sentence},
            "run_shell": {"command": "ls " + directory},
            "run_test": {"checks": [{"kind": "contains", "path": note, "text": "goal"}]},
            "compose_file": {"path": scratch, "text": _operational_review(goal)},
            "split_file": {"path": note, "directory": f"workbench/{name}/parts", "lines_per_file": 2},
            "diff": {"left": note, "right": note},
            "journal": {"path": "journal/organism.md", "text": sentence},
            "ask_user": {"question": f"Would you like to review this research question: {topic}?"},
            "rest": {},
        }[action]
        args["subject_ref"] = subject_ref
        if action == "delete":
            args["path"] = scratch
            steps.append({"op": "compose_file", "args": {"path": scratch, "text": sentence,
                                                               "subject_ref": subject_ref},
                          "effect": _FIXED_EFFECTS["compose_file"]})
        steps.append({"op": action, "args": args, "effect": _FIXED_EFFECTS[action]})
    return steps


# Contract signature: _operational_review(goal) -> text
def _operational_review(goal):
    """Summarize observed execution evidence without claiming task success."""
    from marrow.memory import episodic

    entries = [entry for entry in episodic.tail(200) if entry.get("kind") == "tick"][-20:]
    outcomes = []
    lines = [
        f"# Operational review: {goal.get('id') or 'goal'}",
        "",
        f"Current rationale: {goal.get('rationale') or 'not recorded'}",
        "",
        "## Recent observed actions",
    ]
    for entry in entries:
        body = entry.get("body", {})
        if not isinstance(body, dict):
            continue
        tick_outcomes = body.get("outcomes", [])
        if not isinstance(tick_outcomes, list):
            continue
        for outcome in tick_outcomes:
            if not isinstance(outcome, dict):
                continue
            op = outcome.get("op")
            if not isinstance(op, str) or not op.strip():
                continue
            predicted = outcome.get("predicted")
            observed = outcome.get("observed")
            ok = outcome.get("ok") is True
            outcomes.append((op, predicted, observed, ok))
            lines.append(
                f"- `{entry.get('id', 'unknown')}` tick {entry.get('t', '?')}: "
                f"`{op}` predicted `{predicted}`; observed `{observed}`; "
                f"execution {'succeeded' if ok else 'failed'}."
            )

    if outcomes:
        exact = sum(ok and predicted == observed for _, predicted, observed, ok in outcomes)
        failures = sum(not ok for _, _, _, ok in outcomes)
        counts = {}
        for op, predicted, observed, ok in outcomes:
            row = counts.setdefault(op, {"attempts": 0, "matches": 0, "failures": 0})
            row["attempts"] += 1
            row["matches"] += int(ok and predicted == observed)
            row["failures"] += int(not ok)
        lines.extend(("", "## Measured record", ""))
        lines.append(
            f"Across {len(outcomes)} recorded outcomes, {exact} of {len(outcomes)} "
            f"predictions matched observations and {failures} "
            f"{'action' if failures == 1 else 'actions'} failed."
        )
        for op in sorted(counts):
            row = counts[op]
            lines.append(
                f"- `{op}`: {row['matches']}/{row['attempts']} prediction matches; "
                f"{row['failures']} failed executions."
            )
    else:
        lines.extend(("", "No recorded action outcomes are available in the recent tick episodes."))

    lines.extend((
        "",
        "## Limits",
        "",
        "This report counts agreement between recorded predictions and action labels. "
        "It does not measure task usefulness or world truth, and it is not evidence "
        "that a skill improved.",
        "",
    ))
    return "\n".join(lines)


def dry_run(steps, state):
    """Annotate `steps` with predicted effects, predicates and cost; changes nothing."""
    if not isinstance(steps, (list, tuple)):
        raise ValueError("steps must be an ordered list")

    parsed = []
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("each step must be a dict with op and args")
        op = step.get("op")
        if not isinstance(op, str) or not sandbox.allow(op):
            raise ValueError(f"step op {op!r} is not one hands/exec.py understands")
        parsed.append((op, step.get("args")))

    costs = [_cost(op, args) for op, args in parsed]
    total = None if None in costs else sum(costs)
    affordable = total is not None and total <= budget.remaining()

    trace = []
    initial_world_state = None
    transition_index = None
    transition_index_ready = False
    for index, (op, args) in enumerate(parsed):
        entry = {"step": index, "op": op, "args": args}
        step = {"op": op, "args": args}
        try:
            world_state = world_model.capture(step)
        except PermissionError:
            world_state = None
        if index == 0:
            initial_world_state = world_state
        if world_state is None:
            world_prediction = {"status": "unknown", "samples": 0, "outcomes": [], "outcome_entropy_bits": None}
            simulated_successor = {
                "kind": "observed_replay",
                "status": "unknown",
                "samples": 0,
                "next_state": None,
                "source": None,
            }
        else:
            if not transition_index_ready:
                transition_index = world_model._build_transition_index()
                transition_index_ready = True
            world_prediction = world_model._predict_from_index(
                world_state, step, transition_index
            )
            simulated_successor = world_model._simulate_from_index(
                world_state, step, sample=0,
                transition_index=transition_index,
            )
        entry["world_prediction"] = world_prediction
        entry["simulated_successor"] = simulated_successor
        if costs[index] is None:
            # Not modellable: say so instead of guessing, so the planner can refuse it.
            entry.update({"model": "unknown", "predicted_effect": None, "predicates": {}, "cost": None})
        else:
            path_value = args.get("path") or args.get("source") or args.get("left")
            within = True if path_value is None else _within_sandbox(path_value)
            predicted_effect = _predicted_effect(op, within, args)
            if world_prediction["samples"] >= 3 and world_prediction["outcomes"]:
                predicted_effect = world_prediction["outcomes"][0]["effect"]
            entry.update(
                {
                    "model": "known",
                    "predicted_effect": predicted_effect,
                    "predicates": {"within_sandbox": within, "affordable_in_budget": affordable},
                    "cost": costs[index],
                }
            )
        trace.append(entry)
    if len(parsed) > 1:
        if not transition_index_ready:
            transition_index = world_model._build_transition_index()
        trace[0]["plan_rollout"] = world_model._rollout_from_index(
            initial_world_state or {"capture": "outside_sandbox"},
            [{"op": op, "args": args} for op, args in parsed],
            transition_index,
        )
    return trace


def _check_goal(goal):
    if not isinstance(goal, dict) or not goal:
        raise ValueError("a goal must be a non-empty dict")
    for name in ("progress", "reversibility", "cost"):
        value = goal.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"goal {name} must be a number, got {value!r}")


def _note_text(goal, subject_ref):
    source = subject_ref or "none"
    return (
        f"goal {goal.get('id') or 'goal'}\n"
        f"progress {goal['progress']}\n"
        f"reversibility {goal['reversibility']}\n"
        f"cost {goal['cost']}\n"
        f"memory source {source}\n"
        f"rationale {goal.get('rationale') or ''}\n"
    )


def _episodic_sources(state):
    source = state.self_model.get("source")
    match = re.fullmatch(r"ep-([1-9][0-9]*)", source) if isinstance(source, str) else None
    if match is None:
        return []
    latest = int(match.group(1))
    first = max(1, latest - 199)
    return [f"ep-{number}" for number in range(first, latest + 1)]


def _cost(op, args):
    """Predicted cost, or None when the step's args are not modellable."""
    if not isinstance(args, dict):
        return None
    base = _COSTS.get(op)
    if base is None:
        return None
    if op in ("rest", "search_papers", "assert_belief", "contradict_belief", "run_shell", "run_test", "ask_user"):
        return base
    path_value = args.get("path") or args.get("source") or args.get("left")
    if not isinstance(path_value, str):
        return None
    if op in ("write", "append"):
        text = args.get("text")
        if not isinstance(text, str):
            return None
    return base


def _within_sandbox(path):
    try:
        sandbox.confine(path)
    except PermissionError:
        return False
    return True


def _predicted_effect(op, within, args):
    if not within:
        return _REFUSED
    if op not in ("write", "compose_file"):
        return _EFFECTS.get(op, _FIXED_EFFECTS.get(op, "effect observed"))
    path = sandbox.confine(args["path"])
    if not path.exists():
        return "file created"
    try:
        current = path.read_bytes()
    except OSError:
        return "file updated"
    intended = args["text"].encode("utf-8")
    return "file unchanged" if current == intended else "file updated"
