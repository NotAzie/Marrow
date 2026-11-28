"""Plan expansion and dry run. Contract: contracts/cognition/plan.md"""

import re

from marrow.body import budget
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
    directory = f"goals/{name}/cycle-{(state.tick + 1) // 8:08d}"
    note = f"{directory}/note.md"

    steps = [
        {"op": "mkdir", "args": {"path": directory}, "effect": _EFFECTS["mkdir"]},
        {"op": "write", "args": {"path": note, "text": _note_text(goal)}, "effect": _EFFECTS["write"]},
        {"op": "read", "args": {"path": note}, "effect": _EFFECTS["read"]},
    ]
    action = goal.get("action")
    if action:
        if action not in _FIXED_EFFECTS:
            raise ValueError(f"goal action {action!r} is not in the sandbox action catalog")
        topic = ("intrinsic motivation", "continual learning", "open-ended learning", "active inference")[state.tick % 4]
        topic_slug = _SAFE.sub("-", topic).strip("-")
        scratch = f"workbench/{name}/{topic_slug}.md"
        research = state.self_model.get("research", {}).get("sources", [])
        source = research[-1] if isinstance(research, list) and research else None
        if action == "fetch_paper" and source is None:
            raise ValueError("fetch_paper requires a source id in the durable research source ledger")
        sentence = f"Goal {goal.get('id')} investigates {topic} at tick {state.tick}."
        belief_facts = []
        if action == "assert_belief":
            from marrow.memory import semantic
            belief_facts = semantic.query(
                ["intrinsic", "motivation", "continual", "learning", "open-ended", "active", "inference"], 100
            )
            if not belief_facts:
                raise ValueError("assert_belief requires an existing sourced semantic fact")
        fact = belief_facts[0] if belief_facts else None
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
            "contradict_belief": {"statement": sentence},
            "run_shell": {"command": "ls " + directory},
            "run_test": {"checks": [{"kind": "contains", "path": note, "text": "goal"}]},
            "compose_file": {"path": scratch, "text": sentence},
            "split_file": {"path": note, "directory": f"workbench/{name}/parts", "lines_per_file": 2},
            "diff": {"left": note, "right": note},
            "journal": {"path": "journal/organism.md", "text": sentence},
            "ask_user": {"question": f"Would you like to review this research question: {topic}?"},
            "rest": {},
        }[action]
        if action == "delete":
            args["path"] = scratch
            steps.append({"op": "compose_file", "args": {"path": scratch, "text": sentence}, "effect": _FIXED_EFFECTS["compose_file"]})
        steps.append({"op": action, "args": args, "effect": _FIXED_EFFECTS[action]})
    return steps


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
    for index, (op, args) in enumerate(parsed):
        entry = {"step": index, "op": op, "args": args}
        if costs[index] is None:
            # Not modellable: say so instead of guessing, so the planner can refuse it.
            entry.update({"model": "unknown", "predicted_effect": None, "predicates": {}, "cost": None})
        else:
            path_value = args.get("path") or args.get("source") or args.get("left")
            within = True if path_value is None else _within_sandbox(path_value)
            entry.update(
                {
                    "model": "known",
                    "predicted_effect": _predicted_effect(op, within, args),
                    "predicates": {"within_sandbox": within, "affordable_in_budget": affordable},
                    "cost": costs[index],
                }
            )
        trace.append(entry)
    return trace


def _check_goal(goal):
    if not isinstance(goal, dict) or not goal:
        raise ValueError("a goal must be a non-empty dict")
    for name in ("progress", "reversibility", "cost"):
        value = goal.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"goal {name} must be a number, got {value!r}")


def _note_text(goal):
    return (
        f"goal {goal.get('id') or 'goal'}\n"
        f"progress {goal['progress']}\n"
        f"reversibility {goal['reversibility']}\n"
        f"cost {goal['cost']}\n"
        f"rationale {goal.get('rationale') or ''}\n"
    )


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
