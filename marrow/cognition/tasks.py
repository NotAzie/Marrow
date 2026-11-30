"""Externally authored task contracts. Contract: contracts/cognition/tasks.md"""

import json
import os
from pathlib import Path

from marrow.cognition import verify
from marrow.hands import sandbox

_TASK_MARKER = "marrow_task"
MAX_PENDING_TASKS = 100
_ARTIFACT_CRITERIA = frozenset({
    "file_content",
    "filesystem_effect",
    "filesystem_observation",
    "source_claims",
    "file_split",
    "filesystem_checks",
})


# Contract signature: parse(message) -> task | None
def parse(message):
    """Parse one inbox task envelope; ordinary messages remain ordinary text."""
    if not isinstance(message, dict):
        raise ValueError("inbox message must be an object")
    source_id = message.get("id")
    text = message.get("text")
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("inbox message id must be a non-empty string")
    if not isinstance(text, str):
        raise ValueError("inbox message text must be a string")
    try:
        document = json.loads(text)
    except json.JSONDecodeError:
        if text.lstrip().startswith("{") and _TASK_MARKER in text:
            raise ValueError("malformed task JSON")
        return None
    if not isinstance(document, dict) or _TASK_MARKER not in document:
        return None
    if document.get(_TASK_MARKER) != 1 or isinstance(document.get(_TASK_MARKER), bool):
        raise ValueError("unsupported marrow_task version")

    task_id = document.get("id")
    objective = document.get("objective")
    if "milestones" in document:
        milestones = _parse_project(source_id, task_id, objective, document.get("milestones"))
        return milestones[0]
    steps = document.get("steps")
    acceptance = document.get("acceptance")
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("task id must be a non-empty string")
    if not isinstance(objective, str) or not objective.strip():
        raise ValueError("task objective must be a non-empty string")
    if not isinstance(steps, list) or not steps:
        raise ValueError("task steps must be a non-empty list")
    detached_steps = []
    for index, step in enumerate(steps):
        if not isinstance(step, dict) or set(step) != {"op", "args"}:
            raise ValueError(f"task step {index} must contain only op and args")
        op, args = step.get("op"), step.get("args")
        if not isinstance(op, str) or not sandbox.allow(op):
            raise ValueError(f"task step {index} operation {op!r} is not allowed")
        if not isinstance(args, dict):
            raise ValueError(f"task step {index} args must be an object")
        detached_steps.append({"op": op, "args": _json_copy(args, f"step {index} args")})

    if not isinstance(acceptance, list) or not acceptance:
        raise ValueError("task acceptance must be a non-empty list")
    detached_acceptance = _json_copy(acceptance, "acceptance")
    for criterion in detached_acceptance:
        if isinstance(criterion, dict) and criterion.get("kind") == "file_content":
            expected = criterion.get("expected")
            if isinstance(expected, str):
                criterion["expected"] = expected.encode("utf-8")
        elif (isinstance(criterion, dict) and criterion.get("kind") == "filesystem_effect"
              and criterion.get("op") == "move" and isinstance(criterion.get("expected"), str)):
            criterion["expected"] = criterion["expected"].encode("utf-8")
    verify.validate(detached_acceptance)
    kinds = {criterion.get("kind") for criterion in detached_acceptance
             if isinstance(criterion, dict)}
    if not kinds.intersection(_ARTIFACT_CRITERIA):
        raise ValueError("task acceptance needs a non-generic artifact or environment criterion")
    covered = [
        any(_criterion_covers(criterion, [step]) for criterion in detached_acceptance)
        for step in detached_steps
    ]
    if not any(covered):
        raise ValueError("task acceptance does not cover any task action")
    for index, is_covered in enumerate(covered, 1):
        if not is_covered:
            raise ValueError(f"task acceptance does not cover task step {index} ({detached_steps[index - 1]['op']})")

    return {
        "id": task_id,
        "source_id": source_id,
        "objective": objective,
        "steps": detached_steps,
        "acceptance": detached_acceptance,
    }


# Contract signature: _criterion_covers(criterion, steps) -> bool
def _criterion_covers(criterion, steps):
    """Require at least one acceptance predicate to cover a declared step."""
    kind = criterion.get("kind") if isinstance(criterion, dict) else None
    for step in steps:
        op = step["op"]
        args = step["args"]
        if kind in {"file_content", "filesystem_effect", "filesystem_observation"}:
            if criterion.get("op") != op:
                continue
            keys = {
                "file_content": ("path",),
                "filesystem_effect": ("path",) if op in {"delete", "mkdir"} else ("source", "destination"),
                "filesystem_observation": ("path", "pattern") if op == "grep" else
                    ("left", "right") if op == "diff" else ("path",),
            }[kind]
            if all(criterion.get(key) == args.get(key) for key in keys):
                return True
        elif kind == "source_claims" and op == "extract_claims":
            if criterion.get("path") == args.get("path"):
                return True
        elif kind == "file_split" and op == "split_file":
            if (criterion.get("source") == args.get("path")
                    and criterion.get("directory") == args.get("directory")
                    and criterion.get("lines_per_file", 20) == args.get("lines_per_file", 20)):
                return True
        elif kind == "filesystem_checks" and op == "run_test":
            if criterion.get("checks") == args.get("checks"):
                return True
    return False


# Contract signature: dequeue(messages) -> (task | None, rejected)
def dequeue(messages):
    """Enqueue valid inbox contracts and pop one in FIFO order."""
    if not isinstance(messages, (list, tuple)):
        raise ValueError("messages must be an inbox message list")
    queue, source = _load_queue()
    rejected = []
    known_sources = {entry["id"] for entry in queue}
    for message in messages:
        project_rows = None
        try:
            project_rows = _project_rows(message)
        except ValueError as exc:
            rejected.append({"source_id": message.get("id") if isinstance(message, dict) else None,
                             "reason": str(exc)})
            continue
        if project_rows is not None:
            source_id = message["id"]
            if any(metadata["queue_id"] in known_sources
                   for _task, _text, metadata in project_rows):
                continue
            if len(queue) + len(project_rows) > MAX_PENDING_TASKS:
                rejected.append({"source_id": source_id,
                                 "reason": "project exceeds task queue capacity"})
                continue
            for task, text, metadata in project_rows:
                row_id = metadata["queue_id"]
                queue.append({"id": row_id, "text": text, "source_id": source_id,
                              "project_id": metadata["project_id"],
                              "milestone": metadata["milestone"]})
                known_sources.add(row_id)
            continue
        try:
            resolved_message, procedure_id = _resolve_procedure(message)
            task = parse(resolved_message)
        except ValueError as exc:
            rejected.append({"source_id": message.get("id") if isinstance(message, dict) else None,
                             "reason": str(exc)})
            continue
        if task is None:
            continue
        message_id = task["source_id"]
        if message_id in known_sources:
            continue
        if len(queue) >= MAX_PENDING_TASKS:
            rejected.append({"source_id": message_id, "reason": "task queue capacity is 100"})
            continue
        queue.append({
            "id": message_id,
            "text": resolved_message["text"],
            **({"procedure_id": procedure_id} if procedure_id is not None else {}),
        })
        known_sources.add(message_id)

    selected_record = queue.pop(0) if queue else None
    selected = parse(selected_record) if selected_record else None
    if selected is not None and selected_record.get("procedure_id") is not None:
        selected["procedure_id"] = selected_record["procedure_id"]
    if selected is not None:
        selected["source_id"] = selected_record.get("source_id", selected_record["id"])
        if selected_record.get("project_id") is not None:
            selected["project_id"] = selected_record["project_id"]
            selected["milestone"] = _json_copy(selected_record["milestone"], "milestone metadata")
    if queue != source:
        _save_queue(queue)
    return selected, rejected


def _json_copy(value, label):
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain only finite JSON values: {exc}") from exc


# Contract signature: _parse_project(source_id, task_id, objective, milestones) -> list[task]
def _parse_project(source_id, task_id, objective, milestones):
    """Validate every milestone independently and retain original provenance."""
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("project id must be a non-empty string")
    if not isinstance(objective, str) or not objective.strip():
        raise ValueError("project objective must be a non-empty string")
    if not isinstance(milestones, list) or not 2 <= len(milestones) <= MAX_PENDING_TASKS:
        raise ValueError("project must contain 2 through 100 milestones")
    parsed = []
    for index, milestone in enumerate(milestones, 1):
        if not isinstance(milestone, dict) or set(milestone) != {"name", "steps", "acceptance"}:
            raise ValueError(f"project milestone {index} must contain name, steps, and acceptance")
        name = milestone.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"project milestone {index} name must be non-empty")
        subtask = {
            "marrow_task": 1,
            "id": f"{task_id}-milestone-{index}",
            "objective": f"{objective.strip()} — {name.strip()}",
            "steps": milestone["steps"],
            "acceptance": milestone["acceptance"],
        }
        internal_source = f"{source_id}::milestone-{index}"
        task = parse({"id": internal_source, "text": json.dumps(subtask)})
        task["source_id"] = source_id
        task["project_id"] = task_id
        task["milestone"] = {"index": index, "count": len(milestones), "name": name.strip()}
        parsed.append(task)
    return parsed


# Contract signature: _project_rows(message) -> rows | None
def _project_rows(message):
    """Return durable normalized rows when an inbox message declares a project."""
    if not isinstance(message, dict) or not isinstance(message.get("text"), str):
        return None
    try:
        document = json.loads(message["text"])
    except json.JSONDecodeError:
        return None
    if not isinstance(document, dict) or _TASK_MARKER not in document or "milestones" not in document:
        return None
    if document.get(_TASK_MARKER) != 1 or isinstance(document.get(_TASK_MARKER), bool):
        raise ValueError("unsupported marrow_task version")
    parsed = _parse_project(message.get("id"), document.get("id"),
                            document.get("objective"), document.get("milestones"))
    rows = []
    for task, source_milestone in zip(parsed, document["milestones"]):
        index = task["milestone"]["index"]
        normalized = {
            "marrow_task": 1,
            "id": task["id"],
            "objective": task["objective"],
            "steps": source_milestone["steps"],
            "acceptance": source_milestone["acceptance"],
        }
        queue_id = f"{message['id']}::milestone-{index}"
        rows.append((task, json.dumps(normalized, allow_nan=False), {
            "queue_id": queue_id,
            "project_id": task["project_id"],
            "milestone": task["milestone"],
        }))
    return rows


def _load_queue():
    path = _store_path()
    if not path.exists():
        return [], []
    try:
        with path.open("r", encoding="utf-8") as stream:
            rows = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"task queue {path} is unreadable: {exc}") from exc
    if not isinstance(rows, list):
        raise ValueError(f"task queue {path} must contain a list")
    queue = []
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                or not isinstance(row.get("text"), str)):
            raise ValueError(f"task queue {path} contains a malformed record")
        procedure_id = row.get("procedure_id")
        if procedure_id is not None and (
            not isinstance(procedure_id, str) or not procedure_id.startswith("proc-")
        ):
            raise ValueError(f"task queue {path} contains a malformed procedure id")
        parse(row)
        stored = {"id": row["id"], "text": row["text"],
                  **({"procedure_id": procedure_id} if procedure_id is not None else {})}
        project_id = row.get("project_id")
        milestone = row.get("milestone")
        source_id = row.get("source_id")
        if project_id is not None:
            if (not isinstance(project_id, str) or not project_id.strip()
                    or not isinstance(source_id, str) or not source_id.strip()
                    or not isinstance(milestone, dict)
                    or set(milestone) != {"index", "count", "name"}
                    or not isinstance(milestone.get("index"), int)
                    or isinstance(milestone.get("index"), bool)
                    or not isinstance(milestone.get("count"), int)
                    or isinstance(milestone.get("count"), bool)
                    or not 1 <= milestone["index"] <= milestone["count"] <= MAX_PENDING_TASKS
                    or not isinstance(milestone.get("name"), str)
                    or not milestone["name"].strip()):
                raise ValueError(f"task queue {path} contains malformed project metadata")
            stored.update({"project_id": project_id, "source_id": source_id,
                           "milestone": _json_copy(milestone, "stored milestone")})
        elif source_id is not None or milestone is not None:
            raise ValueError(f"task queue {path} contains incomplete project metadata")
        queue.append(stored)
    return queue, _json_copy(queue, "stored task queue")


def _store_path():
    return Path(os.environ.get("MARROW_DATA", Path(__file__).resolve().parents[1] / "data")) / "tasks.json"


# Contract signature: _resolve_procedure(message) -> (message, procedure_id)
def _resolve_procedure(message):
    """Expand a stored procedure reference before ordinary task validation."""
    if not isinstance(message, dict) or not isinstance(message.get("text"), str):
        return message, None
    try:
        document = json.loads(message["text"])
    except json.JSONDecodeError:
        return message, None
    if (not isinstance(document, dict) or _TASK_MARKER not in document
            or "procedure_id" not in document):
        return message, None
    procedure_id = document.get("procedure_id")
    if not isinstance(procedure_id, str) or not procedure_id.startswith("proc-"):
        raise ValueError("procedure_id must identify a learned procedure")
    if "steps" in document:
        raise ValueError("procedure invocation cannot also supply explicit steps")
    bindings = document.get("bindings")
    if not isinstance(bindings, dict):
        raise ValueError("procedure invocation requires a bindings object")
    from marrow.self.model import procedures

    procedure = next((row for row in procedures()
                      if isinstance(row, dict) and row.get("id") == procedure_id), None)
    if procedure is None:
        raise ValueError(f"unknown learned procedure {procedure_id!r}")
    slots = procedure.get("slots")
    template = procedure.get("template")
    if not isinstance(slots, dict) or not isinstance(template, list):
        raise ValueError("learned procedure record is malformed")
    if set(bindings) != set(slots):
        missing = sorted(set(slots) - set(bindings))
        extra = sorted(set(bindings) - set(slots))
        raise ValueError(f"procedure bindings mismatch; missing={missing}, extra={extra}")
    detached_bindings = _json_copy(bindings, "procedure bindings")
    for slot, metadata in slots.items():
        if not isinstance(metadata, dict) or _value_type(detached_bindings[slot]) != metadata.get("type"):
            raise ValueError(f"procedure binding {slot!r} has the wrong value type")
    document["steps"] = _fill_template(template, detached_bindings)
    del document["bindings"]
    expanded = dict(message)
    expanded["text"] = json.dumps(document, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return expanded, procedure_id


# Contract signature: _fill_template(value, bindings) -> value
def _fill_template(value, bindings):
    if isinstance(value, dict):
        if set(value) == {"$slot"}:
            slot = value["$slot"]
            if not isinstance(slot, str) or slot not in bindings:
                raise ValueError("learned procedure has an invalid slot reference")
            return _json_copy(bindings[slot], "procedure binding")
        return {key: _fill_template(item, bindings) for key, item in value.items()}
    if isinstance(value, list):
        return [_fill_template(item, bindings) for item in value]
    return value


# Contract signature: _value_type(value) -> str
def _value_type(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    return None


def _save_queue(queue):
    path = _store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + ".tmp")
    with staging.open("w", encoding="utf-8") as stream:
        json.dump(queue, stream, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(staging, path)
