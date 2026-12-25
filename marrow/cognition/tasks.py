"""Typed inbox task contracts. Contract: contracts/cognition/tasks.md"""

import json
import os
from pathlib import Path

from marrow.cognition import evaluator_catalog, verify
from marrow.hands import sandbox
from marrow.storage import atomic_write_text

_TASK_MARKER = "marrow_task"
MAX_PENDING_TASKS = 100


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
    if document.get(_TASK_MARKER) != 2 or isinstance(document.get(_TASK_MARKER), bool):
        raise ValueError("unsupported marrow_task version")
    if "objective" in document or "acceptance" in document:
        raise ValueError("version 2 uses a typed goal; objective and acceptance are not accepted")

    task_id = document.get("id")
    if "milestones" in document:
        if set(document) != {_TASK_MARKER, "id", "milestones"}:
            raise ValueError("project envelope has unsupported fields")
        milestones = _parse_project(source_id, task_id, document.get("milestones"))
        return milestones[0]
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("task id must be a non-empty string")
    catalog_case = None
    if "evaluator_case" in document:
        if set(document) != {_TASK_MARKER, "id", "evaluator_case", "steps"}:
            raise ValueError(
                "evaluator-case tasks cannot supply their own goal or unsupported fields"
            )
        catalog_case = evaluator_catalog.resolve(document["evaluator_case"])
        goal = catalog_case["goal"]
    else:
        if not set(document).issubset({_TASK_MARKER, "id", "goal", "steps"}):
            raise ValueError("task envelope has unsupported fields")
        goal = document.get("goal")
    steps = document.get("steps")
    if not isinstance(steps, list) or len(steps) != 1:
        raise ValueError("version 2 requires exactly one step")
    if (not isinstance(goal, dict) or set(goal) != {"kind", "path", "expected"}
            or goal.get("kind") != "file_content"
            or not isinstance(goal.get("path"), str) or not goal["path"].strip()
            or not isinstance(goal.get("expected"), str)):
        raise ValueError("goal must be file_content with a path and string expected content")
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

    step = detached_steps[0]
    if step["op"] not in {"write", "append", "compose_file"}:
        raise ValueError("file_content goals support only write, append, or compose_file")
    if step["args"].get("path") != goal["path"]:
        raise ValueError("step path must match the typed goal path")
    detached_goal = _json_copy(goal, "goal")
    detached_acceptance = [{
        "kind": "file_content",
        "name": "typed goal exact file content",
        "op": step["op"],
        "path": detached_goal["path"],
        "expected": detached_goal["expected"].encode("utf-8"),
    }]
    verify.validate(detached_acceptance)

    task = {
        "id": task_id,
        "source_id": source_id,
        "goal": detached_goal,
        "steps": detached_steps,
        "acceptance": detached_acceptance,
    }
    if catalog_case is not None:
        task.update({
            "evaluation_authority": "curated_catalog",
            "evaluation_catalog": catalog_case["catalog_id"],
            "evaluation_fingerprint": evaluator_catalog.fingerprint(),
            "evaluation_case": catalog_case["case_id"],
        })
    return task


# Contract signature: dequeue(messages) -> (task | None, rejected)
def dequeue(messages):
    """Enqueue valid inbox contracts and pop one in FIFO order."""
    if not isinstance(messages, (list, tuple)):
        raise ValueError("messages must be an inbox message list")
    queue, source, rejected = _load_queue()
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


# Contract signature: _parse_project(source_id, task_id, milestones) -> list[task]
def _parse_project(source_id, task_id, milestones):
    """Validate every milestone independently and retain original provenance."""
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("project id must be a non-empty string")
    if not isinstance(milestones, list) or not 2 <= len(milestones) <= MAX_PENDING_TASKS:
        raise ValueError("project must contain 2 through 100 milestones")
    parsed = []
    for index, milestone in enumerate(milestones, 1):
        if (
            not isinstance(milestone, dict)
            or not {"name", "goal", "steps"} <= set(milestone)
            or not set(milestone) <= {"name", "goal", "steps", "depends_on"}
        ):
            raise ValueError(f"project milestone {index} must contain name, goal, and steps")
        name = milestone.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"project milestone {index} name must be non-empty")
        dependencies = milestone.get("depends_on", [])
        if not isinstance(dependencies, list):
            raise ValueError(f"project milestone {index} depends_on must be a list")
        if any(
            isinstance(dependency, bool)
            or not isinstance(dependency, int)
            or dependency < 1
            or dependency > len(milestones)
            or dependency == index
            for dependency in dependencies
        ):
            raise ValueError(f"project milestone {index} has an invalid dependency")
        if len(set(dependencies)) != len(dependencies):
            raise ValueError(f"project milestone {index} has duplicate dependencies")
        subtask = {
            "marrow_task": 2,
            "id": f"{task_id}-milestone-{index}",
            "goal": milestone["goal"],
            "steps": milestone["steps"],
        }
        internal_source = f"{source_id}::milestone-{index}"
        task = parse({"id": internal_source, "text": json.dumps(subtask)})
        task["source_id"] = source_id
        task["project_id"] = task_id
        task["milestone"] = {
            "index": index,
            "count": len(milestones),
            "name": name.strip(),
        }
        if dependencies:
            task["milestone"]["depends_on"] = list(dependencies)
        parsed.append(task)
    order = _validate_project_dependencies(parsed)
    by_index = {row["milestone"]["index"]: row for row in parsed}
    return [by_index[index] for index in order]


def _validate_project_dependencies(parsed):
    remaining = {
        row["milestone"]["index"]: row["milestone"].get("depends_on", [])
        for row in parsed
    }
    completed = set()
    order = []
    while remaining:
        ready = sorted(index for index, dependencies in remaining.items()
                       if set(dependencies).issubset(completed))
        if not ready:
            raise ValueError("project milestone dependencies contain a cycle")
        for index in ready:
            completed.add(index)
            order.append(index)
            del remaining[index]
    return order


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
    if document.get(_TASK_MARKER) != 2 or isinstance(document.get(_TASK_MARKER), bool):
        raise ValueError("unsupported marrow_task version")
    if "objective" in document or "acceptance" in document:
        raise ValueError("version 2 uses typed milestone goals, not objective or acceptance fields")
    if set(document) != {_TASK_MARKER, "id", "milestones"}:
        raise ValueError("project envelope has unsupported fields")
    parsed = _parse_project(message.get("id"), document.get("id"),
                            document.get("milestones"))
    rows = []
    milestones_by_index = {
        index: milestone for index, milestone in enumerate(document["milestones"], 1)
    }
    for task in parsed:
        index = task["milestone"]["index"]
        source_milestone = milestones_by_index[index]
        normalized = {
            "marrow_task": 2,
            "id": task["id"],
            "goal": source_milestone["goal"],
            "steps": source_milestone["steps"],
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
        return [], [], []
    try:
        with path.open("r", encoding="utf-8") as stream:
            rows = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"task queue {path} is unreadable: {exc}") from exc
    if not isinstance(rows, list):
        raise ValueError(f"task queue {path} must contain a list")
    queue = []
    rejected = []
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                or not isinstance(row.get("text"), str)):
            raise ValueError(f"task queue {path} contains a malformed record")
        procedure_id = row.get("procedure_id")
        if procedure_id is not None and (
            not isinstance(procedure_id, str) or not procedure_id.startswith("proc-")
        ):
            raise ValueError(f"task queue {path} contains a malformed procedure id")
        try:
            parse(row)
        except ValueError as exc:
            try:
                document = json.loads(row["text"])
            except json.JSONDecodeError:
                document = None
            if (isinstance(document, dict)
                    and document.get(_TASK_MARKER) == 1
                    and not isinstance(document.get(_TASK_MARKER), bool)):
                rejected.append({
                    "source_id": row.get("source_id", row["id"]),
                    "reason": f"legacy queued task rejected: {exc}",
                })
                continue
            raise
        stored = {"id": row["id"], "text": row["text"],
                  **({"procedure_id": procedure_id} if procedure_id is not None else {})}
        project_id = row.get("project_id")
        milestone = row.get("milestone")
        source_id = row.get("source_id")
        if project_id is not None:
            if (not isinstance(project_id, str) or not project_id.strip()
                    or not isinstance(source_id, str) or not source_id.strip()
                    or not isinstance(milestone, dict)
                    or not set(milestone) <= {"index", "count", "name", "depends_on"}
                    or not {"index", "count", "name"} <= set(milestone)
                    or not isinstance(milestone.get("index"), int)
                    or isinstance(milestone.get("index"), bool)
                    or not isinstance(milestone.get("count"), int)
                    or isinstance(milestone.get("count"), bool)
                    or not 1 <= milestone["index"] <= milestone["count"] <= MAX_PENDING_TASKS
                    or not isinstance(milestone.get("name"), str)
                    or not milestone["name"].strip()):
                raise ValueError(f"task queue {path} contains malformed project metadata")
            dependencies = milestone.get("depends_on", [])
            if (
                not isinstance(dependencies, list)
                or any(isinstance(item, bool) or not isinstance(item, int)
                       or item < 1 or item > milestone["count"]
                       or item == milestone["index"] for item in dependencies)
                or len(set(dependencies)) != len(dependencies)
            ):
                raise ValueError(f"task queue {path} contains malformed project dependencies")
            stored.update({"project_id": project_id, "source_id": source_id,
                           "milestone": _json_copy(milestone, "stored milestone")})
        elif source_id is not None or milestone is not None:
            raise ValueError(f"task queue {path} contains incomplete project metadata")
        queue.append(stored)
    return queue, _json_copy(rows, "stored task queue"), rejected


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
    del document["procedure_id"]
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
    atomic_write_text(path, json.dumps(queue, sort_keys=True, allow_nan=False))


def reprioritize_milestones(milestones, completed=(), failed=()):
    """Phase 17 dynamic milestone reprioritization: prune blocked subtrees & rank ready milestones by critical-path value/effort."""
    done_set = {str(x) for x in (completed or ())}
    fail_set = {str(x) for x in (failed or ())}
    nodes = {}
    for idx, m in enumerate(milestones or ()):
        mid = str(m.get("id", f"m_{idx}"))
        deps = [str(d) for d in (m.get("depends_on") or ())]
        nodes[mid] = {
            "id": mid,
            "depends_on": deps,
            "value": float(m.get("value", 1.0)),
            "effort": max(1e-6, float(m.get("effort", 1.0))),
        }

    # Propagate failures downstream
    blocked = set(fail_set)
    changed = True
    while changed:
        changed = False
        for mid, node in nodes.items():
            if mid not in blocked and any(d in blocked for d in node["depends_on"]):
                blocked.add(mid)
                changed = True

    # Compute downstream value unlocked by each node (critical-path lookahead)
    children = {mid: [] for mid in nodes}
    for mid, node in nodes.items():
        for d in node["depends_on"]:
            if d in children:
                children[d].append(mid)

    def _downstream_val(mid, seen):
        tot = nodes[mid]["value"]
        for ch in children.get(mid, ()):
            if ch not in seen and ch not in blocked and ch not in done_set:
                tot += _downstream_val(ch, seen | {ch})
        return tot

    ready = []
    for mid, node in sorted(nodes.items()):
        if mid in done_set or mid in blocked:
            continue
        if all(d in done_set for d in node["depends_on"]):
            unlock_val = _downstream_val(mid, {mid})
            score = unlock_val / node["effort"]
            ready.append({"id": mid, "priority_score": round(score, 6), "unlock_value": round(unlock_val, 6)})
    ready.sort(key=lambda r: (-r["priority_score"], r["id"]))
    return {
        "ready": ready,
        "blocked": sorted(blocked),
        "completed": sorted(done_set),
    }
