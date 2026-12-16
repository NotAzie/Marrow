"""Step executor. Contract: contracts/hands/exec.md"""

import difflib
import os
import re
import shlex
import uuid

from marrow.body import budget
from marrow.hands import checkpoint, sandbox
from marrow.memory.sqlite_store import default_db_path, open_store
from marrow.runtime.actions import (
    ActionExecutor,
    ActionOutcomeUnknown,
    ActionRequest,
    action_journal_path,
)
from marrow.storage import fsync_directory, mkdir_durable

_CHARGED_OPS = frozenset({
    "write", "append", "mkdir", "delete", "move", "fetch_url", "fetch_paper",
    "assert_belief", "compose_file", "split_file", "journal", "ask_user", "rest",
})

# Ops that change the world, so each one is checkpointed before it runs.
# Contract signature: run(step, state) -> result
class _HandsActionAdapter:
    adapter_id = "marrow.hands.exec.v1"
    effect_guarantee = "irreversible"

    def __init__(self, step, state):
        self.step = step
        self.state = state

    def dispatch(self, _request: ActionRequest):
        op, args = _parse(self.step)
        if op in _CHARGED_OPS:
            budget.spend(1)
        return _perform(op, args, self.state)


def run(step, state, action_executor=None, action_id=None):
    """Checkpoint, then perform one step inside the sandbox; never act unguarded."""
    op, args = _parse(step)

    if not sandbox.allow(op):
        raise PermissionError(f"op {op!r} is not permitted")
    _confine_arguments(op, args)

    try:
        checkpoint_id = checkpoint.save(state)
    except OSError as exc:
        raise RuntimeError("checkpoint could not be written; the step did not run") from exc

    resolved_action_id = uuid.uuid4().hex if action_id is None else action_id
    owns_executor = action_executor is None
    action_store = None
    try:
        if owns_executor:
            action_store = open_store(action_journal_path(default_db_path().parent))
            action_executor = ActionExecutor(action_store)
        adapter = _HandsActionAdapter(step, state)
        action_executor.register(adapter)
        receipt = action_executor.execute(
            resolved_action_id,
            adapter.adapter_id,
            {"op": op, "args": args},
        )
    except Exception as exc:
        if isinstance(exc, ActionOutcomeUnknown):
            raise ActionOutcomeUnknown(
                resolved_action_id,
                str(exc.__cause__ or exc),
                checkpoint_id=checkpoint_id,
            ) from exc
        return _result(
            checkpoint_id,
            {"op": op},
            error=f"{type(exc).__name__}: {exc}",
            action_id=resolved_action_id,
        )
    finally:
        if action_store is not None:
            action_store.close()
    return _result(
        checkpoint_id,
        receipt.result,
        action_id=receipt.action_id,
    )


def _parse(step):
    if not isinstance(step, dict):
        raise ValueError("step must be a dict with op and args")
    op = step.get("op")
    if not isinstance(op, str) or not op:
        raise ValueError("step.op must be a non-empty string")
    args = step.get("args", {})
    if not isinstance(args, dict):
        raise ValueError("step.args must be a dict")
    path_ops = {
        "read", "write", "append", "mkdir", "delete", "list", "grep",
        "fetch_url", "fetch_paper", "extract_claims", "compose_file", "journal",
    }
    if op in path_ops and not isinstance(args.get("path"), str):
        raise ValueError(f"step.args.path must be a string for op {op!r}")
    if op == "move" and any(not isinstance(args.get(key), str) for key in ("source", "destination")):
        raise ValueError("move requires string source and destination paths")
    if op in ("write", "append", "compose_file", "journal") and not isinstance(args.get("text"), str):
        raise ValueError(f"step.args.text must be a string for op {op!r}")
    if op in ("search_papers", "fetch_paper"):
        field = "query" if op == "search_papers" else "id"
        if not isinstance(args.get(field), str) or not args[field].strip():
            raise ValueError(f"{op} requires a non-empty {field}")
    if op == "fetch_url" and not isinstance(args.get("url"), str):
        raise ValueError("fetch_url requires a url string")
    if op in ("assert_belief", "contradict_belief"):
        if not isinstance(args.get("statement"), str) or not args["statement"].strip():
            raise ValueError(f"{op} requires a non-empty statement")
    if op == "assert_belief":
        if not isinstance(args.get("source"), str) or not args["source"].strip():
            raise ValueError("assert_belief requires a non-empty source id")
        confidence = args.get("confidence", 0.5)
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            raise ValueError("assert_belief confidence must be in [0, 1]")
    if op == "split_file":
        if not isinstance(args.get("path"), str) or not isinstance(args.get("directory"), str):
            raise ValueError("split_file requires path and directory strings")
        n = args.get("lines_per_file", 20)
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("lines_per_file must be an int >= 1")
    if op == "diff" and any(not isinstance(args.get(key), str) for key in ("left", "right")):
        raise ValueError("diff requires left and right paths")
    if op == "grep" and (not isinstance(args.get("pattern"), str) or not args["pattern"]):
        raise ValueError("grep requires a non-empty pattern")
    if op == "run_shell":
        _shell_argv(args.get("command"))
    if op == "run_test":
        _validate_checks(args.get("checks"))
    if op == "ask_user" and (not isinstance(args.get("question"), str) or not args["question"].strip()):
        raise ValueError("ask_user requires a non-empty question")
    return op, args


# The effect tokens below are a fixed vocabulary: `cognition/plan.py` predicts
# with the same words, and the agreement test in `tests/test_cognition.py` fails
# if the two ever drift.
def _perform(op, args, state):
    path = sandbox.confine(args["path"]) if isinstance(args.get("path"), str) else None
    if op == "read":
        text = path.read_text(encoding="utf-8")
        return {"op": op, "path": str(path), "effect": "file read", "text": text, "bytes": len(text.encode("utf-8"))}

    if op == "mkdir":
        mkdir_durable(path.parent)
        mkdir_durable(path)
        return {"op": op, "path": str(path), "effect": "directory ensured"}

    if op == "delete":
        if path.is_dir():
            path.rmdir()
        else:
            path.unlink()
        fsync_directory(path.parent)
        return {"op": op, "path": str(path), "effect": "file deleted"}

    if op == "move":
        source = sandbox.confine(args["source"])
        destination = sandbox.confine(args["destination"])
        mkdir_durable(destination.parent)
        os.replace(source, destination)
        fsync_directory(source.parent)
        if destination.parent != source.parent:
            fsync_directory(destination.parent)
        return {"op": op, "source": str(source), "destination": str(destination), "effect": "file moved"}

    if op == "list":
        if not path.is_dir():
            raise NotADirectoryError(str(path))
        entries = [
            {"name": item.name, "kind": "directory" if item.is_dir() else "file"}
            for item in path.iterdir()
        ]
        return {"op": op, "path": str(path), "entries": sorted(
            entries, key=lambda item: (item["name"], item["kind"])
        ), "effect": "directory listed"}

    if op == "grep":
        return _grep(path, args["pattern"])

    if op == "fetch_url":
        from marrow.senses import web
        body = web.fetch(args["url"])
        return _write(path, body.encode("utf-8"), op)

    if op == "search_papers":
        from marrow.senses import papers
        ids = papers.search(args["query"])
        return {"op": op, "query": args["query"], "ids": ids, "effect": "papers searched"}

    if op == "fetch_paper":
        from marrow.senses import papers
        body = papers.fetch(args["id"])
        return _write(path, body, op)

    if op == "extract_claims":
        from marrow.research import extract
        payload = path.read_bytes()
        document = extract.text(payload) if payload.startswith(b"%PDF") else payload.decode("utf-8")
        return {"op": op, "path": str(path), "claims": extract.claims(document), "effect": "claims extracted"}

    if op == "assert_belief":
        from marrow.research import beliefs
        claim = {"statement": args["statement"], "span": [0, len(args["statement"])], "source": args["source"]}
        belief_id = beliefs.assert_(claim, args["source"], args.get("confidence", 0.5))
        return {"op": op, "id": belief_id, "source": args["source"], "effect": "belief asserted"}

    if op == "contradict_belief":
        from marrow.research import beliefs
        found = beliefs.contradict({"statement": args["statement"]})
        return {"op": op, "matches": found, "effect": "beliefs checked"}

    if op == "run_shell":
        return _run_shell(args["command"])

    if op == "run_test":
        return _run_test(args["checks"])

    if op in ("write", "compose_file"):
        return _write(path, args["text"].encode("utf-8"), op)

    if op == "split_file":
        source = path
        target_dir = sandbox.confine(args["directory"])
        lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
        step = args.get("lines_per_file", 20)
        mkdir_durable(target_dir)
        created = []
        for index in range(0, len(lines), step):
            part = target_dir / f"part-{index // step + 1:04d}.txt"
            _write(
                part,
                "".join(lines[index:index + step]).encode("utf-8"),
                op,
            )
            created.append(str(part))
        return {"op": op, "path": str(source), "files": created, "effect": "file split"}

    if op == "diff":
        left = sandbox.confine(args["left"]).read_text(encoding="utf-8").splitlines()
        right = sandbox.confine(args["right"]).read_text(encoding="utf-8").splitlines()
        delta = "\n".join(difflib.unified_diff(left, right, fromfile=args["left"], tofile=args["right"], lineterm=""))
        return {"op": op, "diff": delta, "effect": "files compared"}

    if op == "journal":
        mkdir_durable(path.parent)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(args["text"] + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        fsync_directory(path.parent)
        return {"op": op, "path": str(path), "effect": "journal appended"}

    if op == "ask_user":
        from marrow.senses import user
        outbox_id = user.reply(args["question"])
        return {"op": op, "id": outbox_id, "queued": True, "effect": "question queued"}

    if op == "rest":
        from marrow.memory import consolidate, episodic, semantic
        report = consolidate.sleep_pass(episodic, semantic)
        return {"op": op, "report": report, "effect": "rest completed"}

    data = args["text"].encode("utf-8")
    if op == "append":
        mkdir_durable(path.parent)
        with path.open("ab") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        fsync_directory(path.parent)
        return {"op": op, "path": str(path), "effect": "file appended", "bytes": len(data)}
    if op == "write":
        if path.is_file():
            previous = path.read_bytes()
            if previous == data:
                return {"op": op, "path": str(path), "effect": "file unchanged", "bytes": 0}
            effect = "file updated"
        else:
            effect = "file created"
        mode = "wb"
    else:
        raise ValueError(f"unimplemented allowed operation {op!r}")
    with path.open(mode) as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return {"op": op, "path": str(path), "effect": effect, "bytes": len(data)}


def _result(checkpoint_id, observed, error=None, action_id=None):
    return {
        "ok": error is None,
        "checkpoint_id": checkpoint_id,
        "action_id": action_id,
        "observed": observed,
        "error": error,
    }


def _confine_arguments(op, args):
    for key in ("path", "source", "destination", "directory", "left", "right"):
        value = args.get(key)
        if isinstance(value, str):
            sandbox.confine(value)
    if op == "run_test":
        for check in args["checks"]:
            for key in ("path", "left", "right"):
                if key in check:
                    sandbox.confine(check[key])
    if op == "run_shell":
        argv = _shell_argv(args["command"])
        for item in argv[1:]:
            if item.startswith("-"):
                continue
            if argv[0] in ("cat", "ls") or (argv[0] == "grep" and item != argv[1]) or argv[0] == "diff":
                sandbox.confine(item)


def _write(path, data, op):
    mkdir_durable(path.parent)
    if path.is_file():
        previous = path.read_bytes()
        if previous == data:
            return {"op": op, "path": str(path), "effect": "file unchanged", "bytes": 0}
        effect = "file updated"
    else:
        effect = "file created"
    with path.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    fsync_directory(path.parent)
    return {"op": op, "path": str(path), "effect": effect, "bytes": len(data)}


def _grep(path, pattern):
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("grep pattern must be a non-empty string")
    matches = [
        {"line": number, "text": line}
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if pattern in line
    ]
    return {"op": "grep", "path": str(path), "matches": matches, "effect": "file searched"}


def _shell_argv(command):
    if not isinstance(command, str) or not command.strip() or len(command) > 4096:
        raise ValueError("run_shell command must be a non-empty string up to 4096 chars")
    if re.search(r"[;&|<>`$()\\\n]", command):
        raise ValueError("run_shell does not accept shell metacharacters")
    try:
        argv = shlex.split(command)
    except ValueError as exc:
        raise ValueError(f"malformed run_shell command: {exc}") from exc
    if not argv or argv[0] not in {"pwd", "echo", "ls", "cat", "grep", "diff"}:
        raise ValueError("run_shell command is not in the fixed internal command set")
    return argv


def _run_shell(command):
    argv = _shell_argv(command)
    cmd, values = argv[0], argv[1:]
    if cmd == "pwd":
        if values:
            raise ValueError("pwd takes no arguments")
        result = str(sandbox.confine("."))
    elif cmd == "echo":
        result = " ".join(values)
    elif cmd == "ls":
        target = sandbox.confine(values[0] if values else ".")
        if not target.is_dir():
            raise NotADirectoryError(str(target))
        result = "\n".join(sorted(item.name for item in target.iterdir()))
    elif cmd == "cat":
        if len(values) != 1:
            raise ValueError("cat requires one confined file path")
        result = sandbox.confine(values[0]).read_text(encoding="utf-8")
    elif cmd == "grep":
        if len(values) != 2:
            raise ValueError("grep requires a literal pattern and one confined file path")
        report = _grep(sandbox.confine(values[1]), values[0])
        result = "\n".join(f"{item['line']}:{item['text']}" for item in report["matches"])
    else:
        if len(values) != 2:
            raise ValueError("diff requires two confined file paths")
        left = sandbox.confine(values[0]).read_text(encoding="utf-8").splitlines()
        right = sandbox.confine(values[1]).read_text(encoding="utf-8").splitlines()
        result = "\n".join(difflib.unified_diff(left, right, fromfile=values[0], tofile=values[1], lineterm=""))
    return {"op": "run_shell", "command": command, "stdout": result, "effect": "safe command executed"}


def _validate_checks(checks):
    if not isinstance(checks, list) or not checks:
        raise ValueError("run_test checks must be a non-empty list")
    for check in checks:
        if not isinstance(check, dict) or check.get("kind") not in {"exists", "contains", "equal_files"}:
            raise ValueError("run_test supports exists, contains, and equal_files checks")
        if check["kind"] in ("exists", "contains") and not isinstance(check.get("path"), str):
            raise ValueError(f"{check['kind']} check requires a path")
        if check["kind"] == "contains" and not isinstance(check.get("text"), str):
            raise ValueError("contains check requires text")
        if check["kind"] == "equal_files" and any(not isinstance(check.get(k), str) for k in ("left", "right")):
            raise ValueError("equal_files check requires left and right paths")


def _run_test(checks):
    results = []
    for check in checks:
        kind = check["kind"]
        if kind == "exists":
            passed = sandbox.confine(check["path"]).exists()
        elif kind == "contains":
            passed = check["text"] in sandbox.confine(check["path"]).read_text(encoding="utf-8")
        else:
            passed = sandbox.confine(check["left"]).read_bytes() == sandbox.confine(check["right"]).read_bytes()
        results.append({"kind": kind, "passed": passed})
    passed = all(result["passed"] for result in results)
    return {"op": "run_test", "checks": results, "passed": passed,
            "effect": "tests passed" if passed else "tests failed"}
