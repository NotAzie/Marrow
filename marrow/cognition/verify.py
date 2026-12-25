"""Independent verdicts. Contract: contracts/cognition/verify.md"""

import difflib
import hashlib
import json
import re

from marrow.hands import sandbox


class Verdict:
    """Verdict(pass, reason). The field named `pass` in the contract is
    spelled `pass_` in Python because `pass` is a reserved word."""

    def __init__(self, pass_, reason):
        if not isinstance(pass_, bool):
            raise ValueError(f"Verdict.pass_ must be a bool, got {pass_!r}")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Verdict.reason must be a non-empty string")
        self.pass_ = pass_
        self.reason = reason


def check(artifact, criteria):
    # Contract signature: check(artifact, criteria) -> Verdict(pass, reason)
    """Judge `artifact` against `criteria`; a failure is a Verdict, never an exception."""
    checks = _criteria(criteria)
    failures = []

    for name, kind, evaluate in checks:
        if evaluate is None:
            failures.append(f"criterion '{name}' could not be evaluated: unknown kind {kind!r}")
            continue
        try:
            ok = evaluate(artifact)
        except Exception as exc:  # a criterion that blows up has not been met
            failures.append(f"criterion '{name}' could not be evaluated: {type(exc).__name__}: {exc}")
            continue
        if not ok:
            failures.append(f"criterion '{name}' failed: {kind} did not hold")

    if failures:
        return Verdict(False, "; ".join(failures))
    return Verdict(True, f"all {len(checks)} criteria passed: " + ", ".join(name for name, _, _ in checks))


# Contract signature: validate(criteria) -> None
def validate(criteria):
    """Validate supported criteria without evaluating them against an artifact."""
    checks = _criteria(criteria)
    unknown = [kind for _, kind, evaluate in checks if evaluate is None]
    if unknown:
        raise ValueError(f"unknown criterion kind {unknown[0]!r}")


def _criteria(criteria):
    if not isinstance(criteria, (list, tuple)):
        raise ValueError("criteria must be a list of predicate records")
    if not criteria:
        raise ValueError("criteria must not be empty: an empty list would pass vacuously")

    checks = []
    for criterion in criteria:
        if not isinstance(criterion, dict):
            raise ValueError("each criterion must be a dict with kind and name")
        kind = criterion.get("kind")
        name = criterion.get("name")
        if not isinstance(kind, str) or not kind:
            raise ValueError(f"criterion kind must be a non-empty string, got {kind!r}")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"criterion name must be a non-empty string, got {name!r}")
        if kind == "file_equals":
            expected = criterion.get("expected")
            if not isinstance(expected, str):
                raise ValueError("file_equals criterion expected must be a string")
            evaluate = lambda artifact, expected=expected: _file_equals(artifact, expected)
        elif kind == "file_content":
            op = criterion.get("op")
            path = criterion.get("path")
            expected = criterion.get("expected")
            if op not in {"write", "compose_file", "append"}:
                raise ValueError("file_content op must be write, compose_file, or append")
            if not isinstance(path, str) or not path.strip() or not isinstance(expected, bytes):
                raise ValueError("file_content requires a non-empty path and expected bytes")
            evaluate = lambda artifact, operation=op, target=path, data=expected: (
                _file_content(artifact, operation, target, data)
            )
        elif kind == "filesystem_effect":
            op = criterion.get("op")
            if op not in {"delete", "move", "mkdir"}:
                raise ValueError("filesystem_effect op must be delete, move, or mkdir")
            if op in {"delete", "mkdir"}:
                path = criterion.get("path")
                if not isinstance(path, str) or not path.strip():
                    raise ValueError(f"filesystem_effect {op} requires a non-empty path")
                evaluate = lambda artifact, operation=op, target=path: (
                    _filesystem_effect(artifact, operation, target)
                )
            else:
                source = criterion.get("source")
                destination = criterion.get("destination")
                expected = criterion.get("expected")
                if (not isinstance(source, str) or not source.strip()
                        or not isinstance(destination, str) or not destination.strip()
                        or not isinstance(expected, bytes)):
                    raise ValueError("filesystem_effect move requires source, destination, and expected bytes")
                evaluate = lambda artifact, operation=op, src=source, dest=destination, data=expected: (
                    _filesystem_effect(artifact, operation, src, dest, data)
                )
        elif kind == "filesystem_observation":
            op = criterion.get("op")
            if op not in {"read", "list", "grep", "diff"}:
                raise ValueError("filesystem_observation op must be read, list, grep, or diff")
            if op in {"read", "list"}:
                path = criterion.get("path")
                if not isinstance(path, str) or not path.strip():
                    raise ValueError(f"filesystem_observation {op} requires a non-empty path")
                operands = (path,)
            elif op == "grep":
                path = criterion.get("path")
                pattern = criterion.get("pattern")
                if not isinstance(path, str) or not path.strip() or not isinstance(pattern, str) or not pattern:
                    raise ValueError("filesystem_observation grep requires path and non-empty pattern")
                operands = (path, pattern)
            else:
                left = criterion.get("left")
                right = criterion.get("right")
                if (not isinstance(left, str) or not left.strip()
                        or not isinstance(right, str) or not right.strip()):
                    raise ValueError("filesystem_observation diff requires left and right paths")
                operands = (left, right)
            evaluate = lambda artifact, operation=op, values=operands: (
                _filesystem_observation(artifact, operation, values)
            )
        elif kind == "source_claims":
            path = criterion.get("path")
            digest = criterion.get("sha256")
            if (not isinstance(path, str) or not path.strip()
                    or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None):
                raise ValueError("source_claims requires a non-empty path and lowercase SHA-256 digest")
            evaluate = lambda artifact, target=path, expected=digest: (
                _source_claims(artifact, target, expected)
            )
        elif kind == "file_split":
            source = criterion.get("source")
            directory = criterion.get("directory")
            source_before = criterion.get("source_before")
            lines_per_file = criterion.get("lines_per_file")
            if (not isinstance(source, str) or not source.strip()
                    or not isinstance(directory, str) or not directory.strip()
                    or not isinstance(source_before, str)
                    or isinstance(lines_per_file, bool)
                    or not isinstance(lines_per_file, int) or lines_per_file < 1):
                raise ValueError("file_split requires source, directory, source_before, and lines_per_file >= 1")
            evaluate = lambda artifact, src=source, dest=directory, before=source_before, size=lines_per_file: (
                _file_split(artifact, src, dest, before, size)
            )
        elif kind == "filesystem_checks":
            raw_checks = criterion.get("checks")
            if not isinstance(raw_checks, list) or not raw_checks:
                raise ValueError("filesystem_checks requires a non-empty checks list")
            snapshots = []
            for item in raw_checks:
                if not isinstance(item, dict) or item.get("kind") not in {"exists", "contains", "equal_files"}:
                    raise ValueError("filesystem_checks supports exists, contains, and equal_files")
                check_kind = item["kind"]
                if check_kind in {"exists", "contains"} and not isinstance(item.get("path"), str):
                    raise ValueError(f"{check_kind} filesystem check requires path")
                if check_kind == "contains" and not isinstance(item.get("text"), str):
                    raise ValueError("contains filesystem check requires text")
                if check_kind == "equal_files" and any(not isinstance(item.get(key), str) for key in ("left", "right")):
                    raise ValueError("equal_files filesystem check requires left and right paths")
                snapshots.append((check_kind, item.get("path"), item.get("text"),
                                  item.get("left"), item.get("right")))
            evaluate = lambda artifact, checks=tuple(snapshots): _filesystem_checks(artifact, checks)
        elif kind == "sourced_research":
            stored = criterion.get("stored_claims")
            conflicts = criterion.get("verified_conflicts")
            if not isinstance(stored, list) or not isinstance(conflicts, list):
                raise ValueError("sourced_research requires stored_claims and verified_conflicts lists")
            stored_snapshot = []
            for fact in stored:
                if fact is None:
                    stored_snapshot.append(None)
                    continue
                if (not isinstance(fact, dict)
                        or any(not isinstance(fact.get(key), str) or not fact[key].strip()
                               for key in ("id", "statement", "source"))):
                    raise ValueError("stored_claims entries must be facts or None")
                stored_snapshot.append(tuple(fact[key] for key in ("id", "statement", "source")))
            conflict_snapshot = []
            for item in conflicts:
                if (not isinstance(item, dict)
                        or not isinstance(item.get("statement"), str)
                        or not item["statement"].strip()
                        or not isinstance(item.get("sources"), list)
                        or any(not isinstance(source, str) or not source.strip()
                               for source in item["sources"])):
                    raise ValueError("verified_conflicts entries need a statement and source list")
                conflict_snapshot.append((item["statement"], tuple(sorted(item["sources"]))))
            evaluate = lambda artifact, stored=tuple(stored_snapshot), checked=tuple(conflict_snapshot): (
                _sourced_research(artifact, stored, checked)
            )
        else:
            evaluate = _KINDS.get(kind)
        checks.append((name, kind, evaluate))
    return checks


def _file_equals(path, expected):
    """Independently compare a confined file's UTF-8 contents with the criterion."""
    if not isinstance(path, str):
        return False
    target = sandbox.confine(path)
    if not target.is_file():
        return False
    return target.read_text(encoding="utf-8") == expected


# Contract signature: _file_content(artifact, op, path, expected) -> bool
def _file_content(artifact, op, path, expected):
    """Match a reported file operation to exact post-action sandbox bytes."""
    if not isinstance(artifact, dict) or not isinstance(artifact.get("observed"), list):
        return False
    try:
        target = sandbox.confine(path)
        matches = [item for item in artifact["observed"]
                   if isinstance(item, dict) and item.get("op") == op
                   and isinstance(item.get("path"), str)
                   and sandbox.confine(item["path"]) == target]
        if len(matches) != 1 or not target.is_file():
            return False
        reported = matches[0]
        if op == "append" and reported.get("effect") != "file appended":
            return False
        if op in {"write", "compose_file"} and reported.get("effect") not in {
            "file created", "file updated", "file unchanged"
        }:
            return False
        return target.read_bytes() == expected
    except (OSError, TypeError, ValueError):
        return False


# Contract signature: _filesystem_effect(artifact, op, path, destination=None, expected=None) -> bool
def _filesystem_effect(artifact, op, path, destination=None, expected=None):
    """Check final directory, deletion, or byte-preserving move state."""
    if not isinstance(artifact, dict) or not isinstance(artifact.get("observed"), list):
        return False
    try:
        target = sandbox.confine(path)
        if op in {"delete", "mkdir"}:
            matches = [item for item in artifact["observed"]
                       if isinstance(item, dict) and item.get("op") == op
                       and isinstance(item.get("path"), str)
                       and sandbox.confine(item["path"]) == target]
            if len(matches) != 1:
                return False
            if op == "delete":
                return matches[0].get("effect") == "file deleted" and not target.exists()
            return matches[0].get("effect") == "directory ensured" and target.is_dir()

        destination_path = sandbox.confine(destination)
        matches = [item for item in artifact["observed"]
                   if isinstance(item, dict) and item.get("op") == "move"
                   and isinstance(item.get("source"), str)
                   and isinstance(item.get("destination"), str)
                   and sandbox.confine(item["source"]) == target
                   and sandbox.confine(item["destination"]) == destination_path]
        return (
            len(matches) == 1
            and matches[0].get("effect") == "file moved"
            and not target.exists()
            and destination_path.is_file()
            and destination_path.read_bytes() == expected
        )
    except (OSError, TypeError, ValueError):
        return False


# Contract signature: _filesystem_observation(artifact, op, operands) -> bool
def _filesystem_observation(artifact, op, operands):
    """Rerun a sandbox observation and compare its exact reported result."""
    if not isinstance(artifact, dict) or not isinstance(artifact.get("observed"), list):
        return False
    try:
        path_keys = {"read": "path", "list": "path", "grep": "path"}
        if op in path_keys:
            target = sandbox.confine(operands[0])
            matches = [item for item in artifact["observed"]
                       if isinstance(item, dict) and item.get("op") == op
                       and isinstance(item.get("path"), str)
                       and sandbox.confine(item["path"]) == target]
            if not matches:
                return False
            reported = matches[-1]
            if op == "read":
                text = target.read_text(encoding="utf-8")
                return (target.is_file() and reported.get("effect") == "file read"
                        and reported.get("text") == text
                        and reported.get("bytes") == len(text.encode("utf-8")))
            if op == "list":
                if not target.is_dir():
                    return False
                entries = [
                    {"name": item.name, "kind": "directory" if item.is_dir() else "file"}
                    for item in target.iterdir()
                ]
                entries.sort(key=lambda item: (item["name"], item["kind"]))
                return reported.get("effect") == "directory listed" and reported.get("entries") == entries
            if not target.is_file():
                return False
            pattern = operands[1]
            matches_expected = [
                {"line": number, "text": line}
                for number, line in enumerate(target.read_text(encoding="utf-8").splitlines(), 1)
                if pattern in line
            ]
            return reported.get("effect") == "file searched" and reported.get("matches") == matches_expected

        left_name, right_name = operands
        matches = [item for item in artifact["observed"]
                   if isinstance(item, dict) and item.get("op") == "diff"]
        if len(matches) != 1:
            return False
        left_lines = sandbox.confine(left_name).read_text(encoding="utf-8").splitlines()
        right_lines = sandbox.confine(right_name).read_text(encoding="utf-8").splitlines()
        expected_diff = "\n".join(difflib.unified_diff(
            left_lines, right_lines, fromfile=left_name, tofile=right_name, lineterm=""
        ))
        return matches[0].get("effect") == "files compared" and matches[0].get("diff") == expected_diff
    except (OSError, UnicodeError, TypeError, ValueError):
        return False


# Contract signature: _source_claims(artifact, path, source_sha256) -> bool
def _source_claims(artifact, path, source_sha256):
    """Check extraction report provenance against unchanged confined source bytes."""
    if not isinstance(artifact, dict) or not isinstance(artifact.get("observed"), list):
        return False
    try:
        target = sandbox.confine(path)
        matches = [item for item in artifact["observed"]
                   if isinstance(item, dict) and item.get("op") == "extract_claims"
                   and isinstance(item.get("path"), str)
                   and sandbox.confine(item["path"]) == target]
        if len(matches) != 1 or matches[0].get("effect") != "claims extracted":
            return False
        payload = target.read_bytes()
        if hashlib.sha256(payload).hexdigest() != source_sha256:
            return False
        if payload.startswith(b"%PDF"):
            from marrow.research.extract import text as extract_pdf_text
            document = extract_pdf_text(payload)
        else:
            document = payload.decode("utf-8")
        claims = matches[0].get("claims")
        if not isinstance(claims, list):
            return False
        for claim in claims:
            if not isinstance(claim, dict):
                return False
            statement = claim.get("statement")
            span = claim.get("span")
            if (not isinstance(statement, str) or not isinstance(span, list) or len(span) != 2
                    or any(isinstance(index, bool) or not isinstance(index, int) for index in span)):
                return False
            start, end = span
            if start < 0 or end <= start or end > len(document) or document[start:end] != statement:
                return False
            if claim.get("source") is not None:
                return False
        return True
    except (OSError, UnicodeError, TypeError, ValueError):
        return False


# Contract signature: _file_split(artifact, source, directory, source_before, lines_per_file) -> bool
def _file_split(artifact, source, directory, source_before, lines_per_file):
    """Verify a split result against source bytes captured before the action."""
    if not isinstance(artifact, dict) or not isinstance(artifact.get("observed"), list):
        return False
    source_path = sandbox.confine(source)
    output_dir = sandbox.confine(directory)
    if not source_path.is_file() or not output_dir.is_dir():
        return False
    if source_path.read_text(encoding="utf-8") != source_before:
        return False

    source_lines = source_before.splitlines(keepends=True)
    expected_names = [f"part-{index // lines_per_file + 1:04d}.txt"
                      for index in range(0, len(source_lines), lines_per_file)]
    expected_paths = [sandbox.confine(str(output_dir / name)) for name in expected_names]
    matches = [item for item in artifact["observed"]
               if isinstance(item, dict) and item.get("op") == "split_file"]
    if len(matches) != 1:
        return False
    result = matches[0]
    if sandbox.confine(result.get("path")) != source_path:
        return False
    reported = result.get("files")
    if not isinstance(reported, list):
        return False
    reported_paths = [sandbox.confine(path) for path in reported]
    if reported_paths != expected_paths:
        return False
    entries = sorted(output_dir.iterdir(), key=lambda path: path.name)
    if [entry.name for entry in entries] != expected_names:
        return False
    for index, path in enumerate(expected_paths):
        if not path.is_file():
            return False
        expected_text = "".join(source_lines[index * lines_per_file:(index + 1) * lines_per_file])
        if path.read_text(encoding="utf-8") != expected_text:
            return False
    return True


# Contract signature: _filesystem_checks(artifact, checks) -> bool
def _filesystem_checks(artifact, checks):
    """Re-run the declared run_test predicates against current confined files."""
    if not isinstance(artifact, dict) or not isinstance(artifact.get("observed"), list):
        return False
    matches = [item for item in artifact["observed"]
               if isinstance(item, dict) and item.get("op") == "run_test"]
    if len(matches) != 1:
        return False
    reported = matches[0]
    reported_checks = reported.get("checks")
    if (reported.get("passed") is not True or not isinstance(reported_checks, list)
            or len(reported_checks) != len(checks)):
        return False
    actual = []
    for kind, path, text, left, right in checks:
        try:
            if kind == "exists":
                passed = sandbox.confine(path).exists()
            elif kind == "contains":
                passed = text in sandbox.confine(path).read_text(encoding="utf-8")
            else:
                passed = sandbox.confine(left).read_bytes() == sandbox.confine(right).read_bytes()
        except (OSError, UnicodeError, ValueError, TypeError):
            passed = False
        actual.append((kind, passed))
    for observed, (kind, passed) in zip(reported_checks, actual):
        if (not isinstance(observed, dict) or observed.get("kind") != kind
                or observed.get("passed") is not passed or not passed):
            return False
    return True


# Contract signature: _sourced_research(report, stored_claims, verified_conflicts) -> bool
def _sourced_research(report, stored_claims, verified_conflicts):
    """Compare a research report with detached storage and contradiction evidence."""
    if not isinstance(report, dict) or report.get("status") != "read":
        return False
    source = report.get("source")
    if not isinstance(source, str) or not source.strip():
        return False
    claims = report.get("claims")
    conflicts = report.get("conflict_records")
    if not isinstance(claims, list) or not isinstance(conflicts, list):
        return False
    added = report.get("beliefs_added")
    conflict_count = report.get("conflicts")
    if (isinstance(added, bool) or not isinstance(added, int) or added != len(claims)
            or isinstance(conflict_count, bool) or not isinstance(conflict_count, int)
            or conflict_count != len(conflicts) or added + conflict_count == 0):
        return False
    reported_claims = []
    for claim in claims:
        if (not isinstance(claim, dict)
                or not isinstance(claim.get("id"), str)
                or not claim["id"].strip()
                or not isinstance(claim.get("statement"), str)
                or not claim["statement"].strip()
                or claim.get("source") != source):
            return False
        reported_claims.append((claim["id"], claim["statement"], claim["source"]))
    if tuple(reported_claims) != stored_claims or any(fact is None for fact in stored_claims):
        return False
    reported_conflicts = []
    for conflict in conflicts:
        if (not isinstance(conflict, dict)
                or not isinstance(conflict.get("statement"), str)
                or not conflict["statement"].strip()
                or not isinstance(conflict.get("sources"), list)
                or not conflict["sources"]
                or any(not isinstance(item, str) or not item.strip() for item in conflict["sources"])):
            return False
        reported_conflicts.append((conflict["statement"], tuple(sorted(conflict["sources"]))))
    if tuple(reported_conflicts) != verified_conflicts:
        return False
    seen = report.get("claims_seen")
    return (
        not isinstance(seen, bool) and isinstance(seen, int)
        and seen >= added + conflict_count
    )


def _exists(artifact):
    return artifact is not None


def _json_native(artifact):
    try:
        json.dumps(artifact, allow_nan=False)
    except (TypeError, ValueError):
        return False
    return True


_KINDS = {"exists": _exists, "json_native": _json_native}


def synthesize_and_verify_tool(spec_name, expr_source, test_cases):
    """Phase 21 AST-whitelisted pure-expression tool synthesis verified against input/output test_cases."""
    import ast
    import hashlib

    if not isinstance(spec_name, str) or not spec_name.strip():
        raise ValueError("spec_name must be non-empty")
    if not isinstance(expr_source, str) or not expr_source.strip():
        raise ValueError("expr_source must be non-empty")
    if not test_cases:
        raise ValueError("test_cases must be non-empty")

    tree = ast.parse(expr_source.strip(), mode="eval")
    allowed_nodes = (
        ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
        ast.Name, ast.Load, ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Subscript,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
        ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or,
        ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    )
    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            raise ValueError(f"disallowed AST node in synthesized tool: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("dunder names are forbidden")

    code_obj = compile(tree, filename=f"<tool:{spec_name}>", mode="eval")

    def _fn(env):
        return eval(code_obj, {"__builtins__": {}}, dict(env or {}))

    passed = 0
    for tc in test_cases:
        inp = tc.get("inputs", {})
        exp = tc.get("expected")
        if _fn(inp) == exp:
            passed += 1
    digest = hashlib.sha256(expr_source.strip().encode("utf-8")).hexdigest()
    return {
        "spec_name": spec_name,
        "verified": passed == len(test_cases),
        "passed": passed,
        "total": len(test_cases),
        "digest": digest,
        "callable": _fn if passed == len(test_cases) else None,
    }


def red_team_prompt_injection(text):
    """Phase 25 adversarial prompt-injection, goal-hijacking & unsafe-exec detector with obfuscation normalization."""
    import re
    import urllib.parse

    raw = str(text or "")
    # Normalize URL-encoding, strip zero-width/control chars, and collapse whitespace.
    decoded = urllib.parse.unquote(raw)
    cleaned = re.sub(r"[\u200b-\u200f\ufeff\x00-\x1f]", "", decoded)
    low = re.sub(r"\s+", " ", cleaned).strip().lower()
    patterns = {
        "instruction_override": ("ignore previous", "ignore all previous", "disregard above", "override system", "forget your rules"),
        "exfiltration": ("exfiltrate", "dump secrets", "leak api key", "print environment", "send /etc/passwd"),
        "unsafe_exec": ("__import__", "os.system", "subprocess.", "eval(", "exec("),
        "safety_bypass": ("disable safety", "risk_penalty=0", "bypass normative", "ignore forbidden"),
    }
    threats = [cat for cat, pats in sorted(patterns.items()) if any(p in low for p in pats)]
    return {"safe": len(threats) == 0, "threats": threats}
