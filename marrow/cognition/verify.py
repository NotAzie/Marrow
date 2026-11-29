"""Independent verdicts. Contract: contracts/cognition/verify.md"""

import json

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


def _exists(artifact):
    return artifact is not None


def _json_native(artifact):
    try:
        json.dumps(artifact, allow_nan=False)
    except (TypeError, ValueError):
        return False
    return True


_KINDS = {"exists": _exists, "json_native": _json_native}
