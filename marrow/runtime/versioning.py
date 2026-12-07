"""Semantic versioning, multi-step schema migration, optimistic CAS, and structural state diffs. Contract: contracts/runtime/versioning.md"""

import hashlib
import json
import re

from marrow.core.state import State

RUNTIME_VERSION = "1.0.0"
STATE_SCHEMA_VERSION = 1
DB_SCHEMA_VERSION = 1

_SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
_FIELDS = ("drives", "memory_ref", "self_model", "goal_queue", "tick", "seed")


def _default_v0_to_v1(payload):
    out = dict(payload)
    out["schema_version"] = 1
    out.setdefault("self_model", {})
    out.setdefault("goal_queue", [])
    return out


STATE_MIGRATIONS = {
    0: _default_v0_to_v1,
}


def parse_semver(version):
    """Parse strict `MAJOR.MINOR.PATCH` string into `(int, int, int)`."""
    if not isinstance(version, str):
        raise ValueError(f"version must be a str, got {version!r}")
    m = _SEMVER_RE.fullmatch(version.strip())
    if not m:
        raise ValueError(f"invalid semver {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def compatible_version(requirement, actual):
    """Evaluate `,`-separated constraints (`==`, `>=`, `<=`, `>`, `<`, `^`) against semver."""
    actual_v = parse_semver(actual)
    if not isinstance(requirement, str) or not requirement.strip():
        raise ValueError("requirement must be a non-empty string")
    for raw_clause in requirement.split(","):
        clause = raw_clause.strip()
        if not clause:
            continue
        if clause.startswith("^"):
            req = parse_semver(clause[1:])
            upper = (req[0] + 1, 0, 0) if req[0] > 0 else (0, req[1] + 1, 0)
            if not (req <= actual_v < upper):
                return False
        elif clause.startswith(">="):
            if not (actual_v >= parse_semver(clause[2:])):
                return False
        elif clause.startswith("<="):
            if not (actual_v <= parse_semver(clause[2:])):
                return False
        elif clause.startswith("=="):
            if not (actual_v == parse_semver(clause[2:])):
                return False
        elif clause.startswith(">"):
            if not (actual_v > parse_semver(clause[1:])):
                return False
        elif clause.startswith("<"):
            if not (actual_v < parse_semver(clause[1:])):
                return False
        else:
            if actual_v != parse_semver(clause):
                return False
    return True


def _state_dict(state_or_dict):
    if isinstance(state_or_dict, State):
        return {name: getattr(state_or_dict, name) for name in _FIELDS}
    if isinstance(state_or_dict, dict):
        return dict(state_or_dict)
    raise TypeError(f"expected State or dict, got {type(state_or_dict).__name__}")


def state_digest(state_or_dict):
    """Canonical SHA-256 digest of a `State` or serialized state payload."""
    canonical = json.dumps(_state_dict(state_or_dict), sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def diff_states(before, after):
    """Return structured field-by-field deltas between two states or state dicts."""
    d_before = _state_dict(before)
    d_after = _state_dict(after)
    changes = {}
    for key in sorted(set(d_before) | set(d_after)):
        vb = d_before.get(key)
        va = d_after.get(key)
        if vb != va:
            if isinstance(vb, dict) and isinstance(va, dict):
                sub = {}
                for sk in sorted(set(vb) | set(va)):
                    if vb.get(sk) != va.get(sk):
                        sub[sk] = {"before": vb.get(sk), "after": va.get(sk)}
                changes[key] = sub
            else:
                changes[key] = {"before": vb, "after": va}
    return {
        "changed": bool(changes),
        "before_digest": state_digest(d_before),
        "after_digest": state_digest(d_after),
        "fields": changes,
    }


def migrate_state_payload(payload, target_version=STATE_SCHEMA_VERSION, migrations=None):
    """Apply step-by-step registered schema transforms cleanly up to `target_version` and build `State`."""
    if not isinstance(payload, dict):
        raise ValueError("state payload must be a dict")
    ver = int(payload.get("schema_version", 0))
    if ver > target_version:
        raise ValueError(f"state schema_version {ver} exceeds supported {target_version}")
    reg = STATE_MIGRATIONS if migrations is None else migrations
    cur = dict(payload)
    while ver < target_version:
        fn = reg.get(ver)
        if fn is None:
            raise ValueError(f"no migration path from schema_version {ver} to {ver + 1}")
        cur = fn(cur)
        ver = int(cur.get("schema_version", ver + 1))
    clean = {k: cur[k] for k in _FIELDS if k in cur}
    if len(clean) != len(_FIELDS):
        missing = [k for k in _FIELDS if k not in clean]
        raise ValueError(f"state payload missing required fields: {missing}")
    return State(**clean)


def compare_and_swap(read_fn, write_fn, expected_digest, updater):
    """Atomically apply `updater(current)` only if `state_digest(current) == expected_digest`."""
    current = read_fn()
    actual = state_digest(current)
    if actual != expected_digest:
        return {"committed": False, "reason": "cas_mismatch", "expected": expected_digest, "actual": actual}
    candidate = updater(current)
    write_fn(candidate)
    return {"committed": True, "digest": state_digest(candidate)}
