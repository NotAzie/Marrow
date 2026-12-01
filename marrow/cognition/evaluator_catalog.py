"""Code-versioned task goals maintained outside the inbox policy."""

import copy
import hashlib
import json

CATALOG_ID = "marrow-file-content-v2"

TRAIN_CASE_IDS = (
    "file-content-alpha-v1",
    "file-content-beta-v1",
)
HELD_OUT_CASE_IDS = (
    "file-content-gamma-v1",
    "file-content-delta-v1",
    "file-content-epsilon-v1",
    "file-content-zeta-v1",
)

_CASES = {
    "file-content-alpha-v1": {
        "kind": "file_content",
        "path": "evaluator-alpha.txt",
        "expected": "catalog-controlled alpha\n",
    },
    "file-content-beta-v1": {
        "kind": "file_content",
        "path": "evaluator-beta.txt",
        "expected": "catalog-controlled beta\n",
    },
    "file-content-gamma-v1": {
        "kind": "file_content",
        "path": "evaluator-gamma.txt",
        "expected": "catalog-controlled gamma\n",
    },
    "file-content-delta-v1": {
        "kind": "file_content",
        "path": "evaluator-delta.txt",
        "expected": "catalog-controlled delta\n",
    },
    "file-content-epsilon-v1": {
        "kind": "file_content",
        "path": "evaluator-epsilon.txt",
        "expected": "catalog-controlled epsilon: \u03c0\n",
    },
    "file-content-zeta-v1": {
        "kind": "file_content",
        "path": "evaluator-zeta.txt",
        "expected": "catalog-controlled zeta\n",
    },
}


def case_ids():
    """Return the stable, ordered identifiers in this catalog release."""
    return tuple(sorted(_CASES))


def fingerprint():
    """Return a SHA-256 identity for the code-versioned catalog data."""
    payload = json.dumps(
        {"catalog_id": CATALOG_ID, "cases": _CASES},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# Contract signature: evaluate_case(case_id, path, observed_bytes) -> verdict
def evaluate_case(case_id, path, observed_bytes):
    """Evaluate exact final bytes against a detached code-versioned case."""
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError("evaluator_case must be a non-empty string")
    if not isinstance(path, str) or not path.strip():
        raise ValueError("evaluation path must be a non-empty string")
    if not isinstance(observed_bytes, bytes):
        raise ValueError("observed_bytes must be bytes")
    resolved = resolve(case_id)
    goal = resolved["goal"]
    expected = goal["expected"].encode("utf-8")
    matched = path == goal["path"] and observed_bytes == expected
    return {
        "catalog_id": resolved["catalog_id"],
        "case_id": resolved["case_id"],
        "fingerprint": fingerprint(),
        "pass": matched,
        "reason": (
            "cataloged path and exact bytes matched"
            if matched
            else "cataloged path or exact bytes did not match"
        ),
        "expected_sha256": hashlib.sha256(expected).hexdigest(),
        "observed_sha256": hashlib.sha256(observed_bytes).hexdigest(),
    }


# Contract signature: evaluate(records) -> report
def evaluate(records):
    """Summarize catalog outcomes without changing artifact or evaluator state."""
    if not isinstance(records, (list, tuple)):
        raise ValueError("records must be a list or tuple")

    allowed = set(case_ids())
    split_counts = {"train": 0, "held_out": 0}
    counts = _empty_counts()
    split_results = {
        "train": _empty_counts(),
        "held_out": _empty_counts(),
    }
    source_ids = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("catalog evaluation record must be an object")
        case_id = record.get("case_id")
        if case_id not in allowed:
            raise ValueError("catalog evaluation record has an unknown case_id")
        split = "train" if case_id in TRAIN_CASE_IDS else "held_out"
        split_counts[split] += 1
        for field in ("expected_success", "observed_success", "abstained", "rollback"):
            if not isinstance(record.get(field), bool):
                raise ValueError(f"catalog evaluation record field {field} must be a bool")
        source_id = record.get("source_id")
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("catalog evaluation record requires a source_id")
        if source_id in source_ids:
            raise ValueError("catalog evaluation source_id must be unique")
        source_ids.add(source_id)

        expected = record["expected_success"]
        observed = record["observed_success"]
        abstained = record["abstained"]
        rollback = record["rollback"]
        if abstained:
            counts["abstention"] += 1
            split_results[split]["abstention"] += 1
            if observed:
                raise ValueError("abstention cannot also report observed_success")
        elif expected and observed:
            counts["true_accept"] += 1
            split_results[split]["true_accept"] += 1
        elif not expected and observed:
            counts["false_accept"] += 1
            split_results[split]["false_accept"] += 1
            if not rollback:
                raise ValueError("a false acceptance must record rollback")
        elif not expected and not observed:
            counts["true_reject"] += 1
            split_results[split]["true_reject"] += 1
            if not rollback:
                raise ValueError("a true rejection must record rollback")
        else:
            counts["false_reject"] += 1
            split_results[split]["false_reject"] += 1
            if not rollback:
                raise ValueError("a false rejection must record rollback")

    total = len(records)
    split_metrics = {
        split: _metrics(split_results[split], split_counts[split])
        for split in ("train", "held_out")
    }
    aggregate_metrics = _metrics(counts, total)
    return {
        "catalog_id": CATALOG_ID,
        "fingerprint": fingerprint(),
        "samples": total,
        "split_counts": split_counts,
        "split_metrics": split_metrics,
        "counts": counts,
        **aggregate_metrics,
        "limit": (
            "In-process curated exact-output cases; labels and outcomes are "
            "caller-supplied. Metrics do not establish human intent, sender "
            "identity, goal value, or isolated evaluation."
        ),
    }


def _empty_counts():
    return {
        "true_accept": 0,
        "false_accept": 0,
        "true_reject": 0,
        "false_reject": 0,
        "abstention": 0,
    }


def _metrics(counts, total):
    accept_attempts = counts["true_accept"] + counts["false_accept"]
    reject_attempts = counts["true_reject"] + counts["false_reject"]
    positive = counts["true_accept"] + counts["false_reject"]
    negative = counts["true_reject"] + counts["false_accept"]
    return {
        "samples": total,
        "false_accept_rate": (
            round(counts["false_accept"] / negative, 6) if negative else None
        ),
        "false_reject_rate": (
            round(counts["false_reject"] / positive, 6) if positive else None
        ),
        "abstention_rate": (
            round(counts["abstention"] / total, 6) if total else None
        ),
        "accept_accuracy": (
            round(counts["true_accept"] / accept_attempts, 6)
            if accept_attempts else None
        ),
        "reject_accuracy": (
            round(counts["true_reject"] / reject_attempts, 6)
            if reject_attempts else None
        ),
        "counts": counts,
    }


# Contract signature: resolve(case_id) -> case
def resolve(case_id):
    """Return a detached, versioned evaluator goal for a known case."""
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError("evaluator_case must be a non-empty string")
    goal = _CASES.get(case_id)
    if goal is None:
        raise ValueError(f"unknown evaluator case {case_id!r}")
    return {
        "catalog_id": CATALOG_ID,
        "case_id": case_id,
        "goal": copy.deepcopy(goal),
    }
