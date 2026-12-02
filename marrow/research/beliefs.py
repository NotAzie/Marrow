"""Cited beliefs. Contract: contracts/research/beliefs.md"""

import json
import math
import os
import re
from pathlib import Path

from marrow.memory import semantic
from marrow.hands import checkpoint, rollback

_WORD = re.compile(r"[a-z0-9']+")

# Words that carry no content for a contradiction check.
_STOPWORDS = frozenset(
    "a an the is are was were be been being of to in on at that this it its and or but "
    "for by with as from than then so if there their them they we our".split()
)

# Any of these flips a belief's polarity.
_NEGATIONS = frozenset(
    "not never no none nor cannot can't isn't aren't wasn't weren't doesn't don't didn't "
    "won't wouldn't shouldn't couldn't nothing".split()
)

# Share of the smaller claim's content words that must overlap before two
# statements are considered to be about the same thing at all.
MIN_OVERLAP = 0.6

# How many held beliefs one contradiction check will look at.
SEARCH_K = 50
CALIBRATION_BINS = 5
DEFAULT_PRIOR_WEIGHT = 2.0


def assert_(claim, source, confidence):
    """Store `claim` as a source-cited belief and return its id.

    The belief lives in the semantic store, so it inherits that store's rule:
    no fact without a resolvable source id.
    """
    statement = _statement(claim)
    if not isinstance(source, str) or not source.strip():
        raise ValueError("a belief without a non-empty source id is invalid")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError(f"confidence must be a number, got {confidence!r}")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"confidence {confidence} outside [0.0, 1.0]")

    return semantic.write({"statement": statement, "confidence": float(confidence)}, source)


def contradict(claim):
    """Held beliefs that conflict with `claim`; read-only, never deletes."""
    statement = _statement(claim)
    held = semantic.query(_terms(statement), SEARCH_K)
    return [fact for fact in held if _conflicts(statement, fact["statement"])]


# Contract signature: revision(confidence, outcomes, prior_weight=2.0) -> report
def revision(confidence, outcomes, prior_weight=DEFAULT_PRIOR_WEIGHT):
    """Return a Beta-Bernoulli posterior for externally sourced binary outcomes."""
    if (
        not _is_finite_number(confidence)
        or not 0.0 <= confidence <= 1.0
    ):
        raise ValueError("confidence must be a number between zero and one")
    if (
        not _is_finite_number(prior_weight)
        or prior_weight <= 0
    ):
        raise ValueError("prior_weight must be a finite positive number")
    if not isinstance(outcomes, (list, tuple)):
        raise ValueError("outcomes must be a list or tuple")
    for outcome in outcomes:
        if not isinstance(outcome, bool):
            raise ValueError("every revision outcome must be boolean")

    clamped = min(1.0 - 1e-6, max(1e-6, float(confidence)))
    prior_alpha = clamped * float(prior_weight)
    prior_beta = (1.0 - clamped) * float(prior_weight)
    if prior_alpha == 0.0 or prior_beta == 0.0:
        raise ValueError("prior_weight is too small to represent both Beta parameters")
    positives = sum(outcomes)
    negatives = len(outcomes) - positives
    posterior_alpha = prior_alpha + positives
    posterior_beta = prior_beta + negatives
    posterior = posterior_alpha / (posterior_alpha + posterior_beta)
    return {
        "status": "measured" if outcomes else "insufficient_data",
        "original_confidence": float(confidence),
        "prior_weight": float(prior_weight),
        "positives": positives,
        "negatives": negatives,
        "posterior_mean": round(posterior, 6),
        "posterior_alpha": posterior_alpha,
        "posterior_beta": posterior_beta,
        "limit": (
            "A Beta-Bernoulli summary; it assumes exchangeable independent "
            "evaluations and does not establish evaluator truth or source reliability."
        ),
    }


def _is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


# Contract signature: revision_for_fact(fact_id, prior_weight=2.0) -> report
def revision_for_fact(fact_id, prior_weight=DEFAULT_PRIOR_WEIGHT):
    """Derive a posterior from the independent resolution records for one fact."""
    if not isinstance(fact_id, str) or not fact_id.strip():
        raise ValueError("fact_id must be a non-empty string")
    fact = semantic.get(fact_id)
    if fact is None:
        raise ValueError(f"unknown fact id {fact_id!r}")
    records = _load_resolutions()
    matching = [row for row in records if row["fact_id"] == fact_id]
    outcomes = [row["outcome"] for row in matching]
    report = revision(fact["confidence"], outcomes, prior_weight)
    report["fact_id"] = fact_id
    report["resolution_sources"] = [
        row["resolution_source"] for row in matching
    ]
    return report


# Contract signature: resolve(fact_id, outcome, source, state) -> resolution
def resolve(fact_id, outcome, source, state):
    """Record an independently sourced outcome for one fact, checkpoint first."""
    if not isinstance(fact_id, str) or not fact_id.strip():
        raise ValueError("fact_id must be a non-empty string")
    if not isinstance(outcome, bool):
        raise ValueError("resolution outcome must be boolean")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("resolution source must be a non-empty source id")
    fact = semantic.get(fact_id)
    if fact is None:
        raise ValueError(f"unknown fact id {fact_id!r}")
    if source.strip() == fact["source"].strip():
        raise ValueError("resolution source id must differ from the fact source id")
    records = _load_resolutions()
    if any(row["fact_id"] == fact_id for row in records):
        raise ValueError(f"fact {fact_id!r} already has a resolution")

    checkpoint_id = checkpoint.save(state)
    record = {
        "fact_id": fact_id,
        "confidence": fact["confidence"],
        "outcome": outcome,
        "fact_source": fact["source"],
        "resolution_source": source.strip(),
        "checkpoint_id": checkpoint_id,
    }
    try:
        _save_resolutions([*records, record])
    except BaseException as exc:
        cleanup_error = None
        try:
            _resolution_path().with_name("belief_resolutions.json.tmp").unlink(missing_ok=True)
        except OSError as error:
            cleanup_error = error
        try:
            rollback.undo(checkpoint_id)
        except BaseException as rollback_error:
            raise RuntimeError(
                f"belief calibration write failed ({exc}); rollback failed ({rollback_error}); "
                f"staging cleanup failed ({cleanup_error})"
            ) from exc
        if cleanup_error is not None:
            raise RuntimeError(
                f"belief calibration write failed ({exc}); staging cleanup failed ({cleanup_error})"
            ) from exc
        raise
    return dict(record)


# Contract signature: calibration() -> report
def calibration():
    """Return proper-score and fixed-bin reliability diagnostics."""
    records = _load_resolutions()
    bins = [{
        "lower": index / CALIBRATION_BINS,
        "upper": (index + 1) / CALIBRATION_BINS,
        "count": 0,
        "mean_confidence": None,
        "observed_rate": None,
    } for index in range(CALIBRATION_BINS)]
    if not records:
        return {
            "count": 0,
            "brier_score": None,
            "expected_calibration_error": None,
            "bins": bins,
            "resolutions": [],
        }

    squared_error = 0.0
    for row in records:
        confidence = row["confidence"]
        outcome = float(row["outcome"])
        squared_error += (confidence - outcome) ** 2
        index = min(int(confidence * CALIBRATION_BINS), CALIBRATION_BINS - 1)
        bucket = bins[index]
        bucket["count"] += 1
        bucket["_confidence_sum"] = bucket.get("_confidence_sum", 0.0) + confidence
        bucket["_outcome_sum"] = bucket.get("_outcome_sum", 0.0) + outcome

    error = 0.0
    for bucket in bins:
        count = bucket["count"]
        if count:
            mean_prediction = bucket.pop("_confidence_sum") / count
            observed_rate = bucket.pop("_outcome_sum") / count
            bucket["mean_confidence"] = mean_prediction
            bucket["observed_rate"] = observed_rate
            error += count / len(records) * abs(mean_prediction - observed_rate)
    return {
        "count": len(records),
        "brier_score": squared_error / len(records),
        "expected_calibration_error": error,
        "bins": bins,
        "resolutions": [dict(row) for row in records],
    }


# Contract signature: _load_resolutions() -> list[resolution]
def _load_resolutions():
    path = _resolution_path()
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as stream:
            rows = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"belief calibration store {path} is unreadable: {exc}") from exc
    if not isinstance(rows, list):
        raise ValueError(f"belief calibration store {path} must contain a list")
    seen = set()
    for row in rows:
        if (not isinstance(row, dict)
                or set(row) != {"fact_id", "confidence", "outcome", "fact_source",
                                "resolution_source", "checkpoint_id"}
                or not isinstance(row.get("fact_id"), str) or not row["fact_id"].strip()
                or isinstance(row.get("confidence"), bool)
                or not isinstance(row.get("confidence"), (int, float))
                or not 0.0 <= row["confidence"] <= 1.0
                or not isinstance(row.get("outcome"), bool)
                or not isinstance(row.get("fact_source"), str) or not row["fact_source"].strip()
                or not isinstance(row.get("resolution_source"), str)
                or not row["resolution_source"].strip()
                or row["resolution_source"].strip() == row["fact_source"].strip()
                or not isinstance(row.get("checkpoint_id"), str)
                or not row["checkpoint_id"].startswith("cp-")):
            raise ValueError(f"belief calibration store {path} contains a malformed resolution")
        if row["fact_id"] in seen:
            raise ValueError(f"belief calibration store {path} resolves a fact more than once")
        seen.add(row["fact_id"])
    return rows


# Contract signature: _save_resolutions(rows) -> None
def _save_resolutions(rows):
    path = _resolution_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + ".tmp")
    try:
        with staging.open("w", encoding="utf-8") as stream:
            json.dump(rows, stream, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staging, path)
    except BaseException:
        staging.unlink(missing_ok=True)
        raise


# Contract signature: _resolution_path() -> Path
def _resolution_path():
    return Path(os.environ.get("MARROW_DATA", Path(__file__).resolve().parents[1] / "data")) / "belief_resolutions.json"


def _statement(claim):
    if not isinstance(claim, dict):
        raise ValueError("claim must be a dict with a statement")
    statement = claim.get("statement")
    if not isinstance(statement, str) or not statement.strip():
        raise ValueError("claim must carry a non-empty 'statement'")
    return statement


def _terms(statement):
    return sorted({token for token in _WORD.findall(statement.lower()) if token not in _STOPWORDS})


def _conflicts(statement, held):
    """Same subject, opposite polarity: the only contradiction this module claims."""
    left = _content(statement)
    right = _content(held)
    if not left or not right:
        return False
    overlap = len(left & right) / min(len(left), len(right))
    return overlap >= MIN_OVERLAP and _negated(statement) != _negated(held)


def _content(statement):
    return {token for token in _terms(statement) if token not in _NEGATIONS}


def _negated(statement):
    return any(token in _NEGATIONS for token in _WORD.findall(statement.lower()))
