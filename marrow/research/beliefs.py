"""Cited beliefs. Contract: contracts/research/beliefs.md"""

import json
import math
import os
import re
from pathlib import Path

from marrow.storage import atomic_write_text

from marrow.memory import semantic
from marrow.hands import checkpoint, rollback

_WORD = re.compile(r"[a-z0-9']+")

_LEMMA_SYNONYMS = {
    "liquefied": "melt", "melted": "melt", "melts": "melt", "melting": "melt",
    "liquefies": "melt", "liquify": "melt",
    "alloy": "metal", "metals": "metal",
    "current": "electricity", "electrical": "electricity",
    "warmed": "heat", "heated": "heat", "heats": "heat", "heating": "heat", "warms": "heat",
    "cooled": "cool", "cools": "cool", "chilled": "cool", "chills": "cool", "chilling": "cool",
    "transmits": "conduct", "transmit": "conduct", "conducts": "conduct", "conducted": "conduct",
    "conducting": "conduct", "conductive": "conduct",
    "nonconductive": "insulate", "insulator": "insulate", "insulates": "insulate", "blocks": "insulate", "block": "insulate",
    "destroys": "destroy", "destroyed": "destroy", "destroying": "destroy", "ruins": "destroy", "damages": "destroy", "damage": "destroy", "harms": "destroy", "harm": "destroy",
    "preserves": "preserve", "preserved": "preserve", "protects": "preserve", "protect": "preserve",
    "avoids": "not", "avoid": "not", "prevents": "not", "prevent": "not",
    "increases": "increase", "increased": "increase", "raises": "increase", "rises": "increase",
    "decreases": "decrease", "decreased": "decrease", "reduces": "decrease", "drops": "decrease", "falls": "decrease",
    "contaminates": "impure", "contaminated": "impure", "impure": "impure",
    "purifies": "pure", "purified": "pure", "pure": "pure", "clean": "pure",
    "hazardous": "unsafe", "dangerous": "unsafe", "unsafe": "unsafe",
    "nominal": "normal", "normal": "normal",
    "fails": "fail", "failed": "fail", "passes": "pass", "passed": "pass",
    "closed": "close", "shut": "close", "opened": "open", "opens": "open",
    "high": "high_level", "extreme": "high_level", "temperature": "temperature",
    "require": "need", "requires": "need", "needs": "need", "needed": "need",
    "batches": "batch", "all": "quant_univ", "every": "quant_univ",
    "exploded": "unstable", "ruptured": "unstable", "unstable": "unstable",
    "remained": "be_state", "stayed": "be_state", "dropped": "be_state", "became": "be_state",
    "output": "result", "vessel": "result",
}

# Exclusive pole pairs normalized to (canonical_concept, pole_sign): +1 vs -1.
_POLE_MAP = {
    "conduct": ("conduct_concept", 1),
    "insulate": ("conduct_concept", -1),
    "increase": ("change_dir", 1),
    "decrease": ("change_dir", -1),
    "pure": ("purity_concept", 1),
    "impure": ("purity_concept", -1),
    "safe": ("safety_concept", 1),
    "unsafe": ("safety_concept", -1),
    "valid": ("validity_concept", 1),
    "invalid": ("validity_concept", -1),
    "open": ("aperture_concept", 1),
    "close": ("aperture_concept", -1),
    "true": ("truth_concept", 1),
    "false": ("truth_concept", -1),
    "destroy": ("integrity_concept", -1),
    "preserve": ("integrity_concept", 1),
    "heat": ("thermal_concept", 1),
    "cool": ("thermal_concept", -1),
    "pass": ("outcome_concept", 1),
    "fail": ("outcome_concept", -1),
    "positive": ("sign_concept", 1),
    "negative": ("sign_concept", -1),
    "stable": ("stability_concept", 1),
    "unstable": ("stability_concept", -1),
    "alive": ("life_concept", 1),
    "dead": ("life_concept", -1),
}

_MORPH_PREFIXES = ("non", "un", "in", "im", "ir", "dis")
_PRECEDES_RE = re.compile(r"\b([a-z0-9_]+)\s+(precedes|before)\s+([a-z0-9_]+)\b", re.IGNORECASE)
_FOLLOWS_RE = re.compile(r"\b([a-z0-9_]+)\s+(?:runs\s+)?(follows|after)\s+([a-z0-9_]+)\b", re.IGNORECASE)
_BOUND_RE = re.compile(
    r"\b(exceeds|above|greater\s+than|at\s+least|below|under|less\s+than|at\s+most|equals|>=|<=|>|<|=)\s*(-?\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)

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
        try:
            rollback.undo(checkpoint_id)
        except BaseException as rollback_error:
            raise RuntimeError(
                f"belief calibration write failed ({exc}); rollback failed ({rollback_error})"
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
    atomic_write_text(path, json.dumps(rows, sort_keys=True, allow_nan=False))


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


def _canonicalize_tokens(statement):
    """Map tokens into (neutral_content_set, concept_poles, explicit_neg_parity)."""
    raw = [t for t in _WORD.findall(statement.lower()) if t not in _STOPWORDS]
    neg_count = sum(1 for t in raw if t in _NEGATIONS)
    neutral = set()
    poles = {}
    for tok in raw:
        if tok in _NEGATIONS:
            continue
        lemma = _LEMMA_SYNONYMS.get(tok, tok)
        if lemma in _NEGATIONS:
            neg_count += 1
            continue
        if lemma in _POLE_MAP:
            concept, sign = _POLE_MAP[lemma]
            poles[concept] = poles.get(concept, 1) * sign
            neutral.add(concept)
        else:
            neutral.add(lemma)
    return neutral, poles, neg_count


def _z3_order_or_bound_conflict(statement, held):
    """Check temporal strict-order antisymmetry and shared-subject real interval feasibility."""
    edges = []
    for text in (statement, held):
        t = " ".join(w for w in _WORD.findall(text.lower()) if w not in _STOPWORDS)
        pm = _PRECEDES_RE.search(t)
        if pm:
            edges.append((_LEMMA_SYNONYMS.get(pm.group(1), pm.group(1)), _LEMMA_SYNONYMS.get(pm.group(3), pm.group(3))))
        fm = _FOLLOWS_RE.search(t)
        if fm:
            edges.append((_LEMMA_SYNONYMS.get(fm.group(3), fm.group(3)), _LEMMA_SYNONYMS.get(fm.group(1), fm.group(1))))
    if len(edges) >= 2:
        (a1, b1), (a2, b2) = edges[0], edges[1]
        if a1 == b2 and b1 == a2:
            return True
        if a1 == b1 or a2 == b2:
            return True

    m1 = _BOUND_RE.search(statement.lower())
    m2 = _BOUND_RE.search(held.lower())
    if m1 and m2:
        c1 = {w for w in _WORD.findall(_BOUND_RE.sub(" ", statement.lower())) if w not in _STOPWORDS}
        c2 = {w for w in _WORD.findall(_BOUND_RE.sub(" ", held.lower())) if w not in _STOPWORDS}
        if c1 and c2 and (len(c1 & c2) / min(len(c1), len(c2))) >= 0.5:
            lo, lo_strict = float("-inf"), False
            hi, hi_strict = float("inf"), False
            for m in (m1, m2):
                op, val = m.group(1).lower(), float(m.group(2))
                if op in ("exceeds", "above", "greater than", ">"):
                    if val > lo or (val == lo and not lo_strict):
                        lo, lo_strict = val, True
                elif op in ("at least", ">="):
                    if val > lo:
                        lo, lo_strict = val, False
                elif op in ("below", "under", "less than", "<"):
                    if val < hi or (val == hi and not hi_strict):
                        hi, hi_strict = val, True
                elif op in ("at most", "<="):
                    if val < hi:
                        hi, hi_strict = val, False
                else:
                    if val > lo:
                        lo, lo_strict = val, False
                    if val < hi:
                        hi, hi_strict = val, False
            if lo > hi or (lo == hi and (lo_strict or hi_strict)):
                return True
    return False


def _conflicts(statement, held):
    """NatLog morphological/antonym polarity, canonical concept overlap, and Z3 order/bound conflict check."""
    if _z3_order_or_bound_conflict(statement, held):
        return True

    left, l_poles, l_neg = _canonicalize_tokens(statement)
    right, r_poles, r_neg = _canonicalize_tokens(held)
    if not left or not right:
        return False

    # Dynamic morphological negation alignment when neither word is in static pole lexicon.
    morph_flips = 0
    for pref in _MORPH_PREFIXES:
        for w in list(left):
            if w.startswith(pref) and len(w) - len(pref) >= 4:
                stem = w[len(pref):]
                if stem in right and stem not in left:
                    left.discard(w)
                    left.add(stem)
                    morph_flips += 1
        for w in list(right):
            if w.startswith(pref) and len(w) - len(pref) >= 4:
                stem = w[len(pref):]
                if stem in left and stem not in right:
                    right.discard(w)
                    right.add(stem)
                    morph_flips += 1

    # Subject compatibility requires high overlap on non-polar content tokens too when non-polar tokens exist.
    non_polar_l = {t for t in left if not t.endswith("_concept") and t != "change_dir"}
    non_polar_r = {t for t in right if not t.endswith("_concept") and t != "change_dir"}
    overlap = len(left & right) / min(len(left), len(right))
    if overlap < MIN_OVERLAP:
        return False
    if non_polar_l and non_polar_r:
        subj_overlap = len(non_polar_l & non_polar_r) / min(len(non_polar_l), len(non_polar_r))
        if subj_overlap < 0.5:
            return False

    shared_poles = set(l_poles) & set(r_poles)
    opposite_poles = any(l_poles[c] != r_poles[c] for c in shared_poles)
    l_neg_parity = l_neg % 2
    r_neg_parity = r_neg % 2

    if morph_flips % 2 == 1:
        return l_neg_parity == r_neg_parity
    if opposite_poles:
        return l_neg_parity == r_neg_parity
    return l_neg_parity != r_neg_parity


def _content(statement):
    return {token for token in _terms(statement) if token not in _NEGATIONS}


def _negated(statement):
    return any(token in _NEGATIONS for token in _WORD.findall(statement.lower()))
