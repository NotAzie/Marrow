"""Cited beliefs. Contract: contracts/research/beliefs.md"""

import re

from marrow.memory import semantic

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
