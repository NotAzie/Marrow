"""Rebuildable term index. Contract: contracts/memory/index.md"""

import hashlib
import json
import re

_WORD = re.compile(r"[a-z0-9]+")

# Derived cache only: never persisted, never authoritative.
_index = None


def build(entries):
    """Index `entries` by term and return the index (also kept for `lookup`).

    The index is built in full before it replaces the previous one, so a
    half-read iterable leaves the old index untouched.
    """
    terms = {}
    ids = []
    try:
        iterator = iter(entries)
    except TypeError as exc:
        raise ValueError("entries must be an iterable of episodic entries") from exc

    try:
        for entry in iterator:
            entry_id, text = _describe(entry)
            ids.append(entry_id)
            for term in sorted(set(_terms(text))):
                terms.setdefault(term, []).append(entry_id)
    except OSError:
        raise
    except Exception as exc:
        raise ValueError(f"entries could not be read to completion: {exc}") from exc

    index = {
        "terms": {term: sorted(set(hits)) for term, hits in terms.items()},
        "ids": sorted(set(ids)),
    }
    global _index
    _index = index
    return index


def lookup(terms):
    """Entry ids matching any term, best match first; requires a prior build."""
    if _index is None:
        raise RuntimeError("index has not been built; call build(episodic.tail(...))")
    wanted = set(_wanted(terms))
    if not wanted:
        return []

    hits = {}
    for term in wanted:
        for entry_id in _index["terms"].get(term, ()):
            hits[entry_id] = hits.get(entry_id, 0) + 1
    return [entry_id for entry_id, _ in sorted(hits.items(), key=lambda kv: (-kv[1], kv[0]))]


def _describe(entry):
    if not isinstance(entry, dict):
        raise ValueError(f"entry must be a dict, got {type(entry).__name__}")
    entry_id = entry.get("id")
    if not isinstance(entry_id, str) or not entry_id:
        entry_id = _content_id(entry)
    return entry_id, _text(entry)


def _content_id(entry):
    """Stable id for an entry that carries none: same content, same id."""
    payload = json.dumps(entry, sort_keys=True, allow_nan=False).encode("utf-8")
    return "entry-" + hashlib.blake2b(payload, digest_size=8).hexdigest()


def _text(entry):
    return json.dumps(entry, sort_keys=True, allow_nan=False, default=str)


def _terms(text):
    return _WORD.findall(text.lower())


def _wanted(terms):
    if isinstance(terms, str) or not isinstance(terms, (list, tuple)):
        raise ValueError("terms must be a list of strings")
    words = []
    for term in terms:
        if isinstance(term, str):
            words.extend(_terms(term))
    return words
