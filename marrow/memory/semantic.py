"""Source-cited fact store. Contract: contracts/memory/semantic.md"""

import contextlib
import hashlib
import json
import math
import os
import re
import threading
from pathlib import Path

from marrow.storage import atomic_write_text, mkdir_durable

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None

DEFAULT_STORE = Path(__file__).resolve().parents[1] / "data"

_WORD = re.compile(r"[a-z0-9]+")
_FACT_ID = re.compile(r"fact-([1-9][0-9]*)")
_FINGERPRINT_CACHE = None
_LOCAL_WRITE_LOCK = threading.RLock()


def write(fact, source):
    """Store `fact` under a non-empty `source` id and return the fact's id."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("every fact must carry a non-empty source id")
    if not isinstance(fact, dict):
        raise ValueError("fact must be a JSON-native dict")
    _require_json(fact, "fact")
    statement = fact.get("statement")
    if not isinstance(statement, str) or not statement.strip():
        raise ValueError("fact must carry a non-empty 'statement'")
    confidence = fact.get("confidence", 1.0)
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("fact confidence must be a number")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"fact confidence {confidence} outside [0.0, 1.0]")

    with _store_lock():
        records = _load()
        fact_id = _next_fact_id(records)
        records.append(
            {
                "id": fact_id,
                "statement": statement,
                "source": source,
                "confidence": float(confidence),
                "terms": sorted(set(_terms(statement))),
            }
        )
        _save(records)
    return fact_id


# Contract signature: get(fact_id) -> fact | None
def get(fact_id):
    """Return the exact stored fact by id, or None when no such id exists."""
    if not isinstance(fact_id, str) or not fact_id.strip():
        raise ValueError("fact_id must be a non-empty string")
    return next(
        (_copy(record) for record in _load() if record.get("id") == fact_id),
        None,
    )


def query(terms, k):
    """Up to `k` facts, best match first: relevance, then confidence, then id."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be an int > 0")
    if isinstance(terms, str) or not isinstance(terms, (list, tuple)):
        raise ValueError("terms must be a list of strings")
    wanted = {term.lower() for term in terms if isinstance(term, str) and term.strip()}
    if not wanted:
        return []

    scored = []
    for record in _load():
        hits = len(wanted & set(record["terms"]))
        if hits:
            scored.append((-hits, -record["confidence"], record["id"], record))
    scored.sort(key=lambda item: item[:3])
    return [_copy(record) for *_, record in scored[:k]]


def contains(statement):
    """Return whether the exact non-empty statement is already stored."""
    if not isinstance(statement, str) or not statement.strip():
        raise ValueError("statement must be a non-empty string")
    return any(record["statement"] == statement for record in _load())


# Contract signature: fingerprint() -> {count, sha256}
def fingerprint():
    """Return a stable, detached signature of the complete sourced-fact store."""
    global _FINGERPRINT_CACHE
    path = _store_path()
    for _ in range(2):
        before = _store_signature(path)
        if _FINGERPRINT_CACHE is not None and _FINGERPRINT_CACHE[0] == before:
            return dict(_FINGERPRINT_CACHE[1])
        records = _load()
        canonical = json.dumps(records, sort_keys=True, allow_nan=False, separators=(",", ":"))
        summary = {
            "count": len(records),
            "sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        }
        after = _store_signature(path)
        if before == after:
            _FINGERPRINT_CACHE = (after, summary)
            return dict(summary)
    raise RuntimeError("semantic store changed repeatedly while computing its fingerprint")


# Contract signature: _store_signature(path) -> tuple
def _store_signature(path):
    """Identify the atomically replaced fact file without reading its contents."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return str(path.resolve()), None
    return str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size


def prune(threshold):
    """Remove facts below `threshold`; returns (ids removed, count)."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("threshold must be a number")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold {threshold} outside [0.0, 1.0]")

    with _store_lock():
        records = _load()
        kept = [record for record in records if record["confidence"] >= threshold]
        removed = [record["id"] for record in records if record["confidence"] < threshold]
        _save(kept)
    return removed, len(removed)


def _store_path():
    root = Path(os.environ.get("MARROW_DATA", DEFAULT_STORE))
    return root / "semantic.json"


@contextlib.contextmanager
def _store_lock():
    with _LOCAL_WRITE_LOCK:
        if _fcntl is None:
            yield
            return
        lock_dir = _store_path().parent / "checkpoints"
        mkdir_durable(lock_dir)
        with (lock_dir / ".semantic-store.lock").open("a+", encoding="utf-8") as handle:
            _fcntl.flock(handle.fileno(), _fcntl.LOCK_EX)
            try:
                yield
            finally:
                _fcntl.flock(handle.fileno(), _fcntl.LOCK_UN)


def _next_fact_id(records):
    numbers = []
    seen = set()
    for record in records:
        candidate = record.get("id") if isinstance(record, dict) else None
        match = _FACT_ID.fullmatch(candidate) if isinstance(candidate, str) else None
        if match is None:
            continue
        fact_id = match.group()
        if fact_id in seen:
            raise ValueError(f"corrupt semantic store: duplicate fact id {fact_id!r}")
        seen.add(fact_id)
        numbers.append(int(match.group(1)))
    return f"fact-{max(numbers, default=0) + 1}"


def _load():
    path = _store_path()
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        try:
            records = json.load(handle)
        except ValueError as exc:
            raise ValueError(f"corrupt semantic store: {exc}") from exc
    if not isinstance(records, list):
        raise ValueError("corrupt semantic store: expected a list of facts")
    return records


def _save(records):
    path = _store_path()
    atomic_write_text(
        path,
        json.dumps(records, sort_keys=True, allow_nan=False, indent=2),
    )


def _terms(statement):
    return _WORD.findall(statement.lower())


def _copy(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _require_json(value, path):
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} is not a finite JSON number")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _require_json(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(
                    f"{path} has a non-string key {key!r}; JSON would coerce it"
                )
            _require_json(item, f"{path}.{key}")
        return
    raise ValueError(f"{path} is {type(value).__name__}, not a JSON-native value")
