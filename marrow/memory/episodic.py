"""Append-only event log. Contract: contracts/memory/episodic.md"""

import json
import math
import os
from pathlib import Path

from marrow.storage import advisory_file_lock, fsync_directory, mkdir_durable

DEFAULT_STORE = Path(__file__).resolve().parents[1] / "data"

REQUIRED_FIELDS = ("t", "kind", "body")


def append(entry):
    """Store `entry` and return its id. Writes nothing the log can later edit."""
    _check_entry(entry)
    path = _store_path()
    mkdir_durable(path.parent)
    lock_path = path.parent / "checkpoints" / ".episodic-store.lock"
    with advisory_file_lock(lock_path):
        previous = _tail_records(1)
        number = int(previous[-1]["id"].split("-")[1]) + 1 if previous else 1
        record_id = f"ep-{number}"
        record = {"id": record_id, "entry": _copy(entry)}
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        fsync_directory(path.parent)
    return record_id


def tail(n):
    """The last `n` entries, oldest first, as fresh copies."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("n must be an int >= 0")
    return [_public(record) for record in _tail_records(n)]


def range(t0, t1):
    """Entries with t0 <= t <= t1, oldest first, as fresh copies."""
    for name, bound in (("t0", t0), ("t1", t1)):
        if isinstance(bound, bool) or not isinstance(bound, (int, float)):
            raise ValueError(f"{name} must be a number")
    if t1 < t0:
        raise ValueError(f"empty interval: t1 ({t1}) < t0 ({t0})")
    return [
        _public(record)
        for record in _read_all()
        if t0 <= record["entry"]["t"] <= t1
    ]


def _store_path():
    root = Path(os.environ.get("MARROW_DATA", DEFAULT_STORE))
    return root / "episodic.jsonl"


def _read_all():
    path = _store_path()
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except ValueError as exc:
                raise ValueError(
                    f"corrupt episodic record on line {line_no}: {exc}"
                ) from exc
    return records


def _tail_records(n):
    """Read only the final `n` JSONL records, seeking backward from EOF."""
    path = _store_path()
    if n == 0 or not path.is_file():
        return []
    position = path.stat().st_size
    data = b""
    lines = []
    with path.open("rb") as handle:
        while position:
            size = min(8192, position)
            position -= size
            handle.seek(position)
            data = handle.read(size) + data
            lines = data.splitlines()
            if position and lines:
                lines = lines[1:]  # the first line may start before this chunk
            lines = [line for line in lines if line.strip()]
            if len(lines) >= n:
                break
    selected = lines[-n:]
    records = []
    for offset, line in enumerate(selected, start=1):
        try:
            records.append(json.loads(line))
        except ValueError as exc:
            raise ValueError(f"corrupt final episodic record {offset}: {exc}") from exc
    return records


def _copy(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _public(record):
    """A copy of the stored entry with the store id merged in (store id wins)."""
    entry = _copy(record["entry"])
    entry["id"] = record["id"]
    return entry


def _check_entry(entry):
    if not isinstance(entry, dict):
        raise ValueError("entry must be a JSON-native dict")
    _require_json(entry, "entry")
    for field in REQUIRED_FIELDS:
        if field not in entry:
            raise ValueError(f"entry is missing {field!r}")
    if isinstance(entry["t"], bool) or not isinstance(entry["t"], (int, float)):
        raise ValueError("entry['t'] must be a number")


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
