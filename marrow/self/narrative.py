"""First-person history. Contract: contracts/self/narrative.md"""

import json
import math
import os
from pathlib import Path

from marrow.storage import advisory_file_lock, fsync_directory, mkdir_durable

DEFAULT_STORE = Path(__file__).resolve().parents[1] / "data"

RECENT_LIMIT = 20

REQUIRED_FIELDS = ("t", "kind", "text")


def append(event):
    """Add one first-person event for good; returns its id."""
    _check_event(event)

    path = _store_path()
    mkdir_durable(path.parent)
    lock_path = path.parent / "checkpoints" / ".narrative-store.lock"
    with advisory_file_lock(lock_path):
        previous = _tail_records(1)
        number = int(previous[-1]["id"].split("-")[1]) + 1 if previous else 1
        entry_id = f"nar-{number}"
        record = {"id": entry_id, "entry": _copy(event)}
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        fsync_directory(path.parent)
    return entry_id


def read_recent():
    """The last `RECENT_LIMIT` events, oldest first, as fresh copies."""
    return [_public(record) for record in _tail_records(RECENT_LIMIT)]


def _store_path():
    root = Path(os.environ.get("MARROW_DATA", DEFAULT_STORE))
    return root / "narrative.jsonl"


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
                raise ValueError(f"corrupt narrative record on line {line_no}: {exc}") from exc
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
                lines = lines[1:]
            lines = [line for line in lines if line.strip()]
            if len(lines) >= n:
                break
    records = []
    for offset, line in enumerate(lines[-n:], start=1):
        try:
            records.append(json.loads(line))
        except ValueError as exc:
            raise ValueError(f"corrupt final narrative record {offset}: {exc}") from exc
    return records


def _copy(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _public(record):
    """A copy of the stored event with the store id merged in (store id wins)."""
    entry = _copy(record["entry"])
    entry["id"] = record["id"]
    return entry


def _check_event(event):
    if not isinstance(event, dict):
        raise ValueError("event must be a JSON-native dict")
    _require_json(event, "event")
    for field in REQUIRED_FIELDS:
        if field not in event:
            raise ValueError(f"event is missing {field!r}")
    t = event["t"]
    if isinstance(t, bool) or not isinstance(t, (int, float)):
        raise ValueError("event['t'] must be a number")
    kind = event["kind"]
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError("event['kind'] must be a non-empty string")
    text = event["text"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("event['text'] must be a non-empty string")
    # The invariant is that history is in the organism's own voice, so a
    # third-person record is refused rather than rewritten: this module never
    # edits what it is given.
    if text[0] != "I" or (len(text) > 1 and text[1].isalpha()):
        raise ValueError(f"narrative text must be first person, got {text!r}")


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
