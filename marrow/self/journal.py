"""One journal entry per wake cycle. Contract: contracts/self/journal.md"""

import json
import math
import os
from pathlib import Path

from marrow.storage import advisory_file_lock, fsync_directory, mkdir_durable

DEFAULT_STORE = Path(__file__).resolve().parents[1] / "data"

REQUIRED_FIELDS = ("tick", "summary")


def write(entry):
    """Store this wake cycle's entry and return its id; one entry per cycle."""
    _check_entry(entry)
    tick = entry["tick"]
    path = _store_path()
    mkdir_durable(path.parent)
    lock_path = path.parent / "checkpoints" / ".journal-store.lock"
    with advisory_file_lock(lock_path):
        # Ticks increase strictly, so comparing only the final record proves
        # uniqueness and order without rescanning the organism's full history.
        previous = _last_record(path)
        if previous is not None and tick <= previous["entry"]["tick"]:
            raise ValueError(
                f"wake cycle {tick} must follow tick {previous['entry']['tick']}"
            )

        entry_id = f"jrn-{tick}"
        record = {"id": entry_id, "entry": _copy(entry)}
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        fsync_directory(path.parent)
    return entry_id


def _store_path():
    root = Path(os.environ.get("MARROW_DATA", DEFAULT_STORE))
    return root / "journal.jsonl"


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
                raise ValueError(f"corrupt journal record on line {line_no}: {exc}") from exc
    return records


def _last_record(path):
    if not path.is_file():
        return None
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        position = handle.tell()
        data = b""
        while position:
            size = min(4096, position)
            position -= size
            handle.seek(position)
            data = handle.read(size) + data
            lines = [line for line in data.splitlines() if line.strip()]
            if len(lines) >= 1 and (position == 0 or b"\n" in data):
                break
    if not data.strip():
        return None
    try:
        return json.loads(data.splitlines()[-1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"corrupt final journal record: {exc}") from exc


def _copy(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _check_entry(entry):
    if not isinstance(entry, dict):
        raise ValueError("entry must be a JSON-native dict")
    _require_json(entry, "entry")
    for field in REQUIRED_FIELDS:
        if field not in entry:
            raise ValueError(f"entry is missing {field!r}")
    tick = entry["tick"]
    if isinstance(tick, bool) or not isinstance(tick, int) or tick < 0:
        raise ValueError("entry['tick'] must be an int >= 0")
    summary = entry["summary"]
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("entry['summary'] must be a non-empty string")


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
