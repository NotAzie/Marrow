"""The human channel. Contract: contracts/senses/user.md"""

import json
import os
from pathlib import Path

from marrow.storage import (
    advisory_file_lock,
    atomic_write_text,
    fsync_directory,
    mkdir_durable,
)

DEFAULT_STORE = Path(__file__).resolve().parents[1] / "data"


def pending():
    """Unread human messages, oldest first, marking them read before returning."""
    path = _path("inbox.json")
    lock_path = path.parent / "checkpoints" / ".user-channel.lock"
    with advisory_file_lock(lock_path):
        if not path.is_file():
            return []

        messages = _load(path)
        unread = [message for message in messages if not message["read"]]
        if not unread:
            return []

        for message in messages:
            message["read"] = True
        atomic_write_text(path, json.dumps(messages, sort_keys=True, allow_nan=False))
        return [{"id": message["id"], "text": message["text"]} for message in unread]


def reply(text):
    """Durably queue `text` for the human and return its delivery id."""
    if not isinstance(text, str):
        raise TypeError("reply text must be a string")
    if not text.strip():
        raise ValueError("reply text must be a non-empty string")

    path = _path("outbox.jsonl")
    mkdir_durable(path.parent)
    lock_path = path.parent / "checkpoints" / ".user-channel.lock"
    with advisory_file_lock(lock_path):
        delivery_id = f"out-{_count(path) + 1}"
        record = {"id": delivery_id, "text": text}
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        fsync_directory(path.parent)
    return delivery_id


def _path(name):
    return Path(os.environ.get("MARROW_DATA", DEFAULT_STORE)) / name


def _load(path):
    try:
        with path.open("r", encoding="utf-8") as handle:
            messages = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"inbox {path} is corrupt: {exc}") from exc

    if not isinstance(messages, list):
        raise ValueError(f"inbox {path} is corrupt: not a list")
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError(f"inbox {path} is corrupt: message is not an object")
        if not isinstance(message.get("id"), str) or not message["id"]:
            raise ValueError(f"inbox {path} is corrupt: message has no id")
        if not isinstance(message.get("text"), str):
            raise ValueError(f"inbox {path} is corrupt: message {message['id']} has no text")
        if not isinstance(message.get("read"), bool):
            raise ValueError(f"inbox {path} is corrupt: message {message['id']} has no read flag")
    return messages


def _count(path):
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())
