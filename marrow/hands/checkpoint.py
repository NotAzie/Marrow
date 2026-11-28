"""State checkpoints. Contract: contracts/hands/checkpoint.md"""

import hashlib
import json
import os
import re
from pathlib import Path

DEFAULT_STORE = Path(__file__).resolve().parents[1] / "data"
DEFAULT_SANDBOX = Path(__file__).resolve().parents[1] / "workspace"

_CHECKPOINT_DIR = "checkpoints"
_BLOB_DIR = "blobs"
_ID = re.compile(r"cp-[1-9][0-9]*")
_SHA = re.compile(r"[0-9a-f]{64}")
_APPEND_ONLY_LOGS = frozenset({"episodic.jsonl", "journal.jsonl", "narrative.jsonl"})

# Snapshots are bounded: a long run would otherwise grow without limit. Content
# is stored once per distinct version, so the newest snapshot is never evicted
# while its own bytes are still reachable.
MAX_CHECKPOINTS = 20


def save(state):
    """Snapshot `state`, the data root and the sandbox root; return the id."""
    directory = _checkpoint_dir()
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint_id = _next_id()
    payload = {
        "id": checkpoint_id,
        "state": _state_fields(state),
        "roots": _manifest(),
    }
    _write_atomic(_path(checkpoint_id), payload)
    _prune()
    return checkpoint_id


def restore(id):
    """The `State` recorded in checkpoint `id`; reading changes nothing on disk."""
    from marrow.core.state import State

    return State(**_load(id)["state"])


def list():
    """Checkpoint ids in creation order, oldest first."""
    return _ids()


# --- roots ------------------------------------------------------------------

def _root():
    return Path(os.environ.get("MARROW_DATA", DEFAULT_STORE))


def _sandbox_root():
    return Path(os.environ.get("MARROW_SANDBOX", DEFAULT_SANDBOX))


def _roots():
    return (("data", _root()), ("sandbox", _sandbox_root()))


# --- storage (shared with hands/rollback.py through the module) -------------

def _checkpoint_dir():
    return _root() / _CHECKPOINT_DIR


def _blob_dir():
    return _checkpoint_dir() / _BLOB_DIR


def _ids():
    directory = _checkpoint_dir()
    if not directory.is_dir():
        return []
    return sorted(
        (entry.stem for entry in directory.iterdir() if entry.suffix == ".json" and _ID.fullmatch(entry.stem)),
        key=_number,
    )


def _path(checkpoint_id):
    if not isinstance(checkpoint_id, str) or not _ID.fullmatch(checkpoint_id):
        raise KeyError(checkpoint_id)
    return _checkpoint_dir() / f"{checkpoint_id}.json"


def _number(checkpoint_id):
    return int(checkpoint_id.split("-")[1])


def _next_id():
    return f"cp-{max((_number(cid) for cid in _ids()), default=0) + 1}"


def _prune():
    """Evict the oldest snapshots beyond MAX_CHECKPOINTS, then reclaim blobs."""
    ids = _ids()
    for stale in ids[:-MAX_CHECKPOINTS]:
        _consume(stale)
    _collect_blobs()


def _state_fields(state):
    fields = ("drives", "memory_ref", "self_model", "goal_queue", "tick", "seed")
    try:
        return {name: getattr(state, name) for name in fields}
    except AttributeError as exc:
        raise ValueError(f"state is missing a required field: {exc}") from exc


def _load(checkpoint_id):
    path = _path(checkpoint_id)
    if not path.is_file():
        raise KeyError(checkpoint_id)
    try:
        with path.open("r", encoding="utf-8") as handle:
            record = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"checkpoint {checkpoint_id} is corrupt: {exc}") from exc

    if not isinstance(record, dict):
        raise ValueError(f"checkpoint {checkpoint_id} is corrupt: not an object")
    if record.get("id") != checkpoint_id:
        raise ValueError(f"checkpoint {checkpoint_id} is corrupt: id mismatch")
    if not isinstance(record.get("state"), dict) or not isinstance(record.get("roots"), dict):
        raise ValueError(f"checkpoint {checkpoint_id} is corrupt: missing state or roots")
    for root_name, files in record["roots"].items():
        if not isinstance(files, dict):
            raise ValueError(f"checkpoint {checkpoint_id} is corrupt: bad root {root_name!r}")
        for name, blob in files.items():
            if not isinstance(name, str) or not isinstance(blob, dict):
                raise ValueError(f"checkpoint {checkpoint_id} is corrupt: bad file record {name!r}")
            size = blob.get("size")
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                raise ValueError(f"checkpoint {checkpoint_id} is corrupt: bad file size for {name!r}")
            if blob.get("append_only") is True:
                if name not in _APPEND_ONLY_LOGS or set(blob) != {"append_only", "size"}:
                    raise ValueError(f"checkpoint {checkpoint_id} is corrupt: bad append-only record {name!r}")
            elif (
                "append_only" in blob
                or not isinstance(blob.get("sha256"), str)
                or not _SHA.fullmatch(blob["sha256"])
            ):
                raise ValueError(f"checkpoint {checkpoint_id} is corrupt: bad file digest for {name!r}")
    return record


def _consume(checkpoint_id):
    """Delete a checkpoint that has been rolled back to."""
    path = _path(checkpoint_id)
    if not path.is_file():
        raise KeyError(checkpoint_id)
    path.unlink()
    _fsync_dir(path.parent)


# --- content store ----------------------------------------------------------

def _walk_root(root, skip_checkpoints):
    """Yield (relative posix path, file path) for every checkpointed file."""
    if not root.is_dir():
        return
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if skip_checkpoints and relative.split("/")[0] == _CHECKPOINT_DIR:
            continue
        if path.suffix == ".tmp" or not path.is_file() or path.is_symlink():
            continue
        yield relative, path


def _blob_path(digest):
    if not isinstance(digest, str) or not _SHA.fullmatch(digest):
        raise ValueError(f"bad blob digest {digest!r}")
    return _blob_dir() / digest


def _put_blob(digest, data):
    """Store `data` under its digest, once; identical content costs nothing."""
    path = _blob_path(digest)
    if path.is_file() and path.stat().st_size == len(data):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + ".tmp")
    with staging.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(staging, path)


def _read_blob(checkpoint_id, name, blob):
    path = _blob_path(blob["sha256"])
    if not path.is_file():
        raise ValueError(f"checkpoint {checkpoint_id} is missing the blob for {name!r}")
    data = path.read_bytes()
    if len(data) != blob["size"]:
        raise ValueError(f"checkpoint {checkpoint_id} has a truncated blob for {name!r}")
    return data


def _manifest():
    """Snapshot ordinary bytes and record append-only logs by their offsets."""
    manifest = {}
    for name, path in _roots():
        files = {}
        for relative, file_path in _walk_root(path, name == "data"):
            if name == "data" and relative in _APPEND_ONLY_LOGS:
                files[relative] = {"append_only": True, "size": file_path.stat().st_size}
                continue
            data = file_path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            _put_blob(digest, data)
            files[relative] = {"sha256": digest, "size": len(data)}
        manifest[name] = files
    return manifest


def _collect_blobs():
    """Delete every blob no remaining checkpoint references.

    A corrupt checkpoint makes this a no-op: keeping an unreferenced blob costs
    disk, deleting a referenced one would cost data.
    """
    referenced = set()
    for checkpoint_id in _ids():
        try:
            record = _load(checkpoint_id)
        except ValueError:
            return
        for files in record["roots"].values():
            for blob in files.values():
                if "sha256" in blob:
                    referenced.add(blob["sha256"])

    directory = _blob_dir()
    if not directory.is_dir():
        return
    removed = False
    for entry in sorted(directory.iterdir()):
        if entry.is_file() and entry.suffix != ".tmp" and entry.name not in referenced:
            entry.unlink()
            removed = True
    if removed:
        _fsync_dir(directory)


def _revert(checkpoint_id):
    """Put the checkpointed roots back to the snapshot; returns (state, manifest)."""
    record = _load(checkpoint_id)
    recorded = record["roots"]

    for name, path in _roots():
        files = recorded.get(name, {})
        if not path.is_dir() and not files:
            continue
        _revert_root(path, files, name == "data", checkpoint_id)

    return record["state"], recorded


def _revert_root(root, files, skip_checkpoints, checkpoint_id):
    root.mkdir(parents=True, exist_ok=True)

    for relative, path in [entry for entry in _walk_root(root, skip_checkpoints)]:
        if relative not in files:
            path.unlink()

    for name, blob in sorted(files.items()):
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if blob.get("append_only") is True:
            if not target.is_file():
                if blob["size"]:
                    raise ValueError(
                        f"checkpoint {checkpoint_id} cannot restore missing append-only log {name!r}"
                    )
                target.touch()
            with target.open("r+b") as handle:
                handle.seek(0, os.SEEK_END)
                if handle.tell() < blob["size"]:
                    raise ValueError(
                        f"checkpoint {checkpoint_id} append-only log {name!r} is shorter than its snapshot"
                    )
                handle.truncate(blob["size"])
                handle.flush()
                os.fsync(handle.fileno())
            continue
        data = _read_blob(checkpoint_id, name, blob)
        staging = target.with_name(target.name + ".tmp")
        with staging.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staging, target)
    _fsync_dir(root)

    for path in sorted(root.rglob("*"), reverse=True):
        relative = path.relative_to(root)
        if path.is_dir() and not any(path.iterdir()):
            if skip_checkpoints and relative.parts[0] == _CHECKPOINT_DIR:
                continue
            path.rmdir()


# --- writes -----------------------------------------------------------------

def _write_atomic(path, payload):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = path.with_name(path.name + ".tmp")
        with staging.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staging, path)
        _fsync_dir(path.parent)
    except OSError:
        raise
    except (TypeError, ValueError) as exc:
        raise ValueError(f"state is not JSON-native: {exc}") from exc


def _fsync_dir(path):
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)
