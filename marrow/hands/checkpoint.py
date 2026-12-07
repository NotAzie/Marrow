"""State checkpoints. Contract: contracts/hands/checkpoint.md"""

import contextlib
import hashlib
import json
import os
import re
import threading
from pathlib import Path

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None

from marrow.storage import atomic_write_bytes as _atomic_write_bytes
from marrow.storage import atomic_write_text as _atomic_write_text
from marrow.storage import fsync_directory as _fsync_dir
from marrow.storage import mkdir_durable

DEFAULT_STORE = Path(__file__).resolve().parents[1] / "data"
DEFAULT_SANDBOX = Path(__file__).resolve().parents[1] / "workspace"

_CHECKPOINT_DIR = "checkpoints"
_BLOB_DIR = "blobs"
_PROTECTED_FILE = "protected.json"
_LOCK_FILE = ".checkpoint.lock"
_ID = re.compile(r"cp-[1-9][0-9]*")
_SHA = re.compile(r"[0-9a-f]{64}")
_APPEND_ONLY_LOGS = frozenset({"episodic.jsonl", "journal.jsonl", "narrative.jsonl"})
_SQLITE_SIDECARS = ("-wal", "-shm", "-journal")

# Snapshots are bounded: a long run would otherwise grow without limit. Content
# is stored once per distinct version, so the newest snapshot is never evicted
# while its own bytes are still reachable.
MAX_CHECKPOINTS = 20
_BLOB_REF_ROOT = None
_BLOB_REF_COUNTS = {}
_CHECKPOINT_BLOBS = {}
_STAT_CACHE = {}
_STAT_CACHE_ENABLED = True
_LOCK_STATE = threading.local()


@contextlib.contextmanager
def _locked():
    """Acquire a re-entrant advisory POSIX lock on the checkpoint directory."""
    depth = getattr(_LOCK_STATE, "depth", 0)
    if depth > 0 or _fcntl is None:
        _LOCK_STATE.depth = depth + 1
        try:
            yield
        finally:
            _LOCK_STATE.depth = depth
        return
    directory = _checkpoint_dir()
    mkdir_durable(directory)
    lock_path = directory / _LOCK_FILE
    _LOCK_STATE.depth = 1
    try:
        with lock_path.open("a+", encoding="utf-8") as handle:
            _fcntl.flock(handle.fileno(), _fcntl.LOCK_EX)
            try:
                yield
            finally:
                _fcntl.flock(handle.fileno(), _fcntl.LOCK_UN)
    finally:
        _LOCK_STATE.depth = 0


def save(state):
    """Snapshot `state`, the data root and the sandbox root; return the id."""
    with _locked():
        cache_ready = _ensure_blob_refs()
        directory = _checkpoint_dir()
        mkdir_durable(directory)
        checkpoint_id = _next_id()
        roots = _manifest()
        payload = {
            "id": checkpoint_id,
            "state": _state_fields(state),
            "roots": roots,
        }
        try:
            _write_atomic(_path(checkpoint_id), payload)
        except BaseException:
            _collect_blobs()
            raise
        if cache_ready:
            _remember_checkpoint(checkpoint_id, roots)
        _prune()
        return checkpoint_id


def restore(id):
    """The `State` recorded in checkpoint `id`; reading changes nothing on disk."""
    from marrow.core.state import State

    return State(**_load(id)["state"])


def list():
    """Checkpoint ids in creation order, oldest first."""
    return _ids()


def protect(checkpoint_id):
    """Keep one checkpoint beyond normal retention as an active recovery point."""
    if checkpoint_id not in _ids():
        raise KeyError(checkpoint_id)
    current = protected()
    if current is not None and current != checkpoint_id:
        raise RuntimeError(f"checkpoint {current} is already protected")
    _write_atomic(_protected_path(), {"id": checkpoint_id})


def protected():
    """Return the active protected checkpoint id, or None."""
    path = _protected_path()
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"protected checkpoint marker is corrupt: {exc}") from exc
    checkpoint_id = record.get("id") if isinstance(record, dict) else None
    if (
        not isinstance(record, dict)
        or set(record) != {"id"}
        or not isinstance(checkpoint_id, str)
        or not _ID.fullmatch(checkpoint_id)
        or checkpoint_id not in _ids()
    ):
        raise ValueError("protected checkpoint marker does not reference a retained checkpoint")
    return checkpoint_id


def unprotect(checkpoint_id):
    """Release a protected checkpoint after the active transition is durable."""
    active = protected()
    if active is None:
        raise ValueError("no checkpoint is protected")
    if active != checkpoint_id:
        raise ValueError(f"checkpoint {checkpoint_id} is not the protected checkpoint")
    path = _protected_path()
    path.unlink()
    _fsync_dir(path.parent)
    _prune()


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


def _protected_path():
    return _checkpoint_dir() / _PROTECTED_FILE


def _number(checkpoint_id):
    return int(checkpoint_id.split("-")[1])


def _next_id():
    return f"cp-{max((_number(cid) for cid in _ids()), default=0) + 1}"


def _prune():
    """Evict the oldest snapshots beyond MAX_CHECKPOINTS, then reclaim blobs."""
    ids = _ids()
    protected_id = protected()
    stale_ids = [
        checkpoint_id
        for checkpoint_id in ids[:-MAX_CHECKPOINTS]
        if checkpoint_id != protected_id
    ]
    if not stale_ids:
        return
    if not _ensure_blob_refs():
        for stale in stale_ids:
            _consume(stale)
        _collect_blobs()
        return
    for stale in stale_ids:
        _consume(stale)
        for digest in _CHECKPOINT_BLOBS.pop(stale, ()):
            remaining = _BLOB_REF_COUNTS[digest] - 1
            if remaining:
                _BLOB_REF_COUNTS[digest] = remaining
            else:
                _BLOB_REF_COUNTS.pop(digest)
                _blob_path(digest).unlink(missing_ok=True)
    if _blob_dir().is_dir():
        _fsync_dir(_blob_dir())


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
    protected_id = protected()
    if protected_id == checkpoint_id:
        protected_path = _protected_path()
        protected_path.unlink()
        _fsync_dir(protected_path.parent)
    path.unlink()
    _fsync_dir(path.parent)


# --- content store ----------------------------------------------------------

def _walk_root(root, skip_checkpoints):
    """Yield (relative posix path, file path) for every checkpointed file."""
    if not root.is_dir():
        return
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        top = relative.split("/")[0]
        if skip_checkpoints and (
            top == _CHECKPOINT_DIR
            or top == "db_checkpoints"
            or relative.endswith(_SQLITE_SIDECARS)
        ):
            continue
        if not path.is_file() or path.is_symlink():
            continue
        yield relative, path


def _scandir_files(root, skip_checkpoints):
    """Fast `os.scandir` walk yielding `(relative_posix, path_str, stat_result)` sorted cleanly."""
    if not root.is_dir():
        return []
    out = []
    root_str = os.fspath(root)
    stack = [("", root_str)]
    while stack:
        rel_dir, cur_dir = stack.pop()
        with os.scandir(cur_dir) as it:
            entries = sorted(it, key=lambda e: e.name)
        for entry in entries:
            rel = f"{rel_dir}/{entry.name}" if rel_dir else entry.name
            top = rel.split("/", 1)[0]
            if skip_checkpoints and (top == _CHECKPOINT_DIR or top == "db_checkpoints" or rel.endswith(_SQLITE_SIDECARS)):
                continue
            if entry.is_symlink():
                continue
            if entry.is_dir(follow_symlinks=False):
                stack.append((rel, entry.path))
            elif entry.is_file(follow_symlinks=False):
                out.append((rel, entry.path, entry.stat(follow_symlinks=False)))
    out.sort(key=lambda item: item[0])
    return out


def _blob_path(digest):
    if not isinstance(digest, str) or not _SHA.fullmatch(digest):
        raise ValueError(f"bad blob digest {digest!r}")
    return _blob_dir() / digest


def _put_blob(digest, data):
    """Store `data` under its digest, once; identical content costs nothing."""
    path = _blob_path(digest)
    if path.is_file() and not path.is_symlink():
        existing = path.read_bytes()
        if (
            len(existing) == len(data)
            and hashlib.sha256(existing).hexdigest() == digest
        ):
            return
    _atomic_write_bytes(path, data)


def _read_blob(checkpoint_id, name, blob):
    path = _blob_path(blob["sha256"])
    if not path.is_file():
        raise ValueError(f"checkpoint {checkpoint_id} is missing the blob for {name!r}")
    data = path.read_bytes()
    if len(data) != blob["size"]:
        raise ValueError(f"checkpoint {checkpoint_id} has a truncated blob for {name!r}")
    if hashlib.sha256(data).hexdigest() != blob["sha256"]:
        raise ValueError(f"checkpoint {checkpoint_id} has a corrupt blob for {name!r}")
    return data


def _manifest():
    """Snapshot ordinary bytes (with scandir + hoisted root key + inode/mtime/size cache) and append-only logs."""
    manifest = {}
    root_key = _ref_root_key()
    for name, path in _roots():
        files = {}
        for relative, file_path_str, st in _scandir_files(path, name == "data"):
            if name == "data" and relative in _APPEND_ONLY_LOGS:
                files[relative] = {"append_only": True, "size": st.st_size}
                continue
            cache_key = (file_path_str, root_key)
            cached = _STAT_CACHE.get(cache_key) if _STAT_CACHE_ENABLED else None
            if (
                cached is not None
                and cached[0] == st.st_ino
                and cached[1] == st.st_mtime_ns
                and cached[2] == st.st_size
                and (_BLOB_REF_COUNTS.get(cached[3], 0) > 0 or _blob_path(cached[3]).is_file())
            ):
                files[relative] = {"sha256": cached[3], "size": st.st_size}
                continue
            data = Path(file_path_str).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            _put_blob(digest, data)
            if _STAT_CACHE_ENABLED:
                _STAT_CACHE[cache_key] = (st.st_ino, st.st_mtime_ns, len(data), digest)
            files[relative] = {"sha256": digest, "size": len(data)}
        manifest[name] = files
    return manifest


def _collect_blobs():
    """Delete every blob no remaining checkpoint references.

    A corrupt checkpoint makes this a no-op: keeping an unreferenced blob costs
    disk, deleting a referenced one would cost data.
    """
    global _BLOB_REF_ROOT, _BLOB_REF_COUNTS, _CHECKPOINT_BLOBS
    referenced = set()
    checkpoint_blobs = {}
    for checkpoint_id in _ids():
        try:
            record = _load(checkpoint_id)
        except ValueError:
            return
        checkpoint_blobs[checkpoint_id] = []
        for files in record["roots"].values():
            for blob in files.values():
                if "sha256" in blob:
                    referenced.add(blob["sha256"])
                    checkpoint_blobs[checkpoint_id].append(blob["sha256"])

    directory = _blob_dir()
    if not directory.is_dir():
        _BLOB_REF_ROOT = _ref_root_key()
        _BLOB_REF_COUNTS = {}
        _CHECKPOINT_BLOBS = checkpoint_blobs
        return
    _delete_unreferenced_blobs(directory, referenced)
    _BLOB_REF_ROOT = _ref_root_key()
    _CHECKPOINT_BLOBS = checkpoint_blobs
    _BLOB_REF_COUNTS = {}
    for digests in checkpoint_blobs.values():
        for digest in digests:
            _BLOB_REF_COUNTS[digest] = _BLOB_REF_COUNTS.get(digest, 0) + 1


def _ref_root_key():
    return tuple(str(root.resolve()) for _, root in _roots())


def _delete_unreferenced_blobs(directory, referenced):
    if not directory.is_dir():
        return
    removed = False
    for entry in sorted(directory.iterdir()):
        if entry.is_file() and entry.name not in referenced:
            entry.unlink()
            removed = True
    if removed:
        _fsync_dir(directory)


def _cleanup_orphan_staging():
    for directory in (_checkpoint_dir(), _blob_dir()):
        if not directory.is_dir():
            continue
        removed = False
        for entry in directory.iterdir():
            if entry.suffix == ".tmp" and (entry.is_file() or entry.is_symlink()):
                entry.unlink()
                removed = True
        if removed:
            _fsync_dir(directory)


def _ensure_blob_refs():
    """Build a reference index once for the current roots; false on corruption."""
    global _BLOB_REF_ROOT, _BLOB_REF_COUNTS, _CHECKPOINT_BLOBS
    key = _ref_root_key()
    if _BLOB_REF_ROOT == key:
        return True
    _cleanup_orphan_staging()
    counts = {}
    checkpoints = {}
    for checkpoint_id in _ids():
        try:
            record = _load(checkpoint_id)
        except ValueError:
            return False
        digests = []
        for files in record["roots"].values():
            digests.extend(blob["sha256"] for blob in files.values() if "sha256" in blob)
        checkpoints[checkpoint_id] = digests
        for digest in digests:
            counts[digest] = counts.get(digest, 0) + 1
    _BLOB_REF_ROOT = key
    _BLOB_REF_COUNTS = counts
    _CHECKPOINT_BLOBS = checkpoints
    _delete_unreferenced_blobs(_blob_dir(), set(counts))
    return True


def _remember_checkpoint(checkpoint_id, roots):
    digests = [blob["sha256"] for files in roots.values()
               for blob in files.values() if "sha256" in blob]
    _CHECKPOINT_BLOBS[checkpoint_id] = digests
    for digest in digests:
        _BLOB_REF_COUNTS[digest] = _BLOB_REF_COUNTS.get(digest, 0) + 1


def _revert(checkpoint_id):
    """Put the checkpointed roots back to the snapshot; returns (state, manifest)."""
    with _locked():
        record = _load(checkpoint_id)
        recorded = record["roots"]

        for name, path in _roots():
            files = recorded.get(name, {})
            if not path.is_dir() and not files:
                continue
            _revert_root(path, files, name == "data", checkpoint_id)

        _STAT_CACHE.clear()
        return record["state"], recorded


def _revert_root(root, files, skip_checkpoints, checkpoint_id):
    mkdir_durable(root)

    changed_directories = set()
    for relative, path_str, _ in _scandir_files(root, skip_checkpoints):
        if relative not in files:
            p = Path(path_str)
            p.unlink()
            changed_directories.add(p.parent)
    for directory in sorted(changed_directories, key=os.fspath):
        _fsync_dir(directory)

    for name, blob in sorted(files.items()):
        target = root / name
        if not target.parent.is_dir():
            mkdir_durable(target.parent)
        if blob.get("append_only") is True:
            if not target.is_file():
                if blob["size"]:
                    raise ValueError(
                        f"checkpoint {checkpoint_id} cannot restore missing append-only log {name!r}"
                    )
                target.touch()
                _fsync_dir(target.parent)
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
        if target.is_file() and not target.is_symlink() and target.stat().st_size == len(data):
            if target.read_bytes() == data:
                continue
        _atomic_write_bytes(target, data)

    if changed_directories:
        for path in sorted(root.rglob("*"), reverse=True):
            relative = path.relative_to(root)
            if path.is_dir() and not any(path.iterdir()):
                if skip_checkpoints and relative.parts[0] == _CHECKPOINT_DIR:
                    continue
                path.rmdir()
                _fsync_dir(path.parent)


# --- writes -----------------------------------------------------------------

def _write_atomic(path, payload):
    try:
        _atomic_write_text(
            path,
            json.dumps(payload, sort_keys=True, allow_nan=False),
        )
    except OSError:
        raise
    except (TypeError, ValueError) as exc:
        raise ValueError(f"state is not JSON-native: {exc}") from exc
