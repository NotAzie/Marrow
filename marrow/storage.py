"""Shared atomic-write and filesystem synchronization primitives."""

import contextlib
import os
import stat
import tempfile
import threading
from pathlib import Path

_FILE_LOCKS = {}
_FILE_LOCKS_GUARD = threading.Lock()


def fsync_directory(path):
    """Synchronize a directory entry set, propagating unsupported/error cases."""
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        if not stat.S_ISDIR(os.fstat(fd).st_mode):
            raise NotADirectoryError(os.fspath(path))
        os.fsync(fd)
    finally:
        os.close(fd)


def mkdir_durable(path):
    """Create missing directories and synchronize each new parent entry."""
    path = Path(path)
    if path.is_dir():
        return
    parent = path.parent
    if parent != path:
        mkdir_durable(parent)
    try:
        path.mkdir()
    except FileExistsError:
        if not path.is_dir():
            raise
    fsync_directory(parent)


@contextlib.contextmanager
def advisory_file_lock(path):
    """Serialize a critical section across threads and local OS processes."""
    path = Path(path)
    key = str(path.resolve())
    with _FILE_LOCKS_GUARD:
        local_lock = _FILE_LOCKS.setdefault(key, threading.RLock())

    with local_lock:
        mkdir_durable(path.parent)
        with path.open("a+b") as handle:
            if os.name == "nt":
                import msvcrt

                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"\0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def atomic_write_text(path, text, encoding="utf-8"):
    """Replace a text file after syncing its contents and parent directory."""
    _atomic_write(path, text, "w", encoding)


def atomic_write_bytes(path, data):
    """Replace a binary file after syncing its contents and parent directory."""
    _atomic_write(path, data, "wb")


def _atomic_write(path, data, mode, encoding=None):
    path = Path(path)
    mkdir_durable(path.parent)
    try:
        target_stat = path.lstat()
    except FileNotFoundError:
        target_mode = None
    else:
        target_mode = (
            stat.S_IMODE(target_stat.st_mode) & 0o777
            if stat.S_ISREG(target_stat.st_mode)
            else None
        )

    staging = None
    try:
        options = {
            "mode": mode,
            "prefix": ".marrow-",
            "suffix": ".tmp",
            "dir": path.parent,
            "delete": False,
        }
        if encoding is not None:
            options["encoding"] = encoding
        with tempfile.NamedTemporaryFile(**options) as handle:
            staging = Path(handle.name)
            if target_mode is not None:
                os.fchmod(handle.fileno(), target_mode)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staging, path)
        fsync_directory(path.parent)
    except BaseException as write_error:
        if staging is not None:
            try:
                staging.unlink(missing_ok=True)
            except OSError as cleanup_error:
                raise write_error from cleanup_error
        raise
