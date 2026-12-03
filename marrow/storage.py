"""Shared atomic-write and filesystem synchronization primitives."""

import os
import stat
import tempfile
from pathlib import Path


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
