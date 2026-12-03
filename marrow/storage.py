"""Shared atomic-write and filesystem synchronization primitives."""

import os
import stat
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
    path = Path(path)
    mkdir_durable(path.parent)
    staging = path.with_name(path.name + ".tmp")
    try:
        with staging.open("w", encoding=encoding) as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staging, path)
        fsync_directory(path.parent)
    except BaseException as write_error:
        try:
            staging.unlink(missing_ok=True)
        except OSError as cleanup_error:
            raise write_error from cleanup_error
        raise
