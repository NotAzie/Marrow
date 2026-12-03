"""Filesystem synchronization primitives used by durable state writes."""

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
