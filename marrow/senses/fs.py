"""Read-only sandboxed filesystem. Contract: contracts/senses/fs.md"""

from marrow.hands import sandbox


def list(p):
    """Sorted `{"name", "type"}` entries of the confined directory."""
    root = sandbox.confine(p)
    return [{"name": path.name, "type": _kind(path)} for path in sorted(root.iterdir(), key=lambda item: item.name)]


def read(p):
    """Text of the confined file; bytes are decoded once, so a failure yields no text."""
    path = sandbox.confine(p)
    with path.open("rb") as handle:
        data = handle.read()
    return data.decode("utf-8")


def stat(p):
    """Size, mtime and type of the confined path."""
    path = sandbox.confine(p)
    info = path.stat()
    return {"size": info.st_size, "mtime": info.st_mtime, "type": _kind(path)}


def _kind(path):
    if path.is_symlink() and not path.exists():
        return "other"
    if path.is_dir():
        return "dir"
    if path.is_file():
        return "file"
    return "other"
