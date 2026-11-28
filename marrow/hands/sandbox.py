"""Path and operation confinement. Contract: contracts/hands/sandbox.md"""

import os
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "workspace"

# Closed allowlist: an op is permitted only because it is named here.
_OPS = (
    "read", "write", "append", "mkdir", "delete", "move", "list", "grep",
    "fetch_url", "search_papers", "fetch_paper", "extract_claims",
    "assert_belief", "contradict_belief", "run_shell", "run_test",
    "compose_file", "split_file", "diff", "journal", "ask_user", "rest",
)


def confine(path):
    # Contract signature: confine(path) -> path
    """Canonical absolute path for `path`, guaranteed inside the sandbox root."""
    if not isinstance(path, str):
        raise TypeError("path must be a string")

    root = _root()
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = root / candidate
    # resolve() follows symlinks, so a link planted inside the root cannot lead out.
    candidate = candidate.resolve()

    if candidate != root and root not in candidate.parents:
        raise PermissionError(f"path {path!r} escapes the sandbox root {root}")
    return candidate


def allow(op):
    # Contract signature: allow(op) -> bool
    """True only for ops on the explicit allowlist; never raises."""
    return isinstance(op, str) and op in _OPS


def _root():
    return Path(os.environ.get("MARROW_SANDBOX", DEFAULT_ROOT)).resolve()
