"""Runtime settings. Contract: contracts/config.md"""

import os
from pathlib import Path

DEFAULT_DATA_ROOT = Path(__file__).resolve().parent / "data"
DEFAULT_SANDBOX_ROOT = Path(__file__).resolve().parent / "workspace"

DEFAULT_SEED = 7
DEFAULT_TICKS = 10

# The drives the organism wakes with, before any goal has been acted on.
DEFAULT_DRIVES = {"curiosity": 0.6, "safety": 0.9, "energy": 0.4}

_KEYS = ("data_root", "sandbox_root", "seed", "ticks")


def settings(env=None):
    """Resolve the runtime settings from `env` (default: the process environment)."""
    environ = os.environ if env is None else env
    if not hasattr(environ, "get"):
        raise ValueError("env must be a mapping")

    resolved = {
        "data_root": _path(environ, "MARROW_DATA", DEFAULT_DATA_ROOT),
        "sandbox_root": _path(environ, "MARROW_SANDBOX", DEFAULT_SANDBOX_ROOT),
        "seed": _int(environ, "MARROW_SEED", DEFAULT_SEED),
        "ticks": _int(environ, "MARROW_TICKS", DEFAULT_TICKS),
    }
    if resolved["ticks"] < 0:
        raise ValueError(f"MARROW_TICKS = {resolved['ticks']} must be >= 0")
    return resolved


def _path(environ, name, default):
    value = environ.get(name)
    if value is None:
        return str(default)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty path")
    return value


def _int(environ, name, default):
    value = environ.get(name)
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc
