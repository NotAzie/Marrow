"""Spend and remaining budget. Contract: contracts/body/budget.md"""

import json
import os
from pathlib import Path

DEFAULT_STORE = Path(__file__).resolve().parents[1] / "data"

# Size of a fresh budget when none has been recorded; MARROW_BUDGET overrides it.
DEFAULT_UNITS = 100


def spend(n):
    """Charge `n` units and return the balance; fails once the budget is gone."""
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("n must be an int")
    if n < 0:
        raise ValueError("n must be >= 0")

    balance = remaining()
    if n == 0:
        return balance
    if n > balance:
        _store(0)
        from marrow.body import watchdog

        watchdog.trip("budget")
        raise RuntimeError(f"budget exhausted: asked for {n}, had {balance}")
    _store(balance - n)
    return balance - n


def remaining():
    """The current balance, never below zero."""
    path = _path()
    if not path.is_file():
        return _initial()
    try:
        with path.open("r", encoding="utf-8") as handle:
            record = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"budget store {path} is corrupt: {exc}") from exc

    units = record.get("units") if isinstance(record, dict) else None
    if isinstance(units, bool) or not isinstance(units, int) or units < 0:
        raise ValueError(f"budget store {path} is corrupt: units must be an int >= 0")
    return units


def replenish():
    """Restore the configured budget only while a rollback checkpoint exists."""
    from marrow.hands import checkpoint

    if not checkpoint.list():
        raise RuntimeError("budget replenishment requires a checkpointed rest")
    units = _initial()
    _store(units)
    return units


def _initial():
    raw = os.environ.get("MARROW_BUDGET")
    if raw is None:
        return DEFAULT_UNITS
    try:
        units = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"MARROW_BUDGET must be an int, got {raw!r}") from exc
    if units < 0:
        raise ValueError(f"MARROW_BUDGET must be >= 0, got {units}")
    return units


def _path():
    return Path(os.environ.get("MARROW_DATA", DEFAULT_STORE)) / "budget.json"


def _store(units):
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + ".tmp")
    with staging.open("w", encoding="utf-8") as handle:
        json.dump({"units": units}, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(staging, path)
