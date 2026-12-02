"""Vitals. Contract: contracts/body/health.md"""

import json
import math
import os
import sys
from pathlib import Path

try:
    import resource
except ImportError:  # non-POSIX: memory use is simply unavailable
    resource = None

DEFAULT_STORE = Path(__file__).resolve().parents[1] / "data"

METRICS = ("memory_bytes", "tick_seconds", "error_rate", "consecutive_failures", "queue_depth")

MEMORY_CAP = 2 * 1024 ** 3   # bytes
TICK_CAP = 5.0               # seconds for one tick
ERROR_RATE_CAP = 0.5         # fraction of ticks failing
FAILURE_CAP = 3              # consecutive failures
QUEUE_CAP = 50               # queued goals

# The last sample, so `degraded` judges a reading instead of guessing one.
_last = None


def sample():
    """Current metrics; anything not recorded is None, never a fabricated number."""
    metrics = {name: None for name in METRICS}
    metrics["memory_bytes"] = _memory_bytes()
    metrics.update(_recorded())

    global _last
    _last = dict(metrics)
    return dict(metrics)


def degraded():
    """True when any sampled metric is past its threshold; read-only."""
    if _last is None:
        raise RuntimeError("degraded() needs a sample first")

    return (
        _over("memory_bytes", MEMORY_CAP)
        or _over("tick_seconds", TICK_CAP)
        or _over("error_rate", ERROR_RATE_CAP)
        or _at_least("consecutive_failures", FAILURE_CAP)
        or _over("queue_depth", QUEUE_CAP)
    )


def _over(name, cap):
    value = _last[name]
    return value is not None and value > cap


def _at_least(name, cap):
    value = _last[name]
    return value is not None and value >= cap


def _memory_bytes():
    if resource is None:
        return None
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is kibibytes on Linux and bytes on macOS.
    return int(usage * 1024) if sys.platform != "darwin" else int(usage)


def _recorded():
    """Vitals written by the tick loop, if any: unknown keys are dropped."""
    path = Path(os.environ.get("MARROW_DATA", DEFAULT_STORE)) / "vitals.json"
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            record = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"vitals store {path} is corrupt: {exc}") from exc

    if not isinstance(record, dict):
        raise ValueError(f"vitals store {path} is corrupt: not an object")

    recorded = {}
    for name, value in record.items():
        if name not in METRICS:
            continue
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise ValueError(f"vitals store {path} is corrupt: {name} is not a number")
        if value is not None:
            try:
                finite = math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(f"vitals store {path} is corrupt: {name} is not finite")
        recorded[name] = value
    return recorded
