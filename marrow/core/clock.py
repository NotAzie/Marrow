"""Monotonic clock. Contract: contracts/core/clock.md"""

import time


def now():
    """Seconds from an arbitrary, monotonic epoch."""
    return time.monotonic()


def elapsed(since):
    """Seconds since a value returned by `now()`; never negative."""
    if isinstance(since, bool) or not isinstance(since, (int, float)):
        raise TypeError("since must be a number returned by now()")
    return max(0.0, time.monotonic() - since)
