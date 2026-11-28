"""Stops the organism when it goes wrong. Contract: contracts/body/watchdog.md"""

# The four conditions that stop a tick. All of them share one stop path.
REASONS = ("budget", "tick_timeout", "repeated_action", "drift")

_armed = None    # the open watch, or None
_stop = None     # the stop record currently in force, or None
_watches = 0
_stops = 0


def arm():
    """Begin one tick's watch and clear the stopped state; returns the watch.

    A watch covers one tick, so arming replaces any watch still open. Refusing
    to run while a stop is in force is `core/tick.py`'s job: it reads the stop
    record before arming, which is the only way the pinned two-function
    signature can tell a fresh tick apart from a stopped organism.
    """
    global _armed, _stop, _watches

    _watches += 1
    _armed = {"id": f"watch-{_watches}"}
    _stop = None
    return dict(_armed)


def trip(reason):
    """Stop the organism for `reason`; sticky until `arm()` is called again."""
    global _armed, _stop, _stops

    if reason not in REASONS:
        raise ValueError(f"unknown trip reason {reason!r}; expected one of {REASONS}")

    if _stop is not None:
        return _stop

    _stops += 1
    record = {
        "id": f"stop-{_stops}",
        "reason": reason,
        "detail": None,
        "watch": _armed["id"] if _armed is not None else None,
        "stopped": True,
    }
    _stop = record
    _armed = None
    return record
