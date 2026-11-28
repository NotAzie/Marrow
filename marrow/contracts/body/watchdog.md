# body/watchdog.md

**Purpose:** Stop the organism when it is spending too much, hanging, looping, or drifting.

**Signature:** `arm()`, `trip(reason)`

**Inputs:** `reason` — one of `budget`, `tick_timeout`, `repeated_action`, `drift`, with a detail string.

**Outputs:** `arm()` returns a handle for one tick's watch; `trip(reason)` returns a stop record and puts the organism into a stopped state that prevents further ticks until explicitly re-armed.

**Failure modes:** unrecognized reason (ValueError); `trip` while already tripped (no-op returning the existing stop record).

A watch covers exactly one tick, so `arm()` replaces any watch still open rather than refusing — otherwise the tick after a successful tick could never start. That means this module cannot tell a fresh tick from a stopped organism through its pinned signature; refusing to run while a stop is in force is `core/tick.py`'s job, and it does so by reading the stop record before arming.

**State:** in-process only, because a watch covers one tick and a restarted process starts with a clean one. `arm()` opens `{"id": "watch-N"}`, clears any stop in force, and returns a copy; `trip(reason)` closes the watch and returns `{"id": "stop-N", "reason", "detail", "watch", "stopped": True}`, where `watch` is the id of the watch it stopped (or None if nothing was armed) and `detail` is None because `trip` receives only the reason token — the tick's episode log carries the narration. Budget overspend calls `trip("budget")`, tick timeout calls `trip("tick_timeout")`, and three consecutive committed turns on one goal with no alternate queued goal call `trip("repeated_action")` before another mutation. Drift remains an explicit diagnostic trip reason. All four reasons build the same record through the same path, and a second `trip` returns the identical record object rather than a new one, so a repeated condition cannot re-stop or overwrite the first stop.

**Invariant:** Budget, tick timeout, repeated action, drift — all four trip the same stop path. Any one condition is sufficient, none can be bypassed by a caller, and a tripped organism cannot act until re-armed.
