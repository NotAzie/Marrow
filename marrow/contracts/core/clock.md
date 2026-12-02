# core/clock.py

**Purpose:** Provide the only time source used for measuring intervals.

**Signature:** `now()`, `elapsed(since)`

**Inputs:** `since` — a value previously returned by `now()`.

**Outputs:** `now()` returns a monotonic timestamp (float seconds from an arbitrary epoch); `elapsed(since)` returns `now() - since` as float seconds, >= 0.

**Failure modes:** `since` of the wrong type (TypeError); non-finite or unrepresentable timestamp (ValueError); `since` from a different process or clock domain (undefined — callers must not persist monotonic values across restarts).

**Invariant:** Monotonic, never wall-clock for intervals. `now()` never moves backwards within a process, is unaffected by system clock changes and NTP steps, and `elapsed` of any pair is never negative.
