# self/journal.md

**Purpose:** Record one reflection per wake cycle.

**Signature:** `write(entry)`

**Inputs:** `entry` — JSON-native journal record with the wake cycle's tick and summary.

**Outputs:** The stored entry id, and a refusal (ValueError) if the tick is duplicate or does not follow the newest recorded wake.

**Failure modes:** duplicate or out-of-order wake cycle (ValueError, existing entries untouched); entry without a tick (ValueError); file or directory synchronization error (OSError propagates; when called during a tick, the enclosing checkpoint rolls back the append before retry); unwritable store (OSError propagates).

**Model:** entries live in `$MARROW_DATA/journal.jsonl` (default `marrow/data/`), one JSON record per line holding `{"id", "entry"}`. The parent directory is created durably when missing; each append is flushed and fsynced, then the parent directory is synced before returning. A successful call confirms these system calls completed but is not a guarantee against every filesystem/device power-loss mode. The id is `jrn-<tick>`, so it names the wake cycle it belongs to. `tick` must be an int >= 0 and `summary` a non-empty string; the whole record must be JSON-native.

Ticks must increase strictly. The duplicate/order check reads only the final record before appending, keeping the continuous path bounded as the journal grows. This relies on the organism's monotonically increasing tick counter. It is a single-writer check: two processes writing the same cycle concurrently could both pass it, since there is no lock file.

**Invariant:** One per wake cycle, in increasing tick order. A rejected write never overwrites or removes an existing entry.
