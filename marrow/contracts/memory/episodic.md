# memory/episodic.md

**Purpose:** The organism's permanent record of what happened, in order.

**Signature:** `append(entry)`, `tail(n)`, `range(t0, t1)`

**Inputs:** `entry` — JSON-native dict with at least `t` (monotonic tick or timestamp), `kind`, `body`; `n` — int >= 0; `t0`, `t1` — inclusive time bounds with `t0 <= t1`.

**Store:** `$MARROW_DATA/episodic.jsonl`, default `marrow/data/episodic.jsonl`; one JSON object per line, `{"id", "entry"}`. `append` serializes ID allocation and append under a local advisory lock, creates the parent directory durably when missing, then writes, flushes, fsyncs the file and syncs its parent directory before returning. A successful call confirms those system calls completed; it is not a guarantee against every filesystem/device power-loss mode. The file is never rewritten, truncated, or reopened for editing, and ids are sequential from `ep-1`.

**Outputs:** `append(entry)` returns the stored entry's id; `tail(n)` returns the last `n` entries in append order, oldest first; `range(t0, t1)` returns entries with `t0 <= t <= t1` in append order. Returned entries carry the store id merged in under `id` (the store id wins over any `id` the caller's body held), which is what makes a fact able to cite an episode.

**Failure modes:** non-JSON-native entry (ValueError); `n < 0` (ValueError); `t1 < t0` (ValueError); file or directory synchronization error (OSError propagates; when called during a tick, the enclosing checkpoint rolls back the append before retry); unwritable store (OSError propagates, entry not recorded).

**Invariant:** Append-only, never mutated. No operation edits or deletes a stored entry; `tail` and `range` return copies or read-only views, so a caller cannot alter history through them.
