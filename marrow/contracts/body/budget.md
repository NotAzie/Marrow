# body/budget.md

**Purpose:** Meter resource use with a hard ceiling.

**Signature:** `spend(n)`, `remaining()`, `replenish()`

**Inputs:** `n` — number of units to spend, int >= 0.

**Outputs:** `spend` returns the remaining balance after the charge; `remaining()` returns the current balance, never below zero; `replenish()` returns the restored balance.

**Failure modes:** `n < 0` (ValueError); `n` not an int, or a bool (TypeError); `n` greater than remaining (the balance is written to zero, `body/watchdog.py` is tripped with `budget`, and `spend` raises RuntimeError, so no further spend succeeds); file/directory sync error (OSError propagates; checkpointed callers roll back before retry); store unreadable or corrupt (OSError/ValueError, nothing spent).

**Store:** `$MARROW_DATA/budget.json`, `{"units": int}`, rewritten atomically through a temp file and `os.replace`; the staged file and parent directory are synchronized before returning. A successful call confirms those system calls completed, not survival under every filesystem/device power-loss mode. When no record exists the budget starts at `MARROW_BUDGET` (default 100). `replenish()` restores that configured starting amount only while a checkpoint exists; rest is the only caller. `spend(0)` is a no-op that returns the balance, even at zero, so callers can price a step before charging it.

**Invariant:** Hard stop at zero between rest cycles. The balance never goes negative, and only `replenish()` during an active checkpointed rest can restore it. An attempted overspend trips the organism watchdog before the error propagates.
