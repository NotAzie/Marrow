# runtime/transactions.py

**Purpose:** Coordinate atomic two-phase transactions across `State`, SQLite WAL `CognitiveStore`, and `hands/checkpoint` filesystem snapshots to prevent two-root split-brain corruption.

**Signature:**
- `TransactionCoordinator(data_root, sandbox_root, store=None, failpoint_fn=None)` with `begin(state)`, `commit(intent, post_state, state_writer=None)`, `abort(intent)`, `recover(state_writer=None)`

**Inputs:** Durable root directories, optional `CognitiveStore`, `State` objects, and intent records.

**Outputs:** Prepared/committed transaction intents and deterministic recovery statuses (`clean`, `aborted_prepared`, `finalized_committed`, `recovered_protected`).

**Failure modes:** Starting a new transaction while an unrecovered `txn_intent.json` exists raises `RuntimeError`.

**Invariant:** `post_state` persistence runs under `phase="prepared"` before `unprotect` and intent cleanup, so crashes roll back both SQLite (`dbcp-N`) and filesystem/sandbox (`cp-N`) cleanly.
