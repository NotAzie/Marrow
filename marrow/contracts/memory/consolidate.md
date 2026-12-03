# memory/consolidate.md

**Purpose:** Turn recent episodes into durable facts during a quiescent sleep pass.

**Signature:** `sleep_pass(episodic, semantic) -> report`

**Inputs:** `episodic` — a `memory/episodic.py` store; `semantic` — a `memory/semantic.py` store. Both are already checkpointed by the caller.

**Outputs:** A report dict: `episodes_read`, `facts_written`, `fact_ids`, `facts_skipped` (each with statement and reason), `pruned` (ids), `concepts_written`, and `checkpoint_id`.

**Model:** the pass reads the last `BATCH` (50) episodes, and promotes claims an episode states outright — a `claims` list in `body`, or a single `body.statement` — into facts sourced to that episode's store id. An exact statement already in semantic memory is not written again; the first source remains the provenance record, preventing repeated replay from growing duplicate facts. After writing, facts below `PRUNE_FLOOR` (0.2) confidence are pruned. Derived concepts are atomically replaced in `$MARROW_DATA/concepts.json` after file and parent-directory fsync. The checkpoint gate asks `hands/checkpoint.py` for its `list()` and uses the last id; no id at all means `RuntimeError` before anything is read or written. (The stub-era guard for a checkpoint module unable to report an id is gone with the stub: `list()` is implemented.)

**Failure modes:** called while state is not checkpointed (RuntimeError, no writes); a fact failing source validation is skipped and reported, not stored; interruption leaves the store at its last committed fact.

**Invariant:** Runs only when checkpointed. The pass refuses to start unless a valid checkpoint id is available, and everything it writes can be undone by `hands/rollback.py` to that checkpoint.
