# hands/checkpoint.md

**Purpose:** Freeze a state so it can be returned to exactly.

**Signature:** `save(state)`, `restore(id)`, `list()`

**Inputs:** `state` — a `core/state.py` `State`; `id` — a checkpoint id previously returned by `save`.

**Store:** content-addressed. File bytes live once in `$MARROW_DATA/checkpoints/blobs/<sha256>`, and each checkpoint is `$MARROW_DATA/checkpoints/cp-<n>.json` holding `{"id", "state", "roots"}`, where `state` is the six state fields and `roots` maps `"data"` and `"sandbox"` to a manifest. Ordinary files map to `{"sha256", "size"}`; the append-only logs `episodic.jsonl`, `journal.jsonl`, and `narrative.jsonl` map to `{"append_only": true, "size"}` byte offsets and store no blob. `checkpoints/` is excluded from the data root. Manifests are written through a temp file, fsync and `os.replace`, so an id means the snapshot's state and file boundary are on disk.

Storing content by hash is what keeps disk use from growing with the number of snapshots: an unchanged ordinary file is referenced by twenty manifests and stored once. Append-only logs are represented by their byte offsets, so a growing history is not copied into each snapshot.

The two roots are the world marrow can change today: the data root (`$MARROW_DATA`) holds the memory stores and checkpoints, and the sandbox root (`$MARROW_SANDBOX`) holds every file `hands/exec.py` may write. Both are snapshotted because reverting only one would let a step's file survive its own rollback. A module that writes anywhere else must journal there or its writes are outside rollback's reach. Ids are sequential from `cp-1`; `restore` validates the record and rebuilds through `State(**...)`, so a truncated or invalid checkpoint raises `ValueError` instead of yielding a partial state.

**Outputs:** `save` returns a new unique checkpoint id after the state is durably written; `restore(id)` returns the `State` reconstructed from that checkpoint; `list()` returns checkpoint ids in creation order, oldest first.

**Retention:** `save` keeps at most `MAX_CHECKPOINTS` (20) manifests and evicts the oldest on every write, after the new snapshot is durable; the newest is never evicted, so the id `save` just returned always exists. A per-root reference index is rebuilt from manifests once after startup/root changes and updated as checkpoints are added or evicted. On eviction, blobs whose reference count reaches zero are deleted. A full sweep on index rebuild and after rollback reclaims crash or undo residue. This keeps ordinary saves from rescanning every retained manifest and blob while preserving the same window bound.

The cost is that an evicted id is gone: `restore` raises KeyError and `hands/rollback.py`'s `undo` raises KeyError, so a rollback that reaches further back than the window fails loudly instead of silently reverting part of the history. `hands/exec.py` and `core/tick.py` roll back inside the same tick, well inside the window; a manual undo of something from 20 snapshots ago is not possible by design. Root restoration is sequential, not atomic across data and sandbox. If interrupted before verified restoration and checkpoint consumption, the checkpoint remains available for retry, but one root may already have been restored; do not treat recovery as complete or resume writes until `undo` succeeds.

**Failure modes:** unwritable checkpoint store (OSError, no id returned, and a full sweep is attempted to collect any unreferenced blobs written before the failure); unknown or evicted id in `restore` (KeyError); a corrupt manifest (ValueError, refuses rather than returning a partial state); a missing/truncated ordinary blob or an append-only log shorter than its recorded offset during revert (ValueError naming the path, so `undo` reports it instead of restoring wrong bytes); a failed eviction or sweep (OSError, with the new snapshot already durable, so the store may exceed the cap until the next successful save). A corrupt manifest makes the sweep a no-op: an unreferenced blob costs disk, a deleted referenced one costs data.

**Invariant:** A checkpoint is immutable once written and `restore` is exact — the returned state equals the saved state field for field, and restoring the same id twice yields equal states and changes nothing. Append-only logs are restored by truncating only bytes added after their captured offsets; their existing prefixes are never rewritten.
