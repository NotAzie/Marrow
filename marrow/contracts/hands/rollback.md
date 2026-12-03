# hands/rollback.md

**Purpose:** Put everything back the way it was before a checkpoint.

**Signature:** `undo(checkpoint_id) -> state`

**Inputs:** `checkpoint_id` — a valid id from `hands/checkpoint.py`.

**Model:** `undo` reverts both checkpointed roots — the data root and the sandbox root — to the checkpoint's snapshots: files created after it are deleted (and their emptied directories), files modified or removed are rewritten from the snapshot, append-only logs are truncated to their recorded byte offsets, and the checkpoint store itself is left alone. Roots are restored sequentially; this is compensating recovery, not an atomic transaction spanning both roots. It then re-snapshots and compares manifests, including exact sizes for append-only prefixes, and compares the restored state field for field; any difference is residue and raises `RuntimeError` naming the paths. Reverting reads bytes from the content-addressed blob store, and a blob that is missing or shorter than the manifest says makes the revert fail loudly instead of writing wrong bytes. A successful `undo` consumes the checkpoint — the file is deleted, and the blob sweep then reclaims any bytes only that snapshot referenced — so the same id cannot be rolled back to twice and a second attempt is `KeyError`. An interruption before successful verification and checkpoint consumption leaves the checkpoint available for retry; until a retry succeeds, partial root changes may remain and the caller must not treat the system as recovered.

**Outputs:** `state` — the state as of that checkpoint; all writes attributable to work after it are reverted.

**Failure modes:** unknown or already-undone checkpoint id (KeyError); residue that cannot be reverted cleanly (RuntimeError, raised without pretending success); rollback interrupted (partial residue reported, never reported as clean).

**Invariant:** Leaves zero residue, verified. After `undo` returns, a verification pass confirms state equality with the checkpoint and the absence of files, memory entries, or side effects created after it; if verification fails, `undo` raises rather than returning.
