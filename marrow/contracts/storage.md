# storage.py

**Purpose:** Provide shared filesystem synchronization and atomic text-replacement primitives for durable state.

**Signature:** `fsync_directory(path)`, `mkdir_durable(path)`, `atomic_write_text(path, text, encoding="utf-8")`

**Inputs:** Paths identifying a directory or destination file, text to persist, and an optional text encoding.

**Outputs:** `fsync_directory` and `mkdir_durable` return `None`; `atomic_write_text` returns `None` after writing and syncing the replacement.

**Failure modes:** Filesystem operations, file or directory synchronization, and replacement errors propagate. If an atomic write fails, staging cleanup is attempted; a cleanup error is chained beneath the original write error.

**Invariant:** A successful atomic text write flushes the staged file before replacing the destination and syncs the containing directory afterward. The helper does not provide concurrent-writer isolation, cross-directory transactions, or proof of power-loss durability.
