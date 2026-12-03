# storage.py

**Purpose:** Provide shared filesystem synchronization and atomic text-replacement primitives for durable state.

**Signature:** `fsync_directory(path)`, `mkdir_durable(path)`, `atomic_write_text(path, text, encoding="utf-8")`, `atomic_write_bytes(path, data)`

**Inputs:** Paths identifying a directory or destination file, text to persist, and an optional text encoding.

**Outputs:** `fsync_directory` and `mkdir_durable` return `None`; both atomic-write functions return `None` after writing and syncing the replacement.

**Failure modes:** Filesystem operations, file or directory synchronization, and replacement errors propagate. If an atomic write fails, staging cleanup is attempted; a cleanup error is chained beneath the original write error. Abrupt process termination may leave an orphan staging file.

**Invariant:** A successful atomic write uses a securely created, unique staging file in the destination directory, flushes it before replacement, and syncs the containing directory afterward. Existing regular-file permission bits are preserved; newly created files use owner-only `0600` permissions. The helper does not provide concurrent-writer isolation, cross-directory transactions, or proof of power-loss durability. Abrupt termination may leave an orphan stage; checkpoint storage removes its own orphan stages when rebuilding its blob-reference index.
