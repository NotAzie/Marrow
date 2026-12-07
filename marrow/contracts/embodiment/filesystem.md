# embodiment/filesystem.py

**Purpose:** Provide confined, atomic, CAS-guarded, unified-patch, magic-sniffed, Merkle-hashed filesystem embodiment.

**Signature:**
- `FilesystemSession(sandbox_root, read_only=False)`

**Inputs:** Sandbox root path, read-only toggle, relative paths, UTF-8/byte payloads, expected SHA-256 digests, and unified diffs.

**Outputs:** File stats with MIME sniffing, bounded byte chunks, Merkle tree manifests, structured tree diffs, and patch results.

**Failure modes:** Symlink escapes and read-only mutations raise `PermissionError`; CAS conflicts raise `RuntimeError`; invalid hunks raise `ValueError`.

**Invariant:** Every filesystem read/write/patch stays confined inside `sandbox_root` and mutates durably via atomic replacement and directory fsync.
