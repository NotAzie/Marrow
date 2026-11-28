# senses/fs.md

**Purpose:** Look at files inside the sandbox, and only inside it.

**Signature:** `list(p)`, `read(p)`, `stat(p)`

**Inputs:** `p` — path string, absolute or relative, resolved through `hands/sandbox.py`.

**Outputs:** `list(p)` returns `[{"name", "type"}]` sorted by name, where type is `"file"`, `"dir"`, or `"other"` (broken link, FIFO); `read(p)` returns file contents as text; `stat(p)` returns `{"size", "mtime", "type"}` with mtime a float.

**Model:** every path goes through `hands/sandbox.confine` first, so relative paths resolve against the sandbox root and canonicalization is the same one `hands/exec.py` uses. `read` opens the file `"rb"` and decodes once, which is why undecodable bytes raise instead of returning a partially decoded string. No function opens for write, creates, deletes, or renames — `read` on the same file twice leaves both content and directory listing unchanged.

**Failure modes:** path outside the sandbox (PermissionError, nothing read); missing path (FileNotFoundError); undecodable bytes in `read` (UnicodeDecodeError propagates, no partial text returned).

**Invariant:** Read-only, path-confined to sandbox. No function here opens a file for writing, creates, deletes, or renames anything, and no path resolving outside the sandbox root is ever opened.
