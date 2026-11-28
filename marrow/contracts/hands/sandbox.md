# hands/sandbox.md

**Purpose:** Decide which paths and operations are allowed at all.

**Signature:** `confine(path) -> path`, `allow(op) -> bool`

**Inputs:** `path` — path string, absolute or relative (relative resolves against the root); `op` — operation name as used in a step record.

**Root:** `$MARROW_SANDBOX`, default `marrow/workspace`. Both the root and the candidate are canonicalized with `resolve()`, which follows symlinks, so a link planted inside the root cannot lead out of it. The closed allowlist is: `read`, `write`, `append`, `mkdir`, `delete`, `move`, `list`, `grep`, `fetch_url`, `search_papers`, `fetch_paper`, `extract_claims`, `assert_belief`, `contradict_belief`, `run_shell`, `run_test`, `compose_file`, `split_file`, `diff`, `journal`, `ask_user`, `rest`. Every filesystem operand is confined before a checkpoint or action. `run_shell` is a fixed internal command interpreter for `pwd`, `echo`, `ls`, `cat`, `grep`, and `diff`; it never launches a process or accepts shell syntax. Network verbs only GET through the fixed web/arXiv senses; `ask_user` queues an outbox message without sending it. Destructive file operations are reversible through the pre-action checkpoint.

**Outputs:** `confine` returns a canonical absolute path guaranteed to sit inside the sandbox root; `allow` returns True only for ops on the explicit allowlist.

**Failure modes:** path escaping the root by any means — `..`, symlink, absolute path — (PermissionError, no canonical path returned); `op` not on the allowlist returns False, never raises; non-string path (TypeError).

**Invariant:** Nothing outside root. `confine` either returns a path whose canonical form is inside the root or raises; there is no input that yields a path outside it, and no op is judged allowed by default. All operations that name paths, including read-only inspection, use this same confinement check.
