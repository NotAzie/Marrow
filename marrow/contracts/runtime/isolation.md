# runtime/isolation.py

**Purpose:** Enforce sandbox file/byte quotas and POSIX `RLIMIT` process-group isolated subprocess execution.

**Signature:**
- `kernel_isolation_capabilities()`
- `SandboxQuota(max_files=512, max_total_bytes=64 * 1024 * 1024)`
- `run_isolated(argv, cwd=None, timeout=10.0, cpu_seconds=5, memory_mb=256, max_file_mb=16, max_fds=64, kernel_sandbox=True)`

**Inputs:** Quota thresholds, argument lists, confined working paths, timeout, and POSIX resource caps.

**Outputs:** Quota usage dicts and isolated process execution dicts (`ok`, `returncode`, `timed_out`, `stdout`, `stderr`, `cwd`).

**Failure modes:** Path escapes raise `PermissionError`; quota breaches raise `RuntimeError`; timed-out child process groups receive `SIGKILL` via `os.killpg`.

**Invariant:** Child processes execute strictly inside `sandbox.confine` with stripped environments, `close_fds=True`, and bounded CPU/address-space/file-size/descriptor limits.
