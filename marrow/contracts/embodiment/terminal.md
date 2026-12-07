# embodiment/terminal.py

**Purpose:** Run interactive confined POSIX PTY sessions backed by a stateful ANSI/VT100 terminal screen buffer.

**Signature:**
- `VT100Screen(rows=24, cols=80)`
- `TerminalSession(sandbox_root, shell="/bin/sh", rows=24, cols=80, timeout=10.0, kernel_sandbox=True)`

**Inputs:** Sandbox root, shell binary path, terminal dimensions, command strings, and timeout limits.

**Outputs:** Synchronized command exit codes, captured PTY stdout, rendered VT100 screen viewport, and elapsed timings.

**Failure modes:** Invalid dimensions or empty commands raise `ValueError`; closed sessions raise `RuntimeError`; hung commands interrupt via `Ctrl-C` and report `timed_out=True`.

**Invariant:** Child shells run inside isolated POSIX sessions with stripped environments and guaranteed process-group kill + fd cleanup on exit.
