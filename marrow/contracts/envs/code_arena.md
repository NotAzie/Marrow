# envs/code_arena.py

**Purpose:** Provide a multi-step software debugging environment with real isolated Python files, visible smoke checks, rollbackable edits, and a detached hidden test suite.

**Signature:**
- `CodeArenaEnv(step_limit=15)` with `reset(seed=None, options=None)`, `step(action)`, `step_result(action)`, `legal_actions()`, `oracle_metrics()`, `close()`

**Inputs:** `step_limit >= 1`, `variation >= 0`, and legal action strings (`inspect_source`, `run_smoke`, `apply_patch <id>`, `revert_patch`, `submit`).

**Outputs:** Real subprocess test results and external locked-suite verdict (`external_score` 100.0 on full pass, -100.0 otherwise).

**Failure modes:** Illegal action, stepping finished episodes, or subprocess errors raise `ValueError` or `RuntimeError`; temp workspaces always clean up on `close()`.

**Invariant:** The hidden acceptance test suite is never written into the agent-inspectable source list and never readable via `inspect_source`.
