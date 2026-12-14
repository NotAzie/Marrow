# Failure Ledger 006 — Cycle 3 Revision 1 Held by Reviewer

- **Type:** `observation` + `verified knowledge`
- **Prior Outcome:** Systems Code Reviewer (`8ced168f`) surfaced 6 concrete engineering flaws in Rev 1 (`Brier = (0.85 - 0.0)^2 = 0.7225`, holding `self-maintenance` at `ABSENT`):
  1. `maintain_health()` ran before `coordinator.begin()` (irreversible unlinks if `work_fn` aborted).
  2. Missing `fsync_directory()` on unlinked scratch file directories.
  3. Non-disposable bloat failed silently without alert/log.
  4. `maintain_health()` reached into `scheduler._tasks`, ignored DAG `depends_on` during shedding, and missed mid-transaction quota/queue growth.
  5. `SandboxQuota.enforce()` was never enforced by `RuntimeKernel`, so ablated test didn't trigger an actual kernel quota crash.
- **Rules Changed:**
  1. Add public DAG-safe `Scheduler.shed_lowest_priority(target_pending)` in `scheduler.py`.
  2. Run `maintain_health` inside `step_transaction` (under 2PC protection, plus post-`work_fn` `SandboxQuota.enforce()`), `fsync_directory` on unlinked dirs, and emit `runtime.maintenance_alert` when non-disposable bloat persists.
  3. Assert real `RuntimeError("sandbox quota exceeded")` in ablation test.
