# runtime/kernel.py

**Purpose:** Compose isolated multi-instance Phase 1 runtime state, SQLite store, 2PC transactions, event bus, scheduler, plugin manager, and telemetry.

**Signature:**
- `RuntimeKernel(data_root, sandbox_root, seed=7, use_sim_clock=True, allowed_permissions=("telemetry.read", "event.emit", "task.schedule"))` with `step_transaction(...)` and `run_legacy_tick(state)`

**Inputs:** Isolated `data_root`, `sandbox_root`, integer seed, virtual-clock switch, and allowed plugin permissions.

**Outputs:** Context-managed kernel executing transactional steps, emitting correlated events/spans, and reporting health/schema status.

**Failure modes:** Failed `work_fn` or persistence errors abort cleanly via `TransactionCoordinator`, rolling back SQLite + Sandbox + State before re-raising.

**Invariant:** Two `RuntimeKernel` instances in distinct directories share zero mutable state and recover interrupted 2PC transactions before loading state.
