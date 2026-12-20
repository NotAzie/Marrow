# runtime/kernel.py

**Purpose:** Compose isolated runtime state, cognitive SQLite store, internal 2PC transactions, durable canonical action journal/executor, event bus, scheduler, plugin manager, and telemetry.

**Signature:**
- `RuntimeKernel(data_root, sandbox_root, seed=7, use_sim_clock=True, allowed_permissions=("telemetry.read", "event.emit", "task.schedule"), reconciliation_authorizer=None, db_path=None)` with `step_transaction(...)` and `run_legacy_tick(state)`

**Inputs:** Isolated `data_root`, `sandbox_root`, integer seed, virtual-clock switch, and allowed plugin permissions.

**Outputs:** Context-managed kernel executing transactional steps, emitting correlated events/spans, and reporting health/schema plus minimal unresolved-action and open-episode-scope status.

**Failure modes:** Failed `work_fn` or persistence errors abort cleanly via `TransactionCoordinator`, rolling back SQLite + Sandbox + State before re-raising.

**Invariant:** Two `RuntimeKernel` instances in distinct directories share zero mutable state and recover interrupted internal transactions before loading state. The action journal is stored outside checkpoint-restored roots. Dispatched actions without durable acknowledgement become `UNKNOWN` at recovery and block subsequent dispatch until reconciled. `status()` lists unresolved action IDs/adapters/statuses and open episode-scope IDs without exposing request payloads.
