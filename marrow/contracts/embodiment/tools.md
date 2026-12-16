# embodiment/tools.py

**Purpose:** Unify reality modalities behind a JSON-schema-validated, capability-gated tool bus whose mutating tools dispatch through the durable canonical action lifecycle.

**Signature:**
- `ToolSpec(name, capability, description, required_args, mutating=False)`
- `EmbodimentToolBus(sandbox_root, data_root, kernel=None, allow_private_net=False, allowed_capabilities=None)` with `call(name, args=None, state=None, dry_run=False, action_id=None, idempotency_key=None)`

**Inputs:** Confined sandbox/data paths, optional `RuntimeKernel`, capability allowlists, tool names, argument dicts, and optional `State`.

**Outputs:** Validated tool catalogs and structured execution/dry-run results. Mutating tool results include the durable `action_id`.

**Failure modes:** Disallowed capabilities raise `PermissionError`; unknown tools raise `KeyError`; missing required arguments raise `ValueError`.

**Invariant:** Mutating tools route through `RuntimeKernel.actions` when available, otherwise a dedicated action journal. The action is acknowledged before the kernel state transaction. If that later state transaction fails, the external effect remains acknowledged and is not rolled back or silently replayed. Tool effects default to irreversible; adapters without reconciliation leave uncertain actions blocked.
