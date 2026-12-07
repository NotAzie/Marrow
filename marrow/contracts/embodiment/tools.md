# embodiment/tools.py

**Purpose:** Unify all Phase 2 reality modalities behind a JSON-schema-validated, capability-gated, dry-run and 2PC-transaction-aware tool bus.

**Signature:**
- `ToolSpec(name, capability, description, required_args, mutating=False)`
- `EmbodimentToolBus(sandbox_root, data_root, kernel=None, allow_private_net=False, allowed_capabilities=None)`

**Inputs:** Confined sandbox/data paths, optional `RuntimeKernel`, capability allowlists, tool names, argument dicts, and optional `State`.

**Outputs:** Validated tool catalogs and structured execution/dry-run results (with automatic 2PC transactional rollback when paired with `RuntimeKernel`).

**Failure modes:** Disallowed capabilities raise `PermissionError`; unknown tools raise `KeyError`; missing required arguments raise `ValueError`.

**Invariant:** Mutating tools enforce sandbox/SSRF confinement and preserve transactional consistency with `RuntimeKernel` on failure.
