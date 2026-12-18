# runtime/actions.py

**Purpose:** Provide the canonical durable intent/dispatch/acknowledgement
lifecycle for planner-proposed actions executed by registered adapters.

**Signature:**
- `ActionExecutor(store, reconciliation_authorizer=None)` with `register(adapter)`, `execute(action_id,
  adapter_id, payload, idempotency_key=None)`, `reconcile(action_id)`,
  `record_reconciliation(action_id, resolution, reconciler, evidence, result=None)`,
  `recover_incomplete()`, `pending_reconciliation()`, `begin_episode(...)`,
  `complete_episode(...)`, `pending_episode_scopes()`, `lifecycle_status()`, and
  `abandon_episode(...)`
- `ActionAdapter` implements `dispatch(ActionRequest)` and, when available,
  `reconcile(ActionRequest) -> ActionReconciliation`
- `ReconciliationAuthorizer` implements
  `authorize_action_reconciliation(...)` and
  `authorize_episode_abandonment(...)`; absence of an authorizer denies both.
- `EnvironmentActionAdapter(environment)` adapts consequential environment
  `reset`, `step_result`, or Gymnasium `step` responses.

**Inputs:** `ActionExecutor(store, reconciliation_authorizer=None)`, adapter objects implementing `ActionAdapter`, JSON-serializable action payloads with deterministic `action_id`, optional `idempotency_key`, and optional `episode_scope_id`.

**Outputs:** Durable `ActionReceipt(action_id, status, result)` records, episode-scope metadata dicts, and pending-reconciliation / lifecycle-status inspection rows.

**Lifecycle:** `PREPARED -> DISPATCHING -> ACKNOWLEDGED`; pre-dispatch intents
may be cancelled. A persisted `DISPATCHING` record without a durable
acknowledgement recovers to `UNKNOWN`. `UNKNOWN` cannot be replayed until an
adapter or explicitly identified reconciler records evidence and resolves it
as applied, not applied, partial, or indeterminate. Only reconciled
not-applied actions may be dispatched again. Partial and indeterminate
outcomes block new dispatch until further reconciliation.

**Safety invariants &** **Invariant:** The durable dispatching marker is committed before an
adapter is invoked. A timeout, exception, process death, or lost acknowledgement
never implies that an effect did not happen. Action IDs bind immutable request
payloads; reusing one for different input is rejected. Dispatch is serialized
against other in-flight or unresolved actions in the journal. Effects default
to irreversible. An adapter may declare idempotency or compensation only with
non-empty JSON evidence, persisted with the intent. Those declarations do not
permit automatic retries.

Episode scopes bind reset and step intents to a durable run identity. Only one
scope may be open in a journal; unrelated action dispatch is blocked until it
is completed or explicitly abandoned with reconciler identity and evidence.
A scope cannot complete while one of its actions is prepared or unresolved.

**Failure modes:** Unknown adapters, invalid/non-JSON requests, identity
collisions, illegal transitions, unverified adapter guarantees, unresolved
prior actions, and unsupported reconciliation fail explicitly. Adapters
without a reconciliation implementation leave unknown effects blocked for an
operator or external reconciliation workflow. Manual action reconciliation
and episode abandonment fail closed unless a trusted authorizer explicitly
approves the operation; MARROW does not ship an identity-provider adapter.

**Limitations:** The action journal is a separate durable SQLite database
outside checkpoint-restored roots so internal rollback cannot erase evidence
of an external effect. The journal and an external device/service cannot
participate in one atomic transaction; exactly-once execution is not promised.
Episode scopes make interrupted runs visible and prevent silent replacement,
but do not resume environment state. Scope completion and learned episode
commits use separate databases and are not atomic; a crash between them leaves
an open scope requiring operator resolution. The caller-supplied authorizer
must validate reconciler identity and evidence; the journal only records the
decision and supplied evidence. A reset is
reconciled only through an environment `reconcile_reset(seed, options,
action_id)` hook; a step uses `reconcile_action(action, action_id)`. Current
environment and embodiment adapters do not all implement reconciliation; such
unresolved actions fail closed rather than being retried.
`recover_incomplete()` must only run during startup/recovery when the previous
dispatcher is no longer authoritative.
