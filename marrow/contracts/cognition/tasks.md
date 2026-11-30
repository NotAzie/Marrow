# cognition/tasks.md

**Purpose:** Parse explicit, independently authored acceptance contracts from
the existing human inbox without interpreting ordinary messages as commands.

**Signature:** `parse(message) -> task | None`

`_parse_project(source_id, task_id, objective, milestones) -> list[task]`
validates and detaches every milestone in order.
`_project_rows(message) -> rows | None` converts a project inbox envelope into
normalized durable queue rows, or returns `None` for non-project messages.

`dequeue(messages) -> (task | None, rejected)` persists and returns at most one valid contract from the inbox batch, in arrival order.

**Inputs:** `message` — one `senses/user.pending()` record with a non-empty
`id` and `text` string. Task text is a JSON object with `marrow_task: 1`, a
non-empty task `id`, and a non-empty `objective`. It supplies either an ordered
`steps` list with `acceptance`, a learned `procedure_id` plus a `bindings`
object and `acceptance`, or an ordered `milestones` list. A project contains 2
through 100 milestones, each with a non-empty `name`, ordered `steps`, and its
own non-empty `acceptance` list. Every milestone is independently parsed and
verified as a task and is enqueued in order. One milestone is returned per
dequeue; later milestones remain durable in the FIFO queue until later ticks.
Each successful milestone is committed separately, and a failed milestone
rolls back its own tick while preserving earlier committed milestones and the
retryable remaining queue. Project objective and milestone names are metadata,
not evidence of objective value. Procedure references
are resolved by `dequeue` against the persistent self-model; `parse` remains
pure and accepts only the expanded action sequence.
Each step contains only `op` and `args`, with `op` in the sandbox executor's
allowlist. Criteria are authored in the inbox and validated independently;
they must include at least one non-generic predicate that checks an observed
artifact or current environment state.
Every declared step must be bound to at least one criterion that checks the
same operation and operands; a task cannot leave extra actions outside its
acceptance contract. At least one criterion must be non-generic and check an
observed artifact or current environment state; unrelated pre-existing
artifacts cannot alone earn task success.

**Outputs:** `None` for ordinary non-JSON messages or JSON objects without the
`marrow_task` discriminator. Otherwise a detached task record containing
`id`, `source_id` (the inbox message id), `objective`, validated `steps`, and
validated `acceptance`; `dequeue` adds `procedure_id` when a stored routine was
expanded. Project milestones additionally carry `project_id` and
`milestone={index,count,name}`; each keeps the original inbox `source_id`.
The parser does not execute actions or decide whether the objective itself is
worthwhile.

**Failure modes:** malformed inbox record, malformed task JSON, unsupported
version, missing fields, empty or unsafe steps, criteria that are malformed,
unknown, generic-only, inapplicable to a detached tick artifact, fail to cover
every expanded step, or reference an unknown procedure or incomplete/invalid
bindings raise
`ValueError`. Projects with fewer than two milestones, malformed milestone
records, any invalid milestone contract, or a project that would exceed the
pending queue capacity are rejected without partially enqueuing milestones.
Invalid task messages must not be silently treated as accepted tasks. Existing
`file_content.expected` values expressed as JSON strings are
converted to UTF-8 bytes, matching the verifier contract.

**Invariant:** The parser has no planner, state, storage, network, or execution
access. `source_id` is the only provenance claim it makes; it does not attest
the identity of the sender or the truth/importance of the objective. The
verifier later receives only the observed artifact and detached criteria.

`dequeue` resolves procedure references using learned templates, substitutes
type-matched scalar bindings, validates the expanded task through `parse`,
stores expanded envelopes and pending project milestones in
`$MARROW_DATA/tasks.json`, and returns one task per call, retaining later
contracts and project milestones in FIFO order. A procedure can be learned
only after two distinct accepted episodes share its exact operation/argument
structure; current acceptance criteria still have to verify every invocation.
Because `core/tick.py` saves a whole-tick checkpoint before inbox consumption,
queue changes are covered by the same rollback boundary. Its `rejected` result
contains `{source_id, reason}` records for malformed and over-capacity
contracts. At most 100 contracts wait in the persistent queue; excess messages
are explicitly rejected.
