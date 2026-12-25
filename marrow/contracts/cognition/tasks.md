# cognition/tasks.md

**Purpose:** Parse bounded, typed file-state task contracts from the inbox.
Task success means the typed postcondition was observed; it does not mean that
free-form intent, value, or sender identity was understood.

**Signature:** `parse(message) -> task | None`

`_parse_project(source_id, task_id, milestones) -> list[task]` validates and
detaches every milestone in order.
`_project_rows(message) -> rows | None` converts a project inbox envelope into
normalized durable queue rows, or returns `None` for non-project messages.

`dequeue(messages) -> (task | None, rejected)` persists and returns at most one
valid contract from the inbox batch, in arrival order.
`reprioritize_milestones(milestones, completed=(), failed=())` dynamically prunes blocked subtrees and ranks ready milestones by critical-path value-per-effort.

**Inputs:** `message` — one `senses/user.pending()` record with a non-empty
`id` and `text` string. Executable task text uses `marrow_task: 2`, a non-empty
`id`, and exactly one `write`, `append`, or `compose_file` step. A normal task
supplies one structured `goal` of kind `file_content`; alternatively, it may
name an `evaluator_case` from the code-versioned catalog and must not supply a
goal. In catalog mode, the catalog—not the inbox—provides the exact expected
UTF-8 content and task path. In both modes, the verifier criterion is derived
from that goal; the envelope cannot provide separate acceptance predicates or
free-form objective prose. A learned `procedure_id` plus `bindings` may supply
the step, while each invocation still supplies its own typed goal.

A project contains 2 through 100 milestones, each with a non-empty `name`, one
`goal`, and one validated step. Every milestone is independently parsed and
enqueued in order. One milestone is returned per dequeue; later milestones
remain durable in the FIFO queue. Successful milestones commit separately;
failed milestones roll back their tick and preserve the retryable queue.
Milestones may carry a `depends_on` list of positive milestone indexes. It is
validated for duplicates, self/cross-bound references, and cycles; ready
milestones are topologically ordered before queueing.
Procedure references are resolved by `dequeue` against the persistent
self-model; `parse` remains pure and accepts only the expanded action sequence.

**Outputs:** `None` for ordinary non-JSON messages or JSON objects without the
`marrow_task` discriminator. Otherwise a detached task record containing `id`,
`source_id` (the inbox message id), normalized `goal`, validated `steps`, and
verifier `acceptance` derived from the goal. Catalog tasks additionally carry
`evaluation_authority="curated_catalog"`, the catalog id, and case id;
sender-authored tasks do not carry catalog authority. `dequeue` adds
`procedure_id` when a stored routine was expanded.
Project milestones also carry `project_id` and `milestone={index,count,name}`.

**Failure modes:** malformed inbox record or task JSON; unsupported legacy
version; missing or malformed typed goal; unsupported goal kind; caller-authored
objective or acceptance fields; catalog case with an inbox-supplied goal,
unknown catalog case, multiple steps; unsafe operation; step path that differs
from the goal; unknown procedure or incomplete/invalid bindings; or malformed
project. Projects with fewer than two milestones, invalid
milestone contracts, or queue overflow are rejected without partial enqueue.
Invalid task messages are never silently accepted.
Queue write or directory-sync errors propagate; the enclosing tick checkpoint
restores the prior queue before retry.

**Invariant:** The parser has no planner, state, storage, network, or execution
access. It does not interpret prose or establish goal value or sender identity.
Its verifier predicate is generated solely from the typed goal; in catalog
mode, the goal comes from code-versioned data rather than the inbox. The
in-process catalog is not an isolated evaluator service and covers only its
enumerated cases. Success means only that this bounded postcondition held in
the sandbox.

`dequeue` resolves procedure references using learned templates, substitutes
type-matched scalar bindings, validates the expanded task through `parse`, and
stores expanded envelopes and pending project milestones in
`$MARROW_DATA/tasks.json` through staged replacement, file fsync, atomic rename,
and parent-directory fsync. It returns one task per call, retaining later
contracts and milestones in FIFO order. A procedure can be learned only after
two distinct committed episodes, each verified against a curated catalog case,
share its exact operation/argument structure; each invocation supplies a fresh
typed goal. Sender-authored goals cannot induce procedures. The current
catalog is in-process and does not provide an independent oracle for general
tasks. Because `core/tick.py` saves a whole-tick
checkpoint before inbox consumption, queue changes are covered by the same
rollback boundary. Rejections are `{source_id, reason}` records. At most 100
contracts wait in the queue.
