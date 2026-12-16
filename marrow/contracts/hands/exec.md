# hands/exec.md

**Purpose:** Be the only path by which the organism changes anything.

**Signature:** `run(step, state, action_executor=None, action_id=None) -> result`

**Inputs:** `step` — one step record from `cognition/plan.py`: `op`, `args`, expected `effect`; `state` — a `core/state.py` `State` whose `tick` is current.

**Outputs:** `result` — dict with `ok` (bool), `checkpoint_id`, `action_id`, `observed` (what the step actually did), and `error` (None when `ok`). If dispatch may have occurred but acknowledgement is missing, raise `ActionOutcomeUnknown` with the action and checkpoint IDs.

**Operations:** In addition to `read`, `write`, `append`, and `mkdir`, implement `delete`, `move`, `list`, `grep`, `fetch_url`, `search_papers`, `fetch_paper`, `extract_claims`, `assert_belief`, `contradict_belief`, `run_shell`, `run_test`, `compose_file`, `split_file`, `diff`, `journal`, `ask_user`, and `rest`. Filesystem inputs are confined by `hands/sandbox.py`; file writes/deletes/moves, data-store mutations, and queued user questions can be undone by the returned checkpoint. `run_shell` uses an internal fixed command interpreter and never launches arbitrary code or a process. `run_test` accepts only a JSON test-check DSL (`exists`, `contains`, `equal_files`). `ask_user` only queues a question in the outbox; it does not send it.

**Observed effects:** `observed["effect"]` is a stable action label; filesystem paths appear in `observed["path"]` or source/destination fields. A write compares existing bytes: it reports `created` if absent, `unchanged` if bytes match, and `updated` if bytes differ. `cognition/plan.py` predicts these same outcomes so `cognition/critic.py` can measure its prediction accuracy rather than count repeated overwrites as new creation.

**Overwrite durability:** `write`, `compose_file`, `fetch_url`, `fetch_paper`, and `split_file` replace file contents through the shared same-directory staged-write helper. The helper syncs staged contents before replacement and syncs the containing directory afterward; failures propagate as uncertain action outcomes and retain the pre-action checkpoint. Append and journal remain in-place append operations. Replacing a file changes its inode and does not promise preservation of ACLs, extended attributes, or hard-link relationships.

**Model:** `run` validates the operation and path inputs, confines them, takes a pre-action checkpoint, durably records an action intent, durably marks dispatch as started, then invokes the adapter. It spends one budget unit for persistent changes (`write`, `append`, `mkdir`, `delete`, `move`, `fetch_url`, `fetch_paper`, `assert_belief`, `compose_file`, `split_file`, `journal`, `ask_user`, `rest`); read-only inspection/query verbs are checkpointed but cost no budget. A successful observed result is returned only after durable acknowledgement. An uncertain dispatch raises `ActionOutcomeUnknown`; the checkpoint remains available, and no retry is automatic. Existing filesystem durability, confinement, shell allowlist, verifier, and sensing limits still apply.

**Failure modes:** op not permitted or any filesystem path outside the sandbox (PermissionError before checkpoint); malformed arguments, shell syntax, or unsupported test check (ValueError before checkpoint); checkpoint cannot be written (RuntimeError, step never runs); adapter exception or missing durable acknowledgement after dispatch begins (`ActionOutcomeUnknown`, requiring reconciliation); process interruption during dispatch leaves a persisted `DISPATCHING` intent and pre-action checkpoint for startup recovery.

**Invariant:** Every allowed action has a pre-action checkpoint and durable action intent before execution. Action journal records live outside checkpoint-restored roots. A checkpoint is local recovery evidence, not proof that an external action did not occur. Unknown actions are never automatically replayed.
