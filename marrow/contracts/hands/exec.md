# hands/exec.md

**Purpose:** Be the only path by which the organism changes anything.

**Signature:** `run(step, state) -> result`

**Inputs:** `step` — one step record from `cognition/plan.py`: `op`, `args`, expected `effect`; `state` — a `core/state.py` `State` whose `tick` is current.

**Outputs:** `result` — dict with `ok` (bool), `checkpoint_id` (the id taken before every allowed action), `observed` (what the step actually did), and `error` (None when `ok`).

**Operations:** In addition to `read`, `write`, `append`, and `mkdir`, implement `delete`, `move`, `list`, `grep`, `fetch_url`, `search_papers`, `fetch_paper`, `extract_claims`, `assert_belief`, `contradict_belief`, `run_shell`, `run_test`, `compose_file`, `split_file`, `diff`, `journal`, `ask_user`, and `rest`. Filesystem inputs are confined by `hands/sandbox.py`; file writes/deletes/moves, data-store mutations, and queued user questions can be undone by the returned checkpoint. `run_shell` uses an internal fixed command interpreter and never launches arbitrary code or a process. `run_test` accepts only a JSON test-check DSL (`exists`, `contains`, `equal_files`). `ask_user` only queues a question in the outbox; it does not send it.

**Observed effects:** `observed["effect"]` is a stable action label; filesystem paths appear in `observed["path"]` or source/destination fields. A write compares existing bytes: it reports `created` if absent, `unchanged` if bytes match, and `updated` if bytes differ. `cognition/plan.py` predicts these same outcomes so `cognition/critic.py` can measure its prediction accuracy rather than count repeated overwrites as new creation.

**Model:** `run` validates the operation and all path inputs, confines them, then takes a checkpoint before executing every allowed verb, including reads and queries. It spends one budget unit for persistent changes (`write`, `append`, `mkdir`, `delete`, `move`, `fetch_url`, `fetch_paper`, `assert_belief`, `compose_file`, `split_file`, `journal`, `ask_user`, `rest`); read-only inspection/query verbs are checkpointed but cost no budget. Network reads have fixed timeouts/size limits in the senses. File create/update/delete/move/append operations and internal data-store changes occur only after checkpoint. A repeated identical write reports `file unchanged` and does not rewrite bytes. `run_shell` parses one command with `shlex`, rejects shell metacharacters, and dispatches only to internal implementations of `pwd`, `echo`, `ls`, `cat`, `grep`, and `diff`; it does not use `shell=True`, subprocess, or host commands. `run_test` evaluates finite JSON checks over confined files. `rest` runs the real checkpoint-gated memory sleep pass; full budget recovery and source research happen during a lifecycle rest transition. An ordinary failure returns `ok=False` with the checkpoint id for caller rollback. A process-level interruption after a checkpoint is locally rolled back and re-raised, including removal of the checkpoint itself.

**Failure modes:** op not permitted or any filesystem path outside the sandbox (PermissionError before checkpoint); malformed arguments, shell syntax, or unsupported test check (ValueError before checkpoint); checkpoint cannot be written (RuntimeError, step never runs); ordinary failure during the step (result with `ok=False` and the checkpoint id, left for `hands/rollback.py`); `BaseException` during an action (rollback and re-raise; rollback failure raises RuntimeError chained from the interruption).

**Invariant:** Every allowed action is checkpointed BEFORE it runs. No operation executes until `hands/checkpoint.py` has returned a valid id, and an op with no checkpoint id ahead of it is refused. An interrupted action leaves its pre-step data, sandbox, budget and checkpoint set intact.
