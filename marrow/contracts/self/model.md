# self/model.md

**Purpose:** Hold what the organism currently believes about itself.

**Signature:** `update(observation)`, `describe() -> text`,
`procedures() -> list[dict]`, `capabilities() -> report`,
`identity_report() -> report`, `identity_snapshot(label="manual") -> snapshot`,
`identity_audit() -> report`

**Inputs:** `observation` — a JSON-native record of the organism's own
behavior and outcomes. It carries a non-empty `kind` and names provenance with
a non-empty `source` id or `episode` value. Each outcome has an op,
predicted/observed effect, executor `ok`, and boolean `task_measured`,
`task_verified`, and `task_success` fields; success requires verification, and
verification requires a measured task.

**Outputs:** `update` returns the new self-model dict; `describe()` returns a
first-person human-readable summary of observed history, current goal,
operation-effect prediction accuracy, verified task-success progress, and
learned procedure count; `procedures()` returns detached parameterized
action-sequence templates. `capabilities()` reports only measured operation
bounds and explicit insufficiency. `identity_report()` identifies selected
goal/active-goal contradictions and does not establish subjective continuity.

**Failure modes:** non-JSON-native observation (`ValueError`); observation
with no identifiable source (`ValueError`); malformed outcome fields or
inconsistent task flags (`ValueError`); malformed procedure evidence (ignored
for learning, never trusted as a procedure); storage or synchronization error
(`OSError`, rolled back by the enclosing tick checkpoint); `describe()` before
any update (returns an explicit "no model yet" text, not an exception).

**Model:** The model lives in `$MARROW_DATA/self_model.json`, written
atomically (staging file, file `fsync`, `os.replace`, and parent-directory
`fsync`). A successful call confirms these system calls completed, not survival
under every filesystem/device power-loss mode. Its fields are
`observations`, `updated`, `kinds`, `last`, `source`, `last_kind`, `skills`,
`procedures`, `research`, `prediction_errors`,
`last_prediction_error_tick`, `prediction_error_ticks`, `goal_last_selected`,
and `goal_ledger`.

Each skill separates operation-effect prediction fields (`attempts`, `correct`,
`accuracy`, `prediction_progress`, `last_correct`) from task fields
(`task_attempts`, `task_successes`, `task_accuracy`, `learning_progress`,
`last_task_success`). A task attempt is counted only when the tick marks an
explicit applicable criterion; task success additionally requires executor
success and a passing criterion. A typed file-content postcondition verifies
the declared file state, not free-form intent, goal value, or sender identity.
An unverified prediction match can improve prediction accuracy but cannot
increase task accuracy or learning progress. Task progress is
`(successes_after / task_attempts_after) - (successes_before / task_attempts_before)`
for a measured task outcome.

Goal-ledger entries track active/completed/abandoned status, creation tick,
measured peak change in task success rate, attempts, stalls, and cumulative
event counts. Two successful-operation prediction mismatches within five ticks
raise a research drive; failed operations and passive clock changes are
excluded by the noisy-TV filter. A rest observation may add a source id even
when a paper fetch failed.

A procedure is induced only from two distinct committed `goal_verified` task
episodes marked `evaluation_authority="curated_catalog"` whose case ids and
typed goals came from the task parser's code-versioned catalog, and whose
ordered operation/argument-key/type structure matches. Sender-authored goals
cannot induce procedures. The current in-process catalog has two exact
file-content cases; it is not an isolated evaluator or a general task oracle.
The model relies on the internal tick calling policy to preserve this metadata;
the marker is not a cryptographic receipt. Scalar argument leaves that vary
across eligible examples become named slots; constant leaves remain fixed.
Procedure ids are stable hashes of the shared structure. A new invocation
must provide every learned slot and a fresh typed goal; its expanded action
passes through the same parser, checkpointed executor, and detached verifier
as an explicit task. Procedure templates are exact structural routines, not
generalized world knowledge or proof of competence outside their observed
example range.

Goal-verified project milestones are stored as external task observations
containing the structured goal, project id, original inbox source, and
milestone index/count/name. They retain sender-supplied authority and cannot
induce procedures. An earlier verified milestone does not establish
completion of its project. `procedures()` and `update` return fresh copies;
`describe()` is pure for a given store and includes learned procedure ids.

The "only the organism writes it" invariant is a calling policy this module
cannot enforce: nothing outside the organism's tick is given a reason to call
`update`, but there is no caller check.

**Invariant:** Prediction accuracy records predicted/observed effect
agreement; task accuracy and learning progress are computed only from outcomes
verified against explicit criteria. Prediction agreement, surprise, or action
count alone never increases task skill. Sender-supplied postcondition success
is not catalog authority and cannot induce a procedure.
