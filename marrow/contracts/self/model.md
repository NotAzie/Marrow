# self/model.md

**Purpose:** Hold what the organism currently believes about itself.

**Signature:** `update(observation)`, `describe() -> text`

**Inputs:** `observation` — a JSON-native record of the organism's own behavior and outcomes (an episode id, a metric sample, a verdict, a critic note). It carries a non-empty `kind` (that is how observations group) and names its provenance with a non-empty `source` id or an `episode` value. Each outcome has an op, predicted/observed effect, executor `ok`, and boolean `task_measured`, `task_verified`, and `task_success` fields; success requires verification, and verification requires a measured task.

**Outputs:** `update` returns the new self-model dict; `describe()` returns a first-person human-readable summary of observed history, current goal, operation-effect prediction accuracy, and verified task-success progress.

**Failure modes:** non-JSON-native observation (ValueError); observation with no identifiable source (ValueError); malformed outcome fields or inconsistent task flags (ValueError); `describe()` before any update (returns an explicit "no model yet" text, not an exception).

**Model:** the model lives in `$MARROW_DATA/self_model.json`, written atomically (staging file, `fsync`, `os.replace`) as `{observations, updated, kinds, last, source, last_kind, skills, research, prediction_errors, last_prediction_error_tick, prediction_error_ticks, goal_last_selected, goal_ledger}`. Each skill separates operation-effect prediction fields (`attempts`, `correct`, `accuracy`, `prediction_progress`, `last_correct`) from task fields (`task_attempts`, `task_successes`, `task_accuracy`, `learning_progress`, `last_task_success`). A task attempt is counted only when the tick marks an explicit applicable criterion; task success additionally requires executor success and a passing independent criterion. An unverified prediction match can improve prediction accuracy but cannot increase task accuracy or learning progress. Task progress is `(successes_after / task_attempts_after) - (successes_before / task_attempts_before)` for a measured task outcome. Goal ledger entries track active/completed/abandoned status, creation tick, the measured peak change in task success rate, attempts, stalls, and cumulative event counts. Two successful-operation prediction mismatches within five ticks raise a research drive; failed operations and passive clock changes are excluded by the noisy-TV filter. A rest observation may add a source id even when a paper fetch failed. `describe()` uses recorded evidence only. `update` returns a fresh copy, and `describe()` is pure for a given store.

The "only the organism writes it" invariant is a calling policy this module cannot enforce: there is no caller check, and the honest statement of it is that nothing outside the organism's tick is given a reason to call `update`.

**Invariant:** Only the organism writes it. `self/model.py` is written solely from inside the organism's own tick — never by the human, never by an outside tool — and no read path (`describe`) mutates it. Prediction accuracy records predicted/observed effect agreement; task accuracy and learning progress are computed solely from independently verified task outcomes. Prediction agreement, surprise, or action count alone never increases task skill.
