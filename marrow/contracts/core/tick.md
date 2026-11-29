# core/tick.py

**Purpose:** Drive one full organism cycle from a state to its successor state.

**Signature:** `run_tick(state) -> state`

**Inputs:** `state` — a `core/state.py` `State`.

**Outputs:** A new `State` representing the same organism after one tick: `tick` advanced by exactly 1, drives updated, goal queue updated, memory written through `memory/`, results of the cycle logged.

**Failure modes:** any stage raising propagates after `hands/rollback.py` has undone the tick's checkpoints; this includes `KeyboardInterrupt` and other `BaseException` interruptions after step checkpoints have been recorded. The caller receives the error and the pre-tick state is still restorable; a stage exceeding the tick timeout trips `body/watchdog.py` rather than hanging.

**Model:** each stage uses only implemented modules:

1. **perceive** — save a whole-tick checkpoint before calling `senses/user.py` `pending()`, because consuming an inbox message writes its read flag. The checkpoint makes that perception mutation reversible if any later stage fails.
2. **appraise** — decay time-based drives over the configured `MARROW_DT_MULTIPLIER`, add the fixed energy cost of a work cycle, and keep the safety deficit at a 0.55 homeostatic floor. Scale curiosity homeostasis by elapsed simulated time and signed learning progress; raw surprise is never the reward. Raise a research drive only after two successful-operation prediction mismatches in the last five ticks. Failed operations and passive clock changes do not count as prediction errors.
3. **plan** — refresh goals, merge with the queue, then rank by signed success-rate change times reversibility over cost, using deficit as a tie-breaker. Winner-take-most is overridden only when a goal reaches its eight-tick novelty deadline. Goal note path cadence refines with recorded observations, from one slot per eight ticks to one per tick, and wraps within 64 slots.
4. **dry_run** — `cognition/plan.py` `dry_run`, which changes nothing.
5. **act** — each step through `hands/exec.py`, collecting every checkpoint id it returns.
6. **observe** — the observed outcomes plus what was perceived, as one artifact. It excludes plan steps and dry-run trace objects so no mutable planning input crosses into verification.
7. **verify** — `cognition/verify.py` against the two default criteria (`exists`, `json_native`) plus operation-contract criteria when supported. Successful `write`, `compose_file`, and `append` actions receive `file_content`, with expected final bytes derived from the requested text and, for append, the file bytes captured immediately before that action. A successful `split_file` action receives `file_split`, with source bytes captured immediately before that action; a successful `run_test` action receives a detached copy of its declared check DSL as `filesystem_checks`. The verifier independently re-reads current sandbox files and compares them with reported operations and the expected content.
8. **commit_or_rollback** — commits if all applicable criteria pass and the base artifact action succeeded. A failed optional action is locally rolled back and logged; a successful action whose independently checked task contract fails rolls back the tick.
9. **log** — append the tick, goal lifecycle events, positive measured-progress events, action subjects and their episodic `context` references, outcomes, before/action/after world transitions, claims, notes, and checkpoint ids. Goal progress is the observed change in that operation's cumulative success rate across attempts, computed from prior attempts/correct counts and the current predicted/observed result. A positive progress event records the goal id and exact delta while the goal is active. Update the self-model with goal status/visit times and action prediction outcomes. World transition records are learned from the pre-action and post-action sandbox snapshots and the actual executor result; they are included in the same append-only episode so the outer tick checkpoint rolls them back together. If the model cannot inspect a path because the sandbox refuses it, the record contains an explicit `outside_sandbox` capture marker and execution proceeds to the executor's refusal handling.

`TICK_TIMEOUT_SECONDS` (5.0) is checked between stages: exceeding it calls `watchdog.trip("tick_timeout")` and raises rather than letting the tick hang. The stop record is read before arming (`watchdog._stop`), because the watchdog's pinned two-function signature cannot tell a fresh tick from a stopped organism — that private read is the one place this module reaches past a public API, and it is why refusing a stopped tick lives here rather than in `body/watchdog.py`. The input `State` is never mutated: the successor is a new `State` with `tick + 1`, the decayed drives, and the ranked queue.

**Invariant:** Order is perceive, appraise, plan, dry_run, act, observe, verify, commit_or_rollback, log. Never reordered. No stage is skipped, and `commit_or_rollback` runs exactly once per tick, on both the success and failure paths, including interruption cleanup. The verifier receives only the observed artifact and detached criteria, never planner reasoning, plan steps, dry-run trace, or a mutable object also handed to `cognition/plan.py`. Curiosity homeostasis depends on measured prediction-learning progress, never raw surprise or action count.
