# envs/scienceworld_env.py

**Purpose:** Wrap the optional ScienceWorld simulator adapter into the `ConsequentialEnv` Gymnasium interface with deterministic factored state parsing.

**Signature:**
- `parse_scienceworld_observation(task_description, observation_text, valid_actions) -> tuple[dict, tuple]`
- `ScienceWorldConsequentialEnv(task_name="test-conductivity-of-unknown-substances", step_limit=50)` with `reset(seed=None, options=None)`, `step(action)`, `step_result(action)`, `legal_actions()`, `oracle_metrics()`, `close()`

**Inputs:** Non-empty `task_name`, `step_limit >= 1`, valid `variation >= 0`, and exact action strings from `legal_actions()`.

**Outputs:** Structured `Observation` with factored predicates (`room`, `inventory`, `valid_verb`, `object_visible`) and authoritative simulator score/termination.

**Failure modes:** Missing `scienceworld` package, invalid variation, or illegal action raises `RuntimeError` or `ValueError`.

**Invariant:** Never accesses `gold_action_sequence` or `test` split metadata during episode execution; simulator score remains strictly external.
