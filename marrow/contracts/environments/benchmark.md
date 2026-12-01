**Purpose:** Run and summarize policy-neutral external-environment controls.

**Signature:** `manifest(task_name) -> report`; `random_control(task_name, variations, seeds, step_limit=100) -> report`; `summarize(task_name, episodes) -> report`; `compare(candidate, baseline, minimum_mean_score_gain=0.0) -> report`

**Inputs:** A non-empty task name, unique non-negative variations, unique integer seeds, and a positive step limit. Episode summaries include seed, variation, score, action count, and done.

**Outputs:** Mean score, score-100 count, score--100 count, completed count, mean action count, rows, and an explicit weak-control limitation. `compare` reports paired episode count, mean-score gain, critical regressions, and pass/fail status.

**Failure modes:** Empty task names or splits, duplicate variations/seeds, invalid step limits, malformed episode rows, and adapter errors propagate.

**Invariant:** The random control may only select currently valid action strings and must count only adapter calls. It does not claim MARROW policy competence or task success. It preserves environment-owned score and done separately.
