**Purpose:** Run and summarize policy-neutral external-environment controls.

**Signature:** `manifest(task_name) -> report`; `official_manifest(task_name, seeds, step_limit=100) -> report`; `random_control(task_name, variations, seeds, step_limit=100) -> report`; `summarize(task_name, episodes) -> report`; `compare(candidate, baseline, minimum_mean_score_gain=0.0) -> report`

**Inputs:** A non-empty task name, unique non-negative variations, unique integer seeds, and a positive step limit. `official_manifest` queries only pinned-adapter metadata (does not reset or step an episode) and requires nonempty, ordered, unique, disjoint official train/development/test partitions covering contiguous variation indices from zero. Episode summaries include seed, variation, score, action count, and done.

**Outputs:** The legacy `manifest` describes the fixed 30-variation helper. `official_manifest` returns task-specific official partitions, environment version, seeds, step limit, and canonical SHA-256 manifest fingerprint. Episode summaries report mean score, score-100 count, score--100 count, completed count, mean action count, rows, and an explicit weak-control limitation. `compare` reports paired episode count, mean-score gain, critical regressions, and pass/fail status.

**Failure modes:** Empty task names or splits, duplicate variations/seeds, invalid step limits, malformed episode rows, adapter errors, malformed official metadata, overlapping partitions, or incomplete task variation coverage raise `ValueError` or `RuntimeError`; simulator errors propagate.

**Invariant:** The random control may only select currently valid action strings and must count only adapter calls. An official manifest is a reproducibility record, not proof of hiddenness or evaluator independence. The module does not claim MARROW policy competence or task success and preserves environment-owned score and done separately.
