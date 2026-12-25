# learning/continual.py

**Purpose:** Implement continual/lifelong consolidation via Elastic Weight Consolidation plus task-balanced deterministic reservoir replay and optional task-conditioned linear readouts over shared hidden representations (`ContinualLearner`), and validation-gated transactional self-improvement with atomic rollback (`SelfImprovingLearner`).

**Signature:**
- `ContinualLearner(input_dim, hidden_dim=16, output_dim=1, task="classification", lr=0.08, ewc_lambda=25.0, replay_capacity=256, seed=17)`
- `SelfImprovingLearner(min_val_gain=0.01)`
- `CurriculumGenerator(ema_alpha=0.35, low_thresh=0.15, high_thresh=0.88)` with `record(task_id, success)`, `select_next(candidate_tasks)`

**Inputs:** Sequential labeled domain tasks, disjoint training and validation sample splits, and optional candidate hyperparameter configs.

**Outputs:** Consolidated models, forgetting/backward-transfer reports, validation diagnostics, and promoted/rolled-back improvement logs.

**Failure modes:** Empty tasks/splits, non-finite hyperparameters, or invalid state dicts raise `ValueError`; degraded optimization candidates trigger strict snapshot rollback.

**Invariant:** Pure Python stdlib + `marrow.*`, Fisher anchor accumulation with seeded replay, and zero-regression held-out promotion gating.
