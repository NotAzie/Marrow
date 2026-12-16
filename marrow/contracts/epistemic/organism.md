# epistemic/organism.py

**Purpose:** Integrate SQLite WAL memory, fixed-sign homeostatic drives, factored hypotheses, MDL abstraction, causal/Z3 safety, Pearl structural counterfactuals, adaptive change-point/collusion trust, and EPCP planning into one persistent autonomous organism.

**Signature:**
- `CognitiveOrganism(db_path=None, seed=7, epistemic_weight=60.0, shrinkage_c=0.12, mdl_kappa=0.75, use_mdl=True, planner_mode="epcp", use_bayesian_trust=True)` with `run_episode(env, variation=0, regime="train", learn=True, step_limit=20)`, `consolidate()`, `explain_counterfactual(factual_trace, pre_features, alt_action)`, `persist()`, `snapshot()`, `restore(checkpoint_id)`, `diagnostics()`, `close()`

**Inputs:** `ConsequentialEnv` instance, integer `variation >= 0`, regime label, and configuration hyperparameters.

**Outputs:** Episode result summary (`external_score`, `solved`, `destroyed`, `steps`, `actions`, `preq_brier`, `abstained`) and consolidated diagnostics.

**Failure modes:** Invalid `planner_mode` (must be `"epcp"`, `"thompson"`, or `"unified"`), negative hyperparameters, or stepping unclosed/invalid environments raise `ValueError`.

**Invariant:** Learning (`learn=False`) never mutates `CognitiveStore`, hypotheses, skills, or source reliability during held-out evaluation. `persist()` stores the active planner RNG state alongside the learned records, allowing that planner stream to resume after reopening the same database. The unified planner's derived transition, sensor, and decision-alignment tables are not yet restored from SQLite and remain a known persistence gap.
