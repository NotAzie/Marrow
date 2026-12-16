# epistemic/organism.py

**Purpose:** Integrate SQLite WAL memory, fixed-sign homeostatic drives, factored hypotheses, MDL abstraction, causal/Z3 safety, Pearl structural counterfactuals, adaptive change-point/collusion trust, and EPCP planning into one persistent autonomous organism.

**Signature:**
- `CognitiveOrganism(db_path=None, seed=7, epistemic_weight=60.0, shrinkage_c=0.12, mdl_kappa=0.75, use_mdl=True, planner_mode="epcp", use_bayesian_trust=True, reconciliation_authorizer=None)` with `run_episode(env, variation=0, regime="train", learn=True, step_limit=20)`, `consolidate()`, `explain_counterfactual(factual_trace, pre_features, alt_action)`, `persist()`, `snapshot()`, `restore(checkpoint_id)`, `diagnostics()`, `close()`

**Inputs:** `ConsequentialEnv` instance, integer `variation >= 0`, regime label, and configuration hyperparameters.

**Outputs:** Episode result summary (`episode_id`, `episode_scope_id`, `external_score`, `solved`, `destroyed`, `steps`, `actions`, `preq_brier`, `abstained`) and consolidated diagnostics including minimal unresolved-action and open-scope metadata.

**Failure modes:** Invalid `planner_mode` (must be `"epcp"`, `"thompson"`, or `"unified"`), negative hyperparameters, or stepping unclosed/invalid environments raise `ValueError`.

**Invariant:** Environment resets and planner-selected actions dispatch through the canonical action executor and are bound to a durable episode scope; unresolved actions or prior open scopes block new episodes. Learning (`learn=False`) never mutates `CognitiveStore`, hypotheses, skills, or source reliability during held-out evaluation, though the separate action journal records the actual environment interaction. Each learned episode appends its transition rows and replayable experience together with runtime/planner state and a commitment in one SQLite transaction before marking its action scope complete. Failed persistence reloads the last committed in-memory state and surfaces the error. Reopening restores the planner RNG, runtime counters, drives, trust, and learned records; unified-world transition, sensor, and decision-alignment tables are rebuilt from the experience journal. Exact action traces matched in the tested warm/restart seed matrix. Scope completion and learning persistence are not atomic across the separate databases; interrupted scopes are visible but require explicit evidence-bearing abandonment rather than automatic environment resumption. Replay latency grows with retained experience, and adapter-specific external-world reconciliation remains incomplete.
