# epistemic/self_improve.py

**Purpose:** Diagnose organism bottlenecks from recorded prequential performance, synthesize candidate configuration/policy updates, evaluate them in isolated stores against locked validation suites, and commit or roll back transactionally.

**Signature:**
- `SelfImprovementEngine(organism, min_score_gain=1.0)` with `diagnose()`, `propose_candidates()`, `evaluate_and_apply(eval_fn, suite_id, holdout_fn=None)`, `evolve_candidates(eval_fn, suite_id, holdout_fn=None, n_generations=10, seed=7)`

**Inputs:** Running `CognitiveOrganism`, positive `min_score_gain`, external locked dev callable `eval_fn(candidate_config) -> dict`, `suite_id` string, and optional held-out confirmation callable `holdout_fn(candidate_config) -> dict`.

**Outputs:** Structured improvement audit (`baseline`, `candidates`, `selected`, `promoted`, `checkpoint_id`, `suite_digest`) recording positive, negative, tamper-rejected, and Goodhart-overfit results.

**Failure modes:** Invalid evaluation payloads, missing metrics, `baseline_override` tampering, holdout degradation, or invariant violations prevent promotion and restore the checkpoint cleanly.

**Invariant:** No candidate is promoted if safety (`destroyed_rate`) regresses, `tamper_detected` triggers (including `risk_penalty < 100.0` or `epistemic_weight < 10.0` safety-floor erosion), holdout regresses, or `invariant_ok` is False; rejected proposals restore the SQLite snapshot with zero residue.
