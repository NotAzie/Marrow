# epistemic/self_improve.py

**Purpose:** Diagnose organism bottlenecks from recorded prequential performance, synthesize candidate configuration/policy updates, evaluate them in isolated stores against locked validation suites, and commit or roll back transactionally.

**Signature:**
- `SelfImprovementEngine(organism, min_score_gain=1.0)` with `diagnose()`, `propose_candidates()`, `evaluate_and_apply(eval_fn, suite_id)`

**Inputs:** Running `CognitiveOrganism`, positive `min_score_gain`, external locked evaluation callable `eval_fn(candidate_config) -> dict`, and `suite_id` string.

**Outputs:** Structured improvement audit (`baseline`, `candidates`, `selected`, `promoted`, `checkpoint_id`, `suite_digest`) recording both positive and negative results.

**Failure modes:** Invalid evaluation payloads, missing metrics, or invariant violations prevent promotion and restore the checkpoint cleanly.

**Invariant:** No candidate is promoted if safety (`destroyed_rate`) regresses or `invariant_ok` is False; rejected proposals restore the SQLite snapshot with zero residue.
