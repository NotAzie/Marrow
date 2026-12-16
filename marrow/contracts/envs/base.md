# envs/base.py

**Purpose:** Define the Gymnasium-compatible environment boundary separating agent-visible observations from external verifier ground truth.

**Signature:**
- `Observation(env_id, variation, step, text, entities, predicates, legal_actions, metadata)`
- `StepResult(observation, reward, external_score, terminated, truncated, info)`
- `ConsequentialEnv` (subclass of `gymnasium.Env`) with `reset(seed=None, options=None)`, `step(action)`, `legal_actions()`, `oracle_metrics()`

**Inputs:** Non-empty `env_id`, integer `variation >= 0`, string `action` from `legal_actions()`.

**Outputs:** Structured `Observation` and `StepResult` records; external ground truth never leaks into `Observation.predicates` or `Observation.entities`.

**Optional action-risk metadata:** Environments may expose `metadata["action_risk_profiles"]`, a mapping from legal action verbs to `"observation"`, `"bounded"`, `"irreversible"`, `"terminal"`, or `"unknown"`. These labels describe visible action consequences, not hidden preconditions or safety guarantees. Missing profiles are treated as unknown by planners.

**Failure modes:** Illegal action strings, invalid seeds/variations, or stepped terminated episodes raise `ValueError` or `RuntimeError`.

**Invariant:** `Observation` contains zero hidden ground-truth labels; the external verifier (`external_score`, `terminated`) is strictly authoritative and unspoofable by the agent.

**Action lifecycle:** Organism-driven resets and steps pass through
`EnvironmentActionAdapter` and the durable action executor. Environments may
implement `reconcile_reset(seed, options, action_id)` and
`reconcile_action(action, action_id)` to provide authoritative recovery
evidence. Missing hooks leave an uncertain external outcome blocked; they do
not authorize a retry or establish exactly-once execution.
