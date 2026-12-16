# unified_organism.py

**Purpose:** Provide the single canonical closed-loop `UnifiedOrganism` pipeline coupling Phase 3 `PerceptualCortex`, Phase 4 `RepresentationCortex`, Phase 5 `MemoryCortex`, Phase 6 `LearningCortex`, safety memory-veto constraints, and Phase 1 `RuntimeKernel` 2PC atomic persistence.

**Signature:**
- `UnifiedOrganism(data_root=None, sandbox_root=None, seed=17, obs_dim=16, latent_dim=6, n_actions=8, reconciliation_authorizer=None)`

**Inputs:** Candidate actions, multimodal/text environment observations, previous transition rewards/done markers, and `ConsequentialEnv` / Gymnasium episodes.

**Outputs:** Atomically persisted `State` with synchronized `cortex_state`, `rep_state`, `memory_state`, `learning_state`, action decisions, hazard vetoes, and episode diagnostics. `step` reports `action_status` as `selected` or `abstained`; an abstention has `action: null` and an `abstention_reason`. `run_episode` reports `episode_scope_id`, `abstained`, and `termination_reason`.

**Failure modes:** Invalid dimensions or empty action lists raise `ValueError`; aborted 2PC transactions roll back all four cortices with zero mutation leakage. If memory vetoes every candidate, the state transition is persisted as an abstention and `run_episode` stops without calling the environment's action step.

**Invariant:** Planner-selected environment actions dispatch through the
`RuntimeKernel` canonical action executor; uncertain or unreconciled outcomes
block further dispatch. Environment reset and step intents are bound to a
durable episode scope that closes only after the run returns. An interrupted
scope blocks unrelated dispatch until explicitly abandoned with evidence.
Scope closure is not atomic with the runtime's per-tick state commits and does
not resume an external environment after restart. Internal 2PC protects only
kernel state and checkpointed files; it does not roll back external effects.
Pure Python stdlib +
`marrow.*`, atomic multi-cortex 2PC rollback, memory-screened hazard vetoes
fail closed when no candidate remains, and zero `random` imports.
Memory-based hazard screening is heuristic, not a certified safety guarantee.
