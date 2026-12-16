# unified_organism.py

**Purpose:** Provide the single canonical closed-loop `UnifiedOrganism` pipeline coupling Phase 3 `PerceptualCortex`, Phase 4 `RepresentationCortex`, Phase 5 `MemoryCortex`, Phase 6 `LearningCortex`, safety memory-veto constraints, and Phase 1 `RuntimeKernel` 2PC atomic persistence.

**Signature:**
- `UnifiedOrganism(data_root=None, sandbox_root=None, seed=17, obs_dim=16, latent_dim=6, n_actions=8)`

**Inputs:** Candidate actions, multimodal/text environment observations, previous transition rewards/done markers, and `ConsequentialEnv` / Gymnasium episodes.

**Outputs:** Atomically persisted `State` with synchronized `cortex_state`, `rep_state`, `memory_state`, `learning_state`, action decisions, hazard vetoes, and episode diagnostics.

**Failure modes:** Invalid dimensions or empty action lists raise `ValueError`; aborted 2PC transactions roll back all four cortices with zero mutation leakage.

**Invariant:** Pure Python stdlib + `marrow.*`, atomic multi-cortex 2PC rollback, memory-screened hazard vetoes, and zero `random` imports.
