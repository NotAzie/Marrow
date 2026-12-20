# representation/cortex.py

**Purpose:** Unify `SymbolicSpace`, `LatentSpace`, `SymbolTable`, `ConceptSpace`, `KnowledgeGraph`, `EpisodicTraceStore`, `StateAbstractor`, `SchemaLibrary`, and `ProcedureInducer` into a deterministic closed-loop `RepresentationCortex`.

**Signature:**
- `RepresentationCortex(latent_dim=6, vsa_dim=512, seed=17, max_traces=512)`

**Inputs:** Phase 3 `PerceptualCortex` (`ScenePercept`) frames, natural language clauses, episode trajectories, schema queries, and checkpointed state dicts.

**Outputs:** Structured `RepState` bundle containing updated VSA/SSP compositional scene codes, latent projection + OOD residual, grounded symbols/concepts, persistent semantic/causal/hierarchical graph updates, bisimulation state codes, matched schemas/procedures, `belief_entities` relational projections via `project_belief_entities()`, and JSON-native `export_state()`/`load_state()`.

**Failure modes:** Non-finite state inputs or schema violations raise `ValueError`.

**Invariant:** Pure Python stdlib + `marrow.*`, deterministic state evolution, full JSON roundtrip persistence across `RuntimeKernel` 2PC checkpoints, and zero mutation leakage across aborted rollbacks.
