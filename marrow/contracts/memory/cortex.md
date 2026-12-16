# memory/cortex.py

**Purpose:** Unify sensory, working, episodic, semantic, procedural, autobiographical, temporal, associative, retrieval, consolidation, replay, forgetting, reconsolidation, compression, abstraction, concept extraction, false-memory detection, calibrated confidence, memory repair, and identity consistency into a closed-loop `MemoryCortex`.

**Signature:**
- `MemoryCortex(working_capacity=5, vsa_dim=64, seed=17, replay_alpha=0.6, decay_rate=0.5, lability_window=5)`

**Inputs:** Sensory percepts, episodic/semantic/procedural records, queries with optional cue vectors, sleep consolidation triggers, evidence updates during lability windows, and checkpoint state dicts.

**Outputs:** Structured recall hits with confidence intervals, sleep consolidation/abstraction compression reports, forget/repair diagnostics, identity audit reports, and full JSON-serializable `export_state()`/`load_state()`.

**Failure modes:** Corrupted state dicts, invalid ticks, non-finite floats, or tampered autobiographical chains raise `ValueError` or `KeyError`.

**Invariant:** Pure Python stdlib + `marrow.*`, deterministic execution, atomic roundtrip persistence across `RuntimeKernel` 2PC checkpoints, and zero mutation leakage on aborted rollbacks.
