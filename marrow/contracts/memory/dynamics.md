# memory/dynamics.py

**Purpose:** Implement ACT-R temporal activation, Ebbinghaus stability decay, continuous Hopfield association, spreading activation, hybrid retrieval, prioritized replay, CLS consolidation/compression/abstraction, forgetting, and labile reconsolidation.

**Signature:**
- `tokenize_stemmed(text)`
- `base_level_activation(access_ticks, current_tick, decay=0.5)`
- `ebbinghaus_retention(elapsed_ticks, stability=10.0, decay=0.5)`
- `TemporalIndex(stability_gain=0.35)`
- `AssociativeHopfield(dim=64, beta=8.0, max_patterns=512)`
- `SpreadingGraph()`
- `HybridRetriever(k1=1.5, b=0.75)`
- `PrioritizedReplayBuffer(capacity=512, alpha=0.6)`
- `ConsolidationEngine(min_support=2)`
- `ForgettingPolicy(decay=0.5, interference_weight=0.25, floor=0.12)`
- `ReconsolidationEngine(lability_window=5, unlock_pe_threshold=0.75)`

**Inputs:** Stemmed queries, dense normalized cue vectors, episodic records with prediction error/salience, associative graphs, and retrieval-gated reconsolidation evidence.

**Outputs:** Ranked recall lists with per-signal attribution and negation guards, Hopfield attractor completions, extracted concepts/abstractions with compression telemetry, retention/prune sets, and versioned reconsolidation audit trails.

**Failure modes:** Invalid dimensions, zero-norm vectors, future access ticks, non-finite floats, or unknown reconsolidation targets raise `ValueError` or `KeyError`; non-labile mutations return `locked_not_labile`.

**Invariant:** Pure Python stdlib + `marrow.core.rng.Rng`, deterministic replay sampling, bounded activations, and immutable revision chains on reconsolidated facts.
