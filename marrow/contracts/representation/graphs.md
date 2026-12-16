# representation/graphs.py

**Purpose:** Provide typed `KnowledgeGraph` (`semantic graphs`, `causal graphs`, `hierarchical representations`), similarity-indexed `EpisodicTraceStore` (`episodic traces`), and behavioral bisimulation `StateAbstractor` (`abstractions`).

**Signature:**
- `KnowledgeGraph()`
- `EpisodicTraceStore(max_traces=512)`
- `StateAbstractor(bucket_width=0.25)`

**Inputs:** Typed relation triples `(src, rel, dst)` across hierarchical levels (`0..3`), interventional causal edges from `epistemic/causal.py`, episode trajectory steps `(pre_vec, action_sym, post_vec, outcome, solved)`, and continuous/factored state descriptors.

**Outputs:** Attributed graph queries, multi-hop paths, taxonomic closures, exact Bayes-Ball d-separation verdicts (`is_d_separated`), k-NN + subsequence episodic recalls, and quantized/bisimulation state equivalence classes.

**Failure modes:** Cyclic `is_a`/`part_of` hierarchy insertions, missing edge nodes where strict checks require existence, negative/invalid capacities or bucket widths, or non-finite latent vectors raise `ValueError`.

**Invariant:** Hierarchy edges (`is_a`, `part_of`) remain strictly acyclic (DAG), causal d-separation distinguishes collider activation vs fork/chain blocking identically to Pearl Bayes-Ball semantics, and memory stores respect bounded capacities.
