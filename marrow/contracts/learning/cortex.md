# learning/cortex.py

**Purpose:** Unify all 17 Phase 6 learning mechanisms into a deterministic, JSON-serializable `LearningCortex` integrated with `RuntimeKernel`.

**Signature:**
- `LearningCortex(obs_dim=8, latent_dim=4, n_actions=4, n_clusters=4, seed=17)`

**Inputs:** Observation transition tuples, support shots, unlabeled active-learning candidate pools, validation splits, and checkpoint state dicts.

**Outputs:** Step-level clustering, CPC contrastive, TD/A2C, supervised, and causal updates; active queries; self-improvement reports; and atomic `export_state()`/`load_state()`.

**Failure modes:** Malformed sub-store states, non-finite inputs, or dimension mismatches raise `ValueError` without partial mutation.

**Invariant:** Pure Python stdlib + `marrow.*`, atomic staged `load_state()`, zero `random` imports, and reversible 2PC kernel persistence.
