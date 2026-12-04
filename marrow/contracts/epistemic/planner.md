# epistemic/planner.py

**Purpose:** Select actions and options under the Epistemic-Pragmatic Compression Progress (EPCP) objective with permutation/shrinkage-gated Expected Information Gain (H2a) and a Thompson-sampling comparator (H2b).

**Signature:**
- `binary_entropy(p) -> float`
- `expected_information_gain(prior_p, likelihood_true, likelihood_false) -> float`
- `EPCPPlanner(epistemic_weight=45.0, shrinkage_c=0.18, risk_penalty=150.0, seed=7)` with `select_action(observation, legal_actions, context)`
- `ThompsonPlanner(seed=7)` with `select_action(observation, legal_actions, context)`

**Inputs:** Structured `Observation`, non-empty `legal_actions`, and `context` dict holding belief posterior, hypothesis engine, causal safety check, and drive state.

**Outputs:** Selected legal action string plus explicit score decomposition (`pragmatic`, `eig_raw`, `eig_gated`, `risk`, `total_score`, `abstained_guess`).

**Failure modes:** Empty `legal_actions` or invalid parameters raise `ValueError`.

**Invariant:** Selection always returns a member of `legal_actions` and respects Z3 `"unsafe"` vetoes when safe or reversible probe actions exist.
