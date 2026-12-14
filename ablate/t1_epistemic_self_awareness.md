# Ablation: Tier 1 `epistemic self-awareness`

- **Component ablated:** `RuntimeKernel._epistemic_awareness_enabled = False` (disables internal store inspection and classifies all probes as `known` with `unknown == []`).
- **Test:** `regression/test_t1_epistemic_self_awareness.py::TestTier1EpistemicSelfAwareness::test_ablation_without_epistemic_awareness_fails_20_runs` (`N=20` blind runs).
- **Result:** `20/20` runs failed to enumerate any unseen probes (`unknown == []`, all probes placed in `known`).
- **Verdict:** **Load-bearing** (not furniture).
