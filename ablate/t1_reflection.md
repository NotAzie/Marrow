# Ablation: Tier 1 `reflection`

- **Component ablated:** `RuntimeKernel._reflection_enabled = False` (disables post-episode failure diagnosis and `reflection_policy` adaptation in `reflect_episode()`).
- **Test:** `regression/test_t1_reflection.py::TestTier1Reflection::test_ablation_without_reflection_repeats_failure_20_runs` (`N=20` blind runs).
- **Result:** `20/20` runs emitted `changed == False`, `process_change is None`, and left `reflection_policy` absent from `state.self_model`.
- **Verdict:** **Load-bearing** (not furniture).
