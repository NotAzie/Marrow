# Ablation: Tier 1 `metacognition`

- **Component ablated:** `RuntimeKernel._metacognition_enabled = False` (disables online pre-commit error prediction and selective abstention in `metacognitive_commit()`).
- **Test:** `regression/test_t1_metacognition.py::TestTier1Metacognition::test_ablation_without_metacognition_fails_20_runs` (`N=20` blind runs).
- **Result:** `20/20` runs emitted constant `0.0` error predictions (`AUROC <= 0.55`) and committed blindly on `40/40` trials with zero selective abstention.
- **Verdict:** **Load-bearing** (not furniture).
