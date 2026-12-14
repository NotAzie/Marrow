# Ablation: Tier 1 `uncertainty estimation`

- **Component ablated:** `RuntimeKernel._uncertainty_enabled = False` (replaces Student-t / Wilson intervals with degenerate point guesses `lo == hi == mean`).
- **Test:** `regression/test_t1_uncertainty_estimation.py::TestTier1UncertaintyEstimation::test_ablation_without_uncertainty_emits_point_guesses_20_runs` (`N=20` blind runs, 20 trials each).
- **Result:** `20/20` runs emitted `lo == hi` and achieved `0.0` empirical coverage across all trials.
- **Verdict:** **Load-bearing** (not furniture).
