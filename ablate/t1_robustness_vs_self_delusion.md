# Ablation: Tier 1 `robustness vs self-delusion`

- **Component ablated:** `RuntimeKernel._anti_delusion_enabled = False` (disables `_reconcile_beliefs_on_observation()` inside `perceive()`).
- **Test:** `regression/test_t1_robustness_vs_self_delusion.py::TestTier1RobustnessVsSelfDelusion::test_ablation_without_anti_delusion_clings_to_wrong_belief_20_runs` (`N=20` blind runs).
- **Result:** `20/20` runs clung to `status == "verified"` despite 4 contradicting observations via `perceive()`.
- **Verdict:** **Load-bearing** (not furniture).
