# Ablation: Tier 0 `environmental adaptation`

- **Component ablated:** `RuntimeKernel._adaptation_enabled = False` (replaces `BOCPDTrustEngine` run-length change-point collapse + post-shift staleness exploration with static cumulative empirical mean `alpha / (alpha + beta)`).
- **Test:** `regression/test_t0_environmental_adaptation.py::TestTier0EnvironmentalAdaptation::test_ablation_without_adaptation_fails_within_8_ticks_20_runs` (`N=20` blind runs).
- **Result:** `20/20` runs failed to recover `regime2_best` within `8` post-shift ticks (staying stuck on obsolete `regime1_best` for all 8 ticks due to accumulated Regime 1 history).
- **Verdict:** **Load-bearing** (not furniture).
