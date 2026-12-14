# Ablation: Tier 1 `predictive calibration`

- **Component ablated:** `RuntimeKernel._predictive_calibration_enabled = False` (disables online inverse-variance weighted bias and standardized-residual scale recalibration).
- **Test:** `regression/test_t1_predictive_calibration.py::TestTier1PredictiveCalibration::test_ablation_without_predictive_calibration_fails_20_runs` (`N=20` blind runs across both overconfident and underconfident scales).
- **Result:** `20/20` runs fell outside calibrated `[0.80, 0.97]` `90%` predictive coverage.
- **Verdict:** **Load-bearing** (not furniture).
