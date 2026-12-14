# Ablation: Tier 1 `confidence calibration`

- **Component ablated:** `RuntimeKernel._calibration_enabled = False` (disables Platt RMSProp recalibration and mechanical overconfidence revocation in `domain_authorized()`).
- **Test:** `regression/test_t1_confidence_calibration.py::TestTier1ConfidenceCalibration::test_ablation_without_calibration_fails_slope_and_revocation_20_runs` (`N=20` blind runs over 1000 distorted predictions each).
- **Result:** `20/20` runs failed `reliability_slope > 0.70` and failed to revoke overconfident domain authorization.
- **Verdict:** **Load-bearing** (not furniture).
