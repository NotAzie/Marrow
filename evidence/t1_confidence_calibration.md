# Evidence: Tier 1 `confidence calibration`

- **Capability:** `confidence calibration` ("reliability slope > 0.7 over 1000 predictions" + mechanical overconfidence revocation)
- **Tier:** Tier 1
- **Status:** `FUNCTIONAL`
- **Belief:** [beliefs/t1_confidence_calibration.md](beliefs/t1_confidence_calibration.md)
- **Ablation:** [ablate/t1_confidence_calibration.md](ablate/t1_confidence_calibration.md)
- **Regression Test:** [regression/test_t1_confidence_calibration.py](regression/test_t1_confidence_calibration.py)

## Blind Run Results
- **Runs:** `20/20` passed (`test_reliability_slope_over_1000_predictions_and_revocation_20_runs`, achieving `reliability_slope > 0.70` and `ece < 0.08` over `1000+` prequential predictions, mechanically revoking `select_adaptive_action()` to `"abort_uncalibrated_domain"` on Phase 1 overconfidence, and restoring after recalibration across cold `RuntimeKernel` restart), `test_validation_and_lru_across_restart` passed (`NaN`/`inf`/`bool`/out-of-range/malformed inputs + `last_seq` LRU across `sort_keys=True`), and `20/20` ablation failures (`test_ablation_without_calibration_fails_slope_and_revocation_20_runs`).
- **Conformance:** `15/15` OK in `marrow.tests.test_conformance` under `-W error::ResourceWarning`.
- **Prior probability:** `0.85`
- **Observed outcome:** `1.0`
- **Brier score:** `(0.85 - 1.0)^2 = 0.0225`

## Adversarial / Reviewer Objections & Resolution
- **Reviewer `ded6fe0e` (`failures/011_confidence_calibration_review.md`):** Exposed un-wired `domain_authorized` action gating, `NaN`/`inf`/`bool` clamping and `TypeError` input edge cases, `sort_keys=True` LRU order loss, zero `gap` hysteresis at `0.08`, monotonic AdaGrad freeze, undecayed cumulative bins, and ablation reporting inconsistency. All fixed; `ded6fe0e` issued **PASS**.

## Remaining Unproven
- `confidence calibration` is `FUNCTIONAL` (not `ROBUST`): 2-parameter Platt scaling assumes a monotonic sigmoidal distortion; non-monotonic miscalibration curves would require isotonic/histogram binning.
