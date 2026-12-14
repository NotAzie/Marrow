# Evidence: Tier 1 `predictive calibration`

- **Capability:** `predictive calibration` (prequential NLL, PIT uniformity, and calibrated predictive intervals)
- **Tier:** Tier 1
- **Status:** `FUNCTIONAL`
- **Belief:** [beliefs/t1_predictive_calibration.md](beliefs/t1_predictive_calibration.md)
- **Ablation:** [ablate/t1_predictive_calibration.md](ablate/t1_predictive_calibration.md)
- **Regression Test:** [regression/test_t1_predictive_calibration.py](regression/test_t1_predictive_calibration.py)

## Blind Run Results
- **Runs:** `20/20` passed (`test_prequential_nll_pit_and_90pct_coverage_20_runs`, alternating overconfident `true_scale > 1` and underconfident `true_scale < 1`, achieving `coverage90 in [0.80, 0.97]`, `pit_mean in [0.42, 0.58]`, `pit_var in [0.055, 0.115]`, beating raw NLL, persisting in `state.self_model["predictive_cal"]` and SQLite `hypotheses` across cold restart), `test_edge_cases_extreme_scales_and_lru_cleanup` passed, and `20/20` ablation failures (`test_ablation_without_predictive_calibration_fails_20_runs`).
- **Conformance:** `15/15` OK in `marrow.tests.test_conformance` under `-W error::ResourceWarning`.
- **Prior probability:** `0.85`
- **Observed outcome:** `1.0`
- **Brier score:** `(0.85 - 1.0)^2 = 0.0225`

## Adversarial / Reviewer Objections & Resolution
- **Reviewer `99ffccbf` (`failures/012_predictive_calibration_review.md`):** Exposed `1e-200`/`1e200` NLL domain/overflow edge cases when disabled, fixed `z^2` cap (`100.0`) & `0.1` scale floor, in-sample `z` bias, orphaned SQLite `hypotheses` on LRU eviction, one-sided scale testing, and missing PIT variance. All 7 fixed; `99ffccbf` issued **PASS**.

## Remaining Unproven
- `predictive calibration` is `FUNCTIONAL` (not `ROBUST`): assumes approximately Gaussian residual symmetry around the recalibrated mean; skewed or multi-modal residual distributions would require quantile/conformal calibration.
