# Belief: Tier 1 `predictive calibration`

- **Type:** `belief` / `hypothesis` -> `prediction`
- **Claim:** Adding online prequential bias + standardized-residual scale recalibration (`RuntimeKernel.predictive_observe()`, `predict_calibrated()`, `predictive_calibration_report()`, persisted in `state.self_model["predictive_cal"]` and `CognitiveStore.upsert_hypothesis`) will recalibrate biased and over/under-dispersed heteroscedastic forward predictions to achieve (1) `90%` predictive coverage in `[0.80, 0.97]`, (2) PIT mean in `[0.42, 0.58]`, and (3) strictly lower prequential Gaussian NLL than uncalibrated predictions across `20/20` blind runs (surviving cold restart), while ablating `_predictive_calibration_enabled = False` will fail coverage and NLL across `20/20` runs.
- **Falsification condition:** Any of 20 blind runs failing `90%` coverage `[0.80, 0.97]`, PIT mean `[0.42, 0.58]`, or failing to beat uncalibrated NLL, OR passing when `_predictive_calibration_enabled = False`.
- **Prior confidence:** `0.85`

## Ledger
- `2026-12-14`: Cycle 9 pre-build prior `0.85`.
