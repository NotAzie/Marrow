# Belief: Tier 1 `confidence calibration`

- **Type:** `belief` / `hypothesis` -> `prediction`
- **Claim:** Adding online Platt/temperature recalibration via RMSProp (`RuntimeKernel.calibrate_confidence()` + `calibration_observe()` + `calibration_report()` + `domain_authorized()`, persisted in `state.self_model["calibration_domains"]` with `0.998`-decayed reliability bins) will (1) recalibrate distorted/overconfident raw probabilities to achieve `reliability_slope > 0.7` over `1000` predictions across `20/20` blind runs, and (2) mechanically revoke `domain_authorized()` (gating `select_adaptive_action()` to `"abort_uncalibrated_domain"`) upon detected overconfidence (`gap > 0.10` or 5-bin `r_ece > 0.16`) and restore it once recalibrated (`len(recent) >= 50` and `abs(gap) <= 0.06` and `r_ece <= 0.13`), while ablating `_calibration_enabled = False` will fail slope/calibration and revocation across `20/20` runs.
- **Falsification condition:** Any of 20 blind runs over 1000 predictions having `reliability_slope <= 0.7`, failing mechanical overconfidence gating of `select_adaptive_action()`, or passing when `_calibration_enabled = False`.
- **Prior confidence:** `0.85`

## Ledger
- `2026-12-14`: Cycle 8 pre-build prior `0.85`. Aligned thresholds and mechanical gating after `failures/011_confidence_calibration_review.md`.
