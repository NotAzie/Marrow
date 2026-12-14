# Failure 012: Tier 1 `predictive calibration` Systems Review Findings

- **Date:** 2026-12-14
- **Reviewer:** `99ffccbf` (Systems Code Reviewer)
- **Verdict:** `FAIL` (held at `ABSENT` before fixes)

## What Was Wrong
1. When `_predictive_calibration_enabled = False`, `cal_std = rs` lacked a floor, causing `math.log(2*pi*cal_std^2)` domain error on `rs=1e-200`, and `nll` could overflow to `inf` on `1e200` inputs.
2. `min(100.0, z*z)` hard-capped `scale <= 10.0` and truncated upper tails of `N(0, true_scale^2)`.
3. `scale = max(0.1, ...)` prevented recalibrating severely over-dispersed predictors (`true_scale < 0.1`).
4. `z` in `ema_z2` used post-update `bias` (in-sample residual) instead of pre-update `bias`.
5. LRU eviction from `self_model["predictive_cal"]` left orphaned `predcal::*` rows in SQLite `hypotheses`.
6. Tests only covered overconfident `true_scale > 1` (omitting `true_scale < 1`) and `pit_mean` alone missed U-shaped/bell-shaped PIT miscalibration.

## Rule Changed
- Use `math.log(cal_std) + 0.5*math.log(2*pi) + 0.5*(err_cal/cal_std)**2` with `cal_std = max(1e-12, ...)` and finite checks; use adaptive `5-sigma` relative clipping + `1e-4` scale floor; compute `z` out-of-sample before `bias` update; delete evicted `predcal::*` rows from SQLite `hypotheses`; track `pit_var = E[(PIT - 0.5)^2]` (`~1/12 = 0.0833`) and test both `true_scale > 1` and `true_scale < 1`.
