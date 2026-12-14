# Failure 011: Tier 1 `confidence calibration` Systems Review Findings

- **Date:** 2026-12-14
- **Reviewer:** `ded6fe0e` (Systems Code Reviewer)
- **Verdict:** `FAIL` (held at `ABSENT` before fixes)

## What Was Wrong
1. `domain_authorized` gated nothing in `RuntimeKernel` (`select_adaptive_action` did not block action selection when `domain_authorized == False`).
2. `calibrate_confidence` / `calibration_observe` silently clamped `NaN`, `inf`, `bool`, and out-of-range `raw_prob` instead of raising `ValueError`, and malformed `observations` raised `TypeError`.
3. `calibration_domains` relied on dict insertion order for LRU, which `json.dumps(..., sort_keys=True)` destroyed on cold restart.
4. `gap > 0.08` vs `abs(gap) <= 0.08` had zero hysteresis band; `calibration_report["authorized"]` disagreed with `domain_authorized` under ablation; cumulative `bins` never decayed pre-convergence miscalibration; monotonic AdaGrad `ga`/`gb` froze adaptation; belief thresholds drifted.

## Rule Changed
- Wire `domain_authorized(state, context)` directly into `select_adaptive_action()` (`"abort_uncalibrated_domain"`).
- Reject `bool`, `NaN`, `inf`, and `raw_prob` outside `[0.0, 1.0]` with `ValueError`.
- Track explicit monotonic `last_seq` for LRU eviction (surviving `sort_keys=True`), use RMSProp decay for `ga`/`gb`, exponential decay (`0.998`) for `bins`, and explicit hysteresis (`gap > 0.10 or r_ece > 0.16` to revoke; `abs(gap) <= 0.06 and r_ece <= 0.13` to restore).
