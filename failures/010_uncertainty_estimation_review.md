# Failure 010: Tier 1 `uncertainty estimation` Systems Review Findings

- **Date:** 2026-12-14
- **Reviewer:** `d3a8359f` (Systems Code Reviewer)
- **Verdict:** `FAIL` (held at `ABSENT` before fixes)

## What Was Wrong
1. `stats[k] = ...` updated existing keys in place, making `[-512:]` FIFO-by-creation instead of LRU.
2. `confidence = 1.0 - 1e-16` rounded `p_tail` to `1.0` in float64, causing `ZeroDivisionError` in `_student_t_quantile(2, 1.0)`.
3. `target="proportion"` accepted non-binary inputs (silently treating values outside `[0, 1]` as `0` failures and feeding fractional values into Binomial Wilson variance).
4. `math.sqrt(max(1e-12, m2 / (n - 1)))` broke calibration for small-scale data (`< 1e-6`) and constant data (`m2 == 0`).
5. `uncertainty_observe` stripped `key` while `estimate_interval` did not.
6. `test_t1_uncertainty_estimation.py` lacked `proportion` calibration, incremental multi-call Welford checks, edge cases, non-tautological ablation coverage measurement, and drifted from `beliefs/t1_uncertainty_estimation.md` (`n_trials=80` vs `100`, `n=40 vs 6` vs `50 vs 5`).

## Rule Changed
- Use `dict.pop(k, None)` before re-insertion for true LRU eviction; clamp `p_tail` strictly inside `(0.5, 1.0)`; enforce exact `{0, 1}` binary validation for `proportion` intervals; remove arbitrary variance floors; keep test parameters and belief claims 1:1 synchronized.
