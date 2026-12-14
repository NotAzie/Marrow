# Belief: Tier 1 `uncertainty estimation`

- **Type:** `belief` / `hypothesis` -> `prediction`
- **Claim:** Adding exact Student-t predictive/mean intervals (via incomplete-beta quantile bisection on online Welford mean/M2 statistics) and Wilson score proportion intervals (`RuntimeKernel.uncertainty_observe()` + `RuntimeKernel.estimate_interval()`, persisted in `state.self_model["uncertainty_stats"]`) will emit non-degenerate `[lo, hi]` intervals whose width shrinks with `n`, widens with variance, and achieves calibrated `80%–98%` empirical coverage at nominal `90%` across `20/20` blind randomized distributions, while ablating `_uncertainty_enabled = False` (point guesses `lo == hi`) will fail coverage across `20/20` runs.
- **Falsification condition:** Any of 20 blind runs failing nominal calibration bounds (`< 0.80` or `> 0.99` coverage over 100 trials), failing width monotonicity (`n=50` vs `n=5`), or passing coverage when `_uncertainty_enabled = False`.
- **Prior confidence:** `0.85`

## Ledger
- `2026-12-14`: Cycle 7 pre-build prior `0.85`.
