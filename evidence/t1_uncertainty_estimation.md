# Evidence: Tier 1 `uncertainty estimation`

- **Capability:** `uncertainty estimation` ("emits calibrated intervals, not point guesses")
- **Tier:** Tier 1
- **Status:** `FUNCTIONAL`
- **Belief:** [beliefs/t1_uncertainty_estimation.md](beliefs/t1_uncertainty_estimation.md)
- **Ablation:** [ablate/t1_uncertainty_estimation.md](ablate/t1_uncertainty_estimation.md)
- **Regression Test:** [regression/test_t1_uncertainty_estimation.py](regression/test_t1_uncertainty_estimation.py)

## Blind Run Results
- **Runs:** `20/20` passed (`test_calibrated_intervals_and_monotonicity_20_runs`, 100 trials/run for `mean`, `next`, and `proportion` achieving `[0.80, 0.99]` empirical coverage at nominal `0.90`, `n=50` < `n=5` width monotonicity, `high_var` > `low_var`, cold restart persistence), `test_edge_cases_and_lru_eviction` passed, and `20/20` ablation failures (`test_ablation_without_uncertainty_emits_point_guesses_20_runs`).
- **Conformance:** `15/15` OK in `marrow.tests.test_conformance` under `-W error::ResourceWarning`.
- **Prior probability:** `0.85`
- **Observed outcome:** `1.0`
- **Brier score:** `(0.85 - 1.0)^2 = 0.0225`

## Adversarial / Reviewer Objections & Resolution
- **Reviewer `d3a8359f` (`failures/010_uncertainty_estimation_review.md`):** Exposed FIFO-by-creation eviction vs LRU, `df==2` `ZeroDivisionError` near `confidence=1.0`, unchecked non-binary `proportion` inputs, artificial `1e-12` variance floor, `key.strip()` mismatch, and test/belief alignment gaps. All fixed; `d3a8359f` issued **PASS**.

## Remaining Unproven
- `uncertainty estimation` is `FUNCTIONAL` (not `ROBUST`): parametric Student-t intervals assume approximate symmetry/unimodality; heavy-tailed or multimodal distributions would require non-parametric split conformal quantiles.
