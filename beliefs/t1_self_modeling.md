# Belief: Tier 1 `self-modeling`

- **Type:** `belief` / `hypothesis` -> `prediction`
- **Claim:** Adding a hierarchical Dirichlet self-policy tracker (`RuntimeKernel.self_model_observe()` + `predict_own_distribution()`, with `0.992` exponential recency decay and `0.5` global-to-context shrinkage persisted in `state.self_model["self_policy_dist"]`) will predict the organism's own non-uniform, context-dependent, and shifting output distributions (including live `RuntimeKernel.select_adaptive_action` policy rollouts) with `TVD <= 0.15` and `>= 25%` cross-entropy reduction vs uniform across `20/20` blind runs (surviving cold restart), while ablating `_self_modeling_enabled = False` (uniform `1/K` fallback) will fail `TVD <= 0.15` across `20/20` runs.
- **Falsification condition:** Any of 20 blind runs having `TVD > 0.15` or `< 25%` cross-entropy reduction vs uniform, failing mid-run policy shift tracking, OR passing when `_self_modeling_enabled = False`.
- **Prior confidence:** `0.85`

## Ledger
- `2026-12-15`: Cycle 12 pre-build prior `0.85`. Tuned decay/shrinkage (`0.992`, `0.5`) and added live-policy + policy-shift tests after `failures/015_self_modeling_review.md`.
