# Belief: Tier 1 `symbol grounding`

- **Type:** `belief` / `hypothesis` -> `prediction`
- **Claim:** Adding a zero-lexicon Dirichlet-Multinomial log-likelihood-ratio token-consequence grounder (`RuntimeKernel.ground_observe()` + `RuntimeKernel.predict_consequence()`, persisted in `state.self_model["grounded_symbols"]` via 2PC `step_transaction`) will learn associations between randomized undefined tokens and consequences in training contexts (with shared distractor tokens) and predict the exact consequence in unseen fresh contexts across `20/20` blind runs (surviving kernel restart), while ablating `_symbol_grounding_enabled = False` will fail prediction across `20/20` runs.
- **Falsification condition:** Any of 20 blind runs failing to predict the true consequence of an undefined token in a fresh unseen context (after restart), OR predicting it when `_symbol_grounding_enabled = False`.
- **Prior confidence:** `0.85`

## Ledger
- `2026-12-14`: Cycle 6 pre-build prior `0.85`.
