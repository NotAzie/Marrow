# Belief: Tier 1 `metacognition`

- **Type:** `belief` / `hypothesis` -> `prediction`
- **Claim:** Adding an online pre-commit error predictor (`RuntimeKernel.predict_own_error()`, `metacognitive_observe()`, `metacognitive_commit()`, combining `epistemic_audit`, decision margin, and online logistic weights persisted in `state.self_model["metacog_model"]`) will predict its own pre-commit errors with `AUROC > 0.75` and reduce committed error rate by `>= 50%` via selective abstention across `20/20` blind runs (surviving cold restart), while ablating `_metacognition_enabled = False` will fail error prediction (`AUROC <= 0.55`) and suffer full unmitigated error rate across `20/20` runs.
- **Falsification condition:** Any of 20 blind runs having pre-commit error-prediction `AUROC <= 0.75`, failing `>= 50%` committed-error reduction, or passing when `_metacognition_enabled = False`.
- **Prior confidence:** `0.85`

## Ledger
- `2026-12-15`: Cycle 11 pre-build prior `0.85`.
