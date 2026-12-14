# Belief: Tier 1 `epistemic self-awareness`

- **Type:** `belief` / `hypothesis` -> `prediction`
- **Claim:** Adding `RuntimeKernel.epistemic_audit(state, probes, min_evidence=5)` inspecting internal `memory_facts`, `beliefs`, `grounded_symbols`, `uncertainty_stats`, `predictive_cal`, and `calibration_domains` will accurately enumerate what the organism does NOT know (`unseen`, `under_evidenced`, `revoked_overconfident`, `contradicted`) vs what it knows with sufficient verified evidence across `20/20` blind randomized probe sets (surviving cold restart), while ablating `_epistemic_awareness_enabled = False` will fail to enumerate unknowns (`unknown == []`) across `20/20` runs.
- **Falsification condition:** Any of 20 blind runs misclassifying an unseen/under-evidenced/revoked/contradicted probe as `known` or a sufficiently verified probe as `unknown`, OR enumerating unknowns when `_epistemic_awareness_enabled = False`.
- **Prior confidence:** `0.85`

## Ledger
- `2026-12-14`: Cycle 10 pre-build prior `0.85`.
