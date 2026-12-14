# Belief: Tier 0 `long-term identity`

- **Type:** `belief` / `hypothesis` -> `prediction`
- **Claim:** Persisting signed identity traits and constraints across SQLite `commitments` + `State.self_model` and hooking automatic trait-commitment verification into `RuntimeKernel.perceive()` and `step_transaction()` will enable MARROW to state stable randomized traits across restarts AND self-flag conflicting claims, negated traits, and tampered `self_model` commitments (`0` false positives on benign text) across `20/20` blind runs.
- **Falsification condition:** Any of 20 blind state-reset runs failing to reproduce exact persisted traits after reboot, failing to self-flag an unprompted value/negation/tampering contradiction, raising false-positive contradictions on benign noise, or failing to regress when `_identity_guard_enabled = False`.
- **Prior confidence:** `0.85` (for minimal clean implementation passing 20/20 blind runs; uncertainty `0.15` for edge cases in unprompted natural-text cue tokenization or benign overlap false positives).

## Ledger
- `2026-12-08`: Cycle 2 pre-build prior `0.85`.
