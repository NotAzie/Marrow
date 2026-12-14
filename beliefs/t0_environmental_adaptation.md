# Belief: Tier 0 `environmental adaptation`

- **Type:** `belief` / `hypothesis` -> `prediction`
- **Claim:** Integrating `BOCPDTrustEngine` (`marrow/epistemic/beliefs_v2.py`) into `RuntimeKernel` (`adapt_observe()` + `select_adaptive_action()`, persisted in `state.self_model["adaptive_world"]` via 2PC `step_transaction`) will detect mid-run world rule inversions (after 25–40 ticks of a stable prior rule, across 3–5 candidate actions and randomized contexts/restarts) and recover optimal action selection within `<= 8` ticks across `20/20` blind runs, while ablating `_adaptation_enabled = False` (static cumulative counts without change-point run-length collapse) will fail to recover within `8` ticks across `20/20` runs.
- **Falsification condition:** Any of 20 blind rule-inversion runs failing to recover optimal action selection within `<= 8` post-shift ticks (including across a kernel restart), OR recovering within `<= 8` ticks when `_adaptation_enabled = False`.
- **Prior confidence:** `0.80`

## Ledger
- `2026-12-14`: Cycle 5 pre-build prior `0.80`.
