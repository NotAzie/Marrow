# Belief: Tier 0 `autopoiesis`

- **Type:** `belief` / `hypothesis` -> `prediction`
- **Claim:** Adding unprompted structural integrity checks and self-reconstitution (`RuntimeKernel.self_heal()` called automatically on `load_or_init_state()`, `perceive()`, and `step_transaction()`, backed by post-commit checkpoints in `step_transaction()`) will detect and repair (1) corrupted, wrong-schema, or missing `state.json` from valid checkpoints (or quarantine and reinitialize when no checkpoint exists), (2) desynchronized/stale-content/corrupted `memory_facts_fts` and `beliefs_fts` indexes via set-parity (`EXCEPT`) + FTS5 `integrity-check` rebuild, and (3) quarantined `PluginManager` failures via bounded `plugins.enable(name)` across `20/20` blind randomized fault injections, while ablating `_autopoiesis_enabled = False` will fail recovery across `20/20` runs.
- **Falsification condition:** Any of 20 blind fault-injection runs failing to recover exact pre-corruption state/recall/plugin execution unprompted, OR recovering when `_autopoiesis_enabled = False`.
- **Prior confidence:** `0.85`

## Ledger
- `2026-12-13`: Cycle 4 pre-build prior `0.85`. Updated claim after `failures/007_autopoiesis_review.md` to match exact implemented mechanisms.
