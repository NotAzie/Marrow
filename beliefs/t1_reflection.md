# Belief: Tier 1 `reflection`

- **Type:** `belief` / `hypothesis` -> `prediction`
- **Claim:** Adding post-episode structured reflection (`RuntimeKernel.reflect_episode(state, episode_trace)`, diagnosing dominant failure mode — `high_commit_error_rate` -> `lower_metacog_error_threshold`, `excessive_abstention` -> `raise_metacog_error_threshold`, `slow_regime_recovery` -> `raise_post_shift_bonus` — with reversal damping, naming the exact change, and persisting it inside 2PC in `state.self_model["reflection_policy"]` for subsequent `metacognitive_commit` / `select_adaptive_action` calls) will measurably improve post-reflection episode performance across `20/20` blind runs (surviving cold restart), while ablating `_reflection_enabled = False` will emit no change across `20/20` runs.
- **Falsification condition:** Any of 20 blind runs failing to name a specific valid process change matching the episode failure mode, failing to improve subsequent episode performance after reflection, or adapting when `_reflection_enabled = False`.
- **Prior confidence:** `0.85`

## Ledger
- `2026-12-15`: Cycle 14 pre-build prior `0.85`. Aligned `slow_regime_recovery` / `post_shift_bonus`, reversal damping, and strict validation after `failures/017_reflection_review.md`.
