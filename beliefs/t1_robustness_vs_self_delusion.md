# Belief: Tier 1 `robustness vs self-delusion`

- **Type:** `belief` / `hypothesis` -> `prediction`
- **Claim:** Wiring unprompted Bayesian Beta falsification (`_reconcile_beliefs_on_observation`) directly into `RuntimeKernel.perceive()` will detect contradicting observations against stored `beliefs` (via entity overlap + polarity/negation/key-value contradiction), increment `post_beta`, and retract wrong beliefs (`status = "retracted"`) once `post_alpha / (post_alpha + post_beta) < 0.50` across `20/20` blind runs (surviving cold restart and updating `epistemic_audit`), while ablating `_anti_delusion_enabled = False` will fail to retract wrong beliefs across `20/20` runs.
- **Falsification condition:** Any of 20 blind runs failing to retract a contradicted prior belief unprompted during `perceive()`, retracting an uncontradicted belief, or retracting when `_anti_delusion_enabled = False`.
- **Prior confidence:** `0.85`

## Ledger
- `2026-12-15`: Cycle 13 pre-build prior `0.85`.
