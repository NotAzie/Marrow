# Failure 008: Tier 0 `environmental adaptation` Systems Review Findings

- **Date:** 2026-12-14
- **Reviewer:** `a1fd3f26` (Systems Code Reviewer)
- **Verdict:** `FAIL` (held at `ABSENT` before fixes)

## What Was Wrong
1. `_sync_bocpd_from_state` did not reset `self._world_bocpd` when `"adaptive_world"` was absent from `state.self_model`, leaking prior in-memory BOCPD state into fresh `State` instances.
2. `_adapt_work` mutated shared `self._world_bocpd` before `step_transaction()` committed, leaving `self._world_bocpd` dirty in memory on transaction abort.
3. `adapt_observe` triggered false-positive `world.regime_shift` on a 1-success -> 1-failure sequence (`prev_rel = 0.667 >= 0.55`, `new_rel = 0.480 < 0.50`) with only 2 observations.
4. `regression/test_t0_environmental_adaptation.py` commented `5%` noise in Regime 2 while running deterministic `success = act == regime2_best`; under `5%` Regime 2 noise with `n_actions = 5`, 3/20 runs took `10-11` ticks due to post-shift exploration window `<= 8` and information-theoretic probing of 5 actions.
5. `select_adaptive_action` checked `traits`/`cons` filtering but ignored `id_report["integrity_ok"]` when `identity_traits` was tampered.

## Rule Changed
- Never mutate shared in-memory epistemic engines inside `step_transaction()` work functions; instantiate/hydrate pure local engine state from `cur_st.self_model` so aborted transactions and fresh `State`s have zero leakage.
- Gate regime-shift detection on an established action history (`>= 3` prior observations) and match test comments strictly to executed noise models.
