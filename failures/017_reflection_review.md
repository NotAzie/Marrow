# Failure 017: Tier 1 `reflection` Systems Review Findings

- **Date:** 2026-12-15
- **Reviewer:** `03e44d41` (Systems Code Reviewer)
- **Verdict:** `FAIL` (held at `ABSENT` before fixes)

## What Was Wrong
1. `steps_to_recover` lacked type/finiteness validation (`bool`, `None`, `NaN`, `inf`).
2. Corrupt/out-of-range `self_model["reflection_policy"]` could crash `reflect_episode`, `metacognitive_commit`, or `select_adaptive_action` (`NaN` poisoning).
3. Fixed `+-0.12` threshold step caused infinite `0.35 <-> 0.23` oscillation on boundary episodes.
4. `commit_n == 0` forced `commit_err_rate = 0.0` and `abstain_rate = 1.0`, masking `slow_regime_recovery`.
5. `test_t1_reflection.py` failed `run 1` (`mode_overcommit == False` didn't abstain in Episode 1), didn't test `slow_regime_recovery` / `post_shift_bonus` / `reflection.process_changed`, and `beliefs/t1_reflection.md` had minor naming drift.
6. `cur_pol` was computed before `step_transaction()` (risking stale overwrite if `self_heal()` reloaded `cur_st`).

## Rule Changed
- Validate `steps_to_recover` strictly as finite non-negative `int`/`float` (not `bool`); sanitize `reflection_policy` via `_safe_reflection_policy()`; damp opposite-direction threshold reversals (`0.12 -> 0.06 -> stop`); compute `cur_pol` inside `_reflect_work(cur_st, _ctx)`; test all 3 diagnoses + events + damping + corrupt-policy recovery.
