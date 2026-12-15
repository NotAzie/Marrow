# Evidence: Tier 1 `reflection`

- **Capability:** `reflection` ("post-episode, names one specific process change")
- **Tier:** Tier 1
- **Status:** `FUNCTIONAL`
- **Belief:** [beliefs/t1_reflection.md](beliefs/t1_reflection.md)
- **Ablation:** [ablate/t1_reflection.md](ablate/t1_reflection.md)
- **Regression Test:** [regression/test_t1_reflection.py](regression/test_t1_reflection.py)

## Blind Run Results
- **Runs:** `20/20` passed (`test_post_episode_reflection_improves_next_episode_20_runs`, alternating `high_commit_error_rate` -> `lower_metacog_error_threshold` and `excessive_abstention` -> `raise_metacog_error_threshold`, measurably reducing Episode 2 errors / increasing valid commits across cold `RuntimeKernel` restart), `test_slow_regime_recovery_damping_events_and_validation` passed (`raise_post_shift_bonus` + `select_adaptive_action` wiring + `reflection.process_changed` event + reversal damping + corrupt policy fallback + invalid `steps_to_recover`), and `20/20` ablation failures (`test_ablation_without_reflection_repeats_failure_20_runs`).
- **Conformance:** `15/15` OK in `marrow.tests.test_conformance` under `-W error::ResourceWarning`.
- **Prior probability:** `0.85`
- **Observed outcome:** `1.0`
- **Brier score:** `(0.85 - 1.0)^2 = 0.0225`

## Adversarial / Reviewer Objections & Resolution
- **Reviewer `03e44d41` (`failures/017_reflection_review.md`):** Exposed `steps_to_recover` validation (`bool`/`None`/`NaN`/`inf`), corrupt `reflection_policy` handling, `0.35 <-> 0.23` oscillation ping-pong, `commit_n == 0` masking `slow_regime_recovery`, pre-`self_heal` stale `cur_pol`, and missing `post_shift_bonus`/event tests. All fixed; `03e44d41` issued **PASS**.

## Remaining Unproven
- `reflection` is `FUNCTIONAL` (not `ROBUST`): selects among 3 structured parameter-tuning process changes (`metacog_error_threshold` up/down, `post_shift_bonus` up) rather than synthesizing arbitrary new policy code or multi-parameter joint schedules.
