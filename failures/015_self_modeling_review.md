# Failure 015: Tier 1 `self-modeling` Systems Review Findings

- **Date:** 2026-12-15
- **Reviewer:** `f1a01e76` (Systems Code Reviewer)
- **Verdict:** `FAIL` (held at `ABSENT` before fixes)

## What Was Wrong
1. `test_t1_self_modeling.py` failed `run 1 ctx_B` (`ce=1.137 > 1.0397`) due to `0.985` decay + `prior_strength=2.0` over-smoothing `p_b = [0.05, 0.10, 0.72, 0.13]`.
2. `self_model_observe` and `predict_own_distribution` coerced `None` and non-strings via `str(...)`, failed on single-pair lists `["ctx", "act"]`, and iterated `str` `candidate_actions="AB"`.
3. `sp["global"]` had no vocabulary cap (unbounded growth) and decayed in `O(|clean| * |global|)` per step; negligible decayed weights in `cc` were never pruned.
4. `test_t1_self_modeling.py` lacked live `RuntimeKernel` policy integration and mid-run policy-shift coverage.

## Rule Changed
- Require strict `isinstance(..., str)` non-empty validation for `context`, `action`, and `candidate_actions`; handle `["ctx", "act"]` list pairs cleanly; cap `global` at 512 entries and prune `< 1e-4` decayed counts; use `0.992` decay + `prior_strength=0.5`; test live `RuntimeKernel` policy rollouts + mid-run policy shifts.
