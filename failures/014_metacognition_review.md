# Failure 014: Tier 1 `metacognition` Systems Review Findings

- **Date:** 2026-12-15
- **Reviewer:** `b06ff80c` (Systems Code Reviewer)
- **Verdict:** `FAIL` (held at `ABSENT` before fixes)

## What Was Wrong
1. `test_t1_metacognition.py` failed `run 5` (`auroc=0.7338 <= 0.75`) due to narrow `p_err_unk=0.55` Bayes-optimal ceiling and did not test non-prior-aligned error structures (hardcoded prior `w=[-1.8, 1.4, 1.8, 0.8]` could pass without `metacognitive_observe`).
2. `candidate_scores` silently clamped `NaN`->`1.0`, `inf`->`1.0`, accepted `bool`, collapsed unnormalized scores (`>1` or `<0`) to `margin=0.0`, conflated single-candidate dicts, and broke ties by insertion order.
3. `metacognitive_observe` coerced arbitrary ints (`2`, `-1`) to `True` and did not validate `scores` before `step_transaction`.
4. `predict_own_error` and `metacognitive_observe` had mismatched priors (`-1.8` vs `-1.2`), and ablation polluted `self_model["metacog_model"]`.

## Rule Changed
- Initialize `metacog_model` weights at neutral `[0.0, 0.0, 0.0, 0.0]` so 100% of error-prediction discrimination is learned from experience (`metacognitive_observe`), and test both standard and inverted error structures.
- Validate all `candidate_scores` (`dict`, non-empty, finite non-bool numeric, softmax-normalized when outside `[0, 1]`) and `actual_error in (0, 1, True, False)` before `step_transaction`.
