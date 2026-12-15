# Evidence: Tier 1 `metacognition`

- **Capability:** `metacognition` ("predicts own error before committing")
- **Tier:** Tier 1
- **Status:** `FUNCTIONAL`
- **Belief:** [beliefs/t1_metacognition.md](beliefs/t1_metacognition.md)
- **Ablation:** [ablate/t1_metacognition.md](ablate/t1_metacognition.md)
- **Regression Test:** [regression/test_t1_metacognition.py](regression/test_t1_metacognition.py)

## Blind Run Results
- **Runs:** `20/20` passed (`test_predicts_own_error_before_commit_20_runs`, alternating standard vs inverted error structures from neutral `[0,0,0,0]` weights, achieving `AUROC > 0.75` and `>= 50%` committed-error reduction via `metacognitive_commit` across cold `RuntimeKernel` restart), `test_validation_and_edge_cases` passed, and `20/20` ablation failures (`test_ablation_without_metacognition_fails_20_runs`).
- **Conformance:** `15/15` OK in `marrow.tests.test_conformance` under `-W error::ResourceWarning`.
- **Prior probability:** `0.85`
- **Observed outcome:** `1.0`
- **Brier score:** `(0.85 - 1.0)^2 = 0.0225`

## Adversarial / Reviewer Objections & Resolution
- **Reviewer `b06ff80c` (`failures/014_metacognition_review.md`):** Exposed `run 5` Bayes-optimal AUROC ceiling, prior-aligned-only test, `candidate_scores` `NaN`/`inf`/`bool`/unnormalized/single-candidate/tie-breaking edge cases, `actual_error` int coercion, and prior mismatch. All fixed (neutral `[0,0,0,0]` learned weights + standard/inverted error structures + `_validate_candidate_scores` + softmax); `0383ee3a` issued **PASS**.

## Remaining Unproven
- `metacognition` is `FUNCTIONAL` (not `ROBUST`): uses a 4-feature linear logistic meta-model (`[bias, 1-margin, is_unknown, 1-cal_conf]`); non-linear feature interactions (e.g. XOR between novelty and margin) would require a 2-layer or tree meta-predictor.
