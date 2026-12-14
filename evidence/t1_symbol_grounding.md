# Evidence: Tier 1 `symbol grounding`

- **Capability:** `symbol grounding` ("undefined token predicts consequence in fresh ctx")
- **Tier:** Tier 1
- **Status:** `FUNCTIONAL`
- **Belief:** [beliefs/t1_symbol_grounding.md](beliefs/t1_symbol_grounding.md)
- **Ablation:** [ablate/t1_symbol_grounding.md](ablate/t1_symbol_grounding.md)
- **Regression Test:** [regression/test_t1_symbol_grounding.py](regression/test_t1_symbol_grounding.py)

## Blind Run Results
- **Runs:** `20/20` passed (`test_undefined_token_predicts_consequence_in_fresh_context_20_runs`, novel nonce tokens + seen distractors + unseen fresh contexts across cold `RuntimeKernel` restart), `test_imbalanced_priors_and_edge_inputs` passed (24:2 imbalanced priors + `None`/punctuation-only guards), and `20/20` ablation failures (`test_ablation_without_symbol_grounding_fails_20_runs`).
- **Conformance:** `15/15` OK in `marrow.tests.test_conformance` under `-W error::ResourceWarning`.
- **Prior probability:** `0.85`
- **Observed outcome:** `1.0`
- **Brier score:** `(0.85 - 1.0)^2 = 0.0225`

## Adversarial / Reviewer Objections & Resolution
- **Reviewer `106fea86` (`failures/009_symbol_grounding_review.md`):** Exposed symmetric `1/K` Dirichlet prior bias under imbalanced priors, unbounded `tok_counts` vocabulary, `None`/punctuation-only input edge cases, and balanced-only test coverage. All 4 fixed (empirical-prior-centered pseudocounts `M * p_c`, 1024-token vocabulary cap, empty/`None` guard, imbalanced + distractor tests); `106fea86` issued **PASS**.

## Remaining Unproven
- `symbol grounding` is `FUNCTIONAL` (not `ROBUST`): current unigram LLR model does not compose multi-token negation/order phrases (`not zorp` vs `zorp`) or continuous sensor vectors.
