# Evidence: Tier 1 `epistemic self-awareness`

- **Capability:** `epistemic self-awareness` ("correctly enumerates what it does not know")
- **Tier:** Tier 1
- **Status:** `FUNCTIONAL`
- **Belief:** [beliefs/t1_epistemic_self_awareness.md](beliefs/t1_epistemic_self_awareness.md)
- **Ablation:** [ablate/t1_epistemic_self_awareness.md](ablate/t1_epistemic_self_awareness.md)
- **Regression Test:** [regression/test_t1_epistemic_self_awareness.py](regression/test_t1_epistemic_self_awareness.py)

## Blind Run Results
- **Runs:** `20/20` passed (`test_enumerates_unknowns_across_all_epistemic_stores_20_runs` across `grounded_symbols`, `uncertainty_stats`, `predictive_cal`, `calibration_domains`, `memory_facts`, and `beliefs` across cold restart), `test_false_positive_guards_and_input_validation` passed, and `20/20` ablation failures (`test_ablation_without_epistemic_awareness_fails_20_runs`).
- **Conformance:** `15/15` OK in `marrow.tests.test_conformance` under `-W error::ResourceWarning`.
- **Prior probability:** `0.85`
- **Observed outcome:** `1.0`
- **Brier score:** `(0.85 - 1.0)^2 = 0.0225`

## Adversarial / Reviewer Objections & Resolution
- **Reviewer `00a7e011` (`failures/013_epistemic_self_awareness_review.md`):** Exposed Porter-stemming conflation, OR-match/negation false positives, `source_id`-only belief matches, low-confidence `memory_facts`, high-entropy grounded tokens, `min_evidence <= 0` clamping, and duplicate probes. All fixed; `00a7e011` issued **PASS**.

## Remaining Unproven
- `epistemic self-awareness` is `FUNCTIONAL` (not `ROBUST`): checks exact token subset coverage and negation markers rather than full semantic entailment or compositional paraphrase equivalence.
