# Evidence: Tier 1 `robustness vs self-delusion`

- **Capability:** `robustness vs self-delusion` ("retracts a prior wrong belief unprompted")
- **Tier:** Tier 1
- **Status:** `FUNCTIONAL`
- **Belief:** [beliefs/t1_robustness_vs_self_delusion.md](beliefs/t1_robustness_vs_self_delusion.md)
- **Ablation:** [ablate/t1_robustness_vs_self_delusion.md](ablate/t1_robustness_vs_self_delusion.md)
- **Regression Test:** [regression/test_t1_robustness_vs_self_delusion.py](regression/test_t1_robustness_vs_self_delusion.py)

## Blind Run Results
- **Runs:** `20/20` passed (`test_retracts_prior_wrong_belief_unprompted_20_runs`, retracting contradicted `verified` beliefs unprompted during `perceive()` while leaving distractor beliefs intact and updating `epistemic_audit` across cold restart), `test_clause_isolation_double_negation_contractions_and_filler_immunity` passed (multi-clause, double negation, incidental negation, `isn't` contraction, >55 filler beliefs), and `20/20` ablation failures (`test_ablation_without_anti_delusion_clings_to_wrong_belief_20_runs`).
- **Conformance:** `15/15` OK in `marrow.tests.test_conformance` under `-W error::ResourceWarning`.
- **Prior probability:** `0.85`
- **Observed outcome:** `1.0`
- **Brier score:** `(0.85 - 1.0)^2 = 0.0225`

## Adversarial / Reviewer Objections & Resolution
- **Reviewer `f02c779d` (`failures/016_robustness_vs_self_delusion_review.md`):** Exposed multi-clause, double-negation, and incidental-negation false positives, `limit=50` filler eviction, ignored non-antonym negation, `p_hold == 0.50` remaining `"verified"`, and `256`-cap event silence. All fixed; `f02c779d` issued **PASS**.

## Remaining Unproven
- `robustness vs self-delusion` is `FUNCTIONAL` (not `ROBUST`): retracted `beliefs` do not automatically suppress matching `memory_facts` in `spontaneous_recall()`, and irregular contractions (`"won't"`, `"can't"`) require explicit dictionary expansion.
