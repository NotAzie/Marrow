# Evidence: Tier 1 `self-modeling`

- **Capability:** `self-modeling` ("predicts own output distribution")
- **Tier:** Tier 1
- **Status:** `FUNCTIONAL`
- **Belief:** [beliefs/t1_self_modeling.md](beliefs/t1_self_modeling.md)
- **Ablation:** [ablate/t1_self_modeling.md](ablate/t1_self_modeling.md)
- **Regression Test:** [regression/test_t1_self_modeling.py](regression/test_t1_self_modeling.py)

## Blind Run Results
- **Runs:** `20/20` passed (`test_predicts_own_output_distribution_20_runs`, achieving `TVD <= 0.15` and `<= 0.75 * uniform` cross-entropy across contexts after cold `RuntimeKernel` restart), `test_live_kernel_policy_integration_shift_and_validation` passed (live `select_adaptive_action` policy rollout + mid-run policy shift + strict input validation), and `20/20` ablation failures (`test_ablation_without_self_modeling_fails_20_runs`).
- **Conformance:** `15/15` OK in `marrow.tests.test_conformance` under `-W error::ResourceWarning`.
- **Prior probability:** `0.85`
- **Observed outcome:** `1.0`
- **Brier score:** `(0.85 - 1.0)^2 = 0.0225`

## Adversarial / Reviewer Objections & Resolution
- **Reviewer `f1a01e76` (`failures/015_self_modeling_review.md`):** Exposed `run 1 ctx_B` cross-entropy over-smoothing, `None`/non-string/list-pair/`"AB"` input validation gaps, unbounded `global` vocabulary & `O(N*V)` decay, and missing live-policy/policy-shift tests. All fixed; `f1a01e76` issued **PASS**.

## Remaining Unproven
- `self-modeling` is `FUNCTIONAL` (not `ROBUST`): models marginal/contextual `P(action | context)` distributions over discrete action sets rather than continuous motor trajectories or multi-step sequential action n-grams.
