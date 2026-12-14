# Evidence: Tier 0 `environmental adaptation`

- **Capability:** `environmental adaptation` ("after a world rule change, recovers within N ticks")
- **Tier:** Tier 0
- **Status:** `FUNCTIONAL`
- **Belief:** [beliefs/t0_environmental_adaptation.md](beliefs/t0_environmental_adaptation.md)
- **Ablation:** [ablate/t0_environmental_adaptation.md](ablate/t0_environmental_adaptation.md)
- **Regression Test:** [regression/test_t0_environmental_adaptation.py](regression/test_t0_environmental_adaptation.py)

## Blind Run Results
- **Runs:** `20/20` passed (`test_recovers_within_8_ticks_after_world_rule_inversion_20_runs`, deterministic Regime 2 inversion within `<= 8` ticks across cold `RuntimeKernel` restart + fresh `State` zero-leakage), `20/20` passed (`test_noisy_regime2_and_false_shift_guard`, `5%`-noisy Regime 2 within `<= 12` ticks + 1->0 false-shift guard), and `20/20` ablation failures (`test_ablation_without_adaptation_fails_within_8_ticks_20_runs`).
- **Full suite:** `regression/run_regression.py` (`12/12` OK) and `marrow.tests.test_conformance` (`15/15` OK) under `-W error::ResourceWarning`.
- **Prior probability:** `0.80`
- **Observed outcome:** `1.0`
- **Brier score:** `(0.80 - 1.0)^2 = 0.04`

## Adversarial / Reviewer Objections & Resolution
- **Reviewer `a1fd3f26` (`failures/008_environmental_adaptation_review.md`):** Exposed shared mutable `_world_bocpd` state leakage into fresh `State`s and after aborted `step_transaction`s, false-positive `world.regime_shift` on 1->0, Regime 2 noise comment mismatch vs `<= 8` bound on `n_actions=5`, and missing `integrity_ok` check in `select_adaptive_action`. All 5 fixed (`_bocpd_from_state` pure hydration, `prior_obs >= 3.0`, `<= 12` exploration window + explicit noisy Regime 2 test, `integrity_ok` guard); `a1fd3f26` issued **PASS**.

## Remaining Unproven
- `environmental adaptation` is `FUNCTIONAL` (not `ROBUST`): tested on discrete action-outcome rule inversions with stationary `hazard=0.08`; non-stationary continuous drift or adversarial deceptive environments with >50% noise remain untested.
