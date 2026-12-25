# epistemic/beliefs_v2.py

**Purpose:** Maintain hierarchical Bayesian beliefs and source-reliability parameters updated strictly from independent reality outcomes, with prequential Brier/ECE calibration and a lazy query-time comparator (H3a vs H3b).

**Signature:**
- `BayesianBeliefEngine(prior_prob=0.5, trust_alpha=1.0, trust_beta=1.0)` with `record_claim(prop_id, source_id, claimed_bool, tick=0)`, `record_observation(prop_id, likelihood_true, likelihood_false)`, `posterior(prop_id)`, `verify_against_reality(prop_id, true_bool)`, `calibration_report()`, `source_trust_report()`, `export_state()`, `load_state(state)`
- `AdaptiveTrustEngine(prior_prob=0.5, trust_alpha=1.0, trust_beta=1.0, gamma=0.88, surprise_threshold=1.2, reset_streak=2)` (subclass adding change-point reset, Phi-correlation collusion de-weighting, and full state persistence)
- `BOCPDTrustEngine(prior_prob=0.5, trust_alpha=1.0, trust_beta=1.0, hazard=0.06, max_run_length=48)` (Bayesian Online Change-Point Detection run-length mixture + Phi collusion attenuation)
- `RegimeSwitchingTrustEngine(prior_prob=0.5, switch_prior=0.10, drift_gamma=0.88)` (Sticky 3-regime HMM with online transition adaptation + Phi collusion weighting)
- `HybridTrustEngine(prior_prob=0.5, hmm_switch_prior=0.10, bocpd_hazard=0.08, model_stickiness=0.98)` (Sticky Bayesian Model Averaging over Sticky-HMM and BOCPD)
- `MinimaxTrustEngine(prior_prob=0.5, eta=1.4, gamma=0.18, decay=0.90, seed=17)` (Non-stationary Discounted Hedge / EXP3.S randomized trust engine for feedback-reactive adversaries)
- `LazyBeliefEvaluator(prior_prob=0.5)` with `evaluate(claims_history, reality_history, target_prop_id, target_claims)`
- `TheoryOfMindEngine()` with `observe_for_agent(agent_id, fact_id, value)`, `update_reality(fact_id, value, observers=())`, `agent_belief(agent_id, fact_id, default=None)`, `false_belief(agent_id, fact_id)`, `predict_agent_action(agent_id, fact_id, action_map, default_action=None)`, `observe_second_order(observer_id, target_id, fact_id, value)`, `second_order_belief(observer_id, target_id, fact_id, default=None)`, `evaluate_statement(agent_id, fact_id, claimed_value)`, `agent_report(agent_id)`, `solve_payoff_game(payoff_matrix, opponent_probs=None)`, `export_state()`, `load_state(state)`
- `SwarmBeliefAggregator(trim_fraction=0.25)` with `aggregate(peer_probs, tom_engine=None, max_deceptions=1)`

**Inputs:** Proposition IDs, non-empty source IDs, boolean claims, physical likelihoods, and boolean ground-truth outcomes.

**Outputs:** Calibrated posterior probabilities in `(0, 1)`, source trust estimates `(alpha, beta, mean)`, and prequential Brier/ECE metrics.

**Failure modes:** Empty IDs or non-boolean truth values raise `ValueError`.

**Invariant:** Source reliability parameters `(alpha, beta)` never update from other unverified claims; only independent reality outcomes revise source trust, and prequential Brier error is recorded prior to updating.
