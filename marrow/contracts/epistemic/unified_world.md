# epistemic/unified_world.py

**Purpose:** Unify discrete precondition-effect operators, continuous Ridge-RLS bootstrap dynamics (separating epistemic vs aleatoric variance), occluded spatial object persistence, dynamic 2-state HMM hidden-state filtering, prequential discrete/continuous calibration, Markov-blanket sensor MI, MDL abstraction, Pearl backdoor intervention prediction, SMDP temporal macro-options, EFE rollout planning, and uncertainty-gated Dyna imagination inside one domain-agnostic world model.

**Signature:**
- `UnifiedWorldModel(mdl_kappa=0.75, min_interventions=3)` with `observe_episode(trajectory, solved, oracle=None, episode_id="ep", update_hypotheses=True, is_intervention=True)`, `clear_derived_state()`, `consolidate()`, `simulate_step(features, verb)`, `simulate_outcomes(features, action_or_verb, raw_entities=None)`, `plan_horizon_k(state_feats, legal_actions, horizon=12)`, `plan_rollout_efe(state_feats, legal_actions, horizon=8, beam_width=12, is_learning=True, epistemic_scale=1.0, risk_penalty=200.0, dom_tag=None, visited_actions=(), causal_model=None)`, `imagine_rollouts(max_rollouts=16, horizon=6, max_epistemic_std=1.25, rng_seed=29)`, `predict_continuous(pre_features, action_or_verb)`, `predict_intervention(pre_features, action, target_outcome="solved")`, `calibration_report()`, `reset_object_tracks()`, `track_object_step(features, tick=0)`, `reset_hidden_belief(prior_p=0.5, persist_prob=None, domain_tag=None)`, `update_hidden_belief(pre_feats, action_or_verb, post_feats, transition_stay=None, dom_tag=None)`, `hidden_belief()`, `hidden_state_entropy()`, `sensor_eig(prior_p, verb, state_feats, is_latent=None, dom_tag=None)`, `invalidates_sensor(pre_feats, verb, post_feats, is_latent=None)`, `signal_log_likelihood_ratio(pre_feats, verb, post_feats, is_latent=None, dom_tag=None)`, `decision_expected_utility(observation, action, belief_p, goal_target=None)`, `verb_experience_count(verb, domain_tag=None)`

**Inputs:** Episode trajectories containing `(pre_obs, pre_features, action, action_schema, post_features, outcome_label)` and post-episode truth `oracle` or verified outcomes.

**Outputs:** Simulated successor states, sensor Expected Information Gain in bits, belief log-likelihood ratios, learned causal graphs, and expected decision utilities.

**Failure modes:** Missing or uninformative histories return neutral/zero EIG and `None` decision utilities without guessing.

**Invariant:** Zero domain-specific verb names or attribute literals appear anywhere in `UnifiedWorldModel`; all operator deltas, hazard strata, and sensor accuracies are learned purely from interaction trajectories. Trajectory-derived tables can be rebuilt from durable episode experiences without observing already-persisted hypotheses twice.
