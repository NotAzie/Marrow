# epistemic/unified_world.py

**Purpose:** Unify transition-delta operator learning, state-conditioned sensor mutual-information discovery, MDL abstraction, terminal decision alignment, and causal hazard verification inside one domain-agnostic structural world model.

**Signature:**
- `UnifiedWorldModel(mdl_kappa=0.75, min_interventions=3)` with `observe_episode(trajectory, solved, oracle=None, episode_id="ep", update_hypotheses=True)`, `clear_derived_state()`, `consolidate()`, `simulate_step(features, verb)`, `simulate_outcomes(features, action_or_verb, raw_entities=None)`, `plan_horizon_k(state_feats, legal_actions, horizon=6)`, `sensor_eig(prior_p, verb, state_feats, is_latent=None, dom_tag=None)`, `invalidates_sensor(pre_feats, verb, post_feats, is_latent=None)`, `signal_log_likelihood_ratio(pre_feats, verb, post_feats, is_latent=None, dom_tag=None)`, `decision_expected_utility(observation, action, belief_p, goal_target=None)`, `verb_experience_count(verb, domain_tag=None)`

**Inputs:** Episode trajectories containing `(pre_obs, pre_features, action, action_schema, post_features, outcome_label)` and post-episode truth `oracle` or verified outcomes.

**Outputs:** Simulated successor states, sensor Expected Information Gain in bits, belief log-likelihood ratios, learned causal graphs, and expected decision utilities.

**Failure modes:** Missing or uninformative histories return neutral/zero EIG and `None` decision utilities without guessing.

**Invariant:** Zero domain-specific verb names or attribute literals appear anywhere in `UnifiedWorldModel`; all operator deltas, hazard strata, and sensor accuracies are learned purely from interaction trajectories. Trajectory-derived tables can be rebuilt from durable episode experiences without observing already-persisted hypotheses twice.
