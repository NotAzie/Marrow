# epistemic/hypotheses.py

**Purpose:** Maintain factored predictive hypotheses with separate observational/interventional support, cluster-adjusted effective sample size, strict prequential scoring, and principled abstention.

**Signature:**
- `extract_action_schema(action) -> tuple[str, dict]`
- `extract_factored_features(observation, target_entity=None) -> dict[str, str]`
- `HypothesisEngine(alpha_prior=0.5, min_eff_support=3.0, max_abstention_entropy=0.95)` with `set_feature_mask(allowed_features, masked_prefixes=None, domain_tag=None)`, `predict(observation, action)`, `observe_transition(pre_obs, action, outcome_label, episode_id, is_intervention=True, tick=0)`, `summary()`, `export_records()`, `load_records(records)`

**Inputs:** Structured `Observation`, legal action string, discrete outcome label, unique `episode_id`, and intervention flag.

**Outputs:** Predictive distribution dict with `status` (`"known"` or `"unknown"`), class probabilities, `n_eff`, entropy, and prequential Brier/NLL losses.

**Failure modes:** Malformed observation, empty action, or invalid parameters raise `ValueError`.

**Invariant:** Prequential NLL and Brier scores are strictly accumulated *before* posterior counts are updated on each new outcome; repeated observations from the same `episode_id` cannot inflate `n_eff` beyond 1 per episode per hypothesis.
