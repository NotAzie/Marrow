# epistemic/counterfactual.py

**Purpose:** Perform Pearl-style 3-step structural counterfactual reasoning (Abduction, Action `do(a')`, Prediction) over factual episode traces and arbitrary learned `CausalModel` hazard laws, abstaining whenever exogenous latents are unidentifiable.

**Signature:**
- `CounterfactualEngine()` with `abduce(factual_trace, causal_model=None)`, `predict_counterfactual(abduced, pre_features, alt_action, causal_model, hypothesis_engine=None, candidate_args=())`

**Inputs:** Factual episode trajectory steps (`action`, `action_schema`, `pre_features`, `outcome_label`), counterfactual `pre_features`, `alt_action`, `CausalModel`, and optional `HypothesisEngine`.

**Outputs:** Abduced exogenous latent state dict (`reactive`, `conductive`, `contaminated`, `latent_hazards`, `latent_props`) and counterfactual outcome prediction (`status` in `{"identifiable", "unknown"}`, `outcome`, `prob`).

**Failure modes:** Malformed trace, non-dict `abduced`/`pre_features`, or empty `alt_action` raises `ValueError`.

**Invariant:** Never fabricates counterfactual certainty when exogenous latents are unidentifiable unless the intervened state lies in an invariant safe causal stratum (`status="unknown"`).
