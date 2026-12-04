# epistemic/counterfactual.py

**Purpose:** Perform Pearl-style 3-step structural counterfactual reasoning (Abduction, Action `do(a')`, Prediction) over factual episode traces while abstaining whenever exogenous latents are unidentifiable.

**Signature:**
- `CounterfactualEngine()` with `abduce(factual_trace)`, `predict_counterfactual(abduced, pre_features, alt_action, causal_model, hypothesis_engine=None)`

**Inputs:** Factual episode trajectory steps (`action`, `action_schema`, `pre_features`, `outcome_label`), target counterfactual action `alt_action`, `CausalModel`, and optional `HypothesisEngine`.

**Outputs:** Abduced exogenous latent state dict (`reactive`, `conductive`, `contaminated`, with `None` for unidentifiable latents) and counterfactual outcome prediction (`status` in `{"identifiable", "unknown"}`, `outcome`, `prob`).

**Failure modes:** Malformed trace or empty `alt_action` raises `ValueError`.

**Invariant:** Never fabricates counterfactual certainty when required exogenous latent variables cannot be uniquely abduced from the factual trajectory (`status="unknown"`).
