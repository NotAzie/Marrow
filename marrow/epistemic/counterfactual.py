"""Structural counterfactual reasoning (Abduction-Action-Prediction). Contract: contracts/epistemic/counterfactual.md"""

from marrow.epistemic.hypotheses import extract_action_schema


class CounterfactualEngine:
    """Evaluates `what would have happened under do(alt_action)` from factual traces."""

    def abduce(self, factual_trace):
        """Infer exogenous latent variables consistent with an observed trajectory."""
        if not isinstance(factual_trace, (list, tuple)):
            raise ValueError("factual_trace must be a list or tuple")
        reactive = None
        conductive = None
        contaminated = None

        for step in factual_trace:
            verb = step.get("action_schema") or extract_action_schema(step["action"])[0]
            pre = step.get("pre_features", {})
            outcome = step.get("outcome_label", "")
            purified = str(pre.get("target.purified", pre.get("purified", ""))).lower() == "true"

            if verb == "heat":
                if outcome == "destroyed":
                    reactive = True
                elif not purified and outcome != "destroyed":
                    reactive = False
            elif verb == "submit" and outcome in ("solved", "wrong_submission"):
                _, roles = extract_action_schema(step["action"])
                guessed_cond = roles.get("arg") == "conductive"
                conductive = guessed_cond if outcome == "solved" else (not guessed_cond)
            elif verb == "purify":
                contaminated = False

        return {
            "reactive": reactive,
            "conductive": conductive,
            "contaminated": contaminated,
        }

    def predict_counterfactual(self, abduced, pre_features, alt_action, causal_model, hypothesis_engine=None):
        """Predict outcome under counterfactual `do(alt_action)` or abstain if unidentifiable."""
        if not isinstance(abduced, dict):
            raise ValueError("abduced must be a dict")
        alt_verb, roles = extract_action_schema(alt_action)
        purified = str(pre_features.get("target.purified", pre_features.get("purified", "False"))).lower() == "true"

        if alt_verb == "heat":
            # Causal hazard learned and exogenous reactivity abduced: exact counterfactual!
            if purified:
                return {"status": "identifiable", "outcome": "survived", "prob": 1.0}
            if abduced.get("reactive") is True:
                # Check if causal hazard was learned or Z3 flags unpurified reactive heat.
                safety = causal_model.verify_action_safety(
                    {**pre_features, "target.reactive": "True"}, "heat"
                )
                if safety["status"] == "unsafe":
                    return {"status": "identifiable", "outcome": "destroyed", "prob": 1.0}
            if abduced.get("reactive") is False:
                safety = causal_model.verify_action_safety(
                    {**pre_features, "target.reactive": "False"}, "heat"
                )
                if safety["status"] == "safe":
                    return {"status": "identifiable", "outcome": "survived", "prob": 1.0}
            return {"status": "unknown", "outcome": None, "prob": None}

        if alt_verb == "submit":
            cond = abduced.get("conductive")
            if cond is None:
                return {"status": "unknown", "outcome": None, "prob": None}
            alt_cond = roles.get("arg") == "conductive"
            outcome = "solved" if alt_cond == cond else "wrong_submission"
            return {"status": "identifiable", "outcome": outcome, "prob": 1.0}

        if hypothesis_engine is not None:
            pred = hypothesis_engine.predict({"entities": {"sample_0": {
                k.split(".", 1)[-1]: v for k, v in pre_features.items()
            }}}, alt_action)
            if pred.get("status") == "known" and pred.get("probs"):
                top_out = max(pred["probs"], key=lambda k: pred["probs"][k])
                return {"status": "identifiable", "outcome": top_out, "prob": pred["probs"][top_out]}

        return {"status": "unknown", "outcome": None, "prob": None}
