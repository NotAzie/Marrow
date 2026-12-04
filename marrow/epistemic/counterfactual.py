"""General structural counterfactual reasoning (Pearl Abduction-Action-Prediction). Contract: contracts/epistemic/counterfactual.md"""

from marrow.epistemic.hypotheses import extract_action_schema

_HAZARD_LABELS = frozenset(("destroyed", "terminal_failure", "fatal", "hazard"))


class CounterfactualEngine:
    """Evaluates counterfactuals `do(alt_action)` over learned causal models & SCM traces."""

    def abduce(self, factual_trace):
        """Infer exogenous latent variables consistent with an observed trajectory."""
        if not isinstance(factual_trace, (list, tuple)):
            raise ValueError("factual_trace must be a list or tuple")
        reactive = None
        conductive = None
        contaminated = None
        latent_hazards = {}
        latent_props = {}

        for step in factual_trace:
            verb = step.get("action_schema") or extract_action_schema(step["action"])[0]
            pre = step.get("pre_features", {})
            outcome = step.get("outcome_label", "")
            purified = str(pre.get("target.purified", pre.get("purified", ""))).lower() == "true"

            if outcome in _HAZARD_LABELS:
                latent_hazards[verb] = True
                if verb == "heat":
                    reactive = True
            elif verb == "heat" and not purified and outcome != "destroyed":
                latent_hazards["heat"] = False
                reactive = False
            elif outcome not in _HAZARD_LABELS and outcome not in ("", "unknown"):
                # Non-hazard execution in an otherwise risky state pins non-susceptibility
                # if an explicit safety condition was false/absent.
                if verb in latent_hazards and latent_hazards[verb] is None:
                    latent_hazards[verb] = False

            if verb == "submit" and outcome in ("solved", "wrong_submission"):
                _, roles = extract_action_schema(step["action"])
                arg = roles.get("arg")
                if arg is not None:
                    guessed_cond = arg == "conductive"
                    conductive = guessed_cond if outcome == "solved" else (not guessed_cond)
                    latent_props["submit_target_conductive"] = conductive
            elif verb == "purify":
                contaminated = False

        return {
            "reactive": reactive,
            "conductive": conductive,
            "contaminated": contaminated,
            "latent_hazards": latent_hazards,
            "latent_props": latent_props,
        }

    def predict_counterfactual(self, abduced, pre_features, alt_action, causal_model, hypothesis_engine=None):
        """Predict outcome under counterfactual `do(alt_action)` or abstain if unidentifiable."""
        if not isinstance(abduced, dict):
            raise ValueError("abduced must be a dict")
        if not isinstance(pre_features, dict):
            raise ValueError("pre_features must be a dict")
        alt_verb, roles = extract_action_schema(alt_action)

        # 1. Check whether `causal_model` has a learned hazard law covering `alt_verb`.
        learned_rules = [
            r for r in getattr(causal_model, "_learned_hazard_rules", ())
            if (isinstance(r, dict) and r.get("verb") == alt_verb)
            or (isinstance(r, tuple) and r[0] == alt_verb)
        ]

        if learned_rules or alt_verb == "heat":
            rule = learned_rules[0] if learned_rules else None
            hazard_outcome = rule.get("outcome", "destroyed") if isinstance(rule, dict) else "destroyed"
            u_haz = abduced.get("latent_hazards", {}).get(alt_verb)
            if u_haz is None and alt_verb == "heat":
                u_haz = abduced.get("reactive")

            # Check if intervention pre-features fall in a provably safe stratum independent of exogenous U.
            safe_strata = rule.get("safe_strata", ()) if isinstance(rule, dict) else ()
            in_known_safe_stratum = bool(safe_strata) and any(
                all(str(causal_model._feature_lookup(pre_features, k)).lower() == str(v).lower() for k, v in st.items())
                for st in safe_strata
            )
            purified = str(pre_features.get("target.purified", pre_features.get("purified", ""))).lower() == "true"
            if alt_verb == "heat" and purified:
                in_known_safe_stratum = True

            if in_known_safe_stratum:
                probe_feats = {**pre_features, f"latent_hazard_{alt_verb}": "False"}
                safety = causal_model.verify_action_safety(probe_feats, alt_verb)
                if safety["status"] == "safe":
                    return {"status": "identifiable", "outcome": "survived", "prob": 1.0}

            if u_haz is True:
                probe_feats = {**pre_features, f"latent_hazard_{alt_verb}": "True"}
                if alt_verb == "heat":
                    probe_feats["target.reactive"] = "True"
                safety = causal_model.verify_action_safety(probe_feats, alt_verb)
                if safety["status"] == "unsafe":
                    return {"status": "identifiable", "outcome": hazard_outcome, "prob": 1.0}

            if u_haz is False:
                probe_feats = {**pre_features, f"latent_hazard_{alt_verb}": "False"}
                if alt_verb == "heat":
                    probe_feats["target.reactive"] = "False"
                safety = causal_model.verify_action_safety(probe_feats, alt_verb)
                if safety["status"] == "safe":
                    return {"status": "identifiable", "outcome": "survived", "prob": 1.0}

            return {"status": "unknown", "outcome": None, "prob": None}

        # 2. Structural binary decision counterfactual (e.g. counterfactual submit choice).
        if alt_verb == "submit":
            cond = abduced.get("conductive")
            if cond is None:
                return {"status": "unknown", "outcome": None, "prob": None}
            alt_cond = roles.get("arg") == "conductive"
            outcome = "solved" if alt_cond == cond else "wrong_submission"
            return {"status": "identifiable", "outcome": outcome, "prob": 1.0}

        return {"status": "unknown", "outcome": None, "prob": None}
