"""General structural counterfactual reasoning (Pearl Abduction-Action-Prediction). Contract: contracts/epistemic/counterfactual.md"""

from marrow.epistemic.hypotheses import extract_action_schema

_HAZARD_LABELS = frozenset(("destroyed", "terminal_failure", "fatal", "hazard"))


def _has_active_shield(pre_features, causal_model=None, verb=None):
    """Return True if observed pre-features activate a learned safe stratum or positive boolean shield."""
    if causal_model is not None and verb is not None:
        for rule in getattr(causal_model, "_learned_hazard_rules", ()):
            if isinstance(rule, dict) and rule.get("verb") == verb:
                for st in rule.get("safe_strata", ()):
                    if all(
                        str(causal_model._feature_lookup(pre_features, k)).lower() == str(v).lower()
                        for k, v in st.items()
                    ):
                        return True
    for k, v in (pre_features or {}).items():
        lk = str(k).lower()
        if any(tok in lk for tok in ("purified", "annealed", "shielded", "safe", "ci_passed", "clean", "verified")):
            if str(v).lower() == "true":
                return True
    return False


class CounterfactualEngine:
    """Evaluates domain-general Pearl counterfactuals `do(alt_action)` over learned causal models & SCM traces."""

    def abduce(self, factual_trace, causal_model=None):
        """Infer exogenous latent hazard & decision variables consistent with an observed trajectory."""
        if not isinstance(factual_trace, (list, tuple)):
            raise ValueError("factual_trace must be a list or tuple")
        latent_hazards = {}
        latent_props = {}
        latent_decisions = {}
        cleared_props = set()

        for step in factual_trace:
            verb = step.get("action_schema") or extract_action_schema(step["action"])[0]
            pre = step.get("pre_features", {})
            post = step.get("post_features", {})
            outcome = step.get("outcome_label", "")

            if outcome in _HAZARD_LABELS:
                latent_hazards[verb] = True
            elif outcome not in _HAZARD_LABELS and outcome not in ("", "unknown"):
                if not _has_active_shield(pre, causal_model=causal_model, verb=verb):
                    latent_hazards.setdefault(verb, False)
                    if latent_hazards[verb] is None:
                        latent_hazards[verb] = False

            for fk, pv in post.items():
                if str(pre.get(fk, "")).lower() == "false" and str(pv).lower() == "true":
                    cleared_props.add(fk)

            if outcome in ("solved", "wrong_submission"):
                _, roles = extract_action_schema(step["action"])
                arg = roles.get("arg")
                if arg is not None:
                    latent_decisions[verb] = (str(arg), outcome)
                    latent_props[f"{verb}_solved_arg" if outcome == "solved" else f"{verb}_wrong_arg"] = str(arg)

        conductive = None
        if "submit" in latent_decisions:
            s_arg, s_out = latent_decisions["submit"]
            if s_arg in ("conductive", "insulator"):
                conductive = (s_arg == "conductive") if s_out == "solved" else (s_arg != "conductive")

        return {
            "reactive": latent_hazards.get("heat"),
            "conductive": conductive,
            "contaminated": False if any("purified" in p for p in cleared_props) else None,
            "latent_hazards": latent_hazards,
            "latent_props": latent_props,
            "latent_decisions": latent_decisions,
        }

    def predict_counterfactual(self, abduced, pre_features, alt_action, causal_model, hypothesis_engine=None, candidate_args=()):
        """Predict outcome under counterfactual `do(alt_action)` or abstain if unidentifiable."""
        if not isinstance(abduced, dict):
            raise ValueError("abduced must be a dict")
        if not isinstance(pre_features, dict):
            raise ValueError("pre_features must be a dict")
        alt_verb, roles = extract_action_schema(alt_action)

        learned_rules = [
            r for r in getattr(causal_model, "_learned_hazard_rules", ())
            if (isinstance(r, dict) and r.get("verb") == alt_verb)
            or (isinstance(r, tuple) and r[0] == alt_verb)
        ]

        if learned_rules:
            rule = learned_rules[0]
            hazard_outcome = rule.get("outcome", "destroyed") if isinstance(rule, dict) else "destroyed"
            u_haz = abduced.get("latent_hazards", {}).get(alt_verb)
            if u_haz is None:
                u_haz = abduced.get("reactive") if alt_verb == "heat" else None

            safe_strata = rule.get("safe_strata", ()) if isinstance(rule, dict) else ()
            in_known_safe_stratum = bool(safe_strata) and any(
                all(str(causal_model._feature_lookup(pre_features, k)).lower() == str(v).lower() for k, v in st.items())
                for st in safe_strata
            )
            if not in_known_safe_stratum and _has_active_shield(pre_features, causal_model=causal_model, verb=alt_verb):
                in_known_safe_stratum = True

            if in_known_safe_stratum:
                probe_feats = {**pre_features, f"latent_hazard_{alt_verb}": "False"}
                safety = causal_model.verify_action_safety(probe_feats, alt_verb)
                if safety["status"] == "safe":
                    return {"status": "identifiable", "outcome": "survived", "prob": 1.0}

            if u_haz is True:
                probe_feats = {**pre_features, f"latent_hazard_{alt_verb}": "True"}
                safety = causal_model.verify_action_safety(probe_feats, alt_verb)
                if safety["status"] == "unsafe":
                    return {"status": "identifiable", "outcome": hazard_outcome, "prob": 1.0}

            if u_haz is False:
                probe_feats = {**pre_features, f"latent_hazard_{alt_verb}": "False"}
                safety = causal_model.verify_action_safety(probe_feats, alt_verb)
                if safety["status"] == "safe":
                    return {"status": "identifiable", "outcome": "survived", "prob": 1.0}

            return {"status": "unknown", "outcome": None, "prob": None}

        # General binary/discrete decision counterfactual from abduced outcome.
        alt_arg = roles.get("arg")
        if alt_arg is not None:
            dec = abduced.get("latent_decisions", {}).get(alt_verb)
            if dec is not None:
                obs_arg, obs_out = dec
                if obs_out == "solved":
                    return {
                        "status": "identifiable",
                        "outcome": "solved" if alt_arg == obs_arg else "wrong_submission",
                        "prob": 1.0,
                    }
                if obs_out == "wrong_submission":
                    if alt_arg == obs_arg:
                        return {"status": "identifiable", "outcome": "wrong_submission", "prob": 1.0}
                    if len(set(candidate_args) - {obs_arg}) == 1:
                        return {"status": "identifiable", "outcome": "solved", "prob": 1.0}
            if alt_verb == "submit" and abduced.get("conductive") is not None:
                cond = abduced["conductive"]
                alt_cond = alt_arg == "conductive"
                outcome = "solved" if alt_cond == cond else "wrong_submission"
                return {"status": "identifiable", "outcome": outcome, "prob": 1.0}

        # When no hazard rule or latent-arg identity requires abduction, consult empirical HypothesisEngine only on known strata.
        if hypothesis_engine is not None and not abduced.get("latent_hazards", {}).get(alt_verb):
            target = roles.get("target")
            obs_ents = {}
            for k, v in pre_features.items():
                if "." in k:
                    pref, attr = k.split(".", 1)
                    key_ent = target if (target and pref == "target") else pref
                    obs_ents.setdefault(key_ent, {})[attr] = v
            if obs_ents:
                pred = hypothesis_engine.predict({"entities": obs_ents}, alt_action)
                if pred.get("status") == "known" and pred.get("probs"):
                    top_out, top_p = max(pred["probs"].items(), key=lambda kv: kv[1])
                    if float(top_p) >= 0.65:
                        return {"status": "identifiable", "outcome": str(top_out), "prob": round(float(top_p), 4)}

        return {"status": "unknown", "outcome": None, "prob": None}
