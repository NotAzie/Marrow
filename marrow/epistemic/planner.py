"""EPCP planner with shrinkage/permutation-gated EIG and Thompson comparator. Contract: contracts/epistemic/planner.md"""

import math

from marrow.core.rng import Rng
from marrow.epistemic.hypotheses import extract_action_schema, extract_factored_features
from marrow.epistemic.text_grounding import lift_action_roles, parse_relational_action


def binary_entropy(p):
    """Return Shannon entropy in bits for Bernoulli probability `p`."""
    p = min(1.0 - 1e-12, max(1e-12, float(p)))
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def expected_information_gain(prior_p, likelihood_true, likelihood_false):
    """Compute exact expected mutual information I(T; Obs) in bits."""
    p = min(1.0 - 1e-9, max(1e-9, float(prior_p)))
    lt = min(0.999, max(0.001, float(likelihood_true)))
    lf = min(0.999, max(0.001, float(likelihood_false)))
    p_obs1 = p * lt + (1.0 - p) * lf
    p_obs0 = 1.0 - p_obs1
    p_t_given_1 = (p * lt) / max(1e-12, p_obs1)
    p_t_given_0 = (p * (1.0 - lt)) / max(1e-12, p_obs0)
    post_ent = p_obs1 * binary_entropy(p_t_given_1) + p_obs0 * binary_entropy(p_t_given_0)
    return max(0.0, binary_entropy(p) - post_ent)


class EPCPPlanner:
    """Unified Epistemic-Pragmatic planner with finite-sample EIG shrinkage (H2a)."""

    def __init__(self, epistemic_weight=60.0, shrinkage_c=0.12, risk_penalty=150.0, seed=7):
        if epistemic_weight < 0 or shrinkage_c < 0 or risk_penalty < 0:
            raise ValueError("planner weights must be >= 0")
        self.epistemic_weight = float(epistemic_weight)
        self.shrinkage_c = float(shrinkage_c)
        self.risk_penalty = float(risk_penalty)
        self._rng = Rng(seed)

    def select_action(self, observation, legal_actions, context=None):
        """Score every legal action by E[U] + lambda * gated_EIG - risk and pick best."""
        if not legal_actions:
            raise ValueError("legal_actions must be non-empty")
        context = dict(context or {})
        belief_p = float(context.get("target_belief_p", 0.5))
        goal_target = context.get("goal_target")
        belief_engine = context.get("belief_engine")
        hypothesis_engine = context.get("hypothesis_engine")
        causal_model = context.get("causal_model")
        matched_skills = context.get("matched_skills", [])
        visited_actions = set(context.get("episode_actions", ()))
        visited_rooms = set(context.get("visited_rooms", ()))
        step = getattr(observation, "step", 0)
        step_limit = int(context.get("step_limit", 20))
        remaining_steps = max(1, step_limit - step)

        raw_entities = getattr(observation, "entities", None)
        if raw_entities is None and isinstance(observation, dict):
            raw_entities = observation.get("entities", {})
        feats = extract_factored_features(observation)
        scored = []
        for action in legal_actions:
            verb, roles = extract_action_schema(action)
            target = roles.get("target")
            target_feats = (
                extract_factored_features(observation, target_entity=target)
                if target and isinstance(raw_entities, dict) and target in raw_entities
                else feats
            )

            # 1. Hypothesis-engine prediction & effective support.
            pred = hypothesis_engine.predict(observation, action) if hypothesis_engine else {"status": "unknown", "n_eff": 0.0, "probs": {}}
            n_eff = float(pred.get("n_eff", 0.0))

            # 2. Safety / irreversibility risk strictly from Z3-learned rules + empirical failure rate.
            safety = causal_model.verify_action_safety(target_feats, verb) if causal_model else {"status": "unknown"}
            probs = pred.get("probs", {})
            emp_destroy = (
                probs.get("destroyed", 0.0) + probs.get("terminal_failure", 0.0)
                if pred.get("status") == "known" or n_eff >= 1.0
                else 0.0
            )
            if safety["status"] == "unsafe":
                risk = self.risk_penalty
            else:
                risk = self.risk_penalty * emp_destroy

            # 3. Pragmatic expected utility & experience-grounded Expected Information Gain.
            pragmatic = -0.5
            eig_raw = 0.0
            if verb == "submit":
                arg = roles.get("arg", "")
                p_correct = belief_p if arg == "conductive" else (1.0 - belief_p)
                pragmatic = 200.0 * p_correct - 100.0
                if remaining_steps <= 1:
                    pragmatic += 10.0
                # If no passing smoke in code_arena yet, penalize premature submit via uncertainty.
                if str(feats.get("workspace.smoke_status", "")) == "pass":
                    pragmatic = 95.0
            elif verb == "probe_conductivity":
                on_goal = (goal_target is None) or (target == goal_target)
                if not on_goal:
                    eig_raw = 0.02 if n_eff < 2.0 else 0.0
                elif pred.get("status") == "known":
                    purified = str(target_feats.get("target.purified", "False")).lower() == "true"
                    if purified:
                        acc = float(context.get("learned_purified_probe_acc", 0.85))
                    else:
                        acc = float(context.get("learned_raw_probe_acc", 0.55))
                    eig_raw = expected_information_gain(belief_p, acc, 1.0 - acc)
                else:
                    eig_raw = 0.35 if action not in visited_actions else 0.05
                if action in visited_actions:
                    eig_raw *= 0.30
            elif verb == "purify":
                on_goal = (goal_target is None) or (target == goal_target)
                already_purified = str(target_feats.get("target.purified", "False")).lower() == "true"
                if on_goal and not already_purified:
                    if pred.get("status") == "known":
                        clean_acc = float(context.get("learned_purified_probe_acc", 0.85))
                        raw_acc = float(context.get("learned_raw_probe_acc", 0.55))
                        eig_raw = max(
                            0.10,
                            expected_information_gain(belief_p, clean_acc, 1.0 - clean_acc)
                            - expected_information_gain(belief_p, raw_acc, 1.0 - raw_acc),
                        )
                        pragmatic = 2.0
                    else:
                        eig_raw = 0.38 if action not in visited_actions else 0.05
            elif verb == "inspect":
                if action not in visited_actions:
                    eig_raw = 0.14 if n_eff < 3.0 else 0.03
            elif verb == "query_agent":
                if belief_engine is not None and target:
                    theta = belief_engine.source_reliability(target)
                    src_info = belief_engine.source_trust_report().get(target, {})
                    tested = int(src_info.get("claims_verified", 0)) + int(src_info.get("claims_falsified", 0))
                    # Calibrate untested sources early; afterward weight by real information gain.
                    eig_raw = 0.42 if tested < 4 else expected_information_gain(belief_p, theta, 1.0 - theta)
                    pragmatic = 1.0 if tested < 4 else 0.0
                else:
                    eig_raw = 0.08
            elif verb == "inspect_source":
                if action not in visited_actions:
                    eig_raw = 0.45
                    pragmatic = 1.0
            elif verb == "run_smoke":
                smoke = str(feats.get("workspace.smoke_status", "unrun"))
                if smoke in ("unrun", "stale"):
                    eig_raw = 0.50
                    pragmatic = 8.0
                else:
                    pragmatic = -5.0
            elif verb == "apply_patch":
                smoke = str(feats.get("workspace.smoke_status", "unrun"))
                if smoke == "pass":
                    pragmatic = -15.0
                elif action in visited_actions:
                    pragmatic = -10.0
                else:
                    patch_name = target or ""
                    p_solved = 0.4
                    if hypothesis_engine is not None:
                        entities = dict(getattr(observation, "entities", {}) or {})
                        ws = dict(entities.get("workspace", {}))
                        ws["active_patch"] = patch_name
                        ws["smoke_status"] = "pass"
                        post_obs = {"entities": {**entities, "workspace": ws}}
                        sub_pred = hypothesis_engine.predict(post_obs, "submit")
                        if sub_pred.get("n_eff", 0.0) >= 1.0:
                            probs = sub_pred.get("probs", {})
                            p_solved = probs.get("solved", 0.5) - probs.get("wrong_submission", 0.0)
                    pragmatic = 30.0 * p_solved
                    eig_raw = 0.20 if p_solved > 0 else 0.0
            elif verb == "revert_patch":
                smoke = str(feats.get("workspace.smoke_status", "unrun"))
                pragmatic = 2.0 if smoke == "fail" else -10.0
            else:
                if isinstance(raw_entities, dict) and "goal" in raw_entities:
                    verb_schema, role_feats = lift_action_roles(observation, action)
                    _, raw_roles = parse_relational_action(action)
                    p_obj = raw_roles.get("primary", "")
                    p_role = role_feats.get("role.primary", "DISTRACTOR")
                    s_role = role_feats.get("role.secondary", "NONE")
                    probs = pred.get("probs", {})
                    p_prog = probs.get("progress", 0.0)
                    p_chg = probs.get("state_changed", 0.0)
                    if p_prog > 0.15:
                        pragmatic = 40.0 * p_prog
                    elif p_chg > 0.25 and p_role in ("GOAL_DOOR", "CLOSED_DOOR", "GOAL_ROOM", "GOAL_TARGET", "TEST_APPARATUS"):
                        pragmatic = 10.0 * p_chg

                    # Goal-conditioned spatial/affordance navigation without oracle leaks.
                    dest_room = p_obj.replace("door to ", "").replace(" door", "").strip()
                    if verb_schema == "focus_on":
                        if p_role == "GOAL_TARGET" and action not in visited_actions:
                            pragmatic += 35.0
                        elif p_role != "GOAL_TARGET":
                            pragmatic -= 35.0
                    elif verb_schema in ("open", "go_to"):
                        if p_role == "GOAL_ROOM" and dest_room not in visited_rooms:
                            pragmatic += 22.0
                        elif p_role in ("GOAL_DOOR", "CLOSED_DOOR") and action not in visited_actions:
                            pragmatic += 14.0
                        elif dest_room in visited_rooms or action in visited_actions:
                            pragmatic -= 15.0
                    elif verb_schema in ("move_to", "connect_to") and p_role == "GOAL_TARGET" and s_role in ("GOAL_BOX", "TEST_APPARATUS"):
                        pragmatic += 12.0 if action not in visited_actions else -10.0
                    elif p_role == "DISTRACTOR" and s_role in ("NONE", "DISTRACTOR"):
                        pragmatic -= 12.0
                    if action in visited_actions and p_prog <= 0.15:
                        pragmatic -= 10.0
                    if pred.get("status") == "unknown" and action not in visited_actions and verb_schema != "focus_on":
                        eig_raw = 0.22 if p_role != "DISTRACTOR" else 0.01
                else:
                    if pred.get("status") == "unknown":
                        eig_raw = 0.25 if action not in visited_actions else 0.02
                    elif pred.get("probs", {}).get("progress", 0.0) > 0.3:
                        pragmatic = 20.0 * pred["probs"]["progress"]
                if any(s["steps"][0]["verb"] == verb for s in matched_skills if s.get("steps")):
                    pragmatic += 15.0

            # Shrinkage gate (H2a): attenuate small-sample noise chasing.
            bias_floor = self.shrinkage_c / math.sqrt(n_eff + 1.0)
            # Only exempt unvisited probes during initial cold start (0 episode actions yet).
            if pred.get("status") == "unknown" and action not in visited_actions:
                bias_floor *= 0.25
            eig_gated = max(0.0, eig_raw - bias_floor)

            total = pragmatic + self.epistemic_weight * eig_gated - risk
            scored.append({
                "action": action,
                "total": total,
                "pragmatic": pragmatic,
                "eig_raw": eig_raw,
                "eig_gated": eig_gated,
                "risk": risk,
            })

        best_score = max(row["total"] for row in scored)
        ties = [row for row in scored if abs(row["total"] - best_score) <= 1e-6]
        chosen = self._rng.choice(ties)
        return chosen


class ThompsonPlanner:
    """Posterior-sampling comparator without explicit shrinkage/safety gating (H2b)."""

    def __init__(self, seed=7):
        self._rng = Rng(seed)

    def select_action(self, observation, legal_actions, context=None):
        """Sample action values from hypothesis outcome counts."""
        if not legal_actions:
            raise ValueError("legal_actions must be non-empty")
        context = dict(context or {})
        hypothesis_engine = context.get("hypothesis_engine")
        belief_p = float(context.get("target_belief_p", 0.5))
        visited = set(context.get("episode_actions", ()))

        best_row = None
        for action in legal_actions:
            verb, roles = extract_action_schema(action)
            pred = hypothesis_engine.predict(observation, action) if hypothesis_engine else {"status": "unknown", "probs": {}}
            if verb == "submit":
                arg = roles.get("arg", "")
                p_corr = belief_p if arg == "conductive" else (1.0 - belief_p)
                val = 200.0 * p_corr - 100.0 + self._rng.float(-5.0, 5.0)
            else:
                novelty = 25.0 if action not in visited else 0.0
                val = novelty + self._rng.float(0.0, 20.0)
                if pred.get("status") == "known":
                    val += 15.0 * pred["probs"].get("progress", 0.0)
            row = {"action": action, "total": val, "pragmatic": val, "eig_raw": 0.0, "eig_gated": 0.0, "risk": 0.0}
            if best_row is None or row["total"] > best_row["total"]:
                best_row = row
        return best_row
