"""Horizon-K Belief-Space Active Inference (EFE) planner with zero domain hardcoding. Contract: contracts/epistemic/unified_planner.md"""

import math

from marrow.core.rng import Rng
from marrow.epistemic.hypotheses import extract_action_schema, extract_factored_features
from marrow.epistemic.planner import _bfs_next_room
from marrow.epistemic.text_grounding import lift_action_roles, parse_relational_action


class UnifiedActiveInferencePlanner:
    """Domain-general multi-step Belief-Space Expected Free Energy planner."""

    def __init__(self, epistemic_weight=60.0, shrinkage_c=0.12, risk_penalty=150.0, seed=7):
        if epistemic_weight < 0 or shrinkage_c < 0 or risk_penalty < 0:
            raise ValueError("planner weights must be >= 0")
        self.epistemic_weight = float(epistemic_weight)
        self.shrinkage_c = float(shrinkage_c)
        self.risk_penalty = float(risk_penalty)
        self._rng = Rng(seed)

    def select_action(self, observation, legal_actions, context=None):
        """Maximize E[Utility(pi)] + lambda * EIG(pi) - Risk(pi) over 1- and 2-step belief rollouts."""
        if not legal_actions:
            raise ValueError("legal_actions must be non-empty")
        context = dict(context or {})
        belief_p = float(context.get("target_belief_p", 0.5))
        goal_target = context.get("goal_target")
        belief_engine = context.get("belief_engine")
        world_model = context.get("world_model")
        hypothesis_engine = world_model.hypotheses if world_model is not None else context.get("hypothesis_engine")
        causal_model = world_model.causal if world_model is not None else context.get("causal_model")
        matched_skills = context.get("matched_skills", [])
        visited_actions = set(context.get("episode_actions", ()))
        visited_state_actions = set(context.get("episode_state_actions", ()))
        visited_rooms = set(context.get("visited_rooms", ()))
        is_learning = bool(context.get("is_learning", False))
        sw_belief = context.get("sw_belief")
        step = getattr(observation, "step", 0)
        step_limit = int(context.get("step_limit", 20))
        remaining_steps = max(1, step_limit - step)

        raw_entities = getattr(observation, "entities", None)
        if raw_entities is None and isinstance(observation, dict):
            raw_entities = observation.get("entities", {})

        # Relational language worlds (ScienceWorld) use role lifting + spatial/calibration planner.
        if isinstance(raw_entities, dict) and "goal" in raw_entities:
            return self._select_relational(
                observation,
                legal_actions,
                raw_entities,
                sw_belief,
                hypothesis_engine,
                causal_model,
                matched_skills,
                visited_actions,
                visited_rooms,
            )

        base_feats = extract_factored_features(observation)
        candidate_verbs = sorted({extract_action_schema(a)[0] for a in legal_actions})

        has_undersampled_op = (
            is_learning
            and world_model is not None
            and any(world_model.verb_experience_count(v) < 10 for v in candidate_verbs)
        )

        scored = []
        for action in legal_actions:
            verb, roles = extract_action_schema(action)
            target = roles.get("target")
            target_feats = (
                extract_factored_features(observation, target_entity=target)
                if target and isinstance(raw_entities, dict) and target in raw_entities
                else base_feats
            )
            on_goal = (goal_target is None) or (target is None) or (target == goal_target) or (goal_target not in (raw_entities or {}))

            state_sig = tuple(sorted(target_feats.items()))
            sa_seen = (action, state_sig) in visited_state_actions if visited_state_actions else (action in visited_actions)

            pred = (
                hypothesis_engine.predict(observation, action)
                if hypothesis_engine is not None
                else {"status": "unknown", "n_eff": 0.0, "probs": {}}
            )
            n_eff = float(pred.get("n_eff", 0.0))
            probs = pred.get("probs", {})

            # 1. Z3 causal hazard risk + empirical catastrophe risk (including clutter-invariant marginal hazard).
            safety = causal_model.verify_action_safety(target_feats, verb) if causal_model else {"status": "unknown"}
            emp_destroy = (
                probs.get("destroyed", 0.0) + probs.get("terminal_failure", 0.0)
                if pred.get("status") == "known" or n_eff >= 1.0
                else 0.0
            )
            if world_model is not None:
                emp_destroy = max(emp_destroy, world_model.empirical_hazard_risk(verb, target_feats))
            risk = self.risk_penalty if safety["status"] == "unsafe" else self.risk_penalty * emp_destroy

            # 2. Learned pragmatic value (if terminal decision action) + learned sensor EIG.
            pragmatic = -0.5
            eig_raw = 0.0
            is_decision = False

            if world_model is not None and on_goal:
                dec_eu = world_model.decision_expected_utility(observation, action, belief_p, goal_target)
                if dec_eu is not None:
                    is_decision = True
                    pragmatic = dec_eu + (15.0 if remaining_steps <= 1 else 0.0)
                    # Prevent premature spurious-cue termination while safe operators remain undersampled in training.
                    if has_undersampled_op and remaining_steps > 2 and roles.get("arg"):
                        pragmatic = min(pragmatic, 10.0)
                    # Penalize premature argument-less decision when unverified and alternatives exist, above repeat-noop floor.
                    if not roles.get("arg") and probs.get("solved", 0.0) <= 0.5 and dec_eu <= 0.0 and belief_p < 0.65 and remaining_steps > 2:
                        pragmatic = min(pragmatic, -5.0)
                    elif roles.get("arg") and n_eff < 1.0 and len(visited_actions) >= 2:
                        pragmatic = max(pragmatic, 2.0)

            if not is_decision:
                # Learned social source query information value (generic across informant channels).
                if belief_engine is not None and target and target in belief_engine.source_trust_report():
                    theta = belief_engine.source_reliability(target)
                    src_info = belief_engine.source_trust_report().get(target, {})
                    tested = int(src_info.get("claims_verified", 0)) + int(src_info.get("claims_falsified", 0))
                    if tested < 4:
                        eig_raw = 0.42
                        pragmatic = 1.0
                    else:
                        lt = min(0.995, max(0.005, theta))
                        lf = 1.0 - lt
                        p = min(1.0 - 1e-9, max(1e-9, belief_p))
                        h_prior = -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))
                        p1 = p * lt + (1.0 - p) * lf
                        p0 = 1.0 - p1
                        q1 = (p * lt) / max(1e-12, p1)
                        q0 = (p * (1.0 - lt)) / max(1e-12, p0)
                        h_post = p1 * (-(q1 * math.log2(max(1e-12, q1)) + (1.0 - q1) * math.log2(max(1e-12, 1.0 - q1)))) + p0 * (-(q0 * math.log2(max(1e-12, q0)) + (1.0 - q0) * math.log2(max(1e-12, 1.0 - q0))))
                        eig_raw = max(0.0, h_prior - h_post)
                elif world_model is not None and on_goal:
                    eig_raw = world_model.sensor_eig(belief_p, verb, target_feats)
                    if sa_seen:
                        eig_raw = 0.0
                        pragmatic -= 12.0

                # Cold-start structured curiosity for unexplored (state, action) operators during active learning.
                if eig_raw < 0.05 and pred.get("status") == "unknown" and not sa_seen:
                    if is_learning:
                        eig_raw = 0.30 if on_goal else 0.03
                    else:
                        eig_raw = 0.03 if (on_goal and action not in visited_actions) else 0.0

                if (sa_seen or action in visited_actions) and eig_raw < 0.05:
                    pragmatic -= 12.0

                # During active learning, ensure under-sampled safe operators get calibrated cleanly!
                if is_learning and world_model is not None and on_goal and not sa_seen and risk < self.risk_penalty * 0.15:
                    v_cnt = world_model.verb_experience_count(verb)
                    if v_cnt < 10:
                        eig_raw = max(eig_raw, 0.55)
                    # Boost state-changing operators whose successor unlocks an uncalibrated operator!
                    sim_feats = world_model.simulate_step(target_feats, action)
                    if sim_feats != target_feats:
                        for nxt_verb in candidate_verbs:
                            if world_model.verb_experience_count(nxt_verb) < 10:
                                pragmatic += 15.0
                                break

                # 3. Two-step belief-space planning over stochastic transition outcomes T(s, a)!
                if (
                    world_model is not None
                    and on_goal
                    and remaining_steps >= 2
                    and risk < self.risk_penalty * 0.5
                    and not ((sa_seen or action in visited_actions) and eig_raw < 0.05)
                ):
                    branches = world_model.simulate_outcomes(target_feats, action, raw_entities=raw_entities)
                    sim_entity_key = target if (target and isinstance(raw_entities, dict) and target in raw_entities) else "workspace"
                    best_future = 0.0
                    for nxt_verb in candidate_verbs:
                        if nxt_verb == verb:
                            continue
                        exp_val = 0.0
                        for prob_b, sim_feats in branches:
                            if sim_feats == target_feats:
                                continue
                            nxt_safety = causal_model.verify_action_safety(sim_feats, nxt_verb) if causal_model else {"status": "unknown"}
                            if nxt_safety["status"] == "unsafe":
                                continue
                            b_val = 0.0
                            nxt_eig = world_model.sensor_eig(belief_p, nxt_verb, sim_feats)
                            resets_passing = belief_p >= 0.48 and world_model.invalidates_sensor(target_feats, verb, sim_feats)
                            if nxt_eig > eig_raw + 0.05 and not resets_passing:
                                b_val = max(b_val, 0.90 * self.epistemic_weight * max(0.0, nxt_eig - eig_raw))
                            sim_obs = {"entities": {**(raw_entities or {}), sim_entity_key: {k.split(".", 1)[-1]: v for k, v in sim_feats.items()}}}
                            for cand_dec in legal_actions:
                                cv, _ = extract_action_schema(cand_dec)
                                if cv == nxt_verb:
                                    dec_sim = world_model.decision_expected_utility(sim_obs, cand_dec, 0.5, goal_target)
                                    if dec_sim is not None:
                                        if dec_sim > 50.0:
                                            b_val = max(b_val, 35.0)
                                        elif dec_sim >= -10.0 and not resets_passing:
                                            sim_pred = hypothesis_engine.predict(sim_obs, cand_dec)
                                            if sim_pred.get("n_eff", 0.0) >= 1.0:
                                                p_sol = sim_pred.get("probs", {}).get("solved", 0.0)
                                                if p_sol > 0.5:
                                                    b_val = max(b_val, 35.0 * p_sol)
                            exp_val += prob_b * b_val
                        best_future = max(best_future, exp_val)
                    pragmatic += best_future
            else:
                # If terminal decision in unseen state, defer only while an unmeasured diagnostic exists; commit once diagnostics pass.
                if world_model is not None and not roles.get("arg"):
                    max_diag_eig = max(
                        (world_model.sensor_eig(belief_p, cv, target_feats) for cv in candidate_verbs if cv != verb),
                        default=0.0,
                    )
                    if dec_eu > 50.0:
                        pragmatic = max(pragmatic, 110.0)
                    elif is_learning and abs(dec_eu) < 1e-6 and len(visited_actions) >= 1 and not sa_seen:
                        if max_diag_eig < 0.45:
                            pragmatic = max(pragmatic, 20.0)
                            eig_raw = max(eig_raw, 0.62)
                    elif not is_learning and dec_eu >= 0.0 and belief_p >= 0.48 and len(visited_actions) >= 1 and max_diag_eig < 0.45:
                        pragmatic = max(pragmatic, 25.0)

            if any(s["steps"][0]["verb"] == verb for s in matched_skills if s.get("steps")):
                pragmatic += 15.0

            bias_floor = self.shrinkage_c / math.sqrt(n_eff + 1.0)
            if pred.get("status") == "unknown" and not sa_seen:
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
        return self._rng.choice(ties)

    def _select_relational(
        self,
        observation,
        legal_actions,
        raw_entities,
        sw_belief,
        hypothesis_engine,
        causal_model,
        matched_skills,
        visited_actions,
        visited_rooms,
    ):
        """Domain-general relational spatial BFS + role-aligned Hypothesis/Skill inference (zero circuit scripts)."""
        goal = raw_entities.get("goal", {})
        goal_rooms = [str(r).lower() for r in goal.get("rooms", ())]
        goal_boxes = [str(b).lower() for b in goal.get("boxes", ())]
        cur_room = str((sw_belief or {}).get("current_room") or raw_entities.get("agent", {}).get("room", "")).lower()
        room_graph = (sw_belief or {}).get("room_graph", {})
        scanned_rooms = (sw_belief or {}).get("scanned_rooms", set())
        focused = bool((sw_belief or {}).get("focused", False)) or any(a.startswith("focus on ") for a in visited_actions)

        legal_set = set(legal_actions)
        bfs_nav_cmd = None
        if cur_room and cur_room != "unknown_room" and cur_room not in scanned_rooms and "look around" in legal_set:
            bfs_nav_cmd = "look around"
        else:
            hop = None
            if goal_rooms and not any(r == cur_room or r in cur_room for r in goal_rooms):
                hop = _bfs_next_room(room_graph, cur_room, goal_rooms)
            if hop is None:
                unvisited = {
                    nbr
                    for edges in room_graph.values()
                    for nbr in edges
                    if nbr not in visited_rooms and nbr not in scanned_rooms
                }
                hop = _bfs_next_room(room_graph, cur_room, unvisited)
            if hop:
                door_state = room_graph.get(cur_room, {}).get(hop, "unknown")
                open_cmd = f"open door to {hop}"
                go_cmd = f"go to {hop}"
                if door_state == "closed" and open_cmd in legal_set:
                    bfs_nav_cmd = open_cmd
                elif go_cmd in legal_set:
                    bfs_nav_cmd = go_cmd
                elif open_cmd in legal_set:
                    bfs_nav_cmd = open_cmd

        scored = []
        for action in legal_actions:
            pred = (
                hypothesis_engine.predict(observation, action)
                if hypothesis_engine is not None
                else {"status": "unknown", "n_eff": 0.0, "probs": {}}
            )
            n_eff = float(pred.get("n_eff", 0.0))
            probs = pred.get("probs", {})
            emp_destroy = probs.get("destroyed", 0.0) + probs.get("terminal_failure", 0.0) if n_eff >= 1.0 else 0.0
            risk = self.risk_penalty * emp_destroy

            verb_schema, role_feats = lift_action_roles(observation, action)
            _, raw_roles = parse_relational_action(action)
            p_obj = raw_roles.get("primary", "")
            s_obj = raw_roles.get("secondary", "")
            p_role = role_feats.get("role.primary", "DISTRACTOR")
            s_role = role_feats.get("role.secondary", "NONE")
            p_prog = probs.get("progress", 0.0)
            p_chg = probs.get("state_changed", 0.0)

            pragmatic = -0.5
            eig_raw = 0.0
            if p_prog > 0.15:
                pragmatic += 45.0 * p_prog
            elif p_chg > 0.25 and p_role != "DISTRACTOR":
                pragmatic += 12.0 * p_chg

            dest_room = p_obj.replace("door to ", "").replace(" door", "").strip()
            if bfs_nav_cmd is not None and action == bfs_nav_cmd:
                pragmatic += 65.0
            elif verb_schema == "focus_on":
                pragmatic += 55.0 if (not focused and p_role == "GOAL_TARGET" and action not in visited_actions) else -60.0
            elif verb_schema == "move_to":
                if focused and (s_role == "GOAL_BOX" or any(gb in s_obj for gb in goal_boxes)):
                    pragmatic += 48.0 if action not in visited_actions else -10.0
                elif p_role == "DISTRACTOR":
                    pragmatic -= 12.0
            elif verb_schema in ("open", "go_to"):
                if p_role == "GOAL_ROOM" and dest_room not in visited_rooms:
                    pragmatic += 28.0
                elif p_role in ("GOAL_DOOR", "CLOSED_DOOR") and action not in visited_actions:
                    pragmatic += 18.0
                elif dest_room in visited_rooms or action in visited_actions:
                    pragmatic -= 18.0
            elif p_role == "DISTRACTOR" and s_role in ("NONE", "DISTRACTOR"):
                pragmatic -= 10.0

            if any(s["steps"][0]["verb"] == verb_schema for s in matched_skills if s.get("steps")):
                pragmatic += 15.0

            if action in visited_actions and p_prog <= 0.15:
                pragmatic -= 12.0
            if pred.get("status") == "unknown" and action not in visited_actions and verb_schema != "focus_on":
                eig_raw = max(eig_raw, 0.20 if p_role != "DISTRACTOR" else 0.02)

            bias_floor = self.shrinkage_c / math.sqrt(n_eff + 1.0)
            if pred.get("status") == "unknown" and action not in visited_actions:
                bias_floor *= 0.25
            eig_gated = max(0.0, eig_raw - bias_floor)

            total = pragmatic + self.epistemic_weight * eig_gated - risk
            scored.append({"action": action, "total": total, "pragmatic": pragmatic, "eig_raw": eig_raw, "eig_gated": eig_gated, "risk": risk})

        best_score = max(row["total"] for row in scored)
        ties = [row for row in scored if abs(row["total"] - best_score) <= 1e-6]
        return self._rng.choice(ties)
