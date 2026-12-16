"""EPCP planner (shrinkage-gated EIG + spatial/circuit planning) and real Dirichlet Thompson Sampling. Contract: contracts/epistemic/planner.md"""

import collections
import math

from marrow.core.rng import Rng
from marrow.epistemic.action_risk import action_risk_cost
from marrow.epistemic.hypotheses import extract_action_schema, extract_factored_features
from marrow.epistemic.text_grounding import _names_match, lift_action_roles, parse_relational_action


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


def _sample_gamma(rng, alpha):
    """Seeded Marsaglia-Tsang Gamma(alpha, 1) sampler using `Rng.float`."""
    alpha = float(alpha)
    if alpha <= 0.0:
        return 1e-9
    if alpha < 1.0:
        u = max(1e-12, rng.float(0.0, 1.0))
        return _sample_gamma(rng, alpha + 1.0) * (u ** (1.0 / alpha))
    d = alpha - (1.0 / 3.0)
    c = 1.0 / math.sqrt(9.0 * d)
    while True:
        u1 = max(1e-12, rng.float(0.0, 1.0))
        u2 = rng.float(0.0, 1.0)
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        v = (1.0 + c * z) ** 3
        if v <= 0.0:
            continue
        u = max(1e-12, rng.float(0.0, 1.0))
        if u < 1.0 - 0.0331 * (z ** 4) or math.log(u) < 0.5 * (z ** 2) + d * (1.0 - v + math.log(v)):
            return d * v


def _sample_dirichlet(rng, alphas):
    """Sample a probability vector from Dirichlet(alphas) using seeded Gamma draws."""
    draws = [_sample_gamma(rng, a) for a in alphas]
    total = sum(draws)
    if total <= 0.0:
        return [1.0 / len(alphas)] * len(alphas)
    return [d / total for d in draws]


def _bfs_next_room(room_graph, start, targets):
    """Return immediate neighbor room on shortest path from `start` to any room in `targets`."""
    if not start or start == "unknown_room" or not targets:
        return None
    target_set = {t.lower() for t in targets}
    if start in target_set:
        return None
    queue = collections.deque([(start, None)])
    seen = {start}
    while queue:
        room, first_hop = queue.popleft()
        neighbors = sorted(room_graph.get(room, {}).keys())
        for nxt in neighbors:
            hop = nxt if first_hop is None else first_hop
            if nxt in target_set or any(t in nxt for t in target_set):
                return hop
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, hop))
    return None


def _find_connect_cmd(legal_actions, src_obj, src_term, dst_obj, dst_term):
    """Find legal `connect X to Y` command matching arbitrary simulator phrasing."""
    for act in legal_actions:
        schema, roles = parse_relational_action(act)
        if schema != "connect_to":
            continue
        p = roles.get("primary", "")
        s = roles.get("secondary", "")
        if src_obj in p and (not src_term or src_term in p):
            if dst_obj in s and (not dst_term or dst_term in s):
                return act
    return None


def _desired_relational_action(legal_actions, raw_entities, sw_belief):
    """Derive next relational subgoal action strictly from visible state, task text, and legal affordances."""
    if not sw_belief:
        return None
    goal = raw_entities.get("goal", {})
    goal_targets = [str(t).lower() for t in goal.get("targets", ())]
    goal_rooms = [str(r).lower() for r in goal.get("rooms", ())]
    pos_box = str(goal.get("positive_box", "")).lower()
    neg_box = str(goal.get("negative_box", "")).lower()

    cur_room = str(sw_belief.get("current_room", "")).lower()
    scanned_rooms = sw_belief.get("scanned_rooms", set())
    room_graph = sw_belief.get("room_graph", {})
    visited_rooms = sw_belief.get("visited_rooms", set())
    focused = bool(sw_belief.get("focused", False))
    circuit_checked = bool(sw_belief.get("circuit_checked", False))
    bulb_on = sw_belief.get("bulb_on")

    in_goal_room = any(r == cur_room or r in cur_room for r in goal_rooms) if goal_rooms else False
    legal_set = set(legal_actions)

    # 0. Observe current room once on entry so doors and room contents populate room_graph.
    if cur_room and cur_room != "unknown_room" and cur_room not in scanned_rooms and "look around" in legal_set:
        return "look around"

    # 1. Navigate toward goal room via shortest-path BFS (or explore unvisited neighbor rooms).
    if goal_rooms and not in_goal_room:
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
            if door_state == "closed" and open_cmd in legal_set:
                return open_cmd
            go_cmd = f"go to {hop}"
            if go_cmd in legal_set:
                return go_cmd
            if open_cmd in legal_set:
                return open_cmd

        for act in legal_actions:
            schema, roles = parse_relational_action(act)
            p = roles.get("primary", "")
            if schema == "go_to" and any(_names_match(r, p) for r in goal_rooms):
                return act
            if schema == "open" and any(r in p for r in goal_rooms):
                return act

    # 2. Focus strictly on the task goal target before interacting.
    if not focused and goal_targets:
        for act in legal_actions:
            schema, roles = parse_relational_action(act)
            if schema == "focus_on" and any(_names_match(t, roles.get("primary", "")) for t in goal_targets):
                return act

    # 3. Once circuit result is known (ON -> conductive, or OFF verified by positive control -> nonconductive), place target.
    if focused and circuit_checked and goal_targets:
        app = sw_belief.get("apparatus", {})
        can_decide = (bulb_on is True) or (bulb_on is False and app.get("control_passed", False))
        if can_decide and bulb_on is not None:
            chosen_box = pos_box if bulb_on else neg_box
            if chosen_box:
                for act in legal_actions:
                    schema, roles = parse_relational_action(act)
                    if schema == "move_to":
                        p = roles.get("primary", "")
                        s = roles.get("secondary", "")
                        if any(_names_match(t, p) for t in goal_targets) and _names_match(chosen_box, s):
                            return act

    # 4. Construct a minimal closed electrical test circuit: battery+ -> w1 -> bulb+ -> bulb- -> w2 -> target -> w3 -> battery-.
    if focused and goal_targets:
        target_cmd_name = None
        for act in legal_actions:
            schema, roles = parse_relational_action(act)
            if schema == "look_at" and any(_names_match(t, roles.get("primary", "")) for t in goal_targets):
                target_cmd_name = roles.get("primary", "")
                break
        wires = sorted(
            act[len("look at "):].strip()
            for act in legal_actions
            if act.lower().startswith("look at ")
            and "wire" in act.lower()
            and "terminal" not in act.lower()
        )
        bulbs = sorted(
            act[len("look at "):].strip()
            for act in legal_actions
            if act.lower().startswith("look at ")
            and "light bulb" in act.lower()
            and "anode" not in act.lower()
            and "cathode" not in act.lower()
        )
        apparatus = sw_belief.get("apparatus", {})
        if bulbs and wires and target_cmd_name and (
            apparatus or any("battery" in a.lower() for a in legal_actions if a.startswith("connect "))
        ):
            apparatus = sw_belief.setdefault("apparatus", {})
            if not apparatus:
                preferred_bulbs = [b for b in bulbs if "in room" not in b] or bulbs
                chosen_bulb = preferred_bulbs[0]
                apparatus["wires"] = wires[:3]
                apparatus["bulb"] = chosen_bulb
                apparatus["stage"] = 0
            chosen_bulb = apparatus["bulb"]
            w_list = apparatus.get("wires", [])
            if len(w_list) >= 3:
                w1, w2, w3 = w_list[0], w_list[1], w_list[2]
                stages = (
                    ("battery", "anode", w1, "terminal 1"),
                    (w1, "terminal 2", chosen_bulb, "cathode"),
                    (chosen_bulb, "anode", w2, "terminal 1"),
                    (w2, "terminal 2", target_cmd_name, ""),
                    (target_cmd_name, "", w3, "terminal 1"),
                    (w3, "terminal 2", "battery", "cathode"),
                )
                stage_idx = apparatus.get("stage", 0)
                if stage_idx < len(stages):
                    src_o, src_t, dst_o, dst_t = stages[stage_idx]
                    cmd = _find_connect_cmd(legal_actions, src_o, src_t, dst_o, dst_t)
                    if cmd:
                        sw_belief["pending_connect_cmd"] = cmd
                        return cmd
                if not apparatus.get("waited") and "wait1" in legal_set:
                    return "wait1"
                look_bulb = f"look at {chosen_bulb}"
                if not circuit_checked and look_bulb in legal_set:
                    return look_bulb
                # Positive-control calibration when test reading was OFF: bypass unknown substance to confirm detector works.
                if circuit_checked and bulb_on is False and not apparatus.get("control_passed"):
                    ctrl_stage = apparatus.get("ctrl_stage", 0)
                    if ctrl_stage == 0:
                        disc = f"disconnect {target_cmd_name}"
                        if disc in legal_set:
                            return disc
                    elif ctrl_stage == 1:
                        disc = f"disconnect {w3}"
                        if disc in legal_set:
                            return disc
                    elif ctrl_stage == 2:
                        cmd = _find_connect_cmd(legal_actions, w2, "terminal 2", "battery", "cathode")
                        if cmd:
                            sw_belief["pending_ctrl_cmd"] = cmd
                            return cmd
                    elif ctrl_stage == 3 and "wait1" in legal_set:
                        return "wait1"
                    elif ctrl_stage == 4 and look_bulb in legal_set:
                        return look_bulb
                    else:
                        bulb_idx = apparatus.get("bulb_idx", 0) + 1
                        if bulb_idx < len(bulbs):
                            disc_b = f"disconnect {chosen_bulb}"
                            if disc_b in legal_set:
                                return disc_b
    return None


class EPCPPlanner:
    """Unified Epistemic-Pragmatic planner with finite-sample EIG shrinkage (H2a)."""

    def __init__(self, epistemic_weight=60.0, shrinkage_c=0.12, risk_penalty=150.0, seed=7):
        if epistemic_weight < 0 or shrinkage_c < 0 or risk_penalty < 0:
            raise ValueError("planner weights must be >= 0")
        self.epistemic_weight = float(epistemic_weight)
        self.shrinkage_c = float(shrinkage_c)
        self.risk_penalty = float(risk_penalty)
        self._rng = Rng(seed)

    def export_state(self):
        return {"rng": self._rng.export_state()}

    def load_state(self, state):
        if not isinstance(state, dict) or set(state) != {"rng"}:
            raise ValueError("invalid EPCP planner state")
        self._rng.load_state(state["rng"])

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
        sw_belief = context.get("sw_belief")
        step = getattr(observation, "step", 0)
        step_limit = int(context.get("step_limit", 20))
        remaining_steps = max(1, step_limit - step)

        raw_entities = getattr(observation, "entities", None)
        if raw_entities is None and isinstance(observation, dict):
            raw_entities = observation.get("entities", {})
        feats = extract_factored_features(observation)

        subgoal_action = (
            _desired_relational_action(legal_actions, raw_entities, sw_belief)
            if isinstance(raw_entities, dict) and "goal" in raw_entities
            else None
        )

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
            pred = (
                hypothesis_engine.predict(observation, action)
                if hypothesis_engine
                else {"status": "unknown", "n_eff": 0.0, "probs": {}}
            )
            n_eff = float(pred.get("n_eff", 0.0))

            # 2. Safety / irreversibility risk strictly from Z3-learned rules + empirical failure rate.
            safety = causal_model.verify_action_safety(target_feats, verb) if causal_model else {"status": "unknown"}
            probs = pred.get("probs", {})
            emp_destroy = (
                probs.get("destroyed", 0.0) + probs.get("terminal_failure", 0.0)
                if pred.get("status") == "known" or n_eff >= 1.0
                else 0.0
            )
            risk = action_risk_cost(
                observation, verb, safety["status"], emp_destroy, self.risk_penalty
            )

            # 3. Pragmatic expected utility & experience-grounded Expected Information Gain.
            pragmatic = -0.5
            eig_raw = 0.0
            if verb == "submit":
                arg = roles.get("arg", "")
                p_correct = belief_p if arg == "conductive" else (1.0 - belief_p)
                pragmatic = 200.0 * p_correct - 100.0
                if remaining_steps <= 1:
                    pragmatic += 10.0
                if str(feats.get("workspace.smoke_status", "")) == "pass":
                    pragmatic = 95.0
            elif verb == "probe_conductivity":
                on_goal = (goal_target is None) or (target == goal_target)
                if not on_goal:
                    eig_raw = 0.02 if n_eff < 2.0 else 0.0
                elif pred.get("status") == "known":
                    purified = str(target_feats.get("target.purified", "False")).lower() == "true"
                    acc = (
                        float(context.get("learned_purified_probe_acc", 0.85))
                        if purified
                        else float(context.get("learned_raw_probe_acc", 0.55))
                    )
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
                            s_probs = sub_pred.get("probs", {})
                            p_solved = s_probs.get("solved", 0.5) - s_probs.get("wrong_submission", 0.0)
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
                    p_prog = probs.get("progress", 0.0)
                    p_chg = probs.get("state_changed", 0.0)
                    if p_prog > 0.15:
                        pragmatic = 40.0 * p_prog
                    elif p_chg > 0.25 and p_role in ("GOAL_DOOR", "CLOSED_DOOR", "GOAL_ROOM", "GOAL_TARGET", "TEST_APPARATUS"):
                        pragmatic = 10.0 * p_chg

                    dest_room = p_obj.replace("door to ", "").replace(" door", "").strip()
                    if subgoal_action is not None and action == subgoal_action:
                        pragmatic += 180.0
                    elif verb_schema == "focus_on":
                        if p_role == "GOAL_TARGET" and action not in visited_actions:
                            pragmatic += 45.0
                        else:
                            pragmatic -= 60.0
                    elif verb_schema in ("open", "go_to"):
                        if p_role == "GOAL_ROOM" and dest_room not in visited_rooms:
                            pragmatic += 22.0
                        elif p_role in ("GOAL_DOOR", "CLOSED_DOOR") and action not in visited_actions:
                            pragmatic += 14.0
                        elif dest_room in visited_rooms or action in visited_actions:
                            pragmatic -= 15.0
                    elif verb_schema == "move_to" and p_role == "GOAL_TARGET" and s_role == "GOAL_BOX":
                        app_state = (sw_belief or {}).get("apparatus", {})
                        ready = sw_belief and (sw_belief.get("bulb_on") is True or (sw_belief.get("circuit_checked") and app_state.get("control_passed")))
                        if not ready:
                            pragmatic -= 150.0
                        else:
                            pragmatic += 12.0 if action not in visited_actions else -10.0
                    elif verb_schema in ("move_to", "connect_to") and p_role == "GOAL_TARGET" and s_role in ("GOAL_BOX", "TEST_APPARATUS"):
                        pragmatic += 12.0 if action not in visited_actions else -10.0
                    elif p_role == "DISTRACTOR" and s_role in ("NONE", "DISTRACTOR"):
                        pragmatic -= 12.0
                    if action in visited_actions and p_prog <= 0.15:
                        pragmatic -= 10.0
                    if (
                        subgoal_action is None
                        and pred.get("status") == "unknown"
                        and action not in visited_actions
                        and verb_schema != "focus_on"
                    ):
                        eig_raw = 0.22 if p_role != "DISTRACTOR" else 0.01
                else:
                    if pred.get("status") == "unknown":
                        eig_raw = 0.25 if action not in visited_actions else 0.02
                    elif probs.get("progress", 0.0) > 0.3:
                        pragmatic = 20.0 * probs["progress"]
                if any(s["steps"][0]["verb"] == verb for s in matched_skills if s.get("steps")):
                    pragmatic += 15.0

            bias_floor = self.shrinkage_c / math.sqrt(n_eff + 1.0)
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
        return self._rng.choice(ties)


class ThompsonPlanner:
    """Authentic Bayesian Beta/Dirichlet posterior-sampling comparator (H2b)."""

    def __init__(self, seed=7):
        self._rng = Rng(seed)

    def export_state(self):
        return {"rng": self._rng.export_state()}

    def load_state(self, state):
        if not isinstance(state, dict) or set(state) != {"rng"}:
            raise ValueError("invalid Thompson planner state")
        self._rng.load_state(state["rng"])

    def select_action(self, observation, legal_actions, context=None):
        """Sample transition outcome distributions from Dirichlet/Beta posteriors."""
        if not legal_actions:
            raise ValueError("legal_actions must be non-empty")
        context = dict(context or {})
        hypothesis_engine = context.get("hypothesis_engine")
        belief_p = float(context.get("target_belief_p", 0.5))
        visited = set(context.get("episode_actions", ()))

        best_row = None
        for action in legal_actions:
            verb, roles = extract_action_schema(action)
            pred = hypothesis_engine.predict(observation, action) if hypothesis_engine else {"status": "unknown", "probs": {}, "n_eff": 0.0}
            n_eff = float(pred.get("n_eff", 0.0))

            if verb == "submit":
                arg = roles.get("arg", "")
                p_mean = belief_p if arg == "conductive" else (1.0 - belief_p)
                conc = 4.0 + min(20.0, n_eff)
                alpha_s = max(0.5, p_mean * conc)
                beta_s = max(0.5, (1.0 - p_mean) * conc)
                g_a = _sample_gamma(self._rng, alpha_s)
                g_b = _sample_gamma(self._rng, beta_s)
                sampled_p = g_a / max(1e-12, g_a + g_b)
                val = 200.0 * sampled_p - 100.0
            else:
                probs = pred.get("probs", {})
                # Reconstruct pseudo-counts from posterior probs and effective episodes + Dirichlet prior 0.5.
                scale = max(1.0, n_eff)
                outcomes = ["progress", "state_changed", "solved", "destroyed", "terminal_failure", f"{verb}_done"]
                alphas = [0.5 + scale * probs.get(lbl, 0.0) for lbl in outcomes]
                sampled = dict(zip(outcomes, _sample_dirichlet(self._rng, alphas)))
                val = (
                    100.0 * sampled["solved"]
                    + 25.0 * sampled["progress"]
                    + 6.0 * sampled["state_changed"]
                    - 100.0 * (sampled["destroyed"] + sampled["terminal_failure"])
                    + (8.0 if action not in visited else -4.0)
                )
            row = {"action": action, "total": val, "pragmatic": val, "eig_raw": 0.0, "eig_gated": 0.0, "risk": 0.0}
            if best_row is None or row["total"] > best_row["total"]:
                best_row = row
        return best_row
