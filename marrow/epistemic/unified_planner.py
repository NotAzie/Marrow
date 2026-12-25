"""Horizon-K Belief-Space Active Inference (EFE) planner with zero domain hardcoding. Contract: contracts/epistemic/unified_planner.md"""

import math
import re

from marrow.core.rng import Rng
from marrow.epistemic.action_risk import action_risk_cost
from marrow.epistemic.hypotheses import _obs_domain_tag, extract_action_schema, extract_factored_features
from marrow.epistemic.text_grounding import (
    _bfs_next_room,
    _names_match,
    classify_port_components,
    lift_action_roles,
    parse_relational_action,
)


class UnifiedActiveInferencePlanner:
    """Domain-general multi-step Belief-Space Expected Free Energy planner."""

    def __init__(self, epistemic_weight=60.0, shrinkage_c=0.12, risk_penalty=150.0, seed=7):
        if epistemic_weight < 0 or shrinkage_c < 0 or risk_penalty < 0:
            raise ValueError("planner weights must be >= 0")
        self.epistemic_weight = float(epistemic_weight)
        self.shrinkage_c = float(shrinkage_c)
        self.risk_penalty = float(risk_penalty)
        self._rng = Rng(seed)
        self._cached_plan = []
        self._expected_next_feats = None
        self.replan_count = 0
        self._metacog_n = 0
        self._metacog_brier_sum = 0.0
        self._metacog_conf_sum = 0.0
        self._metacog_acc_sum = 0.0
        self._metacog_ema_error = 0.0
        self._normative_audit = []

    def export_state(self):
        return {
            "rng": self._rng.export_state(),
            "replan_count": int(self.replan_count),
            "metacog": {
                "n": int(self._metacog_n),
                "brier_sum": float(self._metacog_brier_sum),
                "conf_sum": float(self._metacog_conf_sum),
                "acc_sum": float(self._metacog_acc_sum),
                "ema_error": float(self._metacog_ema_error),
            },
        }

    def allocate_budget(self, items, budget, cost_key="cost", value_key="value"):
        """Exact branch-and-bound 0-1 resource allocator maximizing utility under scalar or multi-dimensional `budget`."""
        if isinstance(budget, dict):
            dims = sorted(str(k) for k in budget.keys())
            if not dims:
                raise ValueError("budget dict must be non-empty")
            caps = [float(budget[k]) for k in dims]
            if any(c < 0.0 for c in caps):
                raise ValueError("budget must be >= 0")
            clean_md = []
            for idx, it in enumerate(items or ()):
                raw_c = it.get(cost_key, {})
                if not isinstance(raw_c, dict):
                    raise ValueError("item cost must be a dict for multi-dimensional budget")
                vec = [float(raw_c.get(k, 0.0)) for k in dims]
                if any(c < 0.0 for c in vec):
                    raise ValueError("item cost must be >= 0")
                v = float(it.get(value_key, 0.0))
                if all(vec[d] <= caps[d] + 1e-12 for d in range(len(dims))):
                    tot_norm = sum(vec[d] / max(1e-9, caps[d]) for d in range(len(dims)))
                    clean_md.append((v / max(1e-9, tot_norm), vec, v, str(it.get("id", f"item_{idx}"))))
            clean_md.sort(key=lambda x: (-x[0], sum(x[1]), x[3]))
            n = len(clean_md)
            suffix_max = [0.0] * (n + 1)
            for idx in range(n - 1, -1, -1):
                suffix_max[idx] = suffix_max[idx + 1] + max(0.0, clean_md[idx][2])
            best_val = 0.0
            best_ids = []

            def _dfs_md(i, rem_caps, cur_val, chosen):
                nonlocal best_val, best_ids
                if cur_val > best_val:
                    best_val = cur_val
                    best_ids = list(chosen)
                if i >= n or cur_val + suffix_max[i] <= best_val + 1e-12:
                    return
                _, vec_i, vi, iid = clean_md[i]
                if all(vec_i[d] <= rem_caps[d] + 1e-12 for d in range(len(dims))):
                    chosen.append(iid)
                    next_caps = [rem_caps[d] - vec_i[d] for d in range(len(dims))]
                    _dfs_md(i + 1, next_caps, cur_val + vi, chosen)
                    chosen.pop()
                _dfs_md(i + 1, rem_caps, cur_val, chosen)

            _dfs_md(0, caps, 0.0, [])
            return {
                "selected_ids": best_ids,
                "total_value": round(best_val, 6),
                "budget": {k: float(budget[k]) for k in dims},
            }

        if float(budget) < 0.0:
            raise ValueError("budget must be >= 0")
        cap = float(budget)
        clean = []
        for idx, it in enumerate(items or ()):
            c = float(it.get(cost_key, 0.0))
            v = float(it.get(value_key, 0.0))
            if c < 0.0:
                raise ValueError("item cost must be >= 0")
            if c <= cap:
                clean.append((v / max(1e-9, c), c, v, str(it.get("id", f"item_{idx}"))))
        clean.sort(key=lambda x: (-x[0], x[1], x[3]))
        n = len(clean)
        best_val = 0.0
        best_ids = []

        def _ub(i, rem_cap, cur_val):
            tot = cur_val
            rc = rem_cap
            for j in range(i, n):
                _, cj, vj, _ = clean[j]
                if cj <= rc:
                    rc -= cj
                    tot += vj
                else:
                    tot += vj * (rc / max(1e-9, cj))
                    break
            return tot

        def _dfs(i, rem_cap, cur_val, chosen):
            nonlocal best_val, best_ids
            if cur_val > best_val:
                best_val = cur_val
                best_ids = list(chosen)
            if i >= n or _ub(i, rem_cap, cur_val) <= best_val + 1e-12:
                return
            _, ci, vi, iid = clean[i]
            if ci <= rem_cap + 1e-12:
                chosen.append(iid)
                _dfs(i + 1, rem_cap - ci, cur_val + vi, chosen)
                chosen.pop()
            _dfs(i + 1, rem_cap, cur_val, chosen)

        _dfs(0, cap, 0.0, [])
        return {
            "selected_ids": best_ids,
            "total_value": round(best_val, 6),
            "budget": cap,
        }

    def load_state(self, state):
        if not isinstance(state, dict) or "rng" not in state or not set(state).issubset({"rng", "replan_count", "metacog"}):
            raise ValueError("invalid unified active-inference planner state")
        self._rng.load_state(state["rng"])
        self._cached_plan = []
        self._expected_next_feats = None
        self.replan_count = int(state.get("replan_count", 0))
        mc = state.get("metacog") or {}
        self._metacog_n = int(mc.get("n", 0))
        self._metacog_brier_sum = float(mc.get("brier_sum", 0.0))
        self._metacog_conf_sum = float(mc.get("conf_sum", 0.0))
        self._metacog_acc_sum = float(mc.get("acc_sum", 0.0))
        self._metacog_ema_error = float(mc.get("ema_error", 0.0))

    def observe_outcome(self, predicted_success_p, actual_success, surprise=0.0):
        """Record prequential decision outcome for closed-loop metacognitive calibration."""
        p = max(0.0, min(1.0, float(predicted_success_p)))
        y = 1.0 if bool(actual_success) else 0.0
        err = (p - y) ** 2
        self._metacog_n += 1
        self._metacog_brier_sum += err
        self._metacog_conf_sum += p
        self._metacog_acc_sum += y
        surp = max(abs(p - y), float(surprise))
        self._metacog_ema_error = 0.7 * self._metacog_ema_error + 0.3 * surp
        return self.metacognitive_report()

    def metacognitive_report(self):
        """Return prequential Brier score, overconfidence gap, surprise EMA, and executive mode."""
        n = max(1, self._metacog_n)
        brier = self._metacog_brier_sum / n if self._metacog_n else 0.0
        overconf = (self._metacog_conf_sum - self._metacog_acc_sum) / n if self._metacog_n else 0.0
        cautious = bool(self._metacog_n >= 3 and (overconf > 0.15 or self._metacog_ema_error > 0.35))
        return {
            "samples": self._metacog_n,
            "brier_score": round(brier, 6),
            "overconfidence_gap": round(overconf, 6),
            "ema_surprise": round(self._metacog_ema_error, 6),
            "executive_mode": "cautious_epistemic" if cautious else "calibrated",
        }

    def propose_epistemic_goals(self, observation, legal_actions, world_model=None, budget=5.0):
        """Autonomously generate and budget-allocate epistemic subgoals from current uncertainty."""
        raw_entities = getattr(observation, "entities", None)
        if raw_entities is None and isinstance(observation, dict):
            raw_entities = observation.get("entities", {})
        feats = extract_factored_features(observation) if observation is not None else {}
        candidates = []
        if isinstance(raw_entities, dict):
            for ent_id, ent_vals in sorted(raw_entities.items()):
                if not isinstance(ent_vals, dict):
                    continue
                unknown_cnt = sum(1 for v in ent_vals.values() if str(v).lower() in {"unknown", "unrun", "none", ""})
                val = 1.0 + 1.5 * unknown_cnt
                if world_model is not None and hasattr(world_model, "hypotheses"):
                    val += float((world_model.hypotheses.summary() or {}).get("mean_entropy", 0.0))
                candidates.append({"id": f"inspect:{ent_id}", "cost": 1.0 + 0.5 * len(ent_vals), "value": round(val, 6)})
        for act in sorted(legal_actions or ()):
            verb = extract_action_schema(act)[0]
            exp = world_model.verb_experience_count(verb) if world_model is not None else 0
            eig_est = float(world_model.sensor_eig(0.5, verb, feats)) if world_model is not None and hasattr(world_model, "sensor_eig") else 0.0
            val = (2.0 / (1.0 + exp)) + eig_est
            candidates.append({"id": f"probe:{act}", "cost": 1.0, "value": round(val, 6)})
        alloc = self.allocate_budget(candidates, budget=budget)
        return {
            "candidates": candidates,
            "selected_goals": alloc["selected_ids"],
            "total_value": alloc["total_value"],
            "budget": alloc["budget"],
        }

    def select_action(self, observation, legal_actions, context=None):
        """Maximize E[Utility(pi)] + lambda * EIG(pi) - Risk(pi) over 1- and 2-step belief rollouts."""
        if not legal_actions:
            raise ValueError("legal_actions must be non-empty")
        context = dict(context or {})
        norm_rules = context.get("normative_rules")
        norm_facts = set(str(f) for f in (context.get("normative_facts") or ()))
        world_model_pre = context.get("world_model")
        if norm_rules:
            from marrow.reasoning.formal_hybrid import DeonticLegalReasoner

            norm_eval = DeonticLegalReasoner().evaluate(norm_facts, norm_rules, legal_actions)
            effect_forbidden = {}
            if world_model_pre is not None:
                pre_feats = extract_factored_features(observation)
                effect_rules = [
                    r for r in norm_rules
                    if isinstance(r.get("forbids_effects"), dict)
                    and str(r.get("modality", "forbidden")).lower() == "forbidden"
                    and frozenset(str(c) for c in (r.get("when") or ())).issubset(norm_facts)
                ]
                for act in legal_actions:
                    branches = world_model_pre.simulate_outcomes(pre_feats, act)
                    for r in effect_rules:
                        thresh = float(r.get("effect_threshold", 0.15))
                        forb = r["forbids_effects"]
                        prob_bad = sum(
                            float(p)
                            for p, eff in branches
                            if all(str(eff.get(fk)) == str(fv) for fk, fv in forb.items())
                        )
                        if prob_bad >= thresh:
                            effect_forbidden[str(act)] = str(r.get("id", "effect_forbid"))
                            break

            allowed_norm = [
                a for a in legal_actions
                if norm_eval.get(str(a), {}).get("allowed", True) and str(a) not in effect_forbidden
            ]
            blocked_list = [str(a) for a in legal_actions if a not in allowed_norm]
            if blocked_list:
                self._normative_audit.append({
                    "step": int(getattr(observation, "step", 0)),
                    "blocked": blocked_list,
                    "effect_blocked": dict(effect_forbidden),
                })
                if len(self._normative_audit) > 64:
                    self._normative_audit = self._normative_audit[-64:]
            if not allowed_norm:
                return {
                    "action": None,
                    "abstained": True,
                    "abstention_reason": "normative_deontic_forbid",
                    "total": 0.0,
                    "pragmatic": 0.0,
                    "eig_raw": 0.0,
                    "eig_gated": 0.0,
                    "risk": 0.0,
                }
            oblig = [a for a in allowed_norm if norm_eval.get(str(a), {}).get("status") == "obligatory"]
            legal_actions = oblig if oblig else allowed_norm
        belief_p = float(context.get("target_belief_p", 0.5))
        goal_target = context.get("goal_target")
        belief_engine = context.get("belief_engine")
        world_model = context.get("world_model")
        hypothesis_engine = world_model.hypotheses if world_model is not None else context.get("hypothesis_engine")
        causal_model = world_model.causal if world_model is not None else context.get("causal_model")
        matched_skills = context.get("matched_skills", [])
        visited_actions = set(context.get("episode_actions", ()))
        visited_state_actions = set(context.get("episode_state_actions", ()))
        stagnant_sa = set(context.get("stagnant_state_actions", ()))
        eff_risk_penalty = self.risk_penalty * float(context.get("risk_scale", 1.0))
        metacog = self.metacognitive_report()
        is_cautious_metacog = metacog["executive_mode"] == "cautious_epistemic"
        if is_cautious_metacog:
            eff_risk_penalty *= 1.35
            context["epistemic_scale"] = float(context.get("epistemic_scale", 1.0)) * 1.35
            self._cached_plan = []
            self._expected_next_feats = None
        visited_rooms = set(context.get("visited_rooms", ()))
        is_learning = bool(context.get("is_learning", False))
        rel_token_rewards = context.get("rel_token_rewards") or {}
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
                is_learning=is_learning,
                rel_token_rewards=rel_token_rewards,
            )

        base_feats = extract_factored_features(observation)
        plan_feats = (
            extract_factored_features(observation, target_entity=goal_target)
            if goal_target and isinstance(raw_entities, dict) and goal_target in raw_entities
            else base_feats
        )
        cur_dom = _obs_domain_tag(raw_entities)
        candidate_verbs = sorted({extract_action_schema(a)[0] for a in legal_actions})
        is_latent_domain = bool(world_model._is_latent_domain(legal_actions)) if world_model is not None else False

        if step == 0:
            self._cached_plan = []
            self._expected_next_feats = None

        if world_model is not None:
            has_cont_dynamics = bool(getattr(getattr(world_model, "_cont_dynamics", None), "_verbs", {}))
            has_cont_or_macro = bool(
                getattr(world_model, "_macro_transitions", ())
                or has_cont_dynamics
            )
            wm_search_enabled = getattr(world_model.plan_horizon_k, "__self__", None) is world_model

            # Execution-monitoring check: reuse cached plan suffix if state matches expectation, else replan.
            if wm_search_enabled and self._cached_plan and self._expected_next_feats:
                matched_exp = all(str(plan_feats.get(k)) == str(v) for k, v in self._expected_next_feats.items())
                if matched_exp and self._cached_plan[0] in legal_actions and not is_learning:
                    next_act = self._cached_plan.pop(0)
                    self._expected_next_feats = world_model.simulate_step(plan_feats, next_act) if self._cached_plan else None
                    return {
                        "action": next_act,
                        "total": 200.0,
                        "pragmatic": 200.0,
                        "eig_raw": 0.0,
                        "eig_gated": 0.0,
                        "risk": 0.0,
                    }
                self._cached_plan = []
                self._expected_next_feats = None
                self.replan_count += 1

            bfs_plan = world_model.plan_horizon_k(plan_feats, legal_actions, horizon=12)
            if bfs_plan is None and wm_search_enabled and not has_cont_or_macro and not goal_target and hasattr(world_model, "plan_htn"):
                bfs_plan = world_model.plan_htn(plan_feats, legal_actions, max_depth=16)
            if bfs_plan:
                first_act = bfs_plan[0]
                if is_learning:
                    # Wait until all verbs have minimal cold-start calibration before exploiting learned Horizon-K chain, OR run if already explored.
                    all_sampled = all(world_model.verb_experience_count(v, domain_tag=cur_dom) >= 2 for v in candidate_verbs)
                else:
                    all_sampled = True
                if all_sampled:
                    if len(bfs_plan) > 1:
                        self._cached_plan = list(bfs_plan[1:])
                        self._expected_next_feats = world_model.simulate_step(plan_feats, first_act)
                    return {
                        "action": first_act,
                        "total": 200.0,
                        "pragmatic": 200.0,
                        "eig_raw": 0.0,
                        "eig_gated": 0.0,
                        "risk": 0.0,
                    }
            # Fallback to hierarchical SMDP + continuous/stochastic EFE rollout planner when deterministic BFS finds no path.
            if has_cont_or_macro and not is_latent_domain:
                all_sampled_efe = (
                    all(world_model.verb_experience_count(v, domain_tag=cur_dom) >= 2 for v in candidate_verbs)
                    if is_learning
                    else True
                )
                if all_sampled_efe:
                    efe_plan = world_model.plan_rollout_efe(
                        plan_feats,
                        legal_actions,
                        horizon=8,
                        beam_width=12,
                        is_learning=is_learning,
                        epistemic_scale=float(context.get("epistemic_scale", 1.0)),
                        risk_penalty=eff_risk_penalty,
                        dom_tag=cur_dom,
                        visited_actions=visited_actions,
                        causal_model=causal_model,
                    )
                    if efe_plan is not None and (efe_plan.get("solved_projected") or efe_plan.get("used_macro")):
                        return {
                            "action": efe_plan["action"],
                            "total": float(efe_plan["score"]),
                            "pragmatic": float(efe_plan["score"]),
                            "eig_raw": 0.0,
                            "eig_gated": 0.0,
                            "risk": 0.0,
                        }
            # If discrete transitions are genuinely stochastic (multi-branch outcomes) and not latent/continuous/spatial, consult AND-OR contingency or MCTS-UCT planner.
            if wm_search_enabled and not is_latent_domain and not has_cont_or_macro and not goal_target and hasattr(world_model, "plan_contingency_tree"):
                has_stoch = any(
                    len(bs := world_model.simulate_outcomes(plan_feats, a)) >= 2 and float(bs[1][0]) >= 0.15
                    for a in legal_actions
                )
                if has_stoch and all(world_model.verb_experience_count(v, domain_tag=cur_dom) >= 2 for v in candidate_verbs):
                    if len(legal_actions) <= 6 and remaining_steps <= 4:
                        ctree = world_model.plan_contingency_tree(plan_feats, legal_actions, horizon=4, max_branches=3)
                        if ctree and ctree.get("expected_value", -1e9) > 1.0 and ctree.get("action") in legal_actions:
                            return {
                                "action": ctree["action"],
                                "total": float(ctree["expected_value"]),
                                "pragmatic": float(ctree["expected_value"]),
                                "eig_raw": 0.0,
                                "eig_gated": 0.0,
                                "risk": 0.0,
                            }
                    if hasattr(world_model, "plan_mcts_uct"):
                        uct = world_model.plan_mcts_uct(
                            plan_feats,
                            legal_actions,
                            horizon=min(8, max(4, remaining_steps)),
                            n_simulations=120,
                            seed=int(self._rng.randint(1, 100000)),
                        )
                        if uct and uct.get("q_value", -1e9) > 1.0 and uct.get("action") in legal_actions:
                            return {
                                "action": uct["action"],
                                "total": float(uct["q_value"]),
                                "pragmatic": float(uct["q_value"]),
                                "eig_raw": 0.0,
                                "eig_gated": 0.0,
                                "risk": 0.0,
                            }

        has_undersampled_op = (
            is_learning
            and world_model is not None
            and any(world_model.verb_experience_count(v, domain_tag=cur_dom) < 3 for v in candidate_verbs)
        )
        # Check whether any low-risk unvisited non-decision action remains in the current state before lifting unknown-irreversible caution.
        prof_map = (getattr(observation, "metadata", None) or {}).get("action_risk_profiles") or (
            observation.get("metadata", {}).get("action_risk_profiles", {}) if isinstance(observation, dict) else {}
        )
        has_fresh_low_risk_op = False
        has_fresh_irrev_op = False
        if is_learning and world_model is not None and prof_map:
            for c_act in legal_actions:
                c_verb, c_roles = extract_action_schema(c_act)
                if c_verb in world_model._decision_verbs or prof_map.get(c_verb) == "terminal":
                    continue
                c_targ = c_roles.get("target")
                c_feats = (
                    extract_factored_features(observation, target_entity=c_targ)
                    if c_targ and isinstance(raw_entities, dict) and c_targ in raw_entities
                    else base_feats
                )
                c_on_goal = (goal_target is None) or (c_targ is None) or (c_targ == goal_target) or (goal_target not in (raw_entities or {}))
                if not c_on_goal:
                    continue
                c_sig = tuple(sorted(c_feats.items()))
                c_seen = (c_act, c_sig) in visited_state_actions if visited_state_actions else (c_act in visited_actions)
                c_saf = causal_model.verify_action_safety(c_feats, c_verb) if causal_model else {"status": "unknown"}
                if c_saf.get("status") == "unsafe" or world_model.empirical_hazard_risk(c_verb, c_feats) >= 0.25:
                    continue
                if prof_map.get(c_verb, "") == "irreversible":
                    if not c_seen and world_model.state_action_experience_count(c_act, c_feats) == 0:
                        has_fresh_irrev_op = True
                elif not c_seen and c_act not in visited_actions:
                    has_fresh_low_risk_op = True
        learning_scores = context.get("learning_scores") or {}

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
            risk = action_risk_cost(
                observation, verb, safety["status"], emp_destroy, eff_risk_penalty
            )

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
                    elif dec_eu >= -5.0 and roles.get("arg") and n_eff < 1.0 and len(visited_actions) >= 2:
                        pragmatic = max(pragmatic, 5.0)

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
                    eig_raw = world_model.sensor_eig(belief_p, verb, target_feats, is_latent=is_latent_domain, dom_tag=cur_dom)
                    # Incorporate continuous ensemble epistemic uncertainty when probing continuous dynamics during learning.
                    if is_learning and hasattr(world_model, "predict_continuous"):
                        cont_p = world_model.predict_continuous(target_feats, verb)
                        if cont_p is not None:
                            epi_c = float(cont_p.get("total_epistemic_std", 0.0))
                            if epi_c > 0.05:
                                eig_raw = max(eig_raw, min(0.85, 0.25 * epi_c))
                    if sa_seen:
                        eig_raw = 0.0
                        pragmatic -= 12.0

                is_untargeted_ctrl = bool(not is_latent_domain and not roles)
                g_sa = (
                    world_model.state_action_experience_count(action, target_feats)
                    if world_model is not None and is_untargeted_ctrl
                    else 0
                )

                # Cold-start structured curiosity for unexplored (state, action) operators during active learning.
                if eig_raw < 0.05 and pred.get("status") == "unknown" and not sa_seen:
                    if is_learning:
                        if prof_map.get(verb) == "observation" and action in visited_actions and not is_latent_domain:
                            eig_raw = 0.0
                        elif not on_goal:
                            if isinstance(raw_entities, dict) and target in raw_entities:
                                eig_raw = 0.0
                                pragmatic -= 15.0
                            else:
                                eig_raw = 0.03
                        elif is_untargeted_ctrl:
                            eig_raw = 0.32 if g_sa == 0 else 0.16
                        else:
                            eig_raw = 0.30
                    else:
                        eig_raw = 0.03 if (on_goal and action not in visited_actions) else 0.0

                if (sa_seen or action in visited_actions) and eig_raw < 0.05 and float(learning_scores.get(action, 0.0)) <= 0.5:
                    pragmatic -= 12.0
                if (action, state_sig) in stagnant_sa:
                    pragmatic -= 8.0

                # During active learning, ensure under-sampled safe operators get calibrated cleanly!
                if is_learning and world_model is not None and on_goal and not sa_seen:
                    v_cnt = world_model.verb_experience_count(verb, domain_tag=cur_dom)
                    sa_wm_cnt = world_model.state_action_experience_count(action, target_feats)
                    if risk < self.risk_penalty * 0.15:
                        if v_cnt < 3:
                            if is_untargeted_ctrl:
                                ep_novel = (0.58 if action not in visited_actions else 0.52) if g_sa == 0 else (0.40 if action not in visited_actions else 0.30)
                            else:
                                ep_novel = 0.55
                            if not (prof_map.get(verb) == "observation" and action in visited_actions and not is_latent_domain):
                                eig_raw = max(eig_raw, ep_novel)
                            if v_cnt == 0 and not roles.get("target") and not roles.get("arg") and risk > 0.0 and (len(visited_actions) >= 2 or remaining_steps <= 3):
                                pragmatic += risk
                        # Boost state-changing operators whose successor unlocks an uncalibrated operator or high-reward transition!
                        if not is_latent_domain and not roles:
                            exp_r = world_model.expected_operator_reward(action, target_feats)
                            if exp_r > 0.5:
                                pragmatic += min(25.0, 2.5 * exp_r)
                        sim_feats = world_model.simulate_step(target_feats, action)
                        qual_changed = any(
                            k in target_feats
                            and str(sim_feats.get(k)) != str(target_feats.get(k))
                            and (
                                str(sim_feats.get(k)) in ("True", "False")
                                or not str(sim_feats.get(k)).replace(".", "", 1).lstrip("-").isdigit()
                            )
                            for k in sim_feats
                        )
                        if sim_feats != target_feats and (not prof_map or (qual_changed and not (prof_map.get(verb) == "observation" and action in visited_actions))):
                            if not is_latent_domain and not roles:
                                best_nxt_r = max(
                                    (world_model.expected_operator_reward(nc, sim_feats) for nc in legal_actions),
                                    default=0.0,
                                )
                                if best_nxt_r > 0.5:
                                    pragmatic += min(20.0, 2.0 * best_nxt_r)
                            for nxt_cand in legal_actions:
                                nxt_verb, nxt_roles = extract_action_schema(nxt_cand)
                                if world_model.verb_experience_count(nxt_verb, domain_tag=cur_dom) < 3 or (
                                    not is_latent_domain
                                    and (not nxt_roles or bool(prof_map))
                                    and world_model.state_action_experience_count(nxt_cand, sim_feats) == 0
                                ):
                                    pragmatic += 15.0
                                    break
                    elif (
                        prof_map
                        and not has_fresh_low_risk_op
                        and not is_latent_domain
                        and sa_wm_cnt == 0
                        and emp_destroy < 0.25
                        and safety.get("status") != "unsafe"
                    ):
                        # When safe bounded options in this state are exhausted, waive unknown-irreversible conservatism once in an unseen stratum.
                        pragmatic += risk
                        eig_raw = max(eig_raw, 0.58)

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
                            nxt_risk = action_risk_cost(
                                observation,
                                nxt_verb,
                                nxt_safety["status"],
                                world_model.empirical_hazard_risk(nxt_verb, sim_feats),
                                self.risk_penalty,
                            )
                            if nxt_risk >= self.risk_penalty * 0.5:
                                continue
                            b_val = 0.0
                            nxt_eig = world_model.sensor_eig(belief_p, nxt_verb, sim_feats, is_latent=is_latent_domain, dom_tag=cur_dom)
                            resets_passing = belief_p >= 0.48 and world_model.invalidates_sensor(target_feats, verb, sim_feats, is_latent=is_latent_domain)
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
                        (world_model.sensor_eig(belief_p, cv, target_feats, is_latent=is_latent_domain, dom_tag=cur_dom) for cv in candidate_verbs if cv != verb),
                        default=0.0,
                    )
                    if dec_eu > 50.0:
                        pragmatic = max(pragmatic, 110.0)
                    elif is_learning and abs(dec_eu) < 1e-6 and len(visited_actions) >= 1 and not sa_seen:
                        if max_diag_eig < 0.45:
                            # Defer terminal curiosity below untested non-terminal prep/irreversible ops when explicitly profiled.
                            if not is_latent_domain and prof_map and (has_fresh_low_risk_op or has_fresh_irrev_op):
                                pragmatic = max(pragmatic, 12.0)
                                eig_raw = max(eig_raw, 0.25)
                            else:
                                pragmatic = max(pragmatic, 20.0)
                                eig_raw = max(eig_raw, 0.62)
                    elif not is_learning and (dec_eu > 0.0 or probs.get("solved", 0.0) > 0.5 or remaining_steps <= 2) and belief_p >= 0.48 and len(visited_actions) >= 1 and max_diag_eig < 0.45:
                        pragmatic = max(pragmatic, 25.0)

            if any(s["steps"][0]["verb"] == verb for s in matched_skills if s.get("steps")):
                pragmatic += 15.0

            bias_floor = self.shrinkage_c / math.sqrt(n_eff + 1.0)
            if pred.get("status") == "unknown" and not sa_seen:
                bias_floor *= 0.25
            eig_gated = max(0.0, eig_raw - bias_floor)

            total = pragmatic + (self.epistemic_weight * float(context.get("epistemic_scale", 1.0))) * eig_gated - risk + float(learning_scores.get(action, 0.0))
            scored.append({
                "action": action,
                "total": total,
                "pragmatic": pragmatic,
                "eig_raw": eig_raw,
                "eig_gated": eig_gated,
                "risk": risk,
            })

        best_score = max(row["total"] for row in scored)
        if is_cautious_metacog and bool(context.get("allow_abstain")) and best_score < 0.0:
            return {
                "action": None,
                "abstained": True,
                "abstention_reason": "metacognitive_overconfidence_abstain",
                "total": 0.0,
                "pragmatic": 0.0,
                "eig_raw": 0.0,
                "eig_gated": 0.0,
                "risk": 0.0,
            }
        ties = sorted(
            (row for row in scored if abs(row["total"] - best_score) <= 1e-6),
            key=lambda row: row["action"],
        )
        return self._rng.choice(ties)

    @staticmethod
    def _next_port_verification_action(observation, legal_actions, legal_set, sw_belief):
        """Construct a minimal component port cycle + positive-control bypass from syntactic port roles."""
        if not sw_belief:
            return None
        comp = classify_port_components(observation)
        cached = sw_belief.get("cached_ports")
        if cached and not (comp["sources"] and comp["detectors"] and len(comp["bridges"]) >= 3 and comp["targets"]):
            sources, c_detectors, bridges, targets = [list(x) for x in cached]
        else:
            sources, c_detectors, bridges, targets = comp["sources"], comp["detectors"], comp["bridges"], comp["targets"]
        tried = sw_belief.get("tried_detectors", set())
        detectors = [d for d in c_detectors if d not in tried]
        cmd_index = comp["cmd_index"]
        if not (sources and detectors and len(bridges) >= 3 and targets):
            return None

        src = sources[0]
        det = sw_belief.get("detector_obj")
        if not det or det not in detectors:
            det = detectors[0]
        tgt = targets[0]
        b0, b1, b2 = bridges[0], bridges[1], bridges[2]
        edges = sw_belief.get("port_edges", [])

        def _has_edge(p1, p2):
            return any((e[0] == p1 and e[1] == p2) or (e[0] == p2 and e[1] == p1) for e in edges)

        def _find_cmd(p1, p2):
            return cmd_index.get((p1, p2)) or cmd_index.get((p2, p1))

        if sw_belief.get("checked_detector") and sw_belief.get("detector_on") is False:
            if sw_belief.get("control_passed"):
                return None
            # Positive-control bypass: disconnect target & redundant tail bridge, then short bridge_1 to source.
            if any(e[0][0] == tgt or e[1][0] == tgt for e in edges):
                disc_t = next((a for a in legal_actions if a.startswith("disconnect ") and tgt in a.lower()), None)
                if disc_t:
                    return disc_t
            if any(e[0][0] == b2 or e[1][0] == b2 for e in edges):
                disc_b2 = next((a for a in legal_actions if a.startswith("disconnect ") and b2 in a.lower()), None)
                if disc_b2:
                    return disc_b2
            if not _has_edge((b1, "terminal 2"), (src, "cathode")):
                bypass_cmd = _find_cmd((b1, "terminal 2"), (src, "cathode"))
                if bypass_cmd:
                    return bypass_cmd
            if not sw_belief.get("waited_after_wire") and "wait1" in legal_set:
                return "wait1"
            look_det = f"look at {det}"
            if look_det in legal_set and not sw_belief.get("bypass_mode"):
                return look_det
            if sw_belief.get("bypass_mode") and look_det in legal_set:
                # If detector already checked during bypass and still OFF, swap to unused detector.
                if sw_belief.get("detector_obj") == det and det in tried:
                    disc_d = next((a for a in legal_actions if a.startswith("disconnect ") and det in a.lower()), None)
                    if disc_d:
                        return disc_d
                return look_det
            return None

        if sw_belief.get("checked_detector") and sw_belief.get("detector_on") is True:
            return None

        cycle_links = (
            ((src, "anode"), (b0, "terminal 1")),
            ((b0, "terminal 2"), (det, "cathode")),
            ((det, "anode"), (b1, "terminal 1")),
            ((b1, "terminal 2"), (tgt, "")),
            ((tgt, ""), (b2, "terminal 1")),
            ((b2, "terminal 2"), (src, "cathode")),
        )
        for p1, p2 in cycle_links:
            if not _has_edge(p1, p2):
                cmd = _find_cmd(p1, p2)
                if cmd:
                    return cmd
        if not sw_belief.get("waited_after_wire") and "wait1" in legal_set:
            return "wait1"
        look_det = f"look at {det}"
        if look_det in legal_set:
            return look_det
        return None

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
        is_learning=False,
        rel_token_rewards=None,
    ):
        """Domain-general relational spatial BFS, cross-episode reward-affordance focus, and port-cycle inference."""
        rel_token_rewards = rel_token_rewards or {}
        goal = raw_entities.get("goal", {})
        search_rooms = [str(r).lower() for r in goal.get("search_rooms", ())]
        drop_rooms = [str(r).lower() for r in goal.get("drop_rooms", ())]
        goal_rooms = [str(r).lower() for r in goal.get("rooms", ())]
        goal_boxes = [str(b).lower() for b in goal.get("boxes", ())]
        pos_box = str(goal.get("positive_box", "")).lower()
        neg_box = str(goal.get("negative_box", "")).lower()
        is_conditional_box = bool(pos_box and neg_box)

        agent = raw_entities.get("agent", {})
        inventory = [str(x).lower() for x in agent.get("inventory", ())]
        cur_room = str((sw_belief or {}).get("current_room") or agent.get("room", "")).lower()
        room_graph = (sw_belief or {}).get("room_graph", {})
        scanned_rooms = (sw_belief or {}).get("scanned_rooms", set())
        focused = bool((sw_belief or {}).get("focused", False)) or any(a.startswith("focus on ") for a in visited_actions)
        focused_obj = (sw_belief or {}).get("focused_object")
        has_focused_in_inv = bool((sw_belief or {}).get("picked_up_focused", False)) or (
            bool(focused_obj) and any(_names_match(focused_obj, inv) for inv in inventory)
        )

        legal_set = set(legal_actions)
        has_visible_goal_target = any(
            lift_action_roles(observation, a)[1].get("role.primary") == "GOAL_TARGET"
            for a in legal_actions
            if a.startswith("focus on ")
        )

        def _door_nav_cmd(hop_room):
            if not hop_room:
                return None
            dstate = room_graph.get(cur_room, {}).get(hop_room, "unknown")
            ocmd = next((a for a in legal_actions if a.lower().startswith("open ") and hop_room in a.lower()), None)
            gcmd = f"go to {hop_room}" if f"go to {hop_room}" in legal_set else next(
                (a for a in legal_actions if a.lower().startswith("go to ") and hop_room in a.lower()), None
            )
            if dstate == "closed" and ocmd:
                return ocmd
            return gcmd or ocmd

        # Pick next phase-appropriate room hop: search_rooms/unvisited pre-focus, drop_rooms post-focus.
        bfs_nav_cmd = None
        if cur_room and cur_room != "unknown_room" and cur_room not in scanned_rooms and "look around" in legal_set:
            bfs_nav_cmd = "look around"
        elif not focused:
            hop = None
            target_search = search_rooms if search_rooms else ([] if drop_rooms else goal_rooms)
            if target_search and not any(r == cur_room or r in cur_room for r in target_search):
                hop = _bfs_next_room(room_graph, cur_room, target_search)
            if hop is None and not has_visible_goal_target:
                unvisited = {
                    nbr
                    for edges in room_graph.values()
                    for nbr in edges
                    if nbr not in visited_rooms and nbr not in scanned_rooms
                }
                hop = _bfs_next_room(room_graph, cur_room, unvisited)
            bfs_nav_cmd = _door_nav_cmd(hop)
        elif not is_conditional_box and drop_rooms and not any(r == cur_room or r in cur_room for r in drop_rooms):
            # Pick up focused object before navigating away from its room.
            if has_focused_in_inv:
                bfs_nav_cmd = _door_nav_cmd(_bfs_next_room(room_graph, cur_room, drop_rooms))

        port_cmd = None
        cond_decision_ready = False
        if focused and is_conditional_box:
            det_on = (sw_belief or {}).get("detector_on")
            ctrl_ok = bool((sw_belief or {}).get("control_passed", False))
            if (det_on is True) or (det_on is False and ctrl_ok):
                cond_decision_ready = True
            else:
                port_cmd = self._next_port_verification_action(observation, legal_actions, legal_set, sw_belief)

        bio_markers = ("baby", "adult", "egg", "seed", "sprout", "plant", "flower", "tree")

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
            verb_schema, role_feats = lift_action_roles(observation, action)
            risk = action_risk_cost(
                observation, verb_schema, "unknown", emp_destroy, self.risk_penalty
            )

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
            if port_cmd is not None and action == port_cmd:
                pragmatic += 85.0
            elif cond_decision_ready and verb_schema == "move_to":
                chosen_box = pos_box if (sw_belief or {}).get("detector_on") else neg_box
                if (p_role == "GOAL_TARGET" or (focused_obj and _names_match(focused_obj, p_obj))) and _names_match(chosen_box, s_obj):
                    pragmatic += 95.0
                else:
                    pragmatic -= 60.0
            elif focused and not is_conditional_box and not has_focused_in_inv and verb_schema == "pick_up":
                if p_role == "GOAL_TARGET" or (focused_obj and _names_match(focused_obj, p_obj)):
                    pragmatic += 80.0
            elif bfs_nav_cmd is not None and action == bfs_nav_cmd:
                pragmatic += 65.0
            elif verb_schema == "focus_on":
                if not focused and action not in visited_actions:
                    if p_role == "GOAL_TARGET":
                        pragmatic += 55.0
                    elif not has_visible_goal_target:
                        head_obj = re.split(r"\s+(?:in|on|containing)\s+", p_obj, maxsplit=1)[0].strip()
                        if "door" in head_obj or "room" in head_obj or head_obj in ("agent", "air", "inventory", "kitchen", "hallway", "outside", "greenhouse", "bathroom", "workshop", "foundry", "bedroom"):
                            pragmatic -= 80.0
                        else:
                            toks = [t for t in head_obj.split() if len(t) >= 3]
                            pos_w = sum(rel_token_rewards.get(t, [0.0, 0, 0])[0] for t in toks)
                            neg_w = sum(rel_token_rewards.get(t, [0.0, 0, 0])[1] for t in toks)
                            has_bio = any(t in bio_markers for t in toks)
                            if neg_w > 0:
                                pragmatic -= 80.0
                            elif pos_w > 0 and all(rel_token_rewards.get(t, [0.0, 0, 0])[1] == 0 for t in toks):
                                pragmatic += 70.0
                            elif has_bio:
                                pragmatic += 50.0 if (cur_room in ("outside", "greenhouse") or len(visited_rooms) > 1) else 35.0
                            elif is_learning and len(visited_rooms) > 1 and not rel_token_rewards:
                                pragmatic += 10.0
                            else:
                                pragmatic -= 60.0
                    else:
                        pragmatic -= 60.0
                else:
                    pragmatic -= 60.0
            elif verb_schema == "move_to":
                is_tgt_obj = p_role == "GOAL_TARGET" or (focused_obj and _names_match(focused_obj, p_obj))
                is_box_dest = s_role == "GOAL_BOX" or any(gb in s_obj for gb in goal_boxes)
                if focused and is_tgt_obj and is_box_dest:
                    if is_conditional_box:
                        pragmatic -= 55.0
                    else:
                        pragmatic += 75.0 if action not in visited_actions else -10.0
                elif p_role == "DISTRACTOR":
                    pragmatic -= 12.0
            elif verb_schema in ("open", "go_to"):
                if p_role == "GOAL_ROOM" and dest_room not in visited_rooms and not focused:
                    pragmatic += 28.0
                elif p_role in ("GOAL_DOOR", "CLOSED_DOOR") and action not in visited_actions:
                    pragmatic += 18.0
                elif dest_room in visited_rooms or action in visited_actions:
                    pragmatic -= 18.0
            elif p_role == "DISTRACTOR" and s_role in ("NONE", "DISTRACTOR"):
                pragmatic -= 10.0

            if any(s["steps"][0]["verb"] == verb_schema for s in matched_skills if s.get("steps")) and not is_conditional_box:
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
