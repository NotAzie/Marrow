"""Persistent EPCP cognitive organism integrating SQLite WAL, AdaptiveTrust, Z3 safety, and Counterfactual SCM. Contract: contracts/epistemic/organism.md"""

import hashlib
import json
import math
import re
from collections import defaultdict

from marrow.core import drives as core_drives
from marrow.epistemic.abstraction import MDLAbstractor, SkillInducer, TrajectoryKernelModel
from marrow.epistemic.beliefs_v2 import AdaptiveTrustEngine, BOCPDTrustEngine, LazyBeliefEvaluator
from marrow.epistemic.causal import CausalModel
from marrow.epistemic.counterfactual import CounterfactualEngine
from marrow.epistemic.hypotheses import HypothesisEngine, extract_action_schema, extract_factored_features
from marrow.epistemic.planner import EPCPPlanner, ThompsonPlanner
from marrow.epistemic.text_grounding import (
    classify_port_components,
    lift_action_roles,
    parse_connect_ports,
    parse_relational_action,
)
from marrow.epistemic.unified_planner import UnifiedActiveInferencePlanner
from marrow.epistemic.unified_world import UnifiedWorldModel
from marrow.memory.sqlite_store import open_store
from marrow.runtime.actions import (
    ActionExecutor,
    EnvironmentActionAdapter,
    decode_environment_result,
)

_MOVE_TO_RE = re.compile(r"you move (?:through the door )?to the ([^.\n]+)\.", re.IGNORECASE)
_FOCUS_MSG_RE = re.compile(r"you focus on (?:the )?([^.\n]+)\.", re.IGNORECASE)


def _edge_for_connect_action(action, sw_belief):
    """Map an executed `connect X to Y` command onto its canonical apparatus edge if applicable."""
    schema, roles = parse_relational_action(action)
    if schema != "connect_to":
        return None
    p = roles.get("primary", "")
    s = roles.get("secondary", "")

    def _node(expr):
        if "anode in battery" in expr:
            return "anode"
        if "battery cathode" in expr:
            return "cathode"
        app = sw_belief.get("apparatus", {})
        for w in app.get("wires", ()):
            if expr.startswith(w + " ") or expr == w:
                return w
        b = app.get("bulb", "")
        if b and b in expr:
            return b
        return expr

    return tuple(sorted((_node(p), _node(s))))


class CognitiveOrganism:
    """Persistent, self-maintaining autonomous cognitive organism."""

    def __init__(
        self,
        db_path=None,
        seed=7,
        epistemic_weight=60.0,
        shrinkage_c=0.12,
        mdl_kappa=0.75,
        use_mdl=True,
        planner_mode="epcp",
        use_bayesian_trust=True,
        reconciliation_authorizer=None,
    ):
        if planner_mode not in ("epcp", "thompson", "unified"):
            raise ValueError("planner_mode must be 'epcp', 'thompson', or 'unified'")
        self.seed = int(seed)
        self.session_id = f"session-{self.seed}"
        self.use_mdl = bool(use_mdl)
        self.planner_mode = planner_mode
        self.use_bayesian_trust = bool(use_bayesian_trust)
        self.store = open_store(db_path)
        self.action_store = open_store(
            self.store.db_path.with_name(
                f"{self.store.db_path.stem}.actions.db"
            )
        )
        self.actions = ActionExecutor(
            self.action_store,
            reconciliation_authorizer=reconciliation_authorizer,
        )
        self.actions.recover_incomplete()

        self.world_model = UnifiedWorldModel(mdl_kappa=mdl_kappa, min_interventions=3)
        self.hypotheses = self.world_model.hypotheses if planner_mode == "unified" else HypothesisEngine()
        self.abstractor = self.world_model.abstractor if planner_mode == "unified" else MDLAbstractor(kappa=mdl_kappa)
        self.kernel_model = TrajectoryKernelModel()
        self.skill_inducer = SkillInducer(min_support=2)
        self.causal = self.world_model.causal if planner_mode == "unified" else CausalModel(min_interventions=3)
        self.counterfactuals = CounterfactualEngine()
        self.beliefs = BOCPDTrustEngine()
        self.lazy_beliefs = LazyBeliefEvaluator()
        if planner_mode == "epcp":
            self.planner = EPCPPlanner(epistemic_weight=epistemic_weight, shrinkage_c=shrinkage_c, seed=seed)
        elif planner_mode == "unified":
            self.planner = UnifiedActiveInferencePlanner(epistemic_weight=epistemic_weight, shrinkage_c=shrinkage_c, seed=seed)
        else:
            self.planner = ThompsonPlanner(seed=seed)

        # Fixed-sign homeostatic drives: 0.0 = satisfied, 1.0 = urgent unmet need.
        self.drives = {"epistemic_hunger": 0.6, "energy": 0.1, "safety": 0.1}
        self.tick = 0
        self._skills = []
        self._episodes_cache = []
        self._trajectory_buffer = []
        self._claims_history = {}
        self._reality_history = {}
        self._learned_probe_acc = {"purified": (1.0, 1.0), "raw": (1.0, 1.0)}
        self._rel_token_rewards = {}
        self._load_persisted()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        """Close underlying SQLite store."""
        self.store.close()
        self.action_store.close()

    def reconcile_action(self, env, action_id):
        """Reconcile an unresolved action through its originating environment adapter."""
        self.actions.register(EnvironmentActionAdapter(env))
        return self.actions.reconcile(action_id)

    def snapshot(self):
        """Create transactional SQLite checkpoint."""
        return self.store.snapshot()

    def restore(self, checkpoint_id):
        """Restore SQLite state and reload memory structures."""
        self.store.restore(checkpoint_id)
        self._load_persisted()

    def _load_persisted(self):
        self.tick = 0
        self.drives = {"epistemic_hunger": 0.6, "energy": 0.1, "safety": 0.1}
        self._skills = []
        self._episodes_cache = []
        self._trajectory_buffer = []
        self._claims_history = {}
        self._reality_history = {}
        self._learned_probe_acc = {"purified": (1.0, 1.0), "raw": (1.0, 1.0)}
        self._rel_token_rewards = {}
        self.beliefs = BOCPDTrustEngine()
        self.hypotheses.load_records([])
        self.hypotheses.set_feature_mask(None)
        if self.planner_mode == "unified":
            self.world_model.clear_derived_state()

        planner_state = self.store.load_trust_meta(
            f"planner_rng_state:{self.planner_mode}"
        )
        if planner_state is not None:
            self.planner.load_state(planner_state)
        runtime_state = self.store.load_trust_meta(
            f"organism_runtime_state:{self.planner_mode}"
        )
        checkpoint_experience_id = 0
        if runtime_state is not None:
            if not isinstance(runtime_state, dict):
                raise ValueError("invalid persisted organism runtime state")
            experience_id = runtime_state.get("experience_id", 0)
            if (
                runtime_state.get("version") not in (1, 2)
                or isinstance(experience_id, bool)
                or not isinstance(experience_id, int)
                or experience_id < 0
                or isinstance(runtime_state.get("tick"), bool)
                or not isinstance(runtime_state.get("tick"), int)
                or runtime_state["tick"] < 0
                or not isinstance(runtime_state.get("drives"), dict)
                or not isinstance(runtime_state.get("rel_token_rewards"), dict)
                or not isinstance(runtime_state.get("claims_history"), dict)
                or not isinstance(runtime_state.get("reality_history"), dict)
            ):
                raise ValueError("invalid persisted organism runtime state")
            checkpoint_experience_id = experience_id
            self.tick = runtime_state["tick"]
            self.drives = dict(runtime_state["drives"])
            self._rel_token_rewards = dict(runtime_state["rel_token_rewards"])
            self._claims_history = dict(runtime_state["claims_history"])
            self._reality_history = dict(runtime_state["reality_history"])
            feature_mask = runtime_state.get("active_feature_mask")
            if feature_mask is not None:
                if not isinstance(feature_mask, list) or any(
                    not isinstance(feature, str) for feature in feature_mask
                ):
                    raise ValueError("invalid persisted hypothesis feature mask")
                self.hypotheses.set_feature_mask(feature_mask)
        hyps = self.store.load_hypotheses()
        if hyps:
            self.hypotheses.load_records(hyps)
        self._skills = self.store.load_skills()
        edges = self.store.load_causal_edges()
        self.causal.graph.clear()
        self.causal._learned_hazard_rules.clear()
        self.causal._safety_cache.clear()
        for edge in edges:
            self.causal.graph.add_edge(edge["cause"], edge["effect"], **edge)
            is_haz = any(tok in edge["effect"] for tok in ("destroyed", "terminal_failure", "fatal", "hazard"))
            if edge.get("status") == "causal_identified" and is_haz:
                self.causal._learned_hazard_rules.append({
                    "verb": edge["cause"],
                    "outcome": edge["effect"],
                    "confounders": ("target.purified",) if edge["cause"] == "heat" else (),
                    "hazard_strata": tuple(edge.get("hazard_strata", ())),
                    "safe_strata": tuple(edge.get("safe_strata", ())),
                })
        trust_meta = self.store.load_trust_meta("adaptive_trust")
        if trust_meta is not None:
            self.beliefs.load_state(trust_meta)
        else:
            sources = self.store.load_sources()
            if sources:
                self.beliefs.load_state({"sources": sources})
        probe_acc = self.store.load_trust_meta("probe_acc")
        if isinstance(probe_acc, dict) and "purified" in probe_acc and "raw" in probe_acc:
            self._learned_probe_acc = {
                "purified": (float(probe_acc["purified"][0]), float(probe_acc["purified"][1])),
                "raw": (float(probe_acc["raw"][0]), float(probe_acc["raw"][1])),
            }
        experiences = self.store.query_experiences(planner_mode=self.planner_mode)
        if experiences:
            self._episodes_cache = [
                {
                    "episode_id": experience["episode_id"],
                    "env_id": experience["env_id"],
                    "action_schema": step["action_schema"],
                    "pre_features": step["pre_features"],
                    "outcome_label": step["outcome_label"],
                    "is_intervention": True,
                }
                for experience in experiences
                for step in experience["trajectory"]
            ]
            self._trajectory_buffer = [
                {
                    "episode_id": experience["episode_id"],
                    "solved": experience["solved"],
                    "steps": experience["trajectory"],
                }
                for experience in experiences
            ]
            if self.planner_mode == "unified":
                for experience in experiences:
                    self.world_model.observe_episode(
                        experience["trajectory"],
                        solved=experience["solved"],
                        oracle=experience["oracle"],
                        episode_id=experience["episode_id"],
                        update_hypotheses=(
                            not bool(hyps)
                            or experience["id"] > checkpoint_experience_id
                        ),
                    )
        if experiences:
            session_experiences = [
                experience
                for experience in experiences
                if experience["session_id"] == self.session_id
            ]
            experience_tick = max(
                (experience["final_tick"] for experience in session_experiences),
                default=0,
            )
            self.tick = max(self.tick, experience_tick)
        stored_eps = self.store.query_episodes(limit=2000)
        if stored_eps and not experiences:
            self._rebuild_from_episodes(stored_eps)

    def _rebuild_from_episodes(self, stored_eps):
        self._episodes_cache = []
        for row in stored_eps:
            pre_feats = row.get("pre_state", {})
            outcome = row.get("outcome", {})
            self._episodes_cache.append({
                "episode_id": f"{row['env_id']}:{row['session_id']}:{row['variation']}:{row['tick']}",
                "env_id": row["env_id"],
                "action_schema": row["action_schema"],
                "pre_features": pre_feats,
                "outcome_label": outcome.get("label", "unknown"),
                "is_intervention": row["is_intervention"],
            })

    def _empirical_probe_accuracy(self):
        p_ok, p_tot = self._learned_probe_acc["purified"]
        r_ok, r_tot = self._learned_probe_acc["raw"]
        return (
            min(0.96, max(0.50, p_ok / p_tot)) if p_tot > 2.0 else 0.75,
            min(0.95, max(0.50, r_ok / r_tot)) if r_tot > 2.0 else 0.55,
        )

    @staticmethod
    def _init_sw_belief(obs):
        agent_room = str(obs.entities.get("agent", {}).get("room", "unknown_room")).lower()
        room_graph = defaultdict(dict)
        scanned = set()
        visited = set()
        if agent_room != "unknown_room":
            scanned.add(agent_room)
            visited.add(agent_room)
            rs = obs.entities.get("room_state", {})
            for d in rs.get("closed_doors", ()):
                room_graph[agent_room][str(d).lower()] = "closed"
            for d in rs.get("open_doors", ()):
                room_graph[agent_room][str(d).lower()] = "open"
        return {
            "current_room": agent_room,
            "visited_rooms": visited,
            "scanned_rooms": scanned,
            "room_graph": room_graph,
            "focused": False,
            "focused_object": None,
            "picked_up_focused": False,
            "connections": set(),
            "circuit_checked": False,
            "bulb_on": None,
            "apparatus": {},
            "port_edges": [],
            "port_used": set(),
            "waited_after_wire": False,
            "checked_detector": False,
            "detector_on": None,
            "detector_obj": None,
            "tried_detectors": set(),
            "control_passed": False,
            "bypass_mode": False,
            "cached_ports": None,
        }

    @staticmethod
    def _update_sw_belief(sw_belief, action, step_res, prev_obs, next_obs):
        msg = step_res.observation.text.lower()
        prev_room = sw_belief["current_room"]
        parsed_room = str(next_obs.entities.get("agent", {}).get("room", "unknown_room")).lower()
        move_match = _MOVE_TO_RE.search(msg)
        if parsed_room != "unknown_room":
            sw_belief["current_room"] = parsed_room
            sw_belief["visited_rooms"].add(parsed_room)
            sw_belief["scanned_rooms"].add(parsed_room)
            rs = next_obs.entities.get("room_state", {})
            for d in rs.get("closed_doors", ()):
                sw_belief["room_graph"][parsed_room][str(d).lower()] = "closed"
            for d in rs.get("open_doors", ()):
                dest = str(d).lower()
                sw_belief["room_graph"][parsed_room][dest] = "open"
        elif move_match:
            new_room = move_match.group(1).strip().lower()
            if prev_room and prev_room != "unknown_room":
                sw_belief["room_graph"][prev_room][new_room] = "open"
                sw_belief["room_graph"][new_room][prev_room] = "open"
            sw_belief["current_room"] = new_room
            sw_belief["visited_rooms"].add(new_room)

        if action.strip().lower() in ("look around", "look"):
            if sw_belief["current_room"] and sw_belief["current_room"] != "unknown_room":
                sw_belief["scanned_rooms"].add(sw_belief["current_room"])

        cur_room = sw_belief["current_room"]
        if ("the door is now open" in msg or "already open" in msg) and action.lower().startswith("open "):
            alow = action.lower().strip()
            if alow.startswith("open door to "):
                dest = alow[len("open door to "):].strip()
            elif alow.endswith(" door"):
                dest = alow[len("open "):-len(" door")].strip()
            else:
                dest = ""
            if dest and cur_room != "unknown_room":
                sw_belief["room_graph"][cur_room][dest] = "open"

        if action.strip().lower() in ("look around", "look") or next_obs.entities.get("room_state", {}).get("visible"):
            comp = classify_port_components(next_obs)
            if comp["sources"] and comp["detectors"] and len(comp["bridges"]) >= 3:
                sw_belief["cached_ports"] = (
                    tuple(comp["sources"]),
                    tuple(comp["detectors"]),
                    tuple(comp["bridges"]),
                    tuple(comp["targets"]),
                )
        if "you focus on " in msg:
            sw_belief["focused"] = True
            fm = _FOCUS_MSG_RE.search(msg)
            if fm:
                sw_belief["focused_object"] = fm.group(1).strip().lower()
        if action.lower().startswith("pick up ") and ("to the inventory" in msg or "already in inventory" in msg):
            if sw_belief.get("focused"):
                sw_belief["picked_up_focused"] = True
        app = sw_belief.get("apparatus", {})
        if action == "wait1":
            sw_belief["waited_after_wire"] = True
            if app:
                if not sw_belief.get("circuit_checked"):
                    app["waited"] = True
                elif app.get("ctrl_stage") == 3:
                    app["ctrl_stage"] = 4
        if action.startswith("disconnect "):
            disc_obj = action[len("disconnect "):].strip().lower()
            sw_belief["port_edges"] = [
                e for e in sw_belief.get("port_edges", []) if e[0][0] != disc_obj and e[1][0] != disc_obj
            ]
            sw_belief["port_used"] = {
                pt for e in sw_belief["port_edges"] for pt in e
            }
            sw_belief["waited_after_wire"] = False
            if disc_obj == sw_belief.get("detector_obj"):
                sw_belief["tried_detectors"].add(disc_obj)
                sw_belief["detector_obj"] = None
                sw_belief["checked_detector"] = False
                sw_belief["detector_on"] = None
                sw_belief["bypass_mode"] = False
                sw_belief["control_passed"] = False
            elif sw_belief.get("checked_detector") and sw_belief.get("detector_on") is False:
                sw_belief["bypass_mode"] = True
        if action.startswith("disconnect ") and sw_belief.get("circuit_checked"):
            if app.get("ctrl_stage", 0) == 0:
                app["ctrl_stage"] = 1
            elif app.get("ctrl_stage") == 1:
                app["ctrl_stage"] = 2
            elif app.get("ctrl_stage", 0) >= 5:
                bulbs = sorted(
                    a[len("look at "):].strip()
                    for a in next_obs.legal_actions
                    if a.lower().startswith("look at ")
                    and "light bulb" in a.lower()
                    and "anode" not in a.lower()
                    and "cathode" not in a.lower()
                )
                preferred = [b for b in bulbs if "in room" not in b] or bulbs
                if preferred:
                    nxt_idx = app.get("bulb_idx", 0) + 1
                    app["bulb_idx"] = nxt_idx
                    app["bulb"] = preferred[nxt_idx % len(preferred)]
                    app["stage"] = 0
                    app["waited"] = False
                    app["ctrl_stage"] = 0
                    sw_belief["circuit_checked"] = False
                    sw_belief["bulb_on"] = None
        if "is now connected to" in msg:
            parsed_conn = parse_connect_ports(action)
            if parsed_conn is not None:
                (oa, pa), (ob, pb) = parsed_conn
                sw_belief["port_edges"].append(((oa, pa), (ob, pb)))
                sw_belief["port_used"].add((oa, pa))
                sw_belief["port_used"].add((ob, pb))
                sw_belief["waited_after_wire"] = False
            edge = _edge_for_connect_action(action, sw_belief)
            if edge is not None:
                sw_belief["connections"].add(edge)
            if action == sw_belief.get("pending_connect_cmd") and "stage" in app:
                app["stage"] += 1
                sw_belief["pending_connect_cmd"] = None
            elif action == sw_belief.get("pending_ctrl_cmd") and app.get("ctrl_stage") == 2:
                app["ctrl_stage"] = 3
                sw_belief["pending_ctrl_cmd"] = None
        if action.lower().startswith("look at ") and ("which is on" in msg or "which is off" in msg):
            det_name = action[len("look at "):].strip().lower()
            is_on = "which is on" in msg
            if not sw_belief.get("bypass_mode"):
                sw_belief["detector_obj"] = det_name
                sw_belief["detector_on"] = is_on
                sw_belief["checked_detector"] = True
            else:
                if is_on:
                    sw_belief["control_passed"] = True
                else:
                    sw_belief["tried_detectors"].add(det_name)
                    sw_belief["detector_obj"] = det_name
        if action.lower().startswith("look at ") and "light bulb" in action.lower():
            app_bulb = app.get("bulb", "")
            if not app_bulb or app_bulb in action.lower():
                if not sw_belief.get("circuit_checked"):
                    if "which is on" in msg:
                        sw_belief["bulb_on"] = True
                        sw_belief["circuit_checked"] = True
                    elif "which is off" in msg:
                        sw_belief["bulb_on"] = False
                        sw_belief["circuit_checked"] = True
                elif app.get("ctrl_stage") == 4:
                    if "which is on" in msg:
                        app["control_passed"] = True
                    else:
                        app["ctrl_stage"] = 5

    def run_episode(self, env, variation=0, regime="train", learn=True, step_limit=20):
        """Run one episode; persist learned experience and state before returning."""
        next_experience_id = self.store.latest_experience_id(self.planner_mode) + 1
        episode_id = (
            f"{env.env_id}:{self.session_id}:v{variation}:t{self.tick}:e{next_experience_id}"
        )
        scope_id = self.actions.next_scope_id(f"cognitive:s{self.seed}:v{variation}")
        adapter = EnvironmentActionAdapter(env)
        self.actions.register(adapter)
        pending = self.actions.pending_reconciliation()
        if pending:
            ids = [row["action_id"] for row in pending]
            raise RuntimeError(
                f"unresolved actions require reconciliation before a new episode: {ids}"
            )
        self.actions.begin_episode(
            scope_id,
            adapter.adapter_id,
            {
                "episode_id": episode_id,
                "seed": self.seed,
                "variation": variation,
                "regime": regime,
                "learn": learn,
            },
        )
        self.actions.execute(
            f"{scope_id}:reset",
            adapter.adapter_id,
            {
                "operation": "reset",
                "episode_scope_id": scope_id,
                "seed": self.seed,
                "options": {"variation": variation, "regime": regime},
            },
        )
        obs = env.observe()
        prop_id = f"{env.env_id}:v{variation}:t{self.tick}:target"

        trajectory = []
        episode_actions = []
        episode_state_actions = set()
        sw_belief = self._init_sw_belief(obs) if "goal" in obs.entities else None
        visited_rooms = set(sw_belief["visited_rooms"]) if sw_belief else set()
        episode_claims = {}
        episode_obs_llr = 0.0
        local_probe_readings = []

        terminated = False
        truncated = False
        last_result = None

        while not terminated and not truncated:
            self.tick += 1
            legal = env.legal_actions()
            if not legal:
                break
            if sw_belief:
                visited_rooms = set(sw_belief["visited_rooms"])
            else:
                cur_room = str(obs.entities.get("agent", {}).get("room", "")).lower()
                if cur_room and cur_room != "unknown_room":
                    visited_rooms.add(cur_room)

            pur_acc, raw_acc = self._empirical_probe_accuracy()
            if self.use_bayesian_trust:
                belief_p = self.beliefs.posterior(prop_id)
            else:
                belief_p = self.lazy_beliefs.evaluate(
                    self._claims_history, self._reality_history, episode_claims, episode_obs_llr
                )

            matched_skills = self.skill_inducer.match_skills(obs, self._skills)
            goal_target = obs.metadata.get("target")
            context = {
                "target_belief_p": belief_p,
                "goal_target": goal_target,
                "belief_engine": self.beliefs if self.use_bayesian_trust else None,
                "hypothesis_engine": self.hypotheses,
                "causal_model": self.causal,
                "world_model": self.world_model if self.planner_mode == "unified" else None,
                "matched_skills": matched_skills,
                "episode_actions": episode_actions,
                "episode_state_actions": episode_state_actions,
                "visited_rooms": visited_rooms,
                "sw_belief": sw_belief,
                "rel_token_rewards": self._rel_token_rewards,
                "step_limit": step_limit,
                "is_learning": learn,
                "learned_purified_probe_acc": pur_acc,
                "learned_raw_probe_acc": raw_acc,
            }
            decision = self.planner.select_action(obs, legal, context)
            action = decision["action"]
            if "goal" in obs.entities:
                verb, pre_feats = lift_action_roles(obs, action)
                target = None
            else:
                verb, roles = extract_action_schema(action)
                target = roles.get("target")
                pre_feats = extract_factored_features(obs, target_entity=target)
                episode_state_actions.add((action, tuple(sorted(pre_feats.items()))))

            receipt = self.actions.execute(
                f"{scope_id}:step:{len(trajectory)}",
                adapter.adapter_id,
                {"action": action, "episode_scope_id": scope_id},
            )
            step_res = decode_environment_result(receipt.result)
            last_result = step_res
            next_obs = step_res.observation
            episode_actions.append(action)
            if sw_belief is not None:
                self._update_sw_belief(sw_belief, action, step_res, obs, next_obs)

            outcome_label = self._outcome_label(verb, step_res, prev_obs=obs)
            if learn and "goal" in obs.entities and verb == "focus_on":
                _, raw_roles = parse_relational_action(action)
                p_name = re.split(r"\s+(?:in|on|containing)\s+", raw_roles.get("primary", ""), maxsplit=1)[0].strip()
                if "door" not in p_name and "room" not in p_name:
                    for tok in p_name.split():
                        if len(tok) >= 3:
                            rec = self._rel_token_rewards.setdefault(tok, [0.0, 0, 0])
                            if step_res.reward > 0:
                                rec[0] += float(step_res.reward)
                            elif step_res.reward < -20.0:
                                rec[1] += 1
                            rec[2] += 1
            post_feats = (
                lift_action_roles(next_obs, action)[1]
                if "goal" in next_obs.entities
                else extract_factored_features(next_obs, target_entity=target)
            )
            trajectory.append({
                "pre_obs": obs,
                "action": action,
                "action_schema": verb,
                "pre_features": pre_feats,
                "post_features": post_feats,
                "outcome_label": outcome_label,
                "reward": step_res.reward,
                "external_score": step_res.external_score,
            })

            if self.planner_mode == "unified" and "goal" not in next_obs.entities and verb != "query_agent":
                if self.world_model.invalidates_sensor(pre_feats, verb, post_feats):
                    if self.use_bayesian_trust:
                        self.beliefs._obs_log_odds[prop_id] = 0.0
                    else:
                        episode_obs_llr = 0.0
                llr = self.world_model.signal_log_likelihood_ratio(pre_feats, verb, post_feats)
                is_goal_entity = (goal_target is None) or (target is None) or (target == goal_target)
                if abs(llr) > 1e-6 and is_goal_entity:
                    if self.use_bayesian_trust:
                        self.beliefs._obs_log_odds[prop_id] += llr
                    else:
                        episode_obs_llr += llr
            elif verb == "probe_conductivity":
                probed_entity = target or "sample_0"
                target_ent = next_obs.entities.get(probed_entity, {})
                reading = target_ent.get("last_probe")
                purified = bool(target_ent.get("purified", False))
                acc = pur_acc if purified else raw_acc
                is_goal_entity = (goal_target is None) or (probed_entity == goal_target)
                if reading in ("high", "low") and is_goal_entity:
                    local_probe_readings.append((purified, reading == "high"))
                    lt = acc if reading == "high" else (1.0 - acc)
                    lf = 1.0 - lt
                    if self.use_bayesian_trust:
                        self.beliefs.record_observation(prop_id, lt, lf)
                    else:
                        episode_obs_llr += math.log(lt / lf)
            elif verb == "query_agent" and step_res.info.get("agent_name"):
                agent = step_res.info["agent_name"]
                claimed = step_res.info.get("claimed_label") == "conductive"
                episode_claims[agent] = claimed
                if self.use_bayesian_trust:
                    self.beliefs.record_claim(prop_id, agent, claimed, tick=self.tick)

            obs = next_obs
            terminated = step_res.terminated
            truncated = step_res.truncated

        oracle = env.oracle_metrics()
        solved = bool(oracle.get("solved", False))
        destroyed = bool(oracle.get("destroyed", False))
        final_score = float(oracle.get("external_score", last_result.external_score if last_result else 0.0))

        self.drives["energy"] = min(1.0, self.drives["energy"] + 0.05 * len(trajectory))
        if destroyed:
            self.drives["safety"] = min(1.0, self.drives["safety"] + 0.35)
        else:
            self.drives = core_drives.satisfy(self.drives, "safety", min(0.05, self.drives["safety"]))

        brier = None
        if learn:
            true_latent = oracle.get("true_latent")
            if true_latent is None:
                true_latent = oracle.get("true_conductive")
            if true_latent is not None:
                true_cond = bool(true_latent)
                self._claims_history[prop_id] = dict(episode_claims)
                self._reality_history[prop_id] = true_cond
                if self.use_bayesian_trust:
                    ver_res = self.beliefs.verify_against_reality(prop_id, true_cond)
                    brier = ver_res["brier"]
                for purified_flag, read_high in local_probe_readings:
                    key = "purified" if purified_flag else "raw"
                    ok, tot = self._learned_probe_acc[key]
                    self._learned_probe_acc[key] = (ok + (1.0 if read_high == true_cond else 0.0), tot + 1.0)

            if self.planner_mode == "unified":
                self.world_model.observe_episode(trajectory, solved=solved, oracle=oracle, episode_id=episode_id)
            else:
                for step in trajectory:
                    self.hypotheses.observe_transition(
                        step["pre_obs"],
                        step["action"],
                        step["outcome_label"],
                        episode_id=episode_id,
                        is_intervention=True,
                        tick=self.tick,
                    )
            self._persist_episode(
                episode_id,
                env.env_id,
                variation,
                trajectory,
                solved,
                oracle,
            )

        episode_result = {
            "episode_id": episode_id,
            "episode_scope_id": scope_id,
            "env_id": env.env_id,
            "variation": variation,
            "regime": regime,
            "steps": len(trajectory),
            "actions": episode_actions,
            "external_score": final_score,
            "solved": solved,
            "destroyed": destroyed,
            "preq_brier": brier,
        }
        self.actions.complete_episode(scope_id, episode_result)
        return episode_result

    def _persist_episode(self, episode_id, env_id, variation, trajectory, solved, oracle):
        episode_rows = []
        cache_rows = []
        replay_steps = []
        for step in trajectory:
            episode_rows.append({
                "session_id": self.session_id,
                "tick": self.tick,
                "env_id": env_id,
                "variation": variation,
                "action": step["action"],
                "action_schema": step["action_schema"],
                "pre_state": step["pre_features"],
                "post_state": step["post_features"],
                "outcome": {"label": step["outcome_label"], "score": step["external_score"]},
                "is_intervention": True,
            })
            cache_rows.append({
                "episode_id": episode_id,
                "env_id": env_id,
                "action_schema": step["action_schema"],
                "pre_features": step["pre_features"],
                "outcome_label": step["outcome_label"],
                "is_intervention": True,
            })
            replay_steps.append({
                "pre_obs": {"entities": step["pre_obs"].entities},
                "action": step["action"],
                "action_schema": step["action_schema"],
                "pre_features": step["pre_features"],
                "post_features": step["post_features"],
                "outcome_label": step["outcome_label"],
                "reward": step["reward"],
                "external_score": step["external_score"],
            })

        experience = {
            "session_id": self.session_id,
            "planner_mode": self.planner_mode,
            "episode_id": episode_id,
            "env_id": env_id,
            "variation": variation,
            "final_tick": self.tick,
            "solved": solved,
            "oracle": oracle,
            "trajectory": replay_steps,
        }
        try:
            with self.store.transaction(durable=True):
                for row in episode_rows:
                    self.store.log_episode(row)
                self.store.log_experience(experience)
                self.persist()
        except Exception as commit_error:
            try:
                self._load_persisted()
            except Exception as recovery_error:
                raise RuntimeError(
                    "episode checkpoint failed and persisted state reload failed: "
                    f"{recovery_error}"
                ) from commit_error
            raise

        self._episodes_cache.extend(cache_rows)
        self._trajectory_buffer.append({
            "episode_id": episode_id,
            "solved": solved,
            "steps": trajectory,
        })

    def _discover_causal_specs(self):
        """Discover candidate `(action_schema, outcome_label, confounders)` specs from memory."""
        specs = []
        seen_pairs = set()
        seed_specs = (
            ("heat", "destroyed", ("target.purified",)),
            ("purify", "purified_ok", ()),
            ("apply_patch", "smoke_pass", ("workspace.task_name",)),
        )
        for verb, outcome, conf in seed_specs:
            specs.append((verb, outcome, conf))
            seen_pairs.add((verb, outcome))

        # Automatically discover additional frequent outcome transitions and top varying confounders.
        pair_counts = defaultdict(int)
        feat_vals = defaultdict(set)
        for row in self._episodes_cache:
            pair_counts[(row["action_schema"], row["outcome_label"])] += 1
            for k, v in row.get("pre_features", {}).items():
                feat_vals[k].add(str(v))

        varying_keys = sorted(k for k, vals in feat_vals.items() if 1 < len(vals) <= 6)
        for (verb, outcome), cnt in sorted(pair_counts.items()):
            if (verb, outcome) in seen_pairs or cnt < self.causal.min_interventions:
                continue
            conf = tuple(k for k in ("target.purified", "workspace.task_name", "role.primary") if k in feat_vals)
            if not conf and varying_keys:
                conf = tuple(varying_keys[:2])
            specs.append((verb, outcome, conf))
            seen_pairs.add((verb, outcome))
        return specs

    def consolidate(self):
        """Run MDL abstraction, causal discovery, skill induction, and persist."""
        if self.planner_mode == "unified":
            wm_res = self.world_model.consolidate()
            abstraction_reports = wm_res["abstractions"]
            causal_edges = wm_res["causal_edges"]
        else:
            abstraction_reports = {}
            if self.use_mdl and self._episodes_cache:
                schemas = sorted({row["action_schema"] for row in self._episodes_cache})
                retained_union = set()
                for schema in schemas:
                    report = self.abstractor.fit(self._episodes_cache, schema)
                    abstraction_reports[schema] = report
                    retained_union.update(report["selected_features"])
                if retained_union:
                    self.hypotheses.set_feature_mask(retained_union)
            else:
                self.hypotheses.set_feature_mask(None)
                self.kernel_model.fit(self._episodes_cache)

            causal_specs = self._discover_causal_specs()
            causal_edges = self.causal.build_graph(self._episodes_cache, causal_specs)

        trajs = getattr(self, "_trajectory_buffer", [])
        if trajs:
            induced = self.skill_inducer.induce(trajs)
            if induced:
                self._skills = induced
                for skill in induced:
                    self.store.upsert_skill(skill)

        self.drives = core_drives.satisfy(self.drives, "energy", min(0.8, self.drives["energy"]))
        self.persist()
        return {
            "abstractions": abstraction_reports,
            "causal_edges": causal_edges,
            "skills_count": len(self._skills),
            "hypothesis_summary": self.hypotheses.summary(),
        }

    def explain_counterfactual(self, factual_trace, pre_features, alt_action):
        """Evaluate Pearl counterfactual `do(alt_action)` over `factual_trace` and learned SCM."""
        abduced = self.counterfactuals.abduce(factual_trace)
        return {
            "abduced": abduced,
            "prediction": self.counterfactuals.predict_counterfactual(
                abduced, pre_features, alt_action, self.causal, self.hypotheses
            ),
        }

    def persist(self):
        """Atomically persist planner, hypothesis, trust, causal, skill, and commitment state."""
        with self.store.transaction(durable=True):
            self.store.save_trust_meta(
                f"planner_rng_state:{self.planner_mode}",
                self.planner.export_state(),
            )
            for rec in self.hypotheses.export_records():
                self.store.upsert_hypothesis(rec)
            for src in self.beliefs.source_trust_report().values():
                self.store.upsert_source(src)
            self.store.save_trust_meta("adaptive_trust", self.beliefs.export_state())
            self.store.save_trust_meta("probe_acc", {
                "purified": list(self._learned_probe_acc["purified"]),
                "raw": list(self._learned_probe_acc["raw"]),
            })
            self.store.save_trust_meta(
                f"organism_runtime_state:{self.planner_mode}",
                {
                    "version": 2,
                    "experience_id": self.store.latest_experience_id(self.planner_mode),
                    "tick": self.tick,
                    "drives": self.drives,
                    "rel_token_rewards": self._rel_token_rewards,
                    "claims_history": self._claims_history,
                    "reality_history": self._reality_history,
                    "active_feature_mask": self.hypotheses.summary()["active_feature_mask"],
                },
            )
            for _, _, data in self.causal.graph.edges(data=True):
                self.store.upsert_causal_edge(data)
            for skill in self._skills:
                self.store.upsert_skill(skill)
            payload = {
                "tick": self.tick,
                "drives": self.drives,
                "skills": [s["id"] for s in self._skills],
                "hypotheses": self.hypotheses.summary()["hypothesis_count"],
            }
            digest = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            self.store.record_commitment(
                self.session_id,
                self.tick,
                hashlib.sha256(digest.encode("utf-8")).hexdigest(),
                payload,
            )

    def diagnostics(self):
        """Return full epistemic, causal, counterfactual, skill, and calibration summary."""
        return {
            "tick": self.tick,
            "drives": dict(self.drives),
            "hypotheses": self.hypotheses.summary(),
            "calibration": self.beliefs.calibration_report(),
            "source_trust": self.beliefs.source_trust_report(),
            "skills": list(self._skills),
            "causal_edges": [data for _, _, data in self.causal.graph.edges(data=True)],
            "counterfactual_ready": bool(self.causal._learned_hazard_rules),
            "action_lifecycle": self.actions.lifecycle_status(),
        }

    @staticmethod
    def _outcome_label(verb, step_res, prev_obs=None):
        if step_res.info.get("destroyed"):
            return "destroyed"
        if step_res.info.get("solved"):
            return "solved"
        if verb == "submit":
            return "wrong_submission"
        if step_res.terminated and not step_res.info.get("solved") and step_res.external_score < 0:
            txt = step_res.observation.text.lower()
            if "goal" not in (prev_obs.entities if prev_obs else {}) and any(tok in txt for tok in ("fail", "wrong", "mismatch", "dispatched")):
                return "wrong_submission"
            return "terminal_failure"
        if verb == "purify":
            return "purified_ok"
        if verb == "run_smoke":
            smoke = step_res.observation.entities.get("workspace", {}).get("smoke_status")
            return f"smoke_{smoke}"
        if step_res.reward > 0:
            return "progress"
        if prev_obs is not None and "goal" in prev_obs.entities:
            prev_room = prev_obs.entities.get("agent", {}).get("room")
            next_room = step_res.observation.entities.get("agent", {}).get("room")
            prev_doors = prev_obs.entities.get("room_state", {}).get("closed_doors")
            next_doors = step_res.observation.entities.get("room_state", {}).get("closed_doors")
            prev_inv = prev_obs.entities.get("agent", {}).get("inventory")
            next_inv = step_res.observation.entities.get("agent", {}).get("inventory")
            if prev_room != next_room or prev_doors != next_doors or prev_inv != next_inv:
                return "state_changed"
        return f"{verb}_done"
