"""Persistent EPCP cognitive organism. Contract: contracts/epistemic/organism.md"""

import hashlib
import json

from marrow.core import drives as core_drives
from marrow.epistemic.abstraction import MDLAbstractor, SkillInducer, TrajectoryKernelModel
from marrow.epistemic.beliefs_v2 import BayesianBeliefEngine, LazyBeliefEvaluator
from marrow.epistemic.causal import CausalModel
from marrow.epistemic.hypotheses import HypothesisEngine, extract_action_schema, extract_factored_features
from marrow.epistemic.planner import EPCPPlanner, ThompsonPlanner
from marrow.epistemic.text_grounding import lift_action_roles
from marrow.memory.sqlite_store import open_store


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
    ):
        if planner_mode not in ("epcp", "thompson"):
            raise ValueError("planner_mode must be 'epcp' or 'thompson'")
        self.seed = int(seed)
        self.session_id = f"session-{self.seed}"
        self.use_mdl = bool(use_mdl)
        self.planner_mode = planner_mode
        self.use_bayesian_trust = bool(use_bayesian_trust)
        self.store = open_store(db_path)

        self.hypotheses = HypothesisEngine()
        self.abstractor = MDLAbstractor(kappa=mdl_kappa)
        self.kernel_model = TrajectoryKernelModel()
        self.skill_inducer = SkillInducer(min_support=2)
        self.causal = CausalModel(min_interventions=3)
        self.beliefs = BayesianBeliefEngine()
        self.lazy_beliefs = LazyBeliefEvaluator()
        self.planner = (
            EPCPPlanner(epistemic_weight=epistemic_weight, shrinkage_c=shrinkage_c, seed=seed)
            if planner_mode == "epcp"
            else ThompsonPlanner(seed=seed)
        )

        # Fixed-sign homeostatic drives: 0.0 = satisfied, 1.0 = urgent unmet need.
        self.drives = {"epistemic_hunger": 0.6, "energy": 0.1, "safety": 0.1}
        self.tick = 0
        self._skills = []
        self._episodes_cache = []
        self._claims_history = {}
        self._reality_history = {}
        self._learned_probe_acc = {"purified": (1.0, 1.0), "raw": (1.0, 1.0)}
        self._load_persisted()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        """Close underlying SQLite store."""
        self.store.close()

    def snapshot(self):
        """Create transactional SQLite checkpoint."""
        return self.store.snapshot()

    def restore(self, checkpoint_id):
        """Restore SQLite state and reload memory structures."""
        self.store.restore(checkpoint_id)
        self._load_persisted()

    def _load_persisted(self):
        hyps = self.store.load_hypotheses()
        if hyps:
            self.hypotheses.load_records(hyps)
        self._skills = self.store.load_skills()
        edges = self.store.load_causal_edges()
        for edge in edges:
            self.causal.graph.add_edge(edge["cause"], edge["effect"], **edge)
            if edge.get("status") == "causal_identified" and "destroyed" in edge["effect"]:
                self.causal._learned_hazard_rules.append((edge["cause"], ("target.purified",)))
        stored_eps = self.store.query_episodes(limit=2000)
        if stored_eps:
            self._rebuild_from_episodes(stored_eps)

    def _rebuild_from_episodes(self, stored_eps):
        self._episodes_cache = []
        self._learned_probe_acc = {"purified": (1.0, 1.0), "raw": (1.0, 1.0)}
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

    def run_episode(self, env, variation=0, regime="train", learn=True, step_limit=20):
        """Run one complete episode in `env`; mutate memory/beliefs only if `learn=True`."""
        env.reset(seed=self.seed, options={"variation": variation, "regime": regime})
        obs = env.observe()
        episode_id = f"{env.env_id}:{self.session_id}:v{variation}:t{self.tick}"
        prop_id = f"{env.env_id}:v{variation}:t{self.tick}:target"

        trajectory = []
        episode_actions = []
        visited_rooms = set()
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
            cur_room = str(obs.entities.get("agent", {}).get("room", "")).lower()
            if cur_room:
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
                "matched_skills": matched_skills,
                "episode_actions": episode_actions,
                "visited_rooms": visited_rooms,
                "step_limit": step_limit,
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

            step_res = env.step_result(action)
            last_result = step_res
            next_obs = step_res.observation
            episode_actions.append(action)

            # Determine clean, non-oracle outcome label from observable step result.
            outcome_label = self._outcome_label(verb, step_res, prev_obs=obs)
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

            # Update episode belief state from observable probe/testimony signals.
            if verb == "probe_conductivity":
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
                        import math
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

        # Update empirical homeostatic drives with consistent unmet-need semantics.
        self.drives["energy"] = min(1.0, self.drives["energy"] + 0.05 * len(trajectory))
        if destroyed:
            self.drives["safety"] = min(1.0, self.drives["safety"] + 0.35)
        else:
            self.drives = core_drives.satisfy(self.drives, "safety", min(0.05, self.drives["safety"]))

        brier = None
        if learn:
            # Verify proposition against authoritative reality outcome when available.
            if "true_conductive" in oracle and oracle["true_conductive"] is not None:
                true_cond = bool(oracle["true_conductive"])
                self._claims_history[prop_id] = dict(episode_claims)
                self._reality_history[prop_id] = true_cond
                if self.use_bayesian_trust:
                    ver_res = self.beliefs.verify_against_reality(prop_id, true_cond)
                    brier = ver_res["brier"]
                # Earn sensor reliability strictly from reality outcomes!
                for purified_flag, read_high in local_probe_readings:
                    key = "purified" if purified_flag else "raw"
                    ok, tot = self._learned_probe_acc[key]
                    self._learned_probe_acc[key] = (ok + (1.0 if read_high == true_cond else 0.0), tot + 1.0)

            for idx, step in enumerate(trajectory):
                self.hypotheses.observe_transition(
                    step["pre_obs"],
                    step["action"],
                    step["outcome_label"],
                    episode_id=episode_id,
                    is_intervention=True,
                    tick=self.tick,
                )
                row = {
                    "session_id": self.session_id,
                    "tick": self.tick,
                    "env_id": env.env_id,
                    "variation": variation,
                    "action": step["action"],
                    "action_schema": step["action_schema"],
                    "pre_state": step["pre_features"],
                    "post_state": step["post_features"],
                    "outcome": {"label": step["outcome_label"], "score": step["external_score"]},
                    "is_intervention": True,
                }
                self.store.log_episode(row)
                self._episodes_cache.append({
                    "episode_id": episode_id,
                    "env_id": env.env_id,
                    "action_schema": step["action_schema"],
                    "pre_features": step["pre_features"],
                    "outcome_label": step["outcome_label"],
                    "is_intervention": True,
                })

            trajectory_record = {
                "episode_id": episode_id,
                "solved": solved,
                "steps": trajectory,
            }
            self._trajectory_buffer = getattr(self, "_trajectory_buffer", [])
            self._trajectory_buffer.append(trajectory_record)

        return {
            "episode_id": episode_id,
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

    def consolidate(self):
        """Run MDL abstraction, causal identification, skill induction, and persist."""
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

        causal_specs = [
            ("heat", "destroyed", ("target.purified",)),
            ("purify", "purified_ok", ()),
            ("apply_patch", "smoke_pass", ("workspace.task_name",)),
        ]
        causal_edges = self.causal.build_graph(self._episodes_cache, causal_specs)

        trajs = getattr(self, "_trajectory_buffer", [])
        if trajs:
            induced = self.skill_inducer.induce(trajs)
            if induced:
                self._skills = induced
                for skill in induced:
                    self.store.upsert_skill(skill)

        # Homeostatic energy replenishment during consolidation.
        self.drives = core_drives.satisfy(self.drives, "energy", min(0.8, self.drives["energy"]))
        self.persist()
        return {
            "abstractions": abstraction_reports,
            "causal_edges": causal_edges,
            "skills_count": len(self._skills),
            "hypothesis_summary": self.hypotheses.summary(),
        }

    def persist(self):
        """Persist hypotheses, source reliability, causal edges, skills, and commitment digest."""
        for rec in self.hypotheses.export_records():
            self.store.upsert_hypothesis(rec)
        for src in self.beliefs.source_trust_report().values():
            self.store.upsert_source(src)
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
        """Return full epistemic, causal, skill, and calibration summary."""
        return {
            "tick": self.tick,
            "drives": dict(self.drives),
            "hypotheses": self.hypotheses.summary(),
            "calibration": self.beliefs.calibration_report(),
            "source_trust": self.beliefs.source_trust_report(),
            "skills": list(self._skills),
            "causal_edges": [data for _, _, data in self.causal.graph.edges(data=True)],
        }

    @staticmethod
    def _outcome_label(verb, step_res, prev_obs=None):
        if step_res.info.get("destroyed"):
            return "destroyed"
        if verb == "submit":
            return "solved" if step_res.info.get("solved") else "wrong_submission"
        if step_res.terminated and step_res.external_score < 0:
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
