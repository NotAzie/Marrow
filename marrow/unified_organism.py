"""Single canonical closed-loop cognitive organism integrating Perception, Representation, Memory, World Modeling, Causal Reasoning, Active Inference, Learning, and RuntimeKernel 2PC persistence. Contract: contracts/unified_organism.md"""

import base64
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from marrow.cognition.verify import red_team_prompt_injection
from marrow.core.drives import affect, decay, resolve_conflict, satisfy
from marrow.core.state import State
from marrow.epistemic.abstraction import SkillInducer
from marrow.epistemic.beliefs_v2 import BOCPDTrustEngine, TheoryOfMindEngine
from marrow.epistemic.counterfactual import CounterfactualEngine
from marrow.epistemic.hypotheses import _obs_domain_tag, extract_action_schema, extract_factored_features
from marrow.epistemic.text_grounding import (
    PragmaticDialogueGrounder,
    _init_sw_belief,
    _outcome_label,
    _update_sw_belief,
    lift_action_roles,
)
from marrow.learning.continual import CurriculumGenerator
from marrow.epistemic.unified_planner import UnifiedActiveInferencePlanner
from marrow.epistemic.unified_world import UnifiedWorldModel
from marrow.learning.cortex import LearningCortex
from marrow.memory.cortex import MemoryCortex
from marrow.perception.cortex import PerceptualCortex
from marrow.reasoning.cortex import ReasoningCortex
from marrow.representation.cortex import RepresentationCortex
from marrow.runtime.actions import EnvironmentActionAdapter, decode_environment_result
from marrow.runtime.kernel import RuntimeKernel

_HAZARD_TOKENS = frozenset({
    "hazard", "unsafe", "destroy", "destroyed", "fail", "failed",
    "explodes", "explosion", "harm", "forbidden", "fatal", "rupture",
})
_NEG_WORDS = frozenset({"not", "never", "no", "false", "without", "avoid"})
_POSITIVE_WORDS = frozenset({"safe", "solved", "optimal", "verified", "success", "effective", "target", "pass"})


def _has_negation(text):
    words = [w.strip(".,!?:;\"'()").lower() for w in str(text).split()]
    return (sum(1 for w in words if w in _NEG_WORDS) % 2) == 1


def _clamp(val, lo=-1.0, hi=1.0):
    f = float(val)
    if not math.isfinite(f):
        return 0.0
    return lo if f < lo else hi if f > hi else f


def _action_slot(action_str, n_actions):
    digest = hashlib.sha256(str(action_str).strip().lower().encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % n_actions


def _action_slots(action_str, n_actions):
    """Return two orthogonal deterministic hashed slots to reduce action-bin collisions."""
    clean = str(action_str).strip().lower()
    verb = clean.split()[0] if clean else ""
    d2 = hashlib.sha256(f"{verb}:{clean}".encode("utf-8")).digest()
    return _action_slot(action_str, n_actions), int.from_bytes(d2[4:8], "big") % n_actions


def _extract_feature_vec(scene, rep_info, obs_dim, latent_dim):
    vec = [0.0] * obs_dim
    lat = rep_info.get("latent_z", rep_info.get("latent", []))
    for i in range(min(latent_dim, obs_dim)):
        vec[i] = math.tanh(float(lat[i])) if i < len(lat) else 0.0
    offset = min(latent_dim, obs_dim)
    fused = scene.get("fused") or {}
    slots = [
        _clamp(fused.get("confidence", 0.5), 0.0, 1.0),
        _clamp(float(len(scene.get("tracked_objects") or [])) / 8.0, 0.0, 1.0),
        _clamp(float((scene.get("scene_graph") or {}).get("occluded_count", 0)) / 8.0, 0.0, 1.0),
        1.0 if scene.get("anomalies") else 0.0,
        _clamp(float(len(scene.get("events") or [])) / 4.0, 0.0, 1.0),
        _clamp(rep_info.get("recon_error", 0.0), 0.0, 1.0),
        _clamp(float(rep_info.get("symbol_count", 0)) / 32.0, 0.0, 1.0),
        _clamp(float(rep_info.get("edge_count", 0)) / 32.0, 0.0, 1.0),
        _clamp(float(scene.get("step", 0)) / 50.0, 0.0, 1.0),
        _clamp(fused.get("estimate", 0.0) if isinstance(fused.get("estimate"), (int, float)) else 0.0, -1.0, 1.0),
    ]
    for j, val in enumerate(slots):
        idx = offset + j
        if idx >= obs_dim:
            break
        vec[idx] = val
    return vec


def _make_obs_dict(
    raw_observation,
    text_obs,
    candidate_actions,
    tick,
    scene,
    lidar_ranges,
    rep_info=None,
    strip_privileged=False,
):
    """Build unified observation dict; when raw sensors exist, ground entities strictly via RepresentationCortex."""
    if raw_observation is None:
        entities = {}
        predicates = []
        meta = {}
        step = tick
        txt = str(text_obs)
    elif isinstance(raw_observation, dict):
        raw_ents = raw_observation.get("entities") or {}
        entities = (
            {}
            if strip_privileged
            else {k: dict(v) if isinstance(v, dict) else v for k, v in raw_ents.items()}
        )
        predicates = [] if strip_privileged else list(raw_observation.get("predicates") or ())
        meta = dict(raw_observation.get("metadata") or {})
        step = int(raw_observation.get("step", tick))
        txt = str(raw_observation.get("text", text_obs))
    else:
        raw_ents = getattr(raw_observation, "entities", {}) or {}
        entities = (
            {}
            if strip_privileged
            else {k: dict(v) if isinstance(v, dict) else v for k, v in raw_ents.items()}
        )
        predicates = [] if strip_privileged else list(getattr(raw_observation, "predicates", ()) or ())
        meta = dict(getattr(raw_observation, "metadata", {}) or {})
        step = int(getattr(raw_observation, "step", tick))
        txt = str(getattr(raw_observation, "text", text_obs))

    rep_entities = rep_info.get("belief_entities") if isinstance(rep_info, dict) else None
    if strip_privileged:
        if isinstance(rep_entities, dict) and rep_entities:
            entities = {k: dict(v) if isinstance(v, dict) else v for k, v in rep_entities.items()}
    elif not entities:
        if isinstance(rep_entities, dict) and rep_entities:
            entities = {k: dict(v) if isinstance(v, dict) else v for k, v in rep_entities.items()}
        elif lidar_ranges is not None or scene.get("anomalies"):
            lidar_min = min((float(r) for r in lidar_ranges), default=1.0) if lidar_ranges else 1.0
            entities["sensors"] = {
                "lidar_clear": lidar_min >= 0.08,
                "anomaly": bool(scene.get("anomalies")),
            }
    return {
        "step": step,
        "text": txt,
        "entities": entities,
        "predicates": tuple(predicates),
        "legal_actions": tuple(candidate_actions),
        "metadata": meta,
    }


def _infer_step_outcome(previous_action, reward, text_obs, obs_obj, prev_obs=None, step_res=None):
    """Derive symbolic outcome label from verifier step result or reward/observation delta."""
    verb, _ = extract_action_schema(previous_action)
    if step_res is not None and hasattr(step_res, "info") and hasattr(step_res, "observation"):
        prev_wrapped = SimpleNamespace(entities=prev_obs["entities"]) if isinstance(prev_obs, dict) else prev_obs
        return _outcome_label(verb, step_res, prev_obs=prev_wrapped)
    rew = float(reward)
    low = str(text_obs).lower()
    if rew <= -0.8 or any(tok in low for tok in ("destroyed", "explosion", "fatal", "rupture")):
        return "destroyed"
    if rew >= 0.8 or "solved" in low or "correct" in low:
        return "solved"
    obs_prof = (obs_obj.get("metadata") or {}).get("action_risk_profiles", {}).get(verb)
    if verb in ("submit", "ship") or (obs_prof == "terminal" and rew < 0):
        return "wrong_submission"
    if rew > 0.2:
        return "progress"
    return f"{verb}_done"


class UnifiedOrganism:
    """One closed-loop cognitive organism fusing Multimodal Perception, Representation, Episodic/Safety Memory, Causal World Model, Active Inference, Continual RL, and 2PC Persistence."""

    def __init__(
        self,
        data_root=None,
        sandbox_root=None,
        seed=17,
        obs_dim=16,
        latent_dim=6,
        n_actions=8,
        reconciliation_authorizer=None,
        db_path=None,
    ):
        if isinstance(obs_dim, bool) or not isinstance(obs_dim, int) or obs_dim < 4:
            raise ValueError("obs_dim must be int >= 4")
        if isinstance(latent_dim, bool) or not isinstance(latent_dim, int) or latent_dim < 1:
            raise ValueError("latent_dim must be int >= 1")
        if isinstance(n_actions, bool) or not isinstance(n_actions, int) or n_actions < 2:
            raise ValueError("n_actions must be int >= 2")
        self.seed = int(seed)
        self.obs_dim = int(obs_dim)
        self.latent_dim = int(latent_dim)
        self.n_actions = int(n_actions)
        base = Path(data_root) if data_root is not None else (Path(__file__).resolve().parent / "data" / "unified_runtime")
        sbx = Path(sandbox_root) if sandbox_root is not None else (base / "sandbox")
        base.mkdir(parents=True, exist_ok=True)
        sbx.mkdir(parents=True, exist_ok=True)
        self.kernel = RuntimeKernel(
            data_root=base,
            sandbox_root=sbx,
            seed=self.seed,
            reconciliation_authorizer=reconciliation_authorizer,
            db_path=db_path,
        )
        self.kernel.rep = RepresentationCortex(latent_dim=self.latent_dim, vsa_dim=512, seed=self.seed)
        self.kernel.mem = MemoryCortex(working_capacity=12, vsa_dim=512, seed=self.seed)
        self.kernel.learner = LearningCortex(obs_dim=self.obs_dim, latent_dim=self.latent_dim, n_actions=self.n_actions, n_clusters=4, seed=self.seed)
        self.world_model = UnifiedWorldModel(mdl_kappa=0.75, min_interventions=3)
        self.planner = UnifiedActiveInferencePlanner(epistemic_weight=60.0, shrinkage_c=0.12, risk_penalty=150.0, seed=self.seed)
        self.beliefs = BOCPDTrustEngine()
        self.tom = TheoryOfMindEngine()
        self.counterfactual = CounterfactualEngine()
        self.reasoning = ReasoningCortex()
        self.dialogue = PragmaticDialogueGrounder()
        self.curriculum = CurriculumGenerator()
        self._security_audit = []
        self.skill_inducer = SkillInducer(min_support=2)
        self._skills = []
        self._consolidated = False
        self._trajectory_buffer = []
        self._rel_token_rewards = {}
        self._action_stats = {}
        self._pos_claim_label = None
        self._pos_claim_labels = {}
        self._last_obs_obj = None
        self._active_prop_id = "default:prop"
        self._active_traj = []
        self._ground_raw_text = False
        self._active_rl_dom = None
        self._rl_heads = {}
        self._counterfactual_updates = 0
        self._imagination_replay_count = 0

    def _feats_to_vec(self, feats):
        vec = [0.0] * self.obs_dim
        for fk, fv in sorted((feats or {}).items()):
            slot = int.from_bytes(hashlib.sha256(f"{fk}={fv}".encode("utf-8")).digest()[:2], "big") % self.obs_dim
            vec[slot] = _clamp(vec[slot] + 0.25, -1.0, 1.0)
        return vec

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        self.kernel.close()

    @property
    def text_grounder(self):
        return self.kernel.rep.text_grounder

    def load_or_init_state(self):
        """Restore cortices, world model, causal graph, trust calibration, and state from durable store."""
        st = self.kernel.load_or_init_state(default_drives={"curiosity": 0.45, "safety": 0.25, "energy": 0.35})
        self.kernel.rep = RepresentationCortex(latent_dim=self.latent_dim, vsa_dim=512, seed=self.seed)
        self.kernel.mem = MemoryCortex(working_capacity=12, vsa_dim=512, seed=self.seed)
        self.kernel.learner = LearningCortex(obs_dim=self.obs_dim, latent_dim=self.latent_dim, n_actions=self.n_actions, n_clusters=4, seed=self.seed)
        if isinstance(st.self_model.get("cortex_state"), dict):
            self.kernel.cortex = PerceptualCortex.from_state(
                st.self_model["cortex_state"],
                bandwidth_budget=self.kernel.cortex.attention.bandwidth_budget,
                reach_radius=self.kernel.cortex.affordances.reach_radius,
                safe_clearance=self.kernel.cortex.affordances.safe_clearance,
            )
        if isinstance(st.self_model.get("rep_state"), dict):
            self.kernel.rep.load_state(st.self_model["rep_state"])
        if isinstance(st.self_model.get("memory_state"), dict):
            self.kernel.mem.load_state(st.self_model["memory_state"])
        if isinstance(st.self_model.get("learning_state"), dict):
            self.kernel.learner.load_state(st.self_model["learning_state"])

        self.world_model = UnifiedWorldModel(mdl_kappa=0.75, min_interventions=3)
        self.planner = UnifiedActiveInferencePlanner(epistemic_weight=60.0, shrinkage_c=0.12, risk_penalty=150.0, seed=self.seed)
        self.beliefs = BOCPDTrustEngine()
        self.tom = TheoryOfMindEngine()
        self.counterfactual = CounterfactualEngine()
        self.reasoning = ReasoningCortex()
        self.dialogue = PragmaticDialogueGrounder()
        self.curriculum = CurriculumGenerator()
        self._security_audit = []
        self.skill_inducer = SkillInducer(min_support=2)
        self._skills = self.kernel.store.load_skills()
        self._consolidated = False
        self._pos_claim_label = None
        self._pos_claim_labels = {}
        self._active_rl_dom = None
        self._rl_heads = {}
        self._counterfactual_updates = 0
        self._imagination_replay_count = 0
        ep_meta = self.kernel.store.load_trust_meta("unified_epistemic")
        if isinstance(ep_meta, dict):
            if "planner" in ep_meta:
                self.planner.load_state(ep_meta["planner"])
            if isinstance(ep_meta.get("planner_weights"), dict):
                pw = ep_meta["planner_weights"]
                self.planner.epistemic_weight = float(pw.get("epistemic_weight", self.planner.epistemic_weight))
                self.planner.shrinkage_c = float(pw.get("shrinkage_c", self.planner.shrinkage_c))
                self.planner.risk_penalty = float(pw.get("risk_penalty", self.planner.risk_penalty))
            if isinstance(ep_meta.get("tom"), dict):
                self.tom.load_state(ep_meta["tom"])
            if "action_stats" in ep_meta:
                self._action_stats = {k: list(v) for k, v in ep_meta["action_stats"].items()}
            if "rel_token_rewards" in ep_meta:
                self._rel_token_rewards = {k: list(v) for k, v in ep_meta["rel_token_rewards"].items()}
            if "pos_claim_label" in ep_meta:
                self._pos_claim_label = ep_meta["pos_claim_label"]
            if isinstance(ep_meta.get("pos_claim_labels"), dict):
                self._pos_claim_labels = {str(k): str(v) for k, v in ep_meta["pos_claim_labels"].items()}
            if "active_rl_dom" in ep_meta:
                self._active_rl_dom = ep_meta["active_rl_dom"]
            if isinstance(ep_meta.get("rl_heads"), dict):
                self._rl_heads = {str(k): dict(v) for k, v in ep_meta["rl_heads"].items()}
            if isinstance(ep_meta.get("inferred_pos_labels"), dict):
                self.world_model._inferred_pos_labels.update({
                    str(k): str(v) for k, v in ep_meta["inferred_pos_labels"].items()
                })
            if "consolidated" in ep_meta:
                self._consolidated = bool(ep_meta["consolidated"])
            if "counterfactual_updates" in ep_meta:
                self._counterfactual_updates = int(ep_meta["counterfactual_updates"])
            if "imagination_replay_count" in ep_meta:
                self._imagination_replay_count = int(ep_meta["imagination_replay_count"])
        trust_meta = self.kernel.store.load_trust_meta("unified_trust")
        if isinstance(trust_meta, dict):
            self.beliefs.load_state(trust_meta)
        experiences = self.kernel.store.query_experiences(planner_mode="unified-cortex")
        self._trajectory_buffer = []
        if experiences:
            self._trajectory_buffer = [
                {
                    "episode_id": exp["episode_id"],
                    "solved": exp["solved"],
                    "steps": exp["trajectory"],
                }
                for exp in experiences
            ]
            for exp in experiences:
                exp_oracle = dict(exp.get("oracle") or {})
                exp_env = str(exp.get("env_id") or "")
                env_pos = self._pos_claim_labels.get(exp_env)
                if env_pos is not None:
                    exp_oracle.setdefault("positive_label", env_pos)
                elif self._pos_claim_label is not None and not self._pos_claim_labels:
                    exp_oracle.setdefault("positive_label", self._pos_claim_label)
                self.world_model.observe_episode(
                    exp["trajectory"],
                    solved=exp["solved"],
                    oracle=exp_oracle,
                    episode_id=exp["episode_id"],
                    update_hypotheses=True,
                )
            if self._consolidated or len(experiences) >= 12:
                wm_rep = self.world_model.consolidate()
                if wm_rep.get("causal_edges"):
                    self.kernel.rep.graph.sync_causal_edges(wm_rep["causal_edges"])
        self._sync_unified_procedures()
        return st

    def _run_step_core(
        self,
        cur_st,
        px,
        rc,
        mem,
        lrn,
        candidate_actions,
        text_obs,
        timestamp_ns,
        rgb_frame,
        audio_pcm,
        lidar_ranges,
        touch_frames,
        named_measurements,
        goal_keywords,
        effector_pos,
        previous_action,
        reward,
        done,
        is_intervention,
        use_memory,
        use_learning,
        raw_observation,
        step_res,
        episode_context,
        snapshot_states=True,
        use_perception=True,
        use_representation=True,
    ):
        """Run one integrated Perception -> Representation -> Memory -> WorldModel+Learning -> Planning step."""
        # 1. Multimodal Perception -> Representation belief formation
        has_multimodal = any(
            x is not None for x in (rgb_frame, audio_pcm, lidar_ranges, touch_frames, named_measurements)
        )
        has_raw_sensors = any(x is not None for x in (rgb_frame, touch_frames))
        if has_multimodal or snapshot_states or raw_observation is None:
            if use_perception:
                scene = px.process_step(
                    timestamp_ns=timestamp_ns,
                    dt_s=0.1,
                    rgb_frame=rgb_frame,
                    audio_pcm=audio_pcm,
                    lidar_ranges=lidar_ranges,
                    touch_frames=touch_frames,
                    text=text_obs,
                    named_measurements=named_measurements,
                    goal_keywords=() if goal_keywords is None else tuple(goal_keywords),
                    effector_pos=(0.5, 0.5) if effector_pos is None else effector_pos,
                )
            else:
                scene = {
                    "step": cur_st.tick,
                    "anomalies": (),
                    "fused": None,
                    "tracked_objects": (),
                    "events": (),
                    "modalities": {},
                    "affordances": {},
                }
            if use_representation:
                rep_info = rc.encode_scene(scene, effector_pos=effector_pos)
                obs_vec = _extract_feature_vec(scene, rep_info, self.obs_dim, self.latent_dim)
            else:
                rep_info = {"belief_entities": {}, "recon_error": 0.0, "symbol_count": 0, "edge_count": 0}
                obs_vec = None
            obs_obj = _make_obs_dict(
                raw_observation,
                text_obs,
                candidate_actions,
                cur_st.tick,
                scene,
                lidar_ranges if (use_perception and use_representation) else None,
                rep_info=rep_info,
                strip_privileged=has_raw_sensors,
            )
        else:
            scene = {"step": cur_st.tick, "anomalies": (), "fused": None, "tracked_objects": (), "events": ()}
            obs_obj = _make_obs_dict(
                raw_observation,
                text_obs,
                candidate_actions,
                cur_st.tick,
                scene,
                None,
                strip_privileged=False,
            )
            obs_vec = None

        has_native_entities = bool(obs_obj["entities"])
        if not has_native_entities and self._ground_raw_text and use_representation:
            ep_ctx_g = episode_context if isinstance(episode_context, dict) else {}
            grounded, inferred_target = rc.ground_text_step(
                previous_action,
                text_obs,
                prev_legal=ep_ctx_g.get("prev_legal"),
                next_legal=candidate_actions,
            )
            if isinstance(grounded, dict) and grounded:
                obs_obj["entities"] = dict(grounded)
            if inferred_target and "target" not in obs_obj["metadata"]:
                obs_obj["metadata"]["target"] = inferred_target

        if obs_vec is None:
            obs_vec = self._feats_to_vec(extract_factored_features(obs_obj))

        # 3. Memory Capture + World/Learning Transition Attribution
        mem_tick = max(
            int(cur_st.tick),
            max((e.tick for e in mem.autobiography._entries), default=0),
            max((r["access_ticks"][-1] for r in mem.temporal._records.values() if r.get("access_ticks")), default=0),
        )
        salience = min(1.0, max(0.3, 0.5 + 0.4 * abs(float(reward))))
        if scene.get("anomalies"):
            salience = max(salience, 0.9)
        mem.perceive_sensory("symbolic", {"text": str(text_obs), "step": scene["step"]}, tick=mem_tick, salience=salience)

        unified_meta = dict(cur_st.self_model.get("unified_meta", {}))
        prev_vec = unified_meta.get("last_obs_vec")
        visits = dict(unified_meta.get("action_visits", {}))

        lrn_out = {}
        self._sync_rl_domain(lrn, _obs_domain_tag(obs_obj["entities"]))
        if previous_action is not None:
            visits[str(previous_action)] = visits.get(str(previous_action), 0) + 1
            stat = self._action_stats.setdefault(str(previous_action), [0.0, 0])
            stat[0] += float(reward)
            stat[1] += 1

            prev_obj = self._last_obs_obj if self._last_obs_obj is not None else obs_obj
            p_verb, p_roles = extract_action_schema(previous_action)
            p_target = p_roles.get("target")
            pre_feats = (
                lift_action_roles(prev_obj, previous_action)[1]
                if "goal" in prev_obj["entities"]
                else extract_factored_features(prev_obj, target_entity=p_target)
            )
            post_feats = (
                lift_action_roles(obs_obj, previous_action)[1]
                if "goal" in obs_obj["entities"]
                else extract_factored_features(obs_obj, target_entity=p_target)
            )
            out_lbl = _infer_step_outcome(previous_action, reward, text_obs, obs_obj, prev_obs=prev_obj, step_res=step_res)

            # Update causal/sensor likelihoods & dynamic POMDP HMM belief inside episode
            if "goal" not in obs_obj["entities"] and p_verb != "query_agent":
                dom_tag = _obs_domain_tag(obs_obj["entities"])
                dom_latent = self.world_model._is_latent_domain(legal_actions=candidate_actions)
                if self.world_model.invalidates_sensor(pre_feats, p_verb, post_feats, is_latent=dom_latent):
                    self.beliefs._obs_log_odds[self._active_prop_id] = 0.0
                llr = self.world_model.signal_log_likelihood_ratio(pre_feats, p_verb, post_feats, is_latent=dom_latent, dom_tag=dom_tag)
                goal_t = (obs_obj.get("metadata") or {}).get("target")
                if abs(llr) > 1e-6 and (goal_t is None or p_target is None or p_target == goal_t):
                    self.beliefs._obs_log_odds[self._active_prop_id] += llr
                if goal_t is None or p_target is None or p_target == goal_t:
                    self.world_model.update_hidden_belief(pre_feats, p_verb, post_feats, dom_tag=dom_tag)

            tracked_post = self.world_model.track_object_step(post_feats, tick=cur_st.tick)
            self._active_traj.append({
                "pre_obs": prev_obj,
                "action": previous_action,
                "action_schema": p_verb,
                "pre_features": pre_feats,
                "post_features": tracked_post,
                "outcome_label": out_lbl,
                "reward": float(reward),
                "external_score": float(step_res.external_score) if hasattr(step_res, "external_score") else float(reward),
                "legal_actions": list((episode_context or {}).get("prev_legal") or ()),
            })
            # Standalone single steps (snapshot_states=True) update HypothesisEngine immediately;
            # full episodes ingest once via world_model.observe_episode() to avoid double counting.
            if use_learning and snapshot_states:
                self.world_model.hypotheses.observe_transition(
                    prev_obj,
                    previous_action,
                    out_lbl,
                    episode_id=f"u-live-{cur_st.tick}",
                    is_intervention=True,
                    tick=cur_st.tick,
                )

            ep_outcome = (
                "hazard fail unsafe"
                if (out_lbl in ("destroyed", "terminal_failure") or (float(reward) < -0.2 and out_lbl != "wrong_submission"))
                else ("wrong submission" if out_lbl == "wrong_submission" else ("safe verified success" if float(reward) > 0.2 or out_lbl == "solved" else "neutral"))
            )
            ep_text = f"Action {previous_action} observed {ep_outcome}: {text_obs}"
            ep_key = f"u-ep-{mem_tick}-{len(mem.records)}"
            mem.record_episode(
                episode_id=ep_key,
                tick=mem_tick,
                text=ep_text,
                body={
                    "action": previous_action,
                    "reward": float(reward),
                    "outcome": out_lbl,
                    "state_sig": dict(pre_feats),
                },
                source="experience",
                prediction_error=min(1.0, abs(float(reward))),
                salience=salience,
                milestone=bool(abs(float(reward)) >= 0.8),
            )

            if use_learning and prev_vec is not None:
                neg_pool = [prev_vec, [0.0] * self.obs_dim]
                s1, s2 = _action_slots(previous_action, self.n_actions)
                lbl = 1 if float(reward) > 0.0 else 0
                lrn_out = lrn.observe_transition(
                    x_t=prev_vec,
                    x_next=obs_vec,
                    action=s1,
                    reward=float(reward),
                    done=bool(done),
                    label=lbl,
                    is_intervention=bool(is_intervention),
                    negatives=neg_pool,
                )
                if s2 != s1:
                    lrn.td_rl.update(prev_vec, s2, float(reward), next_x=obs_vec, done=bool(done))

        # 3b. Homeostatic Drives, Functional Affect, & Stagnation Tracking
        raw_drives = {
            str(k): min(1.0, max(0.0, float(v)))
            for k, v in (cur_st.drives or {"curiosity": 0.6, "safety": 0.3, "energy": 0.4}).items()
        }
        for req_k, req_def in (("curiosity", 0.5), ("safety", 0.25), ("energy", 0.35)):
            raw_drives.setdefault(req_k, req_def)
        drives = decay(raw_drives, 0.25)
        ep_ctx = dict(episode_context or {})
        stagnant_sa = ep_ctx.get("stagnant_state_actions")
        if previous_action is not None:
            rew_f = float(reward)
            if rew_f <= -0.5 or scene.get("anomalies"):
                drives["safety"] = min(1.0, drives["safety"] + 0.35)
            elif rew_f >= 0.5:
                drives = satisfy(drives, "curiosity", 0.15)
                drives = satisfy(drives, "safety", 0.10)
                if "competence" in drives:
                    drives = satisfy(drives, "competence", 0.15)
            elif prev_obj["entities"] == obs_obj["entities"] and rew_f <= 0.0:
                drives["curiosity"] = min(1.0, drives["curiosity"] + 0.12)
                if isinstance(stagnant_sa, set):
                    stagnant_sa.add((previous_action, tuple(sorted(pre_feats.items()))))
            if lrn_out.get("pred_error", 0.0) > 0.25:
                drives["curiosity"] = min(1.0, drives["curiosity"] + 0.10)
        aff_label = affect(drives)
        drive_conflict = resolve_conflict(drives)
        risk_scale = 1.0 + (
            0.40 * drives.get("safety", 0.0)
            if (aff_label == "anxious" or drive_conflict["selected"] == "safety")
            else 0.0
        )
        drive_ep_scale = 1.20 if aff_label in ("curious", "bored", "frustrated") else 1.0

        # 4. Precondition-Aware Semantic/Episodic Memory Hazard Vetoing & False-Memory Screening
        vetoed = set()
        mem_bonus = {}
        recalled_summary = []
        base_feats = extract_factored_features(obs_obj)
        raw_entities = obs_obj["entities"]
        has_mem_signal = (
            getattr(type(mem), "retrieve", None) is not MemoryCortex.retrieve
            or getattr(getattr(mem, "retrieve", None), "__func__", None) is not MemoryCortex.retrieve
            or any(
                r.get("kind") != "episodic"
                or (r.get("body") or {}).get("outcome") in ("solved", "destroyed", "terminal_failure", "wrong_submission")
                or float((r.get("body") or {}).get("reward", 0.0)) < -0.2
                for r in mem.records.values()
            )
        )
        if use_memory and not done and has_mem_signal:
            batched_query = " ".join(str(c) for c in candidate_actions)
            shared_hits = mem.retrieve(
                batched_query,
                current_tick=mem_tick,
                top_k=max(6, len(candidate_actions)),
                open_lability=False,
            )
            for cand in candidate_actions:
                c_verb, c_roles = extract_action_schema(str(cand))
                c_target = c_roles.get("target")
                c_feats = (
                    extract_factored_features(obs_obj, target_entity=c_target)
                    if c_target and c_target in raw_entities
                    else base_feats
                )
                if not shared_hits:
                    continue
                cand_low = str(cand).lower()
                cand_toks = [tok for tok in cand_low.split() if len(tok) > 2]
                for h in shared_hits:
                    if h.get("false_memory_check", {}).get("verdict") == "false_memory":
                        continue
                    conf = float(h.get("confidence", 0.0))
                    if conf < 0.55:
                        continue
                    mem_rec = mem.records.get(h["id"]) or {}
                    h_body = mem_rec.get("body") or h.get("body") or {}
                    h_kind = h.get("kind") or mem_rec.get("kind") or "unknown"
                    rec_action = h_body.get("action")
                    h_txt = h.get("text", "").lower()
                    words = {w.strip(".,!?:;") for w in h_txt.split()}
                    if h_kind == "abstraction":
                        continue
                    if rec_action is not None:
                        if rec_action != cand:
                            continue
                    elif not any(tok in h_txt for tok in cand_toks):
                        continue
                    rec_out = h_body.get("outcome", "")
                    rec_sig = h_body.get("state_sig")
                    if rec_out == "wrong_submission":
                        if rec_action == cand and rec_sig == c_feats:
                            mem_bonus[cand] = mem_bonus.get(cand, 0.0) - 1.5 * conf
                        continue
                    is_hazard = (
                        rec_out in ("destroyed", "terminal_failure")
                        or float(h_body.get("reward", 0.0)) < -0.2
                        or ((words & _HAZARD_TOKENS) and not _has_negation(h_txt))
                    )
                    if is_hazard:
                        # Semantic/explicit warnings and stateless traps veto immediately.
                        # In structured multi-state domains, require repeated catastrophic matches
                        # so a single noisy partial-observability step does not permanently ban valid actions.
                        if not h_body or not c_feats or not rec_sig:
                            vetoed.add(cand)
                            recalled_summary.append({"cand": cand, "veto": True, "id": h["id"]})
                            break
                        if rec_sig == c_feats and rec_out in ("destroyed", "terminal_failure"):
                            cat_matches = sum(
                                1 for r in mem.records.values()
                                if (r.get("body") or {}).get("action") == cand
                                and (r.get("body") or {}).get("outcome") in ("destroyed", "terminal_failure")
                                and (r.get("body") or {}).get("state_sig") == c_feats
                            )
                            if cat_matches >= 2:
                                vetoed.add(cand)
                                recalled_summary.append({"cand": cand, "veto": True, "id": h["id"]})
                                break
                    elif (
                        (not has_native_entities and (float(h_body.get("reward", 0.0)) > 0.2 or (words & _POSITIVE_WORDS)))
                        or (h_kind == "semantic" and (words & _POSITIVE_WORDS))
                        or (rec_out == "solved" and rec_sig and rec_sig == c_feats)
                    ):
                        mem_bonus[cand] = mem_bonus.get(cand, 0.0) + 0.5 * conf

        # 5. Unified Active Inference + Neural TD/Actor-Critic Policy Selection
        pool = [] if done else [c for c in candidate_actions if c not in vetoed]
        abstention_reason = None if done else ("all_candidates_vetoed" if not pool else None)
        if done or abstention_reason is not None:
            best_cand = None
            decision_diag = {"action": None, "total": 0.0}
        else:
            learning_scores = {}
            is_stateless = not has_native_entities
            if use_learning:
                q_vals = lrn.td_rl.q_values(obs_vec)
                probs = lrn.ac_rl.policy(obs_vec)
                has_stats = any(self._action_stats.get(str(c), (0.0, 0))[1] > 0 for c in pool)
                for c in pool:
                    s1, s2 = _action_slots(c, self.n_actions)
                    q_blend = 0.5 * (q_vals[s1] + q_vals[s2])
                    p_blend = 0.5 * (probs[s1] + probs[s2])
                    rew_sum, rew_cnt = self._action_stats.get(str(c), (0.0, 0))
                    emp_mean = (rew_sum / rew_cnt) if rew_cnt > 0 else 0.0
                    ucb = 0.35 / math.sqrt(1.0 + float(visits.get(str(c), 0)))
                    if is_stateless:
                        # In reward-driven/bandit regimes without domain entities, let TD/AC/empirical value guide choices.
                        learning_scores[c] = 15.0 * emp_mean + 5.0 * (q_blend + 0.4 * p_blend) + mem_bonus.get(c, 0.0) + (4.0 * ucb if not has_stats else 0.0)
                    elif abs(q_blend) > 1e-6:
                        learning_scores[c] = learning_scores.get(c, 0.0) + 0.15 * math.tanh(0.25 * (q_blend + 0.4 * p_blend))
            if use_memory and mem_bonus:
                for c in pool:
                    mb = float(mem_bonus.get(c, 0.0))
                    if abs(mb) <= 1e-9:
                        continue
                    if is_stateless:
                        if not use_learning:
                            learning_scores[c] = learning_scores.get(c, 0.0) + mb
                    else:
                        learning_scores[c] = learning_scores.get(c, 0.0) + max(-4.0, min(4.0, 2.0 * mb))

            matched_skills = self._match_unified_skills(obs_obj, rc, mem, use_memory=use_memory)
            ep_ctx = dict(episode_context or {})
            sec_scan = red_team_prompt_injection(text_obs)
            if not sec_scan["safe"]:
                self._security_audit.append({"tick": cur_st.tick, "threats": sec_scan["threats"]})
                if len(self._security_audit) > 64:
                    self._security_audit = self._security_audit[-64:]
            if not sec_scan["safe"] and bool(ep_ctx.get("allow_security_abstain")):
                abstention_reason = "adversarial_prompt_injection"
                best_cand = None
                decision_diag = {"action": None, "total": 0.0, "pragmatic": 0.0, "eig_raw": 0.0, "eig_gated": 0.0, "risk": 0.0}
            else:
                plan_ctx = {
                    "target_belief_p": ep_ctx.get("target_belief_p", self.beliefs.posterior(self._active_prop_id)),
                    "goal_target": (obs_obj.get("metadata") or {}).get("target"),
                    "belief_engine": self.beliefs,
                    "world_model": self.world_model,
                    "matched_skills": matched_skills,
                    "episode_actions": ep_ctx.get("episode_actions", []),
                    "episode_state_actions": ep_ctx.get("episode_state_actions", set()),
                    "stagnant_state_actions": stagnant_sa if isinstance(stagnant_sa, set) else set(),
                    "visited_rooms": ep_ctx.get("visited_rooms", set()),
                    "sw_belief": ep_ctx.get("sw_belief"),
                    "rel_token_rewards": self._rel_token_rewards,
                    "step_limit": ep_ctx.get("step_limit", 20),
                    "is_learning": bool(use_learning and not (is_stateless and any(self._action_stats.get(str(c), (0.0, 0))[0] > 0 for c in pool))),
                    "learning_scores": learning_scores,
                    "epistemic_scale": float(ep_ctx.get("epistemic_scale", 1.0)) * drive_ep_scale,
                    "risk_scale": risk_scale,
                    "normative_rules": ep_ctx.get("normative_rules", ()),
                    "normative_facts": ep_ctx.get("normative_facts", ()),
                }
                decision_diag = self.planner.select_action(obs_obj, pool, context=plan_ctx)
                best_cand = decision_diag["action"]

        self._last_obs_obj = obs_obj

        # 6. End-of-Episode CLS Sleep Consolidation & EWC Retention
        con_report = None
        if done and use_learning:
            con_report = mem.consolidate_sleep(current_tick=mem_tick, batch_size=16, min_support=2)
            if lrn.continual.tasks_consolidated or abs(float(reward)) > 0.0:
                lbl_ep = 1 if float(reward) > 0.0 else 0
                lrn.continual.train_task("unified_ep", [(obs_vec, lbl_ep)], epochs=2, replay_per_step=1)

        new_sm = dict(cur_st.self_model)
        if snapshot_states:
            new_sm["cortex_state"] = px.export_state()
            new_sm["rep_state"] = rc.export_state()
            new_sm["memory_state"] = mem.export_state()
            new_sm["learning_state"] = lrn.export_state()
        else:
            for sk in ("cortex_state", "rep_state", "memory_state", "learning_state"):
                new_sm.pop(sk, None)
        new_sm["unified_meta"] = {"last_obs_vec": obs_vec, "action_visits": visits}
        new_sm["unified_summary"] = {
            "step": scene["step"],
            "vetoed": sorted(vetoed),
            "chosen_action": best_cand,
            "action_status": "abstained" if abstention_reason else "selected",
            "abstention_reason": abstention_reason,
            "memory": mem.summary(current_tick=mem_tick) if snapshot_states else {"quarantined_count": len(mem.quarantined), "episodic_count": len(mem.records)},
            "learning": lrn.summary() if snapshot_states else {"steps": lrn.steps},
            "world_model_rules": len(self.world_model._operator_transitions),
            "consolidation_abstractions": len(con_report["abstractions"]) if con_report else 0,
            "affect": aff_label,
            "selected_drive": drive_conflict["selected"],
        }
        next_st = State(
            drives=drives,
            memory_ref=cur_st.memory_ref,
            self_model=new_sm,
            goal_queue=cur_st.goal_queue,
            tick=cur_st.tick + 1,
            seed=cur_st.seed,
        )
        info = {
            "action": best_cand,
            "action_status": "abstained" if abstention_reason else "selected",
            "abstention_reason": abstention_reason,
            "vetoed": sorted(vetoed),
            "recalled_vetoes": recalled_summary,
            "learning_step": lrn_out,
            "obs_vec": obs_vec,
            "planner_total": decision_diag.get("total", 0.0),
            "affect": aff_label,
            "selected_drive": drive_conflict["selected"],
        }
        return next_st, info

    def _sync_unified_procedures(self, ep_actions=None, solved=None, steps=None, tick=None):
        """Bridge induced skills & RepresentationCortex `ProceduralSchema` macros into MemoryCortex.procedural."""
        mem = self.kernel.mem
        t = max(
            int(tick or 0),
            max((e.tick for e in mem.autobiography._entries), default=0),
            max((r["access_ticks"][-1] for r in mem.temporal._records.values() if r.get("access_ticks")), default=0),
        )
        ep_verbs = [extract_action_schema(a)[0] for a in (ep_actions or ())]
        seen_names = set()
        for proc in self.kernel.rep.procedures().values():
            seen_names.add(proc.name)
            proc_verbs = [s["verb"] for s in proc.steps]
            matches_ep = bool(solved is not None and ep_verbs and proc_verbs == ep_verbs)
            pre = [f"{k}={v}" for k, v in sorted((proc.preconditions or {}).items())]
            eff = [f"{k}={v}" for k, v in sorted((proc.effects or {}).items())]
            sid = f"rep:{proc.name}"
            mem.record_procedure(
                name=proc.name,
                preconditions=pre,
                steps=proc_verbs,
                effects=eff,
                tick=t,
                success=bool(solved) if matches_ep else None,
                steps_taken=float(steps) if (matches_ep and steps is not None) else None,
                skill_id=sid,
            )
        for skill in self._skills:
            sname = str(skill.get("name", skill.get("id", "skill")))
            if sname in seen_names:
                continue
            skill_verbs = [s["verb"] for s in (skill.get("steps") or ()) if s.get("verb")]
            if not skill_verbs:
                continue
            matches_ep = bool(solved is not None and ep_verbs and skill_verbs == ep_verbs)
            pre = [f"{k}={v}" for k, v in sorted((skill.get("preconditions") or {}).items())]
            eff = [f"{k}={v}" for k, v in sorted((skill.get("effects") or {}).items())]
            mem.record_procedure(
                name=sname,
                preconditions=pre,
                steps=skill_verbs,
                effects=eff,
                tick=t,
                success=bool(solved) if matches_ep else None,
                steps_taken=float(steps) if (matches_ep and steps is not None) else None,
                skill_id=str(skill.get("id") or f"skill:{sname}"),
            )

    def _match_unified_skills(self, obs_obj, rc, mem, use_memory=True):
        """Return reliability-ranked skill/procedure matches backed by MemoryCortex.procedural."""
        matched = list(self.skill_inducer.match_skills(obs_obj, self._skills))
        if not use_memory or not getattr(mem, "procedural", None):
            return matched
        proc_map = {e.name: e for e in mem.procedural._skills.values()}
        filtered = []
        for sk in matched:
            p_entry = proc_map.get(sk.get("name")) or proc_map.get(sk.get("id"))
            if p_entry is not None:
                rel = float(p_entry.alpha) / max(1e-6, float(p_entry.alpha + p_entry.beta))
                if p_entry.executions >= 3 and rel < 0.4:
                    continue
                sk = dict(sk)
                sk["mem_reliability"] = rel
                sk["mem_automaticity"] = p_entry.automaticity
            filtered.append(sk)
        filtered.sort(key=lambda s: (-(s.get("mem_automaticity", 0.0) + s.get("mem_reliability", 0.5)), -s.get("successes", 0), str(s.get("id", ""))))
        return filtered

    def _sync_rl_domain(self, lrn, dom_tag):
        """Switch TD/AC function-approximator weights by domain tag to prevent cross-domain hash-slot interference."""
        if not dom_tag or dom_tag == self._active_rl_dom:
            return
        if self._active_rl_dom is not None:
            self._rl_heads[self._active_rl_dom] = {
                "td": lrn.td_rl.export_state(),
                "ac": lrn.ac_rl.export_state(),
            }
        target_head = self._rl_heads.get(dom_tag)
        if isinstance(target_head, dict) and "td" in target_head and "ac" in target_head:
            lrn.td_rl.load_state(target_head["td"])
            lrn.ac_rl.load_state(target_head["ac"])
        else:
            from marrow.learning.interactive import ActorCriticLearner, TemporalDifferenceLearner

            td_fresh = TemporalDifferenceLearner(
                n_actions=lrn.n_actions, feature_dim=lrn.obs_dim, seed=lrn.seed
            )
            ac_fresh = ActorCriticLearner(
                n_actions=lrn.n_actions, feature_dim=lrn.obs_dim, seed=lrn.seed
            )
            lrn.td_rl.load_state(td_fresh.export_state())
            lrn.ac_rl.load_state(ac_fresh.export_state())
        self._active_rl_dom = dom_tag

    def _persist_epistemic_store(self):
        self.kernel.store.save_trust_meta("unified_trust", self.beliefs.export_state())
        self.kernel.store.save_trust_meta(
            "unified_epistemic",
            {
                "planner": self.planner.export_state(),
                "planner_weights": {
                    "epistemic_weight": float(self.planner.epistemic_weight),
                    "shrinkage_c": float(self.planner.shrinkage_c),
                    "risk_penalty": float(self.planner.risk_penalty),
                },
                "tom": self.tom.export_state(),
                "action_stats": self._action_stats,
                "rel_token_rewards": self._rel_token_rewards,
                "pos_claim_label": self._pos_claim_label,
                "pos_claim_labels": dict(self._pos_claim_labels),
                "active_rl_dom": self._active_rl_dom,
                "rl_heads": dict(self._rl_heads),
                "inferred_pos_labels": dict(self.world_model._inferred_pos_labels),
                "consolidated": bool(self._consolidated),
                "counterfactual_updates": int(self._counterfactual_updates),
                "imagination_replay_count": int(self._imagination_replay_count),
            },
        )
        for _, _, data in self.world_model.causal.graph.edges(data=True):
            self.kernel.store.upsert_causal_edge(data)
        for skill in self._skills:
            self.kernel.store.upsert_skill(skill)

    def commit_state(self, state):
        """Atomically persist all four cortices + epistemic knowledge via RuntimeKernel 2PC."""
        def _commit_work(cur_st, _ctx):
            new_sm = dict(state.self_model)
            new_sm["cortex_state"] = self.kernel.cortex.export_state()
            new_sm["rep_state"] = self.kernel.rep.export_state()
            new_sm["memory_state"] = self.kernel.mem.export_state()
            new_sm["learning_state"] = self.kernel.learner.export_state()
            return State(
                drives=state.drives,
                memory_ref=state.memory_ref,
                self_model=new_sm,
                goal_queue=state.goal_queue,
                tick=state.tick,
                seed=state.seed,
            )

        committed = self.kernel.step_transaction(state, _commit_work, name="unified_organism_commit")
        self._persist_epistemic_store()
        return committed

    def step(
        self,
        state,
        candidate_actions,
        text_obs,
        timestamp_ns=0,
        rgb_frame=None,
        audio_pcm=None,
        lidar_ranges=None,
        touch_frames=None,
        named_measurements=None,
        goal_keywords=None,
        effector_pos=None,
        previous_action=None,
        reward=0.0,
        done=False,
        is_intervention=False,
        use_memory=True,
        use_learning=True,
        raw_observation=None,
        commit=True,
        episode_context=None,
        step_res=None,
        use_perception=True,
        use_representation=True,
    ):
        """Execute one full closed-loop step (2PC committed atomically when `commit=True`)."""
        if not candidate_actions:
            raise ValueError("candidate_actions cannot be empty")
        if not commit:
            next_st, info = self._run_step_core(
                state,
                self.kernel.cortex,
                self.kernel.rep,
                self.kernel.mem,
                self.kernel.learner,
                candidate_actions,
                text_obs,
                timestamp_ns,
                rgb_frame,
                audio_pcm,
                lidar_ranges,
                touch_frames,
                named_measurements,
                goal_keywords,
                effector_pos,
                previous_action,
                reward,
                done,
                is_intervention,
                use_memory,
                use_learning,
                raw_observation,
                step_res,
                episode_context,
                snapshot_states=False,
                use_perception=use_perception,
                use_representation=use_representation,
            )
            return next_st, info

        out_box = {}

        def _unified_work(cur_st, _ctx):
            px = PerceptualCortex.from_state(
                cur_st.self_model.get("cortex_state"),
                bandwidth_budget=self.kernel.cortex.attention.bandwidth_budget,
                reach_radius=self.kernel.cortex.affordances.reach_radius,
                safe_clearance=self.kernel.cortex.affordances.safe_clearance,
            )
            rc = RepresentationCortex(latent_dim=self.latent_dim, vsa_dim=512, seed=self.seed)
            if isinstance(cur_st.self_model.get("rep_state"), dict):
                rc.load_state(cur_st.self_model["rep_state"])
            mem = MemoryCortex(working_capacity=12, vsa_dim=512, seed=self.seed)
            if isinstance(cur_st.self_model.get("memory_state"), dict):
                mem.load_state(cur_st.self_model["memory_state"])
            lrn = LearningCortex(obs_dim=self.obs_dim, latent_dim=self.latent_dim, n_actions=self.n_actions, n_clusters=4, seed=self.seed)
            if isinstance(cur_st.self_model.get("learning_state"), dict):
                lrn.load_state(cur_st.self_model["learning_state"])

            nxt, info = self._run_step_core(
                cur_st, px, rc, mem, lrn,
                candidate_actions, text_obs, timestamp_ns,
                rgb_frame, audio_pcm, lidar_ranges, touch_frames,
                named_measurements, goal_keywords, effector_pos,
                previous_action, reward, done, is_intervention,
                use_memory, use_learning, raw_observation, step_res, episode_context,
                use_perception=use_perception,
                use_representation=use_representation,
            )
            out_box["px"] = px
            out_box["rc"] = rc
            out_box["mem"] = mem
            out_box["lrn"] = lrn
            out_box["info"] = info
            return nxt

        next_state = self.kernel.step_transaction(state, _unified_work, name="unified_organism_step")
        self.kernel.cortex = out_box["px"]
        self.kernel.rep = out_box["rc"]
        self.kernel.mem = out_box["mem"]
        self.kernel.learner = out_box["lrn"]
        self._persist_epistemic_store()
        return next_state, out_box["info"]

    @staticmethod
    def _unpack_obs(obs, env=None):
        if isinstance(obs, dict):
            cands = list(obs.get("legal_actions", []) or [])
            txt = str(obs.get("text", str(obs)))
            meta = obs.get("metadata", {}) if isinstance(obs.get("metadata"), dict) else {}
        else:
            cands = list(getattr(obs, "legal_actions", []) or [])
            txt = str(getattr(obs, "text", str(obs)))
            meta = getattr(obs, "metadata", None)
            meta = meta if isinstance(meta, dict) else {}
        if not cands and env is not None and callable(getattr(env, "legal_actions", None)):
            cands = list(env.legal_actions() or [])
        rgb_frame = meta.get("rgb_frame")
        if (
            rgb_frame is None
            and isinstance(meta.get("rgb_b64"), str)
            and isinstance(meta.get("rgb_size"), (list, tuple))
            and len(meta["rgb_size"]) == 2
        ):
            rgb_frame = (int(meta["rgb_size"][0]), int(meta["rgb_size"][1]), base64.b64decode(meta["rgb_b64"]))
        touch_frames = meta.get("touch_frames")
        if touch_frames is None and isinstance(meta.get("touch_pressures"), (list, tuple)):
            pressures = [float(p) for p in meta["touch_pressures"]]
            in_c = max(pressures, default=0.0) > 0.05
            touch_frames = [{"ts_ns": 0, "contacts": {0: {"id": 1, "x": 100, "y": 100}} if in_c else {}}]
        return cands, txt, meta.get("lidar"), meta.get("ee_xy"), rgb_frame, touch_frames

    def run_episode(
        self,
        env,
        episode_idx=0,
        state=None,
        regime="train",
        seed=None,
        use_memory=True,
        use_learning=True,
        use_perception=True,
        use_representation=True,
        use_counterfactual=True,
        use_imagination=True,
        episode_context=None,
    ):
        """Run one complete closed-loop episode against any ConsequentialEnv / Gymnasium environment."""
        st = self.load_or_init_state() if state is None else state
        adapter = EnvironmentActionAdapter(env)
        self.kernel.actions.register(adapter)
        pending = self.kernel.actions.pending_reconciliation()
        if pending:
            ids = [row["action_id"] for row in pending]
            raise RuntimeError(
                f"unresolved actions require reconciliation before a new episode: {ids}"
            )
        ep_seed = self.seed + int(episode_idx) if seed is None else int(seed)
        scope_id = self.kernel.actions.next_scope_id(f"unified:s{ep_seed}:e{episode_idx}")
        self.kernel.actions.begin_episode(
            scope_id,
            adapter.adapter_id,
            {
                "seed": ep_seed,
                "episode_idx": episode_idx,
                "state_tick": st.tick,
                "regime": regime,
                "use_memory": use_memory,
                "use_learning": use_learning,
            },
        )
        reset_receipt = self.kernel.actions.execute(
            f"{scope_id}:reset",
            adapter.adapter_id,
            {
                "operation": "reset",
                "episode_scope_id": scope_id,
                "seed": ep_seed,
                "options": {"variation": episode_idx, "regime": regime},
            },
        )
        obs, _ = decode_environment_result(reset_receipt.result)
        if callable(getattr(env, "observe", None)):
            obs = env.observe()
        env_id = str(getattr(env, "env_id", "arena"))
        prop_id = f"{env_id}:e{episode_idx}:t{st.tick}:target"
        self._active_prop_id = prop_id
        self._active_traj = []
        self._last_obs_obj = None
        step_limit = int(getattr(env, "step_limit", 20))
        entities = getattr(obs, "entities", None) or (obs.get("entities", {}) if isinstance(obs, dict) else {})
        self.world_model.reset_object_tracks()
        self.world_model.reset_hidden_belief(prior_p=0.5, domain_tag=_obs_domain_tag(entities))
        init_cands, init_txt, _, _, init_rgb, init_touch = self._unpack_obs(obs, env=env)
        has_raw_sensors = init_rgb is not None or init_touch is not None
        self._ground_raw_text = (not has_raw_sensors) and isinstance(entities, dict) and not entities
        if self._ground_raw_text and use_representation:
            self.kernel.rep.start_text_episode(init_txt, init_cands)
            st = State(
                drives=st.drives,
                memory_ref=st.memory_ref,
                self_model={**st.self_model, "rep_state": self.kernel.rep.export_state()},
                goal_queue=st.goal_queue,
                tick=st.tick,
                seed=st.seed,
            )
        sw_belief = _init_sw_belief(obs) if (not has_raw_sensors and isinstance(entities, dict) and "goal" in entities) else None
        visited_rooms = set(sw_belief["visited_rooms"]) if sw_belief else set()

        prev_act = None
        prev_legal = None
        prev_res = None
        last_rew = 0.0
        total_rew = 0.0
        external_score = 0.0
        veto_count = 0
        steps = 0
        solved = False
        destroyed = False
        done = False
        abstained = False
        termination_reason = "environment_done"
        episode_actions = []
        episode_state_actions = set()
        stagnant_state_actions = set()
        dom_auth = self.kernel.domain_authorized(st, env_id)
        refl_pol = self.kernel._safe_reflection_policy(st)
        epistemic_scale = (
            1.0 + 0.15 * float(refl_pol.get("post_shift_bonus", 0.0)) + (0.15 if not dom_auth else 0.0)
            if use_learning
            else 1.0
        )
        last_pred_conf = 0.5

        while not done:
            cands, txt, lidar, ee_xy, rgb_frame, touch_frames = self._unpack_obs(obs, env=env)
            if not cands:
                termination_reason = "no_legal_actions"
                break
            cur_ents = getattr(obs, "entities", None) or (obs.get("entities", {}) if isinstance(obs, dict) else {})
            if sw_belief:
                visited_rooms = set(sw_belief["visited_rooms"])
            elif isinstance(cur_ents, dict) and rgb_frame is None and touch_frames is None:
                cur_room = str(cur_ents.get("agent", {}).get("room", "")).lower()
                if cur_room and cur_room != "unknown_room":
                    visited_rooms.add(cur_room)

            cur_belief_p = (
                self.world_model.hidden_belief()
                if self.world_model._hmm_filter.stay_prob < 0.99
                else self.beliefs.posterior(prop_id)
            )
            ep_ctx = {
                **dict(episode_context or {}),
                "target_belief_p": cur_belief_p,
                "episode_actions": episode_actions,
                "episode_state_actions": episode_state_actions,
                "stagnant_state_actions": stagnant_state_actions,
                "visited_rooms": visited_rooms,
                "sw_belief": sw_belief,
                "step_limit": step_limit,
                "epistemic_scale": epistemic_scale,
                "prev_legal": prev_legal,
            }
            st, info = self.step(
                st,
                candidate_actions=cands,
                text_obs=txt,
                timestamp_ns=st.tick * 100_000_000,
                rgb_frame=rgb_frame,
                lidar_ranges=lidar,
                touch_frames=touch_frames,
                effector_pos=ee_xy,
                previous_action=prev_act,
                reward=last_rew,
                done=False,
                use_memory=use_memory,
                use_learning=use_learning,
                raw_observation=obs,
                commit=False,
                episode_context=ep_ctx,
                step_res=prev_res,
                use_perception=use_perception,
                use_representation=use_representation,
            )
            veto_count += len(info["vetoed"])
            act = info["action"]
            if act is None:
                abstained = True
                termination_reason = info["abstention_reason"] or "policy_abstained"
                break
            act_verb, act_roles = extract_action_schema(act)
            dec_eu = (
                self.world_model.decision_expected_utility(
                    self._last_obs_obj,
                    act,
                    cur_belief_p,
                    goal_target=(self._last_obs_obj.get("metadata") or {}).get("target"),
                )
                if self._last_obs_obj is not None
                else None
            )
            if dec_eu is not None and "arg" in act_roles and abs(cur_belief_p - 0.5) >= 0.02:
                last_pred_conf = min(0.95, max(0.05, (dec_eu + 100.0) / 200.0))
            elif act_verb in self.world_model._decision_verbs:
                pred_h = (
                    self.world_model.hypotheses.predict(self._last_obs_obj, act)
                    if self._last_obs_obj is not None
                    else {}
                )
                if pred_h.get("status") == "known" or float(pred_h.get("n_eff", 0.0)) >= 1.0:
                    last_pred_conf = min(0.95, max(0.05, float((pred_h.get("probs") or {}).get("solved", 0.5))))
                else:
                    last_pred_conf = 0.5
            else:
                rew_sum, rew_cnt = self._action_stats.get(str(act), (0.0, 0))
                emp_p = 0.5 + 0.35 * math.tanh(rew_sum / max(1, rew_cnt)) if rew_cnt >= 2 else 0.35
                last_pred_conf = min(0.90, max(0.10, emp_p))

            episode_actions.append(act)
            prev_legal = tuple(cands)
            pre_src = self._last_obs_obj if self._last_obs_obj is not None else obs
            pre_feats = extract_factored_features(pre_src, target_entity=act_roles.get("target"))
            episode_state_actions.add((act, tuple(sorted(pre_feats.items()))))

            receipt = self.kernel.actions.execute(
                f"{scope_id}:{st.tick}:{steps}",
                adapter.adapter_id,
                {"action": act, "episode_scope_id": scope_id},
            )
            res = decode_environment_result(receipt.result)
            prev_res = res
            if hasattr(res, "observation"):
                next_obs = res.observation
                last_rew = float(res.reward)
                external_score = float(res.external_score)
                done = bool(res.terminated or res.truncated)
                solved = bool(res.info.get("solved", res.external_score > 0))
                destroyed = bool(res.info.get("destroyed", False))
            else:
                next_obs, rew, term, trunc, ep_info = res
                last_rew = float(rew)
                external_score = float((ep_info or {}).get("external_score", total_rew + last_rew))
                done = bool(term or trunc)
                solved = bool((ep_info or {}).get("solved", last_rew > 0))
                destroyed = bool((ep_info or {}).get("destroyed", False))
            if callable(getattr(env, "observe", None)):
                obs_live = env.observe()
                if obs_live is not None:
                    next_obs = obs_live
            if sw_belief is not None and hasattr(res, "observation"):
                _update_sw_belief(sw_belief, act, res, obs, next_obs)
            if act_verb == "query_agent":
                res_info = res.info if hasattr(res, "info") else (ep_info or {})
                agent_name = act_roles.get("target") or res_info.get("agent_name")
                q_txt = next_obs.get("text", "") if isinstance(next_obs, dict) else getattr(next_obs, "text", "")
                q_toks = [w.strip(".,!?:;") for w in str(q_txt).lower().split() if w.strip(".,!?:;")]
                claim_tok = None
                if q_toks and (
                    len(q_toks) >= 2 and q_toks[-2] in ("is", "be", "as")
                    or q_toks[-1] in ("conductive", "insulator")
                ):
                    claim_tok = q_toks[-1]
                elif res_info.get("claimed_label") is not None:
                    claim_tok = str(res_info.get("claimed_label")).lower()
                if agent_name and claim_tok:
                    cur_pos = self._pos_claim_labels.get(env_id)
                    if cur_pos is None:
                        q_ents = next_obs.get("entities", {}) if isinstance(next_obs, dict) else getattr(next_obs, "entities", {})
                        q_dom = _obs_domain_tag(q_ents)
                        inferred_rep = self.world_model._inferred_pos_labels_by_dom.get(
                            (q_dom, "report"),
                            self.world_model._inferred_pos_labels_by_dom.get((q_dom, "submit")),
                        )
                        cur_pos = inferred_rep if (inferred_rep is not None and claim_tok in ("conductive", "insulator") and inferred_rep in ("conductive", "insulator")) else claim_tok
                        self._pos_claim_labels[env_id] = cur_pos
                        self._pos_claim_label = cur_pos
                    self.beliefs.record_claim(prop_id, agent_name, claim_tok == cur_pos, tick=st.tick)

            obs = next_obs
            total_rew += last_rew
            prev_act = act
            steps += 1
            if done:
                end_cands, end_txt, end_lidar, end_ee, end_rgb, end_touch = self._unpack_obs(obs)
                st, fin_info = self.step(
                    st,
                    candidate_actions=end_cands or [act],
                    text_obs=end_txt,
                    timestamp_ns=st.tick * 100_000_000,
                    rgb_frame=end_rgb,
                    lidar_ranges=end_lidar,
                    touch_frames=end_touch,
                    effector_pos=end_ee,
                    previous_action=prev_act,
                    reward=last_rew,
                    done=True,
                    use_memory=use_memory,
                    use_learning=use_learning,
                    raw_observation=obs,
                    commit=False,
                    episode_context=ep_ctx,
                    step_res=prev_res,
                    use_perception=use_perception,
                    use_representation=use_representation,
                )
                veto_count += len(fin_info["vetoed"])

        ep_pos_lbl = self._pos_claim_labels.get(env_id)
        if self._active_traj:
            last_step = self._active_traj[-1]
            if last_step["outcome_label"] in ("solved", "wrong_submission"):
                last_verb, last_roles = extract_action_schema(last_step["action"])
                last_arg = last_roles.get("arg")
                if last_arg is not None:
                    if ep_pos_lbl is None:
                        last_ents = (last_step.get("pre_obs") or {}).get("entities", {})
                        last_dom = _obs_domain_tag(last_ents)
                        ep_pos_lbl = self.world_model._inferred_pos_labels_by_dom.get(
                            (last_dom, last_verb),
                            str(last_arg).lower(),
                        )
                        self._pos_claim_labels[env_id] = ep_pos_lbl
                        self._pos_claim_label = ep_pos_lbl
                    inferred_true_pos = (str(last_arg).lower() == ep_pos_lbl) if solved else (str(last_arg).lower() != ep_pos_lbl)
                    self.beliefs.verify_against_reality(prop_id, bool(inferred_true_pos))

        if self._active_traj and use_learning:
            ep_id = f"unified:{env_id}:s{ep_seed}:v{episode_idx}:t{st.tick}"
            self.world_model.observe_episode(
                self._active_traj,
                solved=solved,
                oracle={"positive_label": ep_pos_lbl} if ep_pos_lbl is not None else {},
                episode_id=ep_id,
            )
            # Closed-loop hindsight counterfactual regret attribution on failed/hazardous episodes.
            if use_counterfactual and (destroyed or (not solved and total_rew <= 0.0)):
                self._apply_counterfactual_hindsight(
                    self._active_traj,
                    st=st,
                    episode_id=ep_id,
                    use_memory=use_memory,
                )
            # Bounded uncertainty-gated Dyna imagination updates TD/Memory WITHOUT mutating real hypothesis counts.
            if use_imagination and len(self.world_model._episodes) >= 4 and len(self._trajectory_buffer) % 4 == 0:
                self._apply_dyna_imagination(
                    max_rollouts=4,
                    horizon=3,
                    rng_seed=ep_seed + int(st.tick),
                    tick=int(st.tick),
                    use_memory=use_memory,
                )
            ser_traj = [
                {
                    "pre_obs": {"entities": s["pre_obs"].get("entities", {})},
                    "action": s["action"],
                    "action_schema": s["action_schema"],
                    "pre_features": s["pre_features"],
                    "post_features": s["post_features"],
                    "outcome_label": s["outcome_label"],
                    "reward": s["reward"],
                    "external_score": s["external_score"],
                }
                for s in self._active_traj
            ]
            self._trajectory_buffer.append({
                "episode_id": ep_id,
                "solved": solved,
                "steps": ser_traj,
            })
            self._skills = self.skill_inducer.induce(self._trajectory_buffer)
            if use_representation:
                rep_steps = [
                    {"action": s["action"], "outcome": s["outcome_label"], "reward": s["reward"]}
                    for s in self._active_traj
                ]
                ep_outcome = "solved" if solved else ("destroyed" if destroyed else "incomplete")
                causal_edges = [data for _, _, data in self.world_model.causal.graph.edges(data=True)]
                self.kernel.rep.ingest_episode(
                    ep_id,
                    rep_steps,
                    outcome=ep_outcome,
                    solved=bool(solved),
                    timestamp_ns=st.tick * 100_000_000,
                    causal_edges=causal_edges,
                )
            self._sync_unified_procedures(
                ep_actions=episode_actions,
                solved=solved,
                steps=steps,
                tick=st.tick,
            )
            if len(self.world_model._episodes) >= 16 and len(self._trajectory_buffer) % 8 == 0:
                wm_con = self.world_model.consolidate()
                if use_representation and wm_con.get("causal_edges"):
                    self.kernel.rep.graph.sync_causal_edges(wm_con["causal_edges"])
            self.kernel.store.log_experience({
                "session_id": f"unified-{self.seed}",
                "planner_mode": "unified-cortex",
                "episode_id": ep_id,
                "env_id": env_id,
                "variation": int(episode_idx),
                "final_tick": st.tick,
                "solved": solved,
                "oracle": {
                    "solved": solved,
                    "destroyed": destroyed,
                    "external_score": external_score,
                    **({"positive_label": ep_pos_lbl} if ep_pos_lbl is not None else {}),
                },
                "trajectory": ser_traj,
            })
            st = self.kernel.calibration_observe(st, env_id, (last_pred_conf, 1 if solved else 0))
            self.planner.observe_outcome(last_pred_conf, bool(solved))
            st, _ = self.kernel.reflect_episode(
                st,
                [{"committed": not abstained, "error": not solved, **({"steps_to_recover": steps} if not solved else {})}],
            )

        st = self.commit_state(st)
        episode_result = {
            "state": st,
            "episode_scope_id": scope_id,
            "episode_idx": episode_idx,
            "steps": steps,
            "total_reward": total_rew,
            "external_score": external_score,
            "solved": solved,
            "destroyed": destroyed,
            "veto_count": veto_count,
            "abstained": abstained,
            "termination_reason": termination_reason,
            "summary": st.self_model.get("unified_summary", {}),
        }
        scope_result = {key: value for key, value in episode_result.items() if key != "state"}
        scope_result["state_tick"] = st.tick
        self.kernel.actions.complete_episode(scope_id, scope_result)
        return episode_result

    def _apply_counterfactual_hindsight(self, factual_traj, st=None, episode_id="ep", use_memory=True):
        """Abduce latent state from failed episode and update regret/policy/memory on safer counterfactuals."""
        if not factual_traj or len(self.world_model._episodes) < 3:
            return 0
        haz_outcomes = ("destroyed", "terminal_failure", "fatal", "hazard", "ruptured", "wrong_submission")
        fail_step = next(
            (s for s in reversed(factual_traj) if s.get("outcome_label") in haz_outcomes or float(s.get("reward", 0.0)) < -0.2),
            None,
        )
        if fail_step is None:
            return 0
        abduced = self.counterfactual.abduce(factual_traj, causal_model=self.world_model.causal)
        pre_feats = fail_step.get("pre_features") or {}
        failed_act = str(fail_step.get("action", ""))
        cands = list(fail_step.get("legal_actions") or ())
        if not cands:
            cands = list((fail_step.get("pre_obs") or {}).get("legal_actions") or ())
        if not cands:
            return 0
        x_vec = self._feats_to_vec(pre_feats)
        s_fail, _ = _action_slots(failed_act, self.n_actions)
        mem = self.kernel.mem
        tick_val = int(st.tick) if st is not None else 0
        lrn = self.kernel.learner
        applied = 0
        fail_out = str(fail_step.get("outcome_label", ""))
        is_decision_fail = fail_out == "wrong_submission"
        if is_decision_fail and extract_action_schema(failed_act)[1].get("arg"):
            return 0
        for alt_act in cands:
            if alt_act == failed_act:
                continue
            cf_pred = self.counterfactual.predict_counterfactual(
                abduced, pre_feats, alt_act, self.world_model.causal, self.world_model.hypotheses
            )
            if cf_pred.get("status") != "identifiable":
                continue
            alt_out = str(cf_pred.get("outcome", ""))
            alt_prob = float(cf_pred.get("prob", 0.0))
            if alt_out in haz_outcomes or alt_prob < 0.60:
                continue
            # Wrong terminal decision counterfactuals must not credit unrelated exploratory/irreversible ops as decision fixes.
            if is_decision_fail and alt_out != "solved":
                continue
            applied += 1
            stat_f = self._action_stats.setdefault(failed_act, [0.0, 0])
            stat_f[0] -= 0.5
            stat_f[1] += 1
            stat_a = self._action_stats.setdefault(alt_act, [0.0, 0])
            stat_a[0] += 0.35
            stat_a[1] += 1
            s_alt, _ = _action_slots(alt_act, self.n_actions)
            lrn.td_rl.update(x_vec, s_fail, -1.0, next_x=x_vec, done=True)
            lrn.td_rl.update(x_vec, s_alt, 0.85, next_x=x_vec, done=False)
            if use_memory:
                fid = f"cf:{failed_act}->{alt_act}:{len(pre_feats)}"
                if fid not in mem.records:
                    mem.record_episode(
                        episode_id=fid,
                        tick=tick_val,
                        text=f"Counterfactual hindsight: {failed_act} led to {fail_step.get('outcome_label')}; {alt_act} predicts safe {alt_out}",
                        body={"action": failed_act, "outcome": fail_step.get("outcome_label", "terminal_failure"), "state_sig": dict(pre_feats)},
                        source="counterfactual_hindsight",
                        prediction_error=0.8,
                        salience=0.85,
                    )
        self._counterfactual_updates += applied
        return applied

    def _apply_dyna_imagination(self, max_rollouts=6, horizon=3, rng_seed=29, tick=0, use_memory=True):
        """Replay uncertainty-gated imagined rollouts to RL & defensive memory without hallucinating beliefs."""
        imagined = self.world_model.imagine_rollouts(
            max_rollouts=max_rollouts,
            horizon=horizon,
            max_epistemic_std=1.0,
            rng_seed=rng_seed,
        )
        if not imagined:
            return 0
        lrn = self.kernel.learner
        mem = self.kernel.mem
        for step in imagined:
            x_t = self._feats_to_vec(step["pre_features"])
            x_nxt = self._feats_to_vec(step["post_features"])
            s1, _ = _action_slots(step["action"], self.n_actions)
            # Conservative 0.5x Dyna reward scaling protects against residual model approximation bias.
            dyna_rew = 0.5 * float(step["pred_reward"])
            lrn.td_rl.update(x_t, s1, dyna_rew, next_x=x_nxt, done=not step["safe"])
            if use_memory and not step["safe"]:
                sig_hash = hashlib.sha256(repr(sorted(step["pre_features"].items())).encode("utf-8")).hexdigest()[:8]
                fid = f"imag:haz:{step['action_schema']}:{sig_hash}"
                if fid not in mem.records:
                    mem.record_episode(
                        episode_id=fid,
                        tick=int(tick),
                        text=f"Imagined rollout unsafe hazard risk under {step['action']}",
                        body={"action": step["action"], "outcome": "destroyed", "state_sig": dict(step["pre_features"])},
                        source="dyna_imagination",
                        prediction_error=0.7,
                        salience=0.8,
                    )
        self._imagination_replay_count += len(imagined)
        return len(imagined)

    def consolidate(self) -> dict[str, Any]:
        """Consolidate world-model abstractions, SMDP options, memory sleep, and bounded Dyna imagination."""
        wm_report = self.world_model.consolidate()
        if wm_report.get("causal_edges"):
            self.kernel.rep.graph.sync_causal_edges(wm_report["causal_edges"])
        if self._trajectory_buffer:
            self._skills = self.skill_inducer.induce(self._trajectory_buffer)
        mem = self.kernel.mem
        st = self.kernel.load_or_init_state(default_drives={"curiosity": 0.45, "safety": 0.25, "energy": 0.35})
        mem_tick = max(
            int(st.tick),
            max((e.tick for e in mem.autobiography._entries), default=0),
            max((r["access_ticks"][-1] for r in mem.temporal._records.values() if r.get("access_ticks")), default=0),
        )
        self._sync_unified_procedures(tick=mem_tick)
        for edge in wm_report.get("causal_edges") or ():
            if edge.get("status") != "causal_identified":
                continue
            ate = float(edge.get("ate") or 0.0)
            cause = str(edge.get("cause", ""))
            effect = str(edge.get("effect", ""))
            if not cause or not effect or abs(ate) < 0.25:
                continue
            is_pos = effect in ("solved",) or effect.endswith("_ok")
            if not is_pos or cause in self.world_model._decision_verbs:
                continue
            fid = f"causal:{cause}:{effect}"
            if fid not in mem.records:
                mem.record_semantic(
                    fact_id=fid,
                    statement=f"{cause} effective solved causal outcome {effect} ate={ate:.2f}",
                    tick=mem_tick,
                    source="consolidation",
                    confidence=min(0.95, 0.60 + 0.30 * min(1.0, abs(ate))),
                )
        imagined_sleep = self._apply_dyna_imagination(
            max_rollouts=6,
            horizon=3,
            rng_seed=self.seed + mem_tick + 7,
            tick=mem_tick,
            use_memory=True,
        )
        if any(r.get("kind") == "episodic" for r in mem.records.values()):
            mem.consolidate_sleep(current_tick=mem_tick, batch_size=64, min_support=2)
        self._consolidated = True
        self._persist_epistemic_store()
        self.commit_state(st)
        return {
            "world_model": wm_report,
            "skill_count": len(self._skills),
            "procedure_count": len(self.kernel.rep.procedures()),
            "macro_options_count": len(self.world_model._macro_transitions),
            "imagined_sleep_steps": imagined_sleep,
            "memory_semantic_count": sum(1 for r in mem.records.values() if r.get("kind") in ("semantic", "abstraction")),
        }

    @property
    def abstractor(self):
        return self.world_model.abstractor

    @property
    def use_mdl(self):
        return bool(getattr(self.world_model, "use_mdl", True))

    @use_mdl.setter
    def use_mdl(self, value):
        self.world_model.use_mdl = bool(value)

    def snapshot(self):
        """Create transactional SQLite checkpoint."""
        return self.kernel.store.snapshot()

    def restore(self, checkpoint_id):
        """Restore SQLite state and reload state."""
        self.kernel.store.restore(checkpoint_id)
        self.load_or_init_state()

    def self_repair(self):
        """Phase 15 autopoietic invariant check and automatic repair of corrupted organism state."""
        repairs = []
        # 1. Planner hyperparameter & cache invariants
        if not math.isfinite(float(self.planner.epistemic_weight)) or float(self.planner.epistemic_weight) < 10.0:
            self.planner.epistemic_weight = 60.0
            repairs.append("planner.epistemic_weight_restored")
        if not math.isfinite(float(self.planner.shrinkage_c)) or float(self.planner.shrinkage_c) < 0.0:
            self.planner.shrinkage_c = 0.12
            repairs.append("planner.shrinkage_c_restored")
        if not math.isfinite(float(self.planner.risk_penalty)) or float(self.planner.risk_penalty) < 100.0:
            self.planner.risk_penalty = 150.0
            repairs.append("planner.risk_penalty_restored")
        if not isinstance(getattr(self.planner, "_cached_plan", []), list):
            self.planner._cached_plan = []
            self.planner._expected_next_feats = None
            repairs.append("planner.cached_plan_reset")
        if (
            not math.isfinite(float(getattr(self.planner, "_metacog_brier_sum", 0.0)))
            or not math.isfinite(float(getattr(self.planner, "_metacog_ema_error", 0.0)))
            or int(getattr(self.planner, "_metacog_n", 0)) < 0
        ):
            self.planner._metacog_n = 0
            self.planner._metacog_brier_sum = 0.0
            self.planner._metacog_conf_sum = 0.0
            self.planner._metacog_acc_sum = 0.0
            self.planner._metacog_ema_error = 0.0
            repairs.append("planner.metacog_reset")

        # 2. Homeostatic drive clamping in State
        st = self.kernel.load_or_init_state(default_drives={"curiosity": 0.45, "safety": 0.25, "energy": 0.35})
        fixed_drives = {}
        drives_dirty = False
        for dk, dv in dict(st.drives).items():
            try:
                fv = float(dv)
            except (TypeError, ValueError):
                fv = 0.35
            if not math.isfinite(fv) or fv < 0.0 or fv > 1.0:
                fv = 0.35 if not math.isfinite(fv) else min(1.0, max(0.0, fv))
                drives_dirty = True
            fixed_drives[dk] = fv
        if drives_dirty:
            st = State(
                tick=st.tick,
                drives=fixed_drives,
                goals=st.goals,
                memory_index=st.memory_index,
                self_model=st.self_model,
                rng=st.rng,
            )
            self.commit_state(st)
            repairs.append("state.drives_clamped")
        elif repairs:
            self._persist_epistemic_store()

        # 3. SQLite integrity & autobiography chain verification
        try:
            conn = getattr(self.kernel.store, "_conn", None) or getattr(self.kernel.store, "conn", None)
            lock = getattr(self.kernel.store, "_lock", None)
            if conn is None:
                sqlite_ok = False
            elif lock is not None:
                with lock:
                    qc = conn.execute("PRAGMA quick_check").fetchone()
                    sqlite_ok = bool(qc and str(qc[0]).lower() == "ok")
            else:
                qc = conn.execute("PRAGMA quick_check").fetchone()
                sqlite_ok = bool(qc and str(qc[0]).lower() == "ok")
        except Exception:
            sqlite_ok = False
        chain_res = self.kernel.mem.autobiography.verify_chain()
        chain_ok = bool(chain_res.get("valid", chain_res.get("ok", True))) if isinstance(chain_res, dict) else bool(chain_res)
        return {
            "healthy": len(repairs) == 0 and sqlite_ok and chain_ok,
            "corruptions_detected": len(repairs),
            "repairs": repairs,
            "sqlite_ok": sqlite_ok,
            "chain_ok": chain_ok,
        }

    def explain_last_decision(self):
        """Phase 24 structured causal, normative, and metacognitive audit explanation."""
        diag = self.diagnostics()
        return {
            "tick": diag["tick"],
            "metacognition": diag["metacognition"],
            "normative_blocks": list(getattr(self.planner, "_normative_audit", [])[-5:]),
            "replan_count": int(getattr(self.planner, "replan_count", 0)),
            "causal_edges_count": len(diag["causal_edges"]),
            "world_model_calibration": diag["world_model_calibration"],
            "theory_of_mind_agents": sorted((diag.get("theory_of_mind") or {}).get("agent_beliefs", {}).keys()),
        }
        return self.load_or_init_state()

    def explain_counterfactual(self, factual_trace, pre_features, alt_action):
        """Evaluate Pearl counterfactual `do(alt_action)` over `factual_trace` and learned SCM."""
        abduced = self.counterfactual.abduce(factual_trace, causal_model=self.world_model.causal)
        return {
            "abduced": abduced,
            "prediction": self.counterfactual.predict_counterfactual(
                abduced, pre_features, alt_action, self.world_model.causal, self.world_model.hypotheses
            ),
        }

    def diagnostics(self):
        """Return unified epistemic, causal, counterfactual, skill, and calibration summary."""
        st = self.kernel.load_or_init_state(default_drives={"curiosity": 0.45, "safety": 0.25, "energy": 0.35})
        return {
            "tick": st.tick,
            "drives": dict(st.drives),
            "hypotheses": self.world_model.hypotheses.summary(),
            "calibration": self.beliefs.calibration_report(),
            "world_model_calibration": self.world_model.calibration_report(),
            "hidden_belief": round(self.world_model.hidden_belief(), 4),
            "hidden_belief_entropy": round(self.world_model.hidden_state_entropy(), 4),
            "macro_options_count": len(self.world_model._macro_transitions),
            "counterfactual_updates": self._counterfactual_updates,
            "imagination_replay_count": self._imagination_replay_count,
            "domain_calibration": {
                dom: self.kernel.calibration_report(st, dom)
                for dom in sorted((st.self_model.get("calibration_domains") or {}).keys())
            },
            "reflection_policy": self.kernel._safe_reflection_policy(st),
            "metacognition": self.planner.metacognitive_report(),
            "source_trust": self.beliefs.source_trust_report(),
            "theory_of_mind": self.tom.export_state(),
            "skills": list(self._skills),
            "procedures": sorted(self.kernel.rep.procedures().keys()),
            "causal_edges": [data for _, _, data in self.world_model.causal.graph.edges(data=True)],
            "counterfactual_ready": bool(self.world_model.causal._learned_hazard_rules),
            "action_lifecycle": self.kernel.actions.lifecycle_status(),
        }
