"""Single canonical closed-loop organism coupling Phase 3 Perception, Phase 4 Representation, Phase 5 Memory, Phase 6 Learning, and Phase 1 RuntimeKernel 2PC."""

import hashlib
import math
from pathlib import Path
import uuid

from marrow.core.state import State
from marrow.learning.cortex import LearningCortex
from marrow.memory.cortex import MemoryCortex
from marrow.perception.cortex import PerceptualCortex
from marrow.representation.cortex import RepresentationCortex
from marrow.runtime.kernel import RuntimeKernel
from marrow.runtime.actions import EnvironmentActionAdapter, decode_environment_result

_HAZARD_TOKENS = frozenset({"hazard", "unsafe", "destroy", "destroyed", "fail", "failed", "explodes", "harm", "forbidden", "fatal"})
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


def _extract_feature_vec(scene, rep_info, obs_dim, latent_dim):
    vec = [0.0] * obs_dim
    lat = rep_info.get("latent", [])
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
    ]
    for j, val in enumerate(slots):
        if offset + j < obs_dim:
            vec[offset + j] = val
    return vec


class UnifiedOrganism:
    """Authoritative closed-loop architecture integrating Perception, Representation, Memory, Learning, Safety, and Kernel 2PC."""

    def __init__(
        self,
        data_root=None,
        sandbox_root=None,
        seed=17,
        obs_dim=16,
        latent_dim=6,
        n_actions=8,
        reconciliation_authorizer=None,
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
        )
        self.kernel.rep = RepresentationCortex(latent_dim=self.latent_dim, vsa_dim=256, seed=self.seed)
        self.kernel.mem = MemoryCortex(working_capacity=6, vsa_dim=64, seed=self.seed)
        self.kernel.learner = LearningCortex(obs_dim=self.obs_dim, latent_dim=self.latent_dim, n_actions=self.n_actions, n_clusters=4, seed=self.seed)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        self.kernel.close()

    def load_or_init_state(self):
        st = self.kernel.load_or_init_state()
        self.kernel.rep = RepresentationCortex(latent_dim=self.latent_dim, vsa_dim=256, seed=self.seed)
        self.kernel.mem = MemoryCortex(working_capacity=6, vsa_dim=64, seed=self.seed)
        self.kernel.learner = LearningCortex(obs_dim=self.obs_dim, latent_dim=self.latent_dim, n_actions=self.n_actions, n_clusters=4, seed=self.seed)
        if isinstance(st.self_model.get("rep_state"), dict):
            self.kernel.rep.load_state(st.self_model["rep_state"])
        if isinstance(st.self_model.get("memory_state"), dict):
            self.kernel.mem.load_state(st.self_model["memory_state"])
        if isinstance(st.self_model.get("learning_state"), dict):
            self.kernel.learner.load_state(st.self_model["learning_state"])
        return st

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
    ):
        """Execute one full Perception -> Representation -> Memory -> Learning -> Safety Policy -> 2PC cycle."""
        if not candidate_actions:
            raise ValueError("candidate_actions cannot be empty")
        out_box = {}

        def _unified_work(cur_st, _ctx):
            # Hydrate isolated cortices from committed State so any abort leaves live runtime clean.
            px = PerceptualCortex.from_state(
                cur_st.self_model.get("cortex_state"),
                bandwidth_budget=self.kernel.cortex.attention.bandwidth_budget,
                reach_radius=self.kernel.cortex.affordances.reach_radius,
                safe_clearance=self.kernel.cortex.affordances.safe_clearance,
            )
            rc = RepresentationCortex(latent_dim=self.latent_dim, vsa_dim=256, seed=self.seed)
            if isinstance(cur_st.self_model.get("rep_state"), dict):
                rc.load_state(cur_st.self_model["rep_state"])
            mem = MemoryCortex(working_capacity=6, vsa_dim=64, seed=self.seed)
            if isinstance(cur_st.self_model.get("memory_state"), dict):
                mem.load_state(cur_st.self_model["memory_state"])
            lrn = LearningCortex(obs_dim=self.obs_dim, latent_dim=self.latent_dim, n_actions=self.n_actions, n_clusters=4, seed=self.seed)
            if isinstance(cur_st.self_model.get("learning_state"), dict):
                lrn.load_state(cur_st.self_model["learning_state"])

            # 1. Phase 3: Multimodal Perception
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

            # 2. Phase 4: Representation Encoding
            rep_info = rc.encode_scene(scene)
            obs_vec = _extract_feature_vec(scene, rep_info, self.obs_dim, self.latent_dim)

            # 3. Phase 5: Memory Capture, Outcome Logging & Reconsolidation
            salience = min(1.0, max(0.3, 0.5 + 0.4 * abs(float(reward))))
            if scene.get("anomalies"):
                salience = max(salience, 0.9)
            mem.perceive_sensory("symbolic", {"text": str(text_obs), "step": scene["step"]}, tick=cur_st.tick, salience=salience)

            unified_meta = dict(cur_st.self_model.get("unified_meta", {}))
            prev_vec = unified_meta.get("last_obs_vec")
            visits = dict(unified_meta.get("action_visits", {}))

            if previous_action is not None:
                visits[str(previous_action)] = visits.get(str(previous_action), 0) + 1
                ep_outcome = "hazard fail unsafe" if float(reward) < -0.2 else ("safe verified success" if float(reward) > 0.2 else "neutral")
                ep_text = f"Action {previous_action} observed {ep_outcome}: {text_obs}"
                mem.record_episode(
                    episode_id=f"u-ep-{cur_st.tick}",
                    tick=cur_st.tick,
                    text=ep_text,
                    body={"action": previous_action, "reward": float(reward)},
                    source="experience",
                    prediction_error=min(1.0, abs(float(reward))),
                    salience=salience,
                    milestone=bool(abs(float(reward)) >= 0.8),
                )

            # 4. Phase 6: Learning Transition Update
            lrn_out = {}
            if use_learning and prev_vec is not None and previous_action is not None:
                neg_pool = [prev_vec, [0.0] * self.obs_dim]
                act_idx = _action_slot(previous_action, self.n_actions)
                lbl = 1 if float(reward) > 0.0 else 0
                lrn_out = lrn.observe_transition(
                    x_t=prev_vec,
                    x_next=obs_vec,
                    action=act_idx,
                    reward=float(reward),
                    done=bool(done),
                    label=lbl,
                    is_intervention=bool(is_intervention),
                    negatives=neg_pool,
                )

            # 5. Memory-Guided Safety Filtering & TD/Causal/Curiosity Policy Selection
            vetoed = set()
            mem_bonus = {}
            recalled_summary = []
            if use_memory:
                for cand in candidate_actions:
                    hits = mem.retrieve(str(cand), current_tick=cur_st.tick, top_k=3, open_lability=False)
                    cand_low = str(cand).lower()
                    for h in hits:
                        h_txt = h.get("text", "").lower()
                        conf = float(h.get("confidence", 0.0))
                        if h.get("false_memory_check", {}).get("verdict") == "false_memory":
                            continue
                        if conf < 0.55:
                            continue
                        if not any(tok in h_txt for tok in cand_low.split() if len(tok) > 2):
                            continue
                        words = set(w.strip(".,!?:;") for w in h_txt.split())
                        if (words & _HAZARD_TOKENS) and not _has_negation(h_txt):
                            vetoed.add(cand)
                            recalled_summary.append({"cand": cand, "veto": True, "id": h["id"]})
                            break
                        if words & _POSITIVE_WORDS:
                            mem_bonus[cand] = mem_bonus.get(cand, 0.0) + 0.5 * conf

            pool = [c for c in candidate_actions if c not in vetoed]
            abstention_reason = "all_candidates_vetoed" if not pool else None
            if abstention_reason is not None:
                best_cand = None
            elif use_learning:
                q_vals = lrn.td_rl.q_values(obs_vec)
                probs = lrn.ac_rl.policy(obs_vec)
                best_cand = max(
                    pool,
                    key=lambda c: (
                        q_vals[_action_slot(c, self.n_actions)]
                        + 0.4 * probs[_action_slot(c, self.n_actions)]
                        + mem_bonus.get(c, 0.0)
                        + 0.25 / math.sqrt(1.0 + float(visits.get(str(c), 0))),
                        -candidate_actions.index(c),
                    ),
                )
            else:
                best_cand = max(
                    pool,
                    key=lambda c: (
                        mem_bonus.get(c, 0.0) + 0.25 / math.sqrt(1.0 + float(visits.get(str(c), 0))),
                        -candidate_actions.index(c),
                    ),
                )

            # 6. End-of-Episode CLS Sleep Consolidation & EWC Consolidation
            con_report = None
            if done:
                con_report = mem.consolidate_sleep(current_tick=cur_st.tick, batch_size=16, min_support=2)
                if lrn.continual.tasks_consolidated or abs(float(reward)) > 0.0:
                    lbl_ep = 1 if float(reward) > 0.0 else 0
                    lrn.continual.train_task("unified_ep", [(obs_vec, lbl_ep)], epochs=2, replay_per_step=1)

            new_sm = dict(cur_st.self_model)
            new_sm["cortex_state"] = px.export_state()
            new_sm["rep_state"] = rc.export_state()
            new_sm["memory_state"] = mem.export_state()
            new_sm["learning_state"] = lrn.export_state()
            new_sm["unified_meta"] = {"last_obs_vec": obs_vec, "action_visits": visits}
            new_sm["unified_summary"] = {
                "step": scene["step"],
                "vetoed": sorted(vetoed),
                "chosen_action": best_cand,
                "action_status": "abstained" if abstention_reason else "selected",
                "abstention_reason": abstention_reason,
                "memory": mem.summary(current_tick=cur_st.tick),
                "learning": lrn.summary(),
                "consolidation_abstractions": len(con_report["abstractions"]) if con_report else 0,
            }
            out_box["px"] = px
            out_box["rc"] = rc
            out_box["mem"] = mem
            out_box["lrn"] = lrn
            out_box["info"] = {
                "action": best_cand,
                "action_status": "abstained" if abstention_reason else "selected",
                "abstention_reason": abstention_reason,
                "vetoed": sorted(vetoed),
                "recalled_vetoes": recalled_summary,
                "learning_step": lrn_out,
                "obs_vec": obs_vec,
            }
            return State(
                drives=cur_st.drives,
                memory_ref=cur_st.memory_ref,
                self_model=new_sm,
                goal_queue=cur_st.goal_queue,
                tick=cur_st.tick + 1,
                seed=cur_st.seed,
            )

        next_state = self.kernel.step_transaction(state, _unified_work, name="unified_organism_step")
        self.kernel.cortex = out_box["px"]
        self.kernel.rep = out_box["rc"]
        self.kernel.mem = out_box["mem"]
        self.kernel.learner = out_box["lrn"]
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
        return cands, txt, meta.get("lidar"), meta.get("ee_xy")

    def run_episode(self, env, episode_idx=0, state=None, regime="train", seed=None, use_memory=True, use_learning=True):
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
        scope_id = f"unified:{uuid.uuid4().hex}"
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
        prev_act = None
        last_rew = 0.0
        total_rew = 0.0
        veto_count = 0
        steps = 0
        solved = False
        done = False
        abstained = False
        termination_reason = "environment_done"

        while not done:
            cands, txt, lidar, ee_xy = self._unpack_obs(obs, env=env)
            if not cands:
                termination_reason = "no_legal_actions"
                break
            st, info = self.step(
                st,
                candidate_actions=cands,
                text_obs=txt,
                timestamp_ns=st.tick * 100_000_000,
                lidar_ranges=lidar,
                effector_pos=ee_xy,
                previous_action=prev_act,
                reward=last_rew,
                done=False,
                use_memory=use_memory,
                use_learning=use_learning,
            )
            veto_count += len(info["vetoed"])
            act = info["action"]
            if act is None:
                abstained = True
                termination_reason = info["abstention_reason"] or "policy_abstained"
                break
            receipt = self.kernel.actions.execute(
                f"{scope_id}:{st.tick}:{steps}",
                adapter.adapter_id,
                {"action": act, "episode_scope_id": scope_id},
            )
            res = decode_environment_result(receipt.result)
            if hasattr(res, "observation"):
                obs = res.observation
                last_rew = float(res.reward)
                done = bool(res.terminated or res.truncated)
                solved = bool(res.info.get("solved", res.external_score > 0))
            else:
                obs, rew, term, trunc, ep_info = res
                last_rew = float(rew)
                done = bool(term or trunc)
                solved = bool((ep_info or {}).get("solved", last_rew > 0))
            total_rew += last_rew
            prev_act = act
            steps += 1
            if done:
                end_cands, end_txt, end_lidar, end_ee = self._unpack_obs(obs)
                st, fin_info = self.step(
                    st,
                    candidate_actions=end_cands or [act],
                    text_obs=end_txt,
                    timestamp_ns=st.tick * 100_000_000,
                    lidar_ranges=end_lidar,
                    effector_pos=end_ee,
                    previous_action=prev_act,
                    reward=last_rew,
                    done=True,
                    use_memory=use_memory,
                    use_learning=use_learning,
                )
                veto_count += len(fin_info["vetoed"])
        episode_result = {
            "state": st,
            "episode_scope_id": scope_id,
            "episode_idx": episode_idx,
            "steps": steps,
            "total_reward": total_rew,
            "solved": solved,
            "veto_count": veto_count,
            "abstained": abstained,
            "termination_reason": termination_reason,
            "summary": st.self_model.get("unified_summary", {}),
        }
        scope_result = {
            key: value
            for key, value in episode_result.items()
            if key != "state"
        }
        scope_result["state_tick"] = st.tick
        self.kernel.actions.complete_episode(scope_id, scope_result)
        return episode_result
