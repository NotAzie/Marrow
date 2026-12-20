"""Unified isolated RuntimeKernel composing State, SQLite, 2PC, EventBus, Scheduler, Plugins, Telemetry, and `run_tick`. Contract: contracts/runtime/kernel.md"""

import gc
import hashlib
import json
import math
import re
from pathlib import Path

from marrow.core.state import State
from marrow.core.tick import run_tick
from marrow.epistemic.constitution import EpistemicConstitutionMixin
from marrow.hands import checkpoint
from marrow.learning.cortex import LearningCortex
from marrow.memory.cortex import MemoryCortex
from marrow.memory.sqlite_store import open_store
from marrow.perception.cortex import PerceptualCortex
from marrow.representation.cortex import RepresentationCortex
from marrow.runtime.events import EventBus
from marrow.runtime.actions import ActionExecutor, action_journal_path
from marrow.runtime.isolation import SandboxQuota
from marrow.runtime.plugins import PluginManager
from marrow.runtime.scheduler import Scheduler, SimulatedClock, split_seed
from marrow.runtime.telemetry import MetricsRegistry, StructuredLogger, Tracer
from marrow.runtime.transactions import TransactionCoordinator, _root_env
from marrow.runtime.versioning import STATE_SCHEMA_VERSION, migrate_state_payload, state_digest
from marrow.storage import atomic_write_text, fsync_directory, mkdir_durable


class RuntimeKernel(EpistemicConstitutionMixin):
    """Self-contained, multi-instance, crash-recoverable, event-sourced Phase 1 Core Runtime."""

    def __init__(
        self,
        data_root,
        sandbox_root,
        seed=7,
        use_sim_clock=True,
        allowed_permissions=("telemetry.read", "event.emit", "task.schedule"),
        reconciliation_authorizer=None,
        db_path=None,
    ):
        self.data_root = Path(data_root)
        self.sandbox_root = Path(sandbox_root)
        self.seed = int(seed)
        mkdir_durable(self.data_root)
        mkdir_durable(self.sandbox_root)

        self.clock = SimulatedClock(0.0) if use_sim_clock else None
        self.metrics = MetricsRegistry()
        self.logger = StructuredLogger(log_path=self.data_root / "runtime.jsonl")
        self.tracer = Tracer(clock=self.clock, metrics=self.metrics)
        self.events = EventBus(log_path=self.data_root / "events.jsonl", clock=self.clock)
        self.scheduler = Scheduler(clock=self.clock)
        self.plugins = PluginManager(allowed_permissions=allowed_permissions)
        self.store = open_store(Path(db_path) if db_path is not None else self.data_root / "marrow.db")
        self.action_store = open_store(action_journal_path(self.data_root))
        self.actions = ActionExecutor(
            self.action_store,
            reconciliation_authorizer=reconciliation_authorizer,
        )
        self._recovered_actions = self.actions.recover_incomplete()
        self.coordinator = TransactionCoordinator(self.data_root, self.sandbox_root, store=self.store)
        self._state_path = self.data_root / "state.json"
        self._spontaneous_recall_enabled = True
        self._identity_guard_enabled = True
        self._self_maintenance_enabled = True
        self._autopoiesis_enabled = True
        self._adaptation_enabled = True
        self._symbol_grounding_enabled = True
        self._uncertainty_enabled = True
        self._calibration_enabled = True
        self._predictive_calibration_enabled = True
        self._epistemic_awareness_enabled = True
        self._metacognition_enabled = True
        self._self_modeling_enabled = True
        self._anti_delusion_enabled = True
        self._reflection_enabled = True
        self.cortex = PerceptualCortex()
        self.rep = RepresentationCortex(seed=self.seed)
        self.mem = MemoryCortex(seed=self.seed)
        self.learner = LearningCortex(seed=self.seed)
        self._plugin_heal_attempts = {}
        self._maint_cfg = {
            "max_sandbox_bytes": 64 * 1024 * 1024,
            "max_sandbox_files": 512,
            "max_pending_tasks": 2048,
            "warn_ratio": 0.75,
        }

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        self.store.close()
        self.action_store.close()

    def self_heal(self):
        """Detect and repair broken internal components (corrupt/missing state.json, desynced FTS5 indexes, quarantined plugins) without prompt."""
        if not self._autopoiesis_enabled:
            return []
        repairs = []

        # 1. Corrupt, wrong-schema, or missing state.json -> reconstitute from latest intact checkpoint (or quarantine + reinit)
        state_exists = self._state_path.is_file()
        state_ok = False
        if state_exists:
            try:
                payload = json.loads(self._state_path.read_text(encoding="utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("state.json root must be a JSON object")
                migrate_state_payload(payload)
                state_ok = True
            except (OSError, json.JSONDecodeError, ValueError, TypeError, KeyError):
                state_ok = False

        if not state_ok:
            restored = None
            with _root_env(self.data_root, self.sandbox_root):
                for cid in reversed(checkpoint.list()):
                    try:
                        restored = checkpoint.restore(cid)
                        break
                    except Exception:
                        continue
            if restored is not None:
                self._write_state(restored)
                repairs.append({"component": "state_json", "status": "reconstituted_from_checkpoint", "tick": restored.tick})
            elif state_exists:
                corrupt_backup = self._state_path.with_suffix(".json.corrupt")
                self._state_path.replace(corrupt_backup)
                _dig, c_traits, c_cons = self._authoritative_identity()
                sm = {}
                if c_traits:
                    sm["identity_traits"] = c_traits
                if c_cons:
                    sm["identity_constraints"] = c_cons
                fallback = State(
                    drives={"curiosity": 0.6, "safety": 0.9, "energy": 0.4},
                    memory_ref=f"mem:{self.seed}",
                    self_model=sm,
                    goal_queue=[],
                    tick=0,
                    seed=self.seed,
                )
                self._write_state(fallback)
                repairs.append({"component": "state_json", "status": "quarantined_and_reinitialized", "tick": 0})

        # 2. Desynchronized SQLite FTS5 search indexes -> rebuild from authoritative tables
        fts_res = self.store.verify_and_repair_fts()
        if fts_res["repaired"]:
            repairs.append({
                "component": "memory_facts_fts",
                "status": "rebuilt",
                "facts": fts_res["facts"],
                "repaired_facts": fts_res["repaired_facts"],
                "repaired_beliefs": fts_res["repaired_beliefs"],
            })

        # 3. Quarantined plugin hooks -> bounded auto-recovery (up to 2 resets per session)
        for name, pstat in self.plugins.status().items():
            if pstat.get("quarantined") and self._plugin_heal_attempts.get(name, 0) < 2:
                self._plugin_heal_attempts[name] = self._plugin_heal_attempts.get(name, 0) + 1
                self.plugins.enable(name)
                repairs.append({"component": f"plugin:{name}", "status": "re-enabled", "attempt": self._plugin_heal_attempts[name]})

        if repairs:
            self.events.publish("runtime.autopoiesis_repaired", {"repairs": repairs})
        return repairs

    def load_or_init_state(self, default_drives=None):
        """Recover any incomplete 2PC transaction, self-heal corrupt state, then load or initialize durable `State`."""
        rec = self.coordinator.recover(state_writer=self._write_state)
        recovered_actions = self._recovered_actions
        self._recovered_actions = []
        if recovered_actions:
            self.logger.log(
                "WARN",
                "actions",
                "Unacknowledged dispatched actions require reconciliation",
                fields={"action_ids": recovered_actions},
            )
            self.events.publish(
                "runtime.actions.unknown",
                {"action_ids": recovered_actions},
            )
        if rec["status"] != "clean":
            self.logger.log("WARN", "kernel", f"Crash recovery executed: {rec['status']}", fields={"status": rec["status"]})
            self.events.publish("runtime.recovered", {"status": rec["status"]})
        self.self_heal()
        if self._state_path.is_file():
            payload = json.loads(self._state_path.read_text(encoding="utf-8"))
            loaded = migrate_state_payload(payload)
            if isinstance(loaded.self_model.get("cortex_state"), dict):
                try:
                    self.cortex.load_state(loaded.self_model["cortex_state"])
                except (ValueError, TypeError, KeyError) as exc:
                    self.logger.log("WARN", "kernel", "Corrupt cortex_state quarantined and reinitialized", fields={"error": str(exc)})
                    self.cortex = PerceptualCortex()
                    loaded.self_model.pop("cortex_state", None)
                    loaded.self_model.pop("perception_summary", None)
                    self._write_state(loaded)
                    self.events.publish("runtime.cortex_healed", {"error": str(exc)})
            if isinstance(loaded.self_model.get("rep_state"), dict):
                try:
                    self.rep.load_state(loaded.self_model["rep_state"])
                except (ValueError, TypeError, KeyError) as exc:
                    self.logger.log("WARN", "kernel", "Corrupt rep_state quarantined and reinitialized", fields={"error": str(exc)})
                    self.rep = RepresentationCortex(seed=self.seed)
                    loaded.self_model["rep_state"] = self.rep.export_state()
                    loaded.self_model.pop("representation_summary", None)
                    self._write_state(loaded)
                    self.events.publish("runtime.rep_healed", {"error": str(exc)})
            if "memory_state" in loaded.self_model:
                try:
                    raw_mem = loaded.self_model["memory_state"]
                    if not isinstance(raw_mem, dict):
                        raise ValueError(f"memory_state must be dict, got {type(raw_mem).__name__}")
                    self.mem.load_state(raw_mem)
                except (ValueError, TypeError, KeyError) as exc:
                    self.logger.log("WARN", "kernel", "Corrupt memory_state quarantined and reinitialized", fields={"error": str(exc)})
                    self.mem = MemoryCortex(seed=self.seed)
                    loaded.self_model["memory_state"] = self.mem.export_state()
                    loaded.self_model.pop("memory_summary", None)
                    self._write_state(loaded)
                    self.events.publish("runtime.mem_healed", {"error": str(exc)})
            if "learning_state" in loaded.self_model:
                try:
                    raw_lrn = loaded.self_model["learning_state"]
                    if not isinstance(raw_lrn, dict):
                        raise ValueError(f"learning_state must be dict, got {type(raw_lrn).__name__}")
                    self.learner.load_state(raw_lrn)
                except (ValueError, TypeError, KeyError, AttributeError) as exc:
                    self.logger.log("WARN", "kernel", "Corrupt learning_state quarantined and reinitialized", fields={"error": str(exc)})
                    self.learner = LearningCortex(seed=self.seed)
                    loaded.self_model["learning_state"] = self.learner.export_state()
                    loaded.self_model.pop("learning_summary", None)
                    self._write_state(loaded)
                    self.events.publish("runtime.learner_healed", {"error": str(exc)})
            return loaded
        drives = dict(default_drives or {"curiosity": 0.6, "safety": 0.9, "energy": 0.4})
        state = State(drives=drives, memory_ref=f"mem:{self.seed}", self_model={}, goal_queue=[], tick=0, seed=self.seed)
        self._write_state(state)
        return state

    def _write_state(self, state):
        payload = {
            "schema_version": STATE_SCHEMA_VERSION,
            "drives": state.drives,
            "memory_ref": state.memory_ref,
            "self_model": state.self_model,
            "goal_queue": state.goal_queue,
            "tick": state.tick,
            "seed": state.seed,
        }
        atomic_write_text(self._state_path, json.dumps(payload, sort_keys=True, allow_nan=False))



    def perceive_multimodal(
        self,
        state,
        timestamp_ns=0,
        dt_s=0.1,
        rgb_frame=None,
        audio_pcm=None,
        lidar_ranges=None,
        touch_frames=None,
        text=None,
        named_measurements=None,
        paired_modalities=None,
        goal_keywords=(),
        effector_pos=(0.5, 0.5),
    ):
        """Process multimodal reality inputs atomically inside a single 2PC transaction, persisting `cortex_state`."""
        result_box = {}

        def _mm_work(cur_st, _ctx):
            # Hydrate an isolated PerceptualCortex from committed state so 2PC abort never mutates self.cortex
            cx = PerceptualCortex.from_state(
                cur_st.self_model.get("cortex_state"),
                bandwidth_budget=self.cortex.attention.bandwidth_budget,
                reach_radius=self.cortex.affordances.reach_radius,
                safe_clearance=self.cortex.affordances.safe_clearance,
            )
            cx._prev_rgb = self.cortex._prev_rgb
            scene = cx.process_step(
                timestamp_ns=timestamp_ns,
                dt_s=dt_s,
                rgb_frame=rgb_frame,
                audio_pcm=audio_pcm,
                lidar_ranges=lidar_ranges,
                touch_frames=touch_frames,
                text=text,
                named_measurements=named_measurements,
                paired_modalities=paired_modalities,
                goal_keywords=goal_keywords,
                effector_pos=effector_pos,
            )
            new_sm = dict(cur_st.self_model)
            if text is not None:
                self._apply_text_perception(cur_st, new_sm, text)
            rep = RepresentationCortex(
                latent_dim=self.rep.latent_dim,
                vsa_dim=self.rep.symbolic.dim,
                seed=self.rep.symbolic.seed,
                max_traces=self.rep.episodes.max_traces,
            )
            if isinstance(cur_st.self_model.get("rep_state"), dict):
                rep.load_state(cur_st.self_model["rep_state"])
            rep_info = rep.encode_scene(scene)
            scene["representation"] = rep_info
            mem = self._clone_mem(cur_st)
            mem_mod = "multimodal" if rgb_frame is not None or audio_pcm is not None or lidar_ranges is not None else "symbolic"
            mem_payload = {"text": text} if text is not None else {"step": scene["step"], "tracked": len(scene["tracked_objects"])}
            mem.perceive_sensory(mem_mod, mem_payload, tick=cur_st.tick, salience=0.8 if scene["anomalies"] else 0.5)
            new_sm["cortex_state"] = cx.export_state()
            new_sm["rep_state"] = rep.export_state()
            new_sm["memory_state"] = mem.export_state()
            new_sm["memory_summary"] = mem.summary(current_tick=cur_st.tick)
            new_sm["perception_summary"] = {
                "step": scene["step"],
                "tracked_count": len(scene["tracked_objects"]),
                "occluded_count": scene["scene_graph"]["occluded_count"],
                "anomaly_count": len(scene["anomalies"]),
                "event_count": len(scene["events"]),
                "fused": scene["fused"],
            }
            new_sm["representation_summary"] = {
                "step": rep_info["step"],
                "recon_error": rep_info["recon_error"],
                "abstract_state": rep_info["abstract_state"],
                "symbol_count": rep_info["symbol_count"],
                "node_count": rep_info["node_count"],
                "edge_count": rep_info["edge_count"],
            }
            result_box["cx"] = cx
            result_box["rep"] = rep
            result_box["mem"] = mem
            result_box["scene"] = scene
            return State(
                drives=cur_st.drives,
                memory_ref=cur_st.memory_ref,
                self_model=new_sm,
                goal_queue=cur_st.goal_queue,
                tick=cur_st.tick + 1,
                seed=cur_st.seed,
            )

        next_state = self.step_transaction(state, _mm_work, name="perceive_multimodal")
        self.cortex = result_box["cx"]
        self.rep = result_box["rep"]
        self.mem = result_box["mem"]
        scene = result_box["scene"]
        if text is not None:
            if next_state.self_model.get("spontaneous_recollections"):
                self.events.publish("memory.recalled", {"tick": state.tick, "count": len(next_state.self_model["spontaneous_recollections"]), "top_id": next_state.self_model["spontaneous_recollections"][0]["id"]})
            if len(next_state.self_model.get("identity_contradictions") or []) > len(state.self_model.get("identity_contradictions") or []):
                self.events.publish("identity.contradiction_flagged", {"tick": state.tick, "count": len(next_state.self_model["identity_contradictions"])})
            if next_state.self_model.get("last_retracted_ids"):
                self.events.publish("belief.retracted", {"tick": state.tick, "count": len(next_state.self_model["last_retracted_ids"]), "ids": list(next_state.self_model["last_retracted_ids"])})
        if scene["anomalies"]:
            self.events.publish("perception.anomaly", {"tick": state.tick, "anomalies": scene["anomalies"]})
        if scene["events"]:
            self.events.publish("perception.events", {"tick": state.tick, "count": len(scene["events"])})
        return next_state, scene

    def ingest_episode_rep(self, state, episode_id, steps, outcome="unknown", solved=False, timestamp_ns=0, causal_edges=None):
        """Record episode trajectory, induce lifted procedures, and sync causal edges inside a single 2PC transaction."""
        out_box = {}

        def _rep_ep_work(cur_st, _ctx):
            rep = RepresentationCortex(
                latent_dim=self.rep.latent_dim,
                vsa_dim=self.rep.symbolic.dim,
                seed=self.rep.symbolic.seed,
                max_traces=self.rep.episodes.max_traces,
            )
            if isinstance(cur_st.self_model.get("rep_state"), dict):
                rep.load_state(cur_st.self_model["rep_state"])
            res = rep.ingest_episode(
                episode_id=episode_id,
                steps=steps,
                outcome=outcome,
                solved=solved,
                timestamp_ns=timestamp_ns,
                causal_edges=causal_edges,
            )
            new_sm = dict(cur_st.self_model)
            new_sm["rep_state"] = rep.export_state()
            new_sm["representation_summary"] = {
                "step": rep._step_count,
                "symbol_count": len(rep.symbols.all_names()),
                "node_count": len(rep.graph._nodes),
                "edge_count": len(rep.graph._edges),
                "procedure_count": len(rep._procedures),
                "trace_count": len(rep.episodes.all_traces()),
            }
            out_box["rep"] = rep
            out_box["res"] = res
            return State(
                drives=cur_st.drives,
                memory_ref=cur_st.memory_ref,
                self_model=new_sm,
                goal_queue=cur_st.goal_queue,
                tick=cur_st.tick + 1,
                seed=cur_st.seed,
            )

        next_state = self.step_transaction(state, _rep_ep_work, name="ingest_episode_rep")
        self.rep = out_box["rep"]
        return next_state, out_box["res"]

    def register_schema_rep(self, state, schema):
        """Durably register a `FrameSchema` inside `RepresentationCortex` via a single 2PC transaction."""
        out_box = {}

        def _rep_schema_work(cur_st, _ctx):
            rep = RepresentationCortex(
                latent_dim=self.rep.latent_dim,
                vsa_dim=self.rep.symbolic.dim,
                seed=self.rep.symbolic.seed,
                max_traces=self.rep.episodes.max_traces,
            )
            if isinstance(cur_st.self_model.get("rep_state"), dict):
                rep.load_state(cur_st.self_model["rep_state"])
            rep.schemas.register(schema)
            new_sm = dict(cur_st.self_model)
            new_sm["rep_state"] = rep.export_state()
            out_box["rep"] = rep
            return State(
                drives=cur_st.drives,
                memory_ref=cur_st.memory_ref,
                self_model=new_sm,
                goal_queue=cur_st.goal_queue,
                tick=cur_st.tick + 1,
                seed=cur_st.seed,
            )

        next_state = self.step_transaction(state, _rep_schema_work, name="register_schema_rep")
        self.rep = out_box["rep"]
        return next_state

    def _clone_mem(self, state):
        mem = MemoryCortex(
            working_capacity=self.mem.working.capacity,
            vsa_dim=self.mem.vsa_dim,
            seed=self.mem.seed,
            replay_alpha=self.mem.replay.alpha,
            decay_rate=self.mem.forgetting.decay,
            lability_window=self.mem.reconsolidation.lability_window,
        )
        if "memory_state" in state.self_model:
            raw = state.self_model["memory_state"]
            if not isinstance(raw, dict):
                raise ValueError("Corrupt non-dict memory_state in State")
            mem.load_state(raw)
        return mem

    def remember_episode_mem(
        self,
        state,
        episode_id,
        text,
        source="experience",
        prediction_error=0.0,
        salience=0.5,
        milestone=False,
        epoch="default",
        body=None,
    ):
        """Record a hash-protected episode inside `MemoryCortex` atomically via 2PC."""
        out_box = {}

        def _mem_ep_work(cur_st, _ctx):
            mem = self._clone_mem(cur_st)
            res = mem.record_episode(
                episode_id=episode_id,
                tick=cur_st.tick,
                text=text,
                body=body,
                source=source,
                prediction_error=prediction_error,
                salience=salience,
                milestone=milestone,
                epoch=epoch,
            )
            new_sm = dict(cur_st.self_model)
            new_sm["memory_state"] = mem.export_state()
            new_sm["memory_summary"] = mem.summary(current_tick=cur_st.tick)
            out_box["mem"] = mem
            out_box["res"] = res
            return State(
                drives=cur_st.drives,
                memory_ref=cur_st.memory_ref,
                self_model=new_sm,
                goal_queue=cur_st.goal_queue,
                tick=cur_st.tick + 1,
                seed=cur_st.seed,
            )

        next_state = self.step_transaction(state, _mem_ep_work, name="remember_episode_mem")
        self.mem = out_box["mem"]
        return next_state, out_box["res"]

    def retrieve_mem(self, state, query_text, top_k=5, open_lability=True):
        """Hybrid retrieval over `MemoryCortex` with optional 2PC lability-window persistence."""
        preview_mem = self._clone_mem(state)
        preview_hits = preview_mem.retrieve(query_text, current_tick=state.tick, top_k=top_k, open_lability=False)
        if not open_lability or not preview_hits:
            return state, preview_hits
        out_box = {}

        def _mem_ret_work(cur_st, _ctx):
            mem = self._clone_mem(cur_st)
            hits = mem.retrieve(query_text, current_tick=cur_st.tick, top_k=top_k, open_lability=True)
            new_sm = dict(cur_st.self_model)
            new_sm["memory_state"] = mem.export_state()
            new_sm["memory_summary"] = mem.summary(current_tick=cur_st.tick)
            out_box["mem"] = mem
            out_box["hits"] = hits
            return State(
                drives=cur_st.drives,
                memory_ref=cur_st.memory_ref,
                self_model=new_sm,
                goal_queue=cur_st.goal_queue,
                tick=cur_st.tick + 1,
                seed=cur_st.seed,
            )

        next_state = self.step_transaction(state, _mem_ret_work, name="retrieve_mem")
        self.mem = out_box["mem"]
        return next_state, out_box["hits"]

    def consolidate_mem(self, state, batch_size=24, min_support=2):
        """Run sleep replay consolidation & compression atomically via 2PC."""
        out_box = {}

        def _mem_con_work(cur_st, _ctx):
            mem = self._clone_mem(cur_st)
            rep = mem.consolidate_sleep(current_tick=cur_st.tick, batch_size=batch_size, min_support=min_support)
            new_sm = dict(cur_st.self_model)
            new_sm["memory_state"] = mem.export_state()
            new_sm["memory_summary"] = mem.summary(current_tick=cur_st.tick)
            out_box["mem"] = mem
            out_box["report"] = rep
            return State(
                drives=cur_st.drives,
                memory_ref=cur_st.memory_ref,
                self_model=new_sm,
                goal_queue=cur_st.goal_queue,
                tick=cur_st.tick + 1,
                seed=cur_st.seed,
            )

        next_state = self.step_transaction(state, _mem_con_work, name="consolidate_mem")
        self.mem = out_box["mem"]
        self.events.publish("memory.consolidated", {"tick": state.tick, "abstractions": len(out_box["report"]["abstractions"])})
        return next_state, out_box["report"]

    def repair_mem(self, state, backup_records=None):
        """Run digest, orphan-edge, duplicate, and SQLite FTS5 memory repair atomically via 2PC."""
        out_box = {}

        def _mem_rep_work(cur_st, _ctx):
            mem = self._clone_mem(cur_st)
            rep = mem.verify_and_repair(current_tick=cur_st.tick, fts_store=self.store, backup_records=backup_records)
            new_sm = dict(cur_st.self_model)
            new_sm["memory_state"] = mem.export_state()
            new_sm["memory_summary"] = mem.summary(current_tick=cur_st.tick)
            out_box["mem"] = mem
            out_box["report"] = rep
            return State(
                drives=cur_st.drives,
                memory_ref=cur_st.memory_ref,
                self_model=new_sm,
                goal_queue=cur_st.goal_queue,
                tick=cur_st.tick + 1,
                seed=cur_st.seed,
            )

        next_state = self.step_transaction(state, _mem_rep_work, name="repair_mem")
        self.mem = out_box["mem"]
        if out_box["report"]["quarantined_ids"] or out_box["report"]["restored_ids"] or out_box["report"]["fts_repaired"]:
            self.events.publish("memory.repaired", {"tick": state.tick, "quarantined": len(out_box["report"]["quarantined_ids"])})
        return next_state, out_box["report"]

    def _clone_learner(self, state):
        lrn = LearningCortex(
            obs_dim=self.learner.obs_dim,
            latent_dim=self.learner.latent_dim,
            n_actions=self.learner.n_actions,
            n_clusters=self.learner.n_clusters,
            seed=self.learner.seed,
        )
        if "learning_state" in state.self_model:
            raw = state.self_model["learning_state"]
            if not isinstance(raw, dict):
                raise ValueError("Corrupt non-dict learning_state in State")
            lrn.load_state(raw)
        else:
            lrn.active.strategy = self.learner.active.strategy
            lrn.self_improver.min_val_gain = self.learner.self_improver.min_val_gain
        return lrn

    def learn_step_tx(
        self,
        state,
        x_t,
        x_next=None,
        action=None,
        reward=None,
        done=False,
        label=None,
        is_intervention=False,
        negatives=None,
    ):
        """Execute closed-loop online/SSL/RL/causal learning update inside an atomic 2PC transaction."""
        out_box = {}

        def _lrn_work(cur_st, _ctx):
            lrn = self._clone_learner(cur_st)
            res = lrn.observe_transition(
                x_t=x_t,
                x_next=x_next,
                action=action,
                reward=reward,
                done=done,
                label=label,
                is_intervention=is_intervention,
                negatives=negatives,
            )
            new_sm = dict(cur_st.self_model)
            new_sm["learning_state"] = lrn.export_state()
            new_sm["learning_summary"] = lrn.summary()
            out_box["lrn"] = lrn
            out_box["res"] = res
            return State(
                drives=cur_st.drives,
                memory_ref=cur_st.memory_ref,
                self_model=new_sm,
                goal_queue=cur_st.goal_queue,
                tick=cur_st.tick + 1,
                seed=cur_st.seed,
            )

        next_state = self.step_transaction(state, _lrn_work, name="learn_step_tx")
        self.learner = out_box["lrn"]
        return next_state, out_box["res"]

    def self_improve_learner_tx(self, state, train_samples, val_samples, epochs=10):
        """Run held-out validation-gated learning self-improvement inside a single atomic 2PC transaction."""
        out_box = {}

        def _imp_work(cur_st, _ctx):
            lrn = self._clone_learner(cur_st)
            res = lrn.self_improve(train_samples, val_samples, epochs=epochs)
            new_sm = dict(cur_st.self_model)
            new_sm["learning_state"] = lrn.export_state()
            new_sm["learning_summary"] = lrn.summary()
            out_box["lrn"] = lrn
            out_box["res"] = res
            return State(
                drives=cur_st.drives,
                memory_ref=cur_st.memory_ref,
                self_model=new_sm,
                goal_queue=cur_st.goal_queue,
                tick=cur_st.tick + 1,
                seed=cur_st.seed,
            )

        next_state = self.step_transaction(state, _imp_work, name="self_improve_learner_tx")
        self.learner = out_box["lrn"]
        if out_box["res"]["promoted"]:
            self.events.publish("learning.self_improved", {"tick": state.tick, "candidate": out_box["res"]["candidate"]})
        return next_state, out_box["res"]

    def remember_fact(self, state, statement, source="experience", confidence=1.0, metadata=None):
        """Durably commit an atomic tick-stamped declarative fact into persistent store + 2PC state."""
        fid = self.store.record_fact(
            statement,
            tick=state.tick,
            source=source,
            confidence=confidence,
            metadata=metadata,
        )
        self.events.publish("memory.recorded", {"tick": state.tick, "fact_id": fid})
        return fid

    def configure_maintenance(self, max_sandbox_bytes=None, max_sandbox_files=None, max_pending_tasks=None, warn_ratio=0.75):
        """Set soft/hard resource thresholds for proactive pre-failure self-maintenance."""
        if not 0.1 <= float(warn_ratio) < 1.0:
            raise ValueError("warn_ratio must be in [0.1, 1.0)")
        self._maint_cfg["warn_ratio"] = float(warn_ratio)
        if max_sandbox_bytes is not None:
            self._maint_cfg["max_sandbox_bytes"] = max(1024, int(max_sandbox_bytes))
        if max_sandbox_files is not None:
            self._maint_cfg["max_sandbox_files"] = max(2, int(max_sandbox_files))
        if max_pending_tasks is not None:
            self._maint_cfg["max_pending_tasks"] = max(2, int(max_pending_tasks))
            self.scheduler.max_pending = self._maint_cfg["max_pending_tasks"]
        return dict(self._maint_cfg)

    def maintain_health(self, state):
        """Detect approaching sandbox, queue, or WAL decay at `warn_ratio` and reclaim resources before hard failure."""
        if not self._self_maintenance_enabled:
            return []
        actions = []
        ratio = self._maint_cfg["warn_ratio"]
        max_b = self._maint_cfg["max_sandbox_bytes"]
        max_f = self._maint_cfg["max_sandbox_files"]
        max_q = self._maint_cfg["max_pending_tasks"]

        # 1. Sandbox byte/file decay -> prune oldest disposable scratch files + fsync affected directories
        if self.sandbox_root.is_dir():
            all_files = []
            for p in self.sandbox_root.rglob("*"):
                if p.is_file() and not p.is_symlink():
                    st = p.stat()
                    all_files.append((st.st_mtime_ns, st.st_size, p))
            cur_bytes = sum(sz for _, sz, _ in all_files)
            cur_count = len(all_files)
            if cur_bytes >= ratio * max_b or cur_count >= ratio * max_f:
                disposable = sorted(
                    (item for item in all_files if item[2].name.endswith((".tmp", ".bak", ".cache")) or item[2].name.startswith(("scratch_", "cache_"))),
                    key=lambda item: (item[0], str(item[2])),
                )
                target_b = int(0.5 * max_b)
                target_f = int(0.5 * max_f)
                removed = 0
                changed_dirs = set()
                for _, sz, path in disposable:
                    if cur_bytes <= target_b and cur_count <= target_f:
                        break
                    path.unlink(missing_ok=True)
                    changed_dirs.add(path.parent)
                    cur_bytes -= sz
                    cur_count -= 1
                    removed += 1
                for d in sorted(changed_dirs, key=str):
                    fsync_directory(d)
                if removed:
                    actions.append({
                        "kind": "sandbox_prune",
                        "removed_files": removed,
                        "remaining_bytes": cur_bytes,
                        "remaining_files": cur_count,
                        "tick": int(state.tick),
                    })
                if cur_bytes >= ratio * max_b or cur_count >= ratio * max_f:
                    self.logger.log("WARN", "maintenance", "Non-disposable sandbox usage remains above warn_ratio", fields={"bytes": cur_bytes, "files": cur_count})
                    self.events.publish("runtime.maintenance_alert", {"tick": state.tick, "bytes": cur_bytes, "files": cur_count})

        # 2. Scheduler pending queue decay -> DAG-safe public shedding before backpressure limit
        cur_q = self.scheduler.status()["pending"]
        if cur_q >= ratio * max_q:
            cancelled = self.scheduler.shed_lowest_priority(max(1, int(0.5 * max_q)))
            if cancelled:
                actions.append({
                    "kind": "queue_shed",
                    "cancelled_tasks": cancelled,
                    "remaining_pending": self.scheduler.status()["pending"],
                    "tick": int(state.tick),
                })

        # 3. WAL compaction + transient GC when maintenance ran
        if actions:
            self.store.wal_checkpoint("PASSIVE")
            gc.collect()
            self.events.publish("runtime.self_maintained", {"tick": state.tick, "actions": [a["kind"] for a in actions]})
        return actions

    def step_transaction(self, state, work_fn, name="tick"):
        """Execute `work_fn(state, kernel_ctx)` inside a coordinated 2PC transaction + maintenance + quota enforcement."""
        repairs = self.self_heal()
        if any(r.get("component") == "state_json" for r in repairs) and self._state_path.is_file():
            state = migrate_state_payload(json.loads(self._state_path.read_text(encoding="utf-8")))
        with self.tracer.start_span(f"kernel.{name}", attributes={"tick": state.tick}) as span:
            intent = self.coordinator.begin(state)
            self.events.publish(
                f"runtime.{name}.begin",
                {"tick": state.tick, "txn_id": intent["txn_id"]},
                trace_id=span["trace_id"],
                span_id=span["span_id"],
            )
            self.plugins.dispatch_hook("before_step", {"tick": state.tick, "name": name})
            try:
                maint_actions = self.maintain_health(state) if name != "perceive" else []
                step_seed = split_seed(self.seed, name, state.tick)
                next_state = work_fn(state, {"seed": step_seed, "trace_id": span["trace_id"], "span_id": span["span_id"]})
                if not isinstance(next_state, State):
                    raise TypeError("work_fn must return a State")
                # Post-work maintenance + strict SandboxQuota enforcement inside 2PC boundary
                if name != "perceive":
                    post_maint = self.maintain_health(next_state)
                    maint_actions.extend(post_maint)
                    with _root_env(self.data_root, self.sandbox_root):
                        SandboxQuota(
                            max_files=self._maint_cfg["max_sandbox_files"],
                            max_total_bytes=self._maint_cfg["max_sandbox_bytes"],
                        ).enforce()
                if maint_actions:
                    new_sm = dict(next_state.self_model)
                    hist = list(new_sm.get("maintenance_events") or [])
                    hist.extend(maint_actions)
                    new_sm["maintenance_events"] = hist[-64:]
                    next_state = State(
                        next_state.drives, next_state.memory_ref, new_sm,
                        next_state.goal_queue, next_state.tick, next_state.seed,
                    )
                self.coordinator.commit(intent, next_state, state_writer=self._write_state)
            except BaseException as exc:
                self.coordinator.abort(intent)
                self.metrics.inc(f"kernel.{name}.aborts", 1)
                self.logger.log("ERROR", "kernel", f"Aborted {name}: {exc}", trace_id=span["trace_id"], span_id=span["span_id"])
                self.events.publish(
                    f"runtime.{name}.aborted",
                    {"tick": state.tick, "error": str(exc)},
                    trace_id=span["trace_id"],
                    span_id=span["span_id"],
                )
                raise
            with _root_env(self.data_root, self.sandbox_root):
                checkpoint.save(next_state)
            self.plugins.dispatch_hook("after_step", {"tick": next_state.tick, "name": name, "digest": state_digest(next_state)})
            self.metrics.inc(f"kernel.{name}.commits", 1)
            self.events.publish(
                f"runtime.{name}.committed",
                {"tick": next_state.tick, "digest": state_digest(next_state)},
                trace_id=span["trace_id"],
                span_id=span["span_id"],
            )
            return next_state

    def run_legacy_tick(self, state):
        """Execute core MARROW `run_tick(state)` inside this kernel's isolated roots, 2PC, events, and spans."""
        def _exec_tick(cur_state, _ctx):
            with _root_env(self.data_root, self.sandbox_root):
                return run_tick(cur_state, action_executor=self.actions)

        return self.step_transaction(state, _exec_tick, name="legacy_tick")

    def status(self):
        action_lifecycle = self.actions.lifecycle_status()
        return {
            "seed": self.seed,
            "data_root": str(self.data_root),
            "sandbox_root": str(self.sandbox_root),
            "db_schema_version": self.store.schema_version(),
            "db_integrity": self.store.integrity_check()["ok"],
            "unknown_actions": len(action_lifecycle["unresolved_actions"]),
            "action_lifecycle": action_lifecycle,
            "scheduler": self.scheduler.status(),
            "plugins": self.plugins.status(),
            "dead_letters": len(self.events.dead_letters()),
        }
