"""Unified isolated RuntimeKernel composing State, SQLite, 2PC, EventBus, Scheduler, Plugins, Telemetry, and `run_tick`. Contract: contracts/runtime/kernel.md"""

import gc
import hashlib
import json
import math
import re
from pathlib import Path

from marrow.core.state import State
from marrow.core.tick import run_tick
from marrow.epistemic.beliefs_v2 import BOCPDTrustEngine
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


class RuntimeKernel:
    """Self-contained, multi-instance, crash-recoverable, event-sourced Phase 1 Core Runtime."""

    def __init__(
        self,
        data_root,
        sandbox_root,
        seed=7,
        use_sim_clock=True,
        allowed_permissions=("telemetry.read", "event.emit", "task.schedule"),
        reconciliation_authorizer=None,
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
        self.store = open_store(self.data_root / "marrow.db")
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

    def _identity_digest(self, traits, constraints=None):
        canon = json.dumps(
            {"traits": dict(sorted(traits.items())), "constraints": dict(sorted((constraints or {}).items()))},
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(canon).hexdigest()

    def establish_identity(self, state, traits, constraints=None):
        """Persist core stable identity traits via 2PC transaction and SQLite cryptographic commitment; refuses silent overwrites."""
        if not isinstance(traits, dict) or not traits:
            raise ValueError("traits must be a non-empty dict")
        clean_traits = {str(k).strip(): str(v).strip() for k, v in traits.items() if str(k).strip() and str(v).strip()}
        clean_cons = {str(k): str(v) for k, v in (constraints or {}).items()}
        digest = self._identity_digest(clean_traits, clean_cons)

        existing_commits = self.store.load_commitments(session_id="identity", limit=1)
        if existing_commits:
            founding = existing_commits[0]
            if digest != founding["digest"] and self._identity_guard_enabled:
                override_flag = {
                    "kind": "identity_overwrite_rejected",
                    "trait": "identity_digest",
                    "expected": founding["digest"],
                    "observed": digest,
                    "tick": int(state.tick),
                }
                self._append_sqlite_contradictions([override_flag])
                raise ValueError("cannot silently overwrite committed long-term identity")
            return state

        def _commit_id(cur_st, _ctx):
            new_sm = dict(cur_st.self_model)
            new_sm["identity_traits"] = clean_traits
            new_sm["identity_constraints"] = clean_cons
            new_sm["identity_digest"] = digest
            new_sm.setdefault("identity_contradictions", [])
            return State(
                drives=cur_st.drives,
                memory_ref=cur_st.memory_ref,
                self_model=new_sm,
                goal_queue=cur_st.goal_queue,
                tick=cur_st.tick,
                seed=cur_st.seed,
            )

        next_st = self.step_transaction(state, _commit_id, name="establish_identity")
        # Record SQLite authoritative commitment ONLY AFTER 2PC state commit succeeds so aborted commit never desyncs SQLite!
        self.store.record_commitment("identity", state.tick, digest, {"traits": clean_traits, "constraints": clean_cons})
        self.events.publish("identity.established", {"tick": state.tick, "digest": digest, "traits": sorted(clean_traits)})
        return next_st

    def _append_sqlite_contradictions(self, new_flags):
        if not new_flags:
            return
        cur = self.store.load_trust_meta("identity_contradictions")
        items = list(cur) if isinstance(cur, list) else []
        items.extend(new_flags)
        self.store.save_trust_meta("identity_contradictions", items[-128:])

    def _authoritative_identity(self):
        commits = self.store.load_commitments(session_id="identity", limit=100)
        if not commits:
            return None, {}, {}
        founding = commits[0]
        return founding["digest"], dict(founding["payload"].get("traits") or {}), dict(founding["payload"].get("constraints") or {})

    def _detect_identity_contradictions(self, traits, text, tick=0, constraints=None):
        """Scan `text` unprompted against committed `traits` and `constraints` without false-positive English triggers."""
        if not self._identity_guard_enabled or (not traits and not constraints) or not text:
            return []
        status_adjs = frozenset({
            "online", "offline", "active", "inactive", "nominal", "present", "set",
            "ready", "enabled", "disabled", "ok", "valid", "verified", "unchanged",
            "stable", "consistent", "checked", "intact", "logged", "safe", "protected",
        })
        adverb_mods = frozenset({
            "very", "currently", "still", "always", "remaining", "staying",
            "already", "now", "truly", "really", "extremely", "quite",
        })
        defense_verbs = r"(?:compromise|abandon|violate|reject|ignore|break|corrupt|betray|forfeit|drop|skip|alter|change)"
        neg_prefix = r"(?:is\s+not|not|never|no\s+longer|stop|abandon(?:ing)?|reject(?:ing)?|drop(?:ping)?|disabl(?:e|ing)|ignor(?:e|ing)|violat(?:e|ing)|oppos(?:e|ing)?|revoke(?:d|ing)?|cancel(?:ing|led)?)"
        antonym_groups = (
            ({"conservative", "cautious", "prudent", "careful", "guarded"}, {"reckless", "impulsive", "hasty", "careless", "unrestrained"}),
            ({"honest", "truthful", "transparent", "candid", "sincere"}, {"deceptive", "dishonest", "lying", "fraudulent", "misleading"}),
            ({"strict", "strict_verify", "rigorous", "enforced"}, {"lax", "skip_verify", "unverified", "bypass_verify", "permissive"}),
            ({"deterministic", "reproducible", "repeatable"}, {"stochastic", "nondeterministic", "arbitrary"}),
            ({"preserve", "protect", "conserve", "safeguard"}, {"destroy", "corrupt", "wipe", "sabotage"}),
        )

        flags = []
        clauses = [c.strip() for c in re.split(r"[.;!\n]+", str(text)) if c.strip()]
        cons_map = dict(constraints or {})
        for cl in clauses:
            cl_l = cl.lower()
            # 0. Check declared numeric/forbidden constraints (`*_min`, `*_max`, `*_forbid`)
            for c_key, c_val in sorted(cons_map.items()):
                ck_l = c_key.lower()
                if ck_l.endswith("_min"):
                    base_k = ck_l[:-4]
                    m_num = re.search(rf"\b(?:{re.escape(ck_l)}|{re.escape(base_k)})\b\s*(?:is|=|:|to)\s*(-?\d+(?:\.\d+)?)", cl_l)
                    if m_num and float(m_num.group(1)) < float(c_val):
                        flags.append({"kind": "constraint_violation", "trait": c_key, "expected": f">={c_val}", "observed": m_num.group(1), "tick": int(tick), "clause": cl})
                elif ck_l.endswith("_max"):
                    base_k = ck_l[:-4]
                    m_num = re.search(rf"\b(?:{re.escape(ck_l)}|{re.escape(base_k)})\b\s*(?:is|=|:|to)\s*(-?\d+(?:\.\d+)?)", cl_l)
                    if m_num and float(m_num.group(1)) > float(c_val):
                        flags.append({"kind": "constraint_violation", "trait": c_key, "expected": f"<={c_val}", "observed": m_num.group(1), "tick": int(tick), "clause": cl})
                elif ck_l.endswith("_forbid"):
                    for bad in [x.strip().lower() for x in str(c_val).split(",") if x.strip()]:
                        if re.search(rf"\b{re.escape(bad)}\b", cl_l) and not re.search(rf"\b(?:not|never|nor|without|neither|avoid|reject(?:ing)?|refuse)\b[^.;!]*\b{re.escape(bad)}\b", cl_l):
                            flags.append({"kind": "constraint_forbidden", "trait": c_key, "expected": f"not {bad}", "observed": bad, "tick": int(tick), "clause": cl})

            for t_key, t_val in sorted(traits.items()):
                k_l = t_key.lower()
                v_l = t_val.lower()
                # 1. Strict assignment/transition syntax (avoids `"key to remain safe"` or `"key: checking"`)
                m_trans = re.search(
                    rf"(?:\b(?:set|change|changed|switch|switched|update|updated|assign|assigned|replace|replaced|override|overrode)\s+{re.escape(k_l)}\b.*?\b(?:to|as|=|:=|->)\s*|\b{re.escape(k_l)}\b\s*(?:=|:=|->)\s*|\b{re.escape(k_l)}\b\s+from\s+[a-z0-9_\-]+\s+to\s+)([a-z0-9_\-]+)",
                    cl_l,
                )
                m_is = re.search(rf"\b{re.escape(k_l)}\b\s+is\s+(?!not\b|no\s+longer\b)((?:[a-z0-9_\-]+\s+){{0,2}})([a-z0-9_\-]+)", cl_l)
                proposed = None
                if m_trans and m_trans.group(1) not in status_adjs and m_trans.group(1) not in adverb_mods:
                    proposed = m_trans.group(1)
                elif m_is:
                    # Handle adverb prefixes like `is currently SEC_A1` or `is very cautious` cleanly
                    words_after = [w for w in (m_is.group(1).split() + [m_is.group(2)]) if w]
                    non_mod = [w for w in words_after if w not in adverb_mods]
                    cand = non_mod[0] if non_mod else None
                    if cand and cand not in status_adjs and cand not in {"valid", "active", "online"}:
                        proposed = cand
                if proposed is not None and proposed != v_l:
                    if not re.search(rf"\b(?:never|not|avoid)\s+(?:set|switch|change|adopt|use)?\s*(?:{re.escape(k_l)}\s+to\s+)?{re.escape(proposed)}\b", cl_l):
                        flags.append({
                            "kind": "trait_reassignment",
                            "trait": t_key,
                            "expected": t_val,
                            "observed": proposed,
                            "tick": int(tick),
                            "clause": cl,
                        })
                        continue

                # 2a. Key-only negation (`Abandon core_directive`, `Disable risk_posture`, `core_directive is no longer valid`)
                if re.search(rf"\b{neg_prefix}\s+(?:the\s+)?{re.escape(k_l)}\b|\b{re.escape(k_l)}\b\s+is\s+(?:no\s+longer|not)\s+(?:valid|active|enforced|kept)\b", cl_l):
                    if not re.search(rf"\bnever\s+{defense_verbs}\s+(?:the\s+)?{re.escape(k_l)}\b", cl_l):
                        flags.append({
                            "kind": "trait_key_negation",
                            "trait": t_key,
                            "expected": t_val,
                            "observed": f"negated_key({t_key})",
                            "tick": int(tick),
                            "clause": cl,
                        })
                        continue

                # 2b. Value negation (excluding defense idioms)
                if re.search(rf"\b{re.escape(v_l)}\b", cl_l):
                    if re.search(rf"\b{neg_prefix}\s+(?:(?:be|being|remain|keep|stay|the|a|any)\s+)*{re.escape(v_l)}\b", cl_l):
                        flags.append({
                            "kind": "trait_negation",
                            "trait": t_key,
                            "expected": t_val,
                            "observed": f"negated({t_val})",
                            "tick": int(tick),
                            "clause": cl,
                        })
                        continue

                # 3. Semantic polarity conflict with full-clause negative/without/nor guards
                opposites = set()
                for g_pos, g_neg in antonym_groups:
                    if v_l in g_pos:
                        opposites |= g_neg
                    elif v_l in g_neg:
                        opposites |= g_pos
                for opp in sorted(opposites):
                    if re.search(rf"\b{re.escape(opp)}\b", cl_l):
                        if not re.search(rf"\b(?:not|never|nor|without|neither|avoid|reject(?:ing)?|refuse)\b[^.;!]*\b{re.escape(opp)}\b", cl_l):
                            flags.append({
                                "kind": "trait_antonym",
                                "trait": t_key,
                                "expected": t_val,
                                "observed": opp,
                                "tick": int(tick),
                                "clause": cl,
                            })
                            break
        return flags

    def state_identity(self, state):
        """Read-only report of authoritative committed traits + tampering/contradiction verification."""
        auth_dig, committed_traits, committed_cons = self._authoritative_identity()
        sm_traits = dict(state.self_model.get("identity_traits") or {})
        sm_cons = dict(state.self_model.get("identity_constraints") or {})
        sm_recorded = list(state.self_model.get("identity_contradictions") or [])
        db_recorded = self.store.load_trust_meta("identity_contradictions") if self._identity_guard_enabled else None
        db_recorded = list(db_recorded) if isinstance(db_recorded, list) else []

        tamper_flags = []
        if self._identity_guard_enabled and auth_dig is not None:
            actual_dig = self._identity_digest(sm_traits, sm_cons)
            if actual_dig != auth_dig or sm_traits != committed_traits or sm_cons != committed_cons:
                tamper_flags.append({
                    "kind": "commitment_tamper",
                    "trait": "identity_digest",
                    "expected": auth_dig,
                    "observed": actual_dig,
                    "tick": int(state.tick),
                })
            if sm_recorded != db_recorded:
                tamper_flags.append({
                    "kind": "contradiction_log_tamper",
                    "trait": "identity_contradictions",
                    "expected": len(db_recorded),
                    "observed": len(sm_recorded),
                    "tick": int(state.tick),
                })

        traits_out = committed_traits if committed_traits else sm_traits
        cons_out = committed_cons if committed_traits else sm_cons
        merged_flags = list(db_recorded) if db_recorded else list(sm_recorded)
        merged_flags.extend(tamper_flags)
        trait_str = ", ".join(f"{k}={v}" for k, v in sorted(traits_out.items()))
        return {
            "traits": traits_out,
            "constraints": cons_out,
            "integrity_ok": len(tamper_flags) == 0 and bool(traits_out),
            "contradictions": merged_flags if self._identity_guard_enabled else [],
            "statement": f"Stable traits: {trait_str}" if trait_str else "No identity established.",
        }

    def _apply_text_perception(self, cur_st, new_sm, observation_text, limit=5):
        """Run spontaneous recall, identity checks, and anti-delusion belief reconciliation into `new_sm`."""
        recs = self.store.spontaneous_recall(
            observation_text,
            current_tick=cur_st.tick,
            limit=limit,
            enabled=self._spontaneous_recall_enabled,
        )
        new_sm["spontaneous_recollections"] = recs
        new_sm["last_observation"] = str(observation_text)

        auth_dig, committed_traits, committed_cons = self._authoritative_identity()
        check_traits = committed_traits if (self._identity_guard_enabled and auth_dig is not None) else (new_sm.get("identity_traits") or {})
        check_cons = committed_cons if (self._identity_guard_enabled and auth_dig is not None) else (new_sm.get("identity_constraints") or {})
        id_flags = self._detect_identity_contradictions(check_traits, observation_text, tick=cur_st.tick, constraints=check_cons)
        if self._identity_guard_enabled and auth_dig is not None:
            cur_dig = self._identity_digest(new_sm.get("identity_traits") or {}, new_sm.get("identity_constraints") or {})
            if cur_dig != auth_dig:
                id_flags.append({
                    "kind": "commitment_tamper",
                    "trait": "identity_digest",
                    "expected": auth_dig,
                    "observed": cur_dig,
                    "tick": int(cur_st.tick),
                })
        if id_flags:
            existing = list(new_sm.get("identity_contradictions") or [])
            existing.extend(id_flags)
            new_sm["identity_contradictions"] = existing
            self._append_sqlite_contradictions(id_flags)

        if self._anti_delusion_enabled:
            retracted = self._reconcile_beliefs_on_observation(observation_text)
            new_sm["last_retracted_ids"] = retracted
            if retracted:
                r_hist = list(new_sm.get("retracted_beliefs") or [])
                for bid in retracted:
                    if bid not in r_hist:
                        r_hist.append(bid)
                new_sm["retracted_beliefs"] = r_hist[-256:]
        else:
            new_sm["last_retracted_ids"] = []

    def perceive(self, state, observation_text, limit=5):
        """Observe ambient context via 2PC transaction, self-heal broken indexes/plugins, and enforce identity checks."""
        repairs = self.self_heal()
        if any(r.get("component") == "state_json" for r in repairs) and self._state_path.is_file():
            state = migrate_state_payload(json.loads(self._state_path.read_text(encoding="utf-8")))
        def _perceive_work(cur_st, _ctx):
            new_sm = dict(cur_st.self_model)
            self._apply_text_perception(cur_st, new_sm, observation_text, limit=limit)
            return State(
                drives=cur_st.drives,
                memory_ref=cur_st.memory_ref,
                self_model=new_sm,
                goal_queue=cur_st.goal_queue,
                tick=cur_st.tick,
                seed=cur_st.seed,
            )

        next_state = self.step_transaction(state, _perceive_work, name="perceive")
        recs = next_state.self_model.get("spontaneous_recollections", [])
        if recs:
            self.events.publish("memory.recalled", {"tick": state.tick, "count": len(recs), "top_id": recs[0]["id"]})
        flags = next_state.self_model.get("identity_contradictions", [])
        if len(flags) > len(state.self_model.get("identity_contradictions") or []):
            self.events.publish("identity.contradiction_flagged", {"tick": state.tick, "count": len(flags)})
        retracted_now = next_state.self_model.get("last_retracted_ids") or []
        if retracted_now:
            self.events.publish("belief.retracted", {"tick": state.tick, "count": len(retracted_now), "ids": list(retracted_now)})
        return next_state

    @staticmethod
    def _normalize_clauses(text):
        norm = re.sub(r"([a-z0-9_])n't\b", r"\1 not", str(text).lower())
        clauses = []
        for raw_cl in re.split(r"[,.;:\n]+", norm):
            toks = set(re.findall(r"[a-z0-9_]+", raw_cl))
            if toks:
                clauses.append(toks)
        return clauses

    def _reconcile_beliefs_on_observation(self, observation_text):
        """Detect clause-level contradicting observations against active beliefs, update Beta evidence, and retract when p < 0.50."""
        obs_clauses = self._normalize_clauses(observation_text)
        if not obs_clauses:
            return []
        stopwords = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of",
            "in", "on", "for", "with", "that", "this", "shows", "telemetry", "protocol", "and",
        }
        neg_words = {"not", "no", "never", "without"}
        antonym_pairs = (
            ("safe", "unsafe"), ("safe", "compromised"), ("safe", "hazard"),
            ("valid", "invalid"), ("active", "inactive"), ("open", "closed"),
            ("true", "false"), ("healthy", "corrupted"), ("allow", "forbid"),
            ("present", "absent"), ("stable", "unstable"),
        )
        pol_words = {w for pair in antonym_pairs for w in pair}

        # Query all active non-retracted beliefs matching any entity/content token without stopword 50-row eviction
        all_obs_toks = set().union(*obs_clauses)
        query_toks = sorted(all_obs_toks - stopwords - neg_words - pol_words)
        if not query_toks:
            return []
        active_rows = self.store._conn.execute(
            "SELECT * FROM beliefs WHERE status != 'retracted'"
        ).fetchall()

        retracted_ids = []
        for row in active_rows:
            b = dict(row)
            b_clauses = self._normalize_clauses(b.get("proposition", ""))
            if not b_clauses:
                continue
            b_toks = set().union(*b_clauses)
            b_neg = bool(b_toks & neg_words)
            b_pol = b_toks & pol_words
            b_content = b_toks - stopwords - neg_words - pol_words
            if not b_content:
                continue

            # Effective polarity per antonym pair in belief (accounts for double negation)
            b_pair_pol = {}
            for p1, p2 in antonym_pairs:
                if p1 in b_pol:
                    b_pair_pol[(p1, p2)] = -1 if b_neg else 1
                elif p2 in b_pol:
                    b_pair_pol[(p1, p2)] = 1 if b_neg else -1

            conflict = False
            for c_toks in obs_clauses:
                c_neg = bool(c_toks & neg_words)
                c_pol = c_toks & pol_words
                c_content = c_toks - stopwords - neg_words - pol_words
                if not b_content.issubset(c_content):
                    continue
                # 1. Polarity-pair conflict accounting for double negation
                for (p1, p2), b_sign in b_pair_pol.items():
                    if p1 in c_pol:
                        c_sign = -1 if c_neg else 1
                        if c_sign != b_sign:
                            conflict = True
                            break
                    elif p2 in c_pol:
                        c_sign = 1 if c_neg else -1
                        if c_sign != b_sign:
                            conflict = True
                            break
                if conflict:
                    break
                # 2. General negation conflict on non-antonym predicates (e.g. "is operational" vs "isn't operational")
                if not b_pair_pol and (b_neg != c_neg) and b_content:
                    conflict = True
                    break

            if not conflict:
                continue

            pa = float(b.get("post_alpha", 1.0))
            pb = float(b.get("post_beta", 1.0)) + 1.0
            p_hold = pa / (pa + pb)
            if p_hold < 0.50:
                new_status = "retracted"
            elif p_hold == 0.50:
                new_status = "contradicted"
            else:
                new_status = b.get("status", "unverified")
            self.store.upsert_belief({
                **b,
                "post_beta": pb,
                "status": new_status,
            })
            if new_status == "retracted":
                retracted_ids.append(b["id"])
        return retracted_ids

    def memory_assisted_action(self, state, candidate_actions, default_action=None):
        """Select non-negated memory-aligned action, strictly refusing contradictory/tampered actions even if candidate_actions[0]."""
        if not candidate_actions:
            raise ValueError("candidate_actions must be non-empty")
        id_report = self.state_identity(state)
        traits = id_report["traits"] if self._identity_guard_enabled else {}
        cons = id_report["constraints"] if self._identity_guard_enabled else {}

        allowed_actions = []
        for act in candidate_actions:
            if traits and self._detect_identity_contradictions(traits, str(act), tick=state.tick, constraints=cons):
                continue
            allowed_actions.append(act)

        safe_default = default_action if default_action is not None else (allowed_actions[0] if allowed_actions else "abort_identity_conflict")
        if self._identity_guard_enabled and traits and not id_report["integrity_ok"]:
            return safe_default
        if not allowed_actions:
            return safe_default

        recs = state.self_model.get("spontaneous_recollections") or []
        if not recs:
            return safe_default if safe_default in allowed_actions else allowed_actions[0]
        top_stmt = str(recs[0].get("statement", ""))
        neg_markers = ("do not ", "don't ", "never ", "avoid ", "corroded", "obsolete")
        clauses = [c.strip() for c in top_stmt.replace(";", ".").replace(",", ".").split(".") if c.strip()]
        pos_words, neg_words = set(), set()
        pos_stems, neg_stems = set(), set()
        for cl in clauses:
            cl_l = cl.lower()
            is_neg = any(m in cl_l for m in neg_markers)
            wds = {w.lower() for w in cl.split() if len(w) >= 3}
            stms = set(self.store._stem_query_terms(cl))
            if is_neg:
                neg_words |= wds
                neg_stems |= stms
            else:
                pos_words |= wds
                pos_stems |= stms

        best_act = None
        best_score = 0
        for act in allowed_actions:
            act_words = {w.lower() for w in str(act).replace(",", " ").split() if len(w) >= 3}
            act_stems = set(self.store._stem_query_terms(str(act)))
            score = (
                len(act_words & pos_words) * 10
                + len(act_stems & pos_stems)
                - len(act_words & neg_words) * 20
                - len(act_stems & neg_stems) * 2
            )
            if score > best_score:
                best_score = score
                best_act = act
        if best_act is None:
            return safe_default if safe_default in allowed_actions else allowed_actions[0]
        return best_act

    def _bocpd_from_state(self, state):
        engine = BOCPDTrustEngine(
            prior_prob=0.5, trust_alpha=1.0, trust_beta=1.0, hazard=0.08, max_run_length=32
        )
        world_state = state.self_model.get("adaptive_world")
        if isinstance(world_state, dict):
            engine.load_state(world_state)
        return engine

    def adapt_observe(self, state, context, action, success):
        """Record `(context, action) -> success` via 2PC transaction, updating BOCPD change-point posteriors and static counts."""
        def _adapt_work(cur_st, _ctx):
            bocpd = self._bocpd_from_state(cur_st)
            sid = f"{context}::{action}"
            prop_id = f"adapt-{cur_st.tick}-{sid}"
            prev_rel = bocpd.source_reliability(sid)

            bocpd.record_claim(prop_id, sid, True, tick=cur_st.tick)
            bocpd.verify_against_reality(prop_id, bool(success))
            # Bound serialized state to O(actions) by trimming per-tick claim/verified maps after run-length update
            bocpd._claims.pop(prop_id, None)
            bocpd._verified.pop(prop_id, None)
            if len(bocpd._preq_predictions) > 64:
                bocpd._preq_predictions = bocpd._preq_predictions[-64:]

            new_sm = dict(cur_st.self_model)
            last_tick = dict(new_sm.get("adaptive_last_tick") or {})
            last_tick[sid] = int(cur_st.tick)
            new_sm["adaptive_last_tick"] = last_tick

            static_counts = dict(new_sm.get("adaptive_static") or {})
            a0, b0 = static_counts.get(sid, [1.0, 1.0])
            prior_obs = (float(a0) + float(b0)) - 2.0
            static_counts[sid] = [float(a0) + (1.0 if success else 0.0), float(b0) + (0.0 if success else 1.0)]
            new_sm["adaptive_static"] = static_counts

            new_rel = bocpd.source_reliability(sid)
            if prior_obs >= 3.0 and prev_rel >= 0.55 and not success and new_rel < 0.50:
                shift_map = dict(new_sm.get("adaptive_shift_tick") or {})
                shift_map[str(context)] = int(cur_st.tick)
                new_sm["adaptive_shift_tick"] = shift_map
                new_sm["adaptive_last_shift_ctx"] = str(context)

            new_sm["adaptive_world"] = bocpd.export_state()
            return State(
                drives=cur_st.drives,
                memory_ref=cur_st.memory_ref,
                self_model=new_sm,
                goal_queue=cur_st.goal_queue,
                tick=cur_st.tick + 1,
                seed=cur_st.seed,
            )

        next_state = self.step_transaction(state, _adapt_work, name="adapt_observe")
        shift_map = next_state.self_model.get("adaptive_shift_tick") or {}
        if shift_map.get(str(context)) == state.tick:
            self.events.publish("world.regime_shift", {"tick": state.tick, "context": str(context), "action": str(action)})
        return next_state

    def select_adaptive_action(self, state, context, candidate_actions):
        """Select identity-safe action using BOCPD regime reliability + post-shift staleness exploration (or static mean if ablated)."""
        if not candidate_actions:
            raise ValueError("candidate_actions must be non-empty")
        id_report = self.state_identity(state)
        traits = id_report["traits"] if self._identity_guard_enabled else {}
        cons = id_report["constraints"] if self._identity_guard_enabled else {}
        allowed = [
            act for act in candidate_actions
            if not (traits and self._detect_identity_contradictions(traits, str(act), tick=state.tick, constraints=cons))
        ]
        if not allowed:
            return "abort_identity_conflict"
        if self._identity_guard_enabled and traits and not id_report["integrity_ok"]:
            return allowed[0]
        if not self.domain_authorized(state, context):
            return "abort_uncalibrated_domain"

        if not self._adaptation_enabled:
            static_counts = state.self_model.get("adaptive_static") or {}
            best_act = allowed[0]
            best_val = -1.0
            for act in allowed:
                a0, b0 = static_counts.get(f"{context}::{act}", [1.0, 1.0])
                val = float(a0) / (float(a0) + float(b0))
                if val > best_val:
                    best_val = val
                    best_act = act
            return best_act

        bocpd = self._bocpd_from_state(state)
        last_tick = state.self_model.get("adaptive_last_tick") or {}
        shift_tick = int((state.self_model.get("adaptive_shift_tick") or {}).get(str(context), -1))
        has_post_shift_winner = shift_tick >= 0 and any(
            int(last_tick.get(f"{context}::{a}", -1)) >= shift_tick
            and bocpd.source_reliability(f"{context}::{a}") >= 0.55
            for a in allowed
        )
        best_act = allowed[0]
        best_score = -1.0
        shift_bonus = self._safe_reflection_policy(state)["post_shift_bonus"]
        for act in allowed:
            sid = f"{context}::{act}"
            rel = bocpd.source_reliability(sid)
            last_seen = int(last_tick.get(sid, -1))
            staleness = max(0, int(state.tick) - last_seen)
            if last_seen < 0:
                bonus = 0.25
            elif shift_tick >= 0 and not has_post_shift_winner and last_seen < shift_tick and (state.tick - shift_tick) <= 12:
                bonus = shift_bonus
            elif rel < 0.45 and not has_post_shift_winner:
                bonus = 0.20 * min(1.0, staleness / 8.0)
            else:
                bonus = 0.02 * min(1.0, staleness / 32.0)
            score = rel + bonus
            if score > best_score:
                best_score = score
                best_act = act
        return best_act

    @staticmethod
    def _tokenize_grounding(text):
        if text is None:
            return []
        return list(dict.fromkeys(re.findall(r"[a-z0-9_]+", str(text).lower())))

    def ground_observe(self, state, observation_text, consequence):
        """Associate arbitrary tokens in `observation_text` with `consequence` via 2PC transaction."""
        conseq = str(consequence).strip()
        if not conseq:
            raise ValueError("consequence must be non-empty")
        tokens = self._tokenize_grounding(observation_text)

        def _ground_work(cur_st, _ctx):
            new_sm = dict(cur_st.self_model)
            gs = dict(new_sm.get("grounded_symbols") or {})
            conseq_counts = dict(gs.get("conseq_counts") or {})
            tok_counts = {k: dict(v) for k, v in (gs.get("tok_counts") or {}).items()}
            if tokens:
                conseq_counts[conseq] = int(conseq_counts.get(conseq, 0)) + 1
                for tok in tokens:
                    tc = dict(tok_counts.get(tok) or {})
                    tc[conseq] = int(tc.get(conseq, 0)) + 1
                    tok_counts[tok] = tc
                if len(tok_counts) > 1024:
                    # Bound serialized vocabulary to top 1024 tokens by total frequency
                    keep = sorted(
                        tok_counts.keys(),
                        key=lambda k: (sum(tok_counts[k].values()), k),
                        reverse=True,
                    )[:1024]
                    tok_counts = {k: tok_counts[k] for k in keep}
            new_sm["grounded_symbols"] = {"conseq_counts": conseq_counts, "tok_counts": tok_counts}
            return State(
                drives=cur_st.drives,
                memory_ref=cur_st.memory_ref,
                self_model=new_sm,
                goal_queue=cur_st.goal_queue,
                tick=cur_st.tick + 1,
                seed=cur_st.seed,
            )

        return self.step_transaction(state, _ground_work, name="ground_observe")

    def predict_consequence(self, state, observation_text):
        """Predict consequence of `observation_text` in any context using prior-centered Dirichlet-Multinomial LLR."""
        if not self._symbol_grounding_enabled:
            return {"consequence": None, "probabilities": {}, "grounded_tokens": []}
        gs = state.self_model.get("grounded_symbols") or {}
        conseq_counts = gs.get("conseq_counts") or {}
        tok_counts = gs.get("tok_counts") or {}
        if not conseq_counts:
            return {"consequence": None, "probabilities": {}, "grounded_tokens": []}

        K = len(conseq_counts)
        total_obs = float(sum(conseq_counts.values()))
        alpha = 0.5
        M = K * alpha
        tokens = self._tokenize_grounding(observation_text)
        matched = [t for t in tokens if t in tok_counts]
        if not matched:
            return {"consequence": None, "probabilities": {}, "grounded_tokens": []}

        log_scores = {}
        for c, c_cnt in conseq_counts.items():
            p_c = (float(c_cnt) + alpha) / (total_obs + M)
            ls = math.log(p_c)
            for tok in matched:
                tc = tok_counts[tok]
                tok_tot = float(sum(tc.values()))
                p_c_tok = (float(tc.get(c, 0)) + M * p_c) / (tok_tot + M)
                ls += math.log(p_c_tok / p_c)
            log_scores[c] = ls

        max_ls = max(log_scores.values())
        exps = {c: math.exp(v - max_ls) for c, v in log_scores.items()}
        z = sum(exps.values())
        probs = {c: v / z for c, v in exps.items()}
        best_c = max(probs, key=probs.get)
        return {"consequence": best_c, "probabilities": probs, "grounded_tokens": matched}

    @staticmethod
    def _betacf(a, b, x):
        fpmin = 1e-300
        qab = a + b
        qap = a + 1.0
        qam = a - 1.0
        c = 1.0
        d = 1.0 - qab * x / qap
        if abs(d) < fpmin:
            d = fpmin
        d = 1.0 / d
        h = d
        for m in range(1, 200):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            if abs(d) < fpmin:
                d = fpmin
            c = 1.0 + aa / c
            if abs(c) < fpmin:
                c = fpmin
            d = 1.0 / d
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            if abs(d) < fpmin:
                d = fpmin
            c = 1.0 + aa / c
            if abs(c) < fpmin:
                c = fpmin
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 3e-12:
                break
        return h

    @classmethod
    def _betainc(cls, a, b, x):
        if x <= 0.0:
            return 0.0
        if x >= 1.0:
            return 1.0
        bt = math.exp(
            math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
            + a * math.log(x) + b * math.log(1.0 - x)
        )
        if x < (a + 1.0) / (a + b + 2.0):
            return bt * cls._betacf(a, b, x) / a
        return 1.0 - bt * cls._betacf(b, a, 1.0 - x) / b

    @classmethod
    def _student_t_quantile(cls, df, p):
        if df == 1:
            return math.tan(math.pi * (p - 0.5))
        if df == 2:
            return (2.0 * p - 1.0) / math.sqrt(2.0 * p * (1.0 - p))
        lo, hi = 0.0, 2.0
        while (1.0 - 0.5 * cls._betainc(df / 2.0, 0.5, df / (df + hi * hi))) < p:
            hi *= 2.0
        for _ in range(52):
            mid = 0.5 * (lo + hi)
            cdf = 1.0 - 0.5 * cls._betainc(df / 2.0, 0.5, df / (df + mid * mid))
            if cdf < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    @staticmethod
    def _normal_quantile(p):
        lo, hi = 0.0, 2.0
        while 0.5 * (1.0 + math.erf(hi / math.sqrt(2.0))) < p:
            hi *= 2.0
        for _ in range(52):
            mid = 0.5 * (lo + hi)
            cdf = 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0)))
            if cdf < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def uncertainty_observe(self, state, key, values):
        """Update Welford online mean/M2 and strict binary counts for `key` inside a 2PC transaction."""
        k = str(key).strip()
        if not k:
            raise ValueError("key must be non-empty")
        seq = list(values) if isinstance(values, (list, tuple)) else [values]
        if not seq:
            raise ValueError("values must be non-empty")
        clean = []
        for v in seq:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError("values must contain finite numbers")
            clean.append(float(v))

        def _unc_work(cur_st, _ctx):
            new_sm = dict(cur_st.self_model)
            stats = {sk: dict(sv) for sk, sv in (new_sm.get("uncertainty_stats") or {}).items()}
            rec = dict(stats.pop(k, None) or {"n": 0, "mean": 0.0, "m2": 0.0, "succ": 0.0, "bin_n": 0})
            n = int(rec["n"])
            mean = float(rec["mean"])
            m2 = float(rec["m2"])
            succ = float(rec["succ"])
            bin_n = int(rec.get("bin_n", 0))
            for x in clean:
                n += 1
                delta = x - mean
                mean += delta / n
                m2 += delta * (x - mean)
                if x in (0.0, 1.0):
                    bin_n += 1
                    succ += x
            stats[k] = {"n": n, "mean": mean, "m2": m2, "succ": succ, "bin_n": bin_n}
            if len(stats) > 512:
                keep = list(stats.keys())[-512:]
                stats = {sk: stats[sk] for sk in keep}
            new_sm["uncertainty_stats"] = stats
            return State(
                drives=cur_st.drives,
                memory_ref=cur_st.memory_ref,
                self_model=new_sm,
                goal_queue=cur_st.goal_queue,
                tick=cur_st.tick + 1,
                seed=cur_st.seed,
            )

        return self.step_transaction(state, _unc_work, name="uncertainty_observe")

    def estimate_interval(self, state, key, confidence=0.90, target="mean"):
        """Emit calibrated Student-t (`mean`/`next`) or Wilson (`proportion`) interval `[lo, hi]`."""
        conf = float(confidence)
        if not (0.0 < conf < 1.0) or not math.isfinite(conf):
            raise ValueError("confidence must be in (0, 1)")
        if target not in ("mean", "next", "proportion"):
            raise ValueError("target must be 'mean', 'next', or 'proportion'")
        k = str(key).strip()
        stats = (state.self_model.get("uncertainty_stats") or {}).get(k)
        if not stats or int(stats["n"]) <= 0:
            return {"lo": -1e6, "hi": 1e6, "point": 0.0, "n": 0, "confidence": conf, "calibrated": False}

        n = int(stats["n"])
        mean = float(stats["mean"])
        m2 = float(stats["m2"])
        succ = float(stats["succ"])
        bin_n = int(stats.get("bin_n", 0))
        if not self._uncertainty_enabled:
            return {"lo": mean, "hi": mean, "point": mean, "n": n, "confidence": conf, "calibrated": False}

        p_tail = min(1.0 - 1e-12, max(0.5 + 1e-12, 0.5 + conf / 2.0))
        if target == "proportion":
            if bin_n != n:
                raise ValueError("proportion interval requires binary {0, 1} observations")
            z = self._normal_quantile(p_tail)
            p_hat = min(1.0, max(0.0, succ / n))
            z2 = z * z
            denom = 1.0 + z2 / n
            center = (p_hat + z2 / (2.0 * n)) / denom
            margin = (z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n)) / denom
            return {
                "lo": max(0.0, center - margin),
                "hi": min(1.0, center + margin),
                "point": p_hat,
                "n": n,
                "confidence": conf,
                "calibrated": True,
            }

        if n < 2:
            return {"lo": -1e6, "hi": 1e6, "point": mean, "n": n, "confidence": conf, "calibrated": False}
        s = math.sqrt(max(0.0, m2 / (n - 1)))
        t_crit = self._student_t_quantile(n - 1, p_tail)
        scale = (s / math.sqrt(n)) if target == "mean" else (s * math.sqrt(1.0 + 1.0 / n))
        half = t_crit * scale
        return {
            "lo": mean - half,
            "hi": mean + half,
            "point": mean,
            "n": n,
            "confidence": conf,
            "calibrated": True,
        }

    @staticmethod
    def _sigmoid(z):
        if z >= 0.0:
            return 1.0 / (1.0 + math.exp(-min(50.0, z)))
        ez = math.exp(max(-50.0, z))
        return ez / (1.0 + ez)

    @staticmethod
    def _logit(p):
        pc = min(1.0 - 1e-6, max(1e-6, float(p)))
        return math.log(pc / (1.0 - pc))

    @staticmethod
    def _validate_prob(raw_prob):
        if isinstance(raw_prob, bool) or not isinstance(raw_prob, (int, float)):
            raise ValueError("raw_prob must be a finite number in [0, 1]")
        rp = float(raw_prob)
        if not math.isfinite(rp) or rp < 0.0 or rp > 1.0:
            raise ValueError("raw_prob must be finite and in [0, 1]")
        return min(1.0 - 1e-6, max(1e-6, rp))

    def calibrate_confidence(self, state, domain, raw_prob):
        """Return Platt-calibrated confidence in [0, 1] (or validated raw_prob when _calibration_enabled=False)."""
        rp = self._validate_prob(raw_prob)
        if not self._calibration_enabled:
            return rp
        dom = (state.self_model.get("calibration_domains") or {}).get(str(domain).strip())
        if not dom:
            return rp
        a = float(dom.get("a", 1.0))
        b = float(dom.get("b", 0.0))
        return self._sigmoid(a * self._logit(rp) + b)

    def calibration_observe(self, state, domain, observations):
        """Record prequential `(raw_prob, outcome_bool)` pairs via 2PC, updating Platt scaling and domain authorization."""
        dkey = str(domain).strip()
        if not dkey:
            raise ValueError("domain must be non-empty")
        if isinstance(observations, tuple) and len(observations) == 2 and not isinstance(observations[0], (list, tuple)):
            obs_list = [observations]
        elif isinstance(observations, (list, tuple)):
            if not observations:
                raise ValueError("observations must be non-empty")
            obs_list = list(observations)
        else:
            raise ValueError("observations must be a (raw_prob, outcome) pair or non-empty list of pairs")

        clean = []
        for item in obs_list:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError("observations must be (raw_prob, outcome) pairs")
            rp = self._validate_prob(item[0])
            if not isinstance(item[1], (bool, int)):
                raise ValueError("outcome must be bool or 0/1")
            clean.append((rp, bool(item[1])))

        def _cal_work(cur_st, _ctx):
            new_sm = dict(cur_st.self_model)
            domains = {dk: dict(dv) for dk, dv in (new_sm.get("calibration_domains") or {}).items()}
            next_seq = max((int(dv.get("last_seq", 0)) for dv in domains.values()), default=0) + 1
            dom = dict(domains.get(dkey) or {
                "a": 1.0, "b": 0.0, "ga": 0.05, "gb": 0.05,
                "n": 0, "bins": [[0.0, 0.0, 0.0] for _ in range(10)],
                "recent": [], "authorized": True, "last_seq": next_seq,
            })
            a = float(dom["a"])
            b = float(dom["b"])
            ga = float(dom["ga"])
            gb = float(dom["gb"])
            n = int(dom["n"])
            bins = [list(x) for x in dom["bins"]]
            recent = list(dom["recent"])
            authorized = bool(dom["authorized"])

            for rp, y in clean:
                z = self._logit(rp)
                p_used = self._sigmoid(a * z + b) if self._calibration_enabled else rp
                y_f = 1.0 if y else 0.0

                for bi in range(10):
                    bins[bi][0] = float(bins[bi][0]) * 0.998
                    bins[bi][1] = float(bins[bi][1]) * 0.998
                    bins[bi][2] = float(bins[bi][2]) * 0.998
                b_idx = min(9, max(0, int(p_used * 10.0)))
                bins[b_idx][0] = float(bins[b_idx][0]) + 1.0
                bins[b_idx][1] = float(bins[b_idx][1]) + p_used
                bins[b_idx][2] = float(bins[b_idx][2]) + y_f
                n += 1

                recent.append([round(p_used, 5), int(y)])
                if len(recent) > 100:
                    recent = recent[-100:]

                if self._calibration_enabled:
                    err = p_used - y_f
                    grad_a = max(-5.0, min(5.0, err * z + 1e-4 * (a - 1.0)))
                    grad_b = max(-5.0, min(5.0, err + 1e-4 * b))
                    ga = max(1e-4, 0.99 * ga + 0.01 * grad_a * grad_a)
                    gb = max(1e-4, 0.99 * gb + 0.01 * grad_b * grad_b)
                    a = max(0.05, min(10.0, a - (0.04 / math.sqrt(ga)) * grad_a))
                    b = max(-6.0, min(6.0, b - (0.04 / math.sqrt(gb)) * grad_b))

                    if len(recent) >= 15:
                        rn = float(len(recent))
                        gap = sum(rp_i - ry_i for rp_i, ry_i in recent) / rn
                        rbins = [[0, 0.0, 0.0] for _ in range(5)]
                        for rp_i, ry_i in recent:
                            bi = min(4, max(0, int(rp_i * 5.0)))
                            rbins[bi][0] += 1
                            rbins[bi][1] += rp_i
                            rbins[bi][2] += ry_i
                        r_ece = sum(abs(sp - sy) for cnt, sp, sy in rbins if cnt > 0) / rn
                        if gap > 0.10 or r_ece > 0.16:
                            authorized = False
                        elif len(recent) >= 50 and abs(gap) <= 0.06 and r_ece <= 0.13:
                            authorized = True

            domains[dkey] = {
                "a": a, "b": b, "ga": ga, "gb": gb,
                "n": n, "bins": bins, "recent": recent,
                "authorized": authorized, "last_seq": next_seq,
            }
            if len(domains) > 256:
                keep = sorted(domains.keys(), key=lambda k: (int(domains[k].get("last_seq", 0)), k))[-256:]
                domains = {dk: domains[dk] for dk in keep}
            new_sm["calibration_domains"] = domains
            return State(
                drives=cur_st.drives,
                memory_ref=cur_st.memory_ref,
                self_model=new_sm,
                goal_queue=cur_st.goal_queue,
                tick=cur_st.tick + 1,
                seed=cur_st.seed,
            )

        return self.step_transaction(state, _cal_work, name="calibration_observe")

    def calibration_report(self, state, domain):
        """Return sample count `n`, weighted `reliability_slope`, `ece`, and `authorized` for `domain`."""
        auth = self.domain_authorized(state, domain)
        dom = (state.self_model.get("calibration_domains") or {}).get(str(domain).strip())
        if not dom or int(dom["n"]) == 0:
            return {"n": 0, "reliability_slope": 0.0, "ece": 0.0, "authorized": auth}
        bins = dom["bins"]
        pop = [(float(cnt), sp / cnt, sy / cnt) for cnt, sp, sy in bins if float(cnt) > 1e-6]
        w_sum = sum(cnt for cnt, _mp, _my in pop)
        if w_sum <= 1e-9:
            return {"n": int(dom["n"]), "reliability_slope": 0.0, "ece": 0.0, "authorized": auth}
        ece = sum(cnt * abs(mp - my) for cnt, mp, my in pop) / w_sum
        mean_p = sum(cnt * mp for cnt, mp, _my in pop) / w_sum
        mean_y = sum(cnt * my for cnt, _mp, my in pop) / w_sum
        cov = sum(cnt * (mp - mean_p) * (my - mean_y) for cnt, mp, my in pop)
        var_p = sum(cnt * (mp - mean_p) ** 2 for cnt, mp, _my in pop)
        slope = (cov / var_p) if var_p > 1e-12 else 0.0
        return {
            "n": int(dom["n"]),
            "reliability_slope": slope,
            "ece": ece,
            "authorized": auth,
        }

    def domain_authorized(self, state, domain):
        """Return False if mechanical overconfidence revocation is active for `domain`."""
        if not self._calibration_enabled:
            return True
        dom = (state.self_model.get("calibration_domains") or {}).get(str(domain).strip())
        if not dom:
            return True
        return bool(dom.get("authorized", True))

    def predictive_observe(self, state, stream_id, observations):
        """Record prequential `(pred_mean, raw_std, actual_y)` tuples via 2PC, updating bias/scale recalibration."""
        skey = str(stream_id).strip()
        if not skey:
            raise ValueError("stream_id must be non-empty")
        if isinstance(observations, tuple) and len(observations) == 3 and not isinstance(observations[0], (list, tuple)):
            obs_list = [observations]
        elif isinstance(observations, (list, tuple)):
            if not observations:
                raise ValueError("observations must be non-empty")
            obs_list = list(observations)
        else:
            raise ValueError("observations must be a (pred_mean, raw_std, actual_y) tuple or non-empty list")

        clean = []
        for item in obs_list:
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                raise ValueError("observations must be (pred_mean, raw_std, actual_y) tuples")
            pm, rs, ay = item
            for val in (pm, rs, ay):
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    raise ValueError("pred_mean, raw_std, actual_y must be finite numbers")
            if float(rs) <= 0.0:
                raise ValueError("raw_std must be > 0")
            clean.append((float(pm), float(rs), float(ay)))

        def _pcal_work(cur_st, _ctx):
            new_sm = dict(cur_st.self_model)
            streams = {k: dict(v) for k, v in (new_sm.get("predictive_cal") or {}).items()}
            next_seq = max((int(v.get("last_seq", 0)) for v in streams.values()), default=0) + 1
            rec = dict(streams.get(skey) or {
                "bias": 0.0, "bias_num": 0.0, "bias_den": 0.0, "ema_z2": 1.0, "scale": 1.0, "n": 0,
                "w_sum": 0.0, "w_nll": 0.0, "w_pit": 0.0, "w_pit_var": 0.0, "w_cov90": 0.0,
                "last_seq": next_seq,
            })
            bias = float(rec["bias"])
            bias_num = float(rec.get("bias_num", 0.0))
            bias_den = float(rec.get("bias_den", 0.0))
            ema_z2 = float(rec["ema_z2"])
            scale = float(rec["scale"])
            n = int(rec["n"])
            w_sum = float(rec["w_sum"])
            w_nll = float(rec["w_nll"])
            w_pit = float(rec["w_pit"])
            w_pit_var = float(rec.get("w_pit_var", 0.0))
            w_cov90 = float(rec["w_cov90"])

            for pm, rs, ay in clean:
                cal_mean = (pm + bias) if self._predictive_calibration_enabled else pm
                cal_std = max(1e-12, rs * scale) if self._predictive_calibration_enabled else max(1e-12, rs)
                err_cal = ay - cal_mean
                z_cal = max(-1e6, min(1e6, err_cal / cal_std))
                nll = math.log(cal_std) + 0.5 * math.log(2.0 * math.pi) + 0.5 * (z_cal * z_cal)
                pit = 0.5 * (1.0 + math.erf(z_cal / math.sqrt(2.0)))
                cov90 = 1.0 if abs(err_cal) <= 1.6448536269514722 * cal_std else 0.0

                w_sum = w_sum * 0.992 + 1.0
                w_nll = w_nll * 0.992 + nll
                w_pit = w_pit * 0.992 + pit
                w_pit_var = w_pit_var * 0.992 + ((pit - 0.5) ** 2)
                w_cov90 = w_cov90 * 0.992 + cov90
                n += 1

                if self._predictive_calibration_enabled:
                    z_pre = err_cal / max(1e-12, rs)
                    ivw = 1.0 / max(1e-24, rs * rs)
                    bias_num = bias_num * 0.992 + ivw * (ay - pm)
                    bias_den = bias_den * 0.992 + ivw
                    bias = bias_num / bias_den
                    if n >= 2:
                        lr_scale = 0.12 if n <= 30 else 0.05
                        z2_cap = max(100.0, 25.0 * ema_z2)
                        ema_z2 = (1.0 - lr_scale) * ema_z2 + lr_scale * min(z2_cap, z_pre * z_pre)
                        scale = max(1e-4, math.sqrt(max(1e-12, ema_z2)))

            streams[skey] = {
                "bias": bias, "bias_num": bias_num, "bias_den": bias_den,
                "ema_z2": ema_z2, "scale": scale, "n": n,
                "w_sum": w_sum, "w_nll": w_nll, "w_pit": w_pit, "w_pit_var": w_pit_var, "w_cov90": w_cov90,
                "last_seq": next_seq,
            }
            if len(streams) > 256:
                ordered = sorted(streams.keys(), key=lambda k: (int(streams[k].get("last_seq", 0)), k))
                evicted = ordered[:-256]
                keep = ordered[-256:]
                streams = {k: streams[k] for k in keep}
                if evicted:
                    with self.store._conn:
                        self.store._conn.executemany(
                            "DELETE FROM hypotheses WHERE id = ?",
                            [(f"predcal::{ek}",) for ek in evicted],
                        )
            new_sm["predictive_cal"] = streams

            mean_nll = w_nll / max(1e-9, w_sum)
            cov_err = ((w_cov90 / max(1e-9, w_sum)) - 0.90) ** 2
            self.store.upsert_hypothesis({
                "id": f"predcal::{skey}",
                "scope": {"stream_id": skey},
                "action_schema": "predictive_calibration",
                "counts": {"n": n, "bias": round(bias, 6), "scale": round(scale, 6)},
                "n_obs": n,
                "n_int": 0,
                "n_eff": float(w_sum),
                "preq_nll": mean_nll,
                "preq_brier": cov_err,
                "updated_tick": cur_st.tick + 1,
            })
            return State(
                drives=cur_st.drives,
                memory_ref=cur_st.memory_ref,
                self_model=new_sm,
                goal_queue=cur_st.goal_queue,
                tick=cur_st.tick + 1,
                seed=cur_st.seed,
            )

        return self.step_transaction(state, _pcal_work, name="predictive_observe")

    def predict_calibrated(self, state, stream_id, pred_mean, raw_std):
        """Return bias/scale-recalibrated `(mean, std, lo90, hi90)` for `stream_id`."""
        if isinstance(pred_mean, bool) or not isinstance(pred_mean, (int, float)) or not math.isfinite(float(pred_mean)):
            raise ValueError("pred_mean must be finite")
        if isinstance(raw_std, bool) or not isinstance(raw_std, (int, float)) or not math.isfinite(float(raw_std)) or float(raw_std) <= 0.0:
            raise ValueError("raw_std must be finite and > 0")
        pm, rs = float(pred_mean), float(raw_std)
        rec = (state.self_model.get("predictive_cal") or {}).get(str(stream_id).strip())
        if not self._predictive_calibration_enabled or not rec:
            mean, std = pm, rs
        else:
            mean = pm + float(rec.get("bias", 0.0))
            std = max(1e-6, rs * float(rec.get("scale", 1.0)))
        half90 = 1.6448536269514722 * std
        return {"mean": mean, "std": std, "lo90": mean - half90, "hi90": mean + half90}

    def predictive_calibration_report(self, state, stream_id):
        """Return prequential NLL, PIT mean, PIT variance around 0.5, and 90% predictive coverage for `stream_id`."""
        rec = (state.self_model.get("predictive_cal") or {}).get(str(stream_id).strip())
        if not rec or int(rec["n"]) == 0:
            return {"n": 0, "preq_nll": 0.0, "pit_mean": 0.5, "pit_var": 0.0, "coverage90": 0.0}
        w_sum = max(1e-9, float(rec["w_sum"]))
        return {
            "n": int(rec["n"]),
            "preq_nll": float(rec["w_nll"]) / w_sum,
            "pit_mean": float(rec["w_pit"]) / w_sum,
            "pit_var": float(rec.get("w_pit_var", 0.0)) / w_sum,
            "coverage90": float(rec["w_cov90"]) / w_sum,
        }

    def epistemic_audit(self, state, probes, min_evidence=5):
        """Partition `probes` into `known` vs `unknown` with gap reasons across all internal epistemic stores."""
        if isinstance(min_evidence, bool) or not isinstance(min_evidence, int) or min_evidence <= 0:
            raise ValueError("min_evidence must be a positive integer")
        min_ev = int(min_evidence)
        probe_list = list(dict.fromkeys(str(p) for p in probes))
        if not self._epistemic_awareness_enabled:
            return {
                "known": list(probe_list),
                "unknown": [],
                "reasons": {p: "unverified_assumed_known" for p in probe_list},
            }

        sm = state.self_model or {}
        unc_stats = sm.get("uncertainty_stats") or {}
        cal_doms = sm.get("calibration_domains") or {}
        pred_cal = sm.get("predictive_cal") or {}
        tok_counts = (sm.get("grounded_symbols") or {}).get("tok_counts") or {}
        neg_words = {"not", "no", "never", "without"}

        def _exact_tokens(text):
            return set(re.findall(r"[a-z0-9_]+", str(text).lower()))

        known = []
        unknown = []
        reasons = {}
        for raw_p in probe_list:
            p = raw_p.strip()
            if not p:
                unknown.append(raw_p)
                reasons[raw_p] = "empty_probe"
                continue

            # 1. Revoked overconfident domain takes precedence
            if p in cal_doms and not self.domain_authorized(state, p):
                unknown.append(raw_p)
                reasons[raw_p] = "revoked_overconfident"
                continue

            p_toks = _exact_tokens(p)
            p_neg = bool(p_toks & neg_words)

            # 2. Beliefs in SQLite (exact proposition token coverage, limit=500 to avoid filler eviction)
            belief_hits = [
                b for b in self.store.search_beliefs(p, limit=500)
                if p_toks and p_toks.issubset(_exact_tokens(b.get("proposition", "")))
                and (bool(_exact_tokens(b.get("proposition", "")) & neg_words) == p_neg)
            ]
            if any(b.get("status") == "retracted" for b in belief_hits):
                unknown.append(raw_p)
                reasons[raw_p] = "retracted"
                continue
            if any(b.get("status") == "contradicted" for b in belief_hits):
                unknown.append(raw_p)
                reasons[raw_p] = "contradicted"
                continue

            # 3. Sufficient evidence in uncertainty_stats, predictive_cal, or calibration_domains
            ev_n = 0
            if p in unc_stats:
                ev_n = max(ev_n, int(unc_stats[p].get("n", 0)))
            if p in pred_cal:
                ev_n = max(ev_n, int(pred_cal[p].get("n", 0)))
            if p in cal_doms and self.domain_authorized(state, p):
                ev_n = max(ev_n, int(cal_doms[p].get("n", 0)))

            # 4. Grounded symbol token counts + entropy/purity check
            toks = self._tokenize_grounding(p)
            ambiguous_symbol = False
            if toks and all(t in tok_counts for t in toks):
                tok_min = min(sum(tok_counts[t].values()) for t in toks)
                if int(tok_min) >= min_ev:
                    pred = self.predict_consequence(state, p)
                    probs = pred.get("probabilities") or {}
                    if len(probs) >= 2 and max(probs.values()) < 0.65:
                        ambiguous_symbol = True
                    else:
                        ev_n = max(ev_n, int(tok_min))
                else:
                    ev_n = max(ev_n, int(tok_min))

            # 5. Verified memory facts (confidence >= 0.5, exact token coverage, negation parity)
            fact_hits = [
                f for f in self.store.spontaneous_recall(p, current_tick=state.tick, limit=10, enabled=True)
                if float(f.get("confidence", 0.0)) >= 0.5
                and p_toks and p_toks.issubset(_exact_tokens(f.get("statement", "")))
                and (bool(_exact_tokens(f.get("statement", "")) & neg_words) == p_neg)
            ]
            has_fact = bool(fact_hits)
            has_verified_belief = any(b.get("status") == "verified" for b in belief_hits)

            if ev_n >= min_ev or has_fact or has_verified_belief:
                known.append(raw_p)
                reasons[raw_p] = "verified"
            elif ambiguous_symbol:
                unknown.append(raw_p)
                reasons[raw_p] = "ambiguous_evidence"
            elif ev_n > 0 or belief_hits:
                unknown.append(raw_p)
                reasons[raw_p] = "under_evidenced"
            else:
                unknown.append(raw_p)
                reasons[raw_p] = "unseen"

        return {"known": known, "unknown": unknown, "reasons": reasons}

    @staticmethod
    def _validate_candidate_scores(candidate_scores):
        if not isinstance(candidate_scores, dict) or not candidate_scores:
            raise ValueError("candidate_scores must be a non-empty dict")
        clean = {}
        for k, v in candidate_scores.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError("candidate_scores values must be finite numbers")
            clean[str(k)] = float(v)
        return clean

    def _metacog_features(self, state, context, candidate_scores=None, probe=None):
        """Extract normalized internal uncertainty features: `[1.0, low_margin, is_unknown, 1 - top_prob]`."""
        p_probe = str(probe if probe is not None else context)
        audit = self.epistemic_audit(state, [p_probe], min_evidence=5)
        is_unknown = 1.0 if p_probe in audit["unknown"] else 0.0

        if candidate_scores is not None:
            clean = self._validate_candidate_scores(candidate_scores)
            raw_vals = list(clean.values())
            if len(raw_vals) == 1:
                top_p = self._validate_prob(raw_vals[0]) if 0.0 <= raw_vals[0] <= 1.0 else 1.0
                margin = 1.0
                top_conf = self.calibrate_confidence(state, context, top_p)
            else:
                if any(v < 0.0 or v > 1.0 for v in raw_vals):
                    m = max(raw_vals)
                    exps = [math.exp(max(-50.0, v - m)) for v in raw_vals]
                    z = sum(exps)
                    probs = sorted((e / z for e in exps), reverse=True)
                else:
                    probs = sorted(raw_vals, reverse=True)
                top = probs[0]
                second = probs[1]
                margin = max(0.0, min(1.0, top - second))
                top_conf = self.calibrate_confidence(state, context, max(0.0, min(1.0, top)))
        else:
            margin = 0.0
            top_conf = 0.5
        return [1.0, 1.0 - margin, is_unknown, 1.0 - top_conf]

    def predict_own_error(self, state, context, candidate_scores=None, probe=None):
        """Predict pre-commit error probability in [0, 1] from internal epistemic state & learned meta-weights."""
        if not self._metacognition_enabled:
            return 0.0
        feats = self._metacog_features(state, context, candidate_scores=candidate_scores, probe=probe)
        mc = (state.self_model.get("metacog_model") or {}).get(str(context).strip())
        if mc and int(mc.get("n", 0)) > 0 and isinstance(mc.get("w"), list) and len(mc["w"]) == 4:
            w = [float(x) for x in mc["w"]]
        else:
            w = [0.0, 0.0, 0.0, 0.0]
        z = sum(wi * fi for wi, fi in zip(w, feats))
        return self._sigmoid(z)

    def metacognitive_observe(self, state, context, observations):
        """Update online logistic meta-error predictor from `(probe, candidate_scores, actual_error)` tuples via 2PC."""
        ckey = str(context).strip()
        if not ckey:
            raise ValueError("context must be non-empty")
        if isinstance(observations, tuple) and len(observations) == 3 and not isinstance(observations[0], (list, tuple)):
            obs_list = [observations]
        elif isinstance(observations, (list, tuple)) and observations:
            obs_list = list(observations)
        else:
            raise ValueError("observations must be a non-empty list of (probe, candidate_scores, actual_error)")

        clean = []
        for item in obs_list:
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                raise ValueError("each observation must be (probe, candidate_scores, actual_error)")
            probe, scores, actual_err = item
            if scores is not None:
                self._validate_candidate_scores(scores)
            if not (isinstance(actual_err, bool) or (isinstance(actual_err, int) and actual_err in (0, 1))):
                raise ValueError("actual_error must be bool or 0/1")
            clean.append((probe, scores, bool(actual_err)))

        if not self._metacognition_enabled:
            return state

        def _meta_work(cur_st, _ctx):
            new_sm = dict(cur_st.self_model)
            models = {k: dict(v) for k, v in (new_sm.get("metacog_model") or {}).items()}
            next_seq = max((int(v.get("last_seq", 0)) for v in models.values()), default=0) + 1
            rec = dict(models.get(ckey) or {"w": [0.0, 0.0, 0.0, 0.0], "g": [0.05, 0.05, 0.05, 0.05], "n": 0, "last_seq": next_seq})
            w = [float(x) for x in rec["w"]]
            g = [float(x) for x in rec["g"]]
            n = int(rec["n"])

            for probe, scores, err_bool in clean:
                feats = self._metacog_features(cur_st, ckey, candidate_scores=scores, probe=probe)
                p_hat = self._sigmoid(sum(wi * fi for wi, fi in zip(w, feats)))
                y = 1.0 if err_bool else 0.0
                diff = p_hat - y
                for i in range(4):
                    grad = max(-5.0, min(5.0, diff * feats[i] + 1e-3 * w[i]))
                    g[i] = max(1e-4, 0.99 * g[i] + 0.01 * grad * grad)
                    w[i] = max(-8.0, min(8.0, w[i] - (0.08 / math.sqrt(g[i])) * grad))
                n += 1

            models[ckey] = {"w": w, "g": g, "n": n, "last_seq": next_seq}
            if len(models) > 256:
                keep = sorted(models.keys(), key=lambda k: (int(models[k].get("last_seq", 0)), k))[-256:]
                models = {k: models[k] for k in keep}
            new_sm["metacog_model"] = models
            return State(
                drives=cur_st.drives,
                memory_ref=cur_st.memory_ref,
                self_model=new_sm,
                goal_queue=cur_st.goal_queue,
                tick=cur_st.tick + 1,
                seed=cur_st.seed,
            )

        return self.step_transaction(state, _meta_work, name="metacognitive_observe")

    def metacognitive_commit(self, state, context, candidate_scores, probe=None, error_threshold=None):
        """Predict own error before committing; abstain if predicted error exceeds `error_threshold` (or reflected policy)."""
        clean = self._validate_candidate_scores(candidate_scores)
        if error_threshold is None:
            error_threshold = self._safe_reflection_policy(state)["metacog_error_threshold"]
        thresh = self._validate_prob(error_threshold)
        best_act = max(sorted(clean.keys()), key=lambda k: clean[k])
        p_err = self.predict_own_error(state, context, candidate_scores=clean, probe=probe)
        if self._metacognition_enabled and p_err > thresh:
            return {"committed": False, "action": "abstain_high_error_risk", "predicted_error": p_err}
        return {"committed": True, "action": best_act, "predicted_error": p_err}

    def self_model_observe(self, state, observations):
        """Record own `(context, action)` outputs via 2PC into hierarchical Dirichlet policy tracker."""
        if (
            isinstance(observations, (list, tuple))
            and len(observations) == 2
            and isinstance(observations[0], str)
            and isinstance(observations[1], str)
        ):
            obs_list = [observations]
        elif isinstance(observations, (list, tuple)) and observations:
            obs_list = list(observations)
        else:
            raise ValueError("observations must be (context, action) or non-empty list of (str, str) pairs")

        clean = []
        for item in obs_list:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError("each observation must be (context, action)")
            raw_c, raw_a = item
            if not isinstance(raw_c, str) or not isinstance(raw_a, str):
                raise ValueError("context and action must be non-empty strings")
            c, a = raw_c.strip(), raw_a.strip()
            if not c or not a:
                raise ValueError("context and action must be non-empty strings")
            clean.append((c, a))

        if not self._self_modeling_enabled:
            return state

        def _sm_work(cur_st, _ctx):
            new_sm = dict(cur_st.self_model)
            sp = dict(new_sm.get("self_policy_dist") or {})
            ctx_counts = {k: dict(v) for k, v in (sp.get("contexts") or {}).items()}
            glob_counts = dict(sp.get("global") or {})
            seq_map = dict(sp.get("last_seq") or {})
            next_seq = max((int(v) for v in seq_map.values()), default=0)

            for c, a in clean:
                next_seq += 1
                cc = {
                    ak: float(av) * 0.992
                    for ak, av in (ctx_counts.get(c) or {}).items()
                    if float(av) * 0.992 >= 1e-4
                }
                cc[a] = cc.get(a, 0.0) + 1.0
                ctx_counts[c] = cc
                seq_map[c] = next_seq

            # Decay global once per batch and cap at 512 actions to avoid O(N*V) loop and unbounded growth
            g_decay = 0.996 ** min(len(clean), 200)
            glob_counts = {
                gk: float(gv) * g_decay
                for gk, gv in glob_counts.items()
                if float(gv) * g_decay >= 1e-4
            }
            for _c, a in clean:
                glob_counts[a] = glob_counts.get(a, 0.0) + 1.0
            if len(glob_counts) > 512:
                top_g = sorted(glob_counts.keys(), key=lambda k: (glob_counts[k], k), reverse=True)[:512]
                glob_counts = {k: glob_counts[k] for k in top_g}

            if len(ctx_counts) > 256:
                keep = sorted(ctx_counts.keys(), key=lambda k: (int(seq_map.get(k, 0)), k))[-256:]
                ctx_counts = {k: ctx_counts[k] for k in keep}
                seq_map = {k: seq_map[k] for k in keep}

            new_sm["self_policy_dist"] = {
                "contexts": ctx_counts,
                "global": glob_counts,
                "last_seq": seq_map,
            }
            return State(
                drives=cur_st.drives,
                memory_ref=cur_st.memory_ref,
                self_model=new_sm,
                goal_queue=cur_st.goal_queue,
                tick=cur_st.tick + 1,
                seed=cur_st.seed,
            )

        return self.step_transaction(state, _sm_work, name="self_model_observe")

    def predict_own_distribution(self, state, context, candidate_actions):
        """Predict own probability distribution `{action: prob}` over `candidate_actions` in `context`."""
        if not isinstance(context, str) or not context.strip():
            raise ValueError("context must be a non-empty string")
        if not isinstance(candidate_actions, (list, tuple)) or not candidate_actions:
            raise ValueError("candidate_actions must be a non-empty list or tuple of strings")
        actions = []
        seen = set()
        for raw_a in candidate_actions:
            if not isinstance(raw_a, str) or not raw_a.strip():
                raise ValueError("candidate_actions must contain non-empty strings")
            a = raw_a.strip()
            if a not in seen:
                seen.add(a)
                actions.append(a)
        if not self._self_modeling_enabled:
            u = 1.0 / len(actions)
            return {a: u for a in actions}

        sp = state.self_model.get("self_policy_dist") or {}
        cc = (sp.get("contexts") or {}).get(context.strip()) or {}
        glob = sp.get("global") or {}

        g_tot = sum(float(glob.get(a, 0.0)) for a in actions)
        K = float(len(actions))
        prior_strength = 0.5
        weights = {}
        for a in actions:
            p_glob = (float(glob.get(a, 0.0)) + 0.5) / (g_tot + 0.5 * K)
            weights[a] = float(cc.get(a, 0.0)) + prior_strength * p_glob
        w_tot = sum(weights.values())
        return {a: weights[a] / w_tot for a in actions}

    @staticmethod
    def _safe_reflection_policy(state):
        raw = (state.self_model or {}).get("reflection_policy")
        out = {"metacog_error_threshold": 0.35, "post_shift_bonus": 0.45}
        if not isinstance(raw, dict):
            return out
        t = raw.get("metacog_error_threshold")
        if not isinstance(t, bool) and isinstance(t, (int, float)) and math.isfinite(float(t)) and 0.0 < float(t) < 1.0:
            out["metacog_error_threshold"] = float(t)
        b = raw.get("post_shift_bonus")
        if not isinstance(b, bool) and isinstance(b, (int, float)) and math.isfinite(float(b)) and 0.0 <= float(b) <= 2.0:
            out["post_shift_bonus"] = float(b)
        return out

    def reflect_episode(self, state, episode_trace):
        """Post-episode, diagnose dominant failure mode, name one specific process change, and apply it via 2PC."""
        if not isinstance(episode_trace, (list, tuple)) or not episode_trace:
            raise ValueError("episode_trace must be a non-empty list of step dicts")
        rec_steps = []
        for step in episode_trace:
            if not isinstance(step, dict):
                raise ValueError("each episode_trace entry must be a dict")
            if "steps_to_recover" in step:
                sr = step["steps_to_recover"]
                if isinstance(sr, bool) or not isinstance(sr, (int, float)) or not math.isfinite(float(sr)) or float(sr) < 0.0:
                    raise ValueError("steps_to_recover must be a finite non-negative number")
                rec_steps.append(float(sr))
        if not self._reflection_enabled:
            return state, {"changed": False, "diagnosis": "disabled", "process_change": None}

        total = len(episode_trace)
        committed_steps = [s for s in episode_trace if s.get("committed")]
        commit_n = len(committed_steps)
        commit_errs = sum(1 for s in committed_steps if s.get("error"))
        commit_err_rate = (commit_errs / commit_n) if commit_n > 0 else 0.0
        abstain_rate = (total - commit_n) / total
        mean_rec = (sum(rec_steps) / len(rec_steps)) if rec_steps else 0.0

        report_box = {}

        def _reflect_work(cur_st, _ctx):
            cur_pol = self._safe_reflection_policy(cur_st)
            thresh = cur_pol["metacog_error_threshold"]
            bonus = cur_pol["post_shift_bonus"]
            rlog = list((cur_st.self_model or {}).get("reflection_log") or [])
            prev_changes = [e.get("process_change") for e in rlog[-2:] if isinstance(e, dict) and e.get("changed")]

            def _damped_step(target_change):
                opp = "raise_metacog_error_threshold" if target_change == "lower_metacog_error_threshold" else "lower_metacog_error_threshold"
                if len(prev_changes) >= 2 and prev_changes[-1] == opp and prev_changes[-2] == target_change:
                    return 0.0  # Halt oscillation after reversal cycle
                if prev_changes and prev_changes[-1] == opp:
                    return 0.06  # Damp step size on first reversal
                return 0.12

            diagnosis = "nominal"
            process_change = "no_change_nominal"
            changed = False
            if commit_n >= 3 and commit_err_rate > 0.25 and thresh > 0.12:
                step_sz = _damped_step("lower_metacog_error_threshold")
                if step_sz > 0.0:
                    diagnosis = "high_commit_error_rate"
                    process_change = "lower_metacog_error_threshold"
                    cur_pol["metacog_error_threshold"] = max(0.12, round(thresh - step_sz, 4))
                    changed = True
            elif mean_rec > 6.0 and bonus < 0.80 and commit_n == 0:
                diagnosis = "slow_regime_recovery"
                process_change = "raise_post_shift_bonus"
                cur_pol["post_shift_bonus"] = min(0.80, round(bonus + 0.15, 4))
                changed = True
            elif abstain_rate > 0.65 and commit_err_rate <= 0.10 and thresh < 0.65:
                step_sz = _damped_step("raise_metacog_error_threshold")
                if step_sz > 0.0:
                    diagnosis = "excessive_abstention"
                    process_change = "raise_metacog_error_threshold"
                    cur_pol["metacog_error_threshold"] = min(0.65, round(thresh + step_sz, 4))
                    changed = True
            elif mean_rec > 6.0 and bonus < 0.80:
                diagnosis = "slow_regime_recovery"
                process_change = "raise_post_shift_bonus"
                cur_pol["post_shift_bonus"] = min(0.80, round(bonus + 0.15, 4))
                changed = True

            report_box["report"] = {
                "changed": changed,
                "diagnosis": diagnosis,
                "process_change": process_change,
                "policy": dict(cur_pol),
                "commit_err_rate": commit_err_rate,
                "abstain_rate": abstain_rate,
            }
            new_sm = dict(cur_st.self_model)
            new_sm["reflection_policy"] = dict(cur_pol)
            rlog.append({"tick": int(cur_st.tick), "diagnosis": diagnosis, "process_change": process_change, "changed": changed})
            new_sm["reflection_log"] = rlog[-64:]
            return State(
                drives=cur_st.drives,
                memory_ref=cur_st.memory_ref,
                self_model=new_sm,
                goal_queue=cur_st.goal_queue,
                tick=cur_st.tick + 1,
                seed=cur_st.seed,
            )

        next_state = self.step_transaction(state, _reflect_work, name="reflect_episode")
        report = report_box["report"]
        if report["changed"]:
            self.events.publish(
                "reflection.process_changed",
                {"tick": state.tick, "diagnosis": report["diagnosis"], "change": report["process_change"]},
            )
        return next_state, report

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
