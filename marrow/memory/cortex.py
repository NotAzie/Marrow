"""Unified closed-loop MemoryCortex integrating all 20 Phase 5 memory capabilities in pure Python stdlib."""

import hashlib
import math

from marrow.memory.dynamics import (
    _STOP_STEMS,
    AssociativeHopfield,
    ConsolidationEngine,
    ForgettingPolicy,
    HybridRetriever,
    PrioritizedReplayBuffer,
    ReconsolidationEngine,
    SpreadingGraph,
    TemporalIndex,
    tokenize_stemmed,
)
from marrow.memory.integrity import (
    FalseMemoryDetector,
    IdentityConsistencyEngine,
    MemoryConfidenceModel,
    MemoryRepairEngine,
    payload_digest,
)
from marrow.memory.stores import (
    AutobiographicalMemory,
    ProceduralMemory,
    SensoryMemory,
    WorkingMemory,
    _chk_finite,
    _chk_json_clone,
    _chk_non_empty_str,
    _chk_tick,
    _chk_vec,
)


def _deterministic_text_vec(text, dim):
    """Map stemmed text deterministically onto an L2-normalized dense cue vector without touching Python random."""
    stems = tokenize_stemmed(text)
    vec = [0.0] * dim
    if not stems:
        vec[0] = 1.0
        return vec
    for tok in stems:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        for slot in range(4):
            byte_idx = slot * 4
            raw_idx = int.from_bytes(digest[byte_idx : byte_idx + 2], "big") % dim
            sign = 1.0 if (digest[byte_idx + 2] & 1) == 0 else -1.0
            mag = 0.5 + float(digest[byte_idx + 3]) / 255.0
            vec[raw_idx] += sign * mag
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 1e-12:
        vec[0] = 1.0
        return vec
    return [x / norm for x in vec]


def _chk_bool(val, name):
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a bool, got {val!r}")
    return val


def _chk_str_seq(val, name):
    if val is None:
        return []
    if isinstance(val, str) or not isinstance(val, (list, tuple)):
        raise ValueError(f"{name} must be a list or tuple of strings")
    return [str(x) for x in val if str(x)]


class MemoryCortex:
    """Closed-loop unified memory system coordinating sensory, working, episodic, semantic, procedural, autobiographical, and integrity subsystems."""

    def __init__(
        self,
        working_capacity=5,
        vsa_dim=64,
        seed=17,
        replay_alpha=0.6,
        decay_rate=0.5,
        lability_window=5,
    ):
        if isinstance(vsa_dim, bool) or not isinstance(vsa_dim, int) or vsa_dim < 4:
            raise ValueError("vsa_dim must be int >= 4")
        self.vsa_dim = int(vsa_dim)
        self.seed = _chk_tick(seed, "seed")
        self.sensory = SensoryMemory(capacity=32)
        self.working = WorkingMemory(capacity=working_capacity)
        self.procedural = ProceduralMemory()
        self.autobiography = AutobiographicalMemory()
        self.temporal = TemporalIndex()
        self.hopfield = AssociativeHopfield(dim=self.vsa_dim, beta=8.0, max_patterns=4096)
        self.spread = SpreadingGraph()
        self.retriever = HybridRetriever()
        self.replay = PrioritizedReplayBuffer(capacity=4096, alpha=replay_alpha)
        self.consolidator = ConsolidationEngine(min_support=2)
        self.forgetting = ForgettingPolicy(decay=decay_rate)
        self.reconsolidation = ReconsolidationEngine(lability_window=lability_window)
        self.false_detector = FalseMemoryDetector()
        self.confidence = MemoryConfidenceModel()
        self.repair_engine = MemoryRepairEngine()
        self.identity = IdentityConsistencyEngine()
        self.records = {}
        self.concepts = {}
        self.quarantined = {}
        self._last_consolidation = None

    def encode_text(self, text):
        return _deterministic_text_vec(text, self.vsa_dim)

    def perceive_sensory(
        self,
        modality,
        payload,
        tick,
        salience=1.0,
        promote_to_working=True,
        goal_relevance=0.5,
        chunk_key=None,
    ):
        _chk_bool(promote_to_working, "promote_to_working")
        text = str(payload.get("text", payload.get("summary", modality))) if isinstance(payload, dict) else str(payload)
        vec = _deterministic_text_vec(text, self.vsa_dim)
        item = self.sensory.observe(modality, payload if isinstance(payload, dict) else {"value": payload}, tick, salience=salience, vsa_vector=vec)
        wm_res = None
        evicted = None
        if promote_to_working and float(salience) >= 0.25:
            ck = chunk_key or f"{modality}:{item['item_id']}"
            wm_res, evicted = self.working.bind(
                chunk_key=ck,
                content=item["payload"],
                tick=tick,
                goal_relevance=goal_relevance,
                bound_ids=[item["item_id"]],
                vsa_vector=vec,
            )
        return {"sensory": item, "working": wm_res, "evicted": evicted}

    def record_episode(
        self,
        episode_id,
        tick,
        text,
        body=None,
        source="experience",
        prediction_error=0.0,
        salience=0.5,
        novelty=0.5,
        causal_refs=None,
        milestone=False,
        pinned=False,
        epoch="default",
        themes=None,
        corroborating_sources=None,
    ):
        eid = _chk_non_empty_str(episode_id, "episode_id")
        t = _chk_tick(tick, "tick")
        txt = _chk_non_empty_str(text, "text")
        src = _chk_non_empty_str(source, "source")
        pe = _chk_finite(prediction_error, "prediction_error", lo=0.0)
        sal = _chk_finite(salience, "salience", lo=0.0, hi=1.0)
        nov = _chk_finite(novelty, "novelty", lo=0.0, hi=1.0)
        is_mile = _chk_bool(milestone, "milestone")
        is_pin = _chk_bool(pinned, "pinned")
        crefs = _chk_str_seq(causal_refs, "causal_refs")
        corrobs = _chk_str_seq(corroborating_sources, "corroborating_sources")
        clean_body = _chk_json_clone(body, "body") if isinstance(body, dict) else {}
        if body is not None and not isinstance(body, dict):
            raise ValueError("body must be a dict or None")
        vec = _deterministic_text_vec(txt, self.vsa_dim)
        tick_lookup = {rid: rec["tick"] for rid, rec in self.records.items()}
        cand = {
            "id": eid,
            "tick": t,
            "kind": "episodic",
            "text": txt,
            "source": src,
            "body": clean_body,
            "causal_refs": crefs,
            "corroborating_sources": corrobs,
            "prediction_error": pe,
            "salience": sal,
            "confidence": 0.6,
            "importance": max(sal, 0.9 if is_mile else 0.3),
            "milestone": is_mile,
            "pinned": bool(is_pin or is_mile),
            "tampered": False,
            "retracted": False,
            "vsa_vector": vec,
        }
        cand["sha256"] = payload_digest(cand)
        screening = self.false_detector.inspect(
            cand,
            existing_records=list(self.records.values()),
            source_trust_fn=self.confidence.source_trust,
            tick_lookup=tick_lookup,
        )
        if not screening["accepted"]:
            cand["quarantine_flags"] = list(screening["flags"])
            self.quarantined[eid] = cand
            return {"stored": False, "record": cand, "screening": screening}

        # Validate temporal monotonicity BEFORE mutating `confidence` or `records`.
        prev_temp = self.temporal.get(eid)
        if prev_temp is not None and t < prev_temp["access_ticks"][-1]:
            raise ValueError(f"Non-monotonic access tick {t} < {prev_temp['access_ticks'][-1]} for {eid}")
        est = self.confidence.register_evidence(eid, src, supports=True, weight=1.0)
        for csrc in corrobs:
            if csrc != src:
                est = self.confidence.register_evidence(eid, csrc, supports=True, weight=1.0)
        cand["confidence"] = est["mean"]
        cand["sha256"] = payload_digest(cand)
        self.temporal.record_access(eid, t, stability=12.0 if is_mile else 10.0)
        self.records[eid] = cand
        self.hopfield.store(eid, vec)
        self.replay.push(eid, prediction_error=pe, salience=sal, novelty=nov, tick=t)
        mrec = self.confidence._memories[eid]
        self.reconsolidation.register_memory(eid, alpha=mrec["alpha"], beta=mrec["beta"], content_hash=cand["sha256"], tick=t)
        for cref in crefs:
            if cref in self.records:
                self.spread.add_link(cref, eid, weight=0.75, relation="causal")
        for slot in self.working.snapshot(t)[:2]:
            for bid in slot.get("bound_ids", []):
                if bid in self.records:
                    self.spread.add_link(bid, eid, weight=0.4, relation="wm_coactive")

        auto_entry = None
        if is_mile:
            auto_entry = self.autobiography.record(
                tick=t,
                kind="milestone",
                summary=txt,
                epoch=epoch,
                themes=themes or tokenize_stemmed(txt)[:4],
                causal_refs=crefs,
                milestone=True,
                importance=cand["importance"],
            )
        return {"stored": True, "record": dict(cand), "screening": screening, "autobiography": auto_entry}

    def record_semantic(
        self,
        fact_id,
        statement,
        tick,
        source="experience",
        confidence=0.8,
        pinned=False,
        corroborating_sources=None,
    ):
        fid = _chk_non_empty_str(fact_id, "fact_id")
        stmt = _chk_non_empty_str(statement, "statement")
        t = _chk_tick(tick, "tick")
        src = _chk_non_empty_str(source, "source")
        init_conf = _chk_finite(confidence, "confidence", lo=0.0, hi=1.0)
        is_pin = _chk_bool(pinned, "pinned")
        corrobs = _chk_str_seq(corroborating_sources, "corroborating_sources")
        vec = _deterministic_text_vec(stmt, self.vsa_dim)
        cand = {
            "id": fid,
            "tick": t,
            "kind": "semantic",
            "text": stmt,
            "source": src,
            "body": {"statement": stmt},
            "corroborating_sources": corrobs,
            "confidence": init_conf,
            "importance": init_conf,
            "milestone": False,
            "pinned": is_pin,
            "tampered": False,
            "retracted": False,
            "vsa_vector": vec,
        }
        cand["sha256"] = payload_digest(cand)
        screening = self.false_detector.inspect(
            cand,
            existing_records=list(self.records.values()),
            source_trust_fn=self.confidence.source_trust,
        )
        if not screening["accepted"]:
            cand["quarantine_flags"] = list(screening["flags"])
            self.quarantined[fid] = cand
            return {"stored": False, "record": cand, "screening": screening}

        prev_temp = self.temporal.get(fid)
        if prev_temp is not None and t < prev_temp["access_ticks"][-1]:
            raise ValueError(f"Non-monotonic access tick {t} < {prev_temp['access_ticks'][-1]} for {fid}")
        alpha0 = 1.0 + 3.0 * init_conf
        beta0 = 1.0 + 3.0 * (1.0 - init_conf)
        self.confidence.register_evidence(fid, src, supports=(init_conf >= 0.5), weight=max(0.5, abs(init_conf - 0.5) * 4.0))
        for csrc in corrobs:
            if csrc != src:
                self.confidence.register_evidence(fid, csrc, supports=True, weight=1.0)
        self.temporal.record_access(fid, t, stability=20.0)
        self.records[fid] = cand
        self.hopfield.store(fid, vec)
        self.reconsolidation.register_memory(fid, alpha=alpha0, beta=beta0, content_hash=cand["sha256"], tick=t)
        return {"stored": True, "record": dict(cand), "screening": screening}

    def record_procedure(self, name, preconditions, steps, effects, tick=0, success=None, steps_taken=None, skill_id=None):
        entry = self.procedural.register(name, preconditions, steps, effects, tick=tick, skill_id=skill_id)
        if success is not None:
            _chk_bool(success, "success")
            taken = float(len(steps)) if steps_taken is None else _chk_finite(steps_taken, "steps_taken", lo=0.0)
            entry = self.procedural.record_outcome(entry["skill_id"], success, taken, tick)
        return entry

    def retrieve(
        self,
        query_text,
        current_tick,
        top_k=5,
        open_lability=True,
        include_episodes=True,
        include_semantic=True,
        cue_vector=None,
    ):
        t_now = _chk_tick(current_tick, "current_tick")
        lim = _chk_tick(top_k, "top_k")
        _chk_bool(open_lability, "open_lability")
        if lim == 0:
            return []
        q_vec = _chk_vec(cue_vector, "cue_vector") if cue_vector is not None else _deterministic_text_vec(query_text, self.vsa_dim)
        allowed = set()
        if include_episodes:
            allowed.add("episodic")
        if include_semantic:
            allowed.update(("semantic", "abstraction"))
        pool = [r for r in self.records.values() if r.get("kind") in allowed]
        q_stems = {s for s in tokenize_stemmed(query_text) if s not in _STOP_STEMS} or set(tokenize_stemmed(query_text))

        def _conf_fn(rid):
            rec = self.records.get(rid)
            if rid in self.confidence._memories:
                return self.confidence.estimate(rid, elapsed_ticks=max(0, t_now - int(rec["tick"])))["mean"]
            return _chk_finite(rec.get("confidence", 0.5), "confidence", lo=0.0, hi=1.0) if rec is not None else 0.5

        # Rank all eligible pool candidates BEFORE false-memory / DRM filtering so lures do not starve valid hits.
        hits = self.retriever.score(
            query_text=query_text,
            docs=pool,
            current_tick=t_now,
            query_vec=q_vec,
            temporal=self.temporal,
            hopfield=self.hopfield,
            spread_graph=self.spread,
            confidence_fn=_conf_fn,
            top_k=len(pool),
            exclude_tampered=True,
        )
        verified_hits = []
        for h in hits:
            rid = h["id"]
            rec = self.records[rid]
            doc_stems = {s for s in tokenize_stemmed(rec["text"]) if s not in _STOP_STEMS}
            overlap = float(len(q_stems & doc_stems)) / float(max(1, len(q_stems))) if q_stems else 0.0
            check = self.false_detector.inspect(
                rec,
                source_trust_fn=self.confidence.source_trust,
                assoc_similarity=h["dense"],
                literal_overlap=overlap,
            )
            h["false_memory_check"] = check
            h["confidence_interval"] = self.confidence.estimate(rid, elapsed_ticks=max(0, t_now - int(rec["tick"])))
            if check["verdict"] == "false_memory":
                continue
            if open_lability:
                self.temporal.record_access(rid, t_now)
                self.reconsolidation.mark_retrieved(rid, t_now)
            verified_hits.append(h)
            if len(verified_hits) >= lim:
                break
        return verified_hits

    def reconsolidate(self, mem_id, tick, supports, evidence_weight, source_id, prediction_error=0.0, note=""):
        t = _chk_tick(tick, "tick")
        mid = _chk_non_empty_str(mem_id, "mem_id")
        _chk_bool(supports, "supports")
        ew = _chk_finite(evidence_weight, "evidence_weight", lo=0.0, hi=20.0)
        pe = _chk_finite(prediction_error, "prediction_error", lo=0.0, hi=1.0)
        src = _chk_non_empty_str(source_id, "source_id")
        if mid not in self.records:
            raise KeyError(f"Unknown memory id: {mid}")
        trust = self.confidence.source_trust(src)
        if trust < self.false_detector.low_source_threshold:
            return {"updated": False, "status": "rejected_untrusted_source", "mem_id": mid, "source_trust": trust}
        res = self.reconsolidation.apply_evidence(
            mem_id=mid,
            tick=t,
            supports_claim=supports,
            evidence_weight=ew * trust,
            source_id=src,
            prediction_error=pe,
            note=note,
        )
        if res["updated"]:
            est = self.confidence.register_evidence(mid, src, supports=supports, weight=ew)
            rec = self.records[mid]
            rec["confidence"] = est["mean"]
            rec["retracted"] = rec["confidence"] < 0.35
            rec["tick"] = max(int(rec["tick"]), t)
            rec["sha256"] = payload_digest(rec)
            # Synchronize canonical payload hash back onto ReconsolidationEngine audit tail.
            r_rec = self.reconsolidation._records.get(mid)
            if r_rec is not None:
                r_rec["content_hash"] = rec["sha256"]
                r_rec["revisions"][-1]["new_hash"] = rec["sha256"]
        return res

    def consolidate_sleep(self, current_tick, batch_size=24, min_support=2):
        t = _chk_tick(current_tick, "current_tick")
        # Require cryptographic digest validity before allowing any stored episode into CLS sleep replay.
        episodes = [
            r for r in self.records.values()
            if r.get("kind") == "episodic"
            and isinstance(r.get("sha256"), str)
            and r["sha256"].strip()
            and r["sha256"] == payload_digest(r)
        ]
        report = self.consolidator.consolidate(
            episodes=episodes,
            replay_buffer=self.replay,
            batch_size=batch_size,
            seed=self.seed + t,
            min_support=min_support,
        )
        for c in report["concepts"]:
            self.concepts[c["concept_id"]] = c
        promoted_ids = []
        valid_abstractions = set()
        for abs_item in report["abstractions"]:
            sid = abs_item["schema_id"]
            if sid not in self.records:
                res = self.record_semantic(
                    fact_id=sid,
                    statement=abs_item["statement"],
                    tick=t,
                    source="consolidation",
                    confidence=min(0.95, 0.55 + 0.1 * float(abs_item["support"])),
                )
                if res["stored"]:
                    self.records[sid]["kind"] = "abstraction"
                    self.records[sid]["sha256"] = payload_digest(self.records[sid])
                    if sid in self.reconsolidation._records:
                        h = self.records[sid]["sha256"]
                        self.reconsolidation._records[sid]["content_hash"] = h
                        self.reconsolidation._records[sid]["revisions"][-1]["new_hash"] = h
                    promoted_ids.append(sid)
                    valid_abstractions.add(sid)
            else:
                valid_abstractions.add(sid)
        kept_edges = []
        for edge in report["assoc_edges"]:
            if edge["src"] in self.records and edge["dst"] in self.records:
                self.spread.add_link(edge["src"], edge["dst"], weight=edge["weight"], relation=edge["relation"])
                kept_edges.append(edge)
        for abs_item in report["abstractions"]:
            sid = abs_item["schema_id"]
            if sid not in valid_abstractions:
                continue
            for eid in abs_item["episode_ids"]:
                if eid in self.records and sid in self.records:
                    self.spread.add_link(eid, sid, weight=0.85, relation="instantiates")
        report["assoc_edges"] = kept_edges
        report["promoted_ids"] = promoted_ids
        self._last_consolidation = report
        return report

    def forget_pass(self, current_tick, capacity_cap=None):
        t = _chk_tick(current_tick, "current_tick")
        all_recs = list(self.records.values())
        ev = self.forgetting.evaluate(all_recs, current_tick=t, temporal=self.temporal, capacity_cap=capacity_cap)
        for pid in ev["pruned_ids"]:
            self.records.pop(pid, None)
            self.temporal.remove(pid)
            self.hopfield.remove(pid)
            self.replay.remove(pid)
            self.confidence._memories.pop(pid, None)
            self.reconsolidation._records.pop(pid, None)
        self.spread.prune_nodes(set(self.records.keys()))
        return ev

    def verify_and_repair(self, current_tick=0, fts_store=None, backup_records=None):
        _ = _chk_tick(current_tick, "current_tick")
        rep = self.repair_engine.repair(
            list(self.records.values()),
            spread_graph=self.spread,
            backup_records=backup_records,
            fts_store=fts_store,
        )
        new_records = {}
        for r in rep["repaired_records"]:
            new_records[r["id"]] = r
        self.records = new_records
        for qid in rep["quarantined_ids"] + rep["deduped_ids"]:
            self.temporal.remove(qid)
            self.hopfield.remove(qid)
            self.replay.remove(qid)
            self.confidence._memories.pop(qid, None)
            self.reconsolidation._records.pop(qid, None)
        self.spread.prune_nodes(set(self.records.keys()))
        auto_status = self.autobiography.verify_chain()
        rep["autobiography_valid"] = auto_status["valid"]
        return rep

    def commit_identity(self, traits, tick, store=None, session_id="default"):
        return self.identity.commit_identity(traits, tick=tick, store=store, session_id=session_id)

    def check_identity(self, claim_text="", traits_delta=None, tick=0, claimed_digest=None):
        return self.identity.check_claim(claim_text=claim_text, traits_delta=traits_delta, tick=tick, claimed_digest=claimed_digest)

    def calibrate_confidence(self, mem_id, outcome_true):
        return self.confidence.record_verification(mem_id, outcome_true)

    def summary(self, current_tick=None):
        cal = self.confidence.calibration_metrics()
        auto_stat = self.autobiography.verify_chain()
        return {
            "vsa_dim": self.vsa_dim,
            "record_count": len(self.records),
            "episodic_count": sum(1 for r in self.records.values() if r.get("kind") == "episodic"),
            "semantic_count": sum(1 for r in self.records.values() if r.get("kind") in ("semantic", "abstraction")),
            "concept_count": len(self.concepts),
            "procedural_count": len(self.procedural._skills),
            "autobiography_count": auto_stat.get("length", 0),
            "autobiography_valid": auto_stat["valid"],
            "quarantined_count": len(self.quarantined),
            "working_slots": len(self.working._slots),
            "sensory_items": len(self.sensory._items) if current_tick is None else len(self.sensory.active(current_tick)),
            "calibration": cal,
        }

    def export_state(self):
        return {
            "vsa_dim": self.vsa_dim,
            "seed": self.seed,
            "sensory": self.sensory.export_state(),
            "working": self.working.export_state(),
            "procedural": self.procedural.export_state(),
            "autobiography": self.autobiography.export_state(),
            "temporal": self.temporal.export_state(),
            "hopfield": self.hopfield.export_state(),
            "spread": self.spread.export_state(),
            "replay": self.replay.export_state(),
            "reconsolidation": self.reconsolidation.export_state(),
            "confidence": self.confidence.export_state(),
            "identity": self.identity.export_state(),
            "records": _chk_json_clone(self.records, "records"),
            "concepts": _chk_json_clone(self.concepts, "concepts"),
            "quarantined": _chk_json_clone(self.quarantined, "quarantined"),
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("MemoryCortex state must be a dict")
        dim = data.get("vsa_dim", 64)
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 4:
            raise ValueError("Invalid vsa_dim")
        seed = _chk_tick(data.get("seed", 17), "seed")
        # Atomic staging into fresh sub-objects before committing any change to `self`.
        staged = MemoryCortex(
            working_capacity=self.working.capacity,
            vsa_dim=dim,
            seed=seed,
            replay_alpha=self.replay.alpha,
            decay_rate=self.forgetting.decay,
            lability_window=self.reconsolidation.lability_window,
        )
        staged.sensory.load_state(data.get("sensory", {}))
        staged.working.load_state(data.get("working", {}))
        staged.procedural.load_state(data.get("procedural", {}))
        staged.autobiography.load_state(data.get("autobiography", {}))
        staged.temporal.load_state(data.get("temporal", {}))
        staged.hopfield.load_state(data.get("hopfield", {}))
        staged.spread.load_state(data.get("spread", {}))
        staged.replay.load_state(data.get("replay", {}))
        staged.reconsolidation.load_state(data.get("reconsolidation", {}))
        staged.confidence.load_state(data.get("confidence", {}))
        staged.identity.load_state(data.get("identity", {}))
        raw_recs = data.get("records", {})
        if not isinstance(raw_recs, dict):
            raise ValueError("Invalid records dict")
        loaded_recs = {}
        for rid, rec in raw_recs.items():
            if not isinstance(rec, dict):
                raise ValueError("Record must be a dict")
            rid_str = _chk_non_empty_str(rid, "record_key")
            rec_id = _chk_non_empty_str(rec.get("id"), "rec.id")
            if rec_id != rid_str:
                raise ValueError(f"Record id mismatch: key={rid_str} rec.id={rec_id}")
            _ = _chk_non_empty_str(rec.get("kind"), "rec.kind")
            if not isinstance(rec.get("text"), str):
                raise ValueError(f"Record text must be str for {rid_str}")
            if not isinstance(rec.get("source"), str):
                raise ValueError(f"Record source must be str for {rid_str}")
            _ = _chk_tick(rec.get("tick"), "tick")
            _ = _chk_finite(rec.get("confidence", 0.5), "confidence", lo=0.0, hi=1.0)
            if "sha256" in rec and rec["sha256"] is not None and not isinstance(rec["sha256"], str):
                raise ValueError(f"Record sha256 must be str for {rid_str}")
            if rec.get("vsa_vector") is not None:
                vec = _chk_vec(rec["vsa_vector"], "vsa_vector")
                if len(vec) != dim:
                    raise ValueError(f"Record vsa_vector dim mismatch for {rid_str}")
            loaded_recs[rid_str] = _chk_json_clone(rec, f"records[{rid}]")
        raw_concepts = data.get("concepts", {})
        if not isinstance(raw_concepts, dict):
            raise ValueError("Invalid concepts dict")
        loaded_concepts = {str(k): _chk_json_clone(v, f"concepts[{k}]") for k, v in raw_concepts.items()}
        raw_q = data.get("quarantined", {})
        if not isinstance(raw_q, dict):
            raise ValueError("Invalid quarantined dict")
        loaded_q = {str(k): _chk_json_clone(v, f"quarantined[{k}]") for k, v in raw_q.items()}

        self.vsa_dim = staged.vsa_dim
        self.seed = staged.seed
        self.sensory = staged.sensory
        self.working = staged.working
        self.procedural = staged.procedural
        self.autobiography = staged.autobiography
        self.temporal = staged.temporal
        self.hopfield = staged.hopfield
        self.spread = staged.spread
        self.replay = staged.replay
        self.reconsolidation = staged.reconsolidation
        self.confidence = staged.confidence
        self.identity = staged.identity
        self.records = loaded_recs
        self.concepts = loaded_concepts
        self.quarantined = loaded_q
