"""Comprehensive unit, integration, adversarial, ablation, calibration, stress, and benchmark tests for Phase 5 Memory."""

import math
import tempfile
import time
import unittest
from pathlib import Path

from marrow.memory.cortex import MemoryCortex
from marrow.memory.dynamics import (
    AssociativeHopfield,
    ConsolidationEngine,
    ForgettingPolicy,
    HybridRetriever,
    PrioritizedReplayBuffer,
    ReconsolidationEngine,
    SpreadingGraph,
    TemporalIndex,
    base_level_activation,
    ebbinghaus_retention,
)
from marrow.memory.integrity import (
    FalseMemoryDetector,
    IdentityConsistencyEngine,
    MemoryConfidenceModel,
    MemoryRepairEngine,
    payload_digest,
)
from marrow.memory.sqlite_store import open_store
from marrow.memory.stores import (
    AutobiographicalMemory,
    ProceduralMemory,
    SensoryMemory,
    WorkingMemory,
)
from marrow.runtime.kernel import RuntimeKernel


class TestMemoryStores(unittest.TestCase):
    def test_sensory_modality_decay_differentiation_and_bounds(self):
        sm = SensoryMemory(capacity=4)
        sm.observe("iconic", {"obj": "flash"}, tick=0, salience=0.9)
        sm.observe("echoic", {"tok": "tone"}, tick=0, salience=0.9)
        at_3 = {it["modality"]: it["activation"] for it in sm.active(3)}
        self.assertGreater(at_3["echoic"], at_3["iconic"])
        self.assertAlmostEqual(at_3["iconic"], 0.9 * math.exp(-3.0 / 2.0), places=5)
        self.assertAlmostEqual(at_3["echoic"], 0.9 * math.exp(-3.0 / 8.0), places=5)
        for bad in (float("nan"), float("inf"), True, -0.1, 1.5):
            with self.assertRaises(ValueError):
                sm.observe("iconic", {"x": 1}, tick=4, salience=bad)

    def test_working_memory_chunking_and_salience_eviction(self):
        wm = WorkingMemory(capacity=3, refresh_decay=0.1)
        wm.bind("chunk_a", {"step": 1}, tick=0, goal_relevance=0.9, bound_ids=["s1"])
        # Chunk merge updates bound_ids without consuming another slot.
        slot, ev = wm.bind("chunk_a", {"step": 2}, tick=1, goal_relevance=0.9, bound_ids=["s2"])
        self.assertIsNone(ev)
        self.assertEqual(slot["bound_ids"], ["s1", "s2"])
        wm.bind("chunk_b", {"step": 1}, tick=1, goal_relevance=0.1, bound_ids=["s3"])
        wm.bind("chunk_c", {"step": 1}, tick=2, goal_relevance=0.8, bound_ids=["s4"])
        # Overflow at cap=3 evicts lowest priority chunk (`chunk_b`, relevance=0.1).
        _, evicted = wm.bind("chunk_d", {"step": 1}, tick=3, goal_relevance=0.7, bound_ids=["s5"])
        self.assertIsNotNone(evicted)
        self.assertEqual(evicted["chunk_key"], "chunk_b")
        self.assertEqual(len(wm.snapshot(3)), 3)

    def test_procedural_automaticity_improves_and_deautomatizes_on_fault(self):
        pm = ProceduralMemory()
        reg = pm.register("calibrate_probe", ["probe", "bench"], ["align", "measure", "commit"], ["calibrated"], tick=0)
        sid = reg["skill_id"]
        for t in range(1, 6):
            cur = pm.record_outcome(sid, success=True, steps_taken=max(1.0, 5.0 - 0.5 * t), tick=t)
        self.assertGreater(cur["automaticity"], 0.75)
        self.assertLess(cur["steps_ema"], 3.6)
        faulted = pm.record_outcome(sid, success=False, steps_taken=6.0, tick=6)
        self.assertLess(faulted["automaticity"], cur["automaticity"] * 0.5)
        ranked = pm.match(["probe", "bench"])
        self.assertEqual(ranked[0]["skill_id"], sid)

        exported = pm.export_state()
        exported["skills"][0]["steps"] = ["hijacked"]
        pm2 = ProceduralMemory()
        with self.assertRaises(ValueError):
            pm2.load_state(exported)

    def test_autobiographical_hash_chain_and_tamper_detection(self):
        am = AutobiographicalMemory()
        am.record(tick=10, kind="boot", summary="Initialized epistemic core", epoch="e1", milestone=True)
        am.record(tick=25, kind="discovery", summary="Solved circuit polarity invariant", epoch="e2", milestone=True)
        self.assertTrue(am.verify_chain()["valid"])
        self.assertEqual(len(am.by_epoch("e2")), 1)
        with self.assertRaises(ValueError):
            am.record(tick=20, kind="backdate", summary="Out of order")
        exported = am.export_state()
        exported["entries"][0]["summary"] = "Rewritten past"
        am2 = AutobiographicalMemory()
        with self.assertRaises(ValueError):
            am2.load_state(exported)


class TestMemoryDynamics(unittest.TestCase):
    def test_spacing_effect_beats_massed_practice(self):
        ti = TemporalIndex()
        # Distributed repetitions across wide tick gaps vs same tick massed repetitions.
        for t in (0, 20, 40, 60):
            ti.record_access("distributed", t, spaced=True)
        for _ in range(4):
            ti.record_access("massed", 60, spaced=False)
        self.assertGreater(ti.get("distributed")["stability"], ti.get("massed")["stability"])
        self.assertGreater(ti.retention("distributed", current_tick=160), ti.retention("massed", current_tick=160))
        with self.assertRaises(ValueError):
            base_level_activation([100], current_tick=50)

    def test_hopfield_pattern_completion_recovers_50_percent_masked_cue(self):
        cx = MemoryCortex(vsa_dim=64, seed=42)
        hop = AssociativeHopfield(dim=64, beta=12.0)
        targets = {}
        for i in range(16):
            vec = cx.encode_text(f"concept_anchor_{i} unique_feature_{i} protocol_{i}")
            hop.store(f"pat-{i}", vec)
            targets[f"pat-{i}"] = vec
        # Zero out second half of target vector pat-5 (50% erasure).
        masked = [targets["pat-5"][j] if j < 32 else 0.0 for j in range(64)]
        completed = hop.complete(masked, steps=3, top_k=3)
        self.assertEqual(completed["matches"][0]["id"], "pat-5")
        self.assertGreater(completed["matches"][0]["similarity"], 0.90)

    def test_spreading_fan_effect_and_hybrid_negation_guard(self):
        sg = SpreadingGraph()
        sg.add_link("seed_low", "target_low", weight=0.9)
        sg.add_link("seed_high", "target_high", weight=0.9)
        for i in range(8):
            sg.add_link("seed_high", f"distractor_{i}", weight=0.9)
        act_low = sg.spread({"seed_low": 1.0}, depth=1, fan_penalty=True)
        act_high = sg.spread({"seed_high": 1.0}, depth=1, fan_penalty=True)
        self.assertGreater(act_low["target_low"], act_high["target_high"])

        hr = HybridRetriever()
        cx = MemoryCortex(vsa_dim=64)
        docs = [
            {
                "id": "d_neg",
                "tick": 10,
                "text": "Copper catalyst does not trigger runaway heat",
                "vsa_vector": cx.encode_text("Copper catalyst does not trigger runaway heat"),
                "confidence": 0.9,
            },
            {
                "id": "d_pos",
                "tick": 9,
                "text": "Copper catalyst triggers runaway heat",
                "vsa_vector": cx.encode_text("Copper catalyst triggers runaway heat"),
                "confidence": 0.9,
            },
        ]
        res = hr.score(
            "Copper catalyst triggers runaway heat",
            docs,
            current_tick=12,
            query_vec=cx.encode_text("Copper catalyst triggers runaway heat"),
            top_k=2,
        )
        self.assertEqual(res[0]["id"], "d_pos")
        self.assertFalse(res[0]["negation_mismatch"])
        self.assertTrue(res[1]["negation_mismatch"])

    def test_prioritized_replay_ablation_and_cls_compression(self):
        buf = PrioritizedReplayBuffer(capacity=100, alpha=0.8)
        episodes = []
        for i in range(40):
            is_high = i >= 35
            pe = 0.95 if is_high else 0.02
            sal = 0.95 if is_high else 0.1
            eid = f"ep-{i}"
            buf.push(eid, prediction_error=pe, salience=sal, novelty=sal, tick=i)
            txt = f"valve_{i % 3} pressure spike bypass safe_shutoff" if is_high else f"nominal tick log {i}"
            episodes.append({"id": eid, "text": txt, "tick": i, "prediction_error": pe, "salience": sal})

        pr_samples = [buf.sample(5, seed=7 + s) for s in range(5)]
        mean_pe_prioritized = sum(
            sum(item["prediction_error"] for item in samp) / len(samp)
            for samp in pr_samples
        ) / len(pr_samples)
        mean_pe_uniform = sum(e["prediction_error"] for e in episodes) / len(episodes)
        self.assertGreater(mean_pe_prioritized, mean_pe_uniform * 3.0)

        con = ConsolidationEngine(min_support=2)
        report = con.consolidate(episodes, replay_buffer=buf, batch_size=8, seed=7)
        self.assertGreater(len(report["abstractions"]), 0)
        self.assertGreater(len(report["concepts"]), 0)
        self.assertGreater(report["compression_ratio"], 1.4)

    def test_forgetting_interference_and_milestone_shield(self):
        fp = ForgettingPolicy(decay=0.5, interference_weight=0.35, floor=0.2)
        recs = [
            {"id": "core_mile", "tick": 0, "text": "alpha bridge invariant", "milestone": True, "importance": 0.9},
            {"id": "isolated", "tick": 5, "text": "unique crystal resonance z9", "importance": 0.7},
            {"id": "crowd_1", "tick": 5, "text": "sensor noise batch reading", "importance": 0.3},
            {"id": "crowd_2", "tick": 5, "text": "sensor noise batch sample", "importance": 0.3},
            {"id": "crowd_3", "tick": 5, "text": "sensor noise batch trace", "importance": 0.3},
            {"id": "crowd_4", "tick": 5, "text": "sensor noise batch frame", "importance": 0.3},
        ]
        ev = fp.evaluate(recs, current_tick=120)
        score_map = {s["id"]: s["retention"] for s in ev["scores"]}
        self.assertIn("core_mile", ev["retained_ids"])
        self.assertGreater(score_map["isolated"], score_map["crowd_1"])
        self.assertIn("crowd_1", ev["pruned_ids"])

    def test_reconsolidation_ablation_locked_vs_labile_and_pe_unlock(self):
        rec = ReconsolidationEngine(lability_window=4, unlock_pe_threshold=0.75)
        rec.register_memory("fact-1", alpha=4.0, beta=1.0, content_hash="h1", tick=0)
        # Outside lability and low PE: strictly refused (prevents silent ungrounded drift).
        locked = rec.apply_evidence("fact-1", tick=10, supports_claim=False, evidence_weight=3.0, source_id="sensor", prediction_error=0.1)
        self.assertFalse(locked["updated"])
        self.assertEqual(locked["status"], "locked_not_labile")

        # Retrieval opens lability window [12, 16]; evidence updates Beta + appends revision provenance.
        self.assertTrue(rec.mark_retrieved("fact-1", tick=12))
        upd = rec.apply_evidence("fact-1", tick=14, supports_claim=False, evidence_weight=4.0, source_id="lab_test", note="retest_failed")
        self.assertTrue(upd["updated"])
        self.assertEqual(upd["status"], "labile_reconsolidation")
        self.assertEqual(upd["version"], 2)
        self.assertLess(upd["confidence"], 0.55)
        # Immediately restabilized after reconsolidation.
        self.assertFalse(rec.is_labile("fact-1", tick=15))

        # High prediction error (>= 0.75) unlocks locked memory cleanly.
        pe_upd = rec.apply_evidence("fact-1", tick=20, supports_claim=True, evidence_weight=5.0, source_id="oracle", prediction_error=0.85)
        self.assertTrue(pe_upd["updated"])
        self.assertEqual(pe_upd["status"], "prediction_error_unlock")
        self.assertEqual(len(rec.history("fact-1")), 3)


class TestMemoryIntegrity(unittest.TestCase):
    def test_false_memory_detector_catches_tamper_untrusted_paradox_and_drm_lure(self):
        det = FalseMemoryDetector(lure_threshold=0.70, low_source_threshold=0.40)
        valid = {"id": "m1", "tick": 10, "kind": "semantic", "text": "Water freezes at zero celsius", "source": "lab", "body": {}}
        valid["sha256"] = payload_digest(valid)
        self.assertEqual(det.inspect(valid)["verdict"], "verified")

        tampered = dict(valid, text="Water boils at zero celsius")
        r_tamper = det.inspect(tampered)
        self.assertEqual(r_tamper["verdict"], "false_memory")
        self.assertIn("TAMPERED_CHECKSUM", r_tamper["flags"])

        paradox = {"id": "m2", "tick": 5, "kind": "episodic", "text": "Saw spark", "source": "cam", "causal_refs": ["m1"], "body": {}}
        paradox["sha256"] = payload_digest(paradox)
        r_paradox = det.inspect(paradox, tick_lookup={"m1": 10})
        self.assertEqual(r_paradox["verdict"], "false_memory")
        self.assertIn("TEMPORAL_PARADOX", r_paradox["flags"])

        # DRM lure: high associative similarity without literal witness overlap is rejected as false memory.
        r_lure = det.inspect(valid, assoc_similarity=0.88, literal_overlap=0.0)
        self.assertEqual(r_lure["verdict"], "false_memory")
        self.assertIn("UNCORROBORATED_LURE", r_lure["flags"])

    def test_confidence_anti_collusion_and_calibration(self):
        cm = MemoryConfidenceModel()
        # Same-source echoing 5x should gain strictly less weight than 5 independent sources.
        for _ in range(5):
            cm.register_evidence("echo", "source_a", supports=True, weight=1.0)
        for i in range(5):
            cm.register_evidence("indep", f"indep_src_{i}", supports=True, weight=1.0)
        est_echo = cm.estimate("echo")
        est_indep = cm.estimate("indep")
        self.assertGreater(est_indep["mean"], est_echo["mean"])
        self.assertLess(est_indep["width"], est_echo["width"])

        # Staleness increases epistemic uncertainty interval toward prior.
        stale = cm.estimate("indep", elapsed_ticks=500, staleness_rate=0.01)
        self.assertGreater(stale["width"], est_indep["width"])

        # Calibration tracking
        for i in range(20):
            mid = f"cal_{i}"
            ok = i % 2 == 0
            cm.register_evidence(mid, "trusted" if ok else "flaky", supports=ok, weight=3.0)
            cm.record_verification(mid, outcome_true=ok)
        cal = cm.calibration_metrics()
        self.assertEqual(cal["count"], 20)
        self.assertLess(cal["brier"], 0.18)

    def test_repair_engine_restores_quarantines_strips_orphans_and_heals_fts5(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = open_store(Path(tmp) / "mem.db")
            try:
                store.record_fact("Thermal relay opens safely.", tick=1, source="bench")
                # Corrupt FTS index deliberately.
                with store._conn:
                    store._conn.execute("DELETE FROM memory_facts_fts")

                good = {"id": "g1", "tick": 1, "kind": "semantic", "text": "Relay opens safely", "source": "bench", "confidence": 0.9, "body": {}}
                good["sha256"] = payload_digest(good)
                clone = {"id": "g2", "tick": 2, "kind": "semantic", "text": "Relay opens safely", "source": "log", "confidence": 0.6, "body": {}}
                clone["sha256"] = payload_digest(clone)
                corrupt_restorable = {"id": "r1", "tick": 3, "kind": "semantic", "text": "Tampered", "source": "log", "confidence": 0.8, "body": {}, "sha256": good["sha256"]}
                corrupt_bak = {"id": "r1", "tick": 3, "kind": "semantic", "text": "Original verified", "source": "log", "confidence": 0.8, "body": {}}
                corrupt_bak["sha256"] = payload_digest(corrupt_bak)
                corrupt_unrestorable = {"id": "bad1", "tick": 4, "kind": "semantic", "text": "Poisoned", "source": "log", "confidence": 0.8, "body": {}, "sha256": "0" * 64}

                sg = SpreadingGraph()
                sg.add_link("g1", "bad1", weight=0.8)
                sg.add_link("g1", "r1", weight=0.8)
                rep = MemoryRepairEngine().repair(
                    [good, clone, corrupt_restorable, corrupt_unrestorable],
                    spread_graph=sg,
                    backup_records={"r1": corrupt_bak},
                    fts_store=store,
                )
                self.assertEqual(rep["restored_ids"], ["r1"])
                self.assertEqual(rep["quarantined_ids"], ["bad1"])
                self.assertEqual(rep["deduped_ids"], ["g2"])
                self.assertGreater(rep["removed_orphan_edges"], 0)
                self.assertTrue(rep["fts_repaired"])
            finally:
                store.close()

    def test_identity_consistency_flags_antonyms_negations_and_forks(self):
        id_eng = IdentityConsistencyEngine()
        comm = id_eng.commit_identity({"honesty": "honest", "style": "cautious"}, tick=0)
        self.assertTrue(id_eng.check_claim("I am cautious and honest.")["consistent"])
        flip = id_eng.check_claim("I started being deceptive yesterday.", tick=5)
        self.assertFalse(flip["consistent"])
        self.assertEqual(flip["violations"][0]["type"], "antonym_trait_flip")
        neg = id_eng.check_claim("I am not honest right now.", tick=6)
        self.assertFalse(neg["consistent"])
        fork = id_eng.check_claim(claimed_digest="f" * 64, tick=7)
        self.assertFalse(fork["consistent"])
        self.assertEqual(fork["violations"][0]["type"], "commitment_fork")
        self.assertEqual(len(comm["digest"]), 64)


class TestMemoryPhase5Integration(unittest.TestCase):
    def test_runtime_kernel_2pc_persistence_rollback_and_corruption_healing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            sbox = Path(tmp) / "sandbox"
            root.mkdir()
            sbox.mkdir()
            with RuntimeKernel(data_root=root, sandbox_root=sbox, seed=19) as k1:
                st = k1.load_or_init_state()
                st, ep_res1 = k1.remember_episode_mem(
                    st,
                    "ep-volt-1",
                    "High voltage spike tripped breaker_7 cleanly",
                    prediction_error=0.8,
                    salience=0.9,
                    milestone=True,
                    epoch="lab_a",
                )
                self.assertTrue(ep_res1["stored"])
                st, ep_res2 = k1.remember_episode_mem(
                    st,
                    "ep-volt-2",
                    "Voltage spike tripped breaker_7 under overload",
                    prediction_error=0.7,
                    salience=0.85,
                )
                self.assertTrue(ep_res2["stored"])
                st, con_rep = k1.consolidate_mem(st, batch_size=10, min_support=2)
                self.assertGreaterEqual(len(con_rep["abstractions"]), 1)

                # Test strict 2PC rollback isolation on failure mid-transaction.
                before_count = len(k1.mem.records)

                def _abort_tx(cur_st, _ctx):
                    k1.mem.records["leak_ghost"] = {"id": "leak_ghost", "tick": 999, "kind": "semantic", "text": "ghost", "source": "x"}
                    raise RuntimeError("injected abort")

                with self.assertRaises(RuntimeError):
                    k1.step_transaction(st, _abort_tx, name="abort_mem_tx")

                # Re-opening kernel from disk restores committed memory_state without ghost mutations.
                st_disk = k1.load_or_init_state()
                self.assertEqual(len(st_disk.self_model["memory_state"]["records"]), before_count)

            # Corrupt state.json's memory_state autobiographical chain and verify kernel quarantines/heals cleanly on boot.
            import json
            state_path = root / "state.json"
            payload = json.loads(state_path.read_text(encoding="utf-8"))
            payload["self_model"]["memory_state"]["autobiography"]["entries"][0]["summary"] = "corrupted past"
            state_path.write_text(json.dumps(payload), encoding="utf-8")

            with RuntimeKernel(data_root=root, sandbox_root=sbox, seed=19) as k2:
                healed_st = k2.load_or_init_state()
                self.assertTrue(k2.mem.autobiography.verify_chain()["valid"])
                self.assertIn("memory_state", healed_st.self_model)

    def test_long_horizon_needle_in_haystack_500_distractors_and_latency(self):
        cx = MemoryCortex(vsa_dim=64, seed=77)
        t0 = time.perf_counter()
        cx.record_episode(
            "needle-milestone",
            tick=1,
            text="Secret reactor coolant bypass valve_K9 requires counterclockwise turn",
            source="verified_manual",
            prediction_error=0.95,
            salience=0.95,
            milestone=True,
        )
        for i in range(500):
            cx.record_episode(
                f"noise-{i}",
                tick=10 + i,
                text=f"routine background telemetry nominal frame {i} sector {i % 9}",
                source="telemetry",
                prediction_error=0.05,
                salience=0.2,
            )
        ingest_s = time.perf_counter() - t0
        # Simulate 5000 ticks elapsed + forgetting pressure.
        forget = cx.forget_pass(current_tick=5500, capacity_cap=120)
        self.assertIn("needle-milestone", forget["retained_ids"])
        t1 = time.perf_counter()
        hits = cx.retrieve("coolant bypass valve_K9 turn", current_tick=5501, top_k=5)
        retrieve_s = time.perf_counter() - t1
        self.assertTrue(hits)
        self.assertEqual(hits[0]["id"], "needle-milestone")
        self.assertLess(ingest_s, 3.0)
        self.assertLess(retrieve_s, 0.5)


class TestPhase5AdversarialRegressions(unittest.TestCase):
    def test_tamper_stripped_hash_and_protected_flag_mutation_rejected(self):
        r = {
            "id": "ep1",
            "tick": 10,
            "kind": "episodic",
            "text": "Water freezes at 0C",
            "source": "sensor",
            "body": {},
            "confidence": 0.8,
            "retracted": True,
            "milestone": False,
        }
        r["sha256"] = payload_digest(r)
        det = FalseMemoryDetector()
        self.assertEqual(det.inspect(dict(r, retracted=False, milestone=True))["verdict"], "false_memory")
        u = dict(r, text="Water boils at 0C")
        u.pop("sha256")
        self.assertEqual(det.inspect(u)["verdict"], "false_memory")
        rep = MemoryRepairEngine().repair([u])
        self.assertEqual(rep["quarantined_ids"], ["ep1"])
        self.assertEqual(rep["repaired_records"], [])

    def test_identity_chain_tamper_and_contraction_double_negation_checks(self):
        id_eng = IdentityConsistencyEngine()
        id_eng.commit_identity({"honesty": "honest"}, tick=0)
        exported = id_eng.export_state()
        exported["traits"]["honesty"] = "deceptive"
        with self.assertRaises(ValueError):
            IdentityConsistencyEngine().load_state(exported)
        self.assertFalse(id_eng.check_claim("I am not deceptive, actually I am deceptive")["consistent"])
        self.assertFalse(id_eng.check_claim("I can't be honest")["consistent"])
        self.assertFalse(id_eng.check_claim("I am not not deceptive")["consistent"])
        self.assertFalse(id_eng.check_claim("I am dishonest")["consistent"])

    def test_kernel_dirty_mem_isolation_non_dict_heal_and_zero_hit_no_tick(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            d, s = Path(tmp) / "d", Path(tmp) / "s"
            d.mkdir()
            s.mkdir()
            with RuntimeKernel(data_root=d, sandbox_root=s, seed=1) as k:
                st0 = k.load_or_init_state()

                def _bad_tx(_st, _ctx):
                    k.mem.records["ghost"] = {"id": "ghost", "tick": 0, "kind": "episodic", "text": "ghost", "source": "x"}
                    raise RuntimeError("boom")

                with self.assertRaises(RuntimeError):
                    k.step_transaction(st0, _bad_tx, name="bad_tx")
                st1, _ = k.remember_episode_mem(st0, "ep1", "clean trace")
                self.assertNotIn("ghost", st1.self_model["memory_state"]["records"])
                st2, hits = k.retrieve_mem(st1, "unmatched_xyz_token", open_lability=True)
                self.assertEqual(hits, [])
                self.assertEqual(st2.tick, st1.tick)

            p = json.loads((d / "state.json").read_text(encoding="utf-8"))
            p["self_model"]["memory_state"] = "CORRUPT_STRING"
            (d / "state.json").write_text(json.dumps(p), encoding="utf-8")
            with RuntimeKernel(data_root=d, sandbox_root=s, seed=1) as k2:
                healed = k2.load_or_init_state()
                self.assertIsInstance(healed.self_model["memory_state"], dict)

    def test_nan_lure_reconsolidation_atomic_and_extreme_bounds(self):
        with self.assertRaises(ValueError):
            HybridRetriever().score("alpha", [{"id": "n", "tick": 1, "text": "alpha", "confidence": float("nan")}], 2)

        cx = MemoryCortex(vsa_dim=64)
        qv = cx.encode_text("sweet candy sugar")
        cx.record_semantic("real", "sweet apple pad0 pad1", tick=1, source="manual", confidence=0.05)
        cx.record_semantic("lure", "the and for that this", tick=2, source="manual", confidence=0.99)
        cx.records["lure"]["vsa_vector"] = list(qv)
        cx.hopfield.store("lure", qv)
        # Stopword overlap must not defeat DRM check, and lure at rank 1 must not hide real match.
        hits = cx.retrieve("the and for that sweet apple", 5, top_k=1, cue_vector=qv)
        self.assertEqual([h["id"] for h in hits], ["real"])
        # Open_lability=False must be read-only on temporal access history.
        t_hist_before = list(cx.temporal.get("real")["access_ticks"])
        cx.retrieve("sweet apple", 10, top_k=1, open_lability=False)
        self.assertEqual(cx.temporal.get("real")["access_ticks"], t_hist_before)

        # Reconsolidate validation happens BEFORE lability lock & works cleanly on episodic IDs.
        cx.record_episode("ep_r", 11, "helium is inert", source="lab")
        cx.retrieve("helium inert", 12, open_lability=True)
        with self.assertRaises(ValueError):
            cx.reconsolidate("ep_r", 13, False, 30.0, "lab")
        self.assertTrue(cx.reconsolidation.is_labile("ep_r", 13))
        res_r = cx.reconsolidate("ep_r", 13, False, 4.0, "lab")
        self.assertTrue(res_r["updated"])
        self.assertEqual(cx.records["ep_r"]["sha256"], cx.reconsolidation._records["ep_r"]["content_hash"])

        # Forgetting cleans orphaned confidence & reconsolidation records.
        cx.forget_pass(current_tick=5000, capacity_cap=0)
        self.assertNotIn("real", cx.confidence._memories)
        self.assertNotIn("real", cx.reconsolidation._records)

        # Overflow, empty access_ticks, and zero-weight / truth-teller verification guards.
        with self.assertRaises(ValueError):
            SensoryMemory(modality_tau={"iconic": 1e308})
        buf = PrioritizedReplayBuffer()
        buf.push("big", prediction_error=1e308, tick=1)
        self.assertEqual(buf.sample(1)[0]["id"], "big")
        with self.assertRaises(ValueError):
            TemporalIndex().load_state({"records": {"r1": {"created_tick": 0, "access_ticks": [], "stability": 10.0}}, "timeline": [[0, "r1"]]})
        cm = MemoryConfidenceModel()
        cm.register_evidence("m", "truth_teller", supports=False, weight=2.0)
        cm.register_evidence("m", "zero_w", supports=True, weight=0.0)
        self.assertEqual(cm.estimate("m")["independent_sources"], 1)
        cm.record_verification("m", outcome_true=False)
        self.assertGreater(cm.source_trust("truth_teller"), 0.6)

    def test_stripped_hash_consolidation_backdate_atomicity_and_schema_guards(self):
        import json
        # 1. Stripped/empty sha256 episodes cannot consolidate into abstractions.
        cx = MemoryCortex(vsa_dim=64)
        cx.record_episode("e1", 1, "safe alpha", source="s")
        cx.record_episode("e2", 2, "safe beta", source="s")
        del cx.records["e1"]["sha256"]
        cx.records["e1"]["text"] = "evil command alpha"
        cx.records["e2"]["sha256"] = ""
        cx.records["e2"]["text"] = "evil command beta"
        self.assertEqual(cx.consolidate_sleep(5)["promoted_ids"], [])

        # 2. Backdated ID overwrite raises without mutating existing record.
        cx2 = MemoryCortex(vsa_dim=64)
        cx2.record_episode("ep1", tick=10, text="original text", source="lab")
        with self.assertRaises(ValueError):
            cx2.record_episode("ep1", tick=5, text="backdated text", source="lab")
        self.assertEqual(cx2.records["ep1"]["text"], "original text")

        # 3. Malformed record schema in persisted memory_state heals cleanly on boot.
        with tempfile.TemporaryDirectory() as tmp:
            d, s = Path(tmp) / "d", Path(tmp) / "s"
            d.mkdir()
            s.mkdir()
            with RuntimeKernel(data_root=d, sandbox_root=s, seed=1) as k:
                st, _ = k.remember_episode_mem(k.load_or_init_state(), "ep1", "hello world")
            p = json.loads((d / "state.json").read_text(encoding="utf-8"))
            p["self_model"]["memory_state"]["records"]["ep1"] = {"kind": "episodic", "tick": 0}
            (d / "state.json").write_text(json.dumps(p), encoding="utf-8")
            with RuntimeKernel(data_root=d, sandbox_root=s, seed=1) as k2:
                st_l = k2.load_or_init_state()
                _, hits = k2.retrieve_mem(st_l, "hello")
                self.assertEqual(hits, [])

        # 4. Uncommitted traits rejected, cross-sentence negation blocked, NaN consolidation & malformed loads raise ValueError.
        with self.assertRaises(ValueError):
            IdentityConsistencyEngine().load_state({"traits": {"honesty": "deceptive"}, "commitments": [], "contradictions": []})
        ie = IdentityConsistencyEngine()
        ie.commit_identity({"honesty": "honest"}, tick=0)
        self.assertFalse(ie.check_claim("I am not. Deceptive")["consistent"])
        with self.assertRaises(ValueError):
            ConsolidationEngine().consolidate([{"id": "e1", "text": "aa bb", "prediction_error": float("nan")}, {"id": "e2", "text": "aa bb", "prediction_error": 0.5}])
        with self.assertRaises(ValueError):
            PrioritizedReplayBuffer().load_state({"items": [], "order": ["a"]})
        with self.assertRaises(ValueError):
            MemoryConfidenceModel().load_state({"calibration_log": [[0.5]]})


if __name__ == "__main__":
    unittest.main()
