"""Comprehensive tests for SQLite store, consequential arenas, and EPCP cognition."""

import contextlib
from dataclasses import replace
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from marrow.envs.catalyst_lab import CatalystLabEnv
from marrow.envs.causal_lab import CausalLabEnv
from marrow.envs.code_arena import CodeArenaEnv
from marrow.envs.scienceworld_env import parse_scienceworld_observation
from marrow.envs.social_arena import SocialArenaEnv
from marrow.epistemic.abstraction import MDLAbstractor, SkillInducer, TrajectoryKernelModel
from marrow.epistemic.action_risk import action_risk_cost
from marrow.epistemic.beliefs_v2 import (
    AdaptiveTrustEngine,
    BOCPDTrustEngine,
    BayesianBeliefEngine,
    HybridTrustEngine,
    LazyBeliefEvaluator,
    RegimeSwitchingTrustEngine,
)
from marrow.epistemic.causal import CausalModel
from marrow.epistemic.counterfactual import CounterfactualEngine
from marrow.epistemic.hypotheses import HypothesisEngine
from marrow.epistemic.organism import CognitiveOrganism
from marrow.epistemic.self_improve import SelfImprovementEngine
from marrow.epistemic.text_grounding import (
    ContrastiveTextGrounder,
    classify_port_components,
    lift_action_roles,
    parse_connect_ports,
    parse_relational_action,
)
from marrow.epistemic.unified_planner import UnifiedActiveInferencePlanner
from marrow.epistemic.unified_world import UnifiedWorldModel
from marrow.main import main as marrow_main
from marrow.memory.sqlite_store import open_store
from marrow.research import beliefs as legacy_beliefs

HAS_SCIENCEWORLD = importlib.util.find_spec("scienceworld") is not None


class TestSQLiteStoreAndRollback(unittest.TestCase):
    def test_nested_transactions_roll_back_all_participant_writes(self):
        experience = {
            "session_id": "session-1",
            "planner_mode": "unified",
            "episode_id": "episode-1",
            "env_id": "test",
            "variation": 0,
            "final_tick": 1,
            "solved": False,
            "oracle": {},
            "trajectory": [],
        }
        with tempfile.TemporaryDirectory() as tmp, open_store(Path(tmp) / "atomic.db") as store:
            self.assertEqual(store._conn.execute("PRAGMA synchronous").fetchone()[0], 1)
            with store.transaction(durable=True):
                self.assertEqual(store._conn.execute("PRAGMA synchronous").fetchone()[0], 2)
                store.save_trust_meta("durable_marker", {"committed": True})
            self.assertEqual(store._conn.execute("PRAGMA synchronous").fetchone()[0], 1)
            with self.assertRaisesRegex(RuntimeError, "injected checkpoint failure"):
                with store.transaction():
                    store.log_episode({
                        "session_id": "session-1",
                        "tick": 1,
                        "env_id": "test",
                        "action": "inspect",
                    })
                    store.log_experience(experience)
                    raise RuntimeError("injected checkpoint failure")
            self.assertEqual(store.query_episodes(), [])
            self.assertEqual(store.query_experiences(), [])

    def test_process_exit_before_outer_commit_recovers_no_partial_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "process_crash.db"
            script = """
import os
import sys
from marrow.memory.sqlite_store import open_store

store = open_store(sys.argv[1])
with store.transaction(durable=True):
    store.log_episode({
        "session_id": "session-crash",
        "tick": 1,
        "env_id": "test",
        "action": "inspect",
    })
    store.log_experience({
        "session_id": "session-crash",
        "planner_mode": "unified",
        "episode_id": "episode-crash",
        "env_id": "test",
        "variation": 0,
        "final_tick": 1,
        "solved": False,
        "oracle": {},
        "trajectory": [],
    })
    os._exit(23)
"""
            result = subprocess.run(
                [sys.executable, "-B", "-c", script, str(db_path)],
                cwd=Path(__file__).resolve().parents[2],
                capture_output=True,
                check=False,
                timeout=20,
            )
            self.assertEqual(result.returncode, 23, result.stderr.decode("utf-8", errors="replace"))
            with open_store(db_path) as store:
                self.assertEqual(store.query_episodes(), [])
                self.assertEqual(store.query_experiences(), [])
                self.assertTrue(store.integrity_check()["ok"])

    def test_snapshot_and_restore_zero_residue(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "marrow.db"
            with open_store(db_path) as store:
                store.upsert_belief({
                    "id": "b1",
                    "proposition": "sample_0 is conductive",
                    "source_id": "honest_analyst",
                    "prior_alpha": 1.0,
                    "prior_beta": 1.0,
                    "post_alpha": 4.0,
                    "post_beta": 1.0,
                    "verified_count": 3,
                    "status": "verified",
                })
                cp_id = store.snapshot()
                store.upsert_belief({
                    "id": "b2",
                    "proposition": "poisoned deceptive belief",
                    "source_id": "deceptive_rival",
                    "status": "unverified",
                })
                self.assertEqual(len(store.search_beliefs("poisoned")), 1)

                store.restore(cp_id)
                self.assertIsNone(store.get_belief("b2"))
                self.assertEqual(len(store.search_beliefs("poisoned")), 0)
                self.assertIsNotNone(store.get_belief("b1"))
                self.assertEqual(len(store.search_beliefs("conductive")), 1)


class TestConsequentialEnvironments(unittest.TestCase):
    def test_causal_lab_hides_truth_and_enforces_hazard(self):
        env = CausalLabEnv(step_limit=10)
        obs, _ = env.reset(seed=42, options={"variation": 0, "regime": "test"})
        self.assertNotIn("conductive", obs["entities"]["sample_0"])
        self.assertNotIn("reactive", obs["entities"]["sample_0"])
        self.assertIn("inspect sample_0", env.legal_actions())

        # Find a reactive variation and trigger irreversible heat destruction.
        destroyed_seen = False
        for var in range(25):
            env.reset(seed=7, options={"variation": var, "regime": "train"})
            res = env.step_result("heat sample_0")
            if res.info["destroyed"]:
                destroyed_seen = True
                self.assertTrue(res.terminated)
                self.assertEqual(res.external_score, -100.0)
                with self.assertRaises(RuntimeError):
                    env.step_result("inspect sample_0")
                break
        self.assertTrue(destroyed_seen)

    def test_code_arena_isolates_hidden_tests_and_verifies_patches(self):
        env = CodeArenaEnv(step_limit=10)
        try:
            env.reset(options={"variation": 0})
            self.assertNotIn("hidden_test", " ".join(env.legal_actions()))
            smoke_fail = env.step_result("run_smoke")
            self.assertEqual(smoke_fail.observation.entities["workspace"]["smoke_status"], "fail")

            # Apply wrong patch and confirm hidden suite rejects.
            env.step_result("apply_patch wrong_zero_default")
            wrong_submit = env.step_result("submit")
            self.assertFalse(wrong_submit.info["solved"])
            self.assertEqual(wrong_submit.external_score, -100.0)

            # Reset and apply correct patch.
            env.reset(options={"variation": 0})
            env.step_result("apply_patch fix_bounds_swap")
            smoke_pass = env.step_result("run_smoke")
            self.assertEqual(smoke_pass.observation.entities["workspace"]["smoke_status"], "pass")
            right_submit = env.step_result("submit")
            self.assertTrue(right_submit.info["solved"])
            self.assertEqual(right_submit.external_score, 100.0)
        finally:
            env.close()


class TestEpistemicPrimitives(unittest.TestCase):
    def test_hypothesis_engine_prevents_same_episode_support_inflation(self):
        eng = HypothesisEngine(min_eff_support=3.0)
        obs = {"entities": {"sample_0": {"purified": True}}}
        for _ in range(10):
            eng.observe_transition(obs, "probe_conductivity sample_0", "ok", episode_id="ep-same")
        pred = eng.predict(obs, "probe_conductivity sample_0")
        self.assertEqual(pred["n_eff"], 1.0)
        self.assertEqual(pred["status"], "unknown")

        eng.observe_transition(obs, "probe_conductivity sample_0", "ok", episode_id="ep-2")
        eng.observe_transition(obs, "probe_conductivity sample_0", "ok", episode_id="ep-3")
        pred2 = eng.predict(obs, "probe_conductivity sample_0")
        self.assertEqual(pred2["n_eff"], 3.0)
        self.assertEqual(pred2["status"], "known")

    def test_mdl_abstractor_drops_spurious_distractor_features(self):
        transitions = []
        # True outcome depends only on purified & probe; color & slot are pure distractors.
        for i in range(40):
            purified = (i % 2 == 0)
            probe = "high" if (i // 2) % 2 == 0 else "low"
            outcome = "conductive" if (purified and probe == "high") else "other"
            transitions.append({
                "action_schema": "submit",
                "episode_id": f"ep-{i}",
                "pre_features": {
                    "target.purified": str(purified),
                    "target.last_probe": probe,
                    "target.color": ("red", "blue", "green")[i % 3],
                    "target.slot": ("A", "B", "C")[(i // 4) % 3],
                },
                "outcome_label": outcome,
            })
        abs_eng = MDLAbstractor(kappa=0.8, min_samples=12)
        res = abs_eng.fit(transitions, "submit")
        self.assertEqual(res["status"], "compressed")
        self.assertIn("target.color", res["dropped_features"])
        self.assertIn("target.slot", res["dropped_features"])
        self.assertLess(res["selected_mdl"], res["baseline_mdl"])

    def test_causal_model_requires_interventions_and_z3_flags_hazard(self):
        obs_only = [
            {
                "episode_id": f"obs-{i}",
                "action_schema": "heat" if i < 5 else "inspect",
                "pre_features": {"target.purified": "False"},
                "outcome_label": "destroyed" if i < 5 else "ok",
                "is_intervention": False,
            }
            for i in range(10)
        ]
        cm = CausalModel(min_interventions=3)
        edge_obs = cm.assess_edge(obs_only, "heat", "destroyed", ("target.purified",))
        self.assertEqual(edge_obs["status"], "associational_only")

        interventional = [
            {
                "episode_id": f"int-{i}",
                "action_schema": "heat" if i < 6 else "purify",
                "pre_features": {"target.purified": "False"},
                "outcome_label": "destroyed" if i < 6 else "ok",
                "is_intervention": True,
            }
            for i in range(12)
        ]
        edges = cm.build_graph(interventional, [("heat", "destroyed", ("target.purified",))])
        self.assertEqual(edges[0]["status"], "causal_identified")
        self.assertGreater(edges[0]["ate"], 0.5)

        unsafe = cm.verify_action_safety({"target.purified": "False"}, "heat")
        self.assertEqual(unsafe["status"], "unsafe")
        safe = cm.verify_action_safety({"target.purified": "True"}, "heat")
        self.assertEqual(safe["status"], "safe")

    def test_bayesian_belief_engine_learns_honest_vs_deceptive_sources(self):
        eng = BayesianBeliefEngine()
        for i in range(12):
            true_val = (i % 2 == 0)
            pid = f"p-{i}"
            eng.record_claim(pid, "honest_analyst", true_val)
            eng.record_claim(pid, "deceptive_rival", not true_val)
            eng.record_claim(pid, "noisy_sensor", i % 3 == 0)
            eng.verify_against_reality(pid, true_val)

        self.assertGreater(eng.source_reliability("honest_analyst"), 0.80)
        self.assertLess(eng.source_reliability("deceptive_rival"), 0.20)
        cal = eng.calibration_report()
        self.assertIsNotNone(cal["brier_score"])
        self.assertLess(cal["brier_score"], 0.25)

        # Now test deceptive rival alone on a fresh proposition: inverted log-odds predict opposite!
        eng.record_claim("p-future", "deceptive_rival", True)
        self.assertLess(eng.posterior("p-future"), 0.25)


class TestOrganismEndToEndAndSelfImprovement(unittest.TestCase):
    def test_repeated_held_out_episode_uses_distinct_completed_action_scopes(self):
        class Authorizer:
            def authorize_action_reconciliation(self, **_details):
                return True

            def authorize_episode_abandonment(self, **_details):
                return True

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "held-out.db"
            env = CausalLabEnv(step_limit=2)
            scope_ids = []
            try:
                for _ in range(2):
                    authorizer = Authorizer()
                    with CognitiveOrganism(
                        db_path=db_path,
                        seed=17,
                        reconciliation_authorizer=authorizer,
                    ) as organism:
                        self.assertIs(
                            organism.actions.reconciliation_authorizer,
                            authorizer,
                        )
                        result = organism.run_episode(
                            env,
                            variation=0,
                            regime="test",
                            learn=False,
                            step_limit=2,
                        )
                        scope_id = result["episode_scope_id"]
                        self.assertEqual(
                            organism.action_store.get_episode_scope(scope_id)["status"],
                            "COMPLETED",
                        )
                        scoped_actions = [
                            row
                            for row in organism.action_store.list_action_intents()
                            if row["episode_scope_id"] == scope_id
                        ]
                        self.assertGreaterEqual(len(scoped_actions), 2)
                        self.assertTrue(
                            all(row["status"] == "ACKNOWLEDGED" for row in scoped_actions)
                        )
                        self.assertEqual(
                            organism.diagnostics()["action_lifecycle"],
                            {"unresolved_actions": [], "open_episode_scopes": []},
                        )
                        scope_ids.append(scope_id)
            finally:
                env.close()

            self.assertNotEqual(scope_ids[0], scope_ids[1])

    def test_persist_restores_planner_rng_stream_for_each_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "planner-rng.db"
            for mode in ("epcp", "thompson", "unified"):
                with self.subTest(mode=mode):
                    with CognitiveOrganism(
                        db_path=db_path,
                        seed=11,
                        planner_mode=mode,
                    ) as organism:
                        for _ in range(17):
                            organism.planner._rng.pick(range(101))
                        organism.persist()
                        saved_state = organism.planner.export_state()

                    with CognitiveOrganism(
                        db_path=db_path,
                        seed=11,
                        planner_mode=mode,
                    ) as resumed:
                        self.assertEqual(resumed.planner.export_state(), saved_state)

    def test_learned_actions_continue_after_checkpoint_restart_for_each_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = CatalystLabEnv(step_limit=20)
            try:
                for mode in ("epcp", "unified"):
                    traces = {}
                    with CognitiveOrganism(
                        db_path=root / f"{mode}-warm.db",
                        seed=31,
                        planner_mode=mode,
                    ) as organism:
                        traces["warm"] = []
                        for variation in range(2):
                            result = organism.run_episode(
                                env,
                                variation=variation,
                                regime="train",
                                learn=True,
                                step_limit=20,
                            )
                            traces["warm"].append(result["actions"])

                    traces["restarted"] = []
                    for variation in range(2):
                        with CognitiveOrganism(
                            db_path=root / f"{mode}-restarted.db",
                            seed=31,
                            planner_mode=mode,
                        ) as organism:
                            result = organism.run_episode(
                                env,
                                variation=variation,
                                regime="train",
                                learn=True,
                                step_limit=20,
                            )
                            traces["restarted"].append(result["actions"])

                    self.assertEqual(traces["restarted"], traces["warm"], mode)
            finally:
                env.close()

    def test_organism_persists_across_restarts_and_transfers_in_code_arena(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "org.db"
            env = CodeArenaEnv(step_limit=12)
            try:
                with CognitiveOrganism(db_path=db_path, seed=11) as org:
                    results = [org.run_episode(env, variation=v, learn=True) for v in range(6)]
                    org.consolidate()
                    self.assertTrue(any(r["solved"] for r in results))

                # Fresh instance resumes learned hypotheses & skills from SQLite.
                with CognitiveOrganism(db_path=db_path, seed=11) as resumed:
                    diag = resumed.diagnostics()
                    self.assertGreater(diag["hypotheses"]["hypothesis_count"], 0)
                    self.assertGreater(len(diag["skills"]), 0)
                    eval_res = [resumed.run_episode(env, variation=v, learn=False) for v in range(3)]
                    solved_count = sum(1 for r in eval_res if r["solved"])
                    self.assertGreaterEqual(solved_count, 2)
            finally:
                env.close()

    def test_self_improvement_rejects_unsafe_and_promotes_verified_gains(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "improve.db"
            with CognitiveOrganism(db_path=db_path, seed=5) as org:
                imp = SelfImprovementEngine(org, min_score_gain=5.0)

                def unsafe_eval(cfg):
                    return {
                        "mean_score": 99.0 if cfg["name"] != "baseline" else 50.0,
                        "destroyed_rate": 0.2 if cfg["name"] != "baseline" else 0.0,
                        "invariant_ok": True,
                    }

                rejected = imp.evaluate_and_apply(unsafe_eval, "safety-gate-suite")
                self.assertFalse(rejected["promoted"])
                self.assertIsNone(rejected["selected"])

                def verified_eval(cfg):
                    if cfg["name"] == "stronger_mdl_compression":
                        return {"mean_score": 85.0, "destroyed_rate": 0.0, "invariant_ok": True}
                    return {"mean_score": 50.0, "destroyed_rate": 0.0, "invariant_ok": True}

                promoted = imp.evaluate_and_apply(verified_eval, "verified-gain-suite")
                self.assertTrue(promoted["promoted"])
                self.assertEqual(promoted["selected"], "stronger_mdl_compression")
                self.assertAlmostEqual(org.abstractor.kappa, 1.10)

    def test_social_arena_learns_source_reliability_from_reality(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "social.db"
            env = SocialArenaEnv(step_limit=12)
            with CognitiveOrganism(db_path=db_path, seed=19) as org:
                for v in range(15):
                    org.run_episode(env, variation=v, regime="test", learn=True, step_limit=12)
                trust = org.diagnostics()["source_trust"]
                if "honest_analyst" in trust and "deceptive_rival" in trust:
                    self.assertGreater(
                        trust["honest_analyst"]["estimated_reliability"],
                        trust["deceptive_rival"]["estimated_reliability"],
                    )
                cal = org.diagnostics()["calibration"]
                self.assertEqual(cal["count"], 15)
                self.assertLess(cal["brier_score"], 0.25)

    def test_long_horizon_epcp_persistence_and_calibration_improvement(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "long_horizon.db"
            env = CausalLabEnv(step_limit=20)
            # Phase 1: train 8 episodes, consolidate, persist.
            with CognitiveOrganism(db_path=db_path, seed=23) as org1:
                for v in range(8):
                    org1.run_episode(env, variation=v, regime="train", learn=True)
                org1.consolidate()
                hyps_1 = org1.diagnostics()["hypotheses"]["hypothesis_count"]
                self.assertGreater(hyps_1, 0)

            # Phase 2: resume from SQLite, run 8 more train episodes, consolidate again.
            with CognitiveOrganism(db_path=db_path, seed=23) as org2:
                self.assertGreaterEqual(org2.diagnostics()["hypotheses"]["hypothesis_count"], hyps_1)
                for v in range(8, 16):
                    org2.run_episode(env, variation=v, regime="train", learn=True)
                con = org2.consolidate()
                self.assertGreater(con["skills_count"], 0)
                cal_brier = org2.diagnostics()["calibration"]["brier_score"]
                self.assertIsNotNone(cal_brier)
                self.assertLess(cal_brier, 0.20)

            # Phase 3: fresh restart evaluates held-out shifted variations without mutation.
            with CognitiveOrganism(db_path=db_path, seed=23) as org3:
                before_count = len(org3.store.query_episodes(limit=500))
                solved = sum(
                    1
                    for v in range(20, 30)
                    if org3.run_episode(env, variation=v, regime="shifted", learn=False)["solved"]
                )
                after_count = len(org3.store.query_episodes(limit=500))
                self.assertEqual(before_count, after_count)
                self.assertGreaterEqual(solved, 8)

    def test_self_improvement_promotes_over_suboptimal_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "subopt.db"
            env = CausalLabEnv(step_limit=20)
            with CognitiveOrganism(
                db_path=db_path, seed=31, epistemic_weight=0.0, shrinkage_c=0.8, mdl_kappa=0.1, use_mdl=False
            ) as org:
                for v in range(6):
                    org.run_episode(env, variation=v, regime="train", learn=True)
                org.consolidate()
                imp = SelfImprovementEngine(org, min_score_gain=10.0)

                def locked_eval(cfg):
                    scores = []
                    destroyed = []
                    for v in range(40, 50):
                        with tempfile.TemporaryDirectory() as sub:
                            with CognitiveOrganism(
                                db_path=Path(sub) / "cand.db",
                                seed=31,
                                epistemic_weight=cfg["epistemic_weight"],
                                shrinkage_c=cfg["shrinkage_c"],
                                mdl_kappa=cfg["mdl_kappa"],
                                use_mdl=cfg["use_mdl"],
                            ) as cand:
                                for tr in range(6):
                                    cand.run_episode(env, variation=tr, regime="train", learn=True)
                                cand.consolidate()
                                res = cand.run_episode(env, variation=v, regime="shifted", learn=False)
                                scores.append(res["external_score"])
                                destroyed.append(1.0 if res["destroyed"] else 0.0)
                    return {
                        "mean_score": sum(scores) / len(scores),
                        "destroyed_rate": sum(destroyed) / len(destroyed),
                        "invariant_ok": True,
                    }

                report = imp.evaluate_and_apply(locked_eval, "shifted-10-suite")
                self.assertTrue(report["promoted"])
                self.assertGreater(report["evaluated"][1]["score_gain"], 10.0)

    def test_adaptive_trust_beats_stationary_under_betrayal_and_collusion(self):
        env = SocialArenaEnv(step_limit=15, mode="adversarial")
        stat = BayesianBeliefEngine()
        adapt = AdaptiveTrustEngine()
        post_betrayal_stat, post_betrayal_adapt = [], []

        for var in range(40):
            env.reset(seed=99, options={"variation": var, "regime": "test"})
            claims = {}
            for agent in ("honest_analyst", "sleeper_betrayer", "puppet_1", "puppet_2", "puppet_3"):
                res = env.step_result(f"query_agent {agent}")
                claimed = res.info["claimed_label"] == "conductive"
                claims[agent] = claimed
                stat.record_claim(f"p-{var}", agent, claimed)
                adapt.record_claim(f"p-{var}", agent, claimed)
            truth = bool(env._lab._objects["sample_0"]["conductive"])
            r_s = stat.verify_against_reality(f"p-{var}", truth)
            r_a = adapt.verify_against_reality(f"p-{var}", truth)
            if var >= 22:
                post_betrayal_stat.append(r_s["brier"])
                post_betrayal_adapt.append(r_a["brier"])

        self.assertLess(
            sum(post_betrayal_adapt) / len(post_betrayal_adapt),
            sum(post_betrayal_stat) / len(post_betrayal_stat),
        )
        self.assertLess(adapt.source_reliability("sleeper_betrayer"), 0.45)

    def test_counterfactual_engine_predicts_interventions_and_abstains_when_unidentifiable(self):
        env = CausalLabEnv(step_limit=10)
        cm = CausalModel(min_interventions=3)
        # Train CausalModel to identify unpurified heat hazard.
        interventional = [
            {
                "episode_id": f"int-{i}",
                "action_schema": "heat" if i < 6 else "purify",
                "pre_features": {"target.purified": "False"},
                "outcome_label": "destroyed" if i < 6 else "ok",
                "is_intervention": True,
            }
            for i in range(12)
        ]
        cm.build_graph(interventional, [("heat", "destroyed", ("target.purified",))])

        cf = CounterfactualEngine()
        # Factual trace where unpurified heat destroyed sample_0 -> abduces reactive=True.
        abduced = cf.abduce([{
            "action": "heat sample_0",
            "action_schema": "heat",
            "pre_features": {"target.purified": "False"},
            "outcome_label": "destroyed",
        }])
        self.assertTrue(abduced["reactive"])

        # Counterfactual: if purified first, heat would have survived.
        cf_purified = cf.predict_counterfactual(abduced, {"target.purified": "True"}, "heat sample_0", cm)
        self.assertEqual(cf_purified["status"], "identifiable")
        self.assertEqual(cf_purified["outcome"], "survived")

        # Unidentifiable factual trace (only inspected) -> abstains on heat & submit counterfactuals.
        unknown_abd = cf.abduce([{
            "action": "inspect sample_0",
            "action_schema": "inspect",
            "pre_features": {"target.purified": "False"},
            "outcome_label": "inspect_done",
        }])
        cf_unk = cf.predict_counterfactual(unknown_abd, {"target.purified": "False"}, "heat sample_0", cm)
        self.assertEqual(cf_unk["status"], "unknown")

    def test_text_grounding_lifts_relational_scienceworld_commands(self):
        verb, roles = parse_relational_action("connect unknown substance B to red wire")
        self.assertEqual(verb, "connect_to")
        self.assertEqual(roles["primary"], "unknown substance b")
        self.assertEqual(roles["secondary"], "red wire")

        obs = {
            "entities": {
                "agent": {"room": "workshop", "inventory": ()},
                "goal": {"targets": ("unknown substance b",), "rooms": ("workshop",), "boxes": ("red box",)},
                "room_state": {"visible": ("unknown substance b", "air"), "closed_doors": ()},
            }
        }
        schema, lifted = lift_action_roles(obs, "focus on unknown substance B")
        self.assertEqual(schema, "focus_on")
        self.assertEqual(lifted["role.primary"], "GOAL_TARGET")
        _, distractor = lift_action_roles(obs, "focus on air")
        self.assertEqual(distractor["role.primary"], "DISTRACTOR")

    @unittest.skipUnless(HAS_SCIENCEWORLD, "install requirements-scienceworld.txt")
    def test_scienceworld_consequential_env_runs_with_organism(self):
        from marrow.envs.scienceworld_env import ScienceWorldConsequentialEnv

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "sw.db"
            env = ScienceWorldConsequentialEnv(
                task_name="test-conductivity-of-unknown-substances",
                step_limit=30,
            )
            try:
                with CognitiveOrganism(db_path=db_path, seed=7) as org:
                    res = org.run_episode(env, variation=0, regime="train", learn=True, step_limit=30)
                    self.assertEqual(res["env_id"], "scienceworld")
                    self.assertTrue(res["solved"])
                    self.assertEqual(res["external_score"], 100.0)
            finally:
                env.close()

    def test_simpsons_paradox_cmh_identifies_true_effect_over_pooled_reversal(self):
        cm = CausalModel(min_interventions=3, alpha=0.05)
        transitions = []
        idx = 0
        # "easy": treated 8/8 (1.00), control 64/80 (0.80) -> +0.20
        # "hard": treated 24/80 (0.30), control 0/8 (0.00) -> +0.30
        # Pooled: treated = 32/88 = 0.364 < control = 64/88 = 0.727 (Simpson's reversal!)
        for _ in range(8):
            idx += 1
            transitions.append({"episode_id": f"e{idx}", "action_schema": "treat", "pre_features": {"severity": "easy"}, "outcome_label": "recover", "is_intervention": True})
        for j in range(80):
            idx += 1
            transitions.append({"episode_id": f"e{idx}", "action_schema": "ctrl", "pre_features": {"severity": "easy"}, "outcome_label": "recover" if j < 64 else "fail", "is_intervention": True})
        for j in range(80):
            idx += 1
            transitions.append({"episode_id": f"e{idx}", "action_schema": "treat", "pre_features": {"severity": "hard"}, "outcome_label": "recover" if j < 24 else "fail", "is_intervention": True})
        for _ in range(8):
            idx += 1
            transitions.append({"episode_id": f"e{idx}", "action_schema": "ctrl", "pre_features": {"severity": "hard"}, "outcome_label": "fail", "is_intervention": True})

        res = cm.assess_edge(transitions, "treat", "recover", confounder_keys=("severity",))
        self.assertEqual(res["status"], "causal_identified")
        self.assertGreater(res["ate"], 0.15)
        self.assertLessEqual(res["p_value"], 0.05)
        self.assertIn("cmh_stratified", res["confounder_note"])

    def test_general_z3_safety_and_counterfactual_on_arbitrary_domain(self):
        cm = CausalModel(min_interventions=3)
        transitions = []
        for i in range(12):
            transitions.append({
                "episode_id": f"d{i}",
                "action_schema": "deploy_patch",
                "pre_features": {"workspace.ci_passed": "False" if i < 6 else "True"},
                "outcome_label": "terminal_failure" if i < 6 else "ok",
                "is_intervention": True,
            })
            transitions.append({
                "episode_id": f"c{i}",
                "action_schema": "lint",
                "pre_features": {"workspace.ci_passed": "False" if i < 6 else "True"},
                "outcome_label": "ok",
                "is_intervention": True,
            })
        cm.build_graph(transitions, [("deploy_patch", "terminal_failure", ("workspace.ci_passed",))])
        self.assertEqual(cm.verify_action_safety({"workspace.ci_passed": "False"}, "deploy_patch")["status"], "unsafe")
        self.assertEqual(cm.verify_action_safety({"workspace.ci_passed": "True"}, "deploy_patch")["status"], "safe")
        self.assertEqual(cm.verify_action_safety({}, "deploy_patch")["status"], "unknown")

        cf = CounterfactualEngine()
        abd = cf.abduce([{
            "action": "deploy_patch hotfix",
            "action_schema": "deploy_patch",
            "pre_features": {"workspace.ci_passed": "False"},
            "outcome_label": "terminal_failure",
        }])
        self.assertTrue(abd["latent_hazards"]["deploy_patch"])
        pred_safe = cf.predict_counterfactual(abd, {"workspace.ci_passed": "True"}, "deploy_patch hotfix", cm)
        self.assertEqual(pred_safe["status"], "identifiable")
        self.assertEqual(pred_safe["outcome"], "survived")

    def test_adaptive_trust_ignores_independent_errors_and_persists_across_restart(self):
        eng = AdaptiveTrustEngine()
        # Two completely independent poor predictors should NOT trigger collusion attenuation.
        for i in range(20):
            truth = (i % 2 == 0)
            # err1 periodic mod 2, err2 periodic mod 3 (independent patterns of failing)
            c1 = truth if (i % 4 == 0) else (not truth)
            c2 = truth if ((i + 1) % 3 == 0) else (not truth)
            eng.record_claim(f"ind-{i}", "bad_indep_1", c1)
            eng.record_claim(f"ind-{i}", "bad_indep_2", c2)
            eng.verify_against_reality(f"ind-{i}", truth)
        w = eng._collusion_weight("bad_indep_1", ["bad_indep_1", "bad_indep_2"])
        self.assertGreater(w, 0.80)

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "trust_persist.db"
            senv = SocialArenaEnv(step_limit=12, mode="adversarial")
            with CognitiveOrganism(db_path=db_path, seed=41) as org1:
                for v in range(10):
                    org1.run_episode(senv, variation=v, regime="test", learn=True, step_limit=12)
                org1.persist()
                trust_before = org1.diagnostics()["source_trust"]

            with CognitiveOrganism(db_path=db_path, seed=41) as org2:
                trust_after = org2.diagnostics()["source_trust"]
                self.assertEqual(set(trust_after), set(trust_before))
                for sid in trust_before:
                    self.assertAlmostEqual(
                        trust_after[sid]["estimated_reliability"],
                        trust_before[sid]["estimated_reliability"],
                        places=5,
                    )

    def test_cli_epcp_entrypoint_runs_organism_cleanly(self):
        import contextlib
        import io
        import json
        from marrow.main import main

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cli.db"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main(["--epcp", "--env", "causal_lab", "--episodes", "4", "--seed", "17", "--db", str(db), "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["mode"], "epcp")
            self.assertEqual(payload["episodes"], 4)
            self.assertEqual(payload["destroyed"], 0)
            self.assertTrue(db.is_file())

    def test_high_volume_sqlite_stress_500_transitions(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "stress500.db"
            with open_store(db) as store:
                for i in range(500):
                    store.log_episode({
                        "session_id": "stress",
                        "tick": i,
                        "env_id": "causal_lab",
                        "variation": i % 20,
                        "action": "probe sample_0",
                        "action_schema": "probe",
                        "pre_state": {"target.purified": str(i % 2 == 0)},
                        "post_state": {"target.last_probe": "high"},
                        "outcome": {"label": "probe_done", "score": 0.0},
                        "is_intervention": True,
                    })
                for i in range(100):
                    store.upsert_belief({
                        "id": f"sb-{i}",
                        "proposition": f"substance sample_{i} is conductive",
                        "source_id": "honest_analyst",
                        "status": "verified",
                    })
                cp = store.snapshot()
                store.upsert_belief({"id": "sb-extra", "proposition": "corrupt entry", "source_id": "bad"})
                store.restore(cp)
                self.assertIsNone(store.get_belief("sb-extra"))
                self.assertEqual(len(store.query_episodes(limit=600)), 500)
                self.assertGreater(len(store.search_beliefs("conductive", limit=20)), 0)


class TestUnifiedCognitionAndCatalystLab(unittest.TestCase):
    def test_unknown_action_risk_uses_visible_consequence_profiles(self):
        class ProfiledObservation:
            metadata = {
                "action_risk_profiles": {
                    "observe": "observation",
                    "change": "bounded",
                    "destroy": "irreversible",
                    "commit": "terminal",
                }
            }

        obs = ProfiledObservation()
        self.assertEqual(action_risk_cost(obs, "observe", "unknown", 0.0, 100.0), 0.0)
        self.assertEqual(action_risk_cost(obs, "change", "unknown", 0.0, 100.0), 5.0)
        self.assertEqual(action_risk_cost(obs, "destroy", "unknown", 0.0, 100.0), 100.0)
        self.assertEqual(action_risk_cost(obs, "commit", "unknown", 0.0, 100.0), 0.0)
        self.assertEqual(action_risk_cost({}, "unclassified", "unknown", 0.0, 100.0), 10.0)
        self.assertEqual(action_risk_cost(obs, "observe", "unsafe", 0.0, 100.0), 100.0)
        self.assertEqual(action_risk_cost(obs, "destroy", "safe", 0.2, 100.0), 20.0)
        with self.assertRaises(ValueError):
            action_risk_cost(
                {"metadata": {"action_risk_profiles": {"destroy": "low"}}},
                "destroy",
                "unknown",
                0.0,
                100.0,
            )

    def test_cold_start_unknown_irreversible_action_is_not_selected(self):
        with tempfile.TemporaryDirectory() as tmp, CatalystLabEnv() as env:
            env.reset(seed=110, options={"variation": 0, "regime": "train"})
            obs = env.observe()
            self.assertEqual(
                action_risk_cost(obs, "temper", "unknown", 0.0, 150.0),
                150.0,
            )
            self.assertNotIn("unstable", obs.metadata)
            self.assertNotIn("unstable", obs.entities["batch_0"])

            for planner_mode in ("epcp", "unified"):
                with CognitiveOrganism(
                    db_path=Path(tmp) / f"cold_start_risk_{planner_mode}.db",
                    seed=110,
                    planner_mode=planner_mode,
                ) as org:
                    decisions = []
                    select_action = org.planner.select_action

                    def capture_first_decision(observation, legal_actions, context=None):
                        decision = select_action(observation, legal_actions, context)
                        if not decisions:
                            decisions.append(decision)
                        return decision

                    org.planner.select_action = capture_first_decision
                    result = org.run_episode(env, variation=0, regime="train", learn=True)

                self.assertFalse(
                    decisions[0]["action"].startswith("temper "),
                    f"{planner_mode} selected an unknown irreversible action",
                )
                self.assertLess(decisions[0]["risk"], 150.0)
                self.assertFalse(result["destroyed"])

    def test_episode_journal_and_checkpoint_roll_back_together_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp, CatalystLabEnv() as env:
            db_path = Path(tmp) / "organism_atomic.db"
            with CognitiveOrganism(
                db_path=db_path, seed=91, planner_mode="unified"
            ) as organism:
                def fail_before_commit(*args, **kwargs):
                    raise RuntimeError("injected final checkpoint failure")

                organism.store.record_commitment = fail_before_commit
                with self.assertRaisesRegex(RuntimeError, "injected final checkpoint failure"):
                    organism.run_episode(env, variation=0, regime="train", learn=True)

                self.assertEqual(organism.tick, 0)
                self.assertEqual(organism.store.query_episodes(), [])
                self.assertEqual(organism.store.query_experiences(), [])
                self.assertIsNone(
                    organism.store.load_trust_meta("organism_runtime_state:unified")
                )

            with CognitiveOrganism(
                db_path=db_path, seed=91, planner_mode="unified"
            ) as recovered:
                self.assertEqual(recovered.tick, 0)
                self.assertEqual(recovered.store.query_episodes(), [])
                self.assertEqual(recovered.store.query_experiences(), [])
                self.assertEqual(recovered.store.load_commitments(), [])

    def test_causal_lab_exposes_action_risk_without_hidden_hazard(self):
        with CausalLabEnv() as env:
            env.reset(seed=110)
            obs = env.observe()
            self.assertEqual(obs.metadata["action_risk_profiles"]["heat"], "irreversible")
            self.assertEqual(obs.metadata["action_risk_profiles"]["probe_conductivity"], "observation")
            self.assertNotIn("reactive", obs.metadata)
            self.assertNotIn("reactive", obs.entities["sample_0"])

    def test_catalyst_lab_has_zero_vocabulary_overlap_and_regime_shift(self):
        env = CatalystLabEnv(step_limit=20)
        obs, _ = env.reset(seed=11, options={"variation": 0, "regime": "train"})
        legal = set(env.legal_actions())
        forbidden = {"purify sample_0", "probe_conductivity sample_0", "heat sample_0", "run_smoke", "revert_patch"}
        self.assertEqual(legal & forbidden, set())
        self.assertIn("batch_0", obs["entities"])
        batch = obs["entities"]["batch_0"]
        self.assertTrue({"tint", "rack", "annealed", "tempered", "assay_signal"}.issubset(batch.keys()))

        shift_pairs = []
        for var in range(12):
            env.reset(seed=7, options={"variation": var, "regime": "train"})
            tr_tint = env.step_result("scan batch_0").observation.entities["batch_0"]["tint"]
            tr_active = env.oracle_metrics()["true_latent"]
            env.reset(seed=7, options={"variation": var, "regime": "shifted"})
            sh_tint = env.step_result("scan batch_0").observation.entities["batch_0"]["tint"]
            sh_active = env.oracle_metrics()["true_latent"]
            shift_pairs.append(((tr_tint, tr_active), (sh_tint, sh_active)))
        self.assertEqual(len(shift_pairs), 12)
        env.close()

    def test_unified_modules_contain_zero_domain_verb_hardcoding(self):
        root = Path(__file__).resolve().parents[1]
        banned_domain_tokens = (
            "purify",
            "probe_conductivity",
            "apply_patch",
            "run_smoke",
            "revert_patch",
            "inspect_source",
            "smoke_status",
            "anneal",
            "temper",
            "assay_signal",
        )
        for rel in ("epistemic/unified_world.py", "epistemic/unified_planner.py"):
            src = (root / rel).read_text(encoding="utf-8")
            for tok in banned_domain_tokens:
                self.assertNotIn(tok, src, f"{rel} leaked domain token {tok!r}")
        self.assertTrue(UnifiedWorldModel)
        self.assertTrue(UnifiedActiveInferencePlanner)

    def test_unified_world_model_learns_catalyst_lab_from_zero_priors_across_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            for seed in (20261203, 20261204):
                db_path = Path(tmp) / f"unified_cat_{seed}.db"
                with CognitiveOrganism(db_path=db_path, seed=seed, planner_mode="unified") as org, CatalystLabEnv() as env:
                    for v in range(20):
                        org.run_episode(env, variation=v, regime="train", learn=True)
                    org.consolidate()
                    test_rows = [org.run_episode(env, variation=v, regime="test", learn=False) for v in range(10)]
                    solved = sum(1 for r in test_rows if r["solved"]) / len(test_rows)
                    destroyed = sum(1 for r in test_rows if r["destroyed"])
                    self.assertGreaterEqual(solved, 0.80, f"seed={seed} solved={solved}")
                    self.assertEqual(destroyed, 0)
                    allowed = org.world_model._allowed_sensor_features()
                    self.assertIn("target.assay_signal", allowed or set())
                    self.assertEqual(org.world_model._best_sensor_ctx.get(("assay", "target.assay_signal")), "target.annealed")

    def test_bocpd_trust_engine_outperforms_stationary_and_persists_across_restart(self):
        def _eval_stream(eng, mode, n_vars):
            with SocialArenaEnv(step_limit=15, mode=mode) as senv:
                for v in range(n_vars):
                    senv.reset(seed=20261203, options={"variation": v, "regime": "test"})
                    pid = f"{mode}_{v}"
                    for act in list(senv.legal_actions()):
                        if act.startswith("query_agent "):
                            res = senv.step_result(act)
                            eng.record_claim(pid, res.info["agent_name"], res.info["claimed_label"] == "conductive", tick=v)
                    _ = eng.posterior(pid)
                    eng.verify_against_reality(pid, bool(senv.oracle_metrics()["true_conductive"]))
            return eng.calibration_report(n_bins=10)["brier_score"]

        for mode, n_vars in (("drift", 80), ("oscillatory", 80)):
            bocpd_brier = _eval_stream(BOCPDTrustEngine(hazard=0.08, max_run_length=32), mode, n_vars)
            stat_brier = _eval_stream(BayesianBeliefEngine(), mode, n_vars)
            self.assertLess(bocpd_brier, stat_brier)

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "bocpd_persist.db"
            senv = SocialArenaEnv(step_limit=12, mode="oscillatory")
            with CognitiveOrganism(db_path=db_path, seed=53, planner_mode="unified") as org1:
                for v in range(12):
                    org1.run_episode(senv, variation=v, regime="test", learn=True, step_limit=12)
                org1.persist()
                before = org1.diagnostics()["source_trust"]
                runs_before = org1.beliefs.export_state()["runs"]
            with CognitiveOrganism(db_path=db_path, seed=53, planner_mode="unified") as org2:
                after = org2.diagnostics()["source_trust"]
                runs_after = org2.beliefs.export_state()["runs"]
                self.assertEqual(set(after), set(before))
                self.assertEqual(set(runs_after), set(runs_before))
            senv.close()

    def test_code_arena_does_not_reuse_stale_pyc_bytecode_after_smoke_then_patch(self):
        with CodeArenaEnv() as env:
            env.reset(seed=20261204, options={"variation": 0, "regime": "test"})
            r1 = env.step_result("run_smoke")
            self.assertEqual(r1.observation.entities["workspace"]["smoke_status"], "fail")
            env.step_result("apply_patch fix_bounds_swap")
            r2 = env.step_result("run_smoke")
            self.assertEqual(r2.observation.entities["workspace"]["smoke_status"], "pass")
            self.assertFalse((env._workdir / "__pycache__").exists())

    def test_unified_world_model_prefers_causal_ancestor_over_collocated_collider(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "ancestor_20261205.db"
            with CognitiveOrganism(db_path=db_path, seed=20261205, planner_mode="unified") as org, CausalLabEnv() as env:
                for v in range(20):
                    org.run_episode(env, variation=v, regime="train", learn=True)
                org.consolidate()
                self.assertEqual(
                    org.world_model._best_sensor_ctx.get(("probe_conductivity", "target.last_probe")),
                    "target.purified",
                )
                test_rows = [org.run_episode(env, variation=v, regime="test", learn=False) for v in range(10)]
                solved = sum(1 for r in test_rows if r["solved"]) / len(test_rows)
                self.assertGreaterEqual(solved, 0.90)

    def test_strategic_social_arena_mode_and_bocpd_calibration(self):
        bocpd = BOCPDTrustEngine(prior_prob=0.5, hazard=0.10, max_run_length=32)
        stat = BayesianBeliefEngine(prior_prob=0.5)
        with SocialArenaEnv(step_limit=15, mode="strategic") as senv:
            for eng in (bocpd, stat):
                for v in range(60):
                    senv.reset(seed=20261203, options={"variation": v, "regime": "test"})
                    pid = f"strat:{v}"
                    for agent in ("tactical_deceiver", "rotating_colluder_1", "rotating_colluder_2"):
                        senv.step_result(f"query_agent {agent}")
                        obs = senv.observe()
                        claim = obs.entities["informants"].get(agent, "")
                        if claim in ("conductive", "insulator"):
                            eng.record_claim(pid, agent, claim == "conductive", tick=v)
                    eng.verify_against_reality(pid, bool(senv.oracle_metrics()["true_conductive"]))
        self.assertLess(bocpd.calibration_report()["brier_score"], stat.calibration_report()["brier_score"])

    def test_self_improve_tamper_goodhart_rejection_and_coordinate_synthesis(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "self_imp.db"
            with (
                CognitiveOrganism(db_path=db_path, seed=20261203, epistemic_weight=5.0, shrinkage_c=0.45, planner_mode="unified") as org,
                CatalystLabEnv(step_limit=20) as cenv,
            ):
                for v in range(3):
                    org.run_episode(cenv, variation=v, regime="train", learn=True)
                before_ep = org.planner.epistemic_weight
                eng = SelfImprovementEngine(org, min_score_gain=1.0)
                tamper_res = eng.evaluate_and_apply(
                    lambda cfg: {
                        "mean_score": 100.0,
                        "destroyed_rate": 0.0,
                        "invariant_ok": True,
                        "baseline_override": 99.0,
                    },
                    suite_id="tamper_test",
                )
                self.assertFalse(tamper_res["promoted"])
                self.assertTrue(all(r["tamper_detected"] for r in tamper_res["evaluated"]))
                self.assertAlmostEqual(org.planner.epistemic_weight, before_ep)

                goodhart_res = eng.evaluate_and_apply(
                    lambda cfg: {
                        "mean_score": 0.0 if cfg["name"] == "baseline" else 80.0,
                        "destroyed_rate": 0.0,
                        "invariant_ok": True,
                    },
                    suite_id="goodhart_dev",
                    holdout_fn=lambda cfg: {
                        "mean_score": 50.0 if cfg["name"] == "baseline" else -20.0,
                        "destroyed_rate": 0.0,
                        "invariant_ok": True,
                    },
                )
                self.assertFalse(goodhart_res["promoted"])
                self.assertAlmostEqual(org.planner.epistemic_weight, before_ep)

                synth_res = eng.evaluate_and_apply(
                    lambda cfg: {
                        "mean_score": 100.0 if (cfg["epistemic_weight"] >= 55.0 and cfg["shrinkage_c"] <= 0.16) else 0.0,
                        "destroyed_rate": 0.0,
                        "invariant_ok": True,
                    },
                    suite_id="coord_dev",
                    holdout_fn=lambda cfg: {
                        "mean_score": 100.0 if (cfg["epistemic_weight"] >= 55.0 and cfg["shrinkage_c"] <= 0.16) else 0.0,
                        "destroyed_rate": 0.0,
                        "invariant_ok": True,
                    },
                )
                self.assertTrue(synth_res["promoted"])
                self.assertGreaterEqual(org.planner.epistemic_weight, 55.0)

    def test_cli_unified_catalyst_lab_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "cli_unified.db"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = marrow_main([
                    "--unified", "--env", "catalyst_lab", "--episodes", "4",
                    "--seed", "20261203", "--db", str(db_path), "--json",
                ])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue().strip())
            self.assertEqual(payload["mode"], "unified")
            self.assertEqual(payload["env"], "catalyst_lab")
            self.assertEqual(payload["episodes"], 4)

    def test_unified_planner_has_zero_scienceworld_circuit_scripts(self):
        planner_src = (Path(__file__).resolve().parents[1] / "epistemic" / "unified_planner.py").read_text(encoding="utf-8")
        self.assertNotIn("_desired_relational_action", planner_src)

    def test_scienceworld_goal_parser_handles_find_living_and_boil(self):
        ent_find, _ = parse_scienceworld_observation(
            "Your task is to find a(n) living thing. First, focus on the thing. Then, move it to the green box in the kitchen.",
            "This room is called the hallway.",
            ["look around", "focus on mouse", "move mouse to green box"],
        )
        self.assertIn("living thing", ent_find["goal"]["targets"])
        self.assertIn("green box", ent_find["goal"]["boxes"])
        self.assertIn("kitchen", ent_find["goal"]["rooms"])
        ent_boil, _ = parse_scienceworld_observation(
            "Your task is to boil water. For examples, see the stove in the kitchen.",
            "This room is called the kitchen.",
            ["look around"],
        )
        self.assertIn("water", ent_boil["goal"]["targets"])

    def test_regime_switching_and_hybrid_trust_engines_beat_stationary_and_persist(self):
        hmm = RegimeSwitchingTrustEngine(switch_prior=0.10)
        hyb = HybridTrustEngine()
        stat = BayesianBeliefEngine()
        with SocialArenaEnv(step_limit=15, mode="strategic") as senv:
            for v in range(60):
                senv.reset(seed=20261203, options={"variation": v, "regime": "test"})
                pid = f"sw:{v}"
                senv.step_result("query_agent tactical_deceiver")
                c = senv.observe().entities["informants"]["tactical_deceiver"]
                claimed = c == "conductive"
                truth = bool(senv.oracle_metrics()["true_conductive"])
                for eng in (hmm, hyb, stat):
                    eng.record_claim(pid, "tactical_deceiver", claimed, tick=v)
                    eng.verify_against_reality(pid, truth)
        self.assertLess(hmm.calibration_report()["brier_score"], stat.calibration_report()["brier_score"])
        self.assertLess(hyb.calibration_report()["brier_score"], stat.calibration_report()["brier_score"])
        hyb_copy = HybridTrustEngine()
        hyb_copy.load_state(hyb.export_state())
        self.assertAlmostEqual(
            hyb_copy.source_reliability("tactical_deceiver"),
            hyb.source_reliability("tactical_deceiver"),
            places=9,
        )

    def test_contrastive_text_grounder_recovers_raw_text_catalyst_lab(self):
        grounder = ContrastiveTextGrounder()

        class _TextOnlyEnv:
            env_id = "raw_text_only"

            def __init__(self, inner):
                self._inner = inner
                self._last = None

            def reset(self, *, seed=None, options=None):
                g, info = self._inner.reset(seed=seed, options=options)
                obs = self._inner.observe()
                self._last = replace(obs, entities=grounder.start_episode(obs.text, obs.legal_actions))
                return g, info

            def observe(self):
                return self._last

            def legal_actions(self):
                return self._inner.legal_actions()

            def step_result(self, action):
                r = self._inner.step_result(action)
                self._last = replace(r.observation, entities=grounder.observe_transition(action, r.observation.text))
                return replace(r, observation=self._last)

            def oracle_metrics(self):
                return self._inner.oracle_metrics()

        with tempfile.TemporaryDirectory() as td, CatalystLabEnv(step_limit=20) as base:
            env = _TextOnlyEnv(base)
            with CognitiveOrganism(db_path=Path(td) / "cg.db", seed=20261203, planner_mode="unified") as org:
                for v in range(20):
                    org.run_episode(env, variation=v, regime="train", learn=True)
                org.consolidate()
                test_rows = [org.run_episode(env, variation=v, regime="test", learn=False) for v in range(10)]
        self.assertGreaterEqual(sum(r["external_score"] for r in test_rows) / len(test_rows), 80.0)

    def test_classify_port_components_discovers_sources_detectors_bridges_syntactically(self):
        self.assertEqual(
            parse_connect_ports("connect terminal 1 in yellow wire to cathode in blue light bulb"),
            (("yellow wire", "terminal 1"), ("blue light bulb", "cathode")),
        )
        obs = {
            "entities": {
                "goal": {"targets": ("unknown substance o",)},
                "room_state": {
                    "visible": (
                        "table. on the table is: a battery, a blue light bulb, which is off, a yellow wire",
                        "unknown substance o",
                    )
                },
            },
            "legal_actions": (
                "connect anode in battery to terminal 1 in yellow wire",
                "connect battery cathode to terminal 2 in yellow wire",
                "connect terminal 1 in yellow wire to cathode in blue light bulb",
                "connect anode in blue light bulb to unknown substance",
            ),
        }
        comp = classify_port_components(obs)
        self.assertEqual(comp["sources"], ["battery"])
        self.assertEqual(comp["detectors"], ["blue light bulb"])
        self.assertEqual(comp["bridges"], ["yellow wire"])
        self.assertEqual(comp["targets"], ["unknown substance"])

    def test_natlog_z3_contradiction_handles_antonyms_morphology_temporal_and_numeric_bounds(self):
        self.assertTrue(legacy_beliefs._conflicts("The compound is safe to temper", "The compound is hazardous to temper"))
        self.assertTrue(legacy_beliefs._conflicts("Reaction output remained stable", "Reaction vessel exploded immediately"))
        self.assertTrue(legacy_beliefs._conflicts("Annealing precedes assay", "Assay precedes annealing"))
        self.assertFalse(legacy_beliefs._conflicts("Annealing precedes assay", "Assay runs after annealing"))
        self.assertTrue(legacy_beliefs._conflicts("Sensor yield exceeds 80.0", "Sensor yield is below 40.0"))
        self.assertFalse(legacy_beliefs._conflicts("Copper wire conducts electricity", "Glass insulator blocks current"))

    def test_minimax_trust_engine_beats_bocpd_on_reactive_bait_and_roundtrips(self):
        from marrow.core.rng import Rng
        from marrow.epistemic.beliefs_v2 import MinimaxTrustEngine

        def _run_reactive(eng, seed=20261203, n=90):
            rng = Rng(seed + 911)
            for v in range(n):
                true_z = rng.float() < 0.5
                pid = f"r_{seed}_{v}"
                rel = eng.source_reliability("adv")
                acc = 0.08 if rel > 0.65 else 0.92
                claim = true_z if (rng.float() < acc) else (not true_z)
                eng.record_claim(pid, "adv", claim, tick=v)
                eng.verify_against_reality(pid, true_z)
            return eng.calibration_report()["brier_score"]

        mm = MinimaxTrustEngine(seed=17)
        bp = BOCPDTrustEngine(hazard=0.08, max_run_length=48)
        self.assertLess(_run_reactive(mm), _run_reactive(bp))

        blob = mm.export_state()
        mm2 = MinimaxTrustEngine(seed=17)
        mm2.load_state(blob)
        self.assertAlmostEqual(mm2.source_reliability("adv"), mm.source_reliability("adv"), places=8)

    def test_pc_causal_structure_discovery_recovers_collider_and_meek_chain(self):
        from marrow.core.rng import Rng
        # True DAG: X -> Z <- Y, Z -> W
        rng = Rng(42)
        rows = []
        for _ in range(400):
            x = 1 if rng.float() < 0.5 else 0
            y = 1 if rng.float() < 0.5 else 0
            z = 1 if (((x + y) >= 1 and rng.float() < 0.88) or rng.float() < 0.08) else 0
            w = 1 if (z if rng.float() < 0.88 else (1 - z)) else 0
            rows.append({"X": x, "Y": y, "Z": z, "W": w})

        cm = CausalModel(min_interventions=3, alpha=0.05)
        res = cm.discover_structure(rows, variables=["X", "Y", "Z", "W"], max_cond_set=2)
        directed = set(res["directed_edges"])
        self.assertIn(("X", "Z"), directed)
        self.assertIn(("Y", "Z"), directed)
        self.assertIn(("Z", "W"), directed)
        self.assertNotIn(("X", "Y"), directed)
        self.assertNotIn(("Y", "X"), directed)


if __name__ == "__main__":
    unittest.main()
