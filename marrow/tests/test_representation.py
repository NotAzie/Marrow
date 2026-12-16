"""Comprehensive Phase 4 Representation test suite: VSA/SSP compositionality, Oja latent space, Bayes-Ball d-sep vs networkx, bisimulation, lifted procedures, 2PC rollback, and benchmarks."""

import math
import tempfile
import time
import unittest
from pathlib import Path

import networkx as nx
import numpy as np

from marrow.core.rng import Rng
from marrow.perception import PerceptualCortex
from marrow.representation import (
    ConceptSpace,
    EpisodicTraceStore,
    FrameSchema,
    KnowledgeGraph,
    LatentSpace,
    ProceduralSchema,
    ProcedureInducer,
    RepresentationCortex,
    SchemaLibrary,
    StateAbstractor,
    SymbolicSpace,
    SymbolTable,
)
from marrow.runtime.kernel import RuntimeKernel


def _gauss(rng, mu=0.0, sigma=1.0):
    u1 = max(1e-9, rng.float(1e-9, 1.0))
    u2 = rng.float(0.0, 1.0)
    return mu + sigma * math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def _make_rgb(w, h, bg=(20, 20, 20), blobs=()):
    buf = bytearray(w * h * 3)
    for i in range(w * h):
        o = i * 3
        buf[o], buf[o + 1], buf[o + 2] = bg
    for bx, by, bw, bh, col in blobs:
        for y in range(max(0, by), min(h, by + bh)):
            for x in range(max(0, bx), min(w, bx + bw)):
                o = (y * w + x) * 3
                buf[o], buf[o + 1], buf[o + 2] = col
    return bytes(buf)


class TestPhase4Representation(unittest.TestCase):
    def test_latent_space_sanger_oja_subspace_and_ood_detection(self):
        rng = Rng(101)
        ls = LatentSpace(input_dim=8, latent_dim=2, lr=0.18)
        # Rotated 2D ground-truth subspace inside R^8
        u1 = [1.0, 1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0]
        u2 = [0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, 1.0]
        u1 = [x / 2.0 for x in u1]
        u2 = [x / 2.0 for x in u2]

        samples = []
        for _ in range(300):
            c1, c2 = _gauss(rng, 0.0, 2.5), _gauss(rng, 0.0, 1.2)
            x = [c1 * u1[j] + c2 * u2[j] + _gauss(rng, 0.0, 0.02) for j in range(8)]
            samples.append(x)
            ls.observe(x)

        # Orthonormality W W^T == I_2 within 1e-11
        W = np.array(ls._W)
        ortho_err = float(np.max(np.abs(W @ W.T - np.eye(2))))
        self.assertLess(ortho_err, 1e-11)

        # Principal angle capture against exact NumPy SVD top-2 eigenvectors
        X = np.array(samples)
        X_c = X - X.mean(axis=0)
        _, _, vt = np.linalg.svd(X_c, full_matrices=False)
        V_true = vt[:2]
        # Frobenius norm of projection overlap ||W V_true^T||_F^2 approaches 2.0 for exact 2D SVD subspace
        overlap = float(np.sum((W @ V_true.T) ** 2))
        self.assertGreater(overlap, 1.999)

        in_err = sum(ls.reconstruction_error(s) for s in samples[-20:]) / 20.0
        ood_vec = [0.0, 0.0, 3.0, 3.0, 0.0, 0.0, -3.0, 0.0]  # orthogonal to span(u1, u2)
        ood_err = ls.reconstruction_error(ood_vec)
        self.assertLess(in_err, 0.15)
        self.assertGreater(ood_err, in_err * 20.0)

        # JSON state roundtrip + input validation
        raw = ls.export_state()
        ls2 = LatentSpace(input_dim=8, latent_dim=2)
        ls2.load_state(raw)
        for a_val, b_val in zip(ls.encode(samples[0]), ls2.encode(samples[0])):
            self.assertAlmostEqual(a_val, b_val, places=12)
        with self.assertRaises(ValueError):
            ls.encode([1.0, 2.0])
        with self.assertRaises(ValueError):
            ls.observe([float("nan")] * 8)

        # Extreme [-1e308, +1e308] stability & corrupt load_state validation
        ls_big = LatentSpace(input_dim=4, latent_dim=2)
        ls_big.observe([-1e308, 0.0, 0.0, 0.0])
        r_big = ls_big.observe([1e308, 0.0, 0.0, 0.0])
        self.assertTrue(all(math.isfinite(x) for x in r_big["z"]) and math.isfinite(r_big["recon_error"]) and all(math.isfinite(m) for m in ls_big._mean))
        ls_big.observe([2e305, 0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            ls_big.load_state({"input_dim": 4, "latent_dim": 2, "n": 1, "mean": [float("nan")] * 4, "m2": [0.0] * 4, "cov_m2": [[0.0] * 4] * 4, "W": ls_big._W})

    def test_vsa_symbolic_space_binding_ssp_and_systematicity(self):
        vsa = SymbolicSpace(dim=512, seed=17)
        cube = vsa.symbol("cube")
        sphere = vsa.symbol("sphere")
        agent = vsa.symbol("AGENT")

        # 1. Exact inverse MAP unbinding & non-commutativity of role binding
        bound = vsa.bind(agent, cube)
        self.assertGreater(vsa.similarity(vsa.unbind(bound, agent), cube), 0.999999)
        rb1 = vsa.bind_role("AGENT", cube, order=1)
        rb2 = vsa.bind_role("cube", agent, order=1)
        self.assertLess(abs(vsa.similarity(rb1, rb2)), 0.25)

        # 2. Systematic compositional proposition binding & clean role recovery
        prop = vsa.bundle([
            vsa.bind_role("AGENT", vsa.symbol("red_cube"), order=1),
            vsa.bind_role("RELATION", vsa.symbol("near"), order=2),
            vsa.bind_role("PATIENT", vsa.symbol("blue_sphere"), order=3),
        ])
        self.assertEqual(vsa.query_closest(vsa.unbind_role(prop, "AGENT", order=1), top_k=1)[0]["symbol"], "red_cube")
        self.assertEqual(vsa.query_closest(vsa.unbind_role(prop, "RELATION", order=2), top_k=1)[0]["symbol"], "near")
        self.assertEqual(vsa.query_closest(vsa.unbind_role(prop, "PATIENT", order=3), top_k=1)[0]["symbol"], "blue_sphere")

        # 3. No superposition catastrophe: red@(0.1,0.2)+blue@(0.85,0.8) != red@(0.85,0.8)+blue@(0.1,0.2)
        p_near = vsa.encode_pos(0.15, 0.20)
        p_far = vsa.encode_pos(0.85, 0.80)
        self.assertGreater(vsa.similarity(p_near, vsa.encode_pos(0.18, 0.22)), vsa.similarity(p_near, p_far))

        scene_a = vsa.bundle([vsa.bind(vsa.symbol("red"), p_near), vsa.bind(vsa.symbol("blue"), p_far)])
        scene_b = vsa.bundle([vsa.bind(vsa.symbol("red"), p_far), vsa.bind(vsa.symbol("blue"), p_near)])
        self.assertLess(vsa.similarity(scene_a, scene_b), 0.35)
        dec_red_a = vsa.decode_pos(vsa.unbind(scene_a, vsa.symbol("red")))
        dec_red_b = vsa.decode_pos(vsa.unbind(scene_b, vsa.symbol("red")))
        self.assertLess(math.hypot(dec_red_a["x"] - 0.15, dec_red_a["y"] - 0.20), 0.08)
        self.assertLess(math.hypot(dec_red_b["x"] - 0.85, dec_red_b["y"] - 0.80), 0.08)

        # bool weights / invalid grid_steps / top_k rejected, ad-hoc candidates don't mutate vocab
        with self.assertRaises(ValueError):
            vsa.bundle([cube], weights=[True])
        with self.assertRaises(ValueError):
            vsa.decode_pos(p_near, grid_steps=-5)
        with self.assertRaises(ValueError):
            vsa.query_closest(cube, top_k=-1)
        _ = vsa.query_closest(cube, candidates=["ad_hoc_ghost"], top_k=1)
        self.assertNotIn("ad_hoc_ghost", vsa._vocab)

    def test_symbol_table_and_concept_space_taxonomy_mahalanobis_ood(self):
        st = SymbolTable()
        st.intern("obj_1", sym_type="object", referent_id="trk_1", aliases=["red_cube", "target_block"], metadata={"color": "red"})
        self.assertEqual(st.resolve("red_cube")["name"], "obj_1")
        self.assertEqual(st.by_referent("trk_1")["name"], "obj_1")

        st_copy = SymbolTable()
        st_copy.load_state(st.export_state())
        self.assertEqual(st_copy.resolve("target_block")["metadata"]["color"], "red")

        # Alias merge drops orphan symbol & referent update clears stale key
        st2 = SymbolTable()
        st2.intern("B", referent_id="r_old")
        st2.intern("A", referent_id="r_new", aliases=["B"])
        self.assertEqual(st2.all_names(), ["A"])
        self.assertEqual(st2.resolve("B")["name"], "A")
        st2.intern("A", referent_id="r_final")
        self.assertIsNone(st2.by_referent("r_new"))
        self.assertEqual(st2.by_referent("r_final")["name"], "A")

        cs = ConceptSpace(latent_dim=4, min_variance=0.02)
        rng = Rng(55)
        for _ in range(12):
            cs.observe_example("object", [_gauss(rng, 0.5, 0.3), 0.5, 0.5, 0.5], parent="entity")
            cs.observe_example("red_block", [_gauss(rng, 0.9, 0.05), _gauss(rng, 0.1, 0.04), _gauss(rng, 0.1, 0.04), 0.2], attributes={"color": "red", "shape": "cube"}, parent="object")
            cs.observe_example("blue_sphere", [_gauss(rng, 0.1, 0.04), _gauss(rng, 0.2, 0.04), _gauss(rng, 0.9, 0.05), 0.8], attributes={"color": "blue", "shape": "sphere"}, parent="object")

        self.assertEqual(cs.ancestors("red_block"), ["object", "entity"])
        with self.assertRaises(ValueError):
            cs.observe_example("entity", [0.0, 0.0, 0.0, 0.0], parent="red_block")

        c_red = cs.classify([0.89, 0.11, 0.12, 0.21], attributes={"color": "red"})
        self.assertFalse(c_red["ood"])
        self.assertEqual(c_red["matches"][0]["concept"], "red_block")
        self.assertGreater(c_red["matches"][0]["probability"], 0.85)

        c_ood = cs.classify([5.0, -5.0, 5.0, -5.0])
        self.assertTrue(c_ood["ood"])

        # NaN/inf min_variance rejected, 1e305 extreme floats don't OverflowError, empty exemplars rejected
        with self.assertRaises(ValueError):
            ConceptSpace(4, min_variance=float("nan"))
        with self.assertRaises(ValueError):
            ConceptSpace(4, min_variance=float("inf"))
        cs_ext = ConceptSpace(latent_dim=4)
        for i in range(18):
            cs_ext.observe_example("big", [1e305 * (1.0 + 0.01 * i), 0.0, 0.0, 0.0])
        cs_ext.observe_example("big_neg", [-1e308, 0.0, 0.0, 0.0])
        cs_ext.observe_example("big_neg", [1e308, 0.0, 0.0, 0.0])
        res_ext = cs_ext.classify([1e305, 0.0, 0.0, 0.0])
        self.assertTrue(math.isfinite(res_ext["best_distance2"]))
        with self.assertRaises(ValueError):
            cs_ext.load_state({"latent_dim": 4, "concepts": {"x": {"name": "x", "n": 1, "mean": [0.0] * 4, "m2": [0.0] * 4, "exemplars": []}}})

    def test_knowledge_graph_hierarchy_inheritance_causal_and_bayes_ball_dsep(self):
        kg = KnowledgeGraph()
        kg.add_node("entity", kind="concept", level=3, attrs={"tangible": True, "hazard": False})
        kg.add_node("reagent", kind="concept", level=2, attrs={"volatile": True})
        kg.add_node("flask_a", kind="object", level=1, attrs={"color": "amber"})
        kg.add_edge("reagent", "is_a", "entity")
        kg.add_edge("flask_a", "is_a", "reagent")
        self.assertEqual(kg.inherited_attrs("flask_a"), {"tangible": True, "hazard": False, "volatile": True, "color": "amber"})

        # DAG cycle enforcement on is_a / causes
        with self.assertRaises(ValueError):
            kg.add_edge("entity", "is_a", "flask_a")
        with self.assertRaises(ValueError):
            kg.add_edge("flask_a", "is_a", "flask_a")

        # Classic causal structures: chain, fork, collider, descendant-of-collider + networkx parity
        # Graph: A -> M -> C;  F -> A, F -> B (fork);  C -> D; A -> X <- B, X -> E (collider + descendant)
        cg = KnowledgeGraph()
        nxg = nx.DiGraph()
        causal_pairs = [("A", "M"), ("M", "C"), ("F", "A"), ("F", "B"), ("A", "X"), ("B", "X"), ("X", "E"), ("C", "D")]
        for u, v in causal_pairs:
            cg.add_edge(u, "causes", v, edge_type="causal", confidence=0.95)
            nxg.add_edge(u, v)

        queries = [
            ({"A"}, {"C"}, {"M", "F", "X"}),
            ({"A"}, {"C"}, set()),
            ({"A"}, {"B"}, set()),
            ({"A"}, {"B"}, {"F"}),
            ({"A"}, {"B"}, {"F", "X"}),
            ({"A"}, {"B"}, {"F", "E"}),
            ({"M"}, {"B"}, {"A", "F"}),
            ({"D"}, {"F"}, {"A"}),
            ({"D"}, {"F"}, {"M"}),
            ({"C"}, {"E"}, {"A", "B"}),
        ]
        for x, y, z in queries:
            got = cg.is_d_separated(x, y, z)
            exp = nx.is_d_separator(nxg, x, y, z)
            self.assertEqual(got, exp, f"Bayes-Ball mismatch on X={x}, Y={y}, Z={z}: got {got}, expected {exp}")

        # Sync CausalModel interventional edge cleanly & test level_view/shortest_path/part_of/atomic batch/load_state cycles
        synced = kg.sync_causal_edges([{"cause": "heat", "effect": "destroyed", "status": "causal_identified", "ate": 0.85, "p_value": 0.002, "hazard_strata": []}])
        self.assertEqual(synced, 1)
        self.assertFalse(kg.is_d_separated(["heat"], ["destroyed"], []))
        self.assertEqual(len(kg.level_view(3)["nodes"]), 1)
        self.assertEqual(len(kg.shortest_path("flask_a", "entity")), 2)
        kg.add_edge("lid", "part_of", "flask_a")
        with self.assertRaises(ValueError):
            kg.add_edge("flask_a", "part_of", "lid")
        self.assertTrue(cg.is_d_separated({"A"}, {"A", "C"}, {"A", "M"}))
        with self.assertRaises(ValueError):
            kg.sync_causal_edges([
                {"cause": "heat", "effect": "vapor", "status": "causal_identified", "p_value": 0.01},
                {"cause": "destroyed", "effect": "heat", "status": "causal_identified", "p_value": 0.01},
            ])
        self.assertEqual(kg.query(src="heat", dst="vapor"), [])
        with self.assertRaises(ValueError):
            kg.load_state({"nodes": {"a": {"id": "a"}, "b": {"id": "b"}}, "edges": [{"src": "a", "rel": "causes", "dst": "b", "edge_type": "causal"}, {"src": "b", "rel": "causes", "dst": "a", "edge_type": "causal"}]})

    def test_episodic_trace_store_and_state_abstractor_bisimulation(self):
        ets = EpisodicTraceStore(max_traces=3)
        ets.add_trace("ep1", [{"action": "move_to red"}, {"action": "grasp red"}, {"action": "release red"}], solved=True, summary_vec=[1.0, 0.0, 0.0, 0.0])
        ets.add_trace("ep2", [{"action": "move_to blue"}, {"action": "inspect blue"}], solved=False, summary_vec=[0.0, 1.0, 0.0, 0.0])
        ets.add_trace("ep3", [{"action": "move_to green"}, {"action": "grasp green"}], solved=True, summary_vec=[0.95, 0.05, 0.0, 0.0])
        ets.add_trace("ep4", [{"action": "wait"}], solved=False, summary_vec=[0.0, 0.0, 1.0, 0.0])
        self.assertEqual(len(ets.all_traces()), 3)  # ring evicted ep1
        sim = ets.retrieve_similar([1.0, 0.0, 0.0, 0.0], top_k=1)
        self.assertEqual(sim[0]["episode_id"], "ep3")
        self.assertEqual(len(ets.match_subsequence(["move_to", "grasp"])), 1)

        abs_ = StateAbstractor(bucket_width=0.25)
        c1 = abs_.abstract_code({"x": 0.11, "color": "red"})
        c2 = abs_.abstract_code({"x": 0.12, "color": "red"})
        c3 = abs_.abstract_code({"x": 0.90, "color": "red"})
        self.assertEqual(c1["signature"], c2["signature"])
        self.assertNotEqual(c1["signature"], c3["signature"])

        # Bisimulation merges s1, s2 (identical outcome laws) while separating hazard state s3
        transitions = (
            [{"state": "s1", "action": "heat", "outcome": "ok"}] * 10
            + [{"state": "s2", "action": "heat", "outcome": "ok"}] * 10
            + [{"state": "s3", "action": "heat", "outcome": "boom"}] * 10
        )
        bis = abs_.fit_bisimulation(transitions, tv_thresh=0.15)
        self.assertEqual(bis["num_classes"], 2)
        self.assertEqual(bis["state_to_class"]["s1"], bis["state_to_class"]["s2"])
        self.assertNotEqual(bis["state_to_class"]["s1"], bis["state_to_class"]["s3"])

        # Tuple->list JSON nativeness, mixed dict keys, 1e308 scale safety, tv_thresh=NaN rejection, reward=NaN & bool vector rejection
        c_mix = abs_.abstract_code({"pos": (1, 2), 9: "z", "huge": 1e308})
        self.assertIsInstance(c_mix["canonical"]["pos"], list)
        self.assertEqual(c_mix["canonical"]["huge"], 1e308)
        with self.assertRaises(ValueError):
            abs_.fit_bisimulation(transitions, tv_thresh=float("nan"))
        with self.assertRaises(ValueError):
            ets.add_trace("bad", [{"action": "a", "reward": float("nan")}])
        with self.assertRaises(ValueError):
            ets.add_trace("bad2", [{"action": "a"}], summary_vec=[True, 1.0])

    def test_schemas_frame_unification_and_lifted_procedure_generalization(self):
        transport = FrameSchema(
            name="transport_block",
            slots={"?actor": "agent", "?obj": "block", "?dst": "zone"},
            defaults={"?actor": "arm_0"},
            constraints=[("neq", "?obj", "?dst"), ("has_attr", "?obj", "color", "red")],
            effects={"?obj.at": "?dst"},
        )
        lib = SchemaLibrary()
        lib.register(transport)

        good = lib.match(
            {"?obj": "cube_1", "?dst": "pad_a"},
            entity_types={"arm_0": "agent", "cube_1": "block", "pad_a": "zone"},
            entity_attrs={"cube_1": {"color": "red"}},
        )
        self.assertTrue(good[0]["ok"])
        self.assertEqual(good[0]["bindings"]["?actor"], "arm_0")

        bad = transport.bind(
            {"?obj": "cube_1", "?dst": "cube_1"},
            entity_types={"arm_0": "agent", "cube_1": "block"},
            entity_attrs={"cube_1": {"color": "blue"}},
        )
        self.assertFalse(bad["ok"])
        self.assertEqual(len(bad["violations"]), 3)

        # Alpha-lifted procedure induction generalizes zero-shot to novel entity "green_sphere"
        ind = ProcedureInducer(min_support=2)
        traces = [
            {"action_seq": ["pick_up red_cube", "move_to goal_a", "release red_cube"], "solved": True, "outcome": "placed"},
            {"action_seq": ["pick_up blue_box", "move_to goal_b", "release blue_box"], "solved": True, "outcome": "placed"},
        ]
        procs = ind.induce(traces)
        self.assertEqual(len(procs), 1)
        self.assertEqual(procs[0].params, ["?x0", "?x1"])
        cmds = procs[0].instantiate({"?x0": "green_sphere", "?x1": "pad_z"})
        self.assertEqual(cmds, ["pick_up green_sphere", "move_to pad_z", "release green_sphere"])

        # Schema & procedure robustness: unknown entity type, None attrs, constraint validation, multi-arg preposition-safe lifting & zero name collisions
        with self.assertRaises(ValueError):
            FrameSchema("bad_c", {"?x": "any"}, constraints=[("invalid_op", "?x")])
        unk = transport.bind({"?obj": "cube_1", "?dst": "unknown_pad"}, entity_types={"arm_0": "agent", "cube_1": "block"}, entity_attrs={"cube_1": None})
        self.assertFalse(unk["ok"])
        self.assertTrue(any(v.startswith("unknown_type:") for v in unk["violations"]))

        rc_proc = RepresentationCortex()
        rc_proc.ingest_episode("c1", [{"action": "   "}, {"action": "pick_up a"}, {"action": "move_to b"}], solved=False, outcome="failed_drop")
        rc_proc.ingest_episode("c2", [{"action": "pick_up c"}, {"action": "move_to d"}], solved=True, outcome="ok_1")
        rc_proc.ingest_episode("c3", [{"action": "pick_up e"}, {"action": "move_to e"}], solved=True, outcome="ok_2")
        rc_proc.ingest_episode("c4", [{"action": "pick_up f"}, {"action": "move_to f"}], solved=True, outcome="ok_2")
        self.assertEqual(len(rc_proc.procedures()), 2)
        for p_obj in rc_proc.procedures().values():
            self.assertNotEqual(p_obj.effects["terminal_outcome"], "failed_drop")
        with self.assertRaises(ValueError):
            procs[0].instantiate({"?x0": "same", "?x1": "same"})

        conn_procs = ind.induce([
            {"action_seq": ["connect to_block to pad_1", "activate pad_1"], "solved": True, "outcome": "lit"},
            {"action_seq": ["connect wire_b to pad_2", "activate pad_2"], "solved": True, "outcome": "lit"},
        ])
        self.assertEqual(len(conn_procs), 1)
        self.assertEqual(conn_procs[0].instantiate({"?x0": "cell_a", "?x1": "led_z"}), ["connect cell_a to led_z", "activate led_z"])

        # Ported connect A anode to B cathode + verify A B shares variables & 4-tuple has_state preconditions work
        ported = ind.induce([
            {"action_seq": ["connect bat_1 anode to bulb_1 cathode", "verify bat_1 bulb_1"], "solved": True, "outcome": "ok"},
            {"action_seq": ["connect bat_2 anode to bulb_2 cathode", "verify bat_2 bulb_2"], "solved": True, "outcome": "ok"},
        ])
        self.assertEqual(len(ported), 1)
        self.assertEqual(ported[0].params, ["?x0", "?x1"])
        self.assertEqual(ported[0].instantiate({"?x0": "cell_x", "?x1": "led_y"}), ["connect cell_x anode to led_y cathode", "verify cell_x led_y"])

        f_pre = FrameSchema("ready_check", {"?a": "agent"}, preconditions=[("has_state", "?a", "ready", "true")])
        lib_pre = SchemaLibrary()
        lib_pre.register(f_pre)
        self.assertFalse(lib_pre.match({"?a": "r1"}, state_facts={"r1.ready": "false"})[0]["ok"])
        self.assertTrue(lib_pre.match({"?a": "r1"}, state_facts={"r1.ready": "true"})[0]["ok"])

    def test_representation_cortex_end_to_end_kernel_2pc_rollback_and_stress_soak(self):
        with tempfile.TemporaryDirectory() as td:
            d_root, s_root = Path(td) / "data", Path(td) / "sbx"
            rgb = _make_rgb(24, 24, blobs=[(4, 10, 4, 4, (240, 30, 30)), (16, 10, 4, 4, (30, 50, 240))])
            with RuntimeKernel(d_root, s_root, seed=11) as k1:
                st = k1.load_or_init_state()
                k1.store.upsert_belief({
                    "id": "b-r1", "proposition": "Door zero is open",
                    "source_id": "sensor", "post_alpha": 3.0, "post_beta": 1.0, "status": "verified",
                })
                # Inject invalid rgb inside perceive_multimodal to force 2PC abort -> self.rep MUST also roll back cleanly!
                with self.assertRaises(ValueError):
                    k1.perceive_multimodal(st, timestamp_ns=10, rgb_frame=(2, 2, b"bad"), text="Door zero is closed")
                self.assertEqual(k1.rep._step_count, 0)
                self.assertEqual(k1.store.get_belief("b-r1")["status"], "verified")

                for step_i in range(3):
                    st, sc = k1.perceive_multimodal(
                        st, timestamp_ns=(step_i + 1) * 50_000_000, dt_s=0.1,
                        rgb_frame=(24, 24, rgb), text="red block near blue box", goal_keywords=["red"],
                    )
                st = k1.register_schema_rep(st, FrameSchema("s_demo", {"?x": "object"}))
                st, _ = k1.ingest_episode_rep(st, "ep_1", [{"action": "pick_up red_cube"}, {"action": "move_to goal_a"}], solved=True, outcome="placed")
                st, _ = k1.ingest_episode_rep(st, "ep_2", [{"action": "pick_up blue_box"}, {"action": "move_to goal_b"}], solved=True, outcome="placed")
                st, sc = k1.perceive_multimodal(st, timestamp_ns=200_000_000, dt_s=0.1, rgb_frame=(24, 24, rgb))
                self.assertEqual(k1.rep._step_count, 4)
                self.assertEqual(len(k1.rep.procedures()), 1)
                self.assertIn("representation", sc)
                self.assertGreaterEqual(sc["representation"]["node_count"], 2)
                self.assertIsNotNone(k1.rep.concepts.get_concept("red"))

            with RuntimeKernel(d_root, s_root, seed=11) as k2:
                st2 = k2.load_or_init_state()
                self.assertEqual(k2.rep._step_count, 4)
                self.assertEqual(len(k2.rep.procedures()), 1)
                self.assertIn("s_demo", k2.rep.schemas._schemas)
                self.assertIsNotNone(k2.rep.concepts.get_concept("red"))
                self.assertGreaterEqual(len(k2.rep.graph._nodes), 2)

            # Corrupt rep_state quarantine rewrites state.json so next perceive_multimodal succeeds cleanly
            import json as _json
            st_file = d_root / "state.json"
            corrupt_doc = _json.loads(st_file.read_text(encoding="utf-8"))
            corrupt_doc["self_model"]["rep_state"]["latent"]["latent_dim"] = 999
            st_file.write_text(_json.dumps(corrupt_doc), encoding="utf-8")
            with RuntimeKernel(d_root, s_root, seed=11) as k3:
                st3 = k3.load_or_init_state()
                self.assertEqual(st3.self_model["rep_state"]["latent"]["latent_dim"], 6)
                st3, sc3 = k3.perceive_multimodal(st3, timestamp_ns=250_000_000, text="blue block", rgb_frame=(24, 24, rgb))
                self.assertEqual(sc3["representation"]["step"], 1)

        # Direct encode_scene & ingest_episode atomicity
        rc_atomic = RepresentationCortex()
        with self.assertRaises(ValueError):
            rc_atomic.encode_scene({"tracked_objects": [{"track_id": "bad", "x": float("nan"), "y": 0.5}]})
        self.assertEqual(rc_atomic._step_count, 0)
        self.assertEqual(len(rc_atomic.graph._nodes), 0)
        with self.assertRaises(ValueError):
            rc_atomic.ingest_episode(
                "ep_bad_causal", [{"action": "heat a"}, {"action": "cool a"}],
                causal_edges=[
                    {"cause": "a", "effect": "b", "status": "causal_identified", "p_value": 0.01},
                    {"cause": "b", "effect": "a", "status": "causal_identified", "p_value": 0.01},
                ],
            )
        self.assertEqual(len(rc_atomic.episodes.all_traces()), 0)

        # 300-step closed-loop PerceptualCortex -> RepresentationCortex determinism & latency benchmark
        def _run_300():
            px = PerceptualCortex(bandwidth_budget=6)
            rc = RepresentationCortex(latent_dim=6, vsa_dim=512, seed=17, max_traces=128)
            t0 = time.perf_counter()
            sigs = []
            for s in range(300):
                bx = 2 + (s % 14)
                fr = _make_rgb(20, 20, blobs=[(bx, 8, 4, 4, (235, 40, 40))])
                sc = px.process_step(timestamp_ns=s * 50_000_000, dt_s=0.05, rgb_frame=(20, 20, fr), text="red block near center" if s % 20 == 0 else None)
                rep = rc.encode_scene(sc)
                sigs.append((rep["step"], rep["abstract_state"], rep["symbol_count"]))
            return sigs, time.perf_counter() - t0, rc

        s1, el, rc_final = _run_300()
        s2, _, _ = _run_300()
        self.assertEqual(s1, s2)
        self.assertEqual(rc_final._step_count, 300)
        self.assertLess(el / 300.0, 0.050)


if __name__ == "__main__":
    unittest.main()
