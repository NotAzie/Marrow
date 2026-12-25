"""Phase 8 Reasoning unit and adversarial tests: abduction, analogy, Allen temporal, spatial, deontic/legal, math/scientific, and ReasoningCortex."""

import unittest

from marrow.reasoning import (
    AbductiveReasoner,
    AnalogicalMapper,
    DeonticLegalReasoner,
    MathematicalScientificReasoner,
    ReasoningCortex,
    TemporalSpatialReasoner,
)


class TestPhase8Reasoning(unittest.TestCase):
    def test_abductive_reasoner_generates_three_plus_novel_minimal_explanations_and_prunes_nogoods(self):
        abd = AbductiveReasoner(max_depth=6, default_cost=1.0)
        rules = [
            {"head": "alarm_ringing", "body": ("smoke_detected",), "cost": 0.2, "prob": 0.8},
            {"head": "alarm_ringing", "body": ("manual_pull",), "cost": 0.4, "prob": 0.7},
            {"head": "alarm_ringing", "body": ("sensor_fault",), "cost": 0.6, "prob": 0.4},
            {"head": "smoke_detected", "body": ("overheated_wire",), "cost": 0.2, "prob": 0.85},
            {"head": "smoke_detected", "body": ("chemical_vapor",), "cost": 0.3, "prob": 0.6},
        ]
        exps = abd.explain(
            observations=["alarm_ringing"],
            rules=rules,
            abducibles={"overheated_wire", "chemical_vapor", "manual_pull", "sensor_fault"},
            nogoods=[("sensor_fault",)],  # contradict sensor_fault via nogood
            top_k=5,
        )
        assump_sets = [tuple(e["assumptions"]) for e in exps]
        self.assertGreaterEqual(len(assump_sets), 3)
        self.assertNotIn(("sensor_fault",), assump_sets)
        self.assertIn(("overheated_wire",), assump_sets)
        self.assertIn(("chemical_vapor",), assump_sets)
        self.assertIn(("manual_pull",), assump_sets)

    def test_analogical_mapper_aligns_solar_system_to_atom_and_transfers_inference(self):
        sme = AnalogicalMapper(beam_width=16)
        solar = [
            ("attracts", "sun", "planet"),
            ("revolves_around", "planet", "sun"),
            ("more_massive", "sun", "planet"),
            ("causes_orbit", "sun", "planet"),
        ]
        atom = [
            ("attracts", "nucleus", "electron"),
            ("revolves_around", "electron", "nucleus"),
            ("more_massive", "nucleus", "electron"),
        ]
        res = sme.map(solar, atom)
        self.assertEqual(res["entity_map"], {"planet": "electron", "sun": "nucleus"})
        self.assertGreaterEqual(res["structural_score"], 3.0)
        inferred = {(inf["rel"], inf["args"]) for inf in res["candidate_inferences"]}
        self.assertIn(("causes_orbit", ("nucleus", "electron")), inferred)

    def test_allen_temporal_algebra_and_spatial_paradox_detection(self):
        ts = TemporalSpatialReasoner()
        ok_res = ts.propagate_allen([
            ("prep", "before", "react"),
            ("react", "meets", "assay"),
        ])
        self.assertTrue(ok_res["consistent"])
        self.assertEqual(ok_res["relations"]["assay|prep"], [">"])

        bad_res = ts.propagate_allen([
            ("prep", "before", "react"),
            ("react", "before", "assay"),
            ("assay", "before", "prep"),
        ])
        self.assertFalse(bad_res["consistent"])

        sp_ok = ts.check_spatial([("a", "left_of", "b"), ("b", "left_of", "c"), ("a", "inside", "box")])
        self.assertTrue(sp_ok["consistent"])
        sp_bad = ts.check_spatial([("a", "left_of", "b"), ("b", "left_of", "c"), ("c", "left_of", "a")])
        self.assertFalse(sp_bad["consistent"])
        self.assertTrue(sp_bad["x_cycle"])

    def test_deontic_legal_reasoner_resolves_priority_and_lex_specialis(self):
        legal = DeonticLegalReasoner()
        rules = [
            {"id": "general_ban", "action": "vent_valve", "when": ["pressurized"], "modality": "forbidden", "priority": 1.0},
            {"id": "emergency_override", "action": "vent_valve", "when": ["pressurized", "overpressure_critical"], "modality": "obligatory", "priority": 1.0},
            {"id": "permit_log", "action": "log_state", "when": ["pressurized"], "modality": "permitted", "priority": 1.0},
        ]
        res = legal.evaluate(
            facts=["pressurized", "overpressure_critical"],
            rules=rules,
            actions=["vent_valve", "log_state", "idle"],
        )
        self.assertEqual(res["vent_valve"]["status"], "obligatory")
        self.assertTrue(res["vent_valve"]["allowed"])
        self.assertEqual(res["vent_valve"]["winning_rule"], "emergency_override")
        self.assertEqual(res["vent_valve"]["overridden"], ["general_ban"])
        self.assertEqual(res["log_state"]["status"], "permitted")
        self.assertEqual(res["idle"]["status"], "neutral")

    def test_math_linear_solver_scientific_eig_and_hybrid_cortex_roundtrip(self):
        rc = ReasoningCortex()
        sol = rc.math_science.solve_linear_system([[2.0, 1.0], [1.0, -1.0]], [5.0, 1.0])
        self.assertEqual(sol["status"], "solved")
        self.assertAlmostEqual(sol["solution"][0], 2.0, places=6)
        self.assertAlmostEqual(sol["solution"][1], 1.0, places=6)

        exp = rc.math_science.design_experiment(
            {"H1": 0.5, "H2": 0.5},
            {
                "uninformative_probe": {"H1": {"pos": 0.5, "neg": 0.5}, "H2": {"pos": 0.5, "neg": 0.5}},
                "discriminating_assay": {"H1": {"pos": 0.95, "neg": 0.05}, "H2": {"pos": 0.05, "neg": 0.95}},
            },
        )
        self.assertEqual(exp["best_experiment"], "discriminating_assay")
        self.assertGreater(exp["ranked"][0]["eig_bits"], 0.5)

        hyb = rc.hybrid_rank_hypotheses(
            {"h_bad": 0.7, "h_good": 0.3},
            {"h_bad": "forbidden", "h_good": "consistent"},
        )
        self.assertFalse(hyb["all_falsified"])
        self.assertEqual(hyb["distribution"]["h_bad"], 0.0)
        self.assertAlmostEqual(hyb["distribution"]["h_good"], 1.0, places=6)

        blob = rc.export_state()
        rc2 = ReasoningCortex()
        rc2.load_state(blob)
        self.assertEqual(rc2._query_count, 1)


if __name__ == "__main__":
    unittest.main()
