import unittest

from marrow.tests import support


class TestCapabilityScorecard(unittest.TestCase):
    def test_cli_writes_the_scorecard_without_staging_residue(self):
        from marrow.self.capabilities import main

        with support.temp_dir() as root:
            path = root / "nested" / "CAPABILITIES.md"
            self.assertEqual(main([str(path)]), 0)
            self.assertIn("# MARROW capability scorecard", path.read_text(encoding="utf-8"))
            self.assertEqual(list(path.parent.glob(".marrow-*.tmp")), [])

    def test_scorecard_is_reproducible_and_marks_unproven_capabilities(self):
        from marrow.self.capabilities import render

        report = render()
        self.assertEqual(report, render())
        self.assertIn("Phenomenal consciousness", report)
        self.assertIn("Unknown", report)
        self.assertIn("Absent", report)
        self.assertIn("Functional", report)
        self.assertIn("Emerging", report)
        self.assertIn("Robust", report)
        self.assertIn("Not demonstrated; no behavioral test", report)
        self.assertIn("metaphysical free will are not established", report)

    def test_each_capability_has_evidence_and_a_limit(self):
        from marrow.self.capabilities import scorecard

        entries = scorecard()
        self.assertGreaterEqual(len(entries), 20)
        self.assertEqual(len({entry["name"] for entry in entries}), len(entries))
        for entry in entries:
            self.assertIn(entry["status"], {"Absent", "Emerging", "Functional", "Robust", "Unknown"})
            self.assertTrue(entry["evidence"].strip())
            self.assertTrue(entry["limit"].strip())

    def test_scorecard_never_claims_subjective_experience(self):
        from marrow.self.capabilities import scorecard

        entries = {entry["name"]: entry for entry in scorecard()}
        for name in ("Qualia", "Phenomenal consciousness", "Sentience", "Free will",
                     "Lived empathy"):
            self.assertEqual(entries[name]["status"], "Unknown")
            self.assertIn("not established", entries[name]["limit"].lower())

    def test_scorecard_covers_unproven_functional_analogues_without_overclaiming(self):
        from marrow.self.capabilities import scorecard

        entries = {entry["name"]: entry for entry in scorecard()}
        expected = {
            "Internal state representation": "Emerging",
            "Intentionality": "Emerging",
            "Operational autonomous choice": "Emerging",
            "Tacit knowledge": "Absent",
            "Autopoiesis": "Emerging",
            "Drive conflict resolution": "Emerging",
            "Value formation": "Emerging",
            "Reflection": "Emerging",
            "Robustness against self-delusion": "Emerging",
            "Environmental adaptation": "Emerging",
            "Social reasoning": "Emerging",
        }
        for name, status in expected.items():
            with self.subTest(capability=name):
                self.assertEqual(entries[name]["status"], status)
                self.assertTrue(entries[name]["evidence"].strip())
                self.assertTrue(entries[name]["limit"].strip())
        self.assertIn("objective/criterion mismatch",
                      entries["Robustness against self-delusion"]["limit"])

    def test_scorecard_distinguishes_functional_affect_from_felt_emotion(self):
        from marrow.self.capabilities import scorecard

        entries = {entry["name"]: entry for entry in scorecard()}
        self.assertEqual(entries["Functional affect"]["status"], "Emerging")
        self.assertIn("goal", entries["Functional affect"]["evidence"].lower())
        self.assertIn("does not establish felt emotion",
                      entries["Functional affect"]["limit"].lower())
        self.assertEqual(entries["Subjective emotion"]["status"], "Unknown")
        self.assertIn("not established", entries["Subjective emotion"]["limit"].lower())

    def test_world_model_is_emerging_and_claims_only_exact_support(self):
        from marrow.self.capabilities import scorecard

        entry = next(row for row in scorecard() if row["name"] == "Empirical world model")
        self.assertEqual(entry["status"], "Emerging")
        self.assertIn("exact state/action", entry["limit"])
        self.assertIn("unseen transitions", entry["limit"])
        self.assertIn("bounded multi-step scenarios", entry["evidence"])
        self.assertIn("semantic-store fingerprint", entry["evidence"])
        self.assertIn("budget state", entry["evidence"])
        self.assertIn("opt-in ScienceWorld records", entry["evidence"])
        self.assertIn("variation abstains as unknown", entry["evidence"])

    def test_behavioral_adaptation_is_emerging_and_bounded_to_verified_operations(self):
        from marrow.self.capabilities import scorecard

        entry = next(row for row in scorecard() if row["name"] == "Behavioral adaptation")
        self.assertEqual(entry["status"], "Emerging")
        self.assertIn("verified task success", entry["evidence"])
        self.assertIn("fixed action catalog", entry["limit"])

    def test_procedural_learning_claim_matches_parameterized_task_reuse(self):
        from marrow.self.capabilities import scorecard

        entry = next(row for row in scorecard() if row["name"] == "Procedural learning")
        self.assertEqual(entry["status"], "Emerging")
        self.assertIn("code-versioned catalog", entry["evidence"])
        self.assertIn("not an isolated evaluator", entry["limit"])
        self.assertIn("does not optimize steps", entry["limit"])

    def test_predictive_calibration_is_separate_from_belief_confidence(self):
        from marrow.self.capabilities import scorecard

        entries = {row["name"]: row for row in scorecard()}
        self.assertEqual(entries["Predictive calibration"]["status"], "Emerging")
        self.assertIn("Brier", entries["Predictive calibration"]["evidence"])
        self.assertIn("does not calibrate semantic-belief confidence",
                      entries["Predictive calibration"]["limit"])
        self.assertEqual(entries["Confidence calibration"]["status"], "Emerging")
        self.assertIn("unauthenticated", entries["Confidence calibration"]["limit"])
        self.assertIn("stationary source accuracy", entries["Confidence calibration"]["limit"])
        self.assertIn("no internal confidence estimator",
                      entries["Uncertainty estimation"]["limit"])
        self.assertIn("independently sourced outcomes",
                      entries["Uncertainty estimation"]["evidence"])

    def test_counterevidence_seeking_is_limited_and_source_linked(self):
        from marrow.self.capabilities import scorecard

        entry = next(row for row in scorecard() if row["name"] == "Counterevidence seeking")
        self.assertEqual(entry["status"], "Emerging")
        self.assertIn("exact target fact", entry["evidence"])
        self.assertIn("no candidate's truth", entry["limit"])

    def test_hypothesis_generation_is_observational_and_source_linked(self):
        from marrow.self.capabilities import scorecard

        entry = next(row for row in scorecard() if row["name"] == "Hypothesis generation")
        self.assertEqual(entry["status"], "Emerging")
        self.assertIn("discriminating observation", entry["evidence"])
        self.assertIn("not causal explanations", entry["limit"])

    def test_task_verification_is_emerging_and_limits_its_claim(self):
        from marrow.self.capabilities import scorecard

        entry = next(row for row in scorecard() if row["name"] == "Task-specific verification")
        self.assertEqual(entry["status"], "Emerging")
        self.assertIn("derives criteria from typed goals", entry["evidence"])
        self.assertIn("goals cannot be overridden by inbox content", entry["evidence"])
        self.assertIn("not an isolated evaluator service", entry["limit"])
        self.assertIn("not open-ended intent", entry["limit"])
        self.assertIn("one-step", entry["limit"])

    def test_formal_logical_inference_is_emerging_and_bounded_to_z3_hazards(self):
        from marrow.self.capabilities import render, scorecard

        entry = next(row for row in scorecard() if row["name"] == "Formal logical inference")
        self.assertEqual(entry["status"], "Emerging")
        self.assertIn("Z3", entry["evidence"])
        self.assertIn("causal hazard", entry["evidence"])
        self.assertIn("not open-domain natural language entailment", entry["limit"])
        self.assertIn("| Formal logical inference | Emerging |", render())

    def test_environment_grounding_reports_epcp_and_scienceworld_limits(self):
        from marrow.self.capabilities import scorecard

        entry = next(row for row in scorecard() if row["name"] == "Interactive environment grounding")
        self.assertEqual(entry["status"], "Emerging")
        self.assertIn("CausalLab", entry["evidence"])
        self.assertIn("CodeArena", entry["evidence"])
        self.assertIn("ScienceWorld", entry["evidence"])
        self.assertIn("ScienceWorld", entry["limit"])
        self.assertIn("semantic grounding remains unsolved", entry["limit"])

    def test_cortex_entries_are_present_and_bounded(self):
        from marrow.self.capabilities import scorecard

        entries = {row["name"]: row for row in scorecard()}
        for name in (
            "Perception fusion & anomaly detection",
            "Hierarchical structured representation",
            "Unified closed-loop learning",
        ):
            self.assertIn(name, entries)
            self.assertTrue(entries[name]["evidence"].strip())
            self.assertTrue(entries[name]["limit"].strip())


if __name__ == "__main__":
    unittest.main()
