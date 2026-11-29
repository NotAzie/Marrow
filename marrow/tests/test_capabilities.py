import unittest


class TestCapabilityScorecard(unittest.TestCase):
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
        for name in ("Qualia", "Phenomenal consciousness", "Sentience"):
            self.assertEqual(entries[name]["status"], "Unknown")
            self.assertIn("not established", entries[name]["limit"].lower())


if __name__ == "__main__":
    unittest.main()
