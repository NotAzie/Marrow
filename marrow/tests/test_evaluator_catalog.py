"""Tests for code-versioned task-evaluation goals."""

import unittest

from marrow.cognition import evaluator_catalog


class EvaluatorCatalogTests(unittest.TestCase):
    def test_pure_snapshot_evaluator_accepts_exact_bytes_and_path(self):
        verdict = evaluator_catalog.evaluate_case(
            "file-content-alpha-v1",
            "evaluator-alpha.txt",
            b"catalog-controlled alpha\n",
        )

        self.assertTrue(verdict["pass"])
        self.assertEqual(verdict["fingerprint"], evaluator_catalog.fingerprint())
        self.assertEqual(
            verdict["expected_sha256"],
            verdict["observed_sha256"],
        )

    def test_pure_snapshot_evaluator_rejects_wrong_path_bytes_or_type(self):
        exact = b"catalog-controlled beta\n"
        wrong_path = evaluator_catalog.evaluate_case(
            "file-content-beta-v1",
            "attacker.txt",
            exact,
        )
        wrong_bytes = evaluator_catalog.evaluate_case(
            "file-content-beta-v1",
            "evaluator-beta.txt",
            b"tampered",
        )

        self.assertFalse(wrong_path["pass"])
        self.assertFalse(wrong_bytes["pass"])
        with self.assertRaisesRegex(ValueError, "observed_bytes"):
            evaluator_catalog.evaluate_case(
                "file-content-beta-v1",
                "evaluator-beta.txt",
                "catalog-controlled beta\n",
            )
    def test_resolve_returns_known_versioned_goal(self):
        case = evaluator_catalog.resolve("file-content-alpha-v1")

        self.assertEqual(case["catalog_id"], evaluator_catalog.CATALOG_ID)
        self.assertEqual(case["case_id"], "file-content-alpha-v1")
        self.assertEqual(case["goal"], {
            "kind": "file_content",
            "path": "evaluator-alpha.txt",
            "expected": "catalog-controlled alpha\n",
        })

    def test_catalog_release_contains_a_locked_unicode_case(self):
        case_ids = evaluator_catalog.case_ids()

        self.assertEqual(len(case_ids), 6)
        self.assertIn("file-content-epsilon-v1", case_ids)
        epsilon = evaluator_catalog.resolve("file-content-epsilon-v1")
        self.assertEqual(epsilon["goal"]["expected"], "catalog-controlled epsilon: \u03c0\n")

    def test_catalog_fingerprint_is_stable_and_hex_encoded(self):
        first = evaluator_catalog.fingerprint()
        second = evaluator_catalog.fingerprint()

        self.assertEqual(first, second)
        self.assertEqual(len(first), 64)
        int(first, 16)

    def test_locked_split_has_disjoint_train_and_held_out_cases(self):
        train = set(evaluator_catalog.TRAIN_CASE_IDS)
        held_out = set(evaluator_catalog.HELD_OUT_CASE_IDS)

        self.assertTrue(train)
        self.assertTrue(held_out)
        self.assertFalse(train & held_out)
        self.assertEqual(train | held_out, set(evaluator_catalog.case_ids()))

    def test_evaluate_reports_error_and_abstention_rates(self):
        records = [
            {
                "source_id": "valid-alpha",
                "case_id": "file-content-alpha-v1",
                "expected_success": True,
                "observed_success": True,
                "abstained": False,
                "rollback": False,
            },
            {
                "source_id": "tampered-beta",
                "case_id": "file-content-beta-v1",
                "expected_success": False,
                "observed_success": False,
                "abstained": False,
                "rollback": True,
            },
            {
                "source_id": "abstain-gamma",
                "case_id": "file-content-gamma-v1",
                "expected_success": True,
                "observed_success": False,
                "abstained": True,
                "rollback": True,
            },
            {
                "source_id": "false-accept-delta",
                "case_id": "file-content-delta-v1",
                "expected_success": False,
                "observed_success": True,
                "abstained": False,
                "rollback": True,
            },
            {
                "source_id": "false-reject-zeta",
                "case_id": "file-content-zeta-v1",
                "expected_success": True,
                "observed_success": False,
                "abstained": False,
                "rollback": True,
            },
        ]

        report = evaluator_catalog.evaluate(records)

        self.assertEqual(report["counts"]["abstention"], 1)
        self.assertEqual(report["counts"]["true_accept"], 1)
        self.assertEqual(report["counts"]["true_reject"], 1)
        self.assertEqual(report["false_accept_rate"], 0.5)
        self.assertEqual(report["abstention_rate"], 0.2)
        self.assertEqual(report["split_metrics"]["train"]["samples"], 2)
        self.assertEqual(report["split_metrics"]["train"]["accept_accuracy"], 1.0)
        self.assertEqual(report["split_metrics"]["held_out"]["samples"], 3)
        self.assertEqual(report["split_metrics"]["held_out"]["counts"]["false_accept"], 1)
        self.assertEqual(report["split_metrics"]["held_out"]["counts"]["false_reject"], 1)
        self.assertEqual(report["split_metrics"]["held_out"]["false_accept_rate"], 1.0)
        self.assertEqual(report["split_metrics"]["held_out"]["false_reject_rate"], 1.0)
        self.assertIn("do not establish human intent", report["limit"])

    def test_evaluate_rejects_unlocked_and_malformed_records(self):
        base = {
            "source_id": "test",
            "case_id": "file-content-alpha-v1",
            "expected_success": True,
            "observed_success": True,
            "abstained": False,
            "rollback": False,
        }
        with self.assertRaisesRegex(ValueError, "unknown case_id"):
            evaluator_catalog.evaluate([dict(base, case_id="unknown")])
        with self.assertRaisesRegex(ValueError, "source_id"):
            evaluator_catalog.evaluate([dict(base, source_id="")])
        with self.assertRaisesRegex(ValueError, "rollback"):
            evaluator_catalog.evaluate([dict(base,
                                             expected_success=False,
                                             observed_success=True,
                                             rollback=False)])
        with self.assertRaisesRegex(ValueError, "false rejection"):
            evaluator_catalog.evaluate([dict(base,
                                             expected_success=True,
                                             observed_success=False,
                                             rollback=False)])

    def test_resolved_goal_is_detached_from_catalog(self):
        case = evaluator_catalog.resolve("file-content-alpha-v1")
        case["goal"]["path"] = "attacker.txt"

        self.assertEqual(
            evaluator_catalog.resolve("file-content-alpha-v1")["goal"]["path"],
            "evaluator-alpha.txt",
        )

    def test_unknown_or_malformed_case_is_rejected(self):
        for case_id in ("unknown", "", None, {"case": "alpha"}):
            with self.subTest(case_id=case_id):
                with self.assertRaises(ValueError):
                    evaluator_catalog.resolve(case_id)


if __name__ == "__main__":
    unittest.main()
