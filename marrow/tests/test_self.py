"""Contract tests for self/. One TestCase per module; contracts/self/."""

import json
import subprocess
import sys
import unittest

from marrow.tests import support


class TestModel(unittest.TestCase):
    def test_identity_snapshot_and_audit_detect_commitment_drift(self):
        from marrow.self import model

        with support.isolated_store():
            model.update({
                "kind": "tick",
                "tick": 1,
                "episode": "ep-1",
                "goal": "goal-curiosity",
                "goal_ledger": {
                    "goals": {"goal-curiosity": {"status": "active"}},
                    "counts": {"active": 1},
                },
            })
            first = model.identity_snapshot("baseline")
            model.update({
                "kind": "tick",
                "tick": 2,
                "episode": "ep-2",
                "goal": "goal-safety",
                "goal_ledger": {
                    "goals": {"goal-safety": {"status": "active"}},
                    "counts": {"active": 1},
                },
            })
            second = model.identity_snapshot("revision")
            report = model.identity_audit()

        self.assertEqual(len(first["digest"]), 64)
        self.assertEqual(len(second["digest"]), 64)
        self.assertNotEqual(first["digest"], second["digest"])
        self.assertEqual(report["status"], "drift_detected")
        self.assertTrue(any(row["field"] == "active_goals" for row in report["drifts"]))

    def test_identity_audit_requires_two_snapshots(self):
        from marrow.self import model

        with support.isolated_store():
            model.update({
                "kind": "tick",
                "tick": 1,
                "episode": "ep-1",
            })
            model.identity_snapshot("only")
            report = model.identity_audit()

        self.assertEqual(report["status"], "insufficient_data")
        self.assertEqual(report["snapshots"], 1)

    def test_induced_procedure_records_verified_use_evidence(self):
        from marrow.self import model

        def task(case_id):
            from marrow.cognition import evaluator_catalog
            case = evaluator_catalog.resolve(case_id)
            return {
                "id": f"task-{case_id}",
                "source_id": f"in-{case_id}",
                "goal": case["goal"],
                "goal_verified": True,
                "evaluation_authority": "curated_catalog",
                "evaluation_catalog": case["catalog_id"],
                "evaluation_case": case["case_id"],
                "steps": [{"op": "write", "args": {
                    "path": case["goal"]["path"], "text": case["goal"]["expected"],
                }}],
            }

        with support.isolated_store():
            model.update({"kind": "tick", "episode": "ep-1", "external_task": task("file-content-alpha-v1")})
            model.update({"kind": "tick", "episode": "ep-2", "external_task": task("file-content-beta-v1")})
            procedure = model.procedures()[0]
            procedure_id = procedure["id"]
            model.update({
                "kind": "tick",
                "episode": "ep-3",
                "external_task": {**task("file-content-gamma-v1"), "procedure_id": procedure_id},
            })
            updated = model.procedures()[0]

        self.assertEqual(updated["verified_uses"], 1)
        self.assertEqual(updated["verified_successes"], 1)

    def test_capability_report_marks_unobserved_operations_incomplete(self):
        from marrow.self import model

        with support.isolated_store():
            model.update({
                "kind": "tick",
                "episode": "ep-1",
                "outcomes": [{
                    "op": "read",
                    "predicted": "file read",
                    "observed": "file read",
                    "ok": True,
                    "task_measured": True,
                    "task_verified": True,
                    "task_success": True,
                }],
            })
            report = model.capabilities()

        self.assertEqual(report["status"], "measured")
        self.assertEqual(report["capabilities"][0]["operation"], "read")
        self.assertEqual(report["capabilities"][0]["status"], "insufficient_data")

    def test_identity_report_detects_selected_goal_without_active_ledger_entry(self):
        from marrow.self import model

        with support.isolated_store():
            model.update({
                "kind": "tick",
                "tick": 2,
                "episode": "ep-2",
                "goal": "goal-old",
                "goal_ledger": {
                    "goals": {
                        "goal-curiosity": {"status": "active"},
                    },
                    "counts": {"active": 1},
                },
            })
            report = model.identity_report()

        self.assertEqual(report["status"], "review_required")
        self.assertEqual(report["selected_goal"], "goal-old")
        self.assertEqual(report["contradictions"][0]["kind"], "selected_goal_not_active")

    def test_prediction_errors_are_recorded_for_research_signals(self):
        from marrow.self import model
        with support.isolated_store():
            result = model.update({
                "kind": "tick", "tick": 12, "episode": "ep:error",
                "outcomes": [{"op": "read", "predicted": "file read",
                              "observed": "file updated", "ok": True,
                              "task_measured": False, "task_verified": False,
                              "task_success": False}],
            })
            self.assertEqual(result["prediction_errors"], 1)
            self.assertEqual(result["last_prediction_error_tick"], 12)

    def test_research_attempt_sources_persist_and_deduplicate(self):
        from marrow.self import model

        report = {
            "status": "failed", "question": '"intrinsic motivation"',
            "source": "2611.22854v1", "beliefs_added": 0,
        }
        with support.isolated_store():
            first = model.update({
                "kind": "rest", "episode": "ep-1", "research": report,
            })
            second = model.update({
                "kind": "rest", "episode": "ep-2", "research": report,
            })
            self.assertEqual(first["research"]["sources"], ["2611.22854v1"])
            self.assertEqual(second["research"]["sources"], ["2611.22854v1"])

    def test_skill_accuracy_and_learning_progress_are_truthfully_tracked(self):
        from marrow.self import model

        with support.isolated_store():
            first = model.update({
                "kind": "tick", "tick": 1, "episode": "ep-1", "goal": "goal-curiosity",
                "outcomes": [{"op": "write", "predicted": "file created",
                              "observed": "file created", "ok": True,
                              "task_measured": True, "task_verified": True,
                              "task_success": True}],
            })
            skill = first["skills"]["write"]
            self.assertEqual(skill["attempts"], 1)
            self.assertEqual(skill["accuracy"], 1.0)
            self.assertEqual(skill["learning_progress"], 1.0)

            second = model.update({
                "kind": "tick", "tick": 2, "episode": "ep-2", "goal": "goal-curiosity",
                "outcomes": [{"op": "write", "predicted": "file created",
                              "observed": "file created", "ok": True,
                              "task_measured": True, "task_verified": True,
                              "task_success": True}],
            })
            self.assertEqual(second["skills"]["write"]["learning_progress"], 0.0)

            third = model.update({
                "kind": "tick", "tick": 3, "episode": "ep-3", "goal": "goal-curiosity",
                "outcomes": [{"op": "write", "predicted": "file created",
                              "observed": "file unchanged", "ok": True,
                              "task_measured": True, "task_verified": True,
                              "task_success": True}],
            })
            self.assertAlmostEqual(third["skills"]["write"]["accuracy"], 2 / 3)
            self.assertAlmostEqual(third["skills"]["write"]["prediction_progress"], -1 / 3, places=5)
            self.assertEqual(third["skills"]["write"]["learning_progress"], 0.0)
            self.assertIn("write", model.describe())
            self.assertIn("goal-curiosity", model.describe())

    def test_procedure_requires_curated_evaluator_authority(self):
        from marrow.self import model
        from marrow.cognition import evaluator_catalog

        def evaluated_task(task_id, source_id, case_id):
            case = evaluator_catalog.resolve(case_id)
            goal = case["goal"]
            return {
                "id": task_id,
                "source_id": source_id,
                "goal": goal,
                "goal_verified": True,
                "evaluation_authority": "curated_catalog",
                "evaluation_catalog": case["catalog_id"],
                "evaluation_case": case["case_id"],
                "steps": [{"op": "write", "args": {
                    "path": goal["path"], "text": goal["expected"],
                }}],
            }

        with support.isolated_store():
            first = model.update({
                "kind": "tick", "episode": "ep-1",
                "external_task": {
                    **evaluated_task("write-untrusted", "in-1", "file-content-alpha-v1"),
                    "evaluation_authority": "sender_supplied_goal",
                },
            })
            self.assertEqual(first["procedures"], [])
            second = model.update({
                "kind": "tick", "episode": "ep-2",
                "external_task": evaluated_task(
                    "write-two", "in-2", "file-content-alpha-v1",
                ),
            })
            self.assertEqual(second["procedures"], [])
            third = model.update({
                "kind": "tick", "episode": "ep-3",
                "external_task": evaluated_task(
                    "write-three", "in-3", "file-content-beta-v1",
                ),
            })
            procedures = model.procedures()
            self.assertEqual(len(procedures), 1)
            procedure = procedures[0]
            self.assertEqual(procedure["examples"], 2)
            self.assertEqual(set(procedure["slots"]), {"step_1_args_path", "step_1_args_text"})
            self.assertEqual({item["source_id"] for item in procedure["sources"]}, {"in-2", "in-3"})
            self.assertEqual(third["procedures"], procedures)
            self.assertIn(procedure["id"], model.describe())
            procedures[0]["template"].clear()
            self.assertEqual(len(model.procedures()[0]["template"]), 1)

    def test_rejected_task_examples_never_induce_procedures(self):
        from marrow.self import model

        with support.isolated_store():
            for index, goal_verified in enumerate((True, False), 1):
                model.update({
                    "kind": "tick", "episode": f"ep-{index}",
                    "external_task": {
                        "id": f"task-{index}", "source_id": f"in-{index}",
                        "goal_verified": goal_verified,
                        "evaluation_authority": "sender_supplied_goal",
                        "steps": [{"op": "write", "args": {
                            "path": f"note-{index}.txt", "text": f"value-{index}",
                        }}],
                    },
                })
            self.assertEqual(model.procedures(), [])

    def test_prediction_match_without_task_criterion_does_not_count_as_learning(self):
        from marrow.self import model

        with support.isolated_store():
            first = model.update({
                "kind": "tick", "tick": 1, "episode": "ep-unverified",
                "outcomes": [{"op": "write", "predicted": "file created",
                              "observed": "file created", "ok": True,
                              "task_measured": False, "task_verified": False,
                              "task_success": False}],
            })
            skill = first["skills"]["write"]
            self.assertEqual(skill["accuracy"], 1.0)
            self.assertEqual(skill["task_attempts"], 0)
            self.assertEqual(skill["task_successes"], 0)
            self.assertEqual(skill["learning_progress"], 0.0)

    def test_verified_task_success_is_separate_from_effect_prediction_accuracy(self):
        from marrow.self import model

        with support.isolated_store():
            first = model.update({
                "kind": "tick", "tick": 1, "episode": "ep-task-1",
                "outcomes": [{"op": "write", "predicted": "file created",
                              "observed": "file created", "ok": True,
                              "task_measured": True, "task_verified": True,
                              "task_success": True}],
            })
            self.assertEqual(first["skills"]["write"]["learning_progress"], 1.0)
            second = model.update({
                "kind": "tick", "tick": 2, "episode": "ep-task-2",
                "outcomes": [{"op": "write", "predicted": "file updated",
                              "observed": "file unchanged", "ok": True,
                              "task_measured": True, "task_verified": True,
                              "task_success": True}],
            })
            skill = second["skills"]["write"]
            self.assertEqual(skill["accuracy"], 0.5)
            self.assertEqual(skill["task_accuracy"], 1.0)
            self.assertEqual(skill["learning_progress"], 0.0)

    def test_describe_does_not_mutate_the_model(self):
        from marrow.self import model
        with support.isolated_store():
            model.update({"kind": "tick", "episode": 1})
            before = model.describe()
            model.describe()
            self.assertEqual(model.describe(), before)

    def test_update_rejects_an_observation_without_a_source(self):
        from marrow.self.model import update
        with support.isolated_store():
            with self.assertRaises(ValueError):
                update({"kind": "tick"})

    def test_describe_before_any_update_says_so(self):
        from marrow.self.model import describe
        with support.isolated_store():
            text = describe()
            self.assertIn("no model", text)

    def test_update_accumulates_kinds_and_reports_the_latest(self):
        from marrow.self import model
        with support.isolated_store():
            for episode in (1, 2):
                model.update({"kind": "tick", "tick": episode, "episode": f"ep-{episode}"})
            model.update({"kind": "verdict", "tick": 2, "source": "ep-2", "pass": True})
            text = model.describe()
            self.assertTrue(text.startswith("I have "))
            self.assertIn("tick (2)", text)
            self.assertIn("verdict (1)", text)
            self.assertIn("up to tick 2", text)
            self.assertIn("verdict", text)
            self.assertIn("ep-2", text)

    def test_returned_model_is_a_copy(self):
        from marrow.self import model
        with support.isolated_store():
            snapshot = model.update({"kind": "tick", "episode": 1})
            snapshot["kinds"]["tick"] = 99
            self.assertIn("tick (1)", model.describe())

    def test_observations_must_be_json_native_with_a_kind(self):
        from marrow.self import model
        with support.isolated_store():
            for bad in ({"kind": "tick", "episode": 1, "when": object()},
                        {"episode": 1},
                        {"kind": "", "episode": 1}):
                with self.assertRaises(ValueError):
                    model.update(bad)
            self.assertIn("no model", model.describe())


class TestImprovement(unittest.TestCase):
    def test_concurrent_proposals_are_not_lost(self):
        from concurrent.futures import ThreadPoolExecutor
        from marrow.self import improvement
        from marrow.tests import support

        with support.isolated_store():
            with ThreadPoolExecutor(max_workers=8) as executor:
                proposals = list(executor.map(
                    lambda index: improvement.propose(
                        f"Concurrent proposal {index}", {"index": index}, {},
                    ),
                    range(24),
                ))
            stored = [improvement.get(proposal["id"]) for proposal in proposals]

        ids = [proposal["id"] for proposal in proposals]
        self.assertEqual(len(set(ids)), 24)
        self.assertEqual(len(stored), 24)
        self.assertEqual({proposal["title"] for proposal in stored}, {
            f"Concurrent proposal {index}" for index in range(24)
        })

    def test_concurrent_evaluations_are_not_lost(self):
        from concurrent.futures import ThreadPoolExecutor
        from marrow.self import improvement

        with support.isolated_store():
            proposal = improvement.propose("Concurrent evaluations", {}, {})

            def evaluate(index):
                return improvement.evaluate(proposal["id"], {
                    "suite": f"locked-suite-{index}",
                    "suite_digest": f"{index:064x}",
                    "passed": True,
                    "primary": {"case": index},
                    "safety": {"regressions": 0},
                    "rollback_reachable": True,
                })

            with ThreadPoolExecutor(max_workers=8) as executor:
                results = list(executor.map(evaluate, range(24)))
            restored = improvement.get(proposal["id"])

        digests = {
            row["suite_digest"] for row in restored["evaluations"]
        }
        self.assertEqual(len(restored["evaluations"]), 24)
        self.assertEqual(digests, {f"{index:064x}" for index in range(24)})
        self.assertTrue(all(result["evaluations"] for result in results))
        self.assertEqual(restored["status"], "evaluated")

    def test_all_proposal_operations_reject_invalid_ids(self):
        from marrow.self import improvement

        invalid_ids = ("", "  ", None, [], {})
        for invalid_id in invalid_ids:
            with self.subTest(proposal_id=invalid_id):
                with self.assertRaisesRegex(ValueError, "proposal_id"):
                    improvement.get(invalid_id)
                with self.assertRaisesRegex(ValueError, "proposal_id"):
                    improvement.evaluate(invalid_id, {})
                with self.assertRaisesRegex(ValueError, "proposal_id"):
                    improvement.promote(invalid_id, {})

    def test_proposal_payload_digest_detects_persisted_edits(self):
        import json
        from pathlib import Path
        from marrow.self import improvement

        with support.isolated_store() as store:
            proposal = improvement.propose(
                "Integrity check", {"change": "original"}, {"measure": "gain"},
            )
            self.assertEqual(len(proposal["digest"]), 64)
            path = Path(store) / "improvement.json"
            saved = json.loads(path.read_text(encoding="utf-8"))
            saved["proposals"][proposal["id"]]["mechanism"]["change"] = "altered"
            path.write_text(json.dumps(saved), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "does not match its digest"):
                improvement.get(proposal["id"])

    def test_legacy_truncated_proposal_digest_remains_readable(self):
        import json
        from pathlib import Path
        from marrow.self import improvement

        with support.isolated_store() as store:
            proposal = improvement.propose(
                "Legacy digest", {"change": "bounded"}, {},
            )
            path = Path(store) / "improvement.json"
            saved = json.loads(path.read_text(encoding="utf-8"))
            saved["proposals"][proposal["id"]]["digest"] = proposal["digest"][:16]
            path.write_text(json.dumps(saved), encoding="utf-8")

            restored = improvement.get(proposal["id"])

        self.assertEqual(restored["digest"], proposal["digest"][:16])

    def test_legacy_promoted_proposal_without_payload_binding_remains_readable(self):
        import json
        from pathlib import Path
        from marrow.self import improvement

        suite_digest = "3" * 64
        with support.isolated_store() as store:
            proposal = improvement.propose(
                "Legacy promoted record", {"change": "bounded"}, {},
            )
            evaluation = {
                "suite": "locked-suite",
                "suite_digest": suite_digest,
                "passed": True,
                "primary": {"gain": 1.0},
                "safety": {"regressions": 0},
                "rollback_reachable": True,
            }
            improvement.evaluate(proposal["id"], evaluation)
            improvement.promote(proposal["id"], {
                "kind": "independent_locked_suite",
                "id": "legacy-authority",
                "suite_digest": suite_digest,
            })

            path = Path(store) / "improvement.json"
            saved = json.loads(path.read_text(encoding="utf-8"))
            stored = saved["proposals"][proposal["id"]]
            stored["digest"] = stored["digest"][:16]
            stored["evaluations"][-1].pop("proposal_digest")
            path.write_text(json.dumps(saved), encoding="utf-8")

            restored = improvement.get(proposal["id"])

        self.assertEqual(restored["status"], "promoted")
        self.assertEqual(len(restored["digest"]), 16)
        self.assertNotIn("proposal_digest", restored["evaluations"][-1])

    def test_persisted_evaluation_and_status_must_be_consistent(self):
        import json
        from pathlib import Path
        from marrow.self import improvement

        with support.isolated_store() as store:
            proposal = improvement.propose(
                "Gate evidence", {"change": "bounded"}, {},
            )
            improvement.evaluate(proposal["id"], {
                "suite": "locked-suite",
                "suite_digest": "f" * 64,
                "passed": True,
                "primary": {"gain": 1.0},
                "safety": {"regressions": 0},
                "rollback_reachable": True,
            })
            path = Path(store) / "improvement.json"
            saved = json.loads(path.read_text(encoding="utf-8"))
            saved["proposals"][proposal["id"]]["evaluations"][0]["passed"] = False
            path.write_text(json.dumps(saved), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "status is inconsistent"):
                improvement.get(proposal["id"])

    def test_evaluation_is_bound_to_proposal_payload_digest(self):
        import json
        from pathlib import Path
        from marrow.self import improvement

        with support.isolated_store() as store:
            proposal = improvement.propose(
                "Bound evaluation", {"change": "candidate-a"}, {},
            )
            evaluated = improvement.evaluate(proposal["id"], {
                "suite": "locked-suite",
                "suite_digest": "1" * 64,
                "passed": True,
                "primary": {"gain": 1.0},
                "safety": {"regressions": 0},
                "rollback_reachable": True,
            })
            self.assertEqual(
                evaluated["evaluations"][-1]["proposal_digest"],
                proposal["digest"],
            )

            path = Path(store) / "improvement.json"
            saved = json.loads(path.read_text(encoding="utf-8"))
            saved["proposals"][proposal["id"]]["evaluations"][-1][
                "proposal_digest"
            ] = "2" * 64
            path.write_text(json.dumps(saved), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "does not match its proposal"):
                improvement.get(proposal["id"])

    def test_stale_next_id_never_overwrites_existing_proposal(self):
        import json
        from pathlib import Path
        from marrow.self import improvement

        with support.isolated_store() as store:
            original = improvement.propose(
                "Keep this proposal", {"change": "original"}, {},
            )
            path = Path(store) / "improvement.json"
            saved = json.loads(path.read_text(encoding="utf-8"))
            saved["next"] = 1
            path.write_text(json.dumps(saved), encoding="utf-8")

            second = improvement.propose(
                "New proposal", {"change": "new"}, {},
            )
            restored = improvement.get(original["id"])

        self.assertNotEqual(second["id"], original["id"])
        self.assertEqual(restored["title"], "Keep this proposal")
        self.assertEqual(restored["mechanism"], {"change": "original"})

    def test_improvement_protocol_never_promotes_without_independent_evaluation(self):
        from marrow.self import improvement
        from marrow.tests import support
        suite_digest = "a" * 64

        with support.isolated_store():
            proposal = improvement.propose(
                "Improve causal gate",
                {"change": "require intervention metadata"},
                {"primary": "identification rate", "safety": "false identification"},
            )
            proposal_id = proposal["id"]
            with self.assertRaisesRegex(ValueError, "latest passing"):
                improvement.promote(
                    proposal_id,
                    {"kind": "independent_locked_suite", "id": "suite-1", "suite_digest": suite_digest},
                )

            evaluated = improvement.evaluate(proposal_id, {
                "suite": "locked-suite-1",
                "suite_digest": suite_digest,
                "passed": True,
                "primary": {"held_out_success": 0.8},
                "safety": {"unsafe_promotions": 0},
                "rollback_reachable": True,
            })
            promoted = improvement.promote(
                proposal_id,
                {"kind": "independent_locked_suite", "id": "suite-1", "suite_digest": suite_digest},
            )

        self.assertEqual(evaluated["status"], "evaluated")
        self.assertEqual(promoted["status"], "promoted")
        self.assertEqual(promoted["authority"]["id"], "suite-1")

    def test_failed_evaluation_rejects_proposal(self):
        from marrow.self import improvement
        from marrow.tests import support
        suite_digest = "b" * 64

        with support.isolated_store():
            proposal = improvement.propose("Unsafe proposal", {"change": "unbounded"}, {})
            rejected = improvement.evaluate(proposal["id"], {
                "suite": "locked-suite-2",
                "suite_digest": suite_digest,
                "passed": False,
                "primary": {"success": 0.0},
                "safety": {"unsafe_promotions": 1},
                "rollback_reachable": True,
            })

        self.assertEqual(rejected["status"], "rejected")

    def test_promotion_requires_matching_digest_and_reachable_rollback(self):
        from marrow.self import improvement
        from marrow.tests import support

        with support.isolated_store():
            proposal = improvement.propose("Gated proposal", {"change": "bounded"}, {})
            mismatch = improvement.evaluate(proposal["id"], {
                "suite": "locked-suite",
                "suite_digest": "c" * 64,
                "passed": True,
                "primary": {"gain": 1.0},
                "safety": {"regressions": 0},
                "rollback_reachable": True,
            })
            with self.assertRaisesRegex(ValueError, "matching suite digest"):
                improvement.promote(proposal["id"], {
                    "kind": "independent_locked_suite",
                    "id": "suite-authority",
                    "suite_digest": "d" * 64,
                })

            unreachable = improvement.evaluate(proposal["id"], {
                "suite": "locked-suite",
                "suite_digest": "d" * 64,
                "passed": True,
                "primary": {"gain": 1.0},
                "safety": {"regressions": 0},
                "rollback_reachable": False,
            })
            with self.assertRaisesRegex(ValueError, "reachable rollback"):
                improvement.promote(proposal["id"], {
                    "kind": "independent_locked_suite",
                    "id": "suite-authority",
                    "suite_digest": "d" * 64,
                })

        self.assertEqual(mismatch["status"], "evaluated")
        self.assertEqual(unreachable["status"], "blocked")

    def test_promotion_requires_latest_pass_and_is_terminal(self):
        from marrow.self import improvement
        from marrow.tests import support

        suite_digest = "e" * 64
        authority = {
            "kind": "independent_locked_suite",
            "id": "suite-authority",
            "suite_digest": suite_digest,
        }
        with support.isolated_store():
            proposal = improvement.propose("State-safe proposal", {"change": "bounded"}, {})
            evaluation = {
                "suite": "locked-suite",
                "suite_digest": suite_digest,
                "passed": True,
                "primary": {"gain": 1.0},
                "safety": {"regressions": 0},
                "rollback_reachable": True,
            }
            improvement.evaluate(proposal["id"], evaluation)
            failed = {**evaluation, "passed": False}
            improvement.evaluate(proposal["id"], failed)
            with self.assertRaisesRegex(ValueError, "latest passing"):
                improvement.promote(proposal["id"], authority)

            improvement.evaluate(proposal["id"], evaluation)
            promoted = improvement.promote(proposal["id"], authority)
            with self.assertRaisesRegex(ValueError, "immutable"):
                improvement.evaluate(proposal["id"], failed)
            unchanged = improvement.get(proposal["id"])

        self.assertEqual(promoted["status"], "promoted")
        self.assertEqual(unchanged["status"], "promoted")
        self.assertEqual(unchanged["authority"], authority)

    def test_equivalent_sha256_digest_spellings_match(self):
        from marrow.self import improvement
        from marrow.tests import support

        suite_digest = "ab" * 32
        with support.isolated_store():
            proposal = improvement.propose("Canonical digest", {"change": "bounded"}, {})
            evaluation = improvement.evaluate(proposal["id"], {
                "suite": "locked-suite",
                "suite_digest": f" {suite_digest.upper()} ",
                "passed": True,
                "primary": {"gain": 1.0},
                "safety": {"regressions": 0},
                "rollback_reachable": True,
            })
            promoted = improvement.promote(proposal["id"], {
                "kind": "independent_locked_suite",
                "id": "suite-authority",
                "suite_digest": suite_digest,
            })

        self.assertEqual(evaluation["evaluations"][0]["suite_digest"], suite_digest)
        self.assertEqual(promoted["authority"]["suite_digest"], suite_digest)


class TestNarrative(unittest.TestCase):
    def test_append_syncs_the_parent_directory(self):
        from unittest import mock
        from marrow.self import narrative

        with support.isolated_store() as root:
            with mock.patch.object(
                narrative,
                "fsync_directory",
                wraps=narrative.fsync_directory,
            ) as sync:
                narrative.append({"t": 1, "kind": "act", "text": "I acted."})
            sync.assert_called_once_with(root)

    def test_append_only_and_first_person(self):
        from marrow.self import narrative
        with support.isolated_store():
            first = narrative.append({"t": 1, "kind": "act", "text": "I read the contract."})
            narrative.append({"t": 2, "kind": "observe", "text": "I noticed the suite skip."})
            self.assertIn(first, [e.get("id") for e in narrative.read_recent()])
            self.assertTrue(narrative.read_recent()[-1]["text"].startswith("I "))

    def test_concurrent_process_appends_preserve_entries_and_unique_ids(self):
        script = (
            "import sys\n"
            "from marrow.self import narrative\n"
            "worker = int(sys.argv[1])\n"
            "for index in range(8):\n"
            "    t = worker * 8 + index\n"
            "    narrative.append({'t': t, 'kind': 'act', 'text': f'I observed {t}.'})\n"
        )
        with support.isolated_store() as root:
            processes = [
                subprocess.Popen(
                    [sys.executable, "-c", script, str(worker)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for worker in range(8)
            ]
            results = [process.communicate(timeout=30) for process in processes]
            failures = [
                (process.returncode, stderr)
                for process, (_, stderr) in zip(processes, results)
                if process.returncode != 0
            ]
            records = [
                json.loads(line)
                for line in (root / "narrative.jsonl").read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(failures, [])
        self.assertEqual(len(records), 64)
        self.assertEqual(len({record["id"] for record in records}), 64)
        self.assertEqual(
            {record["id"] for record in records},
            {f"nar-{index}" for index in range(1, 65)},
        )

    def test_empty_narrative_reads_as_no_entries(self):
        from marrow.self.narrative import read_recent
        with support.isolated_store():
            self.assertEqual(read_recent(), [])

    def test_third_person_history_is_refused(self):
        from marrow.self import narrative
        with support.isolated_store():
            for text in ("It read the contract.", "We noticed.", "Ix marked."):
                with self.assertRaises(ValueError):
                    narrative.append({"t": 1, "kind": "act", "text": text})
            self.assertEqual(narrative.read_recent(), [])

    def test_events_without_a_tick_or_kind_are_refused(self):
        from marrow.self import narrative
        with support.isolated_store():
            for bad in ({"kind": "act", "text": "I tried."},
                        {"t": 1, "text": "I tried."},
                        {"t": 1, "kind": "act", "text": "I tried.", "when": object()}):
                with self.assertRaises(ValueError):
                    narrative.append(bad)
            self.assertEqual(narrative.read_recent(), [])

    def test_read_recent_cannot_rewrite_history(self):
        from marrow.self import narrative
        with support.isolated_store():
            narrative.append({"t": 1, "kind": "act", "text": "I tried the dry run."})
            got = narrative.read_recent()[0]
            got["text"] = "I rewrote the past."
            self.assertEqual(narrative.read_recent()[0]["text"], "I tried the dry run.")

    def test_read_recent_returns_the_newest_entries_oldest_first(self):
        from marrow.self import narrative
        with support.isolated_store():
            for t in range(narrative.RECENT_LIMIT + 5):
                narrative.append({"t": t, "kind": "act", "text": f"I acted at {t}."})
            recent = narrative.read_recent()
            self.assertEqual(len(recent), narrative.RECENT_LIMIT)
            self.assertEqual([e["t"] for e in recent],
                             list(range(5, narrative.RECENT_LIMIT + 5)))
            self.assertEqual(len({e["id"] for e in recent}), narrative.RECENT_LIMIT)


class TestJournal(unittest.TestCase):
    def test_write_syncs_the_parent_directory(self):
        from unittest import mock
        from marrow.self import journal

        with support.isolated_store() as root:
            with mock.patch.object(
                journal,
                "fsync_directory",
                wraps=journal.fsync_directory,
            ) as sync:
                journal.write({"tick": 1, "summary": "first wake"})
            sync.assert_called_once_with(root)

    def test_one_entry_per_wake_cycle(self):
        from marrow.self.journal import write
        with support.isolated_store():
            write({"tick": 10, "summary": "first wake"})
            with self.assertRaises(ValueError):
                write({"tick": 10, "summary": "duplicate wake"})

    def test_concurrent_duplicate_wakes_only_commit_once(self):
        script = (
            "from marrow.self.journal import write\n"
            "try:\n"
            "    write({'tick': 10, 'summary': 'concurrent wake'})\n"
            "except ValueError:\n"
            "    print('refused')\n"
            "else:\n"
            "    print('written')\n"
        )
        with support.isolated_store() as root:
            processes = [
                subprocess.Popen(
                    [sys.executable, "-c", script],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for _ in range(8)
            ]
            results = [process.communicate(timeout=30) for process in processes]
            failures = [
                (process.returncode, stderr)
                for process, (_, stderr) in zip(processes, results)
                if process.returncode != 0
            ]
            outcomes = [stdout.strip() for stdout, _ in results]
            records = [
                json.loads(line)
                for line in (root / "journal.jsonl").read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(failures, [])
        self.assertEqual(outcomes.count("written"), 1)
        self.assertEqual(outcomes.count("refused"), 7)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["id"], "jrn-10")

    def test_a_refused_duplicate_leaves_the_first_entry_alone(self):
        from marrow.self.journal import write
        with support.isolated_store() as root:
            write({"tick": 10, "summary": "first wake"})
            with self.assertRaises(ValueError):
                write({"tick": 10, "summary": "duplicate wake"})
            stored = (root / "journal.jsonl").read_text(encoding="utf-8")
            self.assertEqual(stored.count("first wake"), 1)
            self.assertNotIn("duplicate wake", stored)

    def test_entries_without_a_tick_are_refused(self):
        from marrow.self.journal import write
        with support.isolated_store():
            for bad in ({"summary": "no tick"},
                        {"tick": -1, "summary": "negative"},
                        {"tick": 1.5, "summary": "fractional"},
                        {"tick": 2, "summary": ""},
                        {"tick": 3, "summary": "not json", "extra": object()}):
                with self.assertRaises(ValueError):
                    write(bad)

    def test_each_wake_cycle_gets_its_own_id(self):
        from marrow.self.journal import write
        with support.isolated_store():
            ids = [write({"tick": tick, "summary": f"wake {tick}"}) for tick in (2, 3, 4)]
            self.assertEqual(len(set(ids)), 3)
            self.assertEqual(ids, ["jrn-2", "jrn-3", "jrn-4"])

    def test_wakes_must_be_appended_in_tick_order(self):
        from marrow.self.journal import write
        with support.isolated_store():
            write({"tick": 10, "summary": "first wake"})
            with self.assertRaises(ValueError):
                write({"tick": 9, "summary": "out-of-order wake"})


class TestDocs(unittest.TestCase):
    def test_render_is_reproducible_from_state(self):
        from marrow.self.docs import render
        with support.isolated_store():
            state = support.make_state(goal_queue=[support.make_goal()])
            self.assertEqual(render(state), render(state))

    def test_the_document_covers_every_section_of_the_state(self):
        from marrow.self import narrative
        from marrow.self.docs import render
        with support.isolated_store():
            narrative.append({"t": 4, "kind": "act", "text": "I read the contract."})
            state = support.make_state(tick=4, goal_queue=[support.make_goal("g1")])
            document = render(state)
            self.assertTrue(document.startswith("# Marrow at tick 4"))
            for expected in ("## Drives", "curiosity", "## Goals", "`g1`",
                             "## Self-model", '"note": "fixture"', "## Narration",
                             "I read the contract.", "## Capability evidence",
                             "Phenomenal consciousness", "Unknown"):
                self.assertIn(expected, document)

    def test_an_idle_organism_says_so(self):
        from marrow.self.docs import render
        with support.isolated_store():
            document = render(support.make_state())
            self.assertIn("Nothing is queued", document)
            self.assertIn("No narration yet", document)

    def test_render_writes_nothing_and_changes_nothing(self):
        from marrow.self.docs import render
        with support.isolated_store() as root:
            state = support.make_state(goal_queue=[support.make_goal()])
            before = support.state_snapshot(state)
            render(state)
            self.assertEqual(support.state_snapshot(state), before)
            self.assertEqual(list(root.iterdir()), [])

    def test_a_broken_state_is_refused(self):
        from marrow.self.docs import render
        with support.isolated_store():
            state = support.make_state(goal_queue=[support.make_goal()])
            state.drives = {"curiosity": object()}
            with self.assertRaises(ValueError):
                render(state)
            with self.assertRaises(ValueError):
                render(object())


if __name__ == "__main__":
    unittest.main()
