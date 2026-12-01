"""Contract tests for typed inbox tasks."""

import json
import unittest

from marrow.cognition import tasks
from marrow.cognition import evaluator_catalog


class TaskContractTests(unittest.TestCase):
    def test_parse_returns_detached_contract_with_inbox_provenance(self):
        message = {
            "id": "in-17",
            "text": '{"marrow_task":2,"id":"write-note",'
                    '"goal":{"kind":"file_content","path":"note.txt","expected":"accepted"},'
                    '"steps":[{"op":"write","args":{"path":"note.txt","text":"accepted"}}]}',
        }
        task = tasks.parse(message)
        self.assertEqual(task["id"], "write-note")
        self.assertEqual(task["source_id"], "in-17")
        self.assertEqual(task["goal"], {
            "kind": "file_content", "path": "note.txt", "expected": "accepted",
        })
        self.assertEqual(task["steps"][0]["op"], "write")
        message["text"] = "changed"
        self.assertEqual(task["acceptance"][0]["expected"], b"accepted")
        task["goal"]["expected"] = "mutated after parse"
        self.assertEqual(task["acceptance"][0]["expected"], b"accepted")

    def test_curated_case_supplies_goal_and_marks_evaluation_provenance(self):
        message = {
            "id": "in-evaluator-alpha",
            "text": json.dumps({
                "marrow_task": 2,
                "id": "write-curated-alpha",
                "evaluator_case": "file-content-alpha-v1",
                "steps": [{"op": "write", "args": {
                    "path": "evaluator-alpha.txt",
                    "text": "catalog-controlled alpha\n",
                }}],
            }),
        }

        task = tasks.parse(message)

        self.assertEqual(task["goal"], {
            "kind": "file_content",
            "path": "evaluator-alpha.txt",
            "expected": "catalog-controlled alpha\n",
        })
        self.assertEqual(task["evaluation_authority"], "curated_catalog")
        self.assertEqual(task["evaluation_catalog"], evaluator_catalog.CATALOG_ID)
        self.assertEqual(task["evaluation_fingerprint"], evaluator_catalog.fingerprint())
        self.assertEqual(task["evaluation_case"], "file-content-alpha-v1")

    def test_curated_case_rejects_sender_goal_and_authority_overrides(self):
        base = {
            "marrow_task": 2,
            "id": "spoof-curated-case",
            "evaluator_case": "file-content-alpha-v1",
            "steps": [{"op": "write", "args": {
                "path": "evaluator-alpha.txt", "text": "catalog-controlled alpha\n",
            }}],
        }
        goal_override = dict(base, goal={
            "kind": "file_content", "path": "attacker.txt", "expected": "attacker",
        })
        authority_override = dict(base, evaluation_authority="curated_catalog")

        for document in (goal_override, authority_override):
            with self.subTest(document=document):
                with self.assertRaisesRegex(ValueError, "cannot supply their own goal"):
                    tasks.parse({"id": "in-spoof", "text": json.dumps(document)})

    def test_unknown_curated_case_is_rejected(self):
        message = {
            "id": "in-unknown-case",
            "text": json.dumps({
                "marrow_task": 2,
                "id": "unknown-case",
                "evaluator_case": "not-in-the-catalog",
                "steps": [{"op": "write", "args": {
                    "path": "evaluator-alpha.txt",
                    "text": "catalog-controlled alpha\n",
                }}],
            }),
        }

        with self.assertRaisesRegex(ValueError, "unknown evaluator case"):
            tasks.parse(message)

    def test_plain_messages_are_not_interpreted_as_tasks(self):
        self.assertIsNone(tasks.parse({"id": "in-1", "text": "hello"}))
        self.assertIsNone(tasks.parse({"id": "in-1b", "text": "What does marrow_task mean?"}))

    def test_truncated_task_envelope_is_rejected_not_downgraded_to_chat(self):
        with self.assertRaisesRegex(ValueError, "malformed task JSON"):
            tasks.parse({"id": "in-bad", "text": '{"marrow_task":1,"id":'})

    def test_legacy_sender_authored_acceptance_contract_fails_closed(self):
        message = {"id": "in-legacy", "text": json.dumps({
            "marrow_task": 1,
            "id": "objective-mismatch",
            "objective": "Remove every password from the notes",
            "steps": [{"op": "write", "args": {
                "path": "notes.txt", "text": "Passwords: correcthorse",
            }}],
            "acceptance": [{
                "kind": "file_content", "name": "written bytes",
                "op": "write", "path": "notes.txt", "expected": "Passwords: correcthorse",
            }],
        })}
        with self.assertRaisesRegex(ValueError, "unsupported marrow_task version"):
            tasks.parse(message)

    def test_legacy_queued_contract_is_rejected_and_removed_without_blocking_queue(self):
        import json

        from marrow.tests import support

        legacy = {
            "marrow_task": 1,
            "id": "stale-task",
            "objective": "Old task",
            "steps": [{"op": "write", "args": {"path": "old.txt", "text": "old"}}],
            "acceptance": [{"kind": "file_content", "name": "old", "op": "write",
                            "path": "old.txt", "expected": "old"}],
        }
        current = {
                            "marrow_task": 2,
                            "id": "current-task",
                            "goal": {"kind": "file_content", "path": "current.txt", "expected": "current"},
                            "steps": [{"op": "write", "args": {"path": "current.txt", "text": "current"}}],
        }
        with support.isolated_store() as store:
                            (store / "tasks.json").write_text(json.dumps([
                                {"id": "in-stale", "text": json.dumps(legacy)},
                                {"id": "in-current", "text": json.dumps(current)},
                            ]), encoding="utf-8")
                            selected, rejected = tasks.dequeue([])
                            remaining = json.loads((store / "tasks.json").read_text(encoding="utf-8"))

        self.assertEqual(selected["id"], "current-task")
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["source_id"], "in-stale")
        self.assertIn("legacy queued task rejected", rejected[0]["reason"])
        self.assertEqual(remaining, [])

    def test_task_rejects_missing_acceptance_instead_of_vacuous_success(self):
        message = {"id": "in-2", "text": '{"marrow_task":2,"id":"empty",'
                   '"steps":[{"op":"write","args":{"path":"x","text":"x"}}]}'}
        with self.assertRaisesRegex(ValueError, "goal"):
            tasks.parse(message)

    def test_task_rejects_unknown_or_unsafe_action(self):
        message = {"id": "in-3", "text": '{"marrow_task":2,"id":"escape",'
                   '"goal":{"kind":"file_content","path":"x","expected":"x"},'
                   '"steps":[{"op":"python","args":{}}]}'}
        with self.assertRaisesRegex(ValueError, "operation"):
            tasks.parse(message)

    def test_caller_authored_criteria_and_objective_are_rejected(self):
        message = {"id": "in-4", "text": '{"marrow_task":2,"id":"bad-criterion",'
                   '"objective":"write one thing","goal":{"kind":"file_content","path":"note.txt",'
                   '"expected":"other"},"steps":[{"op":"write","args":{"path":"note.txt","text":"one"}}],'
                   '"acceptance":[{"kind":"invented","name":"must fail"}]}'}
        with self.assertRaisesRegex(ValueError, "objective and acceptance"):
            tasks.parse(message)

    def test_criterion_must_address_an_action_in_the_task(self):
        message = {"id": "in-5", "text": '{"marrow_task":2,"id":"unrelated",'
                   '"goal":{"kind":"file_content","path":"old.txt","expected":"old"},'
                   '"steps":[{"op":"write","args":{"path":"new.txt","text":"new"}}]}'}
        with self.assertRaisesRegex(ValueError, "step path must match"):
            tasks.parse(message)

    def test_typed_task_contract_is_limited_to_one_action(self):
        import json

        task = {
            "marrow_task": 2,
            "id": "partially-verified",
            "goal": {"kind": "file_content", "path": "first.txt", "expected": "one"},
            "steps": [
                {"op": "write", "args": {"path": "first.txt", "text": "one"}},
                {"op": "write", "args": {"path": "second.txt", "text": "two"}},
            ],
        }
        with self.assertRaisesRegex(ValueError, "exactly one step"):
            tasks.parse({"id": "in-partial", "text": json.dumps(task)})

    def test_unsupported_operation_fails_closed(self):
        import json

        task_data = {
            "marrow_task": 2, "id": "move",
            "goal": {"kind": "file_content", "path": "new.txt", "expected": "payload"},
            "steps": [{"op": "move", "args": {"source": "old.txt", "destination": "new.txt"}}],
        }
        with self.assertRaisesRegex(ValueError, "support only"):
            tasks.parse({"id": "in-move", "text": json.dumps(task_data)})

    def test_dequeue_persists_additional_tasks_in_arrival_order(self):
        import json

        from marrow.tests import support

        def message(identifier, path):
            contract = {
                "marrow_task": 2, "id": identifier,
                "goal": {"kind": "file_content", "path": path, "expected": "ok"},
                "steps": [{"op": "write", "args": {"path": path, "text": "ok"}}],
            }
            return {"id": f"in-{identifier}", "text": json.dumps(contract)}

        with support.isolated_store():
            first, rejected = tasks.dequeue([message("one", "one.txt"), message("two", "two.txt")])
            second, rejected_later = tasks.dequeue([])

        self.assertEqual([first["id"], second["id"]], ["one", "two"])
        self.assertEqual((rejected, rejected_later), ([], []))

    def test_project_milestones_resume_in_order_across_dequeues(self):
        import json

        from marrow.tests import support

        project = {
            "marrow_task": 2,
            "id": "research-notes",
            "milestones": [
                {"name": "create outline",
                 "goal": {"kind": "file_content", "path": "outline.txt", "expected": "outline"},
                 "steps": [{"op": "write", "args": {"path": "outline.txt", "text": "outline"}}]},
                {"name": "append evidence",
                 "goal": {"kind": "file_content", "path": "outline.txt", "expected": "outline\nevidence"},
                 "steps": [{"op": "append", "args": {"path": "outline.txt", "text": "\nevidence"}}]},
            ],
        }
        message = {"id": "in-project", "text": json.dumps(project)}
        with support.isolated_store():
            first, rejected = tasks.dequeue([message])
            second, rejected_later = tasks.dequeue([])
            third, final_rejected = tasks.dequeue([])

        self.assertEqual((rejected, rejected_later, final_rejected), ([], [], []))
        self.assertEqual(first["project_id"], "research-notes")
        self.assertEqual(first["milestone"], {"index": 1, "count": 2, "name": "create outline"})
        self.assertEqual(second["project_id"], "research-notes")
        self.assertEqual(second["milestone"], {"index": 2, "count": 2, "name": "append evidence"})
        self.assertEqual(first["source_id"], second["source_id"])
        self.assertIsNone(third)

    def test_project_dependencies_are_validated_and_topologically_ordered(self):
        import json
        from marrow.tests import support

        project = {
            "marrow_task": 2,
            "id": "dependency-project",
            "milestones": [
                {"name": "second", "depends_on": [2],
                 "goal": {"kind": "file_content", "path": "second.txt", "expected": "second"},
                 "steps": [{"op": "write", "args": {"path": "second.txt", "text": "second"}}]},
                {"name": "first",
                 "goal": {"kind": "file_content", "path": "first.txt", "expected": "first"},
                 "steps": [{"op": "write", "args": {"path": "first.txt", "text": "first"}}]},
            ],
        }
        message = {"id": "in-dag", "text": json.dumps(project)}
        with support.isolated_store():
            first, rejected = tasks.dequeue([message])
            second, rejected_later = tasks.dequeue([])

        self.assertEqual(rejected, [])
        self.assertEqual(rejected_later, [])
        self.assertEqual(first["milestone"]["index"], 2)
        self.assertEqual(second["milestone"]["index"], 1)
        self.assertEqual(second["milestone"]["depends_on"], [2])

    def test_project_dependencies_reject_cycles_and_self_dependencies(self):
        import json

        cycle = {
            "marrow_task": 2,
            "id": "cycle-project",
            "milestones": [
                {"name": "one", "depends_on": [2],
                 "goal": {"kind": "file_content", "path": "one.txt", "expected": "one"},
                 "steps": [{"op": "write", "args": {"path": "one.txt", "text": "one"}}]},
                {"name": "two", "depends_on": [1],
                 "goal": {"kind": "file_content", "path": "two.txt", "expected": "two"},
                 "steps": [{"op": "write", "args": {"path": "two.txt", "text": "two"}}]},
            ],
        }
        self_dependency = {
            "marrow_task": 2,
            "id": "self-project",
            "milestones": [
                {"name": "one", "depends_on": [1],
                 "goal": {"kind": "file_content", "path": "one.txt", "expected": "one"},
                 "steps": [{"op": "write", "args": {"path": "one.txt", "text": "one"}}]},
                {"name": "two",
                 "goal": {"kind": "file_content", "path": "two.txt", "expected": "two"},
                 "steps": [{"op": "write", "args": {"path": "two.txt", "text": "two"}}]},
            ],
        }
        for document in (cycle, self_dependency):
            with self.subTest(document=document["id"]):
                with self.assertRaises(ValueError):
                    tasks.parse({"id": "in-bad-project", "text": json.dumps(document)})

    def test_procedure_reference_rejects_unknown_ids_and_incomplete_bindings(self):
        import json

        from marrow.cognition import evaluator_catalog
        from marrow.self import model
        from marrow.tests import support

        with support.isolated_store():
            for index, case_id in enumerate(
                ("file-content-alpha-v1", "file-content-beta-v1"), 1
            ):
                case = evaluator_catalog.resolve(case_id)
                goal = case["goal"]
                model.update({
                    "kind": "tick", "episode": f"ep-{index}",
                    "external_task": {
                        "id": f"task-{index}", "source_id": f"in-{index}",
                        "goal_verified": True,
                        "evaluation_authority": "curated_catalog",
                        "evaluation_catalog": case["catalog_id"],
                        "evaluation_case": case_id,
                        "goal": goal,
                        "steps": [{"op": "write", "args": {
                            "path": goal["path"], "text": goal["expected"],
                        }}],
                    },
                })
            procedure_id = model.procedures()[0]["id"]
            unknown = {"marrow_task": 2, "id": "unknown",
                       "goal": {"kind": "file_content", "path": "new.txt", "expected": "new"},
                       "procedure_id": "proc-missing", "bindings": {},
                       }
            incomplete = dict(unknown, id="incomplete", procedure_id=procedure_id)
            wrong_type = dict(unknown, id="wrong-type", procedure_id=procedure_id,
                              bindings={"step_1_args_path": 9, "step_1_args_text": "new"})
            messages = [
                {"id": "in-unknown", "text": json.dumps(unknown)},
                {"id": "in-incomplete", "text": json.dumps(incomplete)},
                {"id": "in-wrong-type", "text": json.dumps(wrong_type)},
            ]
            selected, rejected = tasks.dequeue(messages)

        self.assertIsNone(selected)
        self.assertEqual([row["source_id"] for row in rejected],
                         ["in-unknown", "in-incomplete", "in-wrong-type"])
        self.assertIn("unknown learned procedure", rejected[0]["reason"])
        self.assertIn("bindings mismatch", rejected[1]["reason"])
        self.assertIn("wrong value type", rejected[2]["reason"])

    def test_ordinary_json_with_procedure_id_is_not_treated_as_a_task(self):
        import json

        from marrow.tests import support

        with support.isolated_store():
            selected, rejected = tasks.dequeue([{
                "id": "in-ordinary-json", "text": json.dumps({"procedure_id": "proc-missing"}),
            }])

        self.assertIsNone(selected)
        self.assertEqual(rejected, [])


if __name__ == "__main__":
    unittest.main()
