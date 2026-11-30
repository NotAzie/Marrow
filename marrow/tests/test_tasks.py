"""Acceptance tests for externally authored task contracts."""

import unittest

from marrow.cognition import tasks


class TaskContractTests(unittest.TestCase):
    def test_parse_returns_detached_contract_with_inbox_provenance(self):
        message = {
            "id": "in-17",
            "text": '{"marrow_task":1,"id":"write-note","objective":"Write the requested note",'
                    '"steps":[{"op":"write","args":{"path":"note.txt","text":"accepted"}}],'
                    '"acceptance":[{"kind":"file_content","name":"note matches request",'
                    '"op":"write","path":"note.txt","expected":"accepted"}]}',
        }
        task = tasks.parse(message)
        self.assertEqual(task["id"], "write-note")
        self.assertEqual(task["source_id"], "in-17")
        self.assertEqual(task["objective"], "Write the requested note")
        self.assertEqual(task["steps"][0]["op"], "write")
        message["text"] = "changed"
        self.assertEqual(task["acceptance"][0]["expected"], b"accepted")

    def test_plain_messages_are_not_interpreted_as_tasks(self):
        self.assertIsNone(tasks.parse({"id": "in-1", "text": "hello"}))
        self.assertIsNone(tasks.parse({"id": "in-1b", "text": "What does marrow_task mean?"}))

    def test_truncated_task_envelope_is_rejected_not_downgraded_to_chat(self):
        with self.assertRaisesRegex(ValueError, "malformed task JSON"):
            tasks.parse({"id": "in-bad", "text": '{"marrow_task":1,"id":'})

    def test_task_rejects_missing_acceptance_instead_of_vacuous_success(self):
        message = {"id": "in-2", "text": '{"marrow_task":1,"id":"empty",'
                   '"objective":"Do a thing","steps":[{"op":"read","args":{"path":"x"}}]}'}
        with self.assertRaisesRegex(ValueError, "acceptance"):
            tasks.parse(message)

    def test_task_rejects_unknown_or_unsafe_action(self):
        message = {"id": "in-3", "text": '{"marrow_task":1,"id":"escape",'
                   '"objective":"Escape","steps":[{"op":"python","args":{}}],'
                   '"acceptance":[{"kind":"exists","name":"artifact"}]}'}
        with self.assertRaisesRegex(ValueError, "operation"):
            tasks.parse(message)

    def test_criteria_are_checked_for_shape_without_planner_context(self):
        message = {"id": "in-4", "text": '{"marrow_task":1,"id":"bad-criterion",'
                   '"objective":"Bad criterion","steps":[{"op":"read","args":{"path":"note.txt"}}],'
                   '"acceptance":[{"kind":"invented","name":"must fail"}]}'}
        with self.assertRaisesRegex(ValueError, "criterion"):
            tasks.parse(message)

    def test_criterion_must_address_an_action_in_the_task(self):
        message = {"id": "in-5", "text": '{"marrow_task":1,"id":"unrelated",'
                   '"objective":"Write the new note",'
                   '"steps":[{"op":"write","args":{"path":"new.txt","text":"new"}}],'
                   '"acceptance":[{"kind":"file_content","name":"unrelated",'
                   '"op":"write","path":"old.txt","expected":"old"}]}'}
        with self.assertRaisesRegex(ValueError, "does not cover any task action"):
            tasks.parse(message)

    def test_every_task_step_requires_its_own_acceptance_coverage(self):
        import json

        task = {
            "marrow_task": 1,
            "id": "partially-verified",
            "objective": "Write two independently checked notes",
            "steps": [
                {"op": "write", "args": {"path": "first.txt", "text": "one"}},
                {"op": "write", "args": {"path": "second.txt", "text": "two"}},
            ],
            "acceptance": [{
                "kind": "file_content", "name": "first note exact",
                "op": "write", "path": "first.txt", "expected": "one",
            }],
        }
        with self.assertRaisesRegex(ValueError, "does not cover task step 2"):
            tasks.parse({"id": "in-partial", "text": json.dumps(task)})

    def test_move_acceptance_text_is_normalized_to_expected_bytes(self):
        import json

        task_data = {
            "marrow_task": 1, "id": "move", "objective": "Move the requested file",
            "steps": [{"op": "move", "args": {"source": "old.txt", "destination": "new.txt"}}],
            "acceptance": [{
                "kind": "filesystem_effect", "name": "move preserves content", "op": "move",
                "source": "old.txt", "destination": "new.txt", "expected": "payload",
            }],
        }
        parsed = tasks.parse({"id": "in-move", "text": json.dumps(task_data)})
        self.assertEqual(parsed["acceptance"][0]["expected"], b"payload")

    def test_dequeue_persists_additional_tasks_in_arrival_order(self):
        import json

        from marrow.tests import support

        def message(identifier, path):
            contract = {
                "marrow_task": 1, "id": identifier, "objective": f"Write {path}",
                "steps": [{"op": "write", "args": {"path": path, "text": "ok"}}],
                "acceptance": [{
                    "kind": "file_content", "name": "exact", "op": "write",
                    "path": path, "expected": "ok",
                }],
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
            "marrow_task": 1,
            "id": "research-notes",
            "objective": "Build a sourced research note",
            "milestones": [
                {"name": "create outline", "steps": [{"op": "write", "args": {
                    "path": "outline.txt", "text": "outline"}}], "acceptance": [
                    {"kind": "file_content", "name": "outline bytes", "op": "write",
                     "path": "outline.txt", "expected": "outline"}]},
                {"name": "append evidence", "steps": [{"op": "append", "args": {
                    "path": "outline.txt", "text": "\nevidence"}}], "acceptance": [
                    {"kind": "file_content", "name": "evidence bytes", "op": "append",
                     "path": "outline.txt", "expected": "outline\nevidence"}]},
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

    def test_procedure_reference_rejects_unknown_ids_and_incomplete_bindings(self):
        import json

        from marrow.self import model
        from marrow.tests import support

        with support.isolated_store():
            for index, path, text in ((1, "one.txt", "one"), (2, "two.txt", "two")):
                model.update({
                    "kind": "tick", "episode": f"ep-{index}",
                    "external_task": {
                        "id": f"task-{index}", "source_id": f"in-{index}",
                        "accepted": True,
                        "steps": [{"op": "write", "args": {"path": path, "text": text}}],
                    },
                })
            procedure_id = model.procedures()[0]["id"]
            unknown = {"marrow_task": 1, "id": "unknown", "objective": "Use routine",
                       "procedure_id": "proc-missing", "bindings": {},
                       "acceptance": [{"kind": "file_content", "name": "exact", "op": "write",
                                       "path": "new.txt", "expected": "new"}]}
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
