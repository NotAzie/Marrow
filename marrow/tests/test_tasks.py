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


if __name__ == "__main__":
    unittest.main()
