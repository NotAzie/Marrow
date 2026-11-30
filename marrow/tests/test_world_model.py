import os
import unittest
from unittest import mock

from marrow.tests import support


class TestWorldModel(unittest.TestCase):
    def test_capture_includes_belief_and_budget_consequences(self):
        from marrow.body import budget
        from marrow.cognition.world_model import capture
        from marrow.memory import semantic

        action = {"op": "assert_belief", "args": {
            "statement": "A durable belief changes modeled knowledge.", "source": "arxiv:2401.01234",
        }}
        with support.isolated_store():
            before = capture(action)
            semantic.write({"statement": action["args"]["statement"], "confidence": 0.5}, "arxiv:2401.01234")
            after_belief = capture(action)
            budget.spend(1)
            after_budget = capture(action)

        self.assertNotEqual(before["beliefs"], after_belief["beliefs"])
        self.assertGreater(before["resources"]["budget_units"], after_budget["resources"]["budget_units"])

    def test_filesystem_capture_does_not_rescan_unrelated_internal_stores(self):
        from marrow.cognition.world_model import capture

        with support.temp_dir() as root, mock.patch.dict(os.environ, {"MARROW_SANDBOX": str(root)}), \
             mock.patch("marrow.cognition.world_model.semantic.fingerprint", side_effect=AssertionError("belief store read")), \
             mock.patch("marrow.cognition.world_model.budget.remaining", side_effect=AssertionError("budget store read")):
            state = capture({"op": "read", "args": {"path": "note.txt"}})

        self.assertEqual(state["paths"]["path"]["kind"], "missing")
        self.assertNotIn("beliefs", state)
        self.assertNotIn("resources", state)

    def test_live_tick_records_before_action_after_transitions_in_its_episode(self):
        from marrow.body import watchdog
        from marrow.core.tick import run_tick
        from marrow.memory import episodic

        with support.temp_dir() as root, support.isolated_store(), mock.patch.dict(
            os.environ, {"MARROW_SANDBOX": str(root)}
        ):
            watchdog.arm()
            successor = run_tick(support.make_state())
            entry = episodic.tail(1)[0]

        self.assertEqual(successor.tick, 1)
        body = entry["body"]
        transitions = body["world_transitions"]
        self.assertEqual(len(transitions), len(body["outcomes"]))
        self.assertEqual(
            [transition["effect"] for transition in transitions],
            [outcome["observed"] or "action failed" for outcome in body["outcomes"]],
        )
        self.assertTrue(all("paths" in transition["before"] for transition in transitions))
        self.assertTrue(all("paths" in transition["after"] for transition in transitions))

    def test_tick_records_capture_refusal_without_failing_the_cycle(self):
        from marrow.body import watchdog
        from marrow.core.tick import run_tick
        from marrow.memory import episodic

        with support.temp_dir() as root, support.isolated_store(), mock.patch.dict(
            os.environ, {"MARROW_SANDBOX": str(root)}
        ), mock.patch(
            "marrow.cognition.world_model.capture", side_effect=PermissionError("outside")
        ):
            watchdog.arm()
            successor = run_tick(support.make_state())
            transitions = episodic.tail(1)[0]["body"]["world_transitions"]

        self.assertEqual(successor.tick, 1)
        self.assertTrue(transitions)
        self.assertTrue(all(t["before"] == {"capture": "outside_sandbox"} for t in transitions))
        self.assertTrue(all(t["after"] == {"capture": "outside_sandbox"} for t in transitions))

    def test_unseen_state_action_is_unknown_not_guessed(self):
        from marrow.cognition.world_model import predict

        with support.isolated_store():
            result = predict({"files": {}}, {"op": "write", "args": {"path": "a", "text": "x"}})
            self.assertEqual(result["status"], "unknown")
            self.assertEqual(result["samples"], 0)
            self.assertEqual(result["outcomes"], [])

    def test_model_learns_transition_distribution_and_generates_successors(self):
        from marrow.cognition.world_model import observe, predict, simulate
        from marrow.memory import episodic

        before = {"path": {"kind": "missing"}}
        action = {"op": "write", "args": {"path": "note.md", "text": "x"}}
        created = {"path": {"kind": "file", "digest": "abc"}}
        failed_state = {"path": {"kind": "missing"}}
        with support.isolated_store():
            first = observe(before, action, created, {"effect": "file created", "ok": True})
            second = observe(before, action, failed_state, {"effect": "write denied", "ok": False})
            episodic.append({"t": 1, "kind": "tick", "body": {"world_transitions": [first]}})
            episodic.append({"t": 2, "kind": "tick", "body": {"world_transitions": [second]}})

            result = predict(before, action)
            self.assertEqual(result["status"], "known")
            self.assertEqual(result["samples"], 2)
            self.assertEqual(
                [(row["effect"], row["count"]) for row in result["outcomes"]],
                [("file created", 1), ("write denied", 1)],
            )
            self.assertEqual(simulate(before, action, sample=0)["next_state"], created)
            self.assertEqual(simulate(before, action, sample=1)["next_state"], failed_state)

    def test_empirical_model_persists_and_does_not_mutate_inputs(self):
        from marrow.cognition.world_model import observe, predict
        from marrow.memory import episodic

        before = {"x": 1}
        action = {"op": "list", "args": {"path": "d"}}
        after = {"x": 2}
        outcome = {"effect": "directory listed", "ok": True}
        copies = (dict(before), dict(action), dict(after), dict(outcome))
        with support.isolated_store():
            transition = observe(before, action, after, outcome)
            episodic.append({"t": 1, "kind": "tick", "body": {"world_transitions": [transition]}})
            result = predict(before, action)
            self.assertEqual(result["samples"], 1)
            self.assertEqual((before, action, after, outcome), copies)

    def test_capture_records_confined_filesystem_state(self):
        from marrow.cognition.world_model import capture

        with support.temp_dir() as root, mock.patch.dict(os.environ, {"MARROW_SANDBOX": str(root)}):
            target = root / "nested" / "note.md"
            target.parent.mkdir()
            target.write_text("observed", encoding="utf-8")
            state = capture({"op": "read", "args": {"path": "nested/note.md"}})
            self.assertEqual(state["paths"]["path"]["kind"], "file")
            self.assertEqual(state["paths"]["path"]["size"], len("observed"))
            self.assertNotIn(str(root), repr(state))
            with self.assertRaises(PermissionError):
                capture({"op": "read", "args": {"path": "../outside"}})

    def test_directory_capture_bounds_names_and_keeps_lexical_prefix(self):
        from marrow.cognition.world_model import MAX_DIRECTORY_ENTRIES, capture

        with support.temp_dir() as root, mock.patch.dict(os.environ, {"MARROW_SANDBOX": str(root)}):
            directory = root / "items"
            directory.mkdir()
            expected = [f"item-{index:03}" for index in range(MAX_DIRECTORY_ENTRIES + 7)]
            for name in reversed(expected):
                (directory / name).touch()

            fact = capture({"op": "list", "args": {"path": "items"}})["paths"]["path"]

        self.assertEqual(fact["children_count"], len(expected))
        self.assertEqual(fact["children"], expected[:MAX_DIRECTORY_ENTRIES])
        self.assertTrue(fact["children_truncated"])


if __name__ == "__main__":
    unittest.main()
