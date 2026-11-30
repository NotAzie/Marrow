import copy
import os
import unittest
from unittest import mock

from marrow.tests import support


class TestWorldModel(unittest.TestCase):
    def test_hypothesis_generator_compares_competing_contexts_with_provenance(self):
        from marrow.cognition.world_model import hypothesize, observe
        from marrow.memory import episodic

        action = {"op": "write", "args": {"path": "result.txt", "text": "x"}}
        with support.isolated_store():
            for tick, budget_units, succeeded in (
                (1, 2, True), (2, 2, True), (3, 8, False), (4, 8, False),
            ):
                before = {"resources": {"budget_units": budget_units}, "paths": {}}
                after = {"resources": {"budget_units": budget_units - 1}, "paths": {}}
                transition = observe(
                    before, action, after,
                    {"effect": "file created" if succeeded else "budget refused", "ok": succeeded},
                )
                episodic.append({
                    "t": tick, "kind": "tick", "body": {"world_transitions": [transition]},
                })

            report = hypothesize(action, min_support=2)

        self.assertEqual(report["status"], "candidates")
        self.assertEqual(report["samples"], 4)
        self.assertTrue(report["hypotheses"])
        candidate = report["hypotheses"][0]
        self.assertEqual(candidate["kind"], "observational_association")
        self.assertEqual(candidate["feature"], "resources.budget_units")
        self.assertEqual([item["value"] for item in candidate["values"]], [2, 8])
        self.assertEqual([item["support"] for item in candidate["values"]], [2, 2])
        self.assertEqual(candidate["sources"], ["ep-1", "ep-2", "ep-3", "ep-4"])
        self.assertIn("not causal", candidate["limit"])

    def test_hypothesis_generator_does_not_infer_from_singletons_or_other_actions(self):
        from marrow.cognition.world_model import hypothesize, observe
        from marrow.memory import episodic

        action = {"op": "write", "args": {"path": "result.txt", "text": "x"}}
        with support.isolated_store():
            transition = observe(
                {"x": 1}, action, {"x": 2}, {"effect": "file created", "ok": True},
            )
            episodic.append({"t": 1, "kind": "tick", "body": {"world_transitions": [transition]}})
            report = hypothesize(action, min_support=2)

        self.assertEqual(report["status"], "insufficient_evidence")
        self.assertEqual(report["hypotheses"], [])

    def test_hypothesis_evaluator_uses_only_episodes_after_candidate_sources(self):
        from marrow.cognition.world_model import evaluate_hypothesis, hypothesize, observe
        from marrow.memory import episodic

        action = {"op": "write", "args": {"path": "result.txt", "text": "x"}}
        with support.isolated_store():
            for tick, budget_units, succeeded in (
                (1, 2, True), (2, 2, True), (3, 8, False), (4, 8, False),
            ):
                before = {"resources": {"budget_units": budget_units}}
                transition = observe(
                    before, action, {"observed": tick},
                    {"effect": "created" if succeeded else "refused", "ok": succeeded},
                )
                episodic.append({"t": tick, "kind": "tick", "body": {"world_transitions": [transition]}})
            candidate = hypothesize(action)["hypotheses"][0]
            training_sources = list(candidate["sources"])
            training_only = evaluate_hypothesis(candidate)
            self.assertEqual(training_only["status"], "insufficient_data")
            self.assertEqual(training_only["held_out_samples"], 0)
            for tick, budget_units, succeeded in (
                (5, 2, True), (6, 8, False),
            ):
                transition = observe(
                    {"resources": {"budget_units": budget_units}}, action,
                    {"observed": tick},
                    {"effect": "created" if succeeded else "refused", "ok": succeeded},
                )
                episodic.append({"t": tick, "kind": "tick", "body": {"world_transitions": [transition]}})

            result = evaluate_hypothesis(candidate)

        self.assertEqual(result["status"], "evaluated")
        self.assertEqual(result["held_out_samples"], 2)
        self.assertEqual(result["held_out_sources"], ["ep-5", "ep-6"])
        self.assertEqual(result["training_sources"], training_sources)
        self.assertLess(result["candidate_brier"], result["baseline_brier"])
        self.assertTrue(result["supported"])

    def test_hypothesis_evaluator_rejects_malformed_candidates(self):
        from marrow.cognition.world_model import evaluate_hypothesis

        with self.assertRaisesRegex(ValueError, "observational_association"):
            evaluate_hypothesis({"kind": "causal"})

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

    def test_rollout_composes_observed_successors_without_mutating_inputs(self):
        from marrow.cognition.world_model import observe, rollout
        from marrow.memory import episodic

        initial = {"paths": {"path": {"path": "a.txt", "kind": "missing"}}}
        created = {"paths": {"path": {"path": "a.txt", "kind": "file", "sha256": "abc"}}}
        read_action = {"op": "read", "args": {"path": "a.txt"}}
        write_action = {"op": "write", "args": {"path": "a.txt", "text": "hello"}}
        final = {"paths": {"path": {"path": "a.txt", "kind": "file", "sha256": "def"}}}
        original = copy.deepcopy((initial, write_action, read_action))
        with support.isolated_store():
            first = observe(initial, write_action, created, {"effect": "file created", "ok": True})
            second = observe(created, read_action, final, {"effect": "file read", "ok": True})
            episodic.append({"t": 1, "kind": "tick", "body": {"world_transitions": [first]}})
            episodic.append({"t": 2, "kind": "tick", "body": {"world_transitions": [second]}})

            report = rollout(initial, [write_action, read_action])

        self.assertEqual(report["status"], "known")
        self.assertEqual(report["horizon"], 2)
        self.assertEqual(len(report["branches"]), 1)
        self.assertEqual(report["branches"][0]["probability"], 1.0)
        self.assertEqual(report["branches"][0]["state"], final)
        self.assertEqual(
            [step["effect"] for step in report["branches"][0]["transitions"]],
            ["file created", "file read"],
        )
        self.assertEqual(report["unknown_probability"], 0.0)
        self.assertEqual((initial, write_action, read_action), original)

    def test_rollout_stops_unknown_branch_without_fabricating_future(self):
        from marrow.cognition.world_model import observe, rollout
        from marrow.memory import episodic

        initial = {"x": 0}
        middle = {"x": 1}
        first_action = {"op": "write", "args": {"path": "a.txt", "text": "x"}}
        second_action = {"op": "read", "args": {"path": "b.txt"}}
        with support.isolated_store():
            transition = observe(
                initial, first_action, middle,
                {"effect": "file created", "ok": True},
            )
            episodic.append({"t": 1, "kind": "tick", "body": {"world_transitions": [transition]}})

            report = rollout(initial, [first_action, second_action])

        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["unknown_probability"], 1.0)
        self.assertEqual(report["branches"][0]["state"], middle)
        self.assertEqual(report["branches"][0]["status"], "unknown")
        self.assertEqual(report["branches"][0]["stopped_at"], 1)
        self.assertEqual(len(report["branches"][0]["transitions"]), 1)

    def test_rollout_branch_limit_reports_dropped_probability(self):
        from marrow.cognition.world_model import observe, rollout
        from marrow.memory import episodic

        initial = {"x": 0}
        action = {"op": "write", "args": {"path": "a.txt", "text": "x"}}
        with support.isolated_store():
            for index, successor in enumerate(({"x": 1}, {"x": 2}), 1):
                transition = observe(
                    initial, action, successor,
                    {"effect": f"outcome {index}", "ok": True},
                )
                episodic.append({"t": index, "kind": "tick", "body": {"world_transitions": [transition]}})

            report = rollout(initial, [action], max_branches=1)

        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["truncated_probability"], 0.5)
        self.assertEqual(len(report["branches"]), 1)
        self.assertAlmostEqual(sum(branch["probability"] for branch in report["branches"])
                               + report["truncated_probability"], 1.0)

    def test_rollout_accounts_for_known_and_unknown_probability_mass(self):
        from marrow.cognition.world_model import observe, rollout
        from marrow.memory import episodic

        initial, left, right, final = ({"x": value} for value in range(4))
        first_action = {"op": "write", "args": {"path": "a.txt", "text": "x"}}
        second_action = {"op": "read", "args": {"path": "b.txt"}}
        with support.isolated_store():
            for index, successor in enumerate((left, right), 1):
                transition = observe(
                    initial, first_action, successor,
                    {"effect": f"branch {index}", "ok": True},
                )
                episodic.append({"t": index, "kind": "tick", "body": {"world_transitions": [transition]}})
            continuation = observe(
                left, second_action, final,
                {"effect": "file read", "ok": True},
            )
            episodic.append({"t": 3, "kind": "tick", "body": {"world_transitions": [continuation]}})

            report = rollout(initial, [first_action, second_action])

        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["known_probability"], 0.5)
        self.assertEqual(report["unknown_probability"], 0.5)
        self.assertEqual(report["truncated_probability"], 0.0)
        self.assertAlmostEqual(
            report["known_probability"] + report["unknown_probability"]
            + report["truncated_probability"], 1.0,
        )

    def test_rollout_rejects_unbounded_or_malformed_inputs(self):
        from marrow.cognition.world_model import rollout

        for actions, limit in (({}, 1), ([], 0), ([], True), ([], 257)):
            with self.subTest(actions=actions, limit=limit), support.isolated_store():
                with self.assertRaises(ValueError):
                    rollout({}, actions, max_branches=limit)

    def test_calibration_scores_each_transition_against_only_earlier_evidence(self):
        from marrow.cognition.world_model import calibrate, observe
        from marrow.memory import episodic

        before = {"x": 0}
        action = {"op": "write", "args": {"path": "a.txt", "text": "same"}}
        outcomes = (
            ("effect A", True, {"x": "A"}),
            ("effect A", True, {"x": "A"}),
            ("effect B", False, {"x": "B"}),
            ("effect B", False, {"x": "B"}),
        )
        with support.isolated_store():
            for tick, (effect, ok, after) in enumerate(outcomes, 1):
                transition = observe(before, action, after, {"effect": effect, "ok": ok})
                episodic.append({"t": tick, "kind": "tick", "body": {"world_transitions": [transition]}})

            report = calibrate()

        self.assertEqual(report["status"], "measured")
        self.assertEqual(report["forecasts"], 3)
        self.assertAlmostEqual(report["brier_score"], 26 / 27, places=6)
        self.assertAlmostEqual(report["top_label_ece"], 5 / 9, places=6)
        self.assertEqual(sum(row["count"] for row in report["bins"]), 3)
        self.assertTrue(all(row["count"] > 0 for row in report["bins"]))

    def test_calibration_reports_insufficient_data_without_inventing_scores(self):
        from marrow.cognition.world_model import calibrate

        with support.isolated_store():
            report = calibrate()

        self.assertEqual(report["status"], "insufficient_data")
        self.assertEqual(report["forecasts"], 0)
        self.assertIsNone(report["brier_score"])
        self.assertIsNone(report["top_label_ece"])
        self.assertEqual(report["bins"], [])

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
