import copy
import os
import unittest
from unittest import mock

from marrow.tests import support


class TestWorldModel(unittest.TestCase):
    def test_scope_and_predict_abstain_below_minimum_episode_support(self):
        from marrow.cognition.world_model import (
            MIN_RELIABLE_SUPPORT,
            MIN_SUPPORT_EPISODES,
            observe,
            predict,
            scope,
        )
        from marrow.memory import episodic

        self.assertEqual(MIN_RELIABLE_SUPPORT, MIN_SUPPORT_EPISODES)
        before = {"path": {"kind": "missing"}}
        action = {"op": "write", "args": {"path": "a.txt", "text": "a"}}
        with support.isolated_store():
            for tick in (1, 2):
                transition = observe(
                    before,
                    action,
                    {"path": {"kind": "file"}},
                    {"effect": "file created", "ok": True},
                )
                episodic.append({
                    "t": tick,
                    "kind": "tick",
                    "body": {"world_transitions": [transition]},
                })
            scope_report = scope(before, action)
            prediction = predict(before, action)

        self.assertEqual(scope_report["status"], "low_support")
        self.assertEqual(scope_report["samples"], 2)
        self.assertFalse(scope_report["generalizes"])
        self.assertEqual(prediction["status"], "low_support")
        self.assertEqual(prediction["outcomes"], [])
        self.assertEqual(prediction["minimum_support"], 3)

    def test_repeated_transitions_in_one_episode_do_not_satisfy_support_gate(self):
        from marrow.cognition.world_model import observe, predict, scope
        from marrow.memory import episodic

        before = {"path": {"kind": "missing"}}
        action = {"op": "write", "args": {"path": "a.txt", "text": "a"}}
        transition = observe(
            before,
            action,
            {"path": {"kind": "file"}},
            {"effect": "file created", "ok": True},
        )
        with support.isolated_store():
            episodic.append({
                "t": 1,
                "kind": "tick",
                "body": {"world_transitions": [transition, transition, transition]},
            })

            prediction = predict(before, action)
            scope_report = scope(before, action)

        self.assertEqual(prediction["status"], "low_support")
        self.assertEqual(prediction["samples"], 1)
        self.assertEqual(scope_report["status"], "low_support")
        self.assertEqual(scope_report["samples"], 1)

    def test_experiment_selector_ranks_highest_information_candidate(self):
        from marrow.cognition.world_model import select_experiment

        report = {
            "hypotheses": [
                {
                    "kind": "observational_association",
                    "action": {"op": "read", "args": {"path": "a.txt"}},
                    "feature": "resources.budget_units",
                    "values": [
                        {"value": 2, "support": 4, "outcomes": [
                            {"effect": "read", "ok": True, "count": 4, "probability": 1.0}
                        ]},
                        {"value": 8, "support": 2, "outcomes": [
                            {"effect": "refused", "ok": False, "count": 2, "probability": 1.0}
                        ]},
                    ],
                    "baseline_outcomes": [
                        {"effect": "read", "ok": True, "count": 4, "probability": 0.666667},
                        {"effect": "refused", "ok": False, "count": 2, "probability": 0.333333},
                    ],
                    "sources": ["ep-1", "ep-2", "ep-3", "ep-4", "ep-5", "ep-6"],
                    "information_gain_bits": 0.918296,
                    "discriminating_observation": {
                        "action": {"op": "read", "args": {"path": "a.txt"}},
                        "feature": "resources.budget_units",
                        "measure": "the before-state feature and observed effect/ok outcome",
                        "minimum_additional_per_value": 1,
                    },
                }
            ]
        }

        selected = select_experiment(report)

        self.assertEqual(selected["status"], "experiment_ready")
        self.assertEqual(selected["selected"]["rank"], 1)
        self.assertEqual(selected["selected"]["feature"], "resources.budget_units")
        self.assertIn("does not execute", selected["limit"])

    def test_experiment_selector_rejects_inflated_information_gain(self):
        from marrow.cognition.world_model import select_experiment

        report = {
            "hypotheses": [{
                "kind": "observational_association",
                "action": {"op": "read", "args": {"path": "a.txt"}},
                "feature": "resources.budget_units",
                "values": [
                    {"value": 2, "support": 4, "outcomes": [
                        {"effect": "read", "ok": True, "count": 3, "probability": 0.75},
                        {"effect": "refused", "ok": False, "count": 1, "probability": 0.25},
                    ]},
                    {"value": 8, "support": 4, "outcomes": [
                        {"effect": "read", "ok": True, "count": 1, "probability": 0.25},
                        {"effect": "refused", "ok": False, "count": 3, "probability": 0.75},
                    ]},
                ],
                "baseline_outcomes": [
                    {"effect": "read", "ok": True, "count": 4, "probability": 0.5},
                    {"effect": "refused", "ok": False, "count": 4, "probability": 0.5},
                ],
                "sources": [f"ep-{index}" for index in range(1, 9)],
                "information_gain_bits": 100.0,
                "discriminating_observation": {
                    "action": {"op": "read", "args": {"path": "a.txt"}},
                    "feature": "resources.budget_units",
                    "measure": "the before-state feature and observed effect/ok outcome",
                    "minimum_additional_per_value": 1,
                },
            }],
        }

        with self.assertRaisesRegex(ValueError, "does not match reported counts"):
            select_experiment(report)

        report["hypotheses"][0]["information_gain_bits"] = 10**1000
        with self.assertRaisesRegex(ValueError, "information_gain_bits"):
            select_experiment(report)

    def test_outcome_probabilities_reject_unrepresentable_integers(self):
        from marrow.cognition.world_model import _probability_map

        for probability in (10**1000, float("nan"), float("inf")):
            with self.subTest(probability=repr(probability)):
                with self.assertRaisesRegex(ValueError, "outcome probability"):
                    _probability_map([{
                        "effect": "observed",
                        "ok": True,
                        "probability": probability,
                    }])

    def test_experiment_selector_rejects_mismatched_discriminator(self):
        from marrow.cognition.world_model import select_experiment

        with support.isolated_store():
            action = {"op": "read", "args": {"path": "a.txt"}}
            from marrow.cognition.world_model import hypothesize, observe
            from marrow.memory import episodic

            for tick, budget_units, effect, succeeded in (
                (1, 2, "read", True),
                (2, 2, "read", True),
                (3, 8, "refused", False),
                (4, 8, "refused", False),
            ):
                transition = observe(
                    {"resources": {"budget_units": budget_units}},
                    action,
                    {"result": effect},
                    {"effect": effect, "ok": succeeded},
                )
                episodic.append({
                    "t": tick, "kind": "tick", "body": {"world_transitions": [transition]},
                })
            candidate = hypothesize(action)["hypotheses"][0]
            candidate["discriminating_observation"]["action"] = {
                "op": "write", "args": {"path": "other.txt", "text": "x"},
            }

            with self.assertRaisesRegex(ValueError, "action must match"):
                select_experiment({"hypotheses": [candidate]})

    def test_intervention_assessment_never_promotes_observations_to_causality(self):
        from marrow.cognition.world_model import assess_intervention, observe
        from marrow.memory import episodic

        action = {"op": "write", "args": {"path": "x.txt", "text": "x"}}
        with support.isolated_store():
            for tick, succeeded in ((1, True), (2, True), (3, False), (4, False)):
                before = {
                    "resources": {"budget_units": 2 if succeeded else 8},
                    "paths": {"path": {"kind": "missing"}},
                }
                transition = observe(
                    before,
                    action,
                    {"paths": {"path": {"kind": "file"}}},
                    {"effect": "file created" if succeeded else "budget refused", "ok": succeeded},
                )
                episodic.append({
                    "t": tick,
                    "kind": "tick",
                    "body": {"world_transitions": [transition]},
                })
            report = assess_intervention(action, min_support=2)

        self.assertEqual(report["status"], "assessed")
        self.assertEqual(report["causal_status"], "not_identified")
        self.assertEqual(report["support"], "observational")
        self.assertEqual(report["confounding_status"], "not_assessed")
        self.assertIn("resources.budget_units", report["varying_before_features"])
        self.assertGreaterEqual(len(report["controlled_before_states"]), 2)
        self.assertTrue(any("No randomized intervention" in item for item in report["limitations"]))

    def test_intervention_assessment_requires_observed_support(self):
        from marrow.cognition.world_model import assess_intervention

        with support.isolated_store():
            report = assess_intervention(
                {"op": "write", "args": {"path": "x.txt", "text": "x"}},
                min_support=2,
            )

        self.assertEqual(report["status"], "insufficient_data")
        self.assertEqual(report["samples"], 0)
        self.assertEqual(report["causal_status"], "not_identified")
        self.assertEqual(report["confounding_status"], "not_assessed")
        self.assertEqual(report["varying_before_features"], [])

    def test_intervention_feature_variation_is_not_reported_as_confounding(self):
        from marrow.cognition.world_model import assess_intervention, observe
        from marrow.memory import episodic

        action = {"op": "write", "args": {"path": "x.txt", "text": "x"}}
        with support.isolated_store():
            for tick, budget_units in ((1, 2), (2, 8)):
                transition = observe(
                    {"resources": {"budget_units": budget_units}},
                    action,
                    {"written": True},
                    {"effect": "written", "ok": True},
                )
                episodic.append({
                    "t": tick, "kind": "tick", "body": {"world_transitions": [transition]},
                })

            report = assess_intervention(action, min_support=2)

        self.assertEqual(report["varying_before_features"], ["resources.budget_units"])
        self.assertEqual(report["confounding_status"], "not_assessed")
        self.assertEqual(report["causal_status"], "not_identified")

    def test_intervention_support_counts_one_observation_per_episode(self):
        from marrow.cognition.world_model import assess_intervention, observe
        from marrow.memory import episodic

        action = {"op": "write", "args": {"path": "x.txt", "text": "x"}}
        before = {"resources": {"budget_units": 4}}
        transition = observe(
            before, action, {"written": True}, {"effect": "written", "ok": True},
        )
        with support.isolated_store():
            episodic.append({
                "t": 1, "kind": "tick",
                "body": {"world_transitions": [transition, transition, transition]},
            })

            report = assess_intervention(action, min_support=2)

        self.assertEqual(report["status"], "insufficient_data")
        self.assertEqual(report["samples"], 1)
        self.assertEqual(report["causal_status"], "not_identified")

    def test_hypothesis_generator_compares_competing_contexts_with_provenance(self):
        from marrow.cognition.world_model import hypothesize, observe, select_experiment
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
        selected = select_experiment(report)
        self.assertEqual(
            selected["selected"]["information_gain_bits"],
            candidate["information_gain_bits"],
        )

    def test_feature_search_can_select_a_perfect_association_under_a_balanced_null(self):
        from itertools import combinations
        from marrow.cognition.world_model import hypothesize, observe, select_experiment
        from marrow.memory import episodic

        action = {"op": "write", "args": {"path": "result.txt", "text": "x"}}
        partitions = [
            frozenset(group)
            for group in combinations(range(4), 2)
            if 0 in group
        ]
        outcome_allocations = list(combinations(range(4), 2))

        for positive_indices in outcome_allocations:
            with self.subTest(positive_indices=positive_indices):
                with support.isolated_store():
                    for tick in range(4):
                        before = {
                            f"feature_{index}": int(tick in group)
                            for index, group in enumerate(partitions)
                        }
                        succeeded = tick in positive_indices
                        transition = observe(
                            before,
                            action,
                            {"done": succeeded},
                            {
                                "effect": "success" if succeeded else "failure",
                                "ok": succeeded,
                            },
                        )
                        episodic.append({
                            "t": tick,
                            "kind": "tick",
                            "body": {"world_transitions": [transition]},
                        })

                    report = hypothesize(action, min_support=2)
                    selected = select_experiment(report)

                self.assertEqual(report["status"], "candidates")
                self.assertEqual(
                    max(row["information_gain_bits"] for row in report["hypotheses"]),
                    1.0,
                )
                self.assertIn("observational", report["hypotheses"][0]["kind"])
                self.assertIn("not causal", report["hypotheses"][0]["limit"])
                self.assertEqual(
                    selected["selected"]["information_gain_bits"],
                    1.0,
                )
                self.assertIn("does not execute", selected["limit"])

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

    def test_hypothesis_support_counts_only_one_matching_transition_per_episode(self):
        from marrow.cognition.world_model import hypothesize, observe
        from marrow.memory import episodic

        action = {"op": "write", "args": {"path": "result.txt", "text": "x"}}
        with support.isolated_store():
            for tick, budget_units, effect, succeeded in (
                (1, 2, "created", True),
                (2, 8, "refused", False),
            ):
                transition = observe(
                    {"resources": {"budget_units": budget_units}},
                    action,
                    {"observed": tick},
                    {"effect": effect, "ok": succeeded},
                )
                episodic.append({
                    "t": tick,
                    "kind": "tick",
                    "body": {"world_transitions": [transition, transition, transition]},
                })

            report = hypothesize(action, min_support=2)

        self.assertEqual(report["samples"], 2)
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
                transitions = [transition]
                if tick == 5:
                    transitions.append(observe(
                        {"resources": {"budget_units": budget_units}}, action,
                        {"observed": "duplicate"},
                        {"effect": "refused", "ok": False},
                    ))
                episodic.append({
                    "t": tick, "kind": "tick", "body": {"world_transitions": transitions},
                })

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

    def test_hypothesis_evaluator_verifies_training_statistics_against_sources(self):
        from marrow.cognition.world_model import evaluate_hypothesis, hypothesize, observe
        from marrow.memory import episodic

        action = {"op": "write", "args": {"path": "result.txt", "text": "x"}}
        with support.isolated_store():
            for tick, budget_units, succeeded in (
                (1, 2, True), (2, 2, True), (3, 8, False), (4, 8, False),
            ):
                transition = observe(
                    {"resources": {"budget_units": budget_units}},
                    action,
                    {"observed": tick},
                    {"effect": "created" if succeeded else "refused", "ok": succeeded},
                )
                episodic.append({
                    "t": tick, "kind": "tick", "body": {"world_transitions": [transition]},
                })
            candidate = hypothesize(action)["hypotheses"][0]
            candidate["baseline_outcomes"][0]["probability"] = 0.4
            candidate["baseline_outcomes"][1]["probability"] = 0.6

            with self.assertRaisesRegex(ValueError, "baseline does not match"):
                evaluate_hypothesis(candidate)

    def test_hypothesis_evaluator_abstains_when_training_sources_are_unavailable(self):
        from marrow.cognition.world_model import evaluate_hypothesis, hypothesize, observe
        from marrow.memory import episodic

        action = {"op": "write", "args": {"path": "result.txt", "text": "x"}}
        with support.isolated_store():
            for tick, budget_units, succeeded in (
                (1, 2, True), (2, 2, True), (3, 8, False), (4, 8, False),
            ):
                transition = observe(
                    {"resources": {"budget_units": budget_units}},
                    action,
                    {"observed": tick},
                    {"effect": "created" if succeeded else "refused", "ok": succeeded},
                )
                episodic.append({
                    "t": tick, "kind": "tick", "body": {"world_transitions": [transition]},
                })
            candidate = hypothesize(action)["hypotheses"][0]
            candidate["sources"][0] = "ep-999999"

            result = evaluate_hypothesis(candidate)

        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(result["reason"], "training_evidence_unavailable")
        self.assertIsNone(result["candidate_brier"])
        self.assertEqual(result["held_out_samples"], 0)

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

    def test_prediction_rejects_stored_transition_with_forged_key(self):
        from marrow.cognition.world_model import observe, predict
        from marrow.memory import episodic

        before = {"path": {"kind": "missing"}}
        action = {"op": "write", "args": {"path": "a.txt", "text": "a"}}
        transition = observe(
            before, action, {"path": {"kind": "file"}},
            {"effect": "file created", "ok": True},
        )
        transition["action"] = {"op": "delete", "args": {"path": "a.txt"}}
        with support.isolated_store():
            episodic.append({
                "t": 1, "kind": "tick", "body": {"world_transitions": [transition]},
            })

            with self.assertRaisesRegex(ValueError, "key does not match"):
                predict(before, action)

    def test_legacy_transition_without_action_is_ignored_not_counted(self):
        from marrow.cognition.world_model import calibrate, observe, predict
        from marrow.memory import episodic

        before = {"path": {"kind": "missing"}}
        action = {"op": "write", "args": {"path": "a.txt", "text": "a"}}
        transition = observe(
            before, action, {"path": {"kind": "file"}},
            {"effect": "file created", "ok": True},
        )
        legacy = {key: value for key, value in transition.items() if key != "action"}
        with support.isolated_store():
            episodic.append({
                "t": 1, "kind": "tick", "body": {"world_transitions": [legacy]},
            })
            for tick in (2, 3):
                episodic.append({
                    "t": tick, "kind": "tick", "body": {"world_transitions": [transition]},
                })

            result = predict(before, action)
            calibration = calibrate()

        self.assertEqual(result["status"], "low_support")
        self.assertEqual(result["samples"], 2)
        self.assertEqual(calibration["forecasts"], 1)

    def test_actionless_transition_with_invalid_legacy_fields_is_rejected(self):
        from marrow.cognition.world_model import observe, predict
        from marrow.memory import episodic

        before = {"path": {"kind": "missing"}}
        action = {"op": "write", "args": {"path": "a.txt", "text": "a"}}
        transition = observe(
            before, action, {"path": {"kind": "file"}},
            {"effect": "file created", "ok": True},
        )
        legacy = {key: value for key, value in transition.items() if key != "action"}
        del legacy["effect"]
        with support.isolated_store():
            episodic.append({
                "t": 1, "kind": "tick", "body": {"world_transitions": [legacy]},
            })

            with self.assertRaisesRegex(ValueError, "invalid effect"):
                predict(before, action)

    def test_model_learns_transition_distribution_and_generates_successors(self):
        from marrow.cognition.world_model import observe, predict, scope, simulate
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
            episodic.append({"t": 3, "kind": "tick", "body": {"world_transitions": [first]}})

            result = predict(before, action)
            scope_report = scope(before, action)
            self.assertEqual(result["status"], "known")
            self.assertEqual(result["samples"], 3)
            self.assertEqual(scope_report["status"], "exact_support")
            self.assertEqual(scope_report["minimum_support"], 3)
            self.assertEqual(
                [(row["effect"], row["count"]) for row in result["outcomes"]],
                [("file created", 2), ("write denied", 1)],
            )
            replay = simulate(before, action, sample=0)
            self.assertEqual(replay["next_state"], created)
            self.assertEqual(replay["kind"], "observed_replay")
            self.assertEqual(simulate(before, action, sample=1)["next_state"], failed_state)

    def test_simulate_labels_low_support_sample_as_observed_replay(self):
        from marrow.cognition.world_model import predict, simulate, observe
        from marrow.memory import episodic

        before = {"x": 0}
        action = {"op": "read", "args": {"path": "a.txt"}}
        transition = observe(
            before, action, {"x": 1}, {"effect": "file read", "ok": True},
        )
        with support.isolated_store():
            episodic.append({
                "t": 1, "kind": "tick", "body": {"world_transitions": [transition]},
            })

            prediction = predict(before, action)
            replay = simulate(before, action)

        self.assertEqual(prediction["status"], "low_support")
        self.assertEqual(prediction["outcomes"], [])
        self.assertEqual(replay["kind"], "observed_replay")
        self.assertEqual(replay["status"], "known")
        self.assertEqual(replay["samples"], 1)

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
            episodic.append({"t": 3, "kind": "tick", "body": {"world_transitions": [first]}})
            episodic.append({"t": 4, "kind": "tick", "body": {"world_transitions": [second]}})
            episodic.append({"t": 5, "kind": "tick", "body": {"world_transitions": [first]}})
            episodic.append({"t": 6, "kind": "tick", "body": {"world_transitions": [second]}})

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
            episodic.append({"t": 2, "kind": "tick", "body": {"world_transitions": [transition]}})
            episodic.append({"t": 3, "kind": "tick", "body": {"world_transitions": [transition]}})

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
            episodic.append({"t": 3, "kind": "tick", "body": {"world_transitions": [
                observe(initial, action, {"x": 1}, {"effect": "outcome 1", "ok": True})
            ]}})
            episodic.append({"t": 4, "kind": "tick", "body": {"world_transitions": [
                observe(initial, action, {"x": 2}, {"effect": "outcome 2", "ok": True})
            ]}})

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
            for index in (3, 4):
                successor = left if index == 3 else right
                transition = observe(
                    initial, first_action, successor,
                    {"effect": "branch 1" if index == 3 else "branch 2", "ok": True},
                )
                episodic.append({"t": index, "kind": "tick", "body": {"world_transitions": [transition]}})
            continuation = observe(
                left, second_action, final,
                {"effect": "file read", "ok": True},
            )
            episodic.append({"t": 5, "kind": "tick", "body": {"world_transitions": [continuation]}})
            episodic.append({"t": 6, "kind": "tick", "body": {"world_transitions": [continuation]}})
            episodic.append({"t": 7, "kind": "tick", "body": {"world_transitions": [continuation]}})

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
        self.assertEqual(report["sampling_unit"], "episode_per_state_action_key")
        self.assertEqual(report["forecasts"], 3)
        self.assertAlmostEqual(report["brier_score"], 26 / 27, places=6)
        self.assertAlmostEqual(report["top_label_ece"], 5 / 9, places=6)
        self.assertEqual(sum(row["count"] for row in report["bins"]), 3)
        self.assertTrue(all(row["count"] > 0 for row in report["bins"]))

    def test_calibration_uses_one_transition_per_episode_and_key(self):
        from marrow.cognition.world_model import calibrate, observe
        from marrow.memory import episodic

        before = {"x": 0}
        action = {"op": "write", "args": {"path": "a.txt", "text": "same"}}
        first = observe(before, action, {"x": "A"}, {"effect": "A", "ok": True})
        duplicate = observe(before, action, {"x": "B"}, {"effect": "B", "ok": False})
        with support.isolated_store():
            episodic.append({
                "t": 1, "kind": "tick",
                "body": {"world_transitions": [first, duplicate]},
            })
            episodic.append({
                "t": 2, "kind": "tick", "body": {"world_transitions": [first]},
            })

            report = calibrate()

        self.assertEqual(report["sampling_unit"], "episode_per_state_action_key")
        self.assertEqual(report["forecasts"], 1)
        self.assertEqual(report["brier_score"], 0.0)

    def test_calibration_reports_insufficient_data_without_inventing_scores(self):
        from marrow.cognition.world_model import calibrate

        with support.isolated_store():
            report = calibrate()

        self.assertEqual(report["status"], "insufficient_data")
        self.assertEqual(report["sampling_unit"], "episode_per_state_action_key")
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
