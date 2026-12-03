"""Contract tests for cognition/. One TestCase per module; contracts/cognition/."""

import hashlib
import math
import os
import unittest
from unittest import mock

from marrow.tests import support


class TestGoals(unittest.TestCase):
    def test_verified_success_ucb_rejects_corrupt_counters(self):
        from marrow.cognition.goals import _verified_success_ucb

        for skill in (
            None,
            {"task_attempts": True, "task_successes": True},
            {"task_attempts": -1, "task_successes": 0},
            {"task_attempts": 2, "task_successes": 3},
        ):
            with self.subTest(skill=skill):
                score = _verified_success_ucb(skill, total_task_attempts=10)
                self.assertAlmostEqual(score, 1 / 2 + math.sqrt(2.0 * math.log(11.0)))

    def test_verified_success_ucb_handles_arbitrary_size_counts(self):
        from marrow.cognition.goals import _verified_success_ucb

        count = 10**1000
        score = _verified_success_ucb(
            {"task_attempts": count, "task_successes": count // 2},
            total_task_attempts=count,
        )
        self.assertTrue(math.isfinite(score))
        self.assertAlmostEqual(score, 0.5)

        unseen = _verified_success_ucb(
            {"task_attempts": 0, "task_successes": 0},
            total_task_attempts=count,
        )
        self.assertTrue(math.isfinite(unseen))
        self.assertGreater(unseen, 10.0)

    def test_verified_success_ucb_uses_reward_sample_counts(self):
        from marrow.cognition.goals import _verified_success_ucb

        sparse = _verified_success_ucb(
            {"task_attempts": 1, "task_successes": 0},
            total_task_attempts=11,
        )
        observed = _verified_success_ucb(
            {"task_attempts": 10, "task_successes": 5},
            total_task_attempts=11,
        )
        self.assertAlmostEqual(
            sparse,
            1 / 3 + math.sqrt(2.0 * math.log(12.0) / 2.0),
        )
        self.assertAlmostEqual(
            observed,
            0.5 + math.sqrt(2.0 * math.log(12.0) / 11.0),
        )
        self.assertGreater(sparse, observed)

    def test_generate_ignores_invalid_persisted_learning_progress(self):
        from marrow.cognition.goals import generate

        state = support.make_state()
        state.self_model["skills"] = {
            "read": {"task_attempts": 2, "learning_progress": 0.0}
        }
        invalid_values = (
            float("nan"), float("inf"), float("-inf"),
            10**1000, -(10**1000), 2.0, -2.0,
        )
        with support.isolated_store(), mock.patch(
            "marrow.cognition.goals._least_attempted_action", return_value="read"
        ):
            expected = generate(state)
            for value in invalid_values:
                with self.subTest(value=repr(value)):
                    state.self_model["skills"]["read"]["learning_progress"] = value
                    candidates = generate(state)
                    self.assertEqual(
                        [candidate["progress"] for candidate in candidates],
                        [candidate["progress"] for candidate in expected],
                    )

    def test_tired_goal_selector_does_not_substitute_an_action_for_real_rest(self):
        from marrow.cognition.goals import _least_attempted_action

        state = support.make_state()
        state.drives["energy"] = 1.0
        self.assertNotEqual(_least_attempted_action(state), "rest")

    def test_action_selector_chooses_only_least_attempted_feasible_actions(self):
        from marrow.cognition.goals import _TICK_ACTIONS, _least_attempted_action

        state = support.make_state(seed=17, tick=4)
        state.self_model["skills"] = {
            op: {"attempts": 5, "correct": 2} for op in _TICK_ACTIONS
        }
        state.self_model["skills"]["read"] = {"attempts": 1, "correct": 1}
        state.self_model["skills"]["write"] = {"attempts": 1, "correct": 0}
        state.self_model["skills"]["contradict_belief"] = {"attempts": 0, "correct": 0}
        self.assertIn(_least_attempted_action(state), {"read", "write"})

    def test_action_selector_breaks_exploration_ties_deterministically(self):
        from marrow.cognition.goals import _TICK_ACTIONS, _least_attempted_action

        state = support.make_state(seed=71, tick=9)
        state.self_model["skills"] = {
            op: {"attempts": 4, "correct": 1} for op in _TICK_ACTIONS
        }
        state.self_model["skills"]["grep"] = {"attempts": 0, "correct": 0}
        state.self_model["skills"]["diff"] = {"attempts": 0, "correct": 0}
        first = _least_attempted_action(state)
        self.assertEqual(first, _least_attempted_action(state))
        self.assertIn(first, {"grep", "diff"})

    def test_action_selector_learns_from_verified_task_success(self):
        from marrow.cognition.goals import _TICK_ACTIONS, _least_attempted_action
        from marrow.tests.support import make_state

        choices = []
        for seed in range(32):
            state = make_state(seed=seed, tick=3)
            state.self_model["skills"] = {
                op: {
                    "attempts": 10,
                    "task_attempts": 8,
                    "task_successes": 1,
                }
                for op in _TICK_ACTIONS
            }
            state.self_model["skills"]["read"].update(
                {"task_attempts": 8, "task_successes": 8}
            )
            choices.append(_least_attempted_action(state))
        self.assertGreaterEqual(choices.count("read"), 24)

    def test_action_selector_does_not_count_unmeasured_exposures_as_rewards(self):
        from marrow.cognition.goals import _TICK_ACTIONS, _least_attempted_action
        from marrow.tests.support import make_state

        state = make_state(seed=29, tick=3)
        state.self_model["skills"] = {
            op: {
                "attempts": 1000,
                "task_attempts": 10,
                "task_successes": 5,
            }
            for op in _TICK_ACTIONS
        }
        state.self_model["skills"]["read"].update(
            {"task_attempts": 1, "task_successes": 0}
        )

        self.assertEqual(_least_attempted_action(state), "read")

    def test_affect_label_changes_tied_action_selection(self):
        from collections import Counter
        from marrow.cognition.goals import _least_attempted_action
        from marrow.core.drives import affect
        from marrow.tests.support import make_state

        profiles = {
            "curious": {"curiosity": 0.6, "safety": 0.6, "energy": 0.6},
            "anxious": {"curiosity": 0.8, "safety": 0.2, "energy": 0.2},
            "frustrated": {"curiosity": 0.8, "safety": 0.8, "energy": 0.8},
            "content": {"curiosity": 0.3, "safety": 0.3, "energy": 0.3},
            "bored": {"curiosity": 0.1, "safety": 0.1, "energy": 0.1},
        }
        observed = {}
        for expected_mood, drives in profiles.items():
            choices = []
            for seed in range(96):
                state = make_state(seed=seed)
                state.drives = dict(drives)
                state.self_model["skills"] = {}
                self.assertEqual(affect(state.drives), expected_mood)
                choices.append(_least_attempted_action(state))
            observed[expected_mood] = Counter(choices)

        self.assertGreaterEqual(len({tuple(sorted(row.items())) for row in observed.values()}), 4)

    def test_memory_review_weight_grows_with_recorded_experience(self):
        from marrow.cognition.goals import _audit_weight
        from marrow.tests.support import make_state

        early = make_state()
        established = make_state()
        late = make_state()
        early.self_model["observations"] = 1
        established.self_model["observations"] = 50
        late.self_model["observations"] = 400
        self.assertEqual(_audit_weight(early), 1.0)
        self.assertEqual(_audit_weight(established), 1.0)
        self.assertGreater(_audit_weight(late), _audit_weight(established))
        self.assertLessEqual(_audit_weight(late), 4.0)

    def test_memory_review_weight_caps_before_float_conversion(self):
        from marrow.cognition.goals import _audit_weight
        from marrow.tests.support import make_state

        state = make_state()
        state.self_model["observations"] = 10**1000
        self.assertEqual(_audit_weight(state), 4.0)

    def test_goal_progress_peak_survives_goal_reactivation(self):
        from marrow.core.tick import _goal_lifecycle
        from marrow.tests.support import make_goal, make_state

        goal = make_goal("goal-curiosity", progress=0.0)
        state = make_state(tick=40)
        state.self_model["goal_ledger"] = {
            "goals": {"goal-curiosity": {"status": "completed", "learning_progress_peak": 0.25}},
            "counts": {"created": 1, "completed": 1},
        }
        ledger, events = _goal_lifecycle(
            state, [goal], None, {"curiosity": 0.8}, None, 41
        )
        self.assertEqual(ledger["goals"]["goal-curiosity"]["status"], "active")
        self.assertEqual(ledger["goals"]["goal-curiosity"]["learning_progress_peak"], 0.25)
        self.assertEqual(ledger["counts"]["created"], 2)
        self.assertEqual(events, [{"goal": "goal-curiosity", "event": "created"}])

    def test_scheduler_prefers_score_except_when_novelty_deadline_is_due(self):
        from marrow.core.tick import _queue
        from marrow.tests.support import make_goal
        from marrow.core.state import State

        stale = make_goal("stale", progress=0.0)
        sharp = make_goal("sharp", progress=1.0)
        state = State(drives={"stale": 0.8, "sharp": 0.8}, memory_ref="mem:scheduler",
                      self_model={"goal_last_selected": {"stale": 0, "sharp": 19}},
                      goal_queue=[stale, sharp], tick=20, seed=8)
        ranked = _queue(state, [])
        self.assertEqual(ranked[0]["id"], "stale")

    def test_scheduler_uses_resolved_drive_conflict_for_priority(self):
        from marrow.core.tick import _queue
        from marrow.tests.support import make_goal
        from marrow.core.state import State

        curiosity = make_goal("goal-curiosity", progress=0.2)
        safety = make_goal("goal-safety", progress=0.9)
        state = State(
            drives={"curiosity": 0.8, "safety": 0.2},
            memory_ref="mem:conflict",
            self_model={
                "goal_last_selected": {},
                "drive_conflict": {"selected": "safety"},
            },
            goal_queue=[curiosity, safety],
            tick=5,
            seed=8,
        )
        ranked = _queue(state, [curiosity, safety])
        self.assertEqual(ranked[0]["id"], "goal-safety")

    def test_generated_progress_comes_from_measured_action_success_delta(self):
        from marrow.cognition.goals import generate
        from marrow.core.state import State

        state = State(
            drives={"curiosity": 0.8, "safety": 0.7},
            memory_ref="mem:measured-goal-progress",
            self_model={"skills": {"compose_file": {"attempts": 3, "learning_progress": 0.25, "last_progress_tick": 7}}},
            goal_queue=[], tick=8, seed=41,
        )
        candidates = generate(state)
        self.assertTrue(all("action" in goal for goal in candidates))
        self.assertTrue(all("deficit" in goal for goal in candidates))

    def test_score_is_progress_times_reversibility_over_cost(self):
        from marrow.cognition.goals import score
        state = support.make_state()
        goal = support.make_goal(progress=0.5, reversibility=0.8, cost=2.0)
        self.assertAlmostEqual(score(goal, state), 0.5 * 0.8 / 2.0)
        self.assertEqual(score(goal, state), score(dict(goal), state))

    def test_queue_orders_by_score_and_truncates(self):
        from marrow.cognition.goals import queue
        candidates = support.make_goals()
        top = queue(candidates, 2)
        self.assertEqual(len(top), 2)
        self.assertEqual([g["id"] for g in top], ["g1", "g3"])

    def test_queue_ignores_unrepresentable_deficit_tiebreak(self):
        from marrow.cognition.goals import queue

        unrepresentable = support.make_goal("unrepresentable", progress=0.5)
        unrepresentable["deficit"] = 10**1000
        measured = support.make_goal("measured", progress=0.5)
        measured["deficit"] = 0.5
        self.assertEqual(
            [goal["id"] for goal in queue([unrepresentable, measured], 2)],
            ["measured", "unrepresentable"],
        )

    def test_zero_cost_is_rejected(self):
        from marrow.cognition.goals import score
        with self.assertRaises(ValueError):
            score(support.make_goal(cost=0.0), support.make_state())

    def test_out_of_range_fields_and_bad_k_are_rejected(self):
        from marrow.cognition.goals import queue, score
        state = support.make_state()
        for goal in (
            support.make_goal(progress=1.5),
            support.make_goal(reversibility=-0.1),
            support.make_goal(cost=-2.0),
            support.make_goal(cost=float("nan")),
            support.make_goal(cost=float("inf")),
            support.make_goal(cost=10**1000),
            support.make_goal(progress=1.0, reversibility=1.0, cost=5e-324),
            {"progress": 0.5, "reversibility": 0.5},
        ):
            with self.subTest(goal=goal):
                with self.assertRaises(ValueError):
                    score(goal, state)
        for k in (0, -1, 1.5, True):
            with self.subTest(k=k):
                with self.assertRaises(ValueError):
                    queue(support.make_goals(), k)

    def test_generate_proposes_one_goal_per_unmet_drive(self):
        from marrow.cognition import goals
        from marrow.cognition.goals import generate, _least_attempted_action
        state = support.make_state()  # curiosity 0.6, safety 0.9, energy 0.4
        action = _least_attempted_action(state)
        state.self_model["skills"] = {
            op: {"attempts": 4, "correct": 2} for op in goals._TICK_ACTIONS
        }
        state.self_model["skills"][action] = {
            "attempts": 3, "correct": 2, "task_attempts": 3, "task_successes": 2,
            "learning_progress": 0.25,
            "last_progress_tick": 6,
        }
        with mock.patch(
            "marrow.cognition.goals._least_attempted_action",
            return_value=action,
        ):
            candidates = generate(state)
        self.assertEqual([g["id"] for g in candidates], ["goal-curiosity", "goal-safety"])
        for goal in candidates:
            for field in ("progress", "reversibility", "cost", "rationale"):
                self.assertIn(field, goal)
            self.assertTrue(goal["rationale"])
            self.assertGreater(goal["cost"], 0.0)
            self.assertEqual(goal["progress"], 0.25)
            self.assertEqual(goal["action"], action)

    def test_generated_goals_are_complete_queue_records(self):
        from marrow.cognition.goals import generate
        from marrow.core.drives import demote_stalled
        state = support.make_state(tick=6)
        candidates = generate(state)
        self.assertEqual([g["last_progress"] for g in candidates], [0, 0])
        # The queue they become must survive every reader of a goal record.
        self.assertEqual(demote_stalled(candidates, 5), candidates)

    def test_generate_is_deterministic_and_refreshes_queued_candidates(self):
        from marrow.cognition.goals import generate
        state = support.make_state()
        self.assertEqual(generate(state), generate(state))
        queued = support.make_state(goal_queue=[{"id": "goal-safety"}] + support.make_goals())
        self.assertEqual([g["id"] for g in generate(queued)], ["goal-curiosity", "goal-safety"])

    def test_generate_returns_empty_when_nothing_is_unmet(self):
        from marrow.cognition.goals import generate
        from marrow.core.state import State
        calm = State(drives={"curiosity": 0.1, "safety": 0.2}, memory_ref="mem:calm",
                     self_model={}, goal_queue=[], tick=0, seed=1)
        self.assertEqual(generate(calm), [])

class TestPlan(unittest.TestCase):
    def test_dry_run_reuses_one_episode_snapshot_for_prediction_and_rollout(self):
        from marrow.cognition.plan import dry_run
        from marrow.memory import episodic

        with support.temp_dir() as root, support.isolated_store(), mock.patch.dict(
            os.environ, {"MARROW_SANDBOX": str(root)}
        ):
            (root / "note.txt").write_text("bounded history lookup", encoding="utf-8")
            step = {"op": "read", "args": {"path": "note.txt"}}
            with mock.patch.object(
                episodic, "tail", wraps=episodic.tail
            ) as tail:
                trace = dry_run([step, step, step], support.make_state())

            self.assertEqual(len(trace), 3)
            self.assertEqual(tail.call_count, 1)

    def test_dry_run_exposes_connected_observed_plan_rollout(self):
        from marrow.body import budget
        from marrow.cognition.plan import dry_run
        from marrow.cognition.world_model import capture, observe
        from marrow.memory import episodic

        first = {"op": "write", "args": {"path": "a.txt", "text": "one"}}
        second = {"op": "write", "args": {"path": "a.txt", "text": "two"}}
        with support.temp_dir() as root, support.isolated_store(), mock.patch.dict(
            os.environ, {"MARROW_SANDBOX": str(root)}
        ):
            initial = capture(first)
            middle = {
                "paths": {"path": {
                    "path": "a.txt", "kind": "file", "size": 3,
                    "sha256": hashlib.sha256(b"one").hexdigest(),
                }},
                "resources": {"budget_units": initial["resources"]["budget_units"] - 1},
            }
            final = {
                "paths": {"path": {
                    "path": "a.txt", "kind": "file", "size": 3,
                    "sha256": hashlib.sha256(b"two").hexdigest(),
                }},
                "resources": {"budget_units": initial["resources"]["budget_units"] - 2},
            }
            one = observe(initial, first, middle, {"effect": "file created", "ok": True})
            two = observe(middle, second, final, {"effect": "file updated", "ok": True})
            episodic.append({"t": 1, "kind": "tick", "body": {"world_transitions": [one, two]}})
            episodic.append({"t": 2, "kind": "tick", "body": {"world_transitions": [one, two]}})
            episodic.append({"t": 3, "kind": "tick", "body": {"world_transitions": [one, two]}})

            before_budget = budget.remaining()
            trace = dry_run([first, second], support.make_state())

            self.assertFalse((root / "a.txt").exists())
            self.assertEqual(budget.remaining(), before_budget)

        rollout = trace[0]["plan_rollout"]
        self.assertEqual(rollout["status"], "known")
        self.assertEqual(rollout["horizon"], 2)
        self.assertEqual(rollout["branches"][0]["state"], final)

    def test_dry_run_uses_supported_empirical_successors(self):
        import os
        from unittest import mock

        from marrow.cognition.plan import dry_run
        from marrow.cognition.world_model import capture, observe
        from marrow.memory import episodic

        with support.temp_dir() as root, support.isolated_store(), mock.patch.dict(
            os.environ, {"MARROW_SANDBOX": str(root)}
        ):
            target = root / "note.txt"
            target.write_text("stable state", encoding="utf-8")
            step = {"op": "read", "args": {"path": "note.txt"}}
            before = capture(step)
            for tick in range(1, 4):
                transition = observe(
                    before, step, before,
                    {"effect": "learned read transition", "ok": True},
                )
                episodic.append({
                    "t": tick, "kind": "tick", "body": {"world_transitions": [transition]},
                })

            trace = dry_run([step], support.make_state())

        self.assertEqual(trace[0]["world_prediction"]["samples"], 3)
        self.assertEqual(trace[0]["predicted_effect"], "learned read transition")
        self.assertEqual(trace[0]["simulated_successor"]["status"], "known")
        self.assertEqual(trace[0]["simulated_successor"]["kind"], "observed_replay")

    def test_dry_run_labels_low_support_replay_as_example_not_forecast(self):
        import os
        from unittest import mock

        from marrow.cognition.plan import dry_run
        from marrow.cognition.world_model import capture, observe
        from marrow.memory import episodic

        with support.temp_dir() as root, support.isolated_store(), mock.patch.dict(
            os.environ, {"MARROW_SANDBOX": str(root)}
        ):
            target = root / "note.txt"
            target.write_text("stable state", encoding="utf-8")
            step = {"op": "read", "args": {"path": "note.txt"}}
            before = capture(step)
            transition = observe(
                before, step, before,
                {"effect": "historically read", "ok": True},
            )
            episodic.append({
                "t": 1, "kind": "tick", "body": {"world_transitions": [transition]},
            })

            trace = dry_run([step], support.make_state())

        self.assertEqual(trace[0]["world_prediction"]["status"], "low_support")
        self.assertEqual(trace[0]["predicted_effect"], "file read")
        self.assertEqual(trace[0]["simulated_successor"]["kind"], "observed_replay")
        self.assertEqual(trace[0]["simulated_successor"]["samples"], 1)

    def test_composed_review_is_grounded_in_recorded_action_outcomes(self):
        from marrow.cognition.plan import expand
        from marrow.memory import episodic
        from marrow.tests.support import make_goal, make_state

        with support.isolated_store():
            first = episodic.append({
                "t": 1, "kind": "tick", "body": {"goal": "goal-curiosity", "outcomes": [
                    {"op": "read", "predicted": "file read", "observed": "file read", "ok": True},
                ]},
            })
            second = episodic.append({
                "t": 2, "kind": "tick", "body": {"goal": "goal-curiosity", "outcomes": [
                    {"op": "write", "predicted": "file created", "observed": "file updated", "ok": True},
                    {"op": "delete", "predicted": "file deleted", "observed": "error", "ok": False},
                ]},
            })
            state = make_state(tick=3)
            state.self_model["source"] = second
            goal = make_goal("goal-curiosity")
            goal["action"] = "compose_file"

            artifact = expand(goal, state)[-1]["args"]["text"]

        self.assertIn(first, artifact)
        self.assertIn(second, artifact)
        self.assertIn("1 of 3 predictions matched observations", artifact)
        self.assertIn("1 action failed", artifact)
        self.assertIn("does not measure task usefulness or world truth", artifact)
        self.assertNotIn("investigates", artifact)

    def test_goal_plan_cites_a_seeded_prior_episode_without_changing_its_path(self):
        from marrow.cognition.plan import expand
        from marrow.core.state import State
        from marrow.tests.support import make_goal

        goal = make_goal("goal-curiosity")
        goal["action"] = "read"
        sources = set()
        paths = set()
        for tick in range(50):
            state = State(
                drives={"curiosity": 0.6}, memory_ref="mem:episode-context",
                self_model={"source": f"ep-{tick + 1}"}, goal_queue=[], tick=tick, seed=91,
            )
            steps = expand(goal, state)
            sources.add(steps[0]["args"].get("subject_ref"))
            paths.add(steps[0]["args"]["path"])
        self.assertGreater(len(sources), 1)
        self.assertLessEqual(len(paths), 8)

    def test_experienced_goal_plan_refines_paths_within_bounded_cycle(self):
        from marrow.cognition.plan import expand
        from marrow.core.state import State
        from marrow.tests.support import make_goal

        goal = make_goal("goal-curiosity")
        goal["action"] = "read"
        paths = set()
        for tick in range(350, 400):
            state = State(drives={"curiosity": 0.6}, memory_ref="mem:refinement",
                          self_model={"observations": 350}, goal_queue=[], tick=tick, seed=91)
            paths.add(expand(goal, state)[0]["args"]["path"])
        self.assertGreaterEqual(len(paths), 40)
        self.assertLessEqual(len(paths), 64)

    def test_contradiction_action_reviews_last_logged_tick_claim(self):
        from marrow.cognition.plan import expand
        from marrow.memory import episodic
        from marrow.tests.support import make_goal, make_state

        with support.isolated_store():
            statement = "At tick 3, the verified action created a durable note."
            episodic.append({"t": 3, "kind": "tick", "body": {"claims": [{"statement": statement}]}})
            goal = make_goal("goal-curiosity")
            goal["action"] = "contradict_belief"
            state = make_state(tick=4)
            state.self_model["source"] = "ep-1"
            self.assertEqual(expand(goal, state)[-1]["args"]["statement"], statement)

    def test_assert_belief_selects_deterministically_from_growing_sourced_knowledge(self):
        from marrow.cognition.plan import expand
        from marrow.memory import semantic
        from marrow.tests.support import make_goal, make_state

        with support.temp_dir(), support.isolated_store():
            statements = [
                f"Intrinsic motivation supports continual learning method {index}."
                for index in range(20)
            ]
            for index, statement in enumerate(statements):
                semantic.write({"statement": statement, "confidence": 0.8}, f"paper:source-{index}")
            goal = make_goal("goal-curiosity")
            goal["action"] = "assert_belief"
            choices = {
                expand(goal, make_state(tick=tick, seed=17))[3]["args"]["statement"]
                for tick in range(20)
            }
            self.assertGreater(len(choices), 1)
            self.assertTrue(choices.issubset(set(statements)))

    def test_assert_belief_uses_existing_sourced_claim_verbatim(self):
        from marrow.cognition.plan import expand
        from marrow.memory import semantic
        from marrow.tests.support import make_goal, make_state
        with support.temp_dir(), support.isolated_store():
            semantic.write({"statement": "Learning progress is measured across attempts.", "confidence": 0.8}, "paper:source-7")
            goal = make_goal("goal-curiosity")
            goal["action"] = "assert_belief"
            step = expand(goal, make_state())[3]
            self.assertEqual(step["args"]["statement"], "Learning progress is measured across attempts.")
            self.assertEqual(step["args"]["source"], "paper:source-7")

    def test_assert_belief_refuses_to_invent_a_source(self):
        from marrow.cognition.plan import expand
        from marrow.tests.support import make_goal, make_state
        with support.temp_dir(), support.isolated_store():
            goal = make_goal("goal-curiosity")
            goal["action"] = "assert_belief"
            with self.assertRaisesRegex(ValueError, "sourced semantic fact"):
                expand(goal, make_state())

    def test_fetch_paper_refuses_a_missing_source_ledger(self):
        from marrow.cognition.plan import expand
        from marrow.tests.support import make_goal, make_state
        goal = make_goal("goal-curiosity")
        goal["action"] = "fetch_paper"
        with self.assertRaisesRegex(ValueError, "source ledger"):
            expand(goal, make_state())

    def test_expand_adds_the_selected_sandbox_action(self):
        from marrow.cognition.plan import expand
        goal = support.make_goal("goal-safety")
        goal["action"] = "compose_file"
        steps = expand(goal, support.make_state(tick=3))
        self.assertEqual(steps[-1]["op"], "compose_file")
        self.assertTrue(steps[-1]["args"]["path"].startswith("workbench/"))

    def test_write_prediction_distinguishes_create_update_and_unchanged(self):
        from marrow.cognition.plan import dry_run
        import os
        from unittest import mock

        with support.temp_dir() as root, mock.patch.dict(os.environ, {"MARROW_SANDBOX": str(root)}):
            step = {"op": "write", "args": {"path": "note.txt", "text": "one"}}
            self.assertEqual(dry_run([step], support.make_state())[0]["predicted_effect"], "file created")
            (root / "note.txt").write_text("one", encoding="utf-8")
            self.assertEqual(dry_run([step], support.make_state())[0]["predicted_effect"], "file unchanged")
            step["args"]["text"] = "two"
            self.assertEqual(dry_run([step], support.make_state())[0]["predicted_effect"], "file updated")

    def test_dry_run_does_not_mutate_state(self):
        from marrow.cognition.plan import dry_run, expand
        state = support.make_state(goal_queue=[support.make_goal()])
        before = support.state_snapshot(state)
        dry_run(expand(support.make_goal(), state), state)
        self.assertEqual(support.state_snapshot(state), before)

    def test_unknown_op_rejects_the_whole_plan(self):
        from marrow.cognition.plan import dry_run
        steps = [{"op": "not_an_op", "args": {}, "effect": "none"}]
        with self.assertRaises(ValueError):
            dry_run(steps, support.make_state())

    def test_expand_returns_ordered_steps_exec_can_run(self):
        from marrow.cognition.plan import expand
        from marrow.hands import sandbox
        steps = expand(support.make_goal("g1"), support.make_state())
        self.assertEqual([step["op"] for step in steps], ["mkdir", "write", "read"])
        for step in steps:
            self.assertTrue(sandbox.allow(step["op"]))
            self.assertIsInstance(step["args"]["path"], str)
            self.assertTrue(step["effect"])
        self.assertTrue(steps[1]["args"]["path"].startswith("goals/g1"))

    def test_expand_rejects_a_goal_without_its_numbers(self):
        from marrow.cognition.plan import expand
        for goal in ({}, {"id": "g1"}, {"id": "g1", "progress": 0.5}, None):
            with self.subTest(goal=goal):
                with self.assertRaises(ValueError):
                    expand(goal, support.make_state())

    def test_dry_run_annotates_every_step_without_touching_the_sandbox(self):
        from marrow.cognition.plan import dry_run, expand
        with support.temp_dir() as root:
            trace = dry_run(expand(support.make_goal(), support.make_state()), support.make_state())
            self.assertEqual(len(trace), 3)
            for entry in trace:
                self.assertEqual(entry["model"], "known")
                self.assertTrue(entry["predicted_effect"])
                self.assertTrue(entry["predicates"]["within_sandbox"])
                self.assertGreaterEqual(entry["cost"], 0.0)
            self.assertEqual(list(root.iterdir()), [])

    def test_dry_run_prices_the_budget_units_that_execution_spends(self):
        from unittest import mock
        from marrow.cognition.plan import dry_run, expand
        import os
        with support.temp_dir(), support.isolated_store(), mock.patch.dict(os.environ, {"MARROW_BUDGET": "2"}):
            trace = dry_run(expand(support.make_goal(), support.make_state()), support.make_state())
            self.assertEqual([entry["cost"] for entry in trace], [1, 1, 0])
            self.assertTrue(all(entry["predicates"]["affordable_in_budget"] for entry in trace))

    def test_dry_run_marks_a_step_it_cannot_model(self):
        from marrow.cognition.plan import dry_run
        trace = dry_run([{"op": "write", "args": {"path": "x.txt"}}], support.make_state())
        self.assertEqual(trace[0]["model"], "unknown")
        self.assertIsNone(trace[0]["cost"])
        self.assertEqual(trace[0]["predicates"], {})

    def test_dry_run_predicts_a_refused_escape(self):
        from marrow.cognition.plan import dry_run
        trace = dry_run([{"op": "write", "args": {"path": "../escape.txt", "text": "v"}}], support.make_state())
        self.assertFalse(trace[0]["predicates"]["within_sandbox"])
        self.assertIn("refused", trace[0]["predicted_effect"])

    def test_predictions_match_what_exec_actually_reports(self):
        from marrow.cognition import critic, plan
        from marrow.hands import exec as hands_exec
        with support.temp_dir() as root, support.isolated_store():
            steps = [
                {"op": "mkdir", "args": {"path": "d"}},
                {"op": "write", "args": {"path": "d/a.txt", "text": "one"}},
                {"op": "append", "args": {"path": "d/a.txt", "text": " more"}},
                {"op": "read", "args": {"path": "d/a.txt"}},
            ]
            state = support.make_state()
            trace = plan.dry_run(steps, state)
            observed = [hands_exec.run(step, state)["observed"]["effect"] for step in steps]
            self.assertEqual([entry["predicted_effect"] for entry in trace], observed)
            self.assertEqual(critic.review(trace, {"ok": True, "observed": observed}), [])
            self.assertEqual((root / "d" / "a.txt").read_text(), "one more")


class TestVerify(unittest.TestCase):
    def test_acceptance_contract_validation_rejects_unknown_kinds(self):
        from marrow.cognition.verify import validate

        with self.assertRaisesRegex(ValueError, "unknown criterion kind"):
            validate([{"kind": "invented", "name": "must not pass"}])

    def test_task_file_criterion_checks_actual_contents_not_artifact_shape(self):
        import os
        from unittest import mock

        from marrow.cognition.verify import check

        criteria = [{
            "kind": "file_equals",
            "name": "task output matches its acceptance text",
            "expected": "independently accepted result\n",
        }]
        with support.temp_dir() as root:
            target = root / "result.txt"
            target.write_text("wrong but present\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"MARROW_SANDBOX": str(root)}):
                rejected = check("result.txt", criteria)
                target.write_text("independently accepted result\n", encoding="utf-8")
                accepted = check("result.txt", criteria)

        self.assertFalse(rejected.pass_)
        self.assertIn("task output matches its acceptance text", rejected.reason)
        self.assertTrue(accepted.pass_)

    def test_task_file_criterion_refuses_paths_outside_the_sandbox(self):
        import os
        from unittest import mock

        from marrow.cognition.verify import check

        with support.temp_dir() as root, support.temp_dir() as outside:
            secret = outside / "result.txt"
            secret.write_text("accepted", encoding="utf-8")
            with mock.patch.dict(os.environ, {"MARROW_SANDBOX": str(root)}):
                verdict = check(str(secret), [{
                    "kind": "file_equals",
                    "name": "confined task output",
                    "expected": "accepted",
                }])

        self.assertFalse(verdict.pass_)
        self.assertIn("PermissionError", verdict.reason)

    def test_file_split_task_criterion_checks_every_output_against_the_source(self):
        import os
        from unittest import mock
        from marrow.cognition.verify import check

        source_text = "one\ntwo\nthree\nfour\nfive\n"
        artifact = {
            "observed": [{"op": "split_file", "path": "input.txt",
                          "files": ["parts/part-0001.txt", "parts/part-0002.txt",
                                    "parts/part-0003.txt"]}],
        }
        criterion = [{
            "kind": "file_split", "name": "split preserves ordered source lines",
            "source": "input.txt", "directory": "parts", "source_before": source_text,
            "lines_per_file": 2,
        }]
        with support.temp_dir() as root:
            (root / "input.txt").write_text(source_text, encoding="utf-8")
            (root / "parts").mkdir()
            (root / "parts" / "part-0001.txt").write_text("one\ntwo\n", encoding="utf-8")
            (root / "parts" / "part-0002.txt").write_text("three\nfour\n", encoding="utf-8")
            (root / "parts" / "part-0003.txt").write_text("five\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"MARROW_SANDBOX": str(root)}):
                accepted = check(artifact, criterion)
                (root / "parts" / "part-0002.txt").write_text("corrupt\n", encoding="utf-8")
                rejected = check(artifact, criterion)
                (root / "parts" / "part-0002.txt").write_text("three\nfour\n", encoding="utf-8")
                (root / "parts" / "extra.txt").write_text("unaccounted\n", encoding="utf-8")
                rejected_extra = check(artifact, criterion)
        self.assertTrue(accepted.pass_)
        self.assertFalse(rejected.pass_)
        self.assertFalse(rejected_extra.pass_)

    def test_file_split_criterion_rejects_paths_outside_the_sandbox(self):
        import os
        from unittest import mock
        from marrow.cognition.verify import check

        with support.temp_dir() as root, support.temp_dir() as outside:
            source = outside / "input.txt"
            source.write_text("line\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"MARROW_SANDBOX": str(root)}):
                verdict = check(
                    {"observed": [{"op": "split_file", "path": str(source), "files": []}]},
                    [{"kind": "file_split", "name": "confined split",
                      "source": str(source), "directory": "parts",
                      "source_before": "line\n", "lines_per_file": 1}],
                )
        self.assertFalse(verdict.pass_)
        self.assertIn("PermissionError", verdict.reason)

    def test_filesystem_checks_are_reexecuted_against_actual_sandbox_files(self):
        import os
        from unittest import mock
        from marrow.cognition.verify import check

        checks = [
            {"kind": "exists", "path": "a.txt"},
            {"kind": "contains", "path": "a.txt", "text": "goal"},
            {"kind": "equal_files", "left": "a.txt", "right": "b.txt"},
        ]
        observed = {"op": "run_test", "passed": True, "checks": [
            {"kind": item["kind"], "passed": True} for item in checks
        ]}
        criterion = [{"kind": "filesystem_checks", "name": "sandbox checks hold", "checks": checks}]
        with support.temp_dir() as root:
            (root / "a.txt").write_text("goal note\n", encoding="utf-8")
            (root / "b.txt").write_text("goal note\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"MARROW_SANDBOX": str(root)}):
                accepted = check({"observed": [observed]}, criterion)
                (root / "b.txt").write_text("different\n", encoding="utf-8")
                rejected = check({"observed": [observed]}, criterion)
        self.assertTrue(accepted.pass_)
        self.assertFalse(rejected.pass_)

    def test_file_content_criterion_requires_matching_report_and_exact_sandbox_bytes(self):
        import os
        from unittest import mock
        from marrow.cognition.verify import check

        artifact = {"observed": [{"op": "write", "path": "result.txt", "effect": "file created"}]}
        criteria = [{"kind": "file_content", "name": "write content matches", "op": "write",
                     "path": "result.txt", "expected": b"approved\n"}]
        with support.temp_dir() as root:
            target = root / "result.txt"
            target.write_text("approved\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"MARROW_SANDBOX": str(root)}):
                accepted = check(artifact, criteria)
                target.write_text("tampered\n", encoding="utf-8")
                rejected_bytes = check(artifact, criteria)
                target.write_text("approved\n", encoding="utf-8")
                rejected_report = check({"observed": [{"op": "append", "path": "result.txt",
                                                          "effect": "file appended"}]}, criteria)
        self.assertTrue(accepted.pass_)
        self.assertFalse(rejected_bytes.pass_)
        self.assertFalse(rejected_report.pass_)

    def test_filesystem_effects_recheck_delete_move_and_directory_state(self):
        import os
        from unittest import mock
        from marrow.cognition.verify import check

        cases = (
            (
                {"kind": "filesystem_effect", "name": "delete persisted", "op": "delete",
                 "path": "removed.txt"},
                {"observed": [{"op": "delete", "path": "removed.txt", "effect": "file deleted"}]},
            ),
            (
                {"kind": "filesystem_effect", "name": "move preserved bytes", "op": "move",
                 "source": "source.txt", "destination": "destination.txt", "expected": b"original"},
                {"observed": [{"op": "move", "source": "source.txt", "destination": "destination.txt",
                               "effect": "file moved"}]},
            ),
            (
                {"kind": "filesystem_effect", "name": "directory exists", "op": "mkdir", "path": "created"},
                {"observed": [{"op": "mkdir", "path": "created", "effect": "directory ensured"}]},
            ),
        )
        with support.temp_dir() as root:
            (root / "removed.txt").write_text("temporary", encoding="utf-8")
            (root / "destination.txt").write_bytes(b"original")
            (root / "source.txt").write_bytes(b"original")
            (root / "removed.txt").unlink()
            (root / "source.txt").unlink()
            (root / "created").mkdir()
            with mock.patch.dict(os.environ, {"MARROW_SANDBOX": str(root)}):
                accepted = [check(artifact, [criterion]) for criterion, artifact in cases]
                (root / "removed.txt").write_text("residual", encoding="utf-8")
                (root / "destination.txt").write_bytes(b"corrupted")
                (root / "created").rmdir()
                rejected = [check(artifact, [criterion]) for criterion, artifact in cases]
        self.assertTrue(all(verdict.pass_ for verdict in accepted))
        self.assertTrue(all(not verdict.pass_ for verdict in rejected))

    def test_filesystem_observations_are_reexecuted_against_current_sandbox(self):
        import difflib
        import os
        from unittest import mock
        from marrow.cognition.verify import check

        checks = [
            {"kind": "filesystem_observation", "name": "read is current", "op": "read", "path": "a.txt"},
            {"kind": "filesystem_observation", "name": "list is current", "op": "list", "path": "."},
            {"kind": "filesystem_observation", "name": "grep is current", "op": "grep", "path": "a.txt", "pattern": "a"},
            {"kind": "filesystem_observation", "name": "diff is current", "op": "diff", "left": "a.txt", "right": "b.txt"},
        ]
        diff = "\n".join(difflib.unified_diff(
            ["alpha", "beta"], ["alpha"], fromfile="a.txt", tofile="b.txt", lineterm=""
        ))
        artifact = {"observed": [
            {"op": "read", "path": "a.txt", "effect": "file read", "text": "alpha\nbeta\n", "bytes": 11},
            {"op": "list", "path": ".", "effect": "directory listed", "entries": [
                {"name": "a.txt", "kind": "file"}, {"name": "b.txt", "kind": "file"},
                {"name": "sub", "kind": "directory"},
            ]},
            {"op": "grep", "path": "a.txt", "effect": "file searched", "matches": [
                {"line": 1, "text": "alpha"}, {"line": 2, "text": "beta"},
            ]},
            {"op": "diff", "effect": "files compared", "diff": diff},
        ]}
        with support.temp_dir() as root:
            (root / "a.txt").write_text("alpha\nbeta\n", encoding="utf-8")
            (root / "b.txt").write_text("alpha\n", encoding="utf-8")
            (root / "sub").mkdir()
            with mock.patch.dict(os.environ, {"MARROW_SANDBOX": str(root)}):
                accepted = check(artifact, checks)
                (root / "a.txt").write_text("changed\n", encoding="utf-8")
                rejected = check(artifact, checks)
        self.assertTrue(accepted.pass_)
        self.assertFalse(rejected.pass_)

    def test_extracted_claims_must_slice_back_to_unchanged_source_bytes(self):
        import hashlib
        import os
        from unittest import mock
        from marrow.cognition.verify import check

        source = "A grounded claim states the observation."
        claim = {"statement": source, "span": [0, len(source)], "source": None}
        criterion = [{"kind": "source_claims", "name": "claim span is source-grounded",
                      "path": "paper.txt", "sha256": hashlib.sha256(source.encode()).hexdigest()}]
        artifact = {"observed": [{"op": "extract_claims", "path": "paper.txt",
                                  "effect": "claims extracted", "claims": [claim]}]}
        with support.temp_dir() as root:
            path = root / "paper.txt"
            path.write_text(source, encoding="utf-8")
            with mock.patch.dict(os.environ, {"MARROW_SANDBOX": str(root)}):
                accepted = check(artifact, criterion)
                bad_claim = {"observed": [{"op": "extract_claims", "path": "paper.txt",
                                           "effect": "claims extracted", "claims": [
                                               {**claim, "statement": "fabricated claim"}
                                           ]}]}
                rejected_claim = check(bad_claim, criterion)
                path.write_text(source + " Changed.", encoding="utf-8")
                rejected_source = check(artifact, criterion)
        self.assertTrue(accepted.pass_)
        self.assertFalse(rejected_claim.pass_)
        self.assertFalse(rejected_source.pass_)

    def test_pdf_extraction_spans_are_checked_against_extracted_page_text(self):
        import hashlib
        import os
        from unittest import mock
        from marrow.cognition.verify import check
        from marrow.research import extract
        from marrow.tests import support

        payload = support.minimal_pdf_bytes()
        document = extract.text(payload)
        artifact = {"observed": [{
            "op": "extract_claims", "path": "source.pdf", "effect": "claims extracted",
            "claims": extract.claims(document),
        }]}
        criterion = [{"kind": "source_claims", "name": "PDF claims are source-grounded",
                      "path": "source.pdf", "sha256": hashlib.sha256(payload).hexdigest()}]
        with support.temp_dir() as root:
            (root / "source.pdf").write_bytes(payload)
            with mock.patch.dict(os.environ, {"MARROW_SANDBOX": str(root)}):
                verdict = check(artifact, criterion)
        self.assertTrue(verdict.pass_, verdict.reason)

    def test_sourced_research_criterion_requires_resolved_claim_provenance(self):
        from marrow.cognition import verify

        criteria = [{
            "kind": "sourced_research", "name": "source-backed claim disposition",
            "stored_claims": [{"id": "fact-1", "statement": "A sourced claim.", "source": "2401.00001v1"}],
            "verified_conflicts": [],
        }]
        good = {
            "status": "read", "source": "2401.00001v1", "claims_seen": 1,
            "beliefs_added": 1, "conflicts": 0,
            "claims": [{"id": "fact-1", "statement": "A sourced claim.", "source": "2401.00001v1"}],
            "conflict_records": [],
        }
        bad = {
            "status": "read", "source": "2401.00001v1", "claims_seen": 1,
            "beliefs_added": 1, "conflicts": 0,
            "claims": [{"id": "fact-1", "statement": "A fabricated claim.", "source": "elsewhere"}],
            "conflict_records": [],
        }
        self.assertTrue(verify.check(good, criteria).pass_)
        verdict = verify.check(bad, criteria)
        self.assertFalse(verdict.pass_)
        self.assertIn("source", verdict.reason)

        conflict_report = {
            "status": "read", "source": "2401.00001v1", "claims_seen": 1,
            "beliefs_added": 0, "conflicts": 1, "claims": [],
            "conflict_records": [{
                "statement": "A conflicting claim.", "sources": ["paper:prior"]
            }],
        }
        conflict_criteria = [{
            "kind": "sourced_research", "name": "counterevidence lookup",
            "stored_claims": [],
            "verified_conflicts": [{
                "statement": "A conflicting claim.", "sources": ["user:actual"]
            }],
        }]
        self.assertFalse(verify.check(conflict_report, conflict_criteria).pass_)

    def test_sourced_research_rejects_a_fabricated_fact_id_against_store_snapshot(self):
        from marrow.cognition import verify

        report = {
            "status": "read", "source": "2401.00001v1", "claims_seen": 1,
            "beliefs_added": 1, "conflicts": 0,
            "claims": [{"id": "fact-999", "statement": "A sourced claim.", "source": "2401.00001v1"}],
            "conflict_records": [],
        }
        criteria = [{
            "kind": "sourced_research", "name": "persisted fact id",
            "stored_claims": [{"id": "fact-1", "statement": "A sourced claim.", "source": "2401.00001v1"}],
            "verified_conflicts": [],
        }]
        self.assertFalse(verify.check(report, criteria).pass_)

    def test_sourced_research_rejects_an_unproductive_read(self):
        from marrow.cognition import verify

        report = {
            "status": "read", "source": "2401.00001v1", "claims_seen": 0,
            "beliefs_added": 0, "conflicts": 0, "claims": [], "conflict_records": [],
        }
        verdict = verify.check(
            report, [{"kind": "sourced_research", "name": "resolved evidence",
                      "stored_claims": [], "verified_conflicts": []}]
        )
        self.assertFalse(verdict.pass_)

    def test_passing_artifact_yields_pass_with_reason(self):
        from marrow.cognition.verify import check
        verdict = check(support.make_artifact(), support.make_criteria())
        self.assertTrue(verdict.pass_)
        self.assertTrue(verdict.reason)
        self.assertIn("artifact exists", verdict.reason)

    def test_failed_criterion_is_a_verdict_not_an_exception(self):
        from marrow.cognition.verify import check
        verdict = check(None, support.make_criteria())
        self.assertFalse(verdict.pass_)
        self.assertIn("exists", verdict.reason)

    def test_non_json_artifact_fails_the_json_criterion(self):
        from marrow.cognition.verify import check
        verdict = check({"bad": {1, 2}}, support.make_criteria())
        self.assertFalse(verdict.pass_)
        self.assertIn("json_native", verdict.reason)
        self.assertNotIn("artifact exists", verdict.reason)

    def test_unknown_kind_fails_with_a_reason_naming_it(self):
        from marrow.cognition.verify import check
        verdict = check(support.make_artifact(), [{"kind": "smells_right", "name": "gut check"}])
        self.assertFalse(verdict.pass_)
        self.assertIn("smells_right", verdict.reason)

    def test_malformed_criteria_are_rejected(self):
        from marrow.cognition.verify import check
        for criteria in (None, "exists", [], ["exists"], [{"name": "x"}], [{"kind": "exists"}],
                         [{"kind": "exists", "name": ""}],
                         [{"kind": "file_equals", "name": "file", "expected": 1}]):
            with self.subTest(criteria=criteria):
                with self.assertRaises(ValueError):
                    check(support.make_artifact(), criteria)

    def test_the_verifier_sees_only_artifact_and_criteria(self):
        import ast
        import inspect
        from pathlib import Path

        from marrow.cognition import verify

        # Structurally: the only channels in are the artifact and the criteria.
        self.assertEqual(list(inspect.signature(verify.check).parameters),
                         ["artifact", "criteria"])
        source = Path(verify.__file__).read_text(encoding="utf-8")
        imported = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
            elif isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
        for forbidden in ("goals", "plan", "state", "tick", "critic"):
            self.assertFalse([name for name in imported if forbidden in name],
                             f"verify.py must not reach the planner through {forbidden}")

        # Behaviourally: identical criteria, identical call, opposite verdicts,
        # so the verdict is a function of the artifact alone.
        criteria = support.make_criteria()
        snapshot = [dict(criterion) for criterion in criteria]
        good = verify.check(support.make_artifact(), criteria)
        bad = verify.check({"bad": {1, 2}}, criteria)
        self.assertTrue(good.pass_)
        self.assertFalse(bad.pass_)
        self.assertEqual(criteria, snapshot, "the verifier may not edit its criteria")

    def test_check_does_not_mutate_its_inputs(self):
        from marrow.cognition.verify import check
        artifact = support.make_artifact()
        criteria = support.make_criteria()
        artifact_before, criteria_before = dict(artifact), [dict(c) for c in criteria]
        check(artifact, criteria)
        self.assertEqual(artifact, artifact_before)
        self.assertEqual(criteria, criteria_before)

    def test_verdict_rejects_a_non_bool_or_empty_reason(self):
        from marrow.cognition.verify import Verdict
        with self.assertRaises(ValueError):
            Verdict(1, "looks fine")
        with self.assertRaises(ValueError):
            Verdict(True, "")


class TestCritic(unittest.TestCase):
    def test_review_returns_notes_and_writes_nothing(self):
        from marrow.memory import episodic
        from marrow.cognition.critic import review
        before = len(episodic.tail(100))
        notes = review([{"op": "read", "predicted": "x"}], {"ok": False})
        self.assertIsInstance(notes, list)
        self.assertEqual(len(episodic.tail(100)), before)

    def test_failed_outcome_recommends_replanning(self):
        from marrow.cognition.critic import review
        notes = review([{"op": "read"}], {"ok": False})
        self.assertEqual([note["kind"] for note in notes], ["would_fail_again"])
        for field in ("kind", "evidence", "recommendation"):
            self.assertIn(field, notes[0])

    def test_successful_run_with_matching_effects_has_nothing_to_say(self):
        from marrow.cognition.critic import review
        trace = [{"op": "read", "predicted_effect": "file a read"}]
        self.assertEqual(review(trace, {"ok": True, "observed": ["file a read"]}), [])

    def test_misjudged_effect_is_reported_with_both_values(self):
        from marrow.cognition.critic import review
        trace = [{"op": "write", "predicted_effect": "file a created"}]
        notes = review(trace, {"ok": True, "observed": ["file a already existed"]})
        self.assertEqual([note["kind"] for note in notes], ["misjudged_effect"])
        self.assertEqual(notes[0]["evidence"]["predicted"], "file a created")
        self.assertEqual(notes[0]["evidence"]["observed"], "file a already existed")

    def test_steps_the_dry_run_already_rejected_are_wasted(self):
        from marrow.cognition.critic import review
        trace = [
            {"op": "write", "model": "unknown"},
            {"op": "read", "model": "known", "predicates": {"within_sandbox": False}},
        ]
        notes = review(trace, {"ok": True})
        self.assertEqual([note["kind"] for note in notes], ["wasted_step", "wasted_step"])
        self.assertEqual([note["evidence"]["step"] for note in notes], [0, 1])

    def test_verdict_is_used_when_present(self):
        from marrow.cognition.critic import review
        from marrow.cognition.verify import Verdict
        notes = review([{"op": "read"}], {"verdict": Verdict(False, "artifact missing"), "ok": True})
        self.assertEqual(notes[0]["kind"], "would_fail_again")
        self.assertEqual(notes[0]["evidence"]["basis"], "verdict")
        self.assertEqual(notes[0]["evidence"]["reason"], "artifact missing")

    def test_missing_pass_fail_evidence_is_rejected(self):
        from marrow.cognition.critic import review
        for trace, outcome in ((None, {"ok": True}), ("steps", {"ok": True}),
                               ([{"op": "read"}], {}), ([{"op": "read"}], None),
                               ([{"op": "read"}], {"observed": []})):
            with self.subTest(trace=trace, outcome=outcome):
                with self.assertRaises(ValueError):
                    review(trace, outcome)


if __name__ == "__main__":
    unittest.main()
