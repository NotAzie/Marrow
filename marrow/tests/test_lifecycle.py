"""Acceptance tests for the checkpointed wake/rest boundary."""

import unittest

from marrow.tests import support


class TestLifecycle(unittest.TestCase):
    def test_rest_prioritizes_checkpointed_challenge_of_weak_unreviewed_belief(self):
        from unittest import mock
        from marrow.body import lifecycle
        from marrow.core.state import State
        from marrow.memory import semantic

        state = State(
            drives={"research": 0.8, "energy": 0.2},
            memory_ref="mem:belief-challenge",
            self_model={}, goal_queue=[], tick=9, seed=7,
        )
        with support.isolated_store():
            fact_id = semantic.write(
                {"statement": "Solar panels increase output in shade.", "confidence": 0.2},
                "study:target",
            )
            with mock.patch("marrow.research.explore.challenge", return_value={
                "status": "searched_no_counterevidence", "question": "solar panel shade",
                "source": "study:search", "target": semantic.get(fact_id),
                "counterevidence": [], "claims": [], "conflict_records": [],
                "error": None, "episode_id": "ep-challenge",
            }) as challenge:
                result = lifecycle.rest(state)

        self.assertEqual(challenge.call_args.args[0], fact_id)
        self.assertEqual(challenge.call_args.args[1], state.tick)
        self.assertEqual(challenge.call_args.args[2], result["checkpoint_id"])
        self.assertEqual(result["research"]["status"], "searched_no_counterevidence")

    def test_real_rest_transitions_stay_between_ten_and_thirty_five_percent(self):
        from marrow.body import lifecycle, watchdog
        from marrow.core.state import State

        state = State(
            drives={"energy": 0.4, "safety": 0.55},
            memory_ref="mem:rest-rate",
            self_model={},
            goal_queue=[],
            tick=0,
            seed=41,
        )
        ticks = rests = 0
        with support.temp_dir(), support.isolated_store():
            watchdog.arm()
            while ticks < 100:
                transition = lifecycle.advance(state)
                state = transition["state"]
                if transition["kind"] == "rest":
                    rests += 1
                else:
                    ticks += 1
            ratio = rests / ticks
        self.assertGreaterEqual(ratio, 0.10)
        self.assertLessEqual(ratio, 0.35)

    def test_rest_uses_persisted_source_ledger_after_episode_window(self):
        from unittest import mock
        from marrow.body import lifecycle
        from marrow.core.state import State

        state = State(
            drives={"research": 0.8}, memory_ref="mem:source-ledger",
            self_model={"research": {"sources": ["2611.22854v1"]}},
            goal_queue=[], tick=1, seed=7,
        )
        report = {
            "status": "read", "question": '"intrinsic motivation"',
            "source": "2611.13113v1", "claims_seen": 1, "beliefs_added": 1,
            "conflicts": 0,
            "claims": [{"id": "fact-1", "statement": "A claim.", "source": "2611.13113v1"}],
            "conflict_records": [], "error": None, "episode_id": "ep-new",
        }
        from marrow.memory import semantic
        with support.isolated_store():
            report["claims"][0]["id"] = semantic.write(
                {"statement": "A claim.", "confidence": 0.5}, "2611.13113v1"
            )
            with mock.patch("marrow.research.explore.read", return_value=report) as read:
                lifecycle.rest(state)
            self.assertIn("2611.22854v1", read.call_args.args[3])

    def test_rest_does_not_retry_a_source_whose_fetch_failed(self):
        from unittest import mock
        from marrow.body import lifecycle
        from marrow.core.state import State
        from marrow.memory import episodic

        state = State(
            drives={"research": 0.8}, memory_ref="mem:failed-source",
            self_model={}, goal_queue=[], tick=1, seed=7,
        )
        with support.isolated_store():
            episodic.append({
                "t": 1, "kind": "research",
                "body": {"question": '"intrinsic motivation"', "status": "failed",
                         "source": "2611.22854v1"},
            })
            with mock.patch(
                "marrow.research.explore.read", return_value={
                    "status": "failed", "question": '"intrinsic motivation"',
                    "source": "2611.13113v1", "claims_seen": 0,
                    "beliefs_added": 0, "conflicts": 0, "error": "network",
                    "episode_id": "ep-failed",
                },
            ) as read:
                lifecycle.rest(state)
            self.assertIn("2611.22854v1", read.call_args.args[3])

    def test_rest_uses_prediction_error_research_drive_for_checkpointed_reading(self):
        from unittest import mock
        from marrow.body import lifecycle
        from marrow.core.state import State
        from marrow.memory import semantic

        state = State(
            drives={"curiosity": 0.1, "research": 0.8, "energy": 0.4, "safety": 0.2},
            memory_ref="mem:rest-research",
            self_model={"skills": {"write": {"learning_progress": 0.0}}},
            goal_queue=[],
            tick=4,
            seed=7,
        )
        research_report = {
            "status": "read", "question": "intrinsic motivation learning progress agents",
            "source": "2401.01234", "claims_seen": 2, "beliefs_added": 1,
            "conflicts": 1,
            "claims": [{"id": "fact-1", "statement": "A claim.", "source": "2401.01234"}],
            "conflict_records": [{
                "statement": "Marrow is a conformance fixture.", "sources": ["user:prior"]
            }],
            "error": None, "episode_id": "ep-research",
        }
        with support.isolated_store():
            research_report["claims"][0]["id"] = semantic.write(
                {"statement": "A claim.", "confidence": 0.5}, "2401.01234"
            )
            semantic.write(
                {"statement": "Marrow is not a conformance fixture.", "confidence": 0.7},
                "user:prior",
            )
            with mock.patch("marrow.research.explore.read", return_value=research_report) as read:
                result = lifecycle.rest(state)
            self.assertEqual(result["research"]["task_verification"]["pass"], True)
            self.assertEqual(read.call_args.args[1], state.tick)
            self.assertEqual(read.call_args.args[2], result["checkpoint_id"])
            self.assertIn("research", result["state"].self_model["last"]["rest"])

    def test_interrupt_after_step_removes_inner_and_outer_checkpoints(self):
        from unittest import mock
        from marrow.body import lifecycle
        from marrow.hands import checkpoint

        with support.temp_dir() as sandbox, support.isolated_store():
            with mock.patch("marrow.core.tick.critic.review", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    lifecycle.advance(support.make_state())
            self.assertEqual(checkpoint.list(), [])
            self.assertEqual(list(sandbox.iterdir()), [])

    def test_advance_rolls_back_checkpoint_when_tick_is_interrupted(self):
        from unittest import mock
        from marrow.body import lifecycle
        from marrow.hands import checkpoint

        with support.isolated_store():
            with mock.patch.object(lifecycle, "run_tick", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    lifecycle.advance(support.make_state())
            self.assertEqual(checkpoint.list(), [])

    def test_advance_charges_before_the_tick_and_returns_its_checkpoint(self):
        from marrow.body import budget, lifecycle, watchdog
        from marrow.hands import checkpoint
        from marrow.hands.exec import _CHARGED_OPS
        from marrow.memory import episodic

        with support.temp_dir(), support.isolated_store():
            watchdog.arm()
            state = support.make_state()
            result = lifecycle.advance(state)
            self.assertEqual(result["kind"], "tick")
            self.assertEqual(result["state"].tick, state.tick + 1)
            action_cost = sum(item["op"] in _CHARGED_OPS
                              for item in episodic.tail(1)[0]["body"]["outcomes"])
            self.assertEqual(budget.remaining(), support.BUDGET_UNITS - action_cost)
            self.assertEqual(checkpoint.restore(result["checkpoint_id"]).tick, state.tick)

    def test_rest_replays_memory_refills_budget_and_changes_state(self):
        from marrow.body import budget, lifecycle
        from marrow.hands import rollback
        from marrow.memory import episodic, semantic
        from marrow.self import narrative

        with support.isolated_store():
            state = support.make_state(tick=3)
            budget.spend(support.BUDGET_UNITS)
            source = episodic.append({
                "t": 3,
                "kind": "tick",
                "body": {"claims": [{
                    "statement": "My verified mkdir write read plan created one note.",
                    "confidence": 0.9,
                }]},
            })

            result = lifecycle.rest(state)
            rested = result["state"]
            self.assertEqual(result["sleep"]["facts_written"], 1)
            facts = semantic.query(["verified", "plan"], 5)
            self.assertEqual(len(facts), 1)
            self.assertEqual(facts[0]["source"], source)
            self.assertEqual(budget.remaining(), support.BUDGET_UNITS)
            self.assertLess(rested.drives["energy"], state.drives["energy"])
            self.assertEqual(rested.tick, state.tick)
            self.assertEqual(rested.self_model["last_kind"], "rest")
            self.assertEqual(episodic.tail(1)[0]["kind"], "rest")
            self.assertEqual(narrative.read_recent()[-1]["kind"], "rest")

            restored = rollback.undo(result["checkpoint_id"])
            self.assertEqual(restored.tick, state.tick)
            self.assertEqual(budget.remaining(), 0)
            self.assertEqual(semantic.query(["verified", "plan"], 5), [])
            self.assertEqual(episodic.tail(1)[0]["id"], source)


if __name__ == "__main__":
    unittest.main()
