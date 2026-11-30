"""Contract tests for self/. One TestCase per module; contracts/self/."""

import unittest

from marrow.tests import support


class TestModel(unittest.TestCase):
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

    def test_procedure_is_learned_from_two_accepted_structurally_matching_tasks(self):
        from marrow.self import model

        def accepted_task(task_id, source_id, path, text):
            return {
                "id": task_id,
                "source_id": source_id,
                "objective": "Write a note",
                "accepted": True,
                "steps": [{"op": "write", "args": {"path": path, "text": text}}],
            }

        with support.isolated_store():
            first = model.update({
                "kind": "tick", "episode": "ep-1",
                "external_task": accepted_task("write-one", "in-1", "one.txt", "first"),
            })
            self.assertEqual(first["procedures"], [])
            second = model.update({
                "kind": "tick", "episode": "ep-2",
                "external_task": accepted_task("write-two", "in-2", "two.txt", "second"),
            })
            procedures = model.procedures()
            self.assertEqual(len(procedures), 1)
            procedure = procedures[0]
            self.assertEqual(procedure["examples"], 2)
            self.assertEqual(set(procedure["slots"]), {"step_1_args_path", "step_1_args_text"})
            self.assertEqual({item["source_id"] for item in procedure["sources"]}, {"in-1", "in-2"})
            self.assertEqual(second["procedures"], procedures)
            self.assertIn(procedure["id"], model.describe())
            procedures[0]["template"].clear()
            self.assertEqual(len(model.procedures()[0]["template"]), 1)

    def test_rejected_task_examples_never_induce_procedures(self):
        from marrow.self import model

        with support.isolated_store():
            for index, accepted in enumerate((True, False), 1):
                model.update({
                    "kind": "tick", "episode": f"ep-{index}",
                    "external_task": {
                        "id": f"task-{index}", "source_id": f"in-{index}",
                        "accepted": accepted,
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


class TestNarrative(unittest.TestCase):
    def test_append_only_and_first_person(self):
        from marrow.self import narrative
        with support.isolated_store():
            first = narrative.append({"t": 1, "kind": "act", "text": "I read the contract."})
            narrative.append({"t": 2, "kind": "observe", "text": "I noticed the suite skip."})
            self.assertIn(first, [e.get("id") for e in narrative.read_recent()])
            self.assertTrue(narrative.read_recent()[-1]["text"].startswith("I "))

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
    def test_one_entry_per_wake_cycle(self):
        from marrow.self.journal import write
        with support.isolated_store():
            write({"tick": 10, "summary": "first wake"})
            with self.assertRaises(ValueError):
                write({"tick": 10, "summary": "duplicate wake"})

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
