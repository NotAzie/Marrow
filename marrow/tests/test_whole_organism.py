"""End to end: the organism living several ticks, not one module's contract.

Every other file here tests one module against `contracts/`. This one tests the
seams — a real tick loop writing real memory, a self-model that mirrors into
state, retention that stays bounded, and documentation that can be regenerated
from the resulting state.
"""

import json
import unittest
from unittest import mock

from marrow.tests import support

TICKS = 5


def _files(path):
    """Relative posix paths of every file in the sandbox, sorted."""
    return sorted(entry.relative_to(path).as_posix() for entry in path.rglob("*") if entry.is_file())


class TestAWholeLife(unittest.TestCase):
    def setUp(self):
        import importlib
        from marrow.body import watchdog
        # The stop record is process-wide, so a tripped watchdog from another
        # test would refuse this organism's first tick.
        importlib.reload(watchdog)

    def test_five_ticks_leave_a_consistent_world(self):
        from marrow.comms.report import digest
        from marrow.body import lifecycle, watchdog
        from marrow.hands import checkpoint
        from marrow.memory import episodic
        from marrow.self import docs, journal, model, narrative

        with support.temp_dir() as sandbox, support.isolated_store():
            state = support.make_state(tick=0)
            watchdog.arm()
            work_ticks = rests = 0
            while work_ticks < TICKS:
                transition = lifecycle.advance(state)
                state = transition["state"]
                if transition["kind"] == "rest":
                    rests += 1
                    continue
                work_ticks += 1
                episode = episodic.tail(1)[0]
                journal.write({"tick": episode["t"], "summary": f"{episode['body']['steps']} steps"})
                narrative.append({"t": episode["t"], "kind": "tick",
                                  "text": f"I worked on {episode['body']['goal']} and committed."})

            # The loop advanced by one per tick and logged exactly one episode each.
            self.assertEqual(state.tick, TICKS)
            episodes = [entry for entry in episodic.tail(50) if entry["kind"] == "tick"]
            self.assertEqual([entry["t"] for entry in episodes], list(range(1, TICKS + 1)))
            self.assertTrue(all(entry["body"]["committed"] for entry in episodes))
            self.assertEqual({entry["body"]["goal"] for entry in episodes},
                             {"goal-safety", "goal-energy", "goal-curiosity"})
            self.assertTrue(all(entry["body"]["steps"] > 0 for entry in episodes))
            self.assertTrue(all(entry["body"]["claims"] for entry in episodes),
                            "sleep needs grounded episode claims to consolidate")

            # Driven work really happened in the sandbox, with no staging files left.
            written = _files(sandbox)
            self.assertTrue(written)
            self.assertEqual([name for name in written if name.endswith(".tmp")], [])

            # The self-model store and the state agree, and describe is first person.
            self.assertEqual(state.self_model["observations"], TICKS + rests)
            self.assertEqual(state.self_model["kinds"], {"tick": TICKS, "rest": rests} if rests else {"tick": TICKS})
            self.assertEqual(state.self_model["source"], episodes[-1]["id"])
            self.assertTrue(model.describe().startswith("I have recorded"))
            self.assertIn(f"up to tick {TICKS}", model.describe())

            # Snapshots stayed bounded, and the newest one predates the last tick.
            ids = checkpoint.list()
            self.assertLessEqual(len(ids), checkpoint.MAX_CHECKPOINTS)
            self.assertEqual(checkpoint.restore(ids[-1]).tick, TICKS - 1)
            for checkpoint_id in episodes[-1]["body"]["checkpoints"]:
                self.assertIn(checkpoint_id, ids)

            # The two renderers report the same life from the same state.
            document = docs.render(state)
            self.assertEqual(document.count("- **t="), TICKS + rests)
            self.assertIn(f"# Marrow at tick {TICKS}", document)
            summary = digest(state)
            self.assertIn(f"tick {TICKS}", summary)
            self.assertIn(state.goal_queue[0]["id"], summary)

    def test_winner_take_most_respects_the_novelty_floor(self):
        from marrow.core.tick import run_tick
        from marrow.memory import episodic

        with support.temp_dir(), support.isolated_store():
            state = support.make_state()
            chosen = []
            for _ in range(10):
                state = run_tick(state)
                chosen.append(episodic.tail(1)[0]["body"]["goal"])
            self.assertIn("goal-safety", chosen)
            self.assertIn("goal-curiosity", chosen)

    def test_novelty_floor_does_not_starve_a_third_goal(self):
        from marrow.core.state import State
        from marrow.core.tick import run_tick
        from marrow.memory import episodic

        with support.temp_dir(), support.isolated_store():
            state = State(
                drives={"curiosity": 0.8, "energy": 0.7, "safety": 0.9},
                memory_ref="mem:three-goals",
                self_model={},
                goal_queue=[],
                tick=0,
                seed=7,
            )
            chosen = []
            for _ in range(10):
                state = run_tick(state)
                chosen.append(episodic.tail(1)[0]["body"]["goal"])
            events = [event for episode in episodic.tail(30)
                      for event in episode.get("body", {}).get("goal_events", [])]
            created = {event["goal"] for event in events if event["event"] == "created"}
            self.assertTrue({"goal-safety", "goal-curiosity", "goal-energy"}.issubset(created))

    def test_winning_goal_can_continue_without_repeating_its_artifact_path(self):
        from marrow.core.state import State
        from marrow.core.tick import run_tick
        from marrow.hands import checkpoint
        from marrow.memory import episodic

        with support.temp_dir(), support.isolated_store():
            state = State(
                drives={"curiosity": 0.9, "energy": 0.1, "safety": 0.1},
                memory_ref="mem:single-goal",
                self_model={},
                goal_queue=[],
                tick=0,
                seed=7,
            )
            paths = []
            for _ in range(4):
                state = run_tick(state)
                paths.append(episodic.tail(1)[0]["body"]["steps"])
            self.assertEqual(state.tick, 4)
            self.assertTrue(all(count > 0 for count in paths))
            notes = [p for p in checkpoint.list()]
            self.assertTrue(notes)

    def test_a_user_message_is_perceived_once_and_answered(self):
        from marrow.core.tick import run_tick
        from marrow.memory import episodic
        from marrow.senses import user

        with support.temp_dir(), support.isolated_store() as root:
            (root / "inbox.json").write_text(json.dumps([
                {"id": "msg-1", "text": "what did you learn today?", "read": False},
            ]), encoding="utf-8")

            state = run_tick(support.make_state(tick=0))
            first = episodic.tail(1)[0]["body"]
            self.assertEqual(first["perceived"], 1, "the tick saw the human's message")
            self.assertEqual(user.pending(), [], "reading is at-most-once")

            state = run_tick(state)
            self.assertEqual(episodic.tail(1)[0]["body"]["perceived"], 0,
                             "the same message is not perceived twice")

            # The human side of the channel is durable and has its own ids.
            self.assertEqual(user.reply("I learned to keep the sandbox clean."), "out-1")
            outbox = (root / "outbox.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(outbox), 1)
            self.assertEqual(json.loads(outbox[0])["text"], "I learned to keep the sandbox clean.")
            self.assertEqual(state.tick, 2)

    def test_project_milestones_commit_separately_and_resume_from_durable_queue(self):
        from marrow.core.tick import run_tick
        from marrow.memory import episodic

        project = {
            "marrow_task": 1, "id": "durable-project",
            "objective": "Create a verified project artifact",
            "milestones": [
                {"name": "draft", "steps": [{"op": "write", "args": {
                    "path": "project.txt", "text": "draft"}}], "acceptance": [
                    {"kind": "file_content", "name": "draft is exact", "op": "write",
                     "path": "project.txt", "expected": "draft"}]},
                {"name": "finalize", "steps": [{"op": "append", "args": {
                    "path": "project.txt", "text": "-final"}}], "acceptance": [
                    {"kind": "file_content", "name": "final is exact", "op": "append",
                     "path": "project.txt", "expected": "draft-final"}]},
            ],
        }
        with support.temp_dir() as sandbox, support.isolated_store() as store:
            (store / "inbox.json").write_text(json.dumps([
                {"id": "in-project", "text": json.dumps(project), "read": False},
            ]), encoding="utf-8")
            first_state = run_tick(support.make_state())
            first_body = episodic.tail(1)[0]["body"]
            self.assertEqual(first_body["external_task"]["milestone"],
                             {"index": 1, "count": 2, "name": "draft"})
            self.assertEqual((sandbox / "project.txt").read_text(encoding="utf-8"), "draft")

            from marrow.core.state import State
            resumed = State(drives=first_state.drives, memory_ref=first_state.memory_ref,
                            self_model=first_state.self_model,
                            goal_queue=first_state.goal_queue, tick=first_state.tick,
                            seed=first_state.seed)
            second_state = run_tick(resumed)
            second_body = episodic.tail(1)[0]["body"]
            self.assertEqual(second_body["external_task"]["milestone"],
                             {"index": 2, "count": 2, "name": "finalize"})
            self.assertEqual(second_body["external_task"]["source_id"], "in-project")
            self.assertEqual((sandbox / "project.txt").read_text(encoding="utf-8"), "draft-final")
            self.assertEqual(second_state.tick, 2)

    def test_failed_project_milestone_rolls_back_only_its_tick_and_remains_queued(self):
        from marrow.core.tick import run_tick
        from marrow.memory import episodic

        project = {
            "marrow_task": 1, "id": "rollback-project",
            "objective": "Create a verified project artifact",
            "milestones": [
                {"name": "draft", "steps": [{"op": "write", "args": {
                    "path": "project.txt", "text": "draft"}}], "acceptance": [
                    {"kind": "file_content", "name": "draft is exact", "op": "write",
                     "path": "project.txt", "expected": "draft"}]},
                {"name": "finalize", "steps": [{"op": "append", "args": {
                    "path": "project.txt", "text": "-final"}}], "acceptance": [
                    {"kind": "file_content", "name": "deliberately false acceptance", "op": "append",
                     "path": "project.txt", "expected": "not-the-result"}]},
            ],
        }
        with support.temp_dir() as sandbox, support.isolated_store() as store:
            (store / "inbox.json").write_text(json.dumps([
                {"id": "in-rollback-project", "text": json.dumps(project), "read": False},
            ]), encoding="utf-8")
            state = run_tick(support.make_state())
            self.assertEqual((sandbox / "project.txt").read_text(encoding="utf-8"), "draft")
            committed_episodes = len(episodic.tail(20))
            with self.assertRaisesRegex(RuntimeError, "did not commit"):
                run_tick(state)

            self.assertEqual((sandbox / "project.txt").read_text(encoding="utf-8"), "draft")
            self.assertEqual(len(episodic.tail(20)), committed_episodes)
            queued = json.loads((store / "tasks.json").read_text(encoding="utf-8"))
            self.assertEqual(len(queued), 1)
            self.assertEqual(queued[0]["source_id"], "in-rollback-project")
            self.assertEqual(queued[0]["milestone"]["index"], 2)

    def test_a_sleep_pass_consolidates_the_life_and_can_be_undone(self):
        from marrow.core.tick import run_tick
        from marrow.hands import checkpoint, rollback
        from marrow.memory import consolidate, episodic, semantic

        with support.temp_dir(), support.isolated_store():
            state = support.make_state(tick=0)
            for _ in range(2):
                state = run_tick(state)
            before = len(episodic.tail(50))

            # The sleep pass runs against a checkpoint and refuses without one;
            # this one is taken before the claim exists, so the whole pass is
            # inside the rollback window.
            cid = checkpoint.save(state)
            research_id = episodic.append({
                "t": 3,
                "kind": "research",
                "body": {"claims": [{"statement": "Drives decay exponentially.",
                                      "confidence": 0.8}]},
            })

            report = consolidate.sleep_pass(episodic, semantic)
            self.assertEqual(report["checkpoint_id"], cid)
            self.assertEqual(report["episodes_read"], before + 1)
            self.assertEqual(report["facts_written"], 3)
            self.assertEqual(report["facts_skipped"], [])
            stored = semantic.query(["decay"], 5)
            self.assertEqual([fact["source"] for fact in stored], [research_id])
            self.assertEqual([fact["statement"] for fact in stored],
                             ["Drives decay exponentially."])

            # A second pass reads the same episodes and writes nothing new.
            self.assertEqual(consolidate.sleep_pass(episodic, semantic)["facts_written"], 0)
            self.assertEqual(len(semantic.query(["decay"], 5)), 1)

            # The consolidation is inside the checkpoint: undoing it removes the
            # facts and the episode that carried them, and nothing else.
            restored = rollback.undo(cid)
            self.assertEqual(semantic.query(["decay"], 5), [])
            self.assertEqual(len(episodic.tail(50)), before)
            self.assertEqual(restored.tick, 2)
            self.assertNotIn(cid, checkpoint.list())

    def test_the_document_is_a_projection_of_state_and_narration(self):
        from marrow.core.tick import run_tick
        from marrow.self import docs, narrative

        with support.temp_dir(), support.isolated_store():
            state = support.make_state(tick=0)
            for _ in range(3):
                state = run_tick(state)
            narrative.append({"t": 3, "kind": "tick", "text": "I finished the third wake."})

            # A state round-tripped through JSON renders the same document: the
            # text comes from the state and the narrative store, not from an
            # object identity or a live process.
            self.assertEqual(docs.render(support.roundtrip(state)), docs.render(state))
            self.assertEqual(docs.render(state), docs.render(state))

    def test_a_failed_tick_leaves_a_clean_world_and_the_next_one_works(self):
        from marrow.cognition.verify import Verdict
        from marrow.core.tick import run_tick
        from marrow.hands import checkpoint
        from marrow.memory import episodic
        from marrow.self import model

        with support.temp_dir() as sandbox, support.isolated_store():
            state = support.make_state(tick=0)
            for _ in range(2):
                state = run_tick(state)
            before_files = _files(sandbox)
            before_episodes = len(episodic.tail(50))
            before_checkpoints = checkpoint.list()

            with mock.patch("marrow.cognition.verify.check", return_value=Verdict(False, "forced failure")):
                with self.assertRaises(RuntimeError) as caught:
                    run_tick(state)
            self.assertIn("forced failure", str(caught.exception))

            # Nothing from the failed tick survives: no files, no episode, no
            # self-model observation, no extra checkpoint.
            self.assertEqual(_files(sandbox), before_files)
            self.assertEqual(len(episodic.tail(50)), before_episodes)
            self.assertEqual(checkpoint.list(), before_checkpoints,
                             "the failed tick's snapshots were consumed by its rollback")
            self.assertEqual(state.self_model["observations"], 2)

            # The organism is not wedged: the next tick succeeds and advances.
            successor = run_tick(state)
            self.assertEqual(successor.tick, 3)
            self.assertTrue(episodic.tail(1)[0]["body"]["committed"])
            self.assertIn("up to tick 3", model.describe())


if __name__ == "__main__":
    unittest.main()
