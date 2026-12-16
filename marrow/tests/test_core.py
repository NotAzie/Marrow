"""Contract tests for core/. One TestCase per module; contracts/core/."""

import unittest

from marrow.tests import support


class TestState(unittest.TestCase):
    def test_json_roundtrip_is_exact(self):
        state = support.make_state(goal_queue=[support.make_goal()])
        self.assertEqual(support.state_snapshot(state),
                         support.state_snapshot(support.roundtrip(state)))

    def test_goal_queue_order_survives_roundtrip(self):
        goals = support.make_goals()
        restored = support.roundtrip(support.make_state(goal_queue=goals))
        self.assertEqual([g["id"] for g in restored.goal_queue], [g["id"] for g in goals])

    def test_non_json_field_is_rejected(self):
        from marrow.core.state import State
        with self.assertRaises(ValueError):
            State(drives=support.make_drives(), memory_ref="mem:x",
                  self_model={"bad": object()}, goal_queue=[], tick=0, seed=1)

    def test_negative_tick_is_rejected(self):
        with self.assertRaises(ValueError):
            support.make_state(tick=-1)


class TestDrives(unittest.TestCase):
    def test_resolve_conflict_is_deterministic_and_safety_sensitive(self):
        from marrow.core.drives import resolve_conflict

        report = resolve_conflict(
            {"curiosity": 0.8, "safety": 0.9, "competence": 0.2},
            {"curiosity": 1.0, "safety": 1.5, "competence": 0.5},
        )

        self.assertEqual(report["status"], "resolved")
        self.assertEqual(report["selected"], "safety")
        self.assertEqual([row["drive"] for row in report["ranking"]],
                         ["safety", "curiosity", "competence"])
        self.assertEqual(report["ranking"][0]["deficit"], 0.9)
        self.assertIn("hand-authored", report["limit"])

    def test_revise_changes_only_task_measured_value_weights(self):
        from marrow.core.drives import revise

        weights = {"curiosity": 1.0, "competence": 1.0, "safety": 1.0}
        revised = revise(weights, [
            {"task_measured": True, "task_success": True, "op": "read"},
            {"task_measured": True, "task_success": False, "op": "write"},
            {"task_measured": False, "task_success": True, "op": "delete"},
        ])
        self.assertGreater(revised["curiosity"], weights["curiosity"])
        self.assertGreater(revised["safety"], weights["safety"])
        self.assertEqual(revised["competence"], weights["competence"])
        self.assertEqual(weights, {"curiosity": 1.0, "competence": 1.0, "safety": 1.0})

    def test_affect_is_pure(self):
        from marrow.core.drives import affect
        vec = support.make_drives()
        before = dict(vec)
        self.assertEqual(affect(vec), affect(dict(vec)))
        self.assertEqual(vec, before)

    def test_decay_does_not_mutate_input(self):
        from marrow.core.drives import decay
        vec = support.make_drives()
        before = dict(vec)
        decay(vec, 1.0)
        self.assertEqual(vec, before)

    def test_drive_math_rejects_non_finite_values(self):
        from marrow.core.drives import decay, resolve_conflict, revise, satisfy

        for value in (float("nan"), float("inf"), float("-inf"), 10**1000):
            with self.subTest(value=repr(value)):
                with self.assertRaises(ValueError):
                    decay(support.make_drives(), value)
                with self.assertRaises(ValueError):
                    decay({"curiosity": value}, 0.0)
                with self.assertRaises(ValueError):
                    satisfy(support.make_drives(), "curiosity", value)
                with self.assertRaises(ValueError):
                    revise({"curiosity": value}, [])
                with self.assertRaises(ValueError):
                    resolve_conflict(
                        support.make_drives(),
                        {"curiosity": value},
                    )

    def test_drive_decay_stress_grid_preserves_finite_unit_interval(self):
        import math
        from marrow.core.drives import decay

        for level in (0.0, 1e-12, 0.1, 0.5, 1.0):
            for dt in (0.0, 1e-12, 1.0, 1e6, 1e308):
                with self.subTest(level=level, dt=dt):
                    result = decay({"drive": level}, dt)["drive"]
                    self.assertTrue(math.isfinite(result))
                    self.assertGreaterEqual(result, 0.0)
                    self.assertLessEqual(result, level)
                    self.assertLessEqual(result, 1.0)

    def test_satisfy_rejects_negative_amount_and_accepts_zero(self):
        from marrow.core.drives import satisfy

        vec = support.make_drives()
        with self.assertRaisesRegex(ValueError, "amount"):
            satisfy(vec, "curiosity", -0.1)
        self.assertEqual(satisfy(vec, "curiosity", 0.0), vec)

    def test_satisfy_clamps_to_unit_range(self):
        from marrow.core.drives import satisfy
        out = satisfy(support.make_drives(), "curiosity", 10.0)
        self.assertLessEqual(out["curiosity"], 1.0)
        self.assertGreaterEqual(min(out.values()), 0.0)

    def test_demote_stalled_requires_an_integer_tick_count(self):
        from marrow.core.drives import demote_stalled

        for value in (True, 1.5, float("nan"), float("inf"), -1):
            with self.subTest(value=repr(value)):
                with self.assertRaisesRegex(ValueError, "n must be an int"):
                    demote_stalled([], value)

    def test_demote_stalled_keeps_goal_content(self):
        from marrow.core.drives import demote_stalled
        goals = [support.make_goal("stalled", last_progress=0),
                 support.make_goal("fresh", last_progress=9)]
        out = demote_stalled(goals, n=5)
        self.assertEqual([g["id"] for g in out], ["fresh", "stalled"])
        self.assertEqual({g["id"]: g for g in out}["stalled"], goals[0])

    def test_demote_stalled_rejects_invalid_progress_ticks(self):
        from marrow.core.drives import demote_stalled

        invalid_goals = (
            None,
            {},
            {"last_progress": True},
            {"last_progress": 1.5},
            {"last_progress": -1},
            {"last_progress": None},
        )
        for goal in invalid_goals:
            with self.subTest(goal=goal):
                with self.assertRaisesRegex(ValueError, "last_progress"):
                    demote_stalled([goal], n=1)


class TestRng(unittest.TestCase):
    def test_state_round_trips_through_json_and_continues_the_stream(self):
        import json
        from marrow.core.rng import Rng

        original = Rng(1701)
        for _ in range(23):
            original.pick(range(97))
        state = json.loads(json.dumps(original.export_state()))
        expected = [original.pick(range(97)) for _ in range(20)]

        resumed = Rng(0)
        resumed.load_state(state)

        self.assertEqual(
            [resumed.pick(range(97)) for _ in range(20)],
            expected,
        )

    def test_load_state_rejects_malformed_state(self):
        from marrow.core.rng import Rng

        with self.assertRaisesRegex(ValueError, "invalid RNG state"):
            Rng(1).load_state({"version": 999, "internal": [], "gauss_next": None})

    def test_same_seed_same_sequence(self):
        from marrow.core.rng import Rng
        seq = ["a", "b", "c"]
        for seed in (11, -11, 10**1000):
            with self.subTest(seed_digits=len(str(abs(seed)))):
                a, b = Rng(seed), Rng(seed)
                self.assertEqual([a.choice(seq) for _ in range(20)],
                                 [b.choice(seq) for _ in range(20)])

    def test_seed_requires_a_non_boolean_integer(self):
        from marrow.core.rng import Rng

        for seed in (None, True, False, 1.0, "1", b"1", bytearray(b"1")):
            with self.subTest(seed=repr(seed)):
                with self.assertRaisesRegex(TypeError, "seed must be an int"):
                    Rng(seed)

    def test_integer_seed_reproduces_draws_across_processes(self):
        import subprocess
        import sys
        from pathlib import Path

        code = (
            "from marrow.core.rng import Rng; "
            "rng = Rng(-37); "
            "print([rng.pick(range(97)) for _ in range(20)])"
        )
        command = [sys.executable, "-c", code]
        cwd = Path(__file__).resolve().parents[2]
        first = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=True)
        second = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=True)
        self.assertEqual(first.stdout, second.stdout)

    def test_weighted_never_picks_zero_weight(self):
        from marrow.core.rng import Rng
        rng = Rng(3)
        self.assertEqual({rng.weighted(["a", "b"], [1, 0]) for _ in range(50)}, {"a"})

    def test_weighted_matches_standard_library_for_ordinary_weights(self):
        import random
        from marrow.core.rng import Rng

        items = ["a", "b", "c"]
        weights = [1.0, 3.0, 6.0]
        seed = 1701
        draws = 1000
        actual_rng = Rng(seed)
        reference_rng = random.Random(seed)

        actual = [actual_rng.weighted(items, weights) for _ in range(draws)]
        expected = reference_rng.choices(items, weights=weights, k=draws)

        self.assertEqual(actual, expected)

    def test_weighted_sampling_frequencies_stay_within_six_binomial_sigmas(self):
        import math
        from collections import Counter
        from marrow.core.rng import Rng

        draws = 100_000
        cases = (
            (["a", "b", "c"], [1, 3, 6], [0.1, 0.3, 0.6]),
            (["a", "b"], [1e308, 1e308], [0.5, 0.5]),
        )
        for case_index, (items, weights, probabilities) in enumerate(cases):
            with self.subTest(case=case_index):
                rng = Rng(1701 + case_index)
                counts = Counter(
                    rng.weighted(items, weights) for _ in range(draws)
                )
                for item, probability in zip(items, probabilities):
                    observed = counts[item]
                    expected = draws * probability
                    sigma = math.sqrt(draws * probability * (1.0 - probability))
                    self.assertLessEqual(
                        abs(observed - expected),
                        6 * sigma + 1,
                        f"{item}: observed {observed}, expected {expected}",
                    )

    def test_float_stays_in_half_open_range(self):
        from marrow.core.rng import Rng
        rng = Rng(5)
        self.assertTrue(all(0.0 <= rng.float(0.0, 1.0) < 1.0 for _ in range(100)))

    def test_float_handles_extreme_finite_bounds_and_rejects_invalid_bounds(self):
        import math
        from marrow.core.rng import Rng

        rng = Rng(5)
        for _ in range(100):
            value = rng.float(-1e308, 1e308)
            self.assertTrue(math.isfinite(value))
            self.assertGreaterEqual(value, -1e308)
            self.assertLess(value, 1e308)

        for lo, hi in (
            (float("nan"), 1.0),
            (0.0, float("inf")),
            (-(10**1000), 1.0),
        ):
            with self.subTest(lo=repr(lo), hi=repr(hi)):
                with self.assertRaises(ValueError):
                    rng.float(lo, hi)
        with self.assertRaises(TypeError):
            rng.float(True, 1.0)

    def test_empty_sequence_is_rejected(self):
        from marrow.core.rng import Rng
        with self.assertRaises(ValueError):
            Rng(0).choice([])

    def test_weighted_normalizes_overflowing_finite_weights(self):
        from marrow.core.rng import Rng

        rng = Rng(3)
        self.assertEqual(
            {
                rng.weighted(["a", "b"], [1e308, 1e308])
                for _ in range(100)
            },
            {"a", "b"},
        )
        self.assertEqual(
            {rng.weighted(["a", "b"], [10**1000, 0]) for _ in range(50)},
            {"a"},
        )
        self.assertEqual(
            rng.weighted(["integer", "float"], [10**1000, 1.0]),
            "integer",
        )

    def test_weighted_rejects_nonfinite_and_boolean_weights(self):
        from marrow.core.rng import Rng

        rng = Rng(3)
        invalid_weights = (
            (True,),
            (float("nan"),),
            (float("inf"),),
            (float("-inf"),),
            (-1,),
            (1e308, 1e308, float("nan")),
        )
        for weights in invalid_weights:
            with self.subTest(weights=repr(weights)):
                with self.assertRaises(ValueError):
                    rng.weighted(["item"] * len(weights), weights)


class TestTick(unittest.TestCase):
    def test_inbox_directory_sync_failure_rolls_back_message_consumption(self):
        import errno
        import json
        from unittest import mock
        from marrow.hands import checkpoint
        from marrow import storage
        from marrow.senses import user
        from marrow.core.tick import run_tick

        with support.isolated_store() as root:
            inbox = root / "inbox.json"
            inbox.write_text(json.dumps([
                {"id": "message-1", "text": "hello", "read": False},
            ]), encoding="utf-8")
            with mock.patch.object(
                storage,
                "fsync_directory",
                side_effect=OSError(errno.EIO, "sync failed"),
            ):
                with self.assertRaisesRegex(OSError, "sync failed"):
                    run_tick(support.make_state())

            self.assertFalse(json.loads(inbox.read_text(encoding="utf-8"))[0]["read"])
            self.assertEqual(checkpoint.list(), [])

    def test_legacy_objective_acceptance_mismatch_is_rejected_before_execution(self):
        import json
        import os
        from unittest import mock

        from marrow.core.tick import run_tick
        from marrow.memory import episodic

        legacy = {
            "marrow_task": 1,
            "id": "remove-passwords",
            "objective": "Remove every password from the notes",
            "steps": [{"op": "write", "args": {
                "path": "notes.txt", "text": "Passwords: correcthorse",
            }}],
            "acceptance": [{
                "kind": "file_content", "name": "written bytes",
                "op": "write", "path": "notes.txt", "expected": "Passwords: correcthorse",
            }],
        }
        with support.temp_dir() as root, support.isolated_store(), mock.patch.dict(
            os.environ, {"MARROW_SANDBOX": str(root)}
        ), mock.patch("marrow.core.tick.user.pending", return_value=[
            {"id": "in-legacy", "text": json.dumps(legacy)}
        ]):
            run_tick(support.make_state(seed=29))
            body = episodic.tail(1)[0]["body"]

        self.assertFalse((root / "notes.txt").exists())
        self.assertIsNone(body["external_task"])
        self.assertEqual(body["rejected_tasks"], [{
            "source_id": "in-legacy",
            "reason": "unsupported marrow_task version",
        }])

    def test_external_task_uses_generated_goal_evaluator_and_logs_scope(self):
        import json
        import os
        from unittest import mock

        from marrow.core.tick import run_tick
        from marrow.memory import episodic

        task = {
            "marrow_task": 2,
            "id": "write-accepted-note",
            "goal": {"kind": "file_content", "path": "accepted.txt",
                     "expected": "the requested content"},
            "steps": [{"op": "write", "args": {"path": "accepted.txt", "text": "the requested content"}}],
        }
        with support.temp_dir() as root, support.isolated_store(), mock.patch.dict(
            os.environ, {"MARROW_SANDBOX": str(root)}
        ), mock.patch("marrow.core.tick.user.pending", return_value=[
            {"id": "in-9", "text": json.dumps(task)}
        ]):
            successor = run_tick(support.make_state(seed=29))
            body = episodic.tail(1)[0]["body"]
            self.assertEqual((root / "accepted.txt").read_text(encoding="utf-8"), "the requested content")

        self.assertEqual(successor.tick, 1)
        self.assertEqual(body["external_task"], {
            "id": "write-accepted-note", "source_id": "in-9",
            "goal": {"kind": "file_content", "path": "accepted.txt",
                     "expected": "the requested content"},
            "goal_verified": True,
            "evaluation_authority": "sender_supplied_goal",
        })
        self.assertEqual(successor.self_model["skills"]["write"]["task_attempts"], 0)
        self.assertEqual(successor.self_model["last"]["tick"]["external_task"]["goal_verified"], True)
        self.assertEqual(body["verdict"], "all 1 criteria passed: typed goal exact file content")

    def test_sender_authored_goal_examples_do_not_induce_procedures(self):
        import json
        import os
        from unittest import mock

        from marrow.core.tick import run_tick
        from marrow.tests import support

        def direct_task(task_id, source_id, path, text):
            return {"marrow_task": 2, "id": task_id,
                    "goal": {"kind": "file_content", "path": path, "expected": text},
                    "steps": [{"op": "write", "args": {"path": path, "text": text}}],
                    }, \
                   {"id": source_id}

        examples = [direct_task("note-one", "in-one", "one.txt", "first"),
                    direct_task("note-two", "in-two", "two.txt", "second")]
        with support.temp_dir() as root, support.isolated_store(), mock.patch.dict(
            os.environ, {"MARROW_SANDBOX": str(root)}
        ):
            state = support.make_state(seed=79)
            for (task, source) in examples:
                source["text"] = json.dumps(task)
                with mock.patch("marrow.core.tick.user.pending", return_value=[source]):
                    state = run_tick(state)
            self.assertEqual(state.self_model["procedures"], [])
            self.assertEqual(
                state.self_model["last"]["tick"]["external_task"]["evaluation_authority"],
                "sender_supplied_goal",
            )

    def test_curated_catalog_tasks_verify_and_can_seed_procedures(self):
        import json
        import os
        from unittest import mock

        from marrow.cognition import evaluator_catalog
        from marrow.core.tick import run_tick
        from marrow.memory import episodic
        from marrow.tests import support

        cases = evaluator_catalog.case_ids()
        with support.temp_dir() as root, support.isolated_store(), mock.patch.dict(
            os.environ, {"MARROW_SANDBOX": str(root)}
        ):
            state = support.make_state(seed=97)
            for index, case_id in enumerate(cases, 1):
                case = evaluator_catalog.resolve(case_id)
                goal = case["goal"]
                task = {
                    "marrow_task": 2,
                    "id": f"catalog-task-{index}",
                    "evaluator_case": case_id,
                    "steps": [{"op": "write", "args": {
                        "path": goal["path"], "text": goal["expected"],
                    }}],
                }
                with mock.patch("marrow.core.tick.user.pending", return_value=[
                    {"id": f"in-catalog-{index}", "text": json.dumps(task)}
                ]):
                    state = run_tick(state)

            external_task = episodic.tail(1)[0]["body"]["external_task"]

        self.assertEqual(external_task["evaluation_authority"], "curated_catalog")
        self.assertEqual(external_task["evaluation_catalog"], evaluator_catalog.CATALOG_ID)
        self.assertEqual(external_task["evaluation_case"], cases[-1])
        self.assertTrue(external_task["goal_verified"])
        self.assertEqual(len(state.self_model["procedures"]), 1)

    def test_curated_case_with_wrong_action_result_rolls_back(self):
        import json
        import os
        from unittest import mock

        from marrow.core.tick import run_tick
        from marrow.tests import support

        task = {
            "marrow_task": 2,
            "id": "wrong-curated-output",
            "evaluator_case": "file-content-alpha-v1",
            "steps": [{"op": "write", "args": {
                "path": "evaluator-alpha.txt", "text": "not the catalog value",
            }}],
        }
        with support.temp_dir() as root, support.isolated_store() as data, mock.patch.dict(
            os.environ, {"MARROW_SANDBOX": str(root)}
        ), mock.patch("marrow.core.tick.user.pending", return_value=[
            {"id": "in-wrong-curated-output", "text": json.dumps(task)}
        ]):
            with self.assertRaisesRegex(RuntimeError, "typed goal exact file content"):
                run_tick(support.make_state(seed=101))

            self.assertFalse((root / "evaluator-alpha.txt").exists())
            self.assertFalse((data / "tasks.json").exists())

    def test_curated_cases_reject_tampered_output_for_every_supported_operation(self):
        import json
        import os
        from unittest import mock

        from marrow.cognition import evaluator_catalog
        from marrow.core.tick import run_tick
        from marrow.hands import sandbox
        from marrow.tests import support

        with support.temp_dir() as root, support.isolated_store(), mock.patch.dict(
            os.environ, {"MARROW_SANDBOX": str(root)}
        ):
            state = support.make_state(seed=103)
            for case_index, case_id in enumerate(evaluator_catalog.case_ids()):
                case = evaluator_catalog.resolve(case_id)
                goal = case["goal"]
                for operation in ("write", "append", "compose_file"):
                    target = sandbox.confine(goal["path"])
                    if target.exists():
                        target.unlink()
                    good_task = {
                        "marrow_task": 2,
                        "id": f"valid-{case_index}-{operation}",
                        "evaluator_case": case_id,
                        "steps": [{"op": operation, "args": {
                            "path": goal["path"], "text": goal["expected"],
                        }}],
                    }
                    with mock.patch("marrow.core.tick.user.pending", return_value=[
                        {"id": f"in-valid-{case_index}-{operation}",
                         "text": json.dumps(good_task)}
                    ]):
                        state = run_tick(state)

                    self.assertEqual(target.read_text(encoding="utf-8"), goal["expected"])

                    tampered_task = {
                        **good_task,
                        "id": f"tampered-{case_index}-{operation}",
                        "steps": [{"op": operation, "args": {
                            "path": goal["path"], "text": f"tampered {operation}",
                        }}],
                    }
                    with mock.patch("marrow.core.tick.user.pending", return_value=[
                        {"id": f"in-tampered-{case_index}-{operation}",
                         "text": json.dumps(tampered_task)}
                    ]):
                        with self.assertRaisesRegex(
                            RuntimeError, "typed goal exact file content"
                        ):
                            run_tick(state)

                    self.assertEqual(target.read_text(encoding="utf-8"), goal["expected"])

    def test_typed_goal_mismatch_rolls_back_artifact_and_queue(self):
        import json
        import os
        from unittest import mock

        from marrow.core.tick import run_tick
        from marrow.tests import support

        task = {
            "marrow_task": 2, "id": "rejected-note",
            "goal": {"kind": "file_content", "path": "rejected.txt", "expected": "different"},
            "steps": [{"op": "write", "args": {"path": "rejected.txt", "text": "actual"}}],
        }
        with support.temp_dir() as root, support.isolated_store() as data, mock.patch.dict(
            os.environ, {"MARROW_SANDBOX": str(root)}
        ), mock.patch("marrow.core.tick.user.pending", return_value=[
            {"id": "in-10", "text": json.dumps(task)}
        ]):
            with self.assertRaisesRegex(RuntimeError, "typed goal exact file content"):
                run_tick(support.make_state(seed=31))
            self.assertFalse((root / "rejected.txt").exists())
            self.assertFalse((data / "tasks.json").exists())

    def test_tick_does_not_mark_a_planned_rest_as_energy_recovery(self):
        from marrow.core.tick import run_tick

        state = support.make_state(seed=41)
        state.drives["energy"] = 1.0
        with support.temp_dir(), support.isolated_store():
            successor = run_tick(state)
        self.assertGreater(successor.drives["energy"], 0.75)

    def test_each_step_logs_its_seeded_memory_subject(self):
        from marrow.core.tick import run_tick
        from marrow.memory import episodic

        with support.temp_dir(), support.isolated_store():
            state = run_tick(support.make_state(seed=37))
            self.assertEqual(state.self_model["source"], "ep-1")
            successor = run_tick(state)
            outcomes = episodic.tail(1)[0]["body"]["outcomes"]
            self.assertTrue(outcomes)
            self.assertTrue(all(item.get("context") == "ep-1" for item in outcomes))
            self.assertEqual(successor.tick, 2)

    def test_goal_lifecycle_records_creation_completion_and_abandonment(self):
        from marrow.core.tick import _goal_lifecycle
        from marrow.core.state import State
        state = State(drives={"curiosity": 0.8}, memory_ref="mem:goal-life",
                      self_model={}, goal_queue=[], tick=0, seed=1)
        candidate = {"id": "goal-curiosity", "progress": 0.0}
        ledger, events = _goal_lifecycle(state, [candidate], "goal-curiosity", {"curiosity": 0.8}, None, 1)
        self.assertEqual(events, [{"goal": "goal-curiosity", "event": "created"}])
        state.self_model["goal_ledger"] = ledger
        state.self_model["goal_ledger"]["goals"]["goal-curiosity"]["stalled"] = 19
        ledger, events = _goal_lifecycle(state, [candidate], "goal-curiosity", {"curiosity": 0.8}, {"ok": True}, 2)
        self.assertEqual(events, [{"goal": "goal-curiosity", "event": "abandoned"}])
        state.self_model["goal_ledger"] = ledger
        state.self_model["goal_ledger"]["goals"]["goal-energy"] = {"status": "active", "stalled": 0, "attempts": 0}
        ledger, events = _goal_lifecycle(state, [], None, {"curiosity": 0.8, "energy": 0.1}, None, 3)
        self.assertEqual(events, [{"goal": "goal-energy", "event": "completed"}])

    def test_goal_progress_uses_success_rate_change_across_attempts(self):
        from marrow.core.tick import _goal_lifecycle
        from marrow.core.state import State
        candidate = {"id": "goal-curiosity", "progress": 0.0}
        state = State(drives={"curiosity": 0.8}, memory_ref="mem:measured-progress",
                      self_model={}, goal_queue=[], tick=0, seed=1)
        success = {"op": "read", "ok": True, "predicted": "file read", "observed": "file read",
                   "task_measured": True, "task_verified": True, "task_success": True}
        ledger, events = _goal_lifecycle(state, [candidate], "goal-curiosity", {"curiosity": 0.8}, success, 1)
        self.assertEqual(ledger["goals"]["goal-curiosity"]["learning_progress_peak"], 1.0)
        self.assertEqual(events[-1], {"goal": "goal-curiosity", "event": "progress", "progress": 1.0})
        state.self_model["goal_ledger"] = ledger
        state.self_model["skills"] = {
            "read": {"attempts": 1, "correct": 1, "task_attempts": 1, "task_successes": 1}
        }
        ledger, _ = _goal_lifecycle(state, [candidate], "goal-curiosity", {"curiosity": 0.8}, success, 2)
        self.assertEqual(ledger["goals"]["goal-curiosity"]["stalled"], 1)

    def test_goal_lifecycle_ignores_invalid_persisted_progress_peak(self):
        from marrow.core.tick import _goal_lifecycle
        from marrow.core.state import State

        state = State(
            drives={"curiosity": 0.8},
            memory_ref="mem:invalid-progress-peak",
            self_model={
                "goal_ledger": {
                    "goals": {
                        "goal-curiosity": {
                            "status": "active",
                            "learning_progress_peak": 10**1000,
                            "attempts": 0,
                            "stalled": 0,
                        }
                    }
                }
            },
            goal_queue=[],
            tick=0,
            seed=1,
        )
        ledger, _ = _goal_lifecycle(
            state,
            [{"id": "goal-curiosity", "progress": 0.25}],
            None,
            {"curiosity": 0.8},
            None,
            1,
        )
        self.assertEqual(
            ledger["goals"]["goal-curiosity"]["learning_progress_peak"], 0.25
        )

    def test_delete_goal_progress_uses_delete_not_its_preparation_write(self):
        from unittest import mock
        from marrow.core.tick import run_tick
        from marrow.memory import episodic
        from marrow.tests.support import make_state
        with support.temp_dir(), support.isolated_store():
            state = make_state()
            with mock.patch("marrow.cognition.goals._least_attempted_action", return_value="delete"):
                successor = run_tick(state)
            goal = episodic.tail(1)[0]["body"]["goal"]
            progress = successor.self_model["goal_ledger"]["goals"][goal]["learning_progress_peak"]
            self.assertEqual(episodic.tail(1)[0]["body"]["outcomes"][-1]["op"], "delete")
            self.assertEqual(progress, 1.0)

    def test_split_file_action_is_checked_against_pre_action_source_bytes(self):
        from unittest import mock
        from marrow.core.tick import run_tick
        from marrow.memory import episodic

        with support.temp_dir(), support.isolated_store():
            with mock.patch("marrow.cognition.goals._least_attempted_action", return_value="split_file"):
                run_tick(support.make_state(seed=31))
            verdict = episodic.tail(1)[0]["body"]["verdict"]
        self.assertIn("split preserves ordered source lines", verdict)

    def test_split_file_verification_failure_rolls_back_the_tick(self):
        from pathlib import Path
        from unittest import mock
        from marrow.core.tick import run_tick
        from marrow.hands import exec as hands_exec

        with support.temp_dir() as root, support.isolated_store():
            original = hands_exec.run

            def corrupt_after_split(step, state):
                result = original(step, state)
                if step["op"] == "split_file" and result["ok"]:
                    Path(result["observed"]["files"][0]).write_text("tampered", encoding="utf-8")
                return result

            with mock.patch("marrow.cognition.goals._least_attempted_action", return_value="split_file"), \
                 mock.patch("marrow.core.tick.hands_exec.run", side_effect=corrupt_after_split):
                with self.assertRaisesRegex(RuntimeError, "split preserves ordered source lines"):
                    run_tick(support.make_state(seed=31))
            self.assertEqual(list(root.iterdir()), [], "failed split verification must roll back all tick files")

    def test_run_test_action_is_checked_against_its_declared_filesystem_checks(self):
        from unittest import mock
        from marrow.core.tick import run_tick
        from marrow.memory import episodic

        with support.temp_dir(), support.isolated_store():
            with mock.patch("marrow.cognition.goals._least_attempted_action", return_value="run_test"):
                run_tick(support.make_state(seed=23))
            verdict = episodic.tail(1)[0]["body"]["verdict"]
        self.assertIn("run_test checks match actual files", verdict)

    def test_task_success_ledger_marks_only_criterion_backed_final_action(self):
        from unittest import mock
        from marrow.core.tick import run_tick
        from marrow.memory import episodic

        with support.temp_dir(), support.isolated_store():
            with mock.patch("marrow.cognition.goals._least_attempted_action", return_value="run_test"):
                run_tick(support.make_state(seed=79))
            outcomes = episodic.tail(1)[0]["body"]["outcomes"]
        self.assertFalse(outcomes[1]["task_measured"])
        self.assertTrue(outcomes[-1]["task_measured"])
        self.assertTrue(outcomes[-1]["task_verified"])
        self.assertTrue(outcomes[-1]["task_success"])

    def test_verifier_receives_no_plan_steps_or_aliased_run_test_checks(self):
        from unittest import mock
        from marrow.core.tick import run_tick
        from marrow.cognition import plan, verify

        expanded = {}
        original_expand = plan.expand
        original_check = verify.check

        def capture_expand(*args, **kwargs):
            steps = original_expand(*args, **kwargs)
            expanded["checks"] = steps[-1]["args"]["checks"]
            return steps

        def inspect_check(artifact, criteria):
            self.assertNotIn("steps", artifact)
            criterion = next(item for item in criteria if item["kind"] == "filesystem_checks")
            self.assertIsNot(criterion["checks"], expanded["checks"])
            return original_check(artifact, criteria)

        with support.temp_dir(), support.isolated_store():
            with mock.patch("marrow.cognition.goals._least_attempted_action", return_value="run_test"), \
                 mock.patch("marrow.cognition.plan.expand", side_effect=capture_expand), \
                 mock.patch("marrow.cognition.verify.check", side_effect=inspect_check):
                run_tick(support.make_state(seed=23))

    def test_changed_write_output_after_execution_rolls_back_tick(self):
        from unittest import mock
        from marrow.core.tick import run_tick
        from marrow.hands import exec as hands_exec
        from marrow.hands import sandbox

        with support.temp_dir() as root, support.isolated_store():
            original = hands_exec.run

            def corrupt_after_write(step, state):
                result = original(step, state)
                if step["op"] == "write" and result["ok"] and step["args"]["path"].startswith("workbench/"):
                    sandbox.confine(step["args"]["path"]).write_text("tampered", encoding="utf-8")
                return result

            with mock.patch("marrow.cognition.goals._least_attempted_action", return_value="write"), \
                 mock.patch("marrow.core.tick.hands_exec.run", side_effect=corrupt_after_write):
                with self.assertRaisesRegex(RuntimeError, "write content matches actual sandbox bytes"):
                    run_tick(support.make_state(seed=43))
            self.assertEqual(list(root.iterdir()), [], "failed write verification must roll back the tick")

    def test_changed_append_output_after_execution_rolls_back_tick(self):
        from unittest import mock
        from marrow.core.tick import run_tick
        from marrow.hands import exec as hands_exec
        from marrow.hands import sandbox

        with support.temp_dir() as root, support.isolated_store():
            original = hands_exec.run

            def corrupt_after_append(step, state):
                result = original(step, state)
                if step["op"] == "append" and result["ok"]:
                    sandbox.confine(step["args"]["path"]).write_text("tampered", encoding="utf-8")
                return result

            with mock.patch("marrow.cognition.goals._least_attempted_action", return_value="append"), \
                 mock.patch("marrow.core.tick.hands_exec.run", side_effect=corrupt_after_append):
                with self.assertRaisesRegex(RuntimeError, "append content matches actual sandbox bytes"):
                    run_tick(support.make_state(seed=47))
            self.assertEqual(list(root.iterdir()), [], "failed append verification must roll back the tick")

    def test_deleted_path_recreated_before_verification_rolls_back_tick(self):
        from unittest import mock
        from marrow.core.tick import run_tick
        from marrow.hands import exec as hands_exec
        from marrow.hands import sandbox

        with support.temp_dir() as root, support.isolated_store():
            original = hands_exec.run

            def recreate_after_delete(step, state):
                result = original(step, state)
                if step["op"] == "delete" and result["ok"]:
                    sandbox.confine(step["args"]["path"]).write_text("residual", encoding="utf-8")
                return result

            with mock.patch("marrow.cognition.goals._least_attempted_action", return_value="delete"), \
                 mock.patch("marrow.core.tick.hands_exec.run", side_effect=recreate_after_delete):
                with self.assertRaisesRegex(RuntimeError, "delete outcome matches actual sandbox state"):
                    run_tick(support.make_state(seed=53))
            self.assertEqual(list(root.iterdir()), [], "failed delete verification must roll back the tick")

    def test_moved_file_corrupted_before_verification_rolls_back_tick(self):
        from unittest import mock
        from marrow.core.tick import run_tick
        from marrow.hands import exec as hands_exec
        from marrow.hands import sandbox

        with support.temp_dir() as root, support.isolated_store():
            original = hands_exec.run

            def corrupt_after_move(step, state):
                result = original(step, state)
                if step["op"] == "move" and result["ok"]:
                    sandbox.confine(step["args"]["destination"]).write_bytes(b"corrupted")
                return result

            with mock.patch("marrow.cognition.goals._least_attempted_action", return_value="move"), \
                 mock.patch("marrow.core.tick.hands_exec.run", side_effect=corrupt_after_move):
                with self.assertRaisesRegex(RuntimeError, "move outcome matches actual sandbox state"):
                    run_tick(support.make_state(seed=59))
            self.assertEqual(list(root.iterdir()), [], "failed move verification must roll back the tick")

    def test_created_directory_removed_before_verification_rolls_back_tick(self):
        import shutil
        from unittest import mock
        from marrow.core.tick import run_tick
        from marrow.hands import exec as hands_exec
        from marrow.hands import sandbox

        with support.temp_dir() as root, support.isolated_store():
            original = hands_exec.run
            calls = {"count": 0, "directory": None}

            def remove_after_mkdir(step, state):
                result = original(step, state)
                calls["count"] += 1
                if step["op"] == "mkdir" and result["ok"]:
                    calls["directory"] = step["args"]["path"]
                if calls["count"] == 4 and calls["directory"]:
                    shutil.rmtree(sandbox.confine(calls["directory"]))
                return result

            with mock.patch("marrow.core.tick.hands_exec.run", side_effect=remove_after_mkdir):
                with self.assertRaisesRegex(RuntimeError, "mkdir outcome matches actual sandbox state"):
                    run_tick(support.make_state(seed=61))
            self.assertEqual(list(root.iterdir()), [], "failed mkdir verification must roll back the tick")

    def test_grep_result_stale_after_execution_rolls_back_tick(self):
        from unittest import mock
        from marrow.core.tick import run_tick
        from marrow.hands import exec as hands_exec
        from marrow.hands import sandbox

        with support.temp_dir() as root, support.isolated_store():
            original = hands_exec.run

            def corrupt_after_grep(step, state):
                result = original(step, state)
                if step["op"] == "grep" and result["ok"]:
                    sandbox.confine(step["args"]["path"]).write_text("changed\n", encoding="utf-8")
                return result

            with mock.patch("marrow.cognition.goals._least_attempted_action", return_value="grep"), \
                 mock.patch("marrow.core.tick.hands_exec.run", side_effect=corrupt_after_grep):
                with self.assertRaisesRegex(RuntimeError, "grep observation matches current sandbox"):
                    run_tick(support.make_state(seed=67))
            self.assertEqual(list(root.iterdir()), [], "stale observation must roll back the tick")

    def test_extracted_claim_loses_source_grounding_and_rolls_back_tick(self):
        from unittest import mock
        from marrow.core.tick import run_tick
        from marrow.hands import exec as hands_exec
        from marrow.hands import sandbox

        with support.temp_dir() as root, support.isolated_store():
            original = hands_exec.run

            def change_source_after_extraction(step, state):
                result = original(step, state)
                if step["op"] == "extract_claims" and result["ok"]:
                    sandbox.confine(step["args"]["path"]).write_text(
                        "A different claim replaces the source.", encoding="utf-8"
                    )
                return result

            with mock.patch("marrow.cognition.goals._least_attempted_action", return_value="extract_claims"), \
                 mock.patch("marrow.core.tick.hands_exec.run", side_effect=change_source_after_extraction):
                with self.assertRaisesRegex(RuntimeError, "extracted claims remain grounded in source"):
                    run_tick(support.make_state(seed=71))
            self.assertEqual(list(root.iterdir()), [], "source grounding failure must roll back the tick")

    def test_run_test_verification_detects_changed_files_and_rolls_back_tick(self):
        from pathlib import Path
        from unittest import mock
        from marrow.core.tick import run_tick
        from marrow.hands import exec as hands_exec

        with support.temp_dir() as root, support.isolated_store():
            original = hands_exec.run

            def corrupt_after_test(step, state):
                result = original(step, state)
                if step["op"] == "run_test" and result["ok"]:
                    from marrow.hands import sandbox
                    sandbox.confine(step["args"]["checks"][0]["path"]).write_text(
                        "changed", encoding="utf-8"
                    )
                return result

            with mock.patch("marrow.cognition.goals._least_attempted_action", return_value="run_test"), \
                 mock.patch("marrow.core.tick.hands_exec.run", side_effect=corrupt_after_test):
                with self.assertRaisesRegex(RuntimeError, "run_test checks match actual files"):
                    run_tick(support.make_state(seed=23))
            self.assertEqual(list(root.iterdir()), [], "failed test verification must roll back the tick")

    def test_goal_creation_events_are_durable_and_counted(self):
        from marrow.core.tick import run_tick
        from marrow.memory import episodic
        with support.temp_dir(), support.isolated_store():
            state = run_tick(support.make_state(seed=74129))
            body = episodic.tail(1)[0]["body"]
            self.assertTrue(any(event["event"] == "created" for event in body["goal_events"]))
            counts = state.self_model["goal_ledger"]["counts"]
            self.assertGreaterEqual(counts["created"], 1)

    def test_recent_verified_prediction_mismatch_spike_raises_research_drive(self):
        from marrow.core.tick import _appraise
        from marrow.tests.support import make_state
        state = make_state(tick=12)
        state.self_model["prediction_error_ticks"] = [9, 11]
        levels = _appraise(state)
        self.assertEqual(levels["research"], 1.0)
        clean = make_state(tick=12)
        self.assertNotIn("research", _appraise(clean))

    def test_accelerated_homeostasis_preserves_unmet_safety_and_scales_time(self):
        from unittest import mock
        import math
        from marrow.core.tick import _appraise
        from marrow.tests.support import make_state
        state = make_state()
        with mock.patch.dict("os.environ", {"MARROW_DT_MULTIPLIER": "60"}):
            levels = _appraise(state)
        self.assertEqual(levels["safety"], 0.55)
        self.assertAlmostEqual(
            levels["curiosity"],
            1.0 - (1.0 - state.drives["curiosity"]) * math.exp(-0.1 * 60),
        )

    def test_curiosity_homeostasis_matches_exact_dynamics_and_is_partition_invariant(self):
        import math
        import os
        import sys
        from unittest import mock
        from marrow.core.state import State
        from marrow.core.tick import _appraise

        def make_state(curiosity, progress):
            return State(
                drives={"curiosity": curiosity, "safety": 0.2},
                memory_ref="mem:homeostasis-dynamics",
                self_model={
                    "skills": {
                        "write": {
                            "task_attempts": 2,
                            "learning_progress": progress,
                        }
                    }
                },
                goal_queue=[],
                tick=0,
                seed=1,
            )

        for progress in (0.0, 0.5, 1.0):
            target = 1.0 - progress
            for elapsed in (1.0, 60.0, sys.float_info.max):
                with self.subTest(progress=progress, elapsed=elapsed):
                    with mock.patch.dict(
                        os.environ,
                        {"MARROW_DT_MULTIPLIER": str(elapsed)},
                    ):
                        one_step = _appraise(make_state(0.6, progress))
                    expected = target + (0.6 - target) * math.exp(-0.1 * elapsed)
                    self.assertAlmostEqual(one_step["curiosity"], expected)
                    self.assertEqual(one_step["safety"], 0.55)

            with self.subTest(progress=progress, elapsed=60.0, partitions=60):
                partitioned = make_state(0.6, progress)
                with mock.patch.dict(os.environ, {"MARROW_DT_MULTIPLIER": "1"}):
                    for _ in range(60):
                        partitioned = State(
                            drives=_appraise(partitioned),
                            memory_ref=partitioned.memory_ref,
                            self_model=partitioned.self_model,
                            goal_queue=partitioned.goal_queue,
                            tick=partitioned.tick,
                            seed=partitioned.seed,
                        )
            with mock.patch.dict(os.environ, {"MARROW_DT_MULTIPLIER": "60"}):
                one_step = _appraise(make_state(0.6, progress))
                self.assertAlmostEqual(
                    partitioned.drives["curiosity"],
                    one_step["curiosity"],
                    places=12,
                )

    def test_low_budget_tick_uses_a_read_only_optional_action(self):
        from unittest import mock
        import os
        from marrow.body import budget, watchdog
        from marrow.core.tick import run_tick
        from marrow.memory import episodic
        with support.temp_dir(), support.isolated_store(), mock.patch.dict(os.environ, {"MARROW_BUDGET": "3"}):
            successor = run_tick(support.make_state(seed=19))
            body = episodic.tail(1)[0]["body"]
            self.assertEqual(body["outcomes"][-1]["op"], "read")
            self.assertEqual(budget.remaining(), 1)
            self.assertIsNone(watchdog._stop)
            self.assertEqual(successor.tick, 1)

    def test_tick_checkpoint_exists_before_perception_can_consume_inbox(self):
        from unittest import mock
        from marrow.core.tick import run_tick
        from marrow.hands import checkpoint
        with support.temp_dir(), support.isolated_store():
            seen = []
            def perceive():
                seen.extend(checkpoint.list())
                return []
            with mock.patch("marrow.core.tick.user.pending", side_effect=perceive):
                run_tick(support.make_state())
            self.assertTrue(seen, "perception must run inside a pre-existing checkpoint")

    def setUp(self):
        import importlib
        from marrow.body import watchdog
        importlib.reload(watchdog)  # a fresh, unstopped watchdog per test

    def test_tick_advances_by_exactly_one(self):
        from marrow.core.tick import run_tick
        with support.temp_dir(), support.isolated_store():
            self.assertEqual(run_tick(support.make_state(tick=4)).tick, 5)

    def test_stalled_goal_is_demoted_behind_a_fresh_candidate(self):
        from marrow.core.state import State
        from marrow.core import tick
        from marrow.cognition.goals import generate

        stale = support.make_goal(
            "goal-curiosity", progress=0.9, reversibility=1.0, cost=1.0,
            last_progress=0,
        )
        state = State(
            drives={"safety": 0.8}, memory_ref="mem:stalled-goal",
            self_model={}, goal_queue=[stale], tick=10, seed=7,
        )
        queue = tick._queue(state, generate(state))
        self.assertEqual(queue[0]["id"], "goal-safety")

    def test_all_stalled_goals_keep_score_order_until_novelty_is_due(self):
        from marrow.core.state import State
        from marrow.core import tick

        first = support.make_goal("goal-first", last_progress=0)
        second = support.make_goal("goal-second", last_progress=0)
        state = State(
            drives={"first": 0.8, "second": 0.8}, memory_ref="mem:all-stalled",
            self_model={"goal_last_selected": {"goal-first": 9, "goal-second": 10}},
            goal_queue=[first, second], tick=10, seed=7,
        )
        queue = tick._queue(state, [])
        self.assertEqual(queue[0]["id"], "goal-first")

    def test_goal_free_tick_checkpoints_its_memory_commit(self):
        from marrow.core.state import State
        from marrow.core.tick import run_tick
        from marrow.hands import checkpoint
        from marrow.memory import episodic

        with support.temp_dir(), support.isolated_store():
            state = State(
                drives={"curiosity": 0.1, "energy": 0.1},
                memory_ref="mem:calm",
                self_model={},
                goal_queue=[],
                tick=0,
                seed=7,
            )
            run_tick(state)
            body = episodic.tail(1)[0]["body"]
            self.assertEqual(body["steps"], 0)
            self.assertEqual(len(body["checkpoints"]), 1)
            self.assertEqual(checkpoint.restore(body["checkpoints"][0]).tick, 0)

    def test_curiosity_restlessness_tracks_verified_task_learning_progress(self):
        from marrow.core.state import State
        from marrow.core.tick import run_tick
        from marrow.memory import episodic

        def make_learning_state(progress):
            return State(
                drives={"curiosity": 0.45, "energy": 0.1},
                memory_ref="mem:learning-progress",
                self_model={"skills": {"write": {"task_attempts": 2, "learning_progress": progress}}},
                goal_queue=[],
                tick=0,
                seed=14,
            )

        with support.temp_dir(), support.isolated_store():
            stalled = run_tick(make_learning_state(0.0))
            self.assertEqual(episodic.tail(1)[0]["body"]["goal"], "goal-curiosity")
            self.assertGreater(stalled.drives["curiosity"], 0.5)

        with support.temp_dir(), support.isolated_store():
            progressing = run_tick(make_learning_state(1.0))
            self.assertIsNone(episodic.tail(1)[0]["body"]["goal"])
            self.assertLess(progressing.drives["curiosity"], 0.5)

    def test_adaptive_values_change_conflict_not_appraised_drive_state(self):
        from marrow.core import drives
        from marrow.core.state import State
        from marrow.core.tick import _appraise

        levels = {"curiosity": 0.4, "safety": 0.3}

        def state(weights):
            return State(
                drives=levels,
                memory_ref="mem:separate-values",
                self_model={"adaptive_values": weights},
                goal_queue=[],
                tick=0,
                seed=1,
            )

        neutral = {"curiosity": 1.0, "safety": 1.0}
        safety_weighted = {"curiosity": 1.0, "safety": 1.5}
        self.assertEqual(_appraise(state(neutral)), _appraise(state(safety_weighted)))
        self.assertEqual(
            drives.resolve_conflict(levels, neutral)["selected"],
            "curiosity",
        )
        self.assertEqual(
            drives.resolve_conflict(levels, safety_weighted)["selected"],
            "safety",
        )

    def test_appraise_ignores_learning_progress_outside_its_mathematical_range(self):
        from marrow.core.state import State
        from marrow.core.tick import _appraise

        def make_state(progress):
            return State(
                drives={"curiosity": 0.45, "energy": 0.1},
                memory_ref="mem:bounded-learning-progress",
                self_model={
                    "skills": {
                        "write": {
                            "task_attempts": 2,
                            "learning_progress": progress,
                        }
                    }
                },
                goal_queue=[],
                tick=0,
                seed=14,
            )

        expected = _appraise(make_state(0.0))
        for progress in (10**1000, -(10**1000), 2.0, -2.0):
            with self.subTest(progress=repr(progress)):
                self.assertEqual(_appraise(make_state(progress)), expected)

    def test_first_verified_task_attempt_does_not_count_as_a_learning_rate(self):
        from marrow.core.state import State
        from marrow.core.tick import _appraise

        def state(skills):
            return State(drives={"curiosity": 0.45}, memory_ref="mem:first-attempt",
                         self_model={"skills": skills}, goal_queue=[], tick=0, seed=3)

        no_attempt = _appraise(state({}))
        first_attempt = _appraise(state({
            "write": {"task_attempts": 1, "learning_progress": 1.0}
        }))
        repeated_attempts = _appraise(state({
            "write": {"task_attempts": 2, "learning_progress": 1.0}
        }))
        self.assertEqual(first_attempt["curiosity"], no_attempt["curiosity"])
        self.assertLess(repeated_attempts["curiosity"], first_attempt["curiosity"])

    def test_tick_episode_records_predicted_and_observed_skill_outcomes(self):
        from marrow.core.tick import run_tick
        from marrow.memory import episodic

        with support.temp_dir(), support.isolated_store():
            run_tick(support.make_state())
            body = episodic.tail(1)[0]["body"]
            self.assertEqual(len(body["outcomes"]), 4)
            self.assertTrue(all(
                outcome["ok"]
                and outcome["predicted"] == outcome["observed"]
                for outcome in body["outcomes"]
            ))

    def test_tripped_watchdog_blocks_the_next_tick(self):
        from marrow.body import watchdog
        from marrow.core.tick import run_tick
        watchdog.arm()
        watchdog.trip("budget")
        with support.temp_dir(), support.isolated_store():
            with self.assertRaises(RuntimeError):
                run_tick(support.make_state())

    def test_tick_leaves_the_input_state_alone_and_logs_one_episode(self):
        from marrow.core.tick import run_tick
        from marrow.memory import episodic
        with support.temp_dir(), support.isolated_store():
            state = support.make_state(tick=2)
            before = support.state_snapshot(state)
            successor = run_tick(state)
            self.assertEqual(support.state_snapshot(state), before)
            self.assertIsNot(successor, state)
            body = [entry for entry in episodic.tail(10) if entry["kind"] == "tick"]
            self.assertEqual([entry["t"] for entry in body], [3])
            self.assertTrue(body[0]["body"]["committed"])
            self.assertEqual(body[0]["body"]["steps"], 4)
            self.assertTrue(successor.goal_queue)
            self.assertEqual(body[0]["body"]["goal"], successor.goal_queue[0]["id"])

    def test_same_seed_and_state_give_an_identical_tick(self):
        from marrow.core.tick import run_tick
        from marrow.memory import episodic
        state = support.make_state(tick=3)
        with support.temp_dir(), support.isolated_store():
            first = run_tick(state)
            first_episode = episodic.tail(1)[0]
        with support.temp_dir(), support.isolated_store():
            second = run_tick(state)
            second_episode = episodic.tail(1)[0]
        # Same state in, same state out, and the same log entry: nothing in the
        # tick depends on wall-clock time, identity or a fresh random draw.
        self.assertEqual(support.state_snapshot(first), support.state_snapshot(second))
        self.assertEqual(first_episode, second_episode)

    def test_the_successor_mirrors_the_self_model_store(self):
        import json
        from marrow.core.tick import run_tick
        with support.temp_dir(), support.isolated_store() as root:
            state = support.make_state(tick=0)
            successor = run_tick(state)
            stored = json.loads((root / "self_model.json").read_text(encoding="utf-8"))
            self.assertEqual(successor.self_model, stored)
            self.assertEqual(successor.self_model["observations"], 1)
            self.assertEqual(successor.self_model["kinds"], {"tick": 1})
            self.assertEqual(successor.self_model["last_kind"], "tick")
            self.assertEqual(successor.self_model["updated"], 1)
            self.assertEqual(successor.self_model["source"], "ep-1")
            # The input state still carries what it arrived with.
            self.assertEqual(state.self_model, {"note": "fixture"})

    def test_a_failed_tick_leaves_the_self_model_alone(self):
        import json
        from unittest import mock
        from marrow.cognition.verify import Verdict
        from marrow.core.tick import run_tick
        with support.temp_dir(), support.isolated_store() as root:
            with mock.patch("marrow.cognition.verify.check", return_value=Verdict(False, "forced")):
                with self.assertRaises(RuntimeError):
                    run_tick(support.make_state())
            self.assertFalse((root / "self_model.json").exists())

    def test_failed_verification_rolls_back_and_raises(self):
        from unittest import mock
        from marrow.cognition.verify import Verdict
        from marrow.core.tick import run_tick
        with support.temp_dir() as root, support.isolated_store():
            with mock.patch("marrow.cognition.verify.check", return_value=Verdict(False, "forced failure")):
                with self.assertRaises(RuntimeError) as caught:
                    run_tick(support.make_state())
            self.assertIn("forced failure", str(caught.exception))
            self.assertEqual(list(root.iterdir()), [], "rollback must remove what the tick wrote")

    def test_timeout_trips_the_watchdog(self):
        from unittest import mock
        from marrow.body import watchdog
        from marrow.core.tick import run_tick
        with support.temp_dir(), support.isolated_store():
            with mock.patch("marrow.core.tick.TICK_TIMEOUT_SECONDS", 0.0):
                with self.assertRaises(RuntimeError):
                    run_tick(support.make_state())
            self.assertEqual(watchdog._stop["reason"], "tick_timeout")
            with self.assertRaises(RuntimeError):
                run_tick(support.make_state())
        watchdog.arm()  # clear the stop for any later test


class TestClock(unittest.TestCase):
    def test_now_never_moves_backwards(self):
        from marrow.core.clock import now
        first, second = now(), now()
        self.assertLessEqual(first, second)

    def test_elapsed_is_never_negative(self):
        from marrow.core.clock import elapsed, now
        started = now()
        self.assertGreaterEqual(elapsed(started), 0.0)

    def test_elapsed_rejects_non_finite_and_unrepresentable_timestamps(self):
        from marrow.core.clock import elapsed
        for value in (float("nan"), float("inf"), float("-inf"), 10**1000):
            with self.subTest(value=repr(value)):
                with self.assertRaises(ValueError):
                    elapsed(value)


if __name__ == "__main__":
    unittest.main()
