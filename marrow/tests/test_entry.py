"""Contract tests for the entry point: config.py and main.py."""

import json
import unittest

from marrow.tests import support


class TestConfig(unittest.TestCase):
    def test_defaults_are_used_when_the_environment_is_empty(self):
        from marrow import config
        resolved = config.settings({})
        self.assertEqual(resolved["seed"], config.DEFAULT_SEED)
        self.assertEqual(resolved["ticks"], config.DEFAULT_TICKS)
        self.assertTrue(resolved["data_root"].endswith("data"))
        self.assertTrue(resolved["sandbox_root"].endswith("workspace"))

    def test_overrides_are_read_from_the_environment(self):
        from marrow import config
        resolved = config.settings({"MARROW_DATA": "/tmp/d", "MARROW_SANDBOX": "/tmp/s",
                                    "MARROW_SEED": "11", "MARROW_TICKS": "3"})
        self.assertEqual(resolved, {"data_root": "/tmp/d", "sandbox_root": "/tmp/s",
                                    "seed": 11, "ticks": 3})

    def test_bad_values_are_refused_by_name(self):
        from marrow import config
        for env in ({"MARROW_SEED": "seven"}, {"MARROW_TICKS": "1.5"},
                    {"MARROW_TICKS": "-1"}, {"MARROW_DATA": ""}, {"MARROW_SANDBOX": "  "}):
            with self.subTest(env=env):
                with self.assertRaises(ValueError):
                    config.settings(env)

    def test_settings_creates_nothing_and_is_repeatable(self):
        from marrow import config
        with support.temp_dir() as root:
            first = config.settings({"MARROW_DATA": str(root / "missing")})
            second = config.settings({"MARROW_DATA": str(root / "missing")})
            self.assertEqual(first, second)
            self.assertEqual(list(root.iterdir()), [])


class TestMain(unittest.TestCase):
    def setUp(self):
        import importlib
        from marrow.body import watchdog
        importlib.reload(watchdog)  # the stop record is process-wide

    def test_atomic_write_syncs_the_parent_directory(self):
        from unittest import mock
        from marrow import main, storage

        with support.temp_dir() as root:
            path = root / "state.json"
            with mock.patch.object(
                storage, "fsync_directory", wraps=storage.fsync_directory
            ) as sync:
                self.assertEqual(main._write(path, '{"tick": 1}'), str(path))
            self.assertEqual(path.read_text(encoding="utf-8"), '{"tick": 1}')
            sync.assert_called_once_with(root)

    def test_a_bare_run_ticks_and_reports(self):
        from marrow.main import main
        from marrow.core.drives import decay
        from marrow.core.state import State
        from marrow.cognition import goals
        from marrow.memory import episodic
        import contextlib
        import io
        with support.temp_dir(), support.isolated_store():
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(["--ticks", "2", "--seed", "5"]), 0)
            self.assertIn("Marrow is at tick 2.", out.getvalue())
            self.assertEqual(len([e for e in episodic.tail(10) if e["kind"] == "tick"]), 2)

    def test_json_summary_reports_the_final_state(self):
        from marrow.main import main
        import contextlib
        import io
        with support.temp_dir(), support.isolated_store():
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(["--ticks", "1", "--seed", "2", "--json"]), 0)
            summary = json.loads(out.getvalue())
            self.assertEqual(summary["tick"], 1)
            self.assertEqual(summary["seed"], 2)
            self.assertIsNotNone(summary["goal"])
            self.assertEqual(summary["observations"], 1)
            self.assertIsNone(summary["docs"])

    def test_environment_supplies_the_run_length(self):
        from marrow.main import main
        from marrow.memory import episodic
        import contextlib
        import io
        import os
        with support.temp_dir(), support.isolated_store():
            os.environ["MARROW_TICKS"] = "3"
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(main([]), 0)
            finally:
                os.environ.pop("MARROW_TICKS", None)
            self.assertEqual(len([e for e in episodic.tail(10) if e["kind"] == "tick"]), 3)

    def test_docs_are_written_from_the_live_state(self):
        from marrow.main import main
        import contextlib
        import io
        with support.temp_dir(), support.isolated_store() as root:
            path = root / "generated" / "STATE.md"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--ticks", "2", "--docs", str(path), "--json"]), 0)
            document = path.read_text(encoding="utf-8")
            self.assertTrue(document.startswith("# Marrow at tick 2"))
            self.assertIn("## Narration", document)
            self.assertIn('"observations": 2', document, "the doc is the live state's own model")
            self.assertEqual(list(path.parent.glob(".marrow-*.tmp")), [])

            # A second run continues the same organism: numbering resumes from
            # the log, so its journal cycles never collide and the document
            # reports the fuller self-model rather than a stale copy.
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--ticks", "2", "--docs", str(path), "--json"]), 0)
            second = path.read_text(encoding="utf-8")
            self.assertTrue(second.startswith("# Marrow at tick 4"))
            self.assertIn('"observations": 4', second)
            self.assertEqual(second.count("- **t="), 4, "narration accumulated across runs")

    def test_restart_restores_the_committed_state_not_only_the_tick_number(self):
        from marrow.main import main
        from marrow.core.state import State
        from marrow.cognition import goals
        from marrow.core.tick import _appraise, _queue
        import contextlib
        import io
        with support.temp_dir(), support.isolated_store() as root:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--ticks", "1", "--seed", "2"]), 0)
            saved = json.loads((root / "state.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["tick"], 1)
            self.assertEqual(saved["seed"], 2)
            self.assertEqual(saved["self_model"]["observations"], 1)
            from marrow.config import DEFAULT_DRIVES
            self.assertNotEqual(saved["drives"], DEFAULT_DRIVES)

            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--ticks", "1"]), 0)
            resumed = json.loads((root / "state.json").read_text(encoding="utf-8"))
            self.assertEqual(resumed["tick"], 2)
            self.assertEqual(resumed["seed"], 2)
            self.assertEqual(resumed["self_model"]["observations"], 2)
            prior = State(**saved)
            prior.tick = 1
            levels = _appraise(prior)
            self.assertEqual(resumed["drives"], levels)
            planning = State(
                drives=levels,
                memory_ref=prior.memory_ref,
                self_model=prior.self_model,
                goal_queue=prior.goal_queue,
                tick=prior.tick,
                seed=prior.seed,
            )
            from marrow.core import drives
            weights = prior.self_model.get("adaptive_values")
            conflict = drives.resolve_conflict(
                levels,
                weights if isinstance(weights, dict) else None,
            )
            expected = _queue(planning, goals.generate(planning), conflict)
            self.assertEqual(resumed["goal_queue"], expected)

    def test_restart_refuses_a_different_explicit_seed(self):
        from marrow.main import main
        import contextlib
        import io
        with support.temp_dir(), support.isolated_store():
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--ticks", "1", "--seed", "2"]), 0)
            with self.assertRaisesRegex(ValueError, "differs from requested seed"):
                main(["--ticks", "1", "--seed", "3"])

    def test_state_write_failure_rolls_back_the_committed_tick_artifacts(self):
        from unittest import mock
        from marrow.main import main
        from marrow.memory import episodic
        import contextlib
        import io
        with support.temp_dir() as sandbox, support.isolated_store() as root:
            err = io.StringIO()
            with mock.patch("marrow.main._persist_state", side_effect=OSError("disk full")):
                with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(main(["--ticks", "1"]), 1)
            self.assertEqual([e for e in episodic.tail(10) if e["kind"] == "tick"], [])
            self.assertFalse((root / "state.json").exists())
            self.assertEqual(list(sandbox.iterdir()), [])
            self.assertIn("disk full", err.getvalue())

    def test_interrupted_state_write_rolls_back_before_propagating(self):
        from unittest import mock
        from marrow.hands import checkpoint
        from marrow.main import main
        from marrow.memory import episodic
        import contextlib
        import io
        with support.temp_dir() as sandbox, support.isolated_store():
            with mock.patch("marrow.main._persist_state", side_effect=KeyboardInterrupt):
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(KeyboardInterrupt):
                        main(["--ticks", "1"])
            self.assertEqual([e for e in episodic.tail(10) if e["kind"] == "tick"], [])
            self.assertEqual(list(sandbox.iterdir()), [])
            self.assertEqual(checkpoint.list(), [])

    def test_startup_recovers_after_abrupt_transition_termination(self):
        import os
        from pathlib import Path
        import subprocess
        import sys
        from marrow.hands import checkpoint
        from marrow.memory import episodic

        with support.temp_dir() as sandbox, support.isolated_store():
            child_code = """
import os
from pathlib import Path
from marrow.body import lifecycle
from marrow.hands import checkpoint
from marrow.memory import episodic
from marrow.main import main
from marrow.tests import support

def terminate_after_partial_work(state):
    for _ in range(checkpoint.MAX_CHECKPOINTS + 3):
        checkpoint.save(state)
    (Path(os.environ["MARROW_SANDBOX"]) / "partial.txt").write_text("unfinished")
    episodic.append(support.make_episode(t=state.tick + 1))
    os._exit(73)

lifecycle.advance = terminate_after_partial_work
main(["--ticks", "1"])
"""
            crashed = subprocess.run(
                [sys.executable, "-c", child_code],
                cwd=Path(__file__).resolve().parents[2],
                env=os.environ.copy(),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(crashed.returncode, 73, crashed.stderr)

            self.assertTrue((sandbox / "partial.txt").exists())
            self.assertIsNotNone(checkpoint.protected())
            self.assertGreater(
                len(checkpoint.list()),
                checkpoint.MAX_CHECKPOINTS,
            )

            recovered = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from marrow.main import main; raise SystemExit(main(['--ticks', '0', '--json']))",
                ],
                cwd=Path(__file__).resolve().parents[2],
                env=os.environ.copy(),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(recovered.returncode, 0, recovered.stderr)

            self.assertFalse((sandbox / "partial.txt").exists())
            self.assertEqual(episodic.tail(10), [])
            self.assertIsNone(checkpoint.protected())
            self.assertEqual(checkpoint.list(), [])
            self.assertEqual(json.loads(recovered.stdout)["tick"], 0)

    def test_startup_rolls_back_if_process_dies_before_commit_marker_release(self):
        from unittest import mock
        from marrow.hands import checkpoint
        from marrow.main import main
        from marrow.memory import episodic
        import contextlib
        import io

        class SimulatedProcessDeath(BaseException):
            pass

        with support.temp_dir() as sandbox, support.isolated_store() as root:
            with mock.patch.object(
                checkpoint,
                "unprotect",
                side_effect=SimulatedProcessDeath,
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(SimulatedProcessDeath):
                        main(["--ticks", "1"])

            self.assertEqual(
                json.loads((root / "state.json").read_text())["tick"],
                1,
            )
            self.assertEqual(len(episodic.tail(10)), 1)
            self.assertIsNotNone(checkpoint.protected())

            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--ticks", "0", "--json"]), 0)

            self.assertFalse((root / "state.json").exists())
            self.assertEqual(episodic.tail(10), [])
            self.assertEqual(list(sandbox.iterdir()), [])
            self.assertIsNone(checkpoint.protected())

    def test_low_budget_runs_checkpointed_rest_then_resumes_work(self):
        from unittest import mock
        from marrow.body import budget
        from marrow.main import main
        from marrow.memory import episodic, semantic
        from marrow.self import narrative
        import contextlib
        import io
        import os
        with support.temp_dir(), support.isolated_store() as root:
            out = io.StringIO()
            with mock.patch.dict(os.environ, {"MARROW_BUDGET": "2"}):
                with contextlib.redirect_stdout(out):
                    self.assertEqual(main(["--ticks", "3", "--json"]), 0)
            result = json.loads(out.getvalue())
            self.assertEqual(result["tick"], 3)
            self.assertEqual(budget.remaining(), 0)
            events = episodic.tail(10)
            self.assertEqual([event["kind"] for event in events],
                             ["tick", "rest", "tick", "rest", "tick"])
            self.assertEqual(events[1]["body"]["facts_written"], 1)
            self.assertEqual(events[3]["body"]["facts_written"], 1)
            self.assertEqual(len(semantic.query(["verified", "effects"], 10)), 2)
            self.assertEqual(len((root / "journal.jsonl").read_text().splitlines()), 3)
            self.assertEqual([event["kind"] for event in narrative.read_recent()],
                             ["tick", "rest", "tick", "rest", "tick"])

    def test_continuous_mode_keeps_waking_until_interrupted_or_capped(self):
        from marrow.main import main
        from marrow.memory import episodic
        import contextlib
        import io
        with support.temp_dir(), support.isolated_store():
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--continuous", "--ticks", "2", "--interval", "0"]), 0)
            self.assertEqual([event["kind"] for event in episodic.tail(10)], ["tick", "tick"])

    def test_a_failing_tick_exits_non_zero_and_reports(self):
        from unittest import mock
        from marrow.cognition.verify import Verdict
        from marrow.main import main
        import contextlib
        import io
        with support.temp_dir(), support.isolated_store():
            err = io.StringIO()
            with mock.patch("marrow.cognition.verify.check", return_value=Verdict(False, "forced")):
                with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(main(["--ticks", "2"]), 1)
            self.assertIn("marrow stopped at tick 1", err.getvalue())
            self.assertIn("forced", err.getvalue())


class TestSoak(unittest.TestCase):
    def setUp(self):
        import importlib
        from marrow.body import watchdog
        importlib.reload(watchdog)

    def test_a_bounded_soak_completes_and_reports(self):
        import contextlib
        import json as jsonlib
        import io
        import sys
        from pathlib import Path

        root = Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(root))
        try:
            import soak
        finally:
            sys.path.remove(str(root))

        with support.temp_dir(), support.isolated_store() as data:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(soak.main(["--ticks", "4", "--interval", "999"]), 0)
            report = jsonlib.loads(out.getvalue())
            self.assertEqual(report["result"], "completed")
            self.assertIsNone(report["failure"])
            self.assertEqual(report["ticks"], 4)
            self.assertEqual(report["tick"], 4)
            self.assertEqual(report["observations"], 4)
            self.assertLessEqual(report["checkpoints"], 20)
            self.assertTrue(report["model"].startswith("I have recorded"))

    def test_a_collapsing_soak_reports_the_failure(self):
        import contextlib
        import json as jsonlib
        import io
        import sys
        from pathlib import Path
        from unittest import mock

        from marrow.cognition.verify import Verdict

        root = Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(root))
        try:
            import soak
        finally:
            sys.path.remove(str(root))

        with support.temp_dir(), support.isolated_store():
            out = io.StringIO()
            with mock.patch("marrow.cognition.verify.check", return_value=Verdict(False, "forced")), \
                    mock.patch("sys.stderr", io.StringIO()):
                with contextlib.redirect_stdout(out):
                    self.assertEqual(soak.main(["--ticks", "4", "--interval", "999"]), 1)
            report = jsonlib.loads(out.getvalue())
            self.assertEqual(report["result"], "collapsed")
            self.assertEqual(report["failure"]["kind"], "RuntimeError")
            self.assertIn("forced", report["failure"]["detail"])

    def test_soak_counts_work_ticks_across_checkpointed_rest(self):
        import contextlib
        import json as jsonlib
        import io
        import os
        import sys
        from pathlib import Path
        from unittest import mock

        root = Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(root))
        try:
            import soak
        finally:
            sys.path.remove(str(root))

        with support.temp_dir(), support.isolated_store(), mock.patch.dict(os.environ, {"MARROW_BUDGET": "2"}):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(soak.main(["--ticks", "3", "--interval", "999"]), 0)
            report = jsonlib.loads(out.getvalue())
            self.assertEqual(report["result"], "completed")
            self.assertEqual(report["ticks"], 3)
            self.assertEqual(report["rests"], 2)
            self.assertEqual(report["observations"], 5)


if __name__ == "__main__":
    unittest.main()
