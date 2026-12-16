"""Contract tests for hands/. One TestCase per module; contracts/hands/."""

import unittest

from marrow.tests import support


def _tree(path):
    """(file count, total bytes) under `path`, creating nothing."""
    if not path.is_dir():
        return (0, 0)
    files = [entry for entry in path.iterdir() if entry.is_file()]
    return (len(files), sum(entry.stat().st_size for entry in files))


class TestExec(unittest.TestCase):
    def test_sandbox_mutations_sync_directory_entries(self):
        from unittest import mock
        from marrow.hands import exec as hands_exec

        with support.temp_dir() as root, support.isolated_store():
            (root / "nested").mkdir()
            (root / "source.txt").write_text("one\ntwo\n", encoding="utf-8")
            (root / "left").mkdir()
            (root / "right").mkdir()
            (root / "left" / "move.txt").write_text("move", encoding="utf-8")
            (root / "delete.txt").write_text("delete", encoding="utf-8")
            state = support.make_state()

            actions = (
                (
                    {"op": "write", "args": {"path": "nested/write.txt", "text": "written"}},
                    [root / "nested"],
                ),
                (
                    {"op": "append", "args": {"path": "nested/write.txt", "text": "-appended"}},
                    [root / "nested"],
                ),
                (
                    {"op": "journal", "args": {"path": "nested/journal.txt", "text": "entry"}},
                    [root / "nested"],
                ),
                (
                    {"op": "move", "args": {"source": "left/move.txt", "destination": "right/move.txt"}},
                    [root / "left", root / "right"],
                ),
                (
                    {"op": "delete", "args": {"path": "delete.txt"}},
                    [root],
                ),
            )
            for step, expected_directories in actions:
                with self.subTest(op=step["op"]):
                    if step["op"] == "write":
                        with mock.patch.object(
                            hands_exec,
                            "atomic_write_bytes",
                            wraps=hands_exec.atomic_write_bytes,
                        ) as atomic_write:
                            result = hands_exec.run(step, state)
                        self.assertTrue(result["ok"], result["error"])
                        atomic_write.assert_called_once_with(
                            root / "nested" / "write.txt", b"written"
                        )
                        continue
                    with mock.patch.object(
                        hands_exec,
                        "fsync_directory",
                        wraps=hands_exec.fsync_directory,
                    ) as sync:
                        result = hands_exec.run(step, state)
                    self.assertTrue(result["ok"], result["error"])
                    self.assertEqual(
                        [call.args[0] for call in sync.call_args_list],
                        expected_directories,
                    )

    def test_directory_sync_failure_reports_unknown_action_and_checkpoint(self):
        import errno
        from unittest import mock
        from marrow import storage
        from marrow.hands import exec as hands_exec, rollback
        from marrow.runtime.actions import ActionOutcomeUnknown

        with support.temp_dir() as root, support.isolated_store():
            (root / "note.txt").write_text("before", encoding="utf-8")
            original_sync = storage.fsync_directory

            def fail_sandbox_sync(path):
                if path == root:
                    raise OSError(errno.EIO, "sync failed")
                return original_sync(path)

            with mock.patch.object(storage, "fsync_directory", side_effect=fail_sandbox_sync):
                with self.assertRaises(ActionOutcomeUnknown) as caught:
                    hands_exec.run(
                        {"op": "write", "args": {"path": "note.txt", "text": "after"}},
                        support.make_state(),
                    )
            self.assertIn("sync failed", str(caught.exception))
            rollback.undo(caught.exception.checkpoint_id)
            self.assertEqual((root / "note.txt").read_text(encoding="utf-8"), "before")

    def test_write_reports_create_update_and_unchanged_truthfully(self):
        from marrow.hands import exec as hands_exec

        with support.temp_dir(), support.isolated_store():
            state = support.make_state()
            step = {"op": "write", "args": {"path": "note.txt", "text": "one"}}
            first = hands_exec.run(step, state)
            second = hands_exec.run(step, state)
            step["args"]["text"] = "two"
            third = hands_exec.run(step, state)
            self.assertEqual(first["observed"]["effect"], "file created")
            self.assertEqual(second["observed"]["effect"], "file unchanged")
            self.assertEqual(third["observed"]["effect"], "file updated")

    def test_interrupt_during_mutation_preserves_unknown_and_recovery_checkpoint(self):
        from unittest import mock
        from marrow.body import budget
        from marrow.hands import checkpoint, exec as hands_exec
        from marrow.memory.sqlite_store import default_db_path, open_store
        from marrow.runtime.actions import ActionExecutor, action_journal_path

        with support.temp_dir() as root, support.isolated_store():
            target = root / "partial.txt"

            def interrupt_after_partial_write(op, args, state):
                from marrow.hands import sandbox
                path = sandbox.confine(args["path"])
                path.write_text("partial")
                raise KeyboardInterrupt

            with mock.patch.object(hands_exec, "_perform", side_effect=interrupt_after_partial_write):
                with self.assertRaises(KeyboardInterrupt):
                    hands_exec.run(
                        {"op": "write", "args": {"path": "partial.txt", "text": "full"}},
                        support.make_state(),
                    )

            self.assertEqual(target.read_text(encoding="utf-8"), "partial")
            self.assertEqual(budget.remaining(), support.BUDGET_UNITS - 1)
            self.assertTrue(checkpoint.list())
            with open_store(action_journal_path(default_db_path().parent)) as store:
                executor = ActionExecutor(store)
                recovered = executor.recover_incomplete()
                self.assertEqual(len(recovered), 1)
                self.assertEqual(
                    executor.pending_reconciliation()[0]["status"], "UNKNOWN"
                )
            checkpoint_id = checkpoint.list()[-1]
            from marrow.hands import rollback
            rollback.undo(checkpoint_id)
            self.assertFalse(target.exists())
            self.assertEqual(budget.remaining(), support.BUDGET_UNITS)
            self.assertEqual(checkpoint.list(), [])

    def test_interrupted_cross_root_rollback_keeps_checkpoint_for_retry(self):
        from unittest import mock
        from marrow.hands import checkpoint, rollback

        with support.temp_dir() as sandbox_root, support.isolated_store() as data_root:
            data_file = data_root / "recovery.txt"
            sandbox_file = sandbox_root / "recovery.txt"
            data_file.write_text("before")
            sandbox_file.write_text("before")
            checkpoint_id = checkpoint.save(support.make_state(tick=7))
            data_file.write_text("after")
            sandbox_file.write_text("after")

            revert_root = checkpoint._revert_root

            def interrupt_after_data_restore(root, files, skip_checkpoints, cid):
                revert_root(root, files, skip_checkpoints, cid)
                if root == data_root:
                    raise KeyboardInterrupt("injected between checkpointed roots")

            with mock.patch.object(
                checkpoint, "_revert_root", side_effect=interrupt_after_data_restore
            ):
                with self.assertRaises(KeyboardInterrupt):
                    rollback.undo(checkpoint_id)

            self.assertEqual(data_file.read_text(), "before")
            self.assertEqual(sandbox_file.read_text(), "after")
            self.assertIn(checkpoint_id, checkpoint.list())

            rollback.undo(checkpoint_id)

            self.assertEqual(data_file.read_text(), "before")
            self.assertEqual(sandbox_file.read_text(), "before")
            self.assertNotIn(checkpoint_id, checkpoint.list())

    def test_mutating_exec_spends_budget_after_its_checkpoint(self):
        from marrow.body import budget
        from marrow.hands import checkpoint, exec as hands_exec
        with support.temp_dir(), support.isolated_store():
            state = support.make_state()
            result = hands_exec.run(
                {"op": "write", "args": {"path": "note.txt", "text": "one"}}, state
            )
            self.assertTrue(result["ok"])
            self.assertEqual(budget.remaining(), support.BUDGET_UNITS - 1)
            self.assertEqual(checkpoint.restore(result["checkpoint_id"]).tick, state.tick)

    def test_checkpoint_exists_before_the_step_runs(self):
        from marrow.hands import checkpoint, exec as hands_exec
        with support.temp_dir() as root, support.isolated_store():
            state = support.make_state()
            before = set(checkpoint.list())
            result = hands_exec.run({"op": "write", "args": {"path": str(root / "x"), "text": "v"}, "effect": "file created"}, state)
            self.assertIn(result["checkpoint_id"], checkpoint.list())
            self.assertNotIn(result["checkpoint_id"], before)

    def test_denied_op_never_runs(self):
        from marrow.hands import checkpoint, exec as hands_exec
        with support.temp_dir() as root, support.isolated_store():
            before = checkpoint.list()
            with self.assertRaises(PermissionError):
                hands_exec.run({"op": "rm_rf", "args": {"path": str(root / "x")}, "effect": "none"}, support.make_state())
            self.assertEqual(checkpoint.list(), before)
            self.assertFalse((root / "x").exists())

    def test_escaping_path_is_refused_before_any_checkpoint(self):
        from marrow.hands import checkpoint, exec as hands_exec
        with support.temp_dir(), support.isolated_store():
            before = checkpoint.list()
            with self.assertRaises(PermissionError):
                hands_exec.run({"op": "write", "args": {"path": "../escape.txt", "text": "v"}}, support.make_state())
            self.assertEqual(checkpoint.list(), before)

    def test_write_then_undo_leaves_no_file(self):
        from marrow.hands import checkpoint, exec as hands_exec, rollback
        with support.temp_dir() as root, support.isolated_store():
            result = hands_exec.run({"op": "write", "args": {"path": str(root / "deep" / "x.txt"), "text": "v"}}, support.make_state())
            self.assertTrue(result["ok"])
            self.assertEqual((root / "deep" / "x.txt").read_text(), "v")
            rollback.undo(result["checkpoint_id"])
            self.assertFalse((root / "deep").exists())

    def test_failed_dispatch_is_unknown_and_checkpoint_remains_available(self):
        from marrow.hands import checkpoint, exec as hands_exec, rollback
        from marrow.runtime.actions import ActionOutcomeUnknown
        with support.temp_dir() as root, support.isolated_store():
            (root / "blocked").write_text("a file, not a directory")
            state = support.make_state(tick=2)
            with self.assertRaises(ActionOutcomeUnknown) as caught:
                hands_exec.run(
                    {"op": "write", "args": {"path": str(root / "blocked" / "x.txt"), "text": "v"}},
                    state,
                )
            self.assertIn(caught.exception.checkpoint_id, checkpoint.list())
            restored = rollback.undo(caught.exception.checkpoint_id)
            self.assertEqual(support.state_snapshot(restored), support.state_snapshot(state))
            self.assertFalse((root / "blocked" / "x.txt").exists())

    def test_read_is_confined_and_checkpointed_before_execution(self):
        from marrow.hands import checkpoint, exec as hands_exec
        with support.temp_dir() as root, support.isolated_store():
            (root / "note.txt").write_text("inside")
            result = hands_exec.run({"op": "read", "args": {"path": "note.txt"}}, support.make_state())
            self.assertEqual(result["observed"]["text"], "inside")
            self.assertIsNotNone(result["checkpoint_id"])
            self.assertIn(result["checkpoint_id"], checkpoint.list())
            with self.assertRaises(PermissionError):
                hands_exec.run({"op": "read", "args": {"path": "/etc/hostname"}}, support.make_state())

    def test_required_action_vocabulary_is_allowlisted(self):
        from marrow.hands.sandbox import allow
        required = (
            "read", "write", "append", "delete", "move", "list", "grep",
            "fetch_url", "search_papers", "fetch_paper", "extract_claims",
            "assert_belief", "contradict_belief", "run_shell", "run_test",
            "compose_file", "split_file", "diff", "journal", "ask_user", "rest",
        )
        self.assertEqual([verb for verb in required if not allow(verb)], [])

    def test_structured_actions_are_checkpointed_and_rollback_as_one_unit(self):
        from unittest import mock
        from marrow.hands import checkpoint, exec as hands_exec, rollback
        from marrow.senses import papers, web

        with support.temp_dir() as root, support.isolated_store():
            (root / "source.txt").write_text("alpha\nbeta\n")
            (root / "left.txt").write_text("same\n")
            (root / "right.txt").write_text("same\n")
            (root / "paper.pdf").write_bytes(support.minimal_pdf_bytes())
            state = support.make_state()
            steps = [
                {"op": "list", "args": {"path": "."}},
                {"op": "grep", "args": {"path": "source.txt", "pattern": "alpha"}},
                {"op": "diff", "args": {"left": "left.txt", "right": "right.txt"}},
                {"op": "run_shell", "args": {"command": "pwd"}},
                {"op": "run_test", "args": {"checks": [{"kind": "contains", "path": "source.txt", "text": "beta"}]}},
                {"op": "compose_file", "args": {"path": "composed.txt", "text": "one\ntwo\n"}},
                {"op": "split_file", "args": {"path": "source.txt", "directory": "parts", "lines_per_file": 1}},
                {"op": "journal", "args": {"path": "journal.txt", "text": "observed"}},
                {"op": "assert_belief", "args": {"statement": "A test claim is true.", "source": "fixture:1", "confidence": 0.5}},
                {"op": "contradict_belief", "args": {"statement": "A test claim is false."}},
                {"op": "ask_user", "args": {"question": "Should I keep this test note?"}},
                {"op": "fetch_url", "args": {"url": "https://example.test/page", "path": "page.txt"}},
                {"op": "search_papers", "args": {"query": '"intrinsic motivation"'}},
                {"op": "fetch_paper", "args": {"id": "2401.01234", "path": "fetched.pdf"}},
                {"op": "extract_claims", "args": {"path": "paper.pdf"}},
                {"op": "rest", "args": {}},
                {"op": "move", "args": {"source": "left.txt", "destination": "moved.txt"}},
                {"op": "delete", "args": {"path": "moved.txt"}},
            ]
            with mock.patch.object(web, "fetch", return_value="page contents"), \
                 mock.patch.object(papers, "search", return_value=["2401.01234"]), \
                 mock.patch.object(papers, "fetch", return_value=support.minimal_pdf_bytes()):
                results = [hands_exec.run(step, state) for step in steps]
            self.assertTrue(all(result["ok"] for result in results))
            self.assertTrue(all(result["checkpoint_id"] for result in results))
            for result in reversed(results):
                rollback.undo(result["checkpoint_id"])
            self.assertEqual(checkpoint.list(), [])
            self.assertTrue((root / "source.txt").is_file())
            self.assertFalse((root / "composed.txt").exists())
            self.assertFalse((root / "page.txt").exists())

    def test_shell_interpreter_rejects_metacharacters_and_confines_files(self):
        from marrow.hands import exec as hands_exec
        with support.temp_dir() as root, support.isolated_store():
            with self.assertRaises(ValueError):
                hands_exec.run(
                    {"op": "run_shell", "args": {"command": "pwd; cat /etc/passwd"}},
                    support.make_state(),
                )
            with self.assertRaises(PermissionError):
                hands_exec.run(
                    {"op": "run_shell", "args": {"command": "cat /etc/hostname"}},
                    support.make_state(),
                )


class TestSandbox(unittest.TestCase):
    def test_parent_escape_is_refused(self):
        from marrow.hands.sandbox import confine
        with support.temp_dir() as root:
            with self.assertRaises(PermissionError):
                confine(str(root / ".." / ".." / "etc" / "passwd"))

    def test_unknown_op_is_not_allowed(self):
        from marrow.hands.sandbox import allow
        self.assertFalse(allow("definitely_not_an_op"))

    def test_allowed_op_confines_inside_root(self):
        from marrow.hands.sandbox import confine
        with support.temp_dir() as root:
            self.assertTrue(str(confine(str(root / "inside.txt"))).startswith(str(root)))

    def test_relative_path_resolves_inside_root(self):
        from marrow.hands.sandbox import confine
        with support.temp_dir() as root:
            self.assertEqual(confine("sub/file.txt"), (root / "sub" / "file.txt").resolve())

    def test_symlink_escape_is_refused(self):
        import os
        from marrow.hands.sandbox import confine
        with support.temp_dir() as root:
            link = root / "link"
            os.symlink("/", link)
            with self.assertRaises(PermissionError):
                confine(str(link / "etc"))

    def test_non_string_path_is_rejected(self):
        from marrow.hands.sandbox import confine
        with support.temp_dir():
            with self.assertRaises(TypeError):
                confine(["x"])


class TestCheckpoint(unittest.TestCase):
    def test_directory_sync_errors_are_not_suppressed(self):
        import errno
        from unittest import mock
        from marrow import storage

        with support.temp_dir() as root:
            with mock.patch.object(
                storage.os, "fsync", side_effect=OSError(errno.EIO, "sync failed")
            ):
                with self.assertRaisesRegex(OSError, "sync failed"):
                    storage.fsync_directory(root)

    def test_durable_mkdir_syncs_each_new_parent_entry(self):
        from unittest import mock
        from marrow import storage

        with support.temp_dir() as root:
            target = root / "first" / "second"
            with mock.patch.object(storage.os, "fsync", wraps=storage.os.fsync) as sync:
                storage.mkdir_durable(target)
            self.assertTrue(target.is_dir())
            self.assertEqual(sync.call_count, 2)

    def test_atomic_text_write_syncs_file_and_parent_before_returning(self):
        from unittest import mock
        from marrow import storage

        with support.temp_dir() as root:
            target = root / "state.json"
            with mock.patch.object(
                storage, "fsync_directory", wraps=storage.fsync_directory
            ) as sync_directory, mock.patch.object(
                storage.os, "fsync", wraps=storage.os.fsync
            ) as sync_file:
                storage.atomic_write_text(target, '{"ready": true}')

            self.assertEqual(target.read_text(encoding="utf-8"), '{"ready": true}')
            self.assertEqual(sync_file.call_count, 2)
            sync_directory.assert_called_once_with(root)
            self.assertEqual(list(root.glob(".marrow-*.tmp")), [])

    def test_atomic_text_write_reports_parent_sync_failure(self):
        import errno
        from unittest import mock
        from marrow import storage

        with support.temp_dir() as root:
            target = root / "state.json"
            with mock.patch.object(
                storage,
                "fsync_directory",
                side_effect=OSError(errno.EIO, "sync failed"),
            ):
                with self.assertRaisesRegex(OSError, "sync failed"):
                    storage.atomic_write_text(target, '{"ready": true}')

            self.assertEqual(target.read_text(encoding="utf-8"), '{"ready": true}')
            self.assertEqual(list(root.glob(".marrow-*.tmp")), [])

    def test_atomic_text_write_cleans_staging_after_file_sync_failure(self):
        import errno
        from unittest import mock
        from marrow import storage

        with support.temp_dir() as root:
            target = root / "state.json"
            with mock.patch.object(
                storage.os, "fsync", side_effect=OSError(errno.EIO, "sync failed")
            ):
                with self.assertRaisesRegex(OSError, "sync failed"):
                    storage.atomic_write_text(target, '{"ready": true}')

            self.assertFalse(target.exists())
            self.assertEqual(list(root.glob(".marrow-*.tmp")), [])

    def test_atomic_text_write_preserves_previous_file_on_staging_sync_failure(self):
        import errno
        from unittest import mock
        from marrow import storage

        with support.temp_dir() as root:
            target = root / "state.json"
            target.write_text("previous", encoding="utf-8")
            with mock.patch.object(
                storage.os, "fsync", side_effect=OSError(errno.EIO, "sync failed")
            ):
                with self.assertRaisesRegex(OSError, "sync failed"):
                    storage.atomic_write_text(target, "replacement")

            self.assertEqual(target.read_text(encoding="utf-8"), "previous")
            self.assertEqual(list(root.glob(".marrow-*.tmp")), [])

    def test_atomic_text_write_does_not_follow_a_preexisting_staging_symlink(self):
        import os
        import stat
        from marrow import storage

        with support.temp_dir() as root:
            target = root / "state.json"
            victim = root / "victim.txt"
            victim.write_text("untouched", encoding="utf-8")
            old_staging = target.with_name(target.name + ".tmp")
            old_staging.symlink_to(victim)

            storage.atomic_write_text(target, "new state")

            self.assertEqual(victim.read_text(encoding="utf-8"), "untouched")
            self.assertFalse(target.is_symlink())
            self.assertEqual(target.read_text(encoding="utf-8"), "new state")
            self.assertTrue(old_staging.is_symlink())
            self.assertEqual(list(root.glob(".marrow-*.tmp")), [])
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)

    def test_atomic_text_write_preserves_existing_permissions(self):
        import os
        import stat
        from marrow import storage

        if os.name != "posix":
            self.skipTest("POSIX permission bits are not portable")
        with support.temp_dir() as root:
            target = root / "state.json"
            target.write_text("previous", encoding="utf-8")
            target.chmod(0o640)

            storage.atomic_write_text(target, "replacement")

            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o640)

    def test_atomic_text_write_preserves_write_error_if_cleanup_fails(self):
        import errno
        from pathlib import Path
        from unittest import mock
        from marrow import storage

        with support.temp_dir() as root:
            target = root / "state.json"
            with mock.patch.object(
                storage.os, "fsync", side_effect=OSError(errno.EIO, "write sync failed")
            ), mock.patch.object(
                Path, "unlink", side_effect=OSError(errno.EACCES, "cleanup failed")
            ):
                with self.assertRaisesRegex(OSError, "write sync failed") as raised:
                    storage.atomic_write_text(target, '{"ready": true}')

            self.assertRegex(str(raised.exception.__cause__), "cleanup failed")

    def test_atomic_text_write_repeated_overwrites_leave_only_final_record(self):
        from marrow import storage

        with support.temp_dir() as root:
            target = root / "state.json"
            for index in range(100):
                storage.atomic_write_text(target, f'{{"generation": {index}}}')

            self.assertEqual(target.read_text(encoding="utf-8"), '{"generation": 99}')
            self.assertEqual(list(root.glob(".marrow-*.tmp")), [])

    def test_atomic_byte_write_does_not_follow_a_fixed_staging_symlink(self):
        from marrow import storage

        with support.temp_dir() as root:
            target = root / "state.bin"
            victim = root / "victim.bin"
            victim.write_bytes(b"untouched")
            target.with_name(target.name + ".tmp").symlink_to(victim)

            storage.atomic_write_bytes(target, b"new bytes")

            self.assertEqual(victim.read_bytes(), b"untouched")
            self.assertFalse(target.is_symlink())
            self.assertEqual(target.read_bytes(), b"new bytes")
            self.assertEqual(list(root.glob(".marrow-*.tmp")), [])

    def test_atomic_byte_write_cleans_staging_after_file_sync_failure(self):
        import errno
        from unittest import mock
        from marrow import storage

        with support.temp_dir() as root:
            target = root / "state.bin"
            target.write_bytes(b"previous")
            with mock.patch.object(
                storage.os, "fsync", side_effect=OSError(errno.EIO, "sync failed")
            ):
                with self.assertRaisesRegex(OSError, "sync failed"):
                    storage.atomic_write_bytes(target, b"replacement")

            self.assertEqual(target.read_bytes(), b"previous")
            self.assertEqual(list(root.glob(".marrow-*.tmp")), [])

    def test_append_only_log_snapshots_store_offsets_and_truncate_on_undo(self):
        import json
        from marrow.hands import checkpoint, rollback
        from marrow.memory import episodic
        with support.isolated_store() as root:
            first = episodic.append(support.make_episode(t=1, body={"note": "before"}))
            checkpoint_id = checkpoint.save(support.make_state(tick=1))
            record = json.loads(
                (root / "checkpoints" / f"{checkpoint_id}.json").read_text(encoding="utf-8")
            )
            offset = record["roots"]["data"]["episodic.jsonl"]
            self.assertEqual(offset, {
                "append_only": True,
                "size": (root / "episodic.jsonl").stat().st_size,
            })
            episodic.append(support.make_episode(t=2, body={"note": "after"}))
            rollback.undo(checkpoint_id)
            self.assertEqual([event["id"] for event in episodic.tail(10)], [first])

    def test_restore_is_exact_and_repeatable(self):
        from marrow.hands import checkpoint
        with support.isolated_store():
            state = support.make_state(tick=3, goal_queue=[support.make_goal()])
            cid = checkpoint.save(state)
            self.assertEqual(support.state_snapshot(checkpoint.restore(cid)), support.state_snapshot(state))
            self.assertEqual(support.state_snapshot(checkpoint.restore(cid)), support.state_snapshot(state))

    def test_list_is_oldest_first(self):
        from marrow.hands import checkpoint
        with support.isolated_store():
            ids = [checkpoint.save(support.make_state(tick=t)) for t in range(3)]
            self.assertEqual(checkpoint.list(), ids)

    def test_saves_without_eviction_do_not_rescan_every_blob(self):
        from unittest import mock
        from marrow.hands import checkpoint
        with support.isolated_store():
            checkpoint.save(support.make_state(tick=0))
            with mock.patch.object(checkpoint, "_collect_blobs", wraps=checkpoint._collect_blobs) as sweep:
                checkpoint.save(support.make_state(tick=1))
                checkpoint.save(support.make_state(tick=2))
            self.assertEqual(sweep.call_count, 0)

    def test_unknown_id_is_rejected(self):
        from marrow.hands import checkpoint
        with support.isolated_store():
            with self.assertRaises(KeyError):
                checkpoint.restore("cp-99")

    def test_corrupt_checkpoint_is_refused(self):
        from marrow.hands import checkpoint
        with support.isolated_store() as root:
            cid = checkpoint.save(support.make_state())
            path = root / "checkpoints" / f"{cid}.json"
            path.write_text("{\"id\": \"cp-1\", \"state\": ")
            with self.assertRaises(ValueError):
                checkpoint.restore(cid)

    def test_save_keeps_the_store_bounded_and_never_evicts_the_newest(self):
        from marrow.hands import checkpoint
        with support.isolated_store():
            ids = [checkpoint.save(support.make_state(tick=t))
                   for t in range(checkpoint.MAX_CHECKPOINTS + 5)]
            kept = checkpoint.list()
            self.assertEqual(len(kept), checkpoint.MAX_CHECKPOINTS)
            self.assertEqual(kept[-1], ids[-1])
            self.assertNotIn(ids[0], kept)
            self.assertEqual(kept, ids[-checkpoint.MAX_CHECKPOINTS:])

    def test_protected_checkpoint_survives_retention_until_released(self):
        from marrow.hands import checkpoint

        with support.isolated_store():
            recovery_id = checkpoint.save(support.make_state(tick=0))
            checkpoint.protect(recovery_id)
            ids = [
                checkpoint.save(support.make_state(tick=t))
                for t in range(checkpoint.MAX_CHECKPOINTS + 3)
            ]

            self.assertEqual(checkpoint.protected(), recovery_id)
            self.assertIn(recovery_id, checkpoint.list())
            self.assertGreater(len(checkpoint.list()), checkpoint.MAX_CHECKPOINTS)

            checkpoint.unprotect(recovery_id)

            self.assertIsNone(checkpoint.protected())
            self.assertEqual(
                checkpoint.list(),
                ids[-checkpoint.MAX_CHECKPOINTS:],
            )

    def test_an_evicted_checkpoint_cannot_be_restored_or_undone(self):
        from marrow.hands import checkpoint, rollback
        with support.isolated_store():
            first = checkpoint.save(support.make_state(tick=0))
            for t in range(checkpoint.MAX_CHECKPOINTS):
                checkpoint.save(support.make_state(tick=t + 1))
            self.assertNotIn(first, checkpoint.list())
            with self.assertRaises(KeyError):
                checkpoint.restore(first)
            with self.assertRaises(KeyError):
                rollback.undo(first)

    def test_identical_content_is_stored_once(self):
        from marrow.hands import checkpoint
        with support.temp_dir() as sandbox, support.isolated_store() as root:
            (sandbox / "note.txt").write_text("unchanging content")
            checkpoint.save(support.make_state(tick=1))
            blobs = root / "checkpoints" / "blobs"
            count, size = _tree(blobs)
            for tick in range(2, 6):
                checkpoint.save(support.make_state(tick=tick))
            self.assertEqual(_tree(blobs), (count, size),
                             "five snapshots of the same bytes must add no bytes")
            self.assertEqual(len(checkpoint.list()), 5)

    def test_checkpoint_round_trips_user_files_ending_in_tmp(self):
        from marrow.hands import checkpoint, rollback
        with support.temp_dir() as sandbox, support.isolated_store():
            target = sandbox / "user-data.tmp"
            target.write_bytes(b"before")
            checkpoint_id = checkpoint.save(support.make_state())
            target.write_bytes(b"after")

            rollback.undo(checkpoint_id)

            self.assertEqual(target.read_bytes(), b"before")

    def test_checkpoint_rebuild_cleans_only_internal_orphan_stages(self):
        from unittest import mock
        from marrow.hands import checkpoint
        with support.temp_dir() as sandbox, support.isolated_store() as root:
            user_file = sandbox / "user-data.tmp"
            user_file.write_text("keep", encoding="utf-8")
            checkpoint.save(support.make_state())
            checkpoint_dir = root / "checkpoints"
            blob_dir = checkpoint_dir / "blobs"
            orphan_manifest = checkpoint_dir / ".marrow-abandoned.tmp"
            orphan_blob = blob_dir / ".marrow-abandoned.tmp"
            orphan_manifest.write_text("partial", encoding="utf-8")
            orphan_blob.write_bytes(b"partial")

            with mock.patch.object(checkpoint, "_BLOB_REF_ROOT", None):
                checkpoint.save(support.make_state(tick=1))

            self.assertFalse(orphan_manifest.exists())
            self.assertFalse(orphan_blob.exists())
            self.assertEqual(user_file.read_text(encoding="utf-8"), "keep")
            self.assertIn("user-data.tmp", checkpoint._manifest()["sandbox"])

    def test_process_exit_orphan_stage_is_cleaned_on_checkpoint_rebuild(self):
        import os
        import subprocess
        import sys
        from pathlib import Path
        from marrow.hands import checkpoint

        with support.temp_dir(), support.isolated_store() as root:
            checkpoint_dir = root / "checkpoints"
            checkpoint_dir.mkdir()
            target = checkpoint_dir / "staged-record.bin"
            target.write_bytes(b"previous")
            user_file = root / "user-data.tmp"
            user_file.write_text("keep", encoding="utf-8")
            child_code = """
import os
from marrow import storage
original = storage.tempfile.NamedTemporaryFile
class ExitAfterWrite:
    def __init__(self, *args, **kwargs):
        self.handle = original(*args, **kwargs)
    def __enter__(self):
        self.handle.__enter__()
        return self
    def __exit__(self, *args):
        return self.handle.__exit__(*args)
    def __getattr__(self, name):
        return getattr(self.handle, name)
    def write(self, data):
        self.handle.write(data)
        self.handle.flush()
        os._exit(73)
storage.tempfile.NamedTemporaryFile = ExitAfterWrite
storage.atomic_write_bytes(os.environ["TARGET"], b"unfinished")
"""
            env = os.environ.copy()
            env["TARGET"] = str(target)
            crashed = subprocess.run(
                [sys.executable, "-c", child_code],
                cwd=Path(__file__).resolve().parents[2],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )

            self.assertEqual(crashed.returncode, 73, crashed.stderr)
            self.assertEqual(target.read_bytes(), b"previous")
            self.assertEqual(len(list(checkpoint_dir.glob(".marrow-*.tmp"))), 1)

            checkpoint.save(support.make_state())

            self.assertEqual(list(checkpoint_dir.glob(".marrow-*.tmp")), [])
            self.assertEqual(user_file.read_text(encoding="utf-8"), "keep")

    def test_checkpoint_rebuilds_same_size_corrupt_blob_before_reuse(self):
        import hashlib
        from marrow.hands import checkpoint
        with support.temp_dir() as sandbox, support.isolated_store() as root:
            target = sandbox / "note.bin"
            target.write_bytes(b"good")
            checkpoint.save(support.make_state())
            digest = hashlib.sha256(b"good").hexdigest()
            blob = root / "checkpoints" / "blobs" / digest
            blob.write_bytes(b"evil")

            checkpoint._put_blob(digest, b"good")

            self.assertEqual(blob.read_bytes(), b"good")

    def test_revert_refuses_a_same_size_corrupt_blob_before_replacing_target(self):
        import hashlib
        from marrow.hands import checkpoint, rollback
        with support.temp_dir() as sandbox, support.isolated_store() as root:
            target = sandbox / "note.bin"
            target.write_bytes(b"good")
            checkpoint_id = checkpoint.save(support.make_state())
            digest = hashlib.sha256(b"good").hexdigest()
            (root / "checkpoints" / "blobs" / digest).write_bytes(b"evil")
            target.write_bytes(b"after")

            with self.assertRaisesRegex(RuntimeError, "corrupt blob"):
                rollback.undo(checkpoint_id)

            self.assertEqual(target.read_bytes(), b"after")
            self.assertIn(checkpoint_id, checkpoint.list())

    def test_an_added_file_costs_only_its_own_bytes(self):
        from marrow.hands import checkpoint
        with support.temp_dir() as sandbox, support.isolated_store() as root:
            checkpoint.save(support.make_state(tick=1))
            blobs = root / "checkpoints" / "blobs"
            _, before = _tree(blobs)
            payload = "x" * 5000
            (sandbox / "big.txt").write_text(payload)
            first = checkpoint.save(support.make_state(tick=2))
            _, after_one = _tree(blobs)
            checkpoint.save(support.make_state(tick=3))
            _, after_two = _tree(blobs)
            self.assertGreaterEqual(after_one - before, len(payload))
            self.assertEqual(after_two, after_one, "the second snapshot reuses the blob")
            self.assertEqual(checkpoint.restore(first).tick, 2)

    def test_eviction_reclaims_the_blobs_of_evicted_snapshots(self):
        from marrow.hands import checkpoint
        with support.temp_dir() as sandbox, support.isolated_store() as root:
            blobs = root / "checkpoints" / "blobs"
            for i in range(checkpoint.MAX_CHECKPOINTS + 3):
                (sandbox / "grow.txt").write_text(f"version {i}" * 500)
                checkpoint.save(support.make_state(tick=i))
            count, size = _tree(blobs)
            self.assertEqual(len(checkpoint.list()), checkpoint.MAX_CHECKPOINTS)
            # One distinct version per snapshot in the window, not one per save.
            self.assertLessEqual(count, checkpoint.MAX_CHECKPOINTS + 2)
            self.assertLess(size, (checkpoint.MAX_CHECKPOINTS + 3) * 6000)

    def test_undo_reclaims_the_bytes_only_the_undone_snapshot_referenced(self):
        import hashlib
        from marrow.hands import checkpoint, rollback
        with support.temp_dir() as sandbox, support.isolated_store() as root:
            payload = "content only this snapshot recorded"
            (sandbox / "keep.txt").write_text(payload)
            cid = checkpoint.save(support.make_state(tick=1))
            blob = root / "checkpoints" / "blobs" / hashlib.sha256(payload.encode()).hexdigest()
            self.assertTrue(blob.is_file())
            restored = rollback.undo(cid)
            # The file is back because the revert wrote it, and its blob is gone
            # because no manifest references it any more.
            self.assertEqual((sandbox / "keep.txt").read_text(), payload)
            self.assertEqual(restored.tick, 1)
            self.assertFalse(blob.exists(), "the sweep reclaims what only cp-1 held")

    def test_a_missing_blob_makes_the_revert_fail_loudly(self):
        from marrow.hands import checkpoint, rollback
        with support.temp_dir() as sandbox, support.isolated_store() as root:
            (sandbox / "note.txt").write_text("recorded")
            cid = checkpoint.save(support.make_state(tick=1))
            for blob in (root / "checkpoints" / "blobs").iterdir():
                blob.unlink()
            with self.assertRaises(RuntimeError) as caught:
                rollback.undo(cid)
            self.assertIn("missing the blob", str(caught.exception))
            self.assertIn(cid, checkpoint.list(), "an interrupted undo leaves the checkpoint")

    def test_recent_checkpoints_still_roll_back_after_eviction(self):
        from marrow.hands import checkpoint, rollback
        with support.isolated_store() as root:
            state = support.make_state(tick=99)
            for t in range(checkpoint.MAX_CHECKPOINTS + 3):
                checkpoint.save(support.make_state(tick=t))
            latest = checkpoint.save(state)
            (root / "after.txt").write_text("written after the checkpoint")
            restored = rollback.undo(latest)
            self.assertEqual(support.state_snapshot(restored), support.state_snapshot(state))
            self.assertFalse((root / "after.txt").exists())

    def test_unwritable_store_returns_no_id(self):
        from marrow.hands import checkpoint
        with support.isolated_store() as root:
            (root / "checkpoints").write_text("not a directory")
            with self.assertRaises(OSError):
                checkpoint.save(support.make_state())


class TestRollback(unittest.TestCase):
    def test_undo_leaves_zero_residue(self):
        from marrow.hands import checkpoint, rollback
        with support.isolated_store() as root:
            state = support.make_state(tick=1)
            cid = checkpoint.save(state)
            (root / "residue.txt").write_text("written after the checkpoint")
            (root / "nested").mkdir()
            (root / "nested" / "deep.txt").write_text("more residue")
            restored = rollback.undo(cid)
            self.assertEqual(support.state_snapshot(restored), support.state_snapshot(state))
            self.assertFalse((root / "residue.txt").exists())
            self.assertFalse((root / "nested").exists())

    def test_undo_reverts_memory_written_after_the_checkpoint(self):
        from marrow.hands import checkpoint, rollback
        from marrow.memory import episodic, semantic
        with support.isolated_store():
            kept = episodic.append(support.make_episode(t=0))
            semantic.write(support.make_fact(), kept)
            cid = checkpoint.save(support.make_state(tick=1))
            episodic.append(support.make_episode(t=1))
            semantic.write(support.make_fact("Written after the checkpoint."), kept)
            rollback.undo(cid)
            self.assertEqual([entry["t"] for entry in episodic.tail(10)], [0])
            self.assertEqual([fact["statement"] for fact in semantic.query(["drives"], 10)],
                             [support.make_fact()["statement"]])

    def test_second_undo_of_the_same_checkpoint_is_rejected(self):
        from marrow.hands import checkpoint, rollback
        with support.isolated_store():
            cid = checkpoint.save(support.make_state())
            rollback.undo(cid)
            with self.assertRaises(KeyError):
                rollback.undo(cid)


if __name__ == "__main__":
    unittest.main()
