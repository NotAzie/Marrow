"""Contract tests for memory/. One TestCase per module; contracts/memory/."""

import json
import subprocess
import sys
import unittest

from marrow.tests import support


class TestEpisodic(unittest.TestCase):
    def test_append_syncs_the_parent_directory(self):
        from unittest import mock
        from marrow.memory import episodic

        with support.isolated_store() as root:
            with mock.patch.object(
                episodic,
                "fsync_directory",
                wraps=episodic.fsync_directory,
            ) as sync:
                episodic.append(support.make_episode(t=1))
            sync.assert_called_once_with(root)

    def test_tail_is_append_order_oldest_first(self):
        from marrow.memory import episodic
        with support.isolated_store():
            for entry in support.make_episodes(3):
                episodic.append(entry)
            self.assertEqual([e["t"] for e in episodic.tail(3)], [0, 1, 2])

    def test_range_is_inclusive_on_both_bounds(self):
        from marrow.memory import episodic
        with support.isolated_store():
            for entry in support.make_episodes(5):
                episodic.append(entry)
            self.assertEqual([e["t"] for e in episodic.range(1, 3)], [1, 2, 3])

    def test_returned_entries_cannot_rewrite_history(self):
        from marrow.memory import episodic
        with support.isolated_store():
            episodic.append(support.make_episode(t=0))
            got = episodic.tail(1)[0]
            got["body"]["note"] = "tampered"
            self.assertNotEqual(episodic.tail(1)[0]["body"].get("note"), "tampered")

    def test_inverted_range_is_rejected(self):
        from marrow.memory import episodic
        with support.isolated_store():
            with self.assertRaises(ValueError):
                episodic.range(3, 1)

    def test_append_returns_a_distinct_id_per_entry(self):
        from marrow.memory import episodic
        with support.isolated_store():
            ids = [episodic.append(support.make_episode(t=t)) for t in range(3)]
            self.assertEqual(len(set(ids)), 3)

    def test_concurrent_process_appends_preserve_entries_and_unique_ids(self):
        script = (
            "import sys\n"
            "from marrow.memory import episodic\n"
            "worker = int(sys.argv[1])\n"
            "for index in range(8):\n"
            "    t = worker * 8 + index\n"
            "    episodic.append({'t': t, 'kind': 'act', 'body': {'worker': worker}})\n"
        )
        with support.isolated_store() as root:
            processes = [
                subprocess.Popen(
                    [sys.executable, "-c", script, str(worker)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for worker in range(8)
            ]
            results = [process.communicate(timeout=30) for process in processes]
            failures = [
                (process.returncode, stderr)
                for process, (_, stderr) in zip(processes, results)
                if process.returncode != 0
            ]
            records = [
                json.loads(line)
                for line in (root / "episodic.jsonl").read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(failures, [])
        self.assertEqual(len(records), 64)
        self.assertEqual(len({record["id"] for record in records}), 64)
        self.assertEqual(
            {record["id"] for record in records},
            {f"ep-{index}" for index in range(1, 65)},
        )

    def test_entries_without_a_tick_are_rejected(self):
        from marrow.memory import episodic
        with support.isolated_store():
            with self.assertRaises(ValueError):
                episodic.append({"kind": "act", "body": {}})


class TestSemantic(unittest.TestCase):
    def test_fingerprint_tracks_durable_belief_state_without_exposing_mutable_records(self):
        from marrow.memory import semantic

        with support.isolated_store():
            empty = semantic.fingerprint()
            semantic.write(
                support.make_fact("A grounded world changes after action."), support.SOURCE_ARXIV
            )
            populated = semantic.fingerprint()
            populated_count = populated["count"]
            populated["count"] = 500
            persisted = semantic.fingerprint()

        self.assertEqual(empty["count"], 0)
        self.assertEqual(len(empty["sha256"]), 64)
        self.assertEqual(populated_count, 1)
        self.assertNotEqual(empty["sha256"], populated["sha256"])
        self.assertEqual(persisted["count"], 1)

    def test_fingerprint_reuses_summary_while_store_file_is_unchanged(self):
        from unittest import mock

        from marrow.memory import semantic

        with support.isolated_store():
            first = semantic.fingerprint()
            with mock.patch("marrow.memory.semantic._load", side_effect=AssertionError("store rescanned")):
                second = semantic.fingerprint()
        self.assertEqual(first, second)

    def test_get_returns_the_exact_persisted_fact_and_none_for_unknown_id(self):
        from marrow.memory import semantic
        with support.isolated_store():
            fact_id = semantic.write(
                support.make_fact("A source-linked fact."), support.SOURCE_ARXIV
            )
            self.assertEqual(semantic.get(fact_id)["source"], support.SOURCE_ARXIV)
            self.assertEqual(semantic.get(fact_id)["statement"], "A source-linked fact.")
            self.assertIsNone(semantic.get("fact-missing"))
            for bad_id in (None, "", 1):
                with self.subTest(fact_id=bad_id), self.assertRaises(ValueError):
                    semantic.get(bad_id)

    def test_contains_checks_exact_statements(self):
        from marrow.memory import semantic
        with support.isolated_store():
            semantic.write(support.make_fact("A plan verifies an effect."), support.SOURCE_ARXIV)
            self.assertTrue(semantic.contains("A plan verifies an effect."))
            self.assertFalse(semantic.contains("A plan verifies another effect."))

    def test_write_without_source_is_rejected(self):
        from marrow.memory import semantic
        with support.isolated_store():
            for bad in ("", None):
                with self.assertRaises(ValueError):
                    semantic.write(support.make_fact(), bad)
            self.assertEqual(semantic.query(["decay"], 5), [])

    def test_query_returns_at_most_k(self):
        from marrow.memory import semantic
        with support.isolated_store():
            for i in range(5):
                semantic.write(support.make_fact(f"fact {i}"), support.SOURCE_ARXIV)
            self.assertLessEqual(len(semantic.query(["fact"], 2)), 2)

    def test_every_stored_fact_resolves_to_its_source(self):
        from marrow.memory import semantic
        with support.isolated_store():
            fact_id = semantic.write(support.make_fact(), support.SOURCE_URL)
            stored = semantic.query(["decay"], 1)[0]
            self.assertEqual(stored["source"], support.SOURCE_URL)
            self.assertIsNotNone(fact_id)

    def test_prune_removes_only_facts_below_the_floor(self):
        from marrow.memory import semantic
        with support.isolated_store():
            weak = semantic.write(support.make_fact("weak fact", confidence=0.2), support.SOURCE_ARXIV)
            semantic.write(support.make_fact("strong fact", confidence=0.9), support.SOURCE_ARXIV)
            removed, count = semantic.prune(0.5)
            self.assertEqual((removed, count), ([weak], 1))
            self.assertEqual([f["statement"] for f in semantic.query(["fact"], 5)],
                             ["strong fact"])

    def test_write_does_not_reuse_ids_removed_by_pruning(self):
        from marrow.memory import semantic

        with support.isolated_store():
            removed_id = semantic.write(
                support.make_fact("weak fact", confidence=0.2),
                support.SOURCE_ARXIV,
            )
            retained_id = semantic.write(
                support.make_fact("strong fact", confidence=0.9),
                support.SOURCE_ARXIV,
            )
            semantic.prune(0.5)
            next_id = semantic.write(
                support.make_fact("new strong fact", confidence=0.9),
                support.SOURCE_ARXIV,
            )

        self.assertEqual((removed_id, retained_id, next_id), ("fact-1", "fact-2", "fact-3"))

    def test_concurrent_process_writes_preserve_facts_and_unique_ids(self):
        script = (
            "import sys\n"
            "from marrow.memory import semantic\n"
            "worker = sys.argv[1]\n"
            "for index in range(8):\n"
            "    semantic.write({'statement': f'{worker} fact {index}'}, 'concurrency-test')\n"
        )
        with support.isolated_store() as root:
            processes = [
                subprocess.Popen(
                    [sys.executable, "-c", script, str(worker)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for worker in range(8)
            ]
            results = [process.communicate(timeout=30) for process in processes]
            failures = [
                (process.returncode, stderr)
                for process, (_, stderr) in zip(processes, results)
                if process.returncode != 0
            ]
            records = json.loads((root / "semantic.json").read_text(encoding="utf-8"))

        self.assertEqual(failures, [])
        self.assertEqual(len(records), 64)
        self.assertEqual(len({record["id"] for record in records}), 64)
        self.assertEqual(
            {record["id"] for record in records},
            {f"fact-{index}" for index in range(1, 65)},
        )

    def test_write_rejects_an_existing_duplicate_fact_id(self):
        from marrow.memory import semantic

        with support.isolated_store() as root:
            (root / "semantic.json").write_text(
                json.dumps([{"id": "fact-1"}, {"id": "fact-1"}]),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate fact id"):
                semantic.write(
                    support.make_fact("A new fact."),
                    support.SOURCE_ARXIV,
                )


class TestConsolidate(unittest.TestCase):
    def test_sleep_pass_extracts_repeated_bounded_term_concepts(self):
        from marrow.hands import checkpoint
        from marrow.memory import consolidate, episodic, semantic

        with support.isolated_store():
            episodic.append(support.make_episode(
                t=1,
                body={"claims": [{"statement": "Causal systems connect action outcomes."}]},
            ))
            episodic.append(support.make_episode(
                t=2,
                body={"claims": [{"statement": "Causal systems support controlled outcomes."}]},
            ))
            checkpoint.save(support.make_state())
            report = consolidate.sleep_pass(episodic, semantic)

        self.assertGreaterEqual(report["concepts_written"], 1)

    def test_sleep_pass_refuses_without_a_checkpoint(self):
        from marrow.memory import consolidate, episodic, semantic
        with support.isolated_store():
            with self.assertRaises(RuntimeError):
                consolidate.sleep_pass(episodic, semantic)

    def test_refusal_writes_nothing(self):
        from marrow.memory import consolidate, episodic, semantic
        with support.isolated_store():
            episodic.append(support.make_episode(body={"statement": "Drives decay."}))
            before = episodic.tail(10)
            with self.assertRaises(RuntimeError):
                consolidate.sleep_pass(episodic, semantic)
            self.assertEqual(semantic.query(["drives"], 5), [])
            self.assertEqual(episodic.tail(10), before)

    def test_pass_promotes_claims_with_the_episode_id_as_source(self):
        from marrow.hands import checkpoint
        from marrow.memory import consolidate, episodic, semantic
        with support.isolated_store():
            episode_id = episodic.append(
                support.make_episode(
                    t=1,
                    kind="research",
                    body={"claims": [{"statement": "Drives decay exponentially.", "confidence": 0.8}]},
                )
            )
            cid = checkpoint.save(support.make_state())
            report = consolidate.sleep_pass(episodic, semantic)
            self.assertEqual(report["checkpoint_id"], cid)
            self.assertEqual(report["episodes_read"], 1)
            self.assertEqual(report["facts_written"], 1)
            stored = semantic.query(["decay"], 5)
            self.assertEqual([fact["source"] for fact in stored], [episode_id])

    def test_pass_does_not_duplicate_facts_across_passes(self):
        from marrow.hands import checkpoint
        from marrow.memory import consolidate, episodic, semantic
        with support.isolated_store():
            episodic.append(
                support.make_episode(body={"claims": [{"statement": "Drives decay exponentially."}]})
            )
            checkpoint.save(support.make_state())
            first = consolidate.sleep_pass(episodic, semantic)
            second = consolidate.sleep_pass(episodic, semantic)
            self.assertEqual(first["facts_written"], 1)
            self.assertEqual(second["facts_written"], 0)

    def test_replay_does_not_duplicate_the_same_fact_from_new_episodes(self):
        from marrow.hands import checkpoint
        from marrow.memory import consolidate, episodic, semantic
        with support.isolated_store():
            first_source = episodic.append(support.make_episode(
                t=1, body={"claims": [{"statement": "My plan verified three real effects."}]}
            ))
            episodic.append(support.make_episode(
                t=2, body={"claims": [{"statement": "My plan verified three real effects."}]}
            ))
            checkpoint.save(support.make_state(tick=2))
            report = consolidate.sleep_pass(episodic, semantic)
            facts = semantic.query(["verified", "effects"], 10)
            self.assertEqual(report["facts_written"], 1)
            self.assertEqual(len(facts), 1)
            self.assertEqual(facts[0]["source"], first_source)


class TestIndex(unittest.TestCase):
    def test_build_is_reproducible_from_the_same_entries(self):
        from marrow.memory import index
        entries = support.make_episodes(4)
        self.assertEqual(index.build(entries), index.build(entries))

    def test_lookup_before_build_is_rejected(self):
        import importlib
        from marrow.memory import index
        index = importlib.reload(index)  # fresh process state
        with self.assertRaises(RuntimeError):
            index.lookup(["anything"])

    def test_rebuild_from_episodic_serves_the_same_lookups(self):
        from marrow.memory import episodic, index
        with support.isolated_store():
            for entry in support.make_episodes(3):
                episodic.append(entry)
            index.build(episodic.tail(10))
            first = index.lookup(["fixture"])
            index.build(episodic.tail(10))
            self.assertEqual(index.lookup(["fixture"]), first)

    def test_lookup_ranks_more_matched_terms_first(self):
        from marrow.memory import index
        entries = [
            {"id": "a", "t": 0, "kind": "act", "body": {"note": "drives decay"}},
            {"id": "b", "t": 1, "kind": "observe", "body": {"note": "drives"}},
        ]
        index.build(entries)
        self.assertEqual(index.lookup(["drives", "decay"]), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
