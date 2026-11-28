"""Contract tests for comms/. One TestCase per module; contracts/comms/."""

import unittest

from marrow.tests import support


class TestReport(unittest.TestCase):
    def test_digest_is_read_only(self):
        from marrow.comms.report import digest
        state = support.make_state(goal_queue=[support.make_goal()])
        before = support.state_snapshot(state)
        digest(state)
        self.assertEqual(support.state_snapshot(state), before)

    def test_digest_mentions_the_active_goal(self):
        from marrow.comms.report import digest
        state = support.make_state(goal_queue=[support.make_goal("g1")])
        self.assertIn("g1", digest(state))

    def test_digest_reports_tick_drives_and_recent_progress(self):
        from marrow.comms.report import digest
        state = support.make_state(tick=7, goal_queue=[support.make_goal("g1", last_progress=5)])
        text = digest(state)
        self.assertIn("tick 7", text)
        self.assertIn("curiosity 0.60", text)
        self.assertIn("last progressed at tick 5, 2 ticks ago", text)
        self.assertIn("Attention: nothing needs you right now.", text)

    def test_digest_flags_a_low_drive_and_an_idle_organism(self):
        from marrow.comms.report import digest
        state = support.make_state()
        state.drives = {"curiosity": 0.1, "energy": 0.4}
        text = digest(state)
        self.assertIn("no goal is queued", text)
        self.assertIn("curiosity is low (0.10)", text)
        self.assertIn("will idle", text)

    def test_digest_writes_nothing_anywhere(self):
        from marrow.comms.report import digest
        with support.isolated_store() as root:
            digest(support.make_state(goal_queue=[support.make_goal()]))
            self.assertEqual(list(root.iterdir()), [])

    def test_a_broken_state_is_refused(self):
        from marrow.comms.report import digest
        state = support.make_state(goal_queue=[support.make_goal()])
        state.goal_queue = [{"id": "g1"}]
        with self.assertRaises(ValueError):
            digest(state)
        with self.assertRaises(ValueError):
            digest(object())


if __name__ == "__main__":
    unittest.main()
