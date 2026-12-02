"""Contract tests for body/. One TestCase per module; contracts/body/."""

import json
import os
import unittest
from unittest import mock

from marrow.tests import support


class TestWatchdog(unittest.TestCase):
    def setUp(self):
        import importlib
        from marrow.body import watchdog
        self.watchdog = importlib.reload(watchdog)  # one fresh watch per test

    def test_every_reason_trips_the_same_path(self):
        records = []
        for reason in support.TRIP_REASONS:
            with self.subTest(reason=reason):
                self.watchdog.arm()
                record = self.watchdog.trip(reason)
                self.assertEqual(record["reason"], reason)
                self.assertTrue(record["stopped"])
                records.append(record["id"])
        self.assertEqual(len(set(records)), len(support.TRIP_REASONS))

    def test_trip_is_sticky_until_rearmed(self):
        self.watchdog.arm()
        first = self.watchdog.trip("drift")
        self.assertIs(self.watchdog.trip("drift"), first)
        self.assertIs(self.watchdog.trip("budget"), first)
        self.watchdog.arm()
        self.assertIsNot(self.watchdog.trip("drift"), first)

    def test_unknown_reason_is_rejected(self):
        self.watchdog.arm()
        with self.assertRaises(ValueError):
            self.watchdog.trip("because_i_said_so")
        self.assertIsNotNone(self.watchdog.trip("drift")["watch"])

    def test_rearming_replaces_the_open_watch(self):
        first = self.watchdog.arm()
        second = self.watchdog.arm()  # a watch covers one tick
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(self.watchdog.trip("tick_timeout")["watch"], second["id"])


class TestBudget(unittest.TestCase):
    def test_budget_overrun_trips_the_watchdog(self):
        import importlib
        from marrow.body import budget, watchdog
        watchdog = importlib.reload(watchdog)

        with support.isolated_store():
            budget.spend(support.BUDGET_UNITS)
            with self.assertRaises(RuntimeError):
                budget.spend(1)
            self.assertEqual(watchdog._stop["reason"], "budget")

    def test_hard_stop_at_zero(self):
        from marrow.body import budget
        with support.isolated_store():
            self.assertEqual(budget.spend(support.BUDGET_UNITS), 0)
            self.assertEqual(budget.remaining(), 0)
            with self.assertRaises(RuntimeError):
                budget.spend(1)
            self.assertEqual(budget.remaining(), 0)

    def test_balance_never_goes_negative(self):
        from marrow.body import budget
        with support.isolated_store():
            with self.assertRaises(RuntimeError):
                budget.spend(support.BUDGET_UNITS * 2)
            self.assertEqual(budget.remaining(), 0)

    def test_spend_returns_the_new_balance_and_persists(self):
        from marrow.body import budget
        with support.isolated_store() as root:
            self.assertEqual(budget.spend(30), support.BUDGET_UNITS - 30)
            self.assertEqual(budget.remaining(), support.BUDGET_UNITS - 30)
            self.assertEqual(json.loads((root / "budget.json").read_text()), {"units": 70})

    def test_bad_amounts_are_rejected_without_spending(self):
        from marrow.body import budget
        with support.isolated_store():
            with self.assertRaises(ValueError):
                budget.spend(-1)
            with self.assertRaises(TypeError):
                budget.spend(1.5)
            with self.assertRaises(TypeError):
                budget.spend(True)
            self.assertEqual(budget.remaining(), support.BUDGET_UNITS)

    def test_new_budget_comes_from_the_environment(self):
        from marrow.body import budget
        with support.isolated_store(), mock.patch.dict(os.environ, {"MARROW_BUDGET": "5"}):
            self.assertEqual(budget.remaining(), 5)
            self.assertEqual(budget.spend(5), 0)
            with self.assertRaises(RuntimeError):
                budget.spend(1)

    def test_replenish_requires_a_checkpoint_and_can_be_rolled_back(self):
        from marrow.body import budget
        from marrow.hands import checkpoint, rollback
        with support.isolated_store():
            budget.spend(support.BUDGET_UNITS)
            with self.assertRaises(RuntimeError):
                budget.replenish()
            cid = checkpoint.save(support.make_state())
            self.assertEqual(budget.replenish(), support.BUDGET_UNITS)
            rollback.undo(cid)
            self.assertEqual(budget.remaining(), 0)


class TestHealth(unittest.TestCase):
    def test_degraded_before_a_sample_is_rejected(self):
        import importlib
        from marrow.body import health
        health = importlib.reload(health)  # fresh process state: no sample taken
        with self.assertRaises(RuntimeError):
            health.degraded()

    def test_sample_reports_the_contract_metrics(self):
        from marrow.body.health import sample
        metrics = sample()
        for key in ("memory_bytes", "tick_seconds", "error_rate", "consecutive_failures", "queue_depth"):
            self.assertIn(key, metrics)

    def test_degraded_is_read_only(self):
        from marrow.body.health import degraded, sample
        before = sample()
        degraded()
        self.assertEqual(sample(), before)

    def test_recorded_vitals_are_reported_and_judged(self):
        from marrow.body import health
        with support.isolated_store() as root:
            (root / "vitals.json").write_text(json.dumps({"tick_seconds": 9.0, "queue_depth": 2, "ignored": 1}))
            metrics = health.sample()
            self.assertEqual(metrics["tick_seconds"], 9.0)
            self.assertNotIn("ignored", metrics)
            self.assertIsNone(metrics["error_rate"])
            self.assertTrue(health.degraded())

    def test_healthy_sample_is_not_degraded(self):
        from marrow.body import health
        with support.isolated_store() as root:
            (root / "vitals.json").write_text(json.dumps({"tick_seconds": 0.2, "error_rate": 0.0, "consecutive_failures": 0, "queue_depth": 1}))
            health.sample()
            self.assertFalse(health.degraded())

    def test_non_finite_or_unrepresentable_vitals_are_rejected(self):
        from marrow.body import health
        for value in (float("nan"), float("inf"), float("-inf"), 10**1000):
            with self.subTest(value=repr(value)), support.isolated_store() as root:
                (root / "vitals.json").write_text(
                    json.dumps({"error_rate": value}), encoding="utf-8"
                )
                with self.assertRaisesRegex(ValueError, "not finite"):
                    health.sample()


if __name__ == "__main__":
    unittest.main()
