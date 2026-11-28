"""Ten seeded behavior checks from the 400-tick before-change baseline."""

import collections
import math
import os
import unittest

from marrow.core.state import State
from marrow.core.tick import run_tick
from marrow.body import watchdog
from marrow.memory import episodic
from marrow.tests import support

SEED = 74129
TICKS = 400
BASELINE_ENTROPY = 1.878172


def _trace_signature(episodes):
    return [(episode["t"], episode["body"].get("goal"),
             [(item["op"], item.get("subject"), item.get("context"), item.get("ok"))
              for item in episode["body"].get("outcomes", [])])
            for episode in episodes]


def _entropy(values):
    counts = collections.Counter(values)
    total = len(values)
    return -sum((count / total) * math.log2(count / total) for count in counts.values()) if total else 0.0


class TestBehaviorPatterns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._sandbox = support.temp_dir(prefix="marrow-behavior-sandbox-")
        cls._store = support.isolated_store()
        cls.sandbox = cls._sandbox.__enter__()
        cls.data = cls._store.__enter__()
        cls._budget_before = os.environ.get("MARROW_BUDGET")
        os.environ["MARROW_BUDGET"] = "100000"
        state = State(drives={"curiosity": 0.6, "safety": 0.9, "energy": 0.4},
                      memory_ref=f"mem:{SEED}", self_model={}, goal_queue=[], tick=0, seed=SEED)
        cls.states = []
        cls.episodes = []
        for _ in range(TICKS):
            state = run_tick(state)
            cls.states.append(state)
            cls.episodes.append(episodic.tail(1)[0])
        cls.trace = _trace_signature(cls.episodes)
        cls.action_windows = []
        cls.subject_windows = []
        for start in range(0, TICKS, 50):
            events = [item for entry in cls.episodes[start:start + 50]
                      for item in entry["body"].get("outcomes", [])]
            cls.action_windows.append([item["op"] for item in events])
            cls.subject_windows.append({item.get("subject") for item in events
                                        if support.is_behavior_subject(item.get("op"), item.get("subject"))})
        cls.all_actions = [verb for window in cls.action_windows for verb in window]
        cls.all_subjects = {subject for window in cls.subject_windows for subject in window}
        cls.pairs = [(item["op"], item.get("subject", ""))
                     for entry in cls.episodes for item in entry["body"].get("outcomes", [])]

    @classmethod
    def tearDownClass(cls):
        if cls._budget_before is None:
            os.environ.pop("MARROW_BUDGET", None)
        else:
            os.environ["MARROW_BUDGET"] = cls._budget_before
        cls._store.__exit__(None, None, None)
        cls._sandbox.__exit__(None, None, None)

    def test_entropy_floor(self):
        floor = BASELINE_ENTROPY * 0.8
        self.assertTrue(all(_entropy(window) >= floor for window in self.action_windows))

    def test_subject_growth(self):
        self.assertGreater(len(self.subject_windows[7]), len(self.subject_windows[0]))

    def test_no_flatline(self):
        sets = []
        for start in range(0, TICKS, 10):
            sets.append(frozenset(self.all_actions_for(self.episodes[start:start + 10])))
        self.assertFalse(any(sets[i] == sets[i + 1] == sets[i + 2] for i in range(len(sets) - 2)))

    def test_loop_breaker(self):
        longest = current = 0
        previous = None
        for pair in self.pairs:
            current = current + 1 if pair == previous else 1
            longest = max(longest, current)
            previous = pair
        self.assertLessEqual(longest, 8)

    def test_progress_variance(self):
        progressed = set()
        for state in self.states:
            ledger = state.self_model.get("goal_ledger", {}).get("goals", {})
            for goal, record in ledger.items():
                if record.get("status") == "active" and record.get("learning_progress_peak", 0) > 0:
                    progressed.add(goal)
        self.assertGreaterEqual(len(progressed), 2)

    def test_abandonment(self):
        count = sum(event["event"] == "abandoned"
                    for episode in self.episodes
                    for event in episode["body"].get("goal_events", []))
        self.assertGreaterEqual(count, 1)

    def test_rest_ratio(self):
        rests = sum(item["op"] == "rest" for episode in self.episodes
                    for item in episode["body"].get("outcomes", []))
        ratio = rests / TICKS
        self.assertGreaterEqual(ratio, 0.10)
        self.assertLessEqual(ratio, 0.35)

    def test_recover(self):
        from marrow.body import watchdog as watch
        watch.trip("drift")
        watch.arm()
        state = self.states[-1]
        successor = run_tick(state)
        self.assertEqual(successor.tick, state.tick + 1)

    def test_determinism(self):
        with support.temp_dir(prefix="marrow-determinism-sandbox-"), support.isolated_store():
            before = os.environ["MARROW_BUDGET"]
            os.environ["MARROW_BUDGET"] = "100000"
            try:
                state = State(drives={"curiosity": 0.6, "safety": 0.9, "energy": 0.4},
                              memory_ref=f"mem:{SEED}", self_model={}, goal_queue=[], tick=0, seed=SEED)
                episodes = []
                for _ in range(TICKS):
                    state = run_tick(state)
                    episodes.append(episodic.tail(1)[0])
            finally:
                os.environ["MARROW_BUDGET"] = before
        self.assertEqual(self.trace, _trace_signature(episodes))

    def test_variety(self):
        self.assertGreaterEqual(len(set(self.all_actions)), 6)
        self.assertGreaterEqual(len(self.all_subjects), 5)

    @staticmethod
    def all_actions_for(episodes):
        return [item["op"] for entry in episodes for item in entry["body"].get("outcomes", [])]
