"""Run a simulated 24h organism and sample behavior gates once per hour."""

import collections
import json
import math
import os
import sys
import tempfile
from pathlib import Path

from marrow.body import lifecycle, watchdog
from marrow.core.state import State
from marrow.core.tick import run_tick
from marrow.memory import episodic
from marrow.main import _last_tick, _persist_state, _record
from marrow.tests import support

HOURS = 24
TICKS_PER_SIMULATED_HOUR = 60
BASELINE_ENTROPY = 1.878172


def _subject_growth(subject_sets, ticks):
    """Apply the fixed window-8 versus window-1 gate once 400 ticks exist."""
    if ticks < 400 or len(subject_sets) < 8:
        return None
    return len(subject_sets[7]) > len(subject_sets[0])


def run(report_path):
    os.environ["MARROW_DT_MULTIPLIER"] = "60"
    watchdog.arm()
    state_path = Path(os.environ["MARROW_DATA"]) / "state.json"
    state = State(drives={"curiosity": 0.6, "safety": 0.9, "energy": 0.4},
                  memory_ref="mem:accelerated-24h", self_model={}, goal_queue=[], tick=0, seed=74129)
    ticks = 0
    rests = 0
    hourly = []
    gate = None
    while ticks < HOURS * TICKS_PER_SIMULATED_HOUR:
        transition = lifecycle.advance(state)
        state = transition["state"]
        if transition["kind"] == "rest":
            rests += 1
            continue
        ticks += 1
        episode = episodic.tail(1)[0]
        _persist_state(state_path, state)
        _record(episode)
        if ticks % TICKS_PER_SIMULATED_HOUR == 0:
            gate = _checks(ticks, rests)
            hourly.append({"hour": ticks // TICKS_PER_SIMULATED_HOUR,
                           "ticks": ticks, "rests": rests, "checks": gate})
    result = {"simulated_hours": HOURS, "ticks": ticks, "rest_transitions": rests,
              "dt_multiplier": 60, "hourly_samples": hourly,
              "all_final_checks_pass": all(gate.values()) if gate else False}
    Path(report_path).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"simulated_hours": HOURS, "ticks": ticks, "rest_transitions": rests,
                      "checks": gate, "report": str(report_path)}, sort_keys=True))
    return 0 if result["all_final_checks_pass"] else 1


def _checks(ticks, rests):
    all_episodes = episodic.tail(max(10000, ticks + rests))
    episodes = [e for e in all_episodes if e.get("kind") == "tick"]
    by_tick = {}
    for entry in all_episodes:
        tick = entry.get("t", 0)
        pair_list = by_tick.setdefault(tick, [])
        if entry.get("kind") == "tick":
            outcomes = entry["body"].get("outcomes", [])
            pair_list.extend((item["op"], item.get("subject", "")) for item in outcomes)
        elif entry.get("kind") == "rest":
            pair_list.append(("rest", "episodic-memory"))
        elif entry.get("kind") == "research":
            body = entry.get("body", {})
            pair_list.append(("search_papers", body.get("question", "")))
            if body.get("source"):
                pair_list.append(("fetch_paper", body["source"]))
            if body.get("claims"):
                pair_list.append(("extract_claims", body["source"]))
                pair_list.extend(("assert_belief", body["source"]) for _ in body["claims"])
            pair_list.extend(("contradict_belief", body.get("source", "")) for _ in body.get("conflicts", []))
    vectors = [by_tick.get(e["t"], []) for e in episodes]
    flat = [item for vector in vectors for item in vector]
    actions = [verb for verb, _ in flat]
    subjects = {subject for verb, subject in flat if support.is_behavior_subject(verb, subject)}
    windows = []
    subject_sets = []
    for start in range(0, len(episodes), 50):
        chunk = [item for e in episodes[start:start + 50] for item in by_tick.get(e["t"], [])]
        windows.append([verb for verb, _ in chunk])
        window_subjects = {subject for verb, subject in chunk if support.is_behavior_subject(verb, subject)}
        subject_sets.append(window_subjects)
    entropy_floor = all(_entropy(window) >= BASELINE_ENTROPY * 0.8 for window in windows[-8:])
    # This gate is defined on fixed windows 8 and 1. Newer windows are useful
    # for variety, but must not silently redefine the baseline comparison.
    growth = _subject_growth(subject_sets, ticks)
    sets = [frozenset(actions[i:i + 10]) for i in range(0, len(actions), 10)]
    no_flatline = not any(sets[i] == sets[i + 1] == sets[i + 2] for i in range(len(sets) - 2))
    longest = _longest_run(flat)
    # The persistent model is authoritative because each tick folds this record atomically.
    from marrow.self.model import _load
    model = _load()
    progressed = {
        event.get("goal")
        for episode in episodes
        for event in episode.get("body", {}).get("goal_events", [])
        if event.get("event") == "progress"
        and isinstance(event.get("progress"), (int, float))
        and not isinstance(event.get("progress"), bool)
        and event["progress"] > 0
    }
    counts = model.get("goal_ledger", {}).get("counts", {})
    abandoned = counts.get("abandoned", 0)
    ratio = rests / ticks if ticks else 0
    deterministic = _determinism_probe()
    recover = _recover_probe()
    return {
        "entropy_floor": entropy_floor,
        "subject_growth": growth,
        "no_flatline": no_flatline,
        "loop_breaker": longest <= 8,
        "progress_variance": len(progressed) >= 2,
        "abandonment": abandoned >= ticks // 200,
        "rest_ratio": 0.10 <= ratio <= 0.35,
        "recover": recover,
        "determinism": deterministic,
        "variety": len(set(actions)) >= 6 and len(subjects) >= 5,
    }


def _isolated_probe(action):
    names = ("MARROW_DATA", "MARROW_SANDBOX", "MARROW_BUDGET")
    previous = {name: os.environ.get(name) for name in names}
    try:
        with tempfile.TemporaryDirectory(prefix="marrow-soak-probe-") as root:
            os.environ["MARROW_DATA"] = str(Path(root) / "data")
            os.environ["MARROW_SANDBOX"] = str(Path(root) / "sandbox")
            os.environ["MARROW_BUDGET"] = "100000"
            return action()
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _determinism_probe():
    def trace():
        state = State(drives={"curiosity": 0.6, "safety": 0.9, "energy": 0.4},
                      memory_ref="mem:soak-determinism", self_model={}, goal_queue=[], tick=0, seed=74129)
        result = []
        for _ in range(3):
            state = run_tick(state)
            episode = episodic.tail(1)[0]
            result.append([(item["op"], item.get("subject"), item.get("context"), item.get("ok"))
                           for item in episode["body"].get("outcomes", [])])
        return result
    first = _isolated_probe(trace)
    second = _isolated_probe(trace)
    return first == second


def _recover_probe():
    def recover():
        state = State(drives={"curiosity": 0.6, "safety": 0.9, "energy": 0.4},
                      memory_ref="mem:soak-recovery", self_model={}, goal_queue=[], tick=0, seed=7)
        watchdog.trip("drift")
        try:
            run_tick(state)
        except RuntimeError:
            pass
        else:
            return False
        watchdog.arm()
        return run_tick(state).tick == 1
    return _isolated_probe(recover)


def _entropy(values):
    counts = collections.Counter(values)
    total = len(values)
    return -sum((n / total) * math.log2(n / total) for n in counts.values()) if total else 0.0


def _longest_run(pairs):
    longest = current = 0
    previous = None
    for pair in pairs:
        current = current + 1 if pair == previous else 1
        longest = max(longest, current)
        previous = pair
    return longest


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m marrow.tests.behavior.accelerated_soak REPORT.json")
    raise SystemExit(run(sys.argv[1]))
