#!/usr/bin/env python3
"""24h soak harness for the Marrow organism.

Runs complete lifecycle transitions for a wall-clock budget (default 24 hours) and reports whether
it collapsed: an exception, a watchdog stop, or an invariant drifting out of
range. It is a harness, not part of the organism package — each transition is
checkpointed, persisted, narrated, and can trigger rest.

    python3 soak.py --seconds 86400 --report soak.json
    python3 soak.py --seconds 60 --interval 10        # a bounded proof run
    MARROW_DATA=/tmp/d MARROW_SANDBOX=/tmp/s python3 soak.py --ticks 500

Exit code 0 means the run finished with no failure; 1 means it collapsed and the
report says where.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from marrow import config
from marrow.body import health, lifecycle, watchdog
from marrow.core.state import State
from marrow.core.tick import GOAL_QUEUE_SIZE
from marrow.hands import checkpoint, rollback
from marrow.memory import episodic
from marrow.self import model
from marrow.main import _load_state, _persist_state, _record


def main(argv=None):
    args = _parser().parse_args(argv)
    settings = config.settings()
    seed = settings["seed"] if args.seed is None else args.seed
    started = time.monotonic()

    watchdog.arm()  # a fresh watch: a previous run's stop must not refuse this one
    state_path = Path(settings["data_root"]) / "state.json"
    state = _load_state(state_path, args.seed)
    if state is None:
        state = State(
            drives=config.DEFAULT_DRIVES,
            memory_ref=f"mem:{seed}",
            self_model={},
            goal_queue=[],
            tick=_last_tick(),
            seed=seed,
        )

    start_tick = state.tick
    start_observations = state.self_model.get("observations", 0)
    ticks = 0
    rests = 0
    failure = None
    degraded_samples = 0
    last_report = started

    while not _finished(args, ticks, time.monotonic() - started):
        try:
            transition = lifecycle.advance(state)
        except Exception as exc:
            failure = _failure(exc, state.tick)
            break
        successor = transition["state"]
        episode = episodic.tail(1)[0] if transition["kind"] == "tick" else None
        try:
            _persist_state(state_path, successor)
            if episode is not None:
                _record(episode)
        except Exception as exc:
            checkpoint_ids = [transition["checkpoint_id"]]
            if episode is not None:
                checkpoint_ids.extend(episode["body"].get("checkpoints", []))
            rollback_errors = []
            for checkpoint_id in reversed(checkpoint_ids):
                try:
                    rollback.undo(checkpoint_id)
                except KeyError:
                    continue
                except Exception as rollback_exc:
                    rollback_errors.append(f"{checkpoint_id}: {rollback_exc}")
            detail = f"transition commit failed: {exc}"
            if rollback_errors:
                detail += "; rollback failed: " + "; ".join(rollback_errors)
            failure = _failure(RuntimeError(detail), state.tick)
            break
        state = successor
        if transition["kind"] == "tick":
            ticks += 1
        else:
            rests += 1

        problem = _invariant(state, ticks, start_tick, rests, start_observations)
        if problem:
            failure = problem
            break

        now = time.monotonic()
        if now - last_report >= args.interval:
            last_report = now
            sample = health.sample()
            if health.degraded():
                degraded_samples += 1
            print(json.dumps({"ticks": ticks, "rests": rests, "tick": state.tick,
                              "seconds": round(now - started, 2), "health": sample},
                             sort_keys=True))
            sys.stdout.flush()

    report = _report(state, ticks, rests, time.monotonic() - started, failure, degraded_samples)
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0 if failure is None else 1


def _finished(args, ticks, seconds):
    if args.ticks and ticks >= args.ticks:
        return True
    return ticks and seconds >= args.seconds


def _invariant(state, ticks, start_tick, rests, start_observations):
    """A collapse is a state that stopped being a state the contracts allow."""
    if state.tick != start_tick + ticks:
        return {"kind": "tick_drift", "detail": f"expected {start_tick + ticks}, got {state.tick}"}
    for name, level in state.drives.items():
        if not 0.0 <= level <= 1.0:
            return {"kind": "drive_out_of_range", "detail": f"{name}={level}"}
    if len(state.goal_queue) > GOAL_QUEUE_SIZE:
        return {"kind": "queue_overflow", "detail": f"{len(state.goal_queue)} goals"}
    observations = state.self_model.get("observations", 0)
    expected_observations = start_observations + ticks + rests
    if observations != expected_observations:
        return {"kind": "self_model_drift", "detail": f"{observations} observations for {expected_observations} transitions"}
    return None


def _failure(exc, tick):
    return {"kind": type(exc).__name__, "detail": str(exc), "tick": tick}


def _last_tick():
    entries = episodic.tail(1)
    return entries[0]["t"] if entries else 0


def _tree(path):
    count = size = 0
    for directory, _, files in os.walk(path):
        for name in files:
            count += 1
            size += os.path.getsize(os.path.join(directory, name))
    return count, size


def _report(state, ticks, rests, seconds, failure, degraded_samples):
    root = Path(os.environ.get("MARROW_DATA", config.DEFAULT_DATA_ROOT))
    sandbox = Path(os.environ.get("MARROW_SANDBOX", config.DEFAULT_SANDBOX_ROOT))
    _, data_bytes = _tree(root)
    _, checkpoint_bytes = _tree(root / "checkpoints")
    _, sandbox_bytes = _tree(sandbox)
    return {
        "result": "collapsed" if failure else "completed",
        "failure": failure,
        "ticks": ticks,
        "rests": rests,
        "tick": state.tick,
        "seconds": round(seconds, 2),
        "ticks_per_second": round(ticks / seconds, 2) if seconds else None,
        "episodes": len(episodic.tail(1000)),
        "observations": state.self_model.get("observations", 0),
        "checkpoints": len(checkpoint.list()),
        "checkpoint_bytes": checkpoint_bytes,
        "data_bytes": data_bytes,
        "sandbox_bytes": sandbox_bytes,
        "degraded_samples": degraded_samples,
        "goal": state.goal_queue[0]["id"] if state.goal_queue else None,
        "model": model.describe(),
        "uptime_hours": round(seconds / 3600, 3),
    }


def _parser():
    parser = argparse.ArgumentParser(prog="soak", description="Run Marrow and report whether it collapses.")
    parser.add_argument("--seconds", type=float, default=86400.0,
                        help="wall-clock budget in seconds (default 86400 = 24h)")
    parser.add_argument("--ticks", type=int, default=0, help="stop after this many ticks (0 = no limit)")
    parser.add_argument("--interval", type=float, default=60.0, help="progress line interval in seconds")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--report", default=None, help="write the final report JSON here")
    return parser


if __name__ == "__main__":
    sys.exit(main())
