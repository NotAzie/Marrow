"""Micro/macro Phase 1 runtime benchmark suite with JSON reporting. Contract: contracts/runtime/bench.md"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from marrow.core.state import State
from marrow.hands import checkpoint, rollback
from marrow.memory.sqlite_store import open_store
from marrow.runtime.events import EventBus
from marrow.runtime.isolation import run_isolated
from marrow.runtime.kernel import RuntimeKernel
from marrow.runtime.plugins import PluginManager, PluginManifest
from marrow.runtime.repro import verify_reproducibility
from marrow.runtime.scheduler import Scheduler, SimulatedClock
from marrow.runtime.transactions import TransactionCoordinator
from marrow.storage import atomic_write_text


def _bench_checkpoint_cache(n_files=50, rounds=6, file_bytes=32768):
    with tempfile.TemporaryDirectory() as td:
        old_d, old_s = os.environ.get("MARROW_DATA"), os.environ.get("MARROW_SANDBOX")
        os.environ["MARROW_DATA"] = str(Path(td) / "data")
        os.environ["MARROW_SANDBOX"] = str(Path(td) / "sbx")
        try:
            sbx = Path(os.environ["MARROW_SANDBOX"])
            sbx.mkdir(parents=True, exist_ok=True)
            chunk = b"x" * int(file_bytes)
            for i in range(n_files):
                (sbx / f"f_{i:03d}.bin").write_bytes(chunk + f"-{i}".encode("ascii"))
            state = State({"curiosity": 0.5, "safety": 0.8, "energy": 0.3}, "mem:b", {}, [], 0, 7)

            # Uncached full tree hashing baseline
            checkpoint._STAT_CACHE_ENABLED = False
            checkpoint._STAT_CACHE.clear()
            t0 = time.monotonic()
            for _ in range(rounds):
                checkpoint.save(state)
            uncached_s = max(1e-9, time.monotonic() - t0)

            # Warm stat-cached hashing
            checkpoint._STAT_CACHE_ENABLED = True
            checkpoint._STAT_CACHE.clear()
            checkpoint.save(state)  # prime cache once
            t1 = time.monotonic()
            for _ in range(rounds):
                checkpoint.save(state)
            cached_s = max(1e-9, time.monotonic() - t1)

            # Incremental rollback latency check
            cp_id = checkpoint.save(state)
            (sbx / "extra_dirty.txt").write_text("dirty", encoding="utf-8")
            t2 = time.monotonic()
            rollback.undo(cp_id)
            rollback_s = max(1e-9, time.monotonic() - t2)
        finally:
            checkpoint._STAT_CACHE_ENABLED = True
            checkpoint._STAT_CACHE.clear()
            if old_d is None:
                os.environ.pop("MARROW_DATA", None)
            else:
                os.environ["MARROW_DATA"] = old_d
            if old_s is None:
                os.environ.pop("MARROW_SANDBOX", None)
            else:
                os.environ["MARROW_SANDBOX"] = old_s
    return {
        "n_files": n_files,
        "rounds": rounds,
        "uncached_save_ms_avg": round(1000.0 * uncached_s / rounds, 3),
        "cached_save_ms_avg": round(1000.0 * cached_s / rounds, 3),
        "speedup_ratio": round(uncached_s / cached_s, 2),
        "rollback_ms": round(1000.0 * rollback_s, 3),
    }


def _bench_events_and_scheduler(n_events=1000, n_tasks=500):
    with tempfile.TemporaryDirectory() as td:
        bus = EventBus(log_path=Path(td) / "events.jsonl", max_queue=n_events)
        seen = [0]
        bus.subscribe("bench.*", lambda ev: seen.__setitem__(0, seen[0] + 1))
        t0 = time.monotonic()
        for i in range(n_events):
            bus.publish("bench.tick", {"i": i})
        ev_s = max(1e-9, time.monotonic() - t0)

    sched = Scheduler(clock=SimulatedClock(0.0))
    ran = [0]
    t1 = time.monotonic()
    for i in range(n_tasks):
        sched.schedule(lambda: ran.__setitem__(0, ran[0] + 1), name=f"t{i}", priority=i % 5)
    sched.run_until(max_tasks=n_tasks + 10)
    sched_s = max(1e-9, time.monotonic() - t1)

    p_sched = Scheduler(clock=SimulatedClock(0.0))
    wave_n = min(n_tasks, 64)
    for i in range(wave_n):
        p_sched.schedule(lambda val=i: val * 2, name=f"w{i}", priority=i % 4)
    t2 = time.monotonic()
    while p_sched._tasks:
        p_sched.run_parallel_wave(max_workers=4)
    wave_s = max(1e-9, time.monotonic() - t2)
    return {
        "n_events": n_events,
        "events_per_sec": round(n_events / ev_s, 1),
        "n_tasks": n_tasks,
        "tasks_per_sec": round(n_tasks / sched_s, 1),
        "parallel_wave_tasks": wave_n,
        "parallel_wave_tasks_per_sec": round(wave_n / wave_s, 1),
    }


def _bench_2pc_and_isolation():
    with tempfile.TemporaryDirectory() as td:
        d_root = Path(td) / "data"
        s_root = Path(td) / "sbx"
        with open_store(d_root / "marrow.db") as store:
            coord = TransactionCoordinator(d_root, s_root, store=store)
            st0 = State({"curiosity": 0.5, "safety": 0.9, "energy": 0.4}, "mem:1", {}, [], 0, 7)
            st1 = State({"curiosity": 0.5, "safety": 0.9, "energy": 0.4}, "mem:1", {}, [], 1, 7)
            t0 = time.monotonic()
            intent = coord.begin(st0)
            store.log_episode({"session_id": "s1", "tick": 1, "env_id": "b", "action": "noop"})
            (s_root / "artifact.txt").write_text("ok", encoding="utf-8")
            coord.commit(intent, st1, lambda s: atomic_write_text(d_root / "state.json", json.dumps(s.__dict__)))
            commit_ms = round(1000.0 * (time.monotonic() - t0), 3)

            t1 = time.monotonic()
            intent2 = coord.begin(st1)
            store.log_episode({"session_id": "s1", "tick": 2, "env_id": "b", "action": "bad"})
            (s_root / "bad.txt").write_text("corrupt", encoding="utf-8")
            coord.abort(intent2)
            abort_ms = round(1000.0 * (time.monotonic() - t1), 3)

        old_s = os.environ.get("MARROW_SANDBOX")
        os.environ["MARROW_SANDBOX"] = str(s_root)
        try:
            t2 = time.monotonic()
            iso = run_isolated([sys.executable, "-B", "-E", "-s", "-c", "print(42)"], timeout=5.0, memory_mb=256)
            iso_ms = round(1000.0 * (time.monotonic() - t2), 3)
        finally:
            if old_s is None:
                os.environ.pop("MARROW_SANDBOX", None)
            else:
                os.environ["MARROW_SANDBOX"] = old_s

    pm = PluginManager(allowed_permissions=("telemetry.read",))
    pm.register(PluginManifest("probe", permissions=("telemetry.read",), hooks={"ping": lambda d: d.get("x", 1)}))

    def _sim_run(seed):
        sc = Scheduler(clock=SimulatedClock(0.0))
        out = []
        sc.schedule(lambda rng: out.append(rng.pick([1, 2, 3, 4])), name="a", seed=seed, priority=1)
        sc.schedule(lambda rng: out.append(rng.pick([1, 2, 3, 4])), name="b", seed=seed, priority=2)
        sc.run_until()
        return out

    repro = verify_reproducibility(_sim_run, seed=20261207, repeats=2)
    with tempfile.TemporaryDirectory() as td_kern:
        k_data, k_sbx = Path(td_kern) / "data", Path(td_kern) / "sbx"
        with RuntimeKernel(k_data, k_sbx, seed=7) as kern:
            st0 = kern.load_or_init_state()
            tk0 = time.monotonic()
            kern.run_legacy_tick(st0)
            legacy_tick_ms = round(1000.0 * (time.monotonic() - tk0), 3)
    return {
        "two_phase_commit_ms": commit_ms,
        "two_phase_abort_ms": abort_ms,
        "isolated_subprocess_ms": iso_ms,
        "isolated_ok": iso["ok"],
        "isolation_level": iso["isolation_level"],
        "kernel_legacy_tick_ms": legacy_tick_ms,
        "plugin_dispatch_ok": pm.dispatch_hook("ping", {"x": 7})["results"][0]["result"] == 7,
        "bit_exact_reproducible": repro["reproducible"],
    }


def run_benchmarks(n_files=50, n_events=500, n_tasks=300):
    """Run all Phase 1 micro/macro runtime benchmarks and return JSON report."""
    return {
        "checkpoint_stat_cache": _bench_checkpoint_cache(n_files=n_files, rounds=6),
        "events_and_scheduler": _bench_events_and_scheduler(n_events=n_events, n_tasks=n_tasks),
        "two_phase_isolation_and_repro": _bench_2pc_and_isolation(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run MARROW Phase 1 Core Runtime benchmarks.")
    parser.add_argument("--json", action="store_true")
    parser.parse_args(argv)
    report = run_benchmarks()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
