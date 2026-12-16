"""Measure durable action-journal cost for bounded no-op adapter workloads."""

import json
import statistics
import tempfile
import time
from pathlib import Path

from marrow.memory.sqlite_store import open_store
from marrow.runtime.actions import ActionExecutor, ActionRequest


class _NoopAdapter:
    adapter_id = "benchmark.noop.v1"
    effect_guarantee = "irreversible"

    def dispatch(self, request: ActionRequest):
        return {"action_id": request.action_id}


def _file_bytes(path):
    return sum(
        candidate.stat().st_size
        for candidate in path.parent.glob(path.name + "*")
        if candidate.is_file()
    )


def run_study(action_counts=(1, 100, 1000), repeats=3):
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
        raise ValueError("repeats must be an integer >= 1")
    rows = []
    for action_count in action_counts:
        if (
            not isinstance(action_count, int)
            or isinstance(action_count, bool)
            or action_count < 1
        ):
            raise ValueError("action_counts must contain integers >= 1")
        elapsed = []
        sizes = []
        for repeat in range(repeats):
            with tempfile.TemporaryDirectory(prefix="marrow-actions-") as tmp:
                db_path = Path(tmp) / "action_journal.db"
                store = open_store(db_path)
                executor = ActionExecutor(store)
                executor.register(_NoopAdapter())
                scope_id = f"study-scope-{repeat}"
                executor.begin_episode(scope_id, "benchmark.noop.v1", {"repeat": repeat})
                try:
                    started = time.perf_counter()
                    for index in range(action_count):
                        executor.execute(
                            f"study-{repeat}-{index}",
                            "benchmark.noop.v1",
                            {"index": index, "episode_scope_id": scope_id},
                        )
                    elapsed.append(time.perf_counter() - started)
                    intents = store.list_action_intents(limit=action_count)
                    integrity = store.integrity_check()
                    if (
                        len(intents) != action_count
                        or any(row["status"] != "ACKNOWLEDGED" for row in intents)
                        or any(row["episode_scope_id"] != scope_id for row in intents)
                        or not integrity["ok"]
                    ):
                        raise RuntimeError(
                            "benchmark workload failed action-status or SQLite integrity checks"
                        )
                    executor.complete_episode(scope_id, {"actions": action_count})
                    if store.get_episode_scope(scope_id)["status"] != "COMPLETED":
                        raise RuntimeError("benchmark episode scope failed to complete")
                finally:
                    store.close()
                sizes.append(_file_bytes(db_path))
        rows.append({
            "actions": action_count,
            "median_seconds": statistics.median(elapsed),
            "median_ms_per_action": (
                1000.0 * statistics.median(elapsed) / action_count
            ),
            "median_database_and_wal_bytes": int(statistics.median(sizes)),
            "verified_acknowledged_actions": action_count,
            "sqlite_integrity": "ok",
            "samples_seconds": elapsed,
        })
    return {
        "study": "durable_action_lifecycle",
        "repeats": repeats,
        "measurements": rows,
        "notes": [
            "No-op adapter; measures local serialization, SQLite durable commits, and journal writes.",
            "Same-host filesystem cache and storage behavior; not a hardware power-loss test.",
            "No external-device latency or reconciliation workload is represented.",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(run_study(), indent=2, sort_keys=True))
