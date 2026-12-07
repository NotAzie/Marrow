"""Unified isolated RuntimeKernel composing State, SQLite, 2PC, EventBus, Scheduler, Plugins, Telemetry, and `run_tick`. Contract: contracts/runtime/kernel.md"""

import json
from pathlib import Path

from marrow.core.state import State
from marrow.core.tick import run_tick
from marrow.memory.sqlite_store import open_store
from marrow.runtime.events import EventBus
from marrow.runtime.plugins import PluginManager
from marrow.runtime.scheduler import Scheduler, SimulatedClock, split_seed
from marrow.runtime.telemetry import MetricsRegistry, StructuredLogger, Tracer
from marrow.runtime.transactions import TransactionCoordinator, _root_env
from marrow.runtime.versioning import STATE_SCHEMA_VERSION, migrate_state_payload, state_digest
from marrow.storage import atomic_write_text, mkdir_durable


class RuntimeKernel:
    """Self-contained, multi-instance, crash-recoverable, event-sourced Phase 1 Core Runtime."""

    def __init__(
        self,
        data_root,
        sandbox_root,
        seed=7,
        use_sim_clock=True,
        allowed_permissions=("telemetry.read", "event.emit", "task.schedule"),
    ):
        self.data_root = Path(data_root)
        self.sandbox_root = Path(sandbox_root)
        self.seed = int(seed)
        mkdir_durable(self.data_root)
        mkdir_durable(self.sandbox_root)

        self.clock = SimulatedClock(0.0) if use_sim_clock else None
        self.metrics = MetricsRegistry()
        self.logger = StructuredLogger(log_path=self.data_root / "runtime.jsonl")
        self.tracer = Tracer(clock=self.clock, metrics=self.metrics)
        self.events = EventBus(log_path=self.data_root / "events.jsonl", clock=self.clock)
        self.scheduler = Scheduler(clock=self.clock)
        self.plugins = PluginManager(allowed_permissions=allowed_permissions)
        self.store = open_store(self.data_root / "marrow.db")
        self.coordinator = TransactionCoordinator(self.data_root, self.sandbox_root, store=self.store)
        self._state_path = self.data_root / "state.json"

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        self.store.close()

    def load_or_init_state(self, default_drives=None):
        """Recover any incomplete 2PC transaction, then load or initialize durable `State`."""
        rec = self.coordinator.recover(state_writer=self._write_state)
        if rec["status"] != "clean":
            self.logger.log("WARN", "kernel", f"Crash recovery executed: {rec['status']}", fields={"status": rec["status"]})
            self.events.publish("runtime.recovered", {"status": rec["status"]})
        if self._state_path.is_file():
            payload = json.loads(self._state_path.read_text(encoding="utf-8"))
            return migrate_state_payload(payload)
        drives = dict(default_drives or {"curiosity": 0.6, "safety": 0.9, "energy": 0.4})
        state = State(drives=drives, memory_ref=f"mem:{self.seed}", self_model={}, goal_queue=[], tick=0, seed=self.seed)
        self._write_state(state)
        return state

    def _write_state(self, state):
        payload = {
            "schema_version": STATE_SCHEMA_VERSION,
            "drives": state.drives,
            "memory_ref": state.memory_ref,
            "self_model": state.self_model,
            "goal_queue": state.goal_queue,
            "tick": state.tick,
            "seed": state.seed,
        }
        atomic_write_text(self._state_path, json.dumps(payload, sort_keys=True, allow_nan=False))

    def step_transaction(self, state, work_fn, name="tick"):
        """Execute `work_fn(state, kernel_ctx)` inside a coordinated 2PC transaction + trace span + hooks."""
        with self.tracer.start_span(f"kernel.{name}", attributes={"tick": state.tick}) as span:
            intent = self.coordinator.begin(state)
            self.events.publish(
                f"runtime.{name}.begin",
                {"tick": state.tick, "txn_id": intent["txn_id"]},
                trace_id=span["trace_id"],
                span_id=span["span_id"],
            )
            self.plugins.dispatch_hook("before_step", {"tick": state.tick, "name": name})
            try:
                step_seed = split_seed(self.seed, name, state.tick)
                next_state = work_fn(state, {"seed": step_seed, "trace_id": span["trace_id"], "span_id": span["span_id"]})
                if not isinstance(next_state, State):
                    raise TypeError("work_fn must return a State")
                self.coordinator.commit(intent, next_state, state_writer=self._write_state)
            except BaseException as exc:
                self.coordinator.abort(intent)
                self.metrics.inc(f"kernel.{name}.aborts", 1)
                self.logger.log("ERROR", "kernel", f"Aborted {name}: {exc}", trace_id=span["trace_id"], span_id=span["span_id"])
                self.events.publish(
                    f"runtime.{name}.aborted",
                    {"tick": state.tick, "error": str(exc)},
                    trace_id=span["trace_id"],
                    span_id=span["span_id"],
                )
                raise
            self.plugins.dispatch_hook("after_step", {"tick": next_state.tick, "name": name, "digest": state_digest(next_state)})
            self.metrics.inc(f"kernel.{name}.commits", 1)
            self.events.publish(
                f"runtime.{name}.committed",
                {"tick": next_state.tick, "digest": state_digest(next_state)},
                trace_id=span["trace_id"],
                span_id=span["span_id"],
            )
            return next_state

    def run_legacy_tick(self, state):
        """Execute core MARROW `run_tick(state)` inside this kernel's isolated roots, 2PC, events, and spans."""
        def _exec_tick(cur_state, _ctx):
            with _root_env(self.data_root, self.sandbox_root):
                return run_tick(cur_state)

        return self.step_transaction(state, _exec_tick, name="legacy_tick")

    def status(self):
        return {
            "seed": self.seed,
            "data_root": str(self.data_root),
            "sandbox_root": str(self.sandbox_root),
            "db_schema_version": self.store.schema_version(),
            "db_integrity": self.store.integrity_check()["ok"],
            "scheduler": self.scheduler.status(),
            "plugins": self.plugins.status(),
            "dead_letters": len(self.events.dead_letters()),
        }
