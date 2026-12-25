"""Comprehensive Phase 1 Core Runtime tests: unit, integration, adversarial, stress, crash recovery, profiling, and benchmarking."""

import contextlib
import io
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from marrow.core.state import State
from marrow.hands import checkpoint
from marrow.main import main as marrow_main
from marrow.memory.sqlite_store import DB_SCHEMA_VERSION, open_store
from marrow.runtime.bench import run_benchmarks
from marrow.runtime.actions import ActionOutcomeUnknown
from marrow.runtime.diagnostics import (
    bisect_checkpoints,
    diff_checkpoints,
    export_debug_bundle,
    profile_callable,
    verify_event_replay,
)
from marrow.runtime.events import EventBus
from marrow.runtime.isolation import SandboxQuota, kernel_isolation_capabilities, run_isolated
from marrow.runtime.kernel import RuntimeKernel
from marrow.runtime.plugins import PluginManager, PluginManifest
from marrow.runtime.repro import capture_manifest, verify_reproducibility
from marrow.runtime.scheduler import Scheduler, SimulatedClock, split_seed
from marrow.runtime.telemetry import MetricsRegistry, StructuredLogger, Tracer
from marrow.runtime.transactions import TransactionCoordinator, _root_env
from marrow.runtime.versioning import (
    STATE_SCHEMA_VERSION,
    compare_and_swap,
    compatible_version,
    diff_states,
    migrate_state_payload,
    parse_semver,
    state_digest,
)


class TestVersioningAndState(unittest.TestCase):
    def test_semver_migration_diff_and_cas(self):
        self.assertEqual(parse_semver("1.2.3"), (1, 2, 3))
        self.assertTrue(compatible_version(">=1.0.0,<2.0.0", "1.4.0"))
        self.assertTrue(compatible_version("^1.0.0", "1.9.9"))
        self.assertFalse(compatible_version("^1.0.0", "2.0.0"))
        with self.assertRaises(ValueError):
            parse_semver("1.2")

        legacy = {
            "drives": {"curiosity": 0.5, "safety": 0.9, "energy": 0.4},
            "memory_ref": "mem:1",
            "self_model": {"mode": "boot"},
            "goal_queue": [],
            "tick": 0,
            "seed": 7,
        }
        s0 = migrate_state_payload(legacy)
        self.assertIsInstance(s0, State)
        with self.assertRaises(ValueError):
            migrate_state_payload({**legacy, "schema_version": STATE_SCHEMA_VERSION + 1})

        s1 = State({"curiosity": 0.6, "safety": 0.9, "energy": 0.4}, "mem:1", {"mode": "run"}, [], 1, 7)
        d = diff_states(s0, s1)
        self.assertTrue(d["changed"])
        self.assertIn("tick", d["fields"])
        self.assertIn("drives", d["fields"])

        slot = [s0]
        stale = compare_and_swap(lambda: slot[0], lambda v: slot.__setitem__(0, v), "wrong-digest", lambda s: s1)
        self.assertFalse(stale["committed"])
        self.assertEqual(stale["reason"], "cas_mismatch")
        ok = compare_and_swap(lambda: slot[0], lambda v: slot.__setitem__(0, v), state_digest(s0), lambda s: s1)
        self.assertTrue(ok["committed"])
        self.assertEqual(slot[0].tick, 1)


class TestEventBusAndTelemetry(unittest.TestCase):
    def test_event_history_limit_zero_is_empty_and_invalid_limits_fail(self):
        bus = EventBus()
        for _ in range(3):
            bus.publish("history.event")

        self.assertEqual(bus.history(limit=0), [])
        self.assertEqual([event["seq"] for event in bus.history(limit=2)], [2, 3])
        for limit in (-1, True, 1.5, "1"):
            with self.subTest(limit=limit):
                with self.assertRaisesRegex(ValueError, "history limit"):
                    bus.history(limit=limit)
        with self.assertRaisesRegex(ValueError, "topic_pattern"):
            bus.history(topic_pattern=None)

    def test_event_replay_validates_handler_pattern_and_sequence_before_read(self):
        bus = EventBus()
        bus.publish("replay.event")
        for from_seq in (-1, True, 1.5, "1"):
            with self.subTest(from_seq=from_seq):
                with self.assertRaisesRegex(ValueError, "from_seq"):
                    bus.replay(lambda _event: None, from_seq=from_seq)
        with self.assertRaisesRegex(ValueError, "pattern"):
            bus.replay(lambda _event: None, pattern=None)
        for handler in (None, "not-callable"):
            with self.subTest(handler=handler):
                with self.assertRaisesRegex(ValueError, "handler"):
                    bus.replay(handler)

        seen = []
        self.assertEqual(bus.replay(lambda event: seen.append(event.seq), from_seq=0), 1)
        self.assertEqual(seen, [1])

    def test_logger_and_tracer_limits_handle_zero_and_reject_invalid_types(self):
        logger = StructuredLogger()
        logger.log("INFO", "limits", "record")
        for limit in (-1, True, 1.5, "1"):
            with self.subTest(component="logger tail", limit=limit):
                with self.assertRaisesRegex(ValueError, "tail limit"):
                    logger.tail(n=limit)
        self.assertEqual(logger.tail(n=0), [])
        self.assertEqual(len(logger.tail(n=1)), 1)

        tracer = Tracer()
        with tracer.start_span("record"):
            pass
        for limit in (-1, True, 1.5, "1"):
            with self.subTest(component="tracer spans", limit=limit):
                with self.assertRaisesRegex(ValueError, "span limit"):
                    tracer.spans(limit=limit)
        self.assertEqual(tracer.spans(limit=0), [])
        self.assertEqual(len(tracer.spans(limit=1)), 1)

        for capacity in (-1, True, 1.5, "1"):
            with self.subTest(component="tracer capacity", capacity=capacity):
                with self.assertRaisesRegex(ValueError, "max_spans"):
                    Tracer(max_spans=capacity)
        empty_tracer = Tracer(max_spans=0)
        with empty_tracer.start_span("not-retained"):
            pass
        self.assertEqual(empty_tracer.spans(), [])

    def test_subscriber_priority_requires_integer_and_preserves_order(self):
        bus = EventBus()
        observed = []
        for priority in (True, 1.5, "1"):
            with self.subTest(priority=priority):
                with self.assertRaisesRegex(ValueError, "priority"):
                    bus.subscribe("ordered", lambda _event: None, priority=priority)

        bus.subscribe("ordered", lambda _event: observed.append("low"), priority=-1)
        bus.subscribe("ordered", lambda _event: observed.append("high"), priority=2)
        bus.publish("ordered")
        self.assertEqual(observed, ["low", "high"])

    def test_event_and_logger_buffer_limits_require_integer_types(self):
        for value in (True, 1.5, "2", 0):
            with self.subTest(component="event", value=value):
                with self.assertRaisesRegex(ValueError, "max_queue"):
                    EventBus(max_queue=value)
        for value in (True, 1.5, "2", 0):
            with self.subTest(component="logger ring", value=value):
                with self.assertRaisesRegex(ValueError, "ring_size"):
                    StructuredLogger(ring_size=value)
        for value in (True, 255.5, "256", 255):
            with self.subTest(component="logger bytes", value=value):
                with self.assertRaisesRegex(ValueError, "max_bytes"):
                    StructuredLogger(max_bytes=value)

        self.assertEqual(EventBus(max_queue=1).max_queue, 1)
        logger = StructuredLogger(ring_size=1, max_bytes=256)
        self.assertEqual((logger.ring_size, logger.max_bytes), (1, 256))

    def test_histogram_capacity_is_validated_at_registry_creation(self):
        for capacity in (-1, True, 1.5, "2"):
            with self.subTest(capacity=capacity):
                with self.assertRaisesRegex(ValueError, "max_hist_samples"):
                    MetricsRegistry(max_hist_samples=capacity)

        registry = MetricsRegistry(max_hist_samples=0)
        registry.observe("disabled", 1.0)
        self.assertEqual(registry.snapshot()["histograms"]["disabled"]["count"], 0)

    def test_metric_counters_reject_non_finite_inputs_and_totals(self):
        registry = MetricsRegistry()
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=repr(value)):
                with self.assertRaisesRegex(ValueError, "counter increment"):
                    registry.inc("invalid", value)

        self.assertEqual(registry.snapshot()["counters"], {})
        registry.inc("large", 1e308)
        with self.assertRaisesRegex(ValueError, "counter total"):
            registry.inc("large", 1e308)
        self.assertEqual(registry.snapshot()["counters"]["large"], 1e308)

    def test_metric_gauges_and_histograms_reject_unrepresentable_integers(self):
        registry = MetricsRegistry()
        for operation, name in (
            (registry.set_gauge, "gauge value"),
            (registry.observe, "histogram sample"),
        ):
            with self.subTest(operation=operation.__name__):
                with self.assertRaisesRegex(ValueError, name):
                    operation("large", 10**1000)
        self.assertEqual(registry.snapshot(), {
            "counters": {},
            "gauges": {},
            "histograms": {},
        })

    def test_histogram_mean_stays_finite_for_extreme_finite_samples(self):
        import math

        registry = MetricsRegistry()
        largest = 1.7e308
        smallest = 5e-324
        for value in (largest, largest, -largest, largest):
            registry.observe("samples", value)
        registry.observe("mixed", largest)
        registry.observe("mixed", -largest)
        registry.observe("subnormal", smallest)
        registry.observe("subnormal", smallest)

        mean = registry.snapshot()["histograms"]["samples"]["mean"]
        self.assertTrue(math.isfinite(mean))
        self.assertAlmostEqual(mean / largest, 0.5, places=14)
        self.assertEqual(registry.snapshot()["histograms"]["mixed"]["mean"], 0.0)
        self.assertEqual(
            registry.snapshot()["histograms"]["subnormal"]["mean"],
            smallest,
        )

    def test_integer_metric_counters_remain_exact_above_float_precision(self):
        registry = MetricsRegistry()
        expected = 2**53

        registry.inc("events", expected)
        registry.inc("events", 1)

        self.assertEqual(registry.snapshot()["counters"]["events"], expected + 1)

    def test_concurrent_publish_callbacks_follow_sequence_order(self):
        import threading

        bus = EventBus()
        first_callback_entered = threading.Event()
        release_first_callback = threading.Event()
        second_publisher_started = threading.Event()
        second_publisher_finished = threading.Event()
        dispatched = []
        second_events = []

        def handler(event):
            if event.seq == 1:
                first_callback_entered.set()
                if not release_first_callback.wait(5):
                    raise TimeoutError("test did not release first callback")
            dispatched.append(event.seq)

        bus.subscribe("ordered.event", handler)
        first_publisher = threading.Thread(
            target=lambda: bus.publish("ordered.event")
        )
        first_publisher.start()

        def publish_second():
            second_publisher_started.set()
            second_events.append(bus.publish("ordered.event"))
            second_publisher_finished.set()

        second_publisher = threading.Thread(target=publish_second)
        try:
            self.assertTrue(
                first_callback_entered.wait(5),
                "first event callback did not start",
            )
            second_publisher.start()
            self.assertTrue(
                second_publisher_started.wait(5),
                "second publisher did not start",
            )
            self.assertFalse(second_publisher_finished.wait(0.05))
            self.assertEqual(dispatched, [])
        finally:
            release_first_callback.set()
            first_publisher.join(5)
            if second_publisher.ident is not None:
                second_publisher.join(5)

        self.assertFalse(first_publisher.is_alive())
        self.assertFalse(second_publisher.is_alive())
        self.assertEqual(second_events[0].seq, 2)
        self.assertEqual(dispatched, [1, 2])

    def test_concurrent_publish_stress_keeps_callback_sequence_order(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        workers = 12
        per_worker = 40
        bus = EventBus()
        start = threading.Barrier(workers)
        dispatched = []
        bus.subscribe("stress.event", lambda event: dispatched.append(event.seq))

        def publish_batch(worker):
            start.wait(timeout=5)
            for index in range(per_worker):
                bus.publish("stress.event", {"worker": worker, "index": index})

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(publish_batch, range(workers)))

        self.assertEqual(len(dispatched), workers * per_worker)
        self.assertEqual(dispatched, list(range(1, workers * per_worker + 1)))

    def test_callback_can_publish_recursively(self):
        bus = EventBus()
        dispatched = []
        nested_events = []

        def first_handler(event):
            dispatched.append(("first", event.seq))
            if event.seq == 1:
                nested_events.append(bus.publish("nested.event"))

        def second_handler(event):
            dispatched.append(("second", event.seq))

        bus.subscribe("*.event", first_handler, priority=0)
        bus.subscribe("*.event", second_handler, priority=1)
        published = bus.publish("outer.event")

        self.assertEqual(published.seq, 1)
        self.assertEqual(nested_events[0].seq, 2)
        self.assertEqual(
            dispatched,
            [("first", 1), ("second", 1), ("first", 2), ("second", 2)],
        )

    def test_reentrant_dispatch_queue_is_bounded(self):
        bus = EventBus(max_queue=1)
        dispatched = []

        def handler(event):
            dispatched.append(event.seq)
            if event.seq == 1:
                bus.publish("nested.one")
                bus.publish("nested.two")

        bus.subscribe("*", handler)
        bus.publish("outer")

        self.assertEqual(dispatched, [1, 2])
        self.assertEqual(len(bus.dead_letters()), 1)
        self.assertIn("reached max_queue", bus.dead_letters()[0]["error"])
        self.assertEqual(bus.dead_letter_dropped_count(), 0)

    def test_dead_letter_retention_is_bounded_and_reports_dropped_count(self):
        bus = EventBus(max_queue=3)

        def failing_handler(_event):
            raise RuntimeError("handler failed")

        bus.subscribe("failure.event", failing_handler)
        for index in range(10):
            bus.publish("failure.event", {"index": index})

        records = bus.dead_letters()
        self.assertEqual([record["seq"] for record in records], [8, 9, 10])
        self.assertEqual(bus.dead_letter_dropped_count(), 7)

    def test_logger_record_copies_cannot_mutate_ring_buffer(self):
        logger = StructuredLogger()
        fields = {"nested": {"value": "original"}}

        returned = logger.log("INFO", "copy-test", "record", fields=fields)
        returned["fields"]["nested"]["value"] = "changed by caller"
        fields["nested"]["value"] = "changed by input owner"
        first_read = logger.tail()[0]
        first_read["fields"]["nested"]["value"] = "changed by tail caller"

        self.assertEqual(
            logger.tail()[0]["fields"]["nested"]["value"],
            "original",
        )

    def test_logger_rejects_non_json_records_consistently_before_state_change(self):
        invalid_records = (
            {"fields": {"value": float("nan")}},
            {"ts": float("inf")},
            {"fields": {"value": object()}},
        )
        for invalid in invalid_records:
            with self.subTest(invalid=tuple(invalid)):
                with tempfile.TemporaryDirectory() as td:
                    for log_path in (None, Path(td) / "invalid-record.jsonl"):
                        logger = StructuredLogger(log_path=log_path)
                        with self.assertRaises((TypeError, ValueError)):
                            logger.log(
                                "INFO",
                                "validation",
                                "invalid",
                                fields=invalid.get("fields"),
                                ts=invalid.get("ts"),
                            )
                        self.assertEqual(logger.tail(), [])
                        record = logger.log("INFO", "validation", "valid")
                        self.assertEqual(record["seq"], 1)
                        if log_path is not None:
                            self.assertEqual(
                                [
                                    json.loads(line)["seq"]
                                    for line in log_path.read_text().splitlines()
                                ],
                                [1],
                            )

    def test_logger_redacts_common_credential_key_variants_before_persisting(self):
        fields = {
            "access_token": "credential-access",
            "refreshToken": "credential-refresh",
            "client_secret": "credential-client",
            "apiKey": "credential-api",
            "privateKey": "credential-private",
            "sessionId": "credential-session",
            "tokenizer": "ordinary-label",
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "runtime.jsonl"
            logger = StructuredLogger(log_path=path)
            record = logger.log("INFO", "auth", "credentials", fields=fields)
            stored = json.loads(path.read_text(encoding="utf-8"))["fields"]

        for key in (
            "access_token",
            "refreshToken",
            "client_secret",
            "apiKey",
            "privateKey",
            "sessionId",
        ):
            self.assertEqual(stored[key], "[REDACTED]")
            self.assertEqual(record["fields"][key], "[REDACTED]")
        self.assertEqual(stored["tokenizer"], "ordinary-label")
        serialized = json.dumps(stored)
        for secret in fields.values():
            if secret != "ordinary-label":
                self.assertNotIn(secret, serialized)

    def test_logger_custom_redaction_markers_match_camel_case(self):
        logger = StructuredLogger(redact_keys=("user id",))
        record = logger.log(
            "INFO",
            "custom-redaction",
            "record",
            fields={"userId": "sensitive-id", "token": "custom-policy"},
        )

        self.assertEqual(record["fields"]["userId"], "[REDACTED]")
        self.assertEqual(record["fields"]["token"], "custom-policy")

    def test_logger_custom_redaction_marker_accepts_string_and_rejects_malformed_config(self):
        logger = StructuredLogger(redact_keys="token")
        record = logger.log(
            "INFO",
            "custom-redaction",
            "record",
            fields={"access_token": "credential", "ordinary": "visible"},
        )
        self.assertEqual(record["fields"]["access_token"], "[REDACTED]")
        self.assertEqual(record["fields"]["ordinary"], "visible")

        for keys in (None, ("",), ("---",), (1,)):
            with self.subTest(keys=keys):
                with self.assertRaisesRegex(ValueError, "redact_keys"):
                    StructuredLogger(redact_keys=keys)

    def test_metrics_registry_preserves_concurrent_updates_and_snapshots(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        workers = 32
        iterations = 1_000
        registry = MetricsRegistry(max_hist_samples=16)
        start = threading.Barrier(workers + 1)
        original_switch_interval = sys.getswitchinterval()

        def update_metrics(worker):
            start.wait(timeout=5)
            for value in range(iterations):
                registry.inc("updates")
                if value == 0:
                    registry.set_gauge(f"worker.{worker}", value)
                    registry.observe(f"latency.{worker}", value)
                if value % 100 == 0:
                    registry.snapshot()

        try:
            sys.setswitchinterval(1e-6)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(update_metrics, worker) for worker in range(workers)]
                start.wait(timeout=5)
                for future in futures:
                    future.result()
        finally:
            sys.setswitchinterval(original_switch_interval)

        snapshot = registry.snapshot()
        self.assertEqual(snapshot["counters"]["updates"], workers * iterations)
        self.assertEqual(len(snapshot["gauges"]), workers)
        self.assertEqual(len(snapshot["histograms"]), workers)
        self.assertTrue(all(item["count"] == 1 for item in snapshot["histograms"].values()))

    def test_tracer_nesting_isolated_between_threads(self):
        import threading

        tracer = Tracer()
        first_entered = threading.Event()
        release_first = threading.Event()
        spans = {}

        def first_thread():
            with tracer.start_span("thread-a") as span:
                spans["a"] = span
                first_entered.set()
                if not release_first.wait(5):
                    raise TimeoutError("test did not release first span")

        def second_thread():
            if not first_entered.wait(5):
                raise TimeoutError("first span did not start")
            with tracer.start_span("thread-b") as parent:
                spans["b"] = parent
                with tracer.start_span("thread-b-child") as child:
                    spans["child"] = child

        first = threading.Thread(target=first_thread)
        second = threading.Thread(target=second_thread)
        first.start()
        second.start()
        try:
            second.join(5)
        finally:
            release_first.set()
            first.join(5)

        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertIsNone(spans["a"]["parent_span_id"])
        self.assertIsNone(spans["b"]["parent_span_id"])
        self.assertEqual(spans["child"]["parent_span_id"], spans["b"]["span_id"])
        self.assertEqual(len({span["span_id"] for span in spans.values()}), 3)

    def test_tracer_span_attribute_snapshots_are_detached(self):
        tracer = Tracer()
        attributes = {"nested": {"values": [1, 2]}}

        with tracer.start_span("snapshot", attributes=attributes) as span:
            pass

        attributes["nested"]["values"].append(3)
        span["attributes"]["nested"]["values"].append(4)
        snapshot = tracer.spans()[0]
        snapshot["attributes"]["nested"]["values"].append(5)

        self.assertEqual(
            tracer.spans()[0]["attributes"],
            {"nested": {"values": [1, 2]}},
        )

    def test_subscriber_payload_mutation_cannot_change_published_event(self):
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "events.jsonl"
            bus = EventBus(log_path=log_path)
            observed = []
            original = {"nested": {"value": "original"}}
            bus.subscribe(
                "event",
                lambda event: event.payload["nested"].update(value="changed"),
                priority=0,
            )
            bus.subscribe(
                "event",
                lambda event: observed.append(event.payload["nested"]["value"]),
                priority=1,
            )

            published = bus.publish("event", original)
            published.payload["nested"]["value"] = "returned event changed"
            records, corrupt = bus.read_log()

        self.assertEqual(observed, ["original"])
        self.assertEqual(published.payload, original)
        self.assertEqual(bus.history()[0]["payload"], original)
        self.assertEqual(records[0]["payload"], original)
        self.assertEqual(corrupt, 0)
        with self.assertRaises(AttributeError):
            published.topic = "mutated"

    def test_concurrent_subscriptions_are_unique_and_all_receive_published_event(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        bus = EventBus()
        workers = 16
        rounds = 30
        barriers = [threading.Barrier(workers) for _ in range(rounds)]
        delivered = []
        original_switch_interval = sys.getswitchinterval()

        def subscribe_worker(worker):
            ids = []
            for barrier in barriers:
                barrier.wait(timeout=5)
                ids.append(
                    bus.subscribe(
                        "stress.event",
                        lambda _event: delivered.append(worker),
                        priority=worker % 3,
                    )
                )
            return ids

        try:
            sys.setswitchinterval(1e-6)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                ids = [
                    sub_id
                    for worker_ids in pool.map(subscribe_worker, range(workers))
                    for sub_id in worker_ids
                ]
            bus.publish("stress.event")
            delivered_count = len(delivered)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                removed = list(pool.map(bus.unsubscribe, ids))
            bus.publish("stress.event")
        finally:
            sys.setswitchinterval(original_switch_interval)

        self.assertEqual(len(ids), workers * rounds)
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual(delivered_count, workers * rounds)
        self.assertTrue(all(removed))
        self.assertEqual(len(delivered), delivered_count)

    def test_concurrent_process_loggers_preserve_records_and_unique_sequences(self):
        script = (
            "import sys\n"
            "from marrow.runtime.telemetry import StructuredLogger\n"
            "logger = StructuredLogger(log_path=sys.argv[1], max_bytes=10_000_000)\n"
            "worker = int(sys.argv[2])\n"
            "for index in range(8):\n"
            "    logger.log('INFO', 'stress', f'{worker}-{index}')\n"
        )
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "runtime.jsonl"
            processes = [
                subprocess.Popen(
                    [sys.executable, "-c", script, str(log_path), str(worker)],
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
                for line in log_path.read_text(encoding="utf-8").splitlines()
            ]

        sequences = [record["seq"] for record in records]
        self.assertEqual(failures, [])
        self.assertEqual(len(records), 64)
        self.assertEqual(sequences, list(range(1, 65)))

    def test_concurrent_process_loggers_keep_rotated_sequences_monotonic(self):
        script = (
            "import sys\n"
            "from marrow.runtime.telemetry import StructuredLogger\n"
            "logger = StructuredLogger(log_path=sys.argv[1], max_bytes=512)\n"
            "worker = int(sys.argv[2])\n"
            "for index in range(8):\n"
            "    logger.log('INFO', 'stress', f'{worker}-{index}', fields={'payload': 'x' * 40})\n"
        )
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "runtime.jsonl"
            processes = [
                subprocess.Popen(
                    [sys.executable, "-c", script, str(log_path), str(worker)],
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
                for suffix in ("", ".1", ".2", ".3")
                for path in [Path(f"{log_path}{suffix}")]
                if path.is_file()
                for line in path.read_text(encoding="utf-8").splitlines()
            ]

        sequences = sorted(record["seq"] for record in records)
        self.assertEqual(failures, [])
        self.assertEqual(sequences[-1], 64)
        self.assertEqual(sequences, list(range(sequences[0], 65)))

    def test_concurrent_process_publishers_preserve_unique_ordered_sequences(self):
        script = (
            "import sys\n"
            "from marrow.runtime.events import EventBus\n"
            "bus = EventBus(log_path=sys.argv[1])\n"
            "worker = int(sys.argv[2])\n"
            "for index in range(8):\n"
            "    bus.publish('concurrent.event', {'worker': worker, 'index': index})\n"
        )
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "events.jsonl"
            processes = [
                subprocess.Popen(
                    [sys.executable, "-c", script, str(log_path), str(worker)],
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
            records, corrupt = EventBus(log_path=log_path).read_log()

        sequences = [record["seq"] for record in records]
        self.assertEqual(failures, [])
        self.assertEqual(corrupt, 0)
        self.assertEqual(len(records), 64)
        self.assertEqual(sequences, list(range(1, 65)))

    def test_publish_refuses_to_append_after_an_incomplete_tail_frame(self):
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "events.jsonl"
            bus = EventBus(log_path=log_path)
            bus.publish("event.initial")
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write('{"torn":')

            with self.assertRaisesRegex(RuntimeError, "incomplete frame"):
                bus.publish("event.after_torn_frame")

            self.assertTrue(log_path.read_text(encoding="utf-8").endswith('{"torn":'))

    def test_event_log_read_skips_valid_crc_frames_with_nonmonotonic_sequences(self):
        import zlib

        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "events.jsonl"
            bus = EventBus(log_path=log_path)
            bus.publish("event.first")
            bus.publish("event.second")
            frames = [
                json.loads(line)
                for line in log_path.read_text(encoding="utf-8").splitlines()
            ]
            frames[1]["event"]["seq"] = 1
            body = json.dumps(
                frames[1]["event"], sort_keys=True, allow_nan=False
            ).encode("utf-8")
            frames[1]["crc32"] = zlib.crc32(body) & 0xFFFFFFFF
            log_path.write_text(
                "".join(
                    json.dumps(frame, sort_keys=True) + "\n"
                    for frame in frames
                ),
                encoding="utf-8",
            )

            records, corrupt = EventBus(log_path=log_path).read_log()
            replayed = []
            replay_count = EventBus(log_path=log_path).replay(
                lambda event: replayed.append(event.seq)
            )

        self.assertEqual([record["seq"] for record in records], [1])
        self.assertEqual(corrupt, 1)
        self.assertEqual(replay_count, 1)
        self.assertEqual(replayed, [1])

    def test_event_bus_pubsub_dead_letter_and_crc_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "events.jsonl"
            bus = EventBus(log_path=log_path, max_queue=16)
            seen = []
            bus.subscribe("tick.*", lambda ev: seen.append((ev.seq, ev.topic)), priority=1)

            def _bad_handler(ev):
                raise RuntimeError("subscriber crashed")

            bus.subscribe("*", _bad_handler, priority=0)
            bus.publish("tick.start", {"step": 1}, trace_id="tr-1", span_id="sp-1")
            bus.publish("tick.end", {"step": 1}, trace_id="tr-1", span_id="sp-2")
            self.assertEqual(seen, [(1, "tick.start"), (2, "tick.end")])
            self.assertEqual(len(bus.dead_letters()), 2)

            # Corrupt CRC + torn partial line appended at tail (simulating crash mid-write).
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write('{"crc32": 999999, "event": {"seq": 3, "topic": "fake"}}\n')
                fh.write('{"crc32": 123, "event": {"unterminated\n')

            valid, corrupt = bus.read_log()
            self.assertEqual(corrupt, 2)
            self.assertEqual(len(valid), 2)

            replayed = []
            count = bus.replay(lambda ev: replayed.append(ev.topic), pattern="tick.*")
            self.assertEqual(count, 2)
            self.assertEqual(replayed, ["tick.start", "tick.end"])

    def test_logger_redaction_rotation_metrics_and_nested_spans(self):
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "runtime.jsonl"
            logger = StructuredLogger(log_path=log_path, ring_size=32, max_bytes=300)
            metrics = MetricsRegistry()
            clock = SimulatedClock(10.0)
            tracer = Tracer(clock=clock, metrics=metrics)

            with tracer.start_span("outer", attributes={"k": 1}) as outer:
                clock.advance_by(0.25)
                with tracer.start_span("inner") as inner:
                    clock.advance_by(0.50)
                    logger.log(
                        "INFO",
                        "auth",
                        "loaded config",
                        trace_id=inner["trace_id"],
                        span_id=inner["span_id"],
                        fields={
                            "api_key": "super-secret-value",
                            "mode": "safe",
                            "nested": ({"authorization": "tuple-secret"},),
                        },
                    )
            for i in range(12):
                logger.log("INFO", "spin", f"msg-{i}", fields={"payload": "z" * 40})
            self.assertTrue((Path(td) / "runtime.jsonl.1").is_file())
            first = logger.tail(n=20)[0]
            self.assertEqual(first["fields"]["api_key"], "[REDACTED]")
            self.assertEqual(
                first["fields"]["nested"],
                [{"authorization": "[REDACTED]"}],
            )
            disk_txt = log_path.read_text(encoding="utf-8") + (Path(td) / "runtime.jsonl.1").read_text(encoding="utf-8")
            self.assertNotIn("super-secret-value", disk_txt)
            self.assertNotIn("tuple-secret", disk_txt)

            snap = metrics.snapshot()
            self.assertAlmostEqual(snap["histograms"]["span.outer.seconds"]["mean"], 0.75, places=6)
            self.assertAlmostEqual(snap["histograms"]["span.inner.seconds"]["mean"], 0.50, places=6)
            self.assertEqual(tracer.spans()[-1]["span_id"], outer["span_id"])
            self.assertEqual(tracer.spans()[-2]["parent_span_id"], outer["span_id"])


class TestSchedulerPluginsAndDeterminism(unittest.TestCase):
    def test_scheduler_dag_edf_cron_retry_rate_limit_and_split_seed(self):
        clock = SimulatedClock(0.0)
        sched = Scheduler(clock=clock, rate_limit_per_sec=10.0, max_burst=10.0, age_boost_per_sec=0.5)
        order = []
        attempts = [0]

        def flaky():
            attempts[0] += 1
            if attempts[0] < 2:
                raise RuntimeError("transient")
            order.append("flaky_ok")
            return "recovered"

        t_dep = sched.schedule(flaky, name="root", priority=1, max_retries=2, backoff_base=0.5)
        t_child = sched.schedule(lambda: order.append("child"), name="child", priority=1, depends_on=(t_dep,))
        t_cancel = sched.schedule(lambda: order.append("never"), name="never", delay=5.0)
        self.assertTrue(sched.cancel(t_cancel))
        t_cron = sched.schedule(lambda: order.append("cron"), name="cron", delay=0.1, interval=1.0, priority=5)

        sched.run_until(end_time=2.5, max_tasks=50)
        self.assertIn("flaky_ok", order)
        self.assertIn("child", order)
        self.assertLess(order.index("flaky_ok"), order.index("child"))
        self.assertNotIn("never", order)
        self.assertGreaterEqual(order.count("cron"), 2)
        self.assertEqual(len({split_seed(7, "a", i) for i in range(20)}), 20)

    def test_plugins_permissions_dag_semver_and_circuit_breaker(self):
        pm = PluginManager(allowed_permissions=("telemetry.read", "event.emit"), api_version="1.0.0", failure_limit=2)
        with self.assertRaises(PermissionError):
            pm.register(PluginManifest("evil", permissions=("shell",)))
        with self.assertRaises(ValueError):
            pm.register(PluginManifest("old_api", api_requirement=">=2.0.0"))

        seq = []
        pm.register(PluginManifest("base", permissions=("telemetry.read",), hooks={"tick": lambda d: seq.append("base")}))
        pm.register(PluginManifest("ext", depends_on=("base",), hooks={"tick": lambda d: seq.append("ext")}))
        pm.dispatch_hook("tick", {})
        self.assertEqual(seq, ["base", "ext"])
        with self.assertRaises(RuntimeError):
            pm.unload("base")

        def crasher(_payload):
            raise ValueError("boom")

        pm.register(PluginManifest("flaky", hooks={"tick": crasher}))
        pm.dispatch_hook("tick", {})
        res2 = pm.dispatch_hook("tick", {})
        self.assertTrue(res2["errors"][0]["quarantined"])
        self.assertFalse(pm.status()["flaky"]["enabled"])
        res3 = pm.dispatch_hook("tick", {})
        self.assertEqual(res3["errors"], [])

    def test_bit_exact_reproducibility_and_manifest(self):
        mf1 = capture_manifest(seed=42, config={"a": 1, "b": 2})
        mf2 = capture_manifest(seed=42, config={"b": 2, "a": 1})
        self.assertEqual(mf1["manifest_sha256"], mf2["manifest_sha256"])

        def _sim(seed):
            sc = Scheduler(clock=SimulatedClock(0.0))
            log = []
            for idx in range(10):
                sc.schedule(
                    lambda rng, i=idx: log.append((i, round(rng.float(), 8), sc.clock.now())),
                    name=f"job-{idx}",
                    delay=0.25 * (idx % 3),
                    priority=idx % 4,
                    seed=seed,
                )
            sc.run_until()
            return log

        rep = verify_reproducibility(_sim, seed=20261207, repeats=3)
        self.assertTrue(rep["reproducible"])


class TestTransactionsCrashRecoveryIsolationAndKernel(unittest.TestCase):
    def test_kernel_status_exposes_unresolved_action_and_open_episode_scope(self):
        class Adapter:
            adapter_id = "status-test"
            effect_guarantee = "irreversible"

            def dispatch(self, _request):
                raise TimeoutError("acknowledgement lost")

        class Authorizer:
            def authorize_action_reconciliation(self, **_details):
                return True

            def authorize_episode_abandonment(self, **_details):
                return True

        with tempfile.TemporaryDirectory() as td:
            authorizer = Authorizer()
            with RuntimeKernel(
                Path(td) / "data",
                Path(td) / "sandbox",
                reconciliation_authorizer=authorizer,
            ) as kernel:
                self.assertIs(kernel.actions.reconciliation_authorizer, authorizer)
                adapter = Adapter()
                kernel.actions.register(adapter)
                kernel.actions.begin_episode("scope-status", adapter.adapter_id)
                with self.assertRaises(ActionOutcomeUnknown):
                    kernel.actions.execute(
                        "action-status",
                        adapter.adapter_id,
                        {"operation": "test", "episode_scope_id": "scope-status"},
                    )

                status = kernel.status()
                self.assertEqual(status["unknown_actions"], 1)
                unresolved = status["action_lifecycle"]["unresolved_actions"]
                self.assertEqual(len(unresolved), 1)
                self.assertEqual(
                    {key: value for key, value in unresolved[0].items() if key != "updated_at"},
                    {
                        "action_id": "action-status",
                        "adapter_id": "status-test",
                        "status": "UNKNOWN",
                        "attempts": 1,
                    },
                )
                self.assertNotIn("payload_json", unresolved[0])
                self.assertEqual(
                    status["action_lifecycle"]["open_episode_scopes"][0]["scope_id"],
                    "scope-status",
                )

    def test_sqlite_schema_version_integrity_and_checkpoint_wal_exclusion(self):
        with tempfile.TemporaryDirectory() as td:
            d_root = Path(td) / "data"
            s_root = Path(td) / "sbx"
            d_root.mkdir()
            s_root.mkdir()
            with open_store(d_root / "marrow.db") as store:
                self.assertEqual(store.schema_version(), DB_SCHEMA_VERSION)
                self.assertTrue(store.integrity_check()["ok"])
                store.log_episode({"session_id": "s", "tick": 1, "env_id": "e", "action": "act"})
                # Force live WAL sidecar creation while open.
                self.assertIn("busy", store.wal_checkpoint("PASSIVE"))
                with _root_env(d_root, s_root):
                    walked = [rel for rel, _ in checkpoint._walk_root(d_root, skip_checkpoints=True)]
                    self.assertFalse(any(r.endswith(("-wal", "-shm", "-journal")) for r in walked))

    def test_two_phase_crash_recovery_prevents_sqlite_sandbox_split_brain(self):
        with tempfile.TemporaryDirectory() as td:
            d_root = Path(td) / "data"
            s_root = Path(td) / "sbx"
            with RuntimeKernel(d_root, s_root, seed=99) as k1:
                st0 = k1.load_or_init_state()
                intent = k1.coordinator.begin(st0)
                k1.store.log_episode({"session_id": "crash", "tick": 1, "env_id": "test", "action": "mutated"})
                (s_root / "uncommitted.txt").write_text("split-brain-dirty", encoding="utf-8")
                self.assertEqual(intent["phase"], "prepared")
                # Simulated abrupt crash before commit(): do NOT call commit/abort.

            with RuntimeKernel(d_root, s_root, seed=99) as k2:
                restored = k2.load_or_init_state()
                self.assertEqual(restored.tick, 0)
                self.assertFalse((s_root / "uncommitted.txt").exists())
                self.assertEqual(k2.store.query_episodes(), [])
                self.assertTrue(k2.store.integrity_check()["ok"])
                self.assertTrue(any(ev["topic"] == "runtime.recovered" for ev in k2.events.history()))

    def test_real_subprocess_abort_and_cli_recover_flag(self):
        with tempfile.TemporaryDirectory() as td:
            d_root = Path(td) / "data"
            s_root = Path(td) / "sbx"
            env = {
                **os.environ,
                "MARROW_DATA": str(d_root),
                "MARROW_SANDBOX": str(s_root),
            }
            script = (
                "from pathlib import Path; "
                "from marrow.runtime.kernel import RuntimeKernel; "
                "import os; "
                f"k = RuntimeKernel(Path({str(d_root)!r}), Path({str(s_root)!r}), seed=12); "
                "st = k.load_or_init_state(); "
                "k.coordinator.begin(st); "
                f"(Path({str(s_root)!r}) / 'crash_file.txt').write_text('dirty'); "
                "os._exit(2)"
            )
            cp = subprocess.run([sys.executable, "-B", "-c", script], env=env, check=False)
            self.assertEqual(cp.returncode, 2)
            self.assertTrue((s_root / "crash_file.txt").is_file())

            buf = io.StringIO()
            old_d, old_s = os.environ.get("MARROW_DATA"), os.environ.get("MARROW_SANDBOX")
            os.environ["MARROW_DATA"] = str(d_root)
            os.environ["MARROW_SANDBOX"] = str(s_root)
            try:
                with contextlib.redirect_stdout(buf):
                    rc = marrow_main(["--recover", "--json"])
                self.assertEqual(rc, 0)
                payload = json.loads(buf.getvalue().strip())
                self.assertEqual(payload["status"], "aborted_prepared")
                self.assertFalse((s_root / "crash_file.txt").exists())
            finally:
                if old_d is None:
                    os.environ.pop("MARROW_DATA", None)
                else:
                    os.environ["MARROW_DATA"] = old_d
                if old_s is None:
                    os.environ.pop("MARROW_SANDBOX", None)
                else:
                    os.environ["MARROW_SANDBOX"] = old_s

    def test_isolated_subprocess_rlimit_env_stripping_timeout_and_quota(self):
        with tempfile.TemporaryDirectory() as td:
            s_root = Path(td) / "sbx"
            s_root.mkdir()
            old_s = os.environ.get("MARROW_SANDBOX")
            old_secret = os.environ.get("MARROW_TEST_SECRET")
            os.environ["MARROW_SANDBOX"] = str(s_root)
            os.environ["MARROW_TEST_SECRET"] = "must-not-leak"
            try:
                res = run_isolated(
                    [sys.executable, "-B", "-E", "-s", "-c", "import os; print(os.environ.get('MARROW_TEST_SECRET', 'CLEAN'))"],
                    timeout=5.0,
                    memory_mb=256,
                )
                self.assertTrue(res["ok"])
                self.assertEqual(res["stdout"].strip(), "CLEAN")

                timed = run_isolated(
                    [sys.executable, "-B", "-E", "-s", "-c", "import time; time.sleep(5)"],
                    timeout=0.15,
                    memory_mb=256,
                )
                self.assertFalse(timed["ok"])
                self.assertTrue(timed["timed_out"])

                (s_root / "big.bin").write_bytes(b"a" * 2048)
                quota = SandboxQuota(max_files=5, max_total_bytes=1024)
                with self.assertRaises(RuntimeError):
                    quota.enforce()
            finally:
                if old_s is None:
                    os.environ.pop("MARROW_SANDBOX", None)
                else:
                    os.environ["MARROW_SANDBOX"] = old_s
                if old_secret is None:
                    os.environ.pop("MARROW_TEST_SECRET", None)
                else:
                    os.environ["MARROW_TEST_SECRET"] = old_secret

    def test_multi_instance_isolation_diagnostics_profiling_and_stress(self):
        with tempfile.TemporaryDirectory() as td:
            d1, s1 = Path(td) / "k1_data", Path(td) / "k1_sbx"
            d2, s2 = Path(td) / "k2_data", Path(td) / "k2_sbx"
            with RuntimeKernel(d1, s1, seed=101) as k1, RuntimeKernel(d2, s2, seed=202) as k2:
                st1 = k1.load_or_init_state()
                st2 = k2.load_or_init_state()

                # Stress 40 transactional steps + inspect diff & debug bundle isolation.
                for step_i in range(40):
                    def _work(st, ctx, idx=step_i):
                        if idx == 0:
                            (s1 / "note.txt").write_text("v1", encoding="utf-8")
                        return State(st.drives, st.memory_ref, {"last": idx}, st.goal_queue, st.tick + 1, st.seed)
                    st1 = k1.step_transaction(st1, _work, name="stress")
                self.assertEqual(st1.tick, 40)
                self.assertEqual(st2.tick, 0)
                self.assertEqual(k2.metrics.snapshot()["counters"], {})

                with _root_env(k1.data_root, k1.sandbox_root):
                    cps = checkpoint.list()
                    self.assertGreaterEqual(len(cps), 2)
                    d = diff_checkpoints(cps[0], cps[-1])
                    self.assertTrue(d["state_diff"]["changed"])
                bundle_res = export_debug_bundle(Path(td) / "debug", kernel=k1)
                self.assertTrue(Path(bundle_res["bundle_path"]).is_file())
                self.assertEqual(bundle_res["bundle"]["kernel_status"]["seed"], 101)

        prof = profile_callable(lambda n: sum(i * i for i in range(n)), args=(5000,), top_n=5)
        self.assertEqual(prof["result"], sum(i * i for i in range(5000)))
        self.assertGreaterEqual(prof["memory_peak_bytes"], 0)
        self.assertTrue(prof["top_hotspots"])

    def test_cli_runtime_bench_and_stat_cache_speedup(self):
        report = run_benchmarks(n_files=60, n_events=200, n_tasks=200)
        self.assertGreater(report["checkpoint_stat_cache"]["speedup_ratio"], 1.0)
        self.assertTrue(report["two_phase_isolation_and_repro"]["bit_exact_reproducible"])
        self.assertTrue(report["two_phase_isolation_and_repro"]["isolated_ok"])

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = marrow_main(["--runtime-bench"])
        self.assertEqual(rc, 0)
        cli_rep = json.loads(buf.getvalue())
        self.assertIn("checkpoint_stat_cache", cli_rep)


def _mp_checkpoint_worker(data_root_str, sandbox_root_str, worker_id, rounds, out_q):
    """Spawned worker hammering `checkpoint.save` concurrently under flock."""
    old_d = os.environ.get("MARROW_DATA")
    old_s = os.environ.get("MARROW_SANDBOX")
    os.environ["MARROW_DATA"] = data_root_str
    os.environ["MARROW_SANDBOX"] = sandbox_root_str
    ids = []
    try:
        for r in range(rounds):
            st = State(
                {"curiosity": 0.5, "safety": 0.9, "energy": 0.4},
                "mem:mp",
                {"worker": worker_id, "round": r},
                [],
                worker_id * 100 + r,
                7,
            )
            ids.append(checkpoint.save(st))
        out_q.put((True, ids))
    except Exception as exc:
        out_q.put((False, f"{type(exc).__name__}: {exc}"))
    finally:
        if old_d is None:
            os.environ.pop("MARROW_DATA", None)
        else:
            os.environ["MARROW_DATA"] = old_d
        if old_s is None:
            os.environ.pop("MARROW_SANDBOX", None)
        else:
            os.environ["MARROW_SANDBOX"] = old_s


class _CrashInjected(RuntimeError):
    pass


class TestPhase1SecondPassHardening(unittest.TestCase):
    def test_kernel_namespace_landlock_isolation_blocks_escape_and_network(self):
        caps = kernel_isolation_capabilities()
        with tempfile.TemporaryDirectory() as td:
            outside_target = Path(td) / "escape_attempt.txt"
            s_root = Path(td) / "sbx"
            s_root.mkdir()
            old_s = os.environ.get("MARROW_SANDBOX")
            os.environ["MARROW_SANDBOX"] = str(s_root)
            try:
                inside_code = (
                    "import os, pathlib, socket; "
                    "pathlib.Path('inside_ok.txt').write_text('ok', encoding='utf-8'); "
                    f"out = pathlib.Path({str(outside_target)!r}); "
                    "esc = 'ALLOWED'; "
                    "\ntry:\n out.write_text('pwn', encoding='utf-8')\nexcept PermissionError:\n esc = 'BLOCKED_EACCES'\n"
                    "net = 'OPEN'; "
                    "\ntry:\n s = socket.socket(); s.settimeout(0.2); s.connect(('127.0.0.1', 1)); s.close()\nexcept OSError as e:\n net = f'ERR_{e.errno}'\n"
                    "print(f'{os.getpid()}|{esc}|{net}')"
                )
                res = run_isolated(
                    [sys.executable, "-B", "-E", "-s", "-c", inside_code],
                    timeout=5.0,
                    memory_mb=256,
                    kernel_sandbox=True,
                )
                self.assertTrue(res["ok"], res)
                self.assertTrue((s_root / "inside_ok.txt").is_file())
                lines = res["stdout"].strip().splitlines()[-1].split("|")
                pid_s, esc_status, net_status = lines[0], lines[1], lines[2]
                if caps["landlock"]:
                    self.assertEqual(res["isolation_level"], "kernel_namespace_landlock")
                    self.assertEqual(esc_status, "BLOCKED_EACCES")
                    self.assertFalse(outside_target.exists())
                if caps["user_net_pid_ns"]:
                    self.assertEqual(pid_s, "1")
                    self.assertTrue(net_status.startswith("ERR_"), net_status)
            finally:
                if old_s is None:
                    os.environ.pop("MARROW_SANDBOX", None)
                else:
                    os.environ["MARROW_SANDBOX"] = old_s

    def test_exhaustive_2pc_failpoint_crash_matrix(self):
        pre_abort_stages = ("after_cp_protect", "after_db_snapshot", "after_intent_prepared", "after_state_write")
        for stage in pre_abort_stages:
            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                st0 = State({"curiosity": 0.5, "safety": 0.9, "energy": 0.4}, "mem:1", {"v": 0}, [], 0, 7)
                st1 = State({"curiosity": 0.5, "safety": 0.9, "energy": 0.4}, "mem:1", {"v": 1}, [], 1, 7)
                state_path = d_root / "state.json"

                def _writer(s):
                    state_path.write_text(
                        json.dumps({
                            "schema_version": STATE_SCHEMA_VERSION,
                            "drives": s.drives,
                            "memory_ref": s.memory_ref,
                            "self_model": s.self_model,
                            "goal_queue": s.goal_queue,
                            "tick": s.tick,
                            "seed": s.seed,
                        }, sort_keys=True),
                        encoding="utf-8",
                    )

                with open_store(d_root / "marrow.db") as store:
                    d_root.mkdir(parents=True, exist_ok=True)
                    s_root.mkdir(parents=True, exist_ok=True)
                    _writer(st0)
                    (s_root / "base.txt").write_text("clean", encoding="utf-8")
                    store.log_episode({"session_id": "s0", "tick": 0, "env_id": "b", "action": "init"})

                    def _fail_at(hit_stage, target=stage):
                        if hit_stage == target:
                            raise _CrashInjected(target)

                    coord = TransactionCoordinator(d_root, s_root, store=store, failpoint_fn=_fail_at)
                    with self.assertRaises(_CrashInjected):
                        intent = coord.begin(st0)
                        store.log_episode({"session_id": "s0", "tick": 1, "env_id": "b", "action": "mutated"})
                        (s_root / "base.txt").write_text("dirty", encoding="utf-8")
                        (s_root / "uncommitted.txt").write_text("temp", encoding="utf-8")
                        coord.commit(intent, st1, state_writer=_writer)

                with open_store(d_root / "marrow.db") as store2:
                    rec_coord = TransactionCoordinator(d_root, s_root, store=store2)
                    rec = rec_coord.recover(state_writer=_writer)
                    self.assertIn(rec["status"], ("aborted_prepared", "recovered_protected"), (stage, rec))
                    self.assertEqual(rec_coord.recover()["status"], "clean")
                    self.assertEqual((s_root / "base.txt").read_text(encoding="utf-8"), "clean")
                    self.assertFalse((s_root / "uncommitted.txt").exists())
                    self.assertEqual(len(store2.query_episodes(limit=10)), 1)
                    restored_payload = json.loads(state_path.read_text(encoding="utf-8"))
                    self.assertEqual(restored_payload["tick"], 0)

        for post_stage in ("after_intent_committed", "after_unprotect"):
            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                st0 = State({"curiosity": 0.5, "safety": 0.9, "energy": 0.4}, "mem:1", {"v": 0}, [], 0, 7)
                st1 = State({"curiosity": 0.5, "safety": 0.9, "energy": 0.4}, "mem:1", {"v": 1}, [], 1, 7)
                state_path = d_root / "state.json"

                def _writer2(s):
                    state_path.write_text(
                        json.dumps({
                            "schema_version": STATE_SCHEMA_VERSION,
                            "drives": s.drives,
                            "memory_ref": s.memory_ref,
                            "self_model": s.self_model,
                            "goal_queue": s.goal_queue,
                            "tick": s.tick,
                            "seed": s.seed,
                        }, sort_keys=True),
                        encoding="utf-8",
                    )

                with open_store(d_root / "marrow.db") as store:
                    d_root.mkdir(parents=True, exist_ok=True)
                    s_root.mkdir(parents=True, exist_ok=True)
                    _writer2(st0)

                    def _fail_post(hit_stage, target=post_stage):
                        if hit_stage == target:
                            raise _CrashInjected(target)

                    coord = TransactionCoordinator(d_root, s_root, store=store, failpoint_fn=_fail_post)
                    intent = coord.begin(st0)
                    store.log_episode({"session_id": "s0", "tick": 1, "env_id": "b", "action": "committed"})
                    with self.assertRaises(_CrashInjected):
                        coord.commit(intent, st1, state_writer=_writer2)

                with open_store(d_root / "marrow.db") as store2:
                    rec_coord = TransactionCoordinator(d_root, s_root, store=store2)
                    rec = rec_coord.recover(state_writer=_writer2)
                    self.assertEqual(rec["status"], "finalized_committed")
                    self.assertEqual(rec_coord.recover()["status"], "clean")
                    self.assertEqual(json.loads(state_path.read_text(encoding="utf-8"))["tick"], 1)
                    self.assertEqual(len(store2.query_episodes(limit=10)), 1)

    def test_multiprocess_checkpoint_flock_contention(self):
        ctx = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as td:
            d_root, s_root = Path(td) / "data", Path(td) / "sbx"
            d_root.mkdir()
            s_root.mkdir()
            (s_root / "shared.txt").write_text("payload", encoding="utf-8")
            q = ctx.Queue()
            procs = [
                ctx.Process(target=_mp_checkpoint_worker, args=(str(d_root), str(s_root), wid, 4, q))
                for wid in range(4)
            ]
            for p in procs:
                p.start()
            results = [q.get(timeout=15.0) for _ in procs]
            for p in procs:
                p.join(timeout=5.0)
                self.assertEqual(p.exitcode, 0)
            q.close()
            q.join_thread()

            all_ids = []
            for ok, payload in results:
                self.assertTrue(ok, payload)
                all_ids.extend(payload)
            self.assertEqual(len(all_ids), 16)
            self.assertEqual(len(set(all_ids)), 16)
            with _root_env(d_root, s_root):
                listed = checkpoint.list()
                self.assertTrue(listed)
                for cid in listed:
                    restored = checkpoint.restore(cid)
                    self.assertEqual(restored.seed, 7)

    def test_scheduler_dag_cycle_backpressure_and_parallel_wave(self):
        sched = Scheduler(clock=SimulatedClock(0.0), max_pending=3)
        t1 = sched.schedule(lambda: "a", name="root")
        t2 = sched.schedule(lambda: "b", name="mid", depends_on=(t1,))
        sched.schedule(lambda: "c", name="leaf", depends_on=(t2,))
        with self.assertRaises(RuntimeError):
            sched.schedule(lambda: "overflow", name="too_many")

        cyc = Scheduler(clock=SimulatedClock(0.0))
        a = cyc.schedule(lambda: 1, name="a")
        with self.assertRaises(ValueError):
            cyc.schedule(lambda: 2, name="self_cyc", depends_on=("task-2",))
        b = cyc.schedule(lambda: 2, name="b", depends_on=(a,))
        cyc._tasks[a]["depends_on"] = (b,)
        with self.assertRaises(ValueError):
            cyc.schedule(lambda: 3, name="triggers_cycle")

        par = Scheduler(clock=SimulatedClock(0.0))
        for i in range(6):
            par.schedule(lambda v=i: v * 10, name=f"w{i}", priority=5 - (i % 3))
        wave = par.run_parallel_wave(max_workers=4)
        self.assertEqual(len(wave), 4)
        self.assertEqual([row["status"] for row in wave], ["ok", "ok", "ok", "ok"])
        rest = par.run_parallel_wave(max_workers=4)
        self.assertEqual(len(rest), 2)
        self.assertEqual(par.status()["completed"], 6)

    def test_multistep_state_and_sqlite_migrations_bisect_replay_and_legacy_tick(self):
        migrations = {
            0: lambda d: {**d, "schema_version": 1},
            1: lambda d: {**d, "schema_version": 2, "self_model": {**d.get("self_model", {}), "v2": True}},
        }
        legacy_payload = {
            "drives": {"curiosity": 0.5, "safety": 0.9, "energy": 0.4},
            "memory_ref": "mem:mig",
            "self_model": {"origin": "v0"},
            "goal_queue": [],
            "tick": 3,
            "seed": 7,
        }
        migrated = migrate_state_payload(legacy_payload, target_version=2, migrations=migrations)
        self.assertEqual(migrated.self_model, {"origin": "v0", "v2": True})

        with tempfile.TemporaryDirectory() as td:
            d_root, s_root = Path(td) / "data", Path(td) / "sbx"
            with open_store(Path(td) / "mig_marrow.db") as store:
                store.log_episode({"session_id": "m1", "tick": 1, "env_id": "b", "action": "keep"})
                mig_res = store.apply_migrations(
                    5,
                    {4: "ALTER TABLE episodes ADD COLUMN note TEXT DEFAULT 'v5_ok';"},
                )
                self.assertEqual(mig_res, {"from_version": 4, "to_version": 5, "applied": [5]})
                self.assertEqual(store.schema_version(), 5)
                self.assertEqual(len(store.query_episodes(limit=5)), 1)

            with RuntimeKernel(d_root, s_root, seed=19) as kern:
                st = kern.load_or_init_state()
                with _root_env(d_root, s_root):
                    for step_i in range(6):
                        st = kern.step_transaction(
                            st,
                            lambda cur, ctx, v=step_i: State(
                                cur.drives, cur.memory_ref, {"bug": v >= 4, "i": v}, cur.goal_queue, cur.tick + 1, cur.seed
                            ),
                            name="bisect_step",
                        )
                    cps = checkpoint.list()
                    bi = bisect_checkpoints(cps, lambda rec: not rec["state"]["self_model"].get("bug", False))
                    self.assertIsNotNone(bi["first_failing_checkpoint"])
                    self.assertLessEqual(bi["probes"], 4)

                ticked = kern.run_legacy_tick(st)
                self.assertEqual(ticked.tick, st.tick + 1)

        s0 = State({"curiosity": 0.5, "safety": 0.9, "energy": 0.4}, "mem:r", {"x": 0}, [], 0, 7)
        evs = [{"delta": 1}, {"delta": 2}, {"delta": 3}]

        def _apply(cur, ev):
            return State(
                cur.drives, cur.memory_ref, {"x": cur.self_model["x"] + ev["delta"]}, cur.goal_queue, cur.tick + 1, cur.seed
            )

        expected = State({"curiosity": 0.5, "safety": 0.9, "energy": 0.4}, "mem:r", {"x": 6}, [], 3, 7)
        rep = verify_event_replay(s0, evs, _apply, state_digest(expected))
        self.assertTrue(rep["matched"])
        self.assertEqual(rep["events_applied"], 3)

    def test_event_bus_publish_batch_crc_order_and_throughput(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "batch_events.jsonl"
            bus = EventBus(log_path=log_path, max_queue=256)
            seen = []
            bus.subscribe("cloud.*", lambda ev: seen.append((ev.seq, ev.topic, ev.payload["i"])))
            evs = bus.publish_batch([("cloud.step", {"i": i}) for i in range(64)])
            self.assertEqual(len(evs), 64)
            self.assertEqual([s[0] for s in seen], list(range(1, 65)))
            records, corrupt = EventBus(log_path=log_path).read_log()
            self.assertEqual(corrupt, 0)
            self.assertEqual([r["seq"] for r in records], list(range(1, 65)))


if __name__ == "__main__":
    unittest.main()
