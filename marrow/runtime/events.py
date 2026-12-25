"""Deterministic typed event bus, CRC-32 durable log, dead-letter queue, and trace replay. Contract: contracts/runtime/events.md"""

import fnmatch
import json
import os
import threading
import time
import zlib
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from marrow.storage import advisory_file_lock, fsync_directory, mkdir_durable


@dataclass(frozen=True, init=False)
class RuntimeEvent:
    """Immutable JSON-native event envelope with causal trace correlation."""

    seq: int
    sim_time: float
    wall_time: float
    topic: str
    _payload_json: str
    trace_id: str
    span_id: str
    cause_seq: int | None

    def __init__(self, seq, sim_time, wall_time, topic, payload, trace_id="trace-0", span_id="span-0", cause_seq=None):
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError("event topic must be a non-empty string")
        payload_json = json.dumps(
            payload if payload is not None else {},
            sort_keys=True,
            allow_nan=False,
        )
        object.__setattr__(self, "seq", int(seq))
        object.__setattr__(self, "sim_time", float(sim_time))
        object.__setattr__(self, "wall_time", float(wall_time))
        object.__setattr__(self, "topic", topic.strip())
        object.__setattr__(self, "_payload_json", payload_json)
        object.__setattr__(self, "trace_id", str(trace_id))
        object.__setattr__(self, "span_id", str(span_id))
        object.__setattr__(
            self, "cause_seq", int(cause_seq) if cause_seq is not None else None
        )

    @property
    def payload(self):
        return json.loads(self._payload_json)

    def to_dict(self):
        return {
            "seq": self.seq,
            "sim_time": self.sim_time,
            "wall_time": self.wall_time,
            "topic": self.topic,
            "payload": self.payload,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "cause_seq": self.cause_seq,
        }


class EventBus:
    """Wildcard pub-sub bus with deterministic sequencing, dead-letter containment, and CRC-32 log replay."""

    def __init__(self, log_path=None, max_queue=4096, clock=None):
        if (
            isinstance(max_queue, bool)
            or not isinstance(max_queue, int)
            or max_queue < 1
        ):
            raise ValueError("max_queue must be a positive integer")
        self.log_path = Path(log_path) if log_path is not None else None
        self.max_queue = max_queue
        self.clock = clock
        self._seq = 0
        self._sub_seq = 0
        self._subscribers = []  # (priority, sub_id, pattern, handler)
        self._history = []
        self._dead_letters = deque(maxlen=self.max_queue)
        self._dead_letter_dropped = 0
        self._publish_lock = threading.RLock()
        self._dispatch_lock = threading.RLock()
        self._dispatch_queue = deque()
        self._dispatching = False
        if self.log_path is not None and self.log_path.is_file():
            records, _ = self.read_log()
            if records:
                self._seq = max(r["seq"] for r in records)

    def subscribe(self, pattern, handler, priority=0):
        """Register `handler(event)` for `fnmatch` `pattern`; returns subscription id."""
        if not isinstance(pattern, str) or not pattern.strip():
            raise ValueError("subscription pattern must be non-empty")
        if not callable(handler):
            raise ValueError("handler must be callable")
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise ValueError("subscription priority must be an integer")
        with self._publish_lock:
            self._sub_seq += 1
            sub_id = f"sub-{self._sub_seq}"
            self._subscribers.append((priority, sub_id, pattern.strip(), handler))
            self._subscribers.sort(key=lambda item: (item[0], item[1]))
        return sub_id

    def unsubscribe(self, sub_id):
        """Remove subscriber `sub_id`; returns True if found."""
        with self._publish_lock:
            before = len(self._subscribers)
            self._subscribers = [s for s in self._subscribers if s[1] != sub_id]
            return len(self._subscribers) < before

    def publish(self, topic, payload=None, trace_id="trace-0", span_id="span-0", cause_seq=None, wall_time=None):
        """Persist event with CRC-32 frame and dispatch deterministically to matching subscribers."""
        with self._dispatch_lock:
            if self._dispatching and len(self._dispatch_queue) >= self.max_queue:
                raise RuntimeError("reentrant event dispatch queue reached max_queue")
            with self._publish_lock:
                if self.log_path is None:
                    next_sequence = self._seq + 1
                    ev = self._make_event(
                        next_sequence, topic, payload, trace_id, span_id, cause_seq, wall_time
                    )
                    self._seq = next_sequence
                else:
                    lock_path = self.log_path.with_name(self.log_path.name + ".lock")
                    with advisory_file_lock(lock_path):
                        next_sequence = max(self._seq, self._latest_log_sequence()) + 1
                        ev = self._make_event(
                            next_sequence,
                            topic,
                            payload,
                            trace_id,
                            span_id,
                            cause_seq,
                            wall_time,
                        )
                        self._append_framed(ev)
                        self._seq = next_sequence
                self._history.append(ev)
                if len(self._history) > self.max_queue:
                    del self._history[0]
                subscribers = tuple(self._subscribers)

            self._dispatch_queue.append((ev, subscribers))
            if self._dispatching:
                return ev

            self._dispatching = True
            try:
                while self._dispatch_queue:
                    queued_event, queued_subscribers = self._dispatch_queue.popleft()
                    self._dispatch_subscribers(queued_event, queued_subscribers)
            finally:
                self._dispatching = False
        return ev

    def publish_batch(self, items):
        """Atomically persist and dispatch a batch of events with a single durable fsync."""
        specs = []
        for item in items:
            if isinstance(item, dict):
                specs.append((
                    item["topic"],
                    item.get("payload"),
                    item.get("trace_id", "trace-0"),
                    item.get("span_id", "span-0"),
                    item.get("cause_seq"),
                    item.get("wall_time"),
                ))
            elif isinstance(item, (tuple, list)) and len(item) >= 1:
                specs.append((
                    item[0],
                    item[1] if len(item) > 1 else None,
                    item[2] if len(item) > 2 else "trace-0",
                    item[3] if len(item) > 3 else "span-0",
                    item[4] if len(item) > 4 else None,
                    item[5] if len(item) > 5 else None,
                ))
            else:
                raise ValueError("each batch item must be a dict or (topic, ...) tuple")
        if not specs:
            return []

        with self._dispatch_lock:
            if self._dispatching and len(self._dispatch_queue) + len(specs) > self.max_queue:
                raise RuntimeError("reentrant event dispatch queue reached max_queue")
            with self._publish_lock:
                if self.log_path is None:
                    base_seq = self._seq
                    events = [
                        self._make_event(base_seq + i + 1, *spec)
                        for i, spec in enumerate(specs)
                    ]
                    self._seq = base_seq + len(events)
                else:
                    lock_path = self.log_path.with_name(self.log_path.name + ".lock")
                    with advisory_file_lock(lock_path):
                        base_seq = max(self._seq, self._latest_log_sequence())
                        events = [
                            self._make_event(base_seq + i + 1, *spec)
                            for i, spec in enumerate(specs)
                        ]
                        self._append_framed_batch(events)
                        self._seq = base_seq + len(events)
                for ev in events:
                    self._history.append(ev)
                    if len(self._history) > self.max_queue:
                        del self._history[0]
                subscribers = tuple(self._subscribers)

            for ev in events:
                self._dispatch_queue.append((ev, subscribers))
            if self._dispatching:
                return events

            self._dispatching = True
            try:
                while self._dispatch_queue:
                    queued_event, queued_subscribers = self._dispatch_queue.popleft()
                    self._dispatch_subscribers(queued_event, queued_subscribers)
            finally:
                self._dispatching = False
        return events

    def _dispatch_subscribers(self, event, subscribers):
        for _, sub_id, pattern, handler in subscribers:
            if fnmatch.fnmatchcase(event.topic, pattern):
                try:
                    handler(event)
                except Exception as exc:
                    with self._publish_lock:
                        if len(self._dead_letters) == self.max_queue:
                            self._dead_letter_dropped += 1
                        self._dead_letters.append({
                            "seq": event.seq,
                            "topic": event.topic,
                            "sub_id": sub_id,
                            "error": f"{type(exc).__name__}: {exc}",
                        })

    def _make_event(self, seq, topic, payload, trace_id, span_id, cause_seq, wall_time):
        sim_t = float(self.clock.now()) if self.clock is not None else float(seq)
        wall_t = float(time.monotonic() if wall_time is None else wall_time)
        return RuntimeEvent(
            seq=seq,
            sim_time=sim_t,
            wall_time=wall_t,
            topic=topic,
            payload=payload,
            trace_id=trace_id,
            span_id=span_id,
            cause_seq=cause_seq,
        )

    def _latest_log_sequence(self):
        """Read and validate the final durable event frame while holding the log lock."""
        if not self.log_path.is_file():
            return 0
        with self.log_path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            remaining = handle.tell()
            if remaining == 0:
                return 0
            handle.seek(remaining - 1)
            if handle.read(1) != b"\n":
                raise RuntimeError("event log ends in an incomplete frame; recovery required")

            chunks = []
            while remaining:
                size = min(8192, remaining)
                remaining -= size
                handle.seek(remaining)
                chunk = handle.read(size)
                chunks.insert(0, chunk)
                combined = b"".join(chunks)
                lines = [line for line in combined.splitlines() if line.strip()]
                if remaining == 0 or len(lines) >= 2:
                    break

        try:
            frame = json.loads(lines[-1])
            event = frame["event"]
            expected_crc = int(frame["crc32"])
            actual_crc = zlib.crc32(
                json.dumps(event, sort_keys=True, allow_nan=False).encode("utf-8")
            ) & 0xFFFFFFFF
            if expected_crc != actual_crc:
                raise ValueError("CRC mismatch")
            sequence = event["seq"]
            if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
                raise ValueError("invalid sequence")
            return sequence
        except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"event log final frame is corrupt: {exc}") from exc

    def _append_framed(self, ev):
        self._append_framed_batch((ev,))

    def _append_framed_batch(self, events):
        mkdir_durable(self.log_path.parent)
        lines = []
        for ev in events:
            raw_body = json.dumps(ev.to_dict(), sort_keys=True, allow_nan=False)
            crc = zlib.crc32(raw_body.encode("utf-8")) & 0xFFFFFFFF
            lines.append(json.dumps({"crc32": crc, "event": ev.to_dict()}, sort_keys=True, allow_nan=False) + "\n")
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write("".join(lines))
            handle.flush()
            os.fsync(handle.fileno())
        fsync_directory(self.log_path.parent)

    def read_log(self):
        """Read CRC-verified events from `log_path`, isolating any torn/corrupt lines."""
        if self.log_path is None:
            return [], 0
        lock_path = self.log_path.with_name(self.log_path.name + ".lock")
        with advisory_file_lock(lock_path):
            return self._read_log_locked()

    def _read_log_locked(self):
        if self.log_path is None or not self.log_path.is_file():
            return [], 0
        valid = []
        corrupt = 0
        last_sequence = 0
        for raw_line in self.log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not raw_line.strip():
                continue
            try:
                frame = json.loads(raw_line)
                ev = frame["event"]
                expected_crc = int(frame["crc32"])
                actual_crc = zlib.crc32(json.dumps(ev, sort_keys=True, allow_nan=False).encode("utf-8")) & 0xFFFFFFFF
                if expected_crc != actual_crc:
                    corrupt += 1
                    continue
                sequence = ev.get("seq")
                if (
                    isinstance(sequence, bool)
                    or not isinstance(sequence, int)
                    or sequence <= last_sequence
                ):
                    corrupt += 1
                    continue
                valid.append(ev)
                last_sequence = sequence
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                corrupt += 1
        return valid, corrupt

    def replay(self, handler, pattern="*", from_seq=1):
        """Deterministically replay persisted or buffered events >= `from_seq` matching `pattern`."""
        if not callable(handler):
            raise ValueError("replay handler must be callable")
        if not isinstance(pattern, str) or not pattern:
            raise ValueError("replay pattern must be a non-empty string")
        if (
            isinstance(from_seq, bool)
            or not isinstance(from_seq, int)
            or from_seq < 0
        ):
            raise ValueError("from_seq must be a non-negative integer")
        if self.log_path is not None and self.log_path.is_file():
            records, _ = self.read_log()
        else:
            with self._publish_lock:
                records = [ev.to_dict() for ev in self._history]
        replayed = 0
        for rec in records:
            if rec["seq"] >= from_seq and fnmatch.fnmatchcase(rec["topic"], pattern):
                handler(RuntimeEvent(**rec))
                replayed += 1
        return replayed

    def history(self, topic_pattern="*", limit=200):
        """Return recent matching event dicts."""
        if not isinstance(topic_pattern, str) or not topic_pattern:
            raise ValueError("topic_pattern must be a non-empty string")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("history limit must be a non-negative integer")
        if limit == 0:
            return []
        with self._publish_lock:
            matched = [
                ev.to_dict()
                for ev in self._history
                if fnmatch.fnmatchcase(ev.topic, topic_pattern)
            ]
        return matched[-limit:]

    def dead_letters(self):
        """Return subscriber dispatch failures captured without crashing the bus."""
        with self._publish_lock:
            return [dict(item) for item in self._dead_letters]

    def dead_letter_dropped_count(self):
        """Return the number of older dead-letter entries evicted from bounded memory."""
        with self._publish_lock:
            return self._dead_letter_dropped
