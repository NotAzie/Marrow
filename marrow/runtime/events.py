"""Deterministic typed event bus, CRC-32 durable log, dead-letter queue, and trace replay. Contract: contracts/runtime/events.md"""

import fnmatch
import json
import os
import time
import zlib
from pathlib import Path

from marrow.storage import fsync_directory, mkdir_durable


class RuntimeEvent:
    """Immutable JSON-native event envelope with causal trace correlation."""

    def __init__(self, seq, sim_time, wall_time, topic, payload, trace_id="trace-0", span_id="span-0", cause_seq=None):
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError("event topic must be a non-empty string")
        self.seq = int(seq)
        self.sim_time = float(sim_time)
        self.wall_time = float(wall_time)
        self.topic = topic.strip()
        self.payload = json.loads(json.dumps(payload if payload is not None else {}, sort_keys=True, allow_nan=False))
        self.trace_id = str(trace_id)
        self.span_id = str(span_id)
        self.cause_seq = int(cause_seq) if cause_seq is not None else None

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
        if max_queue < 1:
            raise ValueError("max_queue must be >= 1")
        self.log_path = Path(log_path) if log_path is not None else None
        self.max_queue = int(max_queue)
        self.clock = clock
        self._seq = 0
        self._sub_seq = 0
        self._subscribers = []  # (priority, sub_id, pattern, handler)
        self._history = []
        self._dead_letters = []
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
        self._sub_seq += 1
        sub_id = f"sub-{self._sub_seq}"
        self._subscribers.append((int(priority), sub_id, pattern.strip(), handler))
        self._subscribers.sort(key=lambda item: (item[0], item[1]))
        return sub_id

    def unsubscribe(self, sub_id):
        """Remove subscriber `sub_id`; returns True if found."""
        before = len(self._subscribers)
        self._subscribers = [s for s in self._subscribers if s[1] != sub_id]
        return len(self._subscribers) < before

    def publish(self, topic, payload=None, trace_id="trace-0", span_id="span-0", cause_seq=None, wall_time=None):
        """Persist event with CRC-32 frame and dispatch deterministically to matching subscribers."""
        self._seq += 1
        sim_t = float(self.clock.now()) if self.clock is not None else float(self._seq)
        wall_t = float(time.monotonic() if wall_time is None else wall_time)
        ev = RuntimeEvent(
            seq=self._seq,
            sim_time=sim_t,
            wall_time=wall_t,
            topic=topic,
            payload=payload,
            trace_id=trace_id,
            span_id=span_id,
            cause_seq=cause_seq,
        )
        self._history.append(ev)
        if len(self._history) > self.max_queue:
            del self._history[0]
        if self.log_path is not None:
            self._append_framed(ev)

        for _, sub_id, pattern, handler in list(self._subscribers):
            if fnmatch.fnmatchcase(ev.topic, pattern):
                try:
                    handler(ev)
                except Exception as exc:
                    self._dead_letters.append({
                        "seq": ev.seq,
                        "topic": ev.topic,
                        "sub_id": sub_id,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
        return ev

    def _append_framed(self, ev):
        mkdir_durable(self.log_path.parent)
        raw_body = json.dumps(ev.to_dict(), sort_keys=True, allow_nan=False)
        crc = zlib.crc32(raw_body.encode("utf-8")) & 0xFFFFFFFF
        line = json.dumps({"crc32": crc, "event": ev.to_dict()}, sort_keys=True, allow_nan=False) + "\n"
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        fsync_directory(self.log_path.parent)

    def read_log(self):
        """Read CRC-verified events from `log_path`, isolating any torn/corrupt lines."""
        if self.log_path is None or not self.log_path.is_file():
            return [], 0
        valid = []
        corrupt = 0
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
                valid.append(ev)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                corrupt += 1
        return valid, corrupt

    def replay(self, handler, pattern="*", from_seq=1):
        """Deterministically replay persisted or buffered events >= `from_seq` matching `pattern`."""
        if self.log_path is not None and self.log_path.is_file():
            records, _ = self.read_log()
        else:
            records = [ev.to_dict() for ev in self._history]
        replayed = 0
        for rec in records:
            if rec["seq"] >= from_seq and fnmatch.fnmatchcase(rec["topic"], pattern):
                handler(RuntimeEvent(**rec))
                replayed += 1
        return replayed

    def history(self, topic_pattern="*", limit=200):
        """Return recent matching event dicts."""
        matched = [ev.to_dict() for ev in self._history if fnmatch.fnmatchcase(ev.topic, topic_pattern)]
        return matched[-limit:]

    def dead_letters(self):
        """Return subscriber dispatch failures captured without crashing the bus."""
        return [dict(item) for item in self._dead_letters]
