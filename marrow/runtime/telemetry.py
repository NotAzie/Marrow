"""Structured rotating JSONL logging, OpenTelemetry-style spans, and quantile metrics. Contract: contracts/runtime/telemetry.md"""

import contextlib
import contextvars
import copy
import hashlib
import json
import math
import os
import re
import threading
import time
from collections import deque
from pathlib import Path

from marrow.storage import advisory_file_lock, fsync_directory, mkdir_durable

_LEVELS = ("DEBUG", "INFO", "WARN", "ERROR", "CRITICAL")


def _finite_metric_float(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    try:
        normalized = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(normalized):
        raise ValueError(f"{label} must be a finite number")
    return normalized


def _key_parts(value):
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", str(value))
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return tuple(re.findall(r"[a-z0-9]+", name.lower()))


class StructuredLogger:
    """Ring-buffered, redacting, size-rotating JSONL structured logger."""

    def __init__(
        self,
        log_path=None,
        ring_size=512,
        max_bytes=1_048_576,
        redact_keys=(
            "password", "passwd", "token", "secret", "api_key", "authorization",
            "private_key", "session_id", "credential", "credentials", "cookie",
            "set_cookie", "bearer",
        ),
    ):
        if (
            isinstance(ring_size, bool)
            or not isinstance(ring_size, int)
            or ring_size < 1
        ):
            raise ValueError("ring_size must be a positive integer")
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes < 256
        ):
            raise ValueError("max_bytes must be an integer >= 256")
        self.log_path = Path(log_path) if log_path is not None else None
        self.ring_size = ring_size
        self.max_bytes = max_bytes
        if isinstance(redact_keys, str):
            configured_redact_keys = (redact_keys,)
        else:
            try:
                configured_redact_keys = tuple(redact_keys)
            except TypeError as exc:
                raise ValueError("redact_keys must be a string or iterable of strings") from exc
        if any(
            not isinstance(key, str) or not key.strip() or not _key_parts(key)
            for key in configured_redact_keys
        ):
            raise ValueError("redact_keys entries must be non-empty strings with alphanumeric characters")
        self.redact_keys = frozenset(k.lower() for k in configured_redact_keys)
        self._redact_key_parts = tuple(
            _key_parts(key) for key in configured_redact_keys
        )
        self._redact_key_compact = frozenset(
            "".join(parts) for parts in self._redact_key_parts
        )
        self._seq = 0
        self._ring = deque(maxlen=self.ring_size)
        self._write_lock = threading.RLock()

    def _redact(self, value):
        if isinstance(value, dict):
            out = {}
            for k, v in value.items():
                parts = _key_parts(k)
                compact = "".join(parts)
                if compact in self._redact_key_compact or any(
                    self._contains_key_parts(parts, sensitive_parts)
                    for sensitive_parts in self._redact_key_parts
                ):
                    out[k] = "[REDACTED]"
                else:
                    out[k] = self._redact(v)
            return out
        if isinstance(value, (list, tuple)):
            return [self._redact(x) for x in value]
        return value

    @staticmethod
    def _contains_key_parts(parts, sensitive_parts):
        if not sensitive_parts:
            return False
        width = len(sensitive_parts)
        return any(
            parts[index:index + width] == sensitive_parts
            for index in range(len(parts) - width + 1)
        )

    def log(self, level, subsystem, message, trace_id="trace-0", span_id="span-0", fields=None, ts=None):
        """Emit a structured log record into the memory ring buffer and rotating file sink."""
        lvl = str(level).upper()
        if lvl not in _LEVELS:
            raise ValueError(f"level must be one of {_LEVELS}, got {level!r}")
        with self._write_lock:
            if self.log_path is None:
                next_sequence = self._seq + 1
                rec = self._record(
                    next_sequence, lvl, subsystem, message, trace_id, span_id, fields, ts
                )
                line = json.dumps(rec, sort_keys=True, allow_nan=False) + "\n"
                rec = json.loads(line)
                self._seq = next_sequence
            else:
                lock_path = self.log_path.with_name(self.log_path.name + ".lock")
                with advisory_file_lock(lock_path):
                    next_sequence = max(
                        self._seq, self._latest_file_sequence()
                    ) + 1
                    rec = self._record(
                        next_sequence,
                        lvl,
                        subsystem,
                        message,
                        trace_id,
                        span_id,
                        fields,
                        ts,
                    )
                    line = json.dumps(rec, sort_keys=True, allow_nan=False) + "\n"
                    rec = json.loads(line)
                    self._rotate_if_needed()
                    with self.log_path.open("a", encoding="utf-8") as handle:
                        handle.write(line)
                        handle.flush()
                    self._seq = next_sequence
            self._ring.append(rec)
        return copy.deepcopy(rec)

    def _record(self, seq, level, subsystem, message, trace_id, span_id, fields, ts):
        return {
            "seq": seq,
            "ts": float(time.time() if ts is None else ts),
            "level": level,
            "subsystem": str(subsystem),
            "message": str(message),
            "trace_id": str(trace_id),
            "span_id": str(span_id),
            "fields": self._redact(fields or {}),
        }

    def _latest_file_sequence(self):
        sequences = [
            self._last_record_sequence(path)
            for path in (
                self.log_path,
                self.log_path.with_name(self.log_path.name + ".1"),
                self.log_path.with_name(self.log_path.name + ".2"),
                self.log_path.with_name(self.log_path.name + ".3"),
            )
        ]
        return max(sequences, default=0)

    @staticmethod
    def _last_record_sequence(path):
        if not path.is_file():
            return 0
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            remaining = handle.tell()
            if remaining == 0:
                return 0
            handle.seek(remaining - 1)
            if handle.read(1) != b"\n":
                raise RuntimeError(f"telemetry log {path} ends in an incomplete record")

            chunks = []
            while remaining:
                size = min(8192, remaining)
                remaining -= size
                handle.seek(remaining)
                chunks.insert(0, handle.read(size))
                lines = [line for line in b"".join(chunks).splitlines() if line.strip()]
                if remaining == 0 or len(lines) >= 2:
                    break

        try:
            record = json.loads(lines[-1])
            sequence = record["seq"]
            if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
                raise ValueError("invalid sequence")
            return sequence
        except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"telemetry log {path} has a corrupt final record: {exc}") from exc

    def _rotate_if_needed(self):
        mkdir_durable(self.log_path.parent)
        if self.log_path.is_file() and self.log_path.stat().st_size >= self.max_bytes:
            for idx in range(2, 0, -1):
                src = self.log_path.with_name(f"{self.log_path.name}.{idx}")
                if src.is_file():
                    os.replace(src, self.log_path.with_name(f"{self.log_path.name}.{idx + 1}"))
            rotated = self.log_path.with_name(self.log_path.name + ".1")
            os.replace(self.log_path, rotated)
            fsync_directory(self.log_path.parent)

    def tail(self, n=50, level=None):
        """Return latest `n` ring entries, optionally filtered by exact severity."""
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError("tail limit must be a non-negative integer")
        if level is not None and str(level).upper() not in _LEVELS:
            raise ValueError(f"level must be one of {_LEVELS}, got {level!r}")
        if n == 0:
            return []
        with self._write_lock:
            rows = list(self._ring)
            if level is not None:
                lvl = str(level).upper()
                rows = [r for r in rows if r["level"] == lvl]
            return [copy.deepcopy(r) for r in rows[-n:]]


class MetricsRegistry:
    """Thread-safe deterministic Counters, Gauges, and Quantile Latency Histograms."""

    def __init__(self, max_hist_samples=2048):
        if (
            isinstance(max_hist_samples, bool)
            or not isinstance(max_hist_samples, int)
            or max_hist_samples < 0
        ):
            raise ValueError("max_hist_samples must be a non-negative integer")
        self._max_samples = max_hist_samples
        self._counters = {}
        self._gauges = {}
        self._histograms = {}
        self._lock = threading.RLock()

    def inc(self, name, value=1):
        """Increment integer/float counter."""
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or value < 0
            or (isinstance(value, float) and not math.isfinite(value))
        ):
            raise ValueError("counter increment must be finite and >= 0")
        with self._lock:
            try:
                updated = self._counters.get(name, 0) + value
            except OverflowError as exc:
                raise ValueError("counter total must remain finite") from exc
            if isinstance(updated, float) and not math.isfinite(updated):
                raise ValueError("counter total must remain finite")
            self._counters[name] = updated
            return updated

    def set_gauge(self, name, value):
        """Set gauge value."""
        normalized = _finite_metric_float(value, "gauge value")
        with self._lock:
            self._gauges[name] = normalized
            return self._gauges[name]

    def observe(self, name, value):
        """Record a finite numeric measurement into histogram `name`."""
        normalized = _finite_metric_float(value, "histogram sample")
        with self._lock:
            buf = self._histograms.setdefault(name, deque(maxlen=self._max_samples))
            buf.append(normalized)

    @staticmethod
    def _quantiles(values):
        s = sorted(values)
        n = len(s)
        if n == 0:
            return {"count": 0, "min": 0.0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}

        def _q(pct):
            idx = min(n - 1, max(0, int(math.ceil(pct * n)) - 1))
            return s[idx]

        scale = max(abs(s[0]), abs(s[-1]))
        mean = (
            0.0
            if scale == 0.0
            else scale
            * max(
                -1.0,
                min(1.0, math.fsum(value / scale for value in s) / n),
            )
        )
        return {
            "count": n,
            "min": s[0],
            "mean": mean,
            "p50": _q(0.50),
            "p95": _q(0.95),
            "p99": _q(0.99),
            "max": s[-1],
        }

    def snapshot(self):
        """Export counters, gauges, and computed histogram quantiles."""
        with self._lock:
            return {
                "counters": dict(sorted(self._counters.items())),
                "gauges": dict(sorted(self._gauges.items())),
                "histograms": {
                    k: self._quantiles(v)
                    for k, v in sorted(self._histograms.items())
                },
            }


class Tracer:
    """OpenTelemetry-style nested trace span recorder with deterministic hash span IDs."""

    def __init__(self, clock=None, metrics=None, max_spans=1024):
        if (
            isinstance(max_spans, bool)
            or not isinstance(max_spans, int)
            or max_spans < 0
        ):
            raise ValueError("max_spans must be a non-negative integer")
        self.clock = clock
        self.metrics = metrics
        self._seq = 0
        self._stack = contextvars.ContextVar("marrow_tracer_stack", default=())
        self._spans = deque(maxlen=max_spans)
        self._lock = threading.RLock()

    def _next_id(self, prefix, label):
        with self._lock:
            self._seq += 1
            sequence = self._seq
        digest = hashlib.sha256(f"{prefix}:{sequence}:{label}".encode("utf-8")).hexdigest()[:12]
        return f"{prefix}-{sequence}-{digest}"

    def _now(self):
        return float(self.clock.now()) if self.clock is not None else time.monotonic()

    @contextlib.contextmanager
    def start_span(self, name, attributes=None, trace_id=None):
        """Context-managed trace span tracking parent linkage, elapsed duration, and failure status."""
        stack = self._stack.get()
        parent = stack[-1] if stack else None
        tid = trace_id or (parent["trace_id"] if parent else self._next_id("tr", name))
        sid = self._next_id("sp", name)
        rec = {
            "trace_id": tid,
            "span_id": sid,
            "parent_span_id": parent["span_id"] if parent else None,
            "name": str(name),
            "start": self._now(),
            "end": None,
            "duration_s": None,
            "status": "ok",
            "error": None,
            "attributes": copy.deepcopy(dict(attributes or {})),
        }
        token = self._stack.set(stack + (rec,))
        try:
            yield rec
        except Exception as exc:
            rec["status"] = "error"
            rec["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._stack.reset(token)
            rec["end"] = self._now()
            rec["duration_s"] = max(0.0, rec["end"] - rec["start"])
            with self._lock:
                self._spans.append(copy.deepcopy(rec))
            if self.metrics is not None:
                self.metrics.observe(f"span.{rec['name']}.seconds", rec["duration_s"])
                if rec["status"] == "error":
                    self.metrics.inc(f"span.{rec['name']}.errors", 1)

    def spans(self, limit=200):
        """Return completed trace spans oldest-to-newest within `limit`."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("span limit must be a non-negative integer")
        if limit == 0:
            return []
        with self._lock:
            return copy.deepcopy(list(self._spans)[-limit:])
