# runtime/telemetry.py

**Purpose:** Capture redacting size-rotating structured JSONL logs, counters/gauges/quantile histograms, and OpenTelemetry-style trace spans.

**Signature:**
- `StructuredLogger(log_path=None, ring_size=512, max_bytes=1_048_576, redact_keys=...)`
- `MetricsRegistry(max_hist_samples=2048)`
- `Tracer(clock=None, metrics=None, max_spans=1024)`

**Inputs:** Log severity/subsystem/message, numeric telemetry observations, and trace span names/attributes.

**Outputs:** Structured log records, metric quantile snapshots (`p50`, `p95`, `p99`), and nested parent-child span traces. `ring_size` must be a positive integer; `max_bytes` must be an integer of at least 256; `max_spans` and `max_hist_samples` must be non-negative integers. Zero retained spans/samples intentionally disables in-memory retention.

`StructuredLogger.tail(n=50)` and `Tracer.spans(limit=200)` accept non-negative integer limits; zero returns an empty list.

**Store:** A configured rotating JSONL sink serializes sequence allocation, rotation, and append under a local advisory lock. The next sequence is recovered from the current and retained rotated files, so multiple local processes share one monotonically increasing sequence. A corrupt or incomplete retained tail fails closed rather than continuing with ambiguous ordering. File writes are flushed but are not fsynced per record; this sink is diagnostic telemetry, not a durable event journal.

**Record validity:** Records are JSON-serialized with non-finite numbers disallowed before sequence advancement, ring insertion, file rotation, or append. Memory-only and file-backed loggers therefore accept/reject the same record values; tuples in fields are normalized to JSON arrays.

**Concurrency:** `MetricsRegistry` serializes counter increments, gauge writes, histogram observations, and snapshots within one process. It does not coordinate metric state across processes; aggregate metrics require an external collector or explicit merge. `Tracer` uses context-local nesting so concurrent threads/tasks do not become false parent/child spans, while span ID allocation and retained-span access are synchronized.

Histogram means use range normalization before summation to avoid overflow for finite, near-limit samples; results remain floating-point approximations.

**Buffer isolation:** `StructuredLogger.log` and `tail`, and `Tracer.spans`, return detached copies; caller mutation cannot rewrite retained records. Span attributes are copied on input and when a span is retained.

**Failure modes:** Invalid severity levels, negative/non-finite counter increments or overflowing floating-point counter totals, and non-finite gauge/histogram samples raise `ValueError`; incomplete/corrupt log tails and filesystem failures propagate.

**Invariant:** Configured sensitive key markers are matched case-insensitively across snake_case, hyphenated, and camelCase dictionary keys before storage. Defaults cover passwords, tokens, secrets, API keys, authorization, private keys, session IDs, credentials, cookies, and bearer values. This is key-based filtering only: it does not inspect arbitrary strings, log messages, or unstructured PII. Span IDs use deterministic hashing without nondeterministic RNG APIs; retained persisted records have ordered unique sequence numbers among local writers.

Redaction recursively traverses dictionaries and list/tuple values; tuples are normalized to JSON arrays before they are retained or serialized.
`redact_keys` accepts one non-empty string or an iterable of non-empty strings; invalid entries fail at logger construction instead of silently turning a string into character markers or failing later during logging.
