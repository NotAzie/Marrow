# runtime/events.py

**Purpose:** Provide an ordered typed pub-sub event bus with CRC-32 framed persistent logging, dead-letter isolation, and trace replay.

**Signature:**
- `RuntimeEvent(seq, sim_time, wall_time, topic, payload, trace_id="trace-0", span_id="span-0", cause_seq=None)`
- `EventBus(log_path=None, max_queue=4096, clock=None)` with `subscribe`, `unsubscribe`, `publish`, `publish_batch`, `read_log`, `replay`, `history`, `dead_letters`, `dead_letter_dropped_count`

**Inputs:** Positive integer `max_queue`, non-empty topics, JSON-native payloads, `fnmatch` patterns, callable handlers, and integer subscription priorities (lower values dispatch first).

**Outputs:** Ordered `RuntimeEvent` records, replay counts, retained dead-letter fault summaries and the count of evicted older failures, and CRC-verified logs.

`history(topic_pattern="*", limit=200)` returns the most recent matching records; the limit is a non-negative integer, and zero returns an empty list.

`replay(handler, pattern="*", from_seq=1)` requires a callable handler, non-empty string pattern, and non-negative integer starting sequence; zero replays from the beginning.

**Store:** When `log_path` is set, sequence allocation, append, and log reads are serialized by a local advisory lock at `<log_path>.lock`; each publisher derives its next sequence from the last CRC-verified durable frame while holding that lock. An incomplete or corrupt final frame makes `publish` fail closed with `RuntimeError` rather than appending to a torn record or reusing an uncertain sequence. `read_log` also excludes CRC-valid records with invalid or non-increasing sequence numbers and counts them as corrupt. This protects local threads/processes, not writers on remote hosts or filesystems with unsupported lock semantics.

**Concurrency:** Subscription registration/removal and in-memory history/dead-letter access are synchronized with event publication. Each publish snapshots the registered subscribers before releasing the registry lock; registrations or removals after that snapshot affect subsequent events. Concurrent calls to `publish` on one bus instance serialize callback dispatch in event-sequence order. Callbacks run outside the registry lock, but a slow callback delays other publisher calls on that instance. A recursive publish persists and returns its event immediately, while its callbacks are queued until every subscriber of the current event has been called; the pending reentrant queue is bounded by `max_queue`, and further recursive publishes fail before persistence.

**Memory bound:** In-memory history and retained dead letters are each bounded by `max_queue`. When older dead letters are evicted, `dead_letter_dropped_count()` increases monotonically for the lifetime of the bus instance; the counter is not persisted.

**Immutability:** Event envelope fields cannot be reassigned. `payload` returns a fresh JSON-native copy on each access, so handlers may manipulate their local copy without changing what other handlers, history, or durable replay observe.

**Failure modes:** Subscriber exceptions are captured into `dead_letters` rather than aborting subsequent subscribers; invalid arguments raise `ValueError`; incomplete/corrupt final durable frame or filesystem synchronization errors propagate rather than acknowledging the publish.

**Invariant:** Persisted event lines include CRC-32 digests so torn/corrupt records can be detected during replay. New writes do not extend a torn tail; it requires explicit recovery before publication resumes.
