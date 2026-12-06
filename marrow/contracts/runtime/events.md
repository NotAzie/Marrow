# runtime/events.py

**Purpose:** Provide an ordered typed pub-sub event bus with CRC-32 framed persistent logging, dead-letter isolation, and trace replay.

**Signature:**
- `RuntimeEvent(seq, sim_time, wall_time, topic, payload, trace_id="trace-0", span_id="span-0", cause_seq=None)`
- `EventBus(log_path=None, max_queue=4096, clock=None)` with `subscribe`, `unsubscribe`, `publish`, `read_log`, `replay`, `history`, `dead_letters`

**Inputs:** Non-empty topics, JSON-native payloads, `fnmatch` patterns, and callable handlers.

**Outputs:** Ordered `RuntimeEvent` records, replay counts, dead-letter fault summaries, and CRC-verified logs.

**Failure modes:** Subscriber exceptions are captured into `dead_letters` rather than aborting subsequent subscribers; invalid arguments raise `ValueError`.

**Invariant:** Persisted event lines include CRC-32 digests so torn crash lines are detected and skipped cleanly without corrupting valid prefix events.
