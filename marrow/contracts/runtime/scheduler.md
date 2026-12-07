# runtime/scheduler.py

**Purpose:** Execute tasks deterministically under virtual time with priority, EDF deadlines, DAG dependencies, recurring cadences, token-bucket rate limiting, and split-seed RNG isolation.

**Signature:**
- `SimulatedClock(start=0.0)`
- `split_seed(parent_seed, *labels)`
- `Scheduler(clock=None, rate_limit_per_sec=None, max_burst=None, age_boost_per_sec=0.0, max_pending=2048)` with `schedule(...)`, `run_due(...)`, `run_parallel_wave(max_workers=4)`, `run_all(...)`

**Inputs:** Scheduled callables, delays, priorities, deadlines, intervals, DAG dependencies, retry bounds, and integer parent seeds.

**Outputs:** Deterministic execution traces, virtual timestamps, independent SHA-256 derived seeds, and queue status summaries.

**Failure modes:** Backwards virtual clock moves or invalid scheduler bounds raise `ValueError`; failing tasks retry up to `max_retries` before propagating dependency failure.

**Invariant:** Under `SimulatedClock` and `split_seed`, execution order and RNG outcomes depend strictly on logical schedule and seed rather than wall-clock timing.
