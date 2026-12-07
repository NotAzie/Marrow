# embodiment/bench.py

**Purpose:** Measure and verify Phase 2 Embodiment latency, Chromium/PTY roundtrips, SSRF/SigV4/cloud checks, hardware sensor probes, IK accuracy, and closed-loop world pick-and-place.

**Signature:**
- `run_benchmarks()`
- `main(argv=None)`

**Inputs:** Optional CLI flags (`--json`).

**Outputs:** Deterministic JSON benchmark report covering filesystem, PTY terminal, desktop GUI, Chromium/offline browser, network/cloud, sensors, robotics, and `EmbodimentEnv`.

**Failure modes:** Always shuts down spawned Chromium/PTY/HTTP servers cleanly on exit.

**Invariant:** Benchmarks run exclusively inside temporary directories with zero persistent side effects to host workspace or user files.
