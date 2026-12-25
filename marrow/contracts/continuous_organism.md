# continuous_organism.py

**Purpose:** Wrap [`UnifiedOrganism`](../../unified_organism.py) in a thread-safe, cloud-native [`ContinuousCognitiveDaemon`](../../continuous_organism.py) that decouples foreground sensorimotor execution from concurrent background memory/world-model consolidation, continuous calibration/chain-integrity auditing, and optional autonomous research sweeps.

**Signature:**
- `ContinuousCognitiveDaemon(organism, telemetry_dir=None, consolidate_interval_s=0.05, audit_interval_s=0.10, research_fn=None, research_interval_s=1.0)`

**Inputs:** A live `UnifiedOrganism` instance, optional Google Drive or local `telemetry_dir`, worker cadence intervals, and an optional autonomous `research_fn(organism)` callback.

**Outputs:** Non-blocking `run_episode(...)` foreground results, continuous JSONL calibration/integrity telemetry (`daemon_telemetry.jsonl`), autonomous research logs (`research_results.jsonl`), and thread-safe `status()` diagnostics.

**Failure modes:** Passing `organism=None` raises `ValueError`; background worker exceptions are captured into `status()["errors"]` without crashing the foreground organism loop.

**Invariant:** Pure Python stdlib + `marrow.*`, lock-guarded shared state (`threading.RLock`), clean thread join on `stop()`/`__exit__` with zero leaked handles or `ResourceWarning`s.
