# runtime/bench.py

**Purpose:** Execute standardized micro/macro runtime benchmarks measuring checkpoint stat-cache speedup, 2PC overhead, scheduler/event throughput, isolated execution, and reproducibility.

**Signature:**
- `run_benchmarks(n_files=50, n_events=500, n_tasks=300)`
- `main(argv=None)`

**Inputs:** File counts, event counts, task counts, and optional CLI flags (`--json`).

**Outputs:** Deterministic JSON benchmark metrics (`speedup_ratio`, `rollback_ms`, `events_per_sec`, `tasks_per_sec`, `parallel_wave_tasks_per_sec`, `two_phase_commit_ms`, `isolated_subprocess_ms`, `isolation_level`, `kernel_legacy_tick_ms`, `bit_exact_reproducible`).

**Failure modes:** Restores `_STAT_CACHE_ENABLED` and `MARROW_DATA`/`MARROW_SANDBOX` even if a benchmark step fails.

**Invariant:** Benchmarks operate solely inside ephemeral `TemporaryDirectory()` workspaces with zero persistent mutation to live data roots.
