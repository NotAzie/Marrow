# runtime/diagnostics.py

**Purpose:** Profile callables with `cProfile` and `tracemalloc`, compute file+state checkpoint diffs, and export post-mortem debug bundles.

**Signature:**
- `profile_callable(fn, args=(), kwargs=None, top_n=10)`
- `diff_checkpoints(cp_a, cp_b)`
- `bisect_checkpoints(cp_ids, predicate_fn)`
- `verify_event_replay(genesis_state, event_records, apply_fn, expected_final_digest)`
- `export_debug_bundle(out_dir, kernel=None)`

**Inputs:** Target callables, checkpoint IDs, output directories, and optional `RuntimeKernel` instances.

**Outputs:** Hotspot tables + peak traced memory deltas, structured checkpoint diffs, and atomic `debug_bundle.json` snapshots.

**Failure modes:** Unknown checkpoints raise `KeyError`; invalid arguments raise `ValueError`.

**Invariant:** Profiling restores prior `tracemalloc` state cleanly; debug bundle writes use atomic replacement without modifying runtime state.
