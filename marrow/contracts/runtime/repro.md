# runtime/repro.py

**Purpose:** Capture canonical platform/codebase/schema reproducibility manifests and verify bit-exact multi-run determinism.

**Signature:**
- `capture_manifest(seed=7, config=None, code_root=None)`
- `verify_reproducibility(run_fn, seed=7, repeats=2)`

**Inputs:** Integer seeds, JSON config dicts, optional code roots, and deterministic run callables.

**Outputs:** SHA-256 codebase/manifest digests and multi-run bit-exact verification summaries.

**Failure modes:** Non-integer seeds or fewer than 2 repeats raise `TypeError` or `ValueError`.

**Invariant:** `verify_reproducibility` compares canonicalized JSON SHA-256 digests across independent executions of the same seed.
