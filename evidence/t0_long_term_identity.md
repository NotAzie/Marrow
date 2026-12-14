# Evidence: Tier 0 `long-term identity`

- **Type:** `verified knowledge` (behavioral proof) + recorded limits
- **Capability Definition (`PROMPT.md`):** `states stable traits; self-flags contradictions`
- **Status Earned:** `FUNCTIONAL` (`20/20` blind runs, state reset & cold disk reload between runs, ablated & Breaker-cleared)
- **Test Suite:** [`regression/test_t0_long_term_identity.py`](file:///home/Azie/marrow/regression/test_t0_long_term_identity.py) executed via `.venv/bin/python -W error::ResourceWarning regression/run_regression.py` (`5/5 OK` across Cycle 1 + Cycle 2, `1.187s`) + `test_conformance` `15/15 OK`.
- **Implementation:**
  - [`marrow/runtime/kernel.py`](file:///home/Azie/marrow/marrow/runtime/kernel.py) (`establish_identity`, `_authoritative_identity`, `_detect_identity_contradictions`, read-only `state_identity`, 2PC `perceive`, identity-gated `memory_assisted_action`)
  - [`marrow/memory/sqlite_store.py`](file:///home/Azie/marrow/marrow/memory/sqlite_store.py) (`record_commitment`, `load_commitments`, `trust_meta` persistence)
- **Prior & Brier History:**
  - Rev 1 (`p=0.85`): Falsified by Breaker `6100807f` (`Brier = 0.7225`, [`failures/004_t0_long_term_identity_rev1.md`](file:///home/Azie/marrow/failures/004_t0_long_term_identity_rev1.md))
  - Rev 2: Falsified by Breaker `2c5f7540` ([`failures/005_t0_long_term_identity_rev2.md`](file:///home/Azie/marrow/failures/005_t0_long_term_identity_rev2.md))
  - Rev 3 (`p=0.85`): **`20/20` (`y=1.0`, `Brier = (0.85 - 1.0)^2 = 0.0225`)**

## Breaker Verdict & Non-Blocking Notes
- Skeptical Breaker (`a170d4a9`) issued **VERDICT: FUNCTIONAL (PASSES DEMOLITION)** across all 5 adversarial dimensions.
- Non-blocking minor bounds noted: SQLite `trust_meta` caps `identity_contradictions` at `128` entries (relevant only after `>128` contradictions); `load_commitments` slices newest `100` rows (guarded because `establish_identity` enforces a single founding commitment).
