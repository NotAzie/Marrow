# Evidence: Tier 0 `self-maintenance`

- **Type:** `verified knowledge` (behavioral proof) + recorded limits
- **Capability Definition (`PROMPT.md`):** `detects own resource decay, corrects before failure`
- **Status Earned:** `FUNCTIONAL` (`20/20` blind runs, state reset between runs, ablated & reviewer-cleared)
- **Test Suite:** [`regression/test_t0_self_maintenance.py`](file:///home/Azie/marrow/regression/test_t0_self_maintenance.py) executed via `.venv/bin/python -W error::ResourceWarning regression/run_regression.py` (`7/7 OK` across Cycles 1–3, `2.459s`) + `test_conformance` `15/15 OK`.
- **Implementation:**
  - [`marrow/runtime/kernel.py`](file:///home/Azie/marrow/marrow/runtime/kernel.py) (`configure_maintenance`, `maintain_health` with `fsync_directory` + `runtime.maintenance_alert`, 2PC-scoped `step_transaction` enforcement via `SandboxQuota.enforce()`)
  - [`marrow/runtime/scheduler.py`](file:///home/Azie/marrow/marrow/runtime/scheduler.py) (`shed_lowest_priority` respecting DAG `depends_on` edges)
- **Prior & Brier History:**
  - Rev 1 (`p=0.85`): Held by Reviewer `8ced168f` (`Brier = 0.7225`, [`failures/006_t0_self_maintenance_rev1.md`](file:///home/Azie/marrow/failures/006_t0_self_maintenance_rev1.md))
  - Rev 2 (`p=0.85`): **`20/20` (`y=1.0`, `Brier = (0.85 - 1.0)^2 = 0.0225`)**

## Reviewer Verdict
- `Systems Code Reviewer` (`8ced168f`) issued **PASS — Tier 0 `self-maintenance` -> FUNCTIONAL**.
