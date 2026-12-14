# Belief: Tier 0 `self-maintenance`

- **Type:** `belief` / `hypothesis` -> `prediction`
- **Claim:** Adding proactive resource-decay monitoring at soft warning thresholds (`75%` of sandbox byte/file quotas, SQLite WAL frame buildup, transient scratch accumulation, and scheduler queue backpressure) coupled with automatic pre-failure cleanup (`maintain_health` invoked during `step_transaction` / tick cycles) will keep `RuntimeKernel` strictly below hard failure limits across `20/20` blind multi-step decay scenarios without manual prompts, while ablating `_self_maintenance_enabled = False` will cause hard failures across `20/20` runs.
- **Falsification condition:** Any of 20 blind randomized runs exceeding hard sandbox/queue/WAL caps or crashing before maintenance triggers, OR surviving when `_self_maintenance_enabled = False`.
- **Prior confidence:** `0.85` (uncertainty `0.15` for edge cases in protected vs disposable scratch classification or WAL checkpoint timing).

## Ledger
- `2026-12-13`: Cycle 3 pre-build prior `0.85`.
