# Ablation: Tier 0 `self-maintenance`

- **Type:** `observation` + `verified knowledge`
- **Ablated Component:** `RuntimeKernel._self_maintenance_enabled = False` (disabling `maintain_health()` pre/post-work disposable sandbox pruning, DAG-safe `Scheduler.shed_lowest_priority`, and WAL compaction).
- **Test:** [`test_ablation_without_self_maintenance_hits_hard_failure`](file:///home/Azie/marrow/regression/test_t0_self_maintenance.py#L78-L90).
- **Result With Maintenance:** `20/20` blind randomized runs stay strictly below byte, file, and queue caps across 18 decay steps while preserving `critical_artifact.txt`.
- **Result Without Maintenance (Ablated):** `step_transaction()` fails cleanly with `RuntimeError: sandbox quota exceeded` (`0/20` survive). Component is verified non-furniture (`ablated: yes`).
