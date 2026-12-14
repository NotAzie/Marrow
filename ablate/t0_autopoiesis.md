# Ablation: Tier 0 `autopoiesis`

- **Component ablated:** `RuntimeKernel._autopoiesis_enabled = False` (disables `RuntimeKernel.self_heal()` across `load_or_init_state()`, `perceive()`, and `step_transaction()`).
- **Test:** `regression/test_t0_autopoiesis.py::TestTier0Autopoiesis::test_ablation_without_autopoiesis_fails_on_broken_components` (`N=20` blind runs).
- **Result:** `20/20` runs failed without autopoiesis:
  1. Corrupt `state.json` raised `JSONDecodeError` on `load_or_init_state()` instead of reconstituting from post-commit checkpoints.
  2. Same-count stale `memory_facts_fts` corruption returned `spontaneous_recollections == []` on `perceive()`.
  3. Quarantined plugin remained `quarantined == True` after transient faults cleared.
- **Verdict:** **Load-bearing** (not furniture).
