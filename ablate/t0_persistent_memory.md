# Ablation: Tier 0 `persistent memory`

- **Type:** `observation` + `verified knowledge`
- **Ablated Component:** `RuntimeKernel._spontaneous_recall_enabled = False` (bypassing `CognitiveStore.spontaneous_recall` SQLite FTS5 `porter unicode61` + `fts5vocab` IDF union-find recall hook).
- **Test:** [`test_ablation_without_spontaneous_fts_recall_regresses`](file:///home/Azie/marrow/regression/test_t0_persistent_memory.py#L121-L140).
- **Result With Component:** `20/20` blind randomized runs select `use {new_secret}` cleanly across restarts after `>= 5,050` ticks.
- **Result Without Component (Ablated):** Returns `spontaneous_recollections == []`; `memory_assisted_action` falls back to `"abort_noop"` (`0/20` target actions recovered). Component is verified non-furniture (`ablated: yes`).
