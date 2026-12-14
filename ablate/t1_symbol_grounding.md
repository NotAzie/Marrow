# Ablation: Tier 1 `symbol grounding`

- **Component ablated:** `RuntimeKernel._symbol_grounding_enabled = False` (disables token-consequence LLR inference in `predict_consequence()`).
- **Test:** `regression/test_t1_symbol_grounding.py::TestTier1SymbolGrounding::test_ablation_without_symbol_grounding_fails_20_runs` (`N=20` blind runs).
- **Result:** `20/20` runs returned `consequence = None` on fresh-context undefined-token queries when ablated.
- **Verdict:** **Load-bearing** (not furniture).
