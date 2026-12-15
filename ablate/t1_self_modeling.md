# Ablation: Tier 1 `self-modeling`

- **Component ablated:** `RuntimeKernel._self_modeling_enabled = False` (disables hierarchical Dirichlet self-policy updates and returns blind uniform `1/K` distribution).
- **Test:** `regression/test_t1_self_modeling.py::TestTier1SelfModeling::test_ablation_without_self_modeling_fails_20_runs` (`N=20` blind runs).
- **Result:** `20/20` runs emitted uniform `{a: 0.25}` with `TVD > 0.25` against own true non-uniform distribution.
- **Verdict:** **Load-bearing** (not furniture).
