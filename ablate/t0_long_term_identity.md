# Ablation: Tier 0 `long-term identity`

- **Type:** `observation` + `verified knowledge`
- **Ablated Component:** `RuntimeKernel._identity_guard_enabled = False` (disabling founding commitment lookup, `_detect_identity_contradictions`, and SQLite digest tamper verification).
- **Test:** [`test_ablation_without_identity_guard_regresses`](file:///home/Azie/marrow/regression/test_t0_long_term_identity.py#L118-L128).
- **Result With Guard:** `20/20` blind randomized runs detect trait transitions, key-only negations, numeric/forbidden constraint violations, disk tampering, and dummy-dict log replacement while keeping `0` false positives on benign English.
- **Result Without Guard (Ablated):** `identity_contradictions == []` and `state_identity()["contradictions"] == []` (`0/20` flagged). Component is verified non-furniture (`ablated: yes`).
