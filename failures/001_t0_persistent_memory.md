# Failure Ledger 001 — Tier 0 `persistent memory` Falsified by Breaker

- **Type:** `observation` + `verified knowledge`
- **Prior Prediction / Brier Failure:** Cycle 1 predicted `0.90` that initial FTS5 `spontaneous_recall` was sufficient; Skeptical Breaker (`6100807f`) falsified the claim across three real adversarial classes (`Brier = (0.90 - 0.0)^2 = 0.81`).
- **Exact Defects Found:**
  1. **OR-sum dilution + test-coupled stopwords:** `_STOPWORDS` stripped `"routine"`, `"log"`, `"entry"`, `"nominal"` matching test text; unweighted `" OR "` BM25 sum let 6 semi-rare distractor rows matching 5 boilerplate terms (`coolant sensor sweep inspection corridor`, sum `-33.5`) push a single hapax cue (`CUE77X`, `-8.5`) out of `LIMIT 5`.
  2. **64-token digit truncation & zero morphology:** Filtering/sorting `[:64]` by digit presence let 64 long timestamps/hex IDs evict shorter cue words (`CUE99`), and exact `[a-z0-9_]+` matching failed completely on inflections (`leaks` vs `leaking`, `valves` vs `valve`, `cooling` vs `coolant`).
  3. **Stale tie-breaks & unpersisted ungrounded `perceive`:** `mf.tick ASC` ranked obsolete `SEC_OLD` ahead of updated `SEC_NEW`; `COUNT(*) + idx` collided after deletes; `RuntimeKernel.perceive()` left `spontaneous_recollections` in RAM without persisting state or affecting behavioral action selection.
- **Rules Changed:**
  1. Remove synthetic query-length limits by resolving document frequencies (`memory_term_df`) BEFORE FTS5 execution, dropping `df=0` noise tokens immediately and ranking by sublinear specificity (`max_idf + 0.15 * sqrt(sum_other_idfs)`) + `mf.tick DESC`.
  2. Enable SQLite FTS5 `tokenize='porter unicode61'` so morphological variants align automatically without custom word lists.
  3. Persist `perceive()` state durably and assert **behavioral consumption** (an agent selecting `<SEC_NEW>` action solely from unprompted recall after `>=5,000` ticks and restart).
