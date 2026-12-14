# Failure Ledger 002 — Cycle 1 Revision 2 Held by Breaker

- **Type:** `observation` + `verified knowledge`
- **Prior Prediction / Outcome:** Revision 2 predicted `0.85`; Skeptical Breaker (`6100807f`) found 2 concrete bugs + 1 ranking trap before promotion (`Brier = (0.85 - 0.0)^2 = 0.7225`, holding status at `ABSENT`).
- **Exact Defects Found:**
  1. **SQL `LIMIT` pre-eviction:** `LIMIT 40 / 60` on `bm25()` in SQL evicted `df=1` targets when `60+` 5-term distractors filled the SQL result window before Python computed `spec_score`.
  2. **Zombie FTS5 rows & test-local behavioral closure:** Deleting from `memory_facts` left stale index entries in `memory_facts_fts` / `memory_facts_fts_vocab`; `perceive()` bypassed 2PC `step_transaction`; behavioral action selection lived in a test closure rather than `RuntimeKernel`.
  3. **Stale correction trap:** Adding extra `0.15*sqrt(other_sum)` and `confidence` ahead of `tick DESC` allowed an older stale fact with extra boilerplate (`SEC_OLD`, `tick=10`) to beat a shorter/lower-confidence correction (`SEC_NEW`, `tick=4900`) sharing the exact sharpest cue (`CUE1234`).
- **Rules Changed:**
  1. Fetch per-term FTS5 candidates individually for top sharp rare terms BEFORE global reranking so multi-term distractors never crowd out `df=1` cues in SQL `LIMIT`.
  2. Enforce FTS5 delete integrity via SQLite `AFTER DELETE` trigger + `delete_fact()`, execute `perceive()` via `step_transaction` 2PC, and implement native `RuntimeKernel.memory_assisted_action()`.
  3. Quantize sharpest cue `max_idf` (`0.25` bands) and break ties with `tick DESC` ahead of boilerplate `other_sum` / initial `confidence`.
