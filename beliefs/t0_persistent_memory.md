# Belief: Tier 0 `persistent_memory` (Revision 2 post-Breaker)

- **Type:** `belief` / `hypothesis` -> `prediction`
- **Claim:** Replacing raw `OR`-sum FTS5 retrieval with (1) `memory_term_df` exact IDF filtering (eliminating `df=0` timestamp/hex flood before candidate lookup), (2) FTS5 `tokenize='porter unicode61'` morphological stemming, (3) sublinear specificity scoring (`max_idf + 0.15 * sqrt(sum_other_idfs)` breaking ties by `confidence DESC, tick DESC`), and (4) persistent `RuntimeKernel.perceive()` + `RuntimeKernel.step_with_recall()` action grounding will pass `20/20` blind `>=5,000`-tick runs including all three Breaker attacks.
- **Falsification condition:** Any of 20 blind state-reset seeds failing behavioral target selection (`SEC_NEW` chosen accurately without prompt across restarts, 64 hex noise tokens, 6+ multi-word semi-rare distractors, inflected paraphrase, and `SEC_OLD -> SEC_NEW` updates), OR ablation failing to regress below `20/20`.
- **Prior confidence:** `0.85` (revised downward from `0.90` per `LOOP.md` calibration penalty rule after Failure 001).

## Ledger
- `2026-12-07`: Rev 1 `0.90` -> FALSIFIED (`failures/001_t0_persistent_memory.md`, `Brier = 0.81`).
- `2026-12-07`: Rev 2 `0.85` -> pre-test prediction for IDF + Porter + persisted behavioral grounding.
