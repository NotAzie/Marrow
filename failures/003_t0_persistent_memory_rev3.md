# Failure Ledger 003 — Cycle 1 Revision 3 Held by Breaker

- **Type:** `observation` + `verified knowledge`
- **Prior Outcome:** Breaker (`6100807f`) exposed two concrete flaws in Revision 3 plus one action-grounding hazard:
  1. `cue_tier = 2` lumped `df=5` recent distractors (`"calibration"` at `tick=4999`) with `df=1` (`"CUE77X"` at `tick=0`) and sorted `-tick` first, completely evicting `CUE77X` from `LIMIT 5`.
  2. Rev 3 test had moved `new_secret` to `tick=4950` (`age_ticks=150`) and dropped `assertGreaterEqual(recs[0]["age_ticks"], 5000)`, no longer proving 5,000-tick survival at `recs[0]`.
  3. `memory_assisted_action` could be tricked by negated clauses (`"do not apply OLD123, use SEC99"`).
- **Rules Changed:**
  1. Never flatten distinct rare-IDF terms into one global `-tick` bucket: group only facts that genuinely share the same specific rare cue (`df <= max(4, 0.2% of docs)`) and apply `tick DESC` supersession strictly within shared-cue clusters, comparing across distinct cues by full `spec_score`.
  2. Restore `new_secret` at `anchor_tick + 50` BEFORE all 5,000 distractors so `recs[0]["age_ticks"] >= 5000` is strictly enforced at recall time alongside `df=5` recent distractors.
  3. Add clause-level negation scoring in `RuntimeKernel.memory_assisted_action()`.
