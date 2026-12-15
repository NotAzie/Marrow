# Failure 016: Tier 1 `robustness vs self-delusion` Systems Review Findings

- **Date:** 2026-12-15
- **Reviewer:** `f02c779d` (Systems Code Reviewer)
- **Verdict:** `FAIL` (held at `ABSENT` before fixes)

## What Was Wrong
1. Bag-of-words `obs_toks` lacked clause boundaries: `"Sector alpha is safe, sector beta is unsafe"` retracted `alpha`, `"Sector gamma is not unsafe"` retracted `gamma` (double negation), and `"Sector delta is safe, no anomalies"` retracted `delta` (incidental negation).
2. `search_beliefs(obs, limit=50)` evicted target beliefs when >50 filler beliefs shared common tokens; non-antonym predicates (`"Pump p99 is operational"` vs `"isn't operational"`) were ignored; `p_hold == 0.50` stayed `"verified"`.
3. `belief.retracted` event emission compared `len(retracted_beliefs)` which stopped firing once capped at 256.
4. `test_t1_robustness_vs_self_delusion.py` did not cover multi-clause, double-negation, non-antonym, >50 filler beliefs, or `p_hold == 0.50`.

## Rule Changed
- Parse observations clause-by-clause (`[,.;:\n]+`), expand `n't` contractions, compute polarity-aware double-negation resolution, support general predicate negation outside `pol_words`, query active non-retracted beliefs without 50-row stopword eviction, set `status="contradicted"` at `p_hold == 0.50`, and emit `belief.retracted` per-step via `last_retracted_ids`.
