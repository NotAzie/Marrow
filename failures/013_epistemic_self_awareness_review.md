# Failure 013: Tier 1 `epistemic self-awareness` Systems Review Findings

- **Date:** 2026-12-14
- **Reviewer:** `00a7e011` (Systems Code Reviewer)
- **Verdict:** `FAIL` (held at `ABSENT` before fixes)

## What Was Wrong
1. Porter-stemmed `spontaneous_recall` conflated `"compute"`/`"computer"` with `"computing"`, and OR-matching in `spontaneous_recall` / `search_beliefs` caused multi-word/negated probes (`"Protocol unknown_xyz"`, `"not computing"`) and shared-word contradicted beliefs to false-trigger.
2. `epistemic_audit` ignored `fact["confidence"]` (marking `confidence=0.05` facts as `"verified"`).
3. High-entropy grounded tokens (50/50 split across consequences) with `n >= min_evidence` were marked `"verified"` instead of ambiguous/unknown.
4. `min_evidence <= 0` silently clamped to `1` instead of raising `ValueError`, and duplicate probes produced duplicate list entries.
5. `test_t1_epistemic_self_awareness.py` omitted `predictive_cal`, authorized `calibration_domains`, `verified`/`unverified` beliefs, high-entropy symbols, low-confidence facts, and edge cases.

## Rule Changed
- Require `confidence >= 0.5`, exact token coverage (`probe_tokens <= statement_tokens`), and negation parity for `memory_facts`/`beliefs` matches; reject high-entropy grounded symbols (`max_p < 0.65` when `K >= 2`) as `"ambiguous_evidence"`; raise `ValueError` on `min_evidence <= 0`; deduplicate probes preserving order.
