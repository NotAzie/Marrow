# Failure 009: Tier 1 `symbol grounding` Systems Review Findings

- **Date:** 2026-12-14
- **Reviewer:** `106fea86` (Systems Code Reviewer)
- **Verdict:** `FAIL` (held at `ABSENT` before fixes)

## What Was Wrong
1. `predict_consequence` used a symmetric `1/K` Dirichlet prior (`(tc.get(c, 0) + alpha) / (tok_tot + K * alpha)`) instead of prior-informed pseudocounts `M * p_c`, causing low-count tokens exclusively associated with a majority class to get negative LLR for the majority class and positive LLR for the minority class.
2. `ground_observe` had no vocabulary cap on `self_model["grounded_symbols"]["tok_counts"]`, allowing unbounded state bloat.
3. `_tokenize_grounding(None)` turned `None` into `["none"]`, and punctuation-only text incremented `conseq_counts` without tokens.
4. `regression/test_t1_symbol_grounding.py` only tested balanced priors (`1:1:1`) and zero seen distractors at test time.

## Rule Changed
- Always use empirical-prior-centered Dirichlet pseudocounts `(tc.get(c, 0) + M * p_c) / (tok_tot + M)` when computing log-likelihood ratios over imbalanced classes, and cap persisted token vocabularies in `self_model`.
