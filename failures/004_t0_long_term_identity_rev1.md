# Failure Ledger 004 — Cycle 2 Revision 1 Held by Breaker

- **Type:** `observation` + `verified knowledge`
- **Prior Outcome:** Revision 1 predicted `0.85`; Skeptical Breaker (`6100807f`) exposed regex false-positives/negatives, 2PC/tamper blind spots, and hardcoded test-pair coupling (`Brier = (0.85 - 0.0)^2 = 0.7225`, holding status at `ABSENT`).
- **Exact Defects Found:**
  1. **Regex false positives & misses:** `<key> is <status>` tripped on `"home_sector is online"`/`"core_directive is active"`; unscoped clause negation flagged `"Never compromise conservative risk_posture"`; `"Changed core_directive from X to Y"` and `"no longer conservative"` / `"Rejecting conservative"` missed.
  2. **Overwrite & disk-tamper gaps:** Re-calling `establish_identity()` silently replaced `commits[-1]`; `state_identity()` returned untrusted `sm_cons`; `perceive()` read `identity_traits` from `state.json` instead of SQLite authoritative commitment; wiping `identity_contradictions = []` on disk went unnoticed.
  3. **Hardcoded test pairs & zero behavioral impact:** Antonym pairs mirrored test `_POSTURES`; `identity` checks never constrained `memory_assisted_action` or runtime behavior.
- **Rules Changed:**
  1. Scope negation tightly to proximate negated assertion (`not/never/no longer/rejecting/abandoning ... <val>`) excluding defense idioms (`never compromise/abandon/violate/reject ...`), exclude status adjectives from `<key> is <adj>`, and parse explicit transitions (`from X to Y`, `change/switch <k> to <v>`).
  2. Anchor `establish_identity` against founding SQLite commitment (rejecting silent overrides and recording contradictions inside SQLite `trust_meta` + `commitments`), and enforce SQLite authoritative traits/constraints/contradictions in `perceive()`, `state_identity()`, and `memory_assisted_action()`.
  3. Expand semantic poles broadly (`honest`/`deceptive`, `cautious`/`impulsive`, etc.) AND test unseen traits never appearing in test constants, plus assert behavioral rejection on tampered/contradictory actions.
