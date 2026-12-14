# Failure Ledger 005 — Cycle 2 Revision 2 Held by Breaker

- **Type:** `observation` + `verified knowledge`
- **Prior Outcome:** Skeptical Breaker (`2c5f7540`) exposed 4 concrete defects in Rev 2 (`kernel.py` + `sqlite_store.py`), holding `long-term identity` at `ABSENT`:
  1. `m_trans` & `m_is` triggered false positives on benign English (`"core_directive to remain safe"`, `"home_sector is currently ..."`, `"I will not be reckless, nor impulsive"`).
  2. Negating a trait key without repeating its value (`"Abandon core_directive"`, `"Disable risk_posture"`), numeric `identity_constraints` (`"safety_min = 0.10"`), and traits outside the 5 hardcoded antonym groups were missed.
  3. `state_identity()` mutated SQLite on read, only checked `len(sm_recorded) < len(db_recorded)` (bypassable via dummy dicts), and `load_commitments(..., limit=1)` fetched newest rather than founding row.
  4. `memory_assisted_action(..., default_action=None)` could fall back to a contradictory `candidate_actions[0]`.
- **Rules Changed:**
  1. Restrict `m_trans` to explicit assignment/transition syntax, skip adverbs/modifiers before trait values, and extend antonym negation guards across `"nor"`, `"without"`, `"neither"`.
  2. Support key-only negation, numeric/forbidden `identity_constraints` checking (`_min`, `_max`, `*_forbid`), and test traits genuinely outside any hardcoded antonym table.
  3. Make `state_identity()` strictly read-only, compare full contradiction lists for tamper equality, and read founding commitment `commits[0]` via `limit=100`.
  4. Return `"abort_identity_conflict"` when `not integrity_ok` or no candidate action is identity-safe and `default_action is None`.
