# core/drives.py

**Purpose:** Move drive levels over time and translate them into an affect label.

**Signature:**
- `decay(vec, dt) -> vec`
- `satisfy(vec, drive, amount) -> vec`
- `affect(vec) -> str`
- `revise(weights, outcomes) -> weights`
- `resolve_conflict(vec, weights=None) -> report`
- `demote_stalled(goals, n) -> goals`

**Inputs:** `vec` = dict[str, float] finite drive levels in [0.0, 1.0]; `dt` = finite seconds elapsed, >= 0; `drive` = key present in `vec`; `amount` = finite float >= 0; `goals` = ordered list of goal dicts with a nonnegative integer `last_progress`; `n` = int >= 0, ticks without progress that counts as stalled.

**Outputs:** A new dict for `decay`/`satisfy`/`revise` (input not mutated); `affect` returns one label from a fixed closed vocabulary; `demote_stalled` returns a new ordered list where goals stalled for `n` or more ticks are moved behind the others, their content unchanged.

**Model:** `decay` multiplies each level by `exp(-0.1 * dt)` and clamps. `satisfy` subtracts `amount` from the named drive — a met need lowers the level — and clamps. The affect vocabulary is closed: `content`, `curious`, `anxious`, `frustrated`, `bored`, chosen by mean level and spread (mean >= 0.75 -> `frustrated`; spread >= 0.5 -> `anxious`; mean >= 0.5 -> `curious`; mean >= 0.25 -> `content`; else `bored`). `demote_stalled` has no tick parameter, so the newest `last_progress` in the batch stands in for the current tick.

`resolve_conflict` returns a soft ranking of unmet drive levels (`deficit == level`, where higher level means greater unmet need, matching `satisfy`, `goals`, and `lifecycle`) using bounded
weights and a safety-priority adjustment when `safety >= safety_floor` (0.55). Its reported `safety_floor` is not
an action-level constraint: the ranking does not veto an action or certify
that an action is safe. Concrete action restrictions must remain in their
path-specific planner/executor checks; those checks are not a general risk or
utility model.

**Failure modes:** unknown `drive` key (KeyError); non-finite/out-of-range drive values, non-finite or negative `dt`/`amount`, invalid `n`, or a goal without a nonnegative integer `last_progress` (ValueError); `amount` pushing a level past [0.0, 1.0] is clamped, never wrapped; `affect` on an empty or malformed vec (ValueError).

**Invariant:** `affect` is a pure function of `vec`, no I/O, no randomness. Called twice on equal input in the same process it returns the same string, reads no clock, no files, no globals, no environment.
