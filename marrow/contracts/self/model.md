# self/model.md

**Purpose:** Hold what the organism currently believes about itself.

**Signature:** `update(observation)`, `describe() -> text`

**Inputs:** `observation` — a JSON-native record of the organism's own behavior and outcomes (an episode id, a metric sample, a verdict, a critic note). It carries a non-empty `kind` (that is how observations group) and names its provenance with a non-empty `source` id or an `episode` value.

**Outputs:** `update` returns the new self-model dict; `describe()` returns a first-person human-readable summary of observed history, current goal, and tested action-prediction skill.

**Failure modes:** non-JSON-native observation (ValueError); observation with no identifiable source (ValueError); `describe()` before any update (returns an explicit "no model yet" text, not an exception).

**Model:** the model lives in `$MARROW_DATA/self_model.json`, written atomically (staging file, `fsync`, `os.replace`) as `{observations, updated, kinds, last, source, last_kind, skills, research, prediction_errors, last_prediction_error_tick, prediction_error_ticks, goal_last_selected, goal_ledger}`. Goal ledger entries track active/completed/abandoned status, creation tick, the measured peak change in action success rate, attempts, stalls, and cumulative event counts. Operation progress is `(correct_after / attempts_after) - (correct_before / attempts_before)` for the observed attempt. Two successful-operation prediction mismatches within five ticks raise a research drive; failed operations and passive clock changes are excluded by the noisy-TV filter. A rest observation may add a source id even when a paper fetch failed. `describe()` uses recorded evidence only. `update` returns a fresh copy, and `describe()` is pure for a given store.

The "only the organism writes it" invariant is a calling policy this module cannot enforce: there is no caller check, and the honest statement of it is that nothing outside the organism's tick is given a reason to call `update`.

**Invariant:** Only the organism writes it. `self/model.py` is written solely from inside the organism's own tick — never by the human, never by an outside tool — and no read path (`describe`) mutates it. Skill accuracy and learning progress are computed solely from verified, recorded outcomes; surprise or action count alone never increases skill.
