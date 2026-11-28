# cognition/goals.md

**Purpose:** Propose candidate goals and rank them for the queue.

**Signature:** `generate(state) -> candidates`, `score(g, state) -> float`, `queue(candidates, k) -> queue`

**Inputs:** `state` — a `core/state.py` `State`; `g` — one candidate goal record, carrying `progress` (actual signed change in success rate for the selected operation, in [-1.0, 1.0]), `reversibility` (float in [0.0, 1.0]), `cost` (float > 0.0), and optional `deficit`; `candidates` — list of such records; `k` — int > 0, queue size.

**Outputs:** `generate` returns a list of candidate goal records, each a complete queue record — `progress`, `reversibility`, `cost`, `last_progress`, selected `action`, `deficit`, and rationale; `score` returns a float; `queue` returns the top `k` candidates by learning-progress score, with higher unmet-drive deficit breaking ties, and that list is what `State.goal_queue` holds.

**Model:** `generate` proposes one candidate per unmet drive in drive-name order, refreshing records for already queued ids. It selects a local sandbox action using the shared seeded RNG, so an equal seed and state choose the same action without round-robin behavior. The seeded action sampler leaves the review weight at 1 for the first 50 observations, then raises `contradict_belief`'s relative weight by one for each 100 more observations, capped at 4. This lets memory review increase without changing the initial action mix or starving other verbs; review is unavailable until an episode source exists. Network search/fetch is reserved for checkpointed lifecycle rest; a prediction-error spike selects a checkpointed rest action and creates a research goal. At energy deficit 0.75 or above, it selects rest directly. Candidate `progress` is that operation's recorded change in cumulative success rate, not need completion or surprise. `deficit` is the current drive level and only a tie-break. `last_progress` is the tick of the last positive measured learning change, or zero if none. A reactivated goal starts a new attempt record while preserving its lifetime maximum measured `learning_progress_peak`. All actions use the checkpointed `hands/exec.py` path. `score` is exactly `progress * reversibility / cost`. `queue` orders by decreasing score then decreasing deficit, preserving input order for exact ties.

**Failure modes:** `cost <= 0` (ValueError — division by cost is undefined at zero); `progress` outside [-1.0, 1.0] or `reversibility` outside [0.0, 1.0] (ValueError); a missing or non-numeric field (ValueError); `k <= 0` or not an int (ValueError); `candidates` not a list or tuple (ValueError); `generate` returns `[]` when the state offers nothing (not an error).

**Invariant:** `score = progress*reversibility/cost`. Exactly that expression, no added terms, no clamping, no randomness; two calls with equal `g` and `state` return equal floats.
