# cognition/goals.md

**Purpose:** Propose candidate goals and rank them for the queue.

**Signature:** `generate(state) -> candidates`, `score(g, state) -> float`, `queue(candidates, k) -> queue`

**Inputs:** `state` — a `core/state.py` `State`; `g` — one candidate goal record, carrying `progress` (actual signed change in independently verified task-success rate for the selected operation, in [-1.0, 1.0]), `reversibility` (float in [0.0, 1.0]), `cost` (float > 0.0), and optional `deficit`; `candidates` — list of such records; `k` — int > 0, queue size.

**Outputs:** `generate` returns a list of candidate goal records, each a complete queue record — `progress`, `reversibility`, `cost`, `last_progress`, selected `action`, `deficit`, and rationale; `score` returns a float; `queue` returns the top `k` candidates by learning-progress score, with higher unmet-drive deficit breaking ties, and that list is what `State.goal_queue` holds.

**Model:** `generate` proposes one candidate per unmet drive in drive-name
order, refreshing records for already queued ids. It selects among feasible
local actions whose raw operation attempts are within two of the least-attempted
action. This exposure band is separate from reward evidence. Within the band,
a deterministic UCB-style score uses the Laplace-smoothed rate from
criterion-measured task outcomes and an exploration bonus based on the same
measured-task count for that action and globally across `_TICK_ACTIONS`.
`task_attempts` counts outcomes with an applicable measured criterion;
`task_successes` counts only successes that also pass task verification. Raw
operation attempts do not increase the UCB confidence count. Invalid or absent
success counts yield a neutral prior, and malformed operation-attempt counts
are treated as zero. The exploration bonus retains the usual floating-point
calculation for ordinary counts and switches to log-space when arbitrary-
precision task counts overflow float conversion. This remains a heuristic:
stationary bounded-reward UCB guarantees do not apply automatically to
context-specific or nonstationary task outcomes.

The pure `drives.affect(state.drives)` label changes seeded tie weights among
eligible actions: curiosity favors observation and checking, anxiety favors
validation, frustration favors context change, content favors maintaining
artifacts, and boredom favors trying less routine operations. This is a fixed
action bias, not evidence of felt emotion or learned values. The shared seeded
RNG breaks weighted ties, preserving replay. `contradict_belief` also gets a
tie weight that remains 1 for the first 50 observations and increases by one
per 100 more observations, capped at 4; the cap is applied before converting
the observation count to float, so arbitrary-size counts retain the bounded
behavior. Both biases apply only among equal UCB scores in the exploration
band. Belief assertion is unavailable until a matching sourced semantic fact
exists, and contradiction review is unavailable until a source exists.
Lifecycle rest remains outside the action sampler. A prediction-error spike
raises the research drive; the next lifecycle boundary performs checkpointed
rest and research, while the research drive creates a candidate goal using a
normal local action. Network search/fetch is reserved for checkpointed
lifecycle rest.

Candidate `progress` is the operation's observed change in cumulative
criterion-measured task-success rate; a counted positive task success must pass
verification. Malformed, non-finite, or out-of-range stored learning-progress
values are ignored and produce neutral progress, not clamped into apparently
valid evidence. Prediction-effect agreement alone does not count as task
progress; operations without an applicable task criterion have zero measured
progress. `deficit` is the current drive level and only a tie-break; non-finite
or unrepresentable optional values contribute zero, while finite values are
bounded to [0, 1]. `last_progress` is the tick of the last positive measured
task-learning change, or zero if none. A reactivated goal starts a new attempt
record while preserving its lifetime maximum measured `learning_progress_peak`;
malformed stored peaks outside [0, 1] are ignored. All actions use the
checkpointed `hands/exec.py` path. `score` is exactly
`progress * reversibility / cost`. `queue` orders by decreasing score then
decreasing deficit, preserving input order for exact ties.

**Failure modes:** non-finite or unrepresentable `progress`, `reversibility`, or `cost`, or a mathematically valid quotient that overflows the finite float range (ValueError); `cost <= 0` (ValueError — division by cost is undefined at zero); `progress` outside [-1.0, 1.0] or `reversibility` outside [0.0, 1.0] (ValueError); a missing or non-numeric field (ValueError); `k <= 0` or not an int (ValueError); `candidates` not a list or tuple (ValueError); `generate` returns `[]` when the state offers nothing (not an error).

**Invariant:** `score = progress*reversibility/cost`. Exactly that expression, no added terms, no clamping, no randomness; two calls with equal `g` and `state` return equal floats.
