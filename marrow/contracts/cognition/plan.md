# cognition/plan.md

**Purpose:** Turn one goal into ordered steps, and rehearse them without touching reality.

**Signature:** `expand(goal, state) -> steps`, `dry_run(steps, state) -> trace`

**Inputs:** `goal` — one goal record from `cognition/goals.py`; `state` — a `core/state.py` `State`; `steps` — ordered list of step records, each naming an operation understood by `hands/exec.py`.

**Outputs:** `expand` returns an ordered list of steps, each with `op`, `args`, and expected `effect`; `dry_run` returns a trace: the same steps annotated with predicted effects, predicted predicate results, and predicted cost, with no side effects.

**Model:** `expand` first creates and reads a goal note inside the sandbox, then adds one action step selected by `cognition/goals.py` from the 21-action vocabulary. Goal note cadence refines from one path per eight ticks to one per tick as recorded observations accumulate (one refinement step per 50 observations); cycle ids wrap at 64, bounding workspace storage per goal while making mature work less repetitive. The note and every step carry a `subject_ref`: one seeded selection from up to 200 prior episodic ids named by the self-model, so the work log cites the experience it is considering without creating one file per episode. A `contradict_belief` action retrieves the claim from the latest tick episode and checks that exact observed claim against held beliefs; it refuses to invent a claim if that episode is unavailable. `fetch_paper` uses a paper id from the durable research ledger; belief assertions use an existing sourced semantic fact chosen deterministically from matching facts with the shared seeded RNG. No fallback paper ids or generated claims are used as evidence. `dry_run` returns one entry per step: `{"step", "op", "args", "model", "predicted_effect", "predicates", "cost"}`. Predicates are `within_sandbox` and `affordable_in_budget`; every path operand is checked and the summed charge uses the executor's mutation-only cost table. Read-only queries and inspections cost zero but still receive checkpoints before execution. The dry run predicts fixed observed effects and create/update/unchanged file effects where bytes are known. An unmodellable step is marked unknown rather than guessed; an op outside the sandbox allowlist rejects the plan.

**Failure modes:** empty goal or goal without `progress`/`reversibility`/`cost` (ValueError); a step naming an unknown op (ValueError, whole plan rejected); `dry_run` on a step it cannot model (trace entry marked `unknown`, planner must not act on it); `steps` not a list or tuple, or a step that is not a dict (ValueError).

**Invariant:** `dry_run` must not mutate anything. It reads state, budget and confined sandbox bytes, writes no memory, files or checkpoints, uses no clock-dependent behavior, and the state object it was handed is equal before and after the call.
