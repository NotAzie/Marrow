# cognition/plan.md

**Purpose:** Turn one goal into ordered steps, and rehearse them without touching reality.

**Signature:** `expand(goal, state) -> steps`, `dry_run(steps, state) -> trace`

**Inputs:** `goal` — one goal record from `cognition/goals.py`; `state` — a `core/state.py` `State`; `steps` — ordered list of step records, each naming an operation understood by `hands/exec.py`.

**Outputs:** `expand` returns an ordered list of steps, each with `op`, `args`, and expected `effect`; `dry_run` returns a trace: the same steps annotated with predicted effects, predicted predicate results, and predicted cost, with no side effects.

**Model:** `expand` first creates and reads a goal note inside the sandbox, then adds one action step selected by `cognition/goals.py` from the 21-action vocabulary. Goal note paths rotate through eight-tick cycles to bound storage while ensuring the same path cannot create an unbounded repeated-action run. File paths are derived from the safe goal id and one of four fixed topics. `fetch_paper` requires a source id in the durable research ledger; belief assertions use an existing sourced semantic fact. No fallback paper ids or generated claims are used as evidence. `dry_run` returns one entry per step: `{"step", "op", "args", "model", "predicted_effect", "predicates", "cost"}`. Predicates are `within_sandbox` and `affordable_in_budget`; every path operand is checked and the summed charge uses the executor's mutation-only cost table. Read-only queries and inspections cost zero but still receive checkpoints before execution. The dry run predicts fixed observed effects and create/update/unchanged file effects where bytes are known. An unmodellable step is marked unknown rather than guessed; an op outside the sandbox allowlist rejects the plan.

**Failure modes:** empty goal or goal without `progress`/`reversibility`/`cost` (ValueError); a step naming an unknown op (ValueError, whole plan rejected); `dry_run` on a step it cannot model (trace entry marked `unknown`, planner must not act on it); `steps` not a list or tuple, or a step that is not a dict (ValueError).

**Invariant:** `dry_run` must not mutate anything. It reads state, budget and confined sandbox bytes, writes no memory, files or checkpoints, uses no clock-dependent behavior, and the state object it was handed is equal before and after the call.
