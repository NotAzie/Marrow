# cognition/world_model.md

**Purpose:** Learn and simulate one-step transitions in MARROW's confined filesystem from recorded before/action/after experience.

**Signature:** `capture(step) -> state`, `observe(before, action, after, outcome) -> transition`, `predict(before, action) -> report`, `simulate(before, action, sample=0) -> transition`

**Inputs:** `step` is an executor operation and args; `before` and `after` are JSON-native state snapshots; `action` is the same operation and args; `outcome` carries an effect string and success bool; `sample` is a non-negative experience index.

**Outputs:** `capture` returns confined path observations (kind, content digest/size, and bounded directory entries). `observe` constructs an immutable JSON-native transition record; the caller stores it in the same append-only episodic tick as its action outcomes. `predict` returns exact-support outcome frequencies, sample count, and empirical outcome entropy. `simulate` returns one previously observed successor state, selected by stable experience order. Unknown state/action pairs return `status: unknown` and no imagined successor.

**Failure modes:** malformed actions, state, or outcome (ValueError); path escaping the sandbox (PermissionError); invalid sample index (ValueError); corrupt episodic history (propagated ValueError).

**Model:** A state/action key is the canonical JSON of the full captured pre-state and action args, except the non-environment `subject_ref`. No generalization beyond an exact key is claimed. Transition examples are read from at most the newest 2,000 episodic records. Empirical frequencies describe those examples only; they are not calibrated probabilities. The model predicts and replays only observed one-step successors; it does not invent unobserved states or multi-step futures. `plan.dry_run` includes the model report and may use its modal effect only after at least three exact-support observations; otherwise the existing symbolic dry-run remains visible as a separate fallback.

**Invariant:** The model cannot mutate the environment, episodic history, or action inputs. It never reports a predicted successor without matching recorded transitions. Filesystem capture uses the sandbox confinement function for every path.
