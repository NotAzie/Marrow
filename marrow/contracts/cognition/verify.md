# cognition/verify.md

**Purpose:** Decide whether an artifact meets stated criteria, independently of how it was made.

**Signature:** `check(artifact, criteria) -> Verdict(pass, reason)`; `class Verdict(pass, reason)`

**Inputs:** `artifact` — the object or reference produced by the act stage; `criteria` — list of explicit, checkable predicates (types, shapes, values, invariants), each independently evaluable. For `file_equals`, `artifact` is a sandbox-relative or absolute file path and the criterion carries an `expected` UTF-8 string.

**Outputs:** A `Verdict` with `pass` — bool — and `reason` — a concrete, specific sentence naming which criterion failed or that all passed. On the Python object the field is spelled `pass_`, because `pass` is a reserved word; `check` returns a Verdict whose `pass_` attribute holds the verdict.

**Model:** supported kinds are `exists` (`artifact is not None`), `json_native` (round-trips `json.dumps` with `allow_nan=False`), and `file_equals` (independently re-reads the artifact path through `hands/sandbox.py` and compares exact UTF-8 contents with `expected`). A path outside the sandbox cannot pass. Criteria describe externally accepted task outcomes and must not be inferred from the planner's rationale or dry-run trace. `check` can test the supplied predicate; it cannot determine whether the task specification itself is meaningful or correct. `criteria` must be a non-empty list of predicate dicts — an empty list is rejected rather than passing vacuously. `check` evaluates every criterion, collects each failure, and returns one Verdict whose reason names them all; the passing reason names the criteria it checked. A criterion whose evaluation raises is treated as unmet and reported with the exception in its reason, and an unknown kind is a failure naming that kind, so an unrecognised predicate can never silently pass. `check` mutates neither argument and cannot see a plan or trace: it imports no planning module.

**Failure modes:** malformed `criteria` (ValueError: not a list, empty, an element that is not a dict, or a missing/empty `kind`/`name`; `file_equals` without a string `expected`); `Verdict` given a non-bool `pass_` or an empty `reason` (ValueError); `artifact` missing or unreadable (Verdict with `pass=False`, reason states the access failure — never an exception for a verification failure); a criterion that cannot be evaluated is reported as failed with `reason` saying so.

**Invariant:** Receives NO planner reasoning, shares no mutable state with `plan`. It sees the artifact and the criteria only — never the plan, never the dry-run trace, never a mutable object also handed to `cognition/plan.py`. File predicates independently read only sandbox-confined paths.
