# representation/schemas.py

**Purpose:** Provide declarative typed `FrameSchema` & `SchemaLibrary` (`schemas`) and lifted variable-parameterized `ProceduralSchema` & `ProcedureInducer` (`procedural representations` + `compositionality`).

**Signature:**
- `FrameSchema(name, slots, defaults=None, constraints=None, preconditions=None, effects=None)`
- `SchemaLibrary()`
- `ProceduralSchema(name, params, preconditions, steps, effects, support=1, successes=1)`
- `ProcedureInducer(min_support=2)`

**Inputs:** Partial/complete slot observation dicts, entity type maps, role-lifted trajectory histories from `EpisodicTraceStore`, and goal states.

**Outputs:** Unified variable bindings (`?slot -> value`), default-completed frame instances, constraint violation reports, and induced lifted parameterized skill macros with verified precondition matching and hierarchical step expansion.

**Failure modes:** Invalid slot constraints, conflicting variable unifications without match fallback, or invalid induction support thresholds raise `ValueError` or return explicit mismatch diagnostics.

**Invariant:** Variable bindings remain consistent across all steps of a schema/procedure; schema grounding preserves compositional systematicity across unseen role-filler pairings.
