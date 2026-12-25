# reasoning/abduction_analogy.py

**Purpose:** Provide parsimonious backward-chaining abductive explanation generation (`AbductiveReasoner`) and Gentner Structure-Mapping Engine relational analogy transfer (`AnalogicalMapper`).

**Signature:**
- `AbductiveReasoner(max_depth=8, default_cost=1.0)`
- `AnalogicalMapper(beam_width=24)`
- `CreativeSynthesizer(seed=7)`

**Inputs:** Observation atoms, Horn/causal rules, integrity nogoods, and base/target relational edge graphs.

**Outputs:** Ranked minimal consistent abductive explanations (`assumptions`, `cost`, `log_prob`, `proof_steps`) and 1-to-1 structural entity mappings with projected candidate inferences.

**Failure modes:** Empty observations or malformed rules/edges raise `ValueError`; contradictory explanations are pruned.

**Invariant:** Pure Python stdlib, deterministic tie-breaking, zero hardcoded domain vocabularies.
