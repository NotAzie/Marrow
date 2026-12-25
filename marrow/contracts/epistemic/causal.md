# epistemic/causal.py

**Purpose:** Distinguish associational patterns from interventional causal effects using stratified Cochran-Mantel-Haenszel / Fisher exact testing and general Z3 hazard-axiom safety synthesis.

**Signature:**
- `CausalModel(min_interventions=3, alpha=0.05)` with `assess_edge(transitions, action_verb, target_outcome, confounder_keys=())`, `build_graph(transitions, specs)`, `verify_action_safety(pre_features, action_verb, known_hazards=())`, `discover_structure(rows, variables=None, max_cond_set=2)`

**Inputs:** Logged transitions carrying `pre_features`, `action_schema`, `outcome_label`, `episode_id`, and `is_intervention`.

**Outputs:** Causal edge status (`"causal_identified"`, `"associational_only"`, or `"insufficient_data"`), stratified ATE and CMH/Fisher p-value, discovered hazard/safe strata, and Z3 safety status (`"safe"`, `"unsafe"`, `"unknown"`).

**Failure modes:** Malformed transition records raise `ValueError`; insufficient interventional support never promotes an edge to `"causal_identified"`.

**Invariant:** Observational transitions alone never produce `"causal_identified"`; Z3 returns `"unknown"` whenever hazard prerequisites or exogenous risk are unmeasured rather than fabricating safety.
