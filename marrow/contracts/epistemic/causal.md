# epistemic/causal.py

**Purpose:** Distinguish associational patterns from interventional causal effects using stratified backdoor estimation and Z3 formal safety/consistency verification.

**Signature:**
- `CausalModel(min_interventions=3, alpha=0.05)` with `assess_edge(transitions, action_verb, target_outcome, confounder_keys=())`, `build_graph(transitions, specs)`, `verify_action_safety(pre_features, action)`

**Inputs:** Logged transitions carrying `pre_features`, `action_schema`, `outcome_label`, `episode_id`, and `is_intervention`.

**Outputs:** Causal edge status (`"causal_identified"`, `"associational_only"`, or `"insufficient_data"`), stratified ATE and Fisher exact p-value, and Z3 safety status (`"safe"`, `"unsafe"`, `"unknown"`).

**Failure modes:** Malformed transition records raise `ValueError`; insufficient interventional support never promotes an edge to `"causal_identified"`.

**Invariant:** Observational transitions alone never produce `"causal_identified"`; Z3 returns `"unknown"` whenever hazard prerequisites are unmeasured rather than fabricating safety.
