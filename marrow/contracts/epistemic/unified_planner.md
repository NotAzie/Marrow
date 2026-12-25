# epistemic/unified_planner.py

**Purpose:** Select actions via domain-general belief-space Expected Free Energy (`E[U] + lambda * EIG - Risk`) over learned `UnifiedWorldModel` precondition-effect operators, SMDP macro-options, continuous epistemic variance, and Markov-blanket sensors without domain-specific verb rules.

**Signature:**
- `UnifiedActiveInferencePlanner(epistemic_weight=60.0, shrinkage_c=0.12, risk_penalty=150.0, seed=7)` with `select_action(observation, legal_actions, context=None)`, `allocate_budget(items, budget, cost_key="cost", value_key="value")`, `observe_outcome(predicted_success_p, actual_success, surprise=0.0)`, `metacognitive_report()`, `propose_epistemic_goals(observation, legal_actions, world_model=None, budget=5.0)`

**Inputs:** `Observation`, non-empty `legal_actions`, and `context` holding `world_model`, `belief_engine`, and episode history.

**Outputs:** Decision dict (`action`, `total`, `pragmatic`, `eig_raw`, `eig_gated`, `risk`) choosing strictly from `legal_actions`.

**Risk semantics:** The `risk` field is a cost, not a probability. A proven unsafe action receives the full penalty; empirical hazard estimates contribute proportionally. Under unknown safety, profile costs are `observation` 0, `bounded` 0.05, `irreversible` 1, `terminal` 0, and missing/unknown profile 0.1, multiplied by `risk_penalty`; larger empirical costs apply. Terminal decisions rely on expected utility, which already prices their outcomes, to avoid double-penalizing their consequences. A proven safe action uses empirical risk only.

**Failure modes:** Empty `legal_actions`, negative hyperparameters, malformed action-risk metadata, or invalid safety/profile labels raise `ValueError`.

**Invariant:** Zero factored-arena verb names (`purify`, `probe_conductivity`, `anneal`, `assay`, `run_smoke`, `apply_patch`) and zero scripted ScienceWorld circuit policies (`_desired_relational_action`) appear in the planner; multi-step preparatory chains emerge strictly from rolled-out information gain and Z3 safety reduction, while relational tasks fall back to spatial BFS + Hypothesis/Skill inference.
