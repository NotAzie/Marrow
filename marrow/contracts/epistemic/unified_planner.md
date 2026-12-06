# epistemic/unified_planner.py

**Purpose:** Select actions via domain-general Horizon-2 Belief-Space Expected Free Energy (`E[U] + lambda * EIG - Risk`) over learned `UnifiedWorldModel` transition operators and sensors without domain-specific verb rules.

**Signature:**
- `UnifiedActiveInferencePlanner(epistemic_weight=60.0, shrinkage_c=0.12, risk_penalty=150.0, seed=7)` with `select_action(observation, legal_actions, context=None)`

**Inputs:** `Observation`, non-empty `legal_actions`, and `context` holding `world_model`, `belief_engine`, and episode history.

**Outputs:** Decision dict (`action`, `total`, `pragmatic`, `eig_raw`, `eig_gated`, `risk`) choosing strictly from `legal_actions`.

**Failure modes:** Empty `legal_actions` or negative hyperparameters raise `ValueError`.

**Invariant:** Zero factored-arena verb names (`purify`, `probe_conductivity`, `anneal`, `assay`, `run_smoke`, `apply_patch`) and zero scripted ScienceWorld circuit policies (`_desired_relational_action`) appear in the planner; multi-step preparatory chains emerge strictly from rolled-out information gain and Z3 safety reduction, while relational tasks fall back to spatial BFS + Hypothesis/Skill inference.
