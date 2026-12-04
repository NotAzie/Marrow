# epistemic/abstraction.py

**Purpose:** Discover predictive-equivalence state abstractions via prequential Minimum Description Length (MDL), induce transferable multi-step options/skills, and provide a non-parametric trajectory-kernel comparator (H1a vs H1b).

**Signature:**
- `evaluate_prequential_mdl(transitions, feature_subset, kappa=0.75, alpha_prior=0.5) -> dict`
- `MDLAbstractor(kappa=0.75, alpha_prior=0.5, min_samples=12)` with `fit(transitions, action_schema)`
- `TrajectoryKernelModel(bandwidth=1.0, alpha_prior=0.5)` with `fit(transitions)`, `predict(features, action_schema)`
- `SkillInducer(min_support=2)` with `induce(episodes)`, `match_skills(observation, skills)`

**Inputs:** Transition records with `pre_features`, `action_schema`, `outcome_label`, and `episode_id`; complete episode trajectories for skill induction.

**Outputs:** Selected minimal feature subset with `mdl_score`, `preq_nll`, `param_count`, `dropped_features`; induced lifted multi-step skills.

**Failure modes:** Empty or malformed transitions raise `ValueError`; insufficient samples return the unpruned concrete feature set rather than prematurely dropping features.

**Invariant:** Abstraction selection uses strictly out-of-sample prequential NLL evaluated before updating counts on each transition; no future-split or test-set data may influence feature selection.
