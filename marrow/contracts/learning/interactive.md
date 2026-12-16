# learning/interactive.py

**Purpose:** Implement reinforcement (`TemporalDifferenceLearner`, `ActorCriticLearner`), imitation (`DAggerImitationLearner`), curriculum (`MasteryCurriculumScheduler`), few-shot (`PrototypicalFewShotLearner`), zero-shot (`AttributeZeroShotLearner`), causal (`InterventionalCausalLearner`), and active learning (`ActiveQuerySelector`).

**Signature:**
- `TemporalDifferenceLearner(n_actions, feature_dim, lr=0.1, gamma=0.95, trace_decay=0.5, epsilon=0.15, seed=17)`
- `ActorCriticLearner(n_actions, feature_dim, actor_lr=0.08, critic_lr=0.12, gamma=0.95, seed=17)`
- `DAggerImitationLearner(feature_dim, n_actions, lr=0.15, beta_decay=0.85, seed=17)`
- `MasteryCurriculumScheduler(task_tiers, mastery_threshold=0.80, regress_threshold=0.35, window=6)`
- `PrototypicalFewShotLearner(feature_dim, temperature=1.0)`
- `AttributeZeroShotLearner(feature_dim, attr_dim, lr=0.1, l2=1e-4)`
- `InterventionalCausalLearner(feature_dim, outcome_dim=1, task="classification", lr=0.1, l2=1e-4)`
- `ActiveQuerySelector(strategy="margin")`

**Inputs:** MDP transitions `(x, a, r, x', done)`, rollout trajectories, support sets, unseen class attribute descriptors, interventional observations, and unlabeled pools.

**Outputs:** Policy actions, TD/advantage errors, curriculum tiers, few/zero-shot predictions, causal vs. observational confounding gaps, and top informative query indices.

**Failure modes:** Invalid dimensions, non-finite inputs, empty support/query pools, missing attribute keys, or corrupt state dicts raise `ValueError`, `KeyError`, or `RuntimeError`.

**Invariant:** Pure Python stdlib + `marrow.*`, bounded TD/advantage updates, deterministic `Rng` sampling, and clean observational vs. interventional separation.
