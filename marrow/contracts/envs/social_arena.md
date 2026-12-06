# envs/social_arena.py

**Purpose:** Provide a multi-informant testimony and deception environment over CausalLab ground truth to test source reliability estimation and belief revision.

**Signature:**
- `SocialArenaEnv(step_limit=15, mode="standard")` with `reset(seed=None, options=None)`, `step(action)`, `step_result(action)`, `legal_actions()`, `oracle_metrics()`, `source_profiles()` supporting `"standard"`, `"adversarial"`, `"oscillatory"`, `"drift"`, and `"strategic"` modes.

**Inputs:** `step_limit >= 1`, `variation >= 0`, `regime`, and legal actions (`query_agent <name>`, `purify sample_0`, `probe_conductivity sample_0`, `submit sample_0 conductive|insulator`).

**Outputs:** Informant claims with source labels and external reality verification scores.

**Failure modes:** Illegal action or stepping finished episodes raises `ValueError` or `RuntimeError`.

**Invariant:** Informant reliability profiles are never exposed in agent-visible observations; informants can be truthful, noisy, surface-biased, or systematically deceptive.
