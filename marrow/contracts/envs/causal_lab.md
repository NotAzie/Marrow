# envs/causal_lab.py

**Purpose:** Provide a parameterized partial-observability causal discovery and scientific experimentation environment with spurious distractors, regime shifts, and irreversible hazards.

**Signature:**
- `CausalLabEnv(step_limit=20)` with `reset(seed=None, options=None)`, `step(action)`, `legal_actions()`, `oracle_metrics()`, `close()`

**Inputs:** `step_limit` >= 1, `options` dict supporting `variation` (int >= 0) and `regime` (`"train"`, `"dev"`, `"test"`, `"shifted"`), and action strings from `legal_actions()`.

**Outputs:** Gymnasium-compatible `(obs_dict, reward, terminated, truncated, info)` plus typed `Observation` and `StepResult` via `observe()` / `step_result()`.

**Action-risk metadata:** `inspect` and `probe_conductivity` are observational, `purify` is a bounded intervention, `heat` is irreversible, and `submit` is terminal. These labels do not reveal whether a sample is reactive.

**Failure modes:** Invalid `step_limit`, invalid `regime`, illegal actions, or stepping after termination raise `ValueError` or `RuntimeError`.

**Invariant:** Latent physical properties (`conductive`, `reactive`, `contaminated`) never appear in agent-visible observations prior to measurement; `test` and `shifted` regimes break spurious surface correlations present in `train`.
