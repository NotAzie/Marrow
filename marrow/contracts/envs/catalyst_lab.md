# envs/catalyst_lab.py

**Purpose:** Provide an unseen Gymnasium consequential arena (`CatalystLabEnv`) with disjoint verb and feature names (`scan`, `anneal`, `assay`, `temper`, `ship`) to falsify domain-hardcoded planners and test genuine structural rule + sensor-gain discovery.

**Signature:**
- `CatalystLabEnv(step_limit=20)` implementing `ConsequentialEnv` (`reset`, `observe`, `legal_actions`, `step`, `step_result`, `oracle_metrics`)

**Inputs:** Non-negative `variation`, regime in `{"train", "dev", "test", "shifted"}`, `seed`, and legal action strings.

**Outputs:** Gymnasium 5-tuples, `Observation` instances with hidden `catalytic`/`unstable` state, and post-episode `oracle_metrics()`.

**Action-risk metadata:** `scan` and `assay` are observational, `anneal` is a bounded intervention, `temper` is irreversible, and `ship` is terminal. These labels expose action consequences without revealing whether a batch is unstable.

**Failure modes:** Illegal action strings, post-termination steps, or invalid `regime`/`variation` raise `ValueError` or `RuntimeError`.

**Invariant:** Ground-truth `catalytic` and `unstable` never leak into `Observation`; spurious `tint`/`rack` cues invert under `shifted`.
