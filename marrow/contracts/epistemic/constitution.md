# epistemic/constitution.py

**Purpose:** Provide Tier-0 and Tier-1 epistemic calibration, grounding, identity integrity, uncertainty interval estimation, metacognition, and post-episode reflection behaviors as `EpistemicConstitutionMixin` composed into `RuntimeKernel`.

**Signature:**
- `EpistemicConstitutionMixin()` (mixin providing calibrated observation, prediction, identity auditing, and reflection methods over `RuntimeKernel` 2PC state and SQLite commits)

**Inputs:** Observations, candidate action lists, confidence calibration triples, prediction distributions, candidate error assessments, and post-episode outcomes passed into a host `RuntimeKernel` instance.

**Outputs:** Atomically committed `State` transitions, calibrated probability/interval predictions, reliability reports, identity contradiction diagnostics, and verified reflection process updates.

**Failure modes:** Invalid probabilities, corrupted or missing commitments, unauthorized domains, and identity overwrite attempts fail closed via `ValueError` or contradiction flags while rolling back partial transitions.

**Invariant:** Pure Python stdlib + `marrow.*`, all mutations commit through host `step_transaction` 2PC durability, and no `random` imports appear outside `core/rng.py`.
