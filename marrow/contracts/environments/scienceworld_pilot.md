# environments/scienceworld_pilot.py

**Purpose:** Run an exploratory, task-specific nearest-neighbor demonstration
baseline on the pinned ScienceWorld `freeze` task. This baseline is not part of
MARROW's cognitive policy.

**Signature:** `manifest() -> report`;
`collect_training_demonstrations() -> report`;
`NearestNeighborPolicy(demonstrations, seed)`;
`NearestNeighborPolicy.select_action(observation, valid_actions) -> (action, fallback)`;
`run_pilot() -> report`

**Inputs:** The fixed ScienceWorld 1.2.3 task split is train variations 0–13,
development 14–20, and test 21–29. Training examples come only from successful
simulator gold-action sequences in the train split. The policy receives
task-description/observation text and currently valid action strings.
Before any development or test evaluation, `run_pilot` requires the SHA-256
protocol fingerprint to match `MARROW_SCIENCEWORLD_PILOT_SHA256`; absent or
mismatched fingerprints abort evaluation.

**Outputs:** Training collection returns successful/rejected variations,
gold-action examples, and the number of reference actions absent from the
simulator's current legal-action list. `run_pilot` returns a SHA-256 fingerprint
of the policy, evaluator, adapter, manifest, and training data; a separate
training-data fingerprint; training coverage; development-derived gain
threshold; paired development and held-out reports; score counts/rates,
completion, mean action count, fallback counts/rates, invalid actions, and
truncation metrics; and an overall descriptive gate result.

**Model:** The policy tokenizes task/observation text, retrieves the training
observation with highest set-Jaccard similarity whose demonstrated action is
currently legal, and uses seeded random selection among tied actions. If no
legal demonstration action has positive overlap, it uses a seeded random
currently-valid action. It cannot inspect reward, score, `done`, or held-out
gold paths. The gain threshold is the greater of 10 score points and the
sample standard deviation of development per-variation paired mean gains.
Promotion status requires that threshold, no per-episode paired regression,
no increase in score-minus-100 rate, zero invalid actions, and no step-limit
truncation.

**Failure modes:** Malformed demonstrations, empty action lists, missing or
changed official task split, incompatible ScienceWorld version, missing
successful training demonstrations, and simulator errors are surfaced as
`ValueError` or `RuntimeError`. Simulator reference actions may be accepted by
the simulator despite not appearing in its current legal-action list; this is
counted during train collection, while the policy itself still filters strictly
to listed legal actions.

**Invariant:** Only currently valid simulator actions can be selected. Training,
development, and test variations are disjoint and checked against the pinned
simulator's official split. The test split is not used to select the policy or
threshold. The task-specific demonstration baseline does not establish
MARROW-policy competence, cognitive learning, statistical significance, or
general transfer; repeated seeds share a variation-level sampling cluster.
