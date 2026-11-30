# P0–P15 Problem and Dependency Map

Audit basis: current checked-in contracts, implementations, tests, and the
evidence catalog in `self/capabilities.py`, reviewed 2026-11-30. “Present” means
there is executable behavior; it does not imply the wider capability is solved.

## Findings and proposed order

| Priority | Current evidence | Root gap | Depends on | Regression risk |
| --- | --- | --- | --- | --- |
| P0 task verification | Independent local-operation predicates plus external inbox contracts; parser requires a detached predicate for every declared step | Autonomous goals lack acceptance specs; predicates cannot establish objective value, sender identity, or holistic success beyond their declared observations | Task/environment contract; independent evidence | Incomplete predicates, self-authored criteria, or external criteria unrelated to objective value |
| P1 consequential environment | Confined workspace, papers/web reads, semantic belief store, finite budget; world capture now observes filesystem, knowledge fingerprint, and budget | Still no persistent external-world model or environment outside local digital state | Safe, observable action/effect boundary | Escape, irreversible effects, or reward hacking |
| P2 behavioral learning | Per-operation measured success statistics bias seeded action choice; two independently accepted structurally matching tasks induce parameterized routines | Learning remains exact and externally demonstrated; routines are not optimized, generalized, or autonomously selected | P0, P1, persistent skill representation | Overfitting to narrow tests; metric gaming |
| P3 generative world model | Exact-key transitions compose into bounded multi-step branches only when recorded successor states connect | No abstraction, generalization, causal interventions, or counterfactuals beyond observed transition support | P1 and reliable observations | False certainty for unseen states |
| P4 hypothesis generation | Bounded exact-action hypotheses compare outcome distributions across before-state feature values, with source episodes and a discriminating observation | No causal or generalized explanation, no free-form abductive model, and no autonomous experiment-selection loop | P3, P5, sourced observations | Spurious associations, confounding, selection bias |
| P5 epistemology | Provenance, exact-target contradiction lookup, targeted counterevidence search, chronological transition diagnostics, and sourced binary belief resolutions with Brier/ECE reports | Resolutions are external and unauthenticated; no confidence revision or broad counterevidence coverage | P0, P4, reliable source access | Confirmation bias, biased resolution samples, lexical false positives/negatives, small-sample calibration noise, and source laundering |
| P6 conceptual memory | Append-only episodes, sourced facts, deduplication/consolidation | No tested abstraction formation, revision, or concept drift control | P5 and persistence | Provenance loss; false merges |
| P7 self-model | Operation/prediction statistics and persistent narrative | No predictive model of own capacities, uncertainty, or failure conditions | P2, P3, P6 | Self-description outruns evidence |
| P8 adaptive drives | Fixed drive vector and homeostatic rules | Values and weights do not adapt from sustained outcomes | P2, P5, P7 | Drive collapse or metric exploitation |
| P9 long-horizon planning | Durable ordered project milestones, each independently verified and resumed across ticks/restarts | Autonomous planner still selects only one-tick actions; no generated dependency graph, milestone reprioritization, or policy revision | P0–P3, P7 | Stale externally authored plans, starvation, compounding errors |
| P10 procedural skills | Two accepted, structurally matching task episodes induce reusable typed-slot action routines, which can be invoked under fresh acceptance predicates | Exact structural induction only; no step optimization, semantic preconditions, cross-structure transfer, or autonomous routine selection | P2, P3, safe checkpointed execution | Overgeneralized slots, stale constants, and hidden side effects |
| P11 causal model | Before/action/after observations | No controlled interventions or confound handling | P1, P3, P5 | Correlation misread as intervention effect |
| P12 social cognition | User inbox and external text retrieval | No persistent model of other agents or their beliefs/goals | P1, P5, multi-agent evidence | Attribution errors and unsafe trust |
| P13 affective control | Pure affect labels now alter seeded action tie weights within the verified-success and exploration eligibility band, covered by deterministic multi-profile behavior tests | Affect-to-action mapping is fixed and does not adapt from outcomes or demonstrate felt emotion | P8 and P7 | Labels become ungrounded control shortcuts or override measured competence |
| P14 identity continuity | Durable state, memory, journal, restart | No long-horizon consistency, provenance audit, or identity drift test | P6, P7, persistence | Corruption or silent identity drift |
| P15 safe self-improvement | Checkpointed sandbox changes and rollback | No proposal–evaluation–promotion protocol for code or architecture | P0–P5, P14, robust regression suite | Self-modification breaks safety/invariants |

Recommended dependency order is P0/P1 as a coupled foundation, then P3 and P5,
then P2/P4/P6/P11, then P7/P8/P9/P10/P12/P13/P14, and finally P15. This is a
dependency order, not a claim that all members of a tier are independent.
P0 cannot be closed by adding more operation-specific checks while the objective
itself is generated by the same mechanism being evaluated. A genuinely external
acceptance source is required and must be detached before the verifier runs.
The external-task parser now requires every declared step to have matching
acceptance coverage, preventing unverified extra actions. The latest recorded
full suite has 379 passing tests. Autonomous goals still lack an external evaluator and even fully
covered predicates may not measure objective value.

## Current boundary

Implemented: persistent local execution; checkpointed, path-confined actions;
append-only episodes; sourced semantic facts; fixed-rule drives; bounded goal
generation; exact-support transitions and bounded multi-step replay; independent checks for
several filesystem operations and research persistence consistency.

Partial: task verification (external inbox contracts plus local operation checks), prediction, memory consolidation, self-model,
curiosity, targeted counterevidence search, observational hypothesis generation, affect-like control, identity persistence, research and rollback,
and behavioral adaptation (verified task outcomes bias action selection; exact
parameterized routines are induced from accepted examples; explicit project
milestones persist across ticks).
These work only within the narrow predicates and environment named above.

P9 is partially improved: external projects can declare bounded ordered
milestones; each milestone has its own action and acceptance contract, commits
independently, and stays durably queued for later ticks. A failed milestone
rolls back its own tick and remains retryable. This is external linear project
execution, not autonomous project generation, dependency reasoning,
re-planning, or objective-value evaluation.

P5 now also has an explicit resolution path: a caller records one binary
assessment per sourced fact using a distinct source id, under a checkpoint.
Reports include Brier score and five-bin expected calibration error while
leaving the original confidence untouched. This measures agreement with the
provided outcomes only; evaluator identity, outcome truth, and sample-selection
bias are not established.

Absent or not demonstrated: broadly meaningful task acceptance; generalized
world simulation beyond connected observed transitions; generalized procedural
learning; causal interventions; free-form abductive hypotheses; calibrated
automatic semantic-belief confidence updates; concept learning; adaptive values; autonomous
long-horizon planning; social models; safe autonomous code improvement.
No implementation evidence establishes subjective emotion, consciousness, or
sentience.

## Audit constraints

Do not treat test-count growth, action variety, local operation success, or a
long soak as evidence of general competence. Preserve verifier isolation,
checkpoint-before-mutation, rollback to zero residue, seeded determinism, source
provenance, and sandbox confinement while addressing any priority. For every
new capability, write a contract and a failure-oriented acceptance test before
implementation, and state the scope that the test does not establish.
