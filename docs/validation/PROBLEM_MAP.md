# P0–P15 Problem and Dependency Map

Audit basis: current checked-in contracts, implementations, tests, and the
evidence catalog in `self/capabilities.py`, reviewed 2026-11-30. “Present” means
there is executable behavior; it does not imply the wider capability is solved.

## Findings and proposed order

| Priority | Current evidence | Root gap | Depends on | Regression risk |
| --- | --- | --- | --- | --- |
| P0 task verification | Version 2 supports sender-typed goals plus six code-versioned file-content catalog cases, a pure snapshot verifier, SHA-256 evidence, locked split metrics, and rollback | Catalog is in-process and test-sized, not an isolated evaluator; general intent/value, sender identity, multi-step tasks, and autonomous goals remain unverified | Task/environment contract; independent evidence | Wrong typed goal, sender spoofing, evaluator incompleteness, or overclaiming verified state as objective success |
| P1 consequential environment | Confined workspace plus pinned ScienceWorld adapter, frozen random-control split, and paired comparison primitive | No MARROW policy uses the environment; no held-out candidate transfer evidence or environment beyond the bounded simulator | Safe, observable action/effect boundary; explicit task variations | Process loss, overgeneralizing benchmark performance, or treating simulator score as real-world value |
| P2 behavioral learning | Per-operation verified task success statistics bias seeded action choice; UCB exploration now uses measured reward counts while a separate raw-exposure band preserves exploration; paired held-out benchmark infrastructure compares candidates against baselines | Evidence covers narrow local predicates and candidate policy competence remains untested; reward stationarity, cross-task comparability, and policy quality are unvalidated; routines are not optimized or generalized | P0, P1, persistent skill representation | Overfitting to narrow tests; metric gaming |
| P3 generative world model | Exact-key transitions from local actions and opt-in caller-sourced ScienceWorld episodes compose bounded branches; prediction and scope require three distinct episodes and abstain for unknown or low support. The three-episode cutoff is an engineering gate, not a statistically justified reliability threshold. | No abstraction, generalization, causal interventions, or counterfactuals beyond observed transition support; episode distinctness does not guarantee independent or representative samples | P1 and reliable observations | False certainty for unseen states or dependent episodes |
| P4 hypothesis generation | Bounded exact-action hypotheses compare distributions using at most one matching transition per episode; selector validates counts/provenance and derives information gain before ranking; evaluation checks cited sources and later episode-level observations | No causal or generalized explanation, no free-form abductive model, or executed autonomous experiment loop; later observations are not protected against repeated evaluation reuse and episodes may remain dependent | P3, P5, sourced observations | Spurious associations, confounding, selection bias, dependent episodes, repeated-look leakage |
| P5 epistemology | Provenance, exact-target contradiction lookup, targeted counterevidence search, chronological transition diagnostics, source-labelled binary belief resolutions with Brier/ECE reports, and Beta-Bernoulli revision reports | Resolutions are external and unauthenticated; a distinct source-id string does not establish evaluator identity or evidence independence; revisions assume independent exchangeable evidence and lack broad counterevidence coverage | P0, P4, reliable source access | Confirmation bias, biased resolution samples, lexical false positives/negatives, small-sample calibration noise, and source laundering |
| P6 conceptual memory | Append-only episodes, sourced facts, deduplication/consolidation, bounded term co-occurrence concepts | No compositional abstraction, revision history, concept drift control, or false-memory repair | P5 and persistence | Provenance loss; false merges |
| P7 self-model | Operation/prediction statistics, persistent narrative, capability bounds, and identity contradiction reports | Broad failure-condition prediction and calibrated own-capacity uncertainty remain absent | P2, P3, P6 | Self-description outruns evidence |
| P8 adaptive drives | Fixed drive vector, bounded experience revision of curiosity/competence/safety weights, and deterministic deficit/weight conflict arbitration | Value justification, adaptive value generalization, and held-out transfer remain absent | P2, P5, P7 | Drive collapse or metric exploitation |
| P9 long-horizon planning | Durable project milestones, optional validated DAG dependencies, topological queueing, independent verification, and restart resume | Autonomous generation, reprioritization, replanning, resource optimization, and project-value judgment remain absent | P0–P3, P7 | Stale externally authored plans, starvation, compounding errors |
| P10 procedural skills | Typed-slot induction gated on two catalog-verified examples plus verified-use/success evidence for learned routines | Acquisition is demonstrated only on fixed file-content cases; no step optimization, semantic preconditions, cross-structure transfer, or autonomous routine selection | P0 evaluator authority, P2, P3, safe checkpointed execution | False authority labels, overgeneralized slots, stale constants, and hidden side effects |
| P11 causal model | Before/action/after observations plus exact-before-state intervention assessment and varying-pre-state-feature reporting, using at most one matching transition per episode; confounding remains explicitly unassessed | No randomized or explicitly controlled interventions, matched no-action counterfactuals, or hidden-confounder refutation; distinct episodes may still be dependent | P1, P3, P5 | Correlation misread as intervention effect |
| P12 social cognition | Persistent sender observations, attributed goals, and source-linked agreement summaries | No verified mental-state model, authenticated identity, or future-belief/action prediction | P1, P5, multi-agent evidence | Attribution errors and unsafe trust |
| P13 affective control | Pure affect labels alter seeded action tie weights; explicit drive-conflict arbitration can prioritize one eligible goal | Affect-to-action mapping is fixed and does not adapt from outcomes or demonstrate felt emotion | P8 and P7 | Labels become ungrounded control shortcuts or override measured competence |
| P14 identity continuity | Durable state, memory, journal, restart, selected/active goal contradictions, and commitment snapshot drift audits | No long-horizon autobiographical identity test or narrative/truth provenance control; snapshot drift is operational, not subjective continuity | P6, P7, persistence | Corruption or silent identity drift |
| P15 safe self-improvement | Proposal-only records plus suite-digest-matched passing evaluation, authority, and reachable rollback gates | No autonomous patch synthesis, independently tamper-proof suite, or deployment promotion | P0–P5, P14, robust regression suite | Self-modification breaks safety/invariants |

Recommended dependency order is P0/P1 as a coupled foundation, then P3 and P5,
then P2/P4/P6/P11, then P7/P8/P9/P10/P12/P13/P14, and finally P15. This is a
dependency order, not a claim that all members of a tier are independent.
P0 cannot be closed by adding more operation-specific checks while the goal
itself is authored by the actor being evaluated. Version 2 removes the former
free-form objective plus separately supplied predicate mismatch. A
code-versioned catalog now supplies goals for two closed file-content cases,
but it is in-process, not an isolated evaluator service, and does not prove
alignment with intent or goal value. Autonomous goals still lack external
evaluation.

## Current boundary

Implemented: persistent local execution; checkpointed, path-confined actions;
append-only episodes; sourced semantic facts; fixed-rule drives; bounded goal
generation; exact-support transitions and bounded multi-step replay; independent checks for
several filesystem operations and research persistence consistency.

Partial: task verification (typed one-action file goals plus two
code-versioned curated cases and local operation checks), prediction, memory consolidation, self-model,
curiosity, targeted counterevidence search, observational hypothesis generation, affect-like control, identity persistence, research and rollback,
and behavioral adaptation (verified task outcomes bias action selection; procedure induction is
demonstrated only from two curated catalog cases, while sender-authored tasks
remain ineligible; typed project milestones persist across ticks).
These work only within the narrow predicates and environment named above.

P9 is partially improved: external projects can declare bounded ordered
milestones; each milestone has its own typed goal and one action, commits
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

## 2026-12-06 Phase 0 Resolution & Residual Scientific Bounds

- **P0 / P15 Self-Improvement Synthesis & Goodhart/Tamper Gating (Resolved within Bounded Config Space):** `SelfImprovementEngine` (`marrow/epistemic/self_improve.py`) now synthesizes diagnostic-triggered coordinate candidates (`coord_epistemic_boost`, `coord_cautious_mdl`), rejects `baseline_override` / non-finite / negative-destruction tampering, and enforces optional held-out confirmation (`holdout_fn`), verified via `CatalystLabEnv` `0.0 -> 100.0` dev+holdout promotion and zero-residue SQLite rollback (`research/phase0_frontier_experiments.py::F3`). Open source-code synthesis outside parameterized configuration remains bounded/out-of-scope for Phase 0.
- **P2 / P9 / P11 Relational Symbol Grounding & Circuit Priors (Bounded with Evidence):** Stripping `_desired_relational_action` from `UnifiedActiveInferencePlanner` proved zero-script BFS + Hypothesis/Skill scoring captures navigation/focus exploration (`find-living-thing` `22.33` vs `epcp` `19.67` vs `random` `-30.67`; `test-conductivity` `60.00` vs `random` `-33.33`), while the remaining `+40.0` gap vs scripted `100.0` measures unlearned combinatorial circuit topology (`F1`). Separately, stripping structured entity maps to bag-of-tokens drops `CatalystLabEnv` test from `100.0` (`1.0` solved) to `-20.0` (`0.4` solved) (`F4`).
- **P8 Strategic Social Inference (Measured Bound):** Under `SocialArenaEnv(mode="strategic")`, `BOCPDTrustEngine` retains consistent gains over stationary Bayesian updates (`0.07746` vs `0.11103` ensemble Brier; `0.20122` vs `0.26082` single tactical switch, `F2`), leaving equilibrium game-theoretic best-response against adaptive belief-tracking opponents as a post-Phase-0 multi-agent frontier.
- **P4 Contradiction Detection Limit (Measured Bound):** `research/beliefs._conflicts` lexical overlap+negation scores `0.5455` recall (`tp=6, fn=5, fp=0, tn=5`) and `0.0` recall on non-negated semantic antonymy/paraphrase (`F4`); semantic entailment requires learned NLI/embedding models or typed logical axioms.

## 2026-12-07 Final Residual Scientific Boundaries (Post-Exhaustion)

- **Solved Beyond Initial Baseline:** Unscripted circuit port-cycle synthesis + Popper bypass (`10/10` on `test-conductivity` `300–309`), two-phase object search/pickup/drop (`94.33` on `find-living-thing` `150–152`), unsupervised raw-text slot grounding (`ContrastiveTextGrounder`: `86.67 / 93.33%` parity on entity-stripped `CatalystLab` & `CausalLab`), Sticky-HMM/BMA tactical regime switching (`0.1811` single / `0.0534` team), and NatLog+Z3 contradiction checks (`0.8966` F1).
- **Fundamental Scientific / Non-Phase-0 Boundaries Remaining:**
  1. *Continuous Multi-Step Physical State Discovery (`boil 0–2`: `3.0`)* — discovering container-filling + heat-source activation + continuous temperature waiting without hierarchical options or pretrained world priors.
  2. *Out-of-Lexicon Open-Domain NLI (`0.0` on held-out world-knowledge paraphrases)* — compositional paraphrase contradiction without dense pretrained Transformer NLI representations (`DeBERTa-v3` weights absent in offline stdlib/`z3` runtime).
  3. *Feedback-Reactive Strategic Games (`reactive_bait_adversary`: adaptive filters `0.2525–0.2586` vs stationary `0.2377`)* — defending against an adversary conditioned directly on the listener's real-time trust weights requires online game-theoretic minimax randomization (EXP3 / Blackwell approachability) rather than passive Bayesian inference.
  4. *Phenomenal Consciousness / Subjective Emotion / Metaphysical Free Will / Open-Source AST Self-Rewriting* — non-falsifiable or out-of-scope safety boundaries (`capabilities.py`).
