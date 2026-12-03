# P0–P15 capability integration map

Audit date: 2026-11-30; citation spot-check: 2026-12-01. This document
decomposes each research priority into capabilities and identifies reusable
methods, the MARROW composition seam, and the remaining research gap. It
supplements [`RESEARCH_ROADMAP.md`](./RESEARCH_ROADMAP.md), which records
implementation evidence and priority-specific hypotheses. Its
[experimental agenda](./RESEARCH_ROADMAP.md#p0p15-experimental-agenda) gives
comparison baselines, challenge cases, and outcome measures for each priority;
those are proposed designs, not results.

## How to read coverage estimates

Each P0–P15 priority is a systems-integration problem, not a single capability
that one project is expected to solve. The tables decompose each priority into
sub-capabilities, identify methods and candidate implementations for those
parts, and show how MARROW could compose them. The integration architecture is
the organizing unit; component algorithms should be reused wherever their
assumptions fit.

“Reusable coverage” is a rough, evidence-based estimate of how much of the
listed technical capability has a proven method or reusable implementation in
at least one bounded domain. It is not a count of rows: rows vary in scope,
some bundle related sub-functions, and a method may solve only part of a row.
Ranges express uncertainty in how well bounded solutions transfer to MARROW's
heterogeneous, persistent setting. They are not percentages of the priority
fully solved, of MARROW's implementation, or probabilities of success. These
estimates are research-triage judgments, not benchmark measurements; replace
them with measured sub-capability evidence as domains and candidate projects
are tested. A reusable component may still require an adapter, data,
dependencies, and independent evaluation. “MARROW now” refers only to
checked-in behavior evidenced in
[`PROBLEM_MAP.md`](./PROBLEM_MAP.md) and [`STATUS.md`](./STATUS.md).

The integration design follows four rules: keep source evidence and evaluator
authority outside the policy being scored; use typed, versioned records at
component boundaries; preserve uncertainty and provenance through composition;
and make each composed capability pass an external benchmark before it can
drive persistent policy changes. The ecosystem references below are candidate
building blocks, not a claim that any single tool solves a priority. Novelty
can reside in a validated composition protocol; it must not be presumed merely
because the components are assembled in one architecture.

## P0 — trustworthy task verification

**Reusable coverage estimate: 65–80% of bounded verification components.**
**MARROW now:** version 2 contracts derive the exact verifier predicate from a
typed file-content goal. Two code-versioned catalog cases supply their goals
outside the inbox and reject sender overrides; wrong artifacts roll back.
This is a fixed, in-process catalog, not an isolated evaluator service or
general oracle. Normal senders still choose their own goals, and intent, value,
and identity remain unverified. The optional ScienceWorld adapter also exposes
the simulator's task-owned score, which is an independent evaluator for its
enumerated benchmark tasks; it does not evaluate arbitrary MARROW goals or
establish objective-to-intent alignment. Its random-control evidence is
descriptive and no MARROW policy uses the environment yet. See the
counterexample and bounded
implementation note in
[`RESEARCH_ROADMAP.md`](./RESEARCH_ROADMAP.md#p0--meaningful-task-verification).

| Sub-capability | Existing work to reuse (bounded) | MARROW composition seam | Residual gap |
|---|---|---|---|
| Objective understanding | Language models can propose interpretations; formal planning languages do not infer intent from prose | Preserve original request and assumptions; mark uncertain interpretations for clarification | No general trusted method establishes intended meaning or value |
| Semantic goal representation | PDDL and domain-specific task schemas; Fast Downward consumes formal PDDL rather than inferring intent ([docs](https://www.fast-downward.org/latest/documentation/)) | Translate an approved interpretation into typed predicates, constraints, and expected effects | Reliable open-domain translation and objective-to-predicate entailment |
| Environment observation | OSWorld and AndroidWorld provide instrumented computer environments and task-specific evaluators ([OSWorld](https://arxiv.org/abs/2404.07972), [AndroidWorld](https://arxiv.org/abs/2405.14573)) | Collect observations through an isolated, domain-specific adapter | Partial observability and changing external services |
| State comparison | OSWorld/AndroidWorld evaluators compare task-specific state or artifacts | Compare pre/post snapshots only on declared, observable properties | General state diffs do not establish semantic task success |
| Constraint checking | SMT solvers such as [Z3](https://microsoft.github.io/z3guide/) check satisfiability and formal constraints | Encode hard safety and task constraints separately from soft scores | Translating ambiguous requirements into complete formal constraints |
| Invariant verification | TLA+/TLC model checking for finite transition systems ([TLC docs](https://docs.tlapl.us/using:tlc:start)) | Check transition and lifecycle invariants independently of the action policy | State-space limits and invariant authoring |
| Counterexample generation | [Hypothesis](https://hypothesis.readthedocs.io/en/latest/) generates and shrinks property-based counterexamples; SMT solvers return satisfying assignments | Feed counterexamples to the verifier and retain them as regression cases | Useful counterexamples depend on accurate properties and domain models |
| Causal verification | [DoWhy](https://www.pywhy.org/dowhy/main/user_guide/intro.html) structures model/identify/estimate/refute workflows | Require interventions and declared identification assumptions for causal claims | Confounding, delayed effects, and unobserved variables |
| Execution monitoring | Runtime assertions, workflow monitoring, and benchmark execution traces | Bind each action to expected and observed effects in a tick record | Incomplete observability across external tools |
| Rollback and recovery | Transaction/checkpoint patterns; protected checkpoint intent and startup compensation | Persist commit state and wake records before releasing the recovery point; recover before loading state | Power-loss guarantees across all stores, concurrent writers, and zero-residue recovery across irreversible external effects |
| Uncertainty estimation | Predictive distributions, ensembles, and selective prediction in bounded domains | Return pass/fail/uncertain with provenance and support information | Open-world uncertainty and model misspecification |
| Calibration | Proper scoring rules and calibration estimators; cited in the research roadmap | Evaluate confidence on independent, resolved held-out tasks | Representative authoritative outcomes and distribution shift |
| Adversarial self-checking | [BenchJack](https://arxiv.org/abs/2605.12673) audits benchmark exploitability; [RewardHackingAgents](https://arxiv.org/abs/2603.11337) tests evaluator tampering and leakage | Run attacker-style checks against criteria, artifacts, and evaluator isolation | No finite attack suite proves criteria capture open-ended intent |
| Independent verification | OSWorld-style locked task evaluators and external acceptance authorities | Keep evaluator code/data and authority outside the acting policy | No universal independent oracle for self-generated goals |

**Composition architecture.** An objective interpreter proposes a versioned
goal schema while preserving the original request and uncertainty; an
independent authority approves or supplies acceptance criteria; environment
adapters collect pre/post evidence; state comparison, constraints, and
invariants run as deterministic checks; causal analysis is invoked only when
its assumptions and intervention evidence are available; property-based and
adversarial checks try to falsify the result; a separate verifier returns
pass/fail/uncertain with evidence and counterexamples. Checkpoint commit is
gated on that result. Calibration monitors confidence across resolved tasks;
it does not itself verify an individual objective. Existing MARROW verifier
isolation, artifact checks, checkpoint, and rollback implement pieces of this
composition. MARROW's current typed-goal adapter is only a first constrained
step: it removes two inconsistent task representations but supplies neither
external authority nor objective interpretation. The remaining research
question is how to obtain independent objective authority and preserve intent
through interpretation—not how to reimplement each listed solver or checker.

## P1 — rich consequential environment

**Reusable coverage estimate: 75–90% for benchmark environments and interfaces.**
**MARROW now:** local filesystem/web/paper and internal-state observations,
plus an optional, pinned ScienceWorld episode adapter exposing text,
candidate actions, score, and task variation. Opt-in experience recording
appends source-linked simulator transitions to episodic memory, where the
existing exact-key world model can query them. It is not connected to the
cognitive policy and has no transfer evidence.

| Capability | Existing work to reuse | MARROW composition seam | Residual gap |
|---|---|---|---|
| Standard single-agent environment interface | Gymnasium reset/step/termination API ([docs](https://gymnasium.farama.org/main/api/env/)) | Adapter maps observations/actions to MARROW world-state and action records | Safe, persistent, inspectable personal-workspace environment |
| Multi-agent interface | PettingZoo AEC and Parallel APIs ([docs](https://pettingzoo.farama.org/)) | Later adapter for explicit multi-agent tasks | Human interaction and social consequences outside benchmark APIs |
| Desktop and GUI tasks | OSWorld ([paper](https://arxiv.org/abs/2404.07972)); AndroidWorld ([paper](https://arxiv.org/abs/2405.14573)) | Isolated VM, screenshot/action adapter, task evaluator registry | MARROW lacks visual perception and GUI actuation; VM setup is an integration prerequisite |
| Scientific/text environments | ScienceWorld ([paper](https://arxiv.org/abs/2203.07540)) | Text observation/action bridge and hidden-state task suite | Transfer from benchmark dynamics to real research environments |
| Persistence, delayed effects, reversibility | Event logs, snapshot/restore, benchmark state fixtures | Add durable multi-session tasks and explicit reversible action contracts | No standard benchmark captures months-long open-ended consequences |

**Integration architecture.** The ScienceWorld adapter is a bounded first
benchmark seam; Gymnasium remains the reusable standard interface for
compatible environments. Opt-in event recording composes ScienceWorld
transitions with MARROW's episodic store and empirical world model without
claiming the tick policy selected the actions. Next connect a policy through
an offline benchmark harness, compare against simple baselines, and evaluate
on held-out variations with task-owned scores. Do not equate this simulated
task suite with a safe, persistent personal-world environment. The novel
contribution is a benchmark for safe persistent transfer, not a replacement
environment API.

**Policy integration check.** ScienceWorld's official random agent is an
appropriate weak control, not a cognition solution. The MIT-licensed DRRN
reference provides a task-specific trainable baseline but expects a Python 3.8
setup, task-level training, and GPU resources; the T5 reference has pretrained
behavior-cloning/decision-transformer weights but documents three A100 GPUs,
pins ScienceWorld 1.0.0, and has no verified repository license. Neither has
been shown compatible with MARROW's current pinned runtime. Therefore keep
policy dependencies out of the core and first compare an isolated baseline on
a preregistered variation split; do not treat an upstream gold path as agent
performance.

**Benchmark runner follow-up (2026-12-01).** The in-repository
`environments/benchmark.py` now executes a pinned weak-control split through
MARROW's RNG and ScienceWorld adapter. The predeclared 15-episode boil subset
scored -100 in all episodes (mean 23.466667 action calls). It has no
candidate-MARROW-policy comparison and remains descriptive; this result does
not upgrade the P1 or P2 scorecard statuses.

## P2 — behavioral learning

**Reusable coverage estimate: 75–90% for bounded policy and skill adaptation.**
**MARROW now:** outcome-informed action selection and exact-structure routine
induction; general held-out transfer remains unshown.

| Capability | Existing work to reuse | MARROW composition seam | Residual gap |
|---|---|---|---|
| Action selection from reward/outcome | Contextual bandits and reinforcement learning | Convert independently verified outcomes into task-scoped, provenance-linked training examples | Reward reliability and nonstationary task distributions |
| Learning from demonstrations and correcting distribution shift | DAgger ([paper](https://proceedings.mlr.press/v15/ross11a.html)) | Accept reviewed demonstrations and query corrections at uncertain states | Human feedback quality/cost and policy behavior outside demonstrations |
| Replay and regression control | Offline evaluation, replay buffers, held-out benchmark tasks | Keep immutable task splits and compare candidate policy against prior version | Avoid leakage and self-generated reward hacking over long deployments |
| Skill induction and transfer | Options/behavior cloning/typed program induction; see P10 | Promote routines only after fresh-instance acceptance and rollback-safe execution | Semantic preconditions, cross-structure generalization, autonomous skill discovery |

**Integration architecture.** Separate observation/outcome data from policy
updates; retain episode provenance; keep raw action exposure separate from
criterion-measured reward counts (with verification-gated success) in
UCB-style exploration; use versioned policies and
immutable held-out suites; stage changes and promote only after paired
evaluations show improvement without critical regressions. MARROW-specific
question: whether a small persistent agent can learn useful task-scoped
behavior under changing verifier authority without evaluator overfit.

## P3 — generative world model

**Reusable coverage estimate: 65–80% in fixed control domains; much lower for
open tool environments.** **MARROW now:** exact observed transition storage
from local actions and opt-in caller-sourced ScienceWorld episodes, plus
bounded connected rollout; no generalized causal world model. A changed
ScienceWorld task variation returns unknown rather than an extrapolated
prediction.

| Capability | Existing work to reuse | MARROW composition seam | Residual gap |
|---|---|---|---|
| Latent state/dynamics and reward prediction | PlaNet ([paper](https://arxiv.org/abs/1811.04551)); DreamerV3 ([paper](https://arxiv.org/abs/2301.04104)) | Domain adapter trains/loads models only for benchmarked state/action spaces | Heterogeneous tool state, sparse feedback, irreversible action consequences |
| Planning with learned models | MuZero ([paper](https://arxiv.org/abs/1911.08265)); model-predictive control | Planner asks model for distributions; executor still requires independent verifier | Valid model-based decisions outside training support |
| Uncertainty and out-of-distribution handling | Ensembles, held-out predictive scoring, abstention | Preserve support count, calibration, and uncertainty in every rollout branch | Reliable uncertainty under nonstationarity and model misspecification |
| Action-conditioned causal prediction | Structural causal models and intervention data (P11) | Distinguish observation forecasts from intervention forecasts in schema | Causal structure discovery across open-ended environments |

**Integration architecture.** Do not unify all world data into one learned model
prematurely. Maintain event-grounded state records; attach model/version,
training support, predicted distribution, and uncertainty to rollout results;
allow planning to use only models that pass domain-specific held-out tests.
The open research contribution is calibrated abstention and composition across
heterogeneous model scopes.

## P4 — hypothesis generation

**Reusable coverage estimate: 55–70% for constrained candidate generation and
testing.** **MARROW now:** bounded observational contrasts and predictive
scoring; not general abduction or safe autonomous experimentation.

| Capability | Existing work to reuse | MARROW composition seam | Residual gap |
|---|---|---|---|
| Candidate construction | Bayesian model selection, program synthesis, scientific discovery; abductive systems survey ([paper](https://arxiv.org/abs/2507.08264)) | Generate typed candidates from observed state variables and known operators | Broad candidate generation without domain-specific language/prior |
| Candidate ranking | Bayesian evidence, MDL/simplicity penalties, predictive scoring | Rank with fit, complexity, provenance, and uncertainty kept separate | Avoiding priors that exclude genuinely novel explanations |
| Discriminating observation | Bayesian experimental design and task-aware value of information; empirical entropy/MI as a descriptive baseline | Rank observational discriminators only; require a utility, cost, and risk model before selecting costly or safety-sensitive experiments | No intervention model, acquisition-cost model, or decision utility; empirical MI is not expected utility |
| Falsification and revision | Held-out predictive tests, counterexample generation | Store candidate, test, result, and revision link as episodic evidence | Avoiding post-hoc rationalization and confirmation loops |

**Integration architecture.** A hypothesis is a versioned object with evidence,
alternatives, assumptions, predicted outcomes, and a proposed discriminator.
The world model scores prediction; the environment adapter executes only
permitted tests; the verifier checks observed outcomes; memory records rejected
as well as retained candidates. Novel gap: robust open-domain proposal of
useful hypotheses, not the statistical test machinery.

## P5 — epistemology and uncertainty

**Reusable coverage estimate: 80–90% for provenance, scoring, and bounded
calibration; substantially less for truth adjudication.** **MARROW now:** sourced
facts, lexical contradiction search, externally supplied resolutions, narrow
Brier/ECE diagnostics, and targeted counterevidence. Details and limits are in
[`RESEARCH_ROADMAP.md`](./RESEARCH_ROADMAP.md#p5--epistemology-and-uncertainty).

| Capability | Existing work to reuse | MARROW composition seam | Residual gap |
|---|---|---|---|
| Evidence lineage | W3C PROV data model ([standard](https://www.w3.org/TR/prov-dm/)) | Record source, extraction, transformation, assessor, time, and dependency | Authenticity, independence, and correlated-source detection |
| Forecast scoring and calibration | Brier/log scores, reliability diagrams, calibration estimators; cited in roadmap | Keep forecast instances and explicit resolution protocols separate from beliefs | Representative outcomes and selection-bias correction |
| Claim relation and contradiction retrieval | NLI models as candidate rankers; structured ontologies | Retrieve possible conflicts, require evidence-level adjudication | Truth, scope, time, modality, and domain-specific contradiction semantics |
| Counterevidence and uncertainty | Active search, Bayesian evidence updates, abstention | Track evidence for/against, unresolved state, and confidence history | Reliable source quality and calibrated open-world uncertainty |
| Fact/belief/hypothesis separation | Typed epistemic records | Make status transitions explicit and append-only | Update rules that resist self-confirmation under feedback loops |

**Integration architecture.** Use provenance-bearing append-only evidence
records; derive belief views instead of mutating source evidence; use proper
scores only on forecasts with resolvable events; keep “unresolved” distinct
from “false”; and preserve model uncertainty. MARROW's contribution is testing
this pipeline under persistent distribution shift, not inventing scoring rules.

## P6 — conceptual memory

**Reusable coverage estimate: 75–90% for storage, retrieval, replay, and
consolidation primitives; lower for open-ended concept evolution.** **MARROW
now:** episodic records, sourced semantic facts, indexes/consolidation; no
demonstrated concept abstraction or drift-aware split/merge.

| Capability | Existing work to reuse | MARROW composition seam | Residual gap |
|---|---|---|---|
| Durable episodic store and provenance | SQLite/event sourcing; W3C PROV ([standard](https://www.w3.org/TR/prov-dm/)) | Append events and derive queryable projections | Long-horizon retention and privacy policy appropriate to lived workspace |
| Retrieval and indexing | Inverted indexes, vector retrieval, hybrid retrieval | Search by exact entity/source/time then semantic similarity; retain provenance | Retrieval quality for evolving concepts without external embedding dependency |
| Consolidation and forgetting | Complementary Learning Systems ([review](https://doi.org/10.1038/nn.406)); replay/EWC ([paper](https://arxiv.org/abs/1612.00796)) | Checkpointed consolidation that never destroys source episodes | Utility-aware forgetting with auditability and no catastrophic loss |
| Concept induction, merge/split, drift | Clustering, latent-variable models, ACT-R/Soar chunking ([ACT-R](https://act-r.psy.cmu.edu/), [Soar](https://soar.eecs.umich.edu/)) | Candidate concept layer references supporting episodes and counterexamples | Concepts grounded across heterogeneous tool contexts and revised safely |

**Integration architecture.** Keep raw episodes immutable; semantic concepts
are revocable projections with supporting/counterevidence links. Retrieval
returns both abstraction and source episodes. Consolidation runs transactionally
and is evaluated on later task utility and evidence recall. Novelty is not a
new database or memory algorithm; it is trustworthy concept revision over a
persistent agent's own mixed experience.

## P7 — self-model

**Reusable coverage estimate: 65–80% for telemetry and metacognitive estimates;
low for accurate open-ended capability models.** **MARROW now:** self-statistics,
capability evidence table, goal/state narration; accuracy is task-limited.

| Capability | Existing work to reuse | MARROW composition seam | Residual gap |
|---|---|---|---|
| Internal state and history | Event logs, observability, system telemetry | Derive current state from committed events and resource sensors | Self-report consistency across long runs and state restoration |
| Skill/capability estimate | Calibration, per-task success histories, meta-learning | Estimate by task family with sample counts, intervals, and decay | Sparse, selected experiences and transfer to unseen tasks |
| Limitation and uncertainty reporting | Selective prediction/abstention and calibration methods | Self-model emits capability claims with evidence and confidence | No stable taxonomy or independent test for broad competence claims |
| Self-model influence on action | Model-based control and metacognitive control | Use estimates for tool choice, exploration, and refusal thresholds | Preventing self-model feedback from reinforcing a false capability belief |

**Integration architecture.** Self-model is a versioned projection over external
outcomes, failures, resource use, and confidence—not free-form identity text.
Narrative may explain the projection but cannot author its ground truth.
Research gap: whether such evidence-grounded capability estimates improve
cross-task decisions without self-confirmation.

## P8 — adaptive drives and values

**Reusable coverage estimate: 65–80% for fixed constraints and reward adaptation;
low for values emerging without external normative assumptions.** **MARROW now:**
seeded drive vector and derived affect/action bias; values are hand-authored.

| Capability | Existing work to reuse | MARROW composition seam | Residual gap |
|---|---|---|---|
| Resource/homeostatic regulation | Constrained and homeostatic RL; survey cited in roadmap | Map budget, fatigue, safety and progress into explicit state variables | Calibrating drives to genuine long-run viability rather than convenient metrics |
| Multi-objective tradeoffs | Constrained MDPs, Pareto methods, lexicographic safety constraints | Separate hard constraints from soft drive utilities | Stable priority under conflicting, changing values |
| Intrinsic motivation | Competence progress, information gain, novelty methods | Compute drive changes from measured outcomes and learning progress | Distinguish useful progress from noisy observation and metric gaming |
| Value adaptation and safeguards | Preference learning/IRL for externally supplied feedback | Keep value updates bounded, reviewed, reversible, provenance-linked | No principled derivation of normative values from interaction alone |

**Integration architecture.** Treat safety as constraint, resource needs as
homeostatic variables, and curiosity/competence as candidate intrinsic rewards.
Keep drive levels as state and apply adaptive value weights only during
conflict arbitration; do not let preferences rewrite the measured need state.
The current drive-state safety floor and conflict ranking are not action-level
constraints or a risk model; retain concrete restrictions in path-specific
planner/executor checks. Each reward component must expose units, evidence,
and gaming tests. Do not claim values emerge merely because reward weights
change. Novel contribution would be empirical coupling of persistent drive
dynamics to verified learning and independently evaluated safety constraints.

## P9 — long-horizon planning

**Reusable coverage estimate: 80–90% for formal bounded planning and replanning;
lower for open-world goal semantics.** **MARROW now:** ordered external milestones
and exact observed-transition rollout; no autonomous long-horizon project
planning.

| Capability | Existing work to reuse | MARROW composition seam | Residual gap |
|---|---|---|---|
| Goal/task representation | PDDL/HTN schemas; formal state/action definitions | Compile approved goals into typed milestones and dependencies | Open-text goals, changing context, and value conflicts |
| Classical planning | Fast Downward supports classical PDDL planning ([docs](https://www.fast-downward.org/latest/documentation/)) | Planner proposes sequence over validated action models | Tool actions are stochastic, partially observed, and often irreversible |
| Hierarchical skills and temporal abstraction | Options framework, HTN planning | Reuse accepted routines as bounded high-level operators | Learning reliable preconditions/effects and duration estimates |
| Monitoring, replanning, deadline/resource limits | MPC, execution monitors, checkpoint/rollback | Replan from observed deviation; enforce budgets and milestone verification | Long-horizon benefit estimates under unknown dynamics |

**Integration architecture.** Separate goal approval/value gate, planner, and
executor. Planner consumes model uncertainty and action reversibility; each
milestone passes independent verification; deviations invalidate stale plan
segments. The remaining work is useful open-world model/goal composition, not
search algorithms.

## P10 — procedural skill acquisition

**Reusable coverage estimate: 75–90% for bounded skill representation and
learning; lower for reliable transfer.** **MARROW now:** typed-slot routine
induction from repeated exact structures; no optimization or autonomous
selection.

| Capability | Existing work to reuse | MARROW composition seam | Residual gap |
|---|---|---|---|
| Skill representation | Options, hierarchical task networks, behavior trees | Store routine with typed parameters, preconditions, effects, and version | Discovering appropriate abstractions from mixed traces |
| Skill learning | Behavior cloning, Option-Critic/DIAYN families | Train/induce from verified episodes and preserve failed examples | Generalization to changed state and unseen arguments |
| Skill evaluation | Held-out tasks, success/efficiency/safety metrics | Run routine in dry-run/sandbox then independent verifier | Reliable performance estimates under sparse use |
| Skill composition and revision | Hierarchical planning and program synthesis | Compose only tested routines; roll back revisions | Prevent brittle chains and unsafe reuse |

**Integration architecture.** Promote a routine only with explicit supported
scope, evidence, preconditions, and rollback behavior. Planner treats skill
confidence as conditional on matching scope. Research contribution is safe,
evidence-preserving skill evolution in a heterogeneous persistent agent.

## P11 — causal model

**Reusable coverage estimate: 70–85% when assumptions and interventions are
known; much lower for autonomous causal discovery.** **MARROW now:** observational
before-state outcome contrasts, not causal identification.

| Capability | Existing work to reuse | MARROW composition seam | Residual gap |
|---|---|---|---|
| Causal graph and assumptions | Structural causal models; Pearl's intervention framework ([paper](https://ftp.cs.ucla.edu/pub/stat_ser/r481.pdf)) | Store graph plus explicit provenance and assumption set | Inferring omitted confounders in arbitrary tool environments |
| Effect identification/estimation | DoWhy ([docs](https://www.pywhy.org/dowhy/main/user_guide/intro.html)) | Only estimate effects when identification assumptions are declared and pass checks | Domain assumptions rarely known by the autonomous system |
| Discovery and intervention selection | Active causal discovery/experimental design (CORE, in roadmap) | Suggest safe, discriminating intervention for approval/policy gate | Exploration safety and cost in real environments |
| Refutation and counterfactual evaluation | DoWhy refuters, sensitivity analysis, held-out interventions | Keep observational and interventional evidence distinct | Counterfactual truth is unobservable; evaluation relies on assumptions |

**Integration architecture.** Causal claims require graph, assumptions, data,
intervention status, and sensitivity result. Predictor cannot silently upgrade
correlation to cause. Novel gap: maintain and revise causal hypotheses across
tool domains under safe action limits.

## P12 — social cognition

**Reusable coverage estimate: 55–70% for benchmarked multi-agent inference and
interaction; low for real human social understanding.** **MARROW now:** a
bounded store keeps claims, attributed goals, and caller-supplied agreement
outcomes linked to source labels. This is not a robust other-agent belief or
intention model; labels do not authenticate senders or verify outcomes.

| Capability | Existing work to reuse | MARROW composition seam | Residual gap |
|---|---|---|---|
| Multi-agent task environments | PettingZoo ([API](https://pettingzoo.farama.org/)) | Begin with repeatable controlled games and explicit observations | Transfer to humans with hidden, shifting goals |
| Belief/goal inference | ToMnet ([paper](https://arxiv.org/abs/1802.07740), evaluated on simple gridworld agents); inverse planning | Maintain agent-specific hypotheses with confidence and evidence | Identifiability and calibration beyond bounded simulated populations |
| Communication and pragmatic inference | Signaling games and language-conditioned tasks | Separate message content from inferred intent; test with counterfactual context | Cultural/contextual grounding and deception |
| Cooperation, trust, and social norms | Multi-agent game theory and benchmark suites | Treat trust as a revisable estimate, never as verified identity | Normative judgment and safe interaction outside controlled settings |

**Integration architecture.** Explicitly represent observed actions, candidate
beliefs/goals, source, alternatives, and confidence. Evaluate on held-out agents
and adversarial behavior; do not infer mental states as facts. Contribution
would be calibrated, persistent social hypotheses linked to interaction history.

## P13 — affect influencing behavior

**Reusable coverage estimate: 60–75% for computational affect and reward
modulation; no validated bridge to subjective feeling.** **MARROW now:** pure
drive-derived labels and seeded choice bias; this is functional affect, not
evidence of felt emotion.

| Capability | Existing work to reuse | MARROW composition seam | Residual gap |
|---|---|---|---|
| State appraisal | OCC/CPM appraisal models and CPM-RL ([paper](https://arxiv.org/abs/2309.06367)) | Derive appraisal from drive state and event significance | Appraisal categories may be culturally/domain biased |
| Action/attention bias | Homeostatic RL and affective control | Make affect alter exploration, risk sensitivity, attention, and rest thresholds | Demonstrate adaptive benefit beyond fixed labels/weights |
| Dynamics and regulation | Dynamical systems, homeostatic control, temporal smoothing | Preserve history, hysteresis, and recovery dynamics as explicit state | Stability and avoiding runaway drive loops |
| Measurement and interpretation | Behavioral measures and human-subject validation | Label claims as functional affect; measure action effects | No operational test establishes subjective emotion or qualia |

**Integration architecture.** Affect remains a measured control state derived
from appraisal and drives, with explicit causal links to policy variables.
Test whether changing affect state changes behavior in predicted, useful,
reversible ways. Do not equate behavioral influence with subjective experience.

## P14 — continuous identity and narrative

**Reusable coverage estimate: 75–90% for persistence, provenance, and narrative
generation; lower for psychologically meaningful identity.** **MARROW now:**
durable state, event/episode history, generated journal and self-docs; narrative
accuracy is bounded by available records.

| Capability | Existing work to reuse | MARROW composition seam | Residual gap |
|---|---|---|---|
| Persistent state and event history | Append-only event sourcing and transactional storage | Rebuild current state from committed event history | Robust migrations, corruption recovery, and long-term identity invariants |
| Autobiographical retrieval | Episodic memory and Generative Agents memory/reflection ([paper](https://arxiv.org/abs/2304.03442)) | Retrieve evidence-linked episodes for self-narrative | Avoiding selective memory and invented causal links |
| Identity consistency | Schema/version migration, invariant checking | Define continuity as preserved state/evidence constraints, not a prose claim | Which changes count as identity-preserving is a normative question |
| Narrative generation and audit | Templates/summarization over structured records | Require every factual sentence to link to stored event or mark inference | Faithful compression and maintaining uncertainty in narrative |

**Integration architecture.** Narrative is a read-only projection over durable
events, claims, goals, and capability estimates; it cannot mutate them. Record
state version and evidence citations. Research gap is whether such a grounded
narrative improves continuity and decisions, not generation itself.

## P15 — safe architectural self-improvement

**Reusable coverage estimate: 80–90% for software change control and regression
testing; low for autonomous research judgment and open-ended safe improvement.**
**MARROW now:** no demonstrated autonomous architecture modification with
independent acceptance.

| Capability | Existing work to reuse | MARROW composition seam | Residual gap |
|---|---|---|---|
| Candidate code change | Version control, patch generation, SWE-bench task framing ([paper](https://arxiv.org/abs/2310.06770)) | Generate isolated branch/patch tied to a testable hypothesis | Identifying high-value changes without optimizing tests alone |
| Build/test/quality gates | CI systems, static checks, unit/property tests, mutation testing | Run pinned checks in clean container with resource limits | Tests may encode wrong behavior or miss regressions |
| Isolation and rollback | Containers, least privilege, snapshots, immutable release artifacts | Candidate cannot change evaluator, secrets, or baseline; revert on any failure | Complete containment of host/network effects |
| Independent evaluation and promotion | Benchmark locking, held-out suites, code review/release gates | Separate candidate and trusted evaluator; compare old/new on locked tasks | Autonomous evidence for promotion and vulnerability discovery |
| Learning from failures | Issue/patch history, regression minimization | Turn failures into immutable regression cases and update change proposal | Avoiding overfitting to accumulated tests and architectural drift |

**Integration architecture.** Self-change remains a proposal pipeline: hypothesis,
patch in isolated branch, static/dynamic tests, locked benchmark, security and
resource review, then explicit promotion gate; rollback is automatic. Mature
software engineering infrastructure solves much of mechanics. MARROW-specific
gap is trustworthy selection and evaluation of changes to its own cognitive
policy without corrupting the evaluator or objective.

## Cross-priority integration order

Prioritize shared seams before broad feature work:

1. **Evidence/event schema and environment adapters (P1, P5, P14):** common
   versioned observations, actions, outcomes, sources, and state snapshots.
2. **Independent objective/evaluation authority (P0):** necessary before
   outcome-driven learning (P2), goal selection (P8/P9), or self-change (P15).
3. **Task/environment benchmark suite (P1):** provides data for world-model
   validation (P3), hypothesis tests (P4), causal inference (P11), social
   evaluation (P12), and affect control tests (P13).
4. **Uncertainty and model boundaries (P3/P5/P7):** shared abstention and
   provenance interface; prevent predictions becoming facts.
5. **Transactional skills, planning, and consolidation (P6/P9/P10):** all
   mutations staged, verified, versioned, and reversible where possible.
6. **Policy/drive/self-model adaptation (P2/P7/P8/P13):** only after trusted
   outcome labels and locked held-out tasks exist.
7. **Social and self-modifying extensions (P12/P15):** depend on robust
   evaluation authority, containment, and long-horizon memory.

This order is an integration dependency map, not a claim that P0 fully blocks
all experiments: bounded research can proceed in controlled environments. The
main architecture hypothesis is that a shared, provenance-preserving event
model plus independent evaluation boundary will let mature methods compose
without collapsing prediction, belief, reward, and truth into one score.

## Research contribution boundary

MARROW should contribute only where the composition itself remains untested:
how to preserve evidence lineage, uncertainty, and evaluator independence across
a persistent agent's model, memory, goals, actions, and self-updates; and whether
that composition measurably improves held-out behavior under distribution
shift. The component algorithms listed above are prior art to adapt. Claims of
novelty require literature review and comparative evaluation, not architectural
description alone.
