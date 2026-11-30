# P0–P15 research map

Audit date: 2026-11-30. This is a research and integration map, not a claim
that the cited methods are ready-made solutions for an unconstrained persistent
organism. Implementation status below is limited to checked-in behavior
recorded in [`PROBLEM_MAP.md`](./PROBLEM_MAP.md) and the capability scorecard.
“MARROW contribution” means a testable integration hypothesis, not a novelty
claim already established by publication or evaluation.

## Summary of research posture

Most component algorithms exist in bounded settings. MARROW's unresolved work
is primarily integration under persistent operation: establish external
outcome evidence; expose consequential but safe environments; retain learning
without overgeneralizing; and test whether one evidence-grounded model can
coordinate adaptation across tasks. There is no basis to implement a new
general-purpose world model, planner, memory engine, social reasoner, or
learning algorithm from scratch. Where the environment/data/reward assumptions
of mature algorithms are absent, adding their machinery alone would create
complexity without demonstrated capability.

## P0 — meaningful task verification

**Capability.** Determine whether the requested objective was achieved, using
evidence independent of the action generator and acceptance criteria that are
not authored solely by the system being scored.

**Current insufficiency.** Implemented: local operation predicates and external
task envelopes with detached, per-step criteria. Insufficient: predicates only
establish their declared filesystem or research observations; no verifier can
infer that the requested outcome is valuable, complete, or honestly specified.
Autonomous goals have no external acceptance oracle. External task provenance
does not authenticate the sender.

**Established work / reuse.** Execution-based evaluators and reproducible state
fixtures are demonstrated in [OSWorld](https://arxiv.org/abs/2404.07972) and
[AndroidWorld](https://arxiv.org/abs/2405.14573); both define task-specific
postconditions over real environment state. Reuse their benchmark pattern:
versioned initial state, independent final-state evaluator, and perturbation
variants. These benchmarks solve evaluation for enumerated tasks, not open
ended goal value.

**MARROW gap and hypothesis.** For self-generated goals there may be no
independent truth oracle. Hypothesis: require each autonomous goal to name an
observable external consequence plus a separately generated falsifier; reject
goals whose completion evidence is only self-reported. Test against blinded
human/independent evaluator judgments and adversarially incomplete artifacts.
This is a protocol/evaluation contribution; do not build another generic
predicate engine.

**Local counterexample reproduced 2026-11-30.** First, `tasks.parse` accepted
an envelope whose objective was “Remove every password from the notes,” whose
only step wrote `Passwords: correcthorse`, and whose criterion required those
exact bytes. Then an isolated full `run_tick` wrote that content, returned a
passing verdict, committed the change, and logged `external_task.accepted=true`.
This proves the parser and tick check schema, operation/operand coverage, and
the supplied predicate, not objective-to-criterion entailment. The verifier
did not mis-evaluate its predicate; the system certified a wrong objective
because the predicate was misaligned. OSWorld's
task-specific evaluator scripts address this for enumerated tasks by pairing
each task with an authored execution-based evaluator
([paper](https://arxiv.org/abs/2404.07972), [official repository](https://github.com/xlang-ai/OSWorld)).
This is a closed-world answer for curated task suites, not a proof that their
evaluators capture all task intent. Reward hacking is formally the divergence
between an optimized proxy and the true objective ([Skalse et al., NeurIPS 2022](https://papers.neurips.cc/paper_files/paper/2022/hash/3d719fee332caa23d5038b8a90e81796-Abstract-Conference.html)).
Recent evaluation-integrity benchmarks make evaluator tampering and held-out
data leakage explicit attack targets ([RewardHackingAgents](https://arxiv.org/abs/2603.11337));
benchmark audits also report exploitable tasks in established suites
([BenchJack](https://arxiv.org/abs/2605.12673)). Reuse those attack categories
and evaluator-locking patterns when constructing MARROW tests.
The aligned MARROW step is an independently maintained benchmark/evaluator
registry for fixed task classes. General autonomous-goal alignment remains
unsolved and cannot be inferred from that registry.

## P1 — rich consequential environment

**Capability.** Repeatedly act in an environment with persistent state,
observable consequences, and enough varied tasks for learned behavior to
transfer.

**Current insufficiency.** Implemented: confined workspace actions, web and
paper reads, budget, persistent beliefs, and filesystem/knowledge/budget
observations. Insufficient: the environment is mostly the local digital
workspace; actions have limited diversity and consequences, and no benchmark
supports robust transfer claims.

**Established work / reuse.** [OSWorld](https://arxiv.org/abs/2404.07972)
provides real desktop apps and execution-based evaluation;
[ScienceWorld](https://arxiv.org/abs/2203.07540) provides a text-based
interactive scientific environment with stateful tasks; [Gymnasium](https://gymnasium.farama.org/)
and [PettingZoo](https://pettingzoo.farama.org/) are mature standard APIs for
single- and multi-agent environments. Reuse adapters and benchmark tasks where
their licenses and resource needs permit. None supplies MARROW's long-running,
safe personal-workspace setting by itself.

**MARROW gap and hypothesis.** The gap is an environment suite whose actions
change durable state while remaining inspectable, reversible, and meaningful
across months. Hypothesis: a small set of versioned local environments with
hidden state and delayed outcomes produces measurable transfer beyond current
exact action routines. First integrate existing benchmarks; only author new
environments for capabilities they do not cover.

## P2 — behavioral learning

**Capability.** Experience changes the policy or skills in a way that improves
future performance on held-out instances, without merely changing counters.

**Current insufficiency.** Partial: verified per-operation outcomes bias seeded
action choice; two accepted structurally matching tasks induce typed-slot
routines. No broad held-out evidence shows generalization or improved
capability.

**Established work / reuse.** Reinforcement learning and contextual bandits
provide established outcome-driven policy updates; model-based learning is
covered by [Dreamer](https://arxiv.org/abs/2301.04104) and off-policy methods.
For sequential demonstrations, [DAgger](https://proceedings.mlr.press/v15/ross11a.html)
addresses distribution shift in imitation. Use a mature algorithm only after
MARROW has a stable task distribution, reward/evaluator, and replayable state.

**MARROW gap and hypothesis.** A persistent heterogeneous tool agent lacks a
stationary reward/task distribution, and can optimize its own evaluator.
Hypothesis: keep an immutable set of externally authored held-out tasks and
promote policy/routine updates only when paired evaluation improves without
regressions. This is evaluation-gated online adaptation, not a new RL optimizer.

## P3 — generative world model

**Capability.** Predict distributions over future observations and outcomes
under candidate actions, including calibrated uncertainty outside observed
transitions.

**Current insufficiency.** Partial: exact-key observed transitions compose into
short rollouts if successor states connect. It does not generalize, represent
causal interventions, or validate predictions on a broad held-out stream.

**Established work / reuse.** [PlaNet](https://arxiv.org/abs/1811.04551),
[Dreamer](https://arxiv.org/abs/2301.04104), and
[MuZero](https://arxiv.org/abs/1911.08265) learn latent dynamics and support
planning in defined control environments. Reuse model-based RL implementations
for compatible observation/action spaces rather than writing a new latent
model. Their success in controlled tasks does not establish an accurate model
of open web, filesystem, or human outcomes.

**MARROW gap and hypothesis.** The open gap is an honest boundary between
empirical support and extrapolation in changing tool environments. Hypothesis:
factor world state into versioned observable features, predict distributions,
and abstain from rollout decisions when ensemble disagreement or support
distance is high. Evaluate calibration and decision utility under state drift.
This confidence/abstention policy is the plausible MARROW contribution.

## P4 — hypothesis generation

**Capability.** Generate multiple explanations for surprising observations,
rank them by explanatory coverage and simplicity, and propose observations or
interventions that discriminate among them.

**Current insufficiency.** Partial: bounded observational hypotheses contrast
outcome distributions across exact before-state feature values and identify a
discriminating observation. It does not produce generalized abductive
explanations or autonomously run safe experiments.

**Established work / reuse.** Bayesian model selection, program synthesis,
scientific discovery systems, and causal discovery supply components.
[Abductive Computational Systems](https://arxiv.org/abs/2507.08264) documents
that existing computational abduction remains narrow and that creative
hypothesis generation is not solved. Reuse structured candidate generation
and Bayesian/MDL ranking where a domain model is explicit.

**MARROW gap and hypothesis.** The open problem is generating testable
hypotheses over heterogeneous tool observations without turning correlations
into explanations. Hypothesis: constrain candidates to the shared world-state
schema and require each one to carry evidence, alternatives, and a
discriminating low-risk test; measure hit rate and information gain against
human-authored alternatives. Avoid claiming free-form creativity from
template generation.

## P5 — epistemology and uncertainty

**Capability.** Track claims with provenance, distinguish evidence from
inference, seek disconfirming evidence, revise confidence from outcomes, and
report uncertainty calibrated on representative data.

**Current insufficiency.** Partial: sourced facts, contradiction lookup,
targeted counterevidence, and sourced binary resolutions with Brier score and
five-bin ECE are implemented. Resolutions are unauthenticated and selected by
callers; confidence is not revised and sample coverage is narrow.

The current belief contract further narrows what these figures mean: the
resolution `outcome=False` is documented as “assessed unsupported,” which is
not equivalent to “the claim is false”; requiring a different source-id string
does not establish independent evidence or assessor identity; each fact may be
resolved only once, so the store is not a repeated forecast archive; and the
five-bin ECE has no confidence interval or minimum sample requirement. The
lexical contradiction rule treats the presence of any negation token as a
polarity flip, after a top-50 lexical retrieval. It cannot reliably capture
scope, modality, antonymy, time, quantifiers, or contradictions without shared
terms. The code itself therefore supports source-linked storage and a narrow
diagnostic, not general truth maintenance or calibrated epistemology.

**Established work / reuse.** Bayesian updating and proper scoring rules
(Brier/log score) are mature; [Guo et al.](https://arxiv.org/abs/1706.04599)
show modern neural networks can be miscalibrated and study temperature
scaling. Reuse reliability diagrams, proper scores, source provenance, and
benchmark protocols. ECE alone is bin-sensitive and not sufficient evidence
of truth or calibration. [Roelofs et al.](https://proceedings.mlr.press/v151/roelofs22a.html)
measure finite-sample bias in common ECE estimators and compare debiased and
equal-mass alternatives; [Sun et al.](https://arxiv.org/abs/2408.08998)
develop confidence intervals for an ECE estimator. Brier score is a proper
overall forecast score with reliability, resolution, and uncertainty
components, not a calibration-only score ([Bröcker](https://arxiv.org/abs/0806.0813)).
For contradiction detection, use a natural-language-inference model or
benchmark as a candidate retriever/ranker, not a truth oracle; empirical
analysis documents failures on verbs, prepositions, antonyms, context,
incomplete text, and long inputs ([Pielka et al.](https://arxiv.org/abs/2210.10434)).

**MARROW gap and hypothesis.** The missing piece is reliable outcome labels and
selection correction in a persistent agent's changing distribution.
Hypothesis: represent forecasts as time-bounded events with an explicit
resolution rule and at least three outcomes (supported, refuted, unresolved),
preserve assessor/source lineage and known dependency links, and allow multiple
forecast instances for the same proposition. Keep claim confidence separate
from source reliability; do not revise either from an unverified self-report.
Evaluate on temporally held-out, independently adjudicated outcomes using
proper scores, calibration estimates with uncertainty, resolution, abstention
utility, and counterevidence recall. The MARROW-specific contribution to test
is this persistent evidence-and-resolution protocol under distribution shift;
Bayesian updates, scoring rules, ECE alternatives, and NLI infrastructure
should be reused. The gap remains open until outcome provenance and evaluation
coverage are demonstrated. No new calibration mechanism should be implemented
before a source-of-truth and evaluation dataset are available.

## P6 — conceptual memory

**Capability.** Preserve episodes and derive reusable concepts that compress
recurring structure, retain provenance, and revise or split concepts when
counterexamples accumulate.

**Current insufficiency.** Partial: append-only episodes, sourced semantic
facts, deduplication, and consolidation. No demonstrated concept induction,
abstraction, concept drift handling, or forgetting policy that preserves
future utility.

**Established work / reuse.** [Complementary Learning Systems](https://doi.org/10.1038/nn.406) motivates separation of episodic storage and slower semantic learning;
[EWC](https://arxiv.org/abs/1612.00796) and replay-based continual learning
address forgetting in trained models. [ACT-R](https://act-r.psy.cmu.edu/) and
[Soar](https://soar.eecs.umich.edu/) provide mature symbolic/production
architectures with learned chunks/rules. Reuse retrieval and consolidation
methods behind task-specific tests; no single framework solves open-ended
concept formation with trustworthy provenance.

**MARROW gap and hypothesis.** Can an evidence-linked concept layer improve
held-out prediction without silently laundering weak sources? Hypothesis:
concepts must be reversible summaries linked to supporting and contradicting
episodes, with split/merge decisions evaluated by compression plus predictive
utility. Do not replace episodic records with summaries.

## P7 — predictive self-model

**Capability.** Predict the system's own performance, uncertainty, resource
use, and failure modes conditional on task/environment features, and use that
prediction to choose whether to act, learn, or abstain.

**Current insufficiency.** Partial: operation/prediction statistics, procedure
records, and narrative. These are descriptive summaries, not a validated
predictive model; self-descriptions can outrun evidence.

**Established work / reuse.** Meta-learning and Bayesian system
identification support adaptation to task-specific competence. Cognitive
architectures such as ACT-R and Soar provide explicit state and learning
mechanisms. Reuse calibrated predictors and capability-evaluation methods;
language-generated self-reports are not evidence of self-knowledge.

**MARROW gap and hypothesis.** There is no established general method for
calibrated competence prediction across a nonstationary tool set. Hypothesis:
predict success from task features and recent environment state, then compare
calibration to unconditional and recency baselines; abstention must improve
expected external task utility. This is a measurable self-model, not an
introspective claim.

## P8 — adaptive drives and values

**Capability.** Convert persistent internal needs and learned priorities into
action preferences, adapt them from outcomes, and prevent one drive from
collapsing the others or exploiting its own proxy.

**Current insufficiency.** Partial: a fixed drive vector with homeostatic rules
and fixed affect-like action tie weights. Drives and trade-offs do not adapt
from sustained external outcomes.

**Established work / reuse.** Homeostatic RL, reward machines, constrained
MDPs, and multi-objective RL provide formal tools for internal-state regulation
and trade-offs. [Homeostatic RL](https://arxiv.org/abs/2507.04998) is a recent
formal treatment; classic RL already supports learned policies for state
control. Reuse constrained optimization and Pareto reporting instead of
inventing new drive variables.

**MARROW gap and hypothesis.** The unsolved issue is stable value adaptation
when outcomes are sparse, partly self-evaluated, and objectives conflict.
Hypothesis: adapt drive weights only from independently evaluated longitudinal
outcomes, with bounded updates and explicit constraint violations; test against
fixed-weight baselines and drive collapse. No evidence warrants a claim of
emotion or intrinsic values.

## P9 — long-horizon planning

**Capability.** Maintain a revisable dependency structure across actions and
milestones, monitor state changes, and replan when assumptions fail.

**Current insufficiency.** Partial: externally specified ordered milestones
persist across ticks and restarts with independent per-milestone verification.
The system does not create dependency graphs or revise long-term projects
autonomously.

**Established work / reuse.** Classical AI planning (PDDL/FF), hierarchical RL
options, model predictive control, and HTN planning solve well-defined planning
problems. [Options](https://www.cs.utexas.edu/~shivaram/readings/b2hd-SuttonPS1999.html)
provide temporally extended actions; Dreamer/MuZero support model-based
lookahead in trained environments. Reuse planners when actions have explicit
preconditions/effects and world models have demonstrated validity.

**MARROW gap and hypothesis.** The gap is integrating uncertain learned
effects, durable project state, external evaluation, and safe replanning.
Hypothesis: translate a narrow subset of the existing action schema into a
classical planner and compare plan completion/cost against FIFO milestones;
only expand if the model-based planner beats the simple baseline under
perturbations.

## P10 — procedural skill acquisition

**Capability.** Convert repeated successful behavior into parameterized,
composable procedures whose preconditions and effects generalize to held-out
instances.

**Current insufficiency.** Partial: two accepted structurally matching episodes
induce exact typed-slot routines. No cross-structure transfer, optimization,
semantic preconditions, autonomous routine selection, or broad generalization
test.

**Established work / reuse.** Hierarchical RL options, program synthesis,
behavior cloning, and task-and-motion planning provide mature skill
representations and discovery. [DIAYN](https://arxiv.org/abs/1802.06070)
learns diverse skills in simulated control; it does not directly induce
interpretable digital-workflow procedures. Reuse options or verified programs
where action semantics support them.

**MARROW gap and hypothesis.** Safe extraction of procedures from sparse,
heterogeneous tool traces with explicit provenance remains unresolved.
Hypothesis: induce a typed program only when a held-out instantiation passes
independent precondition/effect checks; keep the source traces and support
counts attached. Compare to exact memorized routines and hand-coded baselines.

## P11 — causal model

**Capability.** Estimate intervention effects, distinguish them from
observational association under stated assumptions, and represent uncertainty
about confounding and hidden variables.

**Current insufficiency.** Partial: before/action/after observations and
observational hypotheses. No designed interventions or confound model; logs
cannot identify causal effects in general.

**Established work / reuse.** Structural causal models, randomized experiments,
do-calculus, and algorithms such as PC/FCI/NOTEARS are mature under explicit
assumptions. [Pearl's causal hierarchy](https://ftp.cs.ucla.edu/pub/stat_ser/r481.pdf)
separates observational, interventional, and counterfactual queries;
[CORE](https://arxiv.org/abs/2401.16974) studies active intervention planning.
Reuse causal libraries and randomized tests when interventions are safe and
the variable set is suitable.

**MARROW gap and hypothesis.** In real tools many interventions are costly,
irreversible, or confounded by external changes. Hypothesis: expose a bounded
intervention API only for reversible sandbox variables and attach assumptions
and provenance to every estimated effect. Demonstrate recovery of known causal
graphs in synthetic fixtures before using causal labels in real decisions.

## P12 — social cognition

**Capability.** Maintain uncertainty-aware models of other agents' goals,
beliefs, knowledge, and likely responses, and update them from interactive
evidence.

**Current insufficiency.** Partial: user inbox and external text sources. No
persistent agent-specific models or tested inference of another party's
beliefs/goals.

**Established work / reuse.** Bayesian inverse planning, interactive
partially-observable Markov decision processes, and multi-agent RL provide
formal models. [ToMnet](https://arxiv.org/abs/1802.00071) learns predictive
models of agents from behavior; [Decrypto](https://arxiv.org/abs/2506.20664)
and [MuMA-ToM](https://arxiv.org/abs/2408.12574) provide interactive or
multimodal evaluation settings. Reuse benchmark tasks and belief-state methods;
do not infer a real person's inner state from text without calibrated
uncertainty.

**MARROW gap and hypothesis.** The missing component is persistent, source-bound
social beliefs that distinguish direct statements, observed actions, and
inference, with privacy and trust limits. Hypothesis: represent only
task-relevant beliefs with provenance and evaluate prediction on held-out
interactive games before any use in consequential communication.

## P13 — affect-like control

**Capability.** A compact state summary of needs, uncertainty, progress, and
threat changes attention and action selection in a measurable, adaptive way.
This operational definition does not imply subjective feeling.

**Current insufficiency.** Partial: pure fixed drive-derived affect labels
alter seeded action tie weights. There is no learned mapping, adaptive
valence/arousal model, conflict mechanism, or evidence of felt emotion.

**Established work / reuse.** Appraisal models, OCC/CPM emotion models,
homeostatic RL, and affective computing provide operational mappings between
events, goals, internal state, and control. The appraisal-plus-RL model
[CPM-RL](https://arxiv.org/abs/2309.06367) is an example that tests predicted
emotion labels against human vignette ratings. Reuse testable appraisal/control
mechanisms while describing them as functional affect.

**MARROW gap and hypothesis.** The open question is whether a learned compact
regulatory signal improves robust behavior beyond explicit drives and
uncertainty. Hypothesis: compare a small appraisal state against the current
fixed tie-weight baseline on held-out perturbations; require improved task
utility and no increased safety violations. Subjective emotion is outside the
claim.

## P14 — identity continuity

**Capability.** Preserve stable, auditable commitments and autobiographical
continuity while revising beliefs and goals in response to evidence.

**Current insufficiency.** Partial: durable state, append-only episodes,
journal, and restart persistence. No long-horizon consistency, identity drift
test, or principled resolution of conflicts between old commitments and new
evidence.

**Established work / reuse.** Event sourcing, append-only audit logs, versioned
belief stores, and autobiographical memory research solve persistence and
traceability components. Generative Agents
[memory/reflection](https://arxiv.org/abs/2304.03442) demonstrates a memory
stream with retrieval and reflection in a bounded simulation. Reuse durable
storage and explicit provenance; generated narrative alone cannot establish
continuity.

**MARROW gap and hypothesis.** The question is whether consistency constraints
can preserve commitments without freezing outdated beliefs. Hypothesis: store
commitments as sourced, time-bounded records with explicit supersession links;
evaluate audit reconstruction and evidence-responsive revision over long
restarts. Identity remains operational continuity, not metaphysical
personhood.

## P15 — safe autonomous architectural improvement

**Capability.** Propose changes to the system itself, evaluate them against
independent capability and safety suites, and promote or revert them with
auditable evidence.

**Current insufficiency.** Partial: sandboxed, checkpointed mutations and
rollback exist. No proposal/evaluation/promotion protocol or authority model
for persistent code changes.

**Established work / reuse.** CI, reproducible builds, regression suites,
property-based testing, static analysis, and staged deployment are mature
software engineering practices. Automated program repair and coding agents can
propose patches, but their test suites are incomplete specifications;
[SWE-bench](https://arxiv.org/abs/2310.06770) demonstrates executable issue
evaluation while showing a bounded benchmark, not safe self-improvement.
Reuse normal CI and isolated candidate worktrees; never treat passing tests as
complete proof.

**MARROW gap and hypothesis.** The unresolved problem is autonomous selection
of a real capability gap and robust evidence that a code change improves it
without manipulating its evaluator. Hypothesis: require pre-registered target
metrics, hidden regression tasks, independent review, staged promotion, and
automatic rollback on invariant violation. Begin with proposal-only changes;
autonomous promotion is not justified until evaluation integrity is shown.

## Research references and caveats

The links above are primary papers or official project documentation wherever
available. They establish bounded results under their stated tasks and
assumptions, not general cognitive capability. Before integrating a library,
verify current maintenance, license, dependency and runtime fit, threat model,
and reproducibility; those facts change over time. No implementation follows
from a citation alone. Each candidate integration needs a MARROW benchmark and
an ablation against the simplest current baseline.
