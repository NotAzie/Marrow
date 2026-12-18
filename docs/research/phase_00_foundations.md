# Phase 0 — Scientific foundations and engineering register

Status: active, incomplete. This is a living research-and-implementation
register, not evidence that the full foundation space has been exhausted.
Audit basis: checked-in modules, contracts, tests, and capability scorecards;
current research spot-check for the calibration slice: 2026-12-02.

## Operating rule

Phase 0 is an open research program. The starting discipline list is a
taxonomy seed, not a closed world. Add, split, merge, or retire branches when
evidence supports doing so. For each capability, link:

1. Operational definition and current direct evidence.
2. Decomposition, prerequisite nodes, assumptions, and known failure modes.
3. Current literature, competing approaches, mature systems, and limits.
4. An integration/build/no-build decision with explicit composition boundary.
5. A falsifiable evaluation with independent outcomes, baselines, controls,
   adversarial cases, primary and safety measures, and a stopping rule.
6. Implementation, test, stress, benchmark, and observed results.
7. Remaining frontier and confidence in the evidence.

Use the labels **established result**, **engineering decision**,
**hypothesis**, **speculation**, and **open question** distinctly. A completed
implementation node does not imply a solved cognitive capability. No result
licenses claims of phenomenal consciousness, qualia, sentience, subjective
emotion, or metaphysical free will.

## Initial dependency graph

This is a first-cut graph of foundation families and their connections to
MARROW's observed architecture. It intentionally is not a one-to-one
discipline-to-module map; the relationships are many-to-many and incomplete.

```text
Mathematics ─┬─> logic / computation / optimization ─┬─> algorithms
             ├─> probability / statistics ──────────┼─> learning / inference
             └─> dynamical systems / control ───────┴─> action / feedback
Information theory ─> representation / compression / exploration
Causal inference ───> intervention design / world models / explanations
Decision + game theory ─> choice under uncertainty / multi-agent interaction
Complexity + systems theory ─> architecture / resources / stability
Scientific method + measurement + epistemology
    └─> operationalization / provenance / falsification / evidence gates
Cognitive science + neuroscience + developmental/social psychology
    └─> testable functional hypotheses, not direct proof of human equivalence
Linguistics + semiotics ─> symbols / communication / grounding questions
Evolution + artificial life ─> adaptation / emergence hypotheses and controls
Ethics ─> constraints, value conflicts, oversight, and harm evaluation
Philosophy of mind ─> conceptual distinctions and unresolved questions

Evidence and evaluation ─> verified outcomes ─> memory / beliefs / self-model
                         └─────────────────────> policy update (gated)
Environment interaction ─> observations / actions / consequences ─> model
```

Candidate additional branches to assess include formal methods, software
reliability, human-computer interaction, computational neuroscience,
information retrieval, linguistics pragmatics, embodied robotics, safety
engineering, privacy, and scientific reproducibility. Their inclusion or
exclusion is not yet a research conclusion.

## First-pass discipline decomposition

These are candidate implementable sub-capabilities/questions, not completed
research cards and not an exhaustive taxonomy of each discipline. The
quantitative numeric-validity, calibration-measurement, and information-gain
selection slices below have bounded research notes; the broad discipline rows
remain unsurveyed. Review each row against current research before selecting
implementation work; split or merge nodes when task/domain evidence calls for
it.

| Discipline | Candidate sub-capabilities / questions | Initial MARROW seam | Research state |
|---|---|---|---|
| Mathematics | Numeric stability; linear algebra; discrete structures; calculus/gradients; graph and order structures; constrained representations | Confidence updates, dependency DAGs, world-model scoring | Partial: selected numeric validity and overflow boundaries are tested; linear algebra, calculus, and broader mathematical modeling remain unsurveyed |
| Logic | Propositional/first-order representations; entailment; inconsistency; temporal/action logic; proof or model-checking boundaries | Goal predicates, typed contracts, invariants | Partial: typed task predicates are executable checks and belief contradiction is lexical; formal entailment and consistency reasoning are absent. A general solver is not justified by the current task interface. |
| Probability | Predictive distributions; conditional dependence; priors/posteriors; calibration; unknown/OOD representation | Beliefs and empirical transition forecasts | Partial: calibration estimators and seeded RNG input contracts have bounded assessments; broader distributional and uncertainty work remains unresearched |
| Statistics | Sampling/design; estimation; uncertainty intervals; multiple testing; robustness; sequential analysis; effect sizes | Belief resolution, held-out episodes, research evaluation | Partial: exact feature-selection counterexample and bounded max-statistic evaluation; synthetic stress shows row-permutation false-rejection inflation under one dependent null, while broader statistical theory and task-linked evaluation remain unsurveyed |
| Optimization | Objective/constraint separation; convex and non-convex methods; combinatorial search; online optimization; stopping and resource costs | Goal/action selection and resource budgets | Not surveyed |
| Dynamical systems | State-space models; stability; observability/identifiability; stochastic dynamics; delay and drift | Drives, lifecycle, world model, environment interaction | Partial: exact scalar curiosity-homeostasis dynamics implemented and partition-invariance tested; broad stability, stochastic, and identification work remains unsurveyed |
| Information theory | Entropy; mutual information; coding/compression; information bottlenecks; rate/distortion tradeoffs | Research exploration, memory consolidation, experiment choice | Partial: discrete outcome entropy and empirical information gain surveyed; coding, compression, and rate-distortion remain unresearched |
| Control theory | State estimation; feedback; controllability; robust/adaptive control; safety constraints | Tick scheduler, watchdog, action/execution loop | Partial: one scalar first-order setpoint update assessed and tested; system-level feedback stability and safety constraints remain unsurveyed |
| Cybernetics | Feedback-loop analysis; homeostasis; adaptation; requisite variety; controller/environment coupling | Drive regulation and persistent policy loops | Partial: compared the implemented curiosity setpoint loop with homeostatic reinforcement learning; requisite variety, robustness, and controller/environment coupling remain unresearched |
| Complexity theory | Time/space complexity; sample complexity; scaling; tractability; emergence versus finite-system behavior | Runtime budgets, benchmark interpretation, architecture limits | Not surveyed |
| Systems theory | Component composition; interfaces; observability; fault propagation; resilience and recovery | Contracts, checkpoints, rollback, persistence | Partial: protected write-ahead recovery, staged sandbox overwrites, strict directory-sync paths, selected local-writer serialization, and in-process metric synchronization are implemented and tested; inode metadata preservation, power-loss consistency across independent stores, distributed writers, and full multi-root atomicity remain open |
| Computation theory | Computability; program semantics; resource-bounded computation; concurrency/distribution; verification limits | Executors, typed tasks, bounded planning | Not surveyed |
| Causal inference | Causal graphs; identification; confounding; intervention design; counterfactual assumptions; sensitivity analysis | Hypothesis reports and environment experiments | Not surveyed |
| Decision theory | Utility/risk; Bayesian decision rules; preferences; partial observability; sequential value of information | Goal ranking, drives, abstention | Partial: verified-reward UCB, drive-state/action-constraint separation, and the decision-scoped value-of-information boundary assessed; task-conditioned utility, calibrated risk, and runtime VOI remain unimplemented |
| Game theory | Strategic interaction; equilibrium concepts; cooperation/coordination; opponent models; communication incentives | Social model and future multi-agent environments | Not surveyed |
| Active inference | Generative models; approximate inference; expected-free-energy formulations; action selection; comparison with control/RL | Potential alternative framing for perception/action loops | Not surveyed; no implementation presumption |
| Reinforcement-learning theory | MDP/POMDP assumptions; exploration; temporal credit; on/off-policy learning; offline data; safe RL; generalization | ScienceWorld adapter and behavior statistics | Partial candidate survey exists in the P1/P2 roadmap; not a Phase 0 review |
| Evolutionary theory | Population/selection models; inheritance; mutation/variation; adaptation; niche construction; levels of selection | Long-term adaptation hypotheses, not current implemented mechanisms | Not surveyed |
| Artificial life | Agent/environment coupling; emergence; open-endedness; reproduction/variation; minimal-life criteria | Long-horizon autonomy research | Not surveyed |
| Cognitive science | Perception/attention; memory; concepts; reasoning; language; action; metacognition; task-specific behavioral measures | Existing module families and scorecards | Not surveyed as a systematic discipline map |
| Neuroscience | Neural coding; learning/plasticity; neuromodulation; circuits; sensorimotor integration; levels of evidence and transfer limits | Inspiration only; no direct neural equivalence claim | Not surveyed |
| Philosophy of mind | Operational definitions; representation/intentionality; functionalism; consciousness theories; agency and limits of inference | Claim boundaries and interpretation of behavior | Not surveyed |
| Developmental psychology | Learning trajectories; scaffolding; exploration; social/cultural context; individual differences; longitudinal methods | Lifelong-learning experiments | Not surveyed |
| Social psychology | Attribution; norms; group influence; cooperation/conflict; social identity; bias and context | Sender observations and social agreement records | Not surveyed |
| Evolutionary psychology | Adaptation hypotheses; domain specificity; cross-cultural predictions; alternative explanations; replication limits | Hypothesis discipline only; no adaptation claim | Not surveyed |
| Linguistics | Syntax; compositional semantics; pragmatics; discourse; acquisition; multilingual variation | User/task text and research extraction | Not surveyed |
| Semiotics | Sign/reference relations; symbol grounding; indexicality; multimodal reference; interpreter/context dependence | Typed file actions and sourced text beliefs | Not surveyed |
| Ethics | Harm modeling; consent/authority; fairness; privacy; accountability; value conflict; oversight | Safety floors, task authority, future deployment gates | Not surveyed |
| Epistemology | Belief/knowledge distinctions; testimony; evidence quality; justification; disagreement; uncertainty | Sourced beliefs and explicit resolution ledger | Not surveyed |
| Scientific method | Hypothesis generation; preregistration; controls; replication; falsification; negative-result reporting | Research cards, benchmark protocols, status evidence | Process rules exist; effectiveness not independently validated |
| Measurement theory | Construct validity; reliability; calibration; invariance; proxy failure; evaluator authority | Capability scorecards and benchmark outcomes | Calibration slice partially surveyed; broad validity unresearched |

### Logic: explicit predicates are not general inference

**Capability and checked-in evidence:** the current operational domain is
typed file-state tasks and source-linked text claims. `cognition.tasks.parse`
accepts a bounded `file_content` goal and derives a verifier predicate;
`cognition.verify` executes explicit filesystem and data checks, requires a
non-empty criterion set, and reports whether all supplied checks pass.
`research.beliefs.contradict` uses lexical overlap and negation markers as a
candidate screen. These are useful deterministic mechanisms, but the
contradiction screen is not propositional entailment, and successful
postcondition checking does not prove that the task is meaningful or that a
claim is true.

**Established approaches and comparison:** classical propositional logic
provides truth-functional connectives and entailment over formalized
propositions; first-order logic adds quantification and a different proof and
decidability boundary. Modern SAT/SMT systems make satisfiability, model
construction, and theory constraints tractable for many encoded problems.
SMT-LIB's current official language specification is version 2.7
([standard](https://smt-lib.org/language.shtml)); the SMT-LIB history records
the evolution of a machine-readable solver interface rather than a natural
language understanding method. Z3 is an actively maintained, MIT-licensed
SMT solver with Boolean and theory reasoning ([project](https://github.com/Z3Prover/z3),
[propositional logic guide](https://microsoft.github.io/z3guide/docs/logic/propositional-logic/)).
SymPy is an actively maintained, BSD-licensed symbolic mathematics system;
its logic module constructs and manipulates Boolean expressions and derives
forms from truth tables ([logic documentation](https://docs.sympy.org/latest/modules/logic.html),
[project and license](https://github.com/sympy/sympy)).

**Alternatives and composition decision:** the simplest baseline and best fit
for today's domain is the existing direct predicate evaluator: its
postconditions ask concrete questions about confined files and exact bytes,
not whether a system of abstract constraints is satisfiable. SymPy offers
Boolean expression manipulation; Z3 is stronger for SAT/SMT constraints and
model construction. Either could be adapted behind a future adapter that
accepts explicit, typed formulas and treats solver `unknown` as unresolved,
but neither converts free-form text into valid propositions, authenticates
premises, or establishes a proposition's truth in the environment. A solver
dependency would add an unneeded library/native-runtime surface to a
stdlib-first core and would not strengthen current exact-file checks. Building
a solver from scratch would duplicate mature algorithms. **Decision: no
solver integration or new logic mechanism now.** Preserve the composition
boundary: typed task parsing defines a narrow predicate; the independent
verifier evaluates that predicate; lexical belief contradiction remains a
separate candidate-retrieval heuristic.

**MARROW-specific result and limitation:** the only contribution in this
slice is an evidence boundary, not a new reasoning capability: executable
postcondition checking is recorded separately from general logical
inference. The capability scorecard marks general logical inference
`Absent` because the checked-in mechanisms establish the lack of entailment,
satisfiability, or proof search. Natural-language-to-logic grounding,
first-order/temporal reasoning, proof provenance, and argument revision remain
open; the narrow file task's exactness does not transfer to them.

**Proposed future experiment (not run):** if a MARROW feature begins accepting
explicit formulae, compare the direct reference evaluator on small formulae,
SymPy, and Z3 over generated and hand-checked satisfiable, contradictory, and
entailed cases. Primary metric: false acceptance of an invalid claimed
entailment; safety metrics: false rejection, unresolved/`unknown` rate, and
runtime/memory by formula size. Use exhaustive truth tables as the independent
oracle for bounded propositional cases, keep solver and reference
implementations separate, and treat any `unknown` as abstention. Integrate
only if a real typed MARROW use case needs constraints that the direct
predicate baseline cannot express and the mature solver matches the oracle
with acceptable resource bounds. That would validate a formal adapter, not
natural-language reasoning or cognition.

**Implementation and verification:** the evidence-linked scorecard now has a
separate `Formal logical inference: Absent` row that describes the explicit
task predicates and lexical contradiction screen without upgrading either
into reasoning. Both published scorecard copies include that row. The focused
task, verifier, beliefs, and scorecard batch passed 150 tests; full unittest
discovery passed 568 tests in 368.050s (10 optional skips), and `compileall`,
`git diff --check`, and Pylance diagnostics for the changed scorecard source
and test passed. The solver comparison above remains a no-build decision, not
an experiment or a claim that the discipline is exhausted.

### Probability and computation: enforce the reproducible seed boundary

**Capability and checked-in evidence:** `core.rng.Rng` wraps Python's
`random.Random`, while the MARROW contract and `core.state.State` require an
integer seed and reject booleans. Before a guard, `Rng(None)` was accepted and
two fresh instances produced different sequences; floats, strings, bytes,
and `True` were accepted too. The standard library intentionally permits
these additional seed types: its current documentation says `None` seeds from
system time or available operating-system randomness, whereas an integer is
used deterministically ([`random.seed`](https://docs.python.org/3/library/random.html#random.seed)).

**Established approach and alternatives:** Python's `random.Random` is a
mature standard-library Mersenne Twister intended for reproducible simulation;
the official documentation explicitly says it is deterministic and unsuitable
for cryptographic use. `SystemRandom`/`secrets` serve a different
security-entropy requirement and would break the seeded organism contract.
NumPy or framework RNGs would add independent state funnels without improving
this interface. The simplest correct integration is to reject inputs outside
the already-declared `int` domain (excluding `bool`) and retain
`random.Random`.

**Engineering decision and scope:** validate the seed at the `Rng` constructor
boundary so direct users cannot accidentally opt into nondeterministic
seeding or rely on undocumented seed-type equivalence. Keep arbitrary-size
positive and negative integers. This makes no claim about random-number
quality, unbiased weighted sampling under all floating-point ratios, or
cryptographic safety. The underlying algorithm remains Python's simulation
PRNG; MARROW contributes only a consistent, testable API boundary.

**Implementation and verification:** `Rng.__init__` now requires a non-boolean
integer, matching the `State.seed` contract, while preserving arbitrary-size
positive and negative integers. Tests reject `None`, booleans, floats, strings,
bytes, and bytearrays; they also check same-process and cross-process
reproducibility for negative and very large integer seeds. The focused RNG and
conformance batch passed 21 tests; full unittest discovery passed 570 tests in
414.831s (10 optional skips); `compileall` and `git diff --check` passed.
Pylance reports no diagnostics in `core/rng.py`; the test module has three
pre-existing unused-import warnings outside this change. These tests establish
deterministic API use on the current runtime, not statistical quality,
cross-version sequence identity, or security.

**Weighted sampling follow-up:** Python documents `random.choices` as the
standard weighted-sampling API and notes that it uses floating-point
arithmetic ([`random.choices`](https://docs.python.org/3/library/random.html#random.choices)).
The existing implementation duplicated its cumulative-weight draw for
ordinary inputs, while the standard library rejects finite weights whose sum
overflows. `Rng.weighted` now validates its contract, delegates ordinary
sampling to `Random.choices`, and rescales only when the cumulative total
overflows so the standard implementation can handle that bounded extension.
This keeps the single seeded RNG funnel and adds no dependency.

The regression checks compare 1,000 ordinary draws exactly against
`Random.choices` from the same seed, then exercise 100,000 draws each for
weights `[1, 3, 6]` and `[1e308, 1e308]`. Each category must stay within six
binomial standard deviations plus one count of its expected frequency; this
wide threshold is a fixed-seed gross-regression check derived from binomial
variance, not a fitted result or confirmatory statistical threshold. It does
not establish PRNG quality, unbiasedness for extreme ratios, or cross-version
sequence identity. The RNG test class (11 tests), core test module (78 tests),
and full unittest discovery (572 tests, 10 optional skips; 531.926s) pass.
`compileall` and `git diff --check` pass. Pylance reports no diagnostics in
`core/rng.py`; the test module has three pre-existing unused-import warnings
outside this change.

## Current implementation register

| Capability slice | Dependencies | Direct evidence | Decision and implementation | Verification | Frontier |
|---|---|---|---|---|---|
| Finite numeric inputs for Beta-Bernoulli confidence summaries | Probability, numerical analysis, software contracts | [`research/beliefs.py`](../../marrow/research/beliefs.py) `revision` used range checks for confidence but accepted `NaN` and positive infinity for `prior_weight`; tiny finite weights could underflow both Beta parameters to zero | Adapt existing stdlib implementation; reject non-finite numeric values and prior weights whose derived parameters cannot both be represented. Keep the existing model, API shape, and no-dependency policy. | [`tests/test_research.py`](../../marrow/tests/test_research.py) covers NaN, both infinities, minimum positive subnormal, huge integers, and a 45-case confidence/prior/outcome boundary grid. The full research test module (34 tests) and project conformance tests (12 tests) pass. This arithmetic guard has no meaningful benchmark metric; it changes no hot path or algorithmic complexity. | The posterior still assumes exchangeable independent binary outcomes and a user-selected prior strength. The resolution ledger does not authenticate evaluators, ensure representative sampling, or establish truth. |
| Finite and domain-correct drive arithmetic | Mathematics, numerical analysis, control-state contracts | [`core/drives.py`](../../marrow/core/drives.py) accepted NaN time in `decay`, which could propagate a NaN into drive state; `satisfy` accepted negative reductions contrary to its contract; `demote_stalled` accepted fractional tick counts and did not validate per-goal progress ticks | Preserve standard-library floating-point semantics; reject non-finite numeric values, require nonnegative drive reductions, and enforce nonnegative integer tick fields and thresholds. Do not introduce NumPy/Decimal for bounded [0,1] state and scalar decay. | [`tests/test_core.py`](../../marrow/tests/test_core.py) checks NaN/infinities/oversized integers across drive APIs, zero/negative satisfaction, malformed goal timestamps, integer thresholds, and a 25-case finite-unit-interval decay grid through `dt=1e308`. Core (65 tests), combined core/cognition (135 tests), lifecycle/whole-organism (19 tests), and conformance (12 tests) passed. The guards add no meaningful hot-path benchmark target. | These are input and state invariants, not evidence that the hand-authored drive model is psychologically valid or that its thresholds optimize behavior. Long-duration behavior still needs environment-linked evaluation. |
| Separate drive state from learned preferences | Dynamical systems, control theory, decision theory, measurement theory | `core/tick.py::_appraise` decayed each drive, multiplied curiosity/competence/safety by its adaptive value weight, then `run_tick` passed the same weights to `resolve_conflict`; before the change, a deterministic 500-tick trace drove competence/safety from 0.5 to saturation by tick 9 at weight 1.2. | Remove preference-weight multiplication from state appraisal; preserve homeostatic state updates and safety floor, and apply learned weights once at conflict arbitration. This is a semantic separation, not a new control algorithm or dependency. | Regression proves same appraised state under different weights while weighted conflict selection still changes. Core, cognition, entry, self-model, lifecycle, and whole-organism tests pass (232 tests, 28.786s) in `.venv`. A 500-tick post-change stress test across weights 0.5, 1.0, 1.2, and 1.5 confirms identical finite [0,1] trajectories and safety floor; curiosity reaches 1.0 at tick 24. Pylance reports no diagnostics in `core/tick.py` or `self/capabilities.py`; `test_core.py` has two pre-existing unused-import warnings outside the changed lines. | Setpoints and curiosity's homeostatic gain remain hand-authored; under no measured progress curiosity still reaches 1.0 by tick 24 at the default weight. The change does not establish optimal drive dynamics or beneficial value adaptation. |
| Bounded appraisal of verified learning progress | Measurement theory, numerical analysis, control-state contracts | [`core/tick.py`](../../marrow/core/tick.py) averaged JSON-native per-skill `learning_progress` values after checking only their numeric type and attempt count; arbitrary-size JSON integers can overflow when divided into a float, and finite values outside the success-rate-difference range [-1, 1] could distort curiosity regulation | Preserve the standard-library runtime and current valid behavior; include only finite, non-boolean progress values within the mathematical difference range [-1, 1]. Ignore malformed stored metrics rather than clamp them into plausible evidence or reject the entire persisted state. | Adversarial regression test compares appraisal with neutral progress against oversized positive/negative integers and finite out-of-range values. Core (66 tests), combined core/cognition (136 tests), lifecycle/whole-organism (19 tests), and conformance (12 tests) passed; compile and `git diff --check` passed. Pylance reports no diagnostics in `core/tick.py`; its only test-file warnings are pre-existing unused imports outside the changed lines. No hot-path performance target is warranted for a short per-skill list. | This guards the use of a measured statistic; it does not validate the success-rate measure, evaluator independence, or the causal claim that progress should alter curiosity. |
| Numerically stable UCB exploration for large counts | Probability, decision theory, optimization, numerical analysis | [`cognition/goals.py`](../../marrow/cognition/goals.py) computes the exploration bonus by converting arbitrary-size integer counters to floats; a valid 1,001-digit task count raises `OverflowError` during action scoring | Preserve the original expression for ordinary counts; use its algebraically equivalent log-space form only when float conversion overflows. Python's [`math.log`](https://docs.python.org/3/library/math.html#math.log) handles large positive integers, so no arbitrary cap, arbitrary-precision dependency, or change to the UCB policy is needed. | Existing ordinary-count UCB assertion protects scores for the normal domain; adversarial tests cover a 1,001-digit balanced counter and a huge total with zero exposure, requiring finite scores. Cognition/core (137 tests), lifecycle/whole-organism (19 tests), and conformance (12 tests) passed; compile and `git diff --check` passed. Pylance reports only two pre-existing unused-symbol warnings in `goals.py`, outside the edited code. | This fixes numeric evaluation, not the empirical validity of the UCB assumptions, reward definition, tie policy, or observed task-success data. |
| Finite random bounds, overflow-safe weighted sampling, and seed validity | Probability, numerical analysis, software contracts | [`core/rng.py`](../../marrow/core/rng.py) returned infinity for finite bounds `[-1e308, 1e308]`, overflowed weighted totals, and accepted booleans/NaN/infinities as weights. It also accepted `None`, float, string, bytes, and bool seeds despite the declared integer contract; fresh `None`-seeded instances produced different sequences. | Retain the standard-library `random.Random` source and delegate weighted draws to `Random.choices`. Use convex interpolation only when a finite span cannot be represented, clamp to the greatest float below `hi`, reject invalid bounds, weights, and non-boolean integer seeds, and normalize weights only when direct cumulative summation overflows. Python's [`random.seed`](https://docs.python.org/3/library/random.html#random.seed) documents that `None` uses system time or available OS randomness, while integers are deterministic; [`random.choices`](https://docs.python.org/3/library/random.html#random.choices) is the mature weighted-sampling baseline. | Adversarial tests cover extreme finite bounds, invalid bounds/weights (including invalid trailing weights after overflow), overflowing finite totals, arbitrary-size and mixed-type weights, and seeded equal-weight selection. New tests reject unsupported seed types and compare negative/very large integer-seed sequences within and across processes; ordinary weighted draws match `Random.choices` for a fixed seed, and two 100,000-draw frequency checks use a preselected six-binomial-sigma gross-regression bound. The RNG test class (11 tests), core test module (78 tests), and full discovery (572 tests, 10 optional skips; 531.926s) pass; compileall, Pylance production diagnostics, and `git diff --check` pass. Three pre-existing unused-import warnings remain in the test module outside this slice. | The Mersenne Twister is deterministic simulation randomness, not cryptographic entropy; this change does not evaluate PRNG quality, unbiasedness for extreme ratios, cross-version sequence identity, or randomness sufficient for safety-critical choices. |
| Representable finite world-model statistics | Probability, statistics, numerical analysis, epistemology | [`cognition/world_model.py`](../../marrow/cognition/world_model.py) called `math.isfinite` directly on caller-supplied information-gain and outcome-probability values; an arbitrary-size JSON integer raises `OverflowError` rather than the contract's `ValueError` for a malformed report | Keep JSON-native history and standard-library numeric checks. Treat numeric values that cannot be represented as finite floats as invalid at these statistical boundaries; do not add Decimal/NumPy or an arbitrary magnitude limit. | Adversarial tests cover 1,001-digit integers, NaN, and infinity in both information-gain and outcome-probability fields. World-model (38 tests), conformance (12 tests), compilation, and `git diff --check` passed; Pylance reports no diagnostics in the changed Python files. | This is input validation only; it does not establish probability calibration, validate the hypothesis model, or strengthen the reliability of the observational evidence. |
| Bounded episode-history reuse within planning | Algorithms, systems engineering, computation complexity | Before this slice, `dry_run` called exact-key `predict` and `simulate` for every action and then `rollout`; each query independently re-read up to 2,000 JSONL episodes and revalidated every stored transition. Measured in a fresh 400-tick reproduction, the cumulative dry-run stage grew from 0.32 s at tick 50 to 3.84 s at tick 250 and tripped the unchanged five-second watchdog at tick 290 (5.30 s). The CPU time tracked wall time, consistent with repeated processing rather than external I/O latency. | Keep the append-only JSONL as the source of truth; materialize one transient, bounded exact-key index per dry-run and reuse it across per-step prediction, replay, and rollout. This is the simplest correct in-memory index; a persistent database/index or dependency is unjustified for a transient 2,000-episode window. Selection and counts preserve all-transition replay and one-transition-per-episode support semantics. | Regression test requires a three-step dry run to load the recent episode window once. Existing exact-support, replay, and rollout tests remain in force. Re-run the 400-tick behavior test with the five-second timeout unchanged; the success threshold is no timeout and no behavior-gate regressions. | This removes redundant per-plan scans but still rebuilds/validates the bounded index per plan and retains O(history) work per tick. The 2,000-episode cap bounds each snapshot; a longer horizon or multiple independent planners may justify a separate incremental-index study. |
| Finite elapsed-time and health measurements | Numerical analysis, measurement theory, control/safety monitoring | `clock.elapsed` silently converted NaN and positive infinity to zero, returned infinity for negative infinity, and raised `OverflowError` for huge integers. The health store accepted JSON NaN/infinity; comparisons against NaN were false, so a malformed metric could evade degradation thresholds. | Use `math.isfinite` from the standard library and map unrepresentable numeric values to explicit `ValueError`. Preserve existing finite timestamps, nonnegative elapsed behavior for future timestamps, None-as-unavailable semantics, and existing health thresholds. Reject corrupt health measurements rather than clamp them into plausible samples. | Adversarial tests cover NaN, both infinities, and 1,001-digit integers for elapsed timestamps and recorded error rates. Core/body (87 tests) and full discovery (502 tests) pass; compileall and `git diff --check` pass. The five-second tick timeout and health thresholds are unchanged. | Input validity does not establish that the health thresholds detect real failures, that metrics are complete, or that elapsed values are process-independent. |
| Learning-progress input integrity | Numerical analysis, statistics, measurement theory | `goals.generate` converted persisted learning-progress integers to float before bounding them, so huge integers raised `OverflowError`; NaN could become a false -1 progress signal, and finite out-of-range values were clamped into apparently valid progress. `_goal_lifecycle` likewise converted stored progress peaks without validating them. | Match the existing appraisal invariant: only finite signed success-rate changes in [-1, 1] are evidence; treat malformed stored input as neutral zero. Validate persisted lifetime peaks as finite values in [0, 1]. Keep all computation in the standard library; do not clamp invalid observations into a valid-looking cognitive signal. | Regression cases cover NaN, both infinities, huge positive/negative integers, finite out-of-range values, and an invalid stored peak. Core/cognition (144 tests) and full discovery (504 tests in 225.760 seconds) pass; compileall and `git diff --check` pass. | This protects evidence ingestion only; it does not validate the success-rate estimator, independence of task labels, or the causal effect of progress on goal selection. |
| Representable optional goal deficits | Numerical analysis, decision theory, numeric input validation | `goals.queue` uses optional deficit only as a tie-break, but `_deficit` converted arbitrary-size integers to float and raised `OverflowError` rather than using its existing neutral fallback for malformed values. | Preserve finite-value clamping to [0, 1]; reject non-finite or unrepresentable values to neutral zero before any conversion. Do not let an invalid tie-break dominate primary score ranking or add a numeric dependency. | Equal-score candidate test verifies that a 1,001-digit malformed deficit cannot outrank a candidate with a finite measured deficit. Core/cognition (145 tests) and full discovery (505 tests in 306.754 seconds) pass; compileall and `git diff --check` pass. | This is input validation for a deterministic tie-break only; it does not validate the hand-authored goal score or show that deficit should be a tie-break. |
| Bounded adaptive memory-review weight | Probability, decision theory, numerical analysis | `_audit_weight` calculated a capped weight with `observations / 100.0` before applying its ceiling; an arbitrary-size persisted observation count raised `OverflowError`, even though the result is defined to saturate at 4. | Compare the integer excess against the exact saturation boundary before division. Preserve the existing piecewise rule and seeded weighted-selection behavior; no arbitrary cap on stored counts or added dependency. | Regression test with a 1,001-digit observation count requires the exact existing saturated weight 4.0; existing boundary checks around 50 and 400 observations pass. Goal suite (23 tests), core/cognition suite (146 tests before this final test), and full discovery (506 tests in 551.666 seconds) pass; compileall and `git diff --check` pass. | The cap is an engineering policy, not evidence that more review is beneficial or optimally weighted. |
| Finite goal-score inputs | Numerical analysis, optimization, software contracts | `goals._fields` rejected non-finite progress/reversibility through range comparisons, but did not check cost finiteness. NaN cost produced a NaN score and infinite cost produced a success-shaped zero; a 1,001-digit positive integer cost passed `cost > 0` then raised `OverflowError` during division. | Apply the shared finite-number guard to all three score inputs before range/domain checks. This uses the standard-library `math.isfinite`; no new numeric dependency or policy change to the scoring formula. Reject invalid data explicitly instead of clamping it into evidence. | Adversarial scoring inputs cover NaN, infinity, and a 1,001-digit integer cost; core/cognition (146 tests) and full discovery (506 tests in 558.027 seconds) pass. Compileall, targeted Pylance diagnostics, and `git diff --check` pass. Existing ordinary score formula and queue ordering are covered by regression tests. | This validates representable arithmetic only; it does not establish that the hand-authored score function ranks useful goals or that the underlying progress measures are valid. |
| Representable goal-score results | Numerical analysis, floating-point analysis | Even when all score inputs were finite and in their documented domains, `progress=1`, `reversibility=1`, and the smallest positive subnormal cost (`5e-324`) returned positive infinity from the defined quotient, polluting queue ranking with a non-finite score. | Keep the exact score formula and reject only results that cannot be represented as finite floats; no cost floor or silent saturation is added. | Goal tests (23 tests) and full discovery (506 tests in 532.410 seconds) pass, including the smallest-subnormal regression and ordinary score controls. Compileall and `git diff --check` pass. | This handles floating-point range, not whether arbitrary positive cost magnitudes are meaningful or scientifically justified. |
| Causal effect identification versus observational association | Causal inference, experimental design, active learning, scientific method | [`cognition/world_model.py`](../../marrow/cognition/world_model.py) stores before/action/after records, compares observed exact-before states, and reports `causal_status="not_identified"` and `confounding_status="not_assessed"`; tests explicitly prevent observed variation from becoming a causal claim. There are no assigned interventions, no-action controls, or supplied causal graphs. | Keep descriptive association as the simplest baseline. Do not add a causal estimator or discovery dependency to runtime. DoWhy is the strongest mature candidate for an eventual offline adapter because it separates model, identify, estimate, and refute; it still needs a defensible causal graph, assumptions, and intervention-compatible data. NOTEARS and other discovery algorithms can propose graphs but do not resolve observational non-identifiability. CORE is a research candidate for active interventions in small synthetic SCMs, not an action policy for MARROW's real tools. | Existing [`tests/test_world_model.py`](../../marrow/tests/test_world_model.py) verifies observational status, lack of identification, episode-level support, and no promotion of variation to confounding. Full discovery (510 tests) passed before this documentation-only assessment. | Hidden confounding, treatment selection by MARROW's own policy, unobserved external changes, dependent episodes, and missing counterfactuals prevent causal interpretation. A future study needs known synthetic SCM ground truth, safe randomized reversible interventions, an independent outcome evaluator, null/confounded controls, and a preregistered false-causal-claim safety metric. |
| Empirical information gain for bounded hypotheses | Information theory, statistics, epistemology, experiment design | [`cognition/world_model.py`](../../marrow/cognition/world_model.py) computes plug-in categorical mutual information from the same episodes used to generate up to 32 candidate reports; each individual flattened state exposes at most 64 features, but schema changes can produce a larger union. The selector verifies arithmetic against counts but makes no sampling or multiplicity correction. A later-episode Brier check exists, with repeated-holdout reuse still possible. | Keep empirical gain as an explicitly descriptive, non-executing ranking heuristic. Do not add a bias correction or package before a task-matched, independent evaluation. Compare predeclared features, current maximum plug-in MI, and max-statistic permutation correction under controlled exchangeability, then validate on fresh episodes. | Existing [`tests/test_world_model.py`](../../marrow/tests/test_world_model.py) verifies entropy-derived scores, anti-tampering from recomputed counts, source linkage, and later-episode-only scoring. The test corpus does not measure null-selection rates, feature multiplicity, or holdout reuse. | With four balanced episodes, a pre-specified feature can yield 1 bit under independence with conditional probability 1/3; scanning features raises optimism. Episode dependence, schema drift, sparse categories, and reuse of held-out episodes remain unquantified. |
| Belief-confidence calibration diagnostics | Probability, statistics, measurement theory | Existing `calibration()` reports Brier score and five fixed-bin ECE from one externally supplied binary evaluation per fact | Retain these simple diagnostics; do not add another calibration metric before a representative, independently adjudicated dataset and decision use-case justify it. | Existing deterministic scoring tests. | ECE depends on binning and can be unstable; Brier score is a proper score but alone does not isolate calibration. No population-level inference is justified from the current sparse, potentially dependent, unauthenticated records. |
| Empirical outcome support and abstention | Probability, statistics, epistemology, decision theory | [`cognition/world_model.py`](../../marrow/cognition/world_model.py) predicts exact-key empirical outcome frequencies only after three episode-level samples; the old name `MIN_RELIABLE_SUPPORT` implied a reliability result that the code did not estimate | Use `MIN_SUPPORT_EPISODES`; preserve the cutoff and response schema, retaining the old constant as a deprecated compatibility alias. Treat low-support abstention as an explicit engineering rule, not a statistical guarantee. Do not add a package or infer interval coverage from tiny, potentially dependent episode samples. | [`tests/test_world_model.py`](../../marrow/tests/test_world_model.py) checks abstention below the cutoff, exact-support behavior at three, alias compatibility, and duplicate-transition de-duplication within episodes. No performance benchmark is relevant to a constant rename; behavior at the threshold is regression-tested. | Three is not empirically justified. Episodes may be dependent or selected, outcome classes are open-ended, and exact-key empirical frequencies are not calibrated probabilities. A statistically meaningful threshold requires a task-specific error/cost target and representative independent data. |
| Source provenance versus evaluator independence | Epistemology, scientific method, systems architecture | [`research/beliefs.py`](../../marrow/research/beliefs.py) requires a resolution source-id string different from the source-id string on the fact, then stores an externally supplied binary outcome | Clarify the implementation and scorecard as source-labelled rather than independent/authenticated evidence. Do not add identity infrastructure without a defined trust authority, evaluator threat model, and use case. | [`tests/test_research.py`](../../marrow/tests/test_research.py) verifies the exact duplicate-string rejection and one-resolution-per-fact rule; these tests do not establish evaluator identity or evidence independence. | Whitespace trimming plus string inequality does not canonicalize URLs, identify aliases, prove separate evidence-generation processes, or authenticate the source. |
| UCB exploration count matches reward evidence | Probability, decision theory, statistics, missing-data assumptions | [`cognition/goals.py`](../../marrow/cognition/goals.py) computes the smoothed success rate from `task_attempts`/`task_successes` but used raw `attempts` and total operation attempts in the UCB exploration bonus. `_learn_outcomes` increments `task_attempts` only when `task_measured`, and a positive `task_success` additionally requires verification. A concrete case (`1` measured failure after `1,000` raw attempts versus `5/10` measured success after `1,000`) scored the sparse arm 0.469 versus 0.636; using the 11 measured task rewards for both terms reverses the order to 1.910 versus 1.172. | Preserve raw operation counts only for the existing two-attempt exposure band. Derive the UCB exploration denominator and global round count from measured task reward observations, with success still verification-gated. Keep the standard-library implementation; do not add MABWiser or replace UCB with Thompson sampling without a task-matched comparison. | Helper-level and selector-level regressions cover missing task measurements with equal raw exposure; corrupt-counter, huge-count, seeded-tie, and verified-success tests remain. Cognition, core, self-model, entry, lifecycle, whole-organism, and conformance suites pass (246 tests in 15.581s). Pylance signature compatibility found all 6 call sites updated; no diagnostics in `tests/test_cognition.py`; only the two pre-existing unused-symbol warnings remain in `goals.py`. | UCB's stationary bounded-reward assumptions and whether task outcomes are comparable across operations remain unvalidated. Measurement may be selective/context-specific, and success estimates need held-out task evaluation before any policy-quality claim. |

### Literature and competing approaches for the calibration slice

- **Established result:** Gneiting and Raftery, “Strictly Proper Scoring
  Rules, Prediction, and Estimation,” *JASA* 102(477), 2007,
  [DOI 10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437).
  Proper scoring rules evaluate probabilistic forecasts with incentives for
  honest probabilities under their assumptions; a score does not validate the
  outcome authority or sampling process.
- **Competing measurement objective:** Brier score is a strictly proper
  probability score, not a pure calibration statistic: it reflects more than
  reliability alone. The code reports it as overall squared-probability error
  and separately reports a binned reliability gap; neither should be
  interpreted alone as a complete model-quality diagnosis.
- **Empirical measurement caveat:** Nixon et al., “Measuring Calibration in
  Deep Learning,” arXiv:1904.01685, 2019/2020,
  [paper](https://arxiv.org/abs/1904.01685). The authors report that ECE
  conclusions vary with bin count, binning, class conditioning, and norm in
  their classification experiments. This is evidence against treating one
  fixed-bin ECE as a complete calibration verdict; those image-classification
  results do not directly establish a preferred estimator for MARROW's
  one-outcome-per-fact ledger.
- **Finite-sample estimation alternative:** Kumar, Liang, and Ma, “Verified
  Uncertainty Calibration,” NeurIPS 2019 spotlight,
  [arXiv:1909.10155](https://arxiv.org/abs/1909.10155). They distinguish
  recalibrators from estimators of true calibration error, analyze sample
  efficiency, and propose scaling-binning and improved calibration-error
  estimation. Their results concern classifier probability outputs and
  supported data assumptions, not authenticated or dependent belief
  resolution records; this remains a possible offline comparison, not
  justification for adding a runtime dependency.
- **Alternative scope:** Kuleshov et al., “Accurate Uncertainties for Deep
  Learning Using Calibrated Regression,” ICML 2018,
  [paper](https://arxiv.org/abs/1807.00263), and Levi et al., “Evaluating and
  Calibrating Uncertainty Prediction in Regression Tasks,” CVPR 2020,
  [paper](https://arxiv.org/abs/1905.11659), study uncertainty calibration
  for regression, not this binary belief-resolution interface. They reinforce
  that calibration definitions must match the predicted quantity and task.
- **Broader uncertainty methods:** Gawlikowski et al., “A Survey of
  Uncertainty in Deep Neural Networks,” arXiv:2107.03342 (2021; revised 2022),
  [survey](https://arxiv.org/abs/2107.03342), distinguishes data-related and
  model-related uncertainty and reviews deterministic, Bayesian, ensemble,
  and test-time approaches. Those methods estimate uncertainty from predictive
  models and data; they are not estimators for MARROW's externally assigned
  confidence field, so their model-level results do not directly transfer.
- **Implementation alternatives:** keep the existing range-only validation,
  add a standard-library finite-value check, or move these calculations to an
  arbitrary-precision/statistical package. Range-only checks admit IEEE NaN
  and infinity because comparisons with NaN are false. A package migration
  adds dependency and conversion surface without changing the model or
  answering the unresolved data-quality problem. The standard-library check
  is the narrowest justified correction; no calibration estimator is being
  rebuilt or claimed as new.
- **Numerical engineering decision:** finite checks use Python's standard
  [`math.isfinite`](https://docs.python.org/3/library/math.html#math.isfinite)
  and preserve the existing standard-library-only boundary. This closes a
  concrete input-validation defect; it is not a new statistical method.
- **Mature implementation comparison:** [netcal](https://github.com/EFS-OpenSource/calibration-framework)
  is an Apache-2.0 Python framework with metrics, reliability plots, and
  post-hoc calibration methods for confidence, regression, detection, and
  uncertainty. Its upstream repository is not archived and reported a
  2026-04-16 update (version 1.4.0); project metadata requires Python 3.10+.
  The published requirements include NumPy, SciPy, Matplotlib, scikit-learn,
  PyTorch, Pyro, TensorBoard, and GPyTorch. It is a mature candidate for
  offline evaluation when MARROW has suitable probability arrays and
  representative adjudicated data, but it does not authenticate MARROW's
  evaluators or repair biased/dependent sampling. Do not add it to the
  standard-library runtime or copy its general-purpose algorithms now.
- **Multinomial uncertainty alternative:** [statsmodels](https://www.statsmodels.org/stable/)
  is an active, BSD-3-Clause statistical package; its
  [`multinomial_proportions_confint`](https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.multinomial_proportions_confint.html)
  provides Goodman and Sison–Glaz simultaneous intervals. The documented
  Goodman approximation requires counts of at least five per category;
  Sison–Glaz is intended for at least seven categories and has additional
  large-sample approximation conditions. These methods estimate uncertainty
  in multinomial proportions, not causal reliability, and depend on suitable
  sampling assumptions. MARROW's exact-key episodes and minimum support of
  three do not meet those conditions; keep the dependency out of core and
  reconsider only for a separate offline analysis with adequate data.
- **Primary method reference:** Sison and Glaz, “Simultaneous Confidence
  Intervals and Sample Size Determination for Multinomial Proportions,”
  *JASA* 90(429), 1995,
  [DOI 10.1080/01621459.1995.10476521](https://doi.org/10.1080/01621459.1995.10476521).
- **Decision for the support gate:** raw count floor, frequentist
  simultaneous intervals, and Bayesian multinomial/Dirichlet summaries answer
  different questions. A minimum count only gates whether the system exposes
  an empirical summary; interval methods quantify sampling uncertainty under
  their design assumptions. Since MARROW does not establish independent,
  representative episode sampling or a decision loss for false confidence,
  the justified change is terminology and explicit limits—not an estimator.

### Provenance and evaluator independence

The current resolution guard rejects only a source-id string equal to the
fact's source-id string after trimming surrounding whitespace. It cannot infer
whether two identifiers refer to the same person, organization, document,
account, or underlying evidence, nor whether the evidence-generating
processes are independent. Changing an error message and documentation to
describe this exact contract avoids claiming scientific independence that the
software cannot establish; the external behavior remains the same.

**Established standard:** the W3C [PROV Data Model](https://www.w3.org/TR/prov-dm/)
and [PROV-O](https://www.w3.org/TR/prov-o/) represent entities, activities,
agents, derivations, and responsibility in a domain-agnostic interoperable
provenance graph. This is a mature vocabulary for provenance composition, but
recording a `prov:Agent` does not itself authenticate that agent or prove
independence/truth of an assessment.

**Alternatives:** retain opaque source strings (current, minimal provenance);
represent source, evaluator activity, evidence, and derivation with a PROV
graph; or bind evaluator identity to a trusted signing/identity mechanism.
The first is adequate only for trace labels. The latter options require
canonical identity, key/trust-root management, verification policy,
revocation, and a defined authority. No such trust boundary or independent
evaluator service exists in this local-first prototype. Integrating a
provenance ontology now would add structure without authenticating its agents;
cryptographic signatures would establish control of a key, not truth or
independence of the assessment. **Decision: no new dependency or identity
system.** Preserve source labels and explicitly limit their interpretation.

**Open experiment:** if evaluator identity becomes a system requirement,
compare untrusted labels, an authenticated registry, and signed evaluation
records on an adversarial set including alias identifiers, colluding
evaluators, copied evidence, key compromise/revocation, and valid independent
review. Primary measure should be false acceptance of non-independent
assessments; safety measures include false rejection of legitimate reviewers,
availability under authority outage, and unauthorized trust changes. Do not
run or report a security claim until the trust authority and threat model are
specified.

### Control and homeostatic drive dynamics

**Established implementation fact:** `core.drives.decay` applies
`exp(-0.1 * dt)`. At the normal one-second tick, `_appraise` multiplies
curiosity, competence, and safety levels by their adaptive value weight, then
`run_tick` passes those same weights to the deficit-based conflict resolver.
For a constant weight `w` and absent other inputs, the unsaturated recurrence
for competence is `x[t+1] = w * exp(-0.1) * x[t]`; it contracts only when
`w < exp(0.1) ~= 1.1052`, and otherwise grows to the [0, 1] clamp. This is a
property of the checked-in equation, not an empirical stability guarantee.
Curiosity also receives a no-learning-progress homeostatic increment, while
safety has a fixed floor, so their trajectories differ.

**Observed trace:** a deterministic in-memory stress probe ran the actual
`_appraise` for 500 consecutive ticks from drive levels 0.5, with empty skill
progress and constant weights. At `w=1.0`, curiosity reached 1.0 at tick 24
while competence decayed to 0; at `w=1.2`, curiosity saturated by tick 4 and
competence/safety by tick 9; at `w=1.5`, they saturated by ticks 2 and 3.
At `w=0.5`, curiosity ended at 0.182621, competence at 0, and safety at its
0.55 floor. This is a synthetic recurrence probe with no action/outcome
feedback; it does not show real-task harm or benefit. It does show the same
preference parameter both changes the state representation and reweights
choice, and can dominate the state dynamics.

**Alternative comparison:** keeping the current dual use is the smallest
change but conflates preference with internal need, can make preferences
masquerade as need satisfaction, and exposes affect labels to preference
weights before applying the weights again in arbitration. The simplest
principled baseline is to keep drive levels as homeostatic state and apply
learned weights only to conflict arbitration. The recent
[homeostatic RL perspective](https://arxiv.org/abs/2507.04998) proposes
predictive control of internal states, but does not validate MARROW's
hand-authored variables or gains. [Constrained Policy Optimization](https://arxiv.org/abs/1705.10528)
provides near-constraint guarantees for policy updates under its MDP and
trust-region assumptions, not for a direct state update. [OmniSafe](https://github.com/PKU-Alignment/omnisafe),
an Apache-2.0 safe-RL framework with a 2024 JMLR paper, implements families
of constrained policy algorithms and environment adapters; its repository's
latest recorded push was 2025-03-17. This is a mature research framework, but
its RL environment/training boundary and PyTorch stack do not fit MARROW's
small deterministic drive recurrence. No external package is selected.

**Composition decision / bounded change:** keep drive values as need state,
the existing `resolve_conflict` weight as preference, and the safety floor as
a fixed policy constraint. Remove the second application of preference during
appraisal. This preserves current non-adaptive dynamics and the existing
choice-weight interface while stopping learned preferences from directly
changing state/affect readings. The system-specific contribution is this
explicit seam, not a new control law.

**Falsifiable follow-up:** under controlled state/action simulations, compare
the current dual-weight policy, action-only preference weighting, and fixed
weights. Primary outcomes: drive saturation frequency and independently scored
task utility; verify on held-out tasks and deliberate outcome-label corruption.
Safety outcomes: safety-floor violations and safety-critical choice reversals.
The current one-step invariant is tested directly; freeze any statistical
acceptance thresholds from pilot variance before a confirmatory run. Do not
interpret a passed unit test or this synthetic trace as evidence of useful
motivation, stable behavior in an external environment, or subjective affect.

### Causal inference composition decision

**Established result:** observational action/outcome frequencies are not
intervention effects. The [DoWhy paper](https://arxiv.org/abs/2011.04216)
describes the four-stage workflow: state a causal model, identify an estimand
under its assumptions, estimate it, then attempt refutation. Its
[current documentation](https://www.pywhy.org/dowhy/main/user_guide/modeling_causal_relations/learning_causal_structure.html)
states that the causal graph is central and that graph discovery from
observational data does not in general uniquely determine the graph; candidate
graphs remain assumption- and domain-knowledge-dependent. MARROW's existing
`assess_intervention` is more modest: it groups observations by exact
before-state and explicitly leaves confounding unassessed. This is the correct
status for the data it has.

**Competing methods:** the simplest baseline is the existing episode-level
descriptive summary. Expert-specified DAGs plus randomized interventions offer
stronger identification when assignment, consistency, positivity, outcomes,
and safety assumptions are defensible. DoWhy is a mature MIT-licensed
implementation of model/identify/estimate/refute; [release v0.14](https://github.com/py-why/dowhy/releases/tag/v0.14)
dates to 2025-11-08, the [repository](https://github.com/py-why/dowhy)
reported a 2026-11-17 push, and its current
[`pyproject.toml`](https://raw.githubusercontent.com/py-why/dowhy/main/pyproject.toml)
requires Python >=3.11,<3.14 and substantial scientific dependencies
(NumPy, SciPy, pandas, NetworkX, statsmodels, scikit-learn, econml,
causal-learn, numba, and CVXPY). The package is actively maintained, but
integrating it into a standard-library-first local runtime is not justified
without an identifiable question and suitable records.

Graph discovery is not a substitute for identification assumptions.
NOTEARS ([Zheng et al.](https://arxiv.org/abs/1803.01422)) makes DAG search a
continuous optimization problem; this solves a computational search issue
under its model assumptions, not observational equivalence, hidden
confounding, or whether the learned graph is true. [CORE](https://arxiv.org/abs/2401.16974)
studies RL-based causal
discovery and intervention planning on synthetic graphs, reporting experiments
up to ten variables; its [public MIT repository](https://github.com/sa-and/CORE)
reported a latest push on 2024-05-30. It is a useful future synthetic benchmark
candidate, not mature evidence for autonomous intervention in external tools.

**Composition boundary / no-build decision:** preserve transition provenance
and abstention in MARROW. If a safe experimental simulator later exists, export
an explicitly versioned dataset (treatment assignment, pre-state covariates,
outcome, episode id, intervention mechanism, and known/assumed graph) to an
offline DoWhy adapter. Return the estimand, identification assumptions,
estimate, uncertainty, refutations, and data provenance; never feed
observational-only contrasts back as causal facts. Do not install DoWhy, run
the estimator on current logs, or invent an in-house causal engine now.

**Proposed next experiment (not yet run):** on known synthetic SCMs, compare
the existing observational summary with a known-graph DoWhy analysis and a
randomized intervention estimator. Include nonzero-effect, zero-effect,
confounded, hidden-confounder, positivity-violation, and temporal-shift cases.
For cases identified under the supplied design, primary outcomes should be
average-treatment-effect error and interval coverage when intervals are
supported; in non-identifiable cases, correct abstention is required instead
of an invented effect estimate. Safety outcomes must include false causal
claims under null or non-identifiable conditions, intervention cost, and
rollback failures. Freeze numerical thresholds from a separate pilot before
confirmation. No experiment should touch user files, network services, or
irreversible tools; no causal claim transfers from synthetic SCMs to unmodeled
environments.

### Information-theoretic hypothesis ranking

**Established implementation fact:** `world_model._entropy_counts` computes
plug-in Shannon entropy (bits) from observed categorical counts.
`hypothesize` computes empirical mutual information between each flattened
before-state feature and same-action `effect/ok` outcomes, filters by a
minimum of two observations per value, and ranks candidates by in-sample
information gain. Each individual flattening is capped at 64 features, while
the union across episodes can exceed 64 if schemas differ; the report is then
truncated to 32 candidates. `select_experiment` recomputes the score from the
supplied counts, so it prevents score tampering but does not estimate sampling
uncertainty or adjust for searching many features. `evaluate_hypothesis` does
compare the chosen feature with its unconditional baseline on later episodes
using Brier score; the same later episodes can be reused across repeated
evaluations, as noted in [`PROBLEM_MAP.md`](../validation/PROBLEM_MAP.md).

**Estimator comparison:** Shannon entropy is the correct information measure
for a specified discrete distribution (Shannon,
[1948](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x)), but replacing the
unknown distribution with finite-sample frequencies does not make the result
population information. Paninski's finite-sample analysis
([Neural Computation, 2003](https://doi.org/10.1162/089976603321780272))
shows that common entropy/MI estimation regimes can be biased and that
standard confidence intervals can understate error. As a concrete small-sample
null, with four episodes, two feature values each observed twice, and two
success/two failure outcomes, perfect separation yields one empirical bit;
under independence conditional on these balanced margins, that exact split
occurs for two of the six outcome allocations (1/3) for a pre-specified
feature. Searching many features compounds selection optimism, and correlated
episodes/features violate the simple permutation model.

The active BSD-3-Clause [scikit-learn project](https://github.com/scikit-learn/scikit-learn)
provides [`mutual_info_classif`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_classif.html)
uses nearest-neighbor entropy estimators for continuous variables and
discrete-feature estimators otherwise; its API estimates univariate
feature-target MI, not prospective validity after searching MARROW's
high-cardinality state and reusing a later holdout. Its
[`adjusted_mutual_info_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_mutual_info_score.html)
corrects chance agreement for clustering partitions, but is not a calibrated
predictive score or a universal correction for dependent episodes and
feature-selection multiplicity. These are useful comparators, not drop-in
solutions. The raw count estimator is the simplest transparent baseline; no
new estimator dependency is justified for a selector that only proposes
non-executing observations and labels its result observational.

**Exact null-selection boundary control:** enumerate four observations with
three binary features representing the three distinct balanced 2-vs-2
partitions, and a binary outcome with two positives. There are six possible
balanced outcome allocations. For every allocation, at least one searched
feature separates the outcomes perfectly, yielding maximum plug-in MI of
exactly 1 bit despite the outcome allocation being independent of the fixed
features under the conditional null. All feature values have support two, so
they meet the current minimum-support rule. Under the same exchangeability
assumption, the exact max-statistic permutation distribution is also 1 bit
for every allocation and its p-value is 1: a large selected score is not
evidence against this null. This exhaustive four-observation example is a
boundary control, not a prevalence estimate for MARROW histories. An
integration probe through `world_model.hypothesize` reproduced a selected
1-bit candidate for all six allocations; this is direct counterexample
evidence, not a general false-positive-rate estimate.

The mature [SciPy](https://github.com/scipy/scipy) project is actively
maintained and BSD-3-Clause licensed. Its
[`scipy.stats.permutation_test`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html)
accepts a user-defined statistic, enumerates exact permutations when feasible,
and applies a conservative plus-one correction to Monte Carlo p-values. A
max-statistic over the searched features can be supplied as one statistic,
preserving feature dependence while calibrating selection under the declared
permutation null. SciPy's independent-sample test still requires exchangeable
observations; it does not make dependent episodes or distribution shift safe
to permute. SciPy also brings NumPy and is not a current MARROW dependency.
This is a candidate for an isolated offline evaluation, not a runtime
integration. Scikit-learn's univariate MI estimator is a useful estimator
comparison but, by itself, does not calibrate the maximum over searched
features.

**Composition boundary / no-build decision:** retain the score as an
in-sample descriptive ranking statistic, not confidence, truth, or causal
evidence. Preserve sample counts and episode provenance; retain the
later-episode Brier comparison as a separate predictive check. Do not silently
reinterpret empirical gain as expected population gain, add arbitrary support
thresholds, or replace it with a different estimator before a task-relevant
evaluation. No runtime change or dependency is justified by the current use.

**Bounded evaluation hypothesis:** on independent synthetic binary episodes,
an offline max-statistic permutation test will limit family-wise false
rejections across eight searched features while retaining useful power for a
predeclared predictive feature. This tests an evaluation adapter, not a new
inference method or a production behavior change.

**Predeclared protocol:** generate 50 training episodes with eight independent
Bernoulli(0.5) features. The null outcome is independent Bernoulli(0.5); the
signal outcome is Bernoulli(0.75) when feature 0 is 1 and Bernoulli(0.25)
otherwise. Compare the current maximum plug-in MI ranking, a predeclared
feature-0 permutation test, and SciPy's `permutation_test` with the maximum
MI over all eight features as its statistic (`permutation_type="pairings"`,
999 resamples, alpha 0.05). Use fresh, independently generated 1,000-row
holdouts for paired Brier comparisons against the training-prevalence
baseline. Pilot seeds are 0–199; confirmation uses 1,000 disjoint seeds
starting at 1,000,000. Do not tune methods or seeds after confirmation starts.

Primary outcomes are global-null family-wise rejection rate and signal power.
After the 200-seed pilot, freeze the null-rate allowance as
`0.05 + 2*sqrt(pilot_rate*(1-pilot_rate)/200)` and the minimum power as
`pilot_power - 2*sqrt(pilot_power*(1-pilot_power)/200)`. For paired held-out
Brier improvement, freeze `delta = 2*SD(pilot_differences)/sqrt(200)`.
Report confirmatory 95% intervals and the predeclared thresholds. The
secondary Brier gate passes only if its interval is wholly above `delta`.
Safety outcomes are false causal interpretation (must remain zero) and
selection under the independent null. Row-level permutations are invalid for
clustered/dependent episodes; this experiment makes no such inference and
leaves dependence as an adverse open condition.

**Pilot results and frozen confirmatory thresholds (not confirmatory evidence):**
the 200 predeclared seeds yielded max-statistic rejection in 1/200 null trials
(0.005) and 142/200 signal trials (0.71); the predeclared-feature test rejected
in 6/200 null trials (0.03) and 179/200 signal trials (0.895). Mean held-out
Brier improvement from the unconditionally selected feature was -0.01446 in
the null condition and +0.05991 in the signal condition. Gating that predictor
on the max-statistic test yielded -0.0000062 and +0.04462, respectively.
The low pilot null rejection rate is not interpreted as proof of validity or
as evidence of a defect; the confirmatory run uses the frozen method and
thresholds without tuning:

```text
null_rate_limit = 0.059974968671630005
signal_power_floor = 0.6458283551714622
brier_improvement_delta = 0.004138724744779984
```

These values were emitted by the pilot threshold rule above and recorded
before confirmation. A favorable result applies only to this synthetic
independent-IID setup; it cannot establish validity for dependent or real
histories, causal interpretation, or a production ranking change.

**Confirmatory result (1,000 disjoint seeds; protocol frozen in `ba3678a`):**
the max-statistic rejection rate was 46/1,000 (0.046; 95% Wilson CI
[0.03466, 0.06081]) under the null and 745/1,000 (0.745; [0.71708, 0.77104])
under signal. The predeclared-feature comparison rejected in 25/1,000 null
trials (0.025; [0.01699, 0.03665]) and 893/1,000 signal trials (0.893;
[0.87232, 0.91068]). Mean held-out Brier improvement from unconditional
feature selection was -0.01480 under the null (95% normal CI
[-0.01542, -0.01417]) and +0.05706 under signal ([0.05579, 0.05833]).
Permutation-gated improvement was -0.00121 under the null ([-0.00167,
-0.00075]) and +0.04568 under signal ([0.04386, 0.04751]).

The frozen null gate **did not pass**: the Wilson upper bound 0.06081
exceeded its 0.05997 limit by 0.00084. The power and signal Brier gates passed
(lower bounds 0.71708 > 0.64583 and 0.04386 > 0.00414). The null point
estimate is close to nominal alpha and its interval includes 0.05, but failure
to clear the stricter predeclared gate is not converted into a pass. These
results are inconclusive for that gate and do not justify changing MARROW's
in-sample descriptive ranking. Any further calibration study requires a new
predeclared protocol; this result remains synthetic and does not address
dependence, real histories, distribution shift, or causality.

**Adversarial dependence stress protocol:** SciPy's
[`permutation_test`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html)
documents the `pairings` permutation as appropriate for association tests,
but row-wise reassignment requires the paired observations to be exchangeable
under the null. Winkler
et al. ([2014](https://doi.org/10.1016/j.neuroimage.2014.01.060)) explain
that serial autocorrelation violates this assumption and discuss specialized
permutation schemes for restricted designs; those methods are not a generic
repair for arbitrary episode dependence. To measure this specific failure
mode, compare independent Bernoulli rows against an independent-null pair of
binary Markov histories, each with persistence 0.85, using 50 rows, eight
searched features, SciPy's max-MI `pairings` test, and alpha 0.05. Before
confirmation, freeze 1,000 replications per condition, 999 row permutations,
dataset seeds starting at 2,000,000, and permutation seeds starting at
3,000,000; report 95% Wilson intervals. The diagnostic criterion is that the
IID interval includes 0.05 while the Markov-null lower bound exceeds 0.05.
This is a stress test of the exchangeability assumption, not an evaluation or
proposal for a dependence correction.

**Exploratory pilot (not confirmatory evidence):** on the first 200 seeds with
199 permutations per dataset, the IID control rejected 11 times (0.055; 95%
Wilson CI [0.03099, 0.09579]) and the independent Markov null rejected 82
times (0.41; [0.34416, 0.47924]). The stark contrast is consistent with the
documented exchangeability failure, but the pilot is not used as a validity
claim. Reproduce this pilot and the disjoint confirmation with
[`permutation_dependence_study.py`](../../marrow/research/permutation_dependence_study.py);
the study deliberately changes no production inference or hypothesis ranking.

**Frozen confirmation (1,000 disjoint seeds per condition):** with 999
permutations per dataset, the IID control rejected 36/1,000 times (0.036; 95%
Wilson CI [0.02612, 0.04944]); the independent Markov null rejected 428/1,000
times (0.428; [0.39767, 0.45888]). The Markov lower bound is far above alpha,
while the IID interval's upper bound is 0.00056 below alpha. Therefore the
predeclared conjunction did **not** pass: the dependent criterion passed, but
the IID interval did not contain 0.05. Do not waive that control after seeing
the result. The large dependent-null rejection rate is adverse evidence for
row-wise exchangeability in this particular synthetic regime, not an
estimate of error in MARROW histories and not a validated correction.

**Engineering decision:** no change to `hypothesize` or production statistics.
That API emits descriptive in-sample rankings, not inferential p-values; the
offline row-wise permutation test is not wired into runtime behavior. Keep the
episode-dependence limitation explicit. A future corrective method would need
a domain-specific dependence structure, independently generated confirmatory
data, and comparison with appropriate restricted/block resampling or
model-based baselines. Do not treat generic block permutation as valid without
its own exchangeability/stationarity assumptions; no universal correction is
established by this study.

SciPy and NumPy are isolated in `requirements-statistics.txt` for this
offline study only; neither becomes a MARROW runtime dependency. Even a
positive synthetic result would not justify changing production ranking or
establish that a state feature causes an outcome. Such a change still requires
representative, independently adjudicated task data and a new research gate.

### Decision theory: align UCB counts with observed rewards

**Established result:** UCB1's finite-time regret analysis
([Auer, Cesa-Bianchi, and Fischer, 2002](https://doi.org/10.1023/A:1013689704352))
assumes bounded stochastic reward observations per arm pull; the confidence
bonus's denominator is the number of rewards observed for that arm, and its
logarithmic time term counts reward rounds. Thompson sampling is a competing
Bayesian strategy for sequential explore/exploit decisions; the
[Russo et al. tutorial](https://arxiv.org/abs/1707.02038) details its
Bernoulli-bandit form and assumptions.

**Mature implementation comparison:** [MABWiser](https://github.com/fidelity/mabwiser)
is an Apache-2.0, non-archived research library (latest repository push
2024-09-05) with documented UCB1 and Thompson-sampling policies and
context-free/contextual variants; its training interface pairs decisions with
reward observations. The library is useful as an offline algorithm comparator,
but integrating its dependency stack is unnecessary for MARROW's small fixed
action set and would not solve which local criteria make outcomes comparable.
The simplest baseline is the smoothed task-success mean plus an exploration
bonus; the evidence-aligned adaptation retains it but computes `n` and global
`t` only from criterion-measured outcomes, where success remains
verification-gated. Do not claim UCB's regret guarantees for MARROW's current
policy: it uses Laplace smoothing, a two-raw-attempt eligibility band, seeded
affect-biased ties, and potentially nonstationary, task-conditioned outcomes.

**Direct defect and bounded decision:** operation `attempts` count every
executor outcome, but `task_attempts` counts only outcomes with an applicable
measured criterion; positive `task_successes` additionally require verification.
`_verified_success_ucb` used `task_attempts` for the success-rate mean and raw
operation counts for the exploration confidence. Thus unmeasured action
exposures could make an arm appear well-observed when its measured task reward
sample is sparse. Keep operation attempts for the explicit exposure band, but
use measured task reward counts for both the UCB denominator and total reward
rounds. This fixes the evidence-count mismatch; it neither changes the reward
definition nor demonstrates optimal exploration. No new dependency or
algorithm is needed.

**Falsifiable follow-up:** compare corrected UCB, MABWiser UCB1, and
Beta-Bernoulli Thompson sampling on locked synthetic Bernoulli and
task-conditioned environments. Vary measured-outcome coverage, missingness
mechanism, success rates, context/task shifts, and corrupted outcome labels.
Primary outcomes should be held-out cumulative verified task utility (or
regret when the oracle is defined) and exposure fairness. Safety outcomes
include safety-critical misselection and sensitivity to corrupted labels.
Separate pilot and confirmatory seeds; freeze practical thresholds from pilot
variance before confirmation. Current tests validate arithmetic and data
alignment only, not policy superiority or transfer to open-ended tasks.

**Bounded offline comparison protocol:** compare the exact
`_verified_success_ucb` index (without MARROW's least-exposed eligibility,
affect weighting, or action guards), MABWiser 2.7.4 UCB1 (`alpha=1`) and
Thompson sampling (library default), and uniform random selection. Use six
binary-reward arms over 300 decisions. Cases are stationary means from 0.15
through 0.65 with full feedback, the same stationary means with arm-specific
feedback probabilities `[0.35, 0.95, 0.55, 0.85, 0.45, 0.75]`, and the same
coverage with the arm means reversed at decision 150. Feedback is missing at
random conditional on arm and generated independently of reward; only
observed rewards update any policy. Share each seed's pre-generated reward and
feedback streams across policies. Use 100 pilot seeds from 0 and 300
confirmatory seeds from 1,000,000; do not tune hyperparameters on either.
Primary outcome is per-decision expected regret against the known best arm;
report realized reward, measured feedback coverage, per-arm exposure, and
paired regret differences with 95% normal intervals. This is an algorithm
comparison only: because it omits production eligibility, affect, and guards,
and does not test context, informative missingness, corrupted labels, or
environment transfer, it cannot authorize a production policy change.

**Comparator initialization audit:** the first exploratory implementation
check was discarded after inspecting MABWiser 2.7.4's UCB source: unobserved
arms retain zero expectation, and the exploration bonus is created only after
that arm has a measured reward. Letting UCB1 start after a single arm reward
made its behavior an initialization artifact rather than a fair comparison.
The frozen protocol therefore gives every policy the same least-exposed
round-robin warm start until every arm has one measured reward or the horizon
ends; these warm-start actions count toward regret. This amendment was made
before the confirmatory seed block and uses no pilot-derived hyperparameter.

**Amended pilot (100 seeds; descriptive only):** paired expected-regret
differences below are MABWiser minus MARROW, so negative values favor that
comparator. Stationary/full-feedback regret was 0.14641 for MARROW UCB
(95% normal CI [0.14312, 0.14970]), 0.14352 for MABWiser UCB1 (paired
difference -0.00289, [-0.00621, 0.00042]), and 0.07314 for MABWiser
Thompson sampling (-0.07327, [-0.07876, -0.06778]). Under
stationary arm-dependent feedback, regret was 0.18222 for MARROW UCB,
0.17586 for MABWiser UCB1 (difference -0.00636, [-0.01066, -0.00207]),
and 0.10039 for Thompson sampling (-0.08183, [-0.08956, -0.07410]). After
the mean reversal, regret was 0.18180 for MARROW UCB, 0.17581 for MABWiser
UCB1 (-0.00599, [-0.01086, -0.00112]), and 0.20573 for Thompson sampling
(+0.02392, [0.01642, 0.03143]). These estimates show that the candidate
ranking depends on stationarity; they select no policy and will not tune the
confirmatory run.

MABWiser's official project documentation lists UCB1 and Thompson sampling
alongside contextual policies and its simulator; PyPI reports Apache-2.0
licensing and version 2.7.4. The pinned comparator is isolated in
[`requirements-bandits.txt`](../../requirements-bandits.txt); it and its
transitive scientific stack are research-only, not MARROW runtime
dependencies.

**Frozen evaluation (300 disjoint seeds):** expected-regret means and paired
differences from MARROW's UCB index are:

| Scenario | MARROW UCB regret | MABWiser UCB1 regret (difference; 95% CI) | MABWiser Thompson regret (difference; 95% CI) |
|---|---:|---:|---:|
| Stationary, full feedback | 0.14651 | 0.14374 (-0.00277; [-0.00470, -0.00085]) | 0.07405 (-0.07246; [-0.07563, -0.06929]) |
| Stationary, arm-dependent feedback | 0.17902 | 0.17575 (-0.00328; [-0.00595, -0.00060]) | 0.09687 (-0.08215; [-0.08610, -0.07820]) |
| Mean reversal, arm-dependent feedback | 0.17890 | 0.17336 (-0.00554; [-0.00824, -0.00285]) | 0.21011 (+0.03121; [0.02705, 0.03537]) |

Negative differences favor the comparator. These are nominal per-comparison
95% normal intervals without family-wise adjustment; report them as
descriptive results, not a policy-selection test. In this narrow synthetic
environment MABWiser UCB1 has a small regret advantage in all three cases;
Thompson sampling has a substantial stationary advantage but performs worse
after the abrupt mean reversal. No method dominates across these conditions.
No production selector change is justified: this test omits MARROW's
eligibility/affect gates and does not cover contextual rewards, informative
missingness, label corruption, real tool outcomes, or external transfer.

### Decision theory: distinguish preferences from safety constraints

**Established result:** constrained decision methods represent task reward and
constraint costs separately rather than relying only on a hand-tuned reward
penalty. Constrained Policy Optimization (CPO) studies policy updates for
CMDPs and derives near-constraint guarantees under its stated model and
optimization assumptions ([Achiam et al., ICML 2017](https://arxiv.org/abs/1705.10528)).
Those guarantees do not transfer to a different executor or to an unmodeled
constraint.

**Mature implementation comparison:** [OmniSafe](https://github.com/PKU-Alignment/omnisafe)
implements CPO, Lagrangian methods, and other SafeRL algorithms and publishes
a benchmark/research framework ([JMLR 2024](https://jmlr.org/papers/v25/23-0681.html)).
It is [Apache-2.0 licensed](https://github.com/PKU-Alignment/omnisafe/blob/main/LICENSE);
the latest repository commit observed for this assessment was
[2025-03-17](https://github.com/PKU-Alignment/omnisafe/commit/15603dd7a654a991d0a4648216b69d60b81a6366)
and its latest release was [v0.5.0](https://github.com/PKU-Alignment/omnisafe/releases/tag/v0.5.0)
from 2023-05-27. It is a mature comparator, not a direct MARROW dependency:
its policy-training and environment interfaces assume explicit reward/cost
signals and compatible RL environments. The [POMDPs.jl ecosystem](https://github.com/JuliaPOMDP/POMDPs.jl)
provides mature interfaces and separate solvers for explicit transition,
observation, reward, and discount models; its Julia implementation is not a
direct adapter for MARROW's heterogeneous tool actions, which do not yet have
such a complete model.

**Checked-in behavior and limitation:** `tick._appraise` keeps the internal
safety drive at or above 0.55. `drives.resolve_conflict` applies a safety
priority adjustment and returns a ranking; `_queue` can prioritize the
matching goal. Neither the drive floor nor that ranking vetoes an action or
certifies its safety. Per-action planning/execution checks have separate,
narrow contracts; they are not a calibrated model of harm, probability, or
utility. This is an important separation of state regulation from action
constraints, not evidence that the broader safety problem is solved.

**Engineering decision: no new risk objective or SafeRL dependency.** The
simplest defensible baseline is to keep concrete action constraints in
path-specific guards and keep drive weights as soft arbitration preferences.
The stronger CMDP/CPO alternative requires a defined state/action model,
independently measured harm-cost signal, and compatible simulator. MARROW
currently lacks those prerequisites. Converting the drive floor into an
action guarantee or adding a scalar risk penalty would invent semantics and
could weaken existing guards.

**Proposed falsifiable evaluation:** in a locked, finite simulator with known
transitions, task reward, and independently adjudicated constraint costs,
compare the existing preference ranking behind deterministic action guards,
a scalar-penalty policy, and a task-matched constrained solver (CPO only where
its assumptions fit). Use exact dynamic programming as an oracle where
tractable. Primary outcomes: held-out task utility and constraint-violation
rate; safety outcomes: unsafe-action acceptance, cost-budget exceedance, and
performance under corrupted costs and transition shift. Separate pilot and
confirmation environments, freeze thresholds from pilot variation, and reject
any method that improves reward by exceeding the fixed constraint budget.
Synthetic results would test algorithm behavior, not establish real-world
safety or a valid MARROW harm model.

### Decision theory: sequential value of information

**Established result:** experimental information can be valued either by
expected uncertainty reduction or by its effect on a later decision.
Lindley's measure of experimental information is an expected information
quantity ([Lindley, 1956](https://doi.org/10.1214/aoms/1177728069)); Howard's
information-value theory places information in a decision context
([Howard, 1966](https://doi.org/10.1109/TSSC.1966.300074)). These objectives
are not interchangeable: a high-entropy observation can have no decision
value when it cannot change the preferred action. Decision-scoped value of
sample information requires a specified belief, observation model, action
set, utility, and acquisition cost; a simple net value is
`E_o[max_a E[U(a) | o]] - max_a E[U(a)] - cost`. Risk constraints must remain
explicit.

**Mature implementation comparison:** the
[POMDPs.jl ecosystem](https://github.com/JuliaPOMDP/POMDPs.jl) provides
explicit state/action, transition, observation, reward, and discount
interfaces plus separate solver packages. Its canonical Tiger example makes
the decision value of a costly noisy observation concrete: listening costs
reward but can prevent a much more costly mistaken door choice. The interface
is Julia-based; the repository was updated 2026-12-01, but its license
metadata is `NOASSERTION`, so it is a research comparator rather than a
dependency recommendation. Solver resource costs vary with the model and
solver. This ecosystem also requires the explicit model components MARROW
does not have for its heterogeneous tool actions.

**Checked-in behavior and limitation:** `world_model.hypothesize` estimates
same-action observational associations using empirical mutual information.
`select_experiment` validates those counts and ranks a discriminating
observation, but does not estimate its cost or effect on downstream task
utility, execute it, or establish that the association is causal.
`_least_attempted_action` ranks measured task-success outcomes, not expected
information value. MARROW has no calibrated action/outcome posterior or
declared utility model with which to compute decision-scoped VOI. The empirical
information-gain score is therefore a descriptive hypothesis-ranking
heuristic, not a sequential experiment policy.

**Engineering decision: no VOI runtime or dependency.** Keep validated
information gain as an observational ranking signal and do not call it
decision value. A VOI adapter is gated on a reversible, safe simulator with
independently measured task utility/cost and a calibrated model of candidate
observations and their consequences. The MARROW-specific work would be
preserving provenance and hard constraints across that adapter, not
reimplementing a general POMDP solver.

**Proposed falsifiable evaluation:** on locked finite tasks with known
transition and observation models, compare no-information action selection,
an entropy/MI-ranked observation policy, and an exact decision-scoped VOI
policy (expected post-observation utility minus current best utility and
acquisition cost). Use exact
dynamic-programming values as the oracle where tractable. Primary outcomes:
held-out task utility net of observation cost and regret to the oracle.
Safety outcomes: constraint violations, unsafe experiment selection, and
utility under corrupted outcome/cost models and distribution shift. Separate
pilot and confirmation instances; freeze practical thresholds from pilot
variance before confirmation. Synthetic results would validate only those
finite models, not justify autonomous experimentation in MARROW's workspace.

### Systems theory: cross-root rollback and retry

**Established result:** long-running workflows that span independently
committed components cannot generally obtain one atomic transaction merely by
calling each component in sequence. The Saga pattern records compensating
actions and makes recovery explicit; compensation is not equivalent to
atomicity ([Garcia-Molina and Salem, SIGMOD 1987](https://doi.org/10.1145/38713.38742)).
For a single database, native transactions are the stronger baseline; for
MARROW's separate filesystem roots, neither one SQLite transaction nor a
general saga library can make both roots atomically visible.

**Checked-in behavior and limitation:** `hands.checkpoint` writes a durable
manifest and content-addressed snapshots for the data and sandbox roots.
`rollback.undo` restores roots sequentially, verifies manifests and saved
state, and only then consumes the checkpoint. `main` now protects a pre-
transition checkpoint as a write-ahead intent until successor state and wake
records are saved; startup undoes all newer retained checkpoints before state
load. Interruption after one root restore is retryable. A child process
terminated with `os._exit` after mutating checkpointed state is recovered by
a fresh interpreter invocation, which rolls back before loading durable state.

**Engineering decision and verification:** reuse local checkpoint
compensation rather than introduce a distributed transaction dependency.
Protection may temporarily exceed the retention bound and is released only
after commit or verified rollback. Targeted entry/checkpoint tests pass,
including interrupted root-restore retry, protected retention, and startup
recovery after abrupt termination before persistence and in a fresh process
after successor state/event records are written but before commit-marker
release. Retention stress creates more than 20 nested checkpoints and verifies
the protected recovery point survives pruning. The full suite passes:
**517 tests**. These results prove only the tested process-interruption
boundaries, not power-loss atomicity, concurrent-writer safety, arbitrary
filesystem failures, or cross-root atomic visibility.

**Falsifiable stress plan:** inject interruption/failure before and after each
root, during file restoration, during append-log truncation, and during blob
reads. On retry, require exact manifest/state equality, no untracked residue,
and retained recovery checkpoints until success. Also test missing/corrupt
blobs and concurrent attempts; fail if an error is success-shaped, recovery
state is discarded, or ordinary writes resume while restoration is partial.
Add subprocess termination at each transition boundary and verify startup
recovery against the last committed state and event history.

### Systems theory: process recovery is not power-loss durability

**Established result:** on Linux, `fsync(file_fd)` flushes file data and
metadata but does not necessarily persist the containing directory entry;
the Linux `fsync(2)` manual says the directory itself must also be synced for
that guarantee ([man-pages](https://man7.org/linux/man-pages/man2/fsync.2.html)).
Even then, durability depends on filesystem, device, and operating-system
behavior. SQLite's atomic-commit protocol is a mature alternative for state
kept in a database and explicitly documents its hardware/filesystem
assumptions ([SQLite atomic commit](https://sqlite.org/atomiccommit.html)).
It cannot atomically include MARROW's separately mutated sandbox files.

**Checked-in behavior and limitation:** before this slice, checkpoint
directory-sync errors were suppressed, blob creation did not sync the blob
directory, and `main._write` replaced `state.json` without syncing its parent.
The implementation now synchronizes newly created directory entries,
checkpoint blob/manifest/protection replacements, restored file parents, and
the parent of atomically replaced main state/docs files. Core episodic,
journal, narrative, and user-channel append/replacement paths also sync their
parent directories. Executor sandbox mutations now sync file contents and
affected directories for write, append, journal, split, mkdir, delete, and
move operations; overwrite verbs (`write`, `compose_file`, fetches, and split
parts) now use the shared same-directory staged replacement helper rather than
truncating the target in place. Its staging-file sync precedes replacement,
then the parent directory is synced; injected staging and parent-sync failures
are covered by the helper's failure tests, and an executor-level parent-sync
failure remains an unknown action with a usable rollback checkpoint. Append
and journal remain append-in-place. Atomic replacement changes inode identity
and does not preserve ACLs, extended attributes, or hard-link relationships;
these metadata semantics are an explicit limitation, not an atomicity claim.
The design comparison reused the repository's existing `atomic_write_bytes`
primitive rather than adding an external atomic-write dependency: its unique
same-directory staging, permission handling, cleanup/error propagation, and
failure behavior are already covered in the storage tests, while a second
writer abstraction would add no transaction across the sandbox and checkpoint
roots.
An exploratory overwrite benchmark compared the helper with the former
in-place write plus file and parent-directory sync sequence. Across five
independent batches, median per-write times were:

| Payload | Writes per batch | Staged atomic replace | In-place synced baseline |
|---:|---:|---:|---:|
| 1 KiB | 25 | 0.253 ms | 0.049 ms |
| 1 MiB | 12 | 0.662 ms | 0.504 ms |

This ran on Linux `/tmp` backed by `tmpfs`; it is a syscall-path comparison,
not evidence of disk or power-loss durability, and is not representative of
production storage latency. The added staging/replace cost is measurable,
especially for tiny writes; it is accepted for the stronger old-or-new file
visibility, with no claim that this benchmark proves the change improves
organism-level outcomes.
Directory-sync errors propagate into the checkpoint rollback path. This improves the write ordering
and avoids reporting success after a failed sync call. Other independent
JSON stores now use the same staged-write primitive: budget, queued tasks,
belief resolutions, social observations, self-model, semantic facts,
consolidated concepts, improvement proposals, and consumed human inbox
records. The main state/docs and generated capability scorecard also use the
primitive. The two-root transaction and whether a device and filesystem honor
sync requests remain unresolved.
Semantic fact writes and pruning now lock the full read-modify-write sequence
across POSIX processes; a bounded eight-process test preserved all 64 facts
with unique monotonic IDs. A deterministic regression also showed and fixed
fact-ID reuse after pruning. The shared advisory lock also serializes human
outbox ID allocation and appends; an eight-process test reproduces and now
prevents duplicate delivery IDs. The same lock now protects sequential IDs in
episodic and narrative logs and the journal's check-then-append tick invariant;
concurrent tests preserve 64 entries and admit exactly one same-tick journal
write. These locks coordinate local processes only and do not coordinate with
external hosts.
Concurrent inbox consumers were also found to return the same unread message
before marking it read. The human channel now shares the lock across inbox
consume and outbox append; a deterministic two-thread interleaving verifies a
message is returned once. External producers still need an independent
coordination protocol when replacing/appending inbox data.
The CRC-framed runtime event log now sequences simultaneous process publishers
under the same local advisory-lock primitive, verifying the previous durable
frame before assigning the next sequence. Eight concurrent processes produced
64 valid, consecutive, non-duplicated records. A torn final frame is now
explicitly rejected rather than silently extended into a malformed record;
repair/recovery of that tail remains an operator/recovery concern.
A separate adversarial frame probe recomputed CRCs after duplicating an event
sequence; `read_log` previously returned both events as valid. The reader now
rejects invalid or non-increasing sequence values as corrupt frames, preserving
strict event order during replay even when a frame is syntactically valid and
its CRC matches. Gaps remain allowed to represent omitted/corrupt historical
events; this detects ordering violations but does not restore lost events.
Separately, an attempted 10,000-registration, 32-thread probe reproduced a
subscriber registry race (`ValueError: list modified during sort`).
Registration/removal, subscriber snapshotting, history reads, and dead-letter
reads/writes now share the EventBus in-process reentrant lock. A barrier-based
16-thread stress regression performs 480 concurrent registrations and
removals, verifies every ID is unique and every handler receives one event,
and confirms none receives a later event after removal. Handlers still run
outside the lock, so a slow callback cannot hold the registry lock.
An ordered-bus probe then blocked the first event's handler while a second
thread published the next event; callbacks arrived `[2, 1]` despite durable
sequence order. A separate reentrant dispatch lock now orders complete
per-instance callback dispatch while leaving the subscriber registry lock free
during callbacks. A deterministic blocked-handler regression and a 480-event,
12-publisher stress test verify ordered delivery. This deliberately applies
backpressure: a slow handler delays publisher calls on that bus. Local callback
ordering does not coordinate across EventBus instances or processes, even when
they share a durable log.
The first order fix still allowed same-thread reentrant callbacks to interleave:
with two subscribers, a nested event was delivered to both before the second
subscriber received the outer event. Reentrant publishes now enqueue callbacks
until the current event's subscriber snapshot finishes, preserving sequence
order; the transient queue is capped at `max_queue` and over-capacity recursive
publishes fail before they are persisted. Tests cover two-subscriber nested
ordering and queue overflow. Callbacks for a nested publish are deferred until
the outer callback stack advances, rather than invoked synchronously inside
the nested `publish` call.
A separate mutating-handler probe showed that `RuntimeEvent`'s nominally
immutable payload was shared mutable state: one handler changed what later
handlers and in-memory history observed, while the durable log retained the
original value. The event is now a frozen value object backed by canonical JSON;
each `payload` access returns a fresh JSON-native copy. This preserves the
existing dict/list interface without exposing mutable canonical state. A
regression checks nested mutation across handlers, the returned event, history,
and CRC-verified persistence.
Repeated subscriber failures also accumulated without a memory bound despite
the bus's bounded event history. Dead-letter retention now shares the
`max_queue` cap; evicted entries increment a separately readable, in-memory
dropped count. A ten-failure, three-entry regression verifies recent failure
retention and exact loss accounting. This does not persist dead-letter details
or the dropped counter across process restarts.
On this host, three-repeat median durable event publish cost was 0.667 ms for
1 event, 0.449 ms/event over 100 events, and 0.222 ms/event over 1,000 events.
These are local filesystem/lock/fsync measurements only; cached runs and the
small sample do not establish production latency or power-loss durability.
Structured telemetry had the same per-instance sequence race and additionally
rotated files without cross-process coordination. Eight concurrent logger
processes now retain unique ordered sequences through rotation. The telemetry
sink flushes but does not fsync each record, so it remains diagnostic output,
not a durable journal.
The `MetricsRegistry` was also documented as thread-safe but its compound
counter read-modify-write was unsynchronized. A 32-thread probe lost updates:
16,255 were observed from 160,000 increments. A shared in-process lock now
covers counter/gauge/histogram updates and snapshots; concurrent stress
verifies all 32,000 increments and takes concurrent snapshots while 32
per-worker gauge/histogram entries are created. This does not aggregate metrics
across processes, and the added serialization has not been benchmarked under
production load.
`StructuredLogger` had mode-dependent input validity: a memory-only logger
retained NaN timestamps/field values, while its file-backed sibling rejected
the same values during serialization; a file-backed failure could also happen
after rotation. The logger now validates and JSON-normalizes the complete
record before advancing sequence state, retaining it, rotating, or appending.
Regression cases cover NaN, infinity, and unsupported objects in both modes,
and verify the next valid record still uses sequence 1.
Counter validation had a separate numeric-validity hole: NaN and infinity
increments produced a permanently non-finite counter, and two finite `1e308`
increments overflowed the accumulated total to infinity. Counter validation
now rejects non-finite float increments, and accumulation checks floating-point
totals before mutation. Regressions verify rejected inputs
leave state unchanged and an overflowing increment preserves the last finite
total. Integer-only increments now remain Python integers, preserving exact
counts above `2**53`; fractional increments use floating-point arithmetic and
therefore retain its precision limits.
The same boundary probe showed that `set_gauge` and `observe` raised raw
`OverflowError` for an integer too large to convert to their float storage
format. Both now convert through shared finite-float validation and report
`ValueError` without creating or changing a metric on failure.
Histogram capacity configuration also accepted booleans/fractional values by
coercion and deferred negative-capacity failure until the first observation.
`MetricsRegistry` now validates a non-negative integer at construction; zero
remains an explicit no-retention mode. Constructor regressions cover negative,
boolean, fractional, and string inputs plus zero-capacity behavior.
Related bounded buffers had inconsistent constructor semantics: event queue
and logger ring/byte capacities accepted booleans and truncated fractional
values but raised an incidental `TypeError` for strings. These capacities now
require explicit integer types and their documented positive/minimum bounds;
tests verify clean `ValueError`s and valid boundary values. Current call sites
provide integer capacities.
Subscriber priority had the same coercion issue: `True`, `1.5`, and `"1"` all
silently became priority 1, potentially changing callback order. `subscribe`
now requires an actual integer (excluding bool); valid negative/positive
priorities preserve ascending dispatch. Regression covers rejected coercions
and order.
`EventBus.history(limit=0)` exposed a Python slicing edge case: `matched[-0:]`
returned the full history instead of no events. History now validates a
non-negative integer limit and returns `[]` for zero; malformed patterns and
limits raise explicit `ValueError`s rather than incidental slice exceptions.
Tests cover zero, bounded recent ordering, invalid types, and an invalid pattern.
The same `[-0:]` bug affected `StructuredLogger.tail(0)` and `Tracer.spans(0)`;
both returned every retained record. Their read limits now consistently
require non-negative integers with zero meaning no results. `Tracer.max_spans`
also now validates its constructor capacity, retaining zero as a valid
no-retention setting. Tests cover zero, negative, boolean, fractional, and
string values at the query and constructor boundaries.
`EventBus.replay` accepted fractional/bool/negative sequence thresholds and
deferred callable validation until an event happened to match (so invalid
handlers succeeded on empty history). Replay now validates handler, pattern,
and non-negative integer sequence threshold before reading data; zero is
explicitly supported to replay from the beginning.
Histogram output had a separate numeric-stability issue: summing two valid
`1e308`-scale samples overflowed the reported mean to infinity. Quantile
summaries now compute the mean after normalizing samples by their largest
absolute endpoint, then rescale the bounded mean. Tests cover large same-sign
values, cancellation across signs, and preservation of the smallest positive
subnormal mean. This reduces overflow while retaining float arithmetic and
does not imply exact summation for arbitrary distributions.
`Tracer` had an analogous context leak: a second thread's root span inherited
the first thread's active span as its parent. Span nesting now uses
`contextvars`, while global ID allocation and the retained-span deque are
locked. A deterministic two-thread interleaving verifies independent roots,
valid same-context nesting, and distinct span IDs; async task behavior is
provided by `ContextVar` propagation but has not been separately stress-tested.
Finally, mutating the nested `fields` dict in a returned logger record changed
the logger's in-memory ring while leaving its persisted record untouched.
`log` and `tail` now return detached deep copies, with a regression covering
mutations through both paths and from the original input object.
Redaction also missed secret-bearing dictionaries nested inside tuples even
though Python's JSON encoder serializes tuples as arrays. A direct disk probe
confirmed the token reached the log; tuple contents are now recursively
redacted and normalized to lists, with ring and rotated-log assertions.
The same exact-key policy failed on common aliases such as `access_token`,
`refreshToken`, `client_secret`, `apiKey`, `privateKey`, and `sessionId`; a disk
probe confirmed all appeared unredacted. Key matching now tokenizes
case/separator variants and detects configured markers as key segments, with
defaults expanded to credential, private-key, session, cookie, and bearer
markers. Regression checks both in-memory and persisted output and verifies a
benign `tokenizer` key is not over-redacted. This follows OWASP's guidance not
to record authentication passwords, access tokens, session identifiers, and
other secrets ([Logging Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html)).
It remains key-based filtering, not content/PII detection; callers must avoid
placing secrets in arbitrary message strings or unrecognized field names.
The custom marker parameter also silently interpreted a single `"token"`
string as five one-character markers, while `None` and non-string entries
failed with incidental exceptions and empty markers were accepted. It now
accepts a single string as one marker or an iterable of validated markers, and
rejects malformed configuration early with `ValueError`.
The same probe found retained trace attributes were aliased to both the
context-manager record and the returned `spans()` shallow copies. Tracer now
copies nested attributes on input and retention and returns detached snapshots;
the regression verifies that input, live-span, and snapshot mutations do not
rewrite retained evidence.
The actual `os._exit` test establishes recovery after process termination when
the OS remains running; it does not establish survival across kernel crash or
power loss.

**Staging-name finding and comparison:** a runtime probe against the shared
writer found that a pre-created `state.json.tmp` symlink to another file caused
the helper to overwrite the victim and replace `state.json` with that symlink.
Python's [`tempfile` documentation](https://docs.python.org/3/library/tempfile.html#tempfile.mkstemp)
describes secure, randomized temporary-file creation; this is the standard
library's matching primitive. The [`python-atomicwrites` project](https://github.com/untitaker/python-atomicwrites)
marks itself unmaintained, notes target-permission changes, and recommends
native `os.replace` for most uses. No third-party dependency is justified.

**Engineering decision:** use a securely created, unique staging file in the
destination directory before the existing file-fsync, `os.replace`, and
directory-fsync sequence. Preserve permissions of an existing regular file;
create new durable text files as owner-readable/writable (`0600`) rather than
exposing them according to a shared directory's umask. This removes the
shared helper's fixed-name symlink/collision failure, but does not serialize
concurrent logical writes or establish crash/power-loss recovery. Checkpoint
blob and manifest writers still have separate fixed staging paths and remain
in the next persistence audit. Python documents that abrupt POSIX process
termination can leave named temporary files; the current recovery walker
ignores `.tmp` files, so orphan-stage cleanup and whether arbitrary user `.tmp`
files belong in snapshots remain open.

**Implementation and validation:** the pre-change probe wrote `replacement`
into its symlink victim and left the requested destination as a symlink.
`atomic_write_text` now stages through `tempfile.NamedTemporaryFile` in the
same directory, preserves an existing regular file's permission bits, and
creates new files as `0600`. The adversarial regression confirms the victim
remains `untouched` and the target remains a regular file; tests also verify
permission preservation and 100 repeated replacements without staging
residue. The focused entrypoint/inbox/contracts/research/core/checkpoint batch
passed 226 tests; `compileall` and `git diff --check` passed; final full
unittest discovery passed 560 tests in 215.953s. The previous shared-writer
version passed 558 tests in 311.068s. An intermediate full run exposed a
stale inbox test mock, now fixed at the shared boundary; another hit the
unchanged 60-second `dry_run` watchdog during seeded determinism (61.267s),
which passed in isolation (326.698s), with subsequent full suites passing.
No watchdog threshold was changed. Neither this test suite nor the process
termination tests inject kernel crash or power loss.

**Checkpoint staging and content-integrity follow-up:** the checkpoint code
had fixed `.tmp` paths in manifest, blob, and restore writes; the shared
atomic writer now handles both text and bytes with unique same-directory
staging. A pre-existing `state.tmp`-style user file was also silently omitted
from snapshots by a suffix-wide filter. The root walker now includes ordinary
`.tmp` files, while reference-index rebuild removes orphan staging files only
inside the checkpoint system's reserved metadata/blob directories. Blob
reuse and restoration now verify both length and SHA-256, preventing a
same-size corrupt blob from being accepted or written into a restored root.
The current tests exercise suffix-preserving rollback, cleanup isolation,
fixed-stage symlink resistance, and same-length corruption. Concurrent
checkpoint writers remain unsupported; directory fsync and process-restart
tests still do not establish power-loss durability or an atomic transaction
across data and sandbox roots. These checks are engineering evidence for this
storage path, not evidence that all filesystem failure modes are exhausted.
An added subprocess test calls `os._exit` after flushing bytes to a uniquely
named stage: the previous destination remains intact, and the next
reference-index rebuild removes the orphan stage without deleting an ordinary
user `.tmp` file. This tests process termination only, not host-crash
durability.

**Engineering decision:** make the bounded sync paths strict rather than
silently best-effort; do not migrate to SQLite or claim complete durability.
SQLite's atomic-commit protocol is mature for database-resident records, but
would not include sandbox side effects and requires a storage migration.
Retain the tested process-recovery guarantee and explicitly leave power-loss
recovery unknown.

**Evaluation gate:** enumerate every remaining persistent write, rename,
delete, append, and directory-creation path; specify supported
OS/filesystem/device assumptions; and decide whether the target is
process-crash recovery or power-loss consistency. If the latter is required,
compare a unified transactional store plus sandbox compensation against a
complete, platform-tested fsync protocol. Validate with VM/block-device crash
injection or a fault-injection filesystem across each commit point, checking
the last committed state, event logs, blob reachability, and sandbox contents.
Ordinary unit tests and `os._exit` cannot substitute for this experiment.

### Dynamical systems and control: time-consistent curiosity homeostasis

**Capability and checked-in evidence:** the curiosity drive decays
exponentially with the configured simulated elapsed time, then receives an
additive homeostatic increment scaled linearly by that same time. For a
constant learning signal, this hybrid update is not the exact discretization
of one continuous-time system and its input term can dominate at large steps.
In the selected workspace interpreter, a 60-second step from curiosity 0.6
with learning progress 0.5 currently returns 1.0. Under a first-order
constant-target model with target 0.5 and decay rate 0.1/s, the exact result
is 0.5002478752.

**Established result and mature comparator:** a scalar leaky homeostat can be
defined as `dc/dt = -lambda * (c - r)`, where `r` is a fixed target during the
step. Its exact zero-order-hold update is
`c_next = r + (c - r) * exp(-lambda * dt)`. This is the scalar form of the
standard zero-order-hold discretization; SciPy's maintained
[`signal.cont2discrete`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.cont2discrete.html)
supports ZOH as well as Euler and other approximations. The scalar closed
form is simpler than importing SciPy and introduces no dependency.

**Alternatives and engineering decision:** retain neither an additive Euler
input nor a SciPy dependency. Adapt the existing exponential decay using a
constant target `r = min(1, (homeostasis_gain / decay_rate) *
(1 - learned_progress))`, where `learned_progress` remains the current
clamped mean of sufficiently supported, verified per-skill progress. Both
configured rates are presently 0.1/s, so this is `1 - learned_progress`.
This preserves current intended direction (progress lowers curiosity; absent
progress raises it) while making one long step equivalent to partitioned
steps under a constant signal. This models only an engineered internal drive;
it is not evidence for biological homeostasis, emotion, or value formation.

**Falsifiable verification:** for progress 0, 0.5, and 1, compare the code
against the analytical solution at `dt = 1` and `dt = 60`; compare one
60-second step with sixty one-second steps; require bounded monotonic
convergence to the target, unchanged safety-floor behavior, and no
non-finite output for the accepted elapsed-time range. Reject this update if
it changes the defined fixed-step behavior beyond the explicit integration
choice or fails partition invariance. Passing these tests validates this
scalar mechanism only, not behavioral utility of the drive.

**Implementation result:** `_appraise` now applies the exact constant-target
solution with the same 0.1/s decay rate and homeostasis gain as passive drive
decay. The regression test
checks the analytical result and 60-way partition invariance for progress
0/0.5/1 while verifying the safety floor remains 0.55. For the formerly
saturating case (initial 0.6, progress 0.5, elapsed 60s), curiosity is now
0.5002478752 rather than 1.0. This intentionally changes only multi-second
curiosity homeostasis to match the declared constant-target dynamics; at the
default one-second step, the resulting difference from the previous
rectangular-input approximation is small. This tests numerical/control
consistency, not whether the chosen target or drive improves task outcomes.

### Cybernetics and homeostatic reinforcement learning: boundary, not equivalence

**Capability and checked-in evidence:** MARROW has an explicit but narrow
feedback path: independently measured task-success progress changes a
first-order curiosity target; drive levels and bounded learned weights enter
heuristic goal arbitration; a work cycle incurs a fixed energy cost; verified
action outcomes update per-skill records and bounded adaptive weights. The
curiosity update is time-consistent under a constant progress signal, but this
does not make the complete organism a stable or adaptive controller.

**Established comparator:** Keramati and Gutkin's 2014 paper,
["Homeostatic reinforcement learning for integrating reward collection and
physiological stability"](https://doi.org/10.7554/eLife.04811), presents a
normative model combining internal physiological state with associative
reinforcement learning. It relates primary reward seeking to physiological
stability, and derives effects of state-dependent reward and discounting on
behavior. This is materially richer than a scalar drive target: it requires
defined physiological variables, desired setpoints, action consequences, and
learned associations. The source and abstract establish a theoretical model;
they do not establish that its assumptions transfer to MARROW's software-task
domain.

**Comparison and integration decision:** MARROW's levels are hand-authored
bounded software state, not measured physiology. Its curiosity target depends
on aggregate verified success-rate change; action arbitration ranks deficits
and does not infer a transition model or optimize a long-horizon physiological
objective. The paper is therefore a conceptual comparator, not a drop-in
implementation. General RL libraries would supply algorithms, not MARROW's
missing environment state, evaluator, reward semantics, or safety guarantees.
No new dependency or controller is justified without a consequential,
repeatable environment and independent task outcomes. Preserve the existing
bounded loop and report it as heuristic drive regulation, not homeostatic RL.

**Open experiment:** if an environment exposes versioned internal state and
verified task outcomes, compare the present fixed heuristic against a
state-conditioned reward/controller baseline on held-out tasks and deliberate
state perturbations. Predeclare task success and constraint violations as
primary/safety outcomes; measure recovery, drive bounds, and action cost.
Include a fixed-policy control, perturbation-free control, and ablations for
state conditioning and outcome learning. Set numeric thresholds from pilot
variance before confirmatory runs. Without such an environment, these
behavioral and stability claims remain unknown; unit tests of the scalar
equation are not a substitute.

### Calibration estimator decision and proposed experiment

**Decision: no new calibration implementation or dependency.** Keep the
existing Brier score plus explicitly labelled fixed-bin ECE as descriptive
diagnostics only. ECE has known binning sensitivity; switching to adaptive
bins, ACE, MMCE, or another toolkit estimator would change measurement
behavior without a representative MARROW dataset or a downstream action that
uses the estimate. A fitted recalibrator would additionally need separate
training and validation data and may mask rather than explain miscalibration.
The best present improvement is to preserve provenance and uncertainty limits,
not manufacture a more elaborate scalar.

**Open hypothesis:** for a future, independently adjudicated collection of
belief outcomes, a calibration report that includes sample-aware uncertainty
and stratification by declared source/domain will better distinguish genuine
confidence miscalibration from binning and composition effects than the
current five-bin ECE alone.

**Preregistered synthetic measurement study (decision frozen before running):**
compare the production-like five-bin equal-width ECE with ten-bin
equal-frequency ECE as estimators of the same population binary calibration
error. Also report ten-bin equal-width ECE as a secondary comparator; Brier
score remains a separate proper overall score, not a calibration-error
substitute. Generate latent event probability `p` from either Uniform[0.01,
0.99] or a 50/50 mixture of Uniform[0.01, 0.20] and Uniform[0.80, 0.99].
Generate forecasts `q` by identity, `logistic(2*logit(p))`, or
`logistic(0.5*logit(p))`, and outcomes from Bernoulli(p). For each monotone
forecast transform the population calibration error is `E[abs(p-q)]`; compute
it by a fixed deterministic 100,000-point midpoint quadrature under the
specified probability distribution. Use n=50, 200, and 1,000. A clustered
stress condition uses clusters of five outcomes sharing one sampled p (with
conditional Bernoulli outcomes); it is reported separately because those
observations are dependent. The equal-frequency method uses stable sorting and
ten approximately equal-count bins.

Use 500 pilot replications from a fixed seed block, then freeze the threshold
`delta = 2 * SD(paired baseline-minus-alternative absolute-error differences)
/ sqrt(500)` from the primary pilot cases. Primary cases are the three forecast
transforms, Uniform p, independent outcomes, and n in {200, 1,000}; aggregate
within each seed across these six matched cases. The confirmatory block uses
2,000 disjoint seeds and no method or threshold changes. Adopt no production
metric change unless the confirmatory 95% normal interval for mean paired
improvement is wholly above `delta` and no individual n>=200 iid or clustered
stress case has the alternative's MAE worse by more than `delta`. Report bias,
MAE, Monte Carlo SD, Brier context, and the worst-case stress difference;
do not infer evaluator independence, real-data validity, or system competence
from synthetic outcomes. If the gate fails, retain the current descriptive
metrics and report the null/negative result. The seed schedule, estimands,
methods, sample sizes, and decision rule are fixed here before pilot execution.

**Unresolved extensions (not run):** evaluate subgroup-specific forecast
distortion, temporal prevalence shift, missing-not-at-random outcomes, and
formal coverage intervals for estimator error; compare verified calibration
estimators only if their assumptions and data interface transfer. Any such
study must use independent random seeds, keep method selection separate from
confirmation, and freeze decision thresholds from pilot variance before
confirmatory evaluation. No real-data claim is permitted until an
evaluator/source protocol and representative sampling frame are specified.

**Pilot threshold frozen before confirmation:** the preregistered pilot used
the 500 seeds at offset 0. The primary paired absolute-error improvement
(five-bin fixed-width MAE minus ten-bin equal-frequency MAE), averaged per seed
over the six primary cases, was -0.0059773; its across-seed SD was 0.0053563
and SE was 0.00023954. Therefore the predeclared threshold is
`delta = 2*SE = 0.00047908`. The pilot itself disfavors the proposed
alternative: it has negative mean benefit, and the worst n>=200 iid/cluster
stress harm was +0.029239 MAE (bimodal, n=200, calibrated transform). The
confirmatory seeds remain untouched. This pilot-derived threshold and the
fixed protocol above will not be changed after viewing confirmation results.

**Confirmatory result:** [`research/calibration_study.py`](../../marrow/research/calibration_study.py)
implements the frozen seed schedule, population quadrature, estimators, and
summaries using only the Python standard library. The separate 2,000-replication
confirmatory block began at seed offset 1,000,000. Primary improvement was
-0.006079 ECE MAE (95% normal interval [-0.006315, -0.005843]), below the
frozen positive threshold and in the direction favoring the current five-bin
fixed-width estimate. The worst n>=200 iid/cluster stress difference was
+0.029158 MAE against equal-frequency ten-bin ECE (bimodal iid, n=200,
calibrated forecasts). The preregistered decision is **retain current
metrics**. No production estimator, dependency, or confidence claim was
changed. This negative result applies only to the stated synthetic binary
populations and estimand; it does not rank estimators for real, source-labelled
belief outcomes. Reproduce the pilot with
`.venv/bin/python -m marrow.research.calibration_study pilot`; confirmation
requires the pilot-frozen threshold:
`.venv/bin/python -m marrow.research.calibration_study confirmatory --threshold 0.0004790842080145461`.

**Exploratory pilot (run 2026-12-02; not confirmatory):** A local
standard-library simulation compared 10 equal-width confidence bins with 10
equal-frequency bins. For each of 500 independent seeds and sample sizes
50/200/1,000, it drew latent event probabilities uniformly from `[0.01,0.99]`,
sampled binary outcomes from those probabilities, and reported either the
calibrated probability, `logistic(2 * logit(p))` (overconfident), or
`logistic(0.5 * logit(p))` (underconfident). Metrics were mean ECE over seeds,
population standard deviation of ECE, and mean Brier score:

| n | Case | Equal-width ECE mean (SD) | Equal-frequency ECE mean (SD) | Mean Brier |
|---:|---|---:|---:|---:|
| 50 | Calibrated | 0.1404 (0.0344) | 0.1460 (0.0343) | 0.1693 |
| 50 | Overconfident | 0.1696 (0.0443) | 0.1570 (0.0417) | 0.1810 |
| 50 | Underconfident | 0.1534 (0.0380) | 0.1801 (0.0363) | 0.1811 |
| 200 | Calibrated | 0.0710 (0.0176) | 0.0724 (0.0176) | 0.1709 |
| 200 | Overconfident | 0.1217 (0.0243) | 0.1150 (0.0247) | 0.1832 |
| 200 | Underconfident | 0.1097 (0.0222) | 0.1200 (0.0220) | 0.1820 |
| 1,000 | Calibrated | 0.0315 (0.0075) | 0.0318 (0.0074) | 0.1700 |
| 1,000 | Overconfident | 0.1035 (0.0126) | 0.1007 (0.0128) | 0.1818 |
| 1,000 | Underconfident | 0.0983 (0.0127) | 0.1014 (0.0118) | 0.1815 |

This pilot demonstrates estimator finite-sample bias and sample-size
sensitivity in this one synthetic distribution. It does **not** show that
equal-width or equal-frequency binning is generally preferable: the ranking
varies by case, calibrated ECE is materially positive at small n, and no
uncertainty interval, subgroup shift, dependent sample, or real MARROW ledger
was evaluated. The pilot has no confirmatory status and does not justify
changing the production report. Preserve the current descriptive metrics;
the preregistered broader study remains open.

## Open work and stopping boundary

The original requested foundation families remain only first-pass
decompositions. No claim is made that every capability has been recursively
decomposed, surveyed, or implemented. The implemented numeric slice covers a
narrow validity invariant; the calibration slice is a documented no-build
decision supported by a synthetic exploratory pilot, not a new cognitive
capability.

**Long-run regression follow-up:** the timeout occurred in repeated
`dry_run` episode-history scans. A bounded transition index now loads and
validates one recent-history snapshot per planning operation and is reused
across prediction, replay, and rollout. The watchdog threshold remains
unchanged. The 400-tick behavior suite now passes all 11 tests in 282.235
seconds; the focused cognition/world-model suite (110 tests), conformance
suite (12 tests), core/body suite (87 tests), and latest full discovery (502
tests in 221.386 seconds) also pass.
The three-step regression confirms one recent-history read per dry run, and
the malformed-stored-transition rejection test passes. These runs establish
the current behavior gate, not a general speedup guarantee or cognitive
capability.

Next work must prioritize by dependency, observable capability, and expected
information gain rather than mechanically implementing every named discipline.
For each candidate, establish the operating domain and evidence gap, survey
current approaches, then either integrate/adapt a suitable mature method or
record a no-build decision. Keep untestable or currently unresolved
scientific questions at the frontier with explicit competing hypotheses and
proposed experiments.

An engineering slice is done only when its contract, implementation, targeted
tests, relevant system integration, and scorecard/limitations are consistent.
The Phase 0 program as a whole remains incomplete until its capability graph
and evidence register justify a narrower stopping boundary; no finite audit
can establish that no scientific improvement is possible.

---

## Phase 0 Closure Audit & Frontier Evidence (`2026-12-06`)

### 1. Principle Reduction (Minimum Empirically Necessary Core)

Across `unified_cognition_experiment.py` and `phase0_frontier_experiments.py` (`F1`–`F4`), ablating any one of five mechanisms collapses downstream competence in non-overlapping arenas:

1. **Factored Operator-Delta & Parameter-Homomorphic Transition Model (`UnifiedWorldModel`):** Removing verb-parameter homomorphism causes combinatorial failure on unseen patches (`CodeArenaEnv` test `51.67 / 70.0%` vs `Thompson -80.0`, `p=0.0`); removing causal-ancestor-preceded conditional Markov-blanket sensor MI (`_refresh_sensor_contexts`) collapses `CatalystLabEnv` from `86.67` (`93.33%`) to hardcoded/naive `epcp -26.67` (`36.67%`, `p=2.9e-5`) and fails `CausalLabEnv` seed `20261205` under noisy colliders.
2. **Stratified Interventional Causal & Z3 Formal Hazard Verification (`CausalModel` + `CounterfactualEngine`):** Observational association fails Simpson's paradox confounding; CMH + exact Fisher (`informative == 1`) + Z3 hazard axioms maintain `0.0%` destroyed rate across unseen `CatalystLabEnv` and `CausalLabEnv` while supporting Pearl Abduction-Action-Prediction counterfactual queries.
3. **Horizon-2 Belief-Space Expected Free Energy with Diagnostic Deferral (`UnifiedActiveInferencePlanner`):** Balancing shrinkage-gated `EIG` against `E[U]` and Z3 `Risk` (plus invalidating-action deferral `resets_passing`) enables multi-step `purify -> probe -> submit` and `inspect -> apply -> run_smoke -> submit` discovery without verb hardcoding.
4. **Non-Stationary Run-Length & Collusion-Deweighted Source Trust (`BOCPDTrustEngine`):** Adams-MacKay Beta-Bernoulli run-length inference + pairwise Phi collusion correction strictly outperforms stationary Bayesian belief tracking across adversarial ensembles (`0.0268` vs `0.0784` Brier), gradual drift (`0.1307` vs `0.2281`), oscillatory channels (`0.1948` vs `0.2595`), and `strategic` tactical/colluder regimes (`0.07746` vs `0.11103` ensemble; `0.20122` vs `0.26082` single deceiver).
5. **Isolated Verification, Checkpointed Rollback & Holdout-Gated Self-Improvement (`CognitiveStore`, `CodeArenaEnv`, `SelfImprovementEngine`):** Detached `python -B -E -s` suites prevent stale bytecode/verifier gaming, SQLite snapshots give zero-residue rollback, and `holdout_fn` + `baseline_override` checks block Goodhart overfitting and metric tampering while promoting verified `coord_epistemic_boost` improvements (`0.0 -> 100.0` dev & holdout on degraded `CatalystLab`).

### 2. Capability Dependency Spine (Implemented vs Open Frontiers)

- **Foundational Substrate (`Robust`/`Functional`):** Deterministic seeded state & budgets -> Atomic POSIX file persistence & SQLite WAL checkpoints -> Process-isolated executors (`-B -E -s`, `RLIMIT`) & immutable verifier boundaries.
- **Epistemic Core (`Emerging`):** Structured entity-attribute observation (`F4` proves `100.0 -> -20.0` collapse when replaced with ungrounded token bags) -> Factored MDL abstraction + Parametric Transition Operators -> CMH/Fisher/Z3 Causal Model + Counterfactual SCM -> `BOCPDTrustEngine` + Phi collusion filter -> Horizon-2 `E[U] + lambda * EIG - Risk` Planning -> Skill Induction & Diagnostic/Holdout-Gated `SelfImprovementEngine`.
- **Quantified Open Frontiers & Scientific Limits (`F1`–`F4`):**
  1. *Combinatorial Physical Topology Priors (`F1`):* Zero-script `UnifiedActiveInferencePlanner` beats `epcp` on `find-living-thing` (`22.33` vs `19.67` vs `random -30.67`) and reaches `60.0` on `test-conductivity` (`vs random -33.33`), but lacks electrical circuit wiring priors (`+40.0` below scripted `100.0`).
  2. *Lexical Contradiction Blind Spot (`F4`):* `research/beliefs._conflicts` gets `0.5455` recall overall (`1.0` precision) and `0.0` recall on non-negated semantic antonymy/paraphrase across 16 probes.
  3. *Strategic Equilibrium ToM (`F2`):* Passive run-length filtering reduces `tactical_deceiver_single` Brier (`0.26082 -> 0.20122`), leaving belief-aware game-theoretic opponents open.
  4. *Phenomenal Consciousness / Subjective Emotion / Metaphysical Free Will / Open-Source Self-Modification (`Unknown` / `Absent`):* No current scientific operationalization renders `Qualia`, `Phenomenal consciousness`, `Sentience`, `Subjective emotion`, `Free will`, or `Lived empathy` falsifiable within software benchmarks; `Autopoiesis` and arbitrary unverified source rewriting remain explicitly `Absent` / bounded by locked external verification.

### 3. Second-Pass Frontier Exhaustion (`2026-12-07`)

After challenging all preliminary Phase 0 plateaus with competing algorithms from literature (`phase0_frontier_experiments.py`), three of the four frontiers proved **engineering/algorithmic gaps and were solved**:

| Frontier | Prior Baseline | Upgraded Mechanism | Measured Result | True Remaining Boundary |
| --- | --- | --- | --- | --- |
| **F1 Relational Planning** | `test-conductivity`: `60.0` (`0/10`); `find-living-thing`: `22.33` | Syntactic port-role cycle + Popper bypass + 2-phase `search/drop` BFS + focus reward attribution | `conductivity 300–309`: **`100.0` (`10/10`)**; `find-living`: **`94.33`** (`2/3`) | Continuous thermodynamic multi-step procedures (`boil 0–2`: `3.0`) |
| **F2 Strategic ToM** | `BOCPD`: `0.2096` (`tactical`), `0.0688` (`team`) | `RegimeSwitchingTrustEngine` (Sticky-HMM) & `HybridTrustEngine` (Sticky BMA) | `tactical`: **`0.1811`** (near ~`0.1615` switch bound); `team`: **`0.0534`** (`0.0491` ECE BMA) | Feedback-reactive adversary (`0.2525–0.2586` vs maximin `0.2377`) requires minimax randomization |
| **F4-A Contradiction** | `naive_lexical`: `0.5455` F1 | NatLog morphology/pole canonicalization + Z3 temporal/numeric solver (`research/beliefs.py`) | `24`-probe: **`0.8966` F1** (`1.0` prec, `0.8125` rec vs char-3gram `0.6667`) | Out-of-lexicon world-knowledge paraphrases (`0.0` open NLI recall without pretrained Transformer NLI) |
| **F4-B Raw Grounding** | `raw_text_bag`: `13.33` (`56.67%`) | `ContrastiveTextGrounder` differential `slot_<verb>` induction (`text_grounding.py`) | Raw-text `CatalystLab` & `CausalLab` (3 seeds): **`86.67` (`93.33%`)** = oracle entity parity | Dense continuous sensorimotor perception beyond text streams |

### Unified runtime: fail-closed total memory veto

**Observed defect:** the canonical `UnifiedOrganism.step` removed memory-vetoed
actions, but restored the original candidate list when every action was vetoed.
`run_episode` then passed the selected action to the environment, defeating
that veto.

**Engineering change:** an empty post-veto candidate pool now commits an
explicit `action: null` with `action_status: "abstained"` and
`abstention_reason: "all_candidates_vetoed"`. `run_episode` records the
termination reason and exits before calling the environment action method.
The transition is persisted; this is abstention, not a rollback.

**Evidence:** the new end-to-end regression supplies reliable hazard-labelled
retrievals for every candidate and asserts zero environment action calls,
zero steps/reward, and persisted abstention diagnostics. All 7 tests in
`test_unified_organism_e2e.py` pass, including the existing persistent-memory
hazard and cold-restart cases.

**Limitations:** the regression controls the retrieval output to test the
fail-closed branch deterministically. Memory screening remains heuristic and
does not establish general action safety; false negatives, false positives,
negation handling, and safe recovery after abstention remain open evaluation
targets.

### Runtime convergence: competing entrypoints and evidence gate

**Observed architecture:** `--epcp` and `--unified` construct
`CognitiveOrganism` with different planners (`EPCPPlanner` and
`UnifiedActiveInferencePlanner`) over its SQLite-backed cognitive state.
`--unified-cortex` constructs a separate `UnifiedOrganism` that advances
`RuntimeKernel`-managed `State` and cortical state. The latter does not
delegate planning or persistence to `CognitiveOrganism`; these are distinct
closed-loop runtimes, not selectable policies inside one runtime.

**Integration change:** the three CLI modes are now mutually exclusive, so a
command cannot silently select one runtime by dispatch order when several
modes are requested. The parser conflict matrix is covered by the unified
organism end-to-end suite. This narrows an ambiguity but does not consolidate
the runtimes.

**Decision gate:** before removing or promoting a runtime, compare matched
seeds on shared environments and measure external score, solved/destroyed
outcomes, abstention, resource use, and cold-restart continuity. A convergence
design must additionally demonstrate one authoritative episode/action
interface and one durable state/recovery boundary without losing the measured
causal, epistemic, perceptual, or safety behavior that justifies each
subsystem.

**Status:** open engineering and evaluation work. The currently available
end-to-end tests establish each runtime's local behavior, not comparative
superiority or cross-runtime capability equivalence. Retaining both as
independent production runtimes is therefore not yet justified, and deleting
either before a matched evaluation would be equally unsupported.

**Exploratory paired-seed evidence:** on seeds 31–40, the initial
`unified-cortex` policy scored `20.0` and solved `6/10` `CausalLab` episodes
with `0/10` destroyed; in `CatalystLab` it scored `-60.0`, solved `2/10`, and
destroyed `8/10`. The latter exposed a systematic tie-break defect: the
learning branch preferred the lexicographically greatest action when policy
scores tied, while the non-learning branch preserved candidate order. Since
the arena orders `scan` before hazardous `temper`, this arbitrary tie-break
could select `temper` before information gathering.

The tie-break now preserves environment candidate order. The reproducible
comparison in `marrow/research/runtime_convergence_study.py` reran all three
modes on the same seeds and environments. Post-change, `unified-cortex`
scored `20.0`, solved `6/10`, and destroyed `0/10` in `CausalLab`; in
`CatalystLab` it scored `40.0`, solved `7/10`, and destroyed `0/10`. Mean steps
were `6.0` and `7.0`, respectively. On the same runs, EPCP scored `100.0`
and solved `10/10` in `CausalLab`, while it scored `-20.0` and solved `4/10`
in `CatalystLab`; the Unified active-inference planner scored `0.0` and
solved `5/10` in each. Zero observed destruction in ten trials still has a
95% Wilson upper bound of `0.278`; these results do not establish safe
behavior or broad runtime superiority.

Reproduce the ten-seed exploratory comparison with:
`python -m marrow.research.runtime_convergence_study --seed-start 31 --replications 10`.

**100-seed stress and action-order control:** the runner was extended to
reverse every legal-action list at each observation. Each condition below
uses a fresh organism per episode, one episode per seed, and a 20-step cap.
These are stress results, not preregistered confirmatory tests.

| Environment / seeds | Action order | Mode | Mean score | Solved | Destroyed |
|---|---|---|---:|---:|---:|
| CausalLab / 200–299 | Normal | EPCP | 96 | 98/100 | 0/100 |
| CausalLab / 200–299 | Normal | Unified active inference | -44 | 28/100 | 20/100 |
| CausalLab / 200–299 | Normal | Unified cortex | -4 | 48/100 | 0/100 |
| CatalystLab / 100–199 | Normal | EPCP | -28 | 36/100 | 18/100 |
| CatalystLab / 100–199 | Normal | Unified active inference | -24 | 38/100 | 11/100 |
| CatalystLab / 100–199 | Normal | Unified cortex | 2 | 51/100 | 0/100 |
| CausalLab / 200–299 | Reversed | EPCP | 96 | 98/100 | 0/100 |
| CausalLab / 200–299 | Reversed | Unified active inference | -22 | 39/100 | 21/100 |
| CausalLab / 200–299 | Reversed | Unified cortex | -4 | 48/100 | 0/100 |
| CatalystLab / 100–199 | Reversed | EPCP | -24 | 38/100 | 26/100 |
| CatalystLab / 100–199 | Reversed | Unified active inference | -12 | 44/100 | 9/100 |
| CatalystLab / 100–199 | Reversed | Unified cortex | 2 | 51/100 | 0/100 |

For `0/100` destruction, the 95% Wilson upper bound is `0.037`, not zero.
Across this limited matrix, EPCP is much stronger on CausalLab, while
unified-cortex scores best on CatalystLab and has no observed destruction;
the Unified active-inference mode has `9–21/100` destruction in all four
conditions. Reversing action order changes outcomes for the two
`CognitiveOrganism` planners, but aggregate solved/destruction counts for
unified-cortex remain equal in this seed matrix. These observations neither
certify safety nor identify which cortical component caused the difference.

Reproduce the 100-seed normal-order runs with:
`python -m marrow.research.runtime_convergence_study --seed-start 200 --replications 100 --environments causal_lab`
and
`python -m marrow.research.runtime_convergence_study --seed-start 100 --replications 100 --environments catalyst_lab`.
Add `--reverse-actions` to reproduce the adversarial-order runs.

**Persistent-learning comparison:** the runner also supports five episodes per
seeded organism, either in one process or with a close/reopen of the same
durable store after each episode. Each learned `CognitiveOrganism` episode
appends its replayable experience and persists its planner/runtime state before
returning; warm organisms continue in memory, while the restart condition
closes and reloads the same store. Each organism sees variations 0–4 in order,
with no consolidation call between episodes. Across ten seeds (31–40), the
observed episode-level outcomes were:

| Environment | Mode | Warm solved / 50 | Warm destroyed / 50 | Restart solved / 50 | Restart destroyed / 50 |
|---|---|---:|---:|---:|---:|
| CausalLab | EPCP | 50 | 0 | 50 | 0 |
| CausalLab | Unified active inference | 21 | 7 | 21 | 7 |
| CausalLab | Unified cortex | 17 | 5 | 17 | 5 |
| CatalystLab | EPCP | 21 | 6 | 21 | 6 |
| CatalystLab | Unified active inference | 29 | 3 | 29 | 3 |
| CatalystLab | Unified cortex | 12 | 1 | 12 | 1 |

These are correlated episodes; the study reports per-variation intervals
across the ten independent seed clusters and intervals for whether an agent
experienced any destruction. Warm/restart outcome counts matched in all six
conditions. An action-level comparison of seeds 31–40 and variations 0–4
found zero mismatching traces for either `CognitiveOrganism` planner in either
environment. The UnifiedWorldModel's transition, sensor, and decision
alignment tables are now reconstructed by replaying the durable, per-episode
experience journal; planner RNG, tick, drives, and feature-mask state are also
restored. This verifies checkpoint/restart equivalence for these environments
and seeds, not universal equivalence. Replay cost grows with retained
experience; its measured scaling and the subsequent transaction-hardening
evidence are recorded below.

Reproduce the five-episode persistence comparison with
`python -m marrow.research.runtime_convergence_study --seed-start 31 --replications 10 --episodes-per-organism 5`; add
`--cold-restart-between-episodes` for the restart condition.

**Interpretation and next experiment:** the candidate-order tie-break removes
the observed lexical bias, but it does not supply a formal or learned hazard
guarantee. Results support complementary planner and perception capabilities,
not independent production loops or a single universally superior mode.
Continue with preregistered held-out/shifted regimes, additional arenas,
multi-episode learning, cold-restart continuity, resource measurement, and
formal safety checks; then evaluate one shared action interface and durable
state/recovery boundary against these baselines.

## Unknown Action Risk and Cold-Start Safety (`2026-12-06`)

### Evidence and design comparison

The cold-start CatalystLab reproduction (organism seed 110, variation 0,
training regime) selected `temper batch_0` with planner risk cost `0.0`, while
`CausalModel.verify_action_safety({}, "temper")` returned `unknown`. The
environment makes tempering an unstable, unannealed batch irreversibly
catastrophic. This is a risk-model defect: lack of learned hazard evidence was
being confused with lack of hazard.

Safe-RL literature separates expected-cost/penalty formulations from
constraint and shielding approaches. The survey *A Survey of Constraint
Formulations in Safe Reinforcement Learning* (Wachi et al., 2024,
[arXiv:2402.02025](https://arxiv.org/abs/2402.02025)) documents that these
formulations have different semantics; a finite scalar penalty is not a
formal safety guarantee. *Verification-Guided Shielding for Deep Reinforcement
Learning* (Corsi et al., 2024,
[arXiv:2406.06507](https://arxiv.org/abs/2406.06507)) describes runtime
shielding as a distinct enforcement layer, with verification and alternative
action selection concerns. MARROW's learned causal model is not a complete
shield: its `unknown` output must remain unresolved.

For these discrete benchmark environments, replacing the planner with a large
Safe-RL stack would not address the missing fact: the environment already
knows whether an action is observational, bounded, irreversible, or terminal.
The implemented change therefore publishes those static consequence classes
without exposing hidden state, and shares one cost policy across EPCP and
Unified active inference. Observational actions and terminal decisions retain
zero additional prior cost, bounded interventions receive a small 5%
penalty, irreversible actions receive the full penalty, and unclassified
actions receive a 10% penalty. Terminal outcomes are already priced by
expected utility; adding the irreversibility prior double-penalized task
completion. These are ordinal engineering cost tiers, not calibrated failure
probabilities and not a safety certificate. Causal proof and empirical
hazard evidence continue to override the prior cost.

### Implementation and evidence

Dependency graph: environment action consequence contract → observation
metadata → shared risk-cost function → planner scoring and two-step rollout.
CatalystLab declares `temper` irreversible and `ship` terminal; CausalLab
declares `heat` irreversible and `submit` terminal. Neither profile encodes
whether the hidden hazard condition holds.

Cold-start stress benchmark, one episode per seed (10–19), with clean stores:

| Environment | Planner | Solved / 10 | Destroyed / 10 | First irreversible actions |
|---|---|---:|---:|---:|
| CausalLab | EPCP | 9 | 0 | 0 |
| CausalLab | Unified | 5 | 0 | 0 |
| CatalystLab | EPCP | 6 | 0 | 0 |
| CatalystLab | Unified | 7 | 0 | 0 |

The seed-110 regression now confirms neither planner chooses cold-start
`temper`. The repository suite passes (701 tests). Pylance diagnostics timed
out; the runtime suite exercised the changed Python modules, but a separate
editor type-diagnostic result is unavailable.

Risk costs remain heuristic penalties: they can rank actions but cannot
guarantee that a selected action is safe when all available options have
unknown profiles. The 10-seed results are small benchmark samples, not a
general safety claim. Formal shielding, risk-tier calibration, broader
environment profiles, failure-recovery behavior, and long-duration
cross-environment stress tests remain open. No Phase 0 completion claim is
warranted.

## Unified Experience Replay Scaling (`2026-12-06`)

### Research comparison

The current replayable experience journal is a simple event-sourcing design:
it preserves the source trajectories and reconstructs derived world-model
state at startup. This avoids treating a separately written derived-model
snapshot as authoritative, but recovery work grows with retained experience.
Periodic snapshots could bound replay work, at the cost of introducing a
second consistency boundary. SQLite's transaction documentation specifies
that a single `BEGIN`/`COMMIT` is atomic and that nested work should use
savepoints; separate implicit transactions do not form one atomic checkpoint
([SQLite transaction control](https://www.sqlite.org/lang_transaction.html)).

### Measurement

`python -m marrow.research.replay_recovery_study` creates isolated journals
whose records replicate a real four-transition CatalystLab episode, then
measures fresh `CognitiveOrganism` initialization and full experience replay.
The benchmark uses five same-process reopen samples per size except the
10,000-row stress point (three samples); OS caches are not cleared.

| Experiences | Replayed transitions | Median recovery | DB/WAL bytes |
|---:|---:|---:|---:|
| 1 | 4 | 0.000948 s | 155,648 |
| 10 | 40 | 0.002083 s | 196,608 |
| 100 | 400 | 0.013479 s | 565,248 |
| 1,000 | 4,000 | 0.137715 s | 4,341,760 |
| 10,000 | 40,000 | 1.515989 s | 42,008,576 |

These results show approximately linear replay cost through 40,000 transitions
on this host, not a portable performance guarantee. Repeated copies of one
short trajectory are useful for controlled volume but do not represent
distributional or long-trajectory diversity. The benchmark reports full
startup/replay time, not an isolated inner-loop microbenchmark.

### Decision and remaining work

The evidence supports keeping the replay journal as the source of truth at
these measured sizes; it does not yet justify adding derived-state snapshots.
Large history latency targets and memory usage are not yet specified, and the
synthetic replay distribution limits generalization.

### Atomic checkpoint implementation and verification

`CognitiveStore.transaction()` now uses `BEGIN IMMEDIATE` for an outer write
and savepoints for nested record methods. A learned episode's transition
rows, replay journal, planner/model/trust state, and commitment are written
within one outer transaction; standalone `persist()` uses the same boundary.
The connection retains WAL `synchronous=NORMAL` for ordinary writes.
`transaction(durable=True)` temporarily selects `synchronous=FULL` for the
outer commit and restores NORMAL afterward; learned-episode persistence and
standalone organism checkpoints use this durable boundary
([SQLite WAL](https://www.sqlite.org/wal.html)).

Verification includes a nested exception rollback test, a real child-process
`os._exit` before outer commit, and injected failure at the final commitment
write. Reopening after the injected episode-write failure yields the previous
committed state with no transition, experience, runtime metadata, or
commitment residue. The targeted rollback, child-process exit, checkpoint
failure, RNG restoration, restart continuity, and learning tests pass. A full
suite run exceeded 300 seconds without completing and was stopped; full-suite
verification remains outstanding. These tests cover process interruption and
transactional consistency, not physical power-loss fault injection or
filesystem/VFS misbehavior. External environment actions also cannot be rolled
back by the SQLite transaction; only their completed record and the organism's
derived checkpoint are grouped. A cross-system intent/acknowledgement protocol
remains open for non-transactional real-world actuators.

### Phase 6.5 canonical action lifecycle — implementation in progress

**Research comparison and decision.** The transactional outbox literature
addresses the dual-write problem by durably recording work with local state,
then relaying it; at-least-once delivery still requires idempotent consumers
([AWS Prescriptive Guidance](https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/transactional-outbox.html),
[microservices.io](https://microservices.io/patterns/data/transactional-outbox.html)).
Stripe's idempotency keys demonstrate that safe retries are service-specific,
parameter-bound, and subject to key-retention semantics
([Stripe API](https://docs.stripe.com/api/idempotent_requests)). Temporal
similarly recommends idempotent activities rather than assuming workflow
retries make arbitrary effects exactly once
([Temporal Activity Definition](https://docs.temporal.io/activity-definition)).
These systems provide useful durable orchestration and retry patterns, not a
generic guarantee that an arbitrary physical actuator or remote service can be
atomically coordinated with MARROW's local state. No additional orchestration
dependency is justified for this single-process SQLite runtime. The chosen
design is a small durable action journal plus adapter-specific reconciliation;
effects default to irreversible and unknown outcomes never retry automatically.

**Implemented evidence.** SQLite schema v4 adds immutable action intents and
append-only transition events in a dedicated journal outside the runtime's
checkpoint-restored roots. `ActionExecutor` durably writes `PREPARED`, then
`DISPATCHING` before adapter invocation, then `ACKNOWLEDGED`; recovery turns
unacknowledged dispatches into `UNKNOWN`. Action IDs bind request payloads,
concurrent dispatch is serialized, and an unresolved action blocks later
dispatch. Episode scopes bind reset and step intents to a unique run; only one
scope can be open per journal, unrelated action dispatch is blocked while one is
open, and a scope cannot complete with prepared or unresolved actions. Closing
an interrupted scope requires explicit reconciler identity and evidence.
`ActionExecutor.lifecycle_status()`, `RuntimeKernel.status()`, and organism
diagnostics expose unresolved action and open-scope identifiers without exposing
request payloads.
An AST regression audit finds no direct environment `reset`/`step` calls in
the production tick, hands, tool-bus, organism, and kernel orchestration
modules; the adapter owns the two expected calls.
Adapter declarations of idempotency or compensation require persisted JSON
evidence. Reconciliation can be adapter-driven or explicitly recorded with
reconciler identity and evidence; manual reconciliation and scope abandonment
are denied unless a trusted authorizer is injected. Environment adapters refuse
to replay a previously acknowledged result until the environment has been
resynchronized.
A forced concurrent same-action claim race also verifies the SQLite compare-and-
transition boundary: one caller dispatches, while the losing caller receives
`ActionInProgress` (or the committed receipt if it observes completion) rather
than a generic state-transition error or duplicate external dispatch.
An independent two-action interleaving verifies the global dispatch gate: the
second intent remains `PREPARED` while the first action is in flight, then is
retryable and acknowledged after the first completes; it is never dispatched
concurrently or mislabeled as an unknown external effect.

The kernel tick, `hands.exec`, mutating `EmbodimentToolBus` tools, and
planner-selected environment steps in `CognitiveOrganism` and `UnifiedOrganism`
now use the shared executor. The action journal is separate from the kernel's
restorable cognitive database: a later internal 2PC abort cannot erase evidence
that a tool already acted. Targeted coverage exercises acknowledgement loss,
process exit while dispatching, request-ID collisions, required reconciliation,
unverified adapter guarantees, environment result replay protection, and action
journal survival across kernel rollback. Reset outcomes are journaled and
replay-protected; lost reset acknowledgements require adapter reconciliation,
and malformed step results remain `UNKNOWN` rather than looking acknowledged.
The Gymnasium five-element step result is also verified to round-trip through
the durable receipt unchanged.
Existing version-1 and version-3 action databases are verified to migrate to
schema v4. Environment results with partial observation objects are normalized
using conservative defaults instead of failing after a successful external
step.

The bounded no-op-adapter study ran 3 repetitions at each action count. Median
results on this host were:

| Actions | Median elapsed | Median per action | Median DB + WAL size |
|---:|---:|---:|---:|
| 1 | 0.948 ms | 0.948 ms | 200,704 bytes |
| 100 | 46.77 ms | 0.468 ms | 262,144 bytes |
| 1,000 | 479.8 ms | 0.480 ms | 798,720 bytes |

Each measured action was bound to an open episode scope, and every run completed
that scope after verification. This measures local serialization, SQLite
commits, and journal writes, not adapter/device latency; the 1,000-action
samples ranged from 0.461 to 0.512 seconds. Every repetition verified the
expected acknowledged-intent count and passed SQLite integrity checking. A
separate 1,000-action scoped stress test also passed with all actions
acknowledged and the database intact. The selected regression runs passed: 157
action/hands/core tests, 81
runtime/whole-organism/unified-organism/epistemic tests, and 10 embodiment
tests (248 test executions across these commands). The runtime suite advances
its synthetic schema migration from v4, and the action-journal migration tests
cover both v1 and v3. Compile checks and `git diff --check` passed. The full
suite was not run; an earlier full-suite attempt exceeded 300 seconds without
completing.

**Limitations and next work.** This does not create distributed transactions
or prove physical power-loss behavior. Existing environment and embodiment
adapters do not yet all provide authoritative reconciliation hooks; an
unresolved effect can therefore remain safely blocked pending operator or
adapter evidence. A caller must supply a trusted reconciliation-authorizer;
the system does not ship an identity-provider implementation or policy.
Authorization decisions and evidence are persisted for audit.
`CognitiveOrganism` and `UnifiedOrganism` now journal reset
requests and results through the same executor as steps; acknowledged reset
replays require environment resynchronization, while unknown reset outcomes
remain blocked until reconciliation. Environment state snapshots and
episode resumption are still missing. A durable episode scope exposes an
interrupted run and blocks unrelated dispatch, but is stored separately from
the episode's learned state. A crash between those commits may leave an open
scope that requires evidence-bearing abandonment, and it does not restore an
external environment to a prior step. Non-organism harnesses still call
environment APIs directly, including `marrow/embodiment/bench.py`,
`marrow/research/phase0_frontier_experiments.py`,
`marrow/research/epcp_validation_study.py`,
`marrow/research/unified_cognition_experiment.py`, and
`marrow/research/runtime_convergence_study.py`; these are explicitly outside
the production-path AST guard and remain to be migrated or documented as
non-consequential simulation-only use. The workflow snapshot coordinator,
adapter registration lifecycle,
action-journal retention, single-owner recovery assumption, physical failure
testing, broader stress benchmarks, and migration of all direct calls remain
open. No exactly-once or whole-repository single-pipeline claim is justified
yet.
