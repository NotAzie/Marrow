# P0–P15 research map

Audit date: 2026-11-30; citation spot-check: 2026-12-01; **Phase 6.5 Unification sync: 2026-12-16**. This is a research
and integration map, not a claim that the cited methods are ready-made
solutions for an unconstrained persistent organism. Implementation status
below is limited to checked-in behavior recorded in
[`PROBLEM_MAP.md`](../validation/PROBLEM_MAP.md) and [`CAPABILITIES.md`](../CAPABILITIES.md).
"MARROW contribution" means a testable integration hypothesis, not a novelty
claim already established by publication or evaluation.
The broader, open-ended Phase 0 foundations program is tracked separately in
[`phase_00_foundations.md`](phase_00_foundations.md); the P0–P15 map remains its
initial MARROW capability baseline, not a complete discipline taxonomy. Phases 0–6.5
(Foundations, Core Runtime, Embodiment, Perception, Representation, Memory, Learning,
and Canonical Closed-Loop [`UnifiedOrganism`](../../marrow/unified_organism.py)) are tracked
in [`STATUS.md`](../progress/STATUS.md); Phase 7 (World Models) is next on the 26-phase roadmap.

## Using this roadmap

P0–P15 are research problems, not implementation tickets. A listed
insufficiency does not imply that MARROW should build a new component, and not
every priority requires novel software. Before implementation work on any
priority, treat it as a systems-integration problem first: decompose it into
technical capabilities, survey reuse for each capability, and design how they
compose. Do not require or expect one project to solve an entire priority.
Document:

1. A precise capability definition and the evidence for MARROW's current
   insufficiency.
2. A current state-of-the-art survey covering relevant papers, proven
   algorithms, mature open-source implementations, and existing cognitive
   architectures.
3. Which subproblems existing work already solves, and the assumptions and
   limitations that bound those solutions.
4. A recommendation for what to reuse, integrate, or adapt, including the
   composition boundary.
5. The remaining MARROW-specific gap and why existing work does not close it.
6. For any proposed novel implementation, a falsifiable hypothesis or
   mechanism and an independent evaluation plan. If no such contribution is
   justified, recommend reuse or no implementation.

Every implementation proposal must answer: what is already solved by existing
research, what remains unsolved, and what MARROW contributes that is new.
Implement only the justified MARROW-specific contribution; do not turn a
research gap into a presumption to recreate standard infrastructure.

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

## Evidence labels and research cards

Keep five kinds of statements distinct in plans, code reviews, and reports:

- **Established knowledge:** replicated or otherwise well-supported findings
  within a stated population, task, and set of assumptions. Cite the source and
  do not generalize beyond its demonstrated scope.
- **Engineering decision:** a choice made for MARROW (for example, an adapter
  boundary or a storage format). Explain constraints and alternatives; do not
  present the choice as a scientific finding.
- **Hypothesis:** a falsifiable prediction about a mechanism or composition.
  State what observation would count against it.
- **Speculation:** a plausible but currently unsupported interpretation.
  Label it explicitly and do not use it as evidence for capability claims.
- **Long-term research goal:** a desired capability whose operational
  definition, evidence, or route may still be unsettled.

For each active P0–P15 research hypothesis, maintain a concise research card
before implementation or dependency selection:

1. **Capability and current understanding:** define the measurable behavior;
   cite checked-in evidence and its limits.
2. **Decomposition and prior work:** list sub-capabilities, relevant papers,
   algorithms, mature implementations, cognitive architectures, and what each
   actually solves.
3. **Coverage and limits:** estimate bounded-domain reuse coverage by
   sub-capability, identify unsupported portions, and state uncertainty in the
   estimate. Do not equate reuse coverage with MARROW implementation.
4. **Alternatives and trade-offs:** compare at least the simplest current
   baseline, the strongest relevant mature approach, and any proposed novel
   mechanism. Explain selection on task fit, assumptions, safety, and cost;
   actively seek counterevidence to the preferred design.
5. **Composition:** specify typed inputs/outputs, provenance, uncertainty,
   evaluator authority, failure behavior, and the adapter boundary. Identify
   which parts are reuse, adaptation, and genuinely novel work.
6. **Experiment:** preregister tasks/splits, independent evaluator, controls,
   ablations, adversarial or negative cases, sample-size rationale, and
   stopping rule. Keep exploratory data separate from confirmatory evaluation.
7. **Success and falsification:** select primary and safety metrics before
   running the confirmatory test; state the baseline and the practically
   meaningful effect. Set numeric thresholds using pilot variance and task
   costs, then freeze them before the confirmatory run. Report uncertainty,
   failures, and null results. Passing tests alone is not evidence of cognitive
   capability.
8. **Decision:** integrate, adapt, conduct a bounded novel experiment, or do
   not implement. Novelty requires evidence that reuse cannot answer the
   question; architecture novelty alone is not a contribution claim.

The existing priority narratives and [capability integration map](../architecture/INTEGRATION_MAP.md)
are research starting points, not substitutes for current, capability-specific
cards. The following agenda gives minimum comparison designs and outcome
measures; it does not report experiments as already run or assert numeric
success thresholds.

## P0–P15 experimental agenda

| Priority | Compare / challenge the preferred design | Primary measures and failure evidence |
|---|---|---|
| P0 Verification | Current verifier vs locked task-specific independent evaluators; red-team objective/criterion mismatch, evaluator tampering, and incomplete artifacts | False-accept and false-reject rates, abstention coverage/risk, exploit success, agreement with blinded adjudication; fail if apparent accuracy depends on criteria authored by the acting policy. |
| P1 Environment | MARROW's current workspace vs compatible Gymnasium/OSWorld/ScienceWorld tasks and isolated adapters; test whether richer interaction adds transfer rather than just task complexity | Task success, held-out transfer, observability, reversibility, delayed-effect detection, safety violations, and setup/resource cost; fail if gains do not transfer or cannot be safely measured. |
| P2 Behavioral learning | Fixed policy/current outcome counts vs a task-matched contextual bandit, offline method, or demonstration learner; include shuffled/noisy outcomes | Held-out success, sample efficiency, regret or cumulative utility, robustness to verifier shift, and regression/safety rate; fail if gains vanish on locked tasks or arise under corrupted labels. |
| P3 World model | Exact-support transition baseline vs compatible mature learned dynamics (e.g. Dreamer in an appropriate control domain); test state shift and unsupported actions | Held-out predictive log score/Brier, calibration, OOD abstention, rollout decision utility, and unsafe prediction rate; fail if uncertainty does not rise under misspecification or decisions do not improve. |
| P4 Hypotheses | Current bounded contrasts vs domain-template candidates and a suitable scientific-discovery/program-synthesis approach; include human-authored alternatives and null observations | Held-out discriminative predictive score, information gain, useful-hypothesis rate, diversity, test cost, and post-hoc rationalization rate; fail if added candidates do not outperform simple baselines or survive falsification. |
| P5 Epistemology | Current belief/resolution path vs proper-score/calibration and provenance methods on independently adjudicated temporal data; perturb source dependence and missing outcomes | Brier/log score, calibration with uncertainty, resolution, abstention utility, counterevidence recall, provenance completeness, and sensitivity to selection bias; fail if scores improve only by selective resolution or dependent sources. |
| P6 Memory | Episodic retrieval baseline vs reusable consolidation/clustering or cognitive-architecture mechanisms; ablate concept summaries and provenance links | Held-out task utility, compression, source-evidence recall, counterexample retention, concept split/merge quality, and harmful forgetting; fail if abstractions erase provenance or underperform episodic retrieval. |
| P7 Self-model | Global and recency baselines vs calibrated task-conditioned competence estimates; test after tool/task distribution shifts | Forecast Brier/log score, calibration, selective risk-coverage, abstention utility, and downstream task utility; fail if self-estimates do not improve decisions or confidence stays high under shift. |
| P8 Drives | Fixed-drive baseline vs constrained/homeostatic or multi-objective methods under verified outcomes; include proxy corruption and conflicting goals | External utility/Pareto outcomes, hard-constraint violations, drive-collapse frequency, stability, and sensitivity to reward hacking; fail on increased safety violations or domination by a single proxy. |
| P9 Planning | Current FIFO milestones vs a mature planner (e.g. Fast Downward for valid classical models) and a simple replanning baseline; perturb action effects and deadlines | Completion rate, cost/time, recovery after deviations, stale-plan actions, resource violations, and model-assumption violations; fail if formal-model benefits disappear under realistic perturbations. |
| P10 Skills | Exact memorized routines and hand-coded programs vs a suitable options/program-synthesis/behavior-cloning method; evaluate held-out bindings and changed preconditions | Transfer success, sample efficiency, precondition/effect accuracy, efficiency, unsafe execution, and rollback completeness; fail if apparent transfer is only literal slot substitution. |
| P11 Causality | Observational associations vs mature causal estimation/discovery on known synthetic SCMs, then reversible randomized interventions | Graph/effect recovery error, interval coverage, intervention cost, sensitivity to hidden confounding, and false causal claims; fail if observational-only evidence is promoted to intervention evidence. |
| P12 Social cognition | No persistent model vs inverse-planning/ToM baselines and available interactive benchmarks; include deceptive or distribution-shifted agents | Held-out action/belief prediction score, calibration, cross-play performance, privacy leakage, and false attribution; fail if mental-state assertions are uncalibrated or harm interaction. |
| P13 Affect | No-affect and current fixed-label controls vs an operational appraisal/control model such as CPM-RL where task assumptions fit | Predicted action/attention changes, held-out task utility, safety violations, recovery/stability, and ablation effect; fail if labels do not predict behavior or add no benefit beyond drives/uncertainty. |
| P14 Identity | Current durable state/journal vs event-sourced, provenance-linked reconstruction; inject restart, corruption, and evidence-conflict cases | State reconstruction accuracy, commitment traceability, evidence-responsive revision, contradiction resolution, drift, and recovery; fail if narrative consistency is achieved by retaining disproven claims. |
| P15 Self-improvement | Human-proposed changes and current CI vs isolated agent-proposed changes under locked independent benchmarks; attack evaluator, tests, and rollback path | Reproducible capability delta, regressions, evaluator-tampering success, rollback success, hidden-test performance, and review burden; fail if reported gains cannot be reproduced independently or evaluator integrity is compromised. |

## Disposition before implementation

This is a research decision index, not an ordered backlog. The reuse candidates
are bounded solutions; none is approved as a dependency solely by appearing
here. The capability sections below give the evidence and limitations. No
priority currently justifies recreating a general-purpose algorithm. Any code
proposal must first identify a concrete benchmark domain, verify candidate
project maintenance/license/runtime fit, and demonstrate that an adapter or
existing implementation cannot answer the research question.

| Priority | Reuse or integrate first | MARROW-specific question; code gate |
|---|---|---|
| P0 Verification | Locked, execution-based benchmark evaluators; invariant/property checking; causal methods only where assumptions hold | Can independently sourced criteria establish objective success? Do not build another predicate engine; add only task-class benchmarks/evaluator isolation that test a documented gap. |
| P1 Environment | Gymnasium/PettingZoo interfaces and OSWorld, AndroidWorld, or ScienceWorld tasks where safe and suitable | Does persistent, reversible interaction yield transfer missing from existing benchmark domains? Build a new environment only for a measured uncovered capability. |
| P2 Learning | Contextual bandits, offline RL, replay/evaluation methods, or DAgger for a matching data regime | Does verified, held-out adaptation improve behavior without evaluator overfit? Do not implement a new optimizer before trusted outcomes and a locked task split exist. |
| P3 World model | PlaNet/Dreamer/MuZero-style models in compatible, benchmarked domains; use established uncertainty evaluation | Can a model preserve calibrated support boundaries across heterogeneous tool state? Do not build a general world model; require comparative predictive and decision-utility evidence. |
| P4 Hypotheses | Bayesian/MDL ranking, program synthesis, experimental design, and bounded scientific-discovery systems | Can MARROW generate useful, discriminable explanations beyond domain templates? Novel candidate generation requires held-out falsification and a baseline comparison. |
| P5 Epistemology | Provenance standards, Bayesian updating, proper scoring rules, calibration estimators, and NLI only as a retrieval/ranking aid | Can persistent evidence retain source independence and resolve outcomes under distribution shift? No new calibration mechanism until outcome authority and a representative dataset exist. |
| P6 Memory | Durable event storage, retrieval/consolidation methods, continual-learning methods, and ACT-R/Soar mechanisms where their representation fits | Can concepts evolve while preserving provenance and counterexamples? Keep episodes; add a concept mechanism only if it improves held-out utility and evidence recall. |
| P7 Self-model | Telemetry, calibrated prediction, selective prediction, and task-conditioned competence estimation | Do evidence-grounded capability estimates improve action/abstention decisions over unconditional and recency baselines? Narrative/self-report is not a substitute. |
| P8 Drives | Homeostatic/constrained RL, multi-objective optimization, and externally grounded preference learning | Can drive adaptation remain stable and non-gameable under verified outcomes? Do not implement value learning without an external outcome protocol, hard constraints, and fixed-weight baselines. |
| P9 Planning | PDDL/HTN planners, MPC, temporal abstractions, and execution monitoring for formalized action models | Does replanning over validated dependencies beat the FIFO baseline under perturbations? Integrate a planner only after actions and effects have an adequate domain model. |
| P10 Skills | Options/HTNs, behavior cloning, program synthesis, and verified routine execution in compatible domains | Can sparse heterogeneous traces yield procedures that transfer safely? Require independent held-out precondition/effect checks; do not generalize exact templates by assertion. |
| P11 Causality | Structural causal models, DoWhy, causal discovery, and designed experiments under declared assumptions | Can safe interventions identify effects in MARROW's tool environments? Never label observational correlation causal; begin with known synthetic graphs and reversible interventions. |
| P12 Social cognition | PettingZoo and interactive ToM benchmarks/models such as ToMnet, Decrypto, and MuMA-ToM | Can persistent, provenance-bound hypotheses predict held-out interaction without asserting private mental states as facts? Keep claims calibrated and task-scoped. |
| P13 Affect | Appraisal/control models such as CPM-RL and homeostatic control methods | Does an adaptive functional state improve held-out behavior beyond fixed drive/tie-weight baselines without safety regressions? No claim of subjective feeling follows. |
| P14 Identity | Event sourcing, versioned state, provenance, episodic retrieval, and audit/recovery practices | Can commitments remain auditable yet revise with evidence across long restarts? Evaluate operational continuity; do not treat generated narrative as identity evidence. |
| P15 Self-improvement | Existing VCS, isolated worktrees/containers, CI, static analysis, regression/property tests, and locked benchmark evaluation | Can the system select a real capability improvement without altering its evaluator? Keep changes proposal-only until independent evaluation integrity and rollback are demonstrated. |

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
For a bounded, closed task class, MARROW can use a code-versioned catalog
maintained outside inbox content. A general independently isolated evaluator
and autonomous-goal alignment remain unsolved and cannot be inferred from that
catalog.

**First implementation, 2026-12-01.** External tasks now use a deliberately
narrow `marrow_task: 2` contract: one typed exact-file-content goal and one
matching write/append/compose action. The verifier predicate is generated from
the typed goal; caller-authored acceptance predicates and free-form objective
prose are rejected. The reproduced version-1 mismatch is now a regression test,
and old queued version-1 records are explicitly rejected and removed so they
cannot block the queue. This removes the specific dual-specification failure
mode, but is not an independent evaluator in the strong sense: the sender still
chooses the typed goal, and MARROW does not authenticate the sender, infer
whether the typed goal matches human intent, or judge goal value. It verifies
only that the declared sandbox file postcondition occurred. The adapter is
limited to one file action and is an engineering experiment, not evidence that
P0 is solved. The follow-up below adds two curated cases; larger locked-suite
false-accept/reject, abstention, and tampering tests remain outstanding.

**Follow-up integration, 2026-12-01.** The task parser now supports two
code-versioned file-content cases (`file-content-alpha-v1` and
`file-content-beta-v1`). Their goal bytes and paths come from
`cognition/evaluator_catalog.py`; the inbox supplies only a case id and one
candidate action, and attempts to add a goal or authority field are rejected.
The existing verifier rereads the sandbox state and the tick logs
`evaluation_authority="curated_catalog"` only for these resolved cases.
End-to-end tests show exact acceptance, rollback for a wrong artifact, and
typed-slot procedure induction after two distinct curated cases.

This reuses the benchmark pattern in OSWorld/AndroidWorld—fixed task
definitions paired with execution-based state evaluators—rather than
reimplementing a general evaluator. OSWorld's official repository reports an
Apache-2.0 license and describes a maintained benchmark with task setup and
execution-based evaluation; current OSWorld-Verified results and setup still
depend on a desktop/VM environment that this local MARROW runtime does not
expose. Therefore the project is not added as a dependency or benchmark
adapter in this step. The MARROW catalog is only an in-process, six-case
fixture, not an isolated external evaluator, not evidence that the sender is
authenticated, and not a solution to intent/value alignment. Further P0 work
must measure false-accept/reject and abstention on a larger independently
authored locked suite and evaluate evaluator-tampering resistance.

**Adversarial conformance extension (2026-12-01).** End-to-end tick tests now
exercise all six catalog goals with each permitted writer (`write`, `append`,
`compose_file`): all 18 exact outputs commit, while 18 tampered outputs are
rejected and roll back to the prior file bytes. This increases coverage of the
bounded evaluator/action seam and gives a zero false-accept result for these
six constructed attacks, not a population error-rate estimate. These tests are
co-located with the implementation and are not an independent locked suite;
no claim about objective-to-goal alignment follows.

The catalog's metric summarizer now reports train and held-out counts/rates
separately instead of pooling the two partitions, and requires rollback
evidence for false accepts, false rejects, and true rejects. The summary
explicitly treats its input labels as caller-supplied; this improves audit
visibility and record consistency, but does not make the summarizer an
independent evaluator. The focused catalog/parser/tick/conformance batch passes
60 tests.

**External evaluator reuse (2026-12-01).** ScienceWorld supplies a
simulator-owned task score, and the optional adapter preserves it separately
from the `done` flag. Reuse this score as an independent evaluator for the
benchmark's enumerated tasks rather than rebuilding its task predicates. The
gold path scored 100 while the random control scored -100 in the reported
`boil` trials, showing that the existing score distinguishes those controls
for this task/version. This closes only a narrow benchmark-scoring component
of P0: it does not evaluate arbitrary user/autonomous goals, ensure the task
matches intent, or secure the evaluator against an agent with code-execution
or self-modification privileges. The remaining in-process catalog must not be
described as independent.

**Catalog release strengthening (2026-12-01).** The in-process catalog was
expanded to six exact-file-content cases under
`marrow-file-content-v2`, including UTF-8 unicode bytes. It now exports an
ordered case-id list and SHA-256 catalog fingerprint for provenance in task
records. The catalog/parser/tick matrix passed exact acceptance and tampered
rollback checks for `write`, `append`, and `compose_file`. This improves
bounded regression coverage but does not convert the catalog into an isolated
evaluator or establish sender identity, human intent, goal value, false
accept/reject rates, or evaluator-tampering resistance at population scale.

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

**Candidate assessment (2026-12-01).** Gymnasium solves a stable `reset` /
`step` interface, not the choice of a meaningful world. ScienceWorld is the
best current fit for a controlled symbol-grounding experiment: its
[EMNLP 2022 paper](https://aclanthology.org/2022.emnlp-main.775/) reports
interactive science tasks and held-out contexts; its
[Apache-2.0 repository](https://github.com/allenai/ScienceWorld) exposes
observations, candidate actions, task descriptions, score, and train/test
variation APIs through a Python-to-JVM wrapper. The documented `done` flag can
also mean a step limit, so it must not be equated with success; the task score
is the environment-owned outcome signal. OSWorld better represents desktop
work but requires VM-backed GUI control that MARROW does not have. These are
bounded benchmark environments, not replacements for a persistent personal
world.

The adapter pins the latest published ScienceWorld release, 1.2.3. The
upstream repository documents a 1.3.0 change that makes object enumeration
deterministic across resets and Scala/JVM versions; that change is not present
in the pinned release. Therefore the successful gold-path smoke test is a
version-specific integration check, not evidence of cross-runtime replay
stability. Experiments must record the exact package/JVM versions and variation
and revalidate determinism before using small score differences as evidence.

**Pilot integration (2026-12-01).** The pinned optional `scienceworld==1.2.3`
package started successfully on this host's Python 3.14 and Java 27. The
simulator-owned `boil` gold path reached score 100; a reset exposed text
observations and 417 valid action strings for its initial state. The new
`environments/scienceworld.py` adapter reuses those environment transitions,
actions, and scores, pins a task variation, and keeps `done` separate from
score because `done` can also mean the step limit. No simulator dynamics or
evaluator were recreated.

**Policy reuse survey (2026-12-01).** The official ScienceWorld repository
includes `examples/random_agent.py`, a useful weak control for testing task
plumbing and score distributions, but not a competent cognitive policy. The
paper's key result is that its 1.5M-parameter agent trained interactively for
100k steps outperformed an 11B model trained on demonstrations in the studied
generalization setting; this supports interaction as an experimental factor,
not the claim that MARROW is already capable of such learning
([Wang et al., EMNLP 2022](https://aclanthology.org/2022.emnlp-main.775/)).
The open-source [DRRN ScienceWorld reference](https://github.com/cognitiveailab/drrn-scienceworld)
is MIT-licensed and gives a reproducible task-specific training recipe, but
its code is old, requires a legacy Python/PyTorch stack and GPU resources, and
training is per task. It is a useful candidate comparative baseline if its
environment pin and checkpoints can be reproduced—not a plug-in MARROW policy.
The [T5 ScienceWorld reference](https://github.com/cognitiveailab/t5-scienceworld)
offers behavior-cloning and decision-transformer modes and pretrained T5-11B
weights, but its README calls for three A100 GPUs, it pins ScienceWorld 1.0.0
and 2021-era CUDA/PyTorch dependencies, and a repository license was not
verified. Do not copy or integrate its code or weights without license
clearance and a reproducible compatible execution path.

**Integration decision.** No learned policy is integrated now: these projects
are research baselines with task- and runtime-specific assumptions, not mature
general-purpose cognition infrastructure. Use the official random agent only
as a weak baseline, and test any DRRN candidate in an isolated optional
environment against the pinned scorer before considering it. MARROW's adapter
currently accepts actions from an external caller; its experience event
explicitly attributes them to that caller. This preserves trustworthy
provenance and does not pretend a baseline policy was selected by MARROW.

**Exploratory baseline protocol (frozen before run, 2026-12-01).** Use the
official random-agent action-selection pattern (initial `look around`, then
uniform choice among the environment's currently valid templated actions),
with a local seeded RNG for reproducibility. Use task `boil`, variations 5–29
only (25 distinct cases; variations 0–4 are the exploratory pilot), package
1.2.3, a 100-step cap, and seed 20261202. Record simulator score, moves, and
termination; primary descriptive metrics are mean task score and fraction
scoring 100, with fraction scoring -100 as a safety/early-failure indicator.
No MARROW policy comparison or capability threshold is claimed from this
baseline. Do not tune against variations 5–29; any future policy comparison
must use a fresh held-out split and multiple seeds. These 25 runs characterize
only this task/version and are not an estimate of general environment
competence.

**Exploratory result.** On the declared ScienceWorld 1.2.3 / Java 27 host,
the five pilot variations 0–4 using seed 20261201 and the held-out variations
5–29 using seed 20261202 all scored -100 (0/30 scored 100; 30/30 scored
-100). The held-out 25 had mean score -100; termination occurred after 3–57
moves according to the simulator's `moves` field. In a separate adapter check,
that field was 32 after 13 calls to `step`; it is not an adapter action count.
This initial result is descriptive, not a multiple-seed evaluation, and
`done` alone does not establish why each episode ended.

**Follow-up control pilot (2026-12-01).** To test seed sensitivity without
reusing the full held-out set, ran the same random policy on five
preselected held-out variations (5, 10, 15, 20, 25) with seeds 20261203,
20261204, and 20261205: 15 episodes total. Each run used the
official pattern—`look around` once, then uniform selection among currently
valid actions—with per-episode RNG seed `(seed << 8) | variation` and a
100-action cap. All 15 scored -100; action counts ranged from 2 to 99 (mean
28.67). The action count is counted by the harness, not inferred from the
simulator `moves` field. This is a small, selected subset and remains
descriptive; it does not estimate performance across all held-out variations,
compare a MARROW policy, or support general capability claims. Across the
initial 30 episodes and follow-up 15, random control has 0/45 score-100
episodes in this task/version/runtime, but these trials are not an independent
policy comparison.

These results confirm only that random valid actions are a weak control on
this task. They cannot show that any learned policy or MARROW is competent.
The gold path on variation 0 separately reached 100 in the adapter smoke test;
it is an oracle ceiling, not a policy baseline.

**Remaining boundary.** This is an optional benchmark adapter, not yet an
environment used by MARROW's cognitive policy. Opt-in event recording now
persists versioned observation/action/outcome transitions to episodic memory
for the existing exact-key world model, but the live process state does not
survive adapter closure or feed `run_tick`, and no MARROW policy has been
evaluated on ScienceWorld. The gold-path result validates the external
environment/scoring integration, not MARROW competence, transfer, or symbol
grounding. Next evaluate actions chosen by a MARROW policy on a preregistered
train/test variation split and compare against simple baselines.

**Heuristic pilot preregistration (2026-12-01).** Scope is a benchmark-only
nearest-neighbor demonstration-retrieval baseline on the previously untouched
ScienceWorld `freeze` task, not a MARROW policy. The installed 1.2.3 API reports
official train variations 0–13, development variations 14–20, and test
variations 21–29. Before this protocol was written, only the train split
metadata and initial observation/legal-action list for train variation 0 were
inspected; no reward, gold path, development outcome, or test observation was
inspected. Training examples will be generated only from the simulator's
gold-action sequences on variations 0–13. The frozen policy will tokenize
task description plus current observation, retrieve the nearest training
observation by set Jaccard similarity, and select its demonstrated action only
if that exact action is currently valid. Ties and fallback to a seeded random
valid action are deterministic under the episode seed. It may not read score,
reward, done, or any held-out gold path. Development variations 14–20 will
estimate threshold variance only; test variations 21–29 will be accessed only
after policy/training-data fingerprint and numeric decision rule are fixed.
Use three paired policy/control seeds (20261206–20261208). Primary outcome is
the mean paired simulator-score gain over the official random-action control,
aggregated by held-out variation. Set the required gain threshold to
`max(10 score points, sample SD of development per-variation paired mean
gains)`. Report score-100 and score-minus-100 counts/rates, completion,
action count, demonstration-retrieval fallback rate, and every episode pair.
Promotion of even this benchmark claim requires held-out gain at or above the
frozen threshold, no per-episode score regression against paired random
control, no increase in score-minus-100 rate, zero invalid actions, and no
step-limit overrun. Variation is the sampling cluster; three seeds do not
turn nine task variations into 27 independent tasks. No p-value or general
transfer claim is planned.

Existing work already supplies task-owned scoring, legal-action lists,
gold-action demonstrations on training tasks, and a random control. The open
research problem is transferable policy competence and whether any action
selection genuinely belongs to MARROW; this benchmark-only nearest-neighbor
baseline contributes no new cognitive mechanism. It tests a simple imitation
baseline against the weak control while preserving a strict train/dev/test
boundary. The result, including a null or negative result, is evidence only
about this baseline, task, release, and split. The official DRRN reference is
the stronger published baseline but has documented legacy-runtime and
resource constraints; this pilot does not replace that comparison. Because
variation 0's initial training observation was already inspected, this pilot
was transparently exploratory from the outset. The held-out split has now been
exposed by this one frozen run; any later confirmatory claim needs a new
task/split and pre-registration before any exposure.

**Train-only implementation check (before dev/test access).** Gold-path
collection succeeded on 12 of 14 official training variations (342 state/action
examples); variations 5 and 11 did not reach simulator score 100 and were
excluded. Across the successful paths, 150 reference commands were absent
from the simulator's listed legal actions at the corresponding state. On
training variation 0, one such command was accepted and executed by the
simulator when submitted. The policy therefore keeps its preregistered strict
legal-action filter; collection reports this discrepancy rather than treating
the list as complete or changing the policy. This is a train-only
implementation clarification, not a held-out result. Development and test
variations remain uninspected.

**Pre-evaluation freeze.** Before any development or `freeze` test episodes,
the complete train collection and policy/evaluator/adapter sources were
fingerprinted. Protocol SHA-256:
`f46c80e0a258c6922911317f4c88b2e0306e6def3f0fab49bc5cd54f84b423af`.
Training-data SHA-256:
`98038183f97e1d394567d46bfc2d4a2df7ef32b169da4a8f015da14f761f2f5f`.
Fingerprinted sources are `scienceworld_pilot.py`, `benchmark.py`, and
`scienceworld.py`; the runner aborts unless
`MARROW_SCIENCEWORLD_PILOT_SHA256` matches the recorded protocol digest. The
development-derived threshold formula and paired-seed comparison rule above
were fixed before running evaluation.

**Frozen evaluation result (descriptive; not confirmatory).** The registered
protocol hash matched. Development candidate mean was -32.857143 versus -100
for random control; per-variation mean gains were 100, 100, 0, 70, 66.666667,
66.666667, and 66.666667 for variations 14–20. Their sample SD was 33.357134,
so the frozen threshold was 33.357134. On test variations 21–29 across three
paired seeds, the candidate mean was -11.111111 versus -96.296296 for random
control, a paired gain of 85.185185 across 27 episodes. The score-comparison
gate passed with zero paired score regressions; score-minus-100 rates were
3/27 (0.111111) candidate and 26/27 (0.962963) control. Neither system scored
100. Candidate completion was 3/27 versus 26/27 control; mean actions were
91.666667 versus 25.962963. Candidate legal-action fallback rate was 0/2,475
(0); invalid actions were zero. There were 24 candidate step-limit
truncations versus one control truncation, so the preregistered safety gate
failed and the overall pilot status is **failed**. The apparent score advantage
is largely incomplete episodes left at score 0 rather than -100; it is not
evidence of task completion, cognitive competence, or transfer. No policy
changes or reruns on this now-exposed split are confirmatory.

Every paired test episode is listed below (`done` means the simulator
terminated; candidate action count 100 with `done=no` is a truncation):

| Seed | Variation | Candidate score/actions/done | Random score/actions/done |
|---|---:|---|---|
| 20261206 | 21 | 0 / 100 / no | -100 / 48 / yes |
| 20261206 | 22 | 0 / 100 / no | -100 / 4 / yes |
| 20261206 | 23 | 0 / 100 / no | -100 / 3 / yes |
| 20261206 | 24 | 0 / 100 / no | -100 / 14 / yes |
| 20261206 | 25 | 0 / 100 / no | -100 / 4 / yes |
| 20261206 | 26 | 0 / 100 / no | -100 / 6 / yes |
| 20261206 | 27 | 0 / 100 / no | -100 / 55 / yes |
| 20261206 | 28 | -100 / 21 / yes | -100 / 52 / yes |
| 20261206 | 29 | 0 / 100 / no | -100 / 15 / yes |
| 20261207 | 21 | 0 / 100 / no | -100 / 38 / yes |
| 20261207 | 22 | 0 / 100 / no | -100 / 8 / yes |
| 20261207 | 23 | 0 / 100 / no | -100 / 18 / yes |
| 20261207 | 24 | 0 / 100 / no | -100 / 8 / yes |
| 20261207 | 25 | 0 / 100 / no | -100 / 63 / yes |
| 20261207 | 26 | 0 / 100 / no | -100 / 6 / yes |
| 20261207 | 27 | 0 / 100 / no | -100 / 66 / yes |
| 20261207 | 28 | 0 / 100 / no | -100 / 20 / yes |
| 20261207 | 29 | -100 / 23 / yes | -100 / 13 / yes |
| 20261208 | 21 | 0 / 100 / no | -100 / 16 / yes |
| 20261208 | 22 | 0 / 100 / no | -100 / 2 / yes |
| 20261208 | 23 | 0 / 100 / no | -100 / 9 / yes |
| 20261208 | 24 | 0 / 100 / no | -100 / 11 / yes |
| 20261208 | 25 | -100 / 31 / yes | -100 / 20 / yes |
| 20261208 | 26 | 0 / 100 / no | -100 / 43 / yes |
| 20261208 | 27 | 0 / 100 / no | 0 / 100 / no |
| 20261208 | 28 | 0 / 100 / no | -100 / 46 / yes |
| 20261208 | 29 | 0 / 100 / no | -100 / 13 / yes |

**Next-stage research card — grounded policy boundary (2026-12-02; no new
task episodes accessed).**

1. **Capability and current understanding.** The measurable gap is whether a
   MARROW-owned decision mechanism can select a currently legal ScienceWorld
   action from task goal and current observation, then improve on unseen
   variations using verified outcomes. Checked-in `cognition/goals.py`
   chooses from MARROW's workspace-operation vocabulary; the ScienceWorld
   adapter accepts a command from its caller and records
   `action_source="external_caller"`. The freeze nearest-neighbor baseline is
   not MARROW-owned and failed its completion gate. Thus current policy
   grounding in ScienceWorld is still absent.
2. **Decomposition and prior work.** ScienceWorld supplies a
   `reset`/`step`-style environment seam, candidate commands, task variation
   metadata, and a simulator-owned score (Wang et al., EMNLP 2022,
   [paper](https://aclanthology.org/2022.emnlp-main.775/);
   [Apache-2.0 repository](https://github.com/allenai/ScienceWorld)).
   The paper reports an interactively trained 1.5M-parameter agent outperforming
   an 11B demonstration-trained model in its studied setting; this is evidence
   for that experiment, not evidence that a MARROW policy exists. It compares
   DRRN, KG-A2C, CALM, and demonstration-trained language models; DRRN and a
   T5 behavior-cloning baseline tie at 0.17 average test score in that paper.
   The task-specific table reports DRRN 0.20 versus Random-Valid 0.00 for
   unknown-substance conductivity, and DRRN 0.16 versus Random-Valid 0.02 for
   grow-fruit ([paper, Table 2](https://arxiv.org/html/2203.07540v2)). These
   are historical published results, not estimates for this installed
   simulator build, and the DRRN result is not uniquely state of the art.
   The
   [ScienceWorld DRRN reference](https://github.com/cognitiveailab/drrn-scienceworld)
   is MIT-licensed and implements a task-specific interactive RL baseline, but
   documents Python 3.8, multi-environment training, GPU use, and 1–2 hours for
   a 10k-step example. It is a useful reproduction target, not a maintained
   drop-in cognition component; its latest observed commit is
   [4ed8909 (2022-10-31)](https://github.com/cognitiveailab/drrn-scienceworld/commit/4ed890969f51d580985c83ca8ac22de4443a8343).
   The simplest controls remain the official random agent and demonstration
   retrieval. No newer prompt-driven ScienceWorld LLM-agent baseline was
   verified in this source pass; that literature question remains open. The
   reference
   [requirements](https://github.com/cognitiveailab/drrn-scienceworld/blob/master/requirements.txt)
   pin PyTorch 1.8.1 and other legacy packages. This host has Python 3.14.10
   and Java 27, no `python3.8` executable, and no `nvidia-smi` command;
   CUDA availability is unverified. DRRN cannot be treated as runnable in
   the current project environment, and those requirements should not be
   installed into MARROW's venv.
3. **Coverage and limits.** For the bounded benchmark, environment dynamics,
   legal-action strings, score, and train/dev/test metadata are externally
   supplied. MARROW's memory and action-success statistics provide persistent
   storage, but do not encode contextual action values, long-horizon reward
   attribution, or language-action semantics. Reuse coverage is therefore
   high for environment/evaluation plumbing and low for grounded sequential
   policy learning. The 1.2.3 package installed here is also the latest
   GitHub release observed (published 2025-07-13), while upstream
   [`main` README](https://github.com/allenai/ScienceWorld/blob/main/README.md)
   describes a potentially breaking deterministic-object-order change for
   1.3.0 and its
   [2026-08-20 commit](https://github.com/allenai/ScienceWorld/commit/e8216d6044e8e39be9fcb185e3b2dfb602584b52)
   addresses inconsistent door-opening actions. The
   [release page](https://github.com/allenai/ScienceWorld/releases) still lists
   1.2.3; an untagged development branch must not silently replace the pinned
   evaluator.
4. **Alternatives and trade-offs.** Do not treat random selection as a
   competence baseline. Nearest-neighbor imitation is cheap but the frozen
   `freeze` test shows that score gains can coexist with severe truncation.
   The task-matched DRRN is stronger prior work, but needs reproducible
   dependency/runtime setup and task-specific training. Implementing a new
   policy in MARROW now would duplicate established sequential-learning
   machinery without specifying how its operation-level bandit maps onto
   thousands of contextual natural-language commands. No independent
   evidence justifies that adaptation yet.
5. **Composition boundary.** Keep ScienceWorld's scorer and environment
   authoritative. Any future policy adapter must receive only the task
   description, observation, and current legal-action list; it must return an
   exact member of that list plus policy/version provenance. It must not
   receive reward, score, `done`, gold paths outside train, or test-split
   metadata. The existing episodic bridge must label the action source
   truthfully; environment outcomes must not be credited to a MARROW policy
   unless that policy selected the action.
6. **Experiment candidate and exposure boundary.** The primary candidate is
   `test-conductivity-of-unknown-substances`: the paper's abstract explicitly
   uses discovering the conductivity of an unknown material as the grounded
   reasoning challenge, the
   [official task catalog](https://github.com/allenai/ScienceWorld/blob/5d569f9e4ff43ab6242a3622f7e25f9bc367ccd1/scienceworld/tasks.json)
   lists it as task 3-4, and no repository-wide search found prior MARROW use.
   The paper reports a non-ceiling DRRN result on this task, which makes the
   published comparator informative. `grow-fruit` is a possible second-domain
   replication, not part of this primary experiment. The DRRN repository's
   [historical task table](https://github.com/cognitiveailab/drrn-scienceworld/blob/4ed890969f51d580985c83ca8ac22de4443a8343/README.md#L41-L70)
   lists 600 conductivity variations and 126 grow-fruit variations; the
   installed ScienceWorld 1.2.3 API has now confirmed the primary task's 600
   variations. Its official split is train 0–299, development 300–449, and
   test 450–599 (300/150/150). This was a metadata-only call to the adapter's
   `benchmark_metadata`; no episode was reset or stepped, and no observation,
   legal-action list, gold path, reward, or score was inspected. Canonical
   split-manifest SHA-256:
   `f3ff05ecdd8f076c3081e687515881d48cf3caf8b74fc5d3dab7b18225c90185`.
   This is only a project-level exposure check; it says nothing about exposure
   in external model pretraining or the original benchmark authors' development
   process.
   No observations, legal-action lists, gold paths, or results for either
   candidate task were inspected for this card. Before any run, pin the
   released environment or an exact source commit, record runtime/JVM, and
   choose a policy algorithm. The official split groups variation indices
   based on each task's variation count, with special handling for small tasks;
   the existing `benchmark.py` helper's fixed 0–29 split is unsuitable here.
   If the policy is not yet a specified MARROW mechanism, do not claim a
   MARROW policy comparison.
7. **Evaluation and falsification.** Once a specific candidate exists,
   freeze code and train-only data before development/test access. Compare
   against paired official random control and train-only nearest-neighbor
   imitation; reproduce DRRN on the same task/version if its legacy stack can
   be isolated and its training recipe verified. Use all official test
   variations, multiple paired seeds, and treat variation—not seed-variation
   episodes—as the sampling unit. Obtain the exact official split from the
   pinned API's
   [variation-splitting implementation](https://github.com/allenai/ScienceWorld/blob/5d569f9e4ff43ab6242a3622f7e25f9bc367ccd1/simulator/src/main/scala/scienceworld/runtime/pythonapi/PythonInterface.scala#L169-L207);
   do not assume 0–13/14–20/21–29. Predeclare full-score success
   rate as the primary outcome, mean simulator score and completion as
   secondary outcomes, and invalid actions, step-limit truncations, and
   resource failures as safety outcomes. Require no increase in truncation or
   invalid-action rate versus paired random control. Estimate practical-gain
   thresholds from development variation-level variance only. Include
   action-list mismatch, split/version mismatch, outcome-label shuffling,
   memory/adaptation ablation, and repeated-run determinism checks. Falsify
   the MARROW-policy hypothesis if it does not improve the preregistered
   primary outcome over simple controls, if gains depend on non-training
   information, or if completion and safety regress.
8. **Decision.** No new policy or dependency is justified by this research
   card. The next implementation gate is first a reproducibility/compatibility
   assessment of the current ScienceWorld release versus the untagged upstream
   fixes, and a feasibility check for reproducing DRRN. Only after selecting
   an algorithm and pinning an untouched evaluation split should MARROW-specific
   integration be proposed. No cognitive capability claim follows from the
   prior heuristic result or a future baseline run.

**DRRN reproducibility feasibility (2026-12-02).** This was a source/runtime
audit only; no task episodes, models, or dependencies were run or installed.
The host has Python 3.14.10, Java 27, 12 logical CPUs, and about 16 GB RAM, but
no Python 3.8 executable, no installed `torch` or `sentencepiece`, and no
`nvidia-smi` command (GPU presence remains unknown). The reference pins
PyTorch 1.8.1 and SentencePiece 0.1.91, uses multiple ScienceWorld worker
processes, and its README's example uses 8 environments. Consequently it is
not reproducible in MARROW's current venv; do not install these packages into
the project environment. This is an environment mismatch, not proof that
DRRN cannot be run in a separate, provisioned legacy container.

The pinned DRRN `evaluate()` source also resets `total_score` inside its
episode loop, then returns `total_score / nb_episodes`; the returned average
therefore reflects only the final episode divided by the episode count, rather
than the mean of all evaluation scores
([source at pinned commit](https://github.com/cognitiveailab/drrn-scienceworld/blob/4ed890969f51d580985c83ca8ac22de4443a8343/drrn/train-scienceworld.py)).
The function separately returns the full `scoresOut` list, and the training
loop prints each entry. The faulty aggregate is used for TensorBoard logging;
source inspection found no evaluation-based checkpoint selection (checkpoints
are saved periodically). A reproduction harness should calculate the mean
from the returned per-episode rows and retain them, rather than describing
checkpoint selection as affected. The reference evaluates 10 randomly selected
development variations per call, not the full development split. The patched
harness now seeds Python, NumPy, PyTorch, replay sampling, and worker streams;
it selects training variations through seeded Python sampling, evaluates the
full fixed 300–449 development split once at the final step, and computes the
correct per-episode mean. The trainer requires launcher `PYTHONHASHSEED` to
match `--seed`. This seed protocol does not guarantee bitwise identity across
hardware, runtime versions, or Java-side behavior. Training-budget differences
from the paper's 100,000 steps per environment thread must be reported. At
this audit stage, training was deferred pending the train-only reset/step
smokes and a frozen budget; later entries record those results.

**Isolated-runtime and compatibility follow-up (2026-12-02).** A disposable
image now combines Python 3.8.20 (`python:3.8-slim` digest
`sha256:1d52838af602b4b5a831beb13a0e4d073280665ea7be7f69ce2382f29c5a613f`)
and Java 17.0.21 (Temurin image digest
`sha256:fd8fcfc0a08450cb9989b780d5c2d4e62d10d94bb7a0624e41d5431dc09fbaf9`).
The Python 3.8 x86-64 dependency graph is hash-locked in
`research/drrn/requirements.lock`; it uses CPU-only PyTorch 1.8.1, the
reference's SentencePiece 0.1.91, and ScienceWorld 1.2.3. A network-disabled
metadata-only preflight successfully imported the stack, started and shut down
the simulator, confirmed the task index mapping and 300/150/150 split, and did
not reset or step an episode. The patched `vec_env` task guard was separately
imported and exercised with mocked environments; no task reset, model
execution, training, or development/test outcome access occurred. The
preflight files and exact build commands are in `research/drrn/README.md`.

The preflight also established that the source is not API-compatible with the
selected simulator release: the pinned DRRN constructor call passes four
positional arguments, whereas ScienceWorld 1.2.3 accepts at most three;
`resetWithVariation` and `shutdown` are absent (the current API exposes
`load`/`reset` and `close`). A small, version-specific wrapper and source
patch now adapt construction/lifecycle and require the selected task name to
match the numeric index. The patch applies to the pinned commit, modified
files compile, and adapter plus mocked task-guard tests pass. No real
variation reset, multi-environment operation, training, or score reproduction
has been validated. This is still only a preflight environment, not yet a
reproduced DRRN baseline. At the pinned DRRN commit, `requirements.txt`
pins PyTorch 1.8.1 and SentencePiece 0.1.91 but leaves `scienceworld>=1.0.0`,
Py4J, and PyYAML unpinned. Its historical Dockerfile uses Python 3.7, installs
a default JRE, and later replaces the requirements' PyTorch 1.8.1 with CUDA
11.3 PyTorch 1.10.1; it is not a reproducible CPU recipe to reuse as-is. The
README's historical task table lists the selected task at index 10, while
runtime code indexes `ScienceWorldEnv.getTaskNames()`. ScienceWorld 1.2.3
instead maps index 10 to `grow-fruit` and the selected conductivity task to
index 28. Any reproduction must resolve and assert the task name before
starting an episode. Source adaptation, checkpoint, and compute requirements
remain unresolved. Phase 2 is in progress; the image and lock do not
constitute a reproduced baseline.

**Seed/evaluation harness update (2026-12-02).** The source patch rejects
test-set evaluation, validates a checked-in manifest containing all 150
official development variations against runtime metadata, runs that split
once at the final training step, and fixes the logged mean. A network-disabled
rebuild passed the metadata preflight, including the fixed-manifest check;
twelve adapter/helper tests and four mocked patched-source tests pass. The
source patch applies to a clean worktree at the pinned DRRN commit, and its
modified Python files parse. `environment_smoke.py`, `worker_smoke.py`, and
`agent_smoke.py` passed: two independent simulator instances reset/stepped,
two `VecEnv` workers reset/stepped/shut down, and a random-initialized DRRN
selected a legal action using the bundled tokenizer. Only training data was
touched, and reward/score was neither reported nor used; these are plumbing
tests, not benchmark results. The source tree is MIT-licensed and contains
the tokenizer artifacts (hashes recorded in `research/drrn/README.md`) but
no trained checkpoint. The paper's 100k-step protocol and the repository's
10k-step example differ; the authorized 10k-per-worker pilot below is
explicitly exploratory rather than a faithful paper reproduction. At the time
of this harness update, no model training or development/test episode had run.

**DRRN pilot preregistration (2026-12-02; frozen before training).** The
primary paper's Appendix C specifies eight environment threads at 100,000
steps per thread, episodes ending on a terminal state or after 100 steps,
DRRN embedding/hidden sizes of 128, learning rate `0.0001`, replay capacity
100,000, and priority fraction `0.50`; reported online RL results average five
seeds. Its evaluation samples ten test variations during training. These are
the published target, not the authorized pilot protocol
([Wang et al., EMNLP 2022](https://aclanthology.org/2022.emnlp-main.775/)).

Source inspection at pinned commit
`4ed890969f51d580985c83ca8ac22de4443a8343` found a material conflict:
`DRRN_Agent.observe` calls `memory.push(False, ...)` for every transition, and
the replay sampler with `priority_fraction=0.50` draws half its requested
batch from an empty prioritized buffer. Since a principled priority-labeling
rule is neither implemented nor specified by this checkout, the frozen pilot
uses the source default `priority_fraction=0.0` and full 64-transition batches
rather than introducing an unsupported algorithmic change
([agent source](https://github.com/cognitiveailab/drrn-scienceworld/blob/4ed890969f51d580985c83ca8ac22de4443a8343/drrn/drrn.py#L67-L70),
[replay source](https://github.com/cognitiveailab/drrn-scienceworld/blob/4ed890969f51d580985c83ca8ac22de4443a8343/drrn/memory.py#L69-L78)).

`research/drrn/pilot_protocol.json` freezes one seed (`20261202`), eight
workers × 10,000 steps (80,000 total), the 100-step cap, and one greedy
evaluation over all 150 ordered development variations after training. The
primary outcome is full-score rate; secondary outputs are mean/per-variation
score, environment done signals, and episodes reaching the step limit. The
test split is prohibited. Resource limits are eight CPUs, 5 GiB RAM plus at
most 2 GiB swap, and a 12-hour wall-time cap. The structured result writer
rejects incomplete, unordered, non-finite, or out-of-range records and
validates the simulator's full score range `[-100, 100]`. ScienceWorld 1.2.3
ends only when `moves > envStepLimit`; the adapter subtracts one from the
requested limit, and a train-only two-action check confirms the declared cap
is exact. V1 then hit a Docker OOM at the 5 GiB hard memory limit after 1,107
seconds (exit 137). The last buffered output entered step 64, but its completion
is unverified; no checkpoint or development evaluation was produced and the
test split remained untouched. The attempted partial run is excluded from all
performance claims.
`research/drrn/pilot_protocol_v2.json` records a manual restart from
initialization with the same seed and all scientific settings unchanged; only
the Docker memory ceiling increases to 7 GiB (9 GiB including swap). It
explicitly prohibits resuming, automatic retries, replacing the seed, or
evaluating partial results. V2 reached 131 buffered step-entry markers in
1,306 seconds, with no checkpoint or evaluation, and was intentionally stopped
before its fixed timeout after the user authorized a longer budget.
`research/drrn/pilot_protocol_v3.json` records that user-authorized extension
of wall time to 36 hours, changing no scientific settings or container
CPU/memory caps. V3 reached step-entry marker 1,496 after 11,666
training-runtime seconds with no checkpoint or evaluation, then was stopped
at the user's request to shorten the pilot. `research/drrn/pilot_protocol_v4.json`
freezes a user-directed 1,000-step-per-worker run (8,000 total), preserving the
same seed, code, training settings, and final evaluation over all 150
development variations. V4 starts from initialization; v1-v3 partial states
are excluded and the test split remains unopened. The v4 outcome is pending.
The source patch SHA-256 is
`2de78c0c5cd0159fde83de886efaa70333e944c7efdda1c98868db3b5bc630df`; the
development manifest SHA-256 is
`e936aa886f9996ce08cad95e377253cfa78a9392bfb3053e8f72fb7f125b89dc`.
Before running, the compatibility image's twelve helper tests, four mocked
source tests, clean-checkout patch application, source syntax check, and
trainer import pass. This remains an exploratory single-seed engineering
study; it cannot establish a reproduction, generalization, or cognition.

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
action choice; two structurally matching catalog-verified tasks induce typed-slot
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
short rollouts if successor states connect. Opt-in ScienceWorld records now
exercise the same transition schema; changing task variation correctly returns
unknown. Prediction support now counts at most one matching transition per
episode, avoiding within-episode repeated-action inflation; distinct episodes
may still be dependent or unrepresentative. Every consumed transition's key is
recomputed from its stored pre-state and action, so stale or forged key/action
pairs fail instead of entering model support. Legacy transitions without an
action are retained but excluded because their key cannot be independently
verified. The model does not generalize, represent causal interventions, or
validate predictions on a broad held-out stream.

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
discriminating observation; evaluation now verifies candidate statistics
against cited retained episodes before comparing later observations. Candidate
generation, training verification, and held-out scoring now use at most one
matching transition per episode, avoiding within-episode repeated-record
inflation. The experiment selector checks count/probability/source consistency
and derives information gain from counts instead of trusting a supplied score.
Episodes may still be dependent or unrepresentative. It does not produce
generalized abductive explanations or autonomously run safe experiments.
Repeated evaluation can reuse the same later observations, and no uncertainty
interval or multiplicity correction is reported, so the score is a descriptive
check rather than confirmatory evidence.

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
five-bin ECE are implemented. World-model calibration now uses at most one
same-key transition per episode to limit within-tick pseudoreplication;
episodes may still be dependent. Resolutions are unauthenticated and selected
by callers; confidence is not revised and sample coverage is narrow.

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

**Current insufficiency.** Partial: two distinct curated catalog cases with
matching action structure induce exact typed-slot routines. Sender-authored
goals cannot seed a procedure. No cross-structure transfer, optimization,
semantic preconditions, autonomous routine selection, or broad generalization
test exists.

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
observational hypotheses. Intervention summaries now count at most one matching
transition per episode, but remain descriptive; there are no designed
interventions or confound model, and logs cannot identify causal effects in
general. Varying pre-state features are reported as observed variation, not
confounders; the report explicitly leaves confounding unassessed.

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

**Current insufficiency.** Partial: a persistent sender store records sourced
claims, explicitly attributed goal labels, and caller-supplied agreement
outcomes with distinct source labels. The labels are not authenticated, and no
behavioral test demonstrates inference or prediction of another party's
beliefs/goals.

**Established work / reuse.** Bayesian inverse planning, interactive
partially-observable Markov decision processes, and multi-agent RL provide
formal models. [ToMnet](https://arxiv.org/abs/1802.07740) learns predictive
models of agents from behavior in simple gridworld populations; it does not
establish general human mental-state inference. [Decrypto](https://arxiv.org/abs/2506.20664)
provides an interactive game benchmark, while [MuMA-ToM](https://arxiv.org/abs/2408.12574)
evaluates multimodal beliefs and goals in embodied household scenarios. Reuse
these bounded benchmarks and belief-state methods; do not infer a real person's
inner state from text without calibrated uncertainty.

**MARROW gap and hypothesis.** The remaining component is task-scoped,
uncertainty-aware hypotheses that distinguish direct statements, observed
actions, and inference, plus behavioral predictions evaluated on held-out
interactive games. Existing source labels are references only; they neither
verify an outcome nor authenticate the sender. Hypothesis: represent only
task-relevant hypotheses with provenance and evaluate prediction on held-out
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
