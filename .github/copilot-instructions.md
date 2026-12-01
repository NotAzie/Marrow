# MARROW project guidance

## Research before implementation

The P0–P15 list is a research roadmap, not a software TODO list. A stated gap
does not imply that MARROW should implement a new system, nor that every
priority needs a novel component. MARROW's goal is to develop an original
cognitive architecture, not to reimplement standard AI infrastructure.

Before writing code for a roadmap problem, treat it as a systems-integration
problem first. Do not search for one project that claims to solve the entire
priority. Decompose it into technical capabilities, assess reuse at that
component level, and design the composition boundary:

1. Define the capability precisely and describe why MARROW's checked-in
   behavior is insufficient.
2. For each sub-capability, survey the current state of the art: relevant
   research papers, proven algorithms, mature open-source projects, and
   existing cognitive architectures. Verify sources and current project
   status; do not treat a name in an earlier survey as sufficient evidence.
3. Separate the subproblems already solved in relevant domains from the
   unsolved parts. Record assumptions, limitations, maintenance, licensing,
   interface, resource, and transfer constraints.
4. Compare alternatives, including the simplest baseline and the strongest
   task-matched mature approach; actively search for evidence against the
   preferred design.
5. Recommend reuse, integration, or adaptation with a concrete composition
   boundary, and state what remains specific to MARROW.
6. If proposing novel code, state the falsifiable hypothesis or mechanism,
   what is genuinely new, and an experiment with independent evaluation,
   controls, ablations, adversarial cases, primary/safety metrics, and a
   decision rule. Otherwise, recommend integration or no implementation.

Every implementation proposal must answer: **What is already solved by
existing research? What remains unsolved? What is MARROW contributing that is
new?** Record the assessment in the relevant research documentation before
implementation; consult [the roadmap's research gate](../marrow/RESEARCH_ROADMAP.md#using-this-roadmap)
and use its research-card template and [P0–P15 experimental agenda](../marrow/RESEARCH_ROADMAP.md#p0p15-experimental-agenda). Separate
established findings, engineering decisions, hypotheses, speculation, and
long-term goals. For each experiment, predeclare primary outcomes and safety
metrics; set numeric thresholds from pilot variance before confirmatory
evaluation, not after seeing results. Treat the first design as a hypothesis:
look for counterevidence, run the strongest relevant baseline, and report
negative or null results. Tests passing is necessary engineering evidence, not
proof that a cognitive capability was achieved.

Prefer established, well-tested open-source libraries, benchmarks, and
architectures when they fit the task. Verify current maintenance, license,
interfaces, assumptions, resource costs, and transfer limits before selecting
one. A project appearing in a survey is a candidate, not an automatic
dependency or proof of suitability. Do not rebuild standard infrastructure
for originality or convenience.

Implement a component from scratch only when no suitable implementation exists,
integration blocks the research objective, the new architecture is itself the
research contribution, or licensing/technical constraints prevent reuse.
Describe that reason and the bounded problem being solved before implementation.
When integrating, keep the MARROW-specific contribution in the adapter,
evaluation protocol, or genuinely novel cognitive behavior—not a duplicate
general-purpose algorithm.

Focus novel work on unresolved capabilities such as symbol grounding, adaptive
drives, autonomous hypothesis generation, concept formation, procedural skill
acquisition, long-term identity, self-modeling, open-ended learning, and
architectural self-improvement. Treat other capabilities as infrastructure
unless evidence shows a compelling research reason to replace existing work.

## Functional cognition and evidence

Optimize for greater cognitive autonomy through interaction with consequential
environments, not greater capability count, benchmark appearance, or
intelligence-signaling language. A capability exists only to the extent that
repeatable behavior demonstrates it in a stated domain. Never simulate a
capability's appearance and report it as the capability itself.

For each major capability, define observable behavior and maintain its status in
the evidence-linked scorecard using only `Absent`, `Emerging`, `Functional`,
`Robust`, or `Unknown`. `Unknown` is correct when evidence is insufficient;
`Absent` means implementation evidence establishes the mechanism is missing.
Every row must state direct evidence and limits. Stronger statuses require
stronger, repeated behavioral tests; test counts, fluent explanations, action
variety, and benchmark scores alone do not establish cognition. Keep tests
adversarial and include failures, negative results, and distribution shifts.

Preserve the distinction between observations, beliefs, assumptions,
hypotheses, predictions, memories, verified knowledge, and uncertainty.
Representations should change future action, and action consequences should
change future representations. Treat hypotheses as provisional, actively seek
counterevidence before acceptance, and reward measured correction rather than
confidence or initial correctness. Consequences can update beliefs only through
an explicit, evidence-backed resolution process; prediction accuracy is not
itself truth.

Treat drives, affect, and choice as functional mechanisms with measurable
effects: show how internal state changes decisions, how decisions change later
state, and whether that loop improves independently evaluated outcomes without
violating safety constraints. Do not describe scripted labels as emotion or
fixed preferences as value formation. Prefer goals that arise from internally
maintained state, but report when their rules, choices, or evaluation remain
externally authored.

Keep phenomenal consciousness, qualia, sentience, lived subjective emotion,
and metaphysical free will open and unclaimed. Functional analogues such as
internal-state representation or autonomous choice must be operationally
defined and reported separately; no behavioral result licenses a claim of
subjective experience.

## Evidence and safety

Do not equate an integrated tool, passing component tests, or a benchmark score
with a solved cognitive capability. State the operating domain, assumptions,
limitations, and independent evidence. Keep the system's claims about
consciousness and subjective experience within the evidence recorded by the
project.

Before changing architecture or adding a dependency, consult the current
research and implementation evidence:

- [Integration map](../marrow/INTEGRATION_MAP.md) for capability-level reuse
  candidates, composition seams, and remaining gaps.
- [Research roadmap](../marrow/RESEARCH_ROADMAP.md) for established approaches
  and MARROW-specific hypotheses.
- [Problem map](../marrow/PROBLEM_MAP.md) and [status](../marrow/STATUS.md) for
  checked-in behavior, dependencies, and verification evidence.

Update the directly relevant documentation when an integration decision or
capability claim changes.
