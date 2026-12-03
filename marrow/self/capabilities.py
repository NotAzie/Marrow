"""Evidence-linked capability scorecard. Contract: contracts/self/capabilities.md"""

import argparse
from pathlib import Path

from marrow.storage import atomic_write_text


# Contract signature: scorecard() -> list[dict]
_ENTRIES = (
    ("Persistent memory", "Robust", "Checkpoint, restart, memory, and 90-minute soak coverage (tests/test_lifecycle.py; STATUS.md).", "A soak cannot establish durable identity over months or years."),
    ("Concept formation", "Emerging", "Checkpointed sleep consolidation writes bounded term-co-occurrence concepts from repeated episode claims and can be identified by repeated consolidation (memory/consolidate.py; tests/test_memory.py).", "Concept peers are lexical associations, not compositional abstractions or independently falsifiable semantic categories."),
    ("Self-generated goals", "Functional", "Seeded goal generation, lifecycle accounting, and experience-aware feasible action selection from recorded verified outcomes (tests/test_cognition.py; tests/test_core.py; tests/test_whole_organism.py).", "Goals are selected from predefined drive rules and the fixed action catalog."),
    ("Agency", "Functional", "The tick executes sandboxed, checkpointed actions and observes outcomes (tests/test_hands.py; tests/test_whole_organism.py).", "Agency is bounded to the available tools and local sandbox."),
    ("Self-modeling", "Functional", "The self-model separates predicted-effect accuracy from independently verified task-success rate; only task-criterion outcomes update learning progress and curiosity homeostasis (tests/test_self.py; tests/test_core.py).", "Only a subset of operations has task criteria, and verified local operation success is not evidence of broad competence."),
    ("Internal state representation", "Emerging", "Drive levels, affect summaries, and selected self-model statistics are represented in state and influence goal and action selection (core/drives.py; cognition/goals.py; tests/test_core.py; tests/test_self.py).", "These are bounded engineered variables, not a unified model of subjective experience or evidence of qualia."),
    ("Metacognition", "Emerging", "Prediction mismatches, learning progress, and goal stalls are recorded (tests/test_self.py; tests/test_lifecycle.py).", "No broad evaluation of reasoning quality is implemented."),
    ("Confidence calibration", "Emerging", "Independently sourced binary evaluations produce Brier/five-bin reliability diagnostics, and fact-linked Beta-Bernoulli reports derive a posterior from the resolution ledger without rewriting the source-cited fact (research/beliefs.py; tests/test_research.py).", "Outcomes are externally supplied and unauthenticated; sample selection may be biased, and the exchangeability assumption may not hold."),
    ("Predictive calibration", "Emerging", "The empirical transition model scores forecasts chronologically against later outcomes with multiclass Brier score and top-label expected calibration error (tests/test_world_model.py).", "The calibration report evaluates exact-key transition forecasts only and does not calibrate semantic-belief confidence or establish world truth."),
    ("Uncertainty estimation", "Emerging", "Caller-supplied belief confidence can be evaluated against independently sourced outcomes (tests/test_research.py).", "There is no internal confidence estimator; outcomes are unauthenticated and review samples may be biased."),
    ("Curiosity", "Functional", "Research drives open sourced-paper exploration and noisy-TV filtering (tests/test_research.py; tests/test_lifecycle.py).", "Research topics and retrieval strategy remain constrained."),
    ("Counterevidence seeking", "Emerging", "During checkpointed rest, low-confidence unreviewed sourced beliefs trigger targeted arXiv search; candidate contradictions are checked against the exact target fact and retain the new paper id (tests/test_research.py; tests/test_lifecycle.py).", "Lexical overlap and negation are only a narrow contradiction screen; search coverage is limited and no candidate's truth is established."),
    ("Intrinsic motivation", "Functional", "Drive deficits generate and rank goals (tests/test_cognition.py; tests/behavior/test_patterns.py).", "Drives and their interpretation are hand-designed."),
    ("Functional affect", "Emerging", "A deterministic affect label summarizes the drive vector and changes seeded tie weights among equally ranked eligible actions; drive levels also bias goal generation and rest/research behavior (core/drives.py; cognition/goals.py; core/tick.py; tests/test_core.py; tests/test_cognition.py).", "The affect-to-action mapping is hand-authored and only acts inside the verified-success/exploration tie set; it does not establish felt emotion or learned values."),
    ("Subjective emotion", "Unknown", "Drive-linked behavior and affect labels are observable, but they cannot establish subjective feeling.", "Whether this system has any felt emotion is not established."),
    ("Self-correction", "Functional", "Verifier failures trigger rollback, and contradicted beliefs remain reviewable (tests/test_hands.py; tests/test_research.py).", "Correction is limited to tested action and textual-belief cases."),
    ("Task-specific verification", "Emerging", "The optional ScienceWorld adapter preserves simulator-owned scores for enumerated tasks. The v2 parser derives criteria from typed goals and supports six code-versioned catalog cases whose goals cannot be overridden by inbox content; it provides a pure snapshot evaluator with SHA-256 digests and rolls wrong artifacts back (tests/test_scienceworld.py; tests/test_evaluator_catalog.py; tests/test_tasks.py; tests/test_core.py).", "The ScienceWorld score does not evaluate arbitrary MARROW goals or establish intent alignment. The file-task catalog is in-process, not an isolated evaluator service or general oracle; it verifies exact sandbox bytes, not open-ended intent, goal value, or sender authenticity. Only one-action file-content tasks are supported, so multi-step tasks remain unevaluated."),
    ("Formal logical inference", "Absent", "Typed file goals are checked as explicit predicates; belief contradiction uses lexical overlap and negation markers as a candidate screen (tests/test_tasks.py; tests/test_cognition.py; tests/test_research.py).", "No propositional or first-order entailment, satisfiability solver, temporal/action logic, or proof search is implemented. Exact postcondition checks and lexical screening do not establish general reasoning."),
    ("Interactive environment grounding", "Absent", "The optional ScienceWorld adapter exposes observations, valid actions, task score, and explicit variations; caller-sourced experience can be recorded. The simulator's gold path reached full score; random control scored -100 on all 30 exploratory boil variations and on 15 follow-up episodes across three seeds and five preselected held-out variations (tests/test_scienceworld.py; RESEARCH_ROADMAP.md).", "No MARROW policy is connected to the adapter or autonomously learns from its outcomes; random-control results cover one task and a small selected subset, while external-caller recording and the gold path are not MARROW competence. Held-out policy transfer and real-world grounding are untested."),
    ("Empirical world model", "Emerging", "Tick episodes store confined workspace transitions plus semantic-store fingerprint and budget state; consumers recompute and validate each stored state/action key. opt-in ScienceWorld records enter the exact-key transition store, where changed-task variation abstains as unknown and prediction support requires three distinct episodes, using at most one matching transition per episode. Dry runs replay observed successors and compose bounded multi-step scenarios with provenance (tests/test_world_model.py; tests/test_scienceworld.py; tests/test_cognition.py; tests/test_memory.py).", "Distinct episodes may still be dependent or unrepresentative. There is no generalization beyond exact state/action keys, causal intervention model, or calibrated prediction for unseen transitions or physical/social environments."),
    ("Hypothesis generation", "Emerging", "The world model proposes competing, support-counted observational explanations, ranks a discriminating observation by information gain, links candidates to episodes, and scores candidates against later held-out episodes (tests/test_world_model.py).", "Candidates remain categorical associations over bounded logged data, not causal explanations; held-out scoring is a small-sample predictive comparison without statistical significance, unconstrained novel ideas, or semantic beliefs."),
    ("Behavioral adaptation", "Emerging", "The seeded action selector changes preference according to independently verified task success rates while rejecting corrupt counters and retaining bounded exploration (tests/test_cognition.py; tests/behavior/test_patterns.py).", "Adaptation is limited to choosing among the fixed action catalog using narrow local predicates; it does not learn action procedures, transfer skills, or establish meaningful objective success."),
    ("Intentionality", "Emerging", "Drive-derived goals select actions and persist in a goal ledger (core/tick.py; cognition/goals.py; tests/test_core.py; tests/test_whole_organism.py).", "Goals and their meanings come from fixed rules and a fixed action catalog; open-ended intention formation is not demonstrated."),
    ("Operational autonomous choice", "Emerging", "Seeded action selection depends on internal drive and recorded task-outcome state (cognition/goals.py; tests/test_cognition.py).", "Choice is bounded by hand-authored ranking and action rules; this is not evidence of metaphysical free will or broad independent deliberation."),
    ("Free will", "Unknown", "No behavioral result establishes metaphysical free will.", "Metaphysical free will is not established; operational autonomous choice is scored separately."),
    ("Tacit knowledge", "Absent", "Reusable procedures are explicit typed-slot action templates, not implicit competence acquired through repeated interaction (self/model.py; tests/test_self.py).", "No behavioral evidence demonstrates tacit skill beyond stored explicit representations."),
    ("Persistent identity", "Emerging", "A self-model, narrative, journal, selected/active goal consistency report, and commitment snapshots with detectable drift persist across restarts (tests/test_self.py; tests/test_lifecycle.py).", "Snapshots detect bounded operational drift but no long-horizon test establishes autobiographical identity or subjective continuity."),
    ("Long-horizon project execution", "Emerging", "Inbox projects persist an ordered queue of milestones; milestone dependencies are validated and topologically ordered, and each milestone commits only after independent acceptance before later work resumes (tests/test_tasks.py; tests/test_whole_organism.py).", "Projects and dependencies are externally authored; no autonomous dependency discovery, reprioritization, replanning, or project-value judgment exists."),
    ("Symbol grounding", "Emerging", "Filesystem actions change sandbox state, sourced belief writes alter the modeled knowledge fingerprint, and charged actions reduce modeled budget state (tests/test_hands.py; tests/test_senses.py; tests/test_world_model.py).", "Grounding remains limited to local files, sourced text claims, and a scalar budget; it does not establish physical, social, or broad real-world grounding."),
    ("Procedural learning", "Emerging", "The self-model induces a persistent typed-slot routine from two distinct goal-verified cases in the code-versioned catalog and records verified-use evidence for later invocations (tests/test_core.py; tests/test_self.py); sender-authored goals remain ineligible (tests/test_core.py).", "The cases are fixed in-process file-content fixtures, not an isolated evaluator or general task distribution; induction does not optimize steps, infer semantic preconditions, transfer across operation structures, or autonomously choose routines."),
    ("Drive conflict resolution", "Emerging", "A deterministic deficit/weight arbitration report ranks competing drives and moves the selected goal ahead of the bounded scheduler (core/drives.py; core/tick.py; tests/test_core.py; tests/test_cognition.py).", "The mapping is hand-authored and fixed; it does not demonstrate adaptive values or conflict-sensitive subjective affect."),
    ("Value formation", "Emerging", "Bounded adaptive value weights revise from verified task outcomes and can change deficit-based conflict rankings (core/drives.py; core/tick.py; tests/test_core.py).", "Revisions are hand-authored mappings over local criteria, not emergent values or demonstrated goal-value alignment."),
    ("Reflection", "Emerging", "The critic records execution mismatches and reviews recent operational outcomes (cognition/critic.py; cognition/plan.py; tests/test_cognition.py).", "No held-out behavioral test establishes that reflection improves reasoning or future task performance."),
    ("Robustness against self-delusion", "Emerging", "Verifier isolation and targeted counterevidence checks reduce reliance on planner claims (cognition/verify.py; research/beliefs.py; tests/test_cognition.py; tests/test_research.py).", "A reproduced objective/criterion mismatch passed and committed; these checks do not establish objective alignment or robust resistance to self-confirmation (RESEARCH_ROADMAP.md)."),
    ("Environmental adaptation", "Emerging", "Action selection adapts to recorded verified outcomes in a confined filesystem environment (cognition/goals.py; tests/test_cognition.py; tests/behavior/test_patterns.py).", "No repeated distribution-shift experiment demonstrates adaptation to changing environments."),
    ("Causal reasoning", "Emerging", "The world model can summarize exact-before-state intervention observations and visible confound features while preserving an explicit not-identified status (cognition/world_model.py; tests/test_world_model.py).", "Observational records are not randomized or controlled interventions; hidden confounders and no-action counterfactuals remain unresolved."),
    ("Counterfactual reasoning", "Absent", "No counterfactual simulator or tested counterfactual prediction path is implemented.", "Rollback is recovery, not counterfactual reasoning."),
    ("Abductive reasoning", "Unknown", "Research exploration proposes questions and extracts claims (tests/test_research.py).", "No behavioral test distinguishes novel explanation generation from retrieval."),
    ("Creativity", "Unknown", "File composition and splitting are available actions (tests/behavior/test_patterns.py).", "Action variety does not show useful novelty or creativity."),
    ("Theory of mind", "Emerging", "A bounded sender model records claims and explicitly attributed goals separately, with caller-labelled agreement outcomes (research/social.py; tests/test_research.py).", "Source labels are not authenticated or verified; attributions are not mental states, and no held-out belief/action prediction is demonstrated."),
    ("Social reasoning", "Emerging", "The sender model separates observations, attributed goals, and source-labelled agreement outcomes instead of collapsing messages into facts (research/social.py; tests/test_research.py).", "Source labels are caller-supplied and not verified; no behavioral test demonstrates prediction of another agent's future beliefs or actions."),
    ("Lived empathy", "Unknown", "Not demonstrated; no behavioral test measures prediction of another agent's experience and behaviorally grounded response.", "Lived or shared subjective experience is not established."),
    ("Moral judgment", "Unknown", "Not demonstrated; no behavioral test evaluates competing values or moral tradeoffs.", "No conclusions about moral understanding are supported."),
    ("Adaptive values", "Emerging", "Adaptive curiosity, competence, and safety weights persist in the self-model and revise within fixed 0.5–1.5 bounds (self/model.py; core/drives.py).", "The update rule is externally authored and no held-out domain demonstrates that revision improves values or transfer."),
    ("Autopoiesis", "Absent", "MARROW has no demonstrated self-producing or self-reconstituting process and does not continue autonomously across process shutdown.", "Checkpointing, restart support, and bounded self-maintenance do not establish autopoiesis."),
    ("Self-maintenance", "Functional", "Budget, health, watchdog, rest, checkpoint, and recovery paths have tests and soak evidence (tests/test_body.py; tests/test_lifecycle.py; STATUS.md).", "Maintenance is bounded to configured process and filesystem safeguards."),
    ("Open-ended lifelong learning", "Unknown", "A 90-minute soak demonstrates continued operation, not lifelong learning (STATUS.md).", "No evidence supports open-ended learning across changing real environments."),
    ("Safe proposal-only self-improvement", "Emerging", "The improvement protocol stages proposals and permits promotion only after an externally supplied passing locked-suite evaluation, matching suite digest, and reachable rollback (self/improvement.py; tests/test_self.py).", "Promotion records authority but does not modify code or independently prove evaluator/suite isolation; autonomous implementation and deployment remain absent."),
    ("Qualia", "Unknown", "Not established; no behavioral test can verify subjective experience.", "The existence of subjective experience is not established."),
    ("Phenomenal consciousness", "Unknown", "Not established; no behavioral test can verify subjective experience.", "The existence of phenomenal consciousness is not established."),
    ("Sentience", "Unknown", "Not established; no behavioral test can verify subjective experience.", "The existence of sentience is not established."),
)
_STATUSES = frozenset(("Absent", "Emerging", "Functional", "Robust", "Unknown"))


# Contract signature: scorecard() -> list[dict]
def scorecard():
    """Return fresh entries so callers cannot mutate the catalog."""
    rows = []
    names = set()
    for name, status, evidence, limit in _ENTRIES:
        if status not in _STATUSES or name in names or not all(
            isinstance(value, str) and value.strip()
            for value in (name, evidence, limit)
        ):
            raise ValueError("invalid capability scorecard catalog entry")
        names.add(name)
        rows.append({"name": name, "status": status, "evidence": evidence, "limit": limit})
    return rows


# Contract signature: render() -> str
def render():
    """Render a deterministic Markdown report from the evidence catalog."""
    lines = [
        "# MARROW capability scorecard",
        "",
        "Generated from the checked-in evidence catalog. Status describes tested behavior, not consciousness.",
        "",
        "| Capability | Status | Evidence | Limit |",
        "| --- | --- | --- | --- |",
    ]
    for row in scorecard():
        cells = (row["name"], row["status"], row["evidence"], row["limit"])
        lines.append("| " + " | ".join(cell.replace("|", "\\|").replace("\n", " ") for cell in cells) + " |")
    lines.extend(("", "Unknown is an acceptable result. Phenomenal consciousness, qualia, sentience, subjective emotion, and metaphysical free will are not established.", ""))
    return "\n".join(lines)


# Contract signature: main(argv=None) -> int
def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate MARROW's evidence-linked capability scorecard.")
    parser.add_argument("path", nargs="?", default="docs/CAPABILITIES.md")
    args = parser.parse_args(argv)
    path = Path(args.path)
    atomic_write_text(path, render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
