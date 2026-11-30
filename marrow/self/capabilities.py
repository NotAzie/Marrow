"""Evidence-linked capability scorecard. Contract: contracts/self/capabilities.md"""

import argparse
from pathlib import Path


# Contract signature: scorecard() -> list[dict]
_ENTRIES = (
    ("Persistent memory", "Robust", "Checkpoint, restart, memory, and 90-minute soak coverage (tests/test_lifecycle.py; STATUS.md).", "A soak cannot establish durable identity over months or years."),
    ("Self-generated goals", "Functional", "Seeded goal generation, lifecycle accounting, and experience-aware feasible action selection from recorded verified outcomes (tests/test_cognition.py; tests/test_core.py; tests/test_whole_organism.py).", "Goals are selected from predefined drive rules and the fixed action catalog."),
    ("Agency", "Functional", "The tick executes sandboxed, checkpointed actions and observes outcomes (tests/test_hands.py; tests/test_whole_organism.py).", "Agency is bounded to the available tools and local sandbox."),
    ("Self-modeling", "Functional", "The self-model separates predicted-effect accuracy from independently verified task-success rate; only task-criterion outcomes update learning progress and curiosity homeostasis (tests/test_self.py; tests/test_core.py).", "Only a subset of operations has task criteria, and verified local operation success is not evidence of broad competence."),
    ("Metacognition", "Emerging", "Prediction mismatches, learning progress, and goal stalls are recorded (tests/test_self.py; tests/test_lifecycle.py).", "No broad evaluation of reasoning quality is implemented."),
    ("Confidence calibration", "Emerging", "Independently sourced binary evaluations of beliefs produce Brier and five-bin reliability diagnostics without rewriting the original fact (research/beliefs.py; tests/test_research.py).", "Outcomes are externally supplied and unauthenticated; sample selection may be biased, and diagnostics do not revise future confidence estimates."),
    ("Predictive calibration", "Emerging", "The empirical transition model scores forecasts chronologically against later outcomes with multiclass Brier score and top-label expected calibration error (tests/test_world_model.py).", "The calibration report evaluates exact-key transition forecasts only and does not calibrate semantic-belief confidence or establish world truth."),
    ("Uncertainty estimation", "Emerging", "Caller-supplied belief confidence can be evaluated against independently sourced outcomes (tests/test_research.py).", "There is no internal confidence estimator; outcomes are unauthenticated and review samples may be biased."),
    ("Curiosity", "Functional", "Research drives open sourced-paper exploration and noisy-TV filtering (tests/test_research.py; tests/test_lifecycle.py).", "Research topics and retrieval strategy remain constrained."),
    ("Counterevidence seeking", "Emerging", "During checkpointed rest, low-confidence unreviewed sourced beliefs trigger targeted arXiv search; candidate contradictions are checked against the exact target fact and retain the new paper id (tests/test_research.py; tests/test_lifecycle.py).", "Lexical overlap and negation are only a narrow contradiction screen; search coverage is limited and no candidate's truth is established."),
    ("Intrinsic motivation", "Functional", "Drive deficits generate and rank goals (tests/test_cognition.py; tests/behavior/test_patterns.py).", "Drives and their interpretation are hand-designed."),
    ("Functional affect", "Emerging", "A deterministic affect label summarizes the drive vector and changes seeded tie weights among equally ranked eligible actions; drive levels also bias goal generation and rest/research behavior (core/drives.py; cognition/goals.py; core/tick.py; tests/test_core.py; tests/test_cognition.py).", "The affect-to-action mapping is hand-authored and only acts inside the verified-success/exploration tie set; it does not establish felt emotion or learned values."),
    ("Subjective emotion", "Unknown", "Drive-linked behavior and affect labels are observable, but they cannot establish subjective feeling.", "Whether this system has any felt emotion is not established."),
    ("Self-correction", "Functional", "Verifier failures trigger rollback, and contradicted beliefs remain reviewable (tests/test_hands.py; tests/test_research.py).", "Correction is limited to tested action and textual-belief cases."),
    ("Task-specific verification", "Emerging", "The verifier checks sandboxed read/list/grep/diff observations against current state, verifies extracted claim spans against unchanged PDF or text sources, checks final write/compose/append bytes and delete/move/mkdir outcomes, validates file splits against pre-action source bytes, re-executes declared run_test checks, compares research reports with detached fact-id and counterevidence snapshots without planner context, and executes externally authored task contracts from the inbox only when every declared step has matching acceptance-predicate coverage (tests/test_cognition.py; tests/test_core.py; tests/test_tasks.py; tests/test_lifecycle.py).", "It verifies narrow filesystem semantics and supplied predicates, not objective value, sender authenticity, source authenticity, or claim truth; autonomous goals still lack externally grounded task specifications."),
    ("Empirical world model", "Emerging", "Tick episodes store confined workspace transitions plus semantic-store fingerprint and budget state; dry runs query exact-support outcomes, replay observed successors, and compose bounded multi-step scenarios with provenance (tests/test_world_model.py; tests/test_cognition.py; tests/test_memory.py).", "No generalization beyond exact state/action keys, no causal intervention model, no calibrated predictions, and no prediction for unseen transitions or physical/social environments."),
    ("Hypothesis generation", "Emerging", "The world model proposes competing, support-counted observational explanations when a before-state feature separates outcomes for an exact action, links each candidate to episodes, gives a discriminating observation to collect, and scores candidates against later held-out episodes using a same-sample baseline (tests/test_world_model.py).", "Candidates remain categorical associations over bounded logged data, not causal explanations; held-out scoring is a small-sample predictive comparison without statistical significance, unconstrained novel ideas, or semantic beliefs."),
    ("Behavioral adaptation", "Emerging", "The seeded action selector changes preference according to independently verified task success rates for each operation while retaining a bounded exploration band (tests/test_cognition.py; tests/behavior/test_patterns.py).", "Adaptation is limited to choosing among the fixed action catalog using narrow local predicates; it does not learn action procedures, transfer skills, or establish meaningful objective success."),
    ("Persistent identity", "Emerging", "A self-model, narrative, and journal persist across restarts (tests/test_self.py; tests/test_lifecycle.py).", "No long-horizon identity consistency test exists."),
    ("Long-horizon project execution", "Emerging", "Inbox projects persist an ordered queue of milestones; each milestone commits only after independent acceptance and later work resumes on following ticks (tests/test_tasks.py; tests/test_whole_organism.py).", "Milestones are externally authored and linearly ordered; the system does not generate dependency graphs, revise project plans, or judge project value."),
    ("Symbol grounding", "Emerging", "Filesystem actions change sandbox state, sourced belief writes alter the modeled knowledge fingerprint, and charged actions reduce modeled budget state (tests/test_hands.py; tests/test_senses.py; tests/test_world_model.py).", "Grounding remains limited to local files, sourced text claims, and a scalar budget; it does not establish physical, social, or broad real-world grounding."),
    ("Procedural learning", "Emerging", "Two distinct, independently accepted task episodes with identical operation/argument type structure induce a persistent parameterized action-sequence routine; new invocations bind typed scalar slots and still require fresh acceptance predicates (tests/test_self.py; tests/test_tasks.py; tests/test_core.py).", "Induction is exact structural matching over external task examples; it does not optimize steps, infer semantic preconditions, transfer across operation structures, or autonomously choose routines."),
    ("Causal reasoning", "Absent", "No causal model or intervention-based learner is implemented.", "Action and outcome logging alone does not establish causal reasoning."),
    ("Counterfactual reasoning", "Absent", "No counterfactual simulator or tested counterfactual prediction path is implemented.", "Rollback is recovery, not counterfactual reasoning."),
    ("Abductive reasoning", "Unknown", "Research exploration proposes questions and extracts claims (tests/test_research.py).", "No behavioral test distinguishes novel explanation generation from retrieval."),
    ("Creativity", "Unknown", "File composition and splitting are available actions (tests/behavior/test_patterns.py).", "Action variety does not show useful novelty or creativity."),
    ("Theory of mind", "Unknown", "Not demonstrated; no behavioral test or agent model exists.", "No conclusions about social understanding are supported."),
    ("Empathy", "Unknown", "Not demonstrated; no behavioral test measures prediction of another agent's experience.", "No conclusions about lived experience are supported."),
    ("Moral judgment", "Unknown", "Not demonstrated; no behavioral test evaluates competing values or moral tradeoffs.", "No conclusions about moral understanding are supported."),
    ("Adaptive values", "Absent", "Drive weights and value rules are fixed by implementation; no tested experience-based revision exists.", "A change in drive level is not value formation."),
    ("Self-maintenance", "Functional", "Budget, health, watchdog, rest, checkpoint, and recovery paths have tests and soak evidence (tests/test_body.py; tests/test_lifecycle.py; STATUS.md).", "Maintenance is bounded to configured process and filesystem safeguards."),
    ("Open-ended lifelong learning", "Unknown", "A 90-minute soak demonstrates continued operation, not lifelong learning (STATUS.md).", "No evidence supports open-ended learning across changing real environments."),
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
    lines.extend(("", "Unknown is an acceptable result. Qualia, phenomenal consciousness, and sentience are not established.", ""))
    return "\n".join(lines)


# Contract signature: main(argv=None) -> int
def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate MARROW's evidence-linked capability scorecard.")
    parser.add_argument("path", nargs="?", default="docs/CAPABILITIES.md")
    args = parser.parse_args(argv)
    path = Path(args.path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
