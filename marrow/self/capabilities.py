"""Evidence-linked capability scorecard. Contract: contracts/self/capabilities.md"""

import argparse
from pathlib import Path

from marrow.storage import atomic_write_text


# Contract signature: scorecard() -> list[dict]
_ENTRIES = (
    ("Persistent memory", "Robust", "Checkpoint, restart, memory, and 90-minute soak coverage (tests/test_lifecycle.py; STATUS.md).", "A soak cannot establish durable identity over months or years."),
    ("Concept formation", "Emerging", "Checkpointed sleep consolidation writes term-co-occurrence concepts, and the EPCP MDL abstractor discovers minimal predictive-equivalence feature subsets that transfer across regime shifts (memory/consolidate.py; epistemic/abstraction.py; tests/test_memory.py; tests/test_epistemic_architecture.py).", "MDL compression selects among supplied factored predicates; open-ended predicate invention from raw unstructured text remains absent."),
    ("Self-generated goals", "Functional", "Seeded goal generation, lifecycle accounting, and experience-aware feasible action selection from recorded verified outcomes (tests/test_cognition.py; tests/test_core.py; tests/test_whole_organism.py).", "Goals are selected from predefined drive rules and the fixed action catalog."),
    ("Agency", "Functional", "The tick executes sandboxed, checkpointed actions and observes outcomes (tests/test_hands.py; tests/test_whole_organism.py).", "Agency is bounded to the available tools and local sandbox."),
    ("Self-modeling", "Functional", "The self-model separates predicted-effect accuracy from independently verified task-success rate; only task-criterion outcomes update learning progress and curiosity homeostasis (tests/test_self.py; tests/test_core.py).", "Only a subset of operations has task criteria, and verified local operation success is not evidence of broad competence."),
    ("Internal state representation", "Emerging", "Drive levels, affect summaries, and selected self-model statistics are represented in state and influence goal and action selection (core/drives.py; cognition/goals.py; tests/test_core.py; tests/test_self.py).", "These are bounded engineered variables, not a unified model of subjective experience or evidence of qualia."),
    ("Metacognition", "Emerging", "Prediction mismatches, learning progress, and goal stalls are recorded (tests/test_self.py; tests/test_lifecycle.py).", "No broad evaluation of reasoning quality is implemented."),
    ("Confidence calibration", "Emerging", "Independently sourced binary evaluations produce Brier/five-bin reliability diagnostics, and `BOCPDTrustEngine` combines exact Adams-MacKay Beta-Bernoulli run-length change-point inference with Phi collusion de-weighting across adversarial (0.0268 Brier / 0.0521 ECE vs stationary 0.0784 / 0.0783), single-source gradual drift (0.1307 vs 0.2281), and oscillatory (0.1948 vs 0.2316 streak / 0.2595 stationary) regimes (research/beliefs.py; epistemic/beliefs_v2.py; research/unified_cognition_experiment.py; tests/test_epistemic_architecture.py).", "External outcomes in research/beliefs.py remain unauthenticated, BayesianBeliefEngine assumes stationary source accuracy, and one-shot hard sleeper flips still give a slight raw-Brier edge to hard reset heuristics (0.0248 vs 0.0268)."),
    ("Predictive calibration", "Emerging", "Both the exact-key transition model and factored EPCP hypothesis engine score forecasts strictly prequentially with NLL, Brier score, and ECE while adjusting support by distinct episodes (tests/test_world_model.py; tests/test_epistemic_architecture.py).", "Prequential transition scoring does not calibrate semantic-belief confidence or establish world truth under unmodeled distribution shifts."),
    ("Uncertainty estimation", "Emerging", "Both the hypothesis engine and Bayesian belief engine abstain (`unknown`) below minimum episode-clustered support or above entropy bounds, and caller-supplied belief confidence can be evaluated against independently sourced outcomes (epistemic/hypotheses.py; tests/test_research.py; tests/test_epistemic_architecture.py).", "There is no internal confidence estimator for legacy beliefs; abstention thresholds are engineered hyperparameters and review samples may be biased."),
    ("Curiosity", "Functional", "Research drives open sourced-paper exploration and noisy-TV filtering (tests/test_research.py; tests/test_lifecycle.py).", "Research topics and retrieval strategy remain constrained."),
    ("Counterevidence seeking", "Emerging", "During checkpointed rest, low-confidence unreviewed sourced beliefs trigger targeted arXiv search; candidate contradictions are checked against the exact target fact and retain the new paper id (tests/test_research.py; tests/test_lifecycle.py).", "Lexical overlap and negation are only a narrow contradiction screen; search coverage is limited and no candidate's truth is established."),
    ("Intrinsic motivation", "Functional", "Drive deficits generate and rank goals, and the EPCP planner trades off expected utility against shrinkage-gated Expected Information Gain (tests/test_cognition.py; tests/behavior/test_patterns.py; tests/test_epistemic_architecture.py).", "Drives and epistemic trade-off weights are bounded engineered objectives."),
    ("Functional affect", "Emerging", "A deterministic affect label summarizes the drive vector and changes seeded tie weights among equally ranked eligible actions; drive levels also bias goal generation and rest/research behavior (core/drives.py; cognition/goals.py; core/tick.py; tests/test_core.py; tests/test_cognition.py).", "The affect-to-action mapping is hand-authored and only acts inside the verified-success/exploration tie set; it does not establish felt emotion or learned values."),
    ("Subjective emotion", "Unknown", "Drive-linked behavior and affect labels are observable, but they cannot establish subjective feeling.", "Whether this system has any felt emotion is not established."),
    ("Self-correction", "Functional", "Verifier failures trigger rollback, and contradicted beliefs remain reviewable (tests/test_hands.py; tests/test_research.py).", "Correction is limited to tested action and textual-belief cases."),
    ("Task-specific verification", "Emerging", "The optional ScienceWorld adapter preserves simulator-owned scores for enumerated tasks, CodeArena executes detached hidden Python test suites, and the v2 parser derives criteria from typed goals and supports six code-versioned catalog cases whose goals cannot be overridden by inbox content with rollback (tests/test_scienceworld.py; tests/test_evaluator_catalog.py; tests/test_tasks.py; tests/test_epistemic_architecture.py).", "The file-task catalog is in-process, not an isolated evaluator service or general oracle; it verifies exact sandbox bytes, not open-ended intent, goal value, or sender authenticity, and legacy inbox tasks support only one-step files."),
    ("Formal logical inference", "Emerging", "Z3 SMT verification checks learned causal hazard axioms and partial-observability action safety (`safe`/`unsafe`/`unknown`) alongside typed file-goal predicates (epistemic/causal.py; tests/test_epistemic_architecture.py).", "Z3 safety checking covers formalized causal hazard constraints, not open-domain natural language entailment or arbitrary program verification."),
    ("Interactive environment grounding", "Emerging", "CognitiveOrganism acts via unified (`UnifiedWorldModel` + `UnifiedActiveInferencePlanner`) and `--epcp` across unseen CatalystLab (unified 86.67 mean / 93.33% solved / 0% destroyed vs hardcoded epcp -26.67, p=2.9e-5), CausalLab (unified 86.67 / 93.33% vs thompson 26.67, p=0.0046; 100% parity with epcp 86.67), isolated CodeArena (python -B -E -s + RLIMIT, unified 51.67 / 70.0% vs thompson -80.0, p=0.0; epcp 20.0), BOCPD SocialArena, and ScienceWorld dev 300-309 (10/10 / +100.0) (envs/; epistemic/; main.py; research/unified_cognition_experiment.py; tests/test_epistemic_architecture.py).", "Unified cognition transfers without verb hardcoding across factored & code synthesis arenas, while ScienceWorld circuit tasks still use a relational action bridge rather than open-vocabulary physical discovery; broad semantic grounding remains unsolved."),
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
    ("Procedural learning", "Emerging", "Lifted multi-step skills are induced from repeated trajectories with shared preconditions and transferred across SQLite restarts in CodeArena and CausalLab, alongside two distinct goal-verified cases in the code-versioned catalog (epistemic/abstraction.py; self/model.py; tests/test_epistemic_architecture.py; tests/test_self.py).", "The legacy catalog is not an isolated evaluator, and induction does not optimize steps or discover novel options in open text worlds."),
    ("Drive conflict resolution", "Emerging", "Fixed-sign deficit/weight arbitration (`deficit == level`) ranks competing drives and updates consistently across core/drives, goals, and lifecycle (core/drives.py; core/tick.py; tests/test_core.py; tests/test_cognition.py).", "The arbitration formula is hand-authored and does not demonstrate felt affect."),
    ("Value formation", "Emerging", "Bounded adaptive value weights revise from verified task outcomes and can change deficit-based conflict rankings (core/drives.py; core/tick.py; tests/test_core.py).", "Revisions are hand-authored mappings over local criteria, not emergent values or demonstrated goal-value alignment."),
    ("Reflection", "Emerging", "The critic records execution mismatches and reviews recent operational outcomes (cognition/critic.py; cognition/plan.py; tests/test_cognition.py).", "No held-out behavioral test establishes that reflection improves reasoning or future task performance."),
    ("Robustness against self-delusion", "Emerging", "Verifier isolation, non-circular Bayesian source trust, and targeted counterevidence checks reduce reliance on planner or informant claims (cognition/verify.py; epistemic/beliefs_v2.py; research/beliefs.py; tests/test_epistemic_architecture.py).", "A reproduced legacy objective/criterion mismatch passed and committed; external task alignment beyond tested domains and unmodeled source collusion remain open (RESEARCH_ROADMAP.md)."),
    ("Environmental adaptation", "Emerging", "Unified operator-delta, causal-ancestor-preceded Markov-blanket sensor MI, CMH+Z3 safety, and 2-step Belief-Space EFE learn unseen CatalystLab (93.33% test solved / 0% destroyed across 3 seeds, +113.33 gain vs epcp p=2.9e-5) without hardcoded domain verbs while matching CausalLab (93.33%) and beating epcp on CodeArena (70.0% / 51.67 vs 20.0) (epistemic/unified_world.py; epistemic/unified_planner.py; research/unified_cognition_experiment.py; tests/test_epistemic_architecture.py).", "Open-ended high-dimensional continuous or natural-language skill discovery without discrete schema extraction remains open."),
    ("Causal reasoning", "Emerging", "CausalModel separates associational correlation from stratified interventional ATE with Cochran-Mantel-Haenszel & Fisher exact tests and synthesizes general Z3 hazard axioms for arbitrary verbs/confounders (epistemic/causal.py; tests/test_epistemic_architecture.py).", "Relies on logged interventions and observed confounders; latent confounding and structural discovery over unobserved variables remain open."),
    ("Counterfactual reasoning", "Emerging", "CounterfactualEngine performs Pearl-style Abduction-Action-Prediction over arbitrary learned CausalModel Z3 hazard laws (`heat`, `deploy_patch`, binary `submit`), achieving 30/30 accuracy against ground-truth CausalLab replays while abstaining (`unknown`) when exogenous latents are unidentifiable (epistemic/counterfactual.py; research/epcp_validation_study.py; tests/test_epistemic_architecture.py).", "Abduction covers formalized finite-domain causal hazard and binary submission models; continuous/open-world counterfactual generation remains absent."),
    ("Abductive reasoning", "Unknown", "Research exploration proposes questions and extracts claims (tests/test_research.py).", "No behavioral test distinguishes novel explanation generation from retrieval."),
    ("Creativity", "Unknown", "File composition and splitting are available actions (tests/behavior/test_patterns.py).", "Action variety does not show useful novelty or creativity."),
    ("Theory of mind", "Emerging", "`BOCPDTrustEngine` combines exact Adams-MacKay run-length change-point inference with pairwise Phi collusion de-weighting across adversarial ensembles (0.0268 Brier / 0.0521 ECE vs stationary 0.0784), gradual drift (0.1307 vs 0.2281), and oscillatory channels (0.1948 vs 0.2316 streak / 0.2595 stationary), persisting run-length posteriors across SQLite restarts (epistemic/beliefs_v2.py; memory/sqlite_store.py; research/unified_cognition_experiment.py; tests/test_epistemic_architecture.py).", "Models scalar reliability, change-points, and error correlation rather than dynamic recursive mental states or strategic game-theoretic adversaries."),
    ("Social reasoning", "Emerging", "The sender model and AdaptiveTrustEngine separate attributed claims from verified ground truth, invert deceptive testimony, and attenuate colluding puppets (research/social.py; epistemic/beliefs_v2.py; tests/test_epistemic_architecture.py).", "Tested against simulated honest, noisy, sleeper-betrayer, and clone archetypes; strategic game-theoretic adversaries remain untested."),
    ("Lived empathy", "Unknown", "Not demonstrated; no behavioral test measures prediction of another agent's experience and behaviorally grounded response.", "Lived or shared subjective experience is not established."),
    ("Moral judgment", "Unknown", "Not demonstrated; no behavioral test evaluates competing values or moral tradeoffs.", "No conclusions about moral understanding are supported."),
    ("Adaptive values", "Emerging", "Adaptive curiosity, competence, and safety weights persist in the self-model and revise within fixed 0.5–1.5 bounds (self/model.py; core/drives.py).", "The update rule is externally authored and no held-out domain demonstrates that revision improves values or transfer."),
    ("Autopoiesis", "Absent", "MARROW has no demonstrated self-producing or self-reconstituting process and does not continue autonomously across process shutdown.", "Checkpointing, restart support, and bounded self-maintenance do not establish autopoiesis."),
    ("Self-maintenance", "Functional", "Budget, health, watchdog, rest, checkpoint, and recovery paths have tests and soak evidence (tests/test_body.py; tests/test_lifecycle.py; STATUS.md).", "Maintenance is bounded to configured process and filesystem safeguards."),
    ("Open-ended lifelong learning", "Unknown", "A 90-minute soak demonstrates continued operation, not lifelong learning (STATUS.md).", "No evidence supports open-ended learning across changing real environments."),
    ("Safe proposal-only self-improvement", "Emerging", "SelfImprovementEngine diagnoses bottlenecks, evaluates candidates against locked external suites, rejects safety regressions via zero-residue SQLite restore, and promotes verified held-out gains (epistemic/self_improve.py; self/improvement.py; tests/test_epistemic_architecture.py).", "Self-improvement tunes bounded architectural parameters and policies rather than synthesizing arbitrary new source modules."),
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
