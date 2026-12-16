# Marrow at tick 2

Generated from the organism's state; nothing here is hand-written.

## Drives

| drive | level |
| --- | --- |
| curiosity | 0.67 |
| energy | 0.70 |
| safety | 0.74 |

## Goals

- `goal-safety` — drive safety deficit 0.74; delete measured success-rate change +0.000; action is checkpoint reversible (progress 0.00, reversibility 1.00, cost 1.00, last progress at tick 0)
- `goal-energy` — drive energy deficit 0.70; delete measured success-rate change +0.000; action is checkpoint reversible (progress 0.00, reversibility 1.00, cost 1.00, last progress at tick 0)
- `goal-curiosity` — drive curiosity deficit 0.67; delete measured success-rate change +0.000; action is checkpoint reversible (progress 0.00, reversibility 1.00, cost 1.00, last progress at tick 0)

## Self-model

```json
{
  "adaptive_values": {
    "competence": 1.0,
    "curiosity": 1.0,
    "safety": 1.0
  },
  "drive_conflict": {
    "limit": "This is a bounded hand-authored arbitration policy, not adaptive value formation or subjective affect.",
    "ranking": [
      {
        "deficit": 0.736858,
        "drive": "safety",
        "level": 0.7368576777701835,
        "priority": 1.110573,
        "weight": 1.0
      },
      {
        "deficit": 0.7,
        "drive": "energy",
        "level": 0.7000000000000001,
        "priority": 0.7,
        "weight": 1.0
      },
      {
        "deficit": 0.672508,
        "drive": "curiosity",
        "level": 0.6725076987688072,
        "priority": 0.672508,
        "weight": 1.0
      }
    ],
    "safety_floor": 0.55,
    "selected": "safety",
    "status": "resolved"
  },
  "goal_last_selected": {
    "goal-safety": 2
  },
  "goal_ledger": {
    "counts": {
      "created": 3
    },
    "goals": {
      "goal-curiosity": {
        "attempts": 0,
        "created_tick": 1,
        "last_progress_tick": 1,
        "learning_progress_peak": 0.0,
        "stalled": 0,
        "status": "active"
      },
      "goal-energy": {
        "attempts": 0,
        "created_tick": 1,
        "last_progress_tick": 1,
        "learning_progress_peak": 0.0,
        "stalled": 0,
        "status": "active"
      },
      "goal-safety": {
        "attempts": 2,
        "created_tick": 1,
        "last_progress_tick": 2,
        "learning_progress_peak": 1.0,
        "stalled": 0,
        "status": "active"
      }
    }
  },
  "identity_snapshots": [],
  "kinds": {
    "tick": 2
  },
  "last": {
    "tick": {
      "committed": true,
      "drive_conflict": {
        "limit": "This is a bounded hand-authored arbitration policy, not adaptive value formation or subjective affect.",
        "ranking": [
          {
            "deficit": 0.736858,
            "drive": "safety",
            "level": 0.7368576777701835,
            "priority": 1.110573,
            "weight": 1.0
          },
          {
            "deficit": 0.7,
            "drive": "energy",
            "level": 0.7000000000000001,
            "priority": 0.7,
            "weight": 1.0
          },
          {
            "deficit": 0.672508,
            "drive": "curiosity",
            "level": 0.6725076987688072,
            "priority": 0.672508,
            "weight": 1.0
          }
        ],
        "safety_floor": 0.55,
        "selected": "safety",
        "status": "resolved"
      },
      "episode": "ep-2",
      "external_task": null,
      "goal": "goal-safety",
      "goal_last_selected": {
        "goal-safety": 2
      },
      "goal_ledger": {
        "counts": {
          "created": 3
        },
        "goals": {
          "goal-curiosity": {
            "attempts": 0,
            "created_tick": 1,
            "last_progress_tick": 1,
            "learning_progress_peak": 0.0,
            "stalled": 0,
            "status": "active"
          },
          "goal-energy": {
            "attempts": 0,
            "created_tick": 1,
            "last_progress_tick": 1,
            "learning_progress_peak": 0.0,
            "stalled": 0,
            "status": "active"
          },
          "goal-safety": {
            "attempts": 2,
            "created_tick": 1,
            "last_progress_tick": 2,
            "learning_progress_peak": 1.0,
            "stalled": 0,
            "status": "active"
          }
        }
      },
      "goal_streak": 2,
      "kind": "tick",
      "outcomes": [
        {
          "context": "ep-1",
          "observed": "directory ensured",
          "ok": true,
          "op": "mkdir",
          "predicted": "directory ensured",
          "subject": "goals/goal-safety/cycle-00",
          "task_measured": false,
          "task_success": false,
          "task_verified": false
        },
        {
          "context": "ep-1",
          "observed": "file updated",
          "ok": true,
          "op": "write",
          "predicted": "file updated",
          "subject": "goals/goal-safety/cycle-00/note.md",
          "task_measured": false,
          "task_success": false,
          "task_verified": false
        },
        {
          "context": "ep-1",
          "observed": "file read",
          "ok": true,
          "op": "read",
          "predicted": "file read",
          "subject": "goals/goal-safety/cycle-00/note.md",
          "task_measured": false,
          "task_success": false,
          "task_verified": false
        },
        {
          "context": "ep-1",
          "observed": "file created",
          "ok": true,
          "op": "compose_file",
          "predicted": "file created",
          "subject": "workbench/goal-safety/continual-learning.md",
          "task_measured": false,
          "task_success": false,
          "task_verified": false
        },
        {
          "context": "ep-1",
          "observed": "file deleted",
          "ok": true,
          "op": "delete",
          "predicted": "file deleted",
          "subject": "workbench/goal-safety/continual-learning.md",
          "task_measured": true,
          "task_success": true,
          "task_verified": true
        }
      ],
      "research": null,
      "steps": 5,
      "tick": 2
    }
  },
  "last_kind": "tick",
  "last_prediction_error_tick": null,
  "observations": 2,
  "prediction_error_ticks": [],
  "prediction_errors": 0,
  "procedure_examples": [],
  "procedures": [],
  "research": {
    "sources": []
  },
  "skills": {
    "compose_file": {
      "accuracy": 1.0,
      "attempts": 1,
      "correct": 1,
      "last_correct": true,
      "last_task_success": null,
      "learning_progress": 0.0,
      "prediction_progress": 1.0,
      "task_accuracy": null,
      "task_attempts": 0,
      "task_successes": 0
    },
    "delete": {
      "accuracy": 1.0,
      "attempts": 1,
      "correct": 1,
      "last_correct": true,
      "last_progress_tick": 2,
      "last_task_success": true,
      "learning_progress": 1.0,
      "prediction_progress": 1.0,
      "task_accuracy": 1.0,
      "task_attempts": 1,
      "task_successes": 1
    },
    "list": {
      "accuracy": 1.0,
      "attempts": 1,
      "correct": 1,
      "last_correct": true,
      "last_progress_tick": 1,
      "last_task_success": true,
      "learning_progress": 1.0,
      "prediction_progress": 1.0,
      "task_accuracy": 1.0,
      "task_attempts": 1,
      "task_successes": 1
    },
    "mkdir": {
      "accuracy": 1.0,
      "attempts": 2,
      "correct": 2,
      "last_correct": true,
      "last_task_success": null,
      "learning_progress": 0.0,
      "prediction_progress": 0.0,
      "task_accuracy": null,
      "task_attempts": 0,
      "task_successes": 0
    },
    "read": {
      "accuracy": 1.0,
      "attempts": 2,
      "correct": 2,
      "last_correct": true,
      "last_task_success": null,
      "learning_progress": 0.0,
      "prediction_progress": 0.0,
      "task_accuracy": null,
      "task_attempts": 0,
      "task_successes": 0
    },
    "write": {
      "accuracy": 1.0,
      "attempts": 2,
      "correct": 2,
      "last_correct": true,
      "last_task_success": null,
      "learning_progress": 0.0,
      "prediction_progress": 0.0,
      "task_accuracy": null,
      "task_attempts": 0,
      "task_successes": 0
    }
  },
  "source": "ep-2",
  "updated": 2
}
```

## Narration

- **t=1** (tick): I worked on goal-safety and committed True.
- **t=2** (tick): I worked on goal-safety and committed True.

## Capability evidence

Generated from the checked-in evidence catalog. Status describes tested behavior, not consciousness.

| Capability | Status | Evidence | Limit |
| --- | --- | --- | --- |
| Persistent memory | Robust | POSIX `flock`-locked inode/mtime/size-cached snapshots (`0.451 ms` cached vs `4.200 ms` uncached = `9.31x` speedup, delta `_revert_root` `8.73 ms`, 4-worker multiprocessing `flock` stress), SQLite WAL `backup()` + monotonic `PRAGMA user_version` `apply_migrations()`, exhaustive 2PC `TransactionCoordinator` failpoint recovery across State+SQLite+Sandbox, CRC-32 framed `EventBus`, and multi-store `MemoryCortex` (`tests/test_runtime.py`; `tests/test_lifecycle.py`; `tests/test_memory_cortex.py`; `tests/test_unified_organism_e2e.py`). | Crash recovery is verified across exhaustive in-process 2PC failpoints and abrupt `os._exit`; physical power-loss NVMe/block-device faults require hardware power-cut emulation. |
| Concept formation | Emerging | Checkpointed sleep consolidation writes term-co-occurrence concepts, and the EPCP MDL abstractor discovers minimal predictive-equivalence feature subsets that transfer across regime shifts (memory/consolidate.py; epistemic/abstraction.py; tests/test_memory.py; tests/test_epistemic_architecture.py). | MDL compression selects among supplied factored predicates; open-ended predicate invention from raw unstructured text remains absent. |
| Self-generated goals | Functional | Seeded goal generation, lifecycle accounting, and experience-aware feasible action selection from recorded verified outcomes (tests/test_cognition.py; tests/test_core.py; tests/test_whole_organism.py). | Goals are selected from predefined drive rules and the fixed action catalog. |
| Agency | Functional | Executes sandboxed/2PC-guarded operations across filesystems (`FilesystemSession` CAS+patch+Merkle), interactive PTY (`TerminalSession`+`VT100Screen`+optional `unshare`), live Headless Chromium CDP (`BrowserSession` AXTree/clicks/typing/PNG), policy-gated Linux D-Bus/AT-SPI2/`uinput`/Set-of-Mark desktop GUI (`DesktopSession`), SSRF-hardened REST/GraphQL/OpenAPI/SigV4+S3 (`HttpClient`/`CloudStorageClient`), V4L2/ALSA/Linux-MT/ring-stream sensors (`CameraSensor`/`AudioSensor`/`TouchSensor`/`MediaStreamRing`), FK/IK/PID/IBVS/E-stop/watchdog robotics (`SafeActuatorBus`/`VisualServoController`), Horizon-6 BFS unified cognition (`5/8` solved, `mean_score=63.2196`, `1` induced skill), and closed-loop `EmbodimentEnv` (`5/5` seeds, `0` collisions) via `EmbodimentToolBus` (embodiment/; epistemic/; hands/; tests/test_embodiment.py; tests/test_epistemic_architecture.py; tests/test_whole_organism.py). | Physical actuation beyond host probes runs against simulated kinematics/worlds and virtual GUI canvases without external servo hardware attached, and `DesktopSession` disables host pointer/keyboard injection outside explicit `mode='live'`. |
| Self-modeling | Functional | The self-model separates predicted-effect accuracy from independently verified task-success rate; only task-criterion outcomes update learning progress and curiosity homeostasis (tests/test_self.py; tests/test_core.py). | Only a subset of operations has task criteria, and verified local operation success is not evidence of broad competence. |
| Internal state representation | Emerging | Drive levels, affect summaries, and selected self-model statistics are represented in state and influence goal and action selection (core/drives.py; cognition/goals.py; tests/test_core.py; tests/test_self.py). | These are bounded engineered variables, not a unified model of subjective experience or evidence of qualia. |
| Metacognition | Emerging | Prediction mismatches, learning progress, and goal stalls are recorded (tests/test_self.py; tests/test_lifecycle.py). | No broad evaluation of reasoning quality is implemented. |
| Confidence calibration | Emerging | Independently sourced binary evaluations produce Brier/five-bin reliability diagnostics, and `BOCPDTrustEngine` combines exact Adams-MacKay Beta-Bernoulli run-length change-point inference with Phi collusion de-weighting across adversarial (0.0268 Brier / 0.0521 ECE vs stationary 0.0784 / 0.0783), single-source gradual drift (0.1307 vs 0.2281), and oscillatory (0.1948 vs 0.2316 streak / 0.2595 stationary) regimes (research/beliefs.py; epistemic/beliefs_v2.py; research/unified_cognition_experiment.py; tests/test_epistemic_architecture.py). | External outcomes in research/beliefs.py remain unauthenticated, BayesianBeliefEngine assumes stationary source accuracy, and one-shot hard sleeper flips still give a slight raw-Brier edge to hard reset heuristics (0.0248 vs 0.0268). |
| Predictive calibration | Emerging | Both the exact-key transition model and factored EPCP hypothesis engine score forecasts strictly prequentially with NLL, Brier score, and ECE while adjusting support by distinct episodes (tests/test_world_model.py; tests/test_epistemic_architecture.py). | Prequential transition scoring does not calibrate semantic-belief confidence or establish world truth under unmodeled distribution shifts. |
| Uncertainty estimation | Emerging | Both the hypothesis engine and Bayesian belief engine abstain (`unknown`) below minimum episode-clustered support or above entropy bounds, and caller-supplied belief confidence can be evaluated against independently sourced outcomes (epistemic/hypotheses.py; tests/test_research.py; tests/test_epistemic_architecture.py). | There is no internal confidence estimator for legacy beliefs; abstention thresholds are engineered hyperparameters and review samples may be biased. |
| Curiosity | Functional | Research drives open sourced-paper exploration and noisy-TV filtering (tests/test_research.py; tests/test_lifecycle.py). | Research topics and retrieval strategy remain constrained. |
| Counterevidence seeking | Emerging | During checkpointed rest, low-confidence unreviewed sourced beliefs trigger targeted arXiv search; candidate contradictions use NatLog morphological negation, synonym/exclusion poles, and Z3 temporal/numeric inequality checking (0.8966 F1 / 0.8125 recall / 1.0 precision across 24 probes vs naive lexical 0.5455 F1 and char 3-gram cosine 0.6667 F1) against the exact target fact and retain the new paper id (research/beliefs.py; research/phase0_frontier_experiments.py; tests/test_research.py; tests/test_epistemic_architecture.py). | Open-domain world-knowledge paraphrase contradictions (0.0 recall on held-out out-of-lexicon paraphrases without pretrained NLI embeddings) remain beyond symbolic NatLog+Z3, search coverage is limited, and no candidate's truth is established. |
| Intrinsic motivation | Functional | Drive deficits generate and rank goals, and the EPCP planner trades off expected utility against shrinkage-gated Expected Information Gain (tests/test_cognition.py; tests/behavior/test_patterns.py; tests/test_epistemic_architecture.py). | Drives and epistemic trade-off weights are bounded engineered objectives. |
| Functional affect | Emerging | A deterministic affect label summarizes the drive vector and changes seeded tie weights among equally ranked eligible actions; drive levels also bias goal generation and rest/research behavior (core/drives.py; cognition/goals.py; core/tick.py; tests/test_core.py; tests/test_cognition.py). | The affect-to-action mapping is hand-authored and only acts inside the verified-success/exploration tie set; it does not establish felt emotion or learned values. |
| Subjective emotion | Unknown | Drive-linked behavior and affect labels are observable, but they cannot establish subjective feeling. | Whether this system has any felt emotion is not established. |
| Self-correction | Functional | Verifier failures trigger rollback, and contradicted beliefs remain reviewable (tests/test_hands.py; tests/test_research.py). | Correction is limited to tested action and textual-belief cases. |
| Task-specific verification | Emerging | The optional ScienceWorld adapter preserves simulator-owned scores for enumerated tasks, CodeArena executes detached hidden Python test suites, and the v2 parser derives criteria from typed goals and supports six code-versioned catalog cases whose goals cannot be overridden by inbox content with rollback (tests/test_scienceworld.py; tests/test_evaluator_catalog.py; tests/test_tasks.py; tests/test_epistemic_architecture.py). | The file-task catalog is in-process, not an isolated evaluator service or general oracle; it verifies exact sandbox bytes, not open-ended intent, goal value, or sender authenticity, and legacy inbox tasks support only one-step files. |
| Formal logical inference | Emerging | Z3 SMT verification checks learned causal hazard axioms and partial-observability action safety (`safe`/`unsafe`/`unknown`) alongside typed file-goal predicates (epistemic/causal.py; tests/test_epistemic_architecture.py). | Z3 safety checking covers formalized causal hazard constraints, not open-domain natural language entailment or arbitrary program verification. |
| Interactive environment grounding | Emerging | CognitiveOrganism acts via `--unified` across unseen CatalystLab (86.67 mean / 93.33% solved / 0% destroyed vs hardcoded epcp -26.67, p=2.9e-5), CausalLab (86.67 / 93.33% vs thompson 26.67, p=0.0046), CodeArena (51.67 / 70.0% vs epcp 20.0 / thompson -80.0), zero-script ScienceWorld (`test-conductivity` dev 300-309 100.0 / 10/10 solved via syntactic port-cycle induction & positive-control bypass; `find-living-thing` dev 150-152 94.33 vs epcp 22.33 / random -30.67), and raw-text `ContrastiveTextGrounder` recovering full 86.67 parity on entity-stripped labs (envs/; epistemic/; research/phase0_frontier_experiments.py; tests/test_epistemic_architecture.py). | Continuous multi-step ScienceWorld thermodynamic procedures (`boil` dev 0-2 mean 3.0) remain unsolved without learned options/LLM priors, and broad open-world semantic grounding remains unsolved. |
| Empirical world model | Emerging | Tick episodes store confined workspace transitions plus semantic-store fingerprint and budget state; consumers recompute and validate each stored state/action key. opt-in ScienceWorld records enter the exact-key transition store, where changed-task variation abstains as unknown and prediction support requires three distinct episodes, using at most one matching transition per episode. Dry runs replay observed successors and compose bounded multi-step scenarios with provenance (tests/test_world_model.py; tests/test_scienceworld.py; tests/test_cognition.py; tests/test_memory.py). | Distinct episodes may still be dependent or unrepresentative. There is no generalization beyond exact state/action keys, causal intervention model, or calibrated prediction for unseen transitions or physical/social environments. |
| Hypothesis generation | Emerging | The world model proposes competing, support-counted observational explanations, ranks a discriminating observation by information gain, links candidates to episodes, and scores candidates against later held-out episodes (tests/test_world_model.py). | Candidates remain categorical associations over bounded logged data, not causal explanations; held-out scoring is a small-sample predictive comparison without statistical significance, unconstrained novel ideas, or semantic beliefs. |
| Behavioral adaptation | Emerging | The seeded action selector changes preference according to independently verified task success rates while rejecting corrupt counters and retaining bounded exploration (tests/test_cognition.py; tests/behavior/test_patterns.py). | Adaptation is limited to choosing among the fixed action catalog using narrow local predicates; it does not learn action procedures, transfer skills, or establish meaningful objective success. |
| Intentionality | Emerging | Drive-derived goals select actions and persist in a goal ledger (core/tick.py; cognition/goals.py; tests/test_core.py; tests/test_whole_organism.py). | Goals and their meanings come from fixed rules and a fixed action catalog; open-ended intention formation is not demonstrated. |
| Operational autonomous choice | Emerging | Seeded action selection depends on internal drive and recorded task-outcome state (cognition/goals.py; tests/test_cognition.py). | Choice is bounded by hand-authored ranking and action rules; this is not evidence of metaphysical free will or broad independent deliberation. |
| Free will | Unknown | No behavioral result establishes metaphysical free will. | Metaphysical free will is not established; operational autonomous choice is scored separately. |
| Tacit knowledge | Absent | Reusable procedures are explicit typed-slot action templates, not implicit competence acquired through repeated interaction (self/model.py; tests/test_self.py). | No behavioral evidence demonstrates tacit skill beyond stored explicit representations. |
| Persistent identity | Emerging | A self-model, narrative, journal, selected/active goal consistency report, and commitment snapshots with detectable drift persist across restarts (tests/test_self.py; tests/test_lifecycle.py). | Snapshots detect bounded operational drift but no long-horizon test establishes autobiographical identity or subjective continuity. |
| Long-horizon project execution | Emerging | Inbox projects persist an ordered queue of milestones; milestone dependencies are validated and topologically ordered, and each milestone commits only after independent acceptance before later work resumes (tests/test_tasks.py; tests/test_whole_organism.py). | Projects and dependencies are externally authored; no autonomous dependency discovery, reprioritization, replanning, or project-value judgment exists. |
| Symbol grounding | Emerging | Filesystem actions change sandbox state, sourced belief writes alter the modeled knowledge fingerprint, charged actions reduce budget state, and `ContrastiveTextGrounder` induces mutually-exclusive `slot_<verb>` predicates directly from raw observation text transitions to match structured-entity parity (86.67 test mean / 93.33% solved on entity-stripped CatalystLab and CausalLab vs raw bag 13.33 / 56.67%) (epistemic/text_grounding.py; research/phase0_frontier_experiments.py; tests/test_epistemic_architecture.py). | Grounding covers discrete text outcomes, local files, sourced claims, and scalar budget; continuous physical/sensorimotor grounding across open-ended worlds remains open. |
| Procedural learning | Emerging | Lifted multi-step skills are induced from repeated trajectories with shared preconditions and transferred across SQLite restarts in CodeArena and CausalLab, alongside two distinct goal-verified cases in the code-versioned catalog (epistemic/abstraction.py; self/model.py; tests/test_epistemic_architecture.py; tests/test_self.py). | The legacy catalog is not an isolated evaluator, and induction does not optimize steps or discover novel options in open text worlds. |
| Drive conflict resolution | Emerging | Fixed-sign deficit/weight arbitration (`deficit == level`) ranks competing drives and updates consistently across core/drives, goals, and lifecycle (core/drives.py; core/tick.py; tests/test_core.py; tests/test_cognition.py). | The arbitration formula is hand-authored and does not demonstrate felt affect. |
| Value formation | Emerging | Bounded adaptive value weights revise from verified task outcomes and can change deficit-based conflict rankings (core/drives.py; core/tick.py; tests/test_core.py). | Revisions are hand-authored mappings over local criteria, not emergent values or demonstrated goal-value alignment. |
| Reflection | Emerging | The critic records execution mismatches and reviews recent operational outcomes (cognition/critic.py; cognition/plan.py; tests/test_cognition.py). | No held-out behavioral test establishes that reflection improves reasoning or future task performance. |
| Robustness against self-delusion | Emerging | Verifier isolation, non-circular Bayesian source trust, and targeted counterevidence checks reduce reliance on planner or informant claims (cognition/verify.py; epistemic/beliefs_v2.py; research/beliefs.py; tests/test_epistemic_architecture.py). | A reproduced legacy objective/criterion mismatch passed and committed; external task alignment beyond tested domains and unmodeled source collusion remain open (docs/research/ROADMAP.md). |
| Environmental adaptation | Emerging | Unified operator-delta, causal-ancestor-preceded Markov-blanket sensor MI, CMH+Z3 safety, and 2-step Belief-Space EFE learn unseen CatalystLab (93.33% test solved / 0% destroyed across 3 seeds, +113.33 gain vs epcp p=2.9e-5) without hardcoded domain verbs while matching CausalLab (93.33%) and beating epcp on CodeArena (70.0% / 51.67 vs 20.0) (epistemic/unified_world.py; epistemic/unified_planner.py; research/unified_cognition_experiment.py; tests/test_epistemic_architecture.py). | Open-ended high-dimensional continuous or natural-language skill discovery without discrete schema extraction remains open. |
| Causal reasoning | Emerging | CausalModel separates associational correlation from stratified interventional ATE with Cochran-Mantel-Haenszel & Fisher exact tests and synthesizes general Z3 hazard axioms for arbitrary verbs/confounders (epistemic/causal.py; tests/test_epistemic_architecture.py). | Relies on logged interventions and observed confounders; latent confounding and structural discovery over unobserved variables remain open. |
| Counterfactual reasoning | Emerging | CounterfactualEngine performs Pearl-style Abduction-Action-Prediction over arbitrary learned CausalModel Z3 hazard laws (`heat`, `deploy_patch`, binary `submit`), achieving 30/30 accuracy against ground-truth CausalLab replays while abstaining (`unknown`) when exogenous latents are unidentifiable (epistemic/counterfactual.py; research/epcp_validation_study.py; tests/test_epistemic_architecture.py). | Abduction covers formalized finite-domain causal hazard and binary submission models; continuous/open-world counterfactual generation remains absent. |
| Abductive reasoning | Unknown | Research exploration proposes questions and extracts claims (tests/test_research.py). | No behavioral test distinguishes novel explanation generation from retrieval. |
| Creativity | Unknown | File composition and splitting are available actions (tests/behavior/test_patterns.py). | Action variety does not show useful novelty or creativity. |
| Theory of mind | Emerging | `RegimeSwitchingTrustEngine` (Sticky-HMM), `HybridTrustEngine` (Sticky-HMM + BOCPD BMA), and `BOCPDTrustEngine` combine non-stationary regime inference with Phi collusion de-weighting across adversarial ensembles (0.0268 Brier), gradual drift (0.1307), oscillatory (0.1948), `tactical_deceiver_single` (Sticky-HMM 0.1811 / BMA 0.1877 vs BOCPD 0.2096 / stationary 0.2578), and `strategic_full_team` (Sticky-HMM 0.0534 / BMA 0.0569 & 0.0491 ECE vs stationary 0.0856) (epistemic/beliefs_v2.py; research/unified_cognition_experiment.py; research/phase0_frontier_experiments.py). | Passive Bayesian regime filters are exploited by feedback-reactive `reactive_bait_adversary` opponents (0.2525-0.2586 Brier vs stationary 0.2377), leaving game-theoretic randomized/minimax equilibrium defense post-Phase-0. |
| Social reasoning | Emerging | Adaptive/BOCPD trust separates attributed claims from verified ground truth across honest, noisy, sleeper-betrayer, clone, drift, oscillatory, and strategic tactical/rotating colluders in `SocialArenaEnv` (research/social.py; envs/social_arena.py; epistemic/beliefs_v2.py; tests/test_epistemic_architecture.py). | Simulated social informants do not adapt dynamically to the listener's belief trajectory in full repeated game-theoretic equilibria. |
| Lived empathy | Unknown | Not demonstrated; no behavioral test measures prediction of another agent's experience and behaviorally grounded response. | Lived or shared subjective experience is not established. |
| Moral judgment | Unknown | Not demonstrated; no behavioral test evaluates competing values or moral tradeoffs. | No conclusions about moral understanding are supported. |
| Adaptive values | Emerging | Adaptive curiosity, competence, and safety weights persist in the self-model and revise within fixed 0.5–1.5 bounds (self/model.py; core/drives.py). | The update rule is externally authored and no held-out domain demonstrates that revision improves values or transfer. |
| Autopoiesis | Emerging | Bounded runtime/state self-repair detects corrupted checkpoints, journal entries, or durable JSON state and restores consistent operating snapshots automatically via `TransactionCoordinator` and `regression/run_regression.py` (`evidence/t0_autopoiesis.md`; `runtime/transactions.py`; `hands/rollback.py`). | Self-repair covers durable filesystem/SQLite/runtime corruption rather than biological self-reconstitution, continuous unprompted cross-shutdown daemon persistence, or autonomous new-source synthesis. |
| Self-maintenance | Functional | Budget, health, watchdog, rest, checkpoint, `RuntimeKernel` (`run_legacy_tick` + 2PC recovery + `bisect_checkpoints` + `verify_event_replay`), DAG-cycle-checked parallel `Scheduler`, circuit-breaking `PluginManager`, `SandboxQuota` + unprivileged Linux `unshare --user --net --pid --fork` + `Landlock ABI 7` + `RLIMIT` isolation, `StructuredLogger` rotation/redaction, `Tracer` spans, and `cProfile`+`tracemalloc` diagnostics have unit, adversarial, multiprocessing, and `os._exit` tests (runtime/; tests/test_runtime.py; tests/test_body.py; tests/test_lifecycle.py). | Process containment enforces kernel Landlock VFS write confinement + user/net/pid namespaces + POSIX RLIMITs; privileged overlay mounts, cgroup v2 bandwidth throttling, and custom C `seccomp-bpf` syscall filters require root/external helpers. |
| Open-ended lifelong learning | Unknown | Bounded replay-based continual consolidation (`LearningCortex` with EWC/SI/L2 regularization and experience replay) retains synthetic tasks sequentially (`learning/cortex.py`; `tests/test_learning_cortex.py`; `docs/progress/STATUS.md`). | No evidence supports unbounded open-ended lifelong learning across unconstrained changing real environments. |
| Perception fusion & anomaly detection | Functional | `PerceptionCortex` integrates `TextEncoder`, `VisionEncoder`, `AudioEncoder`, `LidarEncoder`, `TouchEncoder`, `PrecisionWeightedFusion`, `ObjectPermanenceTracker`, `SaliencyAllocator`, and Mahalanobis/BOCPD anomaly scoring (`perception/cortex.py`; `tests/test_perception.py`; `tests/test_perception_baselines.py`). | Sensory encoders operate on structured arrays and byte tokens rather than real-time hardware camera/microphone streams in unconstrained natural scenes. |
| Hierarchical structured representation | Functional | `RepresentationCortex` aligns cross-modal concepts, symbolic slots, semantic graphs, episodic traces, causal links, and hierarchical abstractions (`representation/cortex.py`; `unified_organism.py`; `tests/test_representation.py`). | Evaluated on deterministic cognitive benchmarks and arena transitions rather than open-domain web-scale ontologies. |
| Unified closed-loop learning | Emerging | `UnifiedOrganism` (`--unified-cortex`) couples `PerceptionCortex` -> `RepresentationCortex` -> `MemoryCortex` (hazard screening & replay) -> `LearningCortex` (A2C/TD + RND/ICM/NGU + EWC/replay) inside `RuntimeKernel` 2PC (`unified_organism.py`; `tests/test_unified_organism_e2e.py`). | Pure-Python actor-critic policy and hazard screening currently prove closed-loop adaptation and memory vetoing on discrete arenas rather than high-dimensional robotic control. |
| Safe proposal-only self-improvement | Emerging | SelfImprovementEngine diagnoses bottlenecks, synthesizes diagnostic-guided coordinate candidates (`coord_epistemic_boost` lifting degraded CatalystLab 0.0 -> 100.0 dev & holdout), rejects `baseline_override` tampering and Goodhart dev-only overfitting via held-out gating with zero-residue SQLite restore (epistemic/self_improve.py; research/phase0_frontier_experiments.py; tests/test_epistemic_architecture.py). | Self-improvement tunes bounded architectural parameters and policies rather than synthesizing arbitrary new source modules. |
| Qualia | Unknown | Not established; no behavioral test can verify subjective experience. | The existence of subjective experience is not established. |
| Phenomenal consciousness | Unknown | Not established; no behavioral test can verify subjective experience. | The existence of phenomenal consciousness is not established. |
| Sentience | Unknown | Not established; no behavioral test can verify subjective experience. | The existence of sentience is not established. |

Unknown is an acceptable result. Phenomenal consciousness, qualia, sentience, subjective emotion, and metaphysical free will are not established.
