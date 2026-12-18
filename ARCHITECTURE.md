# MARROW System Architecture

This document summarizes the three verified architectural layers of MARROW and the invariants enforced across every boundary.

---

## 1. Phase 0 — Epistemic & Cognitive Core (`marrow/epistemic/`, `marrow/envs/`, `marrow/research/`)

- **Separation of Planner and Oracle:** Consequential environments inherit [`ConsequentialEnv`](marrow/envs/base.py). Observations expose only non-leaky perception (`entities`, `predicates`, `legal_actions`, `metadata`); private environment state (`_objects`, `oracle_metrics`, `gold_action_sequence`) is verified inaccessible to epistemic planners via AST invariants in [`test_conformance.py`](marrow/tests/test_conformance.py).
- **Domain-General Active Inference & Symbolic Planning:** [`UnifiedWorldModel`](marrow/epistemic/unified_world.py) combines factored precondition-effect delta induction, Horizon-6 BFS forward operator search (`plan_horizon_k`), MDL feature abstraction ([`MDLAbstractor`](marrow/epistemic/abstraction.py)), Markov-blanket sensor mutual information, stratified Cochran-Mantel-Haenszel + Z3 SMT causal safety axioms ([`CausalModel`](marrow/epistemic/causal.py)), and Abduction-Action-Prediction counterfactual replay ([`CounterfactualEngine`](marrow/epistemic/counterfactual.py)).
- **Non-Stationary Social Trust & Grounding:** [`beliefs_v2.py`](marrow/epistemic/beliefs_v2.py) provides `BOCPDTrustEngine`, `RegimeSwitchingTrustEngine` (Sticky-HMM), and `HybridTrustEngine` with collusion de-weighting; [`ContrastiveTextGrounder`](marrow/epistemic/text_grounding.py) induces grounded binary slots from raw observation transitions.

---

## 2. Phase 1 — Core Runtime (`marrow/runtime/`, `marrow/hands/`, `marrow/memory/`)

- **Multi-Root Atomic 2PC Transactions:** [`TransactionCoordinator`](marrow/runtime/transactions.py) serializes `txn_intent.json` across three persistent roots: durable `state.json`, SQLite WAL `dbcp-N` ([`CognitiveStore`](marrow/memory/sqlite_store.py)), and `flock`-locked content-addressed filesystem snapshots `cp-N` ([`checkpoint.py`](marrow/hands/checkpoint.py)). Crashes between `after_cp_protect` and `after_state_write` deterministically roll back all three roots on startup or `--recover`.
- **Kernel Isolation & Determinism:** [`isolation.py`](marrow/runtime/isolation.py) probes live Linux support (`kernel_isolation_capabilities()`) and composes `unshare --user --net --pid --fork`, `prctl(PR_SET_NO_NEW_PRIVS)`, **Landlock LSM ABI 7** (`READ_ONLY` `/` + `RW_ALL` sandbox), and POSIX `RLIMIT_*` caps. Deterministic replay runs through `SimulatedClock` and SHA-256 `split_seed` isolation ([`scheduler.py`](marrow/runtime/scheduler.py)), with cyclic DAG rejection and parallel wave reduction.
- **Diagnostics & Self-Protection:** CRC-32 framed persistent [`EventBus`](marrow/runtime/events.py) with dead-letter queues, circuit-breaking semver [`PluginManager`](marrow/runtime/plugins.py), $O(\log N)$ [`bisect_checkpoints`](marrow/runtime/diagnostics.py), canonical event-replay verification, and rotating redacted telemetry ([`telemetry.py`](marrow/runtime/telemetry.py)).

---

## 3. Phase 2 — Embodiment (`marrow/embodiment/`)

All reality interfaces reuse Phase 1 confinement and expose a unified schema/capability-gated bus (`EmbodimentToolBus`) requiring zero external PyPI packages:

1. **Digital Surfaces:** [`FilesystemSession`](marrow/embodiment/filesystem.py) (CAS SHA-256, unified patches, MIME sniffing, Merkle manifests), [`TerminalSession` + `VT100Screen`](marrow/embodiment/terminal.py) (PTY + `termios` + ANSI buffer), [`BrowserSession`](marrow/embodiment/browser.py) (RFC 6455 loopback WebSocket driving Headless Chromium CDP + offline DOM), and [`DesktopSession`](marrow/embodiment/desktop.py) (D-Bus, AT-SPI2 tree queries, `<linux/uinput.h>` `uinput_setup`, Set-of-Mark virtual GUI + policy modes).
2. **Network & Cloud:** [`HttpClient`](marrow/embodiment/network.py) validates every origin and HTTP redirect against private/loopback/link-local/metadata IP ranges (`validate_public_url`), signs/verifies HMAC webhooks, compiles OpenAPI 3.x schemas, signs `AWS4-HMAC-SHA256` requests, and stores objects/queues via [`CloudStorageClient`](marrow/embodiment/network.py).
3. **Sensors, Kinematics & Closed-Loop Control:** [`sensors.py`](marrow/embodiment/sensors.py) reads host V4L2/ALSA metadata, processes RGB/PPM, WAV PCM16 (Goertzel DFT + VAD), Linux 24-byte `struct input_event` Type-B Multi-Touch gestures, planar LiDAR clearances, and [`MediaStreamRing`](marrow/embodiment/sensors.py) bounded streaming rings; [`robotics.py`](marrow/embodiment/robotics.py) implements SE(2)/SE(3) transforms, Damped-LS IK, PID, [`VisualServoController`](marrow/embodiment/robotics.py), and [`SafeActuatorBus`](marrow/embodiment/robotics.py) E-stop + deadman watchdog limits coupled to [`EmbodimentEnv`](marrow/embodiment/world.py).

---

## 4. Converged Cognitive Organism Architecture ([`marrow/unified_organism.py`](marrow/unified_organism.py))

[`UnifiedOrganism`](marrow/unified_organism.py) (`python -m marrow.main --unified` / `--unified-cortex`) fuses MARROW's perception, representation, memory, epistemic world modeling, causal/counterfactual inference, continual RL, and 2PC runtime into **one closed-loop adaptive system**:
- **Perception ([`PerceptualCortex`](marrow/perception/cortex.py)):** Decodes RGB/Audio/LiDAR/Touch/Text/Named sensors with Joseph-Kalman object permanence and precision-weighted fusion; grounds multimodal clearances/anomalies into the unified state when domain schemas are absent.
- **Representation ([`RepresentationCortex`](marrow/representation/cortex.py) + [`ContrastiveTextGrounder`](marrow/epistemic/text_grounding.py)):** Maintains Welford continuous latent vectors, MAP-VSA/SSP embeddings, factored symbolic predicates, and causal/semantic `KnowledgeGraph` structure.
- **Memory ([`MemoryCortex`](marrow/memory/cortex.py)):** Stores verified episodic/semantic/autobiographical records (chronological temporal-safe contradiction screening cleanly separates evolving episodic observations from static semantic conflicts), enforces precondition-aware causal/episodic hazard vetoes (`state_sig` + Z3 safety), and runs CLS sleep replay consolidation.
- **Epistemic World Model & Continual RL ([`UnifiedWorldModel`](marrow/epistemic/unified_world.py), [`UnifiedActiveInferencePlanner`](marrow/epistemic/unified_planner.py), [`LearningCortex`](marrow/learning/cortex.py)):** Unifies Horizon-6 BFS operator search, Markov-blanket sensor MI, CMH/Z3 causal hazard laws, `BOCPD` source trust, and lifted skills (`SkillInducer`) with `TD(lambda)` / `ActorCritic` / `CPC` / `EWC` continual policy adaptation in stateless/reward-driven regimes, using deterministic candidate-string tie sorting.
- **Runtime Substrate ([`RuntimeKernel`](marrow/runtime/kernel.py) + [`ActionExecutor`](marrow/runtime/actions.py) + [`EpistemicConstitutionMixin`](marrow/epistemic/constitution.py)):** Separates core OS durability (`TransactionCoordinator` 2PC, `ActionExecutor` outbox with deterministic monotonic scopes/action IDs, `EventBus`, `Scheduler`, `Telemetry`) from Tier-0/1 statistical calibration primitives, committing episodes atomically with zero per-step cortex bloat (`7/8` solved on `EmbodimentEnv`, `87.85` mean score, `0` collisions).

See [`docs/architecture/MODULES.md`](docs/architecture/MODULES.md) and [`docs/architecture/INTEGRATION_MAP.md`](docs/architecture/INTEGRATION_MAP.md).

---

## Structural Invariants

Every module under `marrow/` obeys automated verification in [`marrow/tests/test_conformance.py`](marrow/tests/test_conformance.py):
- Exact contract `.md` under `marrow/contracts/` covering all six required sections.
- Exact constructor/function signature parity against `SIGNATURES`.
- Zero non-stdlib imports outside the documented `NON_STDLIB_ALLOWED` table.
- Zero `random` / `secrets` / `urandom` / `uuid4` calls outside [`marrow/core/rng.py`](marrow/core/rng.py).
