# MARROW

[![CI](https://github.com/NotAzie/Marrow/actions/workflows/ci.yml/badge.svg)](https://github.com/NotAzie/Marrow/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

MARROW is a persistent, local-first, contract-verified autonomous cognitive architecture spanning **active-inference & causal foundations (Phase 0)**, a **crash-recoverable kernel-isolated core runtime (Phase 1)**, a **multimodal reality embodiment stack (Phase 2)**, **precision-weighted multimodal perception (Phase 3)**, **neuro-symbolic representation (Phase 4)**, **unified closed-loop memory & integrity (Phase 5)**, **continual, causal, SSL, RL & meta-learning (Phase 6)**, and **unified causal/continuous/hierarchical World Models (Phase 7)** — built around pure Python standard library primitives with optional formal-verification and environment adapters.

MARROW ties every capability claim directly to automated tests, benchmarks, and falsifiable boundaries rather than rhetorical claims. It makes no claim of consciousness, sentience, or subjective experience. For researchers, the complete formal theory, derivations, ablations, negative results, and bibliography are maintained in the canonical living LaTeX monograph at [`docs/manuscript/main.tex`](docs/manuscript/main.tex) ([build guide](docs/manuscript/README.md)); see also [`ARCHITECTURE.md`](ARCHITECTURE.md), [`docs/CAPABILITIES.md`](docs/CAPABILITIES.md), [`docs/progress/STATUS.md`](docs/progress/STATUS.md), and [`docs/research/ROADMAP.md`](docs/research/ROADMAP.md).

---

## Architecture at a Glance

| Layer | Package | Key Capabilities |
| --- | --- | --- |
| **Phase 0 — Epistemic Core** | [`marrow/epistemic/`](marrow/epistemic/), [`marrow/envs/`](marrow/envs/), [`marrow/research/`](marrow/research/) | Zero-script [`UnifiedWorldModel`](marrow/epistemic/unified_world.py) (`Horizon-12` forward operator BFS + Markov-blanket sensor MI + Z3/CMH hazard safety), [`UnifiedActiveInferencePlanner`](marrow/epistemic/unified_planner.py), `BOCPD` / `Sticky-HMM` / Hybrid BMA non-stationary source-trust inference, Pearl-style causal & counterfactual engine, NatLog+Z3 contradiction checking, `ContrastiveTextGrounder`, and Google Colab + Drive [`ExperimentTracker`](marrow/research/cloud_experiment.py) ([runner](notebooks/marrow_colab_runner.ipynb)) |
| **Phase 1 — Core Runtime** | [`marrow/runtime/`](marrow/runtime/), [`marrow/hands/`](marrow/hands/), [`marrow/memory/`](marrow/memory/) | [`RuntimeKernel`](marrow/runtime/kernel.py), two-phase commit [`TransactionCoordinator`](marrow/runtime/transactions.py) (`State` + SQLite WAL + Sandbox snapshots + `txn_intent.json` recovery), unprivileged `unshare --user --net --pid --fork` + **Landlock LSM ABI 7** sandboxing ([`isolation.py`](marrow/runtime/isolation.py)), `flock`-locked SHA-256 stat-cached checkpoints (`10.34x` speedup), DAG-checked parallel [`Scheduler`](marrow/runtime/scheduler.py), CRC-32 framed [`EventBus`](marrow/runtime/events.py), capability-gated [`PluginManager`](marrow/runtime/plugins.py), and $O(\log N)$ [`bisect_checkpoints`](marrow/runtime/diagnostics.py) |
| **Phase 2 — Embodiment** | [`marrow/embodiment/`](marrow/embodiment/) | Confined CAS/patch/Merkle [`FilesystemSession`](marrow/embodiment/filesystem.py), live `pty` + `VT100Screen` [`TerminalSession`](marrow/embodiment/terminal.py), live Headless Chromium CDP + offline DOM [`BrowserSession`](marrow/embodiment/browser.py), SSRF-hardened REST/GraphQL + OpenAPI synthesis + HMAC webhooks + `AWS4-HMAC-SHA256` S3/Queue [`network.py`](marrow/embodiment/network.py), KDE/Wayland D-Bus + AT-SPI2 + Set-of-Mark [`DesktopSession`](marrow/embodiment/desktop.py), V4L2/ALSA/Linux-MT/stream [`sensors.py`](marrow/embodiment/sensors.py), SE(2)/SE(3) FK/IK/PID/IBVS + E-stop/watchdog [`robotics.py`](marrow/embodiment/robotics.py), closed-loop [`EmbodimentEnv`](marrow/embodiment/world.py), and 2PC-guarded [`EmbodimentToolBus`](marrow/embodiment/tools.py) |
| **Phase 3 — Perception** | [`marrow/perception/`](marrow/perception/) | [`PerceptualCortex`](marrow/perception/cortex.py): integral DoG `VisionCortex`, Goertzel + anti-aliased ACF `AuditoryCortex`, double-negation/spatial `LanguageCortex`, Joseph Kalman `ObjectPermanenceTracker`, Cholesky N-D `BayesianPerceptionFusion` + Birge scaling, `SceneGraphBuilder`, `TemporalPerceptor`, `AttentionRouter`, `PerceptualAnomalyDetector` |
| **Phase 4 — Representation** | [`marrow/representation/`](marrow/representation/) | [`RepresentationCortex`](marrow/representation/cortex.py): Welford `LatentSpace`, MAP-VSA & Fourier SSP `SymbolicSpace`, alias-merging `SymbolTable`, Mahalanobis `ConceptSpace`, semantic/hierarchical/causal `KnowledgeGraph` (Shachter Bayes-Ball d-separation), `EpisodicTraceStore`, `StateAbstractor` bisimulation, `FrameSchema`, lifted `ProceduralSchema` |
| **Phase 5 — Memory** | [`marrow/memory/`](marrow/memory/) | [`MemoryCortex`](marrow/memory/cortex.py): `SensoryMemory`, chunked `WorkingMemory`, Beta-automaticity `ProceduralMemory`, hash-chained `AutobiographicalMemory`, ACT-R `TemporalIndex`, continuous `AssociativeHopfield` + `SpreadingGraph`, `HybridRetriever` + negation guard, `PrioritizedReplayBuffer` + greedy-MDL `ConsolidationEngine`, `ForgettingPolicy`, labile `ReconsolidationEngine`, DRM-lure `FalseMemoryDetector`, anti-collusion `MemoryConfidenceModel`, FTS5 `MemoryRepairEngine`, `IdentityConsistencyEngine` |
| **Phase 6 — Learning** | [`marrow/learning/`](marrow/learning/) | [`LearningCortex`](marrow/learning/cortex.py): `OnlineLinearLearner`, `MLPNetwork` (EWC + XOR), `StreamingKMeans`, InfoNCE `ContrastivePredictiveLearner`, `SharedTrunkMultitaskLearner`, `ReptileMetaLearner`, `TemporalDifferenceLearner`, `ActorCriticLearner`, `DAggerImitationLearner`, `MasteryCurriculumScheduler`, `PrototypicalFewShotLearner`, `AttributeZeroShotLearner`, `InterventionalCausalLearner`, `ActiveQuerySelector`, EWC+Balanced-Replay+Task-Head `ContinualLearner`, `SelfImprovingLearner` |
| **Phase 6.5–8 — Converged Organism, World Models & Reasoning** | [`marrow/unified_organism.py`](marrow/unified_organism.py), [`marrow/continuous_organism.py`](marrow/continuous_organism.py), [`marrow/epistemic/unified_world.py`](marrow/epistemic/unified_world.py), [`marrow/reasoning/`](marrow/reasoning/) | [`UnifiedOrganism`](marrow/unified_organism.py) & [`ContinuousCognitiveDaemon`](marrow/continuous_organism.py): continuous concurrent organism fusing Perception–Representation–Memory–Planning–**Phase 8 Reasoning** ([`ReasoningCortex`](marrow/reasoning/cortex.py): parsimonious `AbductiveReasoner`, Gentner SME `AnalogicalMapper`, Allen 13-relation `TemporalSpatialReasoner`, defeasible `DeonticLegalReasoner`, linear/Shannon-EIG `MathematicalScientificReasoner`) with **Phase 7 World Models** (Goal-Guided Weighted A* `Horizon-12`, `Horizon-8` EFE beam search with proportional tail-risk pricing, 5-head Ridge-RLS uncertainty decomposition, kinematic occlusion persistence, switching POMDP HMM filter, Pearl backdoor `predict_intervention`, bounded Dyna replay, and live counterfactual hindsight) |

---

## Quickstart

### 1. Environment Setup

The core runtime and stdlib embodiment suite run directly on Python 3.12+. Optional cognitive/simulation packages live in [`requirements-cognitive.txt`](requirements-cognitive.txt):

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-cognitive.txt
```

Optional ScienceWorld environment (requires Java 8+):

```sh
.venv/bin/python -m pip install -r requirements-scienceworld.txt
```

### 2. CLI Entrypoints

```sh
# Standard bounded organism lifecycle ticks
MARROW_DATA="$PWD/marrow/data" MARROW_SANDBOX="$PWD/marrow/workspace" \
  .venv/bin/python -m marrow.main --ticks 10 --seed 7 --json

# Crash-recovery across SQLite WAL, State, and Sandbox 2PC intents
.venv/bin/python -m marrow.main --recover --json

# Domain-general Unified Active Inference across embodied or scientific arenas
.venv/bin/python -m marrow.main --unified --env embodiment_world --episodes 8 --seed 7 --json
.venv/bin/python -m marrow.main --unified --env catalyst_lab --episodes 10 --seed 7 --json

# Canonical closed-loop Perception-Representation-Memory-Learning organism
.venv/bin/python -m marrow.main --unified-cortex --env embodiment_world --episodes 4 --seed 7 --json

# Phase 1 & Phase 2 end-to-end JSON benchmarks
.venv/bin/python -m marrow.main --runtime-bench
.venv/bin/python -m marrow.main --embodiment-bench
```

### 3. Verification

```sh
.venv/bin/python -m compileall -q marrow && git diff --check
.venv/bin/python -W error::ResourceWarning regression/run_regression.py
.venv/bin/python -W error::ResourceWarning -m unittest discover -s marrow/tests -p "test_*.py"
```

---

## Cognitive Constitution Progress (`14 / 42` `FUNCTIONAL`)

Every capability is promoted from `ABSENT` to `FUNCTIONAL` **only** after `20/20` blind randomized runs with full state reset, verified component ablation (`ablate/`), and independent skeptical code review (`evidence/` & `failures/`). See [`scorecard.md`](scorecard.md).

| Tier | Status | Verified Capabilities (`20/20` Blind + Ablated) |
| --- | --- | --- |
| **Tier 0 — Substrate** | **5 / 5 `FUNCTIONAL`** | [`persistent memory`](evidence/t0_persistent_memory.md), [`long-term identity`](evidence/t0_long_term_identity.md), [`self-maintenance`](evidence/t0_self_maintenance.md), [`autopoiesis`](evidence/t0_autopoiesis.md), [`environmental adaptation`](evidence/t0_environmental_adaptation.md) |
| **Tier 1 — Epistemic Core** | **9 / 9 `FUNCTIONAL`** | [`symbol grounding`](evidence/t1_symbol_grounding.md), [`uncertainty estimation`](evidence/t1_uncertainty_estimation.md), [`confidence calibration`](evidence/t1_confidence_calibration.md), [`predictive calibration`](evidence/t1_predictive_calibration.md), [`epistemic self-awareness`](evidence/t1_epistemic_self_awareness.md), [`metacognition`](evidence/t1_metacognition.md), [`self-modeling`](evidence/t1_self_modeling.md), [`robustness vs self-delusion`](evidence/t1_robustness_vs_self_delusion.md), [`reflection`](evidence/t1_reflection.md) |
| **Tiers 2–5** | `ABSENT` / `UNKNOWN` | Entering **Tier 2 (Generative Core)**; gated strictly by dependency order in [`scorecard.md`](scorecard.md) |

---

## Verified Benchmarks & Guarantees

Measured on Linux `6.18.66-1-lts` (`x86_64`, Python 3.14, Chromium `158.0.8127.107`):

- **Checkpointing & 2PC (`--runtime-bench`):** `0.433 ms` cached vs `4.475 ms` uncached (`10.34x` speedup, `9.53 ms` delta rollback across 50 files); `4.658 ms` 2PC commit / `6.419 ms` abort; `32,678.9 events/sec`; `2,806.2 tasks/sec` sequential / `8,502.6 tasks/sec` parallel DAG wave.
- **Kernel Containment:** Unprivileged `unshare --user --net --pid --fork` + **Landlock LSM ABI 7** blocks outside-sandbox writes (`PermissionError`), disables network egress (`CLONE_NEWNET`), and isolates PID (`pid == 1`) in `65.655 ms`.
- **Embodiment (`--embodiment-bench`):** `filesystem` CAS + unified patch `1.316 ms`, live PTY roundtrip `81.503 ms`, live Headless Chromium CDP navigation + DOM click + AXTree + `\x89PNG` screenshot `672.291 ms`, Damped-LS IK convergence error `2.5e-05`, closed-loop [`EmbodimentEnv`](marrow/embodiment/world.py) pick-and-place `5/5` seeds (`0` collisions, `15.212 ms`); Horizon-6 `UnifiedWorldModel` solves `5/8` embodied episodes (`mean_score=63.2196`, `1` induced skill, `0` destroyed).
- **Phase 3 Perception (`marrow/perception/`):** Precision-weighted multimodal cortex (`VisionCortex` `15.435 ms` per 32x32 RGB frame with centered integral DoG gradient saliency & noise-floor SNR, `AuditoryCortex` `28.845 ms` with `1.110e-16` Goertzel DFT parity & `<= 0.36 Hz` ACF pitch over `100..1600 Hz`, `LanguageCortex` `0.037 ms`, Joseph-stabilized Kalman `ObjectPermanenceTracker` `71.5%/92.5%` 2D blackout calibration, 1D/N-D Cholesky `BayesianPerceptionFusion` `8.882e-16` NumPy parity, cross-modal `SceneGraphBuilder`, `TemporalPerceptor`, bounded `AttentionRouter` & `PerceptualAnomalyDetector`; `37.156 ms/step` multimodal), `MediaStreamRing` + atomic single-2PC rollback via [`RuntimeKernel.perceive_multimodal`](marrow/runtime/kernel.py) ([`phase_03_perception.md`](docs/research/phase_03_perception.md)).
- **Phase 4 Representation (`marrow/representation/`):** Neuro-symbolic representation across all 12 frontiers: scale-normalized Welford `LatentSpace` (`1.9698/2.0` SVD overlap, `1.110e-16` orthogonality, `0.065 ms`, finite over `[-1e308, +1e308]`), invertible MAP-VSA + Fourier SSP `SymbolicSpace` (`1.0` unbind similarity, `0.0099` 2D localization error, `3.294 ms`), alias-consolidating `SymbolTable`, Mahalanobis-exemplar `ConceptSpace`, typed semantic/hierarchical/causal `KnowledgeGraph` (`300/300` Bayes-Ball parity vs `networkx.is_d_separator`, `0.022 ms`), `EpisodicTraceStore`, `StateAbstractor` bisimulation, `FrameSchema`/`SchemaLibrary`, alpha-lifted `ProceduralSchema` macros (`RepresentationCortex.encode_scene` `3.608 ms`), and 2PC [`RuntimeKernel`](marrow/runtime/kernel.py) durability ([`phase_04_representation.md`](docs/research/phase_04_representation.md)).
- **Phase 5 Memory (`marrow/memory/`):** Complete 20-capability unified memory system ([`MemoryCortex`](marrow/memory/cortex.py)): modality-decaying `SensoryMemory`, chunked `WorkingMemory`, Beta-automaticity `ProceduralMemory`, hash-chained `AutobiographicalMemory`, ACT-R [`TemporalIndex`](marrow/memory/dynamics.py) (`2.06x` spacing effect at `t=160`), continuous [`AssociativeHopfield`](marrow/memory/dynamics.py) (`19/20` 50%-masked cue completion in `0.851 ms`), fan-penalized `SpreadingGraph`, `HybridRetriever` with negation guard, `PrioritizedReplayBuffer` + greedy-MDL `ConsolidationEngine` (`1.5714x` compression ratio), `ForgettingPolicy` (`500`-distractor `5,000`-tick needle top-1 recall in `0.68 ms`), labile `ReconsolidationEngine`, DRM-lure + checksum `FalseMemoryDetector`, anti-collusion `MemoryConfidenceModel` (`0.0827` Brier), FTS5+orphan `MemoryRepairEngine`, `IdentityConsistencyEngine`, and atomic `RuntimeKernel` 2PC durability + corruption healing ([`phase_05_memory.md`](docs/research/phase_05_memory.md)).
- **Phase 6 Learning (`marrow/learning/`):** All 17 learning paradigms ([`LearningCortex`](marrow/learning/cortex.py)): nonlinear XOR (`MLPNetwork` `1.00`, `loss=0.0081`), `StreamingKMeans` (`100%` 3-mode purity), InfoNCE `ContrastivePredictiveLearner` (`1.7708 -> 0.3568` loss, `1.00` linear probe), `TD(lambda)` + `ActorCritic` (`1.20` return), `DAgger` covariate shift (`1.00`), `MasteryCurriculumScheduler`, `SharedTrunkMultitaskLearner`, `PrototypicalFewShot` (`1.00`), unseen `AttributeZeroShot` (`1.00`), `InterventionalCausalLearner` (`1.00` vs `0.00` confounded), `Reptile` 6-shot (`0.2912` vs `0.3252`), EWC+Replay `ContinualLearner` (`1.00/1.00` vs naive `0.25` forgetting), and validation-gated `SelfImprovingLearner` wired via `RuntimeKernel` 2PC ([`phase_06_learning.md`](docs/research/phase_06_learning.md)).
- **Test Suites:** All unit, adversarial, conformance, and closed-loop E2E tests in `marrow/tests/` (including [`test_unified_organism_e2e.py`](marrow/tests/test_unified_organism_e2e.py)) plus `39` blind/ablation checks in [`regression/run_regression.py`](regression/run_regression.py) run cleanly with `-W error::ResourceWarning`, enforcing strict module contract/signature/stdlib conformance via [`test_conformance.py`](marrow/tests/test_conformance.py).

---

## Scientific Monograph & Documentation Governance

- **Canonical Living LaTeX Monograph:** [`docs/manuscript/main.tex`](docs/manuscript/main.tex) (chapters [`00`–`10`](docs/manuscript/chapters/), formal glossary/proofs/algorithms/logs [`appendices/`](docs/manuscript/appendices/), [`references.bib`](docs/manuscript/references.bib), [`docs/manuscript/README.md`](docs/manuscript/README.md))
- **Cognitive Constitution Scorecard & Evidence:** [`scorecard.md`](scorecard.md), [`evidence/`](evidence/), [`ablate/`](ablate/), [`beliefs/`](beliefs/), [`failures/`](failures/)
- **Architecture & Boundaries:** [`ARCHITECTURE.md`](ARCHITECTURE.md), [`docs/architecture/MODULES.md`](docs/architecture/MODULES.md), [`docs/architecture/INTEGRATION_MAP.md`](docs/architecture/INTEGRATION_MAP.md)
- **Capability Scorecard & Roadmap:** [`docs/CAPABILITIES.md`](docs/CAPABILITIES.md), [`docs/research/ROADMAP.md`](docs/research/ROADMAP.md)
- **Project Status & Experimental Logs:** [`docs/progress/STATUS.md`](docs/progress/STATUS.md), [`docs/decisions/DECISIONS.md`](docs/decisions/DECISIONS.md), [`docs/validation/FAILURES.md`](docs/validation/FAILURES.md)
- **Module Contracts:** [`marrow/contracts/`](marrow/contracts/)
- **License:** [MIT License](LICENSE)
