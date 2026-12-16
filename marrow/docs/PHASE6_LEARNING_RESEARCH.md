# Phase 6 — Learning: Scientific Foundations, Architecture, Ablations & Frontiers

**Status:** Active Implementation & Verification (Phase 6 Research Monograph)
**Scope:** All 17 Phase 6 capabilities — supervised, unsupervised, self-supervised, reinforcement, imitation, curriculum, continual, online, lifelong, transfer, multitask, few-shot, zero-shot, causal, active learning, meta-learning, and self-improvement.

---

## 1. Stage 1 — Scientific Survey & Algorithmic Taxonomy

Learning is the optimization of internal parameters, abstractions, policies, and learning rules from experience so out-of-sample predictive error, regret, or causal intervention loss drops strictly faster than unadapted priors:

1. **Online Parametric & Deep Supervised Learning:**
   - *Prior Art:* Robbins & Monro (1951); Kingma & Ba (2015) Adam; Goodfellow, Bengio, & Courville (2016) *Deep Learning*.
   - *Mechanism:* Bounded gradient-clipped stochastic optimization over linear/GLMs and smooth nonlinear tanh MLPs with L2 weight decay prevents gradient explosions while supporting strictly finite online updates.
2. **Unsupervised & Self-Supervised Representation Discovery:**
   - *Prior Art:* Sculley (2010) Mini-Batch K-Means; Oord, Li, & Vinyals (2018) Contrastive Predictive Coding (CPC / InfoNCE).
   - *Mechanism:* Online clustering discovers Voronoi prototypes without labels; self-supervised CPC maximizes cosine/bilinear agreement between predicted next-step latent representations $\hat{z}_{t+1} = W_{\text{trans}} z_t$ and true encoded transitions $z_{t+1}$ relative to sampled negative frames, providing downstream linearly separable structure.
3. **Reinforcement & Imitation Learning (Control & Sequential Decisions):**
   - *Prior Art:* Sutton & Barto (2018) $TD(\lambda)$, SARSA/Q-learning, Advantage Actor-Critic (A2C); Pomerleau (1989) ALVINN BC; Ross, Gordon, & Bagnell (2011) DAgger (*Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*).
   - *Mechanism:* Online TD bootstrapping learns value-backed policies from sparse rewards; DAgger eliminates covariate shift of pure behavioral cloning by querying oracle corrections on the learner's induced state trajectory.
4. **Curriculum, Continual & Lifelong Learning (Plasticity–Stability):**
   - *Prior Art:* Bengio et al. (2009); Oudeyer, Kaplan, & Hafner (2007) Intrinsic Motivation / Learning Progress; Kirkpatrick et al. (2017) Elastic Weight Consolidation (EWC); Robins (1995) / Rolnick et al. (2019) experience replay.
   - *Mechanism:* Combining diagonal Fisher weight-anchoring ($\frac{\lambda}{2}\sum_i F_i (\theta_i - \theta_i^*)^2$) with prioritized rehearsal buffer replay breaks the catastrophic forgetting bottleneck of naive sequential SGD across shifting task distributions.
5. **Multitask, Transfer, Few-Shot & Zero-Shot Generalization:**
   - *Prior Art:* Caruana (1997) Multitask Learning; Snell, Swersky, & Zemel (2017) Prototypical Networks; Lampert, Nickisch, & Harmeling (2014) Attribute-Based Zero-Shot Classification.
   - *Mechanism:* Shared representation trunks amortize inductive bias across related tasks; metric prototypes generalize from 1–5 support shots; attribute bilinear compatibility predicts wholly unseen classes from structured descriptors.
6. **Causal Learning, Active Learning, Meta-Learning & Safe Self-Improvement:**
   - *Prior Art:* Pearl (2009); Peters, Janzing, & Schölkopf (2017) *Elements of Causal Inference*; Settles (2009) Active Learning; Finn, Abbeel, & Levine (2017) MAML; Nichol, Achiam, & Schulman (2018) Reptile; Schmidhuber (2003) Gödel Machine / guarded optimization.
   - *Mechanism:* Separating $P(Y \mid do(X))$ interventional samples from $P(Y \mid X)$ avoids spurious confounders under covariate shift; margin/QBC query selection lowers label complexity; Reptile meta-initialization accelerates adaptation to brand-new tasks within $K=5$ gradient steps; held-out validation + atomic rollback prevents Goodhart overfitting during self-improvement.

---

## 2. Stage 2 & 3 — Existing MARROW Audit & Integration Architecture

| Existing Subsystem | Capabilities Already Present | Gaps Addressed in Phase 6 | Integration |
|---|---|---|---|
| `epistemic/hypotheses.py` & `abstraction.py` | Discrete tabular factored prequential NLL/Brier & MDL feature mask | No continuous gradient optimization, MLP, CPC, RL TD/A2C, or EWC | Keep intact; compose causal features cleanly |
| `epistemic/causal.py` & `counterfactual.py` | Discrete stratified CMH/Fisher ATE + Z3 hazard verification | Continuous interventional linear/logistic estimation & causal invariance vs confounding | Complement cleanly via `InterventionalCausalLearner` |
| `epistemic/self_improve.py` | Discrete `CognitiveOrganism` locked-suite tuning | Continuous strategy/hyperparameter optimization + validation/safety rollback over learning modules | Extend with unified `SelfImprovingLearner` |
| `memory/dynamics.py` | `PrioritizedReplayBuffer`, `ConsolidationEngine` | Replay-driven weight rehearsal + Fisher anchoring | Compose replay principles deterministically using `Rng` |
| `representation/spaces.py` | Welford `LatentSpace`, MAP/SSP `SymbolicSpace`, `ConceptSpace` | Contrastive self-supervision, Reptile meta-weights, DAgger/RL policies | Feed extracted features & compose in `LearningCortex` |

---

## 3. Unified Pure-Stdlib Phase 6 Architecture (`marrow/learning/`)

1. **`marrow/learning/parametric.py`**: `OnlineLinearLearner`, `MLPNetwork`, `StreamingKMeans`, `ContrastivePredictiveLearner`, `SharedTrunkMultitaskLearner`, `ReptileMetaLearner`.
2. **`marrow/learning/interactive.py`**: `TemporalDifferenceLearner`, `ActorCriticLearner`, `DAggerImitationLearner`, `MasteryCurriculumScheduler`, `PrototypicalFewShotLearner`, `AttributeZeroShotLearner`, `InterventionalCausalLearner`, `ActiveQuerySelector`.
3. **`marrow/learning/continual.py`**: `ContinualLearner` (EWC Fisher + Replay), `SelfImprovingLearner` (diagnosis, candidate search, held-out gate, atomic rollback).
4. **`marrow/learning/cortex.py`**: Unified closed-loop `LearningCortex` with JSON `export_state()`/`load_state()`, strict finiteness/determinism, and `RuntimeKernel` atomic 2PC persistence (`learning_state` / `learning_summary`).

---

## 4. Capability Coverage (17/17)

| # | Capability | Implementation | Ablation / Quantitative Gate |
|---|---|---|---|
| 1 | Supervised | `OnlineLinearLearner`, `MLPNetwork` | Separates non-linear XOR-like decision boundary (`>90%` accuracy vs linear `~50%`) |
| 2 | Unsupervised | `StreamingKMeans` | Recovers planted 3-cluster Gaussian modes (`purity > 0.90`, ARI > 0.80) |
| 3 | Self-supervised | `ContrastivePredictiveLearner` | InfoNCE loss decreases; linear probe on frozen CPC latents beats random features |
| 4 | Reinforcement | `TemporalDifferenceLearner`, `ActorCriticLearner` | Episodic return rises monotonically on MDP bandits/grid tasks vs random policy |
| 5 | Imitation | `DAggerImitationLearner` | Converges faster & achieves higher rollout match than passive BC under covariate shift |
| 6 | Curriculum | `MasteryCurriculumScheduler` | Reaches final tier mastery in strictly fewer episodes than hard-only baseline |
| 7 | Continual | `ContinualLearner` (EWC+Replay) | Retains Task A accuracy (`<=10%` drop) after Task B vs naive SGD (`>30%` forgetting) |
| 8 | Online | `OnlineLinearLearner`, `MLPNetwork`, `StreamingKMeans` | Single-sample streaming updates converge without storing raw full-history dataset |
| 9 | Lifelong | `ContinualLearner` | Sequential stability across 3+ distinct task distributions with bounded memory |
| 10 | Transfer | `SharedTrunkMultitaskLearner` | Pretrained trunk reaches target held-out accuracy with fewer steps than fresh init |
| 11 | Multitask | `SharedTrunkMultitaskLearner` | Shared trunk learns simultaneous multi-head classification above `85%` on all tasks |
| 12 | Few-shot | `PrototypicalFewShotLearner` | Classifies novel classes cleanly (`>=85%`) from $K=3$ support examples per class |
| 13 | Zero-shot | `AttributeZeroShotLearner` | Predicts unseen classes from attribute signatures (`>80%`) with zero training labels |
| 14 | Causal | `InterventionalCausalLearner` | Resists confounded spurious feature (`corr=0.9`), predicting invariant $do(X)$ effect |
| 15 | Active learning | `ActiveQuerySelector` | Margin/uncertainty querying achieves higher accuracy at equal label budget vs random |
| 16 | Meta-learning | `ReptileMetaLearner` | Adapts to unseen sinusoidal/classification tasks in 5 steps vs unadapted baseline |
| 17 | Self-improvement | `SelfImprovingLearner` | Improves validation score via parameter search & rejects/rolls back degraded candidates |

---

## 5. Empirical Results, Ablations, Benchmarks & Independent Adversarial Audit

Measured directly on Linux (`x86_64`, Python 3.14, strictly pure Python stdlib + `marrow.core.rng.Rng`):

| Experiment / Ablation | Observed Measurement | Scientific Interpretation / Boundary |
|---|---|---|
| **Nonlinear Supervised Learning (XOR)** | `MLPNetwork`: **`1.00` accuracy**, `loss = 0.0081` vs `OnlineLinearLearner`: `0.50` accuracy | Analytic 2-layer tanh backprop solves non-linearly separable tasks outside linear hyperplane capacity |
| **Unsupervised Clustering (`StreamingKMeans`)** | 3-mode Gaussian clusters (`N=45`): **`100%` cluster purity**, quantization MSE `< 0.20` | Deterministic furthest-point seeding + online centroid updates recover planted modes without labels |
| **Self-Supervised Learning (`ContrastivePredictiveLearner`)** | InfoNCE loss drops **`1.7708 -> 0.3568`** across 25 epochs; downstream linear probe achieves **`1.00` accuracy** | Predictive latent coding extracts trajectory invariants cleanly from raw unlabeled transition streams |
| **Reinforcement Control (`TD(lambda)` & `ActorCritic`)** | 2-step chain MDP: **`1.20` mean return** (`TD`) and **`1.20` mean return** (`A2C`) over greedy evaluation episodes (optimal ceiling `1.20` vs `0.25` random) | Eligibility-trace Q/SARSA and Advantage Actor-Critic both solve sparse multi-step credit assignment |
| **Imitation (`DAgger` vs Passive BC)** | Off-distribution shift recovery states: **`DAgger 1.00`** vs passive `BC` deviation | Active learner rollout queries eliminate off-policy covariate shift without full trajectory resets |
| **Continual / Lifelong (`ContinualLearner` EWC+Replay vs Naive SGD)** | Competing 4-class Task A $\to$ Task B (`COMP_4CLS`): **EWC+Replay retains `A=1.00`, `B=1.00`** (`0.00` forgetting) vs **Naive SGD (`ewc=0, replay=0`): `A=0.25`, `B=1.00`** (`75%` catastrophic forgetting) | Combining diagonal Fisher anchors with seeded reservoir replay preserves Task A amidst competing softmax updates |
| **Causal Interventional vs Confounded** | Confounder-inverted test shift: **Interventional `1.00` accuracy** vs **Observational `0.00` accuracy** (`confounding_gap = 2.2304`) | Separating randomized $do(X)$ samples prevents catastrophic reliance on spurious observational correlates |
| **Meta-Learning (`Reptile` 6-shot vs Scratch)** | Unseen angle 6-step adaptation: **Reptile `0.2912` loss** vs random scratch `0.3252` (`25` meta-updates in **`23.4 ms`**) | First-order meta-initialization accelerates adaptation to held-out tasks with zero second-order Hessians |
| **Curriculum, Few-Shot, Zero-Shot, Active, Self-Improve** | Mastery curriculum (`0.80` promote / `<0.35` regress); 3-shot `Prototypical` `1.00`; unseen `AttributeZeroShot` `1.00`; Margin `ActiveQuerySelector` hits exact boundary `{1, 3}`; `SelfImprovingLearner` promotes genuine validation gains & atomically rolls back failed candidates | Covers full spectrum from zero-label attribute priors to held-out guarded self-modification |
| **Independent Adversarial Audit (`25a2c89b`)** | First pass caught `21` defects (`4 CRITICAL`, `7 HIGH`, `8 MEDIUM`, `2 LOW` including exact $1/D$ multi-output gradient scaling, EWC deep validation, atomic `load_state` across 11 classes, single-step L2 in CPC, RNG draw-counter parity); second pass caught `3` subtle bounds/task checks | All `24` findings resolved and regression-tested cleanly in `tests/test_learning.py` |

### Remaining Scientific & Engineering Frontiers (Honest Boundaries)

1. **Pure-Python Gradient Throughput on High-Dimensional Sensory Tensors:** Pure-stdlib nested Python loops (`MLPNetwork`, `ContrastivePredictiveLearner`) run sub-millisecond to tens of milliseconds for low/mid-dimensional latent states ($D \le 64$), whereas million-parameter convolutional vision backbones require hardware SIMD/GPU acceleration (`PyTorch`/`JAX`).
2. **Exact Second-Order / Full-Covariance Natural Gradients & MAML Hessians:** `ContinualLearner` uses diagonal Fisher approximations (EWC) and `ReptileMetaLearner` uses first-order finite trajectories rather than dense Kronecker-factored Fisher (K-FAC) or second-order meta-Jacobians.
3. **Autonomous Discovery of New Objective Loss Functions:** `SelfImprovingLearner` searches hyperparameters/strategies over existing optimization templates and held-out splits rather than synthesizing de-novo symbolic differentiable architectures unconstrained.

