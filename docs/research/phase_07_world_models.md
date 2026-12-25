# Phase 7 — Unified World Models (`marrow/epistemic/unified_world.py`, `counterfactual.py`, `unified_planner.py`, `unified_organism.py`)

## Summary of Implemented Capabilities

All 13 Phase 7 capabilities live inside the canonical closed-loop [`UnifiedOrganism`](file:///home/Azie/marrow/marrow/unified_organism.py) pipeline under pure Python stdlib (plus `z3`/`scipy`/`networkx` isolated in [`causal.py`](file:///home/Azie/marrow/marrow/epistemic/causal.py)) with zero hardcoded domain verbs or private simulator oracle access:

| Capability | Implementation | Location |
| --- | --- | --- |
| Transition & Predictive Models | Precondition-effect `(act, req, eff)` operators + pure-stdlib 5-head Sherman-Morrison bootstrap Ridge-RLS continuous ensemble | [`UnifiedWorldModel`](file:///home/Azie/marrow/marrow/epistemic/unified_world.py) |
| Epistemic vs Aleatoric Uncertainty | Bootstrap head disagreement + leverage variance (`epistemic_var`) decoupled from OOB/prequential squared-error noise floor EMA (`aleatoric_var`) | [`_ContinuousDynamicsEnsemble`](file:///home/Azie/marrow/marrow/epistemic/unified_world.py) |
| World-Model Calibration | Pre-update prequential discrete Brier/ECE + normalized residual continuous 95%/68% CI coverage (`calibration_report()`) | [`UnifiedWorldModel.calibration_report`](file:///home/Azie/marrow/marrow/epistemic/unified_world.py) |
| Causal & Intervention Prediction | Per-step `is_intervention` tracking + Pearl backdoor stratification `P(Y | do(a), s)` over interventional strata (`predict_intervention()`) | [`UnifiedWorldModel.predict_intervention`](file:///home/Azie/marrow/marrow/epistemic/unified_world.py), [`CausalModel`](file:///home/Azie/marrow/marrow/epistemic/causal.py) |
| Counterfactual Simulation | Domain-general Abduction–Action–Prediction + live closed-loop post-failure hindsight updates to RL & state-conditioned hazard memory | [`CounterfactualEngine`](file:///home/Azie/marrow/marrow/epistemic/counterfactual.py), [`UnifiedOrganism._apply_counterfactual_hindsight`](file:///home/Azie/marrow/marrow/unified_organism.py) |
| Object Persistence | Kinematic inertia propagation (`x, y, z, vx, vy, vz`) with `0.90^k` confidence decay during occlusion ticks | [`UnifiedWorldModel.track_object_step`](file:///home/Azie/marrow/marrow/epistemic/unified_world.py) |
| Hidden-State Estimation | Dynamic 2-state Bayesian HMM filter (`_LatentHMMFilter`) with mid-episode contradiction switch detection | [`UnifiedWorldModel.update_hidden_belief`](file:///home/Azie/marrow/marrow/epistemic/unified_world.py) |
| Temporal Abstraction & Hierarchy | Multi-step SMDP macro-option extraction in `consolidate()` (`_macro_transitions`) + hierarchical BFS/EFE rollout beam planning (`plan_rollout_efe`) | [`UnifiedWorldModel.plan_rollout_efe`](file:///home/Azie/marrow/marrow/epistemic/unified_world.py) |
| Bounded Imagination | Uncertainty-gated Dyna rollouts (`imagine_rollouts`) training TD RL & state-scoped hazard warnings without inflating `HypothesisEngine.n_eff` | [`UnifiedWorldModel.imagine_rollouts`](file:///home/Azie/marrow/marrow/epistemic/unified_world.py), [`UnifiedOrganism._apply_dyna_imagination`](file:///home/Azie/marrow/marrow/unified_organism.py) |

## Reproducible Benchmarks & Controlled Ablations

Source: [`marrow/research/phase7_world_model_study.py`](file:///home/Azie/marrow/marrow/research/phase7_world_model_study.py) (`python -m marrow.research.phase7_world_model_study`).

- **P7-A Continuous Uncertainty, Calibration & Occlusion (`seed=20261221`):**
  - Epistemic std shrinks with sample count: `0.0689` ($N=4$) $\to$ `0.0073` ($N=144$, shrink ratio `0.1056`).
  - OOD epistemic uncertainty ratio: `0.101` (OOD) vs `0.0073` (ID) = `13.88x`.
  - Aleatoric noise floor estimate: `0.0839` vs ground-truth $\sigma_{\text{noise}} = 0.0800$.
  - Strictly prequential continuous calibration: `92.61%` CI95 coverage, `70.07%` CI68 coverage, RMSE `0.0864`.
  - Multi-tick spatial occlusion (`36` points): persistence RMSE `0.0000` vs naive freeze ablation `2.6974` (`t = 6.133, p = 0.0`).
- **P7-B Confounded Observational vs Interventional Backdoor (`predict_intervention`):**
  - Observational reversal trap present: pooled `P_obs(solved | boost) = 0.3947 < P_obs(solved | wait) = 0.6364`.
  - Backdoor interventional adjustment corrects reversal cleanly: `P_backdoor(solved | do(boost)) = 0.4342 > P_backdoor(solved | do(wait)) = 0.2171` (`do(boost | mild) = 1.0000` vs `do(wait | mild) = 0.5000`).
- **P7-C Dynamic Switching POMDP HMM Filter (`37` switched episodes):**
  - Post-switch latent tracking accuracy: Dynamic HMM `0.9095` vs Static Bayesian ablation `0.4685` (`mean_paired_gain = +0.4411, t = 7.627, p = 0.0`).
- **P7-D Multi-Step Delayed-Hazard `LockboxDelayedEnv` (`6` seeds $\times$ `8` test eps):**
  - `FULL` (Hierarchical SMDP + Horizon-K + EFE): `1.0000` solve rate, `0.0000` hazard rate, `+10.25` mean reward (`9` induced macros).
  - `MYOPIC_NO_HORIZON` ablation: `0.0000` solve rate, `0.2500` hazard destruction, `-2.3563` mean reward (`paired_gain = +1.0000, p = 0.0`).
  - Honest saturation observation: at `12` training episodes on deterministic `LockboxDelayedEnv`, `no_counterfactual` and `no_imagination` also achieve `1.0000` (`0.00` delta), because deterministic BFS saturates all prerequisite edges; causal effects of those modules emerge under 1-shot safety avoidance (`P7-E`) and low-shot Q-value generalization (`P7-F`).
- **P7-E One-Shot Counterfactual Safety Attribution (`6` seeds):**
  - Safe-minus-fatal Q-value separation: `CF = +0.0347` vs `NO_CF = 0.0000` (`mean_cf_updates = 1.0`, `cf_memory_records = 1.0`, `p = 0.0`).
- **P7-F Bounded Dyna Imagination Replay (`6` seeds):**
  - Real evidence invariance preserved (`0` synthetic episodes/hypotheses added); OOD uncertainty cutoff (`max_epistemic_std=0.0001`) truncates cleanly (`[0, 0, 0, 0, 0, 0]`).
  - Low-shot TD Q-value separation (`commit - probe_gauge` on energized state): `Dyna = +0.1163` vs `NO_Dyna = +0.0794` (`mean_paired_gain = +0.0369, t = 2.085, p = 0.037066`).
- **Colab Cloud Scaling & Post-Upgrade Verification (`20261225T062123Z_2b1407c8`, `20261225T062418Z_83f06914`):**
  - Upgraded `plan_horizon_k(horizon=12, expansions < 4096)` and `plan_rollout_efe(horizon=8, beam_width=12)` (`P7` 11-step plan found `1.0000` vs `0.0000`, `p = 0.0`), `_ep_raw_sequences` cap `1024`, `vsa_dim=512`, and `PrioritizedReplayBuffer(capacity=4096)` (`1.0000` vs `0.0000` early retention).
  - Reverted naive `_ContinuousDynamicsEnsemble(n_heads=10, max_dims=48)` after falsification showed it regressed `P7F` (`0.1048 < 0.1066`); post-upgrade 6-seed Colab run preserved `P7E` (`0.0347 vs 0.0, p = 0.0`) and `P7F` (`0.1163 vs 0.0794, p = 0.037066`).

## Falsified Defects Discovered & Resolved During Phase 7 Audits
1. **Noisy-TV counter starvation (`probe_gauge` changing `decoy=0,1,2...`):** Unfiltered state-action sets kept `sa_seen=False` on monotonic counters, starving `irreversible` exploration (`0/48` baseline). Solved via qualitative boolean delta checks, explicit observation-verb saturation, and exhausted-safe relaxation.
2. **`target.*` vs `entity.*` prefix mismatch in `UnifiedActiveInferencePlanner`:** Forward BFS and EFE rollout previously queried `base_feats` (`unit_a.*`) against `_operator_transitions` (`target.*`), failing every precondition match.
3. **Unconditional `MemoryCortex.record_semantic()` veto poisoning:** State-less counterfactual/Dyna warnings poisoned `MemoryCortex` vetoes across unrelated safe states; converted to state-signature-bound episodic traces.
4. **Latent-arg `wrong_submission` counterfactual bias:** Attributing terminal decision errors on hidden-state episodes (`CausalLab`) without true $Z$ corrupted exploration masks; excluded latent-arg `wrong_submission` guesses from counterfactual regret.
5. **Precondition-free `_op_deltas` rollout hallucinations & `PrioritizedReplayBuffer.push` lowest-priority eviction `KeyError` (`capacity=512`):** Fixed both cleanly.
