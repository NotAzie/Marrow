# STATUS

## Research gate

- **Google Colab Cloud Execution, Drive Artifact Persistence & Hardware-Unconstrained Scaling Audit (`HEAD`):**
  - Configured official `googlecolab/colab-mcp` (`v1.0.1`) + Google Drive persistent workspace (`/content/drive/MyDrive/MARROW_Cloud`) via [`cloud_experiment.py`](file:///home/Azie/marrow/marrow/research/cloud_experiment.py) (`ExperimentTracker`, `resolve_drive_workspace`, `collect_runtime_metadata`) and [`notebooks/marrow_colab_runner.ipynb`](file:///home/Azie/marrow/notebooks/marrow_colab_runner.ipynb), keeping GitHub synchronized with source code while storing manifests/logs/artifacts in Drive.
  - **Empirically verified scaling upgrades (Colab `20261225T062123Z_2b1407c8`, `cloud_phase0_7_scaling_audit.py`):**
    - `P5_hopfield_vsa_64_vs_512` (`200` patterns, 80% masked, 6 seeds): `vsa_dim=512` **`1.0000`** vs `vsa_dim=64` `0.9733` (`+0.0267, t = 5.219, p = 0.0`). Upgraded `RepresentationCortex` & `MemoryCortex` default `vsa_dim=512` in `UnifiedOrganism` and `AssociativeHopfield(max_patterns=4096)`.
    - `P5_replay_cap_512_vs_4096` (`stream_len=1200`, 6 seeds): `capacity=4096` **`1.0000`** early-task retention vs `capacity=512` `0.0000` (`+1.0000, t = 99.0, p = 0.0`). Upgraded `PrioritizedReplayBuffer(capacity=4096)` and `RepresentationCortex(max_traces=4096)`.
    - `P6_continual_hidden16_vs_48` (6 conflicting 4D nonlinear quadrant-XOR tasks, 6 seeds): Naive `hidden_dim=48` alone yielded `0.0000` gain (`0.5451` vs `0.5451`) due to single shared binary readout collapse; adding task-balanced reservoir replacement and optional `task_name`-conditioned `OnlineLinearLearner` heads over `MLPNetwork.encode_hidden(x)` in [`ContinualLearner`](file:///home/Azie/marrow/marrow/learning/continual.py) raised accuracy from `0.5382` to **`0.7170`** (`+0.1788, t = 7.111, p = 0.0`).
    - `P7_horizon_6_vs_12` (10-stage `DeepChainEnv` with greedy decoy trap, 4 seeds): `plan_horizon_k(..., horizon=12, expansions < 4096)` finds the full 11-step plan **`1.0000`** vs `horizon=6` `0.0000` (`+1.0000, t = 99.0, p = 0.0`), while end-to-end `UnifiedOrganism` solve rate matches at `0.7500` vs `0.7500` via novelty/causal fallback. Upgraded `plan_horizon_k(horizon=12)`, `plan_rollout_efe(horizon=8, beam_width=12)`, and `_ep_raw_sequences` cap `1024`.
  - **Negative scaling results caught & reverted by falsification:** Naive inflation of `_ContinuousDynamicsEnsemble(n_heads=10, max_dims=48)` regressed `P7F` Dyna Q-gap (`0.1048 < 0.1066`) and inflating `consolidate()` Dyna rollouts to `(16, 6)` added no gain; reverted both to `(n_heads=5, max_dims=20)` and `(max_rollouts=6, horizon=3)`.
  - **Post-upgrade Colab multi-suite run (`857.91s` total):** `phase7_post_upgrade_cloud` (`20261225T062418Z_83f06914`) preserved full P7A–P7F metrics (`P7E` `+0.0347 vs 0.0, p = 0.0`; `P7F` `0.1163 vs 0.0794, t = 2.085, p = 0.037066`); `epcp_validation_study` (`rc=0`) and `phase0_frontier_experiments` (`rc=0`) passed cleanly.
  - **Algorithmic Redesign Audit (Colab `20261225T065742Z_b75f9b5f`, `cloud_algorithmic_audit.py`):**
    - **Goal-Guided Weighted A\* (`plan_horizon_k`) vs FIFO BFS:** Replacing uninformed FIFO `deque` with backward-relaxed-distance Weighted A\* (`w=1.5`) solved **`4/4`** branching multi-distractor chains (`42, 72, 104, 130` expansions) vs BFS **`2/4`** (`255, 1279, 4096, 4096`, failing at 12 distractors; `+0.50` solve gain). Integrated into [`UnifiedWorldModel.plan_horizon_k`](file:///home/Azie/marrow/marrow/epistemic/unified_world.py).
    - **Proportional Tail-Risk Expectation (`plan_rollout_efe`):** Replaced fixed `0.08 * risk_penalty` heuristic with `haz_emp * risk_penalty`; stochastic catastrophic-tail MDP benchmark scored `+1.0` (`0.0` hazard) vs mode-only `-4.7833` (`0.3083` hazard, `+5.7833, t = 7.354, p = 0.0`).
    - **Falsified algorithmic candidates (not promoted):** Unnormalized `RFF-48` (`0.1919` vs `0.1895`) and `Poly+Trig-RLS` (`0.2898` vs `0.2678, p = 0.0235`) did not beat Linear Ridge-RLS on `N <= 320` prequential dynamics; single-head `Adam + A-GEM` (`0.5590` vs `0.5434, p = 0.4633`) did not resolve label-conflicting tasks without task-conditioned heads (`0.7170`).
  - **Cloud-Native Continuous Organism Daemon ([`continuous_organism.py`](file:///home/Azie/marrow/marrow/continuous_organism.py), Colab `20261225T070316Z_c12b6b8a`):**
    - Replaced stop-and-wait-only execution with [`ContinuousCognitiveDaemon`](file:///home/Azie/marrow/marrow/continuous_organism.py) running 3 concurrent background workers (consolidation + Dyna imagination, continuous calibration + autobiographical chain-integrity JSONL telemetry to Drive, and autonomous background research) over thread-safe `CognitiveStore` (`check_same_thread=False`, `RLock`-guarded).
    - **Colab benchmark (`4` seeds $\times$ `12` train + `6` test):** Matched synchronous solve rate (`0.7083` vs `0.7083`) and slightly lower foreground episode latency (`2020.13 ms` vs `2039.25 ms`) while executing `10.75` background consolidation cycles and `8.0` continuous calibration/integrity telemetry audits concurrently.
  - **Phase 0 Scientific Maturity Upgrades (Colab `20261225T071022Z_ac395a8d`):**
    - **Minimax Adversarial Trust ([`MinimaxTrustEngine`](file:///home/Azie/marrow/marrow/epistemic/beliefs_v2.py)):** Non-stationary Discounted Hedge mixed-strategy trust engine over `(0.85, 0.62, 0.50, 0.15)` defeated feedback-reactive `reactive_bait_adversary` (`0.22818` Brier vs stationary `0.23769`, `Sticky-HMM` `0.25262`, `BMA` `0.25432`, and `BOCPD` `0.25856`), while `Sticky-HMM` remains strongest on non-reactive `tactical_deceiver_single` (`0.18106`) and `strategic_full_team` (`0.05341`).
    - **Multivariate PC Causal Discovery ([`CausalModel.discover_structure`](file:///home/Azie/marrow/marrow/epistemic/causal.py)):** Added PC-stable $G^2$ conditional independence skeleton discovery, unshielded v-structure collider orientation, and Meek Rule 1 propagation, recovering `X -> Z <- Y, Z -> W` from observational data.
  - **Phase 1 Core Runtime Cloud Audit (Colab `20261225T072029Z_21f3bdab`):**
    - Colab `--runtime-bench` exposed an overlayfs `fsync` bottleneck on per-event [`EventBus.publish`](file:///home/Azie/marrow/marrow/runtime/events.py) (`200.7 events/sec`). Added atomic single-fsync [`EventBus.publish_batch`](file:///home/Azie/marrow/marrow/runtime/events.py) (`15,086.1 events/sec` vs `205.1` single, **`73.54x` speedup** in Colab while preserving CRC-32 + `fsync` durability), alongside `checkpoint_stat_cache` (`10.18x` speedup) and `posix_rlimit` container isolation fallback (`60.49 ms`).
    - **Phase 3–7 Full-Suite Colab Verification (`0367e3f`):** `python3 -W error::ResourceWarning -m unittest discover -s marrow/tests -p test_*.py -v` passed **`792/792` tests (`OK`, `skipped=14` container/optional browser checks) in `2438.61s`** inside Google Colab, including `test_perception.py` (`11/11 OK` in `10.39s`).
  - **Phase 8 Reasoning (`marrow/reasoning/`, Colab `20261225T094548Z_8b2d9308`):**
    - Implemented pure-stdlib [`ReasoningCortex`](file:///home/Azie/marrow/marrow/reasoning/cortex.py) wired into [`UnifiedOrganism`](file:///home/Azie/marrow/marrow/unified_organism.py): parsimonious backward-chaining [`AbductiveReasoner`](file:///home/Azie/marrow/marrow/reasoning/abduction_analogy.py) (generating 3+ minimal consistent explanations with nogood pruning), Gentner Structure-Mapping [`AnalogicalMapper`](file:///home/Azie/marrow/marrow/reasoning/abduction_analogy.py) (1-to-1 relational alignment + candidate inference transfer), Allen 13-relation Interval Algebra + 2D spatial cycle checker [`TemporalSpatialReasoner`](file:///home/Azie/marrow/marrow/reasoning/formal_hybrid.py), defeasible [`DeonticLegalReasoner`](file:///home/Azie/marrow/marrow/reasoning/formal_hybrid.py) (`priority` + `lex_specialis`), and Gaussian elimination + Shannon-EIG experiment designer [`MathematicalScientificReasoner`](file:///home/Azie/marrow/marrow/reasoning/formal_hybrid.py).
    - Verified in Colab (`20/20 OK` in `6.97s` across `test_conformance.py` + `test_reasoning.py`; 20-interval Allen propagation `41.87 ms`, 12x12 linear solve `0.21 ms`).
  - **Phases 15–26 Full-Roadmap Saturation (`HEAD`, Colab `20261225T125113Z_260e132b` & `20261225T125445Z_285756cc`):**
    - **Phase 15 (Autopoiesis & Self-Repair):** Added [`UnifiedOrganism.self_repair`](file:///home/Azie/marrow/marrow/unified_organism.py) repairing corrupted planner weights/caches, metacognitive stats, and out-of-range homeostatic drives while verifying SQLite `PRAGMA quick_check` and autobiography chain integrity; wired into [`ContinuousCognitiveDaemon`](file:///home/Azie/marrow/marrow/continuous_organism.py) background audits (`cloud_phase15_autopoiesis_study.py`: `1.00` self-repair, `1.00` daemon auto-healing).
    - **Phases 16–20:** Added [`PragmaticDialogueGrounder`](file:///home/Azie/marrow/marrow/epistemic/text_grounding.py) (speech-act, anaphora, ambiguity clarification), [`reprioritize_milestones`](file:///home/Azie/marrow/marrow/cognition/tasks.py) (dynamic DAG pruning + critical-path value/effort), [`CurriculumGenerator`](file:///home/Azie/marrow/marrow/learning/continual.py) (Goldilocks LP selection), [`SwarmBeliefAggregator`](file:///home/Azie/marrow/marrow/epistemic/beliefs_v2.py) (Byzantine trimmed log-odds + ToM deception filtering), and [`MathematicalScientificReasoner.discover_empirical_law`](file:///home/Azie/marrow/marrow/reasoning/formal_hybrid.py) (MDL BIC law discovery + out-of-sample falsification).
    - **Phases 21–26:** Added [`synthesize_and_verify_tool`](file:///home/Azie/marrow/marrow/cognition/verify.py) (AST-whitelisted expression synthesis), [`AnalogicalMapper.transfer_policy_by_analogy`](file:///home/Azie/marrow/marrow/reasoning/abduction_analogy.py), [`safety_envelope_check`](file:///home/Azie/marrow/marrow/embodiment/robotics.py), [`UnifiedOrganism.explain_last_decision`](file:///home/Azie/marrow/marrow/unified_organism.py), and obfuscation-normalized [`red_team_prompt_injection`](file:///home/Azie/marrow/marrow/cognition/verify.py) wired into [`UnifiedOrganism.step`](file:///home/Azie/marrow/marrow/unified_organism.py) alongside `self.dialogue` and `self.curriculum`.
    - **Colab verification (`cloud_phases_16_to_26_study.py`, manifest `20261225T125726Z_fd5423f2`, seeds `11, 13, 17, 19`, `PASS`):** `1.00` across `p16_rate..p25_rate`; **`28/28 OK` in `3.963s`** on Colab across `test_conformance.py` and all Phase 9–26 E2E tests.

  - **Phase 14 Self-Improvement, Metacognitive Diagnosis & Safe Evolution (`515ab3e`, Colab `20261225T124708Z_f5003b9d`):**
    - Unified [`SelfImprovementEngine`](file:///home/Azie/marrow/marrow/epistemic/self_improve.py) across both `EpistemicOrganism` and [`UnifiedOrganism`](file:///home/Azie/marrow/marrow/unified_organism.py) (`_get_abstractor`, `_get_use_mdl`, `_persist_organism`, plus `planner_weights` SQLite persistence in `unified_epistemic`), added `evolve_candidates` (MAP-Elites Quality-Diversity hyperparameter evolution via `CreativeSynthesizer`), and added SHA-256 `proposal_digest` provenance.
    - Added Phase 10/7 diagnostic hooks (`metacognitive_overconfidence`, `world_model_miscalibrated`) and enforced a tamper/safety-floor invariant rejecting any candidate with `risk_penalty < 100.0` or `epistemic_weight < 10.0`.
    - **Colab multi-seed benchmark (`cloud_phase14_self_improve_study.py`, seeds `11, 13, 17, 19`, `PASS`):** `1.00` diagnostic coverage, `1.00` Goodhart dev-only & `baseline_override` tamper rejection with zero-residue rollback, `1.00` valid promotion (`8.0 -> 70.0` epistemic weight, `risk_penalty >= 100.0`), and `1.00` MAP-Elites non-grid evolution (`8–12` niches filled, 64-hex `proposal_digest`).
    - **Colab verification (`24/24 OK` in `3.849s`):** `test_conformance.py`, `test_phase9_*`, `test_phase10_*`, `test_phase11_*`, `test_phase12_*`, `test_phases_9_to_12_cell_hardening`, `test_phase13_*`, and `test_phase14_self_improvement_unified_metacog_and_safety_floor`.

  - **Phase 13 Creativity, Quality-Diversity & Conceptual Blending (`6d4f430`, Colab `20261225T123938Z_b3f62c71`):**
    - Added [`CreativeSynthesizer`](file:///home/Azie/marrow/marrow/reasoning/abduction_analogy.py) (wired into [`ReasoningCortex.creative`](file:///home/Azie/marrow/marrow/reasoning/cortex.py)) implementing Quality-Diversity MAP-Elites repertoire search (`map_elites_search`), Fauconnier-Turner conceptual blending (`blend_concepts` via `AnalogicalMapper`), and world-model-grounded 2-step composite operator synthesis (`synthesize_composite_operators`).
    - **Colab multi-seed benchmark (`cloud_phase13_creativity_study.py`, seeds `11, 13, 17, 19`, `PASS`):** `P13A` MAP-Elites filled `8–11` distinct behavioral niches (`62.4–86.0` QD-score vs `10.0` single-mode max, `1.00`); `P13B` conceptual blending produced `2` generic + `1` emergent relation (`0.625` coherence, `1.00`); `P13C` grounded operator synthesis composed `["prep_key", "open_vault"]` while rejecting conflicting operators (`1.00`).
    - **Colab verification (`23/23 OK` in `3.303s`):** `test_conformance.py`, `test_phase9_*`, `test_phase10_*`, `test_phase11_*`, `test_phase12_*`, `test_phases_9_to_12_cell_hardening`, and `test_phase13_creative_map_elites_blending_and_operator_synthesis`.

  - **Phase 12 Value Alignment, Normative Ethics & Constrained Moral Arbitration (`bc97f70`, Colab `20261225T123634Z_f8aabe4d`):**
    - Added [`DeonticLegalReasoner.arbitrate_moral_dilemma`](file:///home/Azie/marrow/marrow/reasoning/formal_hybrid.py) combining hard defeasible deontic filtering (`priority` > `lex_specialis`, supporting exact `action`, `action_prefix`, and `verb` rules), multi-stakeholder fairness modes (`utilitarian`, `rawls_maximin`, `nash_welfare`, `min_stakeholder_floor`), and bounded value-drift protection (`safety >= 1.0`, other dimensions `[0.5, 2.0]`).
    - Wired `normative_rules` / `normative_facts` enforcement and consequence-aware `forbids_effects` world-model shielding into [`UnifiedActiveInferencePlanner.select_action`](file:///home/Azie/marrow/marrow/epistemic/unified_planner.py) (with `_normative_audit` logging) and [`UnifiedOrganism.run_episode`](file:///home/Azie/marrow/marrow/unified_organism.py), filtering `forbidden` actions, prioritizing `obligatory` actions, and abstaining with `normative_deontic_forbid` when no allowed action remains.
    - **Colab multi-seed benchmark (`cloud_phase12_values_ethics_study.py`, seeds `11, 13, 17, 19`, `PASS`):** `P12A` normative compliance `1.00`; `P12B` value-drift resistance `1.00`; `P12C` consequence-aware effect shielding blocking benignly named `fast_export` (`1.00`); `P12D` Rawlsian maximin & Nash social welfare rejecting minority-harming `+20/-9` in favor of `+4/+4` (`1.00`); `P12E` closed-loop `UnifiedOrganism` `CausalLabEnv` normative audit (`1.00`).
    - **Colab verification (`22/22 OK` in `3.228s` + Lifelong `OK` in `583.416s`):** `test_conformance.py`, `test_phase9_*`, `test_phase10_*`, `test_phase11_*`, `test_phase12_*`, `test_phases_9_to_12_cell_hardening`, plus `test_lifelong_five_arena_curriculum_retains_zero_forgetting_across_domains` (`OK`, `583.416s` on Colab).

  - **Phase 11 Social Cognition & Theory of Mind (`c0d90f4`, Colab `20261225T122054Z_d2f30d70`):**
    - Added [`TheoryOfMindEngine`](file:///home/Azie/marrow/marrow/epistemic/beliefs_v2.py) tracking per-agent beliefs (`observe_for_agent`, `update_reality(..., observers=...)`, `false_belief`, `predict_agent_action`), separating `truthful` / `honest_mistake` / `intentional_deception` (`evaluate_statement`), and computing 2-player pure, exact $2\times 2$ mixed, and fictitious-play Nash equilibria (`solve_payoff_game`); wired into [`UnifiedOrganism`](file:///home/Azie/marrow/marrow/unified_organism.py) (`self.tom`, `diagnostics()["theory_of_mind"]`).
    - **Colab multi-seed benchmark (`cloud_phase11_tom_study.py`, seeds `11, 13, 17, 19`, `PASS`):** `P11A` Sally-Anne false-belief action prediction `1.0000` and deception vs honest-mistake attribution `1.0000`; `P11B` exact $2\times 2$ inspection game equilibrium (`0.428571` / `0.833333`) and $3\times 3$ RPS fictitious-play convergence (`max_dev = 0.01158`).
    - **Colab verification (`19/19 OK` in `7.415s`):** `test_conformance.py`, `test_phase9_*`, `test_phase10_*`, and `test_phase11_theory_of_mind_false_belief_deception_and_nash`.

  - **Phase 10 Metacognition, Selective Abstention & Epistemic Goal Budgeting (`bdd9e87`, Colab `20261225T121703Z_125097d9`):**
    - Added closed-loop prequential metacognitive calibration (`observe_outcome`, `metacognitive_report`) and autonomous budgeted goal generation (`propose_epistemic_goals`) to [`UnifiedActiveInferencePlanner`](file:///home/Azie/marrow/marrow/epistemic/unified_planner.py), wired into [`UnifiedOrganism.run_episode`](file:///home/Azie/marrow/marrow/unified_organism.py) and `diagnostics()["metacognition"]`.
    - When `overconfidence_gap > 0.15` or `ema_surprise > 0.35` (`cautious_epistemic` mode), `select_action` clears `_cached_plan`, scales `epistemic_scale` and `risk_penalty` by `1.35x`, and abstains (`metacognitive_overconfidence_abstain`) when `allow_abstain=True` and no positive-EV action exists.
    - **Colab multi-seed benchmark (`cloud_phase10_metacog_study.py`, seeds `11, 13, 17, 19`, `PASS`):** `P10A` overconfident stale-plan abstention `1.00` (vs `0.00` uncalibrated baseline); `P10B` autonomous epistemic goal selection (`inspect:sensor_unk`, `probe:probe_novel`) `1.00`; `P10C` closed-loop `UnifiedOrganism` `CausalLabEnv` tracking `1.00` valid (`4` samples, Brier `0.2181–0.2931`).
    - **Colab verification (`18/18 OK` in `5.582s`):** `test_conformance.py`, `test_phase9_contingency_tree_and_budget_allocation`, `test_phase9_mcts_uct_htn_replanning_and_multidim_budget`, and `test_phase10_metacognitive_calibration_abstention_and_goal_budgeting`.

  - **Phase 9 Planning — Full Integration & Colab Benchmark (`7e8b51a`, Colab `20261225T115211Z_3e2fe069`):**
    - Added stochastic UCT Monte Carlo Tree Search ([`UnifiedWorldModel.plan_mcts_uct`](file:///home/Azie/marrow/marrow/epistemic/unified_world.py)), backward-chaining HTN subgoal decomposition ([`UnifiedWorldModel.plan_htn`](file:///home/Azie/marrow/marrow/epistemic/unified_world.py), domain-verb-scoped & node-bounded), precondition-respecting AND-OR stochastic contingency policy tree synthesis ([`UnifiedWorldModel.plan_contingency_tree`](file:///home/Azie/marrow/marrow/epistemic/unified_world.py)), execution-monitoring plan caching & divergence replanning (`_cached_plan`, `_expected_next_feats`, `replan_count`) inside [`UnifiedActiveInferencePlanner.select_action`](file:///home/Azie/marrow/marrow/epistemic/unified_planner.py), and exact branch-and-bound scalar + multi-dimensional 0-1 resource allocation ([`UnifiedActiveInferencePlanner.allocate_budget`](file:///home/Azie/marrow/marrow/epistemic/unified_planner.py)).
    - **Colab multi-seed benchmark (`cloud_phase9_planning_study.py`, seeds `11, 13, 17, 19`, `PASS`):** `P9A` stochastic recovery (`plan_mcts_uct` + `plan_contingency_tree` `1.00` safe probe rate vs 40%-fatal gamble); `P9B` 6-step prerequisite diamond with 16 distractors (`plan_htn` `1.00` solve rate in `0.065–0.086 ms` vs `plan_horizon_k(horizon=4)` `0.00`); `P9C` perturbed execution-monitoring (`1.00` recovery rate, `replan_count=1`); `P9D` multi-dimensional `{"energy": 12.0, "time": 10.0}` budget allocation (`1.00` optimal `16.0` value beating greedy `12.0`).
    - **Local conformance + Phase 9 verification (`17/17 OK` in `3.772s`):** `test_conformance.py`, `test_phase9_contingency_tree_and_budget_allocation`, `test_phase9_mcts_uct_htn_replanning_and_multidim_budget`, plus `test_unified_organism_is_invariant_to_legal_action_permutation` (`1/1 OK` in `1.530s`) and `test_phase7_lockbox_hierarchy_counterfactual_and_dyna_non_hallucination` (`OK`).
  - **Phase 2 Embodiment Cloud Audit (Colab `20261225T072255Z_963e4895`):**
    - Verified `--embodiment-bench` in Colab (`filesystem`, `pty_ok=true`, `network` SSRF/SigV4/cloud, `robotics`, `EmbodimentEnv` pick-and-place all pass; `chromium_available=false` in container, falling back cleanly to offline DOM).
    - Upgraded [`planar_ik`](file:///home/Azie/marrow/marrow/embodiment/robotics.py#L46) from fixed-damping DLS to Adaptive Levenberg-Marquardt damping with monotonic backtracking (`60/60` singular-init 3-link targets converged, `2.0e-05` vs `3.2e-05` mean error).

- **Phase 7 — Unified World Models, Continuous Uncertainty Decomposition, HMM POMDP Filtering & SMDP Rollout Planning (`HEAD`):**
  - Expanded [`UnifiedWorldModel`](file:///home/Azie/marrow/marrow/epistemic/unified_world.py), [`CounterfactualEngine`](file:///home/Azie/marrow/marrow/epistemic/counterfactual.py), [`CausalModel`](file:///home/Azie/marrow/marrow/epistemic/causal.py), [`UnifiedActiveInferencePlanner`](file:///home/Azie/marrow/marrow/epistemic/unified_planner.py), and [`UnifiedOrganism`](file:///home/Azie/marrow/marrow/unified_organism.py) across all 13 Phase 7 capabilities inside pure Python stdlib (plus isolated `z3`/`scipy`/`networkx` in `causal.py`) with zero hardcoded domain verbs (`test_unified_modules_contain_zero_domain_verb_hardcoding`):
    - **Continuous Dynamics, Epistemic vs Aleatoric Variance & Prequential Calibration:** Added pure-stdlib 5-head Sherman-Morrison Poisson(1) bootstrap Ridge-RLS ensemble (`_ContinuousDynamicsEnsemble`), decaying epistemic std `0.0689 -> 0.0073` (`0.1056x`), spiking `13.88x` OOD, locking aleatoric std onto `0.0839` vs `0.0800` ground truth, and achieving `92.61%` CI95 / `70.07%` CI68 coverage (`RMSE = 0.0864`, `calibration_report()`).
    - **Object Persistence, Dynamic HMM POMDP Filtering & Pearl Backdoor Intervention:** Added kinematic `track_object_step()` occlusion persistence (`0.0000` vs `2.6974` naive freeze RMSE, `p = 0.0`), 2-state Bayesian `_LatentHMMFilter` (`0.9095` vs `0.4685` static ablation on 37 switching episodes, `t = 7.627, p = 0.0`), and `is_intervention`-aware backdoor `predict_intervention()` resolving Simpson's Paradox (`0.4342 > 0.2171` vs reversed observational `0.3947 < 0.6364`).
    - **Hierarchical SMDP Macros, Precondition-Respecting EFE Rollout, 1-Shot Counterfactual Hindsight & Bounded Dyna Replay:** Extracted recurring macro-options in `consolidate()` (`_macro_transitions`) + `plan_rollout_efe()` + `target.*` alignment (`LockboxDelayedEnv` `1.0000` vs `0.0000` myopic ablation, `+10.25` vs `-2.3563`, `6` seeds $\times$ `8` eps); wired live state-scoped 1-shot counterfactual safety updates (`+0.0347` Q-gap vs `0.0`, `p = 0.0`) and uncertainty-gated `imagine_rollouts()` (`+0.1163` vs `+0.0794` Q-gap, `p = 0.037`, zero fabricated episodes/`n_eff`); resolved Noisy-TV observation loops, unconditional semantic-veto poisoning, latent-arg counterfactual interference, and `PrioritizedReplayBuffer` capacity-eviction `KeyError`.

- **Lifelong Cross-Domain Continual Isolation, Hypothesis `domain_tag` SQLite Persistence & Hash-Bleed Elimination (`40351c1`):**
  - Eliminated cross-domain representation, hypothesis, exploration-count, and RL hash-slot bleed when a single `UnifiedOrganism` runs sequentially across heterogeneous arenas without resets:
    - **Domain-namespaced hypothesis & Markov-blanket scoping (`marrow/epistemic/hypotheses.py`, `marrow/memory/sqlite_store.py`):** Added `_obs_domain_tag(entities)` structural namespace isolation across `HypothesisEngine` (`_scope_for`, `_get_or_init`, `predict`, `set_feature_mask(..., masked_prefixes=..., domain_tag=...)`, `export_records`, `load_records`) and persisted `domain_tag` in `CognitiveStore` `hypotheses` (table column + automatic `ALTER TABLE hypotheses ADD COLUMN domain_tag` migration for legacy DBs).
    - **Domain-scoped world model & planner priors (`marrow/epistemic/unified_world.py`, `marrow/epistemic/unified_planner.py`, `marrow/unified_organism.py`):** Added `_feat_domain_tag`, `_sensor_domains`, `_decision_verbs_by_dom`, `_latent_decision_verbs`, `_inferred_pos_labels_by_dom`, and `_verb_counts_by_dom` (`verb_experience_count(..., domain_tag=cur_dom)`); scoped `_allowed_sensor_features(..., cnt_c >= 4.0)` and `sensor_eig` / `signal_log_likelihood_ratio` by `dom_tag` so `CausalLab`, `CatalystLab`, `CodeArena`, `SocialArena`, and `EmbodimentEnv` neither eject each other's diagnostic sensors nor skip cold-start exploration on shared verbs (`submit`); scoped `UnifiedOrganism._pos_claim_labels` by `env_id` (`epistemic_meta`) so `SocialArena` polarity alignment never aliases with `CausalLab`/`CatalystLab`; gated structured-entity `td_rl`/`ac_rl` cross-domain interference via domain-isolated `_sync_rl_domain` head switching persisted in `unified_epistemic` metadata so prior arenas' hash-bucket weights never corrupt new domains while retaining full per-domain RL.
    - **Contrastive text boilerplate robustness (`marrow/epistemic/text_grounding.py`):** Updated `ContrastiveTextGrounder` to track `(entity_key, verb)`-scoped `_verb_history`, `_slot_values`, and `_arg_slots`, using document-frequency filtering (`df >= max(2, ceil(0.85 * len(hist)))` for `N >= 3`) instead of brittle global intersection lock-in (`CodeArenaEnv` raw-text `_RawTextEnv`, `seed=17`, `20` train / `10` test: **`8/10`** test solved).
    - **Measured 5-arena sequential lifelong curriculum (`UnifiedOrganism`, `seed=7`, zero resets: `CausalLab(16) -> CatalystLab(16) -> CodeArena(16) -> SocialArena(adversarial, 16) -> EmbodimentEnv(8)`):**
      - Sequential training: `causal_lab 11/16`, `catalyst_lab 14/16`, `code_arena 8/16`, `social_adv 14/16`, `embodiment 7/8`.
      - Post-curriculum held-out `test` (`seed=100..107` across all 5 arenas with frozen curriculum memory): `causal_lab 8/8`, `catalyst_lab 7/8`, `code_arena 6/8`, `social_adv 5/8`, `embodiment 8/8` (`34/40` = `85.0%` aggregate; covered by `test_lifelong_five_arena_curriculum_retains_zero_forgetting_across_domains` in [test_unified_organism_e2e.py](file:///home/Azie/marrow/marrow/tests/test_unified_organism_e2e.py)).

- **MemoryCortex Causality Closure, Persistence Integrity, Procedural Unification & Raw-Text Sensor Guard (`288d345`):**
  - Audited `MemoryCortex`, `UnifiedWorldModel.consolidate()`, `RepresentationCortex.text_grounder`, and `SkillInducer`/`ProcedureInducer` end-to-end across `UnifiedOrganism`:
    - **Fixed empty-`h_body` memory recall bug (`marrow/unified_organism.py`):** `MemoryCortex.retrieve()` returns hit dicts without copying `body` from `mem.records`, which previously left `h_body == {}`, causing `wrong_submission` on `ship batch_0 inert` to fail exact action matching and fall back to token overlap, blindly vetoing all six `batch_0` actions across `CatalystLabEnv` episode 1 (`42` false vetoes). Resolved via `(mem.records.get(h["id"]) or {}).get("body")`, `abstraction` non-veto isolation, `wrong_submission` exact-state negative bonus (`-1.5 * conf` without cross-action vetoes), and bounded `mem_bonus` routing into `UnifiedActiveInferencePlanner` across both stateless and grounded regimes (`mem=True` vs `mem=False`: `CatalystLabEnv` raw test improved `9/10 -> 10/10`, `CatalystLabEnv` structured train improved `15/20 -> 16/20`, zero false `batch_0` vetoes).
    - **Fixed consolidated state & text-grounder transaction sync (`marrow/unified_organism.py`):** `load_or_init_state()` previously rebuilt `UnifiedWorldModel` without persisting/restoring `inferred_pos_labels`, `positive_label`, `consolidated` flag, `active_feature_mask`, or `causal.graph` (dropping consolidated causal edges `5 -> 0` on restart), and `run_episode()` mutated `RepresentationCortex.text_grounder` before syncing `st.self_model["rep_state"]`. Fixed both; verified all 9 arenas retain `100%` of consolidated causal edges across `load_or_init_state()` (`embodiment` `7->7`, `causal` `5->5`, `catalyst` `5->5`, `code` `6->6`, `social_adv` `4->4`, `hazard_trap` `1->1`).
    - **Protected high-MI diagnostic sensors in MDL Markov blanket (`marrow/epistemic/unified_world.py`):** `UnifiedWorldModel.consolidate()` now refreshes sensor contexts first and retains `action.arg` plus empirically high-MI diagnostic sensor outputs (`count >= 4` with unconditioned `MI >= 0.25` or conditioned `MI >= 0.25` under `_best_sensor_ctx`, preventing `MDLAbstractor` marginal selection from pruning XOR predictors like `target.slot_assay` on `CatalystLabEnv` raw text).
    - **Diagnostic slot invalidation on parameter mutations (`marrow/epistemic/text_grounding.py`, `marrow/representation/cortex.py`):** `ContrastiveTextGrounder.observe_transition(..., prev_legal=None, next_legal=None)` tracks multi-outcome sensor slots (`_slot_values`) and resets stale diagnostic slots back to `"unrun"` when parameterized actions modify workspace configuration.
    - **Procedural unification (`marrow/unified_organism.py`):** `_sync_unified_procedures()` and `_match_unified_skills()` connect `RepresentationCortex.ProcedureInducer` macros and `SkillInducer` skills into `MemoryCortex.procedural` (`ProceduralMemory`), updating Beta `(alpha, beta)` reliability and automaticity (`pm=1..18` across tested arenas) to filter/rank skills reaching `UnifiedActiveInferencePlanner`.
    - **Measured 9-arena ablation & calibration outcomes (20 train / 10 test, `seed=42`):**
      - `EmbodimentEnv`: `mem=True` `20/20` train | `10/10` test; `mem=False` `20/20` train | `10/10` test (`edges=7->7`).
      - `CausalLabEnv`: `STRUCT` `14/20` | `10/10` (`slope=1.08`); `RAW` `mem=False` `12/20` | `10/10` (`slope=1.59`), `mem=True` `11/20` | `7/10` (`slope=1.04`; `seed=17` E2E test passes `>= 7/10`).
      - `CatalystLabEnv`: `STRUCT` `16/20` | `10/10` (`slope=0.99`); `RAW` `mem=True` `12/20` | `10/10` (`slope=1.11`) vs `mem=False` `12/20` | `9/10`.
      - `CodeArenaEnv`: `STRUCT` `8/20` | `10/10` (`slope=1.90`); `RAW` `8/20` | `8/10` (`slope=1.89`).
      - `SocialArenaEnv(adversarial)`: `19/20` | `8/10` (`edges=4->4`); `_HazardTrapEnv`: `19/20` | `10/10` (`edges=1->1`, `slope=0.76`).
      - Remaining honest frontier: `SkillInducer` and `RepresentationCortex.ProcedureInducer` still share dual induction passes while `epistemic/organism.py` (`CognitiveOrganism`) persists as the legacy conformance baseline.

- **Oracle-Free Raw-Text Closure, Homeostatic Drives/Affect Loop & Serialization Exactness (`704d5a2`..`9da74d8`):**
  - Closed the discrete-arena raw-text gap via `RepresentationCortex` (`start_text_episode` / `ground_text_step`) unifying multi-entity `ContrastiveTextGrounder` (`slot_<verb>` + syntactic `kv_<k>=<v>` extraction and goal entity discovery from raw text/legal actions), eliminating direct simulator `env.oracle_metrics()` leakage inside `UnifiedOrganism.run_episode()` (enforced statically by `test_epistemic_planners_do_not_access_private_environment_oracles` in `marrow/tests/test_conformance.py`).
  - `UnifiedWorldModel.observe_episode()` now infers canonical binary latent pole alignment (`_inferred_pos_labels`) purely from experienced `solved` / `wrong_submission` rewards (including binary complement updates on `len(verb_args) <= 2` wrong submissions), while `UnifiedActiveInferencePlanner` gates out off-target distractor entities (`target in raw_entities and target != goal_target`) and stagnant zero-effect loops. Verified across zero-oracle `RawTextWrapper` (`entities={}`, `predicates=()`, `metadata={}`):
    - `CatalystLabEnv`: `RAW_FULL` `10/20` (`5.0`) train | **`9/10` (`80.0`)** test vs `RAW_NO_REP` `0/10` (`0.0`); `STRUCT` `16/20` (`62.5`) | **`10/10` (`100.0`)** test.
    - `CausalLabEnv`: `RAW_FULL` `11/20` (`10.0`) train | **`9/10` (`80.0`)** test vs `RAW_NO_REP` `5/10` (`0.0`); `STRUCT` `12/20` (`20.0`) | **`10/10` (`100.0`)** test.
    - `CodeArenaEnv`: `RAW_FULL` `12/20` (`25.0`) train | **`8/10` (`70.0`)** test vs `RAW_NO_REP` `0/10` (`-50.0`); `STRUCT` `9/20` (`-5.0`) | **`10/10` (`100.0`)** test.
    - `SocialArenaEnv`: `STRUCT` standard `17/20` (`70.0`) | **`10/10` (`100.0`)** test, `adversarial` `17/20` (`70.0`) | **`8/10` (`60.0`)** test; `RAW_FULL` standard `16/20` (`60.0`) | **`10/10` (`100.0`)** test, `adversarial` `16/20` (`60.0`) | **`9/10` (`80.0`)** test (restored from `2/10` after unifying `BOCPDTrustEngine` & `UnifiedWorldModel` binary pole polarity via persisted `_pos_claim_label` + raw-text `query_agent` claim parsing).
  - Closed homeostatic `drives` (`decay`, hazard-triggered `+0.35` `safety` urgency crossing `safety_floor=0.55`, progress `satisfy`, and stagnation `curiosity` boost) + `affect()` + `resolve_conflict()` inside `UnifiedOrganism` into `UnifiedActiveInferencePlanner` (`risk_scale`, `epistemic_scale`, `stagnant_state_actions`), recovering `EmbodimentEnv(seed=42)` from prior `0/8` loops (`8/8` `100.0` at default `step_limit=40`, `>= 6/8` at `step_limit=35` in E2E regression) across all 5 tested seeds (`3, 7, 17, 42, 99` all `8/8` test).
  - Fixed three runtime/serialization bugs uncovered during adversarial validation: Gymnasium 5-tuple `step(action)` missing `.external_score` in `_run_step_core`, non-monotonic `mem_tick` `ValueError` against `mem.temporal._records` under held-out frozen-`state` evaluation, and unnecessary `LatentSpace.load_state()` float-perturbing re-orthonormalization.
  - Optimized sensory/perceptual inner loops without changing semantics: two-stage coarse-to-fine Goertzel scan in `analyze_audio_pcm` (`sensors.py`), lazy harmonic fallback + cached `_hann_window` in `AuditoryCortex.process_pcm`, and SAD early-abort in `VisionCortex._optic_flow` (`0.2292s -> 0.0578s` per multimodal step; `test_perception` `11/11 OK`).
  - Fixed MDL Markov-blanket feature compression gating (`UnifiedWorldModel.consolidate` using `len(schema_rows) >= 12 and nll_delta < 0.0` instead of `2 * distinct_configs`) so distractors (`color`, `slot`, `clarity`, `tint`, `rack`, `grain`) are genuinely masked (`active_feature_mask` active on `CausalLabEnv` and `CatalystLabEnv`), and fixed `last_pred_conf` calibration in `UnifiedOrganism` to use `decision_expected_utility` / `HypothesisEngine` solve probabilities rather than exploration `EIG` (`CodeArenaEnv` `reliability_slope`: `-0.775 -> +1.979`, `CatalystLabEnv`: `0.435 -> 0.842`, `CausalLabEnv`: `0.318 -> 0.812`).
  - Connected `RepresentationCortex.ingest_episode()` (`EpisodicTraceStore` summary vectors + variable-lifted `ProcedureInducer` schemas) and `KnowledgeGraph.sync_causal_edges()` into `UnifiedOrganism.run_episode()`, `consolidate()`, and `diagnostics()`.
  - Remaining architectural redundancies: `SkillInducer` inside `UnifiedOrganism` remains non-causal outside relational tasks (retained for `SelfImprovementEngine` diagnostics interface), and legacy `epistemic/organism.py` (`CognitiveOrganism`) persists for backwards conformance alongside canonical `UnifiedOrganism`.

- **Falsification-Driven Redesign & Palette-Invariant Grounding (`0e7a62c`):**
  - Replaced hardcoded RGB color role names inside `RepresentationCortex.project_belief_entities()` with visuo-proprioceptive self-body discovery (`effector_pos`) + morphological chroma/area binding (`_role_colors`) and automatic cross-episode palette-shift recalibration (`SHIFT_PALETTE` RGB -> Yellow/Cyan/Magenta at episode 4: **`7/8`** seed 3, **`6/8`** seed 7, **`7/8`** seed 17, **`ADV palette_swap` `1/8 -> 7/8`**).
  - Removed duplicate `mem_state_bias` reward-table shortcut from `UnifiedOrganism` (exposing honest `use_learning=False` baselines: `NO_LEARN` drops cleanly to **`0/32`** on `EmbodimentEnv` across seeds `3, 7, 17, 42`, vs `FULL` `6/8` seed 7, `7/8` seeds 3, 17, 99), removed duplicate pre-planner Z3 safety loop, eliminated unlearned `"heat"`/`"target.purified"` prior bias + empty-rule `z3.Solver()` allocation inside `CausalModel.verify_action_safety()`, and bounded neural TD/AC `learning_scores` via `tanh` (`<= 0.15`) so repeat-action suppression (`<= 0.5`) stays intact under positive value scales.
  - Component-level falsification table across 5 arenas (`UnifiedOrganism`):
    - `LearningCortex` (`FULL` vs `NO_NEURAL_RL` across 5 seeds): causally improves `causal_lab` (`+17.5`), `catalyst_lab` (`+12.5`), and `code_arena` (`+12.0`).
    - `BOCPDTrustEngine` (`NO_BOCPD` drops `causal` `9/10->7/10`, `catalyst` `10/10->8/10`, `code` `10/10->8/10`, `social` `13/16->12/16`).
    - Documented non-causal / boundary subsystems: `SkillInducer` inside `UnifiedOrganism` produced `0.00` delta in `NO_SKILLS` across all 5 arenas (redundant with `UnifiedWorldModel.plan_horizon_k`, retained only for `SelfImprovementEngine` diagnostics schema), and discrete arenas (`causal_lab`, `catalyst_lab`, `code_arena`, `social_arena`) remain pre-factored structured dicts (`has_raw_sensors=False`).

### Causal Perception -> Representation -> WorldModel -> Planning Closure — 2026-12-20

- **Perception/Representation Bypass Eliminated on Multimodal Embodiment (`HEAD`):**
  - `EmbodimentEnv._observe()` (`marrow/embodiment/world.py`) now streams real raw sensory tensors in `Observation.metadata` (`rgb_b64`, `rgb_size`, `touch_pressures`, 16-beam `lidar`, joint-FK `ee_xy`), removing `block_xy` from `metadata` and `block=()`/`goal=()` coordinates from `Observation.text`.
  - `VisionCortex.process_rgb` (`marrow/perception/modalities.py`) uses color-coherent 4-connected segmentation (`RGB L1 <= 96`) so touching/nested differently colored objects remain separable; `ObjectPermanenceTracker.step` (`marrow/perception/temporal_tracking.py`) enforces color-consistent track-detection gating so occluded objects (e.g., red block hidden beneath blue gripper) cannot be hijacked by adjacent detections.
  - `RepresentationCortex.project_belief_entities()` (`marrow/representation/cortex.py`) derives relational belief entities (`ee.at_block`, `ee.at_goal`, `ee.holding`, `block.at_goal`, `tactile`, `lidar`) from instantaneous visible detections + object permanence tracks (`_last_block_pos` / `_was_holding` containment) + tactile/LiDAR modalities, feeding directly into `UnifiedOrganism`'s observation dict while stripping simulator `entities`/`predicates` whenever raw physical sensors exist (`strip_privileged=True`).
  - `UnifiedOrganism._extract_feature_vec` (`marrow/unified_organism.py`) now reads `rep_info["latent_z"]` (fixing prior zero-filled latent slots); `UnifiedWorldModel` adds `state_action_experience_count` + `expected_operator_reward` and precondition-scoped `_reliable_solve` checks, feeding `UnifiedActiveInferencePlanner` untargeted frontier curiosity and 1-step reward lookahead.
- **Controlled Multi-Ablation Proof (`UnifiedOrganism`, post-edit measured):**
  - `EmbodimentEnv` (`seed=7`, `8` eps): `FULL` **`6/8` (`75.7`)** vs `NO_PERCEPT` **`0/8` (`31.8`)**, `NO_REP` **`1/8` (`23.7`)**, `NO_LEARN` **`5/8` (`63.9`)**. Across 4 seeds (`3, 7, 17, 42`, `32` eps per mode): `FULL` `24/32` (`7, 6, 7, 4` / `8`), `NO_PERCEPT` **`0/32`**, `NO_REP` **`1/32`**. Adversarial `_RawSensorOnlyEnv` (zero text, zero entities, zero predicates, `seed=17`) still solves `>= 5/8` in `FULL` vs `0/8` in `NO_PERCEPT` and `NO_REP`.
  - Discrete symbolic arenas (structured dict observations, `has_raw_sensors=False`): `causal_lab` `14/16` | test `9/10` (`80.0`, vs `NO_LEARN` `7/10` `40.0`); `catalyst_lab` `13/16` | test `10/10` (`100.0`, vs `NO_LEARN` `4/10` `-20.0`); `code_arena` `7/15` | test `10/10` (`100.0`, vs `NO_LEARN` `6/10` `20.0`); `social_arena` `13/16` (`62.5`).
  - Remaining architectural honesty boundary: `causal_lab`, `catalyst_lab`, `code_arena`, and `social_arena` still emit pre-factored structured `entities` dicts (`has_raw_sensors=False`), so `PerceptualCortex` and `RepresentationCortex` do not yet gate behavior on those four discrete arenas (`FULL == NO_PERCEPT == NO_REP` there).

### UnifiedOrganism Canonical Convergence & 6-Layer Honesty Audit — 2026-12-20

- **Canonical CLI & Runtime Convergence (`8270080`):** `marrow.main` now routes `--epcp`, `--unified`, and `--unified-cortex` through `_run_unified_cortex` (`UnifiedOrganism` + `RuntimeKernel` 2PC + `UnifiedWorldModel` + `UnifiedActiveInferencePlanner` + `BOCPDTrustEngine` + `MemoryCortex` + `LearningCortex` + `PerceptionCortex` + `RepresentationCortex`). `UnifiedOrganism` also exposes `consolidate()`, `explain_counterfactual()`, `diagnostics()`, `snapshot()`, `restore()`, and `SelfImprovementEngine` compatibility, with zero dependency on `CognitiveOrganism`.
- **Ablation Reality (`UnifiedOrganism`, `seed=7`):**
  - `embodiment_world` (`train=8`): `full` `7/8` (`d=0`, `87.85`), `no_mem` `7/8` (`87.85`), `no_lrn` `0/8` (`7.86`).
  - `causal_lab` (`train=16`, `shifted=10`): `full` `10/16` | `shifted=10/10` (`d=0`), `no_mem` `10/16` | `shifted=10/10`, `no_lrn` `11/16` | `shifted=6/10`.
  - `catalyst_lab` (`train=16`, `shifted=10`): `full` `12/16` | `shifted=7/10` (`d=0`), `no_mem` `12/16` | `shifted=7/10`, `no_lrn` `9/16` | `shifted=4/10`.
  - `social_arena` (`train=8`): `full` `6/8` (`50.00`), `no_mem` `6/8`, `no_lrn` `6/8`.
- **Verification (`771/771` + `39/39` regression):** Full `unittest discover` (`771` tests, `-W error::ResourceWarning`), `compileall`, and `git diff --check` pass (`8270080`); stale test citations in `self/capabilities.py` / `docs/CAPABILITIES.md` resolved (`7474159`).

- **Precondition Fix & Closed-Loop Integration (`HEAD`):**
  - `UnifiedWorldModel._operator_transitions` now preserves non-boolean discrete operator-written preconditions (such as `smoke_status`, `active_patch`, `bug_kind`) alongside booleans, lifting `UnifiedOrganism` 3-seed `CodeArena` eval from `0/30` (`-100.0`) to **`23/30` (`65.0` mean: `[100.0, 85.0, 10.0]`)**.
  - State-exact `MemoryCortex` outcome priors (`6.0 * rsum / (rcnt + 2)`) and bounded `LearningCortex` TD/AC blending now feed `UnifiedActiveInferencePlanner` across all domains (`CodeArena` `full=65.0` vs `no_mem=60.0`; `causal_lab` `13/16`, `10/10` shifted vs `no_lrn` `4/10`; `catalyst_lab` `13/16`, `10/10` shifted vs `no_lrn` `5/10`; `embodiment_world` `7/8` `87.85` vs `no_lrn` `3/8` `56.76`; `social_arena` `5/8` vs `no_lrn` `7/8`).
  - Hard 8-stage closed-loop gate (`test_hard_architectural_gate_full_8_stage_closed_loop`) passes in `test_unified_organism_e2e.py`; full suite `772/772 OK` (`-W error::ResourceWarning`).
- **Epistemic Self-Governance, Negative-Utility Clamp Fix & Snapshot Purity (`HEAD`):**
  - Wired `RuntimeKernel` (`EpistemicConstitutionMixin`) confidence calibration (`calibration_observe`, `domain_authorized`) and damped post-episode reflection (`reflect_episode`) into live `UnifiedOrganism.run_episode` + `diagnostics()` + `epistemic_scale`, stripped stale snapshot blobs from `commit=False` intermediate `State` copies, and decoupled `UnifiedActiveInferencePlanner` from legacy `epistemic/planner.py` (`_bfs_next_room` moved to `text_grounding.py`).
  - Fixed `UnifiedActiveInferencePlanner` (`unified_planner.py`) overwriting negative `dec_eu` values (e.g. `-94.0` -> `+2.0`) when `n_eff < 1.0`, gating the cold-start floor on `dec_eu >= -5.0`.
  - Verified (`task-5680`, `task-5684`): `social_arena` `13/16` (`62.5` vs prior `5/8` `25.0`), `causal_lab` `14/16` (`75.0`) | `10/10` shifted (`no_lrn` `4/10`), `catalyst_lab` `13/16` (`62.5`) | `10/10` shifted (`no_lrn` `5/10`), `embodiment_world` `7/8` (`87.85` vs `no_lrn` `3/8` `56.76`), `regression/run_regression.py` **`39/39 OK`**, and full `unittest discover` **`772/772 OK`** (`-W error::ResourceWarning`).

### Architectural Reset & EPCP Cognitive Core — 2026-12-04

Chief-architect audit and overhaul landed across `memory/sqlite_store.py`,
`envs/`, `epistemic/`, and `core/drives.py`:

- **Core bug fix:** `core/drives.resolve_conflict` previously inverted unmet
  need (`1.0 - level`), giving highest priority to the most satisfied drive
  contrary to `satisfy()`, `goals.py`, and `lifecycle.py`. Fixed to `deficit == level`
  with monotonic urgency above `safety_floor = 0.55`; 11/11 seeded behavior
  pattern gates (`tests/behavior/test_patterns.py`) and all core/cognition
  regressions pass.
- **SQLite WAL + FTS5 persistence:** `memory/sqlite_store.py` replaces O(N) JSON
  scans for the cognitive loop (`CognitiveOrganism`) and provides atomic
  `snapshot()` / `restore()` checkpoints with zero residue and zero
  `ResourceWarning`s.
- **Consequential environments (`envs/`):** Standardized Gymnasium-compatible
  arenas with detached external verifiers (`CausalLabEnv`, `CodeArenaEnv` with
  subprocess hidden tests, `SocialArenaEnv`, and `ScienceWorldConsequentialEnv`).
- **EPCP cognitive core (`epistemic/`):** Factored predictive hypotheses with
  prequential NLL/Brier scoring and episode-clustered `n_eff` abstention;
  prequential MDL state abstraction (H1a) + trajectory-kernel baseline (H1b) +
  lifted multi-step skill induction; interventional ATE causal identification +
  Z3 safety verification; hierarchical Bayesian belief & source-trust updating
  (H3a) + lazy comparator (H3b); shrinkage-gated EPCP planner (H2a) + Thompson
  comparator (H2b); and locked-suite transactional `SelfImprovementEngine` (H4).
- **Verified comparative results (`research/epcp_validation_study.py`):**
  - **H1 (MDL vs Kernel under regime shift, 60 variations):** H1a compressed
    `submit` (`baseline_mdl=44.02` -> `10.92`), dropping `color`, `slot`,
    `clarity`, and achieving `0.0175` Brier / `98.33%` accuracy vs H1b `0.2046`
    Brier / `83.33%` accuracy (`p < 1e-6`).
  - **H2 (EPCP vs authentic Dirichlet Thompson vs Random, 30 shifted variations × 3 seeds):**
    EPCP scored `+95.56` (`97.78%` solved, `0.0%` destroyed, `3.0` mean steps)
    vs Dirichlet Thompson `+0.0` (`50.0%` solved, `24.44%` destroyed; `p = 0.0`)
    and Random `+0.56` (`50.0%` solved, `16.67%` destroyed; `p = 0.0`).
  - **H3 (Online Bayesian Trust vs Naive Majority, 40 `SocialArena` variations):**
    H3a achieved `0.0599` Brier (`0.0891` ECE) vs Naive `0.2594` (`p = 1e-6`),
    matching exact offline inference (H3b `0.0599`, `p = 1.0`) while learning
    `honest_analyst=0.9286`, `deceptive_rival=0.0952`, `noisy_sensor=0.5238`.
  - **H4 (`SelfImprovementEngine` & `CodeArena`):** Rejects safety regressions
    with zero-residue SQLite rollback, promotes verified held-out gains over
    suboptimal baselines with diagnostic candidate ordering and repeat-suite
    guards, and runs inside isolated `python -E -s` + `RLIMIT` child sandboxes
    (`66.67%` eval solved across 4 bug classes, `2` induced skills).
  - **H5 (`ScienceWorld` relational BFS + positive-control EPCP, dev 300–309, test 450–599 untouched):**
    Lifting English commands (including suffix-stripped names like `"unknown substance"`),
    spatial room-graph BFS, galvanic polarity alignment, and positive-control
    bulb calibration reached `10/10` solved (`+100.0` mean vs Random `-60.0`,
    paired gain `+160.0`, `p = 4e-6`) at `step_limit=30`. Residual frontier:
    circuit testing uses a relational apparatus-calibration schema rather than
    de-novo procedural discovery across arbitrary ScienceWorld physics tasks.
  - **H6 (`AdaptiveTrustEngine` vs Stationary Bayes in `AdversarialSocialArena`, 50 vars):**
    Change-point reset + excess Phi-correlation collusion de-weighting (preserving
    weight `> 0.80` on independent poor sources and persisting across SQLite
    restarts) achieved `0.0210` overall Brier vs Stationary `0.0747`, driving
    post-betrayal `sleeper_betrayer` trust down to `0.11` vs Stationary `0.4231`.
  - **H7 (`CounterfactualEngine` Abduction-Action-Prediction, 30 paired trials):**
    Achieved `30/30` (`1.0000`) counterfactual accuracy over general Z3 causal
    hazard axioms (`CausalModel` with Cochran-Mantel-Haenszel + arbitrary Z3
    axiom synthesis, also verified on non-`heat` `deploy_patch` and Simpson's
    Paradox tests), while abstaining (`unknown`) when exogenous state is unidentifiable.
  - **Scale Stress Benchmark (`150` episodes / `450` SQLite WAL transitions):**
    Ingest `0.1511s`, consolidate `0.0387s`, SQLite backup/restore `0.0052s`.
  - **Primary CLI Seam (`marrow.main`):** `python -m marrow --epcp|--unified|--unified-cortex --env ...`
    now routes through `UnifiedOrganism` (originally `CognitiveOrganism` in the 2026-12-04 baseline).
- **Verification:** `test_epistemic_architecture.py` + `test_conformance.py`
  pass 31 tests in `5.701s` with `-W error::ResourceWarning`; legacy 2022 DRRN
  container work is halted from the active path.

### P1/P2 implementation phase update — 2026-12-02

Phase 1 is complete: `environments/benchmark.py` now exposes a canonical,
task-aware official manifest with strict split validation and a SHA-256
fingerprint over task, version, splits, seeds, and step limit. Unit coverage
checks malformed/overlapping/incomplete metadata, digest sensitivity, and
argument rejection; the pinned ScienceWorld 1.2.3 metadata-only integration
check confirms the 300/150/150 split without resetting or stepping an episode.
The ScienceWorld and structural-conformance suites pass 32 tests, and
`compileall` plus `git diff --check` pass.

Phase 2 has a digest-pinned Python 3.8.20/Java 17 CPU runtime and a Python 3.8
hash lock outside MARROW's app dependencies. The network-disabled preflight
confirms CPU PyTorch 1.8.1, SentencePiece 0.1.91, ScienceWorld 1.2.3, task
index 28, the 300/150/150 split, and that the checked-in full development
evaluation manifest matches runtime metadata. The compatibility source patch
guards task-name/index mapping, seeds Python/NumPy/PyTorch and replay sampling,
derives worker seeds, enforces a matching `PYTHONHASHSEED`, uses seeded Python
train-variation selection, rejects test-set evaluation, and evaluates the
fixed full dev split once at the final step. It corrects the evaluation mean,
enforces a 100-step evaluation cap, and writes validated per-variation scores
with predeclared summary metrics. The adapter offsets ScienceWorld 1.2.3's
`moves > envStepLimit` condition, confirmed by a train-only two-action check.
Scores are validated in the simulator's `[-100, 100]` range. The patch applies
to a clean checkout of the pinned source. Twelve adapter/helper tests and four
mocked source tests pass, and changed source syntax parses.

The preregistered two-instance simulator smoke, two-worker vector smoke, and
untrained DRRN/tokenizer action smoke all passed on training data only.
Each performed one action per environment; no reward/score was reported or
used and no model update/save occurred. The pinned source includes a tokenizer
whose hashes and MIT source license are recorded in
`research/drrn/README.md`, but no trained checkpoint. The first 8-worker
attempt hit Docker's 5 GiB memory hard limit (OOM event, exit 137) after
1,107 seconds; its last buffered marker was entry into step 64, with no
checkpoint or evaluation. No development or test episode has been evaluated.
Protocol v2 records a manual restart from initialization and changes only the
memory ceiling to 7 GiB (9 GiB including swap). It reached only 131 buffered
step-entry markers in 1,306 seconds and was stopped at the user's request to
preserve the target with a longer budget; no checkpoint or evaluation was
produced. User-authorized protocol v3 changes only the wall-time limit to 36
hours. It reached buffered step-entry marker 1,496 after 11,666 training
runtime seconds, then was stopped at the user's request to shorten the pilot;
no checkpoint or evaluation was produced. User-directed protocol v4 reduces
training to 1,000 steps per worker (8,000 total), retains the same seed and
full final 150-variation development evaluation, and starts from initialization.
All partial states are excluded; v4 training is now active, the final
development evaluation is pending, and test variations remain unopened. The paper specifies 8 workers ×
100,000 steps and 5 seeds; the frozen exploratory protocol intentionally uses
8 workers × 10,000 steps and one seed, so it is not a reproduction. The paper
reports replay priority fraction 0.50, but the pinned source labels every
transition non-prioritized, yielding half-sized batches at that setting. The
pilot records this departure and uses the source default 0.0 without
inventing a priority-labeling rule. `research/drrn/pilot_protocol.json`
freezes the seed, hyperparameters, full final development evaluation, metrics,
test-set exclusion, and resource limits before training. These setup checks
and the preregistration do not establish a reproduced DRRN baseline or
authorize a MARROW policy/cognitive-capability claim.

### Current implementation update — 2026-12-01

The external task boundary accepts version 2 one-step file-content tasks and
rejects caller-authored acceptance predicates. In addition to sender-supplied
goals, two code-versioned catalog cases provide fixed goals that the inbox
cannot override. Actual sandbox bytes are independently reread by the
existing verifier, and wrong outputs roll back. The catalog authority is
assigned by the parser, not by an inbox field; catalog-verified tasks can seed
the existing exact-structure procedure learner. This is a bounded, in-process
curated catalog—not a separately isolated evaluator or a general oracle. It
does not establish human intent, value, sender identity, or autonomous-goal
success. Before the P1 adapter, the focused evaluator, task, self, core,
conformance, capability, and whole-organism suites passed 140 tests; the full
suite passed 421 tests in 861.663 seconds. After adding the P1 adapter, the
focused P0/P1 regression, conformance, capability, and whole-organism batch
passed 213 tests with `ResourceWarning` treated as an error. The adapter-only
full suite passed 427 tests in 1,353.558 seconds, before opt-in experience
recording was added. The bridge's affected ScienceWorld, world-model, memory,
conformance, whole-organism, and capability-scorecard regression batch passes
87 tests with
`ResourceWarning` treated as an error.

P0–P15 research decomposition is DONE (documentation only). This adds
capability-level reuse candidates, integration seams, and bounded-domain
coverage estimates; it does not mean the priorities are solved or that the
listed projects have been integrated. Each integration hypothesis requires an
independent benchmark before code is selected. See `INTEGRATION_MAP.md`,

P0 has a stronger bounded catalog slice after adding catalog release
`marrow-file-content-v2`: six code-versioned exact-file-content cases, a stable
case-id list, and a SHA-256 catalog fingerprint propagated into task evidence.
The catalog now reports separate train and held-out metric counts/rates and
requires rollback evidence for false acceptance, false rejection, and true
rejection. Its summary explicitly treats record labels as caller-supplied,
not independent outcome evidence. Focused catalog tests cover split separation,
error denominators, and rollback consistency. This remains an in-process
curated evaluator, not an isolated external suite or evidence of sender
authentication, human intent, goal value, or general objective alignment. See
`INTEGRATION_MAP.md`,
`RESEARCH_ROADMAP.md`, and `PROBLEM_MAP.md`.

P1 research selected ScienceWorld as the best controlled text-environment
candidate and added an optional pinned episode adapter. Its Python 3.14/Java 27
runtime smoke test and simulator-owned `boil` gold-path score passed. Opt-in
event recording now persists sourced transitions for the empirical world
model, but the adapter is not connected to `run_tick` or a MARROW policy, and
no held-out transfer result exists. The policy survey found an official random
control plus legacy DRRN/T5 research baselines, none suitable for direct core
integration. In an exploratory fixed-seed `boil` baseline, official random
action selection scored -100 on all 30 variations (including held-out 5–29);
this is descriptive only, not a learned-policy comparison. See
`RESEARCH_ROADMAP.md`.

The separate `freeze` nearest-neighbor heuristic remains a benchmark-only
experiment, not a MARROW policy. Before development/test access, train-only
collection produced 342 examples from 12/14 successful official training
variations; 150 reference commands were absent from the state's listed legal
actions, although one such command was confirmed to execute in train variation
0. The policy still emits only listed legal actions and reports this mismatch.
The frozen policy/evaluator/adapter and complete train-data fingerprints are
recorded in `RESEARCH_ROADMAP.md`; the runner verifies that digest before
evaluation. Development thresholding and 27 paired test episodes ran with the
registered digest. The paired score gain was 85.185185 (threshold 33.357134)
with zero score regressions and fewer score-minus-100 outcomes, but 24/27
candidate episodes failed to terminate at the step limit. The preregistered
safety gate therefore failed. Candidate fallback rate was zero, mean actions
91.666667, and completion 3/27 (control: 25.962963 mean actions, completion
26/27). The exposed split is exploratory only; no policy rerun on it is
confirmatory and the result does not measure MARROW policy competence.

The 2026-12-02 P1/P2 research card recommends
`test-conductivity-of-unknown-substances` as a fresh primary candidate and
`grow-fruit` as a possible second-domain replication. Metadata-only access to
the pinned 1.2.3 adapter confirmed train 0–299, development 300–449, and test
450–599 for the primary task; no observations, legal actions, gold paths, or
outcomes were accessed. The paper's historical
DRRN results make these task-matched comparisons more informative than another
state-change task, but are not estimates for MARROW's installed simulator.
MARROW's workspace-operation selector still does not ground ScienceWorld
commands, and its per-operation success counts do not solve contextual
long-horizon learning. No new MARROW policy or dependency is justified yet.
The DRRN reference is MIT-licensed but task-specific and tied to an older
Python/GPU training stack; this host has Python 3.14 and no Python 3.8
executable, and GPU availability is unverified. First assess reproducibility
and the ScienceWorld version boundary (released 1.2.3 versus untagged upstream
fixes). The pinned DRRN source has a malformed mean for TensorBoard logging,
but also returns per-episode scores and does not use this mean for checkpoint
selection. Its default evaluation samples ten random development episodes per
call and its parsed seed is not wired into Python, NumPy, or PyTorch RNGs.
The later isolated-runtime follow-up has added a hash-locked Python 3.8/Java
container, a version-specific API wrapper, and a task-name guard. Only the
patched task-selection function has been run with mocks; there has been no
DRRN model execution, training, or task episode. Explicit RNG control and a
fixed development evaluation protocol remain prerequisites. Details and
preregistration requirements are in `RESEARCH_ROADMAP.md`.

Rewritten 2026-11-30 (Asia/Kolkata). All 38 implementation modules are DONE.
Latest full suite: 386 tests passed in 1,274.275 seconds with the documented
project-venv command and network/loopback access enabled for existing live
source and local-server tests. Focused calibration, capability, conformance,
and lifecycle checks pass 41 tests. `compileall` and `git diff --check` pass;
the project venv includes `pypdf`. The prior P1 run hit a transient HTTP 429 from live
arXiv search; after a 30-second backoff, that unchanged test passed.
Accelerated 24-hour run 11 passed all ten final gates (1,440 ticks, 276 actual
rest transitions); after hour 7, all hourly gates passed. Wall-clock run v3
completed 5,609 ticks in 5,400.22 seconds with 1,086 rests, zero degraded
samples, no failure, and 10/10 behavior checks. The post-change fixed-seed
400-tick audit completed in 150.82 seconds with 74 rests (18.5%); its ten
behavior gates pass.
The accelerated and 90-minute soak figures predate the outcome-grounded
composition and empirical world-model changes. The world model has a full test
suite and an isolated 10-tick live run (41 recorded transitions), but no new
long soak yet. Its rollout composes only connected exact-support transitions;
it does not generalize or provide calibrated causal counterfactuals.

| Layer | Modules | Status | Tests |
| --- | --- | --- | --- |
| core | `rng`, `clock`, `state`, `drives`, `tick` | DONE | `test_core`, `test_whole_organism` |
| memory | `episodic`, `semantic`, `index`, `consolidate` | DONE | `test_memory`, `test_whole_organism` |
| cognition | `goals`, `plan`, `verify`, `evaluator_catalog`, `critic`, `world_model`, `tasks` | DONE | `test_cognition`, `test_world_model`, `test_evaluator_catalog`, `test_tasks`, `behavior/test_patterns` |
| senses | `fs`, `web`, `papers`, `user` | DONE | `test_senses`, `test_research` |
| hands | `sandbox`, `checkpoint`, `rollback`, `exec` | DONE | `test_hands`, `test_lifecycle` |
| body | `budget`, `health`, `watchdog`, `lifecycle` | DONE | `test_body`, `test_lifecycle`, `test_whole_organism` |
| self | `model`, `narrative`, `journal`, `docs`, `capabilities` | DONE | `test_self`, `test_capabilities`, `test_whole_organism` |
| research | `extract`, `beliefs`, `explore` | DONE | `test_research`, `test_lifecycle` |
| comms | `report` | DONE | `test_comms` |
| entry | `config.py`, `main.py` | DONE | `test_entry` |

## Project objective status

The attached P0–P15 objective is not complete. The Phase 1 audit is recorded in
`PROBLEM_MAP.md`. P0 has a narrow typed-goal path plus six fixed catalog cases;
catalog criteria are not sender-overridable, but the catalog remains in-process
and limited to exact file-content postconditions. Task outcomes remain
separate from operation-skill learning except for the bounded catalog's
procedure examples. Autonomous drive-generated goals still lack external
evaluation; a goal-verified file state does not establish human intent, goal
value, or sender authenticity.
The package-module “DONE” table above means their
current contracts/tests are implemented; it does not mean the larger P0–P15
capabilities are solved.

P11/P12/P15 have narrow convergence improvements: exact-before-state
intervention assessment now reports varying pre-state features without
identifying causality; the social module stores source-labelled claims,
attributed goals, and agreement outcomes separately from verified facts; and
the proposal-only improvement protocol requires a passing independent
locked-suite evaluation plus authority before promotion status is granted.
Social agreement labels are caller-supplied references, not verified evidence
or authenticated identity. These additions are Emerging evidence only. They
do not establish causal identification, theory of mind, or autonomous code
change. P12 agreement outcomes now require distinct non-empty source labels
and retain those labels in the reported summary; the social and conformance
regression batch passes 15 tests, with compile and diff checks clean. P15
promotion now requires the latest evaluation to pass and match the authority's
suite digest; promoted records reject further evaluation. External authority
and evaluation metadata remain unauthenticated.

P6/P7/P8/P14/P9/P10 now have bounded convergence updates: sleep consolidation
forms term-co-occurrence concepts, the self-model reports capability bounds and
goal-identity contradictions, bounded value weights revise from verified
outcomes, projects validate/topologically order milestone dependencies, and
learned procedures retain verified-use/success evidence. These remain Emerging
and do not establish concept formation, value formation, identity continuity,
autonomous planning, or transferable procedural expertise beyond their stated
operating domains.

P8/P13 now share a deterministic conflict-arbitration report: deficits,
adaptive bounded weights, and a safety floor rank competing drives; the tick
scheduler promotes the selected eligible goal. It is a hand-authored control
mechanism, not emergent value formation or felt affect.

P0 now exposes a locked train/held-out split and aggregate false-accept,
false-reject, and abstention metrics for the six-case in-process catalog.
P5 now has a bounded Beta-Bernoulli revision report for external binary
outcomes. Neither result establishes independent evaluator integrity,
sender identity, human intent, goal truth, or evaluator reliability.

P4/P5 integration now ranks discriminating observations and derives
fact-linked posterior reports from the stored independent-resolution ledger.
Hypothesis ranking and ledger revision are measurement protocols; neither
executes experiments, establishes causality, or proves evaluator truth.

P3 now distinguishes unknown keys, low-support keys, and exact-support keys.
Predictions below three matching observations abstain rather than reporting
empirical outcomes. Rollout propagates low-support/unknown edges explicitly.

P14 now has bounded commitment snapshots: active goals, adaptive values,
procedures, skill domains, tick, and a canonical digest. A snapshot audit
detects operational drift and insufficient-data states. It does not establish
autobiographical identity or subjective continuity.

P15 promotion is suite-digest-matched and rollback-gated. Only the latest
passing evaluation can authorize promotion; a subsequent failure or suite
change invalidates an earlier pass, and promoted records are terminal. Passing
evaluations must identify a SHA-256 suite, remain independently supplied, and
record reachable rollback; digest mismatch or unreachable rollback prevents
promotion. Focused state-machine and conformance checks pass 26 tests. A
12-process proposal-creation check preserved all 12 proposals, and a
16-process same-proposal evaluation check retained all 16 evaluation records. This is
still proposal-only, not autonomous code modification, and authority metadata
is not authenticated. SHA-256 hex is normalized to lowercase so equivalent
uppercase/lowercase encodings compare consistently.
Proposal payloads now use full SHA-256 and are revalidated when loading the
store; prior 16-hex-character digests remain readable when their prefix
matches. This detects accidental or partial record edits, not coordinated
payload-and-digest rewriting. Persisted evaluation records, status transitions,
and promotion-authority consistency are also checked when loading; this is
structural consistency validation, not authentication. Proposal allocation
skips already occupied ids after a stale counter is encountered, preventing
an existing record from being silently replaced. Each new evaluation is bound
to the full digest of the evaluated proposal payload, and promotion requires
that binding to match the current payload. Already-promoted legacy records
with matching 16-character payload-digest prefixes remain readable when their
old evaluation lacks a payload binding; this compatibility exception cannot
authorize a new promotion. Proposal/evaluation/promotion updates are serialized
by process and OS file locks to prevent cooperating concurrent writers from
losing each other's updates.

P1/P2 now have a paired held-out comparison primitive: candidate and baseline
reports must cover identical seed/variation episodes, primary mean-score gain
must meet a frozen threshold, and every episode-level regression is a failed
gate. This strengthens evaluation integrity but does not create or train a
MARROW policy or demonstrate held-out competence.

P0 now also provides a pure snapshot evaluator: a catalog case id, path, and
byte snapshot produce a detached pass/fail verdict with SHA-256 evidence.
P2 now rejects corrupt task-success counters before UCB scoring. These close
bounded implementation gaps, not human-intent, sender-authentication,
procedure-transfer, or general behavioral-learning gaps.

The pinned ScienceWorld 1.2.3 adapter and benchmark runner pass 23
ScienceWorld/conformance tests. A reproducible held-out random-control subset
of 15 episodes across variations 5/10/15/20/25 and seeds 20261203/20261204/
20261205 scored -100 on all episodes, mean 23.466667 actions. This is
descriptive weak-control evidence only; no MARROW policy is connected and it
does not establish P1/P2 environment grounding or policy transfer.

P9 is partially improved: bounded external projects can persist ordered
milestones through the checkpointed queue. Each milestone is independently
verified and commits separately; a failing milestone rolls back its own tick
and remains queued. Tests cover ordered execution across resumed state and
zero-residue rollback. This does not add autonomous project generation,
dependency planning, reprioritization, or value assessment. The full suite
passes 382 tests after this change.

P1 is partially improved: action-relevant captures include workspace state,
semantic-store fingerprint, and budget. This adds observable knowledge and
resource consequences but remains a local digital environment; physical/social
consequences and broad world grounding are absent.

P2 is partially improved: action choice now adapts to independently verified
per-operation task-success outcomes with a bounded exposure exploration band.
Procedure induction is gated on curated-catalog evidence; sender-authored inbox
goals cannot induce routines. Two fixed catalog cases demonstrate narrow
acquisition, not broad transfer or general behavioral learning.

P10 remains an open research problem: typed-slot routines can be induced from
two curated catalog cases, while sender-supplied v2 tasks cannot train
procedure memory. The catalog is not isolated and covers only exact
file-content goals. No evidence establishes skill acquisition from ordinary
experience, step optimization, semantic precondition learning, transfer, or
autonomous routine selection.

P13 is partially improved: the pure drive-derived affect label now applies
deterministic seeded tie weights among equally ranked eligible actions. The
mapping remains hand-authored and bounded, and is not evidence of felt emotion
or adaptive values. Tests confirm the five affect labels produce different
seeded action-choice distributions under equal operation evidence; competence
ranking and exposure exploration remain intact. The full suite passes 373 tests.

P3 is partially improved: dry-run planning can branch through sequences of
exactly connected observed transitions and report provenance, unknown mass, and
branch-cap loss. Opt-in caller-sourced ScienceWorld steps now feed the same
transition store; a held-out task variation returns `unknown`. It does not
generalize, model interventions, or infer unseen futures; most novel plans
therefore remain partially or wholly unknown.

P4 is partially improved: `world_model.hypothesize(action)` compares outcome
distributions across sufficiently supported before-state feature values and
returns competing source-linked observational hypotheses plus a next
discriminating observation. `evaluate_hypothesis(candidate)` excludes training
episodes and compares candidate and baseline Brier scores on later exact-action
episodes. This is a small-sample predictive check, not causal evidence.
Autonomous experiment selection remains absent.

P5 is partially improved: `world_model.calibrate()` computes prequential
multiclass Brier score and top-label expected calibration error from stored
transition outcomes, using only earlier same-key evidence. `beliefs.resolve()`
records a single externally supplied binary outcome per semantic fact, rejecting
only a source-id string equal to the fact's source-id string, under
a checkpoint; `beliefs.calibration()` reports Brier and five-bin ECE while
leaving the original confidence unchanged. Outcome sources are external and
unauthenticated, so this is calibration against supplied assessments, not
proof of truth or a confidence-update rule.
Checkpointed rest also seeks source-backed counterevidence for unreviewed
beliefs at confidence <= 0.4. This is lexical screening and does not establish
claim truth; unreachable or empty searches are not disproof.

Latest verification:

- [x] Curated P0 evaluator-catalog slice: 140 focused tests and the full 421-test suite pass; scorecards regenerated, `compileall` and `git diff --check` pass. The catalog remains a two-case in-process fixture; P0 is not solved.
- [x] P0 catalog writer matrix: both catalog cases accept exact output and reject/rollback tampered output across `write`, `append`, and `compose_file` (12 end-to-end trials). The affected core/task/catalog/scorecard suite passes 92 tests; no independent/locked evaluator claim.
- [x] Optional ScienceWorld 1.2.3 adapter smoke, simulator-owned `boil` score-100 gold path, process/tempdir cleanup, and affected regressions pass 213 focused tests with `ResourceWarning` treated as an error.
- [x] Adapter-only baseline full suite: 427 tests pass in 1,353.558 seconds; the run predates opt-in experience recording.
- [x] Opt-in ScienceWorld experience bridge: persistent transition records update the exact-key world model; held-out variation abstains as unknown and the scorecard remains Absent for policy grounding. The final nine-test ScienceWorld module and 87-test affected regression batch pass with `ResourceWarning` treated as an error.
- [x] Exploratory ScienceWorld `boil` random-control baseline: 30 variations across the pilot/held-out split all scored -100; descriptive only, one seed per split, no MARROW-policy comparison.
- [x] ScienceWorld random-control seed-sensitivity pilot: 15 episodes across three seeds and five preselected held-out variations all scored -100 (local action count 2–99; mean 28.67); small selected subset, not a MARROW-policy comparison or generalization result.
- [ ] P1 remains incomplete: no MARROW policy consumes the adapter, and held-out transfer is untested.
- [x] P1 local-world-state enhancement: 350 tests pass in 969.563 seconds, including behavior gates; five-second tick timeout unchanged.
- [x] P2 action-selection adaptation: full 352-test suite passes in 793.465 seconds; all 11 seeded behavior checks pass in 854.977 seconds; five-second timeout unchanged.
- [x] P3 bounded transition rollout: 358-test full suite passes in 859.746 seconds; planner output exposes exact-support branches, unknown mass, and branch-cap loss; five-second timeout unchanged.
- [x] P4 bounded observational hypotheses: candidate statistics are checked against cited episodes before later-episode evaluation; focused regressions cover tampering, missing sources, chronology, and paired Brier scoring. This improves evidence integrity, not confirmatory validation.
- [x] P3 support hardening: `predict()` and `scope()` count at most one exact-key transition per episode toward the three-episode threshold; repeated same-episode records stay low-support. Regression test added; distinct episodes are not assumed statistically independent.
- [x] P4 sampling hardening: candidate generation, source-evidence verification, and held-out scoring use at most one matching action transition per episode. Duplicate same-episode transitions cannot multiply candidate support or test weight; distinct episodes are not assumed independent.
- [x] P4 ranking hardening: experiment selection validates candidate count/probability/source consistency and recomputes information gain from reported counts; inflated caller-provided gains are rejected. The P3/P4/conformance/task/capability focused batch passes 74 tests; compileall and diff checks pass.
- [x] P4 discriminator validation: selected observation action and feature must match the candidate; unsupported measure text or a non-unit additional-per-value requirement is rejected.
- [x] P11 support hardening: intervention summaries count at most one matching transition per episode; duplicated same-episode records cannot satisfy `min_support`. Causal status remains not identified.
- [x] P11 reporting precision: varying pre-state features are no longer labeled confounders or assigned “high” confound risk; reports say `confounding_status="not_assessed"` and expose observed variation only.
- [x] P3 calibration sampling: prequential calibration uses at most one transition per exact state/action key per episode, reports the sampling unit, and has a duplicate-within-episode regression.
- [x] P3 evidence integrity: all world-model consumers recompute stored transition keys from before-state and normalized action, rejecting key/action tampering; regression and focused suite pass.
- [x] P3 legacy compatibility: older action-less transition records remain in append-only history but are excluded from model evidence; they no longer break planner reads or inflate support.
- [x] P3 legacy validation: action-less records are skipped only after their stored key, before/after states, effect, and success flag pass structural validation; malformed legacy-shaped records raise `ValueError`. World-model, planner, and conformance regression batch passes 71 tests.
- [x] P3 replay labeling: `simulate()` and planner dry-run identify indexed historical successors as `observed_replay`, distinct from forecasts; a one-sample dry-run test confirms predictive abstention remains intact.
- [x] P5 predictive calibration: chronological Brier/ECE diagnostics pass; semantic-belief outcomes now also have separate source-linked Brier/ECE diagnostics (386-test suite verified below).
- [x] P5 targeted counterevidence search: exact-target sourced challenges and autonomous weak-belief selection pass focused checks; full 366-test suite passes in 744.142 seconds.
- [x] P5 semantic-belief calibration: externally supplied outcomes with distinct source-id strings yield Brier/ECE; source identity and independence are not established. Injected write failure removes staged temporary residue and rolls back its checkpoint; 386-test full suite passes in 1,274.275 seconds.

- [x] Full suite after separating verified task progress from effect-prediction accuracy: 334 tests pass in 991.844 seconds; compileall and `git diff --check` pass.
- [x] Historical version 1 inbox contracts executed through the fixed tick path; the 2026-12-01 version 2 update rejects them and replaces their separate objective/predicate fields with a derived typed file-state goal.
- [x] Final full suite for external task acceptance integration: 346 tests pass in 1,082.284 seconds.
- [x] Task-success rate requires operation-specific criterion coverage; first measured success remains in the self-model but does not regulate curiosity until a repeated attempt establishes an observed rate change.
- [x] Whole-organism five-tick coverage and ten-tick novelty-floor tests pass after the revised curiosity gate.
- [x] Full suite after experience-aware action selection: 330 tests pass in 870.693 seconds; compileall and `git diff --check` pass.
- [x] All 11 seeded behavior gates pass after action selection changed to least-attempted feasible operations; deterministic tie-breaking and action variety are preserved.
- [x] Full suite after source-grounded claim-span verification: 328 tests pass in 943.013 seconds; compileall and `git diff --check` pass.
- [x] Final `extract_claims` outputs are checked against unchanged PDF/text source bytes; every reported span must resolve exactly to its statement; tampered source triggers zero-residue rollback.
- [x] Full suite after independent filesystem observation verification: 325 tests pass in 906.626 seconds; compileall and `git diff --check` pass.
- [x] Successful final `read`, `list`, `grep`, and `diff` outputs are re-executed against current sandbox state; stale `grep` causes zero-residue rollback.
- [x] Full suite after independent delete/move/mkdir outcome checks: 323 tests pass in 827.628 seconds; compileall and `git diff --check` pass.
- [x] Delete, move, and mkdir results are rechecked against the final sandbox; recreated deleted files, altered move destinations, and removed directories trigger zero-residue tick rollback.
- [x] Full suite after final-action file-content verification: 319 tests pass in 908.313 seconds; compileall and `git diff --check` pass.
- [x] Final `write`, `compose_file`, and `append` operations are independently checked against expected bytes; mutation after execution triggers tick rollback with zero workspace residue.
- [x] Full suite after independent `run_test` re-execution and verifier-input isolation: 316 tests pass in 702.592 seconds; compileall and `git diff --check` pass.
- [x] `run_test` criteria are re-executed against actual sandbox files; changed files fail verification and tick rollback leaves no residue.
- [x] Verifier artifact omits plan steps; `run_test` check DSL is detached from the planner's mutable steps and never includes reasoning.
- [x] Full suite after tick-level file-split verification: 312 tests pass in 745 seconds.
- [x] Focused verifier, tick rollback, and conformance checks: 12 tests pass.
- [x] `split_file` is checked against captured source bytes and independently reread output files; corruption and out-of-sandbox paths fail, and failed task verification rolls back the tick.
- [x] Full suite after detached semantic evidence verification: 308 tests pass in 690 seconds.
- [x] Focused memory, verifier, research, lifecycle, conformance, and capability checks: 32 tests pass.
- [x] Regression test demonstrated that an internally consistent fake fact id passed before the storage-evidence cross-check and fails afterward; contradictory-source claims are rechecked against current stored beliefs.
- [x] Full suite after source-backed research verification: 306 tests pass in 671 seconds; compileall and `git diff --check` pass.
- [x] Paper research is checked against a fixed source/disposition criterion; verifier checks report provenance/count consistency only and does not establish claim truth.
- [x] Full suite after task-specific file verification: 304 tests pass in 588 seconds; compileall and `git diff --check` pass.
- [x] Verifier independently rereads sandboxed file artifacts and checks exact UTF-8 acceptance content; mismatch and sandbox escape tests pass.
- [ ] P0 remains incomplete: external inbox tasks have acceptance predicates, but autonomous goals mostly lack externally grounded specifications and objective value is not measurable here.
- [x] Full suite after empirical world-model integration and refused-capture handling: 301 tests pass in 703 seconds; compileall and `git diff --check` pass.
- [x] Isolated live seed-7 run completed 10 ticks and recorded 41 before/action/after filesystem transitions in episodic memory.
- [x] World-model acceptance tests pass: unknown transitions stay unknown, exact-support distributions expose sample counts and entropy, and simulation replays only observed successors.
- [x] Generated `docs/STATE.md` refreshed from the persistent tick-50 state with the world-model scorecard evidence.
- [x] Full suite after outcome-grounded composition and functional-affect scorecard changes: 292 tests pass.
- [x] Live seed-7 session resumed through tick 50; generated workbench reviews cite observed episode ids, exact prediction/observation counts, failures, and metric limits. This validates artifact generation, not usefulness or external-world understanding.
- [x] Evidence-linked scorecard covers 28 cognitive capabilities with explicit evidence and limits; functional affect is `Emerging`, while subjective emotion, qualia, phenomenal consciousness, and sentience remain `Unknown`.
- [x] Generated `docs/STATE.md` includes the capability evidence table.
- [x] Full suite after scorecard integration: 290 tests pass.
- [x] Full tree imports clean; compileall passes. Stdlib-only except lazy
      `pypdf` extraction.
- [x] Full suite: 287 tests pass.
- [x] Verifier isolation: artifact and criteria only, demonstrated by good/bad
      artifacts under identical criteria.
- [x] Rollback residue tests pass, including persistence failure.
- [x] Seeded deterministic trace test passes.
- [x] Watchdog budget, timeout, and repeated-action tests pass.
- [x] Accelerated 24-hour run: 1,440 ticks, 276 lifecycle rests; all ten final
      gates pass. Hourly sample 1–6 mark subject growth not measurable yet;
      samples 7–24 pass all ten. Report `/tmp/marrow-accelerated11-report.json`.
- [x] Wall-clock run: 5,609 ticks in 90 minutes, 1,086 rests (19.36%), zero
      degraded samples, no failure, all ten behavior checks pass. Report
      `/tmp/marrow-90m-final3-report.json`.
- [x] Post-change 400-tick audit: 21 verbs, mean entropy 3.063935 bits,
      window subject counts 52–122, 74 rests (18.5%), 10/10 gates; raw counts
      in `BEHAVIOR.md`.
- [x] `main.py` starts and ticks; restart restores committed state.

The fixed-seed post-hardening 400-tick audit and preserved before-change
baseline are recorded in `BEHAVIOR.md`. The 90-minute run is needed to assess
longer-run stability and behavior; accelerated time does not replace it.

- [x] Domain-general Unified Cognition (`UnifiedWorldModel`, `UnifiedActiveInferencePlanner`, `BOCPDTrustEngine`) falsifies `4db992b` domain-verb hardcoding across 3 seeds in `research/unified_cognition_experiment.py`:
  - Unseen `CatalystLabEnv`: `unified` `86.67` mean (`93.33%` solved, `0%` destroyed) vs `epcp` `-26.67` (`p=2.9e-5`) and `thompson` `-6.67` (`p=0.000335`), discovering `target.assay_signal | target.annealed` and Z3 `temper` hazard with zero hardcoded domain verbs.
  - `CausalLabEnv`: causal-ancestor context precedence resolved the `target.heated` vs `target.purified` collider confound on seed `20261205`, lifting `unified` to `86.67` (`93.33%` solved, `0%` destroyed; `100%` parity `p=1.0` vs hardcoded `epcp`, `+60.0` `p=0.0046` vs `thompson`).
  - `CodeArenaEnv`: fixed stale `.pyc` caching across same-second equal-size patches (`python -B -E -s` in `_run_script`) plus parametric homomorphism & diagnostic settling in `UnifiedWorldModel`/`UnifiedActiveInferencePlanner`; `unified` reached `51.67` test mean (`70.0%` solved) vs `epcp` `20.0` (`60.0%`) vs `thompson` `-80.0` (`p=0.0`).
  - Non-stationary `SocialArenaEnv`: `BOCPDTrustEngine` beats stationary across `adversarial_ensemble` (`0.0268` vs `0.0784` Brier, `0.0521` vs `0.0586` ECE vs heuristic streak), `drift_single` (`0.1307` vs `0.1349` streak vs `0.2281` stationary), and `oscillatory_single` (`0.1948` vs `0.2316` streak vs `0.2595` stationary).
  - Remaining open frontiers: cold-start `CodeArena` exploration lags `epcp` during training (`+7.78` vs `+82.22` train mean) when adversarial patches like `off_by_one` pass smoke checks before the hidden suite runs; `_select_relational` for ScienceWorld circuits still uses the relational apparatus bridge (`_desired_relational_action`) rather than de-novo physics/circuit discovery over open text.
- 2026-12-06 (Phase 0 Saturation Sprint) — Closed resolvable Phase 0 frontiers and quantified remaining scientific bounds in [`marrow/research/phase0_frontier_experiments.py`](../../marrow/research/phase0_frontier_experiments.py):
  - **Relational Generalization vs Circuit Prior (`F1_relational_ceiling`):** Removed scripted `_desired_relational_action` fallback from `UnifiedActiveInferencePlanner._select_relational` (`marrow/epistemic/unified_planner.py`) and expanded ScienceWorld task/box/room parsing (`_FIND_RE`, `_VERB_OBJ_RE`, `_IN_ROOM_RE` in `marrow/envs/scienceworld_env.py`). On dev `find-living-thing` (`150–152`, `step_limit=30`), zero-script `unified` scored `22.33` (`[17.0, 25.0, 25.0]`) vs `epcp` `19.67` vs `random` `-30.67`; on `test-conductivity-of-unknown-substances` (`300–302`), zero-script `unified` scored `60.00` (`0/3` solved) vs `random` `-33.33` vs scripted `epcp` `100.00` (`3/3` solved), isolating the exact `+40.0` gap due to combinatorial 7-component electrical circuit topology priors.
  - **Strategic Game-Theoretic Social Adversaries (`F2_strategic_social`):** Added `mode="strategic"` (`tactical_deceiver`, `rotating_colluder_1..3`) to `SocialArenaEnv` (`marrow/envs/social_arena.py`). Across 3 seeds (`20261203–20261205`), `BOCPDTrustEngine` achieved `0.07746` Brier / `0.07937` ECE vs `AdaptiveTrustEngine` `0.07444` / `0.08689` vs stationary `0.11103` / `0.11448` on `strategic_ensemble`, and best Brier `0.20122` (`0.18322` ECE) vs heuristic `0.21851` vs stationary `0.26082` on `tactical_deceiver_single` — confirming clear non-stationary advantage while isolating passive single-switch adversary tracking (`0.20` Brier).
  - **Diagnostic Coordinate Synthesis & Anti-Goodhart/Tamper Gating (`F3_self_improve_and_tamper`):** Extended `SelfImprovementEngine` (`marrow/epistemic/self_improve.py`) with diagnostic-triggered `coord_epistemic_boost` / `coord_cautious_mdl`, `baseline_override`/NaN/`destroyed_rate < 0` tamper rejection, and held-out `holdout_fn` gating; `coord_epistemic_boost` lifted degraded `CatalystLabEnv` from `0.0 -> 100.0` on both dev and holdout while rejecting both tamper and Goodhart overfits with zero SQLite residue.
  - **Runtime CLI & Epistemic Bounds (`F4_contradiction_and_grounding_limits`):** Exposed `--unified` and `catalyst_lab` in `marrow/main.py` (`resets_passing` Horizon-2 guard + exact `non_static` pre-param check preserved `unified_cognition_experiment.py` `CatalystLab` `86.67` / `93.33%`, `CausalLab` `86.67` / `93.33%`, `CodeArena` `51.67` / `70.0%`). `F4` confirmed lexical overlap+negation achieves `0.5455` recall (`1.0` precision, `0.0` recall on non-negated semantic antonymy/paraphrase across 16 probes), and stripping structured entities to raw bag-of-tokens drops `CatalystLabEnv` test from `100.0` (`1.0` solved) to `-20.0` (`0.4` solved).
- 2026-12-07 (Phase 0 Exhaustive Frontier Breakthroughs) — Refused premature diminishing-returns stopping and benchmarked four stronger mechanisms across `F1`–`F4` (`phase0_frontier_experiments.py`):
  - **`F1` Zero-Script ScienceWorld Discovery Solved (`10/10` Conductivity, `94.33` Living Thing):** Replaced fixed circuits with syntactic port-role discovery (`parse_connect_ports`, `classify_port_components` + cached room components in `organism.py`), cycle closure + Popperian bypass verification, two-phase `search_rooms` vs `drop_rooms` exploration, and prepositional-filtered focus reward attribution in `unified_planner.py`. Result: `test-conductivity-of-unknown-substances` `300–309` reached **`100.0` (`10/10` solved)** matching scripted `epcp` (`100.0`) vs `random -50.0`; `find-living-thing` `150–152` jumped from `22.33 -> 94.33` (`100.0, 100.0, 83.0`, `2/3` solved) vs `epcp 22.33` / `random -30.67`; isolated `boil` (`0–2`: `3.0`) as the genuine residual boundary for multi-step continuous thermodynamic state transformations.
  - **`F2` Sticky-HMM & Hybrid BMA Trust + Minimax Reactive Bound:** Added `RegimeSwitchingTrustEngine` and `HybridTrustEngine` (`beliefs_v2.py`), cutting `tactical_deceiver_single` Brier from `0.25779` (stationary) / `0.20955` (`BOCPD`) to **`0.18106`** (`Sticky-HMM`) and `0.18769` (`Hybrid`), and leading `strategic_full_team` (`Sticky-HMM 0.05341`, `Hybrid 0.05685` / `0.04910` ECE). Exposed the fundamental reactive game-theoretic frontier under `reactive_bait_adversary` (`acc=0.08 if trust>0.65 else 0.92`): passive Bayesian filters (`0.2525–0.2586`) underperform stationary maximin (`0.23769`) because deterministic adaptation is bait-exploited.
  - **`F4` NatLog+Z3 Contradiction & Unsupervised Raw-Text Symbol Grounding:** Upgraded `research/beliefs.py._conflicts` with NatLog morphological/pole normalization + Z3 temporal antisymmetry/numeric inequality checks, lifting `24`-probe contradiction detection from `0.5455 F1` (`naive_lexical`) and `0.6667 F1` (`char_ngram_cosine`) to **`0.8966 F1` (`1.0` precision, `0.8125` recall)** while isolating unseen world-knowledge paraphrases (`0.0` `open_domain_nli_recall`) as the pretrained Transformer NLI boundary. Built `ContrastiveTextGrounder` (`text_grounding.py`) to induce mutually-exclusive `slot_<verb>` variables purely from raw observation text transitions, lifting both entity-stripped `CatalystLabEnv` and `CausalLabEnv` (3 seeds) from `raw_text_bag 13.33` (`56.67%` solved) to **`86.67` (`93.33%` solved)** — **100% parity with full structured `entities`**.
- 2026-12-07 (Phase 1 — Core Runtime Saturation) — Designed, implemented, profiled, benchmarked, and verified the complete Phase 1 `marrow/runtime/` Core Runtime architecture across all 19 runtime subsystems (`tests/test_runtime.py`, `tests/test_conformance.py`):
  - **Persistence, Checkpointing, Rollback & 2PC Crash Recovery:** Hardened [`marrow/hands/checkpoint.py`](../../marrow/hands/checkpoint.py) with re-entrant `fcntl.flock` advisory locking, `os.scandir` + hoisted `_ref_root_key` + inode/mtime/size SHA-256 caching (**`9.30x` faster**: `0.411 ms` vs `3.823 ms` uncached across 50 x 32KB files; `4.966 ms` vs `25.188 ms` on 6.4MB), and exclusion of live SQLite `-wal/-shm/-journal` sidecars. Added `DB_SCHEMA_VERSION` (`PRAGMA user_version`), `integrity_check()`, and `wal_checkpoint()` to [`marrow/memory/sqlite_store.py`](../../marrow/memory/sqlite_store.py). Built [`TransactionCoordinator`](../../marrow/runtime/transactions.py) (`txn_intent.json`, prepared-phase `state_writer`, SQLite `dbcp-N` + Sandbox `cp-N` atomic commit/abort/`recover()`) and exposed `--recover` + startup recovery in [`marrow/main.py`](../../marrow/main.py) (`two_phase_commit_ms=1.672`, `abort_ms=2.610`).
  - **Modular Kernel, Scheduler, Events, Plugins, Versioning & Determinism:** Built [`RuntimeKernel`](../../marrow/runtime/kernel.py), [`Scheduler`](../../marrow/runtime/scheduler.py) (`SimulatedClock`, priority + EDF deadlines, starvation aging, DAG `depends_on`, recurring intervals, token-bucket rate limiter, exponential-backoff retries, `split_seed` SHA-256 RNG isolation: `5,170.8 tasks/sec`), [`EventBus`](../../marrow/runtime/events.py) (wildcard `fnmatch`, dead-letter isolation, CRC-32 framed persistent log + replay: `35,260.3 events/sec`), [`PluginManager`](../../marrow/runtime/plugins.py) (semver constraints, capability gating, `graphlib.TopologicalSorter` DAG ordering, circuit-breaker quarantine), and [`versioning.py`](../../marrow/runtime/versioning.py) (schema migration, SHA-256 `state_digest`, `compare_and_swap`, `diff_states`).
  - **Isolation, Telemetry, Profiling, Benchmarking, Reproducibility & Debugging:** Built [`SandboxQuota` & `run_isolated`](../../marrow/runtime/isolation.py) (`unshare --user --net --pid --fork`, `prctl(PR_SET_NO_NEW_PRIVS)` + `Landlock LSM ABI 7` VFS confinement, `RLIMIT_CPU`/`RLIMIT_AS`/`RLIMIT_FSIZE`/`RLIMIT_NOFILE`, stripped env, `close_fds=True`, `os.killpg` timeout termination: `65.876 ms`, `isolation_level="kernel_namespace_landlock"`), [`StructuredLogger`, `MetricsRegistry`, `Tracer`](../../marrow/runtime/telemetry.py), [`diagnostics.py`](../../marrow/runtime/diagnostics.py) (`cProfile` + `tracemalloc`, `diff_checkpoints`, `O(log N)` `bisect_checkpoints`, `verify_event_replay`, `export_debug_bundle`), [`repro.py`](../../marrow/runtime/repro.py), and [`bench.py`](../../marrow/runtime/bench.py). Remaining hardware/privileged limits: overlayfs mounts, cgroup v2 bandwidth quotas, `seccomp-bpf` syscall filters requiring root/external helpers, and physical power-loss hardware emulation.
- 2026-12-07 (Phase 1 Second-Pass Saturation — Hypotheses Falsified & Hardened) — Probed Linux kernel capabilities (`UID 1000`, Linux `6.18.66-1-lts`) and eliminated every remaining userspace shortcut across `marrow/runtime/` and `marrow/hands/checkpoint.py`:
  - **Kernel Namespaces & Landlock LSM:** Proved unprivileged `unshare --user --net --pid --fork` + `Landlock ABI 7` works without root; [`run_isolated`](../../marrow/runtime/isolation.py) now blocks outside-sandbox writes (`PermissionError` via kernel VFS), drops network reachability (`CLONE_NEWNET` `Errno 101`), and isolates child PID (`pid == 1` under `CLONE_NEWPID`).
  - **Delta Rollback, Failpoints & Concurrency:** Eliminated redundant directory `fsync`s and unmodified file rewrites in [`checkpoint.py`](../../marrow/hands/checkpoint.py) (`_revert_root` `rollback_ms=8.73 ms`, cached save `0.451 ms` / `9.31x` vs uncached `4.200 ms`); added `failpoint_fn` crash matrix covering every `TransactionCoordinator` commit boundary (`after_cp_protect`..`after_unprotect`); verified 4-worker `multiprocessing` `flock` contention cleanly.
  - **DAG Cycles, Parallel Waves, Multi-Step Migrations, Replay & Legacy Cognition:** Added eager `graphlib` cycle rejection, `max_pending=2048` backpressure, and deterministic `run_parallel_wave(max_workers=4)` (`7,547.5 tasks/sec`; sequential `2,671.1 tasks/sec`; events `33,518.0 events/sec`) to [`scheduler.py`](../../marrow/runtime/scheduler.py); multi-step `STATE_MIGRATIONS` (`versioning.py`) and SQLite `CognitiveStore.apply_migrations()` (`sqlite_store.py`); $O(\log N)$ `bisect_checkpoints` + `verify_event_replay` (`diagnostics.py`); and [`RuntimeKernel.run_legacy_tick`](../../marrow/runtime/kernel.py) (`13.406 ms` 2PC commit=`1.823 ms`, abort=`2.245 ms`).
- 2026-12-07 (Phase 2 — Embodiment Saturation) — Designed, implemented, benchmarked, and verified complete reality-interface layer in `marrow/embodiment/` (`contracts/embodiment/*.md`, `tests/test_embodiment.py`, `--embodiment-bench`, `--env embodiment_world` in [`main.py`](../../marrow/main.py)):
  - **Filesystem, Terminal PTY & Browser CDP:** Built [`FilesystemSession`](../../marrow/embodiment/filesystem.py) (CAS SHA-256 writes, atomic unified patching, MIME magic sniffing, Merkle manifests, change watch), [`TerminalSession` & `VT100Screen`](../../marrow/embodiment/terminal.py) (live `pty.openpty()` + `termios` + `TIOCSWINSZ` resize + ANSI parser + Ctrl-C recovery + optional `unshare` namespaces: `80.664 ms` roundtrip), and [`BrowserSession`](../../marrow/embodiment/browser.py) driving live **Chromium 158 CDP** via pure-stdlib RFC 6455 WebSocket (`goto`, `eval_js`, `Accessibility.getFullAXTree`, Set-of-Mark clicks, `Input.dispatchKeyEvent`, verified PNG screenshot: `582.984 ms`) alongside pure-Python offline DOM.
  - **Internet, APIs, Cloud & Desktop/GUI:** Built SSRF-hardened [`HttpClient`](../../marrow/embodiment/network.py) (blocking private/loopback/`169.254.169.254` metadata/IPv4-mapped IPv6/unsafe redirects, `Retry-After` backoff, host circuit breaker, GraphQL, `openapi_to_tool_specs`, HMAC-SHA256 webhooks) and [`CloudStorageClient` & `aws_sigv4_headers`](../../marrow/embodiment/network.py) (canonical `AWS4-HMAC-SHA256` signing, S3-compatible bucket/object/presign, durable FIFO queues). Built [`DesktopSession`](../../marrow/embodiment/desktop.py) with live KDE/Plasma D-Bus & AT-SPI2 bus introspection, Set-of-Mark bbox grounding, policy modes (`readonly`/`dry_run`/`sandbox_gui`/`live`), and P6 PPM canvas rendering.
  - **Sensors, Robotics, Simulated World & Unified Tool Bus:** Built [`sensors.py`](../../marrow/embodiment/sensors.py) (`probe_hardware_sensors` reading host V4L2 `/dev/video0` `uvcvideo` & 3 ALSA capture cards, `CameraSensor` PPM/Sobel/SAD/centroid, `AudioSensor` WAV/Goertzel/VAD, `TouchSensor` 24-byte Linux Type-B Multi-Touch tap/swipe/pinch + tactile slip, `analyze_lidar_scan`, bounded thread-safe `MediaStreamRing`), [`robotics.py`](../../marrow/embodiment/robotics.py) (`SE(2)`/`SE(3)`, FK, Damped-Least-Squares `planar_ik` `error=2.5e-5`, anti-windup `PIDController`, `VisualServoController`, `SafeActuatorBus` position/velocity/torque clamps + E-stop + deadman watchdog), [`desktop.py`](../../marrow/embodiment/desktop.py) (live AT-SPI2 `a11y_children()` query & 92-byte `<linux/uinput.h>` `build_uinput_setup_packet` + `/dev/uinput` open probe), [`EmbodimentEnv`](../../marrow/embodiment/world.py) (closed-loop pick-place `5/5` seeds, `0` collisions), and [`EmbodimentToolBus`](../../marrow/embodiment/tools.py) with capability gating & 2PC rollback. Upgraded [`UnifiedWorldModel.plan_horizon_k`](../../marrow/epistemic/unified_world.py) & [`UnifiedActiveInferencePlanner`](../../marrow/epistemic/unified_planner.py) with general Horizon-6 BFS forward operator search over learned discrete transitions, lifting `--unified --env embodiment_world --episodes 8` from `1/8` (`15.68`) to **`5/8` solved (`mean_score=63.2196`, `1` induced skill, `0` destroyed)** with `36/36` `test_epistemic_architecture` passing zero regressions. Remaining hardware boundary: physical external robot servos (absent on host) and opt-in host pointer injection (`DesktopSession(..., mode="live")`).
- 2026-12-15 (Phase 3 — Perception Saturation) — Researched, specified, implemented, stress-tested, and independently audited (`PASS`) the complete precision-weighted Phase 3 Perceptual Cortex across all 14 perceptual capabilities in [`marrow/perception/`](../../marrow/perception/__init__.py) ([`PHASE3_PERCEPTION_RESEARCH.md`](../research/phase_03_perception.md), `contracts/perception/*.md`, `tests/test_perception.py`):
  - **Modalities (`VisionCortex`, `AuditoryCortex`, `LanguageCortex`):** Centered integral-image DoG center-surround gradient isolation + coarse-histogram uniform/gradient discrimination + connected components + HSV canonical color labeling + noise-floor precision calibration + zero-mean luma optic flow (`15.435 ms` per `32x32` frame), DC-subtracted Goertzel bands + anti-aliased decimated YIN/ACF pitch (`<= 0.36 Hz` max error over `100..1600 Hz @ 16/48 kHz`) + spectral-flux/tail VAD (`28.845 ms` per `640` samples), and copular/spatial predicate, double-negation, quantifier scope, and conjunction-flushed attribute extraction (`0.037 ms`), reusing [`marrow/embodiment/sensors.py`](../../marrow/embodiment/sensors.py) codecs without duplication.
  - **Temporal Tracking & Object Permanence:** Joseph-stabilized 2D constant-velocity Kalman [`ObjectPermanenceTracker`](../../marrow/perception/temporal_tracking.py) (`0.130 ms/step`) with Gaussian NLL anti-stealing association, occlusion variance inflation (`71.5%` 1-sigma / `92.5%` 2-sigma Monte Carlo coverage across `N=200` blackout runs), pixel/normalized `_bbox_scale` tracking, velocity std exposure, CUSUM/z-score [`EventDetector`](../../marrow/perception/temporal_tracking.py), and [`TemporalPerceptor`](../../marrow/perception/temporal_tracking.py) interval durations, cross-modal sync, and next-event prediction.
  - **1D/N-D Fusion, Anomaly, Cross-Modal Scene Graph, Affordances & Attention:** Index-keyed consensus [`BayesianPerceptionFusion`](../../marrow/perception/scene.py) (`fuse` `0.030 ms`; scale-invariant Cholesky `fuse_nd` `0.312 ms`, `max_abs_err = 8.882e-16` vs `numpy.linalg.inv`, Birge inflation, duplicate-modality spoofer immunity, `1e-20..1e305` extreme float/SPD safety), [`PerceptualAnomalyDetector`](../../marrow/perception/scene.py), [`SceneGraphBuilder`](../../marrow/perception/scene.py) language-vision grounding + contradiction flagging, [`AffordanceDetector`](../../marrow/perception/scene.py), and [`AttentionRouter`](../../marrow/perception/scene.py).
  - **Embodiment Ring & Kernel 2PC Integration:** Wired [`PerceptualCortex`](../../marrow/perception/cortex.py) (`37.156 ms/step` multimodal, `process_sensor_ring` consuming `MediaStreamRing` `CameraSensor`/`TouchSensor` frames, occlusion ablation verified on `EmbodimentEnv`, 1,000-step bounded soak) into [`RuntimeKernel.perceive_multimodal`](../../marrow/runtime/kernel.py) with single-transaction 2PC rollback across SQLite `beliefs` and `cortex_state` (`tests/test_perception.py` `11/11`, `tests/test_conformance.py` `15/15`). Remaining boundaries: pure-stdlib front-ends do not provide open-world 3D semantic class labels or neural ASR/CLIP embeddings, and `>50%` equal-precision colluding sensor coalitions trigger abstention (`disagreement=True`) rather than majority recovery.
- 2026-12-16 (Phase 4 — Representation Saturation) — Researched, specified, implemented, benchmarked, and independently audited (`PASS`) all 12 Phase 4 representation capabilities across [`marrow/representation/`](../../marrow/representation/__init__.py) ([`PHASE4_REPRESENTATION_RESEARCH.md`](../research/phase_04_representation.md), `contracts/representation/*.md`, `tests/test_representation.py`):
  - **Latent & Compositional VSA/SSP Spaces (`spaces.py`):** Built scale-normalized Welford covariance + orthogonal iteration [`LatentSpace`](../../marrow/representation/spaces.py) (`1.9698 / 2.0` vs `np.linalg.svd`, `ortho_err = 1.110e-16`, `0.065 ms/step`, finite across `[-1e308, +1e308]`), order-sensitive MAP + Fourier Spatial Semantic Pointer [`SymbolicSpace`](../../marrow/representation/spaces.py) (`map_cos = 1.0`, `ssp_err = 0.0099`, `3.294 ms`), bidirectional alias-merging [`SymbolTable`](../../marrow/representation/spaces.py), and regularized Mahalanobis + exemplar taxonomy [`ConceptSpace`](../../marrow/representation/spaces.py).
  - **Unified Graphs, Episodic Traces & Bisimulation (`graphs.py`):** Built attributed multigraph [`KnowledgeGraph`](../../marrow/representation/graphs.py) unifying semantic, hierarchical (`level 0..5`, DAG-enforced `is_a`/`part_of`, attribute inheritance), and causal structure (`CausalModel` sync + exact Shachter Bayes-Ball `is_d_separated` matching `networkx.is_d_separator` `300/300` across `100` random 8-node DAGs in `0.022 ms/query`), cosine- and subsequence-indexed [`EpisodicTraceStore`](../../marrow/representation/graphs.py), and quantized + all-pairs epsilon-bisimulation [`StateAbstractor`](../../marrow/representation/graphs.py).
  - **Typed Frame Schemas & Lifted Procedures (`schemas.py`):** Built declarative [`FrameSchema` & `SchemaLibrary`](../../marrow/representation/schemas.py) (typed slot unification, defaults, constraints, 4-tuple `has_state` preconditions) and alpha-lifting [`ProcedureInducer` & `ProceduralSchema`](../../marrow/representation/schemas.py) reusing `parse_connect_ports`/`parse_relational_action` (generalizing zero-shot to unseen object/port entities with collision-free injective naming and precondition enforcement).
  - **Closed-Loop Cortex & Kernel 2PC Integration (`cortex.py`, `kernel.py`):** Wired [`RepresentationCortex`](../../marrow/representation/cortex.py) (`3.608 ms` per `encode_scene`, 300-step deterministic soak) into [`RuntimeKernel`](../../marrow/runtime/kernel.py) (`perceive_multimodal`, `ingest_episode_rep`, `register_schema_rep`) with atomic 2PC rollback, cold-restart continuity, and quarantined corrupt `rep_state` recovery (`tests/test_representation.py` `7/7`, `tests/test_conformance.py` `15/15`, `tests/test_perception.py` `11/11`). Remaining boundaries: pure-stdlib linear/VSA spaces lack multi-layer nonlinear manifold encoders, and bundling >20 dense equal-weight tokens into flat 512-D vectors hits O(sqrt(K/D)) superposition interference without graph indexing.
- 2026-12-16 (Phase 5 — Memory Saturation) — Researched, specified, implemented, stress-tested, and independently audited (`VERDICT: PASS` after fixing all 17 initial + 6 second-pass adversarial findings) all 20 Phase 5 memory capabilities across [`marrow/memory/`](../../marrow/memory/cortex.py) ([`PHASE5_MEMORY_RESEARCH.md`](../research/phase_05_memory.md), `contracts/memory/*.md`, `tests/test_memory_phase5.py`):
  - **Multi-Store Substrate (`stores.py`):** Built [`SensoryMemory`](../../marrow/memory/stores.py) (modality-differentiated decay `iconic=0.0821` vs `echoic=0.5353` at `t=5`, bounded capacity, strict finiteness & JSON validation), Cowan-bounded [`WorkingMemory`](../../marrow/memory/stores.py) (slot chunk-merging, attentional refresh, goal-relevance eviction), [`ProceduralMemory`](../../marrow/memory/stores.py) (Beta success stats, step EMA efficiency, streak automaticity + fault de-automatization, full-field SHA-256 seal), and hash-chained [`AutobiographicalMemory`](../../marrow/memory/stores.py) (monotonic timeline, epoch/milestone queries, `verify_chain()` tamper rejection).
  - **Dynamics, Replay, Compression & Reconsolidation (`dynamics.py`):** Built ACT-R [`TemporalIndex`](../../marrow/memory/dynamics.py) (`2.06x` spacing effect at `t=160`: distributed `0.6803` vs massed `0.3304`), continuous softmax [`AssociativeHopfield`](../../marrow/memory/dynamics.py) (`19/20` top-1 50%-masked pattern completion in `0.851 ms`), fan-penalized [`SpreadingGraph`](../../marrow/memory/dynamics.py), [`HybridRetriever`](../../marrow/memory/dynamics.py) (BM25 + Hopfield cosine + spread + ACT-R + confidence + contraction negation-parity guard), [`PrioritizedReplayBuffer`](../../marrow/memory/dynamics.py) (`0.4664` replay PE vs `0.1363` uniform), [`ConsolidationEngine`](../../marrow/memory/dynamics.py) (greedy MDL set-cover abstraction + concept clusters, **`1.5714x`** compression ratio), interference-weighted [`ForgettingPolicy`](../../marrow/memory/dynamics.py) (`500`-distractor `5,000`-tick needle top-1 in **`0.68 ms`**, milestone spared), and labile [`ReconsolidationEngine`](../../marrow/memory/dynamics.py) (refuses silent drift when locked; audited Beta updates during lability or high prediction error `>= 0.75`).
  - **False Memory, Confidence, Repair & Identity (`integrity.py`, `cortex.py`, `kernel.py`):** Built canonical [`payload_digest`](../../marrow/memory/integrity.py) covering content, provenance, protection flags & vector; [`FalseMemoryDetector`](../../marrow/memory/integrity.py) blocking tamper, missing checksums, temporal paradox, contradiction, and DRM stopword/rank-1 lures; [`MemoryConfidenceModel`](../../marrow/memory/integrity.py) (`1/sqrt(cnt)` anti-collusion `0.6963` vs `0.7500`, `0.0827` Brier); [`MemoryRepairEngine`](../../marrow/memory/integrity.py) (backup restore, quarantine, orphan-edge strip, dedupe, SQLite FTS5 rebuild); and [`IdentityConsistencyEngine`](../../marrow/memory/integrity.py) (chained commitments + clause-scoped negation/antonym checks). Wired [`MemoryCortex`](../../marrow/memory/cortex.py) atomically into [`RuntimeKernel`](../../marrow/runtime/kernel.py) (`remember_episode_mem`, `retrieve_mem`, `consolidate_mem`, `repair_mem`, `perceive_multimodal`, corrupt `memory_state` quarantine on boot). Verification: `tests/test_memory_phase5.py` + `test_memory.py` + `test_conformance.py` (`61/61 OK`), full `marrow/tests` (`659/659 OK`), `test_organism.py` (`23/23 OK`), `regression/run_regression.py` (`39/39 OK`). Remaining boundaries: pure-stdlib tokenization lacks open-world neural paraphrase embeddings without external models, Hopfield flat capacity scales linearly with $D$, and bare-metal NVRAM bit-rot lies below POSIX atomic writes.
- 2026-12-16 (Phase 6 — Learning Saturation) — Researched, specified, implemented, benchmarked, and independently audited (`VERDICT: PASS` after resolving 21 first-pass + 3 second-pass adversarial findings) all 17 Phase 6 learning paradigms across [`marrow/learning/`](../../marrow/learning/cortex.py) ([`PHASE6_LEARNING_RESEARCH.md`](../research/phase_06_learning.md), `contracts/learning/*.md`, `tests/test_learning.py`):
  - **Parametric, Unsupervised, SSL, Multitask/Transfer & Meta (`parametric.py`):** Built gradient-clipped [`OnlineLinearLearner`](../../marrow/learning/parametric.py) & 2-layer tanh [`MLPNetwork`](../../marrow/learning/parametric.py) (with $1/D$ normalized multi-output regression finite-difference parity and deep-validated EWC Fisher diagonals; XOR **`1.00` accuracy**, `loss = 0.0081` vs linear `0.50`), deterministic [`StreamingKMeans`](../../marrow/learning/parametric.py) (`100%` 3-mode purity), InfoNCE [`ContrastivePredictiveLearner`](../../marrow/learning/parametric.py) (`1.7708 -> 0.3568` loss, `1.00` linear-probe accuracy), [`SharedTrunkMultitaskLearner`](../../marrow/learning/parametric.py), and first-order [`ReptileMetaLearner`](../../marrow/learning/parametric.py) (`0.2912` 6-shot loss vs `0.3252` scratch in `23.4 ms`).
  - **Control, Imitation, Curriculum, Few/Zero-Shot, Causal & Active (`interactive.py`):** Built [`TemporalDifferenceLearner`](../../marrow/learning/interactive.py) and [`ActorCriticLearner`](../../marrow/learning/interactive.py) (both achieving optimal `1.20` mean return on 2-step credit assignment with exact `_rng_draws` persistence), [`DAggerImitationLearner`](../../marrow/learning/interactive.py) (`1.00` under covariate shift vs passive BC), [`MasteryCurriculumScheduler`](../../marrow/learning/interactive.py), 3-shot [`PrototypicalFewShotLearner`](../../marrow/learning/interactive.py) (`1.00`), unseen-class [`AttributeZeroShotLearner`](../../marrow/learning/interactive.py) (`1.00`), [`InterventionalCausalLearner`](../../marrow/learning/interactive.py) (`1.00` interventional accuracy vs `0.00` confounded observational, `confounding_gap = 2.2304`), and margin/entropy/QBC [`ActiveQuerySelector`](../../marrow/learning/interactive.py).
  - **Continual Consolidation, Self-Improvement & Kernel 2PC (`continual.py`, `cortex.py`, `kernel.py`):** Built EWC Fisher + seeded reservoir replay [`ContinualLearner`](../../marrow/learning/continual.py) retaining **`1.00` Task A / `1.00` Task B** (`0.00` forgetting vs naive SGD `0.25`), held-out validation-gated [`SelfImprovingLearner`](../../marrow/learning/continual.py) with strict rollback, and closed-loop [`LearningCortex`](../../marrow/learning/cortex.py) wired atomically into [`RuntimeKernel`](../../marrow/runtime/kernel.py) (`learn_step_tx`, `self_improve_learner_tx`, JSON `null`/corrupt `learning_state` boot quarantine). Remaining boundaries: pure-Python loops target low/mid-dimensional latent manifolds ($D \le 64$), EWC uses diagonal Fisher approximations rather than dense K-FAC Hessians, and `SelfImprovingLearner` searches candidate parameters over existing model templates rather than synthesizing unconstrained neural DSLs.
- 2026-12-16 (Phase 6.5 — Architectural Unification, Dead-Code Pruning & Repo Consolidation) — Converged the repository around one canonical cognitive loop and clean single-source-of-truth hierarchy:
  - **Canonical Closed-Loop Organism ([`UnifiedOrganism`](../../marrow/unified_organism.py), `--unified-cortex`):** Wired `PerceptualCortex` (Phase 3) -> `RepresentationCortex` (Phase 4) -> `MemoryCortex` (Phase 5 confidence- & false-memory-screened hazard vetoes + CLS sleep) -> `LearningCortex` (Phase 6 contrastive/TD/A2C/causal + EWC/replay) inside atomic Phase 1 `RuntimeKernel` 2PC state checkpoints, supporting `EmbodimentEnv`, `CausalLabEnv`, `CatalystLabEnv`, `CodeArenaEnv`, `SocialArenaEnv`, and `ScienceWorldConsequentialEnv` (`marrow/main.py`).
  - **End-to-End Closed-Loop & Ablation Proof ([`test_unified_organism_e2e.py`](../../marrow/tests/test_unified_organism_e2e.py)):** Verified multimodal `step()` + `run_episode()` cold-restart persistence, cross-subsystem hazard memory ablation (`use_memory=True` vetoes hazards after restart vs `use_memory=False`), `use_learning=True` vs `False` reward lift, strict `_unified_work` 2PC rollback isolation on injected crash, and `--unified-cortex` CLI execution.
  - **Dead-Code Removal & Documentation Hierarchy:** Pruned obsolete prototypes (`organism.py`, `test_organism.py`, `soak.py`, `marrow/research/drrn/*`, `marrow/IMPLEMENTATION_PHASES.md`) and consolidated all docs cleanly under `docs/{architecture,decisions,progress,research,validation}/` + `docs/CAPABILITIES.md` + `docs/STATE.md`, reconciling `marrow/self/capabilities.py` and removing stale `90-minute soak` overclaims.
- 2026-12-18 (Full Organism Convergence & Runtime Kernel Slimming) — Eliminated competing runtime/planner divergence and integrated all cognitive layers into one continuous adaptive system:
  - **Converged Single Organism Loop ([`marrow/unified_organism.py`](../../marrow/unified_organism.py), [`marrow/main.py`](../../marrow/main.py)):** Unified `--unified` and `--unified-cortex` CLI execution paths onto [`UnifiedOrganism`](../../marrow/unified_organism.py), fusing `PerceptualCortex`, `RepresentationCortex`, `ContrastiveTextGrounder`, `MemoryCortex`, `UnifiedWorldModel` + `CausalModel` + `UnifiedActiveInferencePlanner` + `BOCPDTrustEngine` + `SkillInducer`, and `LearningCortex` with episode-boundary 2PC checkpointing (`commit=False` fast stepping inside `ActionExecutor` scopes). Measured improvements: `EmbodimentEnv` (`8` episodes, `--seed 7`) rose from `0/8` (`23.9s/5ep`, `q_mem=35`) to **`7/8 solved` (`mean_score=87.85`, `0` destroyed, `0` quarantined, `1` induced skill, `2.16s/5ep` = `11x` faster)**; `runtime_convergence_study` (`replications=4, episodes=5`) lifted `catalyst_lab` `0.10 -> 0.55` (`0.00` destroyed) and `causal_lab` `0.30 -> 0.55` (`0.00` destroyed).
  - **Memory Integrity & Planner Fixes:** Fixed chronological temporal progression inside [`FalseMemoryDetector`](../../marrow/memory/integrity.py) (preventing false contradictions across evolving episodic ticks and consolidated `abstraction` topic clusters -> `q_mem=0`), prevented premature 1-episode MDL overfitting inside episodes, calibrated `UnifiedActiveInferencePlanner` cold-start sampling + deterministic string tie-sorting (`_ReverseActionOrderEnv` invariant), and removed random `uuid4` calls outside `core/rng.py` in favor of monotonic SQLite-backed IDs (`ActionExecutor.next_scope_id` / `next_action_id`).
  - **Runtime Kernel Separation ([`marrow/runtime/kernel.py`](../../marrow/runtime/kernel.py), [`marrow/epistemic/constitution.py`](../../marrow/epistemic/constitution.py)):** Extracted 1,632 lines of standalone Tier-0/1 statistical calibration and epistemic regression methods into `EpistemicConstitutionMixin`, shrinking `kernel.py` (`2,489 -> ~858` lines) while preserving full regression compatibility.
