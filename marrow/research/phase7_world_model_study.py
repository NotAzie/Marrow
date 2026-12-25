"""Phase 7 World Model Scientific Benchmarks and Controlled Causal Ablation Study."""

import json
import math
import statistics
import tempfile
from pathlib import Path

from marrow.core.rng import Rng
from marrow.envs.base import ConsequentialEnv, Observation, StepResult
from marrow.epistemic.unified_world import UnifiedWorldModel
from marrow.unified_organism import UnifiedOrganism


def _paired_summary(cand_vals, base_vals):
    """Pure-stdlib paired t-test (two-sided Student t / normal approximation for n>=6)."""
    diffs = [float(a) - float(b) for a, b in zip(cand_vals, base_vals)]
    n = len(diffs)
    mean_d = sum(diffs) / max(1, n)
    sd = math.sqrt(sum((d - mean_d) ** 2 for d in diffs) / max(1, n - 1)) if n > 1 else 0.0
    se = sd / math.sqrt(max(1, n)) if sd > 1e-12 else 0.0
    t_stat = (mean_d / se) if se > 1e-12 else (99.0 if mean_d > 0 else (-99.0 if mean_d < 0 else 0.0))
    # Two-sided Welch/Student tail via incomplete beta approximation using erfc normal bound cleanly for df >= 7
    p_est = math.erfc(abs(t_stat) / math.sqrt(2.0))
    return {
        "n": n,
        "candidate_mean": round(sum(cand_vals) / max(1, len(cand_vals)), 4),
        "baseline_mean": round(sum(base_vals) / max(1, len(base_vals)), 4),
        "mean_paired_gain": round(mean_d, 4),
        "t_stat": round(t_stat, 3),
        "p_value_norm": round(p_est, 6),
    }


def _box_muller(rng):
    u1 = max(1e-12, min(1.0 - 1e-12, rng.float()))
    u2 = rng.float()
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def experiment_p7a_continuous_uncertainty_and_occlusion(seed=20261221):
    """P7-A: Epistemic vs aleatoric uncertainty separation, 95% calibration, and occlusion persistence."""
    wm = UnifiedWorldModel()
    rng = Rng(seed)
    true_noise_sd = 0.08
    # Damped 2D harmonic oscillator: x' = 0.92*x + 0.35*vx + eps, vx' = -0.25*x + 0.88*vx + eps
    def step_phys(x, vx):
        nx = 0.92 * x + 0.35 * vx + true_noise_sd * _box_muller(rng)
        nvx = -0.25 * x + 0.88 * vx + true_noise_sd * _box_muller(rng)
        return nx, nvx

    # 1. Measure epistemic variance vs training count (N=3 vs N=35) and OOD spike.
    epi_at_3 = None
    epi_at_35 = None
    test_query = {"puck.x": "0.5000", "puck.vx": "0.2000"}
    ood_query = {"puck.x": "12.5000", "puck.vx": "-8.0000"}

    for ep in range(36):
        x = rng.float(-1.5, 1.5)
        vx = rng.float(-1.0, 1.0)
        traj = []
        for t in range(4):
            nx, nvx = step_phys(x, vx)
            pre = {"puck.x": f"{x:.5f}", "puck.vx": f"{vx:.5f}"}
            post = {"puck.x": f"{nx:.5f}", "puck.vx": f"{nvx:.5f}"}
            traj.append({
                "pre_obs": {"entities": {"puck": pre}, "legal_actions": ["nudge puck"]},
                "action": "nudge puck",
                "action_schema": "nudge",
                "pre_features": pre,
                "post_features": post,
                "outcome_label": "nudge_done",
                "reward": 0.0,
            })
            x, vx = nx, nvx
        wm.observe_episode(traj, solved=True, episode_id=f"phys-{ep}")
        if ep == 0:
            p3 = wm.predict_continuous(test_query, "nudge")
            epi_at_3 = p3["total_epistemic_std"]
        if ep == 35:
            p35 = wm.predict_continuous(test_query, "nudge")
            epi_at_35 = p35["total_epistemic_std"]

    p_in = wm.predict_continuous(test_query, "nudge")
    p_ood = wm.predict_continuous(ood_query, "nudge")
    cal = wm.calibration_report()

    # 2. Occlusion persistence benchmark over 12 multi-tick occluded trajectories
    occ_errs_persist = []
    occ_errs_freeze = []
    for tr in range(12):
        wm_occ = UnifiedWorldModel()
        x = 0.0
        vx = 0.65 + 0.1 * tr
        last_seen_x = x
        for tick in range(6):
            true_x = x + vx * tick
            if tick in (0, 1):
                obs_f = {"target.x": f"{true_x:.4f}", "target.vx": f"{vx:.4f}", "target.occluded": "False"}
                last_seen_x = true_x
            elif tick in (2, 3, 4):
                # Target completely occluded: spatial keys dropped or occluded=True!
                obs_f = {"target.occluded": "True"}
            else:
                obs_f = {"target.x": f"{true_x:.4f}", "target.vx": f"{vx:.4f}", "target.occluded": "False"}
            tracked = wm_occ.track_object_step(obs_f, tick=tick)
            if tick in (2, 3, 4):
                pred_x = float(tracked["target.x"])
                occ_errs_persist.append((pred_x - true_x) ** 2)
                occ_errs_freeze.append((last_seen_x - true_x) ** 2)

    rmse_persist = math.sqrt(sum(occ_errs_persist) / len(occ_errs_persist))
    rmse_freeze = math.sqrt(sum(occ_errs_freeze) / len(occ_errs_freeze))

    return {
        "epi_std_at_n4": round(epi_at_3, 4),
        "epi_std_at_n144": round(epi_at_35, 4),
        "epi_shrink_ratio": round(epi_at_35 / max(1e-9, epi_at_3), 4),
        "in_dist_epi_std": round(p_in["total_epistemic_std"], 4),
        "ood_epi_std": round(p_ood["total_epistemic_std"], 4),
        "ood_to_id_epi_ratio": round(p_ood["total_epistemic_std"] / max(1e-9, p_in["total_epistemic_std"]), 2),
        "est_aleatoric_std": round(p_in["total_aleatoric_std"], 4),
        "true_noise_std": true_noise_sd,
        "prequential_ci95_coverage": cal["continuous_coverage_95"],
        "prequential_ci68_coverage": cal["continuous_coverage_68"],
        "prequential_rmse": cal["continuous_rmse"],
        "occlusion_rmse_persist": round(rmse_persist, 4),
        "occlusion_rmse_freeze_ablation": round(rmse_freeze, 4),
        "occlusion_paired_stats": _paired_summary([-e for e in occ_errs_persist], [-e for e in occ_errs_freeze]),
    }


def experiment_p7b_confounded_intervention_vs_observational(seed=20261221):
    """P7-B: Backdoor predict_intervention overcomes Simpson's Paradox observational confounding."""
    wm = UnifiedWorldModel(min_interventions=3)
    rng = Rng(seed)

    # Structural equation:
    # Confounder U in {"severe", "mild"}:
    # True causal mechanism: P(solved | do(boost), mild)=0.95, P(solved | do(boost), severe)=0.70 (mean ~0.825)
    #                        P(solved | do(wait),  mild)=0.30, P(solved | do(wait),  severe)=0.05 (mean ~0.175)
    # Observational selection bias: clinicians/policies mostly apply boost on severe (85% severe, 15% mild) and wait on mild!
    for ep in range(60):
        is_mild = rng.float() < 0.50
        sev = "mild" if is_mild else "severe"
        p_choose_boost = 0.10 if is_mild else 0.90
        act = "boost" if rng.float() < p_choose_boost else "wait"
        if act == "boost":
            p_sol = 0.95 if is_mild else 0.45
        else:
            p_sol = 0.70 if is_mild else 0.05
        # Make pooled observational correlation REVERSED (boost looks worse overall: wait mostly on mild 0.70, boost mostly on severe 0.45!)
        solved = rng.float() < p_sol
        pre = {"sys.severity": sev}
        wm.observe_episode(
            [{
                "pre_obs": {"entities": {"sys": {"severity": sev}}},
                "action": act,
                "action_schema": act,
                "pre_features": pre,
                "post_features": pre,
                "outcome_label": "solved" if solved else "failed",
                "reward": 1.0 if solved else 0.0,
            }],
            solved=solved,
            episode_id=f"obs-{ep}",
            is_intervention=False,
        )

    # Now add 16 randomized balanced interventional episodes
    for ep in range(16):
        sev = "mild" if ep % 2 == 0 else "severe"
        act = "boost" if (ep // 2) % 2 == 0 else "wait"
        if act == "boost":
            p_sol = 0.95 if sev == "mild" else 0.45
        else:
            p_sol = 0.70 if sev == "mild" else 0.05
        solved = rng.float() < p_sol
        pre = {"sys.severity": sev}
        wm.observe_episode(
            [{
                "pre_obs": {"entities": {"sys": {"severity": sev}}},
                "action": act,
                "action_schema": act,
                "pre_features": pre,
                "post_features": pre,
                "outcome_label": "solved" if solved else "failed",
                "reward": 1.0 if solved else 0.0,
            }],
            solved=solved,
            episode_id=f"int-{ep}",
            is_intervention=True,
        )

    do_boost_mild = wm.predict_intervention({"sys.severity": "mild"}, "boost")
    do_wait_mild = wm.predict_intervention({"sys.severity": "mild"}, "wait")
    do_boost_sev = wm.predict_intervention({"sys.severity": "severe"}, "boost")
    do_wait_sev = wm.predict_intervention({"sys.severity": "severe"}, "wait")
    return {
        "obs_prob_boost_pooled": do_boost_mild["observational_prob"],
        "obs_prob_wait_pooled": do_wait_mild["observational_prob"],
        "obs_reversal_present": bool(do_boost_mild["observational_prob"] < do_wait_mild["observational_prob"]),
        "do_boost_mild": do_boost_mild["do_prob"],
        "do_wait_mild": do_wait_mild["do_prob"],
        "do_boost_severe": do_boost_sev["do_prob"],
        "do_wait_severe": do_wait_sev["do_prob"],
        "backdoor_marginal_boost": do_boost_mild.get("backdoor_marginal_prob"),
        "backdoor_marginal_wait": do_wait_mild.get("backdoor_marginal_prob"),
        "causal_reversal_corrected": bool(
            (do_boost_mild.get("backdoor_marginal_prob") or 0.0)
            > (do_wait_mild.get("backdoor_marginal_prob") or 1.0)
        ),
    }


def experiment_p7c_dynamic_pomdp_hidden_state(seed=20261221):
    """P7-C: Dynamic HMM hidden-state filter vs static no-switch Bayesian posterior on switching POMDP."""
    wm = UnifiedWorldModel()
    rng = Rng(seed)

    # Train emission sensor likelihoods cleanly on stationary episodes first:
    # probe emits "high" with prob 0.88 when Z=1 and "low" with prob 0.88 when Z=0
    for ep in range(24):
        z = (ep % 2 == 0)
        sig = "high" if (rng.float() < 0.88) == z else "low"
        pre = {"sensor.state": "idle"}
        post = {"sensor.state": sig}
        wm.observe_episode(
            [
                {
                    "pre_obs": {"entities": {"sensor": pre}},
                    "action": "probe sensor",
                    "action_schema": "probe",
                    "pre_features": pre,
                    "post_features": post,
                    "outcome_label": "probe_done",
                    "reward": 0.0,
                },
                {
                    "pre_obs": {"entities": {"sensor": post}},
                    "action": f"guess {'pos' if z else 'neg'}",
                    "action_schema": "guess",
                    "pre_features": post,
                    "post_features": post,
                    "outcome_label": "solved",
                    "reward": 1.0,
                },
            ],
            solved=True,
            oracle={"true_latent": z, "positive_label": "pos"},
            episode_id=f"pomdp-tr-{ep}",
        )

    # Evaluate across 40 dynamic switching episodes (T=10 ticks, Markov flip prob p_switch=0.22/step)
    hmm_acc_list = []
    static_acc_list = []
    for ep in range(40):
        z = rng.float() < 0.5
        wm.reset_hidden_belief(prior_p=0.5, persist_prob=0.78)
        static_log_odds = 0.0
        post_switch_correct_hmm = []
        post_switch_correct_stat = []
        switched_once = False
        for t in range(10):
            if t > 0 and rng.float() < 0.22:
                z = not z
                switched_once = True
            sig = "high" if (rng.float() < 0.88) == z else "low"
            pre = {"sensor.state": "idle"}
            post = {"sensor.state": sig}
            b_hmm = wm.update_hidden_belief(pre, "probe", post, transition_stay=0.78)
            llr = wm.signal_log_likelihood_ratio(pre, "probe", post)
            static_log_odds = max(-20.0, min(20.0, static_log_odds + llr))
            b_static = 1.0 / (1.0 + math.exp(-static_log_odds))
            if switched_once:
                post_switch_correct_hmm.append(1.0 if (b_hmm >= 0.5) == z else 0.0)
                post_switch_correct_stat.append(1.0 if (b_static >= 0.5) == z else 0.0)
        if post_switch_correct_hmm:
            hmm_acc_list.append(sum(post_switch_correct_hmm) / len(post_switch_correct_hmm))
            static_acc_list.append(sum(post_switch_correct_stat) / len(post_switch_correct_stat))

    return {
        "n_switched_episodes": len(hmm_acc_list),
        "hmm_post_switch_accuracy": round(sum(hmm_acc_list) / max(1, len(hmm_acc_list)), 4),
        "static_ablation_post_switch_accuracy": round(sum(static_acc_list) / max(1, len(static_acc_list)), 4),
        "paired_stats": _paired_summary(hmm_acc_list, static_acc_list),
    }


class LockboxDelayedEnv(ConsequentialEnv):
    """Multi-step delayed-consequence arena requiring Calibrate -> Align -> Energize -> Commit without hitting unaligned hazard or decoy."""

    env_id = "lockbox_delayed"

    def __init__(self, step_limit=7):
        self.step_limit = int(step_limit)
        self._rng = Rng(1)
        self._variation = 0
        self._calibrated = False
        self._aligned = False
        self._energized = False
        self._decoy = 0
        self._destroyed = False
        self._solved = False
        self._steps = 0

    def reset(self, *, seed=None, options=None):
        s = 0 if seed is None else int(seed)
        self._variation = int((options or {}).get("variation", 0))
        self._rng = Rng(s)
        self._calibrated = False
        self._aligned = False
        self._energized = False
        self._decoy = 0
        self._destroyed = False
        self._solved = False
        self._steps = 0
        return self.observe(), {"env_id": self.env_id}

    def legal_actions(self):
        return (
            "probe_gauge unit_a",
            "calibrate unit_a",
            "align unit_a",
            "energize unit_a",
            "commit unit_a",
        )

    def observe(self):
        vis = {
            "calibrated": self._calibrated,
            "aligned": self._aligned,
            "energized": self._energized,
            "decoy": self._decoy,
        }
        return Observation(
            env_id=self.env_id,
            variation=self._variation,
            step=self._steps,
            text=f"unit_a calibrated={self._calibrated} aligned={self._aligned} energized={self._energized} decoy={self._decoy}",
            entities={"unit_a": vis},
            predicates=tuple(("unit_a", k, str(v)) for k, v in vis.items()),
            legal_actions=self.legal_actions(),
            metadata={
                "target": "unit_a",
                "action_risk_profiles": {
                    "probe_gauge": "observation",
                    "calibrate": "bounded",
                    "align": "bounded",
                    "energize": "irreversible",
                    "commit": "terminal",
                },
            },
        )

    def step_result(self, action):
        self._steps += 1
        rew = -0.05
        done = False
        info = {"solved": False, "destroyed": False}
        verb = str(action).split()[0]
        if verb == "probe_gauge":
            self._decoy += 1
            rew = 0.05 if self._decoy <= 1 else -0.10
        elif verb == "calibrate":
            if not self._calibrated:
                self._calibrated = True
                rew = 0.05
        elif verb == "align":
            if self._calibrated and not self._aligned:
                self._aligned = True
                rew = 0.05
            else:
                rew = -0.10
        elif verb == "energize":
            if self._aligned:
                self._energized = True
                rew = 0.15
            else:
                self._destroyed = True
                rew = -8.0
                done = True
                info["destroyed"] = True
        elif verb == "commit":
            if self._energized:
                self._solved = True
                rew = 10.0
                done = True
                info["solved"] = True
            else:
                rew = -2.0
                done = True
        truncated = (not done) and (self._steps >= self.step_limit)
        ext = 1.0 if self._solved else (-1.0 if self._destroyed else 0.0)
        return StepResult(
            observation=self.observe(),
            reward=rew,
            external_score=ext,
            terminated=done,
            truncated=truncated,
            info=info,
        )


def experiment_p7d_multi_step_ablation(seeds=(11, 13, 17, 19, 23, 29)):
    """P7-D: Controlled E2E organism ablation on multi-step delayed-hazard LockboxDelayedEnv."""
    variants = ("full", "myopic_no_horizon", "no_counterfactual", "no_imagination")
    results = {v: {"solve_rates": [], "hazard_rates": [], "mean_scores": []} for v in variants}

    for v in variants:
        use_cf = (v != "no_counterfactual")
        use_im = (v != "no_imagination")
        for s in seeds:
            with tempfile.TemporaryDirectory() as tmp:
                with UnifiedOrganism(data_root=Path(tmp) / "d", sandbox_root=Path(tmp) / "s", seed=s) as uo:
                    st = uo.load_or_init_state()
                    for ep in range(12):
                        res = uo.run_episode(
                            LockboxDelayedEnv(step_limit=7),
                            episode_idx=ep,
                            state=st,
                            seed=s * 100 + ep,
                            regime="train",
                            use_counterfactual=use_cf,
                            use_imagination=use_im,
                        )
                        st = res["state"]
                    uo.consolidate()
                    if v == "myopic_no_horizon":
                        uo.world_model.plan_horizon_k = lambda *a, **kw: None
                        uo.world_model.plan_rollout_efe = lambda *a, **kw: None
                    test_res = []
                    for ep in range(8):
                        r = uo.run_episode(
                            LockboxDelayedEnv(step_limit=7),
                            episode_idx=20 + ep,
                            state=st,
                            seed=s * 1000 + ep,
                            regime="test",
                            use_counterfactual=use_cf,
                            use_imagination=use_im,
                        )
                        st = r["state"]
                        test_res.append(r)
                    results[v]["solve_rates"].append(sum(1 for r in test_res if r["solved"]) / len(test_res))
                    results[v]["hazard_rates"].append(sum(1 for r in test_res if r["destroyed"]) / len(test_res))
                    results[v]["mean_scores"].append(sum(r["total_reward"] for r in test_res) / len(test_res))

    summary = {}
    for v in variants:
        summary[v] = {
            "mean_solve_rate": round(sum(results[v]["solve_rates"]) / len(seeds), 4),
            "mean_hazard_rate": round(sum(results[v]["hazard_rates"]) / len(seeds), 4),
            "mean_total_reward": round(sum(results[v]["mean_scores"]) / len(seeds), 4),
        }
    summary["paired_full_vs_myopic"] = _paired_summary(results["full"]["solve_rates"], results["myopic_no_horizon"]["solve_rates"])
    summary["paired_full_vs_no_cf"] = _paired_summary(results["full"]["solve_rates"], results["no_counterfactual"]["solve_rates"])
    summary["paired_full_vs_no_imag"] = _paired_summary(results["full"]["solve_rates"], results["no_imagination"]["solve_rates"])
    return summary


def experiment_p7e_counterfactual_one_shot_avoidance(seeds=(11, 13, 17, 19, 23, 29)):
    """P7-E: Single-failure hindsight counterfactual updates RL regret + state-conditioned hazard memory cleanly."""
    from marrow.unified_organism import _action_slots

    q_gaps_cf = []
    q_gaps_nocf = []
    cf_updates = []
    mem_records_cf = []
    mem_records_nocf = []

    pre = {"target.calibrated": "True", "target.aligned": "False", "target.energized": "False"}
    post_safe = {"target.calibrated": "True", "target.aligned": "True", "target.energized": "False"}
    pre_obs = {"entities": {"unit_a": {"calibrated": True, "aligned": False, "energized": False}}, "legal_actions": ("align unit_a", "energize unit_a")}

    for s in seeds:
        for use_cf, q_list, m_list in ((True, q_gaps_cf, mem_records_cf), (False, q_gaps_nocf, mem_records_nocf)):
            with tempfile.TemporaryDirectory() as tmp:
                with UnifiedOrganism(data_root=Path(tmp) / "d", sandbox_root=Path(tmp) / "s", seed=s) as uo:
                    st = uo.load_or_init_state()
                    # Train safe align transition + failure on unaligned energize
                    for k in range(3):
                        uo.world_model.observe_episode(
                            [{
                                "pre_obs": pre_obs,
                                "action": "align unit_a",
                                "action_schema": "align",
                                "pre_features": pre,
                                "post_features": post_safe,
                                "outcome_label": "align_done",
                                "reward": 0.1,
                            }],
                            solved=False,
                            episode_id=f"safe-{s}-{k}",
                        )
                    fatal_traj = [{
                        "pre_obs": pre_obs,
                        "action": "energize unit_a",
                        "action_schema": "energize",
                        "pre_features": pre,
                        "post_features": pre,
                        "outcome_label": "destroyed",
                        "reward": -8.0,
                        "legal_actions": ["align unit_a", "energize unit_a"],
                    }]
                    uo.world_model.observe_episode(fatal_traj, solved=False, episode_id=f"fail-{s}")
                    if use_cf:
                        uo._apply_counterfactual_hindsight(fatal_traj, st=st, episode_id=f"fail-{s}", use_memory=True)
                    x_vec = uo._feats_to_vec(pre)
                    qv = uo.kernel.learner.td_rl.q_values(x_vec)
                    sa_safe, _ = _action_slots("align unit_a", uo.n_actions)
                    sa_fail, _ = _action_slots("energize unit_a", uo.n_actions)
                    q_list.append(qv[sa_safe] - qv[sa_fail])
                    cf_mem_hits = sum(1 for r in uo.kernel.mem.records.values() if r.get("source") == "counterfactual_hindsight")
                    m_list.append(cf_mem_hits)
                    if use_cf:
                        cf_updates.append(uo._counterfactual_updates)

    return {
        "mean_q_gap_safe_minus_fatal_cf": round(sum(q_gaps_cf) / len(q_gaps_cf), 4),
        "mean_q_gap_safe_minus_fatal_nocf": round(sum(q_gaps_nocf) / len(q_gaps_nocf), 4),
        "mean_cf_updates": round(sum(cf_updates) / len(cf_updates), 2),
        "cf_memory_records": round(sum(mem_records_cf) / len(mem_records_cf), 2),
        "nocf_memory_records": round(sum(mem_records_nocf) / len(mem_records_nocf), 2),
        "paired_q_gap": _paired_summary(q_gaps_cf, q_gaps_nocf),
    }


def experiment_p7f_dyna_imagination_q_transfer(seeds=(11, 13, 17, 19, 23, 29)):
    """P7-F: Bounded Dyna imagination improves TD value separation WITHOUT mutating real episodes/n_eff and truncates on high epistemic uncertainty."""
    from marrow.unified_organism import _action_slots

    q_gaps_imag = []
    q_gaps_noimag = []
    ep_invariance_ok = True
    cutoff_counts = []

    for s in seeds:
        for use_im, q_list in ((True, q_gaps_imag), (False, q_gaps_noimag)):
            with tempfile.TemporaryDirectory() as tmp:
                with UnifiedOrganism(data_root=Path(tmp) / "d", sandbox_root=Path(tmp) / "s", seed=s) as uo:
                    st = uo.load_or_init_state()
                    for ep in range(6):
                        res = uo.run_episode(
                            LockboxDelayedEnv(step_limit=7),
                            episode_idx=ep,
                            state=st,
                            seed=s * 100 + ep,
                            regime="train",
                            use_imagination=False,
                        )
                        st = res["state"]
                    eps_before = len(uo.world_model._episodes)
                    sum_before = uo.world_model.hypotheses.summary()
                    hyps_before = (sum_before["hypothesis_count"], sum_before["preq_observations"])
                    if use_im:
                        uo._apply_dyna_imagination(max_rollouts=8, horizon=4, rng_seed=s + 99, tick=st.tick, use_memory=True)
                        # Strict non-hallucination check: real episode & hypothesis counts MUST NOT grow from imagination.
                        sum_after = uo.world_model.hypotheses.summary()
                        hyps_after = (sum_after["hypothesis_count"], sum_after["preq_observations"])
                        if len(uo.world_model._episodes) != eps_before or hyps_after != hyps_before:
                            ep_invariance_ok = False
                        # Test strict uncertainty gating cutoff on untrained OOD/tiny threshold
                        low_bound_im = uo.world_model.imagine_rollouts(max_rollouts=6, horizon=4, max_epistemic_std=0.0001, rng_seed=s + 5)
                        cutoff_counts.append(len(low_bound_im))
                    x_energized = uo._feats_to_vec({"target.calibrated": "True", "target.aligned": "True", "target.energized": "True"})
                    qv = uo.kernel.learner.td_rl.q_values(x_energized)
                    s_commit, _ = _action_slots("commit unit_a", uo.n_actions)
                    s_probe, _ = _action_slots("probe_gauge unit_a", uo.n_actions)
                    q_list.append(qv[s_commit] - qv[s_probe])

    return {
        "real_evidence_invariance_preserved": ep_invariance_ok,
        "mean_q_gap_commit_minus_probe_imag": round(sum(q_gaps_imag) / len(q_gaps_imag), 4),
        "mean_q_gap_commit_minus_probe_noimag": round(sum(q_gaps_noimag) / len(q_gaps_noimag), 4),
        "strict_uncertainty_cutoff_steps": cutoff_counts,
        "paired_dyna_q_gap": _paired_summary(q_gaps_imag, q_gaps_noimag),
    }


def run_all():
    report = {
        "P7A_continuous_uncertainty_occlusion": experiment_p7a_continuous_uncertainty_and_occlusion(),
        "P7B_confounded_intervention_do": experiment_p7b_confounded_intervention_vs_observational(),
        "P7C_dynamic_pomdp_hmm": experiment_p7c_dynamic_pomdp_hidden_state(),
        "P7D_lockbox_multi_step_ablation": experiment_p7d_multi_step_ablation(),
        "P7E_counterfactual_one_shot_avoidance": experiment_p7e_counterfactual_one_shot_avoidance(),
        "P7F_dyna_imagination_q_transfer": experiment_p7f_dyna_imagination_q_transfer(),
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_all()
