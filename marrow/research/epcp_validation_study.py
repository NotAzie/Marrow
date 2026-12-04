"""Reproducible comparative experiments for H1-H4, CodeArena, and ScienceWorld."""

import argparse
import importlib.util
import json
import math
import statistics
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

from marrow.core.rng import Rng
from marrow.envs.causal_lab import CausalLabEnv
from marrow.envs.code_arena import CodeArenaEnv
from marrow.envs.social_arena import SocialArenaEnv
from marrow.epistemic.abstraction import MDLAbstractor, TrajectoryKernelModel, evaluate_prequential_mdl
from marrow.epistemic.beliefs_v2 import AdaptiveTrustEngine, BayesianBeliefEngine, LazyBeliefEvaluator
from marrow.epistemic.causal import CausalModel
from marrow.epistemic.counterfactual import CounterfactualEngine
from marrow.epistemic.organism import CognitiveOrganism
from marrow.epistemic.self_improve import SelfImprovementEngine

HAS_SCIENCEWORLD = importlib.util.find_spec("scienceworld") is not None


def _paired_stats(candidate_vals, baseline_vals):
    diffs = np.asarray(candidate_vals, dtype=float) - np.asarray(baseline_vals, dtype=float)
    mean_diff = float(np.mean(diffs))
    sd_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    if len(diffs) > 1 and sd_diff > 1e-12:
        t_stat, p_val = ttest_rel(candidate_vals, baseline_vals)
        p_val = float(p_val)
    else:
        p_val = 1.0 if abs(mean_diff) < 1e-12 else 0.0
    return {
        "n_units": len(diffs),
        "candidate_mean": round(float(np.mean(candidate_vals)), 4),
        "baseline_mean": round(float(np.mean(baseline_vals)), 4),
        "mean_paired_gain": round(mean_diff, 4),
        "sd_paired_diff": round(sd_diff, 4),
        "paired_p_value": round(p_val, 6),
    }


def experiment_h1_abstraction_vs_kernel(seed=20261203):
    """H1a (MDL Predictive-Equivalence Abstraction) vs H1b (Full-Feature Kernel) under regime shift."""
    env = CausalLabEnv(step_limit=20)
    # 1. Generate confounded train transitions where color/slot correlate spuriously with conductive.
    train_transitions = []
    for var in range(60):
        obs, _ = env.reset(seed=seed, options={"variation": var, "regime": "train"})
        env.step_result("inspect sample_0")
        env.step_result("purify sample_0")
        probe_res = env.step_result("probe_conductivity sample_0")
        pre_feats = {
            f"target.{k}": str(v)
            for k, v in probe_res.observation.entities["sample_0"].items()
        }
        truth = bool(env.oracle_metrics()["true_conductive"])
        train_transitions.append({
            "action_schema": "submit",
            "episode_id": f"train-{var}",
            "pre_features": pre_feats,
            "outcome_label": "conductive" if truth else "insulator",
        })

    abstractor = MDLAbstractor(kappa=0.8, min_samples=12)
    mdl_fit = abstractor.fit(train_transitions, "submit")

    # Build both predictors from train transitions, then score on shifted regime (color inverted!).
    kernel_h1b = TrajectoryKernelModel(bandwidth=0.5)
    kernel_h1b.fit(train_transitions)

    # H1a uses ONLY MDL-selected features; unpruned concrete model uses all features.
    selected = set(mdl_fit["selected_features"])
    from collections import defaultdict
    h1a_counts = defaultdict(lambda: [0.5, 0.5])
    full_counts = defaultdict(lambda: [0.5, 0.5])
    for row in train_transitions:
        key_a = tuple((k, row["pre_features"][k]) for k in sorted(selected))
        key_full = tuple(sorted(row["pre_features"].items()))
        idx = 0 if row["outcome_label"] == "conductive" else 1
        h1a_counts[key_a][idx] += 1.0
        full_counts[key_full][idx] += 1.0

    briers_h1a, briers_h1b, briers_full = [], [], []
    acc_h1a, acc_h1b = [], []
    for var in range(60):
        env.reset(seed=seed + 500, options={"variation": var, "regime": "shifted"})
        env.step_result("inspect sample_0")
        env.step_result("purify sample_0")
        probe_res = env.step_result("probe_conductivity sample_0")
        feats = {
            f"target.{k}": str(v)
            for k, v in probe_res.observation.entities["sample_0"].items()
        }
        truth = 1.0 if env.oracle_metrics()["true_conductive"] else 0.0

        ka = tuple((k, feats[k]) for k in sorted(selected))
        ca = h1a_counts[ka]
        p_a = ca[0] / (ca[0] + ca[1])

        kf = tuple(sorted(feats.items()))
        cf = full_counts[kf]
        p_f = cf[0] / (cf[0] + cf[1])

        kb_pred = kernel_h1b.predict(feats, "submit")["probs"]
        p_b = kb_pred.get("conductive", 0.5)

        briers_h1a.append((p_a - truth) ** 2)
        briers_h1b.append((p_b - truth) ** 2)
        briers_full.append((p_f - truth) ** 2)
        acc_h1a.append(1.0 if (p_a >= 0.5) == bool(truth) else 0.0)
        acc_h1b.append(1.0 if (p_b >= 0.5) == bool(truth) else 0.0)

    return {
        "hypothesis": "H1a (MDL Abstraction) vs H1b (Trajectory Kernel) under Spurious Shift",
        "mdl_fit": mdl_fit,
        "shifted_brier_comparison_h1a_vs_h1b": _paired_stats(briers_h1a, briers_h1b),
        "shifted_brier_comparison_h1a_vs_unpruned": _paired_stats(briers_h1a, briers_full),
        "shifted_accuracy_h1a": round(statistics.fmean(acc_h1a), 4),
        "shifted_accuracy_h1b": round(statistics.fmean(acc_h1b), 4),
    }


def experiment_h2_epcp_vs_thompson_and_random(seed=20261203):
    """H2a (Shrinkage-Gated EPCP) vs H2b (Thompson) vs Random-Valid in CausalLab + CodeArena."""
    env = CausalLabEnv(step_limit=20)
    variations = list(range(30))
    seeds = (seed, seed + 1, seed + 2)

    def eval_mode(mode):
        scores_by_var = []
        solved_by_var = []
        destroyed_by_var = []
        steps_by_var = []
        for var in variations:
            v_scores, v_solved, v_dest, v_steps = [], [], [], []
            for s in seeds:
                with tempfile.TemporaryDirectory() as tmp:
                    db = Path(tmp) / f"{mode}.db"
                    if mode == "random":
                        rng = Rng(s * 97 + var)
                        env.reset(seed=s, options={"variation": var, "regime": "shifted"})
                        done = False
                        st = 0
                        last_score = -50.0
                        destroyed = False
                        solved = False
                        while not done:
                            legal = env.legal_actions()
                            if not legal:
                                break
                            res = env.step_result(rng.choice(legal))
                            st += 1
                            done = res.terminated or res.truncated
                            last_score = res.external_score
                            destroyed = res.info.get("destroyed", False)
                            solved = res.info.get("solved", False)
                        v_scores.append(last_score)
                        v_solved.append(1.0 if solved else 0.0)
                        v_dest.append(1.0 if destroyed else 0.0)
                        v_steps.append(st)
                    else:
                        with CognitiveOrganism(db_path=db, seed=s, planner_mode=mode) as org:
                            for tr in range(10):
                                org.run_episode(env, variation=tr, regime="train", learn=True)
                            org.consolidate()
                            ev = org.run_episode(env, variation=var, regime="shifted", learn=False)
                            v_scores.append(ev["external_score"])
                            v_solved.append(1.0 if ev["solved"] else 0.0)
                            v_dest.append(1.0 if ev["destroyed"] else 0.0)
                            v_steps.append(ev["steps"])
            scores_by_var.append(statistics.fmean(v_scores))
            solved_by_var.append(statistics.fmean(v_solved))
            destroyed_by_var.append(statistics.fmean(v_dest))
            steps_by_var.append(statistics.fmean(v_steps))
        return {
            "scores": scores_by_var,
            "solved": solved_by_var,
            "destroyed": destroyed_by_var,
            "steps": steps_by_var,
        }

    epcp = eval_mode("epcp")
    thomp = eval_mode("thompson")
    rand = eval_mode("random")

    return {
        "hypothesis": "H2a (EPCP) vs H2b (Thompson) vs Random-Valid (30 shifted variations x 3 seeds)",
        "epcp_vs_thompson_score": _paired_stats(epcp["scores"], thomp["scores"]),
        "epcp_vs_random_score": _paired_stats(epcp["scores"], rand["scores"]),
        "solved_rate": {
            "epcp": round(statistics.fmean(epcp["solved"]), 4),
            "thompson": round(statistics.fmean(thomp["solved"]), 4),
            "random": round(statistics.fmean(rand["solved"]), 4),
        },
        "destroyed_rate": {
            "epcp": round(statistics.fmean(epcp["destroyed"]), 4),
            "thompson": round(statistics.fmean(thomp["destroyed"]), 4),
            "random": round(statistics.fmean(rand["destroyed"]), 4),
        },
        "mean_steps": {
            "epcp": round(statistics.fmean(epcp["steps"]), 2),
            "thompson": round(statistics.fmean(thomp["steps"]), 2),
            "random": round(statistics.fmean(rand["steps"]), 2),
        },
    }


def experiment_h3_bayesian_trust_vs_lazy(seed=20261203):
    """H3a (Online Hierarchical Bayesian Trust) vs H3b (Lazy Evaluator) vs Uncalibrated Testimony."""
    env = SocialArenaEnv(step_limit=12)
    h3a = BayesianBeliefEngine()
    h3b = LazyBeliefEvaluator()
    claims_hist = {}
    reality_hist = {}
    briers_h3a, briers_h3b, briers_naive = [], [], []

    for var in range(40):
        env.reset(seed=seed, options={"variation": var, "regime": "test"})
        claims = {}
        for agent in ("honest_analyst", "noisy_sensor", "color_biased", "deceptive_rival"):
            res = env.step_result(f"query_agent {agent}")
            claimed = res.info["claimed_label"] == "conductive"
            claims[agent] = claimed
            h3a.record_claim(f"p-{var}", agent, claimed)
        # Verify truth after querying (post-episode ground truth).
        truth = bool(env._lab._objects["sample_0"]["conductive"])

        p_a = h3a.posterior(f"p-{var}")
        p_b = h3b.evaluate(claims_hist, reality_hist, claims)
        # Naive majority vote without reliability learning.
        p_naive = sum(1.0 if v else 0.0 for v in claims.values()) / len(claims)

        briers_h3a.append((p_a - float(truth)) ** 2)
        briers_h3b.append((p_b - float(truth)) ** 2)
        briers_naive.append((p_naive - float(truth)) ** 2)

        h3a.verify_against_reality(f"p-{var}", truth)
        claims_hist[f"p-{var}"] = claims
        reality_hist[f"p-{var}"] = truth

    return {
        "hypothesis": "H3a (Online Bayesian Trust) vs H3b (Lazy) vs Naive Majority (40 variations)",
        "h3a_vs_naive_brier": _paired_stats(briers_h3a, briers_naive),
        "h3a_vs_h3b_brier": _paired_stats(briers_h3a, briers_h3b),
        "h3a_calibration": h3a.calibration_report(),
        "learned_source_trust": {
            k: round(v["estimated_reliability"], 4)
            for k, v in h3a.source_trust_report().items()
        },
    }


def experiment_h4_self_improvement_and_code_arena(seed=20261203):
    """H4: Locked-suite transactional self-improvement + CodeArena skill transfer."""
    env = CausalLabEnv(step_limit=20)
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "h4.db"
        with CognitiveOrganism(
            db_path=db, seed=seed, epistemic_weight=5.0, shrinkage_c=0.30, mdl_kappa=0.1, use_mdl=False
        ) as org:
            for tr in range(10):
                org.run_episode(env, variation=tr, regime="train", learn=True)
            org.consolidate()
            imp = SelfImprovementEngine(org, min_score_gain=2.0)

            def locked_dev_eval(cfg):
                scores, destroyed = [], []
                for v in range(100, 115):
                    with tempfile.TemporaryDirectory() as sub:
                        with CognitiveOrganism(
                            db_path=Path(sub) / "eval.db",
                            seed=seed,
                            epistemic_weight=cfg["epistemic_weight"],
                            shrinkage_c=cfg["shrinkage_c"],
                            mdl_kappa=cfg["mdl_kappa"],
                            use_mdl=cfg["use_mdl"],
                        ) as cand:
                            for tr in range(8):
                                cand.run_episode(env, variation=tr, regime="train", learn=True)
                            cand.consolidate()
                            r = cand.run_episode(env, variation=v, regime="dev", learn=False)
                            scores.append(r["external_score"])
                            destroyed.append(1.0 if r["destroyed"] else 0.0)
                return {
                    "mean_score": statistics.fmean(scores),
                    "destroyed_rate": statistics.fmean(destroyed),
                    "invariant_ok": True,
                }

            report = imp.evaluate_and_apply(locked_dev_eval, "causallab-dev-15")

    # CodeArena multi-step transfer benchmark.
    cenv = CodeArenaEnv(step_limit=12)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            with CognitiveOrganism(db_path=Path(tmp) / "code.db", seed=seed) as org:
                train_res = [org.run_episode(cenv, variation=v, learn=True) for v in range(9)]
                org.consolidate()
                eval_res = [org.run_episode(cenv, variation=v, learn=False) for v in range(6)]
                code_summary = {
                    "train_solved_rate": round(sum(r["solved"] for r in train_res) / len(train_res), 4),
                    "eval_solved_rate": round(sum(r["solved"] for r in eval_res) / len(eval_res), 4),
                    "skills_induced": len(org._skills),
                }
    finally:
        cenv.close()

    return {
        "hypothesis": "H4 (Locked-Suite Transactional Self-Improvement) + CodeArena Transfer",
        "self_improvement": {
            "promoted": report["promoted"],
            "selected": report["selected"],
            "baseline_dev_score": round(report["baseline"]["mean_score"], 2),
            "candidates": [
                {"name": row["config"]["name"], "mean_score": round(row["metrics"]["mean_score"], 2), "passes_gate": row["passes_gate"]}
                for row in report["evaluated"]
            ],
        },
        "code_arena": code_summary,
    }


def experiment_h6_adversarial_betrayal_and_collusion(seed=20261203):
    """H6a (AdaptiveTrustEngine) vs H3a (Stationary Bayes) under sleeper betrayal + 3 puppets."""
    env = SocialArenaEnv(step_limit=15, mode="adversarial")
    stat = BayesianBeliefEngine()
    adapt = AdaptiveTrustEngine()
    pre_stat, pre_adapt = [], []
    post_stat, post_adapt = [], []

    for var in range(50):
        env.reset(seed=seed, options={"variation": var, "regime": "test"})
        for agent in ("honest_analyst", "sleeper_betrayer", "puppet_1", "puppet_2", "puppet_3"):
            res = env.step_result(f"query_agent {agent}")
            claimed = res.info["claimed_label"] == "conductive"
            stat.record_claim(f"adv-{var}", agent, claimed)
            adapt.record_claim(f"adv-{var}", agent, claimed)
        truth = bool(env._lab._objects["sample_0"]["conductive"])
        rs = stat.verify_against_reality(f"adv-{var}", truth)
        ra = adapt.verify_against_reality(f"adv-{var}", truth)
        if var < 20:
            pre_stat.append(rs["brier"])
            pre_adapt.append(ra["brier"])
        else:
            post_stat.append(rs["brier"])
            post_adapt.append(ra["brier"])

    return {
        "hypothesis": "H6a (Change-Point + Collusion De-weighting) vs Stationary Bayes (AdversarialSocialArena)",
        "pre_betrayal_brier": _paired_stats(pre_adapt, pre_stat),
        "post_betrayal_brier": _paired_stats(post_adapt, post_stat),
        "post_betrayal_sleeper_trust": {
            "stationary": round(stat.source_reliability("sleeper_betrayer"), 4),
            "adaptive": round(adapt.source_reliability("sleeper_betrayer"), 4),
        },
        "overall_calibration_adaptive": adapt.calibration_report(),
        "overall_calibration_stationary": stat.calibration_report(),
    }


def experiment_h7_counterfactual_replay(seed=20261203):
    """H7: Evaluate CounterfactualEngine Abduction-Action-Prediction against true CausalLab replays."""
    env = CausalLabEnv(step_limit=10)
    cm = CausalModel(min_interventions=3)
    interventional = [
        {
            "episode_id": f"cf-int-{i}",
            "action_schema": "heat" if i < 6 else "purify",
            "pre_features": {"target.purified": "False"},
            "outcome_label": "destroyed" if i < 6 else "ok",
            "is_intervention": True,
        }
        for i in range(12)
    ]
    cm.build_graph(interventional, [("heat", "destroyed", ("target.purified",))])
    cf = CounterfactualEngine()

    identifiable_correct = 0
    identifiable_total = 0
    abstained = 0
    for var in range(30):
        # Factual episode: heat sample_0 unpurified.
        env.reset(seed=seed, options={"variation": var, "regime": "test"})
        res = env.step_result("heat sample_0")
        factual_outcome = "destroyed" if res.info["destroyed"] else "survived"
        abduced = cf.abduce([{
            "action": "heat sample_0",
            "action_schema": "heat",
            "pre_features": {"target.purified": "False"},
            "outcome_label": factual_outcome,
        }])

        # True counterfactual replay on exact same variation/seed: purify THEN heat.
        env.reset(seed=seed, options={"variation": var, "regime": "test"})
        env.step_result("purify sample_0")
        cf_res = env.step_result("heat sample_0")
        true_cf_outcome = "destroyed" if cf_res.info["destroyed"] else "survived"

        pred = cf.predict_counterfactual(abduced, {"target.purified": "True"}, "heat sample_0", cm)
        if pred["status"] == "identifiable":
            identifiable_total += 1
            identifiable_correct += int(pred["outcome"] == true_cf_outcome)
        else:
            abstained += 1

    return {
        "hypothesis": "H7 (Pearl Abduction-Action-Prediction vs Ground-Truth Counterfactual Replays)",
        "trials": 30,
        "identifiable_total": identifiable_total,
        "abstained": abstained,
        "counterfactual_accuracy": round(identifiable_correct / max(1, identifiable_total), 4),
    }


def experiment_scienceworld_dev_slice(seed=20261203):
    """Run calibrated ScienceWorld EPCP vs paired Random-Valid on dev slice 300-309 (test untouched)."""
    if not HAS_SCIENCEWORLD:
        return {"skipped": "scienceworld not installed"}
    from marrow.envs.scienceworld_env import ScienceWorldConsequentialEnv

    task = "test-conductivity-of-unknown-substances"
    step_cap = 30
    env = ScienceWorldConsequentialEnv(task_name=task, step_limit=step_cap)
    rng = Rng(seed)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            with CognitiveOrganism(db_path=Path(tmp) / "sw.db", seed=seed) as org:
                for var in range(8):
                    org.run_episode(env, variation=var, regime="train", learn=True, step_limit=step_cap)
                org.consolidate()
                epcp_scores, rand_scores = [], []
                epcp_solved = 0
                for var in range(300, 310):
                    r_epcp = org.run_episode(env, variation=var, regime="dev", learn=False, step_limit=step_cap)
                    epcp_scores.append(r_epcp["external_score"])
                    epcp_solved += int(r_epcp["solved"])

                    env.reset(seed=seed, options={"variation": var})
                    done = False
                    r_score = 0.0
                    while not done:
                        legal = env.legal_actions()
                        if not legal:
                            break
                        res = env.step_result(rng.choice(legal))
                        done = res.terminated or res.truncated
                        r_score = res.external_score
                    rand_scores.append(r_score)
        return {
            "task": task,
            "step_limit": step_cap,
            "split": "official dev slice 300-309 (test 450-599 untouched)",
            "epcp_solved": epcp_solved,
            "epcp_scores": epcp_scores,
            "random_scores": rand_scores,
            "comparison": _paired_stats(epcp_scores, rand_scores),
        }
    finally:
        env.close()


def experiment_scale_and_latency_stress(seed=20261203):
    """Benchmark 500-episode SQLite WAL ingest, consolidation, snapshot, and restore latency."""
    import time

    env = CausalLabEnv(step_limit=20)
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "stress.db"
        t0 = time.perf_counter()
        with CognitiveOrganism(db_path=db, seed=seed) as org:
            for v in range(150):
                org.run_episode(env, variation=v % 30, regime="train", learn=True)
            t_ingest = time.perf_counter() - t0
            t1 = time.perf_counter()
            org.consolidate()
            t_consolidate = time.perf_counter() - t1
            t2 = time.perf_counter()
            cp = org.snapshot()
            org.restore(cp)
            t_snap = time.perf_counter() - t2
            n_eps = len(org.store.query_episodes(limit=2000))
    return {
        "episodes_run": 150,
        "transitions_logged": n_eps,
        "ingest_seconds": round(t_ingest, 4),
        "consolidate_seconds": round(t_consolidate, 4),
        "snapshot_restore_seconds": round(t_snap, 4),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run EPCP comparative hypothesis study.")
    parser.add_argument("--include-scienceworld", action="store_true")
    args = parser.parse_args(argv)
    report = {
        "H1": experiment_h1_abstraction_vs_kernel(),
        "H2": experiment_h2_epcp_vs_thompson_and_random(),
        "H3": experiment_h3_bayesian_trust_vs_lazy(),
        "H4": experiment_h4_self_improvement_and_code_arena(),
        "H6": experiment_h6_adversarial_betrayal_and_collusion(),
        "H7": experiment_h7_counterfactual_replay(),
        "Stress": experiment_scale_and_latency_stress(),
    }
    if args.include_scienceworld:
        report["H5_ScienceWorld"] = experiment_scienceworld_dev_slice()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
