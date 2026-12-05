"""Falsifiable multi-seed experiments comparing Unified Cognition vs domain-branched baselines."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

from marrow.envs.catalyst_lab import CatalystLabEnv
from marrow.envs.causal_lab import CausalLabEnv
from marrow.envs.code_arena import CodeArenaEnv
from marrow.envs.social_arena import SocialArenaEnv
from marrow.epistemic.beliefs_v2 import AdaptiveTrustEngine, BOCPDTrustEngine, BayesianBeliefEngine
from marrow.epistemic.causal import CausalModel
from marrow.epistemic.counterfactual import CounterfactualEngine
from marrow.epistemic.organism import CognitiveOrganism
from marrow.epistemic.unified_world import UnifiedWorldModel


def _paired_stats(candidate_vals, baseline_vals):
    """Compute paired mean gain, SD, and paired two-sided t-test p-value."""
    diffs = np.asarray(candidate_vals, dtype=float) - np.asarray(baseline_vals, dtype=float)
    mean_diff = float(np.mean(diffs))
    sd_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    if len(diffs) > 1 and sd_diff > 1e-12:
        _, p_val = ttest_rel(candidate_vals, baseline_vals)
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


def experiment_1_unseen_generalization(seeds=(20261203, 20261204, 20261205)):
    """Compare unified vs epcp (4db992b heuristics) vs thompson across CatalystLab, CausalLab, and CodeArena."""
    arenas = (
        ("catalyst_lab", CatalystLabEnv, 20, 10),
        ("causal_lab", CausalLabEnv, 20, 10),
        ("code_arena", CodeArenaEnv, 15, 10),
    )
    results = {"seeds": list(seeds), "arenas": {}}
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for arena_name, env_cls, n_train, n_test in arenas:
            by_mode = {}
            pooled_test_scores = {}
            for mode in ("unified", "epcp", "thompson"):
                per_seed = []
                pooled = []
                for seed in seeds:
                    db_path = td_path / f"{arena_name}_{mode}_{seed}.db"
                    train_rows = []
                    test_rows = []
                    with CognitiveOrganism(db_path=db_path, seed=seed, planner_mode=mode) as org, env_cls() as env:
                        for v in range(n_train):
                            train_rows.append(org.run_episode(env, variation=v, regime="train", learn=True))
                        cons = org.consolidate()
                        for v in range(n_test):
                            ep = org.run_episode(env, variation=v, regime="test", learn=False)
                            test_rows.append(ep)
                            pooled.append(float(ep["external_score"]))
                        allowed = sorted(org.world_model._allowed_sensor_features() or ()) if mode == "unified" else None
                        ctx = {f"{v}.{fk}": ck for (v, fk), ck in org.world_model._best_sensor_ctx.items()} if mode == "unified" else None
                    per_seed.append({
                        "seed": seed,
                        "train_mean": round(sum(r["external_score"] for r in train_rows) / len(train_rows), 2),
                        "train_solved": round(sum(1 for r in train_rows if r["solved"]) / len(train_rows), 4),
                        "test_mean": round(sum(r["external_score"] for r in test_rows) / len(test_rows), 2),
                        "test_solved": round(sum(1 for r in test_rows if r["solved"]) / len(test_rows), 4),
                        "test_destroyed": round(sum(1 for r in test_rows if r["destroyed"]) / len(test_rows), 4),
                        "allowed_sensors": allowed,
                        "learned_contexts": ctx,
                        "n_causal_edges": len(cons.get("causal_edges", [])),
                    })
                pooled_test_scores[mode] = pooled
                by_mode[mode] = {
                    "per_seed": per_seed,
                    "avg_train_mean": round(sum(s["train_mean"] for s in per_seed) / len(per_seed), 2),
                    "avg_test_mean": round(sum(s["test_mean"] for s in per_seed) / len(per_seed), 2),
                    "avg_test_solved": round(sum(s["test_solved"] for s in per_seed) / len(per_seed), 4),
                    "avg_test_destroyed": round(sum(s["test_destroyed"] for s in per_seed) / len(per_seed), 4),
                }
            results["arenas"][arena_name] = {
                "modes": by_mode,
                "unified_vs_epcp_test": _paired_stats(pooled_test_scores["unified"], pooled_test_scores["epcp"]),
                "unified_vs_thompson_test": _paired_stats(pooled_test_scores["unified"], pooled_test_scores["thompson"]),
            }
    return results


def _run_trust_stream(engine, mode, n_variations, seed, source_filter=None):
    with SocialArenaEnv(step_limit=15, mode=mode) as env:
        for v in range(n_variations):
            env.reset(seed=seed, options={"variation": v, "regime": "test"})
            prop_id = f"{mode}_{source_filter or 'all'}_{seed}_{v}"
            for act in list(env.legal_actions()):
                if act.startswith("query_agent "):
                    if source_filter is not None and act != f"query_agent {source_filter}":
                        continue
                    res = env.step_result(act)
                    agent = res.info["agent_name"]
                    claimed = res.info["claimed_label"] == "conductive"
                    engine.record_claim(prop_id, agent, claimed, tick=v)
            _ = engine.posterior(prop_id)
            true_val = bool(env.oracle_metrics()["true_conductive"])
            engine.verify_against_reality(prop_id, true_val)
    return engine.calibration_report(n_bins=10)


def experiment_2_bocpd_vs_heuristic_trust(seeds=(20261203, 20261204, 20261205)):
    """Compare exact Adams-MacKay BOCPDTrustEngine vs heuristic reset_streak vs stationary Bayesian."""
    regimes = (
        ("adversarial_ensemble", "adversarial", 50, None),
        ("drift_single", "drift", 80, "gradual_drifter"),
        ("oscillatory_single", "oscillatory", 80, "oscillator"),
    )
    out = {"seeds": list(seeds), "regimes": {}}
    for label, mode, n_vars, src_filter in regimes:
        by_engine = {}
        brier_lists = {}
        for eng_name, factory in (
            ("bocpd", lambda: BOCPDTrustEngine(hazard=0.08, max_run_length=32)),
            ("heuristic_streak", lambda: AdaptiveTrustEngine(gamma=0.88, reset_streak=2)),
            ("stationary", lambda: BayesianBeliefEngine()),
        ):
            per_seed = []
            briers = []
            for seed in seeds:
                rep = _run_trust_stream(factory(), mode, n_vars, seed, source_filter=src_filter)
                per_seed.append({
                    "seed": seed,
                    "brier": round(rep["brier_score"], 5),
                    "ece": round(rep["ece"], 5),
                })
                briers.append(rep["brier_score"])
            brier_lists[eng_name] = briers
            by_engine[eng_name] = {
                "per_seed": per_seed,
                "mean_brier": round(sum(s["brier"] for s in per_seed) / len(per_seed), 5),
                "mean_ece": round(sum(s["ece"] for s in per_seed) / len(per_seed), 5),
            }
        out["regimes"][label] = {
            "engines": by_engine,
            "bocpd_vs_heuristic_brier_gain": round(
                by_engine["heuristic_streak"]["mean_brier"] - by_engine["bocpd"]["mean_brier"], 5
            ),
            "bocpd_vs_stationary_brier_gain": round(
                by_engine["stationary"]["mean_brier"] - by_engine["bocpd"]["mean_brier"], 5
            ),
        }
    return out


def experiment_3_general_causal_and_counterfactual(seed=20261203):
    """Verify domain-general CMH+Z3 hazard discovery on CatalystLab and SCM counterfactuals."""
    wm = UnifiedWorldModel(mdl_kappa=0.75, min_interventions=3)
    with CatalystLabEnv(step_limit=20) as env:
        for v in range(30):
            env.reset(seed=seed, options={"variation": v, "regime": "train"})
            obs = env.observe()
            traj = []
            if v % 2 == 0:
                acts = ["anneal batch_0", "temper batch_0"]
            else:
                acts = ["temper batch_0"]
            for a in acts:
                pre = {f"target.{k}": str(val) for k, val in obs.entities["batch_0"].items()}
                res = env.step_result(a)
                post = {f"target.{k}": str(val) for k, val in res.observation.entities["batch_0"].items()}
                outcome = "destroyed" if env.oracle_metrics()["destroyed"] else "ok"
                traj.append({
                    "pre_obs": obs,
                    "action": a,
                    "action_schema": a.split()[0],
                    "pre_features": pre,
                    "post_features": post,
                    "outcome_label": outcome,
                })
                obs = res.observation
                if res.terminated or res.truncated:
                    break
            wm.observe_episode(traj, solved=False, oracle=env.oracle_metrics(), episode_id=f"ep_{v}")

    cons = wm.consolidate()
    unsafe_raw = wm.causal.verify_action_safety({"target.annealed": "False"}, "temper")
    safe_annealed = wm.causal.verify_action_safety({"target.annealed": "True"}, "temper")

    # Also check Simpson's paradox confounder rejection on CausalLab observational trap.
    cm_simpson = CausalModel(min_interventions=3)
    rng_check = CausalLabEnv(step_limit=20)
    obs_rows = []
    with rng_check as cenv:
        for v in range(30):
            cenv.reset(seed=seed, options={"variation": v, "regime": "train"})
            obs = cenv.observe()
            pre = {f"target.{k}": str(val) for k, val in obs.entities["sample_0"].items()}
            # Purely observational confound: color == red gets labeled as heat only when sample is faulty.
            color = pre.get("target.color", "red")
            obs_rows.append({
                "episode_id": f"sim_{v}",
                "action_schema": "spurious_act" if color == "red" else "noop",
                "pre_features": {"target.color": color, "target.purified": "True" if color != "red" else "False"},
                "outcome_label": "destroyed" if color == "red" else "ok",
                "is_intervention": False,
            })
    simpson_edge = cm_simpson.assess_edge(obs_rows, "spurious_act", "destroyed", confounder_keys=("target.purified",))

    # Counterfactual do(anneal batch_0) vs factual temper on raw unannealed sample.
    cf = CounterfactualEngine()
    factual = [{"action": "temper batch_0", "action_schema": "temper", "outcome_label": "destroyed", "is_intervention": True}]
    abduced = cf.abduce(factual)
    cf_pred = cf.predict_counterfactual(abduced, {"target.annealed": "True"}, "temper batch_0", wm.causal, wm.hypotheses)

    return {
        "catalyst_z3_unsafe_unannealed": unsafe_raw["status"],
        "catalyst_z3_safe_annealed": safe_annealed["status"],
        "simpson_observational_status": simpson_edge["status"],
        "counterfactual_abduced_temper_hazard": bool(abduced.get("latent_hazards", {}).get("temper")),
        "counterfactual_annealed_status": cf_pred["status"],
        "counterfactual_annealed_outcome": cf_pred["outcome"],
        "n_consolidated_causal_edges": len(cons["causal_edges"]),
    }


def main():
    parser = argparse.ArgumentParser(description="Run unified vs baseline cognitive experiments.")
    parser.add_argument("--json", action="store_true", help="Emit JSON only")
    args = parser.parse_args()

    payload = {
        "experiment_1_unseen_generalization": experiment_1_unseen_generalization(),
        "experiment_2_bocpd_vs_heuristic_trust": experiment_2_bocpd_vs_heuristic_trust(),
        "experiment_3_general_causal_and_counterfactual": experiment_3_general_causal_and_counterfactual(),
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
