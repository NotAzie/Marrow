"""Phase 9 (Planning) cloud-native multi-seed benchmark suite."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

from marrow.epistemic.unified_planner import UnifiedActiveInferencePlanner
from marrow.epistemic.unified_world import UnifiedWorldModel
from marrow.research.cloud_experiment import ExperimentTracker


def run_p9a_mcts_uct_stochastic(seed: int) -> dict:
    wm = UnifiedWorldModel()
    for ep in range(8):
        if ep % 2 == 0:
            traj = [
                {"pre_obs": {"entities": {}}, "action": "probe core", "action_schema": "probe", "pre_features": {"ready": "false"}, "post_features": {"ready": "true"}, "outcome_label": "ok", "reward": 0.0},
                {"pre_obs": {"entities": {}}, "action": "commit core", "action_schema": "commit", "pre_features": {"ready": "true"}, "post_features": {"solved": "true"}, "outcome_label": "solved", "reward": 12.0},
            ]
        else:
            traj = [
                {"pre_obs": {"entities": {}}, "action": "probe core", "action_schema": "probe", "pre_features": {"ready": "false"}, "post_features": {"ready": "jolted"}, "outcome_label": "jolt", "reward": -0.5},
                {"pre_obs": {"entities": {}}, "action": "recover core", "action_schema": "recover", "pre_features": {"ready": "jolted"}, "post_features": {"ready": "true"}, "outcome_label": "rec", "reward": 0.5},
                {"pre_obs": {"entities": {}}, "action": "commit core", "action_schema": "commit", "pre_features": {"ready": "true"}, "post_features": {"solved": "true"}, "outcome_label": "solved", "reward": 12.0},
            ]
        wm.observe_episode(traj, solved=True, episode_id=f"p9a_{seed}_{ep}")
    # Risky direct gamble: 40% fatal (-100), 60% small (+1)
    for ep in range(5):
        if ep < 2:
            wm.observe_episode(
                [{"pre_obs": {"entities": {}}, "action": "gamble core", "action_schema": "gamble", "pre_features": {"ready": "false"}, "post_features": {"destroyed": "true"}, "outcome_label": "fatal", "reward": -100.0}],
                solved=False,
                episode_id=f"p9a_g_{seed}_{ep}",
            )
        else:
            wm.observe_episode(
                [{"pre_obs": {"entities": {}}, "action": "gamble core", "action_schema": "gamble", "pre_features": {"ready": "false"}, "post_features": {"ready": "false"}, "outcome_label": "small", "reward": 1.0}],
                solved=False,
                episode_id=f"p9a_g_{seed}_{ep}",
            )

    legal = ["probe core", "recover core", "commit core", "gamble core"]
    uct = wm.plan_mcts_uct({"ready": "false"}, legal, horizon=6, n_simulations=200, seed=seed)
    ctree = wm.plan_contingency_tree({"ready": "false"}, legal, horizon=4, max_branches=3)
    return {
        "uct_action": uct["action"],
        "uct_q": uct["q_value"],
        "uct_safe_probe": uct["action"] == "probe core",
        "ctree_action": ctree["action"] if ctree else None,
        "ctree_ev": ctree["expected_value"] if ctree else 0.0,
        "ctree_safe_probe": bool(ctree and ctree["action"] == "probe core"),
    }


def run_p9b_htn_diamond_assembly(seed: int) -> dict:
    wm = UnifiedWorldModel()
    init_f = {"a4": "false", "b4": "false", "c4": "false", "d4": "false", "joined": "false"}
    wm.observe_episode(
        [{"pre_obs": {"entities": {}}, "action": "finish", "action_schema": "finish", "pre_features": dict(init_f), "post_features": dict(init_f), "outcome_label": "noop", "reward": -0.2}],
        solved=False,
        episode_id=f"p9b_n_{seed}",
    )
    f1 = {**init_f, "a4": "true"}
    f2 = {**f1, "b4": "true"}
    f3 = {**f2, "c4": "true"}
    f4 = {**f3, "d4": "true"}
    f5 = {**f4, "joined": "true"}
    traj = [
        {"pre_obs": {"entities": {}}, "action": "build_a", "action_schema": "build_a", "pre_features": dict(init_f), "post_features": dict(f1), "outcome_label": "a", "reward": 0.0},
        {"pre_obs": {"entities": {}}, "action": "build_b", "action_schema": "build_b", "pre_features": dict(f1), "post_features": dict(f2), "outcome_label": "b", "reward": 0.0},
        {"pre_obs": {"entities": {}}, "action": "build_c", "action_schema": "build_c", "pre_features": dict(f2), "post_features": dict(f3), "outcome_label": "c", "reward": 0.0},
        {"pre_obs": {"entities": {}}, "action": "build_d", "action_schema": "build_d", "pre_features": dict(f3), "post_features": dict(f4), "outcome_label": "d", "reward": 0.0},
        {"pre_obs": {"entities": {}}, "action": "join_all", "action_schema": "join_all", "pre_features": dict(f4), "post_features": dict(f5), "outcome_label": "join", "reward": 0.0},
        {"pre_obs": {"entities": {}}, "action": "finish", "action_schema": "finish", "pre_features": dict(f5), "post_features": {"solved": "true"}, "outcome_label": "solved", "reward": 10.0},
    ]
    wm.observe_episode(traj, solved=True, episode_id=f"p9b_p_{seed}")
    legal = ["build_a", "build_b", "build_c", "build_d", "join_all", "finish"] + [f"noop_{i}" for i in range(16)]
    t0 = time.perf_counter()
    htn_plan = wm.plan_htn(init_f, legal, max_depth=16)
    htn_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    bfs4_plan = wm.plan_horizon_k(init_f, legal, horizon=4)
    bfs4_ms = (time.perf_counter() - t1) * 1000.0
    return {
        "htn_solved": bool(htn_plan and htn_plan[-1] == "finish" and len(htn_plan) == 6),
        "htn_len": len(htn_plan) if htn_plan else 0,
        "htn_ms": round(htn_ms, 3),
        "bfs4_solved": bool(bfs4_plan),
        "bfs4_ms": round(bfs4_ms, 3),
    }


def run_p9c_replanning_under_perturbation(seed: int) -> dict:
    wm = UnifiedWorldModel()
    wm.observe_episode(
        [{"pre_obs": {"entities": {"core": {"joined": "false"}}}, "action": "finish", "action_schema": "finish", "pre_features": {"core.joined": "false"}, "post_features": {"core.joined": "false"}, "outcome_label": "noop", "reward": -0.2}],
        solved=False,
        episode_id=f"p9c_n_{seed}",
    )
    wm.observe_episode(
        [
            {"pre_obs": {"entities": {"core": {"joined": "false"}}}, "action": "join_ab", "action_schema": "join_ab", "pre_features": {"core.joined": "false"}, "post_features": {"core.joined": "true"}, "outcome_label": "join", "reward": 0.0},
            {"pre_obs": {"entities": {"core": {"joined": "true"}}}, "action": "finish", "action_schema": "finish", "pre_features": {"core.joined": "true"}, "post_features": {"solved": "true"}, "outcome_label": "solved", "reward": 10.0},
        ],
        solved=True,
        episode_id=f"p9c_p_{seed}",
    )
    planner = UnifiedActiveInferencePlanner(seed=seed)
    legal = ["join_ab", "finish"]
    a0 = planner.select_action(SimpleNamespace(step=0, entities={"core": {"joined": "false"}}), legal, context={"world_model": wm, "is_learning": False})
    a1 = planner.select_action(SimpleNamespace(step=1, entities={"core": {"joined": "false"}}), legal, context={"world_model": wm, "is_learning": False})
    a2 = planner.select_action(SimpleNamespace(step=2, entities={"core": {"joined": "true"}}), legal, context={"world_model": wm, "is_learning": False})
    return {
        "a0": a0["action"],
        "a1_replanned": a1["action"],
        "a2_finished": a2["action"],
        "replan_count": planner.replan_count,
        "recovered": a0["action"] == "join_ab" and a1["action"] == "join_ab" and a2["action"] == "finish" and planner.replan_count >= 1,
    }


def run_p9d_multidim_budget(seed: int) -> dict:
    planner = UnifiedActiveInferencePlanner(seed=seed)
    items = [
        {"id": "heavy", "cost": {"energy": 11.0, "time": 2.0}, "value": 12.0},
        {"id": "m1", "cost": {"energy": 6.0, "time": 5.0}, "value": 8.0},
        {"id": "m2", "cost": {"energy": 6.0, "time": 5.0}, "value": 8.0},
        {"id": "small", "cost": {"energy": 2.0, "time": 9.0}, "value": 5.0},
    ]
    res = planner.allocate_budget(items, budget={"energy": 12.0, "time": 10.0})
    # Greedy by single-best ratio picks "heavy" (value 12), leaving 1 energy -> optimal is m1+m2 (value 16)
    return {
        "selected": sorted(res["selected_ids"]),
        "total_value": res["total_value"],
        "beats_greedy": res["total_value"] > 12.0 and set(res["selected_ids"]) == {"m1", "m2"},
    }


def main() -> int:
    seeds = [11, 13, 17, 19]
    tracker = ExperimentTracker("phase9_planning_comprehensive_cloud", seeds=seeds)
    per_seed = []
    for s in seeds:
        row = {
            "seed": s,
            "p9a": run_p9a_mcts_uct_stochastic(s),
            "p9b": run_p9b_htn_diamond_assembly(s),
            "p9c": run_p9c_replanning_under_perturbation(s),
            "p9d": run_p9d_multidim_budget(s),
        }
        per_seed.append(row)

    all_ok = all(
        r["p9a"]["uct_safe_probe"]
        and r["p9a"]["ctree_safe_probe"]
        and r["p9b"]["htn_solved"]
        and not r["p9b"]["bfs4_solved"]
        and r["p9c"]["recovered"]
        and r["p9d"]["beats_greedy"]
        for r in per_seed
    )
    summary = {
        "verdict": "PASS" if all_ok else "FAIL",
        "seeds": seeds,
        "p9a_uct_safe_rate": sum(1 for r in per_seed if r["p9a"]["uct_safe_probe"]) / len(seeds),
        "p9b_htn_solve_rate": sum(1 for r in per_seed if r["p9b"]["htn_solved"]) / len(seeds),
        "p9b_bfs4_solve_rate": sum(1 for r in per_seed if r["p9b"]["bfs4_solved"]) / len(seeds),
        "p9c_replan_recovery_rate": sum(1 for r in per_seed if r["p9c"]["recovered"]) / len(seeds),
        "p9d_optimal_rate": sum(1 for r in per_seed if r["p9d"]["beats_greedy"]) / len(seeds),
        "per_seed": per_seed,
    }
    manifest_path = tracker.finalize(metrics=summary, notes="Phase 9 comprehensive planning benchmark")
    print(json.dumps({"manifest": str(manifest_path), **summary}, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
