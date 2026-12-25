"""Phase 10 (Metacognition, Selective Abstention & Autonomous Goal Budgeting) cloud benchmark."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from marrow.epistemic.unified_planner import UnifiedActiveInferencePlanner
from marrow.epistemic.unified_world import UnifiedWorldModel
from marrow.envs.causal_lab import CausalLabEnv
from marrow.research.cloud_experiment import ExperimentTracker
from marrow.unified_organism import UnifiedOrganism


def run_p10a_overconfidence_abstention(seed: int) -> dict:
    wm = UnifiedWorldModel()
    wm.observe_episode(
        [{"pre_obs": {"entities": {"core": {"state": "bad"}}}, "action": "hazard_op", "action_schema": "hazard_op", "pre_features": {"core.state": "bad"}, "post_features": {"destroyed": "true"}, "outcome_label": "fatal", "reward": -100.0}],
        solved=False,
        episode_id=f"p10a_{seed}",
    )
    obs = SimpleNamespace(step=1, entities={"core": {"state": "bad"}})

    base = UnifiedActiveInferencePlanner(seed=seed)
    base_res = base.select_action(obs, ["hazard_op"], context={"world_model": wm, "is_learning": False, "allow_abstain": True})

    meta = UnifiedActiveInferencePlanner(seed=seed)
    for _ in range(4):
        meta.observe_outcome(0.95, False, surprise=0.9)
    meta._cached_plan = ["hazard_op"]
    meta._expected_next_feats = {"core.state": "bad"}
    meta_res = meta.select_action(obs, ["hazard_op"], context={"world_model": wm, "is_learning": False, "allow_abstain": True})
    return {
        "base_abstained": bool(base_res.get("abstained", False)),
        "meta_abstained": bool(meta_res.get("abstained", False)),
        "meta_mode": meta.metacognitive_report()["executive_mode"],
        "cache_cleared": meta._cached_plan == [],
    }


def run_p10b_autonomous_epistemic_goals(seed: int) -> dict:
    wm = UnifiedWorldModel()
    for ep in range(4):
        wm.observe_episode(
            [{"pre_obs": {"entities": {}}, "action": "probe_known", "action_schema": "probe_known", "pre_features": {"x": "0"}, "post_features": {"x": "0"}, "outcome_label": "noop", "reward": 0.0}],
            solved=False,
            episode_id=f"p10b_{seed}_{ep}",
        )
    planner = UnifiedActiveInferencePlanner(seed=seed)
    obs = SimpleNamespace(
        step=0,
        entities={
            "sensor_unk": {"reading": "unknown", "status": "unrun"},
            "sensor_ok": {"reading": "nominal", "status": "ok"},
        },
    )
    goals = planner.propose_epistemic_goals(obs, ["probe_known", "probe_novel"], world_model=wm, budget=3.0)
    sel = set(goals["selected_goals"])
    return {
        "selected": sorted(sel),
        "picked_unknown_sensor": "inspect:sensor_unk" in sel,
        "picked_novel_probe": "probe:probe_novel" in sel,
        "total_value": goals["total_value"],
    }


def run_p10c_closed_loop_metacog(seed: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        with UnifiedOrganism(data_root=Path(tmp) / "d", sandbox_root=Path(tmp) / "s", seed=seed) as uo:
            st = uo.load_or_init_state()
            for ep in range(4):
                r = uo.run_episode(CausalLabEnv(), episode_idx=ep, state=st, seed=seed * 10 + ep, regime="train")
                st = r["state"]
            diag = uo.diagnostics()
            mc = diag["metacognition"]
            return {
                "samples": mc["samples"],
                "brier_score": mc["brier_score"],
                "executive_mode": mc["executive_mode"],
                "valid": mc["samples"] >= 4 and 0.0 <= mc["brier_score"] <= 1.0,
            }


def main() -> int:
    seeds = [11, 13, 17, 19]
    tracker = ExperimentTracker("phase10_metacognition_cloud", seeds=seeds)
    per_seed = []
    for s in seeds:
        per_seed.append({
            "seed": s,
            "p10a": run_p10a_overconfidence_abstention(s),
            "p10b": run_p10b_autonomous_epistemic_goals(s),
            "p10c": run_p10c_closed_loop_metacog(s),
        })
    all_ok = all(
        r["p10a"]["meta_abstained"]
        and not r["p10a"]["base_abstained"]
        and r["p10a"]["cache_cleared"]
        and r["p10b"]["picked_unknown_sensor"]
        and r["p10b"]["picked_novel_probe"]
        and r["p10c"]["valid"]
        for r in per_seed
    )
    summary = {
        "verdict": "PASS" if all_ok else "FAIL",
        "seeds": seeds,
        "p10a_meta_abstain_rate": sum(1 for r in per_seed if r["p10a"]["meta_abstained"]) / len(seeds),
        "p10b_goal_precision_rate": sum(1 for r in per_seed if r["p10b"]["picked_unknown_sensor"] and r["p10b"]["picked_novel_probe"]) / len(seeds),
        "p10c_closed_loop_valid_rate": sum(1 for r in per_seed if r["p10c"]["valid"]) / len(seeds),
        "per_seed": per_seed,
    }
    manifest = tracker.finalize(metrics=summary, notes="Phase 10 metacognition, abstention & epistemic goal budgeting")
    print(json.dumps({"manifest": str(manifest), **summary}, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
