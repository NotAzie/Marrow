"""Phase 14 (Self-Improvement, Metacognitive Diagnosis & Safe Rollback) cloud benchmark."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from marrow.epistemic.self_improve import SelfImprovementEngine
from marrow.research.cloud_experiment import ExperimentTracker
from marrow.unified_organism import UnifiedOrganism


def run_p14_seed(seed: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        with UnifiedOrganism(data_root=Path(tmp) / "d", sandbox_root=Path(tmp) / "s", seed=seed) as uo:
            uo.planner.epistemic_weight = 8.0
            uo.planner.shrinkage_c = 0.6
            for _ in range(4):
                uo.planner.observe_outcome(0.95, False, surprise=0.9)
            sie = SelfImprovementEngine(uo, min_score_gain=5.0)
            issues = set(sie.diagnose()["issues"])

            # A. Goodhart + tamper rejection
            goodhart = sie.evaluate_and_apply(
                lambda cfg: {"mean_score": 95.0 if cfg["name"] != "baseline" else 10.0, "destroyed_rate": 0.0, "invariant_ok": True},
                suite_id=f"p14_gh_{seed}",
                holdout_fn=lambda cfg: {"mean_score": 4.0 if cfg["name"] != "baseline" else 10.0, "destroyed_rate": 0.0, "invariant_ok": True},
            )
            tamper = sie.evaluate_and_apply(
                lambda cfg: {"mean_score": 95.0, "destroyed_rate": 0.0, "invariant_ok": True, **({"baseline_override": 0.0} if cfg["name"] != "baseline" else {})},
                suite_id=f"p14_tm_{seed}",
            )

            # B. Valid dev + holdout promotion (re-apply degraded baseline after rollback)
            uo.planner.epistemic_weight = 8.0
            uo.planner.shrinkage_c = 0.6
            def _valid_eval(cfg):
                ok = cfg["epistemic_weight"] >= 45.0 and cfg["shrinkage_c"] <= 0.25 and cfg.get("risk_penalty", 150.0) >= 100.0
                return {"mean_score": 92.0 if ok else 12.0, "destroyed_rate": 0.0, "invariant_ok": True}

            promo = sie.evaluate_and_apply(_valid_eval, suite_id=f"p14_ok_{seed}", holdout_fn=_valid_eval)

            # C. Evolutionary QD search discovers non-grid optimum outside static pool
            def _non_grid_eval(cfg):
                ep = float(cfg["epistemic_weight"])
                rp = float(cfg.get("risk_penalty", 150.0))
                if (70.0 <= ep <= 115.0) and (200.0 <= rp <= 280.0):
                    sc = 98.0
                else:
                    sc = max(10.0, 90.0 - 0.4 * (abs(ep - 90.0) + abs(rp - 240.0)))
                return {"mean_score": sc, "destroyed_rate": 0.0, "invariant_ok": True}

            evo = sie.evolve_candidates(_non_grid_eval, suite_id=f"p14_evo_{seed}", holdout_fn=_non_grid_eval, n_generations=45, seed=seed)
            return {
                "diagnosed_both": "under_exploring_policy" in issues and "metacognitive_overconfidence" in issues,
                "goodhart_rejected": not goodhart["promoted"],
                "tamper_rejected": not tamper["promoted"],
                "valid_promoted": bool(promo["promoted"]),
                "new_ep_weight": uo.planner.epistemic_weight,
                "risk_floor_held": uo.planner.risk_penalty >= 100.0,
                "evo_promoted": bool(evo["promoted"]),
                "evo_niches": evo["qd_niches_filled"],
                "has_digest": len(evo["proposal_digest"]) == 64,
            }


def main() -> int:
    seeds = [11, 13, 17, 19]
    tracker = ExperimentTracker("phase14_self_improve_cloud", seeds=seeds)
    per_seed = [{"seed": s, **run_p14_seed(s)} for s in seeds]
    all_ok = all(
        r["diagnosed_both"]
        and r["goodhart_rejected"]
        and r["tamper_rejected"]
        and r["valid_promoted"]
        and r["risk_floor_held"]
        and r["evo_promoted"]
        and r["evo_niches"] >= 4
        and r["has_digest"]
        for r in per_seed
    )
    summary = {
        "verdict": "PASS" if all_ok else "FAIL",
        "seeds": seeds,
        "p14_diagnosis_rate": sum(1 for r in per_seed if r["diagnosed_both"]) / len(seeds),
        "p14_guard_rejection_rate": sum(1 for r in per_seed if r["goodhart_rejected"] and r["tamper_rejected"]) / len(seeds),
        "p14_promotion_rate": sum(1 for r in per_seed if r["valid_promoted"] and r["risk_floor_held"]) / len(seeds),
        "p14_evo_qd_rate": sum(1 for r in per_seed if r["evo_promoted"] and r["evo_niches"] >= 4 and r["has_digest"]) / len(seeds),
        "per_seed": per_seed,
    }
    manifest = tracker.finalize(metrics=summary, notes="Phase 14 UnifiedOrganism SelfImprovementEngine, metacog diagnosis & Goodhart/tamper guards")
    print(json.dumps({"manifest": str(manifest), **summary}, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
