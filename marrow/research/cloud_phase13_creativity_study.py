"""Phase 13 (Creativity, Quality-Diversity MAP-Elites, Conceptual Blending & Operator Synthesis) cloud benchmark."""

from __future__ import annotations

import json

from marrow.epistemic.unified_world import UnifiedWorldModel
from marrow.reasoning.abduction_analogy import CreativeSynthesizer
from marrow.research.cloud_experiment import ExperimentTracker


def run_p13a_map_elites_vs_hillclimb(seed: int) -> dict:
    cs = CreativeSynthesizer(seed=seed)

    def desc(x):
        return (min(3, x[0] // 2), min(3, x[1] // 2))

    def fit(x):
        # Multi-niche landscape with a global peak at (4, 4) and distinct local peaks at corners
        return 10.0 - 0.8 * abs(x[0] - 4) - 0.8 * abs(x[1] - 4) + (2.0 if x in ((0, 6), (6, 0), (6, 6)) else 0.0)

    def mut(x, rng):
        return (max(0, min(7, x[0] + rng.choice([-1, 0, 1]))), max(0, min(7, x[1] + rng.choice([-1, 0, 1]))))

    qd = cs.map_elites_search([(0, 0)], desc, fit, mutate_fn=mut, n_generations=120, seed=seed)
    # Single-mode hillclimb baseline only keeps 1 niche
    single_best = max((fit((i, j)) for i in range(8) for j in range(8)))
    return {
        "niches_filled": qd["niches_filled"],
        "qd_score": qd["qd_score"],
        "single_niche_max": round(single_best, 6),
        "beats_single_mode_qd": qd["niches_filled"] >= 8 and qd["qd_score"] > single_best * 4.0,
    }


def run_p13b_conceptual_blending(seed: int) -> dict:
    cs = CreativeSynthesizer(seed=seed)
    solar = [("absorbs", ("photon", "panel")), ("generates", ("panel", "current")), ("stores", ("current", "battery"))]
    bio = [("absorbs", ("light", "leaf")), ("generates", ("leaf", "sugar")), ("feeds", ("sugar", "cell"))]
    blend = cs.blend_concepts(solar, bio)
    return {
        "generic_count": len(blend["generic_edges"]),
        "emergent_count": len(blend["novel_emergent_edges"]),
        "coherence": blend["structural_coherence"],
        "valid_blend": len(blend["generic_edges"]) >= 2 and len(blend["novel_emergent_edges"]) >= 1 and blend["structural_coherence"] > 0.5,
    }


def run_p13c_grounded_operator_synthesis(seed: int) -> dict:
    cs = CreativeSynthesizer(seed=seed)
    wm = UnifiedWorldModel()
    wm._operator_transitions = {
        ("prep_key", (), (("has_key", "true"),)): {"hits": 3, "reward_sum": 0.0, "solved_hits": 0},
        ("open_vault", (("has_key", "true"),), (("solved", "true"),)): {"hits": 3, "reward_sum": 30.0, "solved_hits": 3},
        ("clobber_key", (), (("has_key", "false"),)): {"hits": 3, "reward_sum": 0.0, "solved_hits": 0},
    }
    comps = cs.synthesize_composite_operators(wm)
    return {
        "num_composites": len(comps),
        "top_seq": comps[0]["sequence"] if comps else [],
        "grounded_only": len(comps) == 1 and comps[0]["sequence"] == ["prep_key", "open_vault"] and comps[0]["reaches_solve"],
    }


def main() -> int:
    seeds = [11, 13, 17, 19]
    tracker = ExperimentTracker("phase13_creativity_cloud", seeds=seeds)
    per_seed = []
    for s in seeds:
        per_seed.append({
            "seed": s,
            "p13a": run_p13a_map_elites_vs_hillclimb(s),
            "p13b": run_p13b_conceptual_blending(s),
            "p13c": run_p13c_grounded_operator_synthesis(s),
        })
    all_ok = all(
        r["p13a"]["beats_single_mode_qd"]
        and r["p13b"]["valid_blend"]
        and r["p13c"]["grounded_only"]
        for r in per_seed
    )
    summary = {
        "verdict": "PASS" if all_ok else "FAIL",
        "seeds": seeds,
        "p13a_qd_pass_rate": sum(1 for r in per_seed if r["p13a"]["beats_single_mode_qd"]) / len(seeds),
        "p13b_blend_valid_rate": sum(1 for r in per_seed if r["p13b"]["valid_blend"]) / len(seeds),
        "p13c_grounded_synth_rate": sum(1 for r in per_seed if r["p13c"]["grounded_only"]) / len(seeds),
        "per_seed": per_seed,
    }
    manifest = tracker.finalize(metrics=summary, notes="Phase 13 MAP-Elites QD, conceptual blending & grounded operator synthesis")
    print(json.dumps({"manifest": str(manifest), **summary}, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
