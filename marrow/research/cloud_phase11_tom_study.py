"""Phase 11 (Theory of Mind, False-Belief Attribution & Strategic Game Equilibria) cloud benchmark."""

from __future__ import annotations

import json

from marrow.core.rng import Rng
from marrow.epistemic.beliefs_v2 import TheoryOfMindEngine
from marrow.research.cloud_experiment import ExperimentTracker


def run_p11a_false_belief_and_deception(seed: int) -> dict:
    rng = Rng(seed)
    tom = TheoryOfMindEngine()
    locs = ["basket", "box", "drawer", "cabinet"]
    correct_pred = 0
    correct_attr = 0
    n_trials = 20
    for i in range(n_trials):
        init_loc = rng.choice(locs)
        new_loc = rng.choice([x for x in locs if x != init_loc])
        fid = f"item_{i}"
        tom.update_reality(fid, init_loc, observers=("sally", "anne"))
        tom.update_reality(fid, new_loc, observers=("anne",))
        pred_sally = tom.predict_agent_action("sally", fid, {loc: f"go_{loc}" for loc in locs})
        if pred_sally == f"go_{init_loc}" and tom.false_belief("sally", fid):
            correct_pred += 1
        c1 = tom.evaluate_statement("sally", fid, init_loc)
        c2 = tom.evaluate_statement("anne", fid, init_loc)
        c3 = tom.evaluate_statement("anne", fid, new_loc)
        if c1 == "honest_mistake" and c2 == "intentional_deception" and c3 == "truthful":
            correct_attr += 1
    return {
        "false_belief_acc": round(correct_pred / n_trials, 4),
        "deception_attr_acc": round(correct_attr / n_trials, 4),
    }


def run_p11b_nash_equilibria(seed: int) -> dict:
    tom = TheoryOfMindEngine()
    # Asymmetric 2x2 inspection game (no pure NE)
    insp = {
        "inspect": {"comply": (-1.0, 0.0), "cheat": (2.0, -4.0)},
        "skip": {"comply": (0.0, 0.0), "cheat": (-3.0, 3.0)},
    }
    eq2 = tom.solve_payoff_game(insp)
    # 3x3 Rock-Paper-Scissors via fictitious play
    rps = {
        "R": {"R": (0.0, 0.0), "P": (-1.0, 1.0), "S": (1.0, -1.0)},
        "P": {"R": (1.0, -1.0), "P": (0.0, 0.0), "S": (-1.0, 1.0)},
        "S": {"R": (-1.0, 1.0), "P": (1.0, -1.0), "S": (0.0, 0.0)},
    }
    eq3 = tom.solve_payoff_game(rps)
    p_insp = eq2["my_equilibrium_mix"]["inspect"]
    q_comply = eq2["opponent_equilibrium_mix"]["comply"]
    rps_max_dev = max(abs(eq3["my_equilibrium_mix"][a] - (1.0 / 3.0)) for a in ("R", "P", "S"))
    return {
        "insp_p_inspect": p_insp,
        "insp_q_comply": q_comply,
        "insp_exact": abs(p_insp - (3.0 / 7.0)) < 1e-4 and abs(q_comply - (5.0 / 6.0)) < 1e-4,
        "rps_max_dev": round(rps_max_dev, 6),
        "rps_converged": rps_max_dev < 0.06,
    }


def main() -> int:
    seeds = [11, 13, 17, 19]
    tracker = ExperimentTracker("phase11_theory_of_mind_cloud", seeds=seeds)
    per_seed = []
    for s in seeds:
        per_seed.append({
            "seed": s,
            "p11a": run_p11a_false_belief_and_deception(s),
            "p11b": run_p11b_nash_equilibria(s),
        })
    all_ok = all(
        r["p11a"]["false_belief_acc"] == 1.0
        and r["p11a"]["deception_attr_acc"] == 1.0
        and r["p11b"]["insp_exact"]
        and r["p11b"]["rps_converged"]
        for r in per_seed
    )
    summary = {
        "verdict": "PASS" if all_ok else "FAIL",
        "seeds": seeds,
        "p11a_false_belief_acc": sum(r["p11a"]["false_belief_acc"] for r in per_seed) / len(seeds),
        "p11a_deception_attr_acc": sum(r["p11a"]["deception_attr_acc"] for r in per_seed) / len(seeds),
        "p11b_nash_exact_rate": sum(1 for r in per_seed if r["p11b"]["insp_exact"] and r["p11b"]["rps_converged"]) / len(seeds),
        "per_seed": per_seed,
    }
    manifest = tracker.finalize(metrics=summary, notes="Phase 11 Theory of Mind, false-belief, deception & Nash equilibrium")
    print(json.dumps({"manifest": str(manifest), **summary}, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
