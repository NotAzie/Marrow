"""Phase 15 (Autopoiesis, Homeostatic Invariants & Background Self-Repair) cloud benchmark."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from marrow.continuous_organism import ContinuousCognitiveDaemon
from marrow.research.cloud_experiment import ExperimentTracker
from marrow.unified_organism import UnifiedOrganism


def run_p15_seed(seed: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with UnifiedOrganism(data_root=root / "d", sandbox_root=root / "s", seed=seed) as uo:
            uo.load_or_init_state()
            uo.planner.epistemic_weight = float("nan")
            uo.planner.risk_penalty = 5.0
            uo.planner._cached_plan = "corrupt"
            uo.planner._metacog_brier_sum = float("inf")
            r1 = uo.self_repair()
            r2 = uo.self_repair()

            with ContinuousCognitiveDaemon(uo, telemetry_dir=root / "tel", consolidate_interval_s=0.05, audit_interval_s=0.01) as daemon:
                uo.planner.risk_penalty = 2.0
                deadline = time.time() + 2.0
                while time.time() < deadline and uo.planner.risk_penalty < 100.0:
                    time.sleep(0.02)
                daemon_repaired = uo.planner.risk_penalty >= 100.0
                cycles = daemon.status()["audit_cycles"]

            return {
                "corruptions_caught": r1["corruptions_detected"],
                "repaired_cleanly": r2["healthy"] and r1["sqlite_ok"] and r1["chain_ok"],
                "daemon_auto_repaired": daemon_repaired and cycles >= 1,
            }


def main() -> int:
    seeds = [11, 13, 17, 19]
    tracker = ExperimentTracker("phase15_autopoiesis_cloud", seeds=seeds)
    per_seed = [{"seed": s, **run_p15_seed(s)} for s in seeds]
    all_ok = all(
        r["corruptions_caught"] >= 4 and r["repaired_cleanly"] and r["daemon_auto_repaired"]
        for r in per_seed
    )
    summary = {
        "verdict": "PASS" if all_ok else "FAIL",
        "seeds": seeds,
        "p15_self_repair_rate": sum(1 for r in per_seed if r["repaired_cleanly"]) / len(seeds),
        "p15_daemon_autopoiesis_rate": sum(1 for r in per_seed if r["daemon_auto_repaired"]) / len(seeds),
        "per_seed": per_seed,
    }
    manifest = tracker.finalize(metrics=summary, notes="Phase 15 autopoietic self_repair and ContinuousCognitiveDaemon healing")
    print(json.dumps({"manifest": str(manifest), **summary}, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
