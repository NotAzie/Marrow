"""Cloud-Native ContinuousCognitiveDaemon vs Synchronous Stop-and-Wait Organism Benchmark."""

import json
import math
import tempfile
import time
from pathlib import Path

from marrow.continuous_organism import ContinuousCognitiveDaemon
from marrow.envs.causal_lab import CausalLabEnv
from marrow.envs.catalyst_lab import CatalystLabEnv
from marrow.research.cloud_experiment import ExperimentTracker
from marrow.unified_organism import UnifiedOrganism


def _paired_summary(cand_vals, base_vals):
    diffs = [float(a) - float(b) for a, b in zip(cand_vals, base_vals)]
    n = len(diffs)
    mean_d = sum(diffs) / max(1, n)
    sd = math.sqrt(sum((d - mean_d) ** 2 for d in diffs) / max(1, n - 1)) if n > 1 else 0.0
    se = sd / math.sqrt(max(1, n)) if sd > 1e-12 else 0.0
    t_stat = (mean_d / se) if se > 1e-12 else (99.0 if mean_d > 0 else (-99.0 if mean_d < 0 else 0.0))
    p_est = math.erfc(abs(t_stat) / math.sqrt(2.0))
    return {
        "n": n,
        "candidate_mean": round(sum(cand_vals) / max(1, len(cand_vals)), 4),
        "baseline_mean": round(sum(base_vals) / max(1, len(base_vals)), 4),
        "mean_paired_gain": round(mean_d, 4),
        "t_stat": round(t_stat, 3),
        "p_value_norm": round(p_est, 6),
    }


def run_continuous_vs_sync_benchmark(seeds=(11, 13, 17, 19), n_train=12, n_test=6):
    """Compare async ContinuousCognitiveDaemon against synchronous stop-and-wait consolidation."""
    tracker = ExperimentTracker(
        "continuous_daemon_vs_sync",
        seeds=list(seeds),
        hyperparameters={"n_train": n_train, "n_test": n_test},
    )

    fg_ms_async, fg_ms_sync = [], []
    solve_async, solve_sync = [], []
    cons_cycles_async, audit_samples_async = [], []

    for s in seeds:
        # 1. Asynchronous Cloud-Native ContinuousCognitiveDaemon
        with tempfile.TemporaryDirectory() as tmp:
            with UnifiedOrganism(data_root=Path(tmp) / "d", sandbox_root=Path(tmp) / "s", seed=s) as uo:
                st = uo.load_or_init_state()
                with ContinuousCognitiveDaemon(
                    uo,
                    consolidate_interval_s=0.01,
                    audit_interval_s=0.05,
                    research_fn=lambda org: {
                        "episodes": len(org.world_model._episodes),
                        "macros": len(org.world_model._macro_transitions),
                    },
                    research_interval_s=0.10,
                ) as daemon:
                    t_fg = 0.0
                    for ep in range(n_train):
                        env = CausalLabEnv() if ep % 2 == 0 else CatalystLabEnv()
                        t0 = time.perf_counter()
                        res = daemon.run_episode(env, episode_idx=ep, state=st, seed=s * 100 + ep, regime="train")
                        t_fg += (time.perf_counter() - t0) * 1000.0
                        st = res["state"]
                    # Allow final queued consolidation to settle briefly
                    deadline = time.time() + 1.0
                    while daemon.status()["pending_episodes"] > 0 and time.time() < deadline:
                        time.sleep(0.02)
                    dstat = daemon.status()
                    fg_ms_async.append(t_fg / n_train)
                    cons_cycles_async.append(dstat["consolidation_cycles"])
                    audit_samples_async.append(dstat["audit_cycles"])

                wins = 0
                for ep in range(n_test):
                    env = CausalLabEnv() if ep % 2 == 0 else CatalystLabEnv()
                    r = uo.run_episode(env, episode_idx=n_train + ep, state=st, seed=s * 1000 + ep, regime="test")
                    st = r["state"]
                    wins += int(bool(r["solved"]))
                solve_async.append(wins / n_test)

        # 2. Synchronous Stop-and-Wait Baseline (inline consolidate() + calibration_report() after each episode)
        with tempfile.TemporaryDirectory() as tmp:
            with UnifiedOrganism(data_root=Path(tmp) / "d", sandbox_root=Path(tmp) / "s", seed=s) as uo:
                st = uo.load_or_init_state()
                t_fg = 0.0
                for ep in range(n_train):
                    env = CausalLabEnv() if ep % 2 == 0 else CatalystLabEnv()
                    t0 = time.perf_counter()
                    res = uo.run_episode(env, episode_idx=ep, state=st, seed=s * 100 + ep, regime="train")
                    st = res["state"]
                    uo.consolidate()
                    uo.world_model.calibration_report()
                    t_fg += (time.perf_counter() - t0) * 1000.0
                fg_ms_sync.append(t_fg / n_train)

                wins = 0
                for ep in range(n_test):
                    env = CausalLabEnv() if ep % 2 == 0 else CatalystLabEnv()
                    r = uo.run_episode(env, episode_idx=n_train + ep, state=st, seed=s * 1000 + ep, regime="test")
                    st = r["state"]
                    wins += int(bool(r["solved"]))
                solve_sync.append(wins / n_test)

    report = {
        "mean_fg_episode_ms_async": round(sum(fg_ms_async) / len(fg_ms_async), 3),
        "mean_fg_episode_ms_sync": round(sum(fg_ms_sync) / len(fg_ms_sync), 3),
        "paired_fg_latency_ms": _paired_summary(fg_ms_async, fg_ms_sync),
        "solve_rate_async": round(sum(solve_async) / len(solve_async), 4),
        "solve_rate_sync": round(sum(solve_sync) / len(solve_sync), 4),
        "paired_solve_rate": _paired_summary(solve_async, solve_sync),
        "mean_bg_consolidation_cycles": round(sum(cons_cycles_async) / len(cons_cycles_async), 2),
        "mean_bg_audit_samples": round(sum(audit_samples_async) / len(audit_samples_async), 2),
    }
    manifest = tracker.finalize(metrics=report, notes="Colab ContinuousCognitiveDaemon vs synchronous stop-and-wait comparison")
    print(json.dumps({"manifest": str(manifest), "report": report}, indent=2))
    return report


if __name__ == "__main__":
    run_continuous_vs_sync_benchmark()
