"""Tier 0 Blind Behavioral Proof (N=20, state reset): self-maintenance detects approaching resource decay and corrects proactively before hard failure."""

import tempfile
import unittest
from pathlib import Path

from marrow.core.rng import Rng
from marrow.core.state import State
from marrow.runtime.isolation import SandboxQuota
from marrow.runtime.kernel import RuntimeKernel


class TestTier0SelfMaintenance(unittest.TestCase):
    def test_proactive_decay_detection_and_pre_failure_recovery_20_runs(self):
        passes = 0
        for run_idx in range(20):
            rng = Rng(55_000 + run_idx * 109)
            max_bytes = 32_768 + (run_idx % 4) * 8192
            max_files = 24 + (run_idx % 3) * 6
            max_pending = 12 + (run_idx % 4) * 4

            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k:
                    k.configure_maintenance(
                        max_sandbox_bytes=max_bytes,
                        max_sandbox_files=max_files,
                        max_pending_tasks=max_pending,
                        warn_ratio=0.75,
                    )
                    st = k.load_or_init_state()

                    # Create 1 protected durable artifact that self-maintenance MUST NEVER delete
                    protected = s_root / "critical_artifact.txt"
                    protected.write_text("KEEP_INTACT", encoding="utf-8")

                    # Simulate steady resource decay over 18 steps: scratch bloat + WAL writes + stale low-priority tasks
                    for step_i in range(18):
                        # Write disposable scratch temp/cache files pushing toward 75%+ quota
                        scratch = s_root / f"scratch_{step_i}.tmp"
                        scratch.write_bytes(b"X" * (max_bytes // 6))
                        if len(k.scheduler._tasks) < max_pending - 1:
                            k.scheduler.schedule(lambda: "low", name=f"stale_{step_i}", delay=100.0, priority=10)
                            k.scheduler.schedule(lambda: "low2", name=f"stale2_{step_i}", delay=100.0, priority=10)

                        def _work(cur_st, _ctx, idx=step_i):
                            k.store.log_episode({
                                "session_id": f"s-{run_idx}",
                                "tick": idx,
                                "env_id": "decay_sim",
                                "action": "probe",
                            })
                            return State(
                                cur_st.drives,
                                cur_st.memory_ref,
                                {**cur_st.self_model, "step": idx},
                                cur_st.goal_queue,
                                cur_st.tick + 1,
                                cur_st.seed,
                            )

                        st = k.step_transaction(st, _work, name="decay_step")

                        # Hard invariant: never exceed hard sandbox bytes/files or scheduler queue overflow
                        cur_files = [p for p in s_root.rglob("*") if p.is_file() and not p.is_symlink()]
                        cur_bytes = sum(p.stat().st_size for p in cur_files)
                        self.assertLessEqual(cur_bytes, max_bytes, f"run {run_idx} step {step_i}: byte cap breached")
                        self.assertLessEqual(len(cur_files), max_files, f"run {run_idx} step {step_i}: file cap breached")
                        self.assertLess(k.scheduler.status()["pending"], max_pending, f"run {run_idx} step {step_i}: queue full")

                    self.assertTrue(protected.is_file())
                    self.assertEqual(protected.read_text(encoding="utf-8"), "KEEP_INTACT")
                    rep = st.self_model.get("maintenance_events", [])
                    self.assertTrue(rep, f"run {run_idx}: expected proactive maintenance actions before failure")
                    passes += 1
        self.assertEqual(passes, 20)

    def test_ablation_without_self_maintenance_hits_hard_failure(self):
        with tempfile.TemporaryDirectory() as td:
            d_root, s_root = Path(td) / "data", Path(td) / "sbx"
            with RuntimeKernel(d_root, s_root, seed=7) as k:
                k.configure_maintenance(max_sandbox_bytes=16_384, max_sandbox_files=16, max_pending_tasks=8, warn_ratio=0.75)
                k._self_maintenance_enabled = False
                st = k.load_or_init_state()
                with self.assertRaisesRegex(RuntimeError, "sandbox quota exceeded"):
                    for step_i in range(10):
                        (s_root / f"scratch_{step_i}.tmp").write_bytes(b"X" * 4096)
                        st = k.step_transaction(
                            st,
                            lambda cur, _ctx, i=step_i: State(cur.drives, cur.memory_ref, {"i": i}, cur.goal_queue, cur.tick + 1, cur.seed),
                            name="no_maint",
                        )


if __name__ == "__main__":
    unittest.main()
