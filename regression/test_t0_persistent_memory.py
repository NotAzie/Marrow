"""Tier 0 Blind Behavioral Proof (N=20, state reset): persistent memory unprompted recall under >=5,000-tick distraction, SQL LIMIT attacks, stale shorter corrections, deletes, restarts, and native RuntimeKernel behavioral action choice."""

import tempfile
import unittest
from pathlib import Path

from marrow.core.rng import Rng
from marrow.core.state import State
from marrow.runtime.kernel import RuntimeKernel

_ALPH = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _rand_token(rng, prefix, length=6):
    return prefix + "".join(rng.choice(_ALPH) for _ in range(length))


class TestTier0PersistentMemory(unittest.TestCase):
    def test_unprompted_recall_after_5000_ticks_20_blind_runs(self):
        passes = 0
        for run_idx in range(20):
            rng = Rng(30_000 + run_idx * 173)
            anchor_tick = run_idx * 2
            cue = _rand_token(rng, "CUE", 7)
            old_secret = _rand_token(rng, "OLD", 6)
            new_secret = _rand_token(rng, "SEC", 8)
            ambient_boilerplate = "Diagnostic alpha1 beta2 gamma3 delta4 epsilon5 corridor monitoring"

            # Include 80 high-overlap 7-term distractors (enough to saturate SQL LIMIT=60) + 4920 general distractors = 5000!
            heavy_distractors = [
                {
                    "statement": f"{ambient_boilerplate} unit {_rand_token(rng, 'H', 5)}",
                    "tick": anchor_tick + 1 + i,
                    "source": "telemetry",
                    "confidence": 0.99,
                }
                for i in range(80)
            ]
            general_distractors = [
                {
                    "statement": f"Coolant chamber sweep sensor valve {_rand_token(rng, 'G', 6)}",
                    "tick": anchor_tick + 81 + i,
                    "source": "telemetry",
                    "confidence": 0.9,
                }
                for i in range(4920)
            ]

            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k1:
                    st = k1.load_or_init_state()
                    # Deleted noise row verifying FTS trigger leaves zero orphan vocab pollution
                    del_id = k1.remember_fact(st, f"Transient cue {cue} noise XXXXX9", source="temp")
                    self.assertTrue(k1.store.delete_fact(del_id))
                    self.assertEqual(
                        k1.store._conn.execute("SELECT COUNT(*) FROM memory_facts_fts WHERE id = ?", (del_id,)).fetchone()[0],
                        0,
                    )

                    # Verbose high-confidence stale fact at anchor_tick
                    k1.remember_fact(
                        st,
                        f"Diagnostic Chamber {cue} alloy protocol corridor requires stabilizer {old_secret}",
                        source="field_log",
                        confidence=0.95,
                    )
                    # Shorter, LOWER-confidence negated correction at anchor_tick + 50 (BEFORE all 5000 distractors -> age >= 5050!)
                    st = State(st.drives, st.memory_ref, dict(st.self_model), list(st.goal_queue), anchor_tick + 50, st.seed)
                    k1.remember_fact(
                        st,
                        f"Warning: {cue} corroded, do not apply {old_secret}; use {new_secret}",
                        source="correction_log",
                        confidence=0.80,
                    )

                    # Include 5 very recent `df=5` "calibration" distractors at tick=5090..5094 (Breaker Rev 3 bug #1!)
                    recent_rare_distractors = [
                        {
                            "statement": f"Calibration check on auxiliary bus {_rand_token(rng, 'B', 5)}",
                            "tick": anchor_tick + 5090 + j,
                            "source": "telemetry",
                            "confidence": 0.99,
                        }
                        for j in range(5)
                    ]
                    k1.store.record_facts_batch(heavy_distractors + general_distractors + recent_rare_distractors)
                    st = State(st.drives, st.memory_ref, dict(st.self_model), list(st.goal_queue), anchor_tick + 5100, st.seed)
                    k1._write_state(st)

                # Restart #1: cold kernel reload; ambient text mixes heavy overlap + 70 timestamp floods + recent df=5 "Calibration check" + late cue
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k2:
                    st2 = k2.load_or_init_state()
                    ts_flood = " ".join(f"ts_20261207{i:04d}" for i in range(70))
                    ambient = f"{ambient_boilerplate} Calibration check {ts_flood} alloy protocol entering sector {cue}"
                    st2 = k2.perceive(st2, ambient)

                # Restart #2: verify 2PC-committed perceive state survives reboot, preserves age_ticks >= 5000, AND picks non-negated SEC_NEW!
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k3:
                    st3 = k3.load_or_init_state()
                    recs = st3.self_model.get("spontaneous_recollections", [])
                    self.assertTrue(recs, f"run {run_idx}: no persisted recollections")
                    self.assertIn(new_secret, recs[0]["statement"], f"run {run_idx}: got {recs[0]}")
                    self.assertGreaterEqual(recs[0]["age_ticks"], 5000)
                    chosen = k3.memory_assisted_action(
                        st3,
                        [f"apply {old_secret}", f"use {new_secret}", "abort_noop"],
                        default_action="abort_noop",
                    )
                    self.assertEqual(chosen, f"use {new_secret}")
                    passes += 1
        self.assertEqual(passes, 20)

    def test_morphological_inflection_recall(self):
        with tempfile.TemporaryDirectory() as td:
            d_root, s_root = Path(td) / "data", Path(td) / "sbx"
            with RuntimeKernel(d_root, s_root, seed=1) as k:
                st = k.load_or_init_state()
                k.remember_fact(st, "Reactor pump leaks whenever valve closes rapidly", source="manual")
                k.store.record_facts_batch([
                    {"statement": f"Corridor sensor check {i} normal", "tick": 10 + i, "source": "log"}
                    for i in range(200)
                ])
                st = State(st.drives, st.memory_ref, st.self_model, st.goal_queue, 5100, st.seed)
                st = k.perceive(st, "Inspecting leaking valves on pumps")
                recs = st.self_model["spontaneous_recollections"]
                self.assertIn("Reactor pump leaks", recs[0]["statement"])

    def test_ablation_without_spontaneous_fts_recall_regresses(self):
        with tempfile.TemporaryDirectory() as td:
            d_root, s_root = Path(td) / "data", Path(td) / "sbx"
            with RuntimeKernel(d_root, s_root, seed=42) as k1:
                st = k1.load_or_init_state()
                k1.store.record_fact("Chamber ABL889X alloy requires SEC9981", tick=1, source="log")
                k1.store.record_facts_batch([
                    {"statement": f"Chamber DIST{i} alloy requires VAL{i}", "tick": 2 + i, "source": "log"}
                    for i in range(200)
                ])
                st = State(st.drives, st.memory_ref, st.self_model, st.goal_queue, 5001, st.seed)
                k1._write_state(st)

            with RuntimeKernel(d_root, s_root, seed=42) as k2:
                st2 = k2.load_or_init_state()
                k2._spontaneous_recall_enabled = False
                st2 = k2.perceive(st2, "Routine entry into chamber ABL889X sector")
                chosen = k2.memory_assisted_action(
                    st2, ["apply SEC9981", "abort_noop"], default_action="abort_noop"
                )
                self.assertEqual(chosen, "abort_noop")


if __name__ == "__main__":
    unittest.main()
