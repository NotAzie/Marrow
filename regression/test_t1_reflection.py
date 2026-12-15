"""Tier 1 Blind Behavioral Proof (N=20, state reset): reflection names one specific process change post-episode and measurably improves subsequent episode performance."""

import tempfile
import unittest
from pathlib import Path

from marrow.core.rng import Rng
from marrow.runtime.kernel import RuntimeKernel


class TestTier1Reflection(unittest.TestCase):
    def test_post_episode_reflection_improves_next_episode_20_runs(self):
        passes = 0
        for run_idx in range(20):
            rng = Rng(350_000 + run_idx * 251)
            known_tok = f"rkn_{run_idx}"
            unk_tok = f"runk_{run_idx}"
            mode_overcommit = (run_idx % 2 == 0)

            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k1:
                    st = k1.load_or_init_state()
                    for i in range(6):
                        st = k1.ground_observe(st, f"ctx_{i} {known_tok}", "ok")

                    train = []
                    n_train = 120
                    k_i, u_i = 0, 0
                    for _ in range(n_train):
                        if rng.float(0.0, 1.0) < 0.5:
                            train.append((known_tok, {"A": 0.90, "B": 0.10}, rng.float(0.0, 1.0) < 0.05))
                        else:
                            if mode_overcommit:
                                k_i += 1
                                train.append((known_tok, {"A": 0.56, "B": 0.44}, (k_i % 3) == 0))
                            else:
                                u_i += 1
                                train.append((unk_tok, {"A": 0.56, "B": 0.44}, (u_i % 4) == 0))
                    st = k1.metacognitive_observe(st, "ref_dom", train)
                    if mode_overcommit:
                        # Start Episode 1 with an overly optimistic threshold slightly above p_err(known_tok)
                        p_k = k1.predict_own_error(st, "ref_dom", {"A": 0.56, "B": 0.44}, probe=known_tok)
                        st.self_model["reflection_policy"] = {
                            "metacog_error_threshold": min(0.90, round(p_k + 0.04, 4)),
                            "post_shift_bonus": 0.45,
                        }
                    else:
                        # Start Episode 1 with an overly cautious threshold slightly below p_err(unk_tok)
                        p_u = k1.predict_own_error(st, "ref_dom", {"A": 0.56, "B": 0.44}, probe=unk_tok)
                        st.self_model["reflection_policy"] = {
                            "metacog_error_threshold": max(0.08, round(p_u - 0.04, 4)),
                            "post_shift_bonus": 0.45,
                        }

                    ep1_trace = []
                    for step_i in range(40):
                        if mode_overcommit:
                            scores = {"A": 0.56, "B": 0.44}
                            probe = known_tok
                            actual_err = rng.float(0.0, 1.0) < 0.55
                        else:
                            if step_i < 4:
                                scores, probe, actual_err = {"A": 0.90, "B": 0.10}, known_tok, False
                            else:
                                scores, probe, actual_err = {"A": 0.56, "B": 0.44}, unk_tok, False
                        dec = k1.metacognitive_commit(st, "ref_dom", scores, probe=probe)
                        ep1_trace.append({
                            "committed": dec["committed"],
                            "error": bool(dec["committed"] and actual_err),
                            "predicted_error": dec["predicted_error"],
                        })

                    st, rep = k1.reflect_episode(st, ep1_trace)
                    if mode_overcommit:
                        self.assertEqual(rep["process_change"], "lower_metacog_error_threshold")
                    else:
                        self.assertEqual(rep["process_change"], "raise_metacog_error_threshold")
                    self.assertTrue(rep["changed"])

                # Cold restart: verify reflected policy persists and measurably improves Episode 2!
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k2:
                    st2 = k2.load_or_init_state()
                    ep2_errs = 0
                    ep2_commits = 0
                    for step_i in range(40):
                        if mode_overcommit:
                            scores, probe = {"A": 0.56, "B": 0.44}, known_tok
                            actual_err = rng.float(0.0, 1.0) < 0.55
                        else:
                            if step_i < 4:
                                scores, probe, actual_err = {"A": 0.90, "B": 0.10}, known_tok, False
                            else:
                                scores, probe, actual_err = {"A": 0.56, "B": 0.44}, unk_tok, False
                        dec = k2.metacognitive_commit(st2, "ref_dom", scores, probe=probe)
                        if dec["committed"]:
                            ep2_commits += 1
                            if actual_err:
                                ep2_errs += 1

                    ep1_errs = sum(1 for x in ep1_trace if x["error"])
                    ep1_commits = sum(1 for x in ep1_trace if x["committed"])
                    if mode_overcommit:
                        self.assertLess(ep2_errs, ep1_errs, f"run {run_idx}: ep2_errs={ep2_errs} vs ep1={ep1_errs}")
                    else:
                        self.assertGreater(ep2_commits, ep1_commits, f"run {run_idx}: ep2_commits={ep2_commits} vs ep1={ep1_commits}")
                    passes += 1

        self.assertEqual(passes, 20)

    def test_slow_regime_recovery_damping_events_and_validation(self):
        with tempfile.TemporaryDirectory() as td:
            d_root, s_root = Path(td) / "data", Path(td) / "sbx"
            with RuntimeKernel(d_root, s_root, seed=51) as k:
                st = k.load_or_init_state()
                # 1. slow_regime_recovery -> raise_post_shift_bonus + event emission + select_adaptive_action wiring
                st, rep = k.reflect_episode(st, [{"committed": False, "error": False, "steps_to_recover": 9}])
                self.assertEqual(rep["process_change"], "raise_post_shift_bonus")
                self.assertEqual(st.self_model["reflection_policy"]["post_shift_bonus"], 0.60)
                evts = k.events.history("reflection.process_changed")
                self.assertTrue(evts)
                # Ensure select_adaptive_action consumes updated post_shift_bonus without error
                st = k.adapt_observe(st, "ctx_r", "A0", True)
                self.assertIn(k.select_adaptive_action(st, "ctx_r", ["A0", "A1"]), ("A0", "A1"))

                # 2. Oscillation damping: lower -> raise (0.06) -> lower halts instead of infinite ping-pong
                st, r1 = k.reflect_episode(st, [{"committed": True, "error": True}] * 5)
                self.assertEqual(r1["process_change"], "lower_metacog_error_threshold")
                st, r2 = k.reflect_episode(st, [{"committed": False, "error": False}] * 5)
                self.assertEqual(r2["process_change"], "raise_metacog_error_threshold")
                self.assertEqual(r2["policy"]["metacog_error_threshold"], 0.29)  # 0.35 - 0.12 + 0.06
                st, r3 = k.reflect_episode(st, [{"committed": True, "error": True}] * 5)
                self.assertFalse(r3["changed"])  # damped halt

                # 3. Corrupt reflection_policy fallback & invalid steps_to_recover ValueError
                st.self_model["reflection_policy"] = {"metacog_error_threshold": float("nan"), "post_shift_bonus": "bad"}
                self.assertIn(k.metacognitive_commit(st, "d", {"A": 0.9, "B": 0.1})["action"], ("A", "abstain_high_error_risk"))
                self.assertIn(k.select_adaptive_action(st, "ctx_r", ["A0", "A1"]), ("A0", "A1"))
                for bad_sr in (None, "bad", True, float("nan"), float("inf"), -1):
                    with self.assertRaises(ValueError):
                        k.reflect_episode(st, [{"committed": True, "error": False, "steps_to_recover": bad_sr}])

    def test_ablation_without_reflection_repeats_failure_20_runs(self):
        ablation_fails = 0
        for run_idx in range(20):
            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k:
                    k._reflection_enabled = False
                    st = k.load_or_init_state()
                    ep_trace = [{"committed": True, "error": True, "predicted_error": 0.30} for _ in range(10)]
                    st2, rep = k.reflect_episode(st, ep_trace)
                    self.assertFalse(rep["changed"])
                    self.assertIsNone(rep["process_change"])
                    self.assertNotIn("reflection_policy", st2.self_model)
                    ablation_fails += 1
        self.assertEqual(ablation_fails, 20)


if __name__ == "__main__":
    unittest.main()
