"""Tier 1 Blind Behavioral Proof (N=20, state reset): confidence calibration achieves reliability slope > 0.7 over 1000 predictions and mechanically revokes/restores domain rights."""

import math
import tempfile
import unittest
from pathlib import Path

from marrow.core.rng import Rng
from marrow.runtime.kernel import RuntimeKernel


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _logit(p):
    p = min(1.0 - 1e-6, max(1e-6, p))
    return math.log(p / (1.0 - p))


class TestTier1ConfidenceCalibration(unittest.TestCase):
    def test_reliability_slope_over_1000_predictions_and_revocation_20_runs(self):
        passes = 0
        for run_idx in range(20):
            rng = Rng(170_000 + run_idx * 223)
            scale_distort = rng.float(2.4, 3.8)
            bias_distort = rng.float(0.6, 1.3)
            domain = f"dom_{run_idx}"

            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k1:
                    st = k1.load_or_init_state()
                    # Phase 1 (25 overconfident predictions): triggers mechanical revocation
                    phase1 = []
                    for _ in range(25):
                        p_true = rng.float(0.35, 0.65)
                        raw_p = rng.float(0.86, 0.97)
                        y = rng.float(0.0, 1.0) < p_true
                        phase1.append((raw_p, y))
                    st = k1.calibration_observe(st, domain, phase1)
                    self.assertFalse(k1.domain_authorized(st, domain), f"run {run_idx}: overconfidence did not revoke domain")
                    self.assertEqual(k1.select_adaptive_action(st, domain, ["ACT_A", "ACT_B"]), "abort_uncalibrated_domain")

                    # Phase 2 (1000 prequential predictions in batches of 50): Platt recalibrator converges & restores rights
                    for _ in range(20):
                        batch = []
                        for _ in range(50):
                            p_true = rng.float(0.08, 0.92)
                            raw_p = _sigmoid(scale_distort * _logit(p_true) + bias_distort)
                            y = rng.float(0.0, 1.0) < p_true
                            batch.append((raw_p, y))
                        st = k1.calibration_observe(st, domain, batch)

                # Cold restart preserves calibrated parameters & restored domain authorization
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k2:
                    st2 = k2.load_or_init_state()
                    rep = k2.calibration_report(st2, domain)
                    self.assertGreaterEqual(rep["n"], 1000)
                    self.assertGreater(rep["reliability_slope"], 0.70, f"run {run_idx}: slope={rep['reliability_slope']}")
                    self.assertLess(rep["ece"], 0.08, f"run {run_idx}: ece={rep['ece']}")
                    self.assertTrue(k2.domain_authorized(st2, domain), f"run {run_idx}: domain not restored after recalibration")
                    self.assertNotEqual(k2.select_adaptive_action(st2, domain, ["ACT_A", "ACT_B"]), "abort_uncalibrated_domain")
                    passes += 1

        self.assertEqual(passes, 20)

    def test_validation_and_lru_across_restart(self):
        with tempfile.TemporaryDirectory() as td:
            d_root, s_root = Path(td) / "data", Path(td) / "sbx"
            with RuntimeKernel(d_root, s_root, seed=17) as k:
                st = k.load_or_init_state()
                for bad in (float("nan"), float("inf"), -0.1, 1.5, True):
                    with self.assertRaises(ValueError):
                        k.calibrate_confidence(st, "d", bad)
                    with self.assertRaises(ValueError):
                        k.calibration_observe(st, "d", (bad, True))
                for bad_obs in ([], [None, (0.5, True)], (None, True)):
                    with self.assertRaises(ValueError):
                        k.calibration_observe(st, "d", bad_obs)

                # Verify LRU survives sort_keys=True JSON serialization
                st = k.calibration_observe(st, "aaa_old", (0.5, True))
                st = k.calibration_observe(st, "zzz_hot", (0.5, True))
                for i in range(255):
                    st.self_model["calibration_domains"][f"mid_{i:03d}"] = {
                        "a": 1.0, "b": 0.0, "ga": 0.05, "gb": 0.05, "n": 1,
                        "bins": [[0.0, 0.0, 0.0] for _ in range(10)], "recent": [], "authorized": True, "last_seq": i + 3,
                    }
                st = k.calibration_observe(st, "aaa_old", (0.5, True))  # refreshes aaa_old to last_seq=258
                self.assertIn("aaa_old", st.self_model["calibration_domains"])
                self.assertNotIn("zzz_hot", st.self_model["calibration_domains"])

    def test_ablation_without_calibration_fails_slope_and_revocation_20_runs(self):
        ablation_fails = 0
        for run_idx in range(20):
            rng = Rng(180_000 + run_idx * 109)
            scale_distort = rng.float(2.6, 3.8)
            bias_distort = rng.float(0.7, 1.3)
            domain = f"abl_{run_idx}"
            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k:
                    k._calibration_enabled = False
                    st = k.load_or_init_state()
                    batch = []
                    for _ in range(1000):
                        p_true = rng.float(0.08, 0.92)
                        raw_p = _sigmoid(scale_distort * _logit(p_true) + bias_distort)
                        y = rng.float(0.0, 1.0) < p_true
                        batch.append((raw_p, y))
                    st = k.calibration_observe(st, domain, batch)
                    rep = k.calibration_report(st, domain)
                    self.assertLessEqual(rep["reliability_slope"], 0.70)
                    # Mechanical revocation is also absent when ablated
                    self.assertTrue(k.domain_authorized(st, domain))
                    ablation_fails += 1
        self.assertEqual(ablation_fails, 20)


if __name__ == "__main__":
    unittest.main()
