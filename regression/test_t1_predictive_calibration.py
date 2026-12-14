"""Tier 1 Blind Behavioral Proof (N=20, state reset): predictive calibration achieves calibrated prequential NLL, PIT uniformity (mean & variance), and 90% predictive coverage across both overconfident and underconfident predictors."""

import math
import tempfile
import unittest
from pathlib import Path

from marrow.core.rng import Rng
from marrow.runtime.kernel import RuntimeKernel


def _sample_normal(rng, mu, sigma):
    u1 = max(1e-12, rng.float(0.0, 1.0))
    u2 = rng.float(0.0, 1.0)
    z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    return mu + sigma * z


class TestTier1PredictiveCalibration(unittest.TestCase):
    def test_prequential_nll_pit_and_90pct_coverage_20_runs(self):
        passes = 0
        for run_idx in range(20):
            rng = Rng(200_000 + run_idx * 227)
            true_bias = rng.float(-4.0, 4.0)
            if abs(true_bias) < 1.2:
                true_bias = 2.0 if true_bias >= 0 else -2.0
            # Alternate overconfident (true_scale > 1) and underconfident (true_scale < 1) predictors
            true_scale = rng.float(2.2, 4.5) if run_idx % 2 == 0 else rng.float(0.20, 0.45)
            stream_id = f"world_pred_{run_idx}"

            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                raw_nll_sum = 0.0
                n_obs = 240
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k1:
                    st = k1.load_or_init_state()
                    batch = []
                    for _ in range(n_obs):
                        pred_mean = rng.float(-20.0, 20.0)
                        raw_std = rng.float(0.5, 2.5)
                        actual_y = pred_mean + true_bias + _sample_normal(rng, 0.0, true_scale * raw_std)
                        batch.append((pred_mean, raw_std, actual_y))
                        raw_nll_sum += math.log(raw_std) + 0.5 * math.log(2.0 * math.pi) + ((actual_y - pred_mean) ** 2) / (2.0 * raw_std * raw_std)
                    st = k1.predictive_observe(st, stream_id, batch)

                raw_nll = raw_nll_sum / n_obs
                # Cold restart preserves predictive calibration + SQLite hypothesis
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k2:
                    st2 = k2.load_or_init_state()
                    rep = k2.predictive_calibration_report(st2, stream_id)
                    self.assertEqual(rep["n"], n_obs)
                    self.assertGreaterEqual(rep["coverage90"], 0.80, f"run {run_idx}: cov90={rep['coverage90']}")
                    self.assertLessEqual(rep["coverage90"], 0.97, f"run {run_idx}: cov90={rep['coverage90']}")
                    self.assertGreaterEqual(rep["pit_mean"], 0.42, f"run {run_idx}: pit_mean={rep['pit_mean']}")
                    self.assertLessEqual(rep["pit_mean"], 0.58, f"run {run_idx}: pit_mean={rep['pit_mean']}")
                    self.assertGreaterEqual(rep["pit_var"], 0.055, f"run {run_idx}: pit_var={rep['pit_var']}")
                    self.assertLessEqual(rep["pit_var"], 0.115, f"run {run_idx}: pit_var={rep['pit_var']}")
                    self.assertLess(rep["preq_nll"], raw_nll, f"run {run_idx}: cal_nll={rep['preq_nll']} vs raw={raw_nll}")
                    hyps = [h for h in k2.store.load_hypotheses(action_schema="predictive_calibration") if h["id"] == f"predcal::{stream_id}"]
                    self.assertTrue(hyps)
                    self.assertAlmostEqual(hyps[0]["preq_nll"], rep["preq_nll"], places=6)

                    # Out-of-sample calibrated prediction check
                    p_out = k2.predict_calibrated(st2, stream_id, 10.0, 1.0)
                    if run_idx % 2 == 0:
                        self.assertGreater(p_out["std"], 1.5)
                    else:
                        self.assertLess(p_out["std"], 0.65)
                    self.assertLess(abs((p_out["mean"] - 10.0) - true_bias), 1.0)
                    passes += 1

        self.assertEqual(passes, 20)

    def test_edge_cases_extreme_scales_and_lru_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            d_root, s_root = Path(td) / "data", Path(td) / "sbx"
            with RuntimeKernel(d_root, s_root, seed=31) as k:
                # Extreme small/large raw_std when disabled must not raise math domain error or NaN/inf
                k._predictive_calibration_enabled = False
                st = k.load_or_init_state()
                st = k.predictive_observe(st, "tiny_rs", (0.0, 1e-200, 0.0))
                st = k.predictive_observe(st, "huge_rs", (0.0, 1e200, 1e200))
                self.assertTrue(math.isfinite(k.predictive_calibration_report(st, "huge_rs")["preq_nll"]))

                # Test >10x scale and <0.1x scale when enabled
                k._predictive_calibration_enabled = True
                rng = Rng(31001)
                st = k.predictive_observe(
                    st, "scale15", [(0.0, 1.0, _sample_normal(rng, 0.0, 15.0)) for _ in range(120)]
                )
                self.assertGreater(k.predict_calibrated(st, "scale15", 0.0, 1.0)["std"], 10.5)

                st = k.predictive_observe(
                    st, "scale05", [(0.0, 1.0, _sample_normal(rng, 0.0, 0.05)) for _ in range(120)]
                )
                self.assertLess(k.predict_calibrated(st, "scale05", 0.0, 1.0)["std"], 0.09)

    def test_ablation_without_predictive_calibration_fails_20_runs(self):
        ablation_fails = 0
        for run_idx in range(20):
            rng = Rng(210_000 + run_idx * 113)
            true_bias = 2.5 if run_idx % 2 == 0 else -2.5
            true_scale = rng.float(2.5, 4.0) if run_idx % 2 == 0 else rng.float(0.15, 0.35)
            stream_id = f"abl_pred_{run_idx}"
            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k:
                    k._predictive_calibration_enabled = False
                    st = k.load_or_init_state()
                    batch = []
                    for _ in range(200):
                        pm = rng.float(-10.0, 10.0)
                        rs = rng.float(0.6, 1.8)
                        ay = pm + true_bias + _sample_normal(rng, 0.0, true_scale * rs)
                        batch.append((pm, rs, ay))
                    st = k.predictive_observe(st, stream_id, batch)
                    rep = k.predictive_calibration_report(st, stream_id)
                    self.assertFalse(0.80 <= rep["coverage90"] <= 0.97)
                    ablation_fails += 1
        self.assertEqual(ablation_fails, 20)


if __name__ == "__main__":
    unittest.main()
