"""Tier 1 Blind Behavioral Proof (N=20, state reset): uncertainty estimation emits calibrated intervals, not point guesses."""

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


class TestTier1UncertaintyEstimation(unittest.TestCase):
    def test_calibrated_intervals_and_monotonicity_20_runs(self):
        passes = 0
        for run_idx in range(20):
            rng = Rng(140_000 + run_idx * 211)
            true_mu = rng.float(-50.0, 50.0)
            true_sigma = rng.float(1.5, 8.0)
            true_p = rng.float(0.15, 0.85)

            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                mean_covered = 0
                pred_covered = 0
                prop_covered = 0
                n_trials = 100
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k1:
                    for t in range(n_trials):
                        st = k1.load_or_init_state()
                        key = f"trial_{t}"
                        # Incremental 2-call Welford update (4 + 4 = 8 samples)
                        st = k1.uncertainty_observe(st, key, [_sample_normal(rng, true_mu, true_sigma) for _ in range(4)])
                        st = k1.uncertainty_observe(st, key, [_sample_normal(rng, true_mu, true_sigma) for _ in range(4)])
                        ci_mean = k1.estimate_interval(st, key, confidence=0.90, target="mean")
                        ci_next = k1.estimate_interval(st, key, confidence=0.90, target="next")
                        self.assertGreater(ci_mean["hi"], ci_mean["lo"])
                        self.assertGreater(ci_next["hi"] - ci_next["lo"], ci_mean["hi"] - ci_mean["lo"])
                        if ci_mean["lo"] <= true_mu <= ci_mean["hi"]:
                            mean_covered += 1
                        y_next = _sample_normal(rng, true_mu, true_sigma)
                        if ci_next["lo"] <= y_next <= ci_next["hi"]:
                            pred_covered += 1

                        b_key = f"bern_{t}"
                        bern_batch = [1.0 if rng.float(0.0, 1.0) < true_p else 0.0 for _ in range(30)]
                        st = k1.uncertainty_observe(st, b_key, bern_batch)
                        ci_prop = k1.estimate_interval(st, b_key, confidence=0.90, target="proportion")
                        if ci_prop["lo"] <= true_p <= ci_prop["hi"]:
                            prop_covered += 1

                    # Width monotonicity: n=50 < n=5, and high_sigma > low_sigma
                    st_m = k1.load_or_init_state()
                    st_m = k1.uncertainty_observe(st_m, "small_n", [_sample_normal(rng, 0.0, 2.0) for _ in range(5)])
                    st_m = k1.uncertainty_observe(st_m, "large_n", [_sample_normal(rng, 0.0, 2.0) for _ in range(50)])
                    st_m = k1.uncertainty_observe(st_m, "high_var", [_sample_normal(rng, 0.0, 9.0) for _ in range(20)])
                    st_m = k1.uncertainty_observe(st_m, "low_var", [_sample_normal(rng, 0.0, 0.8) for _ in range(20)])

                    w_small = k1.estimate_interval(st_m, "small_n", 0.90, target="mean")
                    w_large = k1.estimate_interval(st_m, "large_n", 0.90, target="mean")
                    self.assertLess(w_large["hi"] - w_large["lo"], w_small["hi"] - w_small["lo"])

                    w_hi = k1.estimate_interval(st_m, "high_var", 0.90, target="mean")
                    w_lo = k1.estimate_interval(st_m, "low_var", 0.90, target="mean")
                    self.assertGreater(w_hi["hi"] - w_hi["lo"], w_lo["hi"] - w_lo["lo"])

                mean_cov = mean_covered / n_trials
                pred_cov = pred_covered / n_trials
                prop_cov = prop_covered / n_trials
                for label, cov in (("mean", mean_cov), ("next", pred_cov), ("proportion", prop_cov)):
                    self.assertGreaterEqual(cov, 0.80, f"run {run_idx}: {label}_cov={cov}")
                    self.assertLessEqual(cov, 0.99, f"run {run_idx}: {label}_cov={cov}")

                # Cold restart preserves interval state
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k2:
                    st2 = k2.load_or_init_state()
                    ci_b = k2.estimate_interval(st2, "bern_0", confidence=0.90, target="proportion")
                    self.assertGreaterEqual(ci_b["lo"], 0.0)
                    self.assertLessEqual(ci_b["hi"], 1.0)
                    self.assertGreater(ci_b["hi"], ci_b["lo"])
                    passes += 1

        self.assertEqual(passes, 20)

    def test_edge_cases_and_lru_eviction(self):
        with tempfile.TemporaryDirectory() as td:
            d_root, s_root = Path(td) / "data", Path(td) / "sbx"
            with RuntimeKernel(d_root, s_root, seed=11) as k:
                st = k.load_or_init_state()
                # Spaced key parity + df=2 extreme confidence (no ZeroDivisionError)
                st = k.uncertainty_observe(st, " spaced ", [1.0, 2.0, 3.0])
                ci_ext = k.estimate_interval(st, " spaced ", confidence=1.0 - 1e-16, target="mean")
                self.assertTrue(ci_ext["calibrated"])
                self.assertTrue(math.isfinite(ci_ext["lo"]) and math.isfinite(ci_ext["hi"]))

                # Small-scale data (<1e-6) and constant m2=0 (no artificial 1e-12 floor)
                st = k.uncertainty_observe(st, "tiny", [1e-8, 2e-8, 3e-8, 4e-8])
                ci_tiny = k.estimate_interval(st, "tiny", confidence=0.90, target="mean")
                self.assertLess(ci_tiny["hi"] - ci_tiny["lo"], 1e-7)

                st = k.uncertainty_observe(st, "const", [5.0, 5.0, 5.0])
                ci_const = k.estimate_interval(st, "const", confidence=0.90, target="mean")
                self.assertEqual(ci_const["lo"], 5.0)
                self.assertEqual(ci_const["hi"], 5.0)

                # Non-binary inputs reject target="proportion"
                with self.assertRaises(ValueError):
                    k.estimate_interval(st, "const", target="proportion")

                # True LRU: hot_key refreshed at i=500 survives 512 pad keys
                st = k.uncertainty_observe(st, "hot_key", [1.0, 2.0])
                for i in range(512):
                    if i == 500:
                        st = k.uncertainty_observe(st, "hot_key", [3.0])
                    # Mutate stats dict directly for pad keys in one final transaction to avoid 512 checkpoints
                    st.self_model["uncertainty_stats"][f"pad_{i}"] = {"n": 2, "mean": 0.0, "m2": 1.0, "succ": 0.0, "bin_n": 0}
                st = k.uncertainty_observe(st, "final_pad", [1.0, 2.0])
                self.assertTrue(k.estimate_interval(st, "hot_key", 0.90, "mean")["calibrated"])

    def test_ablation_without_uncertainty_emits_point_guesses_20_runs(self):
        ablation_fails = 0
        for run_idx in range(20):
            rng = Rng(150_000 + run_idx * 103)
            true_mu = rng.float(-10.0, 10.0)
            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k:
                    k._uncertainty_enabled = False
                    covered = 0
                    for t in range(20):
                        st = k.load_or_init_state()
                        st = k.uncertainty_observe(st, f"m_{t}", [_sample_normal(rng, true_mu, 2.0) for _ in range(10)])
                        ci = k.estimate_interval(st, f"m_{t}", confidence=0.90, target="mean")
                        self.assertEqual(ci["lo"], ci["hi"])
                        if ci["lo"] <= true_mu <= ci["hi"]:
                            covered += 1
                    self.assertEqual(covered / 20.0, 0.0)
                    ablation_fails += 1
        self.assertEqual(ablation_fails, 20)


if __name__ == "__main__":
    unittest.main()
