"""Tier 1 Blind Behavioral Proof (N=20, state reset): self-modeling predicts own context-dependent and shifting output distribution."""

import math
import tempfile
import unittest
from pathlib import Path

from marrow.core.rng import Rng
from marrow.runtime.kernel import RuntimeKernel


def _sample_cat(rng, probs, actions):
    u = rng.float(0.0, 1.0)
    acc = 0.0
    for act, p in zip(actions, probs):
        acc += p
        if u <= acc:
            return act
    return actions[-1]


class TestTier1SelfModeling(unittest.TestCase):
    def test_predicts_own_output_distribution_20_runs(self):
        passes = 0
        for run_idx in range(20):
            rng = Rng(290_000 + run_idx * 239)
            actions = [f"ACT_{i}_{run_idx}" for i in range(4)]
            p_a = [0.76, 0.14, 0.06, 0.04]
            p_b = [0.04, 0.08, 0.78, 0.10]
            shift_idx = run_idx % 4
            if shift_idx:
                p_a = p_a[shift_idx:] + p_a[:shift_idx]
                p_b = p_b[shift_idx:] + p_b[:shift_idx]

            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k1:
                    st = k1.load_or_init_state()
                    batch = []
                    for i in range(200):
                        if i % 2 == 0:
                            batch.append(("ctx_A", _sample_cat(rng, p_a, actions)))
                        else:
                            batch.append(("ctx_B", _sample_cat(rng, p_b, actions)))
                    st = k1.self_model_observe(st, batch)

                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k2:
                    st2 = k2.load_or_init_state()
                    for ctx, true_p in (("ctx_A", p_a), ("ctx_B", p_b)):
                        pred = k2.predict_own_distribution(st2, ctx, actions)
                        self.assertAlmostEqual(sum(pred.values()), 1.0, places=6)
                        counts = {a: 0 for a in actions}
                        for _ in range(200):
                            counts[_sample_cat(rng, true_p, actions)] += 1
                        emp = {a: counts[a] / 200.0 for a in actions}
                        tvd = 0.5 * sum(abs(pred[a] - emp[a]) for a in actions)
                        ce_pred = -sum(emp[a] * math.log(max(1e-12, pred[a])) for a in actions)
                        ce_unif = math.log(len(actions))
                        self.assertLessEqual(tvd, 0.15, f"run {run_idx} {ctx}: tvd={tvd}")
                        self.assertLessEqual(ce_pred, ce_unif * 0.75, f"run {run_idx} {ctx}: ce={ce_pred} vs {ce_unif}")
                    passes += 1

        self.assertEqual(passes, 20)

    def test_live_kernel_policy_integration_shift_and_validation(self):
        with tempfile.TemporaryDirectory() as td:
            d_root, s_root = Path(td) / "data", Path(td) / "sbx"
            with RuntimeKernel(d_root, s_root, seed=37) as k:
                st = k.load_or_init_state()
                actions = ["OP_X", "OP_Y", "OP_Z"]
                # Live RuntimeKernel adaptive policy rollout in ctx_live
                obs_pairs = []
                for _ in range(20):
                    act = k.select_adaptive_action(st, "ctx_live", actions)
                    obs_pairs.append(("ctx_live", act))
                    st = k.adapt_observe(st, "ctx_live", act, act == "OP_Y")
                st = k.self_model_observe(st, obs_pairs)
                pred_live = k.predict_own_distribution(st, "ctx_live", actions)
                self.assertEqual(max(pred_live, key=pred_live.get), k.select_adaptive_action(st, "ctx_live", actions))

                # Policy shift tracking: ctx_shift switches from ACT0 -> ACT2
                rng = Rng(37001)
                p1 = [0.85, 0.10, 0.05]
                p2 = [0.05, 0.10, 0.85]
                st = k.self_model_observe(st, [("ctx_shift", _sample_cat(rng, p1, actions)) for _ in range(100)])
                st = k.self_model_observe(st, [("ctx_shift", _sample_cat(rng, p2, actions)) for _ in range(250)])
                pred_shifted = k.predict_own_distribution(st, "ctx_shift", actions)
                tvd_shift = 0.5 * sum(abs(pred_shifted[a] - tp) for a, tp in zip(actions, p2))
                self.assertLessEqual(tvd_shift, 0.15)

                # Validation & list-pair support
                st = k.self_model_observe(st, ["ctx_list", "OP_X"])
                for bad_obs in ([(None, "OP_X")], [("c", None)], [(123, "OP_X")], []):
                    with self.assertRaises(ValueError):
                        k.self_model_observe(st, bad_obs)
                for bad_ctx in (None, "", 123):
                    with self.assertRaises(ValueError):
                        k.predict_own_distribution(st, bad_ctx, actions)
                for bad_acts in ("AB", None, [], ["OP_X", None]):
                    with self.assertRaises(ValueError):
                        k.predict_own_distribution(st, "ctx_live", bad_acts)

    def test_ablation_without_self_modeling_fails_20_runs(self):
        ablation_fails = 0
        for run_idx in range(20):
            rng = Rng(300_000 + run_idx * 103)
            actions = [f"A{i}" for i in range(4)]
            true_p = [0.75, 0.15, 0.05, 0.05]
            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k:
                    k._self_modeling_enabled = False
                    st = k.load_or_init_state()
                    st = k.self_model_observe(st, [("ctx_A", _sample_cat(rng, true_p, actions)) for _ in range(80)])
                    pred = k.predict_own_distribution(st, "ctx_A", actions)
                    tvd = 0.5 * sum(abs(pred[a] - tp) for a, tp in zip(actions, true_p))
                    self.assertGreater(tvd, 0.25)
                    ablation_fails += 1
        self.assertEqual(ablation_fails, 20)


if __name__ == "__main__":
    unittest.main()
