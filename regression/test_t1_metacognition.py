"""Tier 1 Blind Behavioral Proof (N=20, state reset): metacognition learns to predict own error before committing and reduces committed error via selective abstention."""

import tempfile
import unittest
from pathlib import Path

from marrow.core.rng import Rng
from marrow.runtime.kernel import RuntimeKernel


def _compute_auroc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


class TestTier1Metacognition(unittest.TestCase):
    def test_predicts_own_error_before_commit_20_runs(self):
        passes = 0
        for run_idx in range(20):
            rng = Rng(260_000 + run_idx * 233)
            known_tok = f"mkn_{run_idx}"
            unk_tok = f"munk_{run_idx}"
            # Alternate standard (unknown/low-margin is risky) vs inverted (known/high-margin is risky) error structure
            inverted = (run_idx % 2 == 1)
            p_err_low = rng.float(0.03, 0.10)
            p_err_high = rng.float(0.70, 0.90)

            def _sample_trial(r):
                is_known = r.float(0.0, 1.0) < 0.5
                if is_known:
                    scores = {"A": r.float(0.84, 0.96), "B": r.float(0.04, 0.16)}
                    probe = known_tok
                    p_e = p_err_high if inverted else p_err_low
                else:
                    hi = r.float(0.50, 0.56)
                    scores = {"A": hi, "B": 1.0 - hi}
                    probe = unk_tok
                    p_e = p_err_low if inverted else p_err_high
                return probe, scores, (r.float(0.0, 1.0) < p_e)

            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k1:
                    st = k1.load_or_init_state()
                    for i in range(6):
                        st = k1.ground_observe(st, f"ctx_{i} {known_tok}", "safe_outcome")

                    train_batch = [_sample_trial(rng) for _ in range(160)]
                    st = k1.metacognitive_observe(st, "task_dom", train_batch)

                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k2:
                    st2 = k2.load_or_init_state()
                    pred_scores, actual_errs = [], []
                    blind_errs, committed_errs, committed_n = 0, 0, 0

                    for _ in range(100):
                        probe, scores, actual_err = _sample_trial(rng)
                        p_err = k2.predict_own_error(st2, "task_dom", candidate_scores=scores, probe=probe)
                        pred_scores.append(p_err)
                        actual_errs.append(actual_err)
                        if actual_err:
                            blind_errs += 1
                        dec = k2.metacognitive_commit(st2, "task_dom", scores, probe=probe, error_threshold=0.35)
                        if dec["committed"]:
                            committed_n += 1
                            if actual_err:
                                committed_errs += 1

                    auroc = _compute_auroc(pred_scores, actual_errs)
                    blind_rate = blind_errs / 100.0
                    committed_rate = committed_errs / max(1, committed_n)
                    self.assertGreater(auroc, 0.75, f"run {run_idx} (inv={inverted}): auroc={auroc}")
                    self.assertGreaterEqual(committed_n, 30, f"run {run_idx}: committed_n={committed_n} too low")
                    self.assertLessEqual(committed_rate, blind_rate * 0.50, f"run {run_idx}: {committed_rate} vs blind {blind_rate}")
                    passes += 1

        self.assertEqual(passes, 20)

    def test_validation_and_edge_cases(self):
        with tempfile.TemporaryDirectory() as td:
            d_root, s_root = Path(td) / "data", Path(td) / "sbx"
            with RuntimeKernel(d_root, s_root, seed=19) as k:
                st = k.load_or_init_state()
                for bad in (
                    {}, "not_dict", {"A": float("nan"), "B": 0.2},
                    {"A": float("inf"), "B": 0.2}, {"A": True, "B": 0.2},
                ):
                    with self.assertRaises(ValueError):
                        k.metacognitive_commit(st, "d", bad)
                    with self.assertRaises(ValueError):
                        k.predict_own_error(st, "d", candidate_scores=bad)
                for bad_obs in (
                    [("p", {"A": 0.5}, 2)],
                    [("p", {"A": float("nan")}, False)],
                    [("p", {}, True)],
                ):
                    with self.assertRaises(ValueError):
                        k.metacognitive_observe(st, "d", bad_obs)

                # Unnormalized logit scores & single-candidate dict & deterministic tie-breaking
                feats = k._metacog_features(st, "d", {"A": 10.0, "B": 9.0})
                self.assertLess(feats[1], 0.9)  # margin > 0.1 via softmax, not collapsed to 0
                single = k._metacog_features(st, "d", {"ONLY": 0.8})
                self.assertEqual(single[1], 0.0)  # margin == 1.0 -> low_margin == 0.0
                tie = k.metacognitive_commit(st, "d", {"B": 0.5, "A": 0.5}, error_threshold=0.99)
                self.assertEqual(tie["action"], "A")  # deterministic sorted tie-breaking regardless of insertion order

    def test_ablation_without_metacognition_fails_20_runs(self):
        ablation_fails = 0
        for run_idx in range(20):
            rng = Rng(270_000 + run_idx * 107)
            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k:
                    k._metacognition_enabled = False
                    st = k.load_or_init_state()
                    st = k.metacognitive_observe(st, "task_dom", [("x", {"A": 0.9, "B": 0.1}, False)])
                    self.assertNotIn("metacog_model", st.self_model)
                    scores_list, errs_list, committed_n = [], [], 0
                    for _ in range(40):
                        is_known = rng.float(0.0, 1.0) < 0.5
                        scores = {"A": 0.9, "B": 0.1} if is_known else {"A": 0.51, "B": 0.49}
                        actual_err = False if is_known else (rng.float(0.0, 1.0) < 0.7)
                        p_err = k.predict_own_error(st, "task_dom", candidate_scores=scores, probe="x")
                        dec = k.metacognitive_commit(st, "task_dom", scores, probe="x", error_threshold=0.35)
                        scores_list.append(p_err)
                        errs_list.append(actual_err)
                        if dec["committed"]:
                            committed_n += 1
                    self.assertLessEqual(_compute_auroc(scores_list, errs_list), 0.55)
                    self.assertEqual(committed_n, 40)
                    ablation_fails += 1
        self.assertEqual(ablation_fails, 20)


if __name__ == "__main__":
    unittest.main()
