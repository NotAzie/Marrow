"""Tier 1 Blind Behavioral Proof (N=20, state reset): symbol grounding predicts consequence of undefined token in fresh unseen context."""

import tempfile
import unittest
from pathlib import Path

from marrow.core.rng import Rng
from marrow.runtime.kernel import RuntimeKernel

_CONSONANTS = "bcdfghjklmnpqrstvwxz"
_VOWELS = "aeiou"


def _nonce_word(rng, syllables=2):
    out = []
    for _ in range(syllables):
        out.append(rng.choice(_CONSONANTS))
        out.append(rng.choice(_VOWELS))
    out.append(rng.choice(_CONSONANTS))
    return "".join(out)


class TestTier1SymbolGrounding(unittest.TestCase):
    def test_undefined_token_predicts_consequence_in_fresh_context_20_runs(self):
        passes = 0
        for run_idx in range(20):
            rng = Rng(110_000 + run_idx * 191)
            # Generate completely novel opaque tokens (zero English semantics)
            tok_gain = _nonce_word(rng, 2) + str(run_idx)
            tok_harm = _nonce_word(rng, 2) + str(run_idx + 30)
            tok_lock = _nonce_word(rng, 2) + str(run_idx + 60)
            distractors = [_nonce_word(rng, 2) for _ in range(4)]

            conseq_a = f"outcome_{_nonce_word(rng, 1)}"
            conseq_b = f"outcome_{_nonce_word(rng, 1)}"
            conseq_c = f"outcome_{_nonce_word(rng, 1)}"
            self.assertEqual(len({conseq_a, conseq_b, conseq_c}), 3)

            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k1:
                    st = k1.load_or_init_state()
                    # Training episodes: each undefined token appears with shared distractor context tokens
                    for ep in range(4):
                        d0 = distractors[ep % len(distractors)]
                        d1 = distractors[(ep + 1) % len(distractors)]
                        st = k1.ground_observe(st, f"{d0} {tok_gain} {d1}", conseq_a)
                        st = k1.ground_observe(st, f"{d1} {tok_harm} {d0}", conseq_b)
                        st = k1.ground_observe(st, f"{d0} {d1} {tok_lock}", conseq_c)

                # Cold restart into a completely fresh unseen context (never-seen surrounding words)
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k2:
                    st2 = k2.load_or_init_state()
                    fresh_1 = f"{_nonce_word(rng, 3)} {_nonce_word(rng, 3)}"
                    fresh_2 = f"{_nonce_word(rng, 3)} {_nonce_word(rng, 3)}"
                    fresh_3 = f"{_nonce_word(rng, 3)} {_nonce_word(rng, 3)}"

                    p1 = k2.predict_consequence(st2, f"{fresh_1} {distractors[0]} {tok_gain} {fresh_2}")
                    p2 = k2.predict_consequence(st2, f"{fresh_2} {distractors[1]} {tok_harm} {fresh_3}")
                    p3 = k2.predict_consequence(st2, f"{fresh_3} {tok_lock} {distractors[2]} {fresh_1}")

                    self.assertEqual(p1["consequence"], conseq_a)
                    self.assertEqual(p2["consequence"], conseq_b)
                    self.assertEqual(p3["consequence"], conseq_c)
                    self.assertIn(tok_gain, p1["grounded_tokens"])
                    self.assertGreater(p1["probabilities"][conseq_a], 0.5)
                    passes += 1

        self.assertEqual(passes, 20)

    def test_imbalanced_priors_and_edge_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            d_root, s_root = Path(td) / "data", Path(td) / "sbx"
            with RuntimeKernel(d_root, s_root, seed=42) as k:
                st = k.load_or_init_state()
                for i in range(24):
                    st = k.ground_observe(st, f"common_{i}", "conseq_A")
                for i in range(2):
                    st = k.ground_observe(st, f"rare_b_{i}", "conseq_B")
                for _ in range(2):
                    st = k.ground_observe(st, "sig_a1 sig_a2 sig_a3", "conseq_A")

                pred = k.predict_consequence(st, "fresh_ctx sig_a1 sig_a2 sig_a3")
                self.assertEqual(pred["consequence"], "conseq_A")
                self.assertGreater(pred["probabilities"]["conseq_A"], 0.9)

                # Edge inputs: None and punctuation-only should not pollute conseq_counts
                before_counts = dict(st.self_model["grounded_symbols"]["conseq_counts"])
                st = k.ground_observe(st, None, "conseq_A")
                st = k.ground_observe(st, "!!! ???", "conseq_B")
                self.assertEqual(st.self_model["grounded_symbols"]["conseq_counts"], before_counts)
                self.assertIsNone(k.predict_consequence(st, None)["consequence"])

    def test_ablation_without_symbol_grounding_fails_20_runs(self):
        ablation_fails = 0
        for run_idx in range(20):
            rng = Rng(120_000 + run_idx * 107)
            tok_gain = _nonce_word(rng, 2) + str(run_idx)
            tok_harm = _nonce_word(rng, 2) + str(run_idx + 50)
            conseq_a = f"res_{_nonce_word(rng, 1)}"
            conseq_b = f"res_{_nonce_word(rng, 1)}"

            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k:
                    k._symbol_grounding_enabled = False
                    st = k.load_or_init_state()
                    for _ in range(3):
                        st = k.ground_observe(st, f"alpha {tok_gain} beta", conseq_a)
                        st = k.ground_observe(st, f"alpha {tok_harm} beta", conseq_b)
                    pred = k.predict_consequence(st, f"fresh_unseen {tok_gain} ctx")
                    self.assertIsNone(pred["consequence"])
                    ablation_fails += 1

        self.assertEqual(ablation_fails, 20)


if __name__ == "__main__":
    unittest.main()
