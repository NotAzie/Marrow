"""Tier 1 Blind Behavioral Proof (N=20, state reset): epistemic self-awareness accurately enumerates what it does not know."""

import tempfile
import unittest
from pathlib import Path

from marrow.core.rng import Rng
from marrow.runtime.kernel import RuntimeKernel

_ALPH = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _tok(rng, prefix, n=6):
    return prefix + "".join(rng.choice(_ALPH) for _ in range(n))


class TestTier1EpistemicSelfAwareness(unittest.TestCase):
    def test_enumerates_unknowns_across_all_epistemic_stores_20_runs(self):
        passes = 0
        for run_idx in range(20):
            rng = Rng(230_000 + run_idx * 229)
            sym_known = _tok(rng, "sym_", 5).lower()
            sym_ambig = _tok(rng, "amb_", 5).lower()
            sym_unseen = _tok(rng, "unk_", 6).lower()
            key_known = _tok(rng, "metric_", 5)
            key_thin = _tok(rng, "thin_", 5)
            pred_known = _tok(rng, "pcal_", 5)
            pred_thin = _tok(rng, "pthin_", 5)
            auth_dom = _tok(rng, "adom_", 5)
            revoked_dom = _tok(rng, "dom_", 5)
            fact_cue = _tok(rng, "FACT_", 5)
            ver_belief = _tok(rng, "vbel_", 5).lower()
            unv_belief = _tok(rng, "ubel_", 5).lower()
            bad_belief = _tok(rng, "bel_", 5).lower()

            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k1:
                    st = k1.load_or_init_state()
                    for i in range(6):
                        st = k1.ground_observe(st, f"ctx_{i} {sym_known}", f"c_{run_idx}")
                    for i in range(3):
                        st = k1.ground_observe(st, f"a_{i} {sym_ambig}", "safe")
                        st = k1.ground_observe(st, f"b_{i} {sym_ambig}", "hazard")

                    st = k1.uncertainty_observe(st, key_known, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
                    st = k1.uncertainty_observe(st, key_thin, [1.0, 2.0])
                    st = k1.predictive_observe(st, pred_known, [(0.0, 1.0, 0.1) for _ in range(6)])
                    st = k1.predictive_observe(st, pred_thin, [(0.0, 1.0, 0.1) for _ in range(2)])
                    st = k1.calibration_observe(st, auth_dom, [(0.5, i % 2 == 0) for i in range(6)])
                    st = k1.calibration_observe(st, revoked_dom, [(0.92, i % 2 == 0) for i in range(20)])
                    self.assertFalse(k1.domain_authorized(st, revoked_dom))

                    k1.remember_fact(st, f"Protocol {fact_cue} verified nominal", source="core", confidence=0.95)
                    k1.store.upsert_belief({"id": f"bv-{run_idx}", "proposition": f"Claim {ver_belief} holds", "source_id": "s1", "status": "verified"})
                    k1.store.upsert_belief({"id": f"bu-{run_idx}", "proposition": f"Claim {unv_belief} holds", "source_id": "s1", "status": "unverified"})
                    k1.store.upsert_belief({"id": f"bc-{run_idx}", "proposition": f"Claim {bad_belief} holds", "source_id": "s1", "status": "contradicted"})

                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k2:
                    st2 = k2.load_or_init_state()
                    probes = [
                        sym_known, key_known, pred_known, auth_dom, fact_cue, ver_belief,
                        sym_unseen, sym_ambig, key_thin, pred_thin, revoked_dom, unv_belief, bad_belief,
                    ]
                    audit = k2.epistemic_audit(st2, probes, min_evidence=5)
                    self.assertEqual(set(audit["known"]), {sym_known, key_known, pred_known, auth_dom, fact_cue, ver_belief})
                    self.assertEqual(set(audit["unknown"]), {sym_unseen, sym_ambig, key_thin, pred_thin, revoked_dom, unv_belief, bad_belief})
                    self.assertEqual(audit["reasons"][sym_unseen], "unseen")
                    self.assertEqual(audit["reasons"][sym_ambig], "ambiguous_evidence")
                    self.assertEqual(audit["reasons"][key_thin], "under_evidenced")
                    self.assertEqual(audit["reasons"][pred_thin], "under_evidenced")
                    self.assertEqual(audit["reasons"][revoked_dom], "revoked_overconfident")
                    self.assertEqual(audit["reasons"][unv_belief], "under_evidenced")
                    self.assertEqual(audit["reasons"][bad_belief], "contradicted")
                    passes += 1

        self.assertEqual(passes, 20)

    def test_false_positive_guards_and_input_validation(self):
        with tempfile.TemporaryDirectory() as td:
            d_root, s_root = Path(td) / "data", Path(td) / "sbx"
            with RuntimeKernel(d_root, s_root, seed=9) as k:
                st = k.load_or_init_state()
                k.remember_fact(st, "Protocol computing nominal", confidence=0.9)
                k.remember_fact(st, "Lowconf alpha beta", confidence=0.05)
                k.store.upsert_belief({"id": "b1", "proposition": "Claim omega holds", "source_id": "sensor_z", "status": "contradicted"})

                audit = k.epistemic_audit(
                    st,
                    ["compute", "Protocol unknown_xyz", "not computing", "Lowconf alpha", "sensor_z", "dup", "dup"],
                    min_evidence=5,
                )
                self.assertEqual(audit["known"], [])
                self.assertEqual(len(audit["unknown"]), 6)  # deduplicated
                self.assertEqual(k.epistemic_audit(st, [])["unknown"], [])
                for bad_min in (0, -1, True):
                    with self.assertRaises(ValueError):
                        k.epistemic_audit(st, ["x"], min_evidence=bad_min)

    def test_ablation_without_epistemic_awareness_fails_20_runs(self):
        ablation_fails = 0
        for run_idx in range(20):
            rng = Rng(240_000 + run_idx * 101)
            probes = [_tok(rng, "UNK_", 6), _tok(rng, "UNK2_", 6)]
            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k:
                    k._epistemic_awareness_enabled = False
                    st = k.load_or_init_state()
                    audit = k.epistemic_audit(st, probes, min_evidence=5)
                    self.assertEqual(audit["unknown"], [])
                    self.assertEqual(set(audit["known"]), set(probes))
                    ablation_fails += 1
        self.assertEqual(ablation_fails, 20)


if __name__ == "__main__":
    unittest.main()
