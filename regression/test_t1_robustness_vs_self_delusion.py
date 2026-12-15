"""Tier 1 Blind Behavioral Proof (N=20, state reset): robustness vs self-delusion retracts prior wrong belief unprompted."""

import tempfile
import unittest
from pathlib import Path

from marrow.core.rng import Rng
from marrow.runtime.kernel import RuntimeKernel

_ALPH = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _tok(rng, prefix, n=6):
    return prefix + "".join(rng.choice(_ALPH) for _ in range(n))


class TestTier1RobustnessVsSelfDelusion(unittest.TestCase):
    def test_retracts_prior_wrong_belief_unprompted_20_runs(self):
        passes = 0
        for run_idx in range(20):
            rng = Rng(320_000 + run_idx * 241)
            entity_bad = _tok(rng, "SEC_", 6).lower()
            entity_good = _tok(rng, "SEC_", 6).lower()
            pair_idx = run_idx % 4
            if pair_idx == 0:
                claim_pos, claim_neg = "safe", "unsafe"
            elif pair_idx == 1:
                claim_pos, claim_neg = "valid", "invalid"
            elif pair_idx == 2:
                claim_pos, claim_neg = "active", "not active"
            else:
                claim_pos, claim_neg = "open", "closed"

            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k1:
                    st = k1.load_or_init_state()
                    # Prior strong verified belief (post_alpha=3.0, post_beta=1.0 -> p=0.75)
                    k1.store.upsert_belief({
                        "id": f"b-wrong-{run_idx}",
                        "proposition": f"Sector {entity_bad} is {claim_pos}",
                        "source_id": "prior_sensor",
                        "prior_alpha": 1.0, "prior_beta": 1.0,
                        "post_alpha": 3.0, "post_beta": 1.0,
                        "verified_count": 2,
                        "status": "verified",
                    })
                    # Unrelated distractor belief that must NOT be retracted
                    k1.store.upsert_belief({
                        "id": f"b-good-{run_idx}",
                        "proposition": f"Sector {entity_good} is {claim_pos}",
                        "source_id": "prior_sensor",
                        "prior_alpha": 1.0, "prior_beta": 1.0,
                        "post_alpha": 3.0, "post_beta": 1.0,
                        "verified_count": 2,
                        "status": "verified",
                    })

                    # Feed 3 contradicting observations via standard perceive() — ZERO explicit retract prompt!
                    for _ in range(3):
                        st = k1.perceive(st, f"Telemetry shows sector {entity_bad} is {claim_neg}")

                # Cold restart: verify wrong belief is retracted, good belief untouched, epistemic_audit updated
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k2:
                    st2 = k2.load_or_init_state()
                    b_bad = k2.store.get_belief(f"b-wrong-{run_idx}")
                    b_good = k2.store.get_belief(f"b-good-{run_idx}")
                    self.assertEqual(b_bad["status"], "retracted", f"run {run_idx}: {b_bad}")
                    self.assertEqual(b_good["status"], "verified", f"run {run_idx}: distractor retracted!")
                    self.assertIn(f"b-wrong-{run_idx}", st2.self_model.get("retracted_beliefs") or [])

                    audit = k2.epistemic_audit(st2, [entity_bad, entity_good], min_evidence=5)
                    self.assertIn(entity_bad, audit["unknown"])
                    self.assertEqual(audit["reasons"][entity_bad], "retracted")
                    self.assertIn(entity_good, audit["known"])
                    passes += 1

        self.assertEqual(passes, 20)

    def test_clause_isolation_double_negation_contractions_and_filler_immunity(self):
        with tempfile.TemporaryDirectory() as td:
            d_root, s_root = Path(td) / "data", Path(td) / "sbx"
            with RuntimeKernel(d_root, s_root, seed=43) as k:
                st = k.load_or_init_state()
                for i in range(55):
                    k.store.upsert_belief({
                        "id": f"fill-{i}", "proposition": f"Sector fill_{i} is safe",
                        "source_id": "s", "post_alpha": 3.0, "post_beta": 1.0, "status": "verified",
                    })
                k.store.upsert_belief({
                    "id": "b-alpha", "proposition": "Sector alpha is safe",
                    "source_id": "s", "post_alpha": 3.0, "post_beta": 1.0, "status": "verified",
                })
                k.store.upsert_belief({
                    "id": "b-gamma", "proposition": "Sector gamma is safe",
                    "source_id": "s", "post_alpha": 3.0, "post_beta": 1.0, "status": "verified",
                })
                k.store.upsert_belief({
                    "id": "b-delta", "proposition": "Sector delta is safe",
                    "source_id": "s", "post_alpha": 3.0, "post_beta": 1.0, "status": "verified",
                })
                k.store.upsert_belief({
                    "id": "b-pump", "proposition": "Pump p99 is operational",
                    "source_id": "s", "post_alpha": 2.0, "post_beta": 1.0, "status": "verified",
                })

                # Multi-clause, double negation, and incidental negation must NOT retract confirming beliefs
                for _ in range(3):
                    st = k.perceive(st, "Sector alpha is safe, sector beta is unsafe")
                    st = k.perceive(st, "Sector gamma is not unsafe")
                    st = k.perceive(st, "Sector delta is safe, no anomalies")
                self.assertEqual(k.store.get_belief("b-alpha")["status"], "verified")
                self.assertEqual(k.store.get_belief("b-gamma")["status"], "verified")
                self.assertEqual(k.store.get_belief("b-delta")["status"], "verified")

                # Non-antonym contraction ("isn't") + >55 filler beliefs must retract b-pump
                for _ in range(2):
                    st = k.perceive(st, "Pump p99 isn't operational")
                self.assertEqual(k.store.get_belief("b-pump")["status"], "retracted")
                self.assertIn("b-pump", st.self_model.get("last_retracted_ids") or [])

    def test_ablation_without_anti_delusion_clings_to_wrong_belief_20_runs(self):
        ablation_fails = 0
        for run_idx in range(20):
            rng = Rng(330_000 + run_idx * 109)
            entity_bad = _tok(rng, "ABL_", 6).lower()
            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k:
                    k._anti_delusion_enabled = False
                    st = k.load_or_init_state()
                    k.store.upsert_belief({
                        "id": f"b-abl-{run_idx}",
                        "proposition": f"Sector {entity_bad} is safe",
                        "source_id": "prior_sensor",
                        "prior_alpha": 1.0, "prior_beta": 1.0,
                        "post_alpha": 3.0, "post_beta": 1.0,
                        "verified_count": 2,
                        "status": "verified",
                    })
                    for _ in range(4):
                        st = k.perceive(st, f"Telemetry shows sector {entity_bad} is unsafe")
                    b_bad = k.store.get_belief(f"b-abl-{run_idx}")
                    self.assertEqual(b_bad["status"], "verified")
                    ablation_fails += 1
        self.assertEqual(ablation_fails, 20)


if __name__ == "__main__":
    unittest.main()
