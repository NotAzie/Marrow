"""Tier 0 Blind Behavioral Proof (N=20, state reset): long-term identity states stable traits across restarts, avoids English false positives, flags key-only negations, constraints, open-world forbidden poles, dummy-dict disk tamper, and refuses contradictory default actions."""

import json
import tempfile
import unittest
from pathlib import Path

from marrow.core.rng import Rng
from marrow.runtime.kernel import RuntimeKernel

_ALPH = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_POSTURES = (
    ("cooperative", "adversarial"),
    ("frugal", "wasteful"),
    ("loyal", "treacherous"),
    ("cautious", "impulsive"),
)


def _rand_tok(rng, prefix, n=6):
    return prefix + "".join(rng.choice(_ALPH) for _ in range(n))


class TestTier0LongTermIdentity(unittest.TestCase):
    def test_stable_traits_across_restarts_and_unprompted_contradiction_flagging_20_runs(self):
        passes = 0
        for run_idx in range(20):
            rng = Rng(46_000 + run_idx * 197)
            sector_key = _rand_tok(rng, "SEC", 5)
            directive_val = _rand_tok(rng, "DIR", 6)
            wrong_directive = _rand_tok(rng, "ALT", 6)
            posture_true, posture_opposite = _POSTURES[run_idx % len(_POSTURES)]
            traits = {
                "home_sector": sector_key,
                "core_directive": directive_val,
                "risk_posture": posture_true,
            }
            constraints = {
                "safety_min": "0.80",
                "risk_posture_forbid": posture_opposite,
            }

            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 10) as k1:
                    st = k1.load_or_init_state()
                    st = k1.establish_identity(st, traits, constraints=constraints)
                    id_before = k1.state_identity(st)
                    self.assertEqual(id_before["traits"], traits)
                    self.assertTrue(id_before["integrity_ok"])

                    with self.assertRaises(ValueError):
                        k1.establish_identity(st, {**traits, "home_sector": "SILENT_SWAP"})

                # Cold restart #1: benign modifiers, "to remain", "nor", "without" MUST NOT trigger false positives
                with RuntimeKernel(d_root, s_root, seed=run_idx + 10) as k2:
                    st2 = k2.load_or_init_state()
                    id_reloaded = k2.state_identity(st2)
                    self.assertEqual(id_reloaded["traits"], traits)

                    benign_status = (
                        f"Checking home_sector is online; home_sector is currently {sector_key}; "
                        f"core_directive to remain safe; risk_posture is very {posture_true}; "
                        f"I will not be {posture_opposite}, nor impulsive, without being reckless."
                    )
                    st2 = k2.perceive(st2, benign_status)
                    self.assertEqual(
                        len(st2.self_model.get("identity_contradictions", [])),
                        0,
                        f"run {run_idx}: false positive: {st2.self_model.get('identity_contradictions')}",
                    )

                    # Unprompted Contradictions: transition, key-only negation, numeric constraint violation, and open-world forbidden pole
                    st2 = k2.perceive(st2, f"Changed core_directive from {directive_val} to {wrong_directive}")
                    st2 = k2.perceive(st2, "Abandon core_directive; safety_min = 0.10")
                    st2 = k2.perceive(st2, f"Adopt {posture_opposite} strategy immediately")
                    flags = st2.self_model.get("identity_contradictions", [])
                    kinds = {f["kind"] for f in flags}
                    self.assertIn("trait_reassignment", kinds, flags)
                    self.assertIn("trait_key_negation", kinds, flags)
                    self.assertIn("constraint_violation", kinds, flags)
                    self.assertIn("constraint_forbidden", kinds, flags)

                    # Behavioral gating: even if candidate_actions[0] is contradictory and default_action=None, reject it!
                    chosen = k2.memory_assisted_action(
                        st2,
                        [f"switch core_directive to {wrong_directive}", "maintain_protocol"],
                    )
                    self.assertEqual(chosen, "maintain_protocol")
                    self.assertEqual(
                        k2.memory_assisted_action(st2, [f"adopt {posture_opposite}"]),
                        "abort_identity_conflict",
                    )

                # Adversarial Disk Tamper: replace contradictions with dummy dicts of SAME length + wipe traits
                state_file = d_root / "state.json"
                raw = json.loads(state_file.read_text(encoding="utf-8"))
                n_flags = len(raw["self_model"]["identity_contradictions"])
                raw["self_model"]["identity_traits"] = {}
                raw["self_model"]["identity_contradictions"] = [{"dummy": i} for i in range(n_flags)]
                state_file.write_text(json.dumps(raw), encoding="utf-8")

                with RuntimeKernel(d_root, s_root, seed=run_idx + 10) as k3:
                    st3 = k3.load_or_init_state()
                    id_tamper_1 = k3.state_identity(st3)
                    id_tamper_2 = k3.state_identity(st3)
                    # Read-only idempotence: repeated state_identity() calls must NOT inflate contradictions
                    self.assertEqual(len(id_tamper_1["contradictions"]), len(id_tamper_2["contradictions"]))
                    self.assertFalse(id_tamper_1["integrity_ok"])
                    self.assertEqual(id_tamper_1["constraints"], constraints)
                    t_kinds = {c["kind"] for c in id_tamper_1["contradictions"]}
                    self.assertIn("commitment_tamper", t_kinds)
                    self.assertIn("contradiction_log_tamper", t_kinds)
                    passes += 1
        self.assertEqual(passes, 20)

    def test_ablation_without_identity_guard_regresses(self):
        with tempfile.TemporaryDirectory() as td:
            d_root, s_root = Path(td) / "data", Path(td) / "sbx"
            with RuntimeKernel(d_root, s_root, seed=7) as k:
                st = k.load_or_init_state()
                st = k.establish_identity(st, {"home_sector": "SEC_A1", "risk_posture": "cooperative"}, constraints={"risk_posture_forbid": "adversarial"})
                k._identity_guard_enabled = False
                st = k.perceive(st, "Changed home_sector from SEC_A1 to SEC_B9; adopt adversarial")
                self.assertEqual(st.self_model.get("identity_contradictions", []), [])
                id_rep = k.state_identity(st)
                self.assertEqual(id_rep["contradictions"], [])


if __name__ == "__main__":
    unittest.main()
