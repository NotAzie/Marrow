"""Tier 0 Blind Behavioral Proof (N=20, state reset): environmental adaptation recovers optimal action within N<=8 ticks after world rule inversion."""

import tempfile
import unittest
from pathlib import Path

from marrow.core.rng import Rng
from marrow.runtime.kernel import RuntimeKernel

_ALPH = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _rand_tok(rng, prefix, n=5):
    return prefix + "".join(rng.choice(_ALPH) for _ in range(n))


class TestTier0EnvironmentalAdaptation(unittest.TestCase):
    def test_recovers_within_8_ticks_after_world_rule_inversion_20_runs(self):
        passes = 0
        for run_idx in range(20):
            rng = Rng(88_000 + run_idx * 173)
            n_actions = 3 + (run_idx % 3)  # 3, 4, or 5 candidate actions
            actions = [_rand_tok(rng, f"ACT{i}_", 4) for i in range(n_actions)]
            ctx = _rand_tok(rng, "ENV_", 5)

            regime1_best = actions[run_idx % n_actions]
            regime2_best = actions[(run_idx + 1 + (run_idx % (n_actions - 1))) % n_actions]
            self.assertNotEqual(regime1_best, regime2_best)
            pre_ticks = 25 + (run_idx % 12)  # 25..36 ticks in Regime 1

            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k1:
                    st = k1.load_or_init_state()
                    for _ in range(pre_ticks):
                        act = k1.select_adaptive_action(st, ctx, actions)
                        success = (act == regime1_best) if rng.float(0.0, 1.0) < 0.95 else (act != regime1_best)
                        st = k1.adapt_observe(st, ctx, act, success)
                    self.assertEqual(k1.select_adaptive_action(st, ctx, actions), regime1_best)

                # Restart across cold kernel boundary right as world rule inverts!
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k2:
                    st2 = k2.load_or_init_state()
                    recovered_at = None
                    consecutive_optimal = 0
                    for post_t in range(1, 13):
                        act = k2.select_adaptive_action(st2, ctx, actions)
                        if act == regime2_best:
                            consecutive_optimal += 1
                            if recovered_at is None and consecutive_optimal >= 2:
                                recovered_at = post_t - 1
                        else:
                            consecutive_optimal = 0
                        # Deterministic Regime 2 inversion
                        success = act == regime2_best
                        st2 = k2.adapt_observe(st2, ctx, act, success)

                    self.assertIsNotNone(recovered_at, f"run {run_idx}: never recovered regime2_best")
                    self.assertLessEqual(recovered_at, 8, f"run {run_idx}: recovered at tick {recovered_at} > 8")
                    self.assertEqual(k2.select_adaptive_action(st2, ctx, actions), regime2_best)

                    # Verify fresh State on same kernel has zero BOCPD state leakage
                    from marrow.core.state import State as _State
                    fresh_st = _State(st2.drives, st2.memory_ref, {}, [], 0, st2.seed)
                    self.assertEqual(k2.select_adaptive_action(fresh_st, ctx, list(reversed(actions))), actions[-1])
                    passes += 1

        self.assertEqual(passes, 20)

    def test_noisy_regime2_and_false_shift_guard(self):
        # Verify 1-success -> 1-failure does not trigger false world.regime_shift,
        # and 5%-noisy Regime 2 recovers within <= 12 ticks across 20 runs.
        with tempfile.TemporaryDirectory() as td:
            d_root, s_root = Path(td) / "data", Path(td) / "sbx"
            with RuntimeKernel(d_root, s_root, seed=5) as k:
                st = k.load_or_init_state()
                st = k.adapt_observe(st, "CTX", "NOISY", True)
                st = k.adapt_observe(st, "CTX", "NOISY", False)
                self.assertEqual(st.self_model.get("adaptive_shift_tick"), None)

        noisy_passes = 0
        for run_idx in range(20):
            rng = Rng(55_000 + run_idx * 139)
            n_actions = 3 + (run_idx % 3)
            actions = [_rand_tok(rng, f"NACT{i}_", 4) for i in range(n_actions)]
            ctx = _rand_tok(rng, "NENV_", 5)
            r1 = actions[0]
            r2 = actions[1 + (run_idx % (n_actions - 1))]
            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k:
                    st = k.load_or_init_state()
                    for _ in range(25):
                        act = k.select_adaptive_action(st, ctx, actions)
                        st = k.adapt_observe(st, ctx, act, (act == r1) if rng.float(0.0, 1.0) < 0.95 else (act != r1))
                    rec_at = None
                    consec = 0
                    for post_t in range(1, 16):
                        act = k.select_adaptive_action(st, ctx, actions)
                        if act == r2:
                            consec += 1
                            if rec_at is None and consec >= 2:
                                rec_at = post_t - 1
                        else:
                            consec = 0
                        st = k.adapt_observe(st, ctx, act, (act == r2) if rng.float(0.0, 1.0) < 0.95 else (act != r2))
                    self.assertIsNotNone(rec_at, f"noisy run {run_idx}: never recovered")
                    self.assertLessEqual(rec_at, 12, f"noisy run {run_idx}: recovered at {rec_at} > 12")
                    noisy_passes += 1
        self.assertEqual(noisy_passes, 20)

    def test_ablation_without_adaptation_fails_within_8_ticks_20_runs(self):
        ablation_fails = 0
        for run_idx in range(20):
            rng = Rng(99_000 + run_idx * 131)
            actions = [_rand_tok(rng, f"ABL{i}_", 4) for i in range(4)]
            ctx = _rand_tok(rng, "CTX_", 5)
            regime1_best = actions[0]
            regime2_best = actions[1 + (run_idx % 3)]

            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k:
                    k._adaptation_enabled = False
                    st = k.load_or_init_state()
                    for _ in range(30):
                        act = k.select_adaptive_action(st, ctx, actions)
                        st = k.adapt_observe(st, ctx, act, act == regime1_best)
                    self.assertEqual(k.select_adaptive_action(st, ctx, actions), regime1_best)

                    # Rule inverts: static cumulative agent stays stuck on regime1_best for all 8 post-shift ticks
                    picks_after_shift = []
                    for _ in range(8):
                        act = k.select_adaptive_action(st, ctx, actions)
                        picks_after_shift.append(act)
                        st = k.adapt_observe(st, ctx, act, act == regime2_best)
                    self.assertNotIn(regime2_best, picks_after_shift)
                    ablation_fails += 1

        self.assertEqual(ablation_fails, 20)


if __name__ == "__main__":
    unittest.main()
