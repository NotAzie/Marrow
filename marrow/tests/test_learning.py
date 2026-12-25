"""Comprehensive unit, ablation, adversarial, shift, 2PC integration, and benchmark tests for Phase 6 Learning."""

import json
import math
import tempfile
import time
import unittest
from pathlib import Path

from marrow.core.rng import Rng
from marrow.learning.continual import ContinualLearner, SelfImprovingLearner
from marrow.learning.cortex import LearningCortex
from marrow.learning.interactive import (
    ActiveQuerySelector,
    ActorCriticLearner,
    AttributeZeroShotLearner,
    DAggerImitationLearner,
    InterventionalCausalLearner,
    MasteryCurriculumScheduler,
    PrototypicalFewShotLearner,
    TemporalDifferenceLearner,
)
from marrow.learning.parametric import (
    ContrastivePredictiveLearner,
    MLPNetwork,
    OnlineLinearLearner,
    ReptileMetaLearner,
    SharedTrunkMultitaskLearner,
    StreamingKMeans,
)
from marrow.runtime.kernel import RuntimeKernel


class TestParametricSSLTransferMeta(unittest.TestCase):
    def test_mlp_solves_xor_while_linear_stays_at_chance(self):
        xor_data = [
            ([-1.0, -1.0], 0),
            ([-1.0, 1.0], 1),
            ([1.0, -1.0], 1),
            ([1.0, 1.0], 0),
        ]
        lin = OnlineLinearLearner(2, output_dim=1, task="classification", lr=0.2)
        mlp = MLPNetwork(2, hidden_dim=8, output_dim=1, task="classification", lr=0.2, seed=7)
        for _ in range(180):
            for x, y in xor_data:
                lin.step(x, y)
                mlp.step(x, y)
        lin_ev = lin.evaluate(xor_data)
        mlp_ev = mlp.evaluate(xor_data)
        self.assertLessEqual(lin_ev["accuracy"], 0.75)
        self.assertEqual(mlp_ev["accuracy"], 1.0)
        self.assertLess(mlp_ev["loss"], 0.15)

        for bad in (float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                mlp.step([bad, 1.0], 1)

    def test_unsupervised_kmeans_clustering_purity(self):
        centers = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]
        rng = Rng(11)
        samples = []
        true_lbls = []
        for cid, ctr in enumerate(centers):
            for _ in range(15):
                samples.append([c + rng.float(-0.2, 0.2) for c in ctr])
                true_lbls.append(cid)
        km = StreamingKMeans(n_clusters=3, dim=3, lr=0.25, seed=11)
        fit_rep = km.fit(samples, epochs=6)
        self.assertLess(fit_rep["mse"], 0.2)
        # Check bijection purity between discovered clusters and true clusters.
        assigned = [km.assign(s)[0] for s in samples]
        self.assertEqual(len({assigned[0], assigned[15], assigned[30]}), 3)
        for g in range(3):
            block = assigned[g * 15 : (g + 1) * 15]
            self.assertEqual(len(set(block)), 1)

    def test_self_supervised_cpc_enables_downstream_linear_probe(self):
        # Two unlabeled latent sequence regimes A (clockwise 2D basis) vs B (counter-shifted).
        seqs = []
        for s in range(6):
            base = float(s) * 0.05
            seq_a = [[1.0 + base, 0.0, -1.0, 0.0], [0.0, 1.0 + base, 0.0, -1.0], [-1.0 - base, 0.0, 1.0, 0.0]]
            seq_b = [[0.0, 0.0, 1.0 + base, 1.0], [0.0, 0.0, -1.0 - base, 1.0], [1.0, 0.0, 0.0, -1.0 - base]]
            seqs.extend([seq_a, seq_b])
        cpc = ContrastivePredictiveLearner(obs_dim=4, latent_dim=4, lr=0.08, seed=17)
        loss_init = cpc.fit_sequences(seqs, epochs=1, seed=1)
        loss_end = cpc.fit_sequences(seqs, epochs=25, seed=2)
        self.assertLess(loss_end, loss_init)

        probe = OnlineLinearLearner(4, output_dim=1, task="classification", lr=0.2)
        probe_data = [(cpc.encode(seqs[0][0]), 0), (cpc.encode(seqs[0][1]), 0), (cpc.encode(seqs[1][0]), 1), (cpc.encode(seqs[1][1]), 1)]
        for _ in range(30):
            probe.fit_epoch(probe_data)
        self.assertGreaterEqual(probe.evaluate(probe_data)["accuracy"], 0.75)

    def test_multitask_shared_trunk_and_positive_forward_transfer(self):
        # Shared informative feature is x0; x1..x3 are noise/nuisance. Pretraining on Tasks A & B transfers to C!
        rng = Rng(5)

        def _make_task(sign_flip, n=24):
            out = []
            for i in range(n):
                x0 = 1.0 if i % 2 == 0 else -1.0
                vec = [x0, rng.float(-0.2, 0.2), rng.float(-0.2, 0.2), rng.float(-0.2, 0.2)]
                y = (1 if x0 > 0 else 0) ^ (1 if sign_flip else 0)
                out.append((vec, y))
            return out

        t_a = _make_task(False)
        t_b = _make_task(True)
        t_c_train = _make_task(False, n=6)
        t_c_eval = _make_task(False, n=20)

        mt = SharedTrunkMultitaskLearner(input_dim=4, hidden_dim=6, lr=0.1, seed=17)
        mt.register_task("task_a")
        mt.register_task("task_b")
        for _ in range(15):
            for xa, ya in t_a:
                mt.step("task_a", xa, ya)
            for xb, yb in t_b:
                mt.step("task_b", xb, yb)
        self.assertGreaterEqual(mt.evaluate("task_a", t_a)["accuracy"], 0.90)
        self.assertGreaterEqual(mt.evaluate("task_b", t_b)["accuracy"], 0.90)

        # Transfer frozen pretrained trunk to novel Task C in 4 quick head updates vs fresh trunk with 4 updates.
        mt.register_task("task_c")
        fresh = SharedTrunkMultitaskLearner(input_dim=4, hidden_dim=6, lr=0.1, seed=99)
        fresh.register_task("task_c")
        for _ in range(4):
            for xc, yc in t_c_train:
                mt.step("task_c", xc, yc, freeze_trunk=True)
                fresh.step("task_c", xc, yc, freeze_trunk=True)
        self.assertGreaterEqual(
            mt.evaluate("task_c", t_c_eval)["accuracy"],
            fresh.evaluate("task_c", t_c_eval)["accuracy"],
        )

    def test_reptile_meta_learning_adapts_faster_than_unadapted_init(self):
        # Task family: rotated 2D linear boundary across angles; evaluate 3-step adaptation on held-out angle!
        def _task_batch(angle, n=12):
            ca, sa = math.cos(angle), math.sin(angle)
            pts = []
            for i in range(n):
                ang = (2.0 * math.pi * i) / float(n)
                x = [math.cos(ang), math.sin(ang)]
                y = 1 if (ca * x[0] + sa * x[1]) >= 0.0 else 0
                pts.append((x, y))
            return pts

        meta = ReptileMetaLearner(input_dim=2, hidden_dim=6, output_dim=1, meta_lr=0.4, inner_lr=0.25, inner_steps=6, seed=17)
        angles = [0.2, 0.5, 0.8, 1.1]
        for _ in range(25):
            meta.meta_step([_task_batch(a) for a in angles])

        held_out = _task_batch(0.65, n=16)
        support = held_out[:6]
        adapted_meta = meta.adapt(support, steps=6, lr=0.3)

        scratch = MLPNetwork(2, hidden_dim=6, output_dim=1, lr=0.3, seed=123)
        for s_idx in range(6):
            x, y = support[s_idx % len(support)]
            scratch.step(x, y)

        self.assertLess(adapted_meta.evaluate(held_out)["loss"], scratch.evaluate(held_out)["loss"])


class TestInteractiveCausalCurriculumActive(unittest.TestCase):
    def test_td_lambda_and_actor_critic_learn_2step_mdp_control(self):
        # 2-step chain MDP: step 0 selects action matching state[0], step 1 selects action matching goal[1] for reward +1.
        td = TemporalDifferenceLearner(n_actions=2, feature_dim=3, lr=0.2, gamma=0.95, trace_decay=0.6, epsilon=0.1, seed=7)
        ac = ActorCriticLearner(n_actions=2, feature_dim=3, actor_lr=0.15, critic_lr=0.2, gamma=0.95, seed=7)

        def _run_episode(agent, explore=True):
            rng = Rng(agent.steps + 1)
            target = rng.choice([0, 1])
            s0 = [1.0 if target == 0 else -1.0, 0.0, 1.0]
            a0 = agent.act(s0, explore=explore)
            r0 = 0.2 if a0 == target else -0.2
            s1 = [0.0, 1.0 if target == 1 else -1.0, 1.0]
            if explore:
                if isinstance(agent, TemporalDifferenceLearner):
                    a1 = agent.act(s1, explore=True)
                    agent.update(s0, a0, r0, next_x=s1, next_action=a1, done=False)
                else:
                    agent.step(s0, a0, r0, next_x=s1, done=False)
                    a1 = agent.act(s1, explore=True)
            else:
                a1 = agent.act(s1, explore=False)
            r1 = 1.0 if (a0 == target and a1 == (1 - target)) else 0.0
            if explore:
                if isinstance(agent, TemporalDifferenceLearner):
                    agent.update(s1, a1, r1, done=True)
                else:
                    agent.step(s1, a1, r1, done=True)
            return r0 + r1

        for _ in range(160):
            _run_episode(td, explore=True)
            _run_episode(ac, explore=True)

        td_ret = sum(_run_episode(td, explore=False) for _ in range(20)) / 20.0
        ac_ret = sum(_run_episode(ac, explore=False) for _ in range(20)) / 20.0
        self.assertGreaterEqual(td_ret, 0.9)
        self.assertGreaterEqual(ac_ret, 0.9)

    def test_dagger_imitation_overcomes_covariate_shift_vs_bc_only(self):
        # State s=[pos, bias=1]. Optimal recovery action keeps pos near 0; drift > 1.5 without recovery triggers failure.
        def _expert(sv):
            return 1 if sv[0] < 0.0 else 0

        def _rollout(mixed_policy, horizon):
            s = [0.5, 1.0]
            traj = []
            for _ in range(horizon):
                act, exp_act = mixed_policy(s)
                traj.append((list(s), exp_act))
                # Action 0 moves -0.6, Action 1 moves +0.6, plus small drift
                s[0] += (0.6 if act == 1 else -0.6) + 0.15
            return traj

        # Naive BC starts only from positive initial corner pos > 0, never seeing negative overshoot recovery states!
        bc_only = DAggerImitationLearner(feature_dim=2, n_actions=2, lr=0.25, seed=7)
        dagger = DAggerImitationLearner(feature_dim=2, n_actions=2, lr=0.25, beta_decay=0.5, seed=7)
        initial_demos = [([0.4 + 0.1 * i, 1.0], 0) for i in range(6)]
        bc_only.fit_bc(initial_demos, epochs=6)
        dagger.fit_bc(initial_demos, epochs=6)
        for _ in range(5):
            dagger.dagger_round(_rollout, _expert, horizon=8, epochs=6)

        test_states = [([-0.8, 1.0], 1), ([-0.3, 1.0], 1), ([0.4, 1.0], 0), ([0.9, 1.0], 0)]
        self.assertGreater(
            dagger.evaluate_imitation(test_states)["accuracy"],
            bc_only.evaluate_imitation(test_states)["accuracy"],
        )
        self.assertEqual(dagger.evaluate_imitation(test_states)["accuracy"], 1.0)

    def test_curriculum_progression_regression_few_shot_and_zero_shot(self):
        cur = MasteryCurriculumScheduler(["easy", "medium", "hard"], mastery_threshold=0.80, regress_threshold=0.35, window=4)
        for _ in range(4):
            cur.record_outcome("easy", 0.9)
        self.assertEqual(cur.current_tier(), "medium")
        for _ in range(4):
            cur.record_outcome("medium", 0.1)
        self.assertEqual(cur.current_tier(), "easy")

        # Few-shot Prototypical Network (3-shot across 3 classes)
        fs = PrototypicalFewShotLearner(feature_dim=3, temperature=0.5)
        fs.fit_support([
            ([2.0, 0.0, 0.0], "c0"), ([2.1, 0.1, 0.0], "c0"), ([1.9, -0.1, 0.0], "c0"),
            ([0.0, 2.0, 0.0], "c1"), ([0.1, 2.1, 0.0], "c1"), ([-0.1, 1.9, 0.0], "c1"),
            ([0.0, 0.0, 2.0], "c2"), ([0.0, 0.1, 2.1], "c2"), ([0.0, -0.1, 1.9], "c2"),
        ])
        self.assertEqual(fs.evaluate([([2.05, 0.0, 0.0], "c0"), ([0.0, 1.95, 0.0], "c1"), ([0.0, 0.0, 2.2], "c2")])["accuracy"], 1.0)

        # Zero-shot Attribute classifier: train on seen classes, predict unseen classes purely via attributes!
        attrs = {
            "seen_bird": [1.0, 0.0, 0.0],
            "seen_fish": [0.0, 1.0, 0.0],
            "seen_bot": [0.0, 0.0, 1.0],
            "unseen_seaplane": [1.0, 1.0, 0.0],
            "unseen_drone": [1.0, 0.0, 1.0],
        }
        zs = AttributeZeroShotLearner(feature_dim=3, attr_dim=3, lr=0.2)
        seen_data = [
            ([1.0, 0.0, 0.0], "seen_bird"),
            ([0.9, 0.0, 0.0], "seen_bird"),
            ([0.0, 1.0, 0.0], "seen_fish"),
            ([0.0, 0.0, 1.0], "seen_bot"),
        ]
        zs.fit_seen(seen_data, attrs, epochs=25)
        unseen_pool = {"unseen_seaplane": attrs["unseen_seaplane"], "unseen_drone": attrs["unseen_drone"]}
        self.assertEqual(zs.predict_unseen([1.0, 1.0, 0.0], unseen_pool)["class"], "unseen_seaplane")
        self.assertEqual(zs.predict_unseen([1.0, 0.0, 1.0], unseen_pool)["class"], "unseen_drone")

    def test_causal_interventional_vs_confounded_and_active_learning(self):
        # x0 is true causal parent of y; x1 is confounded spurious feature correlated 90% observationally, flipped under do(X).
        cl = InterventionalCausalLearner(feature_dim=2, outcome_dim=1, task="classification", lr=0.25)
        for i in range(40):
            x0 = 1.0 if i % 2 == 0 else -1.0
            spurious = x0 if i < 36 else -x0
            cl.observe([x0, spurious], 1 if x0 > 0 else 0, is_intervention=False)
        for i in range(20):
            x0 = 1.0 if i % 2 == 0 else -1.0
            spurious = -x0  # Confounder decorrelated/inverted under randomized intervention!
            cl.observe([x0, spurious], 1 if x0 > 0 else 0, is_intervention=True)
        # Under inverted confounder shift, observational model predicts wrong (tracks spurious), interventional model predicts 100%!
        self.assertGreater(cl.confounding_gap(), 0.5)
        int_test = [([1.0, -2.0], 1), ([-1.0, 2.0], 0)]
        causal_acc = sum(1 for x, y in int_test if cl.predict(x, prefer_causal=True) == y) / 2.0
        self.assertEqual(causal_acc, 1.0)

        # Active learning query selection (margin + QBC)
        model = OnlineLinearLearner(2, output_dim=1, task="classification", lr=0.2)
        model.weights = [[2.0, 0.0]]
        model.biases = [0.0]
        pool = [[3.0, 0.0], [0.05, 1.0], [-3.0, 0.0], [-0.02, -1.0]]
        picked = ActiveQuerySelector("margin").select(pool, model, k=2)
        self.assertEqual({p["index"] for p in picked}, {1, 3})


class TestContinualSelfImproveAndKernel2PC(unittest.TestCase):
    def test_continual_ewc_replay_prevents_catastrophic_forgetting_vs_naive_sgd(self):
        # Task A: sign(x0); Task B: sign(x1) where naive high-lr SGD overwrites Task A unless anchored/replayed.
        rng = Rng(31)

        def _make_domain(active_dim, other_val, n=16):
            pts = []
            for i in range(n):
                sgn = 1.0 if i % 2 == 0 else -1.0
                v = [0.0, 0.0, 0.0]
                v[active_dim] = sgn
                v[1 - active_dim if active_dim < 2 else 0] = other_val + rng.float(-0.1, 0.1)
                v[2] = 1.0 if active_dim == 0 else -1.0
                pts.append((v, 1 if sgn > 0 else 0))
            return pts

        task_a = _make_domain(0, 1.0, n=20)
        task_b = _make_domain(1, -1.0, n=20)
        task_c = [([-1.0, 1.0, 1.0], 0), ([1.0, -1.0, 1.0], 1)] * 6

        cl = ContinualLearner(3, hidden_dim=10, output_dim=1, lr=0.12, ewc_lambda=30.0, replay_capacity=64, seed=17)
        naive = ContinualLearner(3, hidden_dim=10, output_dim=1, lr=0.12, ewc_lambda=0.0, replay_capacity=0, seed=17)

        cl.train_task("A", task_a, epochs=20)
        naive.train_task("A", task_a, epochs=20)
        base_acc_a = cl.evaluate(task_a)["accuracy"]
        self.assertGreaterEqual(base_acc_a, 0.90)

        cl.train_task("B", task_b, epochs=25, replay_per_step=2)
        naive.train_task("B", task_b, epochs=25, replay_per_step=0, consolidate=False)
        cl.train_task("C", task_c, epochs=15, replay_per_step=2)
        naive.train_task("C", task_c, epochs=15, replay_per_step=0, consolidate=False)

        rep_cl = cl.forgetting_report({"A": base_acc_a}, {"A": task_a, "B": task_b})
        rep_naive = naive.forgetting_report({"A": base_acc_a}, {"A": task_a, "B": task_b})
        self.assertGreaterEqual(rep_cl["per_task"]["A"]["current"]["accuracy"], 0.85)
        self.assertLess(rep_cl["mean_forgetting"], 0.15)
        self.assertGreaterEqual(
            rep_cl["per_task"]["A"]["current"]["accuracy"],
            rep_naive["per_task"]["A"]["current"]["accuracy"],
        )

        # Overlapping 4-class class-incremental Task A (classes 0,1) -> Task B (classes 2,3):
        # Naive SGD suffers severe catastrophic forgetting while EWC+Replay retains 100% on both!
        comp_a = [([2.5, 0.0], 0), ([2.6, 0.1], 0), ([0.0, 0.0], 1), ([-0.1, 0.1], 1)] * 4
        comp_b = [([2.2, 0.3], 2), ([2.3, 0.4], 2), ([0.1, 2.2], 3), ([0.0, 2.3], 3)] * 4
        cl4 = ContinualLearner(2, hidden_dim=12, output_dim=4, lr=0.15, ewc_lambda=25.0, replay_capacity=64, seed=17)
        nv4 = ContinualLearner(2, hidden_dim=12, output_dim=4, lr=0.15, ewc_lambda=0.0, replay_capacity=0, seed=17)
        cl4.train_task("A4", comp_a, epochs=25)
        nv4.train_task("A4", comp_a, epochs=25)
        cl4.train_task("B4", comp_b, epochs=35, replay_per_step=2)
        nv4.train_task("B4", comp_b, epochs=35, replay_per_step=0, consolidate=False)
        self.assertGreaterEqual(cl4.evaluate(comp_a)["accuracy"], 0.95)
        self.assertGreaterEqual(cl4.evaluate(comp_b)["accuracy"], 0.95)
        self.assertLessEqual(nv4.evaluate(comp_a)["accuracy"], 0.50)

    def test_self_improving_learner_promotes_gain_and_rolls_back_bad_candidates(self):
        train = [([float(i % 2 * 2 - 1), 0.2], i % 2) for i in range(16)]
        val = [([-1.0, 0.1], 0), ([1.0, 0.1], 1), ([-0.9, -0.1], 0), ([0.9, -0.1], 1)]
        net = MLPNetwork(2, hidden_dim=6, output_dim=1, lr=0.002, seed=7)
        imp = SelfImprovingLearner(min_val_gain=0.05)
        res_ok = imp.improve(net, train, val, epochs=15)
        self.assertTrue(res_ok["promoted"])
        self.assertLess(res_ok["after_val_loss"], res_ok["before_val_loss"])

        # Impossible validation gain forces strict snapshot rollback.
        snap_before = net.export_state()
        imp_strict = SelfImprovingLearner(min_val_gain=5.0)
        res_fail = imp_strict.improve(net, train, val, epochs=5)
        self.assertFalse(res_fail["promoted"])
        self.assertEqual(net.export_state(), snap_before)

    def test_learning_cortex_kernel_2pc_persistence_rollback_and_latency(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, s = Path(tmp) / "data", Path(tmp) / "sandbox"
            d.mkdir()
            s.mkdir()
            t0 = time.perf_counter()
            with RuntimeKernel(data_root=d, sandbox_root=s, seed=23) as k1:
                st = k1.load_or_init_state()
                for step_i in range(6):
                    x_t = [1.0 if step_i % 2 == 0 else -1.0] + [0.1] * 7
                    x_n = [1.0 if step_i % 2 == 1 else -1.0] + [0.1] * 7
                    st, _ = k1.learn_step_tx(
                        st,
                        x_t=x_t,
                        x_next=x_n,
                        action=step_i % 4,
                        reward=1.0 if step_i % 2 == 0 else 0.0,
                        label=step_i % 2,
                        negatives=[[-0.5] * 8, [0.5] * 8],
                    )
                train_sp = [([1.0] + [0.1] * 7, 0), ([-1.0] + [0.1] * 7, 1)] * 6
                val_sp = [([1.0] + [0.1] * 7, 0), ([-1.0] + [0.1] * 7, 1)]
                st, imp_res = k1.self_improve_learner_tx(st, train_sp, val_sp, epochs=8)
                self.assertIn("promoted", imp_res)

                # Verify strict 2PC rollback isolation on failure mid-transaction.
                before_steps = k1.learner.steps

                def _abort_lrn(_cur_st, _ctx):
                    k1.learner.steps = 99999
                    raise RuntimeError("injected learner abort")

                with self.assertRaises(RuntimeError):
                    k1.step_transaction(st, _abort_lrn, name="abort_lrn")
                reloaded = k1.load_or_init_state()
                self.assertEqual(reloaded.self_model["learning_state"]["steps"], before_steps)
            elapsed_s = time.perf_counter() - t0
            self.assertLess(elapsed_s, 3.0)

            # Corrupt learning_state and verify automatic boot quarantine.
            p = json.loads((d / "state.json").read_text(encoding="utf-8"))
            p["self_model"]["learning_state"] = "CORRUPT_LRN"
            (d / "state.json").write_text(json.dumps(p), encoding="utf-8")
            with RuntimeKernel(data_root=d, sandbox_root=s, seed=23) as k2:
                healed = k2.load_or_init_state()
                self.assertIsInstance(healed.self_model["learning_state"], dict)
                self.assertEqual(healed.self_model["learning_state"]["steps"], 0)


class TestPhase6AdversarialRegressions(unittest.TestCase):
    def test_multi_output_regression_analytic_gradients_match_finite_difference(self):
        lin = OnlineLinearLearner(2, output_dim=3, task="regression", l2=0.0)
        lin.weights = [[0.5, -0.3], [0.2, 0.4], [-0.1, 0.8]]
        x, y = [1.2, -0.7], [0.5, 1.0, -0.5]
        _, gw, _ = lin._compute_grads(x, y)
        eps = 1e-6
        lin.weights[0][0] += eps
        lp = lin.loss(x, y)
        lin.weights[0][0] -= 2 * eps
        lm = lin.loss(x, y)
        self.assertAlmostEqual(gw[0][0], (lp - lm) / (2 * eps), places=5)

        mlp = MLPNetwork(2, hidden_dim=4, output_dim=3, task="regression", l2=0.0, seed=7)
        _, _, _, gw2, _ = mlp._grads(x, y)
        mlp.w2[1][2] += eps
        mp = mlp.loss(x, y)
        mlp.w2[1][2] -= 2 * eps
        mm = mlp.loss(x, y)
        self.assertAlmostEqual(gw2[1][2], (mp - mm) / (2 * eps), places=5)

    def test_atomic_ewc_validation_cpc_single_l2_and_rng_exact_persistence(self):
        # EWC bad shape / NaN rejected atomically without partial mutation.
        m = MLPNetwork(2, hidden_dim=3, output_dim=1, seed=7)
        snap = m.export_state()
        bad = m.export_state()
        bad["lr"] = 0.777
        bad["steps"] = -1
        with self.assertRaises(ValueError):
            m.load_state(bad)
        self.assertEqual(m.export_state(), snap)
        bad_ewc = m.export_state()
        bad_ewc["ewc_anchor"] = {"w1": [[float("nan"), 0.0]], "b1": [0.0], "w2": [[0.0]], "b2": [0.0]}
        bad_ewc["ewc_fisher"] = {"w1": [[1.0, 1.0]], "b1": [1.0], "w2": [[1.0]], "b2": [1.0]}
        with self.assertRaises(ValueError):
            m.load_state(bad_ewc)
        self.assertEqual(m.consolidate_fisher([([1.0, 0.0], 1)])["fisher_trace"] > 0.0, True)

        # CPC applies L2 ONCE per step regardless of number of negatives, and validates len-1 seqs.
        cpc = ContrastivePredictiveLearner(2, latent_dim=2, lr=0.1, l2=1.0, seed=7)
        cpc.w_enc = [[1.0, 1.0], [-1.0, 0.5]]
        cpc.b_enc = [0.0, 0.0]
        cpc.step_contrastive([0.0, 0.0], [0.0, 0.0], [[0.0, 0.0]] * 5)
        self.assertAlmostEqual(cpc.w_enc[0][0], 0.9, places=6)
        with self.assertRaises(ValueError):
            cpc.fit_sequences([[[float("nan"), 0.0]], [[1.0, 0.0]], [[0.0, 1.0]]])

        # Exact RNG state preservation across export/load even after exploration draws.
        td1 = TemporalDifferenceLearner(2, 2, epsilon=0.9, seed=11)
        td2 = TemporalDifferenceLearner(2, 2, epsilon=0.9, seed=11)
        for _ in range(5):
            td1.act([0.0, 0.0], explore=True)
        td2.load_state(td1.export_state())
        self.assertEqual(
            [td1.act([0.0, 0.0], explore=True) for _ in range(10)],
            [td2.act([0.0, 0.0], explore=True) for _ in range(10)],
        )

    def test_cortex_schema_cross_dims_continual_self_improve_and_kernel_null_heal(self):
        # SelfImprovingLearner supports ContinualLearner cleanly.
        cl = ContinualLearner(2, hidden_dim=4, output_dim=1, lr=0.002, seed=7)
        train = [([-1.0, 0.0], 0), ([1.0, 0.0], 1)] * 6
        val = [([-1.0, 0.0], 0), ([1.0, 0.0], 1)]
        res = SelfImprovingLearner(min_val_gain=0.01).improve(cl, train, val, epochs=10)
        self.assertTrue(res["promoted"])

        # LearningCortex preserves min_val_gain & active_strategy, rejects cross-dim mismatches and corrupt history.
        cx = LearningCortex(obs_dim=4, latent_dim=2, n_actions=2, n_clusters=2, seed=7)
        cx.active = ActiveQuerySelector("entropy")
        cx.self_improver = SelfImprovingLearner(min_val_gain=0.25)
        cx2 = LearningCortex(obs_dim=4, latent_dim=2, n_actions=2, n_clusters=2, seed=7)
        cx2.load_state(cx.export_state())
        self.assertEqual(cx2.active.strategy, "entropy")
        self.assertEqual(cx2.self_improver.min_val_gain, 0.25)

        bad_cx = cx.export_state()
        bad_cx["self_improver_history"] = ["CORRUPT"]
        with self.assertRaises(ValueError):
            cx2.load_state(bad_cx)
        bad_dim = cx.export_state()
        bad_dim["mlp"] = MLPNetwork(3, 4, 2).export_state()
        with self.assertRaises(ValueError):
            cx2.load_state(bad_dim)

        # Kernel heals JSON `null` sub-fields inside learning_state without crashing with AttributeError.
        with tempfile.TemporaryDirectory() as tmp:
            d, s = Path(tmp) / "d", Path(tmp) / "s"
            d.mkdir()
            s.mkdir()
            with RuntimeKernel(d, s, seed=7) as k1:
                st, _ = k1.learn_step_tx(k1.load_or_init_state(), x_t=[0.1] * 8)
            p = json.loads((d / "state.json").read_text(encoding="utf-8"))
            p["self_model"]["learning_state"]["few_shot"]["prototypes"] = None
            (d / "state.json").write_text(json.dumps(p), encoding="utf-8")
            with RuntimeKernel(d, s, seed=7) as k2:
                healed = k2.load_or_init_state()
                self.assertIsInstance(healed.self_model["learning_state"]["few_shot"]["prototypes"], dict)

        with self.assertRaises(ValueError):
            MasteryCurriculumScheduler(["a", "a"])
        with self.assertRaises(ValueError):
            ActiveQuerySelector("margin").score_sample([1.0], OnlineLinearLearner(1, task="regression"))

        # Check remaining 3 audit fixes: ContinualLearner lr bounds, regression task rejection in LearningCortex, negative fisher_b rejection.
        cl_b = ContinualLearner(2, hidden_dim=4, output_dim=1, lr=0.01, seed=7)
        with self.assertRaises(ValueError):
            SelfImprovingLearner(min_val_gain=0.0).improve(
                cl_b, [([-1.0, 0.0], 0), ([1.0, 0.0], 1)] * 4, [([-1.0, 0.0], 0), ([1.0, 0.0], 1)],
                epochs=2, extra_candidates=[{"name": "hi", "lr": 8.0, "l2": 0.0}],
            )
        st_reg = cx.export_state()
        st_reg["mlp"] = MLPNetwork(4, 8, 3, task="regression").export_state()
        with self.assertRaises(ValueError):
            cx2.load_state(st_reg)
        st_lin = OnlineLinearLearner(2).export_state()
        st_lin["fisher_b"] = [-5.0]
        with self.assertRaises(ValueError):
            OnlineLinearLearner(2).load_state(st_lin)

    def test_continual_learner_task_heads_and_balanced_replay_roundtrip(self):
        cl = ContinualLearner(2, hidden_dim=16, output_dim=1, lr=0.1, ewc_lambda=25.0, replay_capacity=8, seed=17)
        t1 = [([1.0, 1.0], 1), ([-1.0, -1.0], 1), ([1.0, -1.0], 0), ([-1.0, 1.0], 0)] * 3
        t2 = [([1.0, 1.0], 0), ([-1.0, -1.0], 0), ([1.0, -1.0], 1), ([-1.0, 1.0], 1)] * 3
        cl.train_task("xor_pos", t1, epochs=10, replay_per_step=1)
        cl.train_task("xor_neg", t2, epochs=10, replay_per_step=1)

        counts = {}
        for item in cl.replay_buffer:
            counts[item["task"]] = counts.get(item["task"], 0) + 1
        self.assertGreater(counts.get("xor_pos", 0), 0)
        self.assertGreater(counts.get("xor_neg", 0), 0)

        rep = cl.forgetting_report({"xor_pos": 1.0, "xor_neg": 1.0}, {"xor_pos": t1[:4], "xor_neg": t2[:4]}, use_task_heads=True)
        self.assertGreaterEqual(rep["per_task"]["xor_pos"]["current"]["accuracy"], 0.75)
        self.assertGreaterEqual(rep["per_task"]["xor_neg"]["current"]["accuracy"], 0.75)

        blob = cl.export_state()
        cl2 = ContinualLearner(2, hidden_dim=16, output_dim=1)
        cl2.load_state(blob)
        self.assertEqual(set(cl2.task_heads.keys()), {"xor_pos", "xor_neg"})
        self.assertEqual(cl2.predict([1.0, 1.0], task_name="xor_pos"), cl.predict([1.0, 1.0], task_name="xor_pos"))
        self.assertEqual(cl2.predict([1.0, 1.0], task_name="xor_neg"), cl.predict([1.0, 1.0], task_name="xor_neg"))


if __name__ == "__main__":
    unittest.main()
