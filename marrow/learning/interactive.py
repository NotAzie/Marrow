"""Interactive, control, few/zero-shot, causal, curriculum, imitation, and active learning modules in pure Python stdlib."""

import math

from marrow.core.rng import Rng
from marrow.learning.parametric import (
    OnlineLinearLearner,
    _chk_finite,
    _chk_int,
    _chk_mat,
    _chk_vec,
    _clip_grad,
    _softmax,
)


class TemporalDifferenceLearner:
    """Semi-gradient linear Q(lambda)/SARSA(lambda) RL agent with eligibility traces and epsilon-greedy exploration."""

    def __init__(self, n_actions, feature_dim, lr=0.1, gamma=0.95, trace_decay=0.5, epsilon=0.15, seed=17):
        self.n_actions = _chk_int(n_actions, "n_actions", lo=1)
        self.feature_dim = _chk_int(feature_dim, "feature_dim", lo=1)
        self.lr = _chk_finite(lr, "lr", lo=1e-5, hi=5.0)
        self.gamma = _chk_finite(gamma, "gamma", lo=0.0, hi=1.0)
        self.trace_decay = _chk_finite(trace_decay, "trace_decay", lo=0.0, hi=1.0)
        self.epsilon = _chk_finite(epsilon, "epsilon", lo=0.0, hi=1.0)
        self.seed = _chk_int(seed, "seed", lo=0)
        self.weights = [[0.0] * self.feature_dim for _ in range(self.n_actions)]
        self.traces = [[0.0] * self.feature_dim for _ in range(self.n_actions)]
        self.steps = 0
        self._rng_draws = 0

    def reset_traces(self):
        self.traces = [[0.0] * self.feature_dim for _ in range(self.n_actions)]

    def q_values(self, x):
        xv = _chk_vec(x, self.feature_dim, "x")
        return [sum(self.weights[a][i] * xv[i] for i in range(self.feature_dim)) for a in range(self.n_actions)]

    def act(self, x, explore=True):
        if not isinstance(explore, bool):
            raise ValueError("explore must be bool")
        # Always validate feature vector before branching on exploration.
        qs = self.q_values(x)
        if explore:
            draw_seed = self.seed * 1000003 + self._rng_draws
            self._rng_draws += 1
            r = Rng(draw_seed)
            if r.float(0.0, 1.0) < self.epsilon:
                return r.choice(list(range(self.n_actions)))
        return max(range(self.n_actions), key=lambda a: (qs[a], -a))

    def update(self, x, action, reward, next_x=None, next_action=None, done=False):
        act_i = _chk_int(action, "action", lo=0, hi=self.n_actions - 1)
        rew = _chk_finite(reward, "reward", lo=-1e6, hi=1e6)
        if not isinstance(done, bool):
            raise ValueError("done must be bool")
        xv = _chk_vec(x, self.feature_dim, "x")
        q_cur = sum(self.weights[act_i][i] * xv[i] for i in range(self.feature_dim))
        if done or next_x is None:
            target = rew
        else:
            q_nxt_list = self.q_values(next_x)
            if next_action is not None:
                na = _chk_int(next_action, "next_action", lo=0, hi=self.n_actions - 1)
                q_nxt = q_nxt_list[na]
            else:
                q_nxt = max(q_nxt_list)
            target = rew + self.gamma * q_nxt
        td_err = _clip_grad(target - q_cur, 10.0)

        decay_coef = self.gamma * self.trace_decay
        for a in range(self.n_actions):
            for i in range(self.feature_dim):
                self.traces[a][i] *= decay_coef
        for i in range(self.feature_dim):
            self.traces[act_i][i] = max(-5.0, min(5.0, self.traces[act_i][i] + xv[i]))
        for a in range(self.n_actions):
            for i in range(self.feature_dim):
                self.weights[a][i] += self.lr * _clip_grad(td_err * self.traces[a][i], 5.0)
        self.steps += 1
        if done:
            self.reset_traces()
        return td_err

    def export_state(self):
        return {
            "n_actions": self.n_actions,
            "feature_dim": self.feature_dim,
            "lr": self.lr,
            "gamma": self.gamma,
            "trace_decay": self.trace_decay,
            "epsilon": self.epsilon,
            "seed": self.seed,
            "weights": [list(r) for r in self.weights],
            "traces": [list(r) for r in self.traces],
            "steps": self.steps,
            "rng_draws": self._rng_draws,
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("TemporalDifferenceLearner state must be dict")
        na = _chk_int(data.get("n_actions"), "n_actions", lo=1)
        fd = _chk_int(data.get("feature_dim"), "feature_dim", lo=1)
        lr = _chk_finite(data.get("lr", 0.1), "lr", lo=1e-5, hi=5.0)
        gamma = _chk_finite(data.get("gamma", 0.95), "gamma", lo=0.0, hi=1.0)
        td = _chk_finite(data.get("trace_decay", 0.5), "trace_decay", lo=0.0, hi=1.0)
        eps = _chk_finite(data.get("epsilon", 0.15), "epsilon", lo=0.0, hi=1.0)
        seed = _chk_int(data.get("seed", 17), "seed", lo=0)
        w = _chk_mat(data.get("weights"), na, fd, "weights")
        tr = _chk_mat(data.get("traces", [[0.0] * fd for _ in range(na)]), na, fd, "traces")
        steps = _chk_int(data.get("steps", 0), "steps", lo=0)
        draws = _chk_int(data.get("rng_draws", 0), "rng_draws", lo=0)

        self.n_actions = na
        self.feature_dim = fd
        self.lr = lr
        self.gamma = gamma
        self.trace_decay = td
        self.epsilon = eps
        self.seed = seed
        self.weights = w
        self.traces = tr
        self.steps = steps
        self._rng_draws = draws


class ActorCriticLearner:
    """Softmax Advantage Actor-Critic balancing episodic return via TD advantage baseline."""

    def __init__(self, n_actions, feature_dim, actor_lr=0.08, critic_lr=0.12, gamma=0.95, seed=17):
        self.n_actions = _chk_int(n_actions, "n_actions", lo=1)
        self.feature_dim = _chk_int(feature_dim, "feature_dim", lo=1)
        self.actor_lr = _chk_finite(actor_lr, "actor_lr", lo=1e-5, hi=5.0)
        self.critic_lr = _chk_finite(critic_lr, "critic_lr", lo=1e-5, hi=5.0)
        self.gamma = _chk_finite(gamma, "gamma", lo=0.0, hi=1.0)
        self.seed = _chk_int(seed, "seed", lo=0)
        self.actor_w = [[0.0] * self.feature_dim for _ in range(self.n_actions)]
        self.critic_w = [0.0] * self.feature_dim
        self.steps = 0
        self._rng_draws = 0

    def policy(self, x):
        xv = _chk_vec(x, self.feature_dim, "x")
        logits = [sum(self.actor_w[a][i] * xv[i] for i in range(self.feature_dim)) for a in range(self.n_actions)]
        return _softmax(logits)

    def value(self, x):
        xv = _chk_vec(x, self.feature_dim, "x")
        return sum(self.critic_w[i] * xv[i] for i in range(self.feature_dim))

    def act(self, x, explore=True):
        if not isinstance(explore, bool):
            raise ValueError("explore must be bool")
        probs = self.policy(x)
        if not explore:
            return max(range(self.n_actions), key=lambda a: (probs[a], -a))
        draw_seed = self.seed * 1000003 + self._rng_draws
        self._rng_draws += 1
        return Rng(draw_seed).weighted(list(range(self.n_actions)), probs)

    def step(self, x, action, reward, next_x=None, done=False):
        act_i = _chk_int(action, "action", lo=0, hi=self.n_actions - 1)
        rew = _chk_finite(reward, "reward", lo=-1e6, hi=1e6)
        if not isinstance(done, bool):
            raise ValueError("done must be bool")
        xv = _chk_vec(x, self.feature_dim, "x")
        probs = self.policy(xv)
        v_cur = self.value(xv)
        v_nxt = 0.0 if (done or next_x is None) else self.value(next_x)
        advantage = _clip_grad(rew + self.gamma * v_nxt - v_cur, 10.0)

        for i in range(self.feature_dim):
            self.critic_w[i] += self.critic_lr * _clip_grad(advantage * xv[i], 5.0)
        for a in range(self.n_actions):
            ind = 1.0 if a == act_i else 0.0
            grad_log = ind - probs[a]
            for i in range(self.feature_dim):
                self.actor_w[a][i] += self.actor_lr * _clip_grad(advantage * grad_log * xv[i], 5.0)
        self.steps += 1
        return advantage

    def export_state(self):
        return {
            "n_actions": self.n_actions,
            "feature_dim": self.feature_dim,
            "actor_lr": self.actor_lr,
            "critic_lr": self.critic_lr,
            "gamma": self.gamma,
            "seed": self.seed,
            "actor_w": [list(r) for r in self.actor_w],
            "critic_w": list(self.critic_w),
            "steps": self.steps,
            "rng_draws": self._rng_draws,
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("ActorCriticLearner state must be dict")
        na = _chk_int(data.get("n_actions"), "n_actions", lo=1)
        fd = _chk_int(data.get("feature_dim"), "feature_dim", lo=1)
        alr = _chk_finite(data.get("actor_lr", 0.08), "actor_lr", lo=1e-5, hi=5.0)
        clr = _chk_finite(data.get("critic_lr", 0.12), "critic_lr", lo=1e-5, hi=5.0)
        gamma = _chk_finite(data.get("gamma", 0.95), "gamma", lo=0.0, hi=1.0)
        seed = _chk_int(data.get("seed", 17), "seed", lo=0)
        aw = _chk_mat(data.get("actor_w"), na, fd, "actor_w")
        cw = _chk_vec(data.get("critic_w"), fd, "critic_w")
        steps = _chk_int(data.get("steps", 0), "steps", lo=0)
        draws = _chk_int(data.get("rng_draws", 0), "rng_draws", lo=0)

        self.n_actions = na
        self.feature_dim = fd
        self.actor_lr = alr
        self.critic_lr = clr
        self.gamma = gamma
        self.seed = seed
        self.actor_w = aw
        self.critic_w = cw
        self.steps = steps
        self._rng_draws = draws


class DAggerImitationLearner:
    """Behavioral cloning + online DAgger dataset aggregation solving rollout covariate shift."""

    def __init__(self, feature_dim, n_actions, lr=0.15, beta_decay=0.85, seed=17):
        self.feature_dim = _chk_int(feature_dim, "feature_dim", lo=1)
        self.n_actions = _chk_int(n_actions, "n_actions", lo=1)
        self.lr = _chk_finite(lr, "lr", lo=1e-5, hi=5.0)
        self.beta_decay = _chk_finite(beta_decay, "beta_decay", lo=0.0, hi=1.0)
        self.seed = _chk_int(seed, "seed", lo=0)
        self.policy = OnlineLinearLearner(self.feature_dim, output_dim=self.n_actions, task="classification", lr=self.lr)
        self.dataset = []
        self.round_idx = 0

    def predict_action(self, x):
        return self.policy.predict(x)

    def fit_bc(self, expert_pairs, epochs=5):
        if not expert_pairs:
            raise ValueError("expert_pairs cannot be empty")
        ep = _chk_int(epochs, "epochs", lo=1)
        staged = [
            (_chk_vec(x, self.feature_dim, f"expert[{i}].x"), _chk_int(a, f"expert[{i}].a", lo=0, hi=self.n_actions - 1))
            for i, (x, a) in enumerate(expert_pairs)
        ]
        self.dataset.extend(staged)
        last_loss = 0.0
        for _ in range(ep):
            last_loss = self.policy.fit_epoch(self.dataset)
        return {"loss": last_loss, "dataset_size": len(self.dataset)}

    def dagger_round(self, rollout_fn, expert_fn, horizon=10, epochs=5):
        h = _chk_int(horizon, "horizon", lo=1)
        ep = _chk_int(epochs, "epochs", lo=1)
        next_round = self.round_idx + 1
        beta = self.beta_decay ** self.round_idx
        rng = Rng(self.seed + next_round)

        def _mixed_policy(state_vec):
            exp_a = _chk_int(expert_fn(state_vec), "expert_action", lo=0, hi=self.n_actions - 1)
            lrn_a = self.policy.predict(state_vec)
            use_exp = rng.float(0.0, 1.0) < beta
            return (exp_a if use_exp else lrn_a), exp_a

        collected = rollout_fn(_mixed_policy, h)
        if not collected:
            raise ValueError("rollout_fn returned empty trajectory")
        staged = [
            (_chk_vec(sv, self.feature_dim, f"rollout[{i}].x"), _chk_int(ea, f"rollout[{i}].a", lo=0, hi=self.n_actions - 1))
            for i, (sv, ea) in enumerate(collected)
        ]
        self.round_idx = next_round
        self.dataset.extend(staged)
        last_loss = 0.0
        for _ in range(ep):
            last_loss = self.policy.fit_epoch(self.dataset)
        return {"round": self.round_idx, "beta": beta, "loss": last_loss, "dataset_size": len(self.dataset)}

    def evaluate_imitation(self, pairs):
        return self.policy.evaluate(pairs)

    def export_state(self):
        return {
            "feature_dim": self.feature_dim,
            "n_actions": self.n_actions,
            "lr": self.lr,
            "beta_decay": self.beta_decay,
            "seed": self.seed,
            "round_idx": self.round_idx,
            "dataset": [[list(x), a] for x, a in self.dataset[-512:]],
            "policy": self.policy.export_state(),
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("DAggerImitationLearner state must be dict")
        pol = OnlineLinearLearner(1)
        pol.load_state(data.get("policy"))
        fd = _chk_int(data.get("feature_dim", pol.input_dim), "feature_dim", lo=1)
        na = _chk_int(data.get("n_actions", pol.output_dim), "n_actions", lo=1)
        if pol.input_dim != fd or pol.output_dim != na or pol.task != "classification":
            raise ValueError("DAgger policy dimensions or task mismatch")
        lr = _chk_finite(data.get("lr", 0.15), "lr", lo=1e-5, hi=5.0)
        beta_decay = _chk_finite(data.get("beta_decay", 0.85), "beta_decay", lo=0.0, hi=1.0)
        seed = _chk_int(data.get("seed", 17), "seed", lo=0)
        round_idx = _chk_int(data.get("round_idx", 0), "round_idx", lo=0)
        raw_ds = data.get("dataset", [])
        if not isinstance(raw_ds, list):
            raise ValueError("dataset must be a list")
        ds = []
        for pair in raw_ds:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("Invalid dataset pair")
            ds.append((_chk_vec(pair[0], fd, "x"), _chk_int(pair[1], "a", lo=0, hi=na - 1)))

        self.feature_dim = fd
        self.n_actions = na
        self.lr = lr
        self.beta_decay = beta_decay
        self.seed = seed
        self.round_idx = round_idx
        self.dataset = ds
        self.policy = pol


class MasteryCurriculumScheduler:
    """Zone-of-Proximal-Development auto-curriculum gating progression via smoothed mastery and learning progress."""

    def __init__(self, task_tiers, mastery_threshold=0.80, regress_threshold=0.35, window=6):
        if isinstance(task_tiers, str) or not isinstance(task_tiers, (list, tuple)) or not task_tiers:
            raise ValueError("task_tiers must be non-empty list/tuple of tier names")
        cleaned = [str(t).strip() for t in task_tiers if isinstance(t, str) and t.strip()]
        if len(cleaned) != len(task_tiers) or len(set(cleaned)) != len(cleaned):
            raise ValueError("task_tiers must contain unique non-empty strings")
        self.task_tiers = cleaned
        self.mastery_threshold = _chk_finite(mastery_threshold, "mastery_threshold", lo=0.1, hi=1.0)
        self.regress_threshold = _chk_finite(regress_threshold, "regress_threshold", lo=0.0, hi=self.mastery_threshold)
        self.window = _chk_int(window, "window", lo=2)
        self.current_idx = 0
        self.history = {tier: [] for tier in self.task_tiers}

    def current_tier(self):
        return self.task_tiers[self.current_idx]

    def record_outcome(self, tier_name, score):
        if tier_name not in self.history:
            raise KeyError(f"Unknown tier: {tier_name}")
        sc = _chk_finite(score, "score", lo=0.0, hi=1.0)
        hist = self.history[tier_name]
        hist.append(sc)
        if len(hist) >= self.window and tier_name == self.current_tier():
            avg = sum(hist[-self.window :]) / float(self.window)
            if avg >= self.mastery_threshold and self.current_idx < len(self.task_tiers) - 1:
                self.current_idx += 1
            elif avg < self.regress_threshold and self.current_idx > 0:
                self.current_idx -= 1
        return {
            "current_tier": self.current_tier(),
            "current_idx": self.current_idx,
            "learning_progress": self.learning_progress(tier_name),
        }

    def learning_progress(self, tier_name):
        hist = self.history.get(tier_name, [])
        if len(hist) < 4:
            return 0.0
        half = min(self.window, len(hist) // 2)
        recent = sum(hist[-half:]) / float(half)
        prior = sum(hist[-2 * half : -half]) / float(half)
        return recent - prior

    def export_state(self):
        return {
            "task_tiers": list(self.task_tiers),
            "mastery_threshold": self.mastery_threshold,
            "regress_threshold": self.regress_threshold,
            "window": self.window,
            "current_idx": self.current_idx,
            "history": {k: list(v) for k, v in self.history.items()},
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("MasteryCurriculumScheduler state must be dict")
        tiers = data.get("task_tiers")
        if not isinstance(tiers, list) or not tiers or not all(isinstance(t, str) and t.strip() for t in tiers):
            raise ValueError("Invalid task_tiers")
        cleaned = [t.strip() for t in tiers]
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("Duplicate tier names in task_tiers")
        idx = _chk_int(data.get("current_idx", 0), "current_idx", lo=0, hi=len(cleaned) - 1)
        win = _chk_int(data.get("window", 6), "window", lo=2)
        m_thr = _chk_finite(data.get("mastery_threshold", 0.8), "mastery_threshold", lo=0.1, hi=1.0)
        r_thr = _chk_finite(data.get("regress_threshold", 0.35), "regress_threshold", lo=0.0, hi=m_thr)
        raw_hist_map = data.get("history", {})
        if not isinstance(raw_hist_map, dict):
            raise ValueError("history must be a dict")
        hist = {}
        for t in cleaned:
            raw_h = raw_hist_map.get(t, [])
            if not isinstance(raw_h, list):
                raise ValueError(f"history[{t}] must be a list")
            hist[t] = [_chk_finite(v, f"history[{t}]", lo=0.0, hi=1.0) for v in raw_h]

        self.task_tiers = cleaned
        self.mastery_threshold = m_thr
        self.regress_threshold = r_thr
        self.window = win
        self.current_idx = idx
        self.history = hist


class PrototypicalFewShotLearner:
    """Snell et al. metric prototypical network generalizing to novel classes from K=1..5 support shots."""

    def __init__(self, feature_dim, temperature=1.0):
        self.feature_dim = _chk_int(feature_dim, "feature_dim", lo=1)
        self.temperature = _chk_finite(temperature, "temperature", lo=0.05, hi=50.0)
        self.prototypes = {}

    def fit_support(self, support_samples):
        if not support_samples:
            raise ValueError("support_samples cannot be empty")
        buckets = {}
        for x, label in support_samples:
            xv = _chk_vec(x, self.feature_dim, "x")
            buckets.setdefault(str(label), []).append(xv)
        protos = {}
        for lbl, vecs in buckets.items():
            n = float(len(vecs))
            protos[lbl] = [sum(v[i] for v in vecs) / n for i in range(self.feature_dim)]
        self.prototypes = protos
        return {k: len(buckets[k]) for k in protos}

    def predict_proba(self, x):
        if not self.prototypes:
            raise RuntimeError("PrototypicalFewShotLearner has no fitted prototypes")
        xv = _chk_vec(x, self.feature_dim, "x")
        labels = sorted(self.prototypes.keys())
        logits = [
            -sum((xv[i] - self.prototypes[lbl][i]) ** 2 for i in range(self.feature_dim)) / self.temperature
            for lbl in labels
        ]
        probs = _softmax(logits)
        return dict(zip(labels, probs))

    def predict(self, x):
        probs = self.predict_proba(x)
        return max(probs.keys(), key=lambda lbl: (probs[lbl], lbl))

    def evaluate(self, queries):
        if not queries:
            raise ValueError("queries cannot be empty")
        correct = sum(1 for x, lbl in queries if self.predict(x) == str(lbl))
        return {"accuracy": float(correct) / float(len(queries)), "count": len(queries)}

    def export_state(self):
        return {
            "feature_dim": self.feature_dim,
            "temperature": self.temperature,
            "prototypes": {k: list(v) for k, v in self.prototypes.items()},
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("PrototypicalFewShotLearner state must be dict")
        fd = _chk_int(data.get("feature_dim"), "feature_dim", lo=1)
        temp = _chk_finite(data.get("temperature", 1.0), "temperature", lo=0.05, hi=50.0)
        raw_protos = data.get("prototypes", {})
        if not isinstance(raw_protos, dict):
            raise ValueError("prototypes must be dict")
        protos = {str(k): _chk_vec(v, fd, f"proto[{k}]") for k, v in raw_protos.items()}
        self.feature_dim = fd
        self.temperature = temp
        self.prototypes = protos


class AttributeZeroShotLearner:
    """Zero-shot semantic attribute projection classifier predicting wholly unseen classes from class descriptors."""

    def __init__(self, feature_dim, attr_dim, lr=0.1, l2=1e-4):
        self.feature_dim = _chk_int(feature_dim, "feature_dim", lo=1)
        self.attr_dim = _chk_int(attr_dim, "attr_dim", lo=1)
        self.lr = _chk_finite(lr, "lr", lo=1e-5, hi=5.0)
        self.l2 = _chk_finite(l2, "l2", lo=0.0, hi=5.0)
        self.proj = OnlineLinearLearner(self.feature_dim, output_dim=self.attr_dim, task="regression", lr=self.lr, l2=self.l2)

    def fit_seen(self, samples, class_attributes, epochs=15):
        if not samples:
            raise ValueError("samples cannot be empty")
        ep = _chk_int(epochs, "epochs", lo=1)
        pairs = []
        for x, cname in samples:
            if cname not in class_attributes:
                raise KeyError(f"Missing attribute vector for seen class {cname}")
            pairs.append((_chk_vec(x, self.feature_dim, "x"), _chk_vec(class_attributes[cname], self.attr_dim, "attr")))
        last_loss = 0.0
        for _ in range(ep):
            last_loss = self.proj.fit_epoch(pairs)
        return last_loss

    def predict_unseen(self, x, unseen_class_attributes):
        if not unseen_class_attributes:
            raise ValueError("unseen_class_attributes cannot be empty")
        pred_attr = self.proj.predict(x)
        if not isinstance(pred_attr, list):
            pred_attr = [pred_attr]
        best_cls = None
        best_dist = float("inf")
        scores = {}
        for cname, sig in sorted(unseen_class_attributes.items()):
            av = _chk_vec(sig, self.attr_dim, f"attr[{cname}]")
            dist = sum((pred_attr[i] - av[i]) ** 2 for i in range(self.attr_dim))
            scores[cname] = -dist
            if dist < best_dist:
                best_dist = dist
                best_cls = cname
        return {"class": best_cls, "scores": scores}

    def export_state(self):
        return {
            "feature_dim": self.feature_dim,
            "attr_dim": self.attr_dim,
            "lr": self.lr,
            "l2": self.l2,
            "proj": self.proj.export_state(),
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("AttributeZeroShotLearner state must be dict")
        proj = OnlineLinearLearner(1)
        proj.load_state(data.get("proj"))
        if proj.task != "regression":
            raise ValueError("AttributeZeroShotLearner proj must use regression task")
        fd = _chk_int(data.get("feature_dim", proj.input_dim), "feature_dim", lo=1)
        ad = _chk_int(data.get("attr_dim", proj.output_dim), "attr_dim", lo=1)
        if proj.input_dim != fd or proj.output_dim != ad:
            raise ValueError("AttributeZeroShotLearner projection dimensions mismatch")
        lr = _chk_finite(data.get("lr", 0.1), "lr", lo=1e-5, hi=5.0)
        l2 = _chk_finite(data.get("l2", 1e-4), "l2", lo=0.0, hi=5.0)

        self.feature_dim = fd
        self.attr_dim = ad
        self.lr = lr
        self.l2 = l2
        self.proj = proj


class InterventionalCausalLearner:
    """Separates interventional P(Y | do(X)) weights from confounded observational P(Y | X) associations."""

    def __init__(self, feature_dim, outcome_dim=1, task="classification", lr=0.1, l2=1e-4):
        self.feature_dim = _chk_int(feature_dim, "feature_dim", lo=1)
        self.outcome_dim = _chk_int(outcome_dim, "outcome_dim", lo=1)
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'")
        self.task = task
        self.obs_model = OnlineLinearLearner(feature_dim, output_dim=outcome_dim, task=task, lr=lr, l2=l2)
        self.causal_model = OnlineLinearLearner(feature_dim, output_dim=outcome_dim, task=task, lr=lr, l2=l2)
        self.n_obs = 0
        self.n_int = 0

    def observe(self, x, y, is_intervention=False, weight=1.0):
        if not isinstance(is_intervention, bool):
            raise ValueError("is_intervention must be bool")
        w = _chk_finite(weight, "weight", lo=0.01, hi=20.0)
        if is_intervention:
            loss = self.causal_model.step(x, y, lr=self.causal_model.lr * min(2.0, w))
            self.n_int += 1
        else:
            loss = self.obs_model.step(x, y)
            self.n_obs += 1
        return loss

    def predict(self, x, prefer_causal=True):
        if not isinstance(prefer_causal, bool):
            raise ValueError("prefer_causal must be bool")
        if prefer_causal and self.n_int > 0:
            return self.causal_model.predict(x)
        return self.obs_model.predict(x)

    def confounding_gap(self):
        """Return L2 divergence between observational and interventional weight vectors."""
        tot = 0.0
        for o in range(self.outcome_dim):
            for i in range(self.feature_dim):
                d = self.obs_model.weights[o][i] - self.causal_model.weights[o][i]
                tot += d * d
        return math.sqrt(tot)

    def export_state(self):
        return {
            "feature_dim": self.feature_dim,
            "outcome_dim": self.outcome_dim,
            "task": self.task,
            "n_obs": self.n_obs,
            "n_int": self.n_int,
            "obs_model": self.obs_model.export_state(),
            "causal_model": self.causal_model.export_state(),
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("InterventionalCausalLearner state must be dict")
        obs = OnlineLinearLearner(1)
        obs.load_state(data.get("obs_model"))
        cas = OnlineLinearLearner(1)
        cas.load_state(data.get("causal_model"))
        if obs.input_dim != cas.input_dim or obs.output_dim != cas.output_dim or obs.task != cas.task:
            raise ValueError("obs_model and causal_model signatures mismatch")
        n_obs = _chk_int(data.get("n_obs", 0), "n_obs", lo=0)
        n_int = _chk_int(data.get("n_int", 0), "n_int", lo=0)

        self.feature_dim = obs.input_dim
        self.outcome_dim = obs.output_dim
        self.task = obs.task
        self.n_obs = n_obs
        self.n_int = n_int
        self.obs_model = obs
        self.causal_model = cas


class ActiveQuerySelector:
    """Margin, Shannon entropy, and Query-by-Committee sample selector for label-efficient active learning."""

    def __init__(self, strategy="margin"):
        if strategy not in ("margin", "entropy", "qbc"):
            raise ValueError("strategy must be 'margin', 'entropy', or 'qbc'")
        self.strategy = strategy

    def _chk_cls_model(self, model):
        if getattr(model, "task", "classification") != "classification":
            raise ValueError("ActiveQuerySelector requires classification model probabilities")

    def score_sample(self, x, model_or_committee):
        if self.strategy == "qbc":
            if not isinstance(model_or_committee, (list, tuple)) or len(model_or_committee) < 2:
                raise ValueError("QBC requires a sequence of >= 2 models")
            for m in model_or_committee:
                self._chk_cls_model(m)
            preds = [m.predict_proba(x) for m in model_or_committee]
            k = len(preds[0])
            if k < 2 or any(len(p) != k for p in preds):
                raise ValueError("QBC committee models must emit matching >=2 class probability lengths")
            mean_p = [sum(p[c] for p in preds) / float(len(preds)) for c in range(k)]
            mean_ent = sum(-sum(p[c] * math.log(max(1e-12, p[c])) for c in range(k)) for p in preds) / float(len(preds))
            tot_ent = -sum(mp * math.log(max(1e-12, mp)) for mp in mean_p)
            return max(0.0, tot_ent - mean_ent)

        self._chk_cls_model(model_or_committee)
        probs = model_or_committee.predict_proba(x)
        if not probs or len(probs) < 2:
            raise ValueError("Classification probabilities must have length >= 2")
        if self.strategy == "margin":
            sorted_p = sorted(probs, reverse=True)
            gap = sorted_p[0] - sorted_p[1]
            return 1.0 - gap
        return -sum(p * math.log(max(1e-12, p)) for p in probs)

    def select(self, pool, model_or_committee, k=5):
        lim = _chk_int(k, "k", lo=0)
        if lim == 0 or not pool:
            return []
        scored = [(-self.score_sample(x, model_or_committee), idx, x) for idx, x in enumerate(pool)]
        scored.sort(key=lambda item: (item[0], item[1]))
        return [{"index": idx, "score": round(-sc, 6), "x": x} for sc, idx, x in scored[:lim]]
