"""Unified closed-loop LearningCortex integrating all 17 Phase 6 learning paradigms in pure Python stdlib."""

import json

from marrow.learning.continual import ContinualLearner, SelfImprovingLearner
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
    _chk_finite,
    _chk_int,
    _chk_vec,
)


def _clone_json_finite(obj, name):
    try:
        raw = json.dumps(obj, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite JSON-serializable: {exc}") from exc
    return json.loads(raw)


class LearningCortex:
    """Closed-loop unified learning system combining parametric, SSL, RL, imitation, continual, meta, causal, and self-improvement subsystems."""

    def __init__(self, obs_dim=8, latent_dim=4, n_actions=4, n_clusters=4, seed=17):
        self.obs_dim = _chk_int(obs_dim, "obs_dim", lo=1)
        self.latent_dim = _chk_int(latent_dim, "latent_dim", lo=1)
        self.n_actions = _chk_int(n_actions, "n_actions", lo=1)
        self.n_clusters = _chk_int(n_clusters, "n_clusters", lo=1)
        self.seed = _chk_int(seed, "seed", lo=0)

        self.linear = OnlineLinearLearner(self.obs_dim, output_dim=1, task="classification")
        self.mlp = MLPNetwork(self.obs_dim, hidden_dim=max(8, self.latent_dim * 2), output_dim=1, task="classification", seed=self.seed)
        self.kmeans = StreamingKMeans(n_clusters=self.n_clusters, dim=self.obs_dim, seed=self.seed)
        self.cpc = ContrastivePredictiveLearner(obs_dim=self.obs_dim, latent_dim=self.latent_dim, seed=self.seed)
        self.multitask = SharedTrunkMultitaskLearner(input_dim=self.obs_dim, hidden_dim=max(8, self.latent_dim * 2), seed=self.seed)
        self.meta = ReptileMetaLearner(input_dim=self.obs_dim, hidden_dim=max(6, self.latent_dim), output_dim=1, seed=self.seed)
        self.td_rl = TemporalDifferenceLearner(n_actions=self.n_actions, feature_dim=self.obs_dim, seed=self.seed)
        self.ac_rl = ActorCriticLearner(n_actions=self.n_actions, feature_dim=self.obs_dim, seed=self.seed)
        self.dagger = DAggerImitationLearner(feature_dim=self.obs_dim, n_actions=self.n_actions, seed=self.seed)
        self.curriculum = MasteryCurriculumScheduler(task_tiers=["tier_0", "tier_1", "tier_2"])
        self.few_shot = PrototypicalFewShotLearner(feature_dim=self.latent_dim)
        self.zero_shot = AttributeZeroShotLearner(feature_dim=self.obs_dim, attr_dim=self.latent_dim)
        self.causal = InterventionalCausalLearner(feature_dim=self.obs_dim, outcome_dim=1)
        self.active = ActiveQuerySelector(strategy="margin")
        self.continual = ContinualLearner(input_dim=self.obs_dim, hidden_dim=max(8, self.latent_dim * 2), output_dim=1, seed=self.seed)
        self.self_improver = SelfImprovingLearner()
        self.steps = 0

    def observe_transition(self, x_t, x_next=None, action=None, reward=None, done=False, label=None, is_intervention=False, negatives=None):
        """Validate all inputs atomically before performing closed-loop unsupervised, SSL, RL, and causal updates."""
        _chk_vec(x_t, self.obs_dim, "x_t")
        if x_next is not None:
            _chk_vec(x_next, self.obs_dim, "x_next")
        if not isinstance(done, bool):
            raise ValueError("done must be bool")
        if not isinstance(is_intervention, bool):
            raise ValueError("is_intervention must be bool")
        if negatives is not None:
            if not isinstance(negatives, (list, tuple)) or not negatives:
                raise ValueError("negatives must be a non-empty list/tuple")
            for idx, xn in enumerate(negatives):
                _chk_vec(xn, self.obs_dim, f"negatives[{idx}]")
        if action is not None:
            _chk_int(action, "action", lo=0, hi=self.n_actions - 1)
        if reward is not None:
            _chk_finite(reward, "reward", lo=-1e6, hi=1e6)
        if label is not None:
            _chk_int(label, "label", lo=0, hi=1)

        res = {"cluster": self.kmeans.fit_step(x_t)[0]}
        if x_next is not None and negatives:
            res["cpc_loss"] = self.cpc.step_contrastive(x_t, x_next, negatives)
        if action is not None and reward is not None:
            res["td_err"] = self.td_rl.update(x_t, action, reward, next_x=x_next, done=done)
            res["advantage"] = self.ac_rl.step(x_t, action, reward, next_x=x_next, done=done)
        if label is not None:
            res["sup_loss"] = self.mlp.step(x_t, label)
            res["causal_loss"] = self.causal.observe(x_t, label, is_intervention=is_intervention)
        self.steps += 1
        return res

    def active_select(self, unlabeled_pool, k=5):
        return self.active.select(unlabeled_pool, self.mlp, k=k)

    def few_shot_learn(self, support_raw_pairs):
        encoded = [(self.cpc.encode(x), lbl) for x, lbl in support_raw_pairs]
        return self.few_shot.fit_support(encoded)

    def few_shot_predict(self, x):
        return self.few_shot.predict(self.cpc.encode(x))

    def self_improve(self, train_samples, val_samples, epochs=10):
        return self.self_improver.improve(self.mlp, train_samples, val_samples, epochs=epochs)

    def summary(self):
        return {
            "obs_dim": self.obs_dim,
            "latent_dim": self.latent_dim,
            "n_actions": self.n_actions,
            "steps": self.steps,
            "kmeans_clusters": len(self.kmeans.centroids),
            "cpc_steps": self.cpc.steps,
            "td_steps": self.td_rl.steps,
            "ac_steps": self.ac_rl.steps,
            "continual_tasks": list(self.continual.tasks_consolidated),
            "curriculum_tier": self.curriculum.current_tier(),
            "confounding_gap": round(self.causal.confounding_gap(), 6),
            "self_improvements": sum(1 for h in self.self_improver.history if h["promoted"]),
        }

    def export_state(self):
        return {
            "obs_dim": self.obs_dim,
            "latent_dim": self.latent_dim,
            "n_actions": self.n_actions,
            "n_clusters": self.n_clusters,
            "seed": self.seed,
            "steps": self.steps,
            "active_strategy": self.active.strategy,
            "min_val_gain": self.self_improver.min_val_gain,
            "linear": self.linear.export_state(),
            "mlp": self.mlp.export_state(),
            "kmeans": self.kmeans.export_state(),
            "cpc": self.cpc.export_state(),
            "multitask": self.multitask.export_state(),
            "meta": self.meta.export_state(),
            "td_rl": self.td_rl.export_state(),
            "ac_rl": self.ac_rl.export_state(),
            "dagger": self.dagger.export_state(),
            "curriculum": self.curriculum.export_state(),
            "few_shot": self.few_shot.export_state(),
            "zero_shot": self.zero_shot.export_state(),
            "causal": self.causal.export_state(),
            "continual": self.continual.export_state(),
            "self_improver_history": _clone_json_finite(self.self_improver.history, "self_improver_history"),
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("LearningCortex state must be dict")
        od = _chk_int(data.get("obs_dim", 8), "obs_dim", lo=1)
        ld = _chk_int(data.get("latent_dim", 4), "latent_dim", lo=1)
        na = _chk_int(data.get("n_actions", 4), "n_actions", lo=1)
        nc = _chk_int(data.get("n_clusters", 4), "n_clusters", lo=1)
        sd = _chk_int(data.get("seed", 17), "seed", lo=0)
        st = _chk_int(data.get("steps", 0), "steps", lo=0)
        active_strategy = data.get("active_strategy", "margin")
        min_val_gain = _chk_finite(data.get("min_val_gain", 0.01), "min_val_gain", lo=0.0, hi=10.0)

        staged = LearningCortex(obs_dim=od, latent_dim=ld, n_actions=na, n_clusters=nc, seed=sd)
        staged.steps = st
        staged.active = ActiveQuerySelector(strategy=active_strategy)
        staged.self_improver = SelfImprovingLearner(min_val_gain=min_val_gain)
        staged.linear.load_state(data.get("linear"))
        staged.mlp.load_state(data.get("mlp"))
        staged.kmeans.load_state(data.get("kmeans"))
        staged.cpc.load_state(data.get("cpc"))
        staged.multitask.load_state(data.get("multitask"))
        staged.meta.load_state(data.get("meta"))
        staged.td_rl.load_state(data.get("td_rl"))
        staged.ac_rl.load_state(data.get("ac_rl"))
        staged.dagger.load_state(data.get("dagger"))
        staged.curriculum.load_state(data.get("curriculum"))
        staged.few_shot.load_state(data.get("few_shot"))
        staged.zero_shot.load_state(data.get("zero_shot"))
        staged.causal.load_state(data.get("causal"))
        staged.continual.load_state(data.get("continual"))

        # Enforce cross-component dimension & contract invariants.
        if (
            staged.linear.input_dim != od
            or staged.linear.output_dim != 1
            or staged.linear.task != "classification"
            or staged.mlp.input_dim != od
            or staged.mlp.output_dim != 1
            or staged.mlp.task != "classification"
            or staged.kmeans.dim != od
            or staged.kmeans.n_clusters != nc
            or staged.cpc.obs_dim != od
            or staged.cpc.latent_dim != ld
            or staged.multitask.input_dim != od
            or staged.meta.input_dim != od
            or staged.meta.output_dim != 1
            or staged.meta.task != "classification"
            or staged.td_rl.feature_dim != od
            or staged.td_rl.n_actions != na
            or staged.ac_rl.feature_dim != od
            or staged.ac_rl.n_actions != na
            or staged.dagger.feature_dim != od
            or staged.dagger.n_actions != na
            or staged.few_shot.feature_dim != ld
            or staged.zero_shot.feature_dim != od
            or staged.zero_shot.attr_dim != ld
            or staged.causal.feature_dim != od
            or staged.causal.outcome_dim != 1
            or staged.causal.task != "classification"
            or staged.continual.input_dim != od
            or staged.continual.output_dim != 1
            or staged.continual.task != "classification"
        ):
            raise ValueError("LearningCortex sub-learner dimensions or task signatures mismatch top-level contract")

        raw_hist = data.get("self_improver_history", [])
        if not isinstance(raw_hist, list):
            raise ValueError("Invalid self_improver_history")
        clean_hist = []
        for idx, h in enumerate(raw_hist):
            if not isinstance(h, dict) or "promoted" not in h or not isinstance(h["promoted"], bool):
                raise ValueError(f"Invalid self_improver_history[{idx}] entry")
            clean_hist.append(_clone_json_finite(h, f"self_improver_history[{idx}]"))
        staged.self_improver.history = clean_hist

        self.obs_dim = staged.obs_dim
        self.latent_dim = staged.latent_dim
        self.n_actions = staged.n_actions
        self.n_clusters = staged.n_clusters
        self.seed = staged.seed
        self.steps = staged.steps
        self.linear = staged.linear
        self.mlp = staged.mlp
        self.kmeans = staged.kmeans
        self.cpc = staged.cpc
        self.multitask = staged.multitask
        self.meta = staged.meta
        self.td_rl = staged.td_rl
        self.ac_rl = staged.ac_rl
        self.dagger = staged.dagger
        self.curriculum = staged.curriculum
        self.few_shot = staged.few_shot
        self.zero_shot = staged.zero_shot
        self.causal = staged.causal
        self.active = staged.active
        self.continual = staged.continual
        self.self_improver = staged.self_improver
