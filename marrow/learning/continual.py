"""Continual/lifelong learning (EWC Fisher + deterministic reservoir replay) and validation-gated transactional self-improvement."""

from marrow.core.rng import Rng
from marrow.learning.parametric import (
    MLPNetwork,
    OnlineLinearLearner,
    _chk_finite,
    _chk_int,
    _chk_vec,
)


def _validate_target(y, task, output_dim):
    if task == "regression":
        if output_dim == 1:
            return _chk_finite(y, "y", lo=-1e12, hi=1e12)
        return _chk_vec(y, output_dim, "y")
    hi = 1 if output_dim == 1 else output_dim - 1
    return _chk_int(y, "y", lo=0, hi=hi)


class ContinualLearner:
    """Elastic Weight Consolidation + reservoir experience replay preventing catastrophic forgetting across sequential domains."""

    def __init__(self, input_dim, hidden_dim=16, output_dim=1, task="classification", lr=0.08, ewc_lambda=25.0, replay_capacity=256, seed=17):
        self.input_dim = _chk_int(input_dim, "input_dim", lo=1)
        self.hidden_dim = _chk_int(hidden_dim, "hidden_dim", lo=1)
        self.output_dim = _chk_int(output_dim, "output_dim", lo=1)
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'")
        self.task = task
        self.lr = _chk_finite(lr, "lr", lo=1e-5, hi=5.0)
        self.ewc_lambda = _chk_finite(ewc_lambda, "ewc_lambda", lo=0.0, hi=1e6)
        self.replay_capacity = _chk_int(replay_capacity, "replay_capacity", lo=0)
        self.seed = _chk_int(seed, "seed", lo=0)
        self.net = MLPNetwork(self.input_dim, self.hidden_dim, self.output_dim, task=self.task, lr=self.lr, seed=self.seed)
        self.replay_buffer = []
        self.tasks_consolidated = []
        self.seen_count = 0
        self.task_heads = {}

    def _add_reservoir(self, task_name, x, y):
        if self.replay_capacity == 0:
            return
        self.seen_count += 1
        tname = str(task_name)
        y_copy = list(y) if isinstance(y, (list, tuple)) else y
        item = {"task": tname, "x": list(x), "y": y_copy}
        if len(self.replay_buffer) < self.replay_capacity:
            self.replay_buffer.append(item)
            return

        # Task-balanced reservoir replacement so late tasks never evict all early-task exemplars.
        by_task = {}
        for idx, entry in enumerate(self.replay_buffer):
            by_task.setdefault(entry["task"], []).append(idx)
        n_tasks = len(by_task) + (0 if tname in by_task else 1)
        target_quota = max(1, self.replay_capacity // max(1, n_tasks))
        cur_indices = by_task.get(tname, [])
        rng = Rng(self.seed + self.seen_count)
        if len(cur_indices) < target_quota:
            max_task = max(by_task.keys(), key=lambda k: (len(by_task[k]), k))
            victim = rng.choice(by_task[max_task])
            self.replay_buffer[victim] = item
        else:
            j = rng.choice(list(range(len(cur_indices) + 1)))
            if j < len(cur_indices):
                self.replay_buffer[cur_indices[j]] = item

    def _fit_task_head(self, task_name, samples, epochs=4):
        head = self.task_heads.get(task_name)
        if head is None:
            head = OnlineLinearLearner(
                self.hidden_dim,
                self.output_dim,
                task=self.task,
                lr=max(0.05, self.lr),
                l2=1e-4,
                ewc_lambda=0.0,
            )
            self.task_heads[task_name] = head
        encoded = [(self.net.encode_hidden(xv), yv) for xv, yv in samples]
        for _ in range(max(1, epochs)):
            head.fit_epoch(encoded)

    def train_task(self, task_name, samples, epochs=8, replay_per_step=1, consolidate=True):
        if not isinstance(task_name, str) or not task_name.strip():
            raise ValueError("task_name must be non-empty str")
        if not samples:
            raise ValueError("samples cannot be empty")
        ep = _chk_int(epochs, "epochs", lo=1)
        rep_k = _chk_int(replay_per_step, "replay_per_step", lo=0)
        if not isinstance(consolidate, bool):
            raise ValueError("consolidate must be bool")

        clean = []
        for x, y in samples:
            xv = _chk_vec(x, self.input_dim, "x")
            yv = _validate_target(y, self.task, self.output_dim)
            clean.append((xv, yv))

        rng = Rng(self.seed + len(self.tasks_consolidated) * 31)
        replay_by_task = {}
        for entry in self.replay_buffer:
            replay_by_task.setdefault(entry["task"], []).append(entry)
        replay_tasks = sorted(replay_by_task.keys())

        last_loss = 0.0
        for _ in range(ep):
            tot = 0.0
            for xv, yv in clean:
                tot += self.net.step(xv, yv, lr=self.lr, ewc_lambda=self.ewc_lambda)
                if rep_k > 0 and replay_tasks:
                    for r_i in range(rep_k):
                        rt = replay_tasks[(r_i + int(rng.float(0.0, len(replay_tasks)))) % len(replay_tasks)]
                        re = rng.choice(replay_by_task[rt])
                        tot += self.net.step(re["x"], re["y"], lr=self.lr, ewc_lambda=self.ewc_lambda)
            last_loss = tot / float(len(clean))

        for xv, yv in clean:
            self._add_reservoir(task_name, xv, yv)
        if consolidate:
            self.net.consolidate_fisher(clean)
        if task_name not in self.tasks_consolidated:
            self.tasks_consolidated.append(task_name)

        self._fit_task_head(task_name, clean, epochs=max(4, ep))
        if self.replay_buffer:
            refreshed = {}
            for entry in self.replay_buffer:
                if entry["task"] != task_name and entry["task"] in self.task_heads:
                    refreshed.setdefault(entry["task"], []).append((entry["x"], entry["y"]))
            for prev_task, prev_samples in refreshed.items():
                self._fit_task_head(prev_task, prev_samples, epochs=2)

        return {"task": task_name, "loss": last_loss, "replay_size": len(self.replay_buffer)}

    def predict(self, x, task_name=None):
        if task_name is not None and task_name in self.task_heads:
            return self.task_heads[task_name].predict(self.net.encode_hidden(x))
        return self.net.predict(x)

    def predict_proba(self, x, task_name=None):
        if task_name is not None and task_name in self.task_heads:
            return self.task_heads[task_name].predict_proba(self.net.encode_hidden(x))
        return self.net.predict_proba(x)

    def evaluate(self, samples, task_name=None):
        if task_name is not None and task_name in self.task_heads:
            encoded = [(self.net.encode_hidden(xv), yv) for xv, yv in samples]
            return self.task_heads[task_name].evaluate(encoded)
        return self.net.evaluate(samples)

    def forgetting_report(self, baseline_scores, eval_suites, use_task_heads=False):
        """Measure backward retention and forgetting delta across all consolidated tasks."""
        per_task = {}
        drops = []
        for tname, samples in eval_suites.items():
            ev = self.evaluate(samples, task_name=(tname if use_task_heads else None))
            base = baseline_scores.get(tname)
            cur = ev.get("accuracy", -ev["loss"])
            drop = (base - cur) if base is not None else 0.0
            per_task[tname] = {"current": ev, "baseline": base, "forgetting": drop}
            if base is not None:
                drops.append(drop)
        return {
            "per_task": per_task,
            "mean_forgetting": sum(drops) / float(len(drops)) if drops else 0.0,
        }

    def export_state(self):
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
            "task": self.task,
            "lr": self.lr,
            "ewc_lambda": self.ewc_lambda,
            "replay_capacity": self.replay_capacity,
            "seed": self.seed,
            "tasks_consolidated": list(self.tasks_consolidated),
            "seen_count": self.seen_count,
            "replay_buffer": [
                {
                    "task": str(r["task"]),
                    "x": list(r["x"]),
                    "y": list(r["y"]) if isinstance(r["y"], list) else r["y"],
                }
                for r in self.replay_buffer
            ],
            "task_heads": {str(k): h.export_state() for k, h in self.task_heads.items()},
            "net": self.net.export_state(),
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("ContinualLearner state must be dict")
        net = MLPNetwork(1, 1, 1)
        net.load_state(data.get("net"))
        lr = _chk_finite(data.get("lr", 0.08), "lr", lo=1e-5, hi=5.0)
        ewc_lam = _chk_finite(data.get("ewc_lambda", 25.0), "ewc_lambda", lo=0.0, hi=1e6)
        rep_cap = _chk_int(data.get("replay_capacity", 256), "replay_capacity", lo=0)
        seed = _chk_int(data.get("seed", 17), "seed", lo=0)
        seen = _chk_int(data.get("seen_count", 0), "seen_count", lo=0)
        raw_tasks = data.get("tasks_consolidated", [])
        if not isinstance(raw_tasks, list):
            raise ValueError("tasks_consolidated must be a list")
        tasks = [str(t) for t in raw_tasks]
        raw_rb = data.get("replay_buffer", [])
        if not isinstance(raw_rb, list):
            raise ValueError("replay_buffer must be a list")
        rb = []
        for item in raw_rb:
            if not isinstance(item, dict) or "x" not in item or "y" not in item:
                raise ValueError("Invalid replay buffer item")
            xv = _chk_vec(item["x"], net.input_dim, "x")
            yv = _validate_target(item["y"], net.task, net.output_dim)
            rb.append({"task": str(item.get("task", "default")), "x": xv, "y": list(yv) if isinstance(yv, list) else yv})

        raw_heads = data.get("task_heads", {})
        if not isinstance(raw_heads, dict):
            raise ValueError("task_heads must be a dict")
        heads = {}
        for tname, hstate in raw_heads.items():
            head = OnlineLinearLearner(net.hidden_dim, net.output_dim, task=net.task)
            head.load_state(hstate)
            if head.input_dim != net.hidden_dim or head.output_dim != net.output_dim or head.task != net.task:
                raise ValueError("Incompatible task head dimensions in ContinualLearner state")
            heads[str(tname)] = head

        self.input_dim = net.input_dim
        self.hidden_dim = net.hidden_dim
        self.output_dim = net.output_dim
        self.task = net.task
        self.lr = lr
        self.ewc_lambda = ewc_lam
        self.replay_capacity = rep_cap
        self.seed = seed
        self.tasks_consolidated = tasks
        self.seen_count = seen
        self.replay_buffer = rb[:rep_cap] if rep_cap > 0 else []
        self.task_heads = heads
        self.net = net


class SelfImprovingLearner:
    """Diagnostic-driven hyperparameter/strategy search over disjoint held-out validation with atomic rollback."""

    def __init__(self, min_val_gain=0.01):
        self.min_val_gain = _chk_finite(min_val_gain, "min_val_gain", lo=0.0, hi=10.0)
        self.history = []

    def diagnose(self, learner, train_samples, val_samples):
        if not train_samples or not val_samples:
            raise ValueError("train_samples and val_samples must be non-empty")
        tr_ev = learner.evaluate(train_samples)
        va_ev = learner.evaluate(val_samples)
        issues = []
        if va_ev["loss"] > 0.35:
            issues.append("high_validation_loss")
        if va_ev["loss"] - tr_ev["loss"] > 0.12:
            issues.append("overfitting_gap")
        if "accuracy" in va_ev and va_ev["accuracy"] < 0.85:
            issues.append("suboptimal_accuracy")
        return {"train": tr_ev, "val": va_ev, "issues": issues}

    def _clone_trial(self, learner, snapshot):
        if isinstance(learner, ContinualLearner):
            trial = ContinualLearner(
                learner.input_dim,
                learner.hidden_dim,
                learner.output_dim,
                task=learner.task,
                lr=learner.lr,
                ewc_lambda=learner.ewc_lambda,
                replay_capacity=learner.replay_capacity,
                seed=learner.seed,
            )
            trial.load_state(snapshot)
            return trial
        if isinstance(learner, MLPNetwork):
            trial = MLPNetwork(1, 1, 1)
            trial.load_state(snapshot)
            return trial
        if isinstance(learner, OnlineLinearLearner):
            trial = OnlineLinearLearner(1)
            trial.load_state(snapshot)
            return trial
        raise ValueError(f"Unsupported learner type for SelfImprovingLearner: {type(learner).__name__}")

    def improve(self, learner, train_samples, val_samples, epochs=12, extra_candidates=None):
        """Evaluate candidate tuning configs in isolation; promote strictly on validation improvement else rollback."""
        ep_cnt = _chk_int(epochs, "epochs", lo=1)
        diag_before = self.diagnose(learner, train_samples, val_samples)
        base_val_loss = diag_before["val"]["loss"]
        base_snapshot = learner.export_state()
        cur_l2 = learner.net.l2 if isinstance(learner, ContinualLearner) else learner.l2

        candidates = [
            {"name": "higher_lr_lower_l2", "lr": min(0.5, learner.lr * 2.0), "l2": max(1e-5, cur_l2 * 0.25)},
            {"name": "stronger_l2_regularization", "lr": learner.lr, "l2": min(0.1, max(1e-3, cur_l2 * 10.0))},
            {"name": "fine_grain_decay", "lr": max(1e-3, learner.lr * 0.5), "l2": cur_l2},
        ]
        if extra_candidates is not None:
            if not isinstance(extra_candidates, (list, tuple)):
                raise ValueError("extra_candidates must be a sequence of dicts")
            for cand in extra_candidates:
                if not isinstance(cand, dict) or not isinstance(cand.get("name"), str) or not cand["name"].strip():
                    raise ValueError("Each candidate must be a dict with non-empty string 'name'")
            candidates.extend(extra_candidates)

        best = None
        for cand in candidates:
            trial = self._clone_trial(learner, base_snapshot)
            lr_lo, lr_hi = (1e-5, 5.0) if isinstance(trial, ContinualLearner) else (1e-6, 10.0)
            trial_lr = _chk_finite(cand.get("lr", trial.lr), "lr", lo=lr_lo, hi=lr_hi)
            base_l2_val = trial.net.l2 if isinstance(trial, ContinualLearner) else trial.l2
            trial_l2 = _chk_finite(cand.get("l2", base_l2_val), "l2", lo=0.0, hi=10.0)
            trial.lr = trial_lr
            if isinstance(trial, ContinualLearner):
                trial.net.lr = trial_lr
                trial.net.l2 = trial_l2
                trial.train_task("_self_improve", train_samples, epochs=ep_cnt, consolidate=False)
            else:
                trial.l2 = trial_l2
                for _ in range(ep_cnt):
                    for x, y in train_samples:
                        trial.step(x, y, lr=trial.lr)
            va_ev = trial.evaluate(val_samples)
            gain = base_val_loss - va_ev["loss"]
            no_acc_regress = True
            if "accuracy" in diag_before["val"] and "accuracy" in va_ev:
                no_acc_regress = va_ev["accuracy"] >= diag_before["val"]["accuracy"]
            rec = {
                "candidate": cand["name"],
                "val_loss": va_ev["loss"],
                "val_gain": gain,
                "accepted": bool(gain >= self.min_val_gain and no_acc_regress),
                "state": trial.export_state(),
            }
            if rec["accepted"] and (best is None or rec["val_gain"] > best["val_gain"]):
                best = rec

        if best is not None:
            learner.load_state(best["state"])
            entry = {
                "promoted": True,
                "candidate": best["candidate"],
                "before_val_loss": base_val_loss,
                "after_val_loss": best["val_loss"],
                "val_gain": best["val_gain"],
            }
        else:
            learner.load_state(base_snapshot)
            entry = {
                "promoted": False,
                "candidate": None,
                "before_val_loss": base_val_loss,
                "after_val_loss": base_val_loss,
                "val_gain": 0.0,
            }
        self.history.append(entry)
        return entry


class CurriculumGenerator:
    """Phase 18 open-ended learning-progress (LP) Goldilocks curriculum selector."""

    def __init__(self, ema_alpha=0.35, low_thresh=0.15, high_thresh=0.88):
        self.ema_alpha = float(ema_alpha)
        self.low_thresh = float(low_thresh)
        self.high_thresh = float(high_thresh)
        self._tasks = {}  # task_id -> {"ema": float, "prev_ema": float, "attempts": int}

    def record(self, task_id, success):
        """Update rolling competence and learning progress |ΔEMA| for `task_id`."""
        tid = str(task_id)
        y = 1.0 if bool(success) else 0.0
        if tid not in self._tasks:
            self._tasks[tid] = {"ema": y, "prev_ema": 0.5, "attempts": 1}
        else:
            rec = self._tasks[tid]
            rec["prev_ema"] = rec["ema"]
            rec["ema"] = (1.0 - self.ema_alpha) * rec["ema"] + self.ema_alpha * y
            rec["attempts"] += 1

    def select_next(self, candidate_tasks):
        """Select highest learning-progress task inside the Goldilocks zone, with novelty fallback."""
        if not candidate_tasks:
            raise ValueError("candidate_tasks must be non-empty")
        scored = []
        for tid in sorted(str(t) for t in candidate_tasks):
            rec = self._tasks.get(tid)
            if rec is None:
                scored.append((1, 1.0, 0.5, tid))  # unseen task gets exploration bonus
                continue
            ema = rec["ema"]
            lp = abs(ema - rec["prev_ema"])
            in_goldilocks = 1 if (self.low_thresh <= ema <= self.high_thresh) else 0
            scored.append((in_goldilocks, lp, 1.0 - abs(ema - 0.5), tid))
        scored.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))
        best = scored[0]
        return {
            "task_id": best[3],
            "in_goldilocks": bool(best[0]),
            "learning_progress": round(best[1], 6),
        }
