"""Core parametric, unsupervised, self-supervised, multitask/transfer, and Reptile meta-learning algorithms in pure Python stdlib."""

import json
import math

from marrow.core.rng import Rng


def _chk_finite(val, name="value", lo=None, hi=None):
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be numeric, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if lo is not None and fval < lo:
        raise ValueError(f"{name} must be >= {lo}, got {fval}")
    if hi is not None and fval > hi:
        raise ValueError(f"{name} must be <= {hi}, got {fval}")
    return fval


def _chk_int(val, name="value", lo=None, hi=None):
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be int, got {val!r}")
    if lo is not None and val < lo:
        raise ValueError(f"{name} must be >= {lo}, got {val}")
    if hi is not None and val > hi:
        raise ValueError(f"{name} must be <= {hi}, got {val}")
    return int(val)


def _chk_vec(vec, dim=None, name="vec"):
    if not isinstance(vec, (list, tuple)):
        raise ValueError(f"{name} must be a sequence of floats")
    out = [_chk_finite(x, f"{name}[{i}]", lo=-1e12, hi=1e12) for i, x in enumerate(vec)]
    if dim is not None and len(out) != dim:
        raise ValueError(f"{name} expected length {dim}, got {len(out)}")
    return out


def _chk_mat(mat, rows, cols, name="matrix", lo=-1e12, hi=1e12):
    if not isinstance(mat, (list, tuple)) or len(mat) != rows:
        raise ValueError(f"{name} must be a {rows}x{cols} matrix")
    out = []
    for r_i, row in enumerate(mat):
        if not isinstance(row, (list, tuple)) or len(row) != cols:
            raise ValueError(f"{name}[{r_i}] must have length {cols}")
        out.append([_chk_finite(v, f"{name}[{r_i}][{c_i}]", lo=lo, hi=hi) for c_i, v in enumerate(row)])
    return out


def _sigmoid(z):
    zc = max(-30.0, min(30.0, z))
    if zc >= 0.0:
        ez = math.exp(-zc)
        return 1.0 / (1.0 + ez)
    ez = math.exp(zc)
    return ez / (1.0 + ez)


def _softmax(logits):
    m = max(logits)
    exps = [math.exp(max(-40.0, min(40.0, x - m))) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def _clip_grad(g, clip):
    if g > clip:
        return clip
    if g < -clip:
        return -clip
    return g


def _gauss_pair(rng, std):
    """Box-Muller deterministic zero-mean Gaussian sample from Rng."""
    u1 = max(1e-12, rng.float(0.0, 1.0))
    u2 = rng.float(0.0, 1.0)
    r = std * math.sqrt(-2.0 * math.log(u1))
    theta = 2.0 * math.pi * u2
    return r * math.cos(theta)


class OnlineLinearLearner:
    """Gradient-clipped online linear/logistic/softmax learner with optional EWC Fisher consolidation."""

    def __init__(self, input_dim, output_dim=1, task="classification", lr=0.1, l2=1e-4, grad_clip=5.0, ewc_lambda=0.0):
        self.input_dim = _chk_int(input_dim, "input_dim", lo=1)
        self.output_dim = _chk_int(output_dim, "output_dim", lo=1)
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'")
        self.task = task
        self.lr = _chk_finite(lr, "lr", lo=1e-6, hi=10.0)
        self.l2 = _chk_finite(l2, "l2", lo=0.0, hi=10.0)
        self.grad_clip = _chk_finite(grad_clip, "grad_clip", lo=0.01, hi=1000.0)
        self.ewc_lambda = _chk_finite(ewc_lambda, "ewc_lambda", lo=0.0, hi=1e6)
        self.weights = [[0.0] * self.input_dim for _ in range(self.output_dim)]
        self.biases = [0.0] * self.output_dim
        self.fisher_w = [[0.0] * self.input_dim for _ in range(self.output_dim)]
        self.fisher_b = [0.0] * self.output_dim
        self.anchor_w = [[0.0] * self.input_dim for _ in range(self.output_dim)]
        self.anchor_b = [0.0] * self.output_dim
        self.has_anchor = False
        self.steps = 0

    def _logits(self, x):
        xv = _chk_vec(x, self.input_dim, "x")
        return [
            self.biases[o] + sum(self.weights[o][i] * xv[i] for i in range(self.input_dim))
            for o in range(self.output_dim)
        ]

    def predict_proba(self, x):
        raw = self._logits(x)
        if self.task == "regression":
            return raw
        if self.output_dim == 1:
            p = _sigmoid(raw[0])
            return [1.0 - p, p]
        return _softmax(raw)

    def predict(self, x):
        if self.task == "regression":
            vals = self._logits(x)
            return vals[0] if self.output_dim == 1 else vals
        probs = self.predict_proba(x)
        if self.output_dim == 1:
            return 1 if probs[1] >= 0.5 else 0
        return max(range(self.output_dim), key=lambda k: (probs[k], -k))

    def _compute_grads(self, x, y):
        xv = _chk_vec(x, self.input_dim, "x")
        logits = [
            self.biases[o] + sum(self.weights[o][i] * xv[i] for i in range(self.input_dim))
            for o in range(self.output_dim)
        ]
        if self.task == "regression":
            if self.output_dim == 1:
                yv = _chk_finite(y, "y", lo=-1e12, hi=1e12)
                err = logits[0] - yv
                loss = 0.5 * err * err
                dl = [err]
            else:
                yt = _chk_vec(y, self.output_dim, "y")
                inv_d = 1.0 / float(self.output_dim)
                diffs = [logits[o] - yt[o] for o in range(self.output_dim)]
                loss = 0.5 * sum(d * d for d in diffs) * inv_d
                dl = [d * inv_d for d in diffs]
        elif self.output_dim == 1:
            yi = _chk_int(y, "y", lo=0, hi=1)
            yv = float(yi)
            p = _sigmoid(logits[0])
            loss = -(yv * math.log(max(1e-12, p)) + (1.0 - yv) * math.log(max(1e-12, 1.0 - p)))
            dl = [p - yv]
        else:
            yi = _chk_int(y, "y", lo=0, hi=self.output_dim - 1)
            probs = _softmax(logits)
            loss = -math.log(max(1e-12, probs[yi]))
            dl = [probs[o] - (1.0 if o == yi else 0.0) for o in range(self.output_dim)]
        gw = [[dl[o] * xv[i] for i in range(self.input_dim)] for o in range(self.output_dim)]
        return loss, gw, dl

    def loss(self, x, y):
        lval, _, _ = self._compute_grads(x, y)
        return lval

    def step(self, x, y, lr=None, ewc_lambda=None):
        step_lr = self.lr if lr is None else _chk_finite(lr, "lr", lo=1e-6, hi=10.0)
        lam = self.ewc_lambda if ewc_lambda is None else _chk_finite(ewc_lambda, "ewc_lambda", lo=0.0, hi=1e6)
        lval, gw, gb = self._compute_grads(x, y)
        for o in range(self.output_dim):
            b_grad = gb[o]
            if self.has_anchor and lam > 0.0:
                b_grad += lam * self.fisher_b[o] * (self.biases[o] - self.anchor_b[o])
            self.biases[o] -= step_lr * _clip_grad(b_grad, self.grad_clip)
            for i in range(self.input_dim):
                w_grad = gw[o][i] + self.l2 * self.weights[o][i]
                if self.has_anchor and lam > 0.0:
                    w_grad += lam * self.fisher_w[o][i] * (self.weights[o][i] - self.anchor_w[o][i])
                self.weights[o][i] -= step_lr * _clip_grad(w_grad, self.grad_clip)
        self.steps += 1
        return lval

    def fit_epoch(self, samples, lr=None):
        if not samples:
            raise ValueError("samples cannot be empty")
        total = 0.0
        for x, y in samples:
            total += self.step(x, y, lr=lr)
        return total / float(len(samples))

    def consolidate_fisher(self, samples):
        if not samples:
            raise ValueError("samples cannot be empty for Fisher consolidation")
        acc_w = [[0.0] * self.input_dim for _ in range(self.output_dim)]
        acc_b = [0.0] * self.output_dim
        for x, y in samples:
            _, gw, gb = self._compute_grads(x, y)
            for o in range(self.output_dim):
                acc_b[o] += gb[o] * gb[o]
                for i in range(self.input_dim):
                    acc_w[o][i] += gw[o][i] * gw[o][i]
        n = float(len(samples))
        for o in range(self.output_dim):
            self.fisher_b[o] = self.fisher_b[o] + acc_b[o] / n if self.has_anchor else acc_b[o] / n
            self.anchor_b[o] = self.biases[o]
            for i in range(self.input_dim):
                self.fisher_w[o][i] = self.fisher_w[o][i] + acc_w[o][i] / n if self.has_anchor else acc_w[o][i] / n
                self.anchor_w[o][i] = self.weights[o][i]
        self.has_anchor = True
        return {"fisher_trace": sum(self.fisher_b) + sum(sum(r) for r in self.fisher_w)}

    def evaluate(self, samples):
        if not samples:
            raise ValueError("samples cannot be empty")
        tot_loss = 0.0
        correct = 0
        for x, y in samples:
            tot_loss += self.loss(x, y)
            if self.task == "classification":
                yi = _chk_int(y, "y", lo=0, hi=(1 if self.output_dim == 1 else self.output_dim - 1))
                if self.predict(x) == yi:
                    correct += 1
        n = float(len(samples))
        out = {"loss": tot_loss / n, "count": len(samples)}
        if self.task == "classification":
            out["accuracy"] = float(correct) / n
        return out

    def export_state(self):
        return {
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "task": self.task,
            "lr": self.lr,
            "l2": self.l2,
            "grad_clip": self.grad_clip,
            "ewc_lambda": self.ewc_lambda,
            "weights": [list(r) for r in self.weights],
            "biases": list(self.biases),
            "fisher_w": [list(r) for r in self.fisher_w],
            "fisher_b": list(self.fisher_b),
            "anchor_w": [list(r) for r in self.anchor_w],
            "anchor_b": list(self.anchor_b),
            "has_anchor": self.has_anchor,
            "steps": self.steps,
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("OnlineLinearLearner state must be dict")
        in_d = _chk_int(data.get("input_dim"), "input_dim", lo=1)
        out_d = _chk_int(data.get("output_dim"), "output_dim", lo=1)
        task = data.get("task")
        if task not in ("classification", "regression"):
            raise ValueError("Invalid task")
        lr = _chk_finite(data.get("lr", 0.1), "lr", lo=1e-6, hi=10.0)
        l2 = _chk_finite(data.get("l2", 1e-4), "l2", lo=0.0, hi=10.0)
        grad_clip = _chk_finite(data.get("grad_clip", 5.0), "grad_clip", lo=0.01, hi=1000.0)
        ewc_lambda = _chk_finite(data.get("ewc_lambda", 0.0), "ewc_lambda", lo=0.0, hi=1e6)
        w = _chk_mat(data.get("weights"), out_d, in_d, "weights")
        b = _chk_vec(data.get("biases"), out_d, "biases")
        fw = _chk_mat(data.get("fisher_w", [[0.0] * in_d for _ in range(out_d)]), out_d, in_d, "fisher_w", lo=0.0)
        fb = _chk_vec(data.get("fisher_b", [0.0] * out_d), out_d, "fisher_b")
        if any(v < 0.0 for v in fb):
            raise ValueError("fisher_b cannot be negative")
        aw = _chk_mat(data.get("anchor_w", [[0.0] * in_d for _ in range(out_d)]), out_d, in_d, "anchor_w")
        ab = _chk_vec(data.get("anchor_b", [0.0] * out_d), out_d, "anchor_b")
        has_anchor = data.get("has_anchor", False)
        if not isinstance(has_anchor, bool):
            raise ValueError("has_anchor must be bool")
        steps = _chk_int(data.get("steps", 0), "steps", lo=0)

        self.input_dim = in_d
        self.output_dim = out_d
        self.task = task
        self.lr = lr
        self.l2 = l2
        self.grad_clip = grad_clip
        self.ewc_lambda = ewc_lambda
        self.weights = w
        self.biases = b
        self.fisher_w = fw
        self.fisher_b = fb
        self.anchor_w = aw
        self.anchor_b = ab
        self.has_anchor = has_anchor
        self.steps = steps


class MLPNetwork:
    """Pure-stdlib two-layer tanh neural network with deterministic init, EWC Fisher support, and latent readout."""

    def __init__(self, input_dim, hidden_dim=16, output_dim=1, task="classification", lr=0.05, l2=1e-4, grad_clip=5.0, seed=17):
        self.input_dim = _chk_int(input_dim, "input_dim", lo=1)
        self.hidden_dim = _chk_int(hidden_dim, "hidden_dim", lo=1)
        self.output_dim = _chk_int(output_dim, "output_dim", lo=1)
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'")
        self.task = task
        self.lr = _chk_finite(lr, "lr", lo=1e-6, hi=10.0)
        self.l2 = _chk_finite(l2, "l2", lo=0.0, hi=10.0)
        self.grad_clip = _chk_finite(grad_clip, "grad_clip", lo=0.01, hi=1000.0)
        self.seed = _chk_int(seed, "seed", lo=0)
        rng = Rng(self.seed)
        std1 = math.sqrt(2.0 / float(self.input_dim + self.hidden_dim))
        std2 = math.sqrt(2.0 / float(self.hidden_dim + self.output_dim))
        self.w1 = [[_gauss_pair(rng, std1) for _ in range(self.input_dim)] for _ in range(self.hidden_dim)]
        self.b1 = [0.0] * self.hidden_dim
        self.w2 = [[_gauss_pair(rng, std2) for _ in range(self.hidden_dim)] for _ in range(self.output_dim)]
        self.b2 = [0.0] * self.output_dim
        self.ewc_anchor = None
        self.ewc_fisher = None
        self.steps = 0

    def _forward(self, x):
        xv = _chk_vec(x, self.input_dim, "x")
        h = [
            math.tanh(self.b1[j] + sum(self.w1[j][i] * xv[i] for i in range(self.input_dim)))
            for j in range(self.hidden_dim)
        ]
        out = [
            self.b2[o] + sum(self.w2[o][j] * h[j] for j in range(self.hidden_dim))
            for o in range(self.output_dim)
        ]
        return xv, h, out

    def encode_hidden(self, x):
        _, h, _ = self._forward(x)
        return h

    def predict_proba(self, x):
        _, _, logits = self._forward(x)
        if self.task == "regression":
            return logits
        if self.output_dim == 1:
            p = _sigmoid(logits[0])
            return [1.0 - p, p]
        return _softmax(logits)

    def predict(self, x):
        if self.task == "regression":
            _, _, out = self._forward(x)
            return out[0] if self.output_dim == 1 else out
        probs = self.predict_proba(x)
        if self.output_dim == 1:
            return 1 if probs[1] >= 0.5 else 0
        return max(range(self.output_dim), key=lambda k: (probs[k], -k))

    def _grads(self, x, y):
        xv, h, logits = self._forward(x)
        if self.task == "regression":
            if self.output_dim == 1:
                yv = _chk_finite(y, "y", lo=-1e12, hi=1e12)
                err = logits[0] - yv
                loss = 0.5 * err * err
                d_out = [err]
            else:
                yt = _chk_vec(y, self.output_dim, "y")
                inv_d = 1.0 / float(self.output_dim)
                diffs = [logits[o] - yt[o] for o in range(self.output_dim)]
                loss = 0.5 * sum(d * d for d in diffs) * inv_d
                d_out = [d * inv_d for d in diffs]
        elif self.output_dim == 1:
            yi = _chk_int(y, "y", lo=0, hi=1)
            yv = float(yi)
            p = _sigmoid(logits[0])
            loss = -(yv * math.log(max(1e-12, p)) + (1.0 - yv) * math.log(max(1e-12, 1.0 - p)))
            d_out = [p - yv]
        else:
            yi = _chk_int(y, "y", lo=0, hi=self.output_dim - 1)
            probs = _softmax(logits)
            loss = -math.log(max(1e-12, probs[yi]))
            d_out = [probs[o] - (1.0 if o == yi else 0.0) for o in range(self.output_dim)]

        gw2 = [[d_out[o] * h[j] for j in range(self.hidden_dim)] for o in range(self.output_dim)]
        dh = [
            sum(d_out[o] * self.w2[o][j] for o in range(self.output_dim)) * (1.0 - h[j] * h[j])
            for j in range(self.hidden_dim)
        ]
        gw1 = [[dh[j] * xv[i] for i in range(self.input_dim)] for j in range(self.hidden_dim)]
        return loss, gw1, dh, gw2, d_out

    def loss(self, x, y):
        lval, _, _, _, _ = self._grads(x, y)
        return lval

    def step(self, x, y, lr=None, ewc_lambda=0.0):
        step_lr = self.lr if lr is None else _chk_finite(lr, "lr", lo=1e-6, hi=10.0)
        lam = _chk_finite(ewc_lambda, "ewc_lambda", lo=0.0, hi=1e6)
        lval, gw1, gb1, gw2, gb2 = self._grads(x, y)
        has_ewc = self.ewc_anchor is not None and self.ewc_fisher is not None and lam > 0.0
        for o in range(self.output_dim):
            g_b2 = gb2[o]
            if has_ewc:
                g_b2 += lam * self.ewc_fisher["b2"][o] * (self.b2[o] - self.ewc_anchor["b2"][o])
            self.b2[o] -= step_lr * _clip_grad(g_b2, self.grad_clip)
            for j in range(self.hidden_dim):
                g_w2 = gw2[o][j] + self.l2 * self.w2[o][j]
                if has_ewc:
                    g_w2 += lam * self.ewc_fisher["w2"][o][j] * (self.w2[o][j] - self.ewc_anchor["w2"][o][j])
                self.w2[o][j] -= step_lr * _clip_grad(g_w2, self.grad_clip)
        for j in range(self.hidden_dim):
            g_b1 = gb1[j]
            if has_ewc:
                g_b1 += lam * self.ewc_fisher["b1"][j] * (self.b1[j] - self.ewc_anchor["b1"][j])
            self.b1[j] -= step_lr * _clip_grad(g_b1, self.grad_clip)
            for i in range(self.input_dim):
                g_w1 = gw1[j][i] + self.l2 * self.w1[j][i]
                if has_ewc:
                    g_w1 += lam * self.ewc_fisher["w1"][j][i] * (self.w1[j][i] - self.ewc_anchor["w1"][j][i])
                self.w1[j][i] -= step_lr * _clip_grad(g_w1, self.grad_clip)
        self.steps += 1
        return lval

    def consolidate_fisher(self, samples):
        if not samples:
            raise ValueError("samples cannot be empty")
        fw1 = [[0.0] * self.input_dim for _ in range(self.hidden_dim)]
        fb1 = [0.0] * self.hidden_dim
        fw2 = [[0.0] * self.hidden_dim for _ in range(self.output_dim)]
        fb2 = [0.0] * self.output_dim
        for x, y in samples:
            _, gw1, gb1, gw2, gb2 = self._grads(x, y)
            for o in range(self.output_dim):
                fb2[o] += gb2[o] * gb2[o]
                for j in range(self.hidden_dim):
                    fw2[o][j] += gw2[o][j] * gw2[o][j]
            for j in range(self.hidden_dim):
                fb1[j] += gb1[j] * gb1[j]
                for i in range(self.input_dim):
                    fw1[j][i] += gw1[j][i] * gw1[j][i]
        n = float(len(samples))
        prev = self.ewc_fisher
        self.ewc_fisher = {
            "w1": [[(prev["w1"][j][i] if prev else 0.0) + fw1[j][i] / n for i in range(self.input_dim)] for j in range(self.hidden_dim)],
            "b1": [(prev["b1"][j] if prev else 0.0) + fb1[j] / n for j in range(self.hidden_dim)],
            "w2": [[(prev["w2"][o][j] if prev else 0.0) + fw2[o][j] / n for j in range(self.hidden_dim)] for o in range(self.output_dim)],
            "b2": [(prev["b2"][o] if prev else 0.0) + fb2[o] / n for o in range(self.output_dim)],
        }
        self.ewc_anchor = {
            "w1": [list(r) for r in self.w1],
            "b1": list(self.b1),
            "w2": [list(r) for r in self.w2],
            "b2": list(self.b2),
        }
        trace = (
            sum(self.ewc_fisher["b1"])
            + sum(self.ewc_fisher["b2"])
            + sum(sum(r) for r in self.ewc_fisher["w1"])
            + sum(sum(r) for r in self.ewc_fisher["w2"])
        )
        return {"fisher_trace": trace}

    def evaluate(self, samples):
        if not samples:
            raise ValueError("samples cannot be empty")
        tot_loss = 0.0
        correct = 0
        for x, y in samples:
            tot_loss += self.loss(x, y)
            if self.task == "classification":
                yi = _chk_int(y, "y", lo=0, hi=(1 if self.output_dim == 1 else self.output_dim - 1))
                if self.predict(x) == yi:
                    correct += 1
        n = float(len(samples))
        res = {"loss": tot_loss / n, "count": len(samples)}
        if self.task == "classification":
            res["accuracy"] = float(correct) / n
        return res

    def export_state(self):
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
            "task": self.task,
            "lr": self.lr,
            "l2": self.l2,
            "grad_clip": self.grad_clip,
            "seed": self.seed,
            "w1": [list(r) for r in self.w1],
            "b1": list(self.b1),
            "w2": [list(r) for r in self.w2],
            "b2": list(self.b2),
            "ewc_anchor": json.loads(json.dumps(self.ewc_anchor)) if self.ewc_anchor is not None else None,
            "ewc_fisher": json.loads(json.dumps(self.ewc_fisher)) if self.ewc_fisher is not None else None,
            "steps": self.steps,
        }

    def _validate_ewc_dict(self, raw, in_d, hid_d, out_d, name, lo=None):
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise ValueError(f"{name} must be a dict or None")
        return {
            "w1": _chk_mat(raw.get("w1"), hid_d, in_d, f"{name}.w1", lo=lo if lo is not None else -1e12),
            "b1": _chk_vec(raw.get("b1"), hid_d, f"{name}.b1"),
            "w2": _chk_mat(raw.get("w2"), out_d, hid_d, f"{name}.w2", lo=lo if lo is not None else -1e12),
            "b2": _chk_vec(raw.get("b2"), out_d, f"{name}.b2"),
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("MLPNetwork state must be dict")
        in_d = _chk_int(data.get("input_dim"), "input_dim", lo=1)
        hid_d = _chk_int(data.get("hidden_dim"), "hidden_dim", lo=1)
        out_d = _chk_int(data.get("output_dim"), "output_dim", lo=1)
        task = data.get("task")
        if task not in ("classification", "regression"):
            raise ValueError("Invalid MLP task")
        lr = _chk_finite(data.get("lr", 0.05), "lr", lo=1e-6, hi=10.0)
        l2 = _chk_finite(data.get("l2", 1e-4), "l2", lo=0.0, hi=10.0)
        grad_clip = _chk_finite(data.get("grad_clip", 5.0), "grad_clip", lo=0.01, hi=1000.0)
        seed = _chk_int(data.get("seed", 17), "seed", lo=0)
        w1 = _chk_mat(data.get("w1"), hid_d, in_d, "w1")
        b1 = _chk_vec(data.get("b1"), hid_d, "b1")
        w2 = _chk_mat(data.get("w2"), out_d, hid_d, "w2")
        b2 = _chk_vec(data.get("b2"), out_d, "b2")
        ewc_a = self._validate_ewc_dict(data.get("ewc_anchor"), in_d, hid_d, out_d, "ewc_anchor")
        ewc_f = self._validate_ewc_dict(data.get("ewc_fisher"), in_d, hid_d, out_d, "ewc_fisher", lo=0.0)
        if ewc_f is not None:
            for k in ("b1", "b2"):
                if any(v < 0.0 for v in ewc_f[k]):
                    raise ValueError(f"ewc_fisher.{k} cannot be negative")
        if (ewc_a is None) != (ewc_f is None):
            raise ValueError("ewc_anchor and ewc_fisher must both be present or both None")
        steps = _chk_int(data.get("steps", 0), "steps", lo=0)

        self.input_dim = in_d
        self.hidden_dim = hid_d
        self.output_dim = out_d
        self.task = task
        self.lr = lr
        self.l2 = l2
        self.grad_clip = grad_clip
        self.seed = seed
        self.w1 = w1
        self.b1 = b1
        self.w2 = w2
        self.b2 = b2
        self.ewc_anchor = ewc_a
        self.ewc_fisher = ewc_f
        self.steps = steps


class StreamingKMeans:
    """Unsupervised streaming/mini-batch K-Means clustering with seeded initialization and empty-cluster rescue."""

    def __init__(self, n_clusters=4, dim=8, lr=0.2, seed=17):
        self.n_clusters = _chk_int(n_clusters, "n_clusters", lo=1)
        self.dim = _chk_int(dim, "dim", lo=1)
        self.lr = _chk_finite(lr, "lr", lo=1e-4, hi=1.0)
        self.seed = _chk_int(seed, "seed", lo=0)
        self.centroids = []
        self.counts = []

    def _dist2(self, a, b):
        return sum((x - y) * (x - y) for x, y in zip(a, b))

    def assign(self, x):
        xv = _chk_vec(x, self.dim, "x")
        if not self.centroids:
            return 0, 0.0
        best_idx = 0
        best_d = self._dist2(xv, self.centroids[0])
        for k in range(1, len(self.centroids)):
            d = self._dist2(xv, self.centroids[k])
            if d < best_d:
                best_d = d
                best_idx = k
        return best_idx, best_d

    def fit_step(self, x):
        xv = _chk_vec(x, self.dim, "x")
        if len(self.centroids) < self.n_clusters:
            # Avoid adding exact duplicate centroids while initializing under capacity.
            for idx, c in enumerate(self.centroids):
                if self._dist2(xv, c) <= 1e-12:
                    self.counts[idx] += 1
                    return idx, 0.0
            self.centroids.append(list(xv))
            self.counts.append(1)
            return len(self.centroids) - 1, 0.0
        idx, d2 = self.assign(xv)
        self.counts[idx] += 1
        step = min(1.0, max(self.lr, 1.0 / float(self.counts[idx])))
        c = self.centroids[idx]
        for i in range(self.dim):
            c[i] += step * (xv[i] - c[i])
        return idx, d2

    def fit(self, samples, epochs=3):
        if not samples:
            raise ValueError("samples cannot be empty")
        ep = _chk_int(epochs, "epochs", lo=1)
        vecs = [_chk_vec(s, self.dim, "sample") for s in samples]
        if not self.centroids:
            self.centroids = [list(vecs[0])]
            self.counts = [1]
        # Greedily seed any remaining empty centroids via furthest-point initialization without wiping prior state.
        while len(self.centroids) < self.n_clusters:
            candidates = [v for v in vecs if min(self._dist2(v, c) for c in self.centroids) > 1e-12]
            if not candidates:
                break
            furthest = max(candidates, key=lambda v: min(self._dist2(v, c) for c in self.centroids))
            self.centroids.append(list(furthest))
            self.counts.append(1)

        last_mse = 0.0
        for _ in range(ep):
            tot = 0.0
            for v in vecs:
                _, d2 = self.fit_step(v)
                tot += d2
            last_mse = tot / float(len(vecs))
        return {"mse": last_mse, "k": len(self.centroids)}

    def quantization_error(self, samples):
        if not samples:
            raise ValueError("samples cannot be empty")
        tot = sum(self.assign(x)[1] for x in samples)
        return tot / float(len(samples))

    def export_state(self):
        return {
            "n_clusters": self.n_clusters,
            "dim": self.dim,
            "lr": self.lr,
            "seed": self.seed,
            "centroids": [list(c) for c in self.centroids],
            "counts": list(self.counts),
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("StreamingKMeans state must be dict")
        nc = _chk_int(data.get("n_clusters"), "n_clusters", lo=1)
        d = _chk_int(data.get("dim"), "dim", lo=1)
        lr = _chk_finite(data.get("lr", 0.2), "lr", lo=1e-4, hi=1.0)
        seed = _chk_int(data.get("seed", 17), "seed", lo=0)
        raw_cents = data.get("centroids", [])
        raw_cnts = data.get("counts", [])
        if not isinstance(raw_cents, list) or not isinstance(raw_cnts, list):
            raise ValueError("centroids and counts must be lists")
        cents = [_chk_vec(c, d, "centroid") for c in raw_cents]
        cnts = [_chk_int(c, "count", lo=0) for c in raw_cnts]
        if len(cents) != len(cnts) or len(cents) > nc:
            raise ValueError("Invalid centroids/counts shape")
        self.n_clusters = nc
        self.dim = d
        self.lr = lr
        self.seed = seed
        self.centroids = cents
        self.counts = cnts


class ContrastivePredictiveLearner:
    """Self-supervised InfoNCE temporal predictive encoder (z_t -> z_hat_{t+1}) trained without labels."""

    def __init__(self, obs_dim, latent_dim=4, lr=0.05, l2=1e-4, seed=17):
        self.obs_dim = _chk_int(obs_dim, "obs_dim", lo=1)
        self.latent_dim = _chk_int(latent_dim, "latent_dim", lo=1)
        self.lr = _chk_finite(lr, "lr", lo=1e-5, hi=5.0)
        self.l2 = _chk_finite(l2, "l2", lo=0.0, hi=5.0)
        self.seed = _chk_int(seed, "seed", lo=0)
        rng = Rng(self.seed)
        s_enc = math.sqrt(2.0 / float(self.obs_dim + self.latent_dim))
        s_tr = math.sqrt(1.0 / float(self.latent_dim))
        self.w_enc = [[_gauss_pair(rng, s_enc) for _ in range(self.obs_dim)] for _ in range(self.latent_dim)]
        self.b_enc = [0.0] * self.latent_dim
        self.w_trans = [[(1.0 if i == j else 0.0) + _gauss_pair(rng, s_tr * 0.2) for j in range(self.latent_dim)] for i in range(self.latent_dim)]
        self.steps = 0

    def encode(self, x):
        xv = _chk_vec(x, self.obs_dim, "x")
        return [
            math.tanh(self.b_enc[j] + sum(self.w_enc[j][i] * xv[i] for i in range(self.obs_dim)))
            for j in range(self.latent_dim)
        ]

    def predict_next_latent(self, z):
        zv = _chk_vec(z, self.latent_dim, "z")
        return [sum(self.w_trans[k][j] * zv[j] for j in range(self.latent_dim)) for k in range(self.latent_dim)]

    def step_contrastive(self, x_t, x_pos, negatives, temp=0.5):
        if not isinstance(negatives, (list, tuple)) or not negatives:
            raise ValueError("negatives must be a non-empty list/tuple")
        tau = _chk_finite(temp, "temp", lo=0.05, hi=10.0)
        xt = _chk_vec(x_t, self.obs_dim, "x_t")
        xp = _chk_vec(x_pos, self.obs_dim, "x_pos")
        negs_x = [_chk_vec(xn, self.obs_dim, "neg") for xn in negatives]

        zt = self.encode(xt)
        z_pred = self.predict_next_latent(zt)
        zp = self.encode(xp)
        z_negs = [self.encode(xn) for xn in negs_x]

        candidates = [zp] + z_negs
        logits = [sum(z_pred[k] * cand[k] for k in range(self.latent_dim)) / tau for cand in candidates]
        probs = _softmax(logits)
        loss = -math.log(max(1e-12, probs[0]))

        d_zpred = [0.0] * self.latent_dim
        for m, cand in enumerate(candidates):
            coef = (probs[m] - (1.0 if m == 0 else 0.0)) / tau
            for k in range(self.latent_dim):
                d_zpred[k] += coef * cand[k]

        d_targets = []
        for m in range(len(candidates)):
            coef = (probs[m] - (1.0 if m == 0 else 0.0)) / tau
            d_targets.append([coef * z_pred[k] for k in range(self.latent_dim)])

        d_zt = [sum(d_zpred[k] * self.w_trans[k][j] for k in range(self.latent_dim)) for j in range(self.latent_dim)]

        # Update transition weights cleanly.
        for k in range(self.latent_dim):
            for j in range(self.latent_dim):
                g = _clip_grad(d_zpred[k] * zt[j] + self.l2 * self.w_trans[k][j], 5.0)
                self.w_trans[k][j] -= self.lr * g

        # Accumulate exact symmetric encoder gradients across query, positive, and negatives, applying L2 decay ONCE.
        gw_enc = [[0.0] * self.obs_dim for _ in range(self.latent_dim)]
        gb_enc = [0.0] * self.latent_dim
        for x_vec, z_vec, d_z in [(xt, zt, d_zt), (xp, zp, d_targets[0])] + list(zip(negs_x, z_negs, d_targets[1:])):
            for j in range(self.latent_dim):
                dt = d_z[j] * (1.0 - z_vec[j] * z_vec[j])
                gb_enc[j] += dt
                for i in range(self.obs_dim):
                    gw_enc[j][i] += dt * x_vec[i]

        for j in range(self.latent_dim):
            self.b_enc[j] -= self.lr * _clip_grad(gb_enc[j], 5.0)
            for i in range(self.obs_dim):
                g = _clip_grad(gw_enc[j][i] + self.l2 * self.w_enc[j][i], 5.0)
                self.w_enc[j][i] -= self.lr * g
        self.steps += 1
        return loss

    def fit_sequences(self, sequences, epochs=10, seed=None):
        if not sequences:
            raise ValueError("sequences cannot be empty")
        ep = _chk_int(epochs, "epochs", lo=1)
        rng = Rng(self.seed if seed is None else _chk_int(seed, "seed", lo=0))
        validated_seqs = []
        all_frames = []
        for s_idx, seq in enumerate(sequences):
            if not isinstance(seq, (list, tuple)):
                raise ValueError(f"sequences[{s_idx}] must be a list/tuple of vectors")
            vseq = [_chk_vec(pt, self.obs_dim, f"seq[{s_idx}][{p_i}]") for p_i, pt in enumerate(seq)]
            validated_seqs.append(vseq)
            all_frames.extend(vseq)
        if len(all_frames) < 3:
            raise ValueError("Need at least 3 total frames for contrastive negatives")
        last_loss = 0.0
        for _ in range(ep):
            tot = 0.0
            cnt = 0
            for seq in validated_seqs:
                for idx in range(len(seq) - 1):
                    negs = [rng.choice(all_frames) for _ in range(min(4, len(all_frames)))]
                    tot += self.step_contrastive(seq[idx], seq[idx + 1], negs)
                    cnt += 1
            last_loss = tot / float(max(1, cnt))
        return last_loss

    def export_state(self):
        return {
            "obs_dim": self.obs_dim,
            "latent_dim": self.latent_dim,
            "lr": self.lr,
            "l2": self.l2,
            "seed": self.seed,
            "w_enc": [list(r) for r in self.w_enc],
            "b_enc": list(self.b_enc),
            "w_trans": [list(r) for r in self.w_trans],
            "steps": self.steps,
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("ContrastivePredictiveLearner state must be dict")
        od = _chk_int(data.get("obs_dim"), "obs_dim", lo=1)
        ld = _chk_int(data.get("latent_dim"), "latent_dim", lo=1)
        lr = _chk_finite(data.get("lr", 0.05), "lr", lo=1e-5, hi=5.0)
        l2 = _chk_finite(data.get("l2", 1e-4), "l2", lo=0.0, hi=5.0)
        seed = _chk_int(data.get("seed", 17), "seed", lo=0)
        we = _chk_mat(data.get("w_enc"), ld, od, "w_enc")
        be = _chk_vec(data.get("b_enc"), ld, "b_enc")
        wt = _chk_mat(data.get("w_trans"), ld, ld, "w_trans")
        steps = _chk_int(data.get("steps", 0), "steps", lo=0)

        self.obs_dim = od
        self.latent_dim = ld
        self.lr = lr
        self.l2 = l2
        self.seed = seed
        self.w_enc = we
        self.b_enc = be
        self.w_trans = wt
        self.steps = steps


class SharedTrunkMultitaskLearner:
    """Multitask shared feature trunk + per-task classification/regression heads enabling forward transfer."""

    def __init__(self, input_dim, hidden_dim=12, lr=0.05, l2=1e-4, seed=17):
        self.input_dim = _chk_int(input_dim, "input_dim", lo=1)
        self.hidden_dim = _chk_int(hidden_dim, "hidden_dim", lo=1)
        self.lr = _chk_finite(lr, "lr", lo=1e-6, hi=10.0)
        self.l2 = _chk_finite(l2, "l2", lo=0.0, hi=10.0)
        self.seed = _chk_int(seed, "seed", lo=0)
        rng = Rng(self.seed)
        std = math.sqrt(2.0 / float(self.input_dim + self.hidden_dim))
        self.w_trunk = [[_gauss_pair(rng, std) for _ in range(self.input_dim)] for _ in range(self.hidden_dim)]
        self.b_trunk = [0.0] * self.hidden_dim
        self.heads = {}

    def register_task(self, task_name, output_dim=1, task="classification"):
        if not isinstance(task_name, str) or not task_name.strip():
            raise ValueError("task_name must be non-empty str")
        od = _chk_int(output_dim, "output_dim", lo=1)
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'")
        self.heads[task_name] = {
            "output_dim": od,
            "task": task,
            "w": [[0.0] * self.hidden_dim for _ in range(od)],
            "b": [0.0] * od,
        }
        return task_name

    def encode(self, x):
        xv = _chk_vec(x, self.input_dim, "x")
        return [
            math.tanh(self.b_trunk[j] + sum(self.w_trunk[j][i] * xv[i] for i in range(self.input_dim)))
            for j in range(self.hidden_dim)
        ]

    def predict_proba(self, task_name, x):
        if task_name not in self.heads:
            raise KeyError(f"Unknown task: {task_name}")
        head = self.heads[task_name]
        h = self.encode(x)
        logits = [head["b"][o] + sum(head["w"][o][j] * h[j] for j in range(self.hidden_dim)) for o in range(head["output_dim"])]
        if head["task"] == "regression":
            return logits
        if head["output_dim"] == 1:
            p = _sigmoid(logits[0])
            return [1.0 - p, p]
        return _softmax(logits)

    def predict(self, task_name, x):
        if task_name not in self.heads:
            raise KeyError(f"Unknown task: {task_name}")
        head = self.heads[task_name]
        probs = self.predict_proba(task_name, x)
        if head["task"] == "regression":
            return probs[0] if head["output_dim"] == 1 else probs
        if head["output_dim"] == 1:
            return 1 if probs[1] >= 0.5 else 0
        return max(range(head["output_dim"]), key=lambda k: (probs[k], -k))

    def _loss_and_dout(self, head, logits, y):
        od = head["output_dim"]
        if head["task"] == "regression":
            if od == 1:
                yv = _chk_finite(y, "y", lo=-1e12, hi=1e12)
                d_out = [logits[0] - yv]
                loss = 0.5 * d_out[0] * d_out[0]
            else:
                yt = _chk_vec(y, od, "y")
                inv_d = 1.0 / float(od)
                diffs = [logits[o] - yt[o] for o in range(od)]
                loss = 0.5 * sum(d * d for d in diffs) * inv_d
                d_out = [d * inv_d for d in diffs]
        elif od == 1:
            yi = _chk_int(y, "y", lo=0, hi=1)
            yv = float(yi)
            p = _sigmoid(logits[0])
            loss = -(yv * math.log(max(1e-12, p)) + (1.0 - yv) * math.log(max(1e-12, 1.0 - p)))
            d_out = [p - yv]
        else:
            yi = _chk_int(y, "y", lo=0, hi=od - 1)
            probs = _softmax(logits)
            loss = -math.log(max(1e-12, probs[yi]))
            d_out = [probs[o] - (1.0 if o == yi else 0.0) for o in range(od)]
        return loss, d_out

    def step(self, task_name, x, y, freeze_trunk=False, lr=None):
        if task_name not in self.heads:
            raise KeyError(f"Unknown task: {task_name}")
        if not isinstance(freeze_trunk, bool):
            raise ValueError("freeze_trunk must be bool")
        step_lr = self.lr if lr is None else _chk_finite(lr, "lr", lo=1e-6, hi=10.0)
        head = self.heads[task_name]
        xv = _chk_vec(x, self.input_dim, "x")
        h = self.encode(xv)
        od = head["output_dim"]
        logits = [head["b"][o] + sum(head["w"][o][j] * h[j] for j in range(self.hidden_dim)) for o in range(od)]
        loss, d_out = self._loss_and_dout(head, logits, y)

        dh = [
            sum(d_out[o] * head["w"][o][j] for o in range(od)) * (1.0 - h[j] * h[j])
            for j in range(self.hidden_dim)
        ]
        for o in range(od):
            head["b"][o] -= step_lr * _clip_grad(d_out[o], 5.0)
            for j in range(self.hidden_dim):
                g = _clip_grad(d_out[o] * h[j] + self.l2 * head["w"][o][j], 5.0)
                head["w"][o][j] -= step_lr * g

        if not freeze_trunk:
            for j in range(self.hidden_dim):
                self.b_trunk[j] -= step_lr * _clip_grad(dh[j], 5.0)
                for i in range(self.input_dim):
                    g = _clip_grad(dh[j] * xv[i] + self.l2 * self.w_trunk[j][i], 5.0)
                    self.w_trunk[j][i] -= step_lr * g
        return loss

    def evaluate(self, task_name, samples):
        if task_name not in self.heads:
            raise KeyError(f"Unknown task: {task_name}")
        if not samples:
            raise ValueError("samples cannot be empty")
        head = self.heads[task_name]
        od = head["output_dim"]
        tot_loss = 0.0
        correct = 0
        for x, y in samples:
            h = self.encode(x)
            logits = [head["b"][o] + sum(head["w"][o][j] * h[j] for j in range(self.hidden_dim)) for o in range(od)]
            loss, _ = self._loss_and_dout(head, logits, y)
            tot_loss += loss
            if head["task"] == "classification":
                yi = _chk_int(y, "y", lo=0, hi=(1 if od == 1 else od - 1))
                if self.predict(task_name, x) == yi:
                    correct += 1
        n = float(len(samples))
        out = {"loss": tot_loss / n, "count": len(samples)}
        if head["task"] == "classification":
            out["accuracy"] = float(correct) / n
        return out

    def export_state(self):
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "lr": self.lr,
            "l2": self.l2,
            "seed": self.seed,
            "w_trunk": [list(r) for r in self.w_trunk],
            "b_trunk": list(self.b_trunk),
            "heads": {
                k: {"output_dim": v["output_dim"], "task": v["task"], "w": [list(r) for r in v["w"]], "b": list(v["b"])}
                for k, v in self.heads.items()
            },
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("SharedTrunkMultitaskLearner state must be dict")
        in_d = _chk_int(data.get("input_dim"), "input_dim", lo=1)
        hid_d = _chk_int(data.get("hidden_dim"), "hidden_dim", lo=1)
        lr = _chk_finite(data.get("lr", 0.05), "lr", lo=1e-6, hi=10.0)
        l2 = _chk_finite(data.get("l2", 1e-4), "l2", lo=0.0, hi=10.0)
        seed = _chk_int(data.get("seed", 17), "seed", lo=0)
        wt = _chk_mat(data.get("w_trunk"), hid_d, in_d, "w_trunk")
        bt = _chk_vec(data.get("b_trunk"), hid_d, "b_trunk")
        raw_heads = data.get("heads", {})
        if not isinstance(raw_heads, dict):
            raise ValueError("Invalid heads dict")
        heads = {}
        for k, h in raw_heads.items():
            if not isinstance(k, str) or not k.strip() or not isinstance(h, dict):
                raise ValueError("Invalid head entry")
            od = _chk_int(h.get("output_dim"), "output_dim", lo=1)
            task = h.get("task")
            if task not in ("classification", "regression"):
                raise ValueError(f"Invalid head task for {k}")
            hw = _chk_mat(h.get("w"), od, hid_d, f"heads[{k}].w")
            hb = _chk_vec(h.get("b"), od, f"heads[{k}].b")
            heads[k] = {"output_dim": od, "task": task, "w": hw, "b": hb}

        self.input_dim = in_d
        self.hidden_dim = hid_d
        self.lr = lr
        self.l2 = l2
        self.seed = seed
        self.w_trunk = wt
        self.b_trunk = bt
        self.heads = heads


class ReptileMetaLearner:
    """First-order Reptile meta-learner discovering fast-adapting weight initializations across task families."""

    def __init__(self, input_dim, hidden_dim=8, output_dim=1, task="classification", meta_lr=0.3, inner_lr=0.1, inner_steps=5, seed=17):
        self.input_dim = _chk_int(input_dim, "input_dim", lo=1)
        self.hidden_dim = _chk_int(hidden_dim, "hidden_dim", lo=1)
        self.output_dim = _chk_int(output_dim, "output_dim", lo=1)
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'")
        self.task = task
        self.meta_lr = _chk_finite(meta_lr, "meta_lr", lo=1e-4, hi=2.0)
        self.inner_lr = _chk_finite(inner_lr, "inner_lr", lo=1e-5, hi=5.0)
        self.inner_steps = _chk_int(inner_steps, "inner_steps", lo=1)
        self.seed = _chk_int(seed, "seed", lo=0)
        self.meta_net = MLPNetwork(input_dim, hidden_dim, output_dim, task=task, lr=self.inner_lr, seed=self.seed)
        self.meta_updates = 0

    def _clone_meta(self):
        clone = MLPNetwork(self.input_dim, self.hidden_dim, self.output_dim, task=self.task, lr=self.inner_lr, seed=self.seed)
        clone.load_state(self.meta_net.export_state())
        return clone

    def meta_step(self, task_batches):
        if not task_batches:
            raise ValueError("task_batches cannot be empty")
        sum_dw1 = [[0.0] * self.input_dim for _ in range(self.hidden_dim)]
        sum_db1 = [0.0] * self.hidden_dim
        sum_dw2 = [[0.0] * self.hidden_dim for _ in range(self.output_dim)]
        sum_db2 = [0.0] * self.output_dim
        tot_loss = 0.0
        for samples in task_batches:
            if not samples:
                raise ValueError("Each task batch must be non-empty")
            worker = self._clone_meta()
            for step_idx in range(self.inner_steps):
                x, y = samples[step_idx % len(samples)]
                tot_loss += worker.step(x, y, lr=self.inner_lr)
            for j in range(self.hidden_dim):
                sum_db1[j] += worker.b1[j] - self.meta_net.b1[j]
                for i in range(self.input_dim):
                    sum_dw1[j][i] += worker.w1[j][i] - self.meta_net.w1[j][i]
            for o in range(self.output_dim):
                sum_db2[o] += worker.b2[o] - self.meta_net.b2[o]
                for j in range(self.hidden_dim):
                    sum_dw2[o][j] += worker.w2[o][j] - self.meta_net.w2[o][j]

        n_t = float(len(task_batches))
        scale = self.meta_lr / n_t
        for j in range(self.hidden_dim):
            self.meta_net.b1[j] += scale * sum_db1[j]
            for i in range(self.input_dim):
                self.meta_net.w1[j][i] += scale * sum_dw1[j][i]
        for o in range(self.output_dim):
            self.meta_net.b2[o] += scale * sum_db2[o]
            for j in range(self.hidden_dim):
                self.meta_net.w2[o][j] += scale * sum_dw2[o][j]
        self.meta_updates += 1
        return tot_loss / (n_t * float(self.inner_steps))

    def adapt(self, support_samples, steps=None, lr=None):
        if not support_samples:
            raise ValueError("support_samples cannot be empty")
        k_steps = self.inner_steps if steps is None else _chk_int(steps, "steps", lo=1)
        step_lr = self.inner_lr if lr is None else _chk_finite(lr, "lr", lo=1e-5, hi=5.0)
        adapted = self._clone_meta()
        for step_idx in range(k_steps):
            x, y = support_samples[step_idx % len(support_samples)]
            adapted.step(x, y, lr=step_lr)
        return adapted

    def export_state(self):
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
            "task": self.task,
            "meta_lr": self.meta_lr,
            "inner_lr": self.inner_lr,
            "inner_steps": self.inner_steps,
            "seed": self.seed,
            "meta_updates": self.meta_updates,
            "meta_net": self.meta_net.export_state(),
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("ReptileMetaLearner state must be dict")
        net = MLPNetwork(1, 1, 1)
        net.load_state(data.get("meta_net"))
        meta_lr = _chk_finite(data.get("meta_lr", 0.3), "meta_lr", lo=1e-4, hi=2.0)
        inner_lr = _chk_finite(data.get("inner_lr", 0.1), "inner_lr", lo=1e-5, hi=5.0)
        inner_steps = _chk_int(data.get("inner_steps", 5), "inner_steps", lo=1)
        seed = _chk_int(data.get("seed", 17), "seed", lo=0)
        meta_updates = _chk_int(data.get("meta_updates", 0), "meta_updates", lo=0)

        self.input_dim = net.input_dim
        self.hidden_dim = net.hidden_dim
        self.output_dim = net.output_dim
        self.task = net.task
        self.meta_lr = meta_lr
        self.inner_lr = inner_lr
        self.inner_steps = inner_steps
        self.seed = seed
        self.meta_updates = meta_updates
        self.meta_net = net
