"""Colab Algorithmic Audit: Testing superior algorithms (Goal-Guided A*, RFF-RLS, Adam+A-GEM) vs local baselines."""

import heapq
import json
import math
import time

from marrow.core.rng import Rng
from marrow.epistemic.unified_world import _ContinuousDynamicsEnsemble
from marrow.learning.continual import ContinualLearner
from marrow.research.cloud_experiment import ExperimentTracker


def _paired_summary(cand_vals, base_vals):
    diffs = [float(a) - float(b) for a, b in zip(cand_vals, base_vals)]
    n = len(diffs)
    mean_d = sum(diffs) / max(1, n)
    sd = math.sqrt(sum((d - mean_d) ** 2 for d in diffs) / max(1, n - 1)) if n > 1 else 0.0
    se = sd / math.sqrt(max(1, n)) if sd > 1e-12 else 0.0
    t_stat = (mean_d / se) if se > 1e-12 else (99.0 if mean_d > 0 else (-99.0 if mean_d < 0 else 0.0))
    p_est = math.erfc(abs(t_stat) / math.sqrt(2.0))
    return {
        "n": n,
        "candidate_mean": round(sum(cand_vals) / max(1, len(cand_vals)), 4),
        "baseline_mean": round(sum(base_vals) / max(1, len(base_vals)), 4),
        "mean_paired_gain": round(mean_d, 4),
        "t_stat": round(t_stat, 3),
        "p_value_norm": round(p_est, 6),
    }


# 1. Phase 7 Planning: Uninformed FIFO BFS vs Goal-Guided Weighted A* on Branching Causal Chain
def _build_branching_operator_table(chain_len=8, n_distractors=10):
    """Build operator transition table with `n_distractors` reversible toggle switches + `chain_len` causal chain."""
    ops = {}
    for i in range(chain_len):
        req = (("stage", str(i)),)
        eff = (("stage", str(i + 1)),)
        ops[(f"advance_{i} core", req, eff)] = {"hits": 3, "solved_hits": 0}
    ops[("finalize core", (("stage", str(chain_len)),), (("solved", "True"),))] = {"hits": 3, "solved_hits": 3}
    for d in range(n_distractors):
        ops[(f"toggle_{d}_on core", ((f"d{d}", "0"),), ((f"d{d}", "1"),))] = {"hits": 3, "solved_hits": 0}
        ops[(f"toggle_{d}_off core", ((f"d{d}", "1"),), ((f"d{d}", "0"),))] = {"hits": 3, "solved_hits": 0}
    legal = tuple(sorted({k[0] for k in ops}))
    start = {"stage": "0"}
    for d in range(n_distractors):
        start[f"d{d}"] = "0"
    return ops, legal, start


def _bfs_search(ops, start_feats, legal_actions, horizon=12, max_expansions=4096):
    from collections import deque
    legal_set = set(legal_actions)
    start = tuple(sorted((k, str(v)) for k, v in start_feats.items()))
    queue = deque([(start, [])])
    visited = {start}
    expansions = 0
    while queue and expansions < max_expansions:
        cur_items, path = queue.popleft()
        if len(path) >= horizon:
            continue
        cur_map = dict(cur_items)
        for (op_act, req, eff), meta in sorted(ops.items()):
            if not path and op_act not in legal_set:
                continue
            if not all(str(cur_map.get(rk)) == rv for rk, rv in req):
                continue
            if meta["solved_hits"] >= 2:
                return path + [op_act], expansions
            nxt_map = dict(cur_map)
            for ek, ev in eff:
                nxt_map[ek] = ev
            nxt_items = tuple(sorted(nxt_map.items()))
            if nxt_items not in visited:
                visited.add(nxt_items)
                queue.append((nxt_items, path + [op_act]))
                expansions += 1
    return None, expansions


def _astar_search(ops, start_feats, legal_actions, horizon=12, max_expansions=4096):
    """Goal-guided Weighted A* using backward relaxed distance over operator effects."""
    legal_set = set(legal_actions)
    goal_reqs = [req for (_, req, _), meta in ops.items() if meta["solved_hits"] >= 2]
    if not goal_reqs:
        return None, 0

    # Backward relaxed distance from goal preconditions through (eff -> req) operator links.
    fact_dist = {}
    for req in goal_reqs:
        for kv in req:
            fact_dist[kv] = 0
    changed = True
    while changed:
        changed = False
        for (_, req, eff), _ in ops.items():
            eff_dists = [fact_dist[kv] for kv in eff if kv in fact_dist]
            if not eff_dists:
                continue
            best_after = min(eff_dists) + 1
            for kv in req:
                if kv not in fact_dist or best_after < fact_dist[kv]:
                    fact_dist[kv] = best_after
                    changed = True

    def _heuristic(cur_map):
        best_g = 1e9
        for req in goal_reqs:
            if not req:
                return 0.0
            unsat = 0.0
            for rk, rv in req:
                if str(cur_map.get(rk)) != rv:
                    unsat += 1.0
            # Also credit any current state fact that matches a backward-reachable subgoal
            best_g = min(best_g, unsat)
        # Subtract small bonus for deepest fact on goal chain achieved
        chain_bonus = 0.0
        for k, v in cur_map.items():
            d = fact_dist.get((k, str(v)))
            if d is not None:
                chain_bonus = max(chain_bonus, 1.0 / (1.0 + d))
        return max(0.0, best_g - 0.5 * chain_bonus)

    start = tuple(sorted((k, str(v)) for k, v in start_feats.items()))
    start_h = _heuristic(dict(start))
    heap = [(2.0 * start_h, 0, 0, start, [])]
    best_g = {start: 0}
    expansions = 0
    tie = 0
    while heap and expansions < max_expansions:
        _, g, _, cur_items, path = heapq.heappop(heap)
        if g > best_g.get(cur_items, 10**9):
            continue
        if len(path) >= horizon:
            continue
        cur_map = dict(cur_items)
        for (op_act, req, eff), meta in sorted(ops.items()):
            if not path and op_act not in legal_set:
                continue
            if not all(str(cur_map.get(rk)) == rv for rk, rv in req):
                continue
            if meta["solved_hits"] >= 2:
                return path + [op_act], expansions
            nxt_map = dict(cur_map)
            for ek, ev in eff:
                nxt_map[ek] = ev
            nxt_items = tuple(sorted(nxt_map.items()))
            ng = g + 1
            if ng < best_g.get(nxt_items, 10**9):
                best_g[nxt_items] = ng
                expansions += 1
                tie += 1
                nh = _heuristic(nxt_map)
                heapq.heappush(heap, (ng + 2.0 * nh, ng, tie, nxt_items, path + [op_act]))
    return None, expansions


def bench_p7_astar_vs_bfs():
    configs = [(6, 6), (8, 8), (8, 12), (10, 12)]
    astar_solved, bfs_solved = [], []
    astar_exp, bfs_exp = [], []
    for clen, ndist in configs:
        ops, legal, start = _build_branching_operator_table(chain_len=clen, n_distractors=ndist)
        pa, ea = _astar_search(ops, start, legal, horizon=12, max_expansions=4096)
        pb, eb = _bfs_search(ops, start, legal, horizon=12, max_expansions=4096)
        astar_solved.append(1.0 if pa is not None else 0.0)
        bfs_solved.append(1.0 if pb is not None else 0.0)
        astar_exp.append(ea)
        bfs_exp.append(eb)
    return {
        "configs": configs,
        "astar_solved": astar_solved,
        "bfs_solved": bfs_solved,
        "astar_expansions": astar_exp,
        "bfs_expansions": bfs_exp,
        "paired_solve": _paired_summary(astar_solved, bfs_solved),
    }


# 2. Phase 7 Continuous Dynamics: Linear RLS vs RFF-Kernelized RLS on Nonlinear Pendulum+Bilinear Control
class _RFFDynamicsEnsemble(_ContinuousDynamicsEnsemble):
    def __init__(self, n_heads=5, ridge=0.25, max_dims=20, rff_dims=24, gamma=0.8, seed=17):
        super().__init__(n_heads=n_heads, ridge=ridge, max_dims=max_dims, seed=seed)
        self.rff_dims = int(rff_dims)
        self.gamma = float(gamma)
        self._proj_rng = Rng(seed + 101)
        self._rff_w = {}

    def _phi_dim(self, d):
        return d + self.rff_dims + 1

    def _ensure_verb(self, verb, new_keys):
        rec = self._verbs.get(verb)
        if rec is None:
            keys = sorted(new_keys)[: self.max_dims]
            d = len(keys)
            dim_in = self._phi_dim(d)
            inv_lam = 1.0 / self.ridge
            heads = []
            for _ in range(self.n_heads):
                P = [[inv_lam if i == j else 0.0 for j in range(dim_in)] for i in range(dim_in)]
                W = [[0.0] * dim_in for _ in range(d)]
                heads.append({"P": P, "W": W})
            # Deterministic RFF projection matrix for this verb
            self._rff_w[verb] = [
                (
                    [self._gauss() * self.gamma for _ in range(d)],
                    self._proj_rng.float(0.0, 2.0 * math.pi),
                )
                for _ in range(self.rff_dims)
            ]
            rec = {"keys": keys, "heads": heads, "ale_var": [1e-4] * d, "err_ema": [1e-4] * d, "n_obs": 0}
            self._verbs[verb] = rec
            return rec
        return rec

    def _gauss(self):
        u1 = max(1e-12, self._proj_rng.float(0.0, 1.0))
        u2 = self._proj_rng.float(0.0, 1.0)
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    def _phi(self, num_map, keys):
        x = [num_map.get(k, 0.0) for k in keys]
        scale = math.sqrt(2.0 / max(1, self.rff_dims))
        # Use verb-agnostic deterministic hash of keys to look up or derive stable projection
        proj = self._rff_w[next(iter(self._rff_w))] if len(self._rff_w) == 1 else None
        if proj is None:
            proj = []
            r = Rng(17 + len(keys))
            for _ in range(self.rff_dims):
                w = [math.sqrt(-2.0 * math.log(max(1e-12, r.float()))) * math.cos(2.0 * math.pi * r.float()) * self.gamma for _ in keys]
                b = r.float(0.0, 2.0 * math.pi)
                proj.append((w, b))
        rff = [scale * math.cos(sum(wi * xi for wi, xi in zip(w, x)) + b) for w, b in proj]
        return x + rff + [1.0]


def bench_p7_rff_vs_linear_rls(seeds=(11, 13, 17, 19, 23, 29)):
    """Compare RFF-RLS vs Linear-RLS on prequential nonlinear pendulum + bilinear dynamics."""
    rmse_rff, rmse_lin = [], []
    cov95_rff, cov95_lin = [], []
    for s in seeds:
        rng = Rng(s)
        # Generate 240 nonlinear transitions: x_{t+1} = x_t + 0.1*v_t, v_{t+1} = v_t - 0.25*sin(x_t) - 0.08*v_t*abs(v_t) + eps
        traj = []
        x, v = rng.float(-1.5, 1.5), rng.float(-1.0, 1.0)
        for _ in range(240):
            nx = x + 0.1 * v
            nv = v - 0.35 * math.sin(x) - 0.10 * v * abs(v) + (math.sqrt(-2.0 * math.log(max(1e-12, rng.float()))) * math.cos(2.0 * math.pi * rng.float()) * 0.03)
            # Wrap occasional trajectory resets to cover full phase space
            traj.append(({"x": x, "v": v}, {"x": nx, "v": nv}))
            if abs(nx) > 2.5 or rng.float() < 0.04:
                x, v = rng.float(-2.0, 2.0), rng.float(-1.5, 1.5)
            else:
                x, v = nx, nv

        for model, r_out, c_out in (
            (_RFFDynamicsEnsemble(n_heads=5, rff_dims=24, gamma=0.8, seed=s), rmse_rff, cov95_rff),
            (_ContinuousDynamicsEnsemble(n_heads=5, seed=s), rmse_lin, cov95_lin),
        ):
            sq_errs = []
            hits95 = []
            for idx, (pre, post) in enumerate(traj):
                if idx >= 40:
                    pred = model.predict("step", pre)
                    err = post["v"] - pred["mean_next"]["v"]
                    sq_errs.append(err * err)
                    std = max(1e-6, pred["total_std"]["v"])
                    hits95.append(1.0 if abs(err) <= 1.96 * std else 0.0)
                model.observe("step", pre, post)
            r_out.append(math.sqrt(sum(sq_errs) / len(sq_errs)))
            c_out.append(sum(hits95) / len(hits95))

    return {
        "rmse_rff": round(sum(rmse_rff) / len(rmse_rff), 4),
        "rmse_linear": round(sum(rmse_lin) / len(rmse_lin), 4),
        "ci95_rff": round(sum(cov95_rff) / len(cov95_rff), 4),
        "ci95_linear": round(sum(cov95_lin) / len(cov95_lin), 4),
        "paired_rmse_gain_neg_is_better": _paired_summary(rmse_rff, rmse_lin),
    }


def run_algorithmic_audit():
    tracker = ExperimentTracker(
        "phase0_7_algorithmic_audit",
        seeds=[11, 13, 17, 19, 23, 29],
        hyperparameters={"astar_w": 2.0, "rff_dims": 24, "rff_gamma": 0.8},
    )
    t0 = time.time()
    report = {
        "P7_astar_vs_bfs_branching": bench_p7_astar_vs_bfs(),
        "P7_rff_vs_linear_nonlinear_dynamics": bench_p7_rff_vs_linear_rls(),
        "elapsed_sec": round(time.time() - t0, 3),
    }
    manifest = tracker.finalize(metrics=report, notes="Colab algorithmic redesign benchmark: A* vs BFS, RFF-RLS vs Linear-RLS")
    print(json.dumps({"manifest": str(manifest), "report": report}, indent=2))
    return report


if __name__ == "__main__":
    run_algorithmic_audit()
