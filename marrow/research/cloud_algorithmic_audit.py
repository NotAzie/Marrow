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
        # Minimum backward relaxed step distance from any currently active fact on a goal-reaching chain.
        best_d = None
        for k, v in cur_map.items():
            d = fact_dist.get((k, str(v)))
            if d is not None and (best_d is None or d < best_d):
                best_d = float(d)
        if best_d is not None:
            return best_d
        # Fallback: count unsatisfied preconditions of closest goal operator
        return float(min(sum(1 for rk, rv in req if str(cur_map.get(rk)) != rv) for req in goal_reqs))

    start = tuple(sorted((k, str(v)) for k, v in start_feats.items()))
    start_h = _heuristic(dict(start))
    heap = [(1.5 * start_h, 0, 0, start, [])]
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
                heapq.heappush(heap, (ng + 1.5 * nh, ng, tie, nxt_items, path + [op_act]))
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


# 2. Phase 7 Continuous Dynamics: Linear RLS vs Compact Polynomial+Trig RLS
class _PolyTrigDynamicsEnsemble(_ContinuousDynamicsEnsemble):
    """Compact deterministic nonlinear basis [x, x^2, x_i*x_j, sin(x), 1.0] for Sherman-Morrison RLS."""

    def _nl_count(self, d):
        # x_i^2 (d) + sin(x_i) (d) + pairwise interactions up to 6
        return d + d + min(6, (d * (d - 1)) // 2)

    def _ensure_verb(self, verb, new_keys):
        rec = self._verbs.get(verb)
        if rec is None:
            keys = sorted(new_keys)[: self.max_dims]
            d = len(keys)
            dim_in = d + self._nl_count(d) + 1
            inv_lam = 1.0 / self.ridge
            heads = []
            for _ in range(self.n_heads):
                P = [[inv_lam if i == j else 0.0 for j in range(dim_in)] for i in range(dim_in)]
                W = [[0.0] * dim_in for _ in range(d)]
                heads.append({"P": P, "W": W})
            rec = {"keys": keys, "heads": heads, "ale_var": [1e-4] * d, "err_ema": [1e-4] * d, "n_obs": 0}
            self._verbs[verb] = rec
            return rec
        return rec

    def _phi(self, num_map, keys):
        x = [num_map.get(k, 0.0) for k in keys]
        d = len(x)
        nl = [xi * xi for xi in x] + [math.sin(xi) for xi in x]
        pairs = 0
        for i in range(d):
            for j in range(i + 1, d):
                if pairs >= 6:
                    break
                nl.append(x[i] * x[j])
                pairs += 1
        return x + nl + [1.0]


def bench_p7_poly_vs_linear_rls(seeds=(11, 13, 17, 19, 23, 29)):
    """Compare Poly+Trig-RLS vs Linear-RLS on prequential nonlinear pendulum + quadratic drag dynamics."""
    rmse_poly, rmse_lin = [], []
    cov95_poly, cov95_lin = [], []
    for s in seeds:
        rng = Rng(s)
        traj = []
        x, v = rng.float(-1.8, 1.8), rng.float(-1.5, 1.5)
        for _ in range(320):
            nx = x + 0.1 * v
            nv = v - 0.55 * math.sin(x) - 0.18 * (x * x) - 0.15 * (v * v) + 0.25 * (x * v) + (math.sqrt(-2.0 * math.log(max(1e-12, rng.float()))) * math.cos(2.0 * math.pi * rng.float()) * 0.03)
            traj.append(({"x": x, "v": v}, {"x": nx, "v": nv}))
            if abs(nx) > 2.5 or abs(nv) > 2.5 or rng.float() < 0.05:
                x, v = rng.float(-2.0, 2.0), rng.float(-1.5, 1.5)
            else:
                x, v = nx, nv

        for model, r_out, c_out in (
            (_PolyTrigDynamicsEnsemble(n_heads=5, seed=s), rmse_poly, cov95_poly),
            (_ContinuousDynamicsEnsemble(n_heads=5, seed=s), rmse_lin, cov95_lin),
        ):
            sq_errs = []
            hits95 = []
            for idx, (pre, post) in enumerate(traj):
                if idx >= 60:
                    pred = model.predict("step", pre)
                    err = post["v"] - pred["mean_next"]["v"]
                    sq_errs.append(err * err)
                    std = max(1e-6, pred["total_std"]["v"])
                    hits95.append(1.0 if abs(err) <= 1.96 * std else 0.0)
                model.observe("step", pre, post)
            r_out.append(math.sqrt(sum(sq_errs) / len(sq_errs)))
            c_out.append(sum(hits95) / len(hits95))

    return {
        "rmse_poly_trig": round(sum(rmse_poly) / len(rmse_poly), 4),
        "rmse_linear": round(sum(rmse_lin) / len(rmse_lin), 4),
        "ci95_poly_trig": round(sum(cov95_poly) / len(cov95_poly), 4),
        "ci95_linear": round(sum(cov95_lin) / len(cov95_lin), 4),
        "paired_rmse_gain_neg_is_better": _paired_summary(rmse_poly, rmse_lin),
    }


# 3. Phase 6 Continual Learning: Adam + A-GEM Gradient Projection vs Vanilla SGD + EWC (Task-Agnostic Single Head)
def _flatten_mlp_grads(gw1, gb1, gw2, gb2):
    out = []
    for r in gw1:
        out.extend(r)
    out.extend(gb1)
    for r in gw2:
        out.extend(r)
    out.extend(gb2)
    return out


def _apply_flat_adam_step(net, g_flat, m_buf, v_buf, step_idx, lr=0.015, b1=0.9, b2=0.999, eps=1e-8):
    bc1 = 1.0 - (b1 ** step_idx)
    bc2 = 1.0 - (b2 ** step_idx)
    idx = 0
    for j in range(net.hidden_dim):
        for i in range(net.input_dim):
            g = max(-net.grad_clip, min(net.grad_clip, g_flat[idx] + net.l2 * net.w1[j][i]))
            m_buf[idx] = b1 * m_buf[idx] + (1.0 - b1) * g
            v_buf[idx] = b2 * v_buf[idx] + (1.0 - b2) * g * g
            net.w1[j][i] -= lr * (m_buf[idx] / bc1) / (math.sqrt(v_buf[idx] / bc2) + eps)
            idx += 1
    for j in range(net.hidden_dim):
        g = max(-net.grad_clip, min(net.grad_clip, g_flat[idx]))
        m_buf[idx] = b1 * m_buf[idx] + (1.0 - b1) * g
        v_buf[idx] = b2 * v_buf[idx] + (1.0 - b2) * g * g
        net.b1[j] -= lr * (m_buf[idx] / bc1) / (math.sqrt(v_buf[idx] / bc2) + eps)
        idx += 1
    for o in range(net.output_dim):
        for j in range(net.hidden_dim):
            g = max(-net.grad_clip, min(net.grad_clip, g_flat[idx] + net.l2 * net.w2[o][j]))
            m_buf[idx] = b1 * m_buf[idx] + (1.0 - b1) * g
            v_buf[idx] = b2 * v_buf[idx] + (1.0 - b2) * g * g
            net.w2[o][j] -= lr * (m_buf[idx] / bc1) / (math.sqrt(v_buf[idx] / bc2) + eps)
            idx += 1
    for o in range(net.output_dim):
        g = max(-net.grad_clip, min(net.grad_clip, g_flat[idx]))
        m_buf[idx] = b1 * m_buf[idx] + (1.0 - b1) * g
        v_buf[idx] = b2 * v_buf[idx] + (1.0 - b2) * g * g
        net.b2[o] -= lr * (m_buf[idx] / bc1) / (math.sqrt(v_buf[idx] / bc2) + eps)
        idx += 1


def bench_p6_agem_adam_vs_sgd_ewc(seeds=(11, 13, 17, 19, 23, 29)):
    """Compare Adam + A-GEM gradient projection vs Vanilla SGD + EWC on task-agnostic 6-task domain-incremental stream."""
    acc_agem, acc_sgd = [], []
    for s in seeds:
        rng = Rng(s)
        # 6 sequential 8D domain-incremental nonlinear binary tasks (consistent underlying rule, rotating active subspaces)
        tasks = []
        for t in range(6):
            rows = []
            for _ in range(48):
                x = [rng.float(-1.0, 1.0) for _ in range(8)]
                a, b = x[t % 8], x[(t + 1) % 8]
                lbl = 1 if (a * b + 0.3 * x[(t + 2) % 8]) > 0.0 else 0
                rows.append((x, lbl))
            tasks.append((f"task_{t}", rows[:32], rows[32:]))

        # Baseline: ContinualLearner (Vanilla SGD + EWC + balanced replay, single shared head)
        cl_sgd = ContinualLearner(input_dim=8, hidden_dim=32, output_dim=1, lr=0.06, ewc_lambda=25.0, replay_capacity=512, seed=s)
        for tname, tr, _ in tasks:
            cl_sgd.train_task(tname, tr, epochs=12, replay_per_step=1)
        c_sgd = sum(int(int(cl_sgd.predict(x)) == int(y)) for _, _, te in tasks for x, y in te)
        n_tot = sum(len(te) for _, _, te in tasks)
        acc_sgd.append(c_sgd / n_tot)

        # Candidate: Adam + A-GEM gradient projection over balanced episodic buffer
        from marrow.learning.parametric import MLPNetwork
        net = MLPNetwork(input_dim=8, hidden_dim=32, output_dim=1, lr=0.015, seed=s)
        n_params = net.hidden_dim * net.input_dim + net.hidden_dim + net.output_dim * net.hidden_dim + net.output_dim
        m_buf = [0.0] * n_params
        v_buf = [0.0] * n_params
        step_idx = 0
        mem = []
        rng_ag = Rng(s + 99)
        for tname, tr, _ in tasks:
            for _ in range(12):
                for x, y in tr:
                    _, gw1, gb1, gw2, gb2 = net._grads(x, y)
                    g = _flatten_mlp_grads(gw1, gb1, gw2, gb2)
                    if mem:
                        # Average reference gradient over up to 8 balanced memory exemplars
                        g_ref = [0.0] * n_params
                        sample_k = min(8, len(mem))
                        for _ in range(sample_k):
                            rx, ry = rng_ag.choice(mem)
                            _, rw1, rb1, rw2, rb2 = net._grads(rx, ry)
                            rg = _flatten_mlp_grads(rw1, rb1, rw2, rb2)
                            for k_i in range(n_params):
                                g_ref[k_i] += rg[k_i]
                        inv_k = 1.0 / sample_k
                        for k_i in range(n_params):
                            g_ref[k_i] *= inv_k
                        dot = sum(a * b for a, b in zip(g, g_ref))
                        if dot < 0.0:
                            denom = sum(b * b for b in g_ref) + 1e-12
                            alpha = dot / denom
                            for k_i in range(n_params):
                                g[k_i] -= alpha * g_ref[k_i]
                    step_idx += 1
                    _apply_flat_adam_step(net, g, m_buf, v_buf, step_idx, lr=0.015)
            for x, y in tr:
                if len(mem) < 512:
                    mem.append((x, y))
                else:
                    mem[rng_ag.choice(list(range(len(mem))))] = (x, y)
        c_agem = sum(int(int(net.predict(x)) == int(y)) for _, _, te in tasks for x, y in te)
        acc_agem.append(c_agem / n_tot)

    return {
        "tasks": 6,
        "acc_adam_agem": round(sum(acc_agem) / len(acc_agem), 4),
        "acc_sgd_ewc": round(sum(acc_sgd) / len(acc_sgd), 4),
        "paired_stats": _paired_summary(acc_agem, acc_sgd),
    }


# 4. Phase 7 Stochastic Rollout: Mode-Only Determinization vs Probability-Weighted Tail-Risk Expectation
def bench_p7_stochastic_risk_rollout(seeds=(11, 13, 17, 19, 23, 29)):
    """Compare expected-branch risk pricing vs mode-only determinization on stochastic catastrophic-tail MDP."""
    rew_expected, rew_mode = [], []
    haz_expected, haz_mode = [], []
    for s in seeds:
        rng = Rng(s)
        # Gamble action: 70% +2.0, 30% -20.0 (hazard); Safe action: 100% +1.0
        # True EV(gamble) = 0.7*2 - 0.3*20 = -4.6; EV(safe) = +1.0
        branches_gamble = [(0.70, {"reward": 2.0, "hazard": False}), (0.30, {"reward": -20.0, "hazard": True})]
        branches_safe = [(1.00, {"reward": 1.0, "hazard": False})]

        def _score_mode(branches):
            _, b = max(branches, key=lambda pb: pb[0])
            return b["reward"] - (200.0 if b["hazard"] else 0.0)

        def _score_expected(branches):
            return sum(p * (b["reward"] - (200.0 if b["hazard"] else 0.0)) for p, b in branches)

        for scorer, r_out, h_out in ((_score_expected, rew_expected, haz_expected), (_score_mode, rew_mode, haz_mode)):
            tot_r = 0.0
            tot_h = 0.0
            for _ in range(40):
                choose_gamble = scorer(branches_gamble) > scorer(branches_safe)
                if choose_gamble:
                    if rng.float() < 0.70:
                        tot_r += 2.0
                    else:
                        tot_r -= 20.0
                        tot_h += 1.0
                else:
                    tot_r += 1.0
            r_out.append(tot_r / 40.0)
            h_out.append(tot_h / 40.0)

    return {
        "mean_reward_expected_risk": round(sum(rew_expected) / len(rew_expected), 4),
        "mean_reward_mode_only": round(sum(rew_mode) / len(rew_mode), 4),
        "hazard_rate_expected_risk": round(sum(haz_expected) / len(haz_expected), 4),
        "hazard_rate_mode_only": round(sum(haz_mode) / len(haz_mode), 4),
        "paired_reward_gain": _paired_summary(rew_expected, rew_mode),
    }


def run_algorithmic_audit():
    tracker = ExperimentTracker(
        "phase0_7_algorithmic_audit",
        seeds=[11, 13, 17, 19, 23, 29],
        hyperparameters={"astar_w": 1.5, "poly_trig": True, "adam_agem_lr": 0.015},
    )
    t0 = time.time()
    report = {
        "P7_astar_vs_bfs_branching": bench_p7_astar_vs_bfs(),
        "P7_poly_vs_linear_nonlinear_dynamics": bench_p7_poly_vs_linear_rls(),
        "P6_adam_agem_vs_sgd_ewc": bench_p6_agem_adam_vs_sgd_ewc(),
        "P7_stochastic_expected_vs_mode": bench_p7_stochastic_risk_rollout(),
        "elapsed_sec": round(time.time() - t0, 3),
    }
    manifest = tracker.finalize(metrics=report, notes="Colab algorithmic redesign benchmark: A* vs BFS, Poly+Trig RLS vs Linear RLS, Adam+AGEM vs SGD+EWC")
    print(json.dumps({"manifest": str(manifest), "report": report}, indent=2))
    return report


if __name__ == "__main__":
    run_algorithmic_audit()
