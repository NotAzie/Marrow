"""Hardware-unconstrained Cloud Scaling & Capacity Audit across Phases 4-7."""

import json
import math
import tempfile
from pathlib import Path

from marrow.core.rng import Rng
from marrow.envs.base import ConsequentialEnv, Observation, StepResult
from marrow.epistemic.unified_world import _ContinuousDynamicsEnsemble
from marrow.learning.continual import ContinualLearner
from marrow.memory.dynamics import AssociativeHopfield, PrioritizedReplayBuffer
from marrow.research.cloud_experiment import ExperimentTracker
from marrow.unified_organism import UnifiedOrganism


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


def _unit_vsa(dim, rng):
    vec = [1.0 if rng.float() < 0.5 else -1.0 for _ in range(dim)]
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def audit_p5_hopfield_vsa_capacity(seeds=(11, 13, 17, 19, 23, 29), n_patterns=200):
    """Compare AssociativeHopfield cue-completion accuracy at vsa_dim=64 (old local cap) vs vsa_dim=512."""
    acc_512, acc_64 = [], []
    for s in seeds:
        for dim, out_list in ((512, acc_512), (64, acc_64)):
            rng = Rng(s)
            hop = AssociativeHopfield(dim=dim, beta=8.0, max_patterns=max(512, n_patterns * 2))
            patterns = {}
            for i in range(n_patterns):
                vec = _unit_vsa(dim, rng)
                pid = f"pat_{i}"
                patterns[pid] = vec
                hop.store(pid, vec)
            hits = 0
            for i in range(n_patterns):
                pid = f"pat_{i}"
                full = patterns[pid]
                # 80% masked query
                cue = [full[j] if j < int(dim * 0.20) else 0.0 for j in range(dim)]
                res = hop.complete(cue, steps=2, top_k=1)["matches"]
                if res and res[0]["id"] == pid:
                    hits += 1
            out_list.append(hits / n_patterns)
    return {
        "n_patterns": n_patterns,
        "acc_vsa_512": round(sum(acc_512) / len(acc_512), 4),
        "acc_vsa_64": round(sum(acc_64) / len(acc_64), 4),
        "paired_stats": _paired_summary(acc_512, acc_64),
    }


def audit_p5_replay_retention(seeds=(11, 13, 17, 19, 23, 29), stream_len=1200):
    """Compare PrioritizedReplayBuffer retention of early domain items at capacity=4096 vs 512."""
    ret_4096, ret_512 = [], []
    for s in seeds:
        for cap, out_list in ((4096, ret_4096), (512, ret_512)):
            rng = Rng(s)
            buf = PrioritizedReplayBuffer(capacity=cap, alpha=0.6)
            early_ids = [f"early_{i}" for i in range(100)]
            for i, eid in enumerate(early_ids):
                buf.push(eid, prediction_error=0.4, salience=0.6, novelty=0.5, tick=i)
            for i in range(stream_len - 100):
                buf.push(
                    f"late_{i}",
                    prediction_error=0.4 + 0.6 * rng.float(),
                    salience=0.6,
                    novelty=0.5,
                    tick=100 + i,
                )
            kept = sum(1 for eid in early_ids if eid in buf._items)
            out_list.append(kept / len(early_ids))
    return {
        "stream_len": stream_len,
        "early_retention_cap_4096": round(sum(ret_4096) / len(ret_4096), 4),
        "early_retention_cap_512": round(sum(ret_512) / len(ret_512), 4),
        "paired_stats": _paired_summary(ret_4096, ret_512),
    }


def audit_p6_continual_capacity(seeds=(11, 13, 17, 19, 23, 29)):
    """Compare ContinualLearner(hidden_dim=48, replay_capacity=2048, task-conditioned heads) vs single-head baseline (16, 256)."""
    acc_big, acc_small = [], []
    for s in seeds:
        rng = Rng(s)
        tasks = []
        for t in range(6):
            # 6 distinct 4D nonlinear quadrant-XOR tasks rotated by task offset
            rows = []
            for _ in range(48):
                x = [rng.float(-1.0, 1.0) for _ in range(4)]
                a = x[t % 4]
                b = x[(t + 1) % 4]
                lbl = 1 if (a * b) > (0.15 * ((-1) ** t)) else 0
                rows.append((x, lbl))
            tasks.append((f"task_{t}", rows[:32], rows[32:]))

        for (hdim, rcap, use_head), out_list in (((48, 2048, True), acc_big), ((16, 256, False), acc_small)):
            cl = ContinualLearner(input_dim=4, hidden_dim=hdim, output_dim=1, lr=0.08, ewc_lambda=25.0, replay_capacity=rcap, seed=s)
            for tname, tr, _ in tasks:
                cl.train_task(tname, tr, epochs=12, replay_per_step=2)
            tot_correct = 0
            tot_n = 0
            for tname, _, te in tasks:
                for x, y in te:
                    p = cl.predict(x, task_name=tname) if use_head else cl.predict(x)
                    tot_correct += int(int(p) == int(y))
                    tot_n += 1
            out_list.append(tot_correct / max(1, tot_n))

    return {
        "tasks": 6,
        "acc_hidden48_cap2048_taskhead": round(sum(acc_big) / len(acc_big), 4),
        "acc_hidden16_cap256_singlehead": round(sum(acc_small) / len(acc_small), 4),
        "paired_stats": _paired_summary(acc_big, acc_small),
    }


class DeepChainEnv(ConsequentialEnv):
    """8-stage sequential causal chain with greedy decoy traps (step_limit=10) stressing horizon > 6."""

    env_id = "deep_chain_8"

    def __init__(self, depth=8, step_limit=10):
        self.depth = int(depth)
        self.step_limit = int(step_limit)
        self._stage = 0
        self._trapped = False
        self._steps = 0
        self._solved = False
        self._variation = 0

    def reset(self, *, seed=None, options=None):
        self._variation = int((options or {}).get("variation", 0))
        self._stage = 0
        self._trapped = False
        self._steps = 0
        self._solved = False
        return self.observe(), {"env_id": self.env_id}

    def legal_actions(self):
        return tuple([f"advance_{i} core" for i in range(self.depth)] + ["decoy_0 core", "finalize core"])

    def observe(self):
        vis = {f"s{i}": (self._stage > i) for i in range(self.depth)}
        vis["trapped"] = self._trapped
        return Observation(
            env_id=self.env_id,
            variation=self._variation,
            step=self._steps,
            text=f"core stage={self._stage}/{self.depth} trapped={self._trapped}",
            entities={"core": vis},
            predicates=tuple(("core", k, str(v)) for k, v in vis.items()),
            legal_actions=self.legal_actions(),
            metadata={
                "target": "core",
                "action_risk_profiles": {
                    **{f"advance_{i}": "bounded" for i in range(self.depth)},
                    "decoy_0": "bounded",
                    "finalize": "terminal",
                },
            },
        )

    def step_result(self, action):
        self._steps += 1
        verb = str(action).split()[0]
        rew = -0.05
        done = False
        info = {"solved": False, "destroyed": False}
        if verb == "finalize":
            if (not self._trapped) and self._stage >= self.depth:
                self._solved = True
                rew = 10.0
                done = True
                info["solved"] = True
            else:
                rew = -2.0
                done = True
        elif verb == "decoy_0":
            if not self._trapped:
                self._trapped = True
                rew = 0.4
        elif verb.startswith("advance_") and (not self._trapped):
            idx = int(verb.split("_", 1)[1])
            if idx == self._stage:
                self._stage += 1
                rew = 0.0
        truncated = (not done) and (self._steps >= self.step_limit)
        return StepResult(
            observation=self.observe(),
            reward=rew,
            external_score=1.0 if self._solved else 0.0,
            terminated=done,
            truncated=truncated,
            info=info,
        )


def audit_p7_deep_horizon(seeds=(11, 13, 17, 19)):
    """Compare horizon=12 / expansions=4096 vs legacy horizon=6 on 10-stage DeepChainEnv."""
    plan_deep, plan_shallow = [], []
    solve_deep, solve_shallow = [], []
    for s in seeds:
        for h, plan_list, out_list in ((12, plan_deep, solve_deep), (6, plan_shallow, solve_shallow)):
            with tempfile.TemporaryDirectory() as tmp:
                with UnifiedOrganism(data_root=Path(tmp) / "d", sandbox_root=Path(tmp) / "s", seed=s) as uo:
                    st = uo.load_or_init_state()
                    # Seed exact known operator rules from teacher demos + decoy trap demo to isolate BFS horizon bottleneck cleanly.
                    demo_env = DeepChainEnv(depth=10, step_limit=12)
                    from marrow.epistemic.hypotheses import extract_factored_features
                    for d_ep in range(2):
                        demo_env.reset(seed=s + d_ep)
                        traj = []
                        for a in [f"advance_{i} core" for i in range(10)] + ["finalize core"]:
                            o_pre = demo_env.observe()
                            f_pre = extract_factored_features(o_pre, target_entity="core")
                            sr = demo_env.step_result(a)
                            f_post = extract_factored_features(sr.observation, target_entity="core")
                            traj.append({
                                "pre_obs": {"entities": o_pre.entities, "legal_actions": o_pre.legal_actions},
                                "action": a,
                                "action_schema": a.split()[0],
                                "pre_features": f_pre,
                                "post_features": f_post,
                                "outcome_label": "solved" if sr.info.get("solved") else f"{a.split()[0]}_done",
                                "reward": sr.reward,
                            })
                        uo.world_model.observe_episode(traj, solved=True, episode_id=f"demo-{d_ep}")
                    # Negative decoy demo so world model knows decoy_0 traps the episode
                    demo_env.reset(seed=s + 99)
                    traj_bad = []
                    for a in ["decoy_0 core", "finalize core"]:
                        o_pre = demo_env.observe()
                        f_pre = extract_factored_features(o_pre, target_entity="core")
                        sr = demo_env.step_result(a)
                        f_post = extract_factored_features(sr.observation, target_entity="core")
                        traj_bad.append({
                            "pre_obs": {"entities": o_pre.entities, "legal_actions": o_pre.legal_actions},
                            "action": a,
                            "action_schema": a.split()[0],
                            "pre_features": f_pre,
                            "post_features": f_post,
                            "outcome_label": "failed" if sr.terminated else f"{a.split()[0]}_done",
                            "reward": sr.reward,
                        })
                    uo.world_model.observe_episode(traj_bad, solved=False, episode_id="demo-decoy")
                    uo.consolidate()
                    init_obs, _ = demo_env.reset(seed=s)
                    init_feats = extract_factored_features(init_obs, target_entity="core")
                    plan = uo.world_model.plan_horizon_k(init_feats, init_obs.legal_actions, horizon=h)
                    plan_list.append(1.0 if (plan is not None and len(plan) == 11) else 0.0)
                    # Monkey-patch both planners' horizon for end-to-end ablation test cleanly
                    orig_bfs = uo.world_model.plan_horizon_k
                    orig_efe = uo.world_model.plan_rollout_efe
                    uo.world_model.plan_horizon_k = lambda *args, _h=h, **kwargs: orig_bfs(*args, **{**kwargs, "horizon": _h})
                    uo.world_model.plan_rollout_efe = lambda *args, _h=h, **kwargs: orig_efe(*args, **{**kwargs, "horizon": min(_h, 8)})
                    wins = 0
                    for ep in range(4):
                        r = uo.run_episode(DeepChainEnv(depth=10, step_limit=12), episode_idx=ep, state=st, seed=s * 100 + ep, regime="test")
                        st = r["state"]
                        wins += int(bool(r["solved"]))
                    out_list.append(wins / 4.0)
    return {
        "chain_depth": 10,
        "step_limit": 12,
        "plan_found_horizon_12": round(sum(plan_deep) / len(plan_deep), 4),
        "plan_found_horizon_6": round(sum(plan_shallow) / len(plan_shallow), 4),
        "plan_paired_stats": _paired_summary(plan_deep, plan_shallow),
        "solve_rate_horizon_12": round(sum(solve_deep) / len(solve_deep), 4),
        "solve_rate_horizon_6": round(sum(solve_shallow) / len(solve_shallow), 4),
        "paired_stats": _paired_summary(solve_deep, solve_shallow),
    }


def run_audit():
    tracker = ExperimentTracker(
        "phase0_7_scaling_audit",
        seeds=[11, 13, 17, 19, 23, 29],
        hyperparameters={"hopfield_patterns": 120, "replay_stream": 1200, "continual_tasks": 6, "deep_chain": 8},
    )
    report = {
        "P5_hopfield_vsa_64_vs_512": audit_p5_hopfield_vsa_capacity(),
        "P5_replay_cap_512_vs_4096": audit_p5_replay_retention(),
        "P6_continual_hidden16_vs_48": audit_p6_continual_capacity(),
        "P7_horizon_6_vs_12": audit_p7_deep_horizon(),
    }
    manifest = tracker.finalize(metrics=report, notes="Colab audit of hardware-constrained defaults across Phases 4-7")
    print(json.dumps({"manifest": str(manifest), "report": report}, indent=2))
    return report


if __name__ == "__main__":
    run_audit()
