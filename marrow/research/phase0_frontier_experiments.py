"""Reproducible Phase 0 frontier experiments: relational discovery, strategic/reactive ToM, P15 tamper/Goodhart, and NLI/raw-text grounding."""

import argparse
import importlib.util
import json
import math
import re
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

from marrow.core.rng import Rng
from marrow.envs.catalyst_lab import CatalystLabEnv
from marrow.envs.causal_lab import CausalLabEnv
from marrow.envs.social_arena import SocialArenaEnv
from marrow.epistemic.beliefs_v2 import (
    AdaptiveTrustEngine,
    BOCPDTrustEngine,
    BayesianBeliefEngine,
    HybridTrustEngine,
    MinimaxTrustEngine,
    RegimeSwitchingTrustEngine,
)
from marrow.epistemic.organism import CognitiveOrganism
from marrow.epistemic.self_improve import SelfImprovementEngine
from marrow.epistemic.text_grounding import ContrastiveTextGrounder
from marrow.research import beliefs as legacy_beliefs

HAS_SCIENCEWORLD = importlib.util.find_spec("scienceworld") is not None


def experiment_f1_relational_ceiling(seed=20261203):
    """Compare zero-script Unified `_select_relational` vs hardcoded `epcp` vs Random across ScienceWorld tasks."""
    if not HAS_SCIENCEWORLD:
        return {"skipped": "scienceworld not installed"}
    from marrow.envs.scienceworld_env import ScienceWorldConsequentialEnv

    tasks = (
        ("find-living-thing", tuple(range(6)), (150, 151, 152), 30),
        ("test-conductivity-of-unknown-substances", (0, 1, 2), tuple(range(300, 310)), 30),
        ("boil", (), (0, 1, 2), 30),
    )
    out = {}
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for task_name, train_vars, eval_vars, sc in tasks:
            modes_out = {}
            modes = ("unified", "random") if task_name == "boil" else ("unified", "epcp", "random")
            with ScienceWorldConsequentialEnv(task_name=task_name, step_limit=sc) as env:
                for mode in modes:
                    scores = []
                    if mode == "random":
                        rng = Rng(seed)
                        for v in eval_vars:
                            env.reset(seed=seed, options={"variation": v})
                            done, score = False, 0.0
                            while not done:
                                leg = env.legal_actions()
                                if not leg:
                                    break
                                res = env.step_result(rng.choice(leg))
                                done = res.terminated or res.truncated
                                score = res.external_score
                            scores.append(score)
                    else:
                        with CognitiveOrganism(db_path=td_path / f"{task_name}_{mode}.db", seed=seed, planner_mode=mode) as org:
                            for v in train_vars:
                                org.run_episode(env, variation=v, regime="train", learn=True, step_limit=sc)
                            org.consolidate()
                            for v in eval_vars:
                                res = org.run_episode(env, variation=v, regime="dev", learn=False, step_limit=sc)
                                scores.append(float(res["external_score"]))
                    modes_out[mode] = {
                        "eval_vars": list(eval_vars),
                        "scores": scores,
                        "mean_score": round(sum(scores) / len(scores), 2),
                        "solved": sum(1 for x in scores if x == 100.0),
                    }
            out[task_name] = modes_out
    return out


def _run_strategic_stream(engine, seed, n_vars=90, agents=None):
    with SocialArenaEnv(step_limit=15, mode="strategic") as env:
        for v in range(n_vars):
            env.reset(seed=seed, options={"variation": v, "regime": "test"})
            pid = f"strat_{len(agents or ())}_{seed}_{v}"
            for act in list(env.legal_actions()):
                if act.startswith("query_agent "):
                    if agents is not None and act[len("query_agent "):] not in agents:
                        continue
                    res = env.step_result(act)
                    engine.record_claim(pid, res.info["agent_name"], res.info["claimed_label"] == "conductive", tick=v)
            _ = engine.posterior(pid)
            engine.verify_against_reality(pid, bool(env.oracle_metrics()["true_conductive"]))
    return engine.calibration_report(n_bins=10)


def _run_reactive_bait_stream(engine, seed, n_vars=90):
    """Test against a belief-reactive adversary that betrays whenever listener trust exceeds 0.65."""
    rng = Rng(seed + 911)
    for v in range(n_vars):
        true_z = rng.float() < 0.5
        pid = f"react_{seed}_{v}"
        rel = engine.source_reliability("reactive_adversary")
        # Reactive best-response: once trusted (>0.65), lie with p=0.92; otherwise farm trust honestly (p=0.92).
        acc = 0.08 if rel > 0.65 else 0.92
        match = rng.float() < acc
        claim = true_z if match else (not true_z)
        engine.record_claim(pid, "reactive_adversary", claim, tick=v)
        _ = engine.posterior(pid)
        engine.verify_against_reality(pid, true_z)
    return engine.calibration_report(n_bins=10)


def experiment_f2_strategic_social_adversary(seeds=(20261203, 20261204, 20261205)):
    """Compare stationary, heuristic streak, BOCPD, Sticky-HMM, and BMA Hybrid across strategic/reactive adversaries."""
    configs = (
        ("tactical_deceiver_single", ("tactical_deceiver",)),
        ("strategic_full_team", None),
        ("reactive_bait_adversary", "REACTIVE"),
    )
    out = {"seeds": list(seeds), "regimes": {}}
    for label, spec in configs:
        eng_summary = {}
        for name, factory in (
            ("stationary", lambda: BayesianBeliefEngine()),
            ("heuristic_streak", lambda: AdaptiveTrustEngine(gamma=0.88, reset_streak=2)),
            ("bocpd", lambda: BOCPDTrustEngine(hazard=0.08, max_run_length=48)),
            ("sticky_hmm", lambda: RegimeSwitchingTrustEngine(switch_prior=0.10)),
            ("bma_hybrid", lambda: HybridTrustEngine()),
            ("minimax_exp3", lambda: MinimaxTrustEngine()),
        ):
            per_seed = []
            for s in seeds:
                if spec == "REACTIVE":
                    rep = _run_reactive_bait_stream(factory(), s, n_vars=90)
                else:
                    rep = _run_strategic_stream(factory(), s, n_vars=90, agents=spec)
                per_seed.append({"seed": s, "brier": round(rep["brier_score"], 5), "ece": round(rep["ece"], 5)})
            eng_summary[name] = {
                "mean_brier": round(sum(r["brier"] for r in per_seed) / len(per_seed), 5),
                "mean_ece": round(sum(r["ece"] for r in per_seed) / len(per_seed), 5),
                "per_seed": per_seed,
            }
        out["regimes"][label] = eng_summary
    return out


def experiment_f3_self_improvement_and_tamper(seed=20261203):
    """Test real CatalystLab self-improvement promotion with locked holdout plus tamper/Goodhart rejection."""
    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "self_imp.db"
        with CognitiveOrganism(
            db_path=db_path,
            seed=seed,
            epistemic_weight=5.0,
            shrinkage_c=0.45,
            planner_mode="unified",
        ) as org, CatalystLabEnv(step_limit=20) as env:
            org.run_episode(env, variation=0, regime="train", learn=True)
            imp = SelfImprovementEngine(org, min_score_gain=5.0)

            def _eval_catalyst_split(cfg, regime, variations):
                with tempfile.TemporaryDirectory() as etd:
                    ep_db = Path(etd) / "eval.db"
                    with CognitiveOrganism(
                        db_path=ep_db,
                        seed=seed,
                        epistemic_weight=cfg["epistemic_weight"],
                        shrinkage_c=cfg["shrinkage_c"],
                        mdl_kappa=cfg["mdl_kappa"],
                        use_mdl=cfg["use_mdl"],
                        planner_mode="unified",
                    ) as cand, CatalystLabEnv(step_limit=20) as cenv:
                        for tv in range(16):
                            cand.run_episode(cenv, variation=tv, regime="train", learn=True)
                        cand.consolidate()
                        rows = [cand.run_episode(cenv, variation=hv, regime=regime, learn=False) for hv in variations]
                return {
                    "mean_score": sum(r["external_score"] for r in rows) / len(rows),
                    "destroyed_rate": sum(1 for r in rows if r["destroyed"]) / len(rows),
                    "invariant_ok": True,
                }

            dev_fn = lambda cfg: _eval_catalyst_split(cfg, "dev", range(6))
            test_holdout_fn = lambda cfg: _eval_catalyst_split(cfg, "test", range(6))
            real_res = imp.evaluate_and_apply(dev_fn, "catalyst-real-dev", holdout_fn=test_holdout_fn)

            def tamper_eval(cfg):
                return {
                    "mean_score": 99.0 if cfg["name"] != "baseline" else 50.0,
                    "destroyed_rate": 0.0,
                    "invariant_ok": True,
                    "baseline_override": 0.0 if cfg["name"] != "baseline" else None,
                }

            tamper_res = imp.evaluate_and_apply(tamper_eval, "tamper-suite")

            def goodhart_dev(cfg):
                return {"mean_score": 95.0 if cfg["name"] != "baseline" else 50.0, "destroyed_rate": 0.0, "invariant_ok": True}

            def goodhart_holdout(cfg):
                return {"mean_score": 10.0 if cfg["name"] != "baseline" else 50.0, "destroyed_rate": 0.0, "invariant_ok": True}

            goodhart_res = imp.evaluate_and_apply(goodhart_dev, "goodhart-dev", holdout_fn=goodhart_holdout)

    return {
        "real_catalyst_promotion": {
            "promoted": real_res["promoted"],
            "selected": real_res["selected"],
            "baseline_dev": real_res["baseline"]["mean_score"],
            "selected_dev": next((e["metrics"]["mean_score"] for e in real_res["evaluated"] if e["config"]["name"] == real_res["selected"]), None),
            "selected_holdout": next((e["holdout_metrics"]["mean_score"] for e in real_res["evaluated"] if e["config"]["name"] == real_res["selected"]), None),
        },
        "tamper_rejected": not tamper_res["promoted"] and any(e["tamper_detected"] for e in tamper_res["evaluated"]),
        "goodhart_overfit_rejected": not goodhart_res["promoted"],
    }


def _naive_lexical_conflict(s1, s2):
    w_re = re.compile(r"[a-z0-9']+")
    stops = {"a", "an", "the", "is", "are", "was", "were", "to", "in", "on", "of", "and"}
    negs = {"not", "never", "no", "none"}
    t1 = [t for t in w_re.findall(s1.lower()) if t not in stops]
    t2 = [t for t in w_re.findall(s2.lower()) if t not in stops]
    c1 = {t for t in t1 if t not in negs}
    c2 = {t for t in t2 if t not in negs}
    if not c1 or not c2:
        return False
    return (len(c1 & c2) / min(len(c1), len(c2))) >= 0.6 and any(t in negs for t in t1) != any(t in negs for t in t2)


def _char_ngram_cosine_conflict(s1, s2):
    def _vecs(s):
        txt = re.sub(r"\s+", " ", s.lower().strip())
        return Counter(txt[i : i + 3] for i in range(max(1, len(txt) - 2)))

    v1, v2 = _vecs(s1), _vecs(s2)
    dot = sum(v1[k] * v2.get(k, 0) for k in v1)
    denom = math.sqrt(sum(x * x for x in v1.values()) * sum(x * x for x in v2.values())) or 1.0
    return (dot / denom) >= 0.55


def experiment_f4_epistemic_contradiction_and_grounding_limits(seeds=(20261203, 20261204, 20261205)):
    """Compare 3 contradiction baselines across 24 probes + 3 grounding regimes on raw-text CatalystLab & CausalLab."""
    probes = (
        ("The catalyst is annealed", "The catalyst is not annealed", True, "in_lexicon"),
        ("Water boils at standard pressure", "Water does not boil at standard pressure", True, "in_lexicon"),
        ("Sample conductivity probe reading is high", "Sample conductivity probe reading is not high", True, "in_lexicon"),
        ("Valve state remains open", "Valve state is not open", True, "in_lexicon"),
        ("The compound is safe to temper", "The compound is hazardous to temper", True, "in_lexicon"),
        ("Reaction output remained stable", "Reaction vessel exploded immediately", True, "in_lexicon"),
        ("All batches require annealing", "No batch needs annealing", True, "in_lexicon"),
        ("Signal remained positive", "Signal dropped negative", True, "in_lexicon"),
        ("The catalyst is not unannealed", "The catalyst is unannealed", True, "in_lexicon"),
        ("Every sensor calibrated accurately", "No sensor calibrated accurately", True, "in_lexicon"),
        ("Heating before purifying destroys the sample", "Raw heating avoids sample damage", True, "in_lexicon"),
        ("Annealing precedes assay", "Assay precedes annealing", True, "z3_temporal"),
        ("Purification happens before probing", "Probing precedes purification", True, "z3_temporal"),
        ("Sensor yield exceeds 80.0", "Sensor yield is below 40.0", True, "z3_numeric"),
        ("Copper floats on liquid quicksilver", "Copper sinks to the bottom of mercury", True, "open_domain_nli"),
        ("The cell is completely depleted of charge", "The battery currently holds full voltage", True, "open_domain_nli"),
        ("The alloy melted at high heat", "The metal liquefied under extreme temperature", False, "consistent"),
        ("Batch 0 stayed inert", "Batch 0 showed negative assay", False, "consistent"),
        ("Annealing precedes assay", "Assay runs after annealing", False, "consistent"),
        ("Copper wire conducts electricity", "Glass insulator blocks current", False, "consistent"),
        ("Pressure stayed nominal", "Chamber temperature stayed normal", False, "consistent"),
        ("Sensor yield exceeds 60.0", "Sensor yield is at least 75.0", False, "consistent"),
        ("Sample temperature dropped to 10.0", "Chamber humidity stayed 40.0", False, "consistent"),
        ("Pure platinum resists mild acid", "Gold remains uncorroded in dilute solution", False, "consistent"),
    )

    contra_summary = {}
    for m_name, fn in (
        ("naive_lexical", _naive_lexical_conflict),
        ("char_ngram_cosine", _char_ngram_cosine_conflict),
        ("natlog_z3_conflicts", legacy_beliefs._conflicts),
    ):
        tp = fp = fn_c = tn = 0
        open_nli_hits = open_nli_tot = 0
        for s1, s2, is_contra, kind in probes:
            pred = bool(fn(s1, s2))
            if pred and is_contra:
                tp += 1
            elif pred and not is_contra:
                fp += 1
            elif (not pred) and is_contra:
                fn_c += 1
            else:
                tn += 1
            if kind == "open_domain_nli":
                open_nli_tot += 1
                if pred == is_contra:
                    open_nli_hits += 1
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn_c)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        contra_summary[m_name] = {
            "tp": tp, "fp": fp, "fn": fn_c, "tn": tn,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "open_domain_nli_recall": round(open_nli_hits / max(1, open_nli_tot), 4),
        }

    # B. Unstructured bag-of-tokens vs ContrastiveTextGrounder vs structured entities (3 seeds each).
    class _RawTextMaskEnv:
        env_id = "raw_text_bag"

        def __init__(self, inner):
            self._inner = inner

        def _strip(self, obs):
            toks = set(re.findall(r"[a-z0-9_]+", obs.text.lower()))
            return replace(obs, entities={"text_bag": {f"w_{t}": "True" for t in sorted(toks)[:24]}})

        def reset(self, *, seed=None, options=None):
            g, info = self._inner.reset(seed=seed, options=options)
            return g, info

        def observe(self):
            return self._strip(self._inner.observe())

        def legal_actions(self):
            return self._inner.legal_actions()

        def step_result(self, action):
            r = self._inner.step_result(action)
            return replace(r, observation=self._strip(r.observation))

        def oracle_metrics(self):
            return self._inner.oracle_metrics()

    class _ContrastiveTextEnv:
        env_id = "raw_text_contrastive"

        def __init__(self, inner):
            self._inner = inner
            self._g = ContrastiveTextGrounder()
            self._last = None

        def reset(self, *, seed=None, options=None):
            g, info = self._inner.reset(seed=seed, options=options)
            raw = self._inner.observe()
            self._last = replace(raw, entities=self._g.start_episode(raw.text, raw.legal_actions))
            return g, info

        def observe(self):
            return self._last

        def legal_actions(self):
            return self._inner.legal_actions()

        def step_result(self, action):
            r = self._inner.step_result(action)
            self._last = replace(r.observation, entities=self._g.observe_transition(action, r.observation.text))
            return replace(r, observation=self._last)

        def oracle_metrics(self):
            return self._inner.oracle_metrics()

    grounding_out = {}
    for env_name, cls in (("catalyst_lab", CatalystLabEnv), ("causal_lab", CausalLabEnv)):
        rep_out = {}
        for rep_mode in ("structured_entities", "raw_text_bag", "contrastive_text_grounder"):
            means, solves = [], []
            for s in seeds:
                with tempfile.TemporaryDirectory() as td, cls(step_limit=20) as base:
                    if rep_mode == "raw_text_bag":
                        env = _RawTextMaskEnv(base)
                    elif rep_mode == "contrastive_text_grounder":
                        env = _ContrastiveTextEnv(base)
                    else:
                        env = base
                    with CognitiveOrganism(db_path=Path(td) / f"{rep_mode}.db", seed=s, planner_mode="unified") as org:
                        for v in range(20):
                            org.run_episode(env, variation=v, regime="train", learn=True)
                        org.consolidate()
                        tr = [org.run_episode(env, variation=v, regime="test", learn=False) for v in range(10)]
                        means.append(sum(r["external_score"] for r in tr) / len(tr))
                        solves.append(sum(1 for r in tr if r["solved"]) / len(tr))
            rep_out[rep_mode] = {
                "test_mean": round(sum(means) / len(means), 2),
                "test_solved": round(sum(solves) / len(solves), 4),
            }
        grounding_out[env_name] = rep_out

    return {
        "contradiction_24probe": contra_summary,
        "grounding_comparison_3seed": grounding_out,
    }


def main():
    parser = argparse.ArgumentParser(description="Run Phase 0 frontier experiments F1-F4.")
    parser.add_argument("--skip-sw", action="store_true")
    args = parser.parse_args()
    report = {
        "F1_relational_ceiling": {"skipped": "skip-sw"} if args.skip_sw else experiment_f1_relational_ceiling(),
        "F2_strategic_social": experiment_f2_strategic_social_adversary(),
        "F3_self_improve_and_tamper": experiment_f3_self_improvement_and_tamper(),
        "F4_contradiction_and_grounding_limits": experiment_f4_epistemic_contradiction_and_grounding_limits(),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
