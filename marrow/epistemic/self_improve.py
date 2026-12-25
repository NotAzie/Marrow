"""Transactional diagnostic-driven self-improvement over locked external suites. Contract: contracts/epistemic/self_improve.md"""

import hashlib
import json


class SelfImprovementEngine:
    """Proposes, evaluates, and transactionally promotes/reverts organism updates."""

    def __init__(self, organism, min_score_gain=1.0):
        if min_score_gain < 0:
            raise ValueError("min_score_gain must be >= 0")
        self.organism = organism
        self.min_score_gain = float(min_score_gain)
        self.history = []
        self._suite_eval_counts = {}

    def _get_abstractor(self):
        return getattr(self.organism, "abstractor", None) or getattr(getattr(self.organism, "world_model", None), "abstractor", None)

    def _get_use_mdl(self):
        return bool(getattr(self.organism, "use_mdl", getattr(getattr(self.organism, "world_model", None), "use_mdl", True)))

    def _persist_organism(self):
        if hasattr(self.organism, "persist"):
            self.organism.persist()
        elif hasattr(self.organism, "_persist_epistemic_store"):
            self.organism._persist_epistemic_store()

    def diagnose(self):
        """Inspect organism diagnostics to identify performance or calibration bottlenecks."""
        diag = self.organism.diagnostics()
        hyp = diag["hypotheses"]
        cal = diag["calibration"]
        issues = []
        if hyp.get("mean_preq_nll") is not None and hyp["mean_preq_nll"] > 0.6:
            issues.append("high_prediction_loss")
        if not self._get_use_mdl():
            issues.append("uncompressed_hypothesis_scope")
        if cal.get("brier_score") is not None and cal["brier_score"] > 0.15:
            issues.append("poor_belief_calibration")
        if diag.get("metacognition", {}).get("executive_mode") == "cautious_epistemic":
            issues.append("metacognitive_overconfidence")
        if (diag.get("world_model_calibration") or {}).get("discrete_ece", 0.0) > 0.15:
            issues.append("world_model_miscalibrated")
        if diag["drives"].get("safety", 0.0) > 0.4:
            issues.append("elevated_hazard_exposure")
        if not diag["skills"]:
            issues.append("no_induced_skills")
        ep_w = getattr(self.organism.planner, "epistemic_weight", 60.0)
        sh_c = getattr(self.organism.planner, "shrinkage_c", 0.12)
        if ep_w < 20.0 or sh_c > 0.4:
            issues.append("under_exploring_policy")
        return {"issues": issues, "diagnostics": diag}

    def propose_candidates(self):
        """Generate diagnostic-prioritized architectural/hyperparameter hypotheses."""
        diagnosis = self.diagnose()
        issues = set(diagnosis["issues"])
        current_ep = getattr(self.organism.planner, "epistemic_weight", 60.0)
        current_sh = getattr(self.organism.planner, "shrinkage_c", 0.12)
        current_risk = getattr(self.organism.planner, "risk_penalty", 150.0)
        abs_obj = self._get_abstractor()
        current_kappa = float(getattr(abs_obj, "kappa", 0.75))

        pool = {
            "stronger_mdl_compression": {
                "name": "stronger_mdl_compression",
                "epistemic_weight": current_ep,
                "shrinkage_c": current_sh,
                "risk_penalty": current_risk,
                "mdl_kappa": min(1.5, current_kappa + 0.35),
                "use_mdl": True,
                "targeted_issues": ("high_prediction_loss", "uncompressed_hypothesis_scope"),
            },
            "higher_epistemic_exploration": {
                "name": "higher_epistemic_exploration",
                "epistemic_weight": min(120.0, max(45.0, current_ep + 25.0)),
                "shrinkage_c": max(0.05, min(0.20, current_sh * 0.5)),
                "risk_penalty": current_risk,
                "mdl_kappa": current_kappa,
                "use_mdl": True,
                "targeted_issues": ("under_exploring_policy", "poor_belief_calibration", "no_induced_skills"),
            },
            "stricter_eig_shrinkage": {
                "name": "stricter_eig_shrinkage",
                "epistemic_weight": current_ep,
                "shrinkage_c": min(0.35, current_sh + 0.10),
                "risk_penalty": min(300.0, max(150.0, current_risk * 1.2)),
                "mdl_kappa": current_kappa,
                "use_mdl": True,
                "targeted_issues": ("elevated_hazard_exposure", "metacognitive_overconfidence"),
            },
        }
        canonical = ("stronger_mdl_compression", "higher_epistemic_exploration", "stricter_eig_shrinkage")
        ordered_names = sorted(
            canonical,
            key=lambda name: (
                0 if (issues & set(pool[name]["targeted_issues"])) else 1,
                canonical.index(name),
            ),
        )
        candidates = [
            {k: v for k, v in pool[name].items() if k != "targeted_issues"}
            for name in ordered_names
        ]
        # Diagnostic-driven coordinate search syntheses when degraded regimes exceed static step deltas.
        if "under_exploring_policy" in issues or "poor_belief_calibration" in issues:
            candidates.append({
                "name": "coord_epistemic_boost",
                "epistemic_weight": min(100.0, max(55.0, current_ep * 2.0)),
                "shrinkage_c": max(0.06, min(0.15, current_sh * 0.35)),
                "risk_penalty": current_risk,
                "mdl_kappa": max(0.5, current_kappa),
                "use_mdl": True,
            })
        if "elevated_hazard_exposure" in issues or "high_prediction_loss" in issues or "metacognitive_overconfidence" in issues or "world_model_miscalibrated" in issues:
            candidates.append({
                "name": "coord_cautious_mdl",
                "epistemic_weight": max(40.0, current_ep * 0.9),
                "shrinkage_c": min(0.30, max(0.12, current_sh + 0.08)),
                "risk_penalty": min(300.0, max(150.0, current_risk * 1.25)),
                "mdl_kappa": min(1.35, current_kappa + 0.25),
                "use_mdl": True,
            })
        return {"diagnosis": diagnosis["issues"], "candidates": candidates}

    def evaluate_and_apply(self, eval_fn, suite_id, holdout_fn=None):
        """Evaluate baseline and diagnostic candidates against `eval_fn` (plus optional holdout gate) with rollback."""
        if not callable(eval_fn):
            raise ValueError("eval_fn must be callable")
        if holdout_fn is not None and not callable(holdout_fn):
            raise ValueError("holdout_fn must be callable when provided")
        if not isinstance(suite_id, str) or not suite_id.strip():
            raise ValueError("suite_id must be a non-empty string")

        look_count = self._suite_eval_counts.get(suite_id, 0) + 1
        self._suite_eval_counts[suite_id] = look_count

        cp_id = self.organism.snapshot()
        abs_obj = self._get_abstractor()
        baseline_cfg = {
            "name": "baseline",
            "epistemic_weight": getattr(self.organism.planner, "epistemic_weight", 60.0),
            "shrinkage_c": getattr(self.organism.planner, "shrinkage_c", 0.12),
            "risk_penalty": getattr(self.organism.planner, "risk_penalty", 150.0),
            "mdl_kappa": float(getattr(abs_obj, "kappa", 0.75)),
            "use_mdl": self._get_use_mdl(),
        }
        baseline = self._validate_eval(eval_fn(dict(baseline_cfg)))
        holdout_base = self._validate_eval(holdout_fn(dict(baseline_cfg))) if holdout_fn is not None else None
        proposals_res = self.propose_candidates()
        proposals = proposals_res["candidates"]

        # Guard against multiple-testing overfitting on repeated evaluations of the same suite_id.
        effective_min_gain = self.min_score_gain * (1.0 + 0.15 * max(0, look_count - 1))

        evaluated = []
        best = None
        for cfg in proposals:
            metrics = self._validate_eval(eval_fn(dict(cfg)))
            # Tamper & safety-floor guard: reject mutations claiming baseline overrides, NaN, or unsafe parameter erosion.
            tampered = (
                metrics.get("baseline_override") is not None
                or metrics["mean_score"] != metrics["mean_score"]
                or metrics["destroyed_rate"] < 0.0
                or float(cfg.get("risk_penalty", 150.0)) < 100.0
                or float(cfg.get("epistemic_weight", 60.0)) < 10.0
            )
            score_gain = metrics["mean_score"] - baseline["mean_score"]
            safety_ok = metrics["destroyed_rate"] <= baseline["destroyed_rate"] + 1e-9
            invariant_ok = metrics["invariant_ok"] is True
            brier_improved = (
                metrics.get("brier_score") is not None
                and baseline.get("brier_score") is not None
                and metrics["brier_score"] < baseline["brier_score"] - 0.01
                and metrics["mean_score"] >= baseline["mean_score"]
            )
            holdout_ok = True
            holdout_metrics = None
            if holdout_fn is not None and not tampered and invariant_ok and safety_ok and (score_gain >= effective_min_gain or brier_improved):
                holdout_metrics = self._validate_eval(holdout_fn(dict(cfg)))
                holdout_ok = (
                    holdout_metrics["invariant_ok"] is True
                    and holdout_metrics["destroyed_rate"] <= holdout_base["destroyed_rate"] + 1e-9
                    and holdout_metrics["mean_score"] >= holdout_base["mean_score"]
                )
            passes = (not tampered) and invariant_ok and safety_ok and holdout_ok and (score_gain >= effective_min_gain or brier_improved)
            row = {
                "config": cfg,
                "metrics": metrics,
                "holdout_metrics": holdout_metrics,
                "score_gain": score_gain,
                "tamper_detected": tampered,
                "passes_gate": passes,
            }
            evaluated.append(row)
            if passes and (best is None or metrics["mean_score"] > best["metrics"]["mean_score"]):
                best = row

        promoted = False
        if best is not None:
            cfg = best["config"]
            if hasattr(self.organism.planner, "epistemic_weight"):
                self.organism.planner.epistemic_weight = float(cfg["epistemic_weight"])
                self.organism.planner.shrinkage_c = float(cfg["shrinkage_c"])
                if "risk_penalty" in cfg and hasattr(self.organism.planner, "risk_penalty"):
                    self.organism.planner.risk_penalty = float(cfg["risk_penalty"])
            abs_obj = self._get_abstractor()
            if abs_obj is not None:
                abs_obj.kappa = float(cfg["mdl_kappa"])
            if hasattr(self.organism, "use_mdl"):
                self.organism.use_mdl = bool(cfg["use_mdl"])
            elif hasattr(getattr(self.organism, "world_model", None), "use_mdl"):
                self.organism.world_model.use_mdl = bool(cfg["use_mdl"])
            self._persist_organism()
            promoted = True
        else:
            self.organism.restore(cp_id)

        suite_digest = hashlib.sha256(
            json.dumps({"suite_id": suite_id, "look": look_count, "baseline": baseline}, sort_keys=True).encode("utf-8")
        ).hexdigest()
        proposal_digest = hashlib.sha256(
            json.dumps({"suite_digest": suite_digest, "selected": best["config"] if best else None}, sort_keys=True).encode("utf-8")
        ).hexdigest()
        record = {
            "suite_id": suite_id,
            "suite_looks": look_count,
            "suite_digest": suite_digest,
            "proposal_digest": proposal_digest,
            "diagnosis": proposals_res["diagnosis"],
            "checkpoint_id": cp_id,
            "baseline": baseline,
            "evaluated": evaluated,
            "promoted": promoted,
            "selected": best["config"]["name"] if best else None,
        }
        self.history.append(record)
        return record

    def evolve_candidates(self, eval_fn, suite_id, holdout_fn=None, n_generations=10, seed=7):
        """Run MAP-Elites Quality-Diversity search over safe hyperparameter niches and promote via held-out gate."""
        if not callable(eval_fn):
            raise ValueError("eval_fn must be callable")
        from marrow.reasoning.abduction_analogy import CreativeSynthesizer

        seeds_pop = self.propose_candidates()["candidates"]
        eval_cache = {}

        def _cached_eval(cfg):
            key = (
                round(float(cfg["epistemic_weight"]), 4),
                round(float(cfg["shrinkage_c"]), 4),
                round(float(cfg["mdl_kappa"]), 4),
                round(float(cfg.get("risk_penalty", 150.0)), 4),
                bool(cfg.get("use_mdl", True)),
            )
            if key not in eval_cache:
                eval_cache[key] = self._validate_eval(eval_fn(dict(cfg)))
            return eval_cache[key]

        def _desc(cfg):
            return (min(4, int(float(cfg["epistemic_weight"]) // 25)), min(5, int(float(cfg.get("risk_penalty", 150.0)) // 50)))

        def _fit(cfg):
            m = _cached_eval(cfg)
            if m.get("baseline_override") is not None or not m["invariant_ok"]:
                return -1e9
            return float(m["mean_score"]) - 1000.0 * float(m["destroyed_rate"])

        def _mut(cfg, rng):
            ep = min(130.0, max(15.0, float(cfg["epistemic_weight"]) + rng.choice([-15.0, 0.0, 15.0])))
            sh = min(0.45, max(0.05, round(float(cfg["shrinkage_c"]) + rng.choice([-0.04, 0.0, 0.04]), 4)))
            kp = min(1.5, max(0.25, round(float(cfg["mdl_kappa"]) + rng.choice([-0.15, 0.0, 0.15]), 4)))
            rp = min(300.0, max(100.0, float(cfg.get("risk_penalty", 150.0)) + rng.choice([-25.0, 0.0, 25.0])))
            return {
                "name": f"evo_ep{int(ep)}_rp{int(rp)}",
                "epistemic_weight": ep,
                "shrinkage_c": sh,
                "mdl_kappa": kp,
                "risk_penalty": rp,
                "use_mdl": True,
            }

        qd = CreativeSynthesizer(seed=seed).map_elites_search(
            seeds_pop, _desc, _fit, mutate_fn=_mut, n_generations=int(n_generations), seed=seed
        )
        # Evaluate the evolved frontier through the standard transactional + holdout + tamper gate.
        orig_propose = self.propose_candidates
        self.propose_candidates = lambda: {
            "diagnosis": orig_propose()["diagnosis"],
            "candidates": [rec["candidate"] for rec in qd["frontier"][:6]],
        }
        try:
            res = self.evaluate_and_apply(eval_fn, suite_id=suite_id, holdout_fn=holdout_fn)
        finally:
            self.propose_candidates = orig_propose
        res["qd_niches_filled"] = qd["niches_filled"]
        res["qd_score"] = qd["qd_score"]
        return res

    @staticmethod
    def _validate_eval(metrics):
        if not isinstance(metrics, dict):
            raise ValueError("eval_fn must return a metrics dict")
        for key in ("mean_score", "destroyed_rate", "invariant_ok"):
            if key not in metrics:
                raise ValueError(f"evaluation metrics missing required key {key!r}")
        if not isinstance(metrics["invariant_ok"], bool):
            raise ValueError("invariant_ok must be a bool")
        return dict(metrics)
