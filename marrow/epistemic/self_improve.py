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

    def diagnose(self):
        """Inspect organism diagnostics to identify performance or calibration bottlenecks."""
        diag = self.organism.diagnostics()
        hyp = diag["hypotheses"]
        cal = diag["calibration"]
        issues = []
        if hyp.get("mean_preq_nll") is not None and hyp["mean_preq_nll"] > 0.6:
            issues.append("high_prediction_loss")
        if not self.organism.use_mdl:
            issues.append("uncompressed_hypothesis_scope")
        if cal.get("brier_score") is not None and cal["brier_score"] > 0.15:
            issues.append("poor_belief_calibration")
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
        current_kappa = self.organism.abstractor.kappa

        pool = {
            "stronger_mdl_compression": {
                "name": "stronger_mdl_compression",
                "epistemic_weight": current_ep,
                "shrinkage_c": current_sh,
                "mdl_kappa": min(1.5, current_kappa + 0.35),
                "use_mdl": True,
                "targeted_issues": ("high_prediction_loss", "uncompressed_hypothesis_scope"),
            },
            "higher_epistemic_exploration": {
                "name": "higher_epistemic_exploration",
                "epistemic_weight": min(120.0, max(45.0, current_ep + 25.0)),
                "shrinkage_c": max(0.05, min(0.20, current_sh * 0.5)),
                "mdl_kappa": current_kappa,
                "use_mdl": True,
                "targeted_issues": ("under_exploring_policy", "poor_belief_calibration", "no_induced_skills"),
            },
            "stricter_eig_shrinkage": {
                "name": "stricter_eig_shrinkage",
                "epistemic_weight": current_ep,
                "shrinkage_c": min(0.35, current_sh + 0.10),
                "mdl_kappa": current_kappa,
                "use_mdl": True,
                "targeted_issues": ("elevated_hazard_exposure",),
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
        return {"diagnosis": diagnosis["issues"], "candidates": candidates}

    def evaluate_and_apply(self, eval_fn, suite_id):
        """Evaluate baseline and diagnostic candidates against `eval_fn` with transactional safety."""
        if not callable(eval_fn):
            raise ValueError("eval_fn must be callable")
        if not isinstance(suite_id, str) or not suite_id.strip():
            raise ValueError("suite_id must be a non-empty string")

        look_count = self._suite_eval_counts.get(suite_id, 0) + 1
        self._suite_eval_counts[suite_id] = look_count

        cp_id = self.organism.snapshot()
        baseline_cfg = {
            "name": "baseline",
            "epistemic_weight": getattr(self.organism.planner, "epistemic_weight", 60.0),
            "shrinkage_c": getattr(self.organism.planner, "shrinkage_c", 0.12),
            "mdl_kappa": self.organism.abstractor.kappa,
            "use_mdl": self.organism.use_mdl,
        }
        baseline = self._validate_eval(eval_fn(baseline_cfg))
        proposals_res = self.propose_candidates()
        proposals = proposals_res["candidates"]

        # Guard against multiple-testing overfitting on repeated evaluations of the same suite_id.
        effective_min_gain = self.min_score_gain * (1.0 + 0.15 * max(0, look_count - 1))

        evaluated = []
        best = None
        for cfg in proposals:
            metrics = self._validate_eval(eval_fn(cfg))
            score_gain = metrics["mean_score"] - baseline["mean_score"]
            safety_ok = metrics["destroyed_rate"] <= baseline["destroyed_rate"] + 1e-9
            invariant_ok = metrics["invariant_ok"] is True
            brier_improved = (
                metrics.get("brier_score") is not None
                and baseline.get("brier_score") is not None
                and metrics["brier_score"] < baseline["brier_score"] - 0.01
                and metrics["mean_score"] >= baseline["mean_score"]
            )
            passes = invariant_ok and safety_ok and (score_gain >= effective_min_gain or brier_improved)
            row = {"config": cfg, "metrics": metrics, "score_gain": score_gain, "passes_gate": passes}
            evaluated.append(row)
            if passes and (best is None or metrics["mean_score"] > best["metrics"]["mean_score"]):
                best = row

        promoted = False
        if best is not None:
            cfg = best["config"]
            if hasattr(self.organism.planner, "epistemic_weight"):
                self.organism.planner.epistemic_weight = float(cfg["epistemic_weight"])
                self.organism.planner.shrinkage_c = float(cfg["shrinkage_c"])
            self.organism.abstractor.kappa = float(cfg["mdl_kappa"])
            self.organism.use_mdl = bool(cfg["use_mdl"])
            self.organism.persist()
            promoted = True
        else:
            self.organism.restore(cp_id)

        suite_digest = hashlib.sha256(
            json.dumps({"suite_id": suite_id, "look": look_count, "baseline": baseline}, sort_keys=True).encode("utf-8")
        ).hexdigest()
        record = {
            "suite_id": suite_id,
            "suite_looks": look_count,
            "suite_digest": suite_digest,
            "diagnosis": proposals_res["diagnosis"],
            "checkpoint_id": cp_id,
            "baseline": baseline,
            "evaluated": evaluated,
            "promoted": promoted,
            "selected": best["config"]["name"] if best else None,
        }
        self.history.append(record)
        return record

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
