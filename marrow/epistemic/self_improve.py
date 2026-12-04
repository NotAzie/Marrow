"""Transactional self-improvement over locked external evaluation suites. Contract: contracts/epistemic/self_improve.md"""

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

    def diagnose(self):
        """Inspect organism diagnostics to identify performance or calibration bottlenecks."""
        diag = self.organism.diagnostics()
        hyp = diag["hypotheses"]
        cal = diag["calibration"]
        issues = []
        if hyp.get("mean_preq_nll") is not None and hyp["mean_preq_nll"] > 0.6:
            issues.append("high_prediction_loss")
        if cal.get("brier_score") is not None and cal["brier_score"] > 0.15:
            issues.append("poor_belief_calibration")
        if diag["drives"].get("safety", 0.0) > 0.4:
            issues.append("elevated_hazard_exposure")
        if not diag["skills"]:
            issues.append("no_induced_skills")
        return {"issues": issues, "diagnostics": diag}

    def propose_candidates(self):
        """Generate bounded architectural/hyperparameter hypotheses motivated by diagnostics."""
        diagnosis = self.diagnose()
        current_ep = self.organism.planner.epistemic_weight if hasattr(self.organism.planner, "epistemic_weight") else 60.0
        current_sh = self.organism.planner.shrinkage_c if hasattr(self.organism.planner, "shrinkage_c") else 0.12
        current_kappa = self.organism.abstractor.kappa

        candidates = [
            {
                "name": "stronger_mdl_compression",
                "epistemic_weight": current_ep,
                "shrinkage_c": current_sh,
                "mdl_kappa": min(1.5, current_kappa + 0.35),
                "use_mdl": True,
            },
            {
                "name": "higher_epistemic_exploration",
                "epistemic_weight": min(120.0, current_ep + 25.0),
                "shrinkage_c": max(0.05, current_sh - 0.04),
                "mdl_kappa": current_kappa,
                "use_mdl": True,
            },
            {
                "name": "stricter_eig_shrinkage",
                "epistemic_weight": current_ep,
                "shrinkage_c": min(0.35, current_sh + 0.10),
                "mdl_kappa": current_kappa,
                "use_mdl": True,
            },
        ]
        return {"diagnosis": diagnosis["issues"], "candidates": candidates}

    def evaluate_and_apply(self, eval_fn, suite_id):
        """Evaluate baseline and candidates against locked `eval_fn`, promoting only verified gains."""
        if not callable(eval_fn):
            raise ValueError("eval_fn must be callable")
        if not isinstance(suite_id, str) or not suite_id.strip():
            raise ValueError("suite_id must be a non-empty string")

        cp_id = self.organism.snapshot()
        baseline_cfg = {
            "name": "baseline",
            "epistemic_weight": getattr(self.organism.planner, "epistemic_weight", 60.0),
            "shrinkage_c": getattr(self.organism.planner, "shrinkage_c", 0.12),
            "mdl_kappa": self.organism.abstractor.kappa,
            "use_mdl": self.organism.use_mdl,
        }
        baseline = self._validate_eval(eval_fn(baseline_cfg))
        proposals = self.propose_candidates()["candidates"]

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
            passes = invariant_ok and safety_ok and (score_gain >= self.min_score_gain or brier_improved)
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
            json.dumps({"suite_id": suite_id, "baseline": baseline}, sort_keys=True).encode("utf-8")
        ).hexdigest()
        record = {
            "suite_id": suite_id,
            "suite_digest": suite_digest,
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
