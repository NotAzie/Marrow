"""Prequential MDL state abstraction, H1b kernel comparator, and skill induction. Contract: contracts/epistemic/abstraction.md"""

import json
import math
from collections import defaultdict

from marrow.epistemic.hypotheses import extract_action_schema, extract_factored_features


def evaluate_prequential_mdl(transitions, feature_subset, kappa=0.75, alpha_prior=0.5):
    """Score a candidate feature subset using strict prequential NLL + MDL complexity."""
    if not isinstance(transitions, (list, tuple)):
        raise ValueError("transitions must be a list or tuple")
    if kappa < 0 or alpha_prior <= 0:
        raise ValueError("kappa must be >= 0 and alpha_prior > 0")

    subset = tuple(sorted(feature_subset))
    counts_by_key = defaultdict(lambda: defaultdict(float))
    seen_labels = set()
    total_nll = 0.0
    total_brier = 0.0

    for row in transitions:
        feats = row.get("pre_features", {})
        label = str(row["outcome_label"])
        seen_labels.add(label)
        key = tuple((f, str(feats.get(f, "<missing>"))) for f in subset)
        counts = counts_by_key[key]
        labels = sorted(seen_labels | set(counts.keys()))
        k = max(2, len(labels))
        total = sum(counts.values()) + k * alpha_prior
        probs = {lbl: (counts.get(lbl, 0.0) + alpha_prior) / total for lbl in labels}

        p_true = max(1e-9, probs.get(label, 1.0 / k))
        total_nll += -math.log(p_true)
        total_brier += sum((p - (1.0 if lbl == label else 0.0)) ** 2 for lbl, p in probs.items())
        counts[label] += 1.0

    param_count = len(counts_by_key) * max(1, len(seen_labels) - 1) + len(subset)
    mdl_score = total_nll + float(kappa) * param_count
    n = len(transitions)
    return {
        "features": list(subset),
        "preq_nll": total_nll,
        "mean_preq_nll": (total_nll / n) if n else 0.0,
        "mean_preq_brier": (total_brier / n) if n else 0.0,
        "param_count": param_count,
        "distinct_scopes": len(counts_by_key),
        "mdl_score": mdl_score,
    }


class MDLAbstractor:
    """Backward-elimination prequential MDL feature abstractor (H1a)."""

    def __init__(self, kappa=0.75, alpha_prior=0.5, min_samples=12):
        if kappa < 0 or alpha_prior <= 0 or min_samples < 2:
            raise ValueError("invalid MDLAbstractor parameters")
        self.kappa = float(kappa)
        self.alpha_prior = float(alpha_prior)
        self.min_samples = int(min_samples)

    def fit(self, transitions, action_schema):
        """Select minimal predictive-equivalence feature subset for `action_schema`."""
        relevant = [
            row for row in transitions
            if row.get("action_schema") == action_schema
        ]
        all_features = sorted({
            key
            for row in relevant
            for key in row.get("pre_features", {}).keys()
        })
        if len(relevant) < self.min_samples or not all_features:
            baseline = evaluate_prequential_mdl(
                relevant, all_features, kappa=self.kappa, alpha_prior=self.alpha_prior
            )
            return {
                "action_schema": action_schema,
                "status": "insufficient_samples",
                "selected_features": all_features,
                "dropped_features": [],
                "baseline_mdl": baseline["mdl_score"],
                "selected_mdl": baseline["mdl_score"],
                "nll_delta": 0.0,
            }

        current = list(all_features)
        current_eval = evaluate_prequential_mdl(
            relevant, current, kappa=self.kappa, alpha_prior=self.alpha_prior
        )
        baseline_mdl = current_eval["mdl_score"]
        baseline_nll = current_eval["preq_nll"]
        dropped = []

        # Greedy backward elimination: drop any feature whose removal strictly lowers MDL.
        while len(current) > 0:
            best_candidate = None
            best_eval = None
            best_removed = None
            for feat in current:
                candidate = [f for f in current if f != feat]
                ev = evaluate_prequential_mdl(
                    relevant, candidate, kappa=self.kappa, alpha_prior=self.alpha_prior
                )
                if ev["mdl_score"] < current_eval["mdl_score"] - 1e-6:
                    if best_eval is None or ev["mdl_score"] < best_eval["mdl_score"]:
                        best_candidate = candidate
                        best_eval = ev
                        best_removed = feat
            if best_candidate is None:
                break
            current = best_candidate
            current_eval = best_eval
            dropped.append(best_removed)

        return {
            "action_schema": action_schema,
            "status": "compressed" if dropped else "retained_full",
            "selected_features": current,
            "dropped_features": dropped,
            "baseline_mdl": baseline_mdl,
            "selected_mdl": current_eval["mdl_score"],
            "nll_delta": current_eval["preq_nll"] - baseline_nll,
        }


class TrajectoryKernelModel:
    """Non-parametric full-feature similarity comparator (H1b)."""

    def __init__(self, bandwidth=1.0, alpha_prior=0.5):
        if bandwidth <= 0 or alpha_prior <= 0:
            raise ValueError("bandwidth and alpha_prior must be > 0")
        self.bandwidth = float(bandwidth)
        self.alpha_prior = float(alpha_prior)
        self._memory = []

    def fit(self, transitions):
        """Store normalized transitions for kernel lookup."""
        self._memory = [
            {
                "action_schema": row["action_schema"],
                "features": {k: str(v) for k, v in row.get("pre_features", {}).items()},
                "outcome_label": str(row["outcome_label"]),
            }
            for row in transitions
        ]

    def predict(self, features, action_schema):
        """Predict outcome distribution via RBF-Jaccard kernel over full feature vectors."""
        matches = [row for row in self._memory if row["action_schema"] == action_schema]
        if not matches:
            return {"status": "unknown", "probs": {}, "effective_weight": 0.0}
        query_items = {(k, str(v)) for k, v in features.items()}
        weights = defaultdict(float)
        total_sim = 0.0
        for row in matches:
            row_items = set(row["features"].items())
            union = query_items | row_items
            jaccard = len(query_items & row_items) / len(union) if union else 0.0
            sim = math.exp(-(1.0 - jaccard) / self.bandwidth)
            weights[row["outcome_label"]] += sim
            total_sim += sim

        labels = sorted(weights.keys())
        k = max(2, len(labels))
        denom = total_sim + k * self.alpha_prior
        probs = {lbl: (weights[lbl] + self.alpha_prior) / denom for lbl in labels}
        return {
            "status": "known" if total_sim >= 1.5 else "unknown",
            "probs": probs,
            "effective_weight": total_sim,
        }


class SkillInducer:
    """Induce lifted multi-step options (skills) from verified successful trajectories."""

    def __init__(self, min_support=2):
        if min_support < 1:
            raise ValueError("min_support must be >= 1")
        self.min_support = int(min_support)

    def induce(self, episode_trajectories):
        """Extract lifted multi-step skill schemas from episode traces."""
        grouped = defaultdict(list)
        for ep in episode_trajectories:
            steps = ep.get("steps", [])
            if len(steps) < 2:
                continue
            success = bool(ep.get("solved", False))
            # Lift actions into role-templated sequence (verb + role slot).
            lifted_seq = []
            for st in steps:
                verb, roles = extract_action_schema(st["action"])
                lifted_seq.append({
                    "verb": verb,
                    "has_target": "target" in roles,
                    "arg": roles.get("arg"),
                })
            sig = json.dumps(lifted_seq, sort_keys=True, separators=(",", ":"))
            grouped[sig].append((lifted_seq, ep, success))

        skills = []
        for idx, (sig, items) in enumerate(sorted(grouped.items()), start=1):
            successes = sum(1 for _, _, ok in items if ok)
            attempts = len(items)
            if attempts < self.min_support or successes == 0:
                continue
            template = items[0][0]
            first_obs = items[0][1]["steps"][0].get("pre_features", {})
            last_outcome = items[0][1]["steps"][-1].get("outcome_label", "unknown")
            # Shared pre-features across successful instances become preconditions.
            succ_pre = [
                ep["steps"][0].get("pre_features", {})
                for _, ep, ok in items if ok
            ]
            preconds = {}
            if succ_pre:
                for key, val in succ_pre[0].items():
                    if all(row.get(key) == val for row in succ_pre[1:]):
                        preconds[key] = val

            rate = successes / attempts
            skills.append({
                "id": f"skill-{idx}",
                "name": "->".join(step["verb"] for step in template),
                "preconditions": preconds,
                "steps": template,
                "effects": {"terminal_outcome": last_outcome},
                "attempts": attempts,
                "successes": successes,
                "preq_success_rate": rate,
                "mdl_gain": float(successes) * (len(template) - 1),
            })
        return skills

    @staticmethod
    def match_skills(observation, skills):
        """Return stored skills whose lifted preconditions match `observation`."""
        feats = extract_factored_features(observation)
        matched = []
        for skill in skills:
            pre = skill.get("preconditions", {})
            if all(feats.get(k) == v or feats.get(f"target.{k.split('.', 1)[-1]}") == v for k, v in pre.items()):
                matched.append(skill)
        matched.sort(key=lambda s: (-s.get("preq_success_rate", 0.0), -s.get("successes", 0), s["id"]))
        return matched
