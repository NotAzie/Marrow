"""Hierarchical Bayesian belief & source-trust engine. Contract: contracts/epistemic/beliefs_v2.md"""

import math
from collections import defaultdict


class BayesianBeliefEngine:
    """Jointly tracks claim credence and source reliability (H3a)."""

    def __init__(self, prior_prob=0.5, trust_alpha=1.0, trust_beta=1.0):
        if not (0.0 < prior_prob < 1.0) or trust_alpha <= 0 or trust_beta <= 0:
            raise ValueError("invalid BayesianBeliefEngine priors")
        self.prior_prob = float(prior_prob)
        self.trust_alpha = float(trust_alpha)
        self.trust_beta = float(trust_beta)
        self._sources = {}
        self._claims = defaultdict(dict)  # prop_id -> {source_id: bool}
        self._obs_log_odds = defaultdict(float)  # prop_id -> accumulated physical log-odds
        self._verified = {}  # prop_id -> bool
        self._preq_predictions = []  # list of (predicted_prob, actual_bool)

    def _ensure_source(self, source_id):
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("source_id must be a non-empty string")
        if source_id not in self._sources:
            self._sources[source_id] = {
                "source_id": source_id,
                "alpha": self.trust_alpha,
                "beta": self.trust_beta,
                "claims_total": 0,
                "claims_verified": 0,
                "claims_falsified": 0,
            }
        return self._sources[source_id]

    def source_reliability(self, source_id):
        """Return clipped Beta posterior mean reliability in [0.02, 0.98]."""
        src = self._ensure_source(source_id)
        mean = src["alpha"] / (src["alpha"] + src["beta"])
        return min(0.98, max(0.02, mean))

    def record_claim(self, prop_id, source_id, claimed_bool, tick=0):
        """Record a source's binary claim about `prop_id`."""
        if not isinstance(prop_id, str) or not prop_id.strip():
            raise ValueError("prop_id must be non-empty")
        if not isinstance(claimed_bool, bool):
            raise ValueError("claimed_bool must be bool")
        src = self._ensure_source(source_id)
        if source_id not in self._claims[prop_id]:
            src["claims_total"] += 1
        self._claims[prop_id][source_id] = claimed_bool

    def record_observation(self, prop_id, likelihood_true, likelihood_false):
        """Assimilate a direct physical measurement via exact Bayes log-odds update."""
        if not isinstance(prop_id, str) or not prop_id.strip():
            raise ValueError("prop_id must be non-empty")
        lt = min(0.999, max(0.001, float(likelihood_true)))
        lf = min(0.999, max(0.001, float(likelihood_false)))
        self._obs_log_odds[prop_id] += math.log(lt / lf)

    def posterior(self, prop_id):
        """Compute current posterior P(prop_id = True) from physical evidence + trusted testimony."""
        if not isinstance(prop_id, str) or not prop_id.strip():
            raise ValueError("prop_id must be non-empty")
        log_odds = math.log(self.prior_prob / (1.0 - self.prior_prob))
        log_odds += self._obs_log_odds.get(prop_id, 0.0)
        for source_id, claimed in self._claims.get(prop_id, {}).items():
            theta = self.source_reliability(source_id)
            # Symmetric accuracy model: P(c=1|T=1)=theta, P(c=1|T=0)=1-theta.
            # Deceptive sources (theta < 0.5) automatically contribute negative log-odds.
            llr = math.log(theta / (1.0 - theta))
            log_odds += llr if claimed else -llr
        log_odds = min(20.0, max(-20.0, log_odds))
        return 1.0 / (1.0 + math.exp(-log_odds))

    def verify_against_reality(self, prop_id, true_bool):
        """Score prequentially, then update source reliability strictly from reality."""
        if not isinstance(prop_id, str) or not prop_id.strip():
            raise ValueError("prop_id must be non-empty")
        if not isinstance(true_bool, bool):
            raise ValueError("true_bool must be bool")

        pred = self.posterior(prop_id)
        if prop_id not in self._verified:
            self._preq_predictions.append((pred, true_bool))
            self._verified[prop_id] = true_bool
            for source_id, claimed in self._claims.get(prop_id, {}).items():
                src = self._ensure_source(source_id)
                if claimed == true_bool:
                    src["alpha"] += 1.0
                    src["claims_verified"] += 1
                else:
                    src["beta"] += 1.0
                    src["claims_falsified"] += 1
        return {
            "prop_id": prop_id,
            "predicted_prob": pred,
            "actual": true_bool,
            "brier": (pred - float(true_bool)) ** 2,
        }

    def calibration_report(self, n_bins=5):
        """Return prequential Brier score and fixed-bin ECE across reality-verified claims."""
        n = len(self._preq_predictions)
        if n == 0:
            return {"count": 0, "brier_score": None, "ece": None}
        brier = sum((p - float(y)) ** 2 for p, y in self._preq_predictions) / n
        bins = [[] for _ in range(n_bins)]
        for p, y in self._preq_predictions:
            idx = min(int(p * n_bins), n_bins - 1)
            bins[idx].append((p, float(y)))
        ece = sum(
            (len(bucket) / n)
            * abs(
                sum(p for p, _ in bucket) / len(bucket)
                - sum(y for _, y in bucket) / len(bucket)
            )
            for bucket in bins
            if bucket
        )
        return {"count": n, "brier_score": brier, "ece": ece}

    def source_trust_report(self):
        """Return reliability summaries per source."""
        return {
            sid: {
                **row,
                "estimated_reliability": self.source_reliability(sid),
            }
            for sid, row in sorted(self._sources.items())
        }

    def export_state(self):
        """Export source records for persistence."""
        return {
            "sources": [dict(row) for row in self._sources.values()],
            "calibration": self.calibration_report(),
        }

    def load_state(self, state):
        """Restore source records from persisted state."""
        self._sources.clear()
        for row in state.get("sources", []):
            self._sources[row["source_id"]] = dict(row)


class LazyBeliefEvaluator:
    """Immutable query-time baseline comparator (H3b)."""

    def __init__(self, prior_prob=0.5):
        self.prior_prob = float(prior_prob)

    def evaluate(self, claims_history, reality_history, target_claims, target_obs_llr=0.0):
        """Recompute posterior for `target_claims` lazily from historical reality outcomes."""
        counts = defaultdict(lambda: [1.0, 1.0])
        for prop_id, actual in reality_history.items():
            for source_id, claimed in claims_history.get(prop_id, {}).items():
                if claimed == actual:
                    counts[source_id][0] += 1.0
                else:
                    counts[source_id][1] += 1.0

        log_odds = math.log(self.prior_prob / (1.0 - self.prior_prob)) + float(target_obs_llr)
        for source_id, claimed in target_claims.items():
            a, b = counts[source_id]
            theta = min(0.98, max(0.02, a / (a + b)))
            llr = math.log(theta / (1.0 - theta))
            log_odds += llr if claimed else -llr
        log_odds = min(20.0, max(-20.0, log_odds))
        return 1.0 / (1.0 + math.exp(-log_odds))
