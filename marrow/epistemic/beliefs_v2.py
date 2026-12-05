"""Hierarchical Bayesian belief & Phi-collusion/change-point trust engine. Contract: contracts/epistemic/beliefs_v2.md"""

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


class AdaptiveTrustEngine(BayesianBeliefEngine):
    """Non-stationary change-point + Phi-correlation collusion-deweighted trust (H6a)."""

    def __init__(
        self,
        prior_prob=0.5,
        trust_alpha=1.0,
        trust_beta=1.0,
        gamma=0.88,
        surprise_threshold=1.2,
        reset_streak=2,
    ):
        super().__init__(prior_prob=prior_prob, trust_alpha=trust_alpha, trust_beta=trust_beta)
        if not (0.0 < gamma <= 1.0) or surprise_threshold <= 0 or reset_streak < 1:
            raise ValueError("invalid AdaptiveTrustEngine hyperparameters")
        self.gamma = float(gamma)
        self.surprise_threshold = float(surprise_threshold)
        self.reset_streak = int(reset_streak)
        self._surprise_streaks = defaultdict(int)
        # Per-pair contingency table over co-observed reality outcomes: [n11_both_wrong, n10_first_wrong, n01_second_wrong, n_total]
        self._pair_joint = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])

    def _pair_phi(self, s1, s2):
        """Sample-shrunk Pearson/Phi correlation of binary error events (e_i, e_j)."""
        pair = (s1, s2) if s1 < s2 else (s2, s1)
        row = self._pair_joint.get(pair)
        if not row or row[3] < 4.0:
            return 0.0
        n11, n10, n01, total = row
        if s2 < s1:
            n10, n01 = n01, n10
        p1 = (n11 + n10) / total
        p2 = (n11 + n01) / total
        denom_sq = p1 * (1.0 - p1) * p2 * (1.0 - p2)
        if denom_sq <= 1e-9:
            # Degenerate zero-variance identical error behavior across >=4 observations.
            return (total / (total + 6.0)) if (n11 / total) > 0.5 and abs(p1 - p2) < 1e-6 else 0.0
        phi = ((n11 / total) - p1 * p2) / math.sqrt(denom_sq)
        shrink = total / (total + 6.0)
        return max(0.0, phi) * shrink

    def _collusion_weight(self, source_id, active_sources):
        """Downweight sources whose error correlation significantly exceeds independence."""
        excess_corr = 0.0
        for other in active_sources:
            if other == source_id:
                continue
            phi = self._pair_phi(source_id, other)
            if phi > 0.25:
                excess_corr += (phi - 0.25) / 0.25
        return 1.0 / (1.0 + excess_corr)

    def posterior(self, prop_id):
        """Compute collusion-adjusted Bayesian posterior P(prop_id = True)."""
        if not isinstance(prop_id, str) or not prop_id.strip():
            raise ValueError("prop_id must be non-empty")
        log_odds = math.log(self.prior_prob / (1.0 - self.prior_prob))
        log_odds += self._obs_log_odds.get(prop_id, 0.0)
        claims = self._claims.get(prop_id, {})
        active = list(claims.keys())
        for source_id, claimed in claims.items():
            theta = self.source_reliability(source_id)
            llr = math.log(theta / (1.0 - theta))
            w = self._collusion_weight(source_id, active)
            log_odds += w * (llr if claimed else -llr)
        log_odds = min(20.0, max(-20.0, log_odds))
        return 1.0 / (1.0 + math.exp(-log_odds))

    def verify_against_reality(self, prop_id, true_bool):
        """Score prequentially, detect regime change-points, and update error-correlation table."""
        if not isinstance(prop_id, str) or not prop_id.strip():
            raise ValueError("prop_id must be non-empty")
        if not isinstance(true_bool, bool):
            raise ValueError("true_bool must be bool")

        pred = self.posterior(prop_id)
        if prop_id not in self._verified:
            self._preq_predictions.append((pred, true_bool))
            self._verified[prop_id] = true_bool
            claims = self._claims.get(prop_id, {})

            sids = sorted(claims.keys())
            for i in range(len(sids)):
                for j in range(i + 1, len(sids)):
                    s1, s2 = sids[i], sids[j]
                    e1 = claims[s1] != true_bool
                    e2 = claims[s2] != true_bool
                    row = self._pair_joint[(s1, s2)]
                    if e1 and e2:
                        row[0] += 1.0
                    elif e1 and not e2:
                        row[1] += 1.0
                    elif not e1 and e2:
                        row[2] += 1.0
                    row[3] += 1.0

            for source_id, claimed in claims.items():
                src = self._ensure_source(source_id)
                theta_before = self.source_reliability(source_id)
                match = claimed == true_bool
                p_obs = theta_before if match else (1.0 - theta_before)
                surprise = -math.log(max(1e-6, p_obs))

                if surprise > self.surprise_threshold:
                    self._surprise_streaks[source_id] += 1
                else:
                    self._surprise_streaks[source_id] = 0

                if self._surprise_streaks[source_id] >= self.reset_streak:
                    src["alpha"] = self.trust_alpha + (1.0 if match else 0.0)
                    src["beta"] = self.trust_beta + (0.0 if match else 1.0)
                    self._surprise_streaks[source_id] = 0
                else:
                    src["alpha"] = (
                        self.trust_alpha + self.gamma * (src["alpha"] - self.trust_alpha) + (1.0 if match else 0.0)
                    )
                    src["beta"] = (
                        self.trust_beta + self.gamma * (src["beta"] - self.trust_beta) + (0.0 if match else 1.0)
                    )

                if match:
                    src["claims_verified"] += 1
                else:
                    src["claims_falsified"] += 1

        return {
            "prop_id": prop_id,
            "predicted_prob": pred,
            "actual": true_bool,
            "brier": (pred - float(true_bool)) ** 2,
        }

    def export_state(self):
        """Export sources plus non-stationary streak and pairwise dependence tables."""
        base = super().export_state()
        base["surprise_streaks"] = dict(self._surprise_streaks)
        base["pair_joint"] = {f"{s1}|{s2}": list(vals) for (s1, s2), vals in self._pair_joint.items()}
        return base

    def load_state(self, state):
        """Restore sources, surprise streaks, and pairwise dependence tables."""
        super().load_state(state)
        self._surprise_streaks = defaultdict(int)
        for sid, val in state.get("surprise_streaks", {}).items():
            self._surprise_streaks[sid] = int(val)
        self._pair_joint = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
        for key, vals in state.get("pair_joint", {}).items():
            if "|" in key and len(vals) == 4:
                s1, s2 = key.split("|", 1)
                self._pair_joint[(s1, s2)] = [float(x) for x in vals]


class BOCPDTrustEngine(AdaptiveTrustEngine):
    """Exact Adams-MacKay Beta-Bernoulli run-length BOCPD + Phi collusion de-weighting."""

    def __init__(
        self,
        prior_prob=0.5,
        trust_alpha=1.0,
        trust_beta=1.0,
        hazard=0.06,
        max_run_length=48,
    ):
        super().__init__(prior_prob=prior_prob, trust_alpha=trust_alpha, trust_beta=trust_beta)
        if not (0.0 < hazard < 1.0) or max_run_length < 4:
            raise ValueError("invalid BOCPDTrustEngine hyperparameters")
        self.hazard = float(hazard)
        self.max_run_length = int(max_run_length)
        # Per source: list of (prob_mass, alpha, beta) representing run-length posterior.
        self._runs = {}

    def _ensure_runs(self, source_id):
        self._ensure_source(source_id)
        if source_id not in self._runs:
            self._runs[source_id] = [(1.0, self.trust_alpha, self.trust_beta)]
        return self._runs[source_id]

    def source_reliability(self, source_id):
        """Return exact mixture expectation E_r[theta | x_{1:t}] clipped to [0.02, 0.98]."""
        runs = self._ensure_runs(source_id)
        mean = sum(w * (a / (a + b)) for w, a, b in runs)
        return min(0.98, max(0.02, mean))

    def verify_against_reality(self, prop_id, true_bool):
        """Score prequentially, update BOCPD run-length posterior, and update pair Phi matrix."""
        if not isinstance(prop_id, str) or not prop_id.strip():
            raise ValueError("prop_id must be non-empty")
        if not isinstance(true_bool, bool):
            raise ValueError("true_bool must be bool")

        pred = self.posterior(prop_id)
        if prop_id not in self._verified:
            self._preq_predictions.append((pred, true_bool))
            self._verified[prop_id] = true_bool
            claims = self._claims.get(prop_id, {})

            sids = sorted(claims.keys())
            for i in range(len(sids)):
                for j in range(i + 1, len(sids)):
                    s1, s2 = sids[i], sids[j]
                    e1 = claims[s1] != true_bool
                    e2 = claims[s2] != true_bool
                    row = self._pair_joint[(s1, s2)]
                    if e1 and e2:
                        row[0] += 1.0
                    elif e1 and not e2:
                        row[1] += 1.0
                    elif not e1 and e2:
                        row[2] += 1.0
                    row[3] += 1.0

            for source_id, claimed in claims.items():
                src = self._ensure_source(source_id)
                runs = self._ensure_runs(source_id)
                match = claimed == true_bool

                prior_theta = self.trust_alpha / (self.trust_alpha + self.trust_beta)
                prior_p_obs = prior_theta if match else (1.0 - prior_theta)
                next_runs = []
                total_w = 0.0
                for w, a, b in runs:
                    total_w += w
                    theta_r = a / (a + b)
                    p_obs = theta_r if match else (1.0 - theta_r)
                    na = a + (1.0 if match else 0.0)
                    nb = b + (0.0 if match else 1.0)
                    next_runs.append((w * p_obs * (1.0 - self.hazard), na, nb))

                # Exact Adams-MacKay change-point message uses the fresh prior likelihood, not old run likelihood.
                cp_mass = total_w * self.hazard * prior_p_obs

                # New run-length 0 hypothesis seeded at conjugate Beta prior updated by current obs.
                r0_a = self.trust_alpha + (1.0 if match else 0.0)
                r0_b = self.trust_beta + (0.0 if match else 1.0)
                combined = [(cp_mass, r0_a, r0_b)] + next_runs

                # Cap run-length support cleanly by merging tail mass into oldest slot.
                if len(combined) > self.max_run_length:
                    head = combined[: self.max_run_length - 1]
                    tail = combined[self.max_run_length - 1 :]
                    tw = sum(x[0] for x in tail)
                    if tw > 0.0:
                        ta = sum(x[0] * x[1] for x in tail) / tw
                        tb = sum(x[0] * x[2] for x in tail) / tw
                        head.append((tw, ta, tb))
                    combined = head

                norm = sum(x[0] for x in combined) or 1.0
                normalized = [(w / norm, a, b) for w, a, b in combined if w / norm > 1e-6]
                if not normalized:
                    normalized = [(1.0, r0_a, r0_b)]
                self._runs[source_id] = normalized

                # Sync aggregate expected alpha/beta snapshot on self._sources for compatibility.
                src["alpha"] = sum(w * a for w, a, _ in normalized)
                src["beta"] = sum(w * b for w, _, b in normalized)
                if match:
                    src["claims_verified"] += 1
                else:
                    src["claims_falsified"] += 1

        return {
            "prop_id": prop_id,
            "predicted_prob": pred,
            "actual": true_bool,
            "brier": (pred - float(true_bool)) ** 2,
        }

    def export_state(self):
        base = super().export_state()
        base["runs"] = {sid: [list(entry) for entry in rlist] for sid, rlist in self._runs.items()}
        return base

    def load_state(self, state):
        super().load_state(state)
        self._runs = {}
        for sid, rlist in state.get("runs", {}).items():
            self._runs[sid] = [(float(w), float(a), float(b)) for w, a, b in rlist]
