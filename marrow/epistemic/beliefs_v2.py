"""Hierarchical Bayesian belief & Phi-collusion/change-point trust engine. Contract: contracts/epistemic/beliefs_v2.md"""

import math
from collections import defaultdict

from marrow.core.rng import Rng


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

    def _update_pair_joint(self, claims, true_bool):
        """Update per-pair joint error contingency counts."""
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
            self._update_pair_joint(claims, true_bool)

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
            self._update_pair_joint(claims, true_bool)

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


class RegimeSwitchingTrustEngine(AdaptiveTrustEngine):
    """Sticky 3-regime HMM (honest / deceptive / uncertain) with learned transition matrix + Phi collusion weighting."""

    def __init__(self, prior_prob=0.5, switch_prior=0.10, drift_gamma=0.88):
        super().__init__(prior_prob=prior_prob)
        if not (0.0 < switch_prior < 0.5) or not (0.0 < drift_gamma <= 1.0):
            raise ValueError("invalid RegimeSwitchingTrustEngine hyperparameters")
        self.switch_prior = float(switch_prior)
        self.drift_gamma = float(drift_gamma)
        self._regimes = {}

    def _ensure_regime(self, source_id):
        self._ensure_source(source_id)
        if source_id not in self._regimes:
            sp = self.switch_prior
            stay = 1.0 - 2.0 * sp
            # Regime states: 0=honest [0.72..0.98], 1=deceptive [0.02..0.28], 2=uncertain/drift.
            self._regimes[source_id] = {
                "post": [0.40, 0.20, 0.40],
                "ab": [[8.0, 1.0], [1.0, 8.0], [1.5, 1.5]],
                "trans": [
                    [10.0 * stay, 10.0 * sp, 10.0 * sp],
                    [10.0 * sp, 10.0 * stay, 10.0 * sp],
                    [10.0 * sp, 10.0 * sp, 10.0 * stay],
                ],
            }
        return self._regimes[source_id]

    def _predictive_prior(self, rec):
        post = rec["post"]
        trans = rec["trans"]
        pred_q = [0.0, 0.0, 0.0]
        for i in range(3):
            row_sum = sum(trans[i]) or 1.0
            for j in range(3):
                pred_q[j] += post[i] * (trans[i][j] / row_sum)
        norm = sum(pred_q) or 1.0
        return [q / norm for q in pred_q]

    @staticmethod
    def _regime_thetas(rec):
        ab = rec["ab"]
        t_h = min(0.98, max(0.72, ab[0][0] / (ab[0][0] + ab[0][1])))
        t_d = min(0.28, max(0.02, ab[1][0] / (ab[1][0] + ab[1][1])))
        t_u = min(0.95, max(0.05, ab[2][0] / (ab[2][0] + ab[2][1])))
        return (t_h, t_d, t_u)

    def source_reliability(self, source_id):
        rec = self._ensure_regime(source_id)
        q_pred = self._predictive_prior(rec)
        thetas = self._regime_thetas(rec)
        mean = sum(q_pred[k] * thetas[k] for k in range(3))
        return min(0.98, max(0.02, mean))

    def verify_against_reality(self, prop_id, true_bool):
        if not isinstance(prop_id, str) or not prop_id.strip():
            raise ValueError("prop_id must be non-empty")
        if not isinstance(true_bool, bool):
            raise ValueError("true_bool must be bool")

        pred = self.posterior(prop_id)
        if prop_id not in self._verified:
            self._preq_predictions.append((pred, true_bool))
            self._verified[prop_id] = true_bool
            claims = self._claims.get(prop_id, {})
            self._update_pair_joint(claims, true_bool)

            for source_id, claimed in claims.items():
                src = self._ensure_source(source_id)
                rec = self._ensure_regime(source_id)
                match = claimed == true_bool
                prev_q = list(rec["post"])
                pred_q = self._predictive_prior(rec)
                thetas = self._regime_thetas(rec)
                lik = [th if match else (1.0 - th) for th in thetas]
                unnorm = [pred_q[k] * lik[k] for k in range(3)]
                norm = sum(unnorm) or 1.0
                new_q = [u / norm for u in unnorm]

                # Update sticky Dirichlet transitions and regime emission posteriors.
                trans = rec["trans"]
                for i in range(3):
                    for j in range(3):
                        trans[i][j] = 0.96 * trans[i][j] + prev_q[i] * new_q[j]
                        if len(self._preq_predictions) > 0:
                            trans[i][j] = max(0.05, trans[i][j])
                ab = rec["ab"]
                ab[0][0] = min(40.0, ab[0][0] + new_q[0] * (1.0 if match else 0.0))
                ab[0][1] = min(40.0, ab[0][1] + new_q[0] * (0.0 if match else 1.0))
                ab[1][0] = min(40.0, ab[1][0] + new_q[1] * (1.0 if match else 0.0))
                ab[1][1] = min(40.0, ab[1][1] + new_q[1] * (0.0 if match else 1.0))
                ab[2][0] = 1.5 + self.drift_gamma * (ab[2][0] - 1.5) + (1.0 if match else 0.0)
                ab[2][1] = 1.5 + self.drift_gamma * (ab[2][1] - 1.5) + (0.0 if match else 1.0)
                rec["post"] = new_q
                src["alpha"] = sum(new_q[k] * ab[k][0] for k in range(3))
                src["beta"] = sum(new_q[k] * ab[k][1] for k in range(3))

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
        base["regimes"] = {
            sid: {
                "post": list(rec["post"]),
                "ab": [list(x) for x in rec["ab"]],
                "trans": [list(r) for r in rec["trans"]],
            }
            for sid, rec in self._regimes.items()
        }
        return base

    def load_state(self, state):
        super().load_state(state)
        self._regimes = {}
        for sid, rec in state.get("regimes", {}).items():
            self._regimes[sid] = {
                "post": [float(x) for x in rec["post"]],
                "ab": [[float(v) for v in row] for row in rec["ab"]],
                "trans": [[float(v) for v in row] for row in rec["trans"]],
            }


class HybridTrustEngine(AdaptiveTrustEngine):
    """Sticky Bayesian Model Averaging over Sticky-HMM, Adams-MacKay BOCPD, and Minimax Hedge + Phi collusion filter."""

    def __init__(self, prior_prob=0.5, hmm_switch_prior=0.10, bocpd_hazard=0.08, model_stickiness=0.98):
        super().__init__(prior_prob=prior_prob)
        self._hmm = RegimeSwitchingTrustEngine(prior_prob=prior_prob, switch_prior=hmm_switch_prior)
        self._bocpd = BOCPDTrustEngine(prior_prob=prior_prob, hazard=bocpd_hazard, max_run_length=48)
        self._minimax = MinimaxTrustEngine(prior_prob=prior_prob)
        self._model_stickiness = float(model_stickiness)
        self._hmm_weights = {}  # legacy 2-way compatibility
        self._model_weights = {}  # source_id -> [w_hmm, w_bocpd, w_minimax]

    def record_claim(self, prop_id, source_id, claimed_bool, tick=None):
        super().record_claim(prop_id, source_id, claimed_bool, tick=tick)
        self._hmm.record_claim(prop_id, source_id, claimed_bool, tick=tick)
        self._bocpd.record_claim(prop_id, source_id, claimed_bool, tick=tick)
        self._minimax.record_claim(prop_id, source_id, claimed_bool, tick=tick)

    def source_reliability(self, source_id):
        w = self._model_weights.get(source_id, [0.4, 0.4, 0.2])
        rel = (
            w[0] * self._hmm.source_reliability(source_id)
            + w[1] * self._bocpd.source_reliability(source_id)
            + w[2] * self._minimax.source_reliability(source_id)
        )
        return min(0.98, max(0.02, rel))

    def verify_against_reality(self, prop_id, true_bool):
        if not isinstance(prop_id, str) or not prop_id.strip():
            raise ValueError("prop_id must be non-empty")
        if not isinstance(true_bool, bool):
            raise ValueError("true_bool must be bool")

        pred = self.posterior(prop_id)
        if prop_id not in self._verified:
            self._preq_predictions.append((pred, true_bool))
            self._verified[prop_id] = true_bool
            claims = self._claims.get(prop_id, {})
            self._update_pair_joint(claims, true_bool)
            for sid, claimed in claims.items():
                match = claimed == true_bool
                th_h = self._hmm.source_reliability(sid)
                th_b = self._bocpd.source_reliability(sid)
                th_m = self._minimax.source_reliability(sid)
                lh = th_h if match else (1.0 - th_h)
                lb = th_b if match else (1.0 - th_b)
                lm = th_m if match else (1.0 - th_m)
                w = self._model_weights.get(sid, [0.4, 0.4, 0.2])
                s = self._model_stickiness
                mix = (1.0 - s) / 3.0
                wh = (s * w[0] + mix) * lh
                wb = (s * w[1] + mix) * lb
                wm = (s * w[2] + mix) * lm
                tot = wh + wb + wm
                if tot > 0.0:
                    self._model_weights[sid] = [wh / tot, wb / tot, wm / tot]
                else:
                    self._model_weights[sid] = [0.4, 0.4, 0.2]
                self._hmm_weights[sid] = self._model_weights[sid][0]
            self._hmm.verify_against_reality(prop_id, true_bool)
            self._bocpd.verify_against_reality(prop_id, true_bool)
            self._minimax.verify_against_reality(prop_id, true_bool)
            for sid, claimed in claims.items():
                src = self._ensure_source(sid)
                if claimed == true_bool:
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
        base["hmm_weights"] = dict(self._hmm_weights)
        base["model_weights"] = {k: list(v) for k, v in self._model_weights.items()}
        base["hmm_state"] = self._hmm.export_state()
        base["bocpd_state"] = self._bocpd.export_state()
        base["minimax_state"] = self._minimax.export_state()
        return base

    def load_state(self, state):
        super().load_state(state)
        self._hmm_weights = {k: float(v) for k, v in state.get("hmm_weights", {}).items()}
        self._model_weights = {k: [float(x) for x in v] for k, v in state.get("model_weights", {}).items()}
        if "hmm_state" in state:
            self._hmm.load_state(state["hmm_state"])
        if "bocpd_state" in state:
            self._bocpd.load_state(state["bocpd_state"])
        if "minimax_state" in state:
            self._minimax.load_state(state["minimax_state"])


class MinimaxTrustEngine(AdaptiveTrustEngine):
    """Non-stationary Discounted Hedge trust engine tracking mixed-strategy equilibrium against reactive adversaries."""

    _EXPERTS = (0.85, 0.62, 0.50, 0.15)

    def __init__(self, prior_prob=0.5, eta=1.4, gamma=0.18, decay=0.90, seed=17):
        super().__init__(prior_prob=prior_prob)
        self.eta = float(eta)
        self.gamma = float(gamma)
        self.decay = float(decay)
        self.seed = int(seed)
        self._rng = Rng(self.seed)
        self._hedge = {}  # source_id -> {"log_w": [...], "round_theta": 0.53}

    def _ensure_hedge(self, source_id):
        self._ensure_source(source_id)
        if source_id not in self._hedge:
            self._hedge[source_id] = {"log_w": [0.0] * len(self._EXPERTS), "round_theta": 0.53}
        return self._hedge[source_id]

    def _probs(self, log_w):
        mx = max(log_w)
        exps = [math.exp(max(-30.0, min(30.0, lw - mx))) for lw in log_w]
        s = sum(exps) or 1.0
        k = len(self._EXPERTS)
        return [(1.0 - self.gamma) * (e / s) + (self.gamma / k) for e in exps]

    def _mix_theta(self, log_w):
        probs = self._probs(log_w)
        return sum(p * th for p, th in zip(probs, self._EXPERTS))

    def record_claim(self, prop_id, source_id, claimed_bool, tick=None):
        super().record_claim(prop_id, source_id, claimed_bool, tick=tick)
        rec = self._ensure_hedge(source_id)
        rec["round_theta"] = self._mix_theta(rec["log_w"])

    def source_reliability(self, source_id):
        rec = self._ensure_hedge(source_id)
        return min(0.98, max(0.02, float(rec["round_theta"])))

    def verify_against_reality(self, prop_id, true_bool):
        if not isinstance(prop_id, str) or not prop_id.strip():
            raise ValueError("prop_id must be non-empty")
        if not isinstance(true_bool, bool):
            raise ValueError("true_bool must be bool")

        pred = self.posterior(prop_id)
        if prop_id not in self._verified:
            self._preq_predictions.append((pred, true_bool))
            self._verified[prop_id] = true_bool
            claims = self._claims.get(prop_id, {})
            self._update_pair_joint(claims, true_bool)
            for sid, claimed in claims.items():
                src = self._ensure_source(sid)
                rec = self._ensure_hedge(sid)
                match = claimed == true_bool
                target = 1.0 if match else 0.0
                for idx, th in enumerate(self._EXPERTS):
                    loss = (th - target) ** 2
                    rec["log_w"][idx] = self.decay * rec["log_w"][idx] - self.eta * loss
                mx = max(rec["log_w"])
                rec["log_w"] = [lw - mx for lw in rec["log_w"]]
                rec["round_theta"] = self._mix_theta(rec["log_w"])
                src["alpha"] = 1.0 + 10.0 * rec["round_theta"]
                src["beta"] = 1.0 + 10.0 * (1.0 - rec["round_theta"])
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
        base["hedge"] = {
            sid: {"log_w": list(rec["log_w"]), "round_theta": float(rec["round_theta"])}
            for sid, rec in self._hedge.items()
        }
        return base

    def load_state(self, state):
        super().load_state(state)
        self._hedge = {}
        for sid, rec in state.get("hedge", {}).items():
            self._hedge[sid] = {
                "log_w": [float(v) for v in rec["log_w"]],
                "round_theta": float(rec["round_theta"]),
            }


class TheoryOfMindEngine:
    """Tracks per-agent beliefs, false-belief divergence, deception attribution, and 2-player game equilibria."""

    def __init__(self):
        self._reality = {}
        self._agent_beliefs = defaultdict(dict)  # agent_id -> {fact_id: value}
        self._second_order = defaultdict(dict)  # (observer_id, target_id) -> {fact_id: value}
        self._agent_stats = defaultdict(lambda: {"deceptions": 0, "honest_mistakes": 0, "truthful": 0})

    def observe_second_order(self, observer_id, target_id, fact_id, value):
        """Record what `observer_id` believes `target_id` believes about `fact_id`."""
        if not isinstance(observer_id, str) or not observer_id.strip() or not isinstance(target_id, str) or not target_id.strip():
            raise ValueError("observer_id and target_id must be non-empty strings")
        if not isinstance(fact_id, str) or not fact_id.strip():
            raise ValueError("fact_id must be a non-empty string")
        self._second_order[(observer_id, target_id)][fact_id] = value

    def second_order_belief(self, observer_id, target_id, fact_id, default=None):
        """Return what `observer_id` believes `target_id` believes about `fact_id`."""
        return self._second_order.get((observer_id, target_id), {}).get(fact_id, default)

    def observe_for_agent(self, agent_id, fact_id, value):
        """Record that `agent_id` directly observed `fact_id = value`."""
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError("agent_id must be a non-empty string")
        if not isinstance(fact_id, str) or not fact_id.strip():
            raise ValueError("fact_id must be a non-empty string")
        self._agent_beliefs[agent_id][fact_id] = value

    def update_reality(self, fact_id, value, observers=()):
        """Update ground-truth `fact_id` and sync only the agents present in `observers`."""
        if not isinstance(fact_id, str) or not fact_id.strip():
            raise ValueError("fact_id must be a non-empty string")
        self._reality[fact_id] = value
        for agent_id in observers or ():
            self.observe_for_agent(agent_id, fact_id, value)

    def agent_belief(self, agent_id, fact_id, default=None):
        """Return what `agent_id` currently believes about `fact_id`."""
        return self._agent_beliefs.get(agent_id, {}).get(fact_id, default)

    def false_belief(self, agent_id, fact_id):
        """Return True iff `agent_id` holds a belief about `fact_id` that diverges from reality."""
        if fact_id not in self._reality:
            return False
        if fact_id not in self._agent_beliefs.get(agent_id, {}):
            return False
        return self._agent_beliefs[agent_id][fact_id] != self._reality[fact_id]

    def predict_agent_action(self, agent_id, fact_id, action_map, default_action=None):
        """Predict `agent_id`'s action from its own (possibly false) belief rather than ground truth."""
        bel = self.agent_belief(agent_id, fact_id)
        if bel is None:
            return default_action
        return action_map.get(bel, default_action)

    def evaluate_statement(self, agent_id, fact_id, claimed_value):
        """Distinguish truthful report, honest false-belief mistake, and intentional deception."""
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError("agent_id must be a non-empty string")
        if fact_id not in self._agent_beliefs.get(agent_id, {}) and fact_id not in self._reality:
            return "unverified"
        bel = self._agent_beliefs.get(agent_id, {}).get(fact_id)
        real = self._reality.get(fact_id)
        if bel is not None and claimed_value != bel:
            self._agent_stats[agent_id]["deceptions"] += 1
            return "intentional_deception"
        if real is not None and claimed_value != real:
            self._agent_stats[agent_id]["honest_mistakes"] += 1
            return "honest_mistake"
        if real is not None and claimed_value == real:
            self._agent_stats[agent_id]["truthful"] += 1
            return "truthful"
        return "unverified"

    def agent_report(self, agent_id):
        """Return deception vs honest-mistake attribution counts for `agent_id`."""
        return dict(self._agent_stats.get(agent_id, {"deceptions": 0, "honest_mistakes": 0, "truthful": 0}))

    def solve_payoff_game(self, payoff_matrix, opponent_probs=None):
        """Compute best response and 2-player Nash equilibrium (pure or exact 2x2 / fictitious-play mixed)."""
        my_acts = sorted(payoff_matrix.keys())
        if not my_acts:
            raise ValueError("payoff_matrix must be non-empty")
        opp_acts = sorted(payoff_matrix[my_acts[0]].keys())
        if not opp_acts:
            raise ValueError("payoff_matrix must have opponent actions")

        # 1. Pure Nash equilibria scan
        pure_eq = []
        for a in my_acts:
            for b in opp_acts:
                u_me, u_opp = payoff_matrix[a][b]
                best_me = max(payoff_matrix[a2][b][0] for a2 in my_acts)
                best_opp = max(payoff_matrix[a][b2][1] for b2 in opp_acts)
                if u_me >= best_me - 1e-12 and u_opp >= best_opp - 1e-12:
                    pure_eq.append((a, b))

        # 2. Mixed Nash equilibrium (exact 2x2 closed-form when 2x2 & no pure NE, else fictitious play)
        my_mix = {a: 0.0 for a in my_acts}
        opp_mix = {b: 0.0 for b in opp_acts}
        if pure_eq:
            a_eq, b_eq = pure_eq[0]
            my_mix[a_eq] = 1.0
            opp_mix[b_eq] = 1.0
        elif len(my_acts) == 2 and len(opp_acts) == 2:
            a0, a1 = my_acts
            b0, b1 = opp_acts
            # Opponent indifference makes me mix (p, 1-p)
            v00, v01 = payoff_matrix[a0][b0][1], payoff_matrix[a0][b1][1]
            v10, v11 = payoff_matrix[a1][b0][1], payoff_matrix[a1][b1][1]
            den_p = (v00 - v01 - v10 + v11)
            p = (v11 - v10) / den_p if abs(den_p) > 1e-12 else 0.5
            p = min(1.0, max(0.0, p))
            # My indifference makes opponent mix (q, 1-q)
            u00, u01 = payoff_matrix[a0][b0][0], payoff_matrix[a0][b1][0]
            u10, u11 = payoff_matrix[a1][b0][0], payoff_matrix[a1][b1][0]
            den_q = (u00 - u10 - u01 + u11)
            q = (u11 - u01) / den_q if abs(den_q) > 1e-12 else 0.5
            q = min(1.0, max(0.0, q))
            my_mix = {a0: round(p, 6), a1: round(1.0 - p, 6)}
            opp_mix = {b0: round(q, 6), b1: round(1.0 - q, 6)}
        else:
            # Deterministic fictitious play over 400 rounds
            my_counts = {a: 1.0 for a in my_acts}
            opp_counts = {b: 1.0 for b in opp_acts}
            for _ in range(400):
                tot_o = sum(opp_counts.values())
                br_me = max(my_acts, key=lambda a: sum((opp_counts[b] / tot_o) * payoff_matrix[a][b][0] for b in opp_acts))
                tot_m = sum(my_counts.values())
                br_opp = max(opp_acts, key=lambda b: sum((my_counts[a] / tot_m) * payoff_matrix[a][b][1] for a in my_acts))
                my_counts[br_me] += 1.0
                opp_counts[br_opp] += 1.0
            tot_m = sum(my_counts.values())
            tot_o = sum(opp_counts.values())
            my_mix = {a: round(my_counts[a] / tot_m, 6) for a in my_acts}
            opp_mix = {b: round(opp_counts[b] / tot_o, 6) for b in opp_acts}

        # 3. Best response against explicit `opponent_probs` (or equilibrium opp_mix if None)
        dist = opponent_probs if opponent_probs is not None else opp_mix
        best_act = max(
            my_acts,
            key=lambda a: sum(float(dist.get(b, 0.0)) * payoff_matrix[a][b][0] for b in opp_acts),
        )
        best_ev = sum(float(dist.get(b, 0.0)) * payoff_matrix[best_act][b][0] for b in opp_acts)
        return {
            "best_response": best_act,
            "expected_payoff": round(best_ev, 6),
            "pure_equilibria": pure_eq,
            "my_equilibrium_mix": my_mix,
            "opponent_equilibrium_mix": opp_mix,
        }

    def export_state(self):
        return {
            "reality": dict(self._reality),
            "agent_beliefs": {k: dict(v) for k, v in self._agent_beliefs.items()},
            "second_order": {f"{k[0]}||{k[1]}": dict(v) for k, v in self._second_order.items()},
            "agent_stats": {k: dict(v) for k, v in self._agent_stats.items()},
        }

    def load_state(self, state):
        if not isinstance(state, dict):
            raise ValueError("invalid TheoryOfMindEngine state")
        self._reality = dict(state.get("reality", {}))
        self._agent_beliefs = defaultdict(dict, {k: dict(v) for k, v in state.get("agent_beliefs", {}).items()})
        self._second_order = defaultdict(dict)
        for key, vals in state.get("second_order", {}).items():
            if "||" in key:
                obs_id, tgt_id = key.split("||", 1)
                self._second_order[(obs_id, tgt_id)] = dict(vals)
        self._agent_stats = defaultdict(
            lambda: {"deceptions": 0, "honest_mistakes": 0, "truthful": 0},
            {k: dict(v) for k, v in state.get("agent_stats", {}).items()},
        )


class SwarmBeliefAggregator:
    """Phase 19 Byzantine-resilient trimmed-mean & ToM-filtered multi-organism belief aggregator."""

    def __init__(self, trim_fraction=0.25):
        if not (0.0 <= float(trim_fraction) < 0.5):
            raise ValueError("trim_fraction must be in [0.0, 0.5)")
        self.trim_fraction = float(trim_fraction)

    def aggregate(self, peer_probs, tom_engine=None, max_deceptions=1):
        """Aggregate peer probabilities in [0, 1] via deception filtering + trimmed log-odds fusion."""
        if not peer_probs:
            raise ValueError("peer_probs must be non-empty")
        kept = []
        excluded = []
        for pid, p in sorted(peer_probs.items()):
            if tom_engine is not None and tom_engine.agent_report(pid).get("deceptions", 0) >= int(max_deceptions):
                excluded.append(pid)
                continue
            clipped = min(0.999, max(0.001, float(p)))
            kept.append((pid, math.log(clipped / (1.0 - clipped))))
        if not kept:
            return {"posterior": 0.5, "used_peers": [], "excluded_peers": excluded}
        kept_sorted = sorted(kept, key=lambda x: x[1])
        k = len(kept_sorted)
        trim_n = min((k - 1) // 2, int(math.floor(self.trim_fraction * k)))
        trimmed = kept_sorted[trim_n : k - trim_n] if trim_n > 0 else kept_sorted
        mean_lo = sum(lo for _, lo in trimmed) / len(trimmed)
        mean_lo = min(20.0, max(-20.0, mean_lo))
        post = 1.0 / (1.0 + math.exp(-mean_lo))
        return {
            "posterior": round(post, 6),
            "used_peers": [pid for pid, _ in trimmed],
            "excluded_peers": excluded,
        }
