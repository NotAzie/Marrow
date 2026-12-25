"""Unified Factored Structural Transition, Continuous Dynamics, HMM Belief, and Causal World Model. Contract: contracts/epistemic/unified_world.md"""

import heapq
import math
from collections import defaultdict, deque

from marrow.core.rng import Rng
from marrow.epistemic.abstraction import MDLAbstractor
from marrow.epistemic.causal import CausalModel
from marrow.epistemic.hypotheses import HypothesisEngine, _obs_domain_tag, extract_action_schema, extract_factored_features


_HAZARD_OUTCOMES = ("destroyed", "terminal_failure", "fatal", "hazard", "ruptured")


def _parse_float(val):
    """Return finite float for numeric scalars, ignoring booleans and non-numeric strings."""
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, str):
        s = val.strip()
        if not s or s in ("True", "False", "true", "false"):
            return None
        try:
            f = float(s)
        except ValueError:
            return None
    else:
        try:
            f = float(val)
        except (TypeError, ValueError):
            return None
    return f if math.isfinite(f) else None


def _extract_numeric_map(features):
    out = {}
    for k, v in (features or {}).items():
        if k == "action.arg":
            continue
        fv = _parse_float(v)
        if fv is not None:
            out[str(k)] = fv
    return out


class _ContinuousDynamicsEnsemble:
    """Pure-stdlib bootstrap Ridge-RLS ensemble separating epistemic vs aleatoric uncertainty."""

    def __init__(self, n_heads=5, ridge=0.25, max_dims=20, seed=17):
        self.n_heads = max(2, int(n_heads))
        self.ridge = float(ridge)
        self.max_dims = int(max_dims)
        self.rng = Rng(seed)
        self._verbs = {}

    def _ensure_verb(self, verb, new_keys):
        rec = self._verbs.get(verb)
        if rec is None:
            keys = sorted(new_keys)[: self.max_dims]
            d = len(keys)
            dim_in = d + 1
            inv_lam = 1.0 / self.ridge
            heads = []
            for _ in range(self.n_heads):
                P = [[inv_lam if i == j else 0.0 for j in range(dim_in)] for i in range(dim_in)]
                W = [[0.0] * dim_in for _ in range(d)]
                heads.append({"P": P, "W": W})
            rec = {
                "keys": keys,
                "heads": heads,
                "ale_var": [1e-4] * d,
                "err_ema": [1e-4] * d,
                "n_obs": 0,
            }
            self._verbs[verb] = rec
            return rec

        existing = set(rec["keys"])
        add = [k for k in sorted(new_keys) if k not in existing]
        if add and len(rec["keys"]) < self.max_dims:
            add = add[: self.max_dims - len(rec["keys"])]
            old_d = len(rec["keys"])
            new_d = old_d + len(add)
            old_in = old_d + 1
            new_in = new_d + 1
            inv_lam = 1.0 / self.ridge
            # Insert new numeric columns cleanly before the trailing bias index.
            for h in rec["heads"]:
                old_P = h["P"]
                new_P = [[0.0] * new_in for _ in range(new_in)]
                for i in range(old_d):
                    for j in range(old_d):
                        new_P[i][j] = old_P[i][j]
                    new_P[i][new_in - 1] = old_P[i][old_in - 1]
                    new_P[new_in - 1][i] = old_P[old_in - 1][i]
                new_P[new_in - 1][new_in - 1] = old_P[old_in - 1][old_in - 1]
                for i in range(old_d, new_d):
                    new_P[i][i] = inv_lam
                h["P"] = new_P
                new_W = []
                for row in h["W"]:
                    new_W.append(row[:old_d] + [0.0] * len(add) + [row[-1]])
                for _ in add:
                    new_W.append([0.0] * new_in)
                h["W"] = new_W
            rec["keys"].extend(add)
            rec["ale_var"].extend([1e-4] * len(add))
            rec["err_ema"].extend([1e-4] * len(add))
        return rec

    def _phi(self, num_map, keys):
        return [num_map.get(k, 0.0) for k in keys] + [1.0]

    def _poisson_one(self):
        # Exact Knuth Poisson(1) draw using seeded Rng, capped at 3 for stability.
        thresh = math.exp(-1.0)
        k = 0
        p = 1.0
        while k < 3:
            k += 1
            p *= self.rng.float()
            if p <= thresh:
                break
        return k - 1

    def observe(self, verb, pre_feats, post_feats):
        pre_num = _extract_numeric_map(pre_feats)
        post_num = _extract_numeric_map(post_feats)
        shared = sorted(k for k in pre_num if k in post_num)
        if not shared:
            return None
        rec = self._ensure_verb(verb, shared)
        keys = rec["keys"]
        d = len(keys)
        if d == 0:
            return None
        phi = self._phi(pre_num, keys)
        target = [post_num.get(k, pre_num.get(k, 0.0)) - pre_num.get(k, 0.0) for k in keys]

        # Score prequential prediction BEFORE updating weights.
        pred_before = self.predict(verb, pre_feats)
        if pred_before is not None:
            lr_err = 0.15 if rec["n_obs"] >= 6 else 0.35
            for idx, k in enumerate(keys):
                if k not in pre_num or k not in post_num:
                    continue
                mu_next = pred_before["mean_next"].get(k, pre_num[k])
                sq_err = (post_num[k] - mu_next) ** 2
                epi_v = pred_before["epistemic_var"].get(k, 0.0)
                rec["err_ema"][idx] = (1.0 - lr_err) * rec["err_ema"][idx] + lr_err * sq_err
                rec["ale_var"][idx] = max(1e-6, rec["err_ema"][idx] - epi_v)

        dim_in = d + 1
        for head in rec["heads"]:
            repeats = self._poisson_one()
            if repeats == 0 and rec["n_obs"] == 0:
                repeats = 1
            P = head["P"]
            W = head["W"]
            for _ in range(repeats):
                P_phi = [sum(P[i][j] * phi[j] for j in range(dim_in)) for i in range(dim_in)]
                denom = 1.0 + sum(phi[i] * P_phi[i] for i in range(dim_in))
                if denom <= 1e-12:
                    continue
                k_gain = [v / denom for v in P_phi]
                for out_i in range(d):
                    pred_i = sum(W[out_i][j] * phi[j] for j in range(dim_in))
                    err_i = target[out_i] - pred_i
                    w_row = W[out_i]
                    for j in range(dim_in):
                        w_row[j] += k_gain[j] * err_i
                for i in range(dim_in):
                    ki = k_gain[i]
                    p_row = P[i]
                    for j in range(dim_in):
                        p_row[j] -= ki * P_phi[j]
        rec["n_obs"] += 1
        return pred_before

    def predict(self, verb, pre_feats):
        rec = self._verbs.get(verb)
        if rec is None or rec["n_obs"] == 0 or not rec["keys"]:
            return None
        pre_num = _extract_numeric_map(pre_feats)
        keys = rec["keys"]
        d = len(keys)
        dim_in = d + 1
        phi = self._phi(pre_num, keys)

        mean_next = {}
        epi_var = {}
        ale_var = {}
        tot_std = {}
        m_count = len(rec["heads"])
        for out_i, k in enumerate(keys):
            if k not in pre_num:
                continue
            head_preds = [
                sum(h["W"][out_i][j] * phi[j] for j in range(dim_in))
                for h in rec["heads"]
            ]
            mu_delta = sum(head_preds) / m_count
            var_heads = sum((p - mu_delta) ** 2 for p in head_preds) / max(1, m_count - 1)
            # Ridge leverage captures epistemic distance in sparsely observed/OOD feature directions.
            P0 = rec["heads"][0]["P"]
            lev = max(0.0, sum(phi[i] * sum(P0[i][j] * phi[j] for j in range(dim_in)) for i in range(dim_in)))
            ale_v = rec["ale_var"][out_i]
            epi_v = max(var_heads, 0.25 * max(ale_v, 1e-4) * lev)
            if rec["n_obs"] < 3:
                epi_v = max(epi_v, 0.5 * (1.0 + lev))
            mean_next[k] = pre_num[k] + mu_delta
            epi_var[k] = epi_v
            ale_var[k] = ale_v
            tot_std[k] = math.sqrt(max(1e-8, epi_v + ale_v))
        if not mean_next:
            return None
        return {
            "mean_next": mean_next,
            "epistemic_var": epi_var,
            "aleatoric_var": ale_var,
            "total_std": tot_std,
            "total_epistemic_std": math.sqrt(sum(epi_var.values()) / max(1, len(epi_var))),
            "total_aleatoric_std": math.sqrt(sum(ale_var.values()) / max(1, len(ale_var))),
            "n_obs": rec["n_obs"],
        }


class _LatentHMMFilter:
    """Online 2-state Bayesian HMM filter for dynamic mid-episode POMDP latent states."""

    def __init__(self, stay_prob=0.98):
        self.default_stay = min(1.0, max(0.5, float(stay_prob)))
        self.stay_prob = self.default_stay
        self.belief = 0.5
        self._last_llr = 0.0
        self._switches_detected = 0

    def reset(self, prior_p=0.5, stay_prob=None):
        self.belief = min(1.0 - 1e-6, max(1e-6, float(prior_p)))
        self.stay_prob = self.default_stay if stay_prob is None else min(1.0, max(0.5, float(stay_prob)))
        self._last_llr = 0.0
        self._switches_detected = 0

    def update(self, llr, stay_prob=None):
        stay = self.stay_prob if stay_prob is None else min(1.0, max(0.5, float(stay_prob)))
        llr = float(llr)
        # Detect sharp mid-episode emission reversal and dynamically relax transition persistence.
        if abs(llr) >= 0.75 and abs(self._last_llr) >= 0.75 and (llr * self._last_llr) < 0.0:
            self._switches_detected += 1
            if stay >= 0.99:
                stay = 0.85
                self.stay_prob = 0.85
        # Symmetric 2-state Markov transition propagation: P(Z_t=1) = (2*stay - 1)*(b - 0.5) + 0.5.
        b_pred = min(1.0 - 1e-6, max(1e-6, 0.5 + (2.0 * stay - 1.0) * (self.belief - 0.5)))
        logit_pred = math.log(b_pred / (1.0 - b_pred))
        post_logit = max(-20.0, min(20.0, logit_pred + llr))
        self.belief = 1.0 / (1.0 + math.exp(-post_logit))
        if abs(llr) >= 0.25:
            self._last_llr = llr
        return self.belief



def _binary_entropy(p):
    p = min(1.0 - 1e-12, max(1e-12, float(p)))
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def _feat_domain_tag(features):
    """Derive structural namespace tag matching `_obs_domain_tag` from extracted features."""
    if not isinstance(features, dict) or not features:
        return None
    if any(k.startswith("role.") or k.startswith("goal.") for k in features):
        return "relational"
    if any(k.startswith(("ee.", "block.")) for k in features):
        return "embodied"
    if any(k.startswith("informants.") for k in features):
        return "social"
    if any(k.startswith("workspace.") for k in features):
        return "workspace"
    first_prefix = next((k.split(".", 1)[0] for k in sorted(features) if "." in k), None)
    if first_prefix is None:
        return None
    core = tuple(
        sorted(
            k.split(".", 1)[1]
            for k in features
            if k.startswith(first_prefix + ".") and not k.split(".", 1)[1].startswith("kv_")
        )
    )
    return "ent:" + ",".join(core) if core else "ent"


def _expected_mi(prior_p, p_sig1_given_t1, p_sig1_given_t0):
    """Exact mutual information I(Z; Signal) in bits for binary signal likelihoods."""
    p = min(1.0 - 1e-9, max(1e-9, float(prior_p)))
    lt = min(0.995, max(0.005, float(p_sig1_given_t1)))
    lf = min(0.995, max(0.005, float(p_sig1_given_t0)))
    p1 = p * lt + (1.0 - p) * lf
    p0 = 1.0 - p1
    post1 = (p * lt) / max(1e-12, p1)
    post0 = (p * (1.0 - lt)) / max(1e-12, p0)
    return max(0.0, _binary_entropy(p) - (p1 * _binary_entropy(post1) + p0 * _binary_entropy(post0)))


class UnifiedWorldModel:
    """Domain-general transition-delta, Markov-blanket sensor-MI, and causal model."""

    def __init__(self, mdl_kappa=0.75, min_interventions=3):
        self.hypotheses = HypothesisEngine()
        self.abstractor = MDLAbstractor(kappa=mdl_kappa)
        self.causal = CausalModel(min_interventions=min_interventions)
        self._episodes = []
        # Specific & general state deltas: (verb, target_or_blank) -> {attr: Counter(new_val)}
        self._op_deltas = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        self._op_deltas_specific = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        # Context-conditioned signal counts: (verb, feat_short, ctx_pair_or_none) -> {val: [cnt_Z_false, cnt_Z_true]}
        self._sensor_counts = defaultdict(lambda: defaultdict(lambda: [0.5, 0.5]))
        self._sensor_domains = defaultdict(set)
        self._best_sensor_ctx = {}
        self._decision_alignment = defaultdict(lambda: [0.0, 0.0, 0.0])
        self._decision_verbs = set()
        self._decision_verbs_by_dom = defaultdict(set)
        self._latent_decision_verbs = set()
        self._decision_has_latent_arg = False
        self._inferred_pos_labels = {}
        self._inferred_pos_labels_by_dom = {}
        # Domain-agnostic symbolic forward operator rules: (action, changed_pre_items) -> {changed_post_items, hits, reward_sum, solved_hits}
        self._operator_transitions = {}
        self._sa_counts = defaultdict(int)
        self._verb_counts_by_dom = defaultdict(int)
        # Phase 7 unified dynamics, hidden-state filter, object persistence, SMDP macros & calibration
        self._cont_dynamics = _ContinuousDynamicsEnsemble()
        self._hmm_filter = _LatentHMMFilter()
        self._dom_hmm_stay = defaultdict(lambda: 0.99)
        self._object_tracks = {}
        self._macro_transitions = []
        self._ep_raw_sequences = []
        self._wm_disc_preq = []
        self._wm_cont_preq = []
        self._imagined_count = 0

    def clear_derived_state(self):
        """Clear trajectory-derived tables while retaining hypotheses and causal state."""
        self._episodes = []
        self._op_deltas = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        self._op_deltas_specific = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        self._sensor_counts = defaultdict(lambda: defaultdict(lambda: [0.5, 0.5]))
        self._sensor_domains = defaultdict(set)
        self._best_sensor_ctx = {}
        self._decision_alignment = defaultdict(lambda: [0.0, 0.0, 0.0])
        self._decision_verbs = set()
        self._decision_verbs_by_dom = defaultdict(set)
        self._latent_decision_verbs = set()
        self._decision_has_latent_arg = False
        self._inferred_pos_labels = {}
        self._inferred_pos_labels_by_dom = {}
        self._operator_transitions = {}
        self._sa_counts = defaultdict(int)
        self._verb_counts_by_dom = defaultdict(int)
        self._cont_dynamics = _ContinuousDynamicsEnsemble()
        self._hmm_filter = _LatentHMMFilter()
        self._dom_hmm_stay = defaultdict(lambda: 0.99)
        self._object_tracks = {}
        self._macro_transitions = []
        self._ep_raw_sequences = []
        self._wm_disc_preq = []
        self._wm_cont_preq = []
        self._imagined_count = 0

    def _is_latent_domain(self, legal_actions=None, features=None):
        """Infer whether the active environment/legal-action set represents a latent-label decision domain."""
        if legal_actions is not None:
            for act in legal_actions:
                v, roles = extract_action_schema(act)
                if v in self._latent_decision_verbs and "arg" in roles:
                    return True
            return False
        if features is not None:
            if "action.arg" in features:
                return True
            prefixes = {k.split(".", 1)[0] for k in features if "." in k}
            if prefixes and not (prefixes & {"target", "sensors", "workspace"}) and (prefixes & {"ee", "block", "tactile", "lidar"}):
                return False
        return bool(self._decision_has_latent_arg)

    def observe_episode(
        self,
        trajectory,
        solved,
        oracle=None,
        episode_id="ep",
        update_hypotheses=True,
        is_intervention=True,
    ):
        """Ingest one completed trajectory to update transitions, continuous dynamics, sensors, and alignments."""
        oracle = dict(oracle or {})
        true_z = oracle.get("true_latent")
        if true_z is None:
            true_z = oracle.get("true_conductive")

        if true_z is None and trajectory:
            last = trajectory[-1]
            l_verb, l_roles = extract_action_schema(last["action"])
            arg = l_roles.get("arg")
            last_obs = last.get("pre_obs") or {}
            last_ents = last_obs.get("entities", {}) if isinstance(last_obs, dict) else getattr(last_obs, "entities", {})
            ep_dom = _obs_domain_tag(last_ents)
            pos_lbl = oracle.get("positive_label")
            if pos_lbl is None and arg is not None and last["outcome_label"] in ("solved", "wrong_submission"):
                pos_lbl = self._inferred_pos_labels_by_dom.setdefault((ep_dom, l_verb), arg)
                self._inferred_pos_labels[l_verb] = pos_lbl
            if pos_lbl is not None and arg is not None and last["outcome_label"] in ("solved", "wrong_submission"):
                true_z = (arg == pos_lbl) if solved else (arg != pos_lbl)

        # Record cluster-deduplicated sensor evidence once per (episode, verb, attr, ctx, val).
        seen_sensor_obs = set()
        ep_seq = []
        ep_dom_last = None
        for idx, step in enumerate(trajectory):
            verb = step["action_schema"]
            _, roles = extract_action_schema(step["action"])
            target = roles.get("target") or ""
            pre_obs = step.get("pre_obs") or {}
            step_ents = pre_obs.get("entities", {}) if isinstance(pre_obs, dict) else getattr(pre_obs, "entities", {})
            step_dom = _obs_domain_tag(step_ents)
            ep_dom_last = step_dom
            pre = step.get("pre_features", {})
            post = step.get("post_features", {})
            outcome = step["outcome_label"]
            step_interv = bool(step.get("is_intervention", is_intervention))

            # Strictly prequential discrete outcome calibration BEFORE observing this transition.
            if update_hypotheses and pre_obs:
                pre_pred = self.hypotheses.predict(pre_obs, step["action"])
                if float(pre_pred.get("n_eff", 0.0)) >= 1.0:
                    p_probs = pre_pred.get("probs") or {}
                    top_lbl = max(p_probs.items(), key=lambda kv: kv[1])[0] if p_probs else None
                    top_p = float(p_probs.get(top_lbl, 0.5)) if top_lbl is not None else 0.5
                    correct_top = 1 if top_lbl == outcome else 0
                    p_actual = float(p_probs.get(outcome, 0.0))
                    brier = (1.0 - p_actual) ** 2
                    self._wm_disc_preq.append((top_p, correct_top, brier))
                self.hypotheses.observe_transition(
                    step["pre_obs"],
                    step["action"],
                    outcome,
                    episode_id=episode_id,
                    is_intervention=step_interv,
                    tick=idx,
                )

            # Strictly prequential continuous numeric dynamics calibration & ensemble RLS update.
            cont_pred = self._cont_dynamics.observe(verb, pre, post)
            if cont_pred is not None and int(cont_pred.get("n_obs", 0)) >= 2:
                post_num = _extract_numeric_map(post)
                for k, mu in cont_pred["mean_next"].items():
                    if k in post_num:
                        sd = max(1e-6, float(cont_pred["total_std"].get(k, 1e-6)))
                        err = post_num[k] - mu
                        z_abs = abs(err) / sd
                        self._wm_cont_preq.append((err, z_abs, 1 if z_abs <= 1.96 else 0, 1 if z_abs <= 1.0 else 0))

            pre_with_arg = {**pre, **({"action.arg": roles["arg"]} if "arg" in roles else {})}
            self._episodes.append({
                "episode_id": episode_id,
                "domain_tag": step_dom,
                "action_schema": verb,
                "pre_features": pre_with_arg,
                "outcome_label": outcome,
                "is_intervention": step_interv,
            })
            self._sa_counts[(verb, tuple(sorted((str(k), str(v)) for k, v in pre_with_arg.items())))] += 1
            self._verb_counts_by_dom[(step_dom, verb)] += 1

            for k, post_val in post.items():
                pre_val = pre.get(k)
                if pre_val is not None and str(pre_val) != str(post_val):
                    self._op_deltas[verb][k][str(post_val)] += 1.0
                    self._op_deltas_specific[(verb, target)][k][str(post_val)] += 1.0

            # Record domain-agnostic operator transition schema for Horizon-K BFS planning.
            changed = {k: str(v) for k, v in post.items() if k in pre and str(pre[k]) != str(v)}
            rew = float(step.get("reward", 0.0))
            ep_seq.append((step["action"], dict(pre), changed, rew, outcome))
            is_sol = outcome == "solved"
            if changed or is_sol or rew >= 1.0:
                op_written = {dk for dm in self._op_deltas.values() for dk in dm}

                def _keep_req(rk, rv):
                    rs = str(rv)
                    if rs in ("True", "False"):
                        return True
                    if rk not in op_written or not rs or len(rs) > 40:
                        return False
                    try:
                        float(rs)
                        return False
                    except ValueError:
                        return True

                req_items = tuple(sorted((k, str(v)) for k, v in pre.items() if _keep_req(k, v)))
                eff_items = tuple(sorted(changed.items()))
                op_key = (step["action"], req_items, eff_items)
                rec_op = self._operator_transitions.setdefault(op_key, {"hits": 0, "reward_sum": 0.0, "solved_hits": 0})
                rec_op["hits"] += 1
                rec_op["reward_sum"] += rew
                if is_sol:
                    rec_op["solved_hits"] += 1

            if outcome in ("solved", "wrong_submission"):
                self._decision_verbs.add(verb)
                self._decision_verbs_by_dom[step_dom].add(verb)
                arg = roles.get("arg", "")
                if arg:
                    self._latent_decision_verbs.add(verb)
                    self._decision_has_latent_arg = True
                rec = self._decision_alignment[(step_dom, verb, arg)]
                rec[2] += 1.0
                if true_z is not None:
                    if outcome == "solved":
                        rec[1 if bool(true_z) else 0] += 1.0
                    elif outcome == "wrong_submission":
                        verb_args = {a for (d, v, a) in self._decision_alignment if d == step_dom and v == verb and a}
                        if len(verb_args) <= 2:
                            rec[0 if bool(true_z) else 1] += 1.0
                # For mutable-workspace decisions without fixed latent Z, correlate pre-state attrs with solved!
                if true_z is None:
                    sol_idx = 1 if outcome == "solved" else 0
                    for k, pre_val in pre.items():
                        # Attribute pre_val to non-decision operators that write distinct outcomes to `k`.
                        for prod_verb, dmap in self._op_deltas.items():
                            if prod_verb != verb and k in dmap and str(pre_val) in dmap[k]:
                                self._sensor_counts[(prod_verb, k, None)][str(pre_val)][sol_idx] += 1.0
                                self._sensor_domains[(prod_verb, k)].add(step_dom)

            if true_z is not None and pre:
                z_idx = 1 if bool(true_z) else 0
                for k, post_val in post.items():
                    pre_val = pre.get(k)
                    changed_by_verb = (pre_val != post_val) or (k in self._op_deltas.get(verb, {}))
                    if not changed_by_verb:
                        continue
                    if pre_val != post_val or str(post_val) not in (
                        "unprobed", "untested", "uninspected", "unseen", "unknown", "False", "True", "unrun"
                    ):
                        dedup_base = (verb, k, None, str(post_val))
                        if dedup_base not in seen_sensor_obs:
                            seen_sensor_obs.add(dedup_base)
                            self._sensor_counts[dedup_base[:3]][str(post_val)][z_idx] += 1.0
                            self._sensor_domains[(verb, k)].add(step_dom)
                        for ck, cv in pre.items():
                            if ck == k:
                                continue
                            dedup_ctx = (verb, k, (ck, str(cv)), str(post_val))
                            if dedup_ctx not in seen_sensor_obs:
                                seen_sensor_obs.add(dedup_ctx)
                                self._sensor_counts[dedup_ctx[:3]][str(post_val)][z_idx] += 1.0

        if ep_seq:
            self._ep_raw_sequences.append({
                "episode_id": episode_id,
                "domain_tag": ep_dom_last,
                "solved": bool(solved),
                "is_intervention": bool(is_intervention),
                "steps": ep_seq,
            })
            if len(self._ep_raw_sequences) > 1024:
                self._ep_raw_sequences = self._ep_raw_sequences[-1024:]
            if ep_dom_last is not None and self._hmm_filter._switches_detected > 0:
                self._dom_hmm_stay[ep_dom_last] = min(self._dom_hmm_stay[ep_dom_last], 0.84)

        self._refresh_sensor_contexts()

    def _refresh_sensor_contexts(self):
        self._best_sensor_ctx.clear()
        det_ctx_keys = {
            dk
            for dmap in self._op_deltas.values()
            for dk, vc in dmap.items()
            if len(vc) == 1
        }
        by_sensor = defaultdict(set)
        for verb, feat_k, ctx in self._sensor_counts:
            if ctx is not None and (not det_ctx_keys or ctx[0] in det_ctx_keys):
                by_sensor[(verb, feat_k)].add(ctx[0])
        for (verb, feat_k), ctx_keys in by_sensor.items():
            base_mi, _ = self._mutual_info_for_key(verb, feat_k, None, return_count=True)
            candidates = []
            for ck in sorted(ctx_keys):
                vals = {
                    ctx[1]
                    for (v2, f2, ctx) in self._sensor_counts
                    if v2 == verb and f2 == feat_k and ctx is not None and ctx[0] == ck
                }
                if len(vals) < 2:
                    continue
                best_stratum_mi = 0.0
                best_stratum_cnt = 0.0
                best_cv = None
                valid_strata = 0
                for cv in sorted(vals):
                    mi_c, cnt_c = self._mutual_info_for_key(verb, feat_k, (ck, cv), return_count=True)
                    if cnt_c >= 4.0:
                        valid_strata += 1
                    if cnt_c >= 5.0 and mi_c > best_stratum_mi:
                        best_stratum_mi = mi_c
                        best_stratum_cnt = cnt_c
                        best_cv = cv
                if valid_strata < 2 or best_cv is None:
                    continue
                gain = best_stratum_mi - base_mi
                if gain > 0.08:
                    candidates.append((ck, best_cv, best_stratum_mi, gain, best_stratum_cnt))
            if not candidates:
                continue
            candidates.sort(key=lambda c: (-round(c[3], 6), -c[4], c[0]))
            best = candidates[0]
            # Prefer causal upstream ancestor when a downstream collider subsumes it statistically.
            for alt in candidates[1:]:
                if alt[2] < 0.45 or (best[2] - alt[2]) > 0.12:
                    continue
                n_best = sum(1 for r in self._episodes if r["pre_features"].get(best[0]) == best[1])
                n_alt = sum(1 for r in self._episodes if r["pre_features"].get(alt[0]) == alt[1])
                n_both = sum(
                    1
                    for r in self._episodes
                    if r["pre_features"].get(best[0]) == best[1] and r["pre_features"].get(alt[0]) == alt[1]
                )
                if n_best >= 5 and n_alt > 0:
                    p_alt_given_best = n_both / n_best
                    p_best_given_alt = n_both / n_alt
                    if p_alt_given_best >= 0.85 and p_best_given_alt <= p_alt_given_best - 0.10:
                        best = alt
                        break
            self._best_sensor_ctx[(verb, feat_k)] = best[0]

    def consolidate(self):
        """Run domain-scoped MDL Markov-blanket abstraction, sensor selection, and causal hazard discovery."""
        self._refresh_sensor_contexts()
        abstractions = {}
        if self._episodes:
            retained_by_dom = defaultdict(set)
            prefixes_by_dom = defaultdict(set)
            latent_by_dom = defaultdict(bool)
            by_dom_schema = defaultdict(list)
            for r in self._episodes:
                dom_tag = r.get("domain_tag", "stateless")
                by_dom_schema[(dom_tag, r["action_schema"])].append(r)
            for (dom_tag, schema), schema_rows in sorted(by_dom_schema.items()):
                rep = self.abstractor.fit(schema_rows, schema)
                prev_rep = abstractions.get(schema)
                if prev_rep is None or len(schema_rows) >= 12 or rep.get("nll_delta", 0.0) < prev_rep.get("nll_delta", 0.0):
                    abstractions[schema] = rep
                # Guard against premature compression before sufficient schema support; apply when NLL+MDL strictly improves.
                if len(schema_rows) >= 12 and rep["nll_delta"] < 0.0:
                    retained_by_dom[dom_tag].update(rep["selected_features"])
                    prefixes_by_dom[dom_tag].update(
                        k.split(".", 1)[0]
                        for r in schema_rows
                        for k in (r.get("pre_features") or {})
                        if "." in k and k != "action.arg"
                    )
                    if schema in self._latent_decision_verbs and any(
                        "action.arg" in (r.get("pre_features") or {}) for r in schema_rows
                    ):
                        latent_by_dom[dom_tag] = True
            self.hypotheses.set_feature_mask(None)
            for dom_tag, dom_ret in sorted(retained_by_dom.items()):
                if not dom_ret:
                    continue
                dom_ret.update(
                    ck
                    for (sv, sfk), ck in self._best_sensor_ctx.items()
                    if dom_tag in self._sensor_domains.get((sv, sfk), ())
                )
                if latent_by_dom.get(dom_tag):
                    dom_ret.add("action.arg")
                for (sv, sfk, sctx), tbl in self._sensor_counts.items():
                    if sctx is not None or len(tbl) < 2:
                        continue
                    s_doms = self._sensor_domains.get((sv, sfk))
                    if s_doms and dom_tag not in s_doms:
                        continue
                    mi_val, mi_cnt = self._mutual_info_for_key(sv, sfk, None, return_count=True)
                    bctx_key = self._best_sensor_ctx.get((sv, sfk))
                    cond_mi = 0.0
                    if bctx_key:
                        for (sv2, sfk2, sctx2) in self._sensor_counts:
                            if sv2 == sv and sfk2 == sfk and sctx2 is not None and sctx2[0] == bctx_key:
                                cm, cn = self._mutual_info_for_key(sv, sfk, sctx2, return_count=True)
                                if cn >= 4:
                                    cond_mi = max(cond_mi, cm)
                    if (mi_cnt >= 4 and mi_val >= 0.25) or cond_mi >= 0.25:
                        dom_ret.add(sfk)
                self.hypotheses.set_feature_mask(
                    dom_ret,
                    masked_prefixes=prefixes_by_dom[dom_tag],
                    domain_tag=dom_tag,
                )

        pair_counts = defaultdict(int)
        feat_vals = defaultdict(set)
        for row in self._episodes:
            pair_counts[(row["action_schema"], row["outcome_label"])] += 1
            for k, v in row.get("pre_features", {}).items():
                feat_vals[k].add(str(v))
        # Candidate state-control confounders: boolean/deterministic attributes modified by safe operators (excluding outcome itself).
        det_keys = sorted({
            dk
            for verb_d, dmap in self._op_deltas.items()
            for dk, vcounts in dmap.items()
            if len(vcounts) == 1 and dk in feat_vals and 1 < len(feat_vals[dk]) <= 3
        })
        varying = sorted(k for k, vals in feat_vals.items() if 1 < len(vals) <= 3)
        specs = []
        for (verb, outcome), cnt in sorted(pair_counts.items()):
            if cnt < self.causal.min_interventions:
                continue
            is_haz = any(tok in outcome for tok in ("destroyed", "terminal_failure", "fatal", "hazard", "ruptured"))
            if is_haz and (det_keys or varying):
                # Find the single confounder that maximizes interventional hazard separation without over-fragmenting strata.
                best_conf = ()
                best_p = 2.0
                for cand_k in (det_keys or varying):
                    if outcome in cand_k:
                        continue
                    probe_edge = self.causal.assess_edge(self._episodes, verb, outcome, (cand_k,))
                    if probe_edge["status"] == "causal_identified" and (probe_edge.get("p_value") or 1.0) < best_p:
                        best_p = probe_edge["p_value"]
                        best_conf = (cand_k,)
                specs.append((verb, outcome, best_conf))
            else:
                conf = tuple((det_keys or varying)[:1])
                specs.append((verb, outcome, conf))
        causal_edges = self.causal.build_graph(self._episodes, specs)
        macro_opts = self._induce_macro_options()
        return {
            "abstractions": abstractions,
            "causal_edges": causal_edges,
            "macro_options": len(macro_opts),
        }

    def _allowed_sensor_features(self, is_latent=None, dom_tag=None):
        """Return Markov-blanket + per-verb dominant-MI filtered sensor attributes when available."""
        latent_active = self._decision_has_latent_arg if is_latent is None else bool(is_latent)
        if not latent_active:
            return None
        verb_attr_mi = defaultdict(dict)
        attr_mi = {}
        for (v, fk, ctx) in list(self._sensor_counts.keys()):
            if ctx is not None:
                continue
            s_doms = self._sensor_domains.get((v, fk))
            if dom_tag and s_doms and dom_tag not in s_doms:
                continue
            cond_key = self._best_sensor_ctx.get((v, fk))
            if cond_key:
                best_c = 0.0
                for (v2, fk2, c2) in self._sensor_counts:
                    if v2 == v and fk2 == fk and c2 is not None and c2[0] == cond_key:
                        mi_c, cnt_c = self._mutual_info_for_key(v, fk, c2, return_count=True)
                        if cnt_c >= 4.0:
                            best_c = max(best_c, mi_c)
                mi = best_c or self._mutual_info_for_key(v, fk, None)
            else:
                mi = self._mutual_info_for_key(v, fk, None)
            verb_attr_mi[v][fk] = max(verb_attr_mi[v].get(fk, 0.0), mi)
            attr_mi[fk] = max(attr_mi.get(fk, 0.0), mi)

        high_fidelity = set()
        for v, fk_map in verb_attr_mi.items():
            v_max = max(fk_map.values(), default=0.0)
            if v_max >= 0.38:
                for fk, mi in fk_map.items():
                    if mi >= max(0.38, v_max - 0.05):
                        high_fidelity.add(fk)
        if high_fidelity:
            return high_fidelity
        dom_entry = self.hypotheses._domain_masks.get(dom_tag) if dom_tag else None
        if dom_entry is not None:
            mask = dom_entry[0]
        elif dom_tag and self.hypotheses._domain_masks:
            mask = None
        else:
            mask = self.hypotheses._active_features
        tracked = set(attr_mi.keys())
        if mask and (tracked & mask):
            filtered = tracked & mask
            return filtered if filtered else None
        return None

    def _mutual_info_for_key(self, verb, feat_k, ctx, return_count=False):
        table = self._sensor_counts.get((verb, feat_k, ctx), {})
        if len(table) < 2:
            return (0.0, 0.0) if return_count else 0.0
        tot0 = sum(max(0.0, row[0] - 0.5) for row in table.values())
        tot1 = sum(max(0.0, row[1] - 0.5) for row in table.values())
        total = tot0 + tot1
        if tot0 < 2.0 or tot1 < 2.0 or total < 4.0:
            return (0.0, total) if return_count else 0.0
        ranked = sorted(table.items(), key=lambda kv: -abs((kv[1][1] / max(1.0, tot1)) - (kv[1][0] / max(1.0, tot0))))
        top_val = ranked[0][0]
        row = table[top_val]
        lt = (row[1] - 0.5 + 0.5) / (tot1 + 1.0)
        lf = (row[0] - 0.5 + 0.5) / (tot0 + 1.0)
        mi = _expected_mi(0.5, lt, lf)
        return (mi, total) if return_count else mi

    def simulate_step(self, features, action_or_verb):
        """Predict post-action state features under learned specific or generic delta operator."""
        if " " in action_or_verb:
            verb, roles = extract_action_schema(action_or_verb)
            target = roles.get("target") or ""
        else:
            verb, target = action_or_verb, ""
        next_feats = dict(features)
        deltas = self._op_deltas_specific.get((verb, target)) or self._op_deltas.get(verb, {})
        for attr_k, val_counts in deltas.items():
            best_val = max(val_counts.items(), key=lambda kv: kv[1])[0]
            next_feats[attr_k] = best_val
        return next_feats

    def sensor_eig(self, prior_p, verb, state_feats, is_latent=None, dom_tag=None):
        """Compute expected bits of information I(Z; Y | verb, state_feats) within Markov blanket."""
        latent_active = self._is_latent_domain(features=state_feats) if is_latent is None else bool(is_latent)
        d_tag = dom_tag if dom_tag is not None else _feat_domain_tag(state_feats)
        allowed = self._allowed_sensor_features(is_latent=latent_active, dom_tag=d_tag)
        best_eig = 0.0
        for (v, feat_k, ctx), table in self._sensor_counts.items():
            if v != verb or ctx is not None or len(table) < 2:
                continue
            if allowed is not None and feat_k not in allowed:
                continue
            cond_key = self._best_sensor_ctx.get((verb, feat_k))
            chosen_ctx = None
            if cond_key and cond_key in state_feats:
                chosen_ctx = (cond_key, str(state_feats[cond_key]))
            sub_table = self._sensor_counts.get((verb, feat_k, chosen_ctx)) or table
            tot0 = sum(max(0.0, row[0] - 0.5) for row in sub_table.values())
            tot1 = sum(max(0.0, row[1] - 0.5) for row in sub_table.values())
            if tot0 < 2.0 or tot1 < 2.0:
                continue
            p = min(1.0 - 1e-9, max(1e-9, float(prior_p)))
            h_prior = _binary_entropy(p)
            exp_post = 0.0
            for _, row in sub_table.items():
                p_v_t = (row[1] - 0.5 + 0.5) / (tot1 + 0.5 * len(sub_table))
                p_v_f = (row[0] - 0.5 + 0.5) / (tot0 + 0.5 * len(sub_table))
                p_v = p * p_v_t + (1.0 - p) * p_v_f
                post_z = (p * p_v_t) / max(1e-12, p_v)
                exp_post += p_v * _binary_entropy(post_z)
            eig = max(0.0, h_prior - exp_post)
            best_eig = max(best_eig, eig)
        if best_eig < 0.05 and not latent_active:
            # Diagnostic operator (writes >=2 outcomes or exclusively outputs to a shared diagnostic attr) calibrates on unmeasured sentinels.
            verb_deltas = self._op_deltas.get(verb, {})
            for attr_k, val_counts in verb_deltas.items():
                if allowed is not None and attr_k not in allowed:
                    continue
                is_pure_diag = len(verb_deltas) == 1 and any(
                    str(ov) not in val_counts
                    for v2, dm in self._op_deltas.items()
                    if v2 != verb
                    for ov in dm.get(attr_k, ())
                )
                if len(val_counts) >= 2 or is_pure_diag:
                    cur_v = str(state_feats.get(attr_k, ""))
                    if cur_v and cur_v not in val_counts:
                        best_eig = max(best_eig, 0.48)
        return best_eig

    def invalidates_sensor(self, pre_feats, verb, post_feats, is_latent=None):
        """Return True if `verb` overwrote a multi-source diagnostic attribute back to an unmeasured value."""
        latent_active = self._is_latent_domain(features=post_feats) if is_latent is None else bool(is_latent)
        if latent_active:
            return False
        for attr_k, post_val in post_feats.items():
            if pre_feats.get(attr_k) == post_val:
                continue
            for v2, dm in self._op_deltas.items():
                if v2 != verb and attr_k in dm:
                    # Another operator produces diagnostic outcomes on attr_k, and post_val isn't one of them.
                    if str(post_val) not in dm[attr_k] and any(k == attr_k for _, k, _ in self._sensor_counts):
                        return True
        return False

    def signal_log_likelihood_ratio(self, pre_feats, verb, post_feats, is_latent=None, dom_tag=None):
        """Return empirical log P(obs | Z=True) / P(obs | Z=False) filtered by Markov blanket."""
        latent_active = self._is_latent_domain(features=post_feats) if is_latent is None else bool(is_latent)
        d_tag = dom_tag if dom_tag is not None else _feat_domain_tag(post_feats)
        allowed = self._allowed_sensor_features(is_latent=latent_active, dom_tag=d_tag)
        total_llr = 0.0
        for attr_k, post_val in post_feats.items():
            if allowed is not None and attr_k not in allowed:
                continue
            pre_val = pre_feats.get(attr_k)
            is_sensor = any(v == verb and fk == attr_k and c is None and len(t) >= 1 for (v, fk, c), t in self._sensor_counts.items())
            if pre_val == post_val and attr_k in pre_feats and not is_sensor:
                continue
            cond_key = self._best_sensor_ctx.get((verb, attr_k))
            ctx = (cond_key, str(pre_feats[cond_key])) if cond_key and cond_key in pre_feats else None
            table = self._sensor_counts.get((verb, attr_k, ctx)) or self._sensor_counts.get((verb, attr_k, None))
            if not table:
                continue
            tot0 = sum(max(0.0, r[0] - 0.5) for r in table.values())
            tot1 = sum(max(0.0, r[1] - 0.5) for r in table.values())
            min_neg = 2.0 if latent_active else 1.0
            min_pos = 2.0 if latent_active else 1.0
            if not latent_active and tot0 >= 1.0 and tot1 == 0.0:
                if str(post_val) not in table:
                    total_llr += 1.4
                elif (table[str(post_val)][0] - 0.5) >= 1.0:
                    total_llr -= 1.4
                continue
            if len(table) < 2 or tot0 < min_neg or tot1 < min_pos:
                continue
            row = table.get(str(post_val))
            if row is None:
                continue
            p_v_t = min(0.98, max(0.02, (row[1] - 0.5 + 0.5) / (tot1 + 0.5 * len(table))))
            p_v_f = min(0.98, max(0.02, (row[0] - 0.5 + 0.5) / (tot0 + 0.5 * len(table))))
            total_llr += math.log(p_v_t / p_v_f)
        return total_llr

    def decision_expected_utility(self, observation, action, belief_p, goal_target=None):
        """Return expected score of `action` as terminal decision from learned outcome alignment."""
        verb, roles = extract_action_schema(action)
        arg = roles.get("arg", "")
        ents = getattr(observation, "entities", None)
        if ents is None and isinstance(observation, dict):
            ents = observation.get("entities", {})
        cur_dom = _obs_domain_tag(ents)
        if verb not in self._decision_verbs_by_dom.get(cur_dom, ()):
            return None
        if arg:
            rec = self._decision_alignment.get((cur_dom, verb, arg))
            if rec and (rec[0] + rec[1]) >= 1.0:
                z_false_wins, z_true_wins, _ = rec
                total_w = z_true_wins + z_false_wins
                p_pos_class = z_true_wins / total_w
                p_correct = belief_p * p_pos_class + (1.0 - belief_p) * (1.0 - p_pos_class)
                return 200.0 * p_correct - 100.0
            return 0.0

        # Argument-less terminal decision: check exact parameter-config memory first, then calibrated sensor belief.
        cur_feats = extract_factored_features(observation, target_entity=goal_target)
        written_by_ops = {k for dm in self._op_deltas.values() for k in dm}
        param_attrs = {
            k
            for (v, t), dmap in self._op_deltas_specific.items()
            if t
            for k, vc in dmap.items()
            if t in vc
        }
        static_attrs = {k for k in cur_feats if k not in written_by_ops}
        match_keys = sorted(param_attrs | static_attrs)
        dec_rows = [r for r in self._episodes if r.get("action_schema") == verb and r.get("domain_tag", cur_dom) == cur_dom]
        if match_keys and dec_rows:
            exact = [
                r for r in dec_rows
                if all(str(r.get("pre_features", {}).get(k)) == str(cur_feats.get(k)) for k in match_keys)
            ]
            if exact:
                s_cnt = sum(1 for r in exact if r.get("outcome_label") == "solved")
                w_cnt = sum(1 for r in exact if r.get("outcome_label") == "wrong_submission")
                if w_cnt > 0 and s_cnt == 0:
                    return -90.0
                if s_cnt > 0 and w_cnt == 0:
                    return 95.0
        if param_attrs and dec_rows:
            exact_param = [
                r for r in dec_rows
                if all(str(r.get("pre_features", {}).get(k)) == str(cur_feats.get(k)) for k in param_attrs)
            ]
            if len(exact_param) >= 2:
                s_p = sum(1 for r in exact_param if r.get("outcome_label") == "solved")
                w_p = sum(1 for r in exact_param if r.get("outcome_label") == "wrong_submission")
                if w_p >= 2 and s_p == 0:
                    return -90.0
        elif dec_rows:
            non_static = [k for k in cur_feats if k not in static_attrs]
            bool_ops = [k for k in non_static if str(cur_feats.get(k)) in ("True", "False")]
            match_subset = bool_ops if len(bool_ops) >= 2 else non_static
            if len(match_subset) >= 2:
                exact_unmutated = [
                    r for r in dec_rows
                    if all(str(r.get("pre_features", {}).get(k)) == str(cur_feats.get(k)) for k in match_subset)
                ]
                if exact_unmutated:
                    s_u = sum(1 for r in exact_unmutated if r.get("outcome_label") == "solved")
                    w_u = sum(1 for r in exact_unmutated if r.get("outcome_label") == "wrong_submission")
                    if w_u >= 1 and s_u == 0:
                        return -90.0
                    if s_u >= 1 and w_u == 0:
                        return 95.0
                elif bool_ops and abs(belief_p - 0.5) < 0.15:
                    # Brand-new boolean precondition stratum never observed for this decision verb: do not leak prior failed marginals.
                    return 0.0

        if abs(belief_p - 0.5) >= 0.15:
            return 200.0 * belief_p - 100.0
        pred = self.hypotheses.predict(observation, action)
        probs = pred.get("probs", {})
        if pred.get("n_eff", 0.0) >= 1.0 and ("solved" in probs or "wrong_submission" in probs):
            p_s = probs.get("solved", 0.0)
            p_w = probs.get("wrong_submission", 0.0)
            if (p_s + p_w) > 0:
                return 200.0 * (p_s / (p_s + p_w)) - 100.0
        return 0.0

    def verb_experience_count(self, verb, domain_tag=None):
        """Return total observed transitions for `verb`, optionally scoped by `domain_tag`."""
        if domain_tag is not None:
            return int(self._verb_counts_by_dom.get((domain_tag, verb), 0))
        return sum(1 for row in self._episodes if row.get("action_schema") == verb)

    def state_action_experience_count(self, action, pre_features):
        """Return observed transitions matching `(action_verb, pre_features)` across episodes."""
        verb, roles = extract_action_schema(str(action)) if " " in str(action) else (str(action), {})
        key_feats = {str(k): str(v) for k, v in (pre_features or {}).items()}
        if "arg" in roles:
            key_feats["action.arg"] = str(roles["arg"])
        return int(self._sa_counts.get((verb, tuple(sorted(key_feats.items()))), 0))

    def expected_operator_reward(self, action, pre_features):
        """Return mean observed reward for `(action, pre_features)` across matching learned operator rules."""
        tot_hits = 0
        tot_rew = 0.0
        cur_map = {str(k): str(v) for k, v in (pre_features or {}).items()}
        for (op_act, req, _), meta in self._operator_transitions.items():
            if op_act != action:
                continue
            if all(cur_map.get(rk) == rv for rk, rv in req):
                h = max(1, int(meta.get("hits", meta.get("count", 1))))
                tot_hits += h
                tot_rew += float(meta.get("reward_sum", 0.0))
        return (tot_rew / tot_hits) if tot_hits > 0 else 0.0

    def empirical_hazard_risk(self, verb, pre_features):
        """Estimate marginal hazard probability for `(verb, pre_features)`, prioritizing interventional strata."""
        haz_outcomes = ("destroyed", "terminal_failure", "fatal", "hazard", "ruptured")
        rows = [r for r in self._episodes if r.get("action_schema") == verb]
        if not rows:
            return 0.0
        int_rows = [r for r in rows if r.get("is_intervention", True)]
        if len(int_rows) >= 2:
            rows = int_rows
        # Check deterministic state-control keys (attributes written by safe state-prep operators) if present in pre_features.
        det_keys = sorted({
            dk
            for dmap in self._op_deltas.values()
            for dk, vc in dmap.items()
            if len(vc) == 1 and dk in pre_features
        })
        if det_keys:
            exact = [
                r for r in rows
                if all(str(r.get("pre_features", {}).get(k)) == str(pre_features.get(k)) for k in det_keys)
            ]
            if len(exact) >= 2:
                rows = exact
        hits = sum(1 for r in rows if r.get("outcome_label") in haz_outcomes)
        return hits / len(rows)

    def simulate_outcomes(self, features, action_or_verb, raw_entities=None):
        """Return list of `(prob, post_features)` branches for stochastic transitions."""
        if " " in action_or_verb:
            verb, roles = extract_action_schema(action_or_verb)
            target = roles.get("target") or ""
        else:
            verb, target = action_or_verb, ""
        spec = self._op_deltas_specific.get((verb, target))
        if spec:
            deltas = spec
        else:
            gen = self._op_deltas.get(verb, {})
            if target and (raw_entities is None or target not in raw_entities):
                known_targets = {t for (v, t) in self._op_deltas_specific if v == verb and t}
                deltas = {
                    ak: ({target: 1.0} if any(val in known_targets for val in vc) else vc)
                    for ak, vc in gen.items()
                }
            else:
                deltas = gen
        if not deltas:
            return []
        # Expand distinct outcome values of the highest-variance changed attribute.
        ranked_attrs = sorted(deltas.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        top_attr, val_counts = ranked_attrs[0]
        total = sum(val_counts.values())
        if total <= 0:
            return []
        base_next = dict(features)
        for ak, vc in deltas.items():
            if ak != top_attr:
                base_next[ak] = max(vc.items(), key=lambda kv: kv[1])[0]
        branches = []
        for val, cnt in sorted(val_counts.items()):
            branch = dict(base_next)
            branch[top_attr] = val
            branches.append((cnt / total, branch))
        return branches

    def plan_horizon_k(self, state_feats, legal_actions, horizon=12):
        """Domain-agnostic Horizon-K BFS forward operator planner over learned predicate transitions."""
        if self._is_latent_domain(legal_actions=legal_actions) or not self._operator_transitions:
            return None
        legal_set = set(legal_actions)
        # Collect compact boolean/discrete precondition-effect rules per action.
        def _reliable_solve(op_act, meta):
            op_verb, op_roles = extract_action_schema(op_act)
            if op_verb in self._latent_decision_verbs and op_roles.get("arg"):
                return False
            cnt = max(1, int(meta.get("hits", meta.get("count", 1))))
            hits = int(meta.get("solved_hits", 0))
            if hits <= 0 or (hits / cnt) < 0.5:
                return False
            if hits >= 2:
                return True
            dec_stats = next(
                (
                    val
                    for (d, v, a), val in self._decision_alignment.items()
                    if v == op_verb and a == (op_roles.get("arg") or "")
                ),
                None,
            )
            if op_roles.get("arg") and dec_stats is not None:
                total_fails = sum(
                    max(0, int(m.get("hits", m.get("count", 0))) - int(m.get("solved_hits", 0)))
                    for k, m in self._operator_transitions.items()
                    if k[0] == op_act
                )
                if dec_stats[2] > hits or total_fails > 0:
                    return False
            return True

        has_solved_rule = any(_reliable_solve(k[0], meta) for k, meta in self._operator_transitions.items())
        if not has_solved_rule:
            return None

        start = tuple(sorted((k, str(v)) for k, v in state_feats.items()))
        if any(op_act in legal_set and req == tuple(sorted((k, str(v)) for k, v in state_feats.items() if k in dict(req))) and _reliable_solve(op_act, meta)
               for (op_act, req, _), meta in self._operator_transitions.items()
               if all(state_feats.get(rk) == rv for rk, rv in req)):
            # Direct 1-step terminal solve available right now
            for (op_act, req, _), meta in self._operator_transitions.items():
                if op_act in legal_set and _reliable_solve(op_act, meta) and all(str(state_feats.get(rk)) == rv for rk, rv in req):
                    return [op_act]

        import heapq

        goal_reqs = [
            req
            for (op_act, req, _), meta in self._operator_transitions.items()
            if _reliable_solve(op_act, meta)
        ]
        fact_dist = {}
        for req in goal_reqs:
            for kv in req:
                fact_dist[kv] = 0
        changed = True
        while changed:
            changed = False
            for (_, req, eff), _ in self._operator_transitions.items():
                eff_dists = [fact_dist[kv] for kv in eff if kv in fact_dist]
                if not eff_dists:
                    continue
                best_after = min(eff_dists) + 1
                for kv in req:
                    if kv not in fact_dist or best_after < fact_dist[kv]:
                        fact_dist[kv] = best_after
                        changed = True

        def _heuristic(cur_map):
            best_d = None
            for k, v in cur_map.items():
                d = fact_dist.get((k, str(v)))
                if d is not None and (best_d is None or d < best_d):
                    best_d = float(d)
            if best_d is not None:
                return best_d
            return float(min((sum(1 for rk, rv in req if str(cur_map.get(rk)) != rv) for req in goal_reqs), default=0))

        start_h = _heuristic(dict(start))
        heap = [(1.5 * start_h, 0, 0, start, [])]
        best_g = {start: 0}
        expansions = 0
        tie = 0
        while heap and expansions < 4096:
            _, g, _, cur_items, path = heapq.heappop(heap)
            if g > best_g.get(cur_items, 10**9):
                continue
            if len(path) >= int(horizon):
                continue
            cur_map = dict(cur_items)
            for (op_act, req, eff), meta in sorted(self._operator_transitions.items()):
                if not path and op_act not in legal_set:
                    continue
                if not all(str(cur_map.get(rk)) == rv for rk, rv in req):
                    continue
                if _reliable_solve(op_act, meta):
                    return path + [op_act]
                if not eff:
                    continue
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
        return None

    # --- Phase 7 Unified World Model Capabilities ---

    def reset_object_tracks(self):
        """Clear episode-local physical object-persistence tracks."""
        self._object_tracks = {}

    def track_object_step(self, features, tick=0):
        """Maintain Bayesian object-persistence state across temporary occlusion gaps."""
        feats = dict(features or {})
        coord_axes = ("x", "y", "z")
        vel_map = {"x": "vx", "y": "vy", "z": "vz"}
        by_obj = defaultdict(dict)
        for k, v in feats.items():
            if "." not in k:
                continue
            pref, attr = k.split(".", 1)
            by_obj[pref][attr] = v

        # First update tracks for visible objects; propagate velocity inertia under occlusion.
        seen_prefixes = set()
        for pref, attrs in by_obj.items():
            seen_prefixes.add(pref)
            is_occ = str(attrs.get("occluded", "False")).lower() in ("true", "1")
            trk = self._object_tracks.setdefault(
                pref,
                {"pos": {}, "vel": {}, "last_seen_tick": int(tick), "occluded_steps": 0, "confidence": 1.0},
            )
            dt = max(1, int(tick) - int(trk["last_seen_tick"]))
            has_visible_pos = any(
                (ax in attrs and _parse_float(attrs[ax]) is not None)
                for ax in coord_axes
            ) and not is_occ

            if has_visible_pos:
                for ax in coord_axes:
                    val = _parse_float(attrs.get(ax))
                    if val is None:
                        continue
                    v_key = vel_map[ax]
                    v_obs = _parse_float(attrs.get(v_key))
                    if v_obs is not None:
                        trk["vel"][ax] = v_obs
                    elif ax in trk["pos"]:
                        trk["vel"][ax] = (val - trk["pos"][ax]) / dt
                    trk["pos"][ax] = val
                trk["occluded_steps"] = 0
                trk["confidence"] = 1.0
                trk["last_seen_tick"] = int(tick)
                feats[f"{pref}.persistence_conf"] = "1.0000"
            elif trk["pos"]:
                trk["occluded_steps"] += 1
                trk["last_seen_tick"] = int(tick)
                trk["confidence"] = max(0.05, 0.90 ** trk["occluded_steps"])
                for ax in list(trk["pos"].keys()):
                    trk["pos"][ax] = trk["pos"][ax] + trk["vel"].get(ax, 0.0) * dt
                    feats[f"{pref}.{ax}"] = f"{trk['pos'][ax]:.4f}"
                    if ax in trk["vel"]:
                        feats[f"{pref}.{vel_map[ax]}"] = f"{trk['vel'][ax]:.4f}"
                feats[f"{pref}.occluded_predicted"] = "True"
                feats[f"{pref}.persistence_conf"] = f"{trk['confidence']:.4f}"

        # Also propagate objects temporarily completely absent from observation dict while confidence stays high.
        for pref, trk in list(self._object_tracks.items()):
            if pref in seen_prefixes or not trk["pos"]:
                continue
            dt = max(1, int(tick) - int(trk["last_seen_tick"]))
            trk["occluded_steps"] += 1
            trk["last_seen_tick"] = int(tick)
            trk["confidence"] = max(0.0, 0.90 ** trk["occluded_steps"])
            if trk["confidence"] < 0.15:
                continue
            for ax in list(trk["pos"].keys()):
                trk["pos"][ax] = trk["pos"][ax] + trk["vel"].get(ax, 0.0) * dt
                feats[f"{pref}.{ax}"] = f"{trk['pos'][ax]:.4f}"
            feats[f"{pref}.occluded_predicted"] = "True"
            feats[f"{pref}.persistence_conf"] = f"{trk['confidence']:.4f}"
        return feats

    def predict_continuous(self, pre_features, action_or_verb):
        """Predict numeric next state with separated epistemic vs aleatoric variance."""
        verb = extract_action_schema(action_or_verb)[0] if " " in str(action_or_verb) else str(action_or_verb)
        return self._cont_dynamics.predict(verb, pre_features)

    def calibration_report(self):
        """Return prequential discrete (Brier/ECE) and continuous (95%/68% CI coverage, RMSE) metrics."""
        disc_n = len(self._wm_disc_preq)
        if disc_n > 0:
            disc_acc = sum(c for _, c, _ in self._wm_disc_preq) / disc_n
            disc_brier = sum(b for _, _, b in self._wm_disc_preq) / disc_n
            bins = [[] for _ in range(10)]
            for p, c, _ in self._wm_disc_preq:
                idx = min(9, max(0, int(float(p) * 10.0)))
                bins[idx].append((float(p), float(c)))
            disc_ece = 0.0
            for b_rows in bins:
                if b_rows:
                    avg_p = sum(x[0] for x in b_rows) / len(b_rows)
                    avg_c = sum(x[1] for x in b_rows) / len(b_rows)
                    disc_ece += (len(b_rows) / disc_n) * abs(avg_p - avg_c)
        else:
            disc_acc, disc_brier, disc_ece = 0.0, 0.0, 0.0

        cont_n = len(self._wm_cont_preq)
        if cont_n > 0:
            cont_rmse = math.sqrt(sum(e * e for e, _, _, _ in self._wm_cont_preq) / cont_n)
            cont_z_rms = math.sqrt(sum(z * z for _, z, _, _ in self._wm_cont_preq) / cont_n)
            cov95 = sum(c95 for _, _, c95, _ in self._wm_cont_preq) / cont_n
            cov68 = sum(c68 for _, _, _, c68 in self._wm_cont_preq) / cont_n
        else:
            cont_rmse, cont_z_rms, cov95, cov68 = 0.0, 0.0, 0.0, 0.0

        return {
            "discrete_samples": disc_n,
            "discrete_accuracy": round(disc_acc, 4),
            "discrete_brier": round(disc_brier, 4),
            "discrete_ece": round(disc_ece, 4),
            "continuous_samples": cont_n,
            "continuous_rmse": round(cont_rmse, 4),
            "continuous_z_rms": round(cont_z_rms, 4),
            "continuous_coverage_95": round(cov95, 4),
            "continuous_coverage_68": round(cov68, 4),
        }

    def predict_intervention(self, pre_features, action, target_outcome="solved"):
        """Predict P(target_outcome | do(action), pre_features) via interventional backdoor adjustment."""
        verb = extract_action_schema(str(action))[0] if " " in str(action) else str(action)
        rows = [r for r in self._episodes if r.get("action_schema") == verb]
        int_rows = [r for r in rows if r.get("is_intervention", False)]
        obs_rows = [r for r in rows if not r.get("is_intervention", False)]
        obs_prob = (
            sum(1 for r in obs_rows if r.get("outcome_label") == target_outcome) / len(obs_rows)
            if obs_rows
            else None
        )

        safety = self.causal.verify_action_safety(pre_features or {}, verb)
        if not int_rows:
            return {
                "status": "observational_only" if obs_rows else "unknown",
                "verb": verb,
                "target_outcome": target_outcome,
                "do_prob": None,
                "observational_prob": obs_prob,
                "int_support": 0,
                "obs_support": len(obs_rows),
                "safety": safety,
            }

        # Discover candidate backdoor confounder variables separating interventional strata.
        conf_keys = []
        for edge_verb, confs in getattr(self.causal, "_learned_hazard_rules", []):
            if edge_verb == verb:
                conf_keys.extend(str(c) for c in confs if c not in conf_keys)
        if not conf_keys:
            # Find boolean/discrete variables present in interventional records with 2..4 distinct values.
            val_sets = defaultdict(set)
            for r in self._episodes:
                for k, v in (r.get("pre_features") or {}).items():
                    if len(val_sets[k]) <= 4:
                        val_sets[k].add(str(v))
            conf_keys = sorted(k for k, vs in val_sets.items() if 2 <= len(vs) <= 3 and k in (pre_features or {}))[:1]

        if conf_keys:
            strata_probs = {}
            matched_rows = [
                r for r in int_rows
                if all(str((r.get("pre_features") or {}).get(ck)) == str((pre_features or {}).get(ck)) for ck in conf_keys)
            ]
            for ck in conf_keys:
                by_val = defaultdict(list)
                for r in int_rows:
                    by_val[str((r.get("pre_features") or {}).get(ck, "<missing>"))].append(
                        1.0 if r.get("outcome_label") == target_outcome else 0.0
                    )
                for val, ys in by_val.items():
                    strata_probs[f"{ck}={val}"] = sum(ys) / len(ys)
            use_rows = matched_rows if matched_rows else int_rows
            do_prob = sum(1.0 if r.get("outcome_label") == target_outcome else 0.0 for r in use_rows) / len(use_rows)
            # Marginal ATE-style backdoor mean over confounder marginal distribution
            all_strata_rows = self._episodes
            tot_m = max(1, len(all_strata_rows))
            marginal_do = 0.0
            stratum_groups = defaultdict(list)
            for r in all_strata_rows:
                st_sig = tuple((ck, str((r.get("pre_features") or {}).get(ck, "<missing>"))) for ck in conf_keys)
                stratum_groups[st_sig].append(r)
            covered_w = 0.0
            for st_sig, s_rows in stratum_groups.items():
                i_match = [
                    r for r in int_rows
                    if all(str((r.get("pre_features") or {}).get(ck, "<missing>")) == val for ck, val in st_sig)
                ]
                if i_match:
                    w = len(s_rows) / tot_m
                    p_st = sum(1.0 if r.get("outcome_label") == target_outcome else 0.0 for r in i_match) / len(i_match)
                    marginal_do += w * p_st
                    covered_w += w
            backdoor_marginal = (marginal_do / covered_w) if covered_w > 0 else do_prob
            return {
                "status": "causal_identified",
                "verb": verb,
                "target_outcome": target_outcome,
                "do_prob": round(do_prob, 4),
                "backdoor_marginal_prob": round(backdoor_marginal, 4),
                "observational_prob": round(obs_prob, 4) if obs_prob is not None else None,
                "confounder_keys": conf_keys,
                "strata_probs": {k: round(v, 4) for k, v in strata_probs.items()},
                "int_support": len(int_rows),
                "obs_support": len(obs_rows),
                "safety": safety,
            }

        do_prob = sum(1.0 if r.get("outcome_label") == target_outcome else 0.0 for r in int_rows) / len(int_rows)
        return {
            "status": "interventional_empirical",
            "verb": verb,
            "target_outcome": target_outcome,
            "do_prob": round(do_prob, 4),
            "observational_prob": round(obs_prob, 4) if obs_prob is not None else None,
            "confounder_keys": [],
            "int_support": len(int_rows),
            "obs_support": len(obs_rows),
            "safety": safety,
        }

    def reset_hidden_belief(self, prior_p=0.5, persist_prob=None, domain_tag=None):
        """Reset dynamic POMDP hidden-state filter for a fresh episode."""
        stay = persist_prob if persist_prob is not None else (
            self._dom_hmm_stay.get(domain_tag, 0.99) if domain_tag is not None else 0.99
        )
        self._hmm_filter.reset(prior_p=prior_p, stay_prob=stay)
        return self._hmm_filter.belief

    def update_hidden_belief(self, pre_feats, action_or_verb, post_feats, transition_stay=None, dom_tag=None):
        """Propagate latent POMDP HMM posterior one step using learned context-conditioned emissions."""
        verb = extract_action_schema(str(action_or_verb))[0] if " " in str(action_or_verb) else str(action_or_verb)
        llr = self.signal_log_likelihood_ratio(pre_feats, verb, post_feats, dom_tag=dom_tag)
        return self._hmm_filter.update(llr, stay_prob=transition_stay)

    def hidden_belief(self):
        """Return current dynamic HMM latent probability P(Z_t = 1)."""
        return float(self._hmm_filter.belief)

    def hidden_state_entropy(self):
        """Return Shannon entropy in bits of current dynamic HMM hidden-state belief."""
        return _binary_entropy(self._hmm_filter.belief)

    def _induce_macro_options(self):
        """Discover temporally abstracted SMDP macro options across recurring solved trajectories."""
        counts = defaultdict(lambda: {"hits": 0, "rew_sum": 0.0, "solved_hits": 0, "reqs": [], "effs": [], "dom": None})
        solved_eps = [ep for ep in self._ep_raw_sequences if ep.get("solved") and len(ep.get("steps", [])) >= 2]
        for ep in solved_eps:
            steps = ep["steps"]
            dom = ep.get("domain_tag")
            n = len(steps)
            for span in (2, 3, 4):
                if n < span:
                    continue
                for i in range(n - span + 1):
                    win = steps[i : i + span]
                    if any(w[4] in _HAZARD_OUTCOMES for w in win):
                        continue
                    acts = tuple(w[0] for w in win)
                    first_pre = win[0][1]
                    last_eff = {}
                    for w in win:
                        last_eff.update(w[2])
                    if not last_eff and win[-1][4] != "solved":
                        continue
                    rec = counts[(dom, acts)]
                    rec["hits"] += 1
                    rec["dom"] = dom
                    rec["rew_sum"] += sum(w[3] for w in win)
                    if win[-1][4] == "solved":
                        rec["solved_hits"] += 1
                    rec["reqs"].append({
                        k: str(v) for k, v in first_pre.items()
                        if str(v) in ("True", "False") or any(k in dmap for dmap in self._op_deltas.values())
                    })
                    rec["effs"].append(last_eff)

        macros = []
        for (dom, acts), meta in sorted(counts.items(), key=lambda kv: (-kv[1]["solved_hits"], -kv[1]["hits"], kv[0])):
            if meta["hits"] < 2:
                continue
            # Intersect preconditions common to all executions of this macro option.
            req_common = {}
            if meta["reqs"]:
                for k, v in meta["reqs"][0].items():
                    if all(r.get(k) == v for r in meta["reqs"][1:]):
                        req_common[k] = v
            eff_common = {}
            if meta["effs"]:
                for k, v in meta["effs"][0].items():
                    if all(e.get(k) == v for e in meta["effs"][1:]):
                        eff_common[k] = v
            macros.append({
                "actions": acts,
                "length": len(acts),
                "domain_tag": dom,
                "entry_req": tuple(sorted(req_common.items())),
                "exit_eff": tuple(sorted(eff_common.items())),
                "hits": meta["hits"],
                "solved_hits": meta["solved_hits"],
                "mean_reward": meta["rew_sum"] / meta["hits"],
            })
        self._macro_transitions = macros[:32]
        return self._macro_transitions

    def plan_rollout_efe(
        self,
        state_feats,
        legal_actions,
        horizon=8,
        beam_width=12,
        is_learning=True,
        epistemic_scale=1.0,
        risk_penalty=200.0,
        dom_tag=None,
        visited_actions=(),
        causal_model=None,
    ):
        """Hierarchical SMDP + stochastic continuous/discrete rollout beam planner minimizing Expected Free Energy."""
        if not legal_actions or self._is_latent_domain(legal_actions=legal_actions):
            return None
        c_model = causal_model or self.causal
        legal_set = set(legal_actions)
        cur_dom = dom_tag if dom_tag is not None else _feat_domain_tag(state_feats)

        # Require either multi-step operator experience or trained continuous dynamics before overriding base explorer.
        has_model = bool(self._operator_transitions or self._macro_transitions or self._cont_dynamics._verbs)
        if not has_model:
            return None

        start_map = {str(k): str(v) for k, v in (state_feats or {}).items()}
        visited_set = set(visited_actions or ())

        def _predict_next_and_score(feats_map, act, step_idx):
            verb, roles = extract_action_schema(act)
            safety = c_model.verify_action_safety(feats_map, verb) if c_model else {"status": "unknown"}
            haz_emp = self.empirical_hazard_risk(verb, feats_map)
            if safety.get("status") == "unsafe" or haz_emp >= 0.45:
                return None
            warn_pen = haz_emp * risk_penalty if safety.get("status") == "unknown" and haz_emp > 0.0 else 0.0

            exp_rew = self.expected_operator_reward(act, feats_map)
            # Check learned solved termination reliability cleanly.
            sol_bonus = 0.0
            for (op_act, req, _), meta in self._operator_transitions.items():
                if op_act != act:
                    continue
                if all(feats_map.get(rk) == rv for rk, rv in req):
                    hits = max(1, int(meta.get("hits", 1)))
                    s_hits = int(meta.get("solved_hits", 0))
                    if s_hits >= 1 and (s_hits / hits) >= 0.5:
                        sol_bonus = max(sol_bonus, 80.0 * (s_hits / hits))

            # Continuous dynamics step + epistemic uncertainty estimate
            cont = self.predict_continuous(feats_map, verb)
            epi_bonus = 0.0
            nxt_feats = dict(feats_map)
            if cont is not None:
                epi_bonus = 2.0 * epistemic_scale * float(cont.get("total_epistemic_std", 0.0)) if is_learning else -0.5 * float(cont.get("total_epistemic_std", 0.0))
                for ck, mu_v in cont["mean_next"].items():
                    nxt_feats[ck] = f"{mu_v:.4f}"

            # Discrete transition prediction: honor learned precondition rules strictly before unconditional delta fallback.
            act_rules = [
                (req, eff, meta)
                for (op_act, req, eff), meta in self._operator_transitions.items()
                if op_act == act
            ]
            matched_rules = [
                (req, eff, meta)
                for req, eff, meta in act_rules
                if all(feats_map.get(rk) == rv for rk, rv in req)
            ]
            if matched_rules:
                _, best_eff, _ = max(matched_rules, key=lambda rm: (int(rm[2].get("solved_hits", 0)), int(rm[2].get("hits", 1))))
                for ek, ev in best_eff:
                    if ek not in (cont["mean_next"] if cont else {}):
                        nxt_feats[ek] = str(ev)
                if is_learning and self.state_action_experience_count(act, feats_map) == 0:
                    epi_bonus += 6.0 * epistemic_scale
            elif act_rules:
                # Preconditions known for `act` did not hold in `feats_map` -> no state change unless continuous physics predicts one.
                if is_learning and self.state_action_experience_count(act, feats_map) == 0:
                    epi_bonus += 1.0 * epistemic_scale
            else:
                branches = self.simulate_outcomes(feats_map, act)
                if branches:
                    top_prob, top_branch = max(branches, key=lambda pb: pb[0])
                    for bk, bv in top_branch.items():
                        if bk not in (cont["mean_next"] if cont else {}):
                            nxt_feats[bk] = str(bv)
                    if is_learning and self.state_action_experience_count(act, feats_map) == 0:
                        epi_bonus += 6.0 * epistemic_scale
                elif is_learning and self.verb_experience_count(verb, domain_tag=cur_dom) < 3:
                    epi_bonus += 4.5 * epistemic_scale

            repeat_pen = -3.0 if (step_idx == 0 and act in visited_set and not sol_bonus and exp_rew <= 0.1) else 0.0
            gamma = 0.92 ** step_idx
            step_val = gamma * (exp_rew + sol_bonus + epi_bonus + repeat_pen - warn_pen)
            return step_val, nxt_feats, (sol_bonus > 0.0)

        # Seed beam with applicable primitives AND SMDP hierarchical macro-options.
        beam = []
        # Priority item: (-score, tie_idx, depth_used, first_act, used_macro, solved_reached, feats_map, step_epi)
        tie = 0
        for act in sorted(legal_actions):
            res = _predict_next_and_score(start_map, act, 0)
            if res is None:
                continue
            s_val, nxt_m, is_sol = res
            tie += 1
            beam.append((s_val, tie, 1, act, False, is_sol, nxt_m, 0.0))

        # Apply matching SMDP hierarchical macro-options whose preconditions hold at state `start_map`
        for macro in self._macro_transitions:
            if cur_dom and macro.get("domain_tag") and macro["domain_tag"] != cur_dom:
                continue
            acts = macro["actions"]
            if not acts or acts[0] not in legal_set or len(acts) > int(horizon):
                continue
            if not all(start_map.get(rk) == rv for rk, rv in macro["entry_req"]):
                continue
            cur_m = dict(start_map)
            tot_s = 0.0
            aborted = False
            reached_sol = False
            for idx_m, m_act in enumerate(acts):
                step_r = _predict_next_and_score(cur_m, m_act, idx_m)
                if step_r is None:
                    aborted = True
                    break
                sv, cur_m, sol_hit = step_r
                tot_s += sv
                if sol_hit:
                    reached_sol = True
            if not aborted:
                for ek, ev in macro["exit_eff"]:
                    cur_m[ek] = ev
                # Macro compression bonus rewards hierarchically consistent multi-step skills.
                tot_s += 0.5 * macro["length"] + (10.0 * macro["solved_hits"] / max(1, macro["hits"]))
                tie += 1
                beam.append((tot_s, tie, len(acts), acts[0], True, reached_sol, cur_m, 0.0))

        if not beam:
            return None

        beam.sort(key=lambda item: (-item[0], item[2], item[3]))
        beam = beam[: max(2, int(beam_width))]

        # Expand non-terminal branches up to horizon using learned transition operators.
        cand_ops = sorted({k[0] for k in self._operator_transitions} | set(legal_actions))
        best_result = beam[0]
        frontier = list(beam)
        for _step in range(1, int(horizon)):
            nxt_frontier = []
            for score, _, depth, first_act, used_macro, sol_flag, cur_m, epi_acc in frontier:
                if sol_flag or depth >= int(horizon):
                    nxt_frontier.append((score, tie, depth, first_act, used_macro, sol_flag, cur_m, epi_acc))
                    continue
                expanded_any = False
                for op_act in cand_ops:
                    res = _predict_next_and_score(cur_m, op_act, depth)
                    if res is None:
                        continue
                    sv, nxt_m, is_sol = res
                    if nxt_m == cur_m and not is_sol:
                        continue
                    expanded_any = True
                    tie += 1
                    cand_tuple = (score + sv, tie, depth + 1, first_act, used_macro, is_sol, nxt_m, epi_acc)
                    nxt_frontier.append(cand_tuple)
                    if cand_tuple[0] > best_result[0]:
                        best_result = cand_tuple
                if not expanded_any:
                    nxt_frontier.append((score, tie, depth, first_act, used_macro, sol_flag, cur_m, epi_acc))
            if not nxt_frontier:
                break
            nxt_frontier.sort(key=lambda item: (-item[0], item[2], item[3]))
            frontier = nxt_frontier[: max(2, int(beam_width))]
            if frontier[0][0] > best_result[0]:
                best_result = frontier[0]

        if best_result[2] <= 1 and not best_result[5] and not self._cont_dynamics._verbs:
            return None
        return {
            "action": best_result[3],
            "score": round(float(best_result[0]), 4),
            "horizon": int(best_result[2]),
            "used_macro": bool(best_result[4]),
            "solved_projected": bool(best_result[5]),
        }

    def imagine_rollouts(self, max_rollouts=16, horizon=6, max_epistemic_std=1.25, rng_seed=29):
        """Generate uncertainty-gated Dyna rollouts WITHOUT mutating _episodes or HypothesisEngine.n_eff."""
        if not self._ep_raw_sequences:
            return []
        rng = Rng(rng_seed)
        known_acts = sorted({k[0] for k in self._operator_transitions})
        if not known_acts:
            known_acts = sorted({s[0] for ep in self._ep_raw_sequences for s in ep.get("steps", [])})
        if not known_acts:
            return []

        imagined = []
        pool_starts = []
        for ep in self._ep_raw_sequences:
            for st in ep.get("steps", []):
                if st[4] not in _HAZARD_OUTCOMES and st[4] != "solved":
                    pool_starts.append((ep.get("domain_tag"), st[1]))
        if not pool_starts:
            return []

        for _ in range(int(max_rollouts)):
            dom_tag, cur_feats = rng.choice(pool_starts)
            cur_map = {str(k): str(v) for k, v in (cur_feats or {}).items()}
            for _step in range(int(horizon)):
                act = rng.choice(known_acts)
                verb = extract_action_schema(act)[0]
                if self.verb_experience_count(verb, domain_tag=dom_tag) < 2:
                    break
                safety = self.causal.verify_action_safety(cur_map, verb)
                cont = self.predict_continuous(cur_map, verb)
                epi_std = float(cont["total_epistemic_std"]) if cont is not None else 0.0
                # Anti-hallucination cutoff: abort rollout immediately when epistemic uncertainty spikes!
                if epi_std > float(max_epistemic_std):
                    break

                nxt_map = self.simulate_step(cur_map, act)
                if cont is not None:
                    for ck, mu in cont["mean_next"].items():
                        nxt_map[ck] = f"{mu:.4f}"
                pred_rew = self.expected_operator_reward(act, cur_map)
                haz_prob = self.empirical_hazard_risk(verb, cur_map)
                is_safe = safety.get("status") != "unsafe" and haz_prob < 0.35
                if not is_safe:
                    pred_rew = min(pred_rew, -20.0)
                imagined.append({
                    "domain_tag": dom_tag,
                    "pre_features": cur_map,
                    "action": act,
                    "action_schema": verb,
                    "post_features": nxt_map,
                    "pred_reward": round(float(pred_rew), 4),
                    "epistemic_std": round(epi_std, 4),
                    "safe": bool(is_safe),
                })
                if not is_safe:
                    break
                cur_map = nxt_map
        self._imagined_count += len(imagined)
        return imagined

    def plan_contingency_tree(self, state_feats, legal_actions, horizon=4, max_branches=3, gamma=0.92):
        """Build an AND-OR conditional contingency policy tree over stochastic `simulate_outcomes` branches."""
        if not legal_actions:
            raise ValueError("legal_actions must be non-empty")
        cur_map = {str(k): str(v) for k, v in (state_feats or {}).items()}
        h_lim = max(1, int(horizon))
        b_lim = max(1, int(max_branches))
        memo = {}

        def _solve(feats_map, depth):
            sig = (tuple(sorted(feats_map.items())), depth)
            if sig in memo:
                return memo[sig]
            if depth <= 0:
                return {"action": None, "expected_value": 0.0, "branches": {}}

            best_act = None
            best_ev = -1e18
            best_branches = {}
            for act in sorted(legal_actions):
                verb = extract_action_schema(act)[0]
                haz = self.empirical_hazard_risk(verb, feats_map)
                if haz >= 0.45:
                    continue
                exp_rew = self.expected_operator_reward(act, feats_map) - haz * 150.0
                act_rules = [
                    (req, eff, meta)
                    for (op_act, req, eff), meta in self._operator_transitions.items()
                    if op_act == act
                ]
                if act_rules and not any(all(feats_map.get(rk) == rv for rk, rv in req) for req, _, _ in act_rules):
                    continue
                branches = self.simulate_outcomes(feats_map, act)
                if not branches:
                    ev = exp_rew
                    sub_map = {}
                else:
                    top_b = sorted(branches, key=lambda pb: -pb[0])[:b_lim]
                    p_norm = sum(p for p, _ in top_b) or 1.0
                    ev = exp_rew
                    sub_map = {}
                    for p, delta in top_b:
                        prob = p / p_norm
                        nxt = dict(feats_map)
                        for dk, dv in delta.items():
                            nxt[str(dk)] = str(dv)
                        is_terminal = str(delta.get("solved", "")).lower() == "true" or str(delta.get("destroyed", "")).lower() == "true"
                        if is_terminal or depth == 1:
                            child = {"action": None, "expected_value": 0.0, "branches": {}}
                        else:
                            child = _solve(nxt, depth - 1)
                        ev += float(gamma) * prob * child["expected_value"]
                        bkey = ",".join(f"{k}={v}" for k, v in sorted(delta.items()) if str(feats_map.get(k)) != str(v)) or "noop"
                        sub_map[bkey] = {"prob": round(prob, 4), "subtree": child}
                if ev > best_ev:
                    best_ev = ev
                    best_act = act
                    best_branches = sub_map

            res = {
                "action": best_act if best_act is not None else sorted(legal_actions)[0],
                "expected_value": round(float(best_ev if best_act is not None else -150.0), 6),
                "branches": best_branches,
            }
            memo[sig] = res
            return res

        return _solve(cur_map, h_lim)

    def plan_mcts_uct(self, state_feats, legal_actions, horizon=8, n_simulations=120, exploration_c=1.414, gamma=0.92, seed=17):
        """Monte Carlo Tree Search (UCT) over stochastic `simulate_outcomes` branches for decisions under uncertainty."""
        if not legal_actions:
            raise ValueError("legal_actions must be non-empty")
        from marrow.core.rng import Rng

        rng = Rng(int(seed))
        root_map = {str(k): str(v) for k, v in (state_feats or {}).items()}
        root_sig = tuple(sorted(root_map.items()))
        acts = sorted(legal_actions)
        n_sims = max(1, int(n_simulations))
        h_lim = max(1, int(horizon))
        c_uct = float(exploration_c)

        # Tree stats indexed by (state_sig, action)
        node_visits = defaultdict(int)
        sa_visits = defaultdict(int)
        sa_value = defaultdict(float)

        def _valid_acts(fmap):
            out = []
            for act in acts:
                verb = extract_action_schema(act)[0]
                if self.empirical_hazard_risk(verb, fmap) >= 0.45:
                    continue
                act_rules = [req for (op_act, req, _), _ in self._operator_transitions.items() if op_act == act]
                if act_rules and not any(all(fmap.get(rk) == rv for rk, rv in req) for req in act_rules):
                    continue
                out.append(act)
            return out or acts

        def _step_sample(fmap, act):
            verb = extract_action_schema(act)[0]
            haz = self.empirical_hazard_risk(verb, fmap)
            rew = self.expected_operator_reward(act, fmap) - haz * 150.0
            branches = self.simulate_outcomes(fmap, act)
            if not branches:
                return dict(fmap), rew, False
            probs = [p for p, _ in branches]
            chosen = rng.weighted(branches, probs)[1]
            nxt = dict(fmap)
            for dk, dv in chosen.items():
                nxt[str(dk)] = str(dv)
            done = str(chosen.get("solved", "")).lower() == "true" or str(chosen.get("destroyed", "")).lower() == "true"
            return nxt, rew, done

        for _ in range(n_sims):
            cur = dict(root_map)
            cur_sig = root_sig
            path = []
            rewards = []
            for _d in range(h_lim):
                avail = _valid_acts(cur)
                unvisited = [a for a in avail if sa_visits[(cur_sig, a)] == 0]
                if unvisited:
                    act = unvisited[0]
                    nxt, rew, done = _step_sample(cur, act)
                    path.append((cur_sig, act))
                    rewards.append(rew)
                    cur = nxt
                    cur_sig = tuple(sorted(cur.items()))
                    # Random rollout from newly expanded leaf
                    disc = float(gamma)
                    roll_ret = 0.0
                    if not done:
                        for _r in range(h_lim - len(path)):
                            r_act = rng.choice(_valid_acts(cur))
                            cur, r_rew, r_done = _step_sample(cur, r_act)
                            roll_ret += disc * r_rew
                            disc *= float(gamma)
                            if r_done:
                                break
                    rewards[-1] += roll_ret
                    break
                n_tot = max(1, node_visits[cur_sig])
                act = max(
                    avail,
                    key=lambda a: (sa_value[(cur_sig, a)] / sa_visits[(cur_sig, a)]) + c_uct * math.sqrt(math.log(n_tot) / sa_visits[(cur_sig, a)]),
                )
                nxt, rew, done = _step_sample(cur, act)
                path.append((cur_sig, act))
                rewards.append(rew)
                cur = nxt
                cur_sig = tuple(sorted(cur.items()))
                if done:
                    break

            g_ret = 0.0
            for (s_sig, act), rw in reversed(list(zip(path, rewards))):
                g_ret = rw + float(gamma) * g_ret
                node_visits[s_sig] += 1
                sa_visits[(s_sig, act)] += 1
                sa_value[(s_sig, act)] += g_ret

        root_avail = _valid_acts(root_map)
        best_act = max(
            root_avail,
            key=lambda a: (
                sa_visits[(root_sig, a)],
                (sa_value[(root_sig, a)] / sa_visits[(root_sig, a)]) if sa_visits[(root_sig, a)] > 0 else -1e18,
            ),
        )
        v_cnt = sa_visits[(root_sig, best_act)]
        return {
            "action": best_act,
            "q_value": round((sa_value[(root_sig, best_act)] / v_cnt) if v_cnt > 0 else 0.0, 6),
            "visits": v_cnt,
            "sim_count": n_sims,
        }

    def plan_htn(self, state_feats, legal_actions, max_depth=16):
        """Hierarchical Task Network (HTN) means-ends backward subgoal decomposition over learned operators."""
        if self._is_latent_domain(legal_actions=legal_actions) or not self._operator_transitions:
            return None
        legal_set = set(legal_actions)
        legal_verbs = {extract_action_schema(a)[0] for a in legal_actions}

        solve_ops = [
            (op_act, req, meta)
            for (op_act, req, _), meta in sorted(self._operator_transitions.items())
            if (op_act in legal_set or extract_action_schema(op_act)[0] in legal_verbs)
            and int(meta.get("solved_hits", 0)) >= 1
            and int(meta.get("solved_hits", 0)) / max(1, int(meta.get("hits", 1))) >= 0.5
        ]
        if not solve_ops:
            return None

        # Index operators by effect (k, v) -> list of (op_act, req, eff), scoped to current domain verbs.
        by_eff = defaultdict(list)
        for (op_act, req, eff), meta in sorted(self._operator_transitions.items()):
            if int(meta.get("solved_hits", 0)) == 0 and (
                op_act in legal_set or extract_action_schema(op_act)[0] in legal_verbs
            ):
                for kv in eff:
                    by_eff[kv].append((op_act, req, eff))

        calls = 0

        def _achieve_all(cur_map, goals, depth, active_goals):
            nonlocal calls
            calls += 1
            if calls > 512 or depth > int(max_depth):
                return None, cur_map
            plan = []
            sim_map = dict(cur_map)
            for gk, gv in goals:
                if str(sim_map.get(gk)) == str(gv):
                    continue
                if (gk, gv) in active_goals:
                    return None, cur_map
                cands = by_eff.get((gk, gv), [])
                if not cands:
                    return None, cur_map
                solved_sub = False
                for op_act, req, eff in cands:
                    sub_plan, nxt_map = _achieve_all(sim_map, req, depth + 1, active_goals | {(gk, gv)})
                    if sub_plan is None:
                        continue
                    nxt_map = dict(nxt_map)
                    for ek, ev in eff:
                        nxt_map[ek] = ev
                    plan.extend(sub_plan)
                    plan.append(op_act)
                    sim_map = nxt_map
                    solved_sub = True
                    break
                if not solved_sub:
                    return None, cur_map
            if all(str(sim_map.get(gk)) == str(gv) for gk, gv in goals):
                return plan, sim_map
            return None, cur_map

        start_map = {str(k): str(v) for k, v in (state_feats or {}).items()}
        from itertools import permutations

        for goal_act, goal_req, _ in solve_ops:
            orderings = [goal_req]
            if 2 <= len(goal_req) <= 4:
                orderings = [goal_req] + [p for p in permutations(goal_req) if p != goal_req]
            elif len(goal_req) > 4:
                orderings.append(tuple(reversed(goal_req)))
            for ord_req in orderings:
                sub_plan, final_map = _achieve_all(start_map, ord_req, 0, frozenset())
                if sub_plan is not None and all(str(final_map.get(gk)) == str(gv) for gk, gv in goal_req):
                    full = sub_plan + [goal_act]
                    if full and full[0] in legal_set:
                        return full
        return None
