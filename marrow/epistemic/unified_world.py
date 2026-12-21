"""Unified Factored Structural Transition, Markov-Blanket Sensor-MI, and Causal World Model. Contract: contracts/epistemic/unified_world.md"""

import math
from collections import defaultdict

from marrow.epistemic.abstraction import MDLAbstractor
from marrow.epistemic.causal import CausalModel
from marrow.epistemic.hypotheses import HypothesisEngine, _obs_domain_tag, extract_action_schema, extract_factored_features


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
    ):
        """Ingest one completed trajectory to update transitions, sensors, and alignments."""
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
        for idx, step in enumerate(trajectory):
            verb = step["action_schema"]
            _, roles = extract_action_schema(step["action"])
            target = roles.get("target") or ""
            pre_obs = step.get("pre_obs") or {}
            step_ents = pre_obs.get("entities", {}) if isinstance(pre_obs, dict) else getattr(pre_obs, "entities", {})
            step_dom = _obs_domain_tag(step_ents)
            pre = step.get("pre_features", {})
            post = step.get("post_features", {})
            outcome = step["outcome_label"]

            if update_hypotheses:
                self.hypotheses.observe_transition(
                    step["pre_obs"],
                    step["action"],
                    outcome,
                    episode_id=episode_id,
                    is_intervention=True,
                    tick=idx,
                )
            pre_with_arg = {**pre, **({"action.arg": roles["arg"]} if "arg" in roles else {})}
            self._episodes.append({
                "episode_id": episode_id,
                "domain_tag": step_dom,
                "action_schema": verb,
                "pre_features": pre_with_arg,
                "outcome_label": outcome,
                "is_intervention": True,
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
        return {"abstractions": abstractions, "causal_edges": causal_edges}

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
            if len(non_static) >= 2:
                exact_unmutated = [
                    r for r in dec_rows
                    if all(str(r.get("pre_features", {}).get(k)) == str(cur_feats.get(k)) for k in non_static)
                ]
                if exact_unmutated:
                    s_u = sum(1 for r in exact_unmutated if r.get("outcome_label") == "solved")
                    w_u = sum(1 for r in exact_unmutated if r.get("outcome_label") == "wrong_submission")
                    if w_u >= 1 and s_u == 0:
                        return -90.0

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
        """Estimate marginal hazard probability for `(verb, pre_features)` across episodes ignoring surface clutter."""
        haz_outcomes = ("destroyed", "terminal_failure", "fatal", "hazard", "ruptured")
        rows = [r for r in self._episodes if r.get("action_schema") == verb]
        if not rows:
            return 0.0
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

    def plan_horizon_k(self, state_feats, legal_actions, horizon=6):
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

        from collections import deque
        queue = deque([(start, [])])
        visited = {start}
        expansions = 0
        while queue and expansions < 512:
            cur_items, path = queue.popleft()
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
                if nxt_items not in visited:
                    visited.add(nxt_items)
                    queue.append((nxt_items, path + [op_act]))
                    expansions += 1
        return None
