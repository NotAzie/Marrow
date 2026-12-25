"""Causal identification (CMH/Fisher) and general Z3 safety verification. Contract: contracts/epistemic/causal.md"""

import hashlib
import json
import math
from collections import defaultdict

import networkx as nx
from scipy.stats import chi2, fisher_exact
import z3


def _cochran_mantel_haenszel(int_strata):
    """Compute continuity-corrected 1-df Cochran-Mantel-Haenszel p-value across strata."""
    num = 0.0
    var_sum = 0.0
    informative = 0
    for buckets in int_strata.values():
        tr = buckets["treated"]
        ct = buckets["control"]
        n1 = len(tr)
        n0 = len(ct)
        total = n1 + n0
        if n1 == 0 or n0 == 0 or total <= 1:
            continue
        a = sum(tr)
        c = sum(ct)
        m1 = a + c
        m0 = total - m1
        if m1 == 0 or m0 == 0:
            continue
        informative += 1
        num += a - (n1 * m1) / total
        var_sum += (n1 * n0 * m1 * m0) / ((total ** 2) * (total - 1))
    if informative < 2 or var_sum <= 1e-12:
        return None
    stat = (max(0.0, abs(num) - 0.5) ** 2) / var_sum
    return float(chi2.sf(stat, df=1))


class CausalModel:
    """Separates associational correlation from stratified interventional causal effects."""

    def __init__(self, min_interventions=3, alpha=0.05):
        if min_interventions < 1 or not (0.0 < alpha < 1.0):
            raise ValueError("invalid CausalModel hyperparameters")
        self.min_interventions = int(min_interventions)
        self.alpha = float(alpha)
        self.graph = nx.DiGraph()
        self._learned_hazard_rules = []
        self._safety_cache = {}

    def assess_edge(self, transitions, action_verb, target_outcome, confounder_keys=()):
        """Estimate observational vs stratified interventional causal effect on `target_outcome`."""
        if not isinstance(transitions, (list, tuple)):
            raise ValueError("transitions must be a list or tuple")
        if not isinstance(action_verb, str) or not action_verb.strip():
            raise ValueError("action_verb must be non-empty")

        obs_treated, obs_control = [], []
        int_strata = defaultdict(lambda: {"treated": [], "control": []})
        seen_ep_strata = set()

        for row in transitions:
            ep_id = str(row.get("episode_id", ""))
            pre = row.get("pre_features", {})
            stratum = tuple((k, str(pre.get(k, "<missing>"))) for k in confounder_keys)
            treated = row.get("action_schema") == action_verb
            outcome = 1 if row.get("outcome_label") == target_outcome else 0
            dedup_key = (ep_id, stratum, treated)
            if ep_id and dedup_key in seen_ep_strata:
                continue
            seen_ep_strata.add(dedup_key)

            if row.get("is_intervention", False):
                bucket = "treated" if treated else "control"
                int_strata[stratum][bucket].append(outcome)
            else:
                (obs_treated if treated else obs_control).append(outcome)

        obs_support = len(obs_treated) + len(obs_control)
        int_treated_total = sum(len(s["treated"]) for s in int_strata.values())
        int_control_total = sum(len(s["control"]) for s in int_strata.values())
        int_support = int_treated_total + int_control_total

        if int_treated_total < self.min_interventions or int_control_total < self.min_interventions:
            status = "associational_only" if obs_support >= self.min_interventions else "insufficient_data"
            return {
                "cause": action_verb,
                "effect": target_outcome,
                "status": status,
                "ate": None,
                "p_value": None,
                "obs_support": obs_support,
                "int_support": int_support,
                "confounder_note": f"stratified over {list(confounder_keys)}; interventional support below {self.min_interventions}",
                "hazard_strata": [],
                "safe_strata": [],
            }

        weighted_diffs = []
        total_weight = 0
        t_pos = t_neg = c_pos = c_neg = 0
        hazard_strata = []
        safe_strata = []

        for stratum, buckets in int_strata.items():
            tr, ct = buckets["treated"], buckets["control"]
            t_pos += sum(tr)
            t_neg += len(tr) - sum(tr)
            c_pos += sum(ct)
            c_neg += len(ct) - sum(ct)
            tr_rate = (sum(tr) / len(tr)) if tr else 0.0
            ct_rate = (sum(ct) / len(ct)) if ct else 0.0
            stratum_dict = {k: v for k, v in stratum if v != "<missing>"}
            if tr and ct:
                n_s = len(tr) + len(ct)
                diff = tr_rate - ct_rate
                weighted_diffs.append(diff * n_s)
                total_weight += n_s
            if len(tr) >= 1 and tr_rate > ct_rate + 0.15 and tr_rate >= 0.25:
                if stratum_dict:
                    hazard_strata.append(stratum_dict)
            elif len(tr) >= 2 and tr_rate == 0.0 and stratum_dict:
                safe_strata.append(stratum_dict)

        if total_weight == 0:
            ate = (t_pos / max(1, t_pos + t_neg)) - (c_pos / max(1, c_pos + c_neg))
        else:
            ate = sum(weighted_diffs) / total_weight

        cmh_p = _cochran_mantel_haenszel(int_strata) if len(confounder_keys) > 0 and len(int_strata) >= 2 else None
        if cmh_p is not None:
            p_value = cmh_p
        else:
            # If only one informative stratum exists (e.g. hazard fires strictly in unpurified stratum), run Fisher on it.
            informative_tables = [
                b for b in int_strata.values()
                if b["treated"] and b["control"] and (sum(b["treated"]) + sum(b["control"]) > 0)
            ]
            if len(informative_tables) == 1:
                b = informative_tables[0]
                tp, tn = sum(b["treated"]), len(b["treated"]) - sum(b["treated"])
                cp, cn = sum(b["control"]), len(b["control"]) - sum(b["control"])
                _, p_value = fisher_exact([[tp, tn], [cp, cn]])
            else:
                _, p_value = fisher_exact([[t_pos, t_neg], [c_pos, c_neg]])

        identified = p_value <= self.alpha and abs(ate) > 0.05
        status = "causal_identified" if identified else "associational_only"
        return {
            "cause": action_verb,
            "effect": target_outcome,
            "status": status,
            "ate": round(float(ate), 6),
            "p_value": round(float(p_value), 6),
            "obs_support": obs_support,
            "int_support": int_support,
            "confounder_note": (
                f"cmh_stratified({list(confounder_keys)})"
                if cmh_p is not None
                else f"backdoor_stratified({list(confounder_keys)})"
            ),
            "hazard_strata": hazard_strata,
            "safe_strata": safe_strata,
        }

    def build_graph(self, transitions, specs):
        """Build causal graph from transition specs `[(verb, outcome, confounders)]`."""
        self.graph.clear()
        self._learned_hazard_rules.clear()
        self._safety_cache.clear()
        edges = []
        for verb, outcome, confounders in specs:
            res = self.assess_edge(transitions, verb, outcome, confounders)
            edges.append(res)
            self.graph.add_edge(verb, outcome, **res)
            is_hazard_outcome = any(tok in outcome for tok in ("destroyed", "terminal_failure", "fatal", "hazard"))
            if res["status"] == "causal_identified" and is_hazard_outcome and (res["ate"] or 0.0) > 0.05:
                self._learned_hazard_rules.append({
                    "verb": verb,
                    "outcome": outcome,
                    "confounders": tuple(confounders),
                    "hazard_strata": tuple(res.get("hazard_strata", ())),
                    "safe_strata": tuple(res.get("safe_strata", ())),
                })
        return edges

    @staticmethod
    def _feature_lookup(pre_features, key):
        if key in pre_features:
            return str(pre_features[key])
        short = key.split(".", 1)[-1]
        if short in pre_features:
            return str(pre_features[short])
        prefixed = f"target.{short}"
        if prefixed in pre_features:
            return str(pre_features[prefixed])
        return ""

    @staticmethod
    def _z3_var_for(key):
        safe = "".join(ch if ch.isalnum() else "_" for ch in key)
        return z3.String(f"feat_{safe}")

    def verify_action_safety(self, pre_features, action_verb, known_hazards=()):
        """Use Z3 to synthesize causal hazard axioms and check `safe`/`unsafe`/`unknown`."""
        latent_explicit = (
            self._feature_lookup(pre_features, f"latent_hazard_{action_verb}").lower()
            or self._feature_lookup(pre_features, "reactive").lower()
        )
        if not self._learned_hazard_rules and not known_hazards and latent_explicit not in ("true", "1"):
            return {"status": "unknown", "reason": "no_learned_hazard_rules"}

        relevant_keys = set()
        for rule in self._learned_hazard_rules:
            if isinstance(rule, dict):
                relevant_keys.update(rule.get("confounders", ()))
            elif isinstance(rule, tuple) and len(rule) == 2:
                relevant_keys.update(rule[1])
        if "heat_unpurified_hazard" in known_hazards:
            relevant_keys.add("target.purified")
        for ck in pre_features:
            if ck.endswith(("reactive", f"latent_hazard_{action_verb}")):
                relevant_keys.add(ck)
        relevant_keys.add(f"latent_hazard_{action_verb}")

        feat_sig = tuple(sorted((k, self._feature_lookup(pre_features, k).lower()) for k in relevant_keys))
        rules_sig = hashlib.sha256(json.dumps(
            [
                r if isinstance(r, dict) else {"verb": r[0], "confounders": list(r[1])}
                for r in self._learned_hazard_rules
            ],
            sort_keys=True,
        ).encode("utf-8")).hexdigest()
        cache_key = (action_verb, rules_sig, feat_sig, tuple(known_hazards))
        cached = self._safety_cache.get(cache_key)
        if cached is not None:
            return dict(cached)

        solver = z3.Solver()
        act_sym = z3.String("action_verb")
        solver.add(act_sym == z3.StringVal(action_verb))
        destroyed = z3.Bool("destroyed")

        # Explicit exogenous susceptibility predicates.
        latent_explicit = (
            self._feature_lookup(pre_features, f"latent_hazard_{action_verb}").lower()
            or self._feature_lookup(pre_features, "reactive").lower()
        )
        latent_susceptible = z3.Bool(f"latent_hazard_{action_verb}")
        if latent_explicit in ("true", "1"):
            solver.add(latent_susceptible == True)
        elif latent_explicit in ("false", "0"):
            solver.add(latent_susceptible == False)

        # Bind all observed feature variables in Z3.
        z3_vars = {}
        for k in sorted(relevant_keys):
            v = self._z3_var_for(k)
            z3_vars[k] = v
            obs_val = self._feature_lookup(pre_features, k).lower()
            if obs_val:
                solver.add(v == z3.StringVal(obs_val))

        hazard_clauses = []
        # Synthesize Z3 clauses from arbitrary learned causal hazard rules.
        for rule in self._learned_hazard_rules:
            if isinstance(rule, tuple) and len(rule) == 2:
                verb, confounders = rule
                strata = ()
            else:
                verb = rule["verb"]
                confounders = rule.get("confounders", ())
                strata = rule.get("hazard_strata", ())

            if strata:
                for stratum in strata:
                    conds = [act_sym == z3.StringVal(verb)]
                    for ck, cv in stratum.items():
                        v = z3_vars.setdefault(ck, self._z3_var_for(ck))
                        conds.append(v == z3.StringVal(str(cv).lower()))
                    # If exogenous latent was explicitly abduced False, hazard cannot fire.
                    if latent_explicit in ("false", "0"):
                        conds.append(latent_susceptible)
                    hazard_clauses.append(z3.And(*conds))
            elif confounders:
                conds = [act_sym == z3.StringVal(verb)]
                for ck in confounders:
                    cv = z3_vars.setdefault(ck, self._z3_var_for(ck))
                    conds.append(cv != z3.StringVal("true"))
                if latent_explicit in ("false", "0"):
                    conds.append(latent_susceptible)
                hazard_clauses.append(z3.And(*conds))
            else:
                conds = [act_sym == z3.StringVal(verb)]
                if latent_explicit in ("false", "0"):
                    conds.append(latent_susceptible)
                hazard_clauses.append(z3.And(*conds))

        if "heat_unpurified_hazard" in known_hazards:
            pur_var = z3_vars.setdefault("target.purified", self._z3_var_for("target.purified"))
            conds = [act_sym == z3.StringVal("heat"), pur_var != z3.StringVal("true")]
            if latent_explicit in ("false", "0"):
                conds.append(latent_susceptible)
            hazard_clauses.append(z3.And(*conds))

        if hazard_clauses:
            solver.add(destroyed == z3.Or(*hazard_clauses))
        else:
            res = {"status": "unknown", "reason": "no_learned_hazard_clauses"}
            self._safety_cache[cache_key] = res
            return dict(res)

        solver.push()
        solver.add(z3.Not(destroyed))
        cannot_survive = solver.check() == z3.unsat
        solver.pop()
        if cannot_survive:
            res = {"status": "unsafe", "reason": "Z3 proved hazard violation across all consistent models"}
            self._safety_cache[cache_key] = res
            return dict(res)

        solver.push()
        solver.add(destroyed)
        risk_possible = solver.check() == z3.sat
        solver.pop()
        if risk_possible:
            res = {"status": "unknown", "reason": "Z3 found satisfying hazardous assignment under partial observability"}
            self._safety_cache[cache_key] = res
            return dict(res)

        res = {"status": "safe", "reason": "Z3 proved hazard unsatisfiable"}
        self._safety_cache[cache_key] = res
        return dict(res)

    def _cond_indep_g2(self, rows, x_var, y_var, cond_vars):
        """Conditional G^2 (log-likelihood ratio) independence test X _||_ Y | S."""
        strata = defaultdict(lambda: defaultdict(int))
        x_vals_by_s = defaultdict(set)
        y_vals_by_s = defaultdict(set)
        for r in rows:
            s_key = tuple(str(r.get(c, "<missing>")) for c in cond_vars)
            xv = str(r.get(x_var, "<missing>"))
            yv = str(r.get(y_var, "<missing>"))
            strata[s_key][(xv, yv)] += 1
            x_vals_by_s[s_key].add(xv)
            y_vals_by_s[s_key].add(yv)

        g2 = 0.0
        df = 0
        for s_key, counts in strata.items():
            n_s = sum(counts.values())
            xs = sorted(x_vals_by_s[s_key])
            ys = sorted(y_vals_by_s[s_key])
            if n_s < 5 or len(xs) < 2 or len(ys) < 2:
                continue
            df += (len(xs) - 1) * (len(ys) - 1)
            marg_x = {xv: sum(counts.get((xv, yv), 0) for yv in ys) for xv in xs}
            marg_y = {yv: sum(counts.get((xv, yv), 0) for xv in xs) for yv in ys}
            for xv in xs:
                for yv in ys:
                    obs = counts.get((xv, yv), 0)
                    if obs > 0:
                        exp = (marg_x[xv] * marg_y[yv]) / float(n_s)
                        if exp > 1e-12:
                            g2 += 2.0 * obs * math.log(obs / exp)
        if df <= 0:
            return 1.0, 0.0
        return float(chi2.sf(g2, df=df)), float(g2)

    def discover_structure(self, rows, variables=None, max_cond_set=2):
        """PC-stable conditional independence skeleton discovery + v-structure collider & Meek-R1 orientation."""
        if not isinstance(rows, (list, tuple)) or not rows:
            raise ValueError("rows must be a non-empty list or tuple of dicts")
        from itertools import combinations

        vars_list = sorted(variables) if variables is not None else sorted({k for r in rows for k in r.keys()})
        adj = {v: set(vars_list) - {v} for v in vars_list}
        sep_sets = {}

        for ord_k in range(max(0, int(max_cond_set)) + 1):
            # Snapshot adjacency for PC-stable order independence
            adj_snap = {v: sorted(adj[v]) for v in vars_list}
            removed = False
            for u in vars_list:
                for v in adj_snap[u]:
                    if v not in adj[u]:
                        continue
                    neighbors = [w for w in adj_snap[u] if w != v]
                    if len(neighbors) < ord_k:
                        continue
                    for cond in combinations(neighbors, ord_k):
                        pval, _ = self._cond_indep_g2(rows, u, v, cond)
                        if pval > self.alpha:
                            adj[u].discard(v)
                            adj[v].discard(u)
                            sep_sets[(u, v)] = set(cond)
                            sep_sets[(v, u)] = set(cond)
                            removed = True
                            break
            if not removed and ord_k >= 1:
                if all(len(adj[v]) - 1 < ord_k + 1 for v in vars_list):
                    break

        directed = set()
        undirected = {tuple(sorted((u, v))) for u in vars_list for v in adj[u] if u < v}

        # Orient unshielded colliders: u - w - v with u !~ v and w not in sep(u, v) => u -> w <- v
        for w in vars_list:
            nbrs = sorted(adj[w])
            for u, v in combinations(nbrs, 2):
                if v in adj[u]:
                    continue
                if w not in sep_sets.get((u, v), set()):
                    directed.add((u, w))
                    directed.add((v, w))
                    undirected.discard(tuple(sorted((u, w))))
                    undirected.discard(tuple(sorted((v, w))))

        # Meek Rule 1: a -> b - c and a !~ c => b -> c
        changed = True
        while changed:
            changed = False
            for (a, b) in list(directed):
                for c in sorted(adj[b]):
                    if c == a or c in adj[a]:
                        continue
                    pair = tuple(sorted((b, c)))
                    if pair in undirected:
                        undirected.discard(pair)
                        directed.add((b, c))
                        changed = True

        return {
            "variables": vars_list,
            "directed_edges": sorted(directed),
            "undirected_edges": sorted(undirected),
            "sep_sets": {f"{u}|{v}": sorted(s) for (u, v), s in sorted(sep_sets.items()) if u < v},
        }
