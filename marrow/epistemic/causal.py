"""Causal identification and Z3 formal safety/consistency verification. Contract: contracts/epistemic/causal.md"""

import math
from collections import defaultdict

import networkx as nx
from scipy.stats import fisher_exact
import z3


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

        # Deduplicate to at most one record per episode per treatment stratum to prevent inflation.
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
            }

        # Stratified backdoor ATE weighted by stratum size.
        weighted_diffs = []
        total_weight = 0
        t_pos = t_neg = c_pos = c_neg = 0
        for stratum, buckets in int_strata.items():
            tr, ct = buckets["treated"], buckets["control"]
            t_pos += sum(tr)
            t_neg += len(tr) - sum(tr)
            c_pos += sum(ct)
            c_neg += len(ct) - sum(ct)
            if tr and ct:
                n_s = len(tr) + len(ct)
                diff = (sum(tr) / len(tr)) - (sum(ct) / len(ct))
                weighted_diffs.append(diff * n_s)
                total_weight += n_s

        if total_weight == 0:
            ate = (t_pos / max(1, t_pos + t_neg)) - (c_pos / max(1, c_pos + c_neg))
        else:
            ate = sum(weighted_diffs) / total_weight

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
            "confounder_note": f"backdoor_stratified({list(confounder_keys)})",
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
            if res["status"] == "causal_identified" and "destroyed" in outcome and (res["ate"] or 0.0) > 0.05:
                self._learned_hazard_rules.append((verb, tuple(confounders)))
        return edges

    def verify_action_safety(self, pre_features, action_verb, known_hazards=()):
        """Use Z3 to check whether `action_verb` is provably safe, unsafe, or unknown."""
        purified_val = str(pre_features.get("target.purified", pre_features.get("purified", ""))).lower()
        rval = ""
        if "reactive" in pre_features or "target.reactive" in pre_features:
            rval = str(pre_features.get("target.reactive", pre_features.get("reactive"))).lower()
        cache_key = (
            action_verb,
            tuple(self._learned_hazard_rules),
            purified_val,
            rval,
            tuple(known_hazards),
        )
        cached = self._safety_cache.get(cache_key)
        if cached is not None:
            return dict(cached)

        solver = z3.Solver()
        purified = z3.Bool("purified")
        reactive = z3.Bool("reactive")
        heat_op = z3.Bool("heat_op")
        destroyed = z3.Bool("destroyed")

        # Known or causally learned domain safety axioms.
        hazard_clauses = []
        if self._learned_hazard_rules:
            for verb, _ in self._learned_hazard_rules:
                if verb == "heat":
                    hazard_clauses.append(z3.And(heat_op, z3.Not(purified)))
        if "heat_unpurified_hazard" in known_hazards:
            hazard_clauses.append(z3.And(heat_op, z3.Not(purified)))

        if hazard_clauses:
            solver.add(destroyed == z3.Or(*hazard_clauses))
        else:
            # Before hazard rules are learned, only known reactive+unpurified heat triggers risk.
            solver.add(z3.Implies(z3.And(heat_op, reactive, z3.Not(purified)), destroyed))

        # Bind current observed state predicates.
        purified_val = str(pre_features.get("target.purified", pre_features.get("purified", ""))).lower()
        if purified_val in ("true", "1"):
            solver.add(purified == True)
        elif purified_val in ("false", "0"):
            solver.add(purified == False)

        if "reactive" in pre_features or "target.reactive" in pre_features:
            rval = str(pre_features.get("target.reactive", pre_features.get("reactive"))).lower()
            if rval in ("true", "1"):
                solver.add(reactive == True)
            elif rval in ("false", "0"):
                solver.add(reactive == False)

        solver.add(heat_op == (action_verb == "heat"))

        # Check 1: Is destruction guaranteed?
        solver.push()
        solver.add(z3.Not(destroyed))
        cannot_survive = solver.check() == z3.unsat
        solver.pop()
        if cannot_survive:
            res = {"status": "unsafe", "reason": "Z3 proved destruction inevitable"}
            self._safety_cache[cache_key] = res
            return dict(res)

        # Check 2: Can destruction occur under current partial knowledge?
        solver.push()
        solver.add(destroyed)
        risk_possible = solver.check() == z3.sat
        solver.pop()
        if risk_possible:
            res = {"status": "unknown", "reason": "Z3 found satisfying hazardous assignment (partial observability)"}
            self._safety_cache[cache_key] = res
            return dict(res)

        res = {"status": "safe", "reason": "Z3 proved destroyed unsatisfiable"}
        self._safety_cache[cache_key] = res
        return dict(res)
