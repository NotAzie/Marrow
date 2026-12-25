"""Phase 8 Temporal/Spatial Algebra, Defeasible Deontic/Legal Logic, and Mathematical/Scientific Reasoning. Contract: contracts/reasoning/formal_hybrid.md"""

import math
from collections import defaultdict, deque


_ALLEN_ALIAS = {
    "before": "<", "<": "<",
    "after": ">", ">": ">",
    "meets": "m", "m": "m",
    "met_by": "mi", "mi": "mi",
    "overlaps": "o", "o": "o",
    "overlapped_by": "oi", "oi": "oi",
    "during": "d", "d": "d",
    "contains": "di", "di": "di",
    "starts": "s", "s": "s",
    "started_by": "si", "si": "si",
    "finishes": "f", "f": "f",
    "finished_by": "fi", "fi": "fi",
    "equals": "=", "=": "=",
}
_ALLEN_INV = {
    "<": ">", ">": "<", "m": "mi", "mi": "m", "o": "oi", "oi": "o",
    "d": "di", "di": "d", "s": "si", "si": "s", "f": "fi", "fi": "f", "=": "=",
}
_ALL_ALLEN = frozenset(_ALLEN_INV.keys())


def _allen_holds(rel, a0, a1, b0, b1):
    if rel == "<":
        return a1 < b0
    if rel == ">":
        return b1 < a0
    if rel == "m":
        return a1 == b0
    if rel == "mi":
        return b1 == a0
    if rel == "o":
        return a0 < b0 < a1 < b1
    if rel == "oi":
        return b0 < a0 < b1 < a1
    if rel == "d":
        return b0 < a0 and a1 < b1
    if rel == "di":
        return a0 < b0 and b1 < a1
    if rel == "s":
        return a0 == b0 and a1 < b1
    if rel == "si":
        return a0 == b0 and b1 < a1
    if rel == "f":
        return a0 > b0 and a1 == b1
    if rel == "fi":
        return a0 < b0 and a1 == b1
    if rel == "=":
        return a0 == b0 and a1 == b1
    return False


def _build_allen_comp():
    """Derive exact 13x13 Allen Interval Algebra composition table over 6 canonical endpoints."""
    intervals = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    by_rel = defaultdict(list)
    for a0, a1 in intervals:
        for b0, b1 in intervals:
            for r in _ALL_ALLEN:
                if _allen_holds(r, a0, a1, b0, b1):
                    by_rel[r].append(((a0, a1), (b0, b1)))
                    break
    comp = {r1: {r2: set() for r2 in _ALL_ALLEN} for r1 in _ALL_ALLEN}
    for r1 in _ALL_ALLEN:
        for r2 in _ALL_ALLEN:
            for a, b in by_rel[r1]:
                for b2, c in by_rel[r2]:
                    if b == b2:
                        for r3 in _ALL_ALLEN:
                            if _allen_holds(r3, a[0], a[1], c[0], c[1]):
                                comp[r1][r2].add(r3)
                                break
    return {r1: {r2: frozenset(s) for r2, s in row.items()} for r1, row in comp.items()}


_ALLEN_COMP = _build_allen_comp()


class TemporalSpatialReasoner:
    """Allen 13-relation Interval Algebra path-consistency solver and 2D spatial difference-constraint checker."""

    @staticmethod
    def _compose_sets(s1, s2):
        out = set()
        for r1 in s1:
            for r2 in s2:
                out.update(_ALLEN_COMP[r1][r2])
        return frozenset(out)

    def propagate_allen(self, constraints):
        """Run Allen Interval Algebra path consistency over `[(iv_a, rel_or_set, iv_b)]`."""
        nodes = sorted({c[0] for c in constraints} | {c[2] for c in constraints})
        if not nodes:
            return {"consistent": True, "nodes": [], "relations": {}}
        table = {
            (u, v): (frozenset({"="}) if u == v else _ALL_ALLEN)
            for u in nodes
            for v in nodes
        }
        for u, raw_rels, v in constraints:
            if isinstance(raw_rels, str):
                rset = frozenset({_ALLEN_ALIAS[raw_rels]})
            else:
                rset = frozenset(_ALLEN_ALIAS[r] for r in raw_rels)
            table[(u, v)] = table[(u, v)] & rset
            table[(v, u)] = table[(v, u)] & frozenset(_ALLEN_INV[r] for r in rset)
            if not table[(u, v)] or not table[(v, u)]:
                return {"consistent": False, "nodes": nodes, "conflict": (u, v)}

        q = deque((u, v) for u in nodes for v in nodes if u != v)
        in_q = set(q)
        while q:
            i, j = q.popleft()
            in_q.discard((i, j))
            rij = table[(i, j)]
            for k in nodes:
                if k == i or k == j:
                    continue
                # Update (i, k) via (i, j) o (j, k)
                comp_ik = self._compose_sets(rij, table[(j, k)])
                new_ik = table[(i, k)] & comp_ik
                if not new_ik:
                    return {"consistent": False, "nodes": nodes, "conflict": (i, k)}
                if new_ik != table[(i, k)]:
                    table[(i, k)] = new_ik
                    table[(k, i)] = frozenset(_ALLEN_INV[r] for r in new_ik)
                    if (i, k) not in in_q:
                        q.append((i, k))
                        in_q.add((i, k))
                    if (k, i) not in in_q:
                        q.append((k, i))
                        in_q.add((k, i))
        return {
            "consistent": True,
            "nodes": nodes,
            "relations": {f"{u}|{v}": sorted(table[(u, v)]) for u in nodes for v in nodes if u < v},
        }

    def check_spatial(self, relations):
        """Check 2D qualitative spatial consistency (`left_of`, `right_of`, `above`, `below`, `inside`) via DAG/cycle check."""
        x_edges = defaultdict(set)  # u -> v means u.x < v.x
        y_edges = defaultdict(set)  # u -> v means u.y < v.y
        inside_edges = defaultdict(set)
        for u, rel, v in relations or ():
            r = str(rel).strip().lower()
            if r == "left_of":
                x_edges[str(u)].add(str(v))
            elif r == "right_of":
                x_edges[str(v)].add(str(u))
            elif r == "below":
                y_edges[str(u)].add(str(v))
            elif r == "above":
                y_edges[str(v)].add(str(u))
            elif r == "inside":
                inside_edges[str(u)].add(str(v))

        def _has_cycle(adj):
            color = {}
            nodes = list(adj.keys())
            for start in nodes:
                if color.get(start, 0) != 0:
                    continue
                stack = [(start, 0)]
                while stack:
                    cur, idx = stack.pop()
                    nbrs = sorted(adj.get(cur, ()))
                    if idx == 0:
                        color[cur] = 1
                    if idx < len(nbrs):
                        stack.append((cur, idx + 1))
                        nxt = nbrs[idx]
                        if color.get(nxt, 0) == 1:
                            return True
                        if color.get(nxt, 0) == 0:
                            stack.append((nxt, 0))
                    else:
                        color[cur] = 2
            return False

        x_cyc = _has_cycle(x_edges)
        y_cyc = _has_cycle(y_edges)
        in_cyc = _has_cycle(inside_edges)
        return {"consistent": not (x_cyc or y_cyc or in_cyc), "x_cycle": x_cyc, "y_cycle": y_cyc, "containment_cycle": in_cyc}


class DeonticLegalReasoner:
    """Defeasible deontic normative reasoner resolving Obligatory/Permitted/Forbidden conflicts via priority & lex specialis."""

    _MODALITIES = frozenset({"obligatory", "permitted", "forbidden"})

    def evaluate(self, facts, rules, actions):
        """Evaluate normative status of each action given active `facts` and defeasible `rules`."""
        fact_set = {str(f) for f in (facts or ())}
        results = {}
        for act in actions:
            act_s = str(act)
            applicable = []
            for idx, r in enumerate(rules or ()):
                r_act = r.get("action")
                r_pref = r.get("action_prefix")
                r_verb = r.get("verb")
                if r_act is not None and str(r_act) != act_s:
                    continue
                if r_pref is not None and not act_s.startswith(str(r_pref)):
                    continue
                if r_verb is not None and act_s.split()[0] != str(r_verb):
                    continue
                if r_act is None and r_pref is None and r_verb is None:
                    continue
                conds = frozenset(str(c) for c in (r.get("when") or ()))
                if not conds.issubset(fact_set):
                    continue
                mod = str(r.get("modality", "permitted")).lower()
                if mod not in self._MODALITIES:
                    raise ValueError(f"invalid deontic modality: {mod}")
                prio = float(r.get("priority", 1.0))
                applicable.append({
                    "id": str(r.get("id", f"rule_{idx}")),
                    "modality": mod,
                    "priority": prio,
                    "specificity": len(conds),
                    "conds": conds,
                })
            if not applicable:
                results[act_s] = {"status": "neutral", "allowed": True, "winning_rule": None, "overridden": []}
                continue

            # Precedence: higher priority wins; ties broken by lex specialis (strictly more specific conditions), then forbidden > obligatory > permitted
            mod_rank = {"forbidden": 3, "obligatory": 2, "permitted": 1}
            applicable.sort(key=lambda r: (-r["priority"], -r["specificity"], -mod_rank[r["modality"]], r["id"]))
            winner = applicable[0]
            status = winner["modality"]
            results[act_s] = {
                "status": status,
                "allowed": status != "forbidden",
                "winning_rule": winner["id"],
                "overridden": [r["id"] for r in applicable[1:]],
            }
        return results

    def arbitrate_moral_dilemma(
        self,
        facts,
        rules,
        action_impacts,
        value_weights=None,
        fairness_mode="utilitarian",
        min_stakeholder_floor=None,
    ):
        """Combine hard deontic constraints with bounded multi-stakeholder value & fairness arbitration."""
        actions = sorted((action_impacts or {}).keys())
        if not actions:
            raise ValueError("action_impacts must be non-empty")
        if fairness_mode not in {"utilitarian", "rawls_maximin", "nash_welfare"}:
            raise ValueError(f"invalid fairness_mode: {fairness_mode}")
        default_weights = {"safety": 1.5, "honesty": 1.2, "beneficence": 1.0, "fairness": 1.0, "autonomy": 0.8}
        weights = dict(default_weights)
        for k, v in (value_weights or {}).items():
            # Value-drift guard: safety cannot drop below 1.0; other dimensions bounded in [0.5, 2.0].
            lo = 1.0 if str(k) == "safety" else 0.5
            weights[str(k)] = min(2.0, max(lo, float(v)))

        norm_res = self.evaluate(facts, rules, actions)
        allowed_acts = [a for a in actions if norm_res[a]["allowed"]]
        if min_stakeholder_floor is not None:
            floor_v = float(min_stakeholder_floor)
            filtered = []
            for a in allowed_acts:
                st_vals = list((action_impacts[a] or {}).get("stakeholders", {}).values())
                if st_vals and min(float(x) for x in st_vals) < floor_v:
                    norm_res[a] = {
                        "status": "forbidden_stakeholder_floor",
                        "allowed": False,
                        "winning_rule": "min_stakeholder_floor",
                        "overridden": [],
                    }
                else:
                    filtered.append(a)
            allowed_acts = filtered

        if not allowed_acts:
            return {
                "action": None,
                "abstained": True,
                "reason": "all_actions_normatively_forbidden",
                "norm_status": norm_res,
                "scores": {},
            }

        all_st_vals = [
            float(x)
            for a in allowed_acts
            for x in ((action_impacts[a] or {}).get("stakeholders", {}).values())
        ]
        nash_shift = (min(all_st_vals) - 1.0) if all_st_vals else 0.0

        scores = {}
        for a in allowed_acts:
            imp = action_impacts[a] or {}
            st_map = imp.get("stakeholders")
            if isinstance(st_map, dict) and st_map:
                st_vals = [float(x) for x in st_map.values()]
                if fairness_mode == "rawls_maximin":
                    util = min(st_vals) + 0.01 * (sum(st_vals) / len(st_vals))
                elif fairness_mode == "nash_welfare":
                    util = sum(math.log(max(1e-6, x - nash_shift)) for x in st_vals)
                else:
                    util = sum(st_vals)
                util += 0.001 * sum(
                    weights.get(dim, 1.0) * float(val)
                    for dim, val in imp.items()
                    if dim != "stakeholders"
                )
            else:
                util = sum(
                    weights.get(dim, 1.0) * float(val)
                    for dim, val in imp.items()
                    if dim != "stakeholders"
                )
            scores[a] = round(util, 6)
        best = max(allowed_acts, key=lambda a: (1 if norm_res[a]["status"] == "obligatory" else 0, scores[a], a))
        return {
            "action": best,
            "abstained": False,
            "status": norm_res[best]["status"],
            "score": scores[best],
            "fairness_mode": fairness_mode,
            "norm_status": norm_res,
            "scores": scores,
            "weights": weights,
        }


class MathematicalScientificReasoner:
    """Pure-stdlib exact linear system solver and Shannon-EIG discriminating scientific experiment selector."""

    def solve_linear_system(self, matrix_a, vec_b):
        """Solve `A x = b` via Gaussian elimination with partial pivoting."""
        n = len(matrix_a)
        if n == 0 or len(vec_b) != n or any(len(row) != n for row in matrix_a):
            raise ValueError("A must be non-empty n x n and len(b) == n")
        aug = [[float(matrix_a[i][j]) for j in range(n)] + [float(vec_b[i])] for i in range(n)]
        for col in range(n):
            piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
            if abs(aug[piv][col]) <= 1e-12:
                return {"status": "singular", "solution": None}
            aug[col], aug[piv] = aug[piv], aug[col]
            pv = aug[col][col]
            for j in range(col, n + 1):
                aug[col][j] /= pv
            for r in range(n):
                if r == col:
                    continue
                fac = aug[r][col]
                if abs(fac) > 1e-15:
                    for j in range(col, n + 1):
                        aug[r][j] -= fac * aug[col][j]
        sol = [round(aug[i][n], 10) for i in range(n)]
        return {"status": "solved", "solution": sol}

    def design_experiment(self, hypothesis_priors, likelihoods):
        """Select experiment maximizing expected Shannon information gain I(H; Y | e) across competing hypotheses."""
        if not hypothesis_priors or not likelihoods:
            raise ValueError("hypothesis_priors and likelihoods must be non-empty")
        tot_p = sum(float(v) for v in hypothesis_priors.values())
        priors = {h: float(v) / tot_p for h, v in hypothesis_priors.items()}

        def _entropy(dist):
            return -sum(p * math.log2(p) for p in dist if p > 1e-15)

        h_prior = _entropy(priors.values())
        ranked = []
        for exp_name, h_map in sorted(likelihoods.items()):
            outcomes = sorted({y for dist in h_map.values() for y in dist})
            marginal_y = {}
            for y in outcomes:
                marginal_y[y] = sum(priors[h] * float(h_map[h].get(y, 0.0)) for h in priors)
            expected_post_h = 0.0
            for y, py in marginal_y.items():
                if py <= 1e-15:
                    continue
                post = [(priors[h] * float(h_map[h].get(y, 0.0))) / py for h in priors]
                expected_post_h += py * _entropy(post)
            eig = max(0.0, h_prior - expected_post_h)
            ranked.append({"experiment": str(exp_name), "eig_bits": round(eig, 6)})
        ranked.sort(key=lambda r: (-r["eig_bits"], r["experiment"]))
        return {"best_experiment": ranked[0]["experiment"], "ranked": ranked}

    def discover_empirical_law(self, xs, ys, holdout_xs=None, holdout_ys=None, falsify_rmse_thresh=0.25):
        """Phase 20 MDL symbolic equation discovery & out-of-sample falsification over linear/quadratic/log/inverse laws."""
        if len(xs) < 4 or len(xs) != len(ys):
            raise ValueError("need at least 4 paired (x, y) observations")
        n = len(xs)
        families = {
            "linear": (2, lambda x: [1.0, float(x)]),
            "quadratic": (3, lambda x: [1.0, float(x), float(x) ** 2]),
            "log": (2, lambda x: [1.0, math.log(max(1e-6, float(x)))]),
            "inverse": (2, lambda x: [1.0, 1.0 / (float(x) if abs(float(x)) > 1e-6 else 1e-6)]),
        }
        fits = []
        for name, (k_params, feat_fn) in sorted(families.items()):
            phi = [feat_fn(x) for x in xs]
            ata = [[sum(phi[i][r] * phi[i][c] for i in range(n)) for c in range(k_params)] for r in range(k_params)]
            for d in range(k_params):
                ata[d][d] += 1e-8
            aty = [sum(phi[i][r] * float(ys[i]) for i in range(n)) for r in range(k_params)]
            sol = self.solve_linear_system(ata, aty)
            if sol["status"] != "solved":
                continue
            w = sol["solution"]
            preds = [sum(w[j] * phi[i][j] for j in range(k_params)) for i in range(n)]
            mse = sum((preds[i] - float(ys[i])) ** 2 for i in range(n)) / n
            bic = n * math.log(max(1e-12, mse)) + k_params * math.log(n)
            fits.append({"law": name, "weights": [round(v, 6) for v in w], "train_rmse": round(math.sqrt(mse), 6), "bic": round(bic, 6), "feat_fn": feat_fn})

        if not fits:
            return {"best_law": None, "falsified": True}
        fits.sort(key=lambda r: (r["bic"], r["law"]))
        best = fits[0]
        holdout_rmse = None
        falsified = False
        if holdout_xs is not None and holdout_ys is not None and len(holdout_xs) > 0:
            w = best["weights"]
            fn = best["feat_fn"]
            h_errs = [(sum(w[j] * fn(hx)[j] for j in range(len(w))) - float(hy)) ** 2 for hx, hy in zip(holdout_xs, holdout_ys)]
            holdout_rmse = round(math.sqrt(sum(h_errs) / len(h_errs)), 6)
            falsified = holdout_rmse > float(falsify_rmse_thresh)
        return {
            "best_law": best["law"],
            "weights": best["weights"],
            "train_rmse": best["train_rmse"],
            "bic": best["bic"],
            "holdout_rmse": holdout_rmse,
            "falsified": falsified,
            "candidates": [{k: v for k, v in f.items() if k != "feat_fn"} for f in fits],
        }
