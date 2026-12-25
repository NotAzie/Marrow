"""Phase 8 Abductive Explanation Generation & Gentner Structure-Mapping Analogy. Contract: contracts/reasoning/abduction_analogy.md"""

import heapq
import math
from collections import defaultdict


class AbductiveReasoner:
    """Parsimonious backward-chaining abductive reasoner generating ranked minimal explanations with nogood pruning."""

    def __init__(self, max_depth=8, default_cost=1.0):
        if isinstance(max_depth, bool) or int(max_depth) < 1:
            raise ValueError("max_depth must be int >= 1")
        if isinstance(default_cost, bool) or float(default_cost) < 0.0 or not math.isfinite(float(default_cost)):
            raise ValueError("default_cost must be finite >= 0")
        self.max_depth = int(max_depth)
        self.default_cost = float(default_cost)

    @staticmethod
    def _normalize_rules(rules):
        by_head = defaultdict(list)
        all_heads = set()
        for r in rules or ():
            if isinstance(r, dict):
                head = str(r["head"])
                body = tuple(str(b) for b in (r.get("body") or ()))
                cost = float(r.get("cost", 1.0))
                prob = max(1e-6, min(1.0, float(r.get("prob", 0.9))))
            elif isinstance(r, (tuple, list)) and len(r) >= 2:
                head = str(r[0])
                body = tuple(str(b) for b in (r[1] or ()))
                cost = float(r[2]) if len(r) > 2 else 1.0
                prob = max(1e-6, min(1.0, float(r[3]))) if len(r) > 3 else 0.9
            else:
                raise ValueError("each rule must be dict or (head, body, ...) tuple")
            all_heads.add(head)
            by_head[head].append({"head": head, "body": body, "cost": cost, "prob": prob})
        return by_head, all_heads

    def explain(self, observations, rules, known_facts=(), abducibles=None, nogoods=(), top_k=5, max_assumptions=4):
        """Generate up to `top_k` minimal consistent abductive explanations for `observations`."""
        obs = tuple(str(o) for o in (observations or ()))
        if not obs:
            raise ValueError("observations must be non-empty")
        known = {str(f) for f in (known_facts or ())}
        by_head, all_heads = self._normalize_rules(rules)
        abd_set = {str(a) for a in abducibles} if abducibles is not None else None
        nogood_pairs = [tuple(str(x) for x in ng) for ng in (nogoods or ())]

        def _is_consistent(assump_set):
            active = known | assump_set
            for ng in nogood_pairs:
                if ng and all(atom in active for atom in ng):
                    return False
            return True

        # Best-first search over (cost, -log_prob, tie, remaining_goals, assumptions, chain, depth)
        heap = [(0.0, 0.0, 0, list(obs), frozenset(), (), 0)]
        solutions = []
        seen_assump_sets = set()
        tie = 0
        expansions = 0

        while heap and expansions < 4096 and len(solutions) < max(1, int(top_k)) * 4:
            cost, neg_lp, _, goals, assumps, chain, depth = heapq.heappop(heap)
            expansions += 1
            if not goals:
                if assumps not in seen_assump_sets and _is_consistent(assumps):
                    seen_assump_sets.add(assumps)
                    solutions.append({
                        "assumptions": sorted(assumps),
                        "cost": round(cost, 6),
                        "log_prob": round(-neg_lp, 6),
                        "proof_steps": list(chain),
                        "coverage": len(obs),
                    })
                continue

            g = goals[0]
            rest = goals[1:]
            if g in known or g in assumps:
                tie += 1
                heapq.heappush(heap, (cost, neg_lp, tie, rest, assumps, chain, depth))
                continue

            # Branch 1: Abduce `g` directly if allowed
            can_abduce = (g in abd_set) if abd_set is not None else (g not in all_heads)
            if can_abduce and len(assumps) < int(max_assumptions):
                new_assumps = assumps | {g}
                if _is_consistent(new_assumps):
                    tie += 1
                    heapq.heappush(
                        heap,
                        (
                            cost + self.default_cost,
                            neg_lp - math.log(0.5),
                            tie,
                            rest,
                            new_assumps,
                            chain + ((f"abduce({g})",),),
                            depth + 1,
                        ),
                    )

            # Branch 2: Backward-chain through rules deriving `g`
            if depth < self.max_depth:
                for rule in by_head.get(g, ()):
                    # Avoid trivial cycles
                    if any(b == g for b in rule["body"]):
                        continue
                    new_goals = list(rule["body"]) + rest
                    tie += 1
                    heapq.heappush(
                        heap,
                        (
                            cost + rule["cost"] * 0.25,
                            neg_lp - math.log(rule["prob"]),
                            tie,
                            new_goals,
                            assumps,
                            chain + ((g, "<-", rule["body"]),),
                            depth + 1,
                        ),
                    )

        # Remove strict supersets when minimal explanations exist, keeping top_k ranked by (cost, -log_prob)
        solutions.sort(key=lambda s: (s["cost"], -s["log_prob"], len(s["assumptions"]), s["assumptions"]))
        minimal = []
        for cand in solutions:
            cset = set(cand["assumptions"])
            if any(set(prev["assumptions"]) < cset for prev in minimal):
                continue
            minimal.append(cand)
            if len(minimal) >= int(top_k):
                break
        return minimal


class AnalogicalMapper:
    """Gentner Structure-Mapping Engine (SME) for 1-to-1 relational graph alignment and candidate inference transfer."""

    def __init__(self, beam_width=24):
        if isinstance(beam_width, bool) or int(beam_width) < 1:
            raise ValueError("beam_width must be int >= 1")
        self.beam_width = int(beam_width)

    @staticmethod
    def _norm_edges(edges):
        out = []
        for e in edges or ():
            if isinstance(e, dict):
                rel = str(e["rel"])
                args = tuple(str(a) for a in (e.get("args") or ()))
            elif isinstance(e, (tuple, list)) and len(e) >= 2:
                rel = str(e[0])
                args = tuple(str(a) for a in e[1:])
            else:
                raise ValueError("each edge must be (rel, arg1, ...) or dict")
            out.append((rel, args))
        return out

    def map(self, base_edges, target_edges):
        """Align `base_edges` onto `target_edges`, returning 1-to-1 entity map, structural score, and candidate inferences."""
        base = self._norm_edges(base_edges)
        target = self._norm_edges(target_edges)
        if not base or not target:
            return {"entity_map": {}, "matched_edges": [], "structural_score": 0.0, "candidate_inferences": []}

        # 1. Local match hypotheses (same relation and arity)
        match_hyps = []
        for bi, (brel, bargs) in enumerate(base):
            for ti, (trel, targs) in enumerate(target):
                if brel == trel and len(bargs) == len(targs):
                    pairs = tuple(zip(bargs, targs))
                    # Reject internally inconsistent self-bindings
                    b2t, t2b = {}, {}
                    ok = True
                    for ba, ta in pairs:
                        if (ba in b2t and b2t[ba] != ta) or (ta in t2b and t2b[ta] != ba):
                            ok = False
                            break
                        b2t[ba] = ta
                        t2b[ta] = ba
                    if ok:
                        match_hyps.append((bi, ti, b2t, t2b))

        if not match_hyps:
            return {"entity_map": {}, "matched_edges": [], "structural_score": 0.0, "candidate_inferences": []}

        # 2. Beam search over 1-to-1 consistent edge-match sets maximizing edge count + systematicity (shared-entity degree)
        beam = [(0.0, {}, {}, frozenset(), frozenset())]  # (score, b2t, t2b, used_b, used_t)
        for bi, ti, hb2t, ht2b in match_hyps:
            next_beam = list(beam)
            for _, b2t, t2b, used_b, used_t in beam:
                if bi in used_b or ti in used_t:
                    continue
                ok = True
                overlap = 0
                for ba, ta in hb2t.items():
                    if ba in b2t:
                        if b2t[ba] != ta:
                            ok = False
                            break
                        overlap += 1
                    elif ta in t2b:
                        ok = False
                        break
                if not ok:
                    continue
                nb2t = dict(b2t)
                nt2b = dict(t2b)
                nb2t.update(hb2t)
                nt2b.update(ht2b)
                n_used_b = used_b | {bi}
                n_used_t = used_t | {ti}
                # Reward systematicity: base edges + bonus for connected shared arguments
                score = float(len(n_used_b)) + 0.5 * overlap
                next_beam.append((score, nb2t, nt2b, n_used_b, n_used_t))

            # Deduplicate by matched base-target pair set
            dedup = {}
            for item in next_beam:
                key = (item[3], item[4])
                if key not in dedup or item[0] > dedup[key][0]:
                    dedup[key] = item
            beam = sorted(dedup.values(), key=lambda x: (-x[0], -len(x[3]), sorted(x[1].items())))[: self.beam_width]

        best_score, best_b2t, _, best_used_b, best_used_t = beam[0]
        matched_pairs = sorted((base[bi], target[ti]) for bi in best_used_b for ti in best_used_t if base[bi][0] == target[ti][0] and all(best_b2t.get(ba) == ta for ba, ta in zip(base[bi][1], target[ti][1])))

        # 3. Project candidate inferences from unmapped base relations connected to mapped entities
        target_set = set(target)
        inferences = []
        for bi, (brel, bargs) in enumerate(base):
            if bi in best_used_b:
                continue
            if any(ba in best_b2t for ba in bargs):
                projected_args = tuple(best_b2t.get(ba, f"skolem_{ba}") for ba in bargs)
                if (brel, projected_args) not in target_set:
                    inferences.append({"rel": brel, "args": projected_args, "source_edge": (brel, bargs)})

        return {
            "entity_map": dict(sorted(best_b2t.items())),
            "matched_edges": [{"base": b, "target": t} for b, t in matched_pairs],
            "structural_score": round(float(best_score), 4),
            "candidate_inferences": inferences,
        }

    def transfer_policy_by_analogy(self, source_edges, target_edges, source_plan):
        """Phase 22 zero-shot cross-domain policy transfer via structural entity alignment."""
        res = self.map(source_edges, target_edges)
        emap = res["entity_map"]
        transferred = []
        for step in source_plan or ():
            parts = str(step).split()
            if len(parts) >= 2:
                verb = parts[0]
                mapped_args = [emap.get(tok, tok) for tok in parts[1:]]
                transferred.append(" ".join([verb] + mapped_args))
            else:
                transferred.append(str(step))
        return {
            "entity_map": emap,
            "structural_score": res["structural_score"],
            "transferred_plan": transferred,
        }


class CreativeSynthesizer:
    """Phase 13 Quality-Diversity (MAP-Elites), Fauconnier-Turner Conceptual Blending & World-Model Operator Synthesis."""

    def __init__(self, seed=7):
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an int")
        self.seed = int(seed)
        self._mapper = AnalogicalMapper(beam_width=24)

    def map_elites_search(self, seeds_population, descriptor_fn, fitness_fn, mutate_fn=None, n_generations=30, seed=None):
        """Maintain a Quality-Diversity MAP-Elites archive across behavioral descriptor niches."""
        if not seeds_population:
            raise ValueError("seeds_population must be non-empty")
        from marrow.core.rng import Rng

        rng = Rng(self.seed if seed is None else int(seed))
        archive = {}

        def _consider(cand):
            desc = tuple(descriptor_fn(cand))
            fit = float(fitness_fn(cand))
            cur = archive.get(desc)
            if cur is None or fit > cur["fitness"] + 1e-12:
                archive[desc] = {"candidate": cand, "fitness": round(fit, 6), "descriptor": desc}

        for c in seeds_population:
            _consider(c)

        if mutate_fn is not None and int(n_generations) > 0:
            for _ in range(int(n_generations)):
                if not archive:
                    break
                keys = sorted(archive.keys())
                parent = archive[rng.choice(keys)]["candidate"]
                child = mutate_fn(parent, rng)
                _consider(child)

        qd_score = round(sum(max(0.0, rec["fitness"]) for rec in archive.values()), 6)
        best = max(archive.values(), key=lambda r: (r["fitness"], r["descriptor"]))
        frontier = sorted(archive.values(), key=lambda r: (-r["fitness"], r["descriptor"]))
        return {
            "archive": {str(k): v for k, v in sorted(archive.items())},
            "niches_filled": len(archive),
            "qd_score": qd_score,
            "best_overall": best,
            "frontier": frontier,
        }

    def blend_concepts(self, space_a, space_b):
        """Synthesize a Fauconnier-Turner conceptual blend from two relational edge spaces."""
        mapping = self._mapper.map(space_a, space_b)
        b2t = mapping["entity_map"]
        norm_a = AnalogicalMapper._norm_edges(space_a)
        norm_b = AnalogicalMapper._norm_edges(space_b)

        generic_edges = [m["target"] for m in mapping["matched_edges"]]
        blended = set(norm_b)
        emergent = []
        for rel, args in norm_a:
            proj = tuple(b2t.get(a, f"blend_{a}") for a in args)
            edge = (rel, proj)
            if edge not in blended:
                blended.add(edge)
                emergent.append(edge)

        total_edges = max(1, len(blended))
        coherence = round((len(generic_edges) + 0.5 * len(emergent)) / total_edges, 6)
        return {
            "entity_map": b2t,
            "generic_edges": sorted(set(generic_edges)),
            "novel_emergent_edges": sorted(set(emergent)),
            "blended_edges": sorted(blended),
            "structural_coherence": coherence,
        }

    def synthesize_composite_operators(self, world_model, min_gain=0.1):
        """Compose grounded 2-step composite operators from learned `UnifiedWorldModel._operator_transitions`."""
        ops = sorted(getattr(world_model, "_operator_transitions", {}).items())
        composites = []
        seen_pairs = set()
        for (act1, req1, eff1), meta1 in ops:
            if int(meta1.get("solved_hits", 0)) >= 1 or not eff1:
                continue
            eff1_map = dict(eff1)
            for (act2, req2, eff2), meta2 in ops:
                if act1 == act2 or (act1, act2) in seen_pairs or not req2:
                    continue
                req2_map = dict(req2)
                # op1 must satisfy at least one precondition of op2 without contradicting others
                satisfied = [k for k, v in req2_map.items() if eff1_map.get(k) == v]
                conflict = any(k in eff1_map and eff1_map[k] != v for k, v in req2_map.items())
                if not satisfied or conflict:
                    continue
                net_req = dict(req1)
                for rk, rv in req2_map.items():
                    if rk not in eff1_map:
                        net_req[rk] = rv
                net_eff = dict(eff1_map)
                net_eff.update(dict(eff2))
                mean_r1 = float(meta1.get("reward_sum", 0.0)) / max(1, int(meta1.get("hits", 1)))
                mean_r2 = float(meta2.get("reward_sum", 0.0)) / max(1, int(meta2.get("hits", 1)))
                tot_r = round(mean_r1 + mean_r2, 6)
                if tot_r >= float(min_gain) or int(meta2.get("solved_hits", 0)) >= 1:
                    seen_pairs.add((act1, act2))
                    composites.append({
                        "sequence": [act1, act2],
                        "net_req": tuple(sorted(net_req.items())),
                        "net_eff": tuple(sorted(net_eff.items())),
                        "expected_reward": tot_r,
                        "reaches_solve": int(meta2.get("solved_hits", 0)) >= 1,
                    })
        composites.sort(key=lambda c: (-int(c["reaches_solve"]), -c["expected_reward"], c["sequence"]))
        return composites
