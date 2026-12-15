"""Relational `scene understanding`, `affordance detection`, bounded `attention` + `saliency`, Birge-calibrated `perception fusion`, and shift-safe `anomaly detection`. Contract: contracts/perception/scene.md"""

import math
import re
from collections import deque

_ATTN_TOK_RE = re.compile(r"[a-z0-9_]+")
_MODALITY_PREFIX_MAP = (
    ("vision_", "vision"),
    ("audio_", "hearing"),
    ("hearing_", "hearing"),
    ("lidar_", "lidar"),
    ("touch_", "touch"),
    ("lang_", "language"),
)


class SceneGraphBuilder:
    """Constructs attributed spatial-semantic scene graphs from tracked objects and language frames."""

    def __init__(self, near_dist=1.5):
        if float(near_dist) <= 0.0:
            raise ValueError("near_dist must be > 0")
        self.near_dist = float(near_dist)

    def build(self, tracked_objects, language_frames=None):
        """Return scene graph `{nodes, edges, summary}` linking spatial geometry and temporal motion."""
        objs = list(tracked_objects or [])
        nodes = [
            {
                "id": str(o["track_id"]),
                "x": float(o["x"]),
                "y": float(o["y"]),
                "vx": float(o.get("vx", 0.0)),
                "vy": float(o.get("vy", 0.0)),
                "occluded": bool(o.get("occluded", False)),
                "existence_prob": float(o.get("existence_prob", 1.0)),
                "meta": dict(o.get("meta") or {}),
            }
            for o in objs
        ]
        edges = []
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                a, b = nodes[i], nodes[j]
                dx = b["x"] - a["x"]
                dy = b["y"] - a["y"]
                dist = math.hypot(dx, dy)
                rels = []
                if dist <= self.near_dist:
                    rels.append("near")
                if dx > 0.05:
                    rels.append("left_of")
                elif dx < -0.05:
                    rels.append("right_of")
                if dy > 0.05:
                    rels.append("above")
                elif dy < -0.05:
                    rels.append("below")
                dvx = a["vx"] - b["vx"]
                dvy = a["vy"] - b["vy"]
                closing = (dx * dvx + dy * dvy) / max(1e-6, dist)
                if closing > 0.02:
                    rels.append("approaching")
                if rels:
                    edges.append({"src": a["id"], "dst": b["id"], "relations": rels, "distance": dist})

        edge_map = {}
        for e in edges:
            edge_map[(e["src"], e["dst"])] = set(e["relations"])
            inv = set()
            for r in e["relations"]:
                if r == "left_of":
                    inv.add("right_of")
                elif r == "right_of":
                    inv.add("left_of")
                elif r == "above":
                    inv.add("below")
                elif r == "below":
                    inv.add("above")
                else:
                    inv.add(r)
            edge_map[(e["dst"], e["src"])] = inv

        def _match_nodes(ent_name, attrs):
            colors = [str(c).lower() for c in attrs.get(ent_name, [])]
            matched = []
            for n in nodes:
                m = n["meta"]
                lbl = str(m.get("label", "")).lower()
                col = str(m.get("color", "")).lower()
                if ent_name and (lbl == ent_name or n["id"].lower() == ent_name):
                    matched.append(n["id"])
                elif colors and col and col in colors:
                    matched.append(n["id"])
            return matched

        grounded_bindings = []
        contradictions = []
        _REL_CONFLICTS = {"left": "right_of", "right": "left_of", "above": "below", "over": "below", "below": "above", "under": "above"}
        _REL_EXPECT = {"left": "left_of", "right": "right_of", "above": "above", "over": "above", "below": "below", "under": "below", "near": "near", "beside": "near"}
        for lf in (language_frames or []):
            if not isinstance(lf, dict):
                continue
            attrs = lf.get("attributes") or {}
            ag = str(lf.get("agent", "")).lower()
            pt = str(lf.get("patient", "")).lower()
            ag_nodes = _match_nodes(ag, attrs)
            pt_nodes = _match_nodes(pt, attrs) if pt else []
            spatials = [str(s).lower() for s in (lf.get("spatial_relations") or [])]
            neg = bool(lf.get("negated", False))
            cert = float(lf.get("certainty", 0.85))
            verified = None
            if ag_nodes and pt_nodes and ag_nodes[0] != pt_nodes[0]:
                obs_rels = edge_map.get((ag_nodes[0], pt_nodes[0]), set())
                for sp in spatials:
                    if sp == "far":
                        has_near = "near" in obs_rels
                        verified = (not has_near) if not neg else has_near
                        if not verified and cert >= 0.6:
                            contradictions.append({"clause": lf.get("clause", ""), "reason": "expected_far_observed_near", "nodes": [ag_nodes[0], pt_nodes[0]]})
                    elif sp in _REL_EXPECT:
                        exp = _REL_EXPECT[sp]
                        conf_rel = _REL_CONFLICTS.get(sp)
                        if not neg:
                            if exp in obs_rels:
                                verified = True
                            elif (conf_rel and conf_rel in obs_rels) or (sp in ("near", "beside") and "near" not in obs_rels):
                                verified = False
                                if cert >= 0.6:
                                    contradictions.append({"clause": lf.get("clause", ""), "reason": f"expected_{exp}_observed_{sorted(obs_rels)}", "nodes": [ag_nodes[0], pt_nodes[0]]})
                        else:
                            if exp in obs_rels:
                                verified = False
                                if cert >= 0.6:
                                    contradictions.append({"clause": lf.get("clause", ""), "reason": f"negated_{exp}_observed_present", "nodes": [ag_nodes[0], pt_nodes[0]]})
                            else:
                                verified = True
            elif nodes and not neg and cert >= 0.7:
                # Positive assertion naming a color when clear visible objects exist but none match that color
                claimed_colors = {c for cols in attrs.values() for c in cols}
                vis_colors = {str(n["meta"].get("color", "")).lower() for n in nodes if not n["occluded"] and n["meta"].get("color")}
                if claimed_colors and vis_colors and not (claimed_colors & vis_colors):
                    verified = False
                    contradictions.append({"clause": lf.get("clause", ""), "reason": f"claimed_color_{sorted(claimed_colors)}_absent_in_{sorted(vis_colors)}", "nodes": []})
            if ag_nodes or pt_nodes or verified is not None:
                grounded_bindings.append({
                    "clause": lf.get("clause", ""),
                    "agent_nodes": ag_nodes,
                    "patient_nodes": pt_nodes,
                    "verified": verified,
                })

        return {
            "nodes": nodes,
            "edges": edges,
            "language_anchors": list(language_frames or []),
            "grounded_bindings": grounded_bindings,
            "cross_modal_contradictions": contradictions,
            "occluded_count": sum(1 for n in nodes if n["occluded"]),
        }


class AffordanceDetector:
    """Gibsonian action-possibility inference over tracked objects and obstacle clearances."""

    def __init__(self, reach_radius=1.2, safe_clearance=0.20):
        if float(reach_radius) <= 0.0 or float(safe_clearance) <= 0.0:
            raise ValueError("reach_radius and safe_clearance must be > 0")
        self.reach_radius = float(reach_radius)
        self.safe_clearance = float(safe_clearance)

    def detect(self, tracked_objects, effector_pos=(0.5, 0.5), lidar_min_dist=1.0):
        """Infer per-object affordances (`graspable`, `pushable`, `navigable`, `hazard_avoid`, `track_occluded`)."""
        ex, ey = float(effector_pos[0]), float(effector_pos[1])
        min_clear = float(lidar_min_dist)
        out = {}
        for o in (tracked_objects or []):
            tid = str(o["track_id"])
            dist = math.hypot(float(o["x"]) - ex, float(o["y"]) - ey)
            speed = math.hypot(float(o.get("vx", 0.0)), float(o.get("vy", 0.0)))
            area_ratio = float((o.get("meta") or {}).get("area_ratio", 0.05))
            occl = bool(o.get("occluded", False))
            exist = float(o.get("existence_prob", 1.0))

            affs = []
            if not occl and dist <= self.reach_radius and area_ratio <= 0.35 and exist >= 0.5:
                affs.append("graspable")
            if not occl and dist <= self.reach_radius * 1.4 and speed < 2.0 and exist >= 0.4:
                affs.append("pushable")
            if occl and exist >= 0.35:
                affs.append("track_occluded")
            if min_clear >= self.safe_clearance:
                affs.append("navigable")
            if min_clear < self.safe_clearance or (speed >= 0.8 and dist < self.reach_radius * 0.8):
                affs.append("hazard_avoid")
            out[tid] = {
                "affordances": affs,
                "distance": dist,
                "speed": speed,
                "safe_clearance": min_clear >= self.safe_clearance,
            }
        return out


class AttentionRouter:
    """Bandwidth-bounded allocation balancing bottom-up Bayesian saliency, anomalies, and top-down goals."""

    def __init__(self, bandwidth_budget=8, sal_weight=0.45, goal_weight=0.35, anom_weight=0.55):
        if int(bandwidth_budget) < 1:
            raise ValueError("bandwidth_budget must be >= 1")
        self.bandwidth_budget = int(bandwidth_budget)
        self.sal_weight = float(sal_weight)
        self.goal_weight = float(goal_weight)
        self.anom_weight = float(anom_weight)

    @staticmethod
    def _expand_anomalies(anomalous_entities):
        targets = set()
        for raw in (anomalous_entities or ()):
            s = str(raw).strip().lower()
            if not s:
                continue
            targets.add(s)
            for pref, mod in _MODALITY_PREFIX_MAP:
                if s.startswith(pref):
                    targets.add(mod)
        return targets

    def select(self, percepts, goal_keywords=(), anomalous_entities=()):
        """Rank `percepts` by precision-weighted top-down + bottom-up utility and return top-B."""
        kw = {str(k).strip().lower() for k in (goal_keywords or ()) if str(k).strip()}
        anom_targets = self._expand_anomalies(anomalous_entities)
        scored = []
        for idx, p in enumerate(percepts or []):
            sal = float(p.saliency)
            prec = float(p.precision)
            if not (math.isfinite(sal) and math.isfinite(prec)):
                raise ValueError("percept saliency and precision must be finite")
            feat_vals = " ".join(str(v) for v in p.features.values())
            toks = set(_ATTN_TOK_RE.findall(f"{p.modality} {p.entity_id} {feat_vals}".lower()))
            goal_hit = 1.0 if (kw and bool(kw & toks)) else 0.0
            is_anom = 1.0 if (p.entity_id.lower() in anom_targets or p.modality.lower() in anom_targets) else 0.0
            u = (
                self.sal_weight * sal
                + self.goal_weight * goal_hit
                + self.anom_weight * is_anom
                + 0.05 * math.log1p(max(0.0, prec))
            )
            scored.append((u, -idx, p))
        scored.sort(key=lambda t: (-t[0], -t[1]))
        selected = [t[2] for t in scored[: self.bandwidth_budget]]
        return {
            "attended": selected,
            "dropped_count": max(0, len(scored) - len(selected)),
            "utilities": [round(t[0], 6) for t in scored[: self.bandwidth_budget]],
        }


class BayesianPerceptionFusion:
    """Information-filter precision fusion with consensus cluster chi-square gating and Birge dispersion inflation."""

    def __init__(self, chi2_gate=6.635):
        if float(chi2_gate) <= 0.0 or not math.isfinite(float(chi2_gate)):
            raise ValueError("chi2_gate must be finite and > 0")
        self.chi2_gate = float(chi2_gate)

    @staticmethod
    def _median(vals):
        s = sorted(vals)
        n = len(s)
        m = n // 2
        return s[m] if n % 2 == 1 else (0.5 * s[m - 1] + 0.5 * s[m])

    @staticmethod
    def _safe_z2(v1, var1, v2, var2):
        # Compute ((v1 - v2)^2) / (var1 + var2) without intermediate OverflowError on extreme floats
        svar = min(1e300, float(var1)) + min(1e300, float(var2))
        denom = math.sqrt(max(1e-24, svar))
        z = (2.0 * abs(0.5 * float(v1) - 0.5 * float(v2))) / denom
        if not math.isfinite(z) or z > 1e6:
            return 1e12
        return z * z

    def fuse(self, measurements):
        """Fuse `[{'modality': str, 'value': float, 'variance': float}, ...]` rejecting outlier sensors cleanly."""
        meas = list(measurements or [])
        if not meas:
            raise ValueError("measurements must be non-empty")
        clean = []
        for m in meas:
            if not isinstance(m, dict) or "value" not in m or "variance" not in m:
                raise ValueError("each measurement must include 'value' and 'variance'")
            if isinstance(m["value"], bool) or isinstance(m["variance"], bool):
                raise ValueError("value and variance must not be bool")
            v = float(m["value"])
            var = float(m["variance"])
            if not math.isfinite(v) or not math.isfinite(var) or var <= 0.0:
                raise ValueError("value must be finite and variance must be finite > 0")
            clean.append({"idx": len(clean), "modality": str(m.get("modality", f"m{len(clean)}")), "value": v, "variance": max(1e-12, var)})

        n = len(clean)
        if n == 1:
            return {
                "value": clean[0]["value"],
                "variance": clean[0]["variance"],
                "precision": 1.0 / clean[0]["variance"],
                "inliers": [clean[0]["modality"]],
                "outliers": [],
                "disagreement": False,
            }

        if n == 2:
            d2 = self._safe_z2(clean[0]["value"], clean[0]["variance"], clean[1]["value"], clean[1]["variance"])
            if d2 > self.chi2_gate:
                mid = 0.5 * clean[0]["value"] + 0.5 * clean[1]["value"]
                half_span = abs(0.5 * clean[0]["value"] - 0.5 * clean[1]["value"])
                span_var = 1e300 if half_span > 1e293 else half_span * min(5e5, half_span)
                spread_var = min(1e300, max(clean[0]["variance"], clean[1]["variance"], span_var))
                return {
                    "value": mid,
                    "variance": spread_var,
                    "precision": 1.0 / spread_var,
                    "inliers": [],
                    "outliers": [clean[0]["modality"], clean[1]["modality"]],
                    "disagreement": True,
                }
            inliers = clean
            outliers = []
        else:
            # Build precision-weighted compatible consensus clusters (handles 50% splits and high-precision single spoofers)
            clusters = []
            for idx, anchor in enumerate(clean):
                members = [
                    c for c in clean
                    if self._safe_z2(c["value"], c["variance"], anchor["value"], anchor["variance"]) <= self.chi2_gate
                ]
                prec_sum = sum(1.0 / c["variance"] for c in members)
                clusters.append((len(members), prec_sum, idx, members))
            clusters.sort(key=lambda item: (-item[0], -item[1], item[2]))
            best_cnt, best_prec, _bidx, best_members = clusters[0]
            # Detect irreconcilable equal-size & equal-precision split (e.g. 2 vs 2 at equal variance)
            distinct_ties = [
                c for c in clusters
                if c[0] == best_cnt and abs(c[1] - best_prec) <= 1e-6 * max(1.0, best_prec)
                and {m["idx"] for m in c[3]} != {m["idx"] for m in best_members}
            ]
            if best_cnt == 1 or (best_cnt * 2 <= n and distinct_ties):
                med_val = self._median([c["value"] for c in clean])
                half_sp = max(abs(0.5 * c["value"] - 0.5 * med_val) for c in clean)
                if half_sp > 1e293:
                    span_var = 1e300
                else:
                    spread = 2.0 * half_sp
                    span_var = spread * min(1e6, spread)
                spread_var = min(1e300, max(max(c["variance"] for c in clean), span_var))
                return {
                    "value": med_val,
                    "variance": spread_var,
                    "precision": 1.0 / spread_var,
                    "inliers": [],
                    "outliers": [c["modality"] for c in clean],
                    "disagreement": True,
                }
            inlier_idxs = {m["idx"] for m in best_members}
            inliers = [c for c in clean if c["idx"] in inlier_idxs]
            outliers = [c["modality"] for c in clean if c["idx"] not in inlier_idxs]

        tau_sum = sum(1.0 / c["variance"] for c in inliers)
        fused_val = sum(((1.0 / c["variance"]) / tau_sum) * c["value"] for c in inliers)
        fused_var = min(1e300, 1.0 / tau_sum)
        # Birge ratio inflation when inliers themselves exhibit dispersion > 1 DOF
        if len(inliers) >= 2:
            chi2_in = sum(self._safe_z2(c["value"], c["variance"], fused_val, 0.0) for c in inliers)
            birge = chi2_in / float(len(inliers) - 1)
            if birge > 1.0:
                fused_var = min(1e300, fused_var * birge)
                tau_sum = 1.0 / max(1e-300, fused_var)

        return {
            "value": fused_val,
            "variance": fused_var,
            "precision": tau_sum,
            "inliers": [c["modality"] for c in inliers],
            "outliers": outliers,
            "disagreement": bool(outliers),
        }

    @staticmethod
    def _chi2_99(d):
        """Chi-square 99th-percentile critical value for dimension `d` (exact small-d + Wilson-Hilferty)."""
        exact = {1: 6.635, 2: 9.210, 3: 11.345, 4: 13.277, 5: 15.086, 6: 16.812, 7: 18.475, 8: 20.090}
        if d in exact:
            return exact[d]
        z99 = 2.326347874
        h = 2.0 / (9.0 * d)
        return float(d) * ((1.0 - h + z99 * math.sqrt(h)) ** 3)

    @staticmethod
    def _chol_inv(mat):
        """Scale-invariant pure-stdlib Cholesky factorization inverse for symmetric positive-definite d x d matrix."""
        d = len(mat)
        scale = max(abs(mat[i][i]) for i in range(d))
        if scale <= 0.0 or not math.isfinite(scale):
            raise ValueError("covariance matrix is not symmetric positive-definite")
        norm_mat = [[mat[i][j] / scale for j in range(d)] for i in range(d)]
        L = [[0.0] * d for _ in range(d)]
        for i in range(d):
            for j in range(i + 1):
                s = sum(L[i][k] * L[j][k] for k in range(j))
                if i == j:
                    diag = norm_mat[i][i] - s
                    if diag <= 1e-14 or not math.isfinite(diag):
                        raise ValueError("covariance matrix is not symmetric positive-definite")
                    L[i][j] = math.sqrt(diag)
                else:
                    L[i][j] = (norm_mat[i][j] - s) / L[j][j]
        # Solve L Y = I (forward), then L^T X = Y (backward)
        inv = [[0.0] * d for _ in range(d)]
        for col in range(d):
            y = [0.0] * d
            for i in range(d):
                rhs = 1.0 if i == col else 0.0
                y[i] = (rhs - sum(L[i][k] * y[k] for k in range(i))) / L[i][i]
            for i in range(d - 1, -1, -1):
                val = (y[i] - sum(L[k][i] * inv[k][col] for k in range(i + 1, d))) / L[i][i]
                inv[i][col] = val
        return [[0.5 * (inv[i][j] + inv[j][i]) / scale for j in range(d)] for i in range(d)]

    @staticmethod
    def _coerce_cov(entry, dim):
        if "cov" in entry and entry["cov"] is not None:
            raw = entry["cov"]
            if len(raw) != dim or any(len(r) != dim for r in raw):
                raise ValueError("cov shape must match value dimension")
            mat = []
            for r in raw:
                row = []
                for v in r:
                    if isinstance(v, bool) or not math.isfinite(float(v)):
                        raise ValueError("cov entries must be finite non-bool numbers")
                    row.append(float(v))
                mat.append(row)
            for i in range(dim):
                for j in range(dim):
                    if abs(mat[i][j] - mat[j][i]) > 1e-6 * max(1.0, abs(mat[i][j])):
                        raise ValueError("cov must be symmetric finite matrix")
                    mat[i][j] = 0.5 * (mat[i][j] + mat[j][i])
            return mat
        if "variance" not in entry:
            raise ValueError("each ND measurement requires 'cov' or 'variance'")
        var_raw = entry["variance"]
        if isinstance(var_raw, (list, tuple)):
            if len(var_raw) != dim:
                raise ValueError("variance vector length must match value dimension")
            diag_v = []
            for v in var_raw:
                if isinstance(v, bool):
                    raise ValueError("variance entries must not be bool")
                diag_v.append(float(v))
        else:
            if isinstance(var_raw, bool):
                raise ValueError("variance must not be bool")
            diag_v = [float(var_raw)] * dim
        if any(not math.isfinite(v) or v <= 0.0 for v in diag_v):
            raise ValueError("variance entries must be finite > 0")
        return [[max(1e-300, diag_v[i]) if i == j else 0.0 for j in range(dim)] for i in range(dim)]

    def fuse_nd(self, measurements, chi2_gate=None):
        """Fuse N-D vectors `[{'modality', 'value': [...], 'cov'|'variance'}]` via Cholesky Information Filter + chi2_d gate."""
        meas = list(measurements or [])
        if not meas:
            raise ValueError("measurements must be non-empty")
        first_val = meas[0].get("value") if isinstance(meas[0], dict) else None
        if not isinstance(first_val, (list, tuple)) or len(first_val) < 1:
            raise ValueError("each ND measurement must include non-empty sequence 'value'")
        dim = len(first_val)
        if chi2_gate is not None:
            if isinstance(chi2_gate, bool) or not math.isfinite(float(chi2_gate)) or float(chi2_gate) <= 0.0:
                raise ValueError("chi2_gate must be finite positive scalar")
            gate = float(chi2_gate)
        else:
            gate = self._chi2_99(dim)

        clean = []
        for idx, m in enumerate(meas):
            if not isinstance(m, dict) or "value" not in m:
                raise ValueError("each measurement must include 'value'")
            raw_v = m["value"]
            if not isinstance(raw_v, (list, tuple)) or len(raw_v) != dim:
                raise ValueError("all ND measurements must share identical value dimension")
            vec = []
            for x in raw_v:
                if isinstance(x, bool) or not math.isfinite(float(x)):
                    raise ValueError("ND vector entries must be finite numbers")
                vec.append(float(x))
            cov = self._coerce_cov(m, dim)
            prec_mat = self._chol_inv(cov)
            prec_trace = sum(prec_mat[i][i] for i in range(dim))
            clean.append({"idx": idx, "modality": str(m.get("modality", f"m{idx}")), "value": vec, "cov": cov, "prec": prec_mat, "prec_trace": prec_trace})

        def _maha2(va, ca, vb, cb=None):
            s = ca if cb is None else [[min(1e300, ca[i][j] + cb[i][j]) for j in range(dim)] for i in range(dim)]
            s_inv = self._chol_inv(s)
            diff = [va[i] - vb[i] for i in range(dim)]
            if any(not math.isfinite(d) for d in diff):
                return 1e12
            quad = sum(diff[i] * s_inv[i][j] * diff[j] for i in range(dim) for j in range(dim))
            return quad if math.isfinite(quad) else 1e12

        n = len(clean)
        if n == 1:
            c0 = clean[0]
            return {"value": list(c0["value"]), "cov": [list(r) for r in c0["cov"]], "inliers": [c0["modality"]], "outliers": [], "disagreement": False}

        clusters = []
        for idx, anchor in enumerate(clean):
            members = [c for c in clean if _maha2(c["value"], c["cov"], anchor["value"], anchor["cov"]) <= gate]
            ptot = sum(c["prec_trace"] for c in members)
            clusters.append((len(members), ptot, idx, members))
        clusters.sort(key=lambda t: (-t[0], -t[1], t[2]))
        best_cnt, best_ptot, _bi, best_members = clusters[0]
        distinct_ties = [c for c in clusters if c[0] == best_cnt and abs(c[1] - best_ptot) <= 1e-6 * max(1.0, best_ptot) and {m["idx"] for m in c[3]} != {m["idx"] for m in best_members}]
        if best_cnt == 1 or (best_cnt * 2 <= n and distinct_ties):
            med_vec = [self._median([c["value"][k] for c in clean]) for k in range(dim)]
            half_sp = max(math.hypot(*(0.5 * c["value"][k] - 0.5 * med_vec[k] for k in range(dim))) for c in clean)
            span_var = 1e300 if half_sp > 1e293 else min(1e300, (2.0 * half_sp) * min(1e6, 2.0 * half_sp))
            max_diag = max(c["cov"][k][k] for c in clean for k in range(dim))
            sv = min(1e300, max(max_diag, span_var))
            return {
                "value": med_vec,
                "cov": [[sv if i == j else 0.0 for j in range(dim)] for i in range(dim)],
                "inliers": [],
                "outliers": [c["modality"] for c in clean],
                "disagreement": True,
            }

        inlier_idxs = {m["idx"] for m in best_members}
        inliers = [c for c in clean if c["idx"] in inlier_idxs]
        outliers = [c["modality"] for c in clean if c["idx"] not in inlier_idxs]
        lam = [[sum(c["prec"][i][j] for c in inliers) for j in range(dim)] for i in range(dim)]
        fused_cov = self._chol_inv(lam)
        fused_vec = [0.0] * dim
        for c in inliers:
            w = [[sum(fused_cov[i][k] * c["prec"][k][j] for k in range(dim)) for j in range(dim)] for i in range(dim)]
            for i in range(dim):
                fused_vec[i] += sum(w[i][j] * c["value"][j] for j in range(dim))
        if len(inliers) >= 2:
            chi2_in = sum(_maha2(c["value"], c["cov"], fused_vec) for c in inliers)
            birge = chi2_in / float(dim * (len(inliers) - 1))
            if birge > 1.0:
                fused_cov = [[min(1e300, fused_cov[i][j] * birge) for j in range(dim)] for i in range(dim)]
        return {
            "value": fused_vec,
            "cov": fused_cov,
            "inliers": [c["modality"] for c in inliers],
            "outliers": outliers,
            "disagreement": bool(outliers),
        }


class PerceptualAnomalyDetector:
    """Sequential Welford OOD spike (with regime adaptation), active-stream freeze detection, and cross-modal alerts."""

    def __init__(self, z_thresh=3.2, freeze_window=5, cross_modal_z=3.0):
        if float(z_thresh) <= 0.0 or int(freeze_window) < 2 or float(cross_modal_z) <= 0.0:
            raise ValueError("invalid PerceptualAnomalyDetector parameters")
        self.z_thresh = float(z_thresh)
        self.freeze_window = int(freeze_window)
        self.cross_modal_z = float(cross_modal_z)
        self._streams = {}

    def export_state(self):
        return {
            ch: {
                "n": st["n"], "mean": st["mean"], "m2": st["m2"],
                "hist": list(st["hist"]), "distinct_vals": list(st["distinct_vals"]),
                "frozen_reported": st["frozen_reported"],
                "shift_buf": list(st["shift_buf"]),
            }
            for ch, st in self._streams.items()
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            return
        self._streams = {}
        for ch, st in data.items():
            self._streams[str(ch)] = {
                "n": int(st["n"]), "mean": float(st["mean"]), "m2": float(st["m2"]),
                "hist": deque(st.get("hist") or [], maxlen=self.freeze_window),
                "distinct_vals": list(st.get("distinct_vals") or []),
                "frozen_reported": bool(st.get("frozen_reported", False)),
                "shift_buf": list(st.get("shift_buf") or []),
            }

    def update(self, channel_values, paired_modalities=None, timestamp_ns=0):
        """Check `channel_values` and `paired_modalities=[(name, v1, var1, v2, var2)]` for anomalies."""
        if int(timestamp_ns) < 0:
            raise ValueError("timestamp_ns must be non-negative")
        alerts = []

        for ch, raw_v in sorted((channel_values or {}).items()):
            if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)) or not math.isfinite(float(raw_v)):
                raise ValueError(f"channel {ch} must be finite scalar")
            x = float(raw_v)
            st = self._streams.setdefault(str(ch), {
                "n": 0, "mean": 0.0, "m2": 0.0,
                "hist": deque(maxlen=self.freeze_window),
                "distinct_vals": [], "frozen_reported": False,
                "shift_buf": [],
            })
            rx = round(x, 5)
            if rx not in st["distinct_vals"]:
                if len(st["distinct_vals"]) < 16:
                    st["distinct_vals"].append(rx)
                st["frozen_reported"] = False
            elif st["hist"] and abs(x - st["hist"][-1]) > 1e-6:
                st["frozen_reported"] = False
            st["hist"].append(x)

            is_spike = False
            is_frozen = False
            if st["n"] >= 5:
                std = math.sqrt(max(1e-12, st["m2"] / (st["n"] - 1)))
                if std > 1e-6:
                    z = abs(x - st["mean"]) / std
                    if z >= self.z_thresh:
                        is_spike = True
                        alerts.append({"kind": "ood_spike", "channel": str(ch), "z_score": z, "value": x, "timestamp_ns": int(timestamp_ns)})
                # Only alert freeze if stream previously exhibited >= 3 distinct values (rules out resting 0 or single glitch)
                if len(st["hist"]) == self.freeze_window and len(st["distinct_vals"]) >= 3:
                    if (max(st["hist"]) - min(st["hist"])) <= 1e-12:
                        is_frozen = True
                        if not st["frozen_reported"]:
                            st["frozen_reported"] = True
                            alerts.append({"kind": "sensor_frozen", "channel": str(ch), "value": x, "timestamp_ns": int(timestamp_ns)})

            if is_spike:
                buf = st["shift_buf"]
                cur_std = math.sqrt(max(1e-12, st["m2"] / max(1, st["n"] - 1)))
                if not buf or abs(x - (sum(buf) / len(buf))) <= max(1.0, 0.5 * abs(sum(buf) / len(buf)), 4.0 * cur_std):
                    buf.append(x)
                else:
                    st["shift_buf"] = [x]
                    buf = st["shift_buf"]
                if len(buf) >= 4:
                    old_var = st["m2"] / max(1, st["n"] - 1)
                    b_mean = sum(buf) / len(buf)
                    b_m2 = sum((v - b_mean) ** 2 for v in buf)
                    st["mean"] = b_mean
                    st["m2"] = max(b_m2, old_var * (len(buf) - 1), 0.01)
                    st["n"] = max(5, len(buf))
                    st["shift_buf"] = []
            elif not is_frozen:
                st["shift_buf"] = []
                st["n"] += 1
                delta = x - st["mean"]
                st["mean"] += delta / st["n"]
                st["m2"] += delta * (x - st["mean"])

        for pair in (paired_modalities or []):
            if not isinstance(pair, (list, tuple)) or len(pair) != 5:
                raise ValueError("paired_modalities entries must be (name, v1, var1, v2, var2)")
            name, v1, var1, v2, var2 = pair
            for num in (v1, var1, v2, var2):
                if isinstance(num, bool) or not isinstance(num, (int, float)) or not math.isfinite(float(num)):
                    raise ValueError("paired_modalities values and variances must be finite numbers")
            if float(var1) <= 0.0 or float(var2) <= 0.0:
                raise ValueError("paired_modalities variances must be > 0")
            z_cm = abs(float(v1) - float(v2)) / math.sqrt(float(var1) + float(var2))
            if z_cm >= self.cross_modal_z:
                alerts.append({"kind": "cross_modal_contradiction", "channel": str(name), "z_score": z_cm, "timestamp_ns": int(timestamp_ns)})

        return alerts
