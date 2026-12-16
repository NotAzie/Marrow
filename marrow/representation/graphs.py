"""Unified typed `KnowledgeGraph` (semantic, causal + Bayes-Ball d-sep, hierarchical), `EpisodicTraceStore`, and `StateAbstractor`. Contract: contracts/representation/graphs.md"""

import hashlib
import json
import math
from collections import defaultdict, deque


_DAG_RELATIONS = frozenset({"is_a", "part_of", "causes", "subclass_of", "instance_of"})


class KnowledgeGraph:
    """Typed attributed directed multigraph unifying semantic, hierarchical (level 0..3), and interventional causal structure."""

    def __init__(self):
        self._nodes = {}
        self._edges = []

    def add_node(self, node_id, kind="entity", level=1, attrs=None):
        """Insert or update attributed graph node at hierarchical level `level` (`0..3`)."""
        if not isinstance(node_id, str) or not node_id.strip():
            raise ValueError("node_id must be non-empty str")
        if isinstance(level, bool) or int(level) < 0 or int(level) > 5:
            raise ValueError("level must be integer in [0, 5]")
        nid = node_id.strip()
        rec = self._nodes.get(nid)
        if rec is None:
            rec = {"id": nid, "kind": str(kind), "level": int(level), "attrs": dict(attrs or {})}
            self._nodes[nid] = rec
        else:
            rec["kind"] = str(kind)
            rec["level"] = int(level)
            if attrs:
                rec["attrs"].update(dict(attrs))
        return dict(rec)

    def _has_directed_path(self, start, goal, edge_filter):
        if start == goal:
            return True
        q = deque([start])
        seen = {start}
        while q:
            cur = q.popleft()
            for e in self._edges:
                if e["src"] == cur and edge_filter(e):
                    nxt = e["dst"]
                    if nxt == goal:
                        return True
                    if nxt not in seen:
                        seen.add(nxt)
                        q.append(nxt)
        return False

    def add_edge(self, src, rel, dst, edge_type="semantic", confidence=1.0, provenance="representation", metadata=None):
        """Add typed edge `(src, rel, dst)` enforcing DAG acyclicity on hierarchical and causal relations."""
        if not (isinstance(src, str) and src.strip() and isinstance(rel, str) and rel.strip() and isinstance(dst, str) and dst.strip()):
            raise ValueError("src, rel, and dst must be non-empty strings")
        if isinstance(confidence, bool) or not math.isfinite(float(confidence)) or not (0.0 <= float(confidence) <= 1.0):
            raise ValueError("confidence must be finite in [0, 1]")
        s, r, d = src.strip(), rel.strip(), dst.strip()
        et = str(edge_type).strip().lower()
        if s not in self._nodes:
            self.add_node(s)
        if d not in self._nodes:
            self.add_node(d)

        if et == "causal" or r in _DAG_RELATIONS:
            if s == d:
                raise ValueError(f"self-loop forbidden on DAG relation {r!r}")
            # Adding s -> d creates a cycle iff d can already reach s along the same DAG edge class
            if et == "causal":
                flt = lambda e: e["edge_type"] == "causal"
            else:
                flt = lambda e: e["rel"] == r
            if self._has_directed_path(d, s, flt):
                raise ValueError(f"cycle forbidden on relation {r!r}: {d} already reaches {s}")

        meta = dict(metadata or {})
        for e in self._edges:
            if e["src"] == s and e["rel"] == r and e["dst"] == d and e["edge_type"] == et:
                e["confidence"] = float(confidence)
                e["provenance"] = str(provenance)
                e["metadata"].update(meta)
                return dict(e)
        rec = {
            "src": s,
            "rel": r,
            "dst": d,
            "edge_type": et,
            "confidence": float(confidence),
            "provenance": str(provenance),
            "metadata": meta,
        }
        self._edges.append(rec)
        return dict(rec)

    def sync_causal_edges(self, causal_edges):
        """Atomically import identified causal edges `[{cause, effect, status, ate, p_value, ...}]` from `epistemic/causal.CausalModel`."""
        snapshot = self.export_state()
        added = 0
        try:
            for row in (causal_edges or []):
                if not isinstance(row, dict) or row.get("status") != "causal_identified":
                    continue
                cause = str(row["cause"])
                effect = str(row["effect"])
                p_val = float(row.get("p_value") or 0.0)
                if not math.isfinite(p_val):
                    raise ValueError("p_value must be finite")
                conf = max(0.5, min(0.999, 1.0 - p_val))
                self.add_node(cause, kind="action", level=1)
                self.add_node(effect, kind="outcome", level=2)
                self.add_edge(
                    cause, "causes", effect, edge_type="causal", confidence=conf,
                    provenance="CausalModel",
                    metadata={"ate": row.get("ate"), "p_value": p_val, "hazard_strata": row.get("hazard_strata", [])},
                )
                added += 1
        except Exception:
            self.load_state(snapshot)
            raise
        return added

    def query(self, src=None, rel=None, dst=None, edge_type=None, min_conf=0.0):
        """Filter graph edges cleanly by endpoint, relation label, edge class, and minimum confidence."""
        out = []
        for e in self._edges:
            if src is not None and e["src"] != src:
                continue
            if rel is not None and e["rel"] != rel:
                continue
            if dst is not None and e["dst"] != dst:
                continue
            if edge_type is not None and e["edge_type"] != edge_type:
                continue
            if e["confidence"] < float(min_conf):
                continue
            out.append(dict(e))
        return out

    def ancestors(self, node_id, rel="is_a"):
        """Return transitive targets reachable along `rel` (e.g. `is_a`, `part_of`)."""
        nid = str(node_id).strip()
        out = []
        seen = {nid}
        q = deque([nid])
        while q:
            cur = q.popleft()
            for e in self._edges:
                if e["src"] == cur and e["rel"] == rel and e["dst"] not in seen:
                    seen.add(e["dst"])
                    out.append(e["dst"])
                    q.append(e["dst"])
        return out

    def inherited_attrs(self, node_id):
        """Merge node's attributes with inherited attributes along `is_a` chain (child overrides ancestor)."""
        nid = str(node_id).strip()
        if nid not in self._nodes:
            return {}
        merged = {}
        for anc in reversed(self.ancestors(nid, rel="is_a")):
            if anc in self._nodes:
                merged.update(self._nodes[anc]["attrs"])
        merged.update(self._nodes[nid]["attrs"])
        return merged

    def shortest_path(self, src, dst, edge_type=None):
        """BFS shortest directed path from `src` to `dst`, returning list of edges or None."""
        s, d = str(src).strip(), str(dst).strip()
        if s == d:
            return []
        q = deque([(s, [])])
        seen = {s}
        while q:
            cur, path = q.popleft()
            for e in self._edges:
                if e["src"] != cur:
                    continue
                if edge_type is not None and e["edge_type"] != edge_type:
                    continue
                nxt = e["dst"]
                nxt_path = path + [dict(e)]
                if nxt == d:
                    return nxt_path
                if nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, nxt_path))
        return None

    def level_view(self, level):
        """Return hierarchical slice of nodes at `level` and intra-level or bridging edges."""
        lvl = int(level)
        nodes = [dict(n) for n in self._nodes.values() if n["level"] == lvl]
        nids = {n["id"] for n in nodes}
        edges = [dict(e) for e in self._edges if e["src"] in nids and e["dst"] in nids]
        return {"level": lvl, "nodes": nodes, "edges": edges}

    def is_d_separated(self, x_nodes, y_nodes, z_nodes=()):
        """Exact Shachter (1998) Bayes-Ball d-separation check `X _|_ Y | Z` over `causal` DAG edges."""
        xs = {str(x).strip() for x in (x_nodes or ()) if str(x).strip()}
        ys = {str(y).strip() for y in (y_nodes or ()) if str(y).strip()}
        zs = {str(z).strip() for z in (z_nodes or ()) if str(z).strip()}
        if not xs or not ys:
            raise ValueError("x_nodes and y_nodes must be non-empty")
        if (xs & ys) - zs:
            return False

        parents = defaultdict(list)
        children = defaultdict(list)
        causal_nodes = set(xs | ys | zs)
        for e in self._edges:
            if e["edge_type"] == "causal":
                u, v = e["src"], e["dst"]
                children[u].append(v)
                parents[v].append(u)
                causal_nodes.update((u, v))

        # Ancestors of Z activate colliders (Shachter phase 1)
        anc_z = set(zs)
        q = deque(zs)
        while q:
            cur = q.popleft()
            for p in parents.get(cur, ()):
                if p not in anc_z:
                    anc_z.add(p)
                    q.append(p)

        # Phase 2: Bayes-Ball BFS over (node, direction_came_from: 'up'|'down')
        # 'up' means ball traveled against edge (came from a child); 'down' means came from a parent.
        visited = set()
        reachable = set()
        queue = deque([(x, "up") for x in xs])
        while queue:
            node, direction = queue.popleft()
            if (node, direction) in visited:
                continue
            visited.add((node, direction))
            if node not in zs:
                reachable.add(node)
            in_z = node in zs
            if direction == "up" and not in_z:
                # Pass upward to parents AND downward to children (unblocked chain or fork)
                for p in parents.get(node, ()):
                    if (p, "up") not in visited:
                        queue.append((p, "up"))
                for c in children.get(node, ()):
                    if (c, "down") not in visited:
                        queue.append((c, "down"))
            elif direction == "down":
                if not in_z:
                    # Unobserved node lets ball continue down to children
                    for c in children.get(node, ()):
                        if (c, "down") not in visited:
                            queue.append((c, "down"))
                if node in anc_z:
                    # Observed collider OR ancestor-of-observed collider opens upward path to parents
                    for p in parents.get(node, ()):
                        if (p, "up") not in visited:
                            queue.append((p, "up"))

        return len(ys & reachable) == 0

    def export_state(self):
        return {
            "nodes": {k: dict(v, attrs=dict(v["attrs"])) for k, v in self._nodes.items()},
            "edges": [dict(e, metadata=dict(e["metadata"])) for e in self._edges],
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            return
        staged = KnowledgeGraph()
        for k, v in (data.get("nodes") or {}).items():
            staged.add_node(str(v["id"]), kind=str(v.get("kind", "entity")), level=int(v.get("level", 1)), attrs=dict(v.get("attrs") or {}))
        for e in (data.get("edges") or []):
            staged.add_edge(
                str(e["src"]), str(e["rel"]), str(e["dst"]),
                edge_type=str(e.get("edge_type", "semantic")),
                confidence=float(e.get("confidence", 1.0)),
                provenance=str(e.get("provenance", "representation")),
                metadata=dict(e.get("metadata") or {}),
            )
        self._nodes = staged._nodes
        self._edges = staged._edges


class EpisodicTraceStore:
    """Bounded continuous-vector & symbolic subsequence-indexed trajectory memory."""

    def __init__(self, max_traces=512):
        if isinstance(max_traces, bool) or int(max_traces) < 1:
            raise ValueError("max_traces must be integer >= 1")
        self.max_traces = int(max_traces)
        self._traces = deque(maxlen=self.max_traces)
        self._counter = 0

    def add_trace(self, episode_id, steps, outcome="unknown", solved=False, timestamp_ns=0, summary_vec=None, metadata=None):
        """Record structured trajectory with latent/VSA summary vector for k-NN & action subsequence recall."""
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("episode_id must be non-empty str")
        if isinstance(timestamp_ns, bool) or int(timestamp_ns) < 0:
            raise ValueError("timestamp_ns must be non-negative")
        vec = None
        if summary_vec is not None:
            vec = []
            for v in summary_vec:
                if isinstance(v, bool) or not math.isfinite(float(v)):
                    raise ValueError("summary_vec must contain finite non-bool scalars")
                vec.append(float(v))
            if not vec:
                raise ValueError("summary_vec must be finite non-empty sequence")
        norm_steps = []
        for st in (steps or []):
            if isinstance(st, dict):
                raw_rew = st.get("reward", 0.0)
                if isinstance(raw_rew, bool) or not math.isfinite(float(raw_rew)):
                    raise ValueError("step reward must be finite non-bool scalar")
                norm_steps.append({
                    "action": str(st.get("action", "")),
                    "pre_code": str(st.get("pre_code", "")),
                    "post_code": str(st.get("post_code", "")),
                    "outcome_label": str(st.get("outcome_label", "ok")),
                    "reward": float(raw_rew),
                })
            else:
                norm_steps.append({"action": str(st), "pre_code": "", "post_code": "", "outcome_label": "ok", "reward": 0.0})
        self._counter += 1
        rec = {
            "trace_id": f"trace-{self._counter}",
            "episode_id": episode_id.strip(),
            "timestamp_ns": int(timestamp_ns),
            "steps": norm_steps,
            "action_seq": [s["action"] for s in norm_steps],
            "outcome": str(outcome),
            "solved": bool(solved),
            "summary_vec": vec,
            "metadata": dict(metadata or {}),
        }
        self._traces.append(rec)
        return dict(rec)

    @staticmethod
    def _cos(a, b):
        if len(a) != len(b) or not a:
            return 0.0
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na <= 1e-15 or nb <= 1e-15:
            return 0.0
        return sum(x * y for x, y in zip(a, b)) / (na * nb)

    def retrieve_similar(self, query_vec, top_k=5):
        """Return top-K stored traces ordered by cosine similarity of `summary_vec`."""
        qv = []
        for x in query_vec:
            if isinstance(x, bool) or not math.isfinite(float(x)):
                raise ValueError("query_vec must contain finite non-bool scalars")
            qv.append(float(x))
        if not qv:
            raise ValueError("query_vec must be finite non-empty sequence")
        if isinstance(top_k, bool) or int(top_k) < 1:
            raise ValueError("top_k must be integer >= 1")
        scored = []
        for tr in self._traces:
            sv = tr.get("summary_vec")
            if sv is None or len(sv) != len(qv):
                continue
            scored.append((self._cos(qv, sv), tr["trace_id"], tr))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [dict(tr, similarity=round(sim, 6)) for sim, _tid, tr in scored[: int(top_k)]]

    def match_subsequence(self, action_pattern):
        """Find stored traces containing ordered contiguous action-verb/prefix subsequence."""
        pat = [str(p).strip().lower() for p in (action_pattern or []) if str(p).strip()]
        if not pat:
            return []
        m = len(pat)
        hits = []
        for tr in self._traces:
            seq = [a.lower() for a in tr["action_seq"]]
            if len(seq) < m:
                continue
            for start in range(len(seq) - m + 1):
                if all(seq[start + k].startswith(pat[k]) for k in range(m)):
                    hits.append(dict(tr))
                    break
        return hits

    def all_traces(self):
        return [dict(tr) for tr in self._traces]

    def export_state(self):
        return {"max_traces": self.max_traces, "counter": self._counter, "traces": [dict(tr) for tr in self._traces]}

    def load_state(self, data):
        if not isinstance(data, dict):
            return
        self._counter = int(data.get("counter", 0))
        self._traces = deque([dict(tr) for tr in (data.get("traces") or [])][-self.max_traces :], maxlen=self.max_traces)


class StateAbstractor:
    """Quantized continuous + bisimulation state-equivalence abstractor."""

    def __init__(self, bucket_width=0.25):
        if isinstance(bucket_width, bool) or float(bucket_width) <= 0.0 or not math.isfinite(float(bucket_width)):
            raise ValueError("bucket_width must be finite > 0")
        self.bucket_width = float(bucket_width)

    @staticmethod
    def _json_clean(val):
        if isinstance(val, (tuple, list)):
            return [StateAbstractor._json_clean(v) for v in val]
        if isinstance(val, dict):
            return {str(k): StateAbstractor._json_clean(v) for k, v in sorted(val.items(), key=lambda kv: (type(kv[0]).__name__, str(kv[0])))}
        if isinstance(val, float) and not math.isfinite(val):
            raise ValueError("state feature must be finite")
        return val

    def abstract_code(self, state_dict, drop_keys=()):
        """Map mixed continuous/discrete dict to canonical JSON-native quantized bisimulation-ready key and signature."""
        if not isinstance(state_dict, dict):
            raise ValueError("state_dict must be a dict")
        dropped = {str(d) for d in (drop_keys or ())}
        canon = {}
        bw = self.bucket_width
        for k in sorted(state_dict.keys(), key=lambda key: (type(key).__name__, str(key))):
            sk = str(k)
            if sk in dropped or k in dropped:
                continue
            v = state_dict[k]
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                fv = float(v)
                if not math.isfinite(fv):
                    raise ValueError(f"state feature {sk} must be finite")
                if abs(fv) >= 1e12 * bw:
                    canon[sk] = fv
                else:
                    canon[sk] = round(round(fv / bw) * bw, 6)
            else:
                canon[sk] = self._json_clean(v)
        payload = json.dumps(canon, sort_keys=True, separators=(",", ":"), allow_nan=False)
        sig = "abs_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
        return {"signature": sig, "canonical": canon}

    def fit_bisimulation(self, transitions, tv_thresh=0.15):
        """Merge raw abstract state keys sharing matching action -> outcome distributions (all-pairs epsilon-bisimulation)."""
        if not isinstance(transitions, (list, tuple)):
            raise ValueError("transitions must be a sequence")
        if isinstance(tv_thresh, bool) or not math.isfinite(float(tv_thresh)) or float(tv_thresh) < 0.0:
            raise ValueError("tv_thresh must be finite >= 0")
        tv_lim = float(tv_thresh)
        # Collect empirical P(outcome | state, action)
        counts = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        all_states = set()
        for row in transitions:
            st = str(row["state"])
            act = str(row["action"])
            out = str(row["outcome"])
            all_states.add(st)
            counts[st][act][out] += 1.0

        def _dists_compatible(s1, s2):
            acts1 = set(counts[s1].keys())
            acts2 = set(counts[s2].keys())
            shared = acts1 & acts2
            if not shared or acts1 != acts2:
                return False
            for act in shared:
                d1, d2 = counts[s1][act], counts[s2][act]
                t1 = sum(d1.values())
                t2 = sum(d2.values())
                outcomes = set(d1.keys()) | set(d2.keys())
                tv = 0.5 * sum(abs((d1.get(o, 0.0) / t1) - (d2.get(o, 0.0) / t2)) for o in outcomes)
                if tv > tv_lim:
                    return False
            return True

        ordered = sorted(all_states)
        classes = []
        state_to_class = {}
        for st in ordered:
            placed = False
            for idx, members in enumerate(classes):
                if all(_dists_compatible(st, m) for m in members):
                    members.append(st)
                    state_to_class[st] = f"bisim_{idx + 1}"
                    placed = True
                    break
            if not placed:
                classes.append([st])
                state_to_class[st] = f"bisim_{len(classes)}"
        return {
            "state_to_class": state_to_class,
            "num_raw_states": len(ordered),
            "num_classes": len(classes),
            "compression_ratio": (len(ordered) / max(1, len(classes))) if ordered else 1.0,
        }
