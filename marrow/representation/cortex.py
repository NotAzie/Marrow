"""Unified Phase 4 RepresentationCortex bridging Phase 3 perception, vector-symbolic bindings, graphs, and schemas. Contract: contracts/representation/cortex.md"""

import math
from marrow.representation.graphs import EpisodicTraceStore, KnowledgeGraph, StateAbstractor
from marrow.representation.schemas import ProcedureInducer, SchemaLibrary
from marrow.representation.spaces import ConceptSpace, LatentSpace, SymbolicSpace, SymbolTable


class RepresentationCortex:
    """Closed-loop neuro-symbolic representation engine maintaining unified latent/VSA, graphical, episodic, and procedural structures."""

    def __init__(self, latent_dim=6, vsa_dim=512, seed=17, max_traces=512):
        self.latent_dim = int(latent_dim)
        self.latent = LatentSpace(input_dim=12, latent_dim=self.latent_dim, lr=0.08)
        self.symbolic = SymbolicSpace(dim=int(vsa_dim), seed=int(seed))
        self.symbols = SymbolTable()
        self.concepts = ConceptSpace(latent_dim=self.latent_dim, min_variance=0.03)
        self.graph = KnowledgeGraph()
        self.episodes = EpisodicTraceStore(max_traces=int(max_traces))
        self.abstractor = StateAbstractor(bucket_width=0.25)
        self.schemas = SchemaLibrary()
        self.inducer = ProcedureInducer(min_support=2)
        self._procedures = {}
        self._step_count = 0

    @staticmethod
    def _extract_feature_vec(scene_percept):
        """Deterministic 12-D summary feature vector from a Phase 3 `ScenePercept` dict."""
        objs = list(scene_percept.get("tracked_objects") or [])
        n_obj = float(len(objs))
        occ_cnt = float(sum(1 for o in objs if o.get("occluded")))
        mean_x = sum(float(o["x"]) for o in objs) / max(1.0, n_obj)
        mean_y = sum(float(o["y"]) for o in objs) / max(1.0, n_obj)
        mean_spd = sum(math.hypot(float(o.get("vx", 0.0)), float(o.get("vy", 0.0))) for o in objs) / max(1.0, n_obj)
        mods = scene_percept.get("modalities") or {}
        vis = mods.get("vision") or {}
        aud = mods.get("hearing") or {}
        ldr = mods.get("lidar") or {}
        lang = mods.get("language") or {}
        attn = scene_percept.get("attention") or {}
        anoms = list(scene_percept.get("anomalies") or [])
        return [
            min(10.0, n_obj),
            min(10.0, occ_cnt),
            max(-5.0, min(5.0, mean_x)),
            max(-5.0, min(5.0, mean_y)),
            min(10.0, mean_spd),
            float(vis.get("edge_energy", 0.0)) / 100.0,
            float(vis.get("motion_ratio", 0.0)),
            float(aud.get("rms", 0.0)),
            float(ldr.get("min_range", 1.0)),
            float(lang.get("confidence", 0.0)),
            float(len(attn.get("attended") or ())),
            float(len(anoms)),
        ]

    def compose_proposition(self, agent, relation, patient, attributes=None):
        """Construct non-commutative role-bound VSA vector `AGENT (*) agent + RELATION (*) relation + PATIENT (*) patient`."""
        parts = [
            self.symbolic.bind_role("AGENT", self.symbolic.symbol(str(agent)), order=1),
            self.symbolic.bind_role("RELATION", self.symbolic.symbol(str(relation)), order=2),
            self.symbolic.bind_role("PATIENT", self.symbolic.symbol(str(patient)), order=3),
        ]
        for k, v in sorted((attributes or {}).items()):
            parts.append(self.symbolic.bind_role(f"ATTR_{str(k).upper()}", self.symbolic.symbol(str(v)), order=4))
        return self.symbolic.bundle(parts)

    def query_role(self, composite_vec, role_name, order=1, top_k=3):
        """Algebraically unbind filler vector for `role_name` from `composite_vec` and match against vocab."""
        probe = self.symbolic.unbind_role(composite_vec, role_name, order=order)
        return self.symbolic.query_closest(probe, top_k=top_k)

    def encode_scene(self, scene_percept):
        """Atomically ingest a Phase 3 `ScenePercept` into latent, VSA/SSP, symbol, concept, graph, and bisimulation state."""
        if not isinstance(scene_percept, dict):
            raise ValueError("scene_percept must be a dict")
        ts = int(scene_percept.get("timestamp_ns", 0))
        if isinstance(scene_percept.get("timestamp_ns", 0), bool) or ts < 0:
            raise ValueError("timestamp_ns must be non-negative")

        objs = list(scene_percept.get("tracked_objects") or [])
        for o in objs:
            if not isinstance(o, dict) or "track_id" not in o or "x" not in o or "y" not in o:
                raise ValueError("tracked_objects entries must carry track_id, x, y")
            if isinstance(o["x"], bool) or isinstance(o["y"], bool) or not (math.isfinite(float(o["x"])) and math.isfinite(float(o["y"]))):
                raise ValueError("tracked object coordinates must be finite non-bool scalars")
            if "existence_prob" in o and not (0.0 <= float(o["existence_prob"]) <= 1.0):
                raise ValueError("existence_prob must be in [0, 1]")

        fvec = self._extract_feature_vec(scene_percept)
        if any(not math.isfinite(v) for v in fvec):
            raise ValueError("scene_percept features contain non-finite scalar")

        # Snapshot mutable internals so any downstream failure rolls back without partial state corruption
        snapshot = self.export_state()
        try:
            lat = self.latent.observe(fvec)
            z = lat["z"]

            scene_node = f"scene_{self._step_count + 1}"
            self.graph.add_node(scene_node, kind="scene", level=2, attrs={"step": self._step_count + 1, "timestamp_ns": ts})

            bound_items = []
            for o in objs:
                tid = str(o["track_id"])
                meta = dict(o.get("meta") or {})
                color = str(meta.get("color", "unknown"))
                self.symbols.intern(tid, sym_type="object", referent_id=tid, metadata={"color": color})
                if color != "unknown":
                    self.symbols.intern(color, sym_type="property")
                    rgb = meta.get("rgb") or (128, 128, 128)
                    obj_z = [
                        float(rgb[0]) / 255.0,
                        float(rgb[1]) / 255.0,
                        float(rgb[2]) / 255.0,
                        float(o["x"]),
                        float(o["y"]),
                        float(meta.get("area_ratio", 0.05)),
                    ][: self.latent_dim]
                    while len(obj_z) < self.latent_dim:
                        obj_z.append(0.0)
                    self.concepts.observe_example(color, obj_z, attributes={"color": color}, parent=None)
                self.graph.add_node(tid, kind="object", level=1, attrs={"x": float(o["x"]), "y": float(o["y"]), "color": color, "occluded": bool(o.get("occluded", False))})
                self.graph.add_edge(tid, "part_of", scene_node, edge_type="semantic", confidence=float(o.get("existence_prob", 1.0)), provenance="RepresentationCortex")

                id_vec = self.symbolic.symbol(tid)
                col_vec = self.symbolic.symbol(color)
                pos_vec = self.symbolic.encode_pos(float(o["x"]), float(o["y"]))
                obj_vsa = self.symbolic.bundle([id_vec, self.symbolic.bind_role("COLOR", col_vec, order=1), pos_vec])
                bound_items.append(obj_vsa)

            sg = scene_percept.get("scene_graph") or {}
            for e in (sg.get("edges") or []):
                for rel in (e.get("relations") or []):
                    self.graph.add_edge(str(e["src"]), str(rel), str(e["dst"]), edge_type="semantic", confidence=0.9, provenance="SceneGraphBuilder")

            lang_frames = ((scene_percept.get("modalities") or {}).get("language") or {}).get("clauses") or []
            for lf in lang_frames:
                ag = str(lf.get("agent", "")).strip()
                pred = str(lf.get("predicate", "")).strip()
                pt = str(lf.get("patient", "")).strip()
                if ag:
                    self.symbols.intern(ag, sym_type="entity")
                if pred:
                    self.symbols.intern(pred, sym_type="relation", arity=2 if pt else 1)
                if pt:
                    self.symbols.intern(pt, sym_type="entity")
                if ag and pred and pt and not lf.get("negated", False):
                    self.graph.add_edge(ag, pred, pt, edge_type="semantic", confidence=float(lf.get("certainty", 0.8)), provenance="LanguageCortex")
                    bound_items.append(self.compose_proposition(ag, pred, pt))

            if bound_items:
                scene_vsa = self.symbolic.bundle(bound_items)
            else:
                scene_vsa = self.symbolic.symbol("empty_scene")

            abs_info = self.abstractor.abstract_code({"n_obj": len(objs), "z0": z[0], "z1": z[1] if len(z) > 1 else 0.0})
            self._step_count += 1
        except Exception:
            self.load_state(snapshot)
            raise
        return {
            "step": self._step_count,
            "timestamp_ns": ts,
            "latent_z": z,
            "recon_error": lat["recon_error"],
            "scene_vsa": scene_vsa,
            "abstract_state": abs_info["signature"],
            "symbol_count": len(self.symbols.all_names()),
            "node_count": len(self.graph._nodes),
            "edge_count": len(self.graph._edges),
        }

    def ingest_episode(self, episode_id, steps, outcome="unknown", solved=False, timestamp_ns=0, causal_edges=None):
        """Atomically record trajectory, induce lifted `ProceduralSchema` macros, and sync causal edges."""
        vecs = []
        for st in (steps or []):
            act = str(st.get("action", "noop")) if isinstance(st, dict) else str(st)
            toks = act.split()
            if toks:
                vecs.append(self.symbolic.symbol(toks[0].lower()))
        sum_vec = self.symbolic.bundle(vecs) if vecs else self.symbolic.symbol("empty_episode")
        snapshot = self.export_state()
        try:
            tr = self.episodes.add_trace(episode_id=episode_id, steps=steps, outcome=outcome, solved=solved, timestamp_ns=timestamp_ns, summary_vec=sum_vec)
            induced = self.inducer.induce(self.episodes.all_traces())
            for proc in induced:
                self._procedures[proc.name] = proc
            if causal_edges:
                self.graph.sync_causal_edges(causal_edges)
        except Exception:
            self.load_state(snapshot)
            raise
        return {
            "trace_id": tr["trace_id"],
            "induced_procedures": sorted(self._procedures.keys()),
        }

    def procedures(self):
        return {k: v for k, v in self._procedures.items()}

    def export_state(self):
        return {
            "step_count": self._step_count,
            "latent_dim": self.latent_dim,
            "latent": self.latent.export_state(),
            "symbolic": self.symbolic.export_state(),
            "symbols": self.symbols.export_state(),
            "concepts": self.concepts.export_state(),
            "graph": self.graph.export_state(),
            "episodes": self.episodes.export_state(),
            "schemas": self.schemas.export_state(),
            "procedures": {k: v.export_state() for k, v in self._procedures.items()},
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            return
        backup = self.export_state()
        try:
            self._step_count = int(data.get("step_count", 0))
            self.latent.load_state(data.get("latent"))
            self.symbolic.load_state(data.get("symbolic"))
            self.symbols.load_state(data.get("symbols"))
            self.concepts.load_state(data.get("concepts"))
            self.graph.load_state(data.get("graph"))
            self.episodes.load_state(data.get("episodes"))
            self.schemas.load_state(data.get("schemas"))
            from marrow.representation.schemas import ProceduralSchema
            self._procedures = {
                str(k): ProceduralSchema.from_state(v)
                for k, v in (data.get("procedures") or {}).items()
            }
        except Exception:
            if backup != data:
                self._step_count = int(backup["step_count"])
                self.latent.load_state(backup["latent"])
                self.symbolic.load_state(backup["symbolic"])
                self.symbols.load_state(backup["symbols"])
                self.concepts.load_state(backup["concepts"])
                self.graph.load_state(backup["graph"])
                self.episodes.load_state(backup["episodes"])
                self.schemas.load_state(backup["schemas"])
                from marrow.representation.schemas import ProceduralSchema
                self._procedures = {str(k): ProceduralSchema.from_state(v) for k, v in backup["procedures"].items()}
            raise
