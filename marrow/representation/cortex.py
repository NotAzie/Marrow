"""Unified Phase 4 RepresentationCortex bridging Phase 3 perception, vector-symbolic bindings, graphs, and schemas. Contract: contracts/representation/cortex.md"""

import math
from marrow.epistemic.text_grounding import ContrastiveTextGrounder
from marrow.representation.graphs import EpisodicTraceStore, KnowledgeGraph, StateAbstractor
from marrow.representation.schemas import ProcedureInducer, SchemaLibrary
from marrow.representation.spaces import ConceptSpace, LatentSpace, SymbolicSpace, SymbolTable


class RepresentationCortex:
    """Closed-loop neuro-symbolic representation engine maintaining unified latent/VSA, graphical, episodic, and procedural structures."""

    def __init__(self, latent_dim=6, vsa_dim=512, seed=17, max_traces=4096):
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
        self._was_holding = False
        self._last_block_pos = None
        self._role_colors = {}
        self.text_grounder = ContrastiveTextGrounder()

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

    def encode_scene(self, scene_percept, effector_pos=None):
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
            belief_entities = self.project_belief_entities(scene_percept, effector_pos=effector_pos)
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
            "belief_entities": belief_entities,
        }

    def project_belief_entities(self, scene_percept, effector_pos=None):
        """Derive grounded relational entity beliefs strictly from visible percepts, permanence tracks, concepts, and sensor modalities."""
        objs = list(scene_percept.get("tracked_objects") or ())
        mods = scene_percept.get("modalities") or {}
        vis_objs = list((mods.get("vision") or {}).get("objects") or ())
        touch_mod = mods.get("touch") or {}
        lidar_mod = mods.get("lidar") or {}

        # Prefer instantaneous visible detections (`vision.objects`) so fast IK displacements have zero Kalman filter lag;
        # fall back to `ObjectPermanenceTracker` (`tracked_objects`) for occluded objects (e.g., block hidden under gripper).
        _NEUTRAL_COLORS = {"gray", "grey", "black", "white", "unknown"}
        by_color_vis = {}
        vis_chromatic = []
        for vo in vis_objs:
            col = str(vo.get("color", "unknown")).lower()
            area = float(vo.get("area", 0))
            entry = {
                "x": float(vo["x"]),
                "y": float(vo["y"]),
                "area": area,
                "color": col,
                "occluded": False,
                "missed_frames": 0,
            }
            score = (float(vo.get("confidence", 0.5)), area)
            prev = by_color_vis.get(col)
            if prev is None or score > prev[0]:
                by_color_vis[col] = (score, entry)
            if col not in _NEUTRAL_COLORS:
                vis_chromatic.append(entry)

        by_color_occ = {}
        for o in objs:
            prob = float(o.get("existence_prob", 0.0))
            if prob < 0.35:
                continue
            col = str((o.get("meta") or {}).get("color", "unknown")).lower()
            missed = int(o.get("missed_frames", o.get("missed", 0)))
            if not o.get("occluded", False):
                if col not in by_color_vis:
                    entry = {
                        "x": float(o["x"]),
                        "y": float(o["y"]),
                        "area": float((o.get("meta") or {}).get("area", 0)),
                        "color": col,
                        "occluded": False,
                        "missed_frames": 0,
                    }
                    by_color_vis[col] = ((prob, int(o.get("hits", 1))), entry)
                    if col not in _NEUTRAL_COLORS:
                        vis_chromatic.append(entry)
            elif missed <= 6:
                score = (-missed, prob, int(o.get("hits", 1)))
                prev = by_color_occ.get(col)
                if prev is None or score > prev[0]:
                    by_color_occ[col] = (score, {"x": float(o["x"]), "y": float(o["y"]), "occluded": True, "missed_frames": missed})

        in_contact = bool(
            touch_mod
            and (touch_mod.get("gesture", "none") != "none" or float(touch_mod.get("max_contacts", 0)) > 0)
        )

        # Ground effector / goal / manipulandum colors via visuo-proprioception + morphology (palette-invariant).
        ee_col = self._role_colors.get("ee")
        blk_col = self._role_colors.get("block")
        goal_col = self._role_colors.get("goal")

        if effector_pos is not None and by_color_vis:
            eff_nx = (float(effector_pos[0]) + 1.0) / 2.0
            eff_ny = (1.0 - float(effector_pos[1])) / 1.5
            vis_cands = [item[1] for item in by_color_vis.values()]
            ee_cur = (by_color_vis.get(ee_col) or (None, None))[1] if ee_col else None
            cur_match = (
                ee_cur is not None
                and math.hypot(2.0 * (ee_cur["x"] - eff_nx), 1.5 * (ee_cur["y"] - eff_ny)) <= 0.14
            )
            if not cur_match:
                near = [
                    o for o in vis_cands
                    if math.hypot(2.0 * (o["x"] - eff_nx), 1.5 * (o["y"] - eff_ny)) <= 0.14
                ]
                if near:
                    best_ee = min(
                        near,
                        key=lambda o: (
                            0 if o.get("area", 9) <= 12 else 1,
                            math.hypot(2.0 * (o["x"] - eff_nx), 1.5 * (o["y"] - eff_ny)),
                        ),
                    )
                    if best_ee["color"] != ee_col:
                        ee_col = best_ee["color"]
                        self._role_colors["ee"] = ee_col
                        if blk_col == ee_col:
                            blk_col = None
                            self._role_colors.pop("block", None)
                        if goal_col == ee_col:
                            goal_col = None
                            self._role_colors.pop("goal", None)
        elif not ee_col and "blue" in by_color_vis:
            ee_col = "blue"

        # Detect cross-episode palette shift: if cached goal color disappeared when another large chromatic blob is present.
        other_chrom = [o for o in vis_chromatic if o["color"] != ee_col]
        if goal_col and goal_col not in by_color_vis and any(o["area"] >= 13 for o in other_chrom):
            self._role_colors.pop("goal", None)
            self._role_colors.pop("block", None)
            self._last_block_pos = None
            goal_col = None
            blk_col = None
        if not goal_col:
            large_chrom = [o for o in other_chrom if o["area"] >= 13]
            if large_chrom:
                goal_col = max(large_chrom, key=lambda o: o["area"])["color"]
                self._role_colors["goal"] = goal_col
            elif "green" in by_color_vis and ee_col != "green":
                goal_col = "green"

        if blk_col and blk_col not in by_color_vis and blk_col not in by_color_occ:
            unmapped_small = [o for o in other_chrom if o["color"] != goal_col and o["area"] <= 12]
            if unmapped_small:
                self._role_colors.pop("block", None)
                self._last_block_pos = None
                blk_col = None
        if not blk_col:
            small_chrom = [o for o in other_chrom if o["color"] != goal_col and o["area"] <= 12]
            if small_chrom:
                blk_col = min(small_chrom, key=lambda o: o["area"])["color"]
                self._role_colors["block"] = blk_col
            elif "red" in by_color_vis or "red" in by_color_occ:
                if ee_col != "red" and goal_col != "red":
                    blk_col = "red"

        ee_obj = (by_color_vis.get(ee_col) or (None, None))[1] if ee_col else None
        vis_blk = (by_color_vis.get(blk_col) or (None, None))[1] if blk_col else None
        occ_blk = (by_color_occ.get(blk_col) or (None, None))[1] if blk_col else None
        goal_obj = (by_color_vis.get(goal_col) or (None, None))[1] if goal_col else None

        if vis_blk is not None:
            blk_obj = vis_blk
            self._last_block_pos = [float(vis_blk["x"]), float(vis_blk["y"])]
        elif in_contact and ee_obj is not None:
            self._last_block_pos = [float(ee_obj["x"]), float(ee_obj["y"])]
            blk_obj = {
                "x": self._last_block_pos[0],
                "y": self._last_block_pos[1],
                "occluded": True,
                "missed_frames": 0,
            }
        elif self._last_block_pos is not None:
            blk_obj = {
                "x": self._last_block_pos[0],
                "y": self._last_block_pos[1],
                "occluded": True,
                "missed_frames": 1,
            }
        else:
            blk_obj = occ_blk

        lidar_clear = (
            (not bool(lidar_mod.get("obstacle_close", False)))
            and float(lidar_mod.get("min_range", 1.0)) >= 0.08
        )

        belief = {}
        if ee_obj is not None and goal_obj is not None and (blk_obj is not None or in_contact or self._was_holding):
            holding = bool(in_contact)
            at_goal_ee = math.hypot(
                2.0 * (float(ee_obj["x"]) - float(goal_obj["x"])),
                1.5 * (float(ee_obj["y"]) - float(goal_obj["y"])),
            ) <= 0.11

            if holding:
                at_block = True
            elif blk_obj is not None:
                d_blk = math.hypot(
                    2.0 * (float(ee_obj["x"]) - float(blk_obj["x"])),
                    1.5 * (float(ee_obj["y"]) - float(blk_obj["y"])),
                )
                if blk_obj.get("occluded", False):
                    at_block = d_blk <= 0.16 and (int(blk_obj.get("missed_frames", 0)) <= 4 or self._last_block_pos is not None)
                else:
                    at_block = d_blk <= 0.105
            else:
                at_block = False

            if holding:
                block_at_goal = False
            elif blk_obj is not None and not blk_obj.get("occluded", False):
                block_at_goal = (
                    math.hypot(
                        2.0 * (float(blk_obj["x"]) - float(goal_obj["x"])),
                        1.5 * (float(blk_obj["y"]) - float(goal_obj["y"])),
                    )
                    <= 0.13
                )
            else:
                block_at_goal = bool(self._was_holding and at_goal_ee)

            self._was_holding = holding
            belief["ee"] = {"at_block": bool(at_block), "at_goal": bool(at_goal_ee), "holding": holding}
            belief["block"] = {"at_goal": bool(block_at_goal)}
            if touch_mod or "touch" in mods:
                belief["tactile"] = {"in_contact": holding, "slip": False}
            if lidar_mod:
                belief["lidar"] = {"clear": bool(lidar_clear)}

            self.graph.add_node("ee_belief", kind="belief_entity", level=1, attrs=dict(belief["ee"]))
            self.graph.add_node("block_belief", kind="belief_entity", level=1, attrs=dict(belief["block"]))
            if at_block:
                self.graph.add_edge("ee_belief", "at", "block_belief", edge_type="semantic", confidence=0.9, provenance="RepresentationCortex")
            if at_goal_ee:
                self.graph.add_edge("ee_belief", "at", "goal_belief", edge_type="semantic", confidence=0.9, provenance="RepresentationCortex")
            if holding:
                self.graph.add_edge("ee_belief", "holding", "block_belief", edge_type="semantic", confidence=0.95, provenance="RepresentationCortex")
        elif lidar_mod or scene_percept.get("anomalies"):
            belief["sensors"] = {
                "lidar_clear": bool(lidar_clear),
                "anomaly": bool(scene_percept.get("anomalies")),
            }
        return belief

    def start_text_episode(self, init_text, legal_actions=()):
        """Initialize symbolic text-slot grounding in RepresentationCortex for text-only episodes."""
        ents = self.text_grounder.start_episode(init_text, legal_actions)
        for ent_id in ents:
            self.symbols.intern(str(ent_id), sym_type="entity")
            self.graph.add_node(str(ent_id), kind="text_entity", level=1, attrs=dict(ents[ent_id]))
        return ents

    def ground_text_step(self, previous_action, text_obs, prev_legal=None, next_legal=None):
        """Advance text-slot representation on a transition and update graph/symbol tables."""
        if previous_action is not None:
            self.text_grounder.observe_transition(
                previous_action,
                text_obs,
                prev_legal=prev_legal,
                next_legal=next_legal,
            )
        ents = self.text_grounder.entities()
        for ent_id, attrs in ents.items():
            self.symbols.intern(str(ent_id), sym_type="entity")
            self.graph.add_node(str(ent_id), kind="text_entity", level=1, attrs=dict(attrs))
        return ents, self.text_grounder.target_entity()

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
            "was_holding": self._was_holding,
            "last_block_pos": list(self._last_block_pos) if self._last_block_pos is not None else None,
            "role_colors": dict(self._role_colors),
            "latent_dim": self.latent_dim,
            "latent": self.latent.export_state(),
            "symbolic": self.symbolic.export_state(),
            "symbols": self.symbols.export_state(),
            "concepts": self.concepts.export_state(),
            "graph": self.graph.export_state(),
            "episodes": self.episodes.export_state(),
            "schemas": self.schemas.export_state(),
            "procedures": {k: v.export_state() for k, v in self._procedures.items()},
            "text_grounder": self.text_grounder.export_state(),
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            return
        backup = self.export_state()
        try:
            self._step_count = int(data.get("step_count", 0))
            self._was_holding = bool(data.get("was_holding", False))
            lbp = data.get("last_block_pos")
            self._last_block_pos = [float(lbp[0]), float(lbp[1])] if isinstance(lbp, (list, tuple)) and len(lbp) == 2 else None
            rc_map = data.get("role_colors")
            self._role_colors = {str(k): str(v) for k, v in rc_map.items()} if isinstance(rc_map, dict) else {}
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
            if isinstance(data.get("text_grounder"), dict):
                self.text_grounder.load_state(data["text_grounder"])
        except Exception:
            if backup != data:
                self._step_count = int(backup["step_count"])
                self._was_holding = bool(backup.get("was_holding", False))
                self._last_block_pos = backup.get("last_block_pos")
                self._role_colors = dict(backup.get("role_colors") or {})
                self.latent.load_state(backup["latent"])
                self.symbolic.load_state(backup["symbolic"])
                self.symbols.load_state(backup["symbols"])
                self.concepts.load_state(backup["concepts"])
                self.graph.load_state(backup["graph"])
                self.episodes.load_state(backup["episodes"])
                self.schemas.load_state(backup["schemas"])
                from marrow.representation.schemas import ProceduralSchema
                self._procedures = {str(k): ProceduralSchema.from_state(v) for k, v in backup["procedures"].items()}
                self.text_grounder.load_state(backup.get("text_grounder"))
            raise
