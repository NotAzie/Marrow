"""Unified closed-loop PerceptualCortex composing all 14 Phase 3 capabilities. Contract: contracts/perception/cortex.md"""

import math

from marrow.embodiment.sensors import analyze_lidar_scan, decode_linux_input_events, recognize_touch_gestures
from marrow.perception.modalities import AuditoryCortex, LanguageCortex, Percept, VisionCortex
from marrow.perception.scene import (
    AffordanceDetector,
    AttentionRouter,
    BayesianPerceptionFusion,
    PerceptualAnomalyDetector,
    SceneGraphBuilder,
)
from marrow.perception.temporal_tracking import EventDetector, ObjectPermanenceTracker, TemporalPerceptor


class PerceptualCortex:
    """Closed-loop precision-weighted perceptual inference pipeline across vision, audio, touch, LiDAR, and language."""

    def __init__(self, bandwidth_budget=8, reach_radius=1.2, safe_clearance=0.20):
        self.vision = VisionCortex()
        self.audio = AuditoryCortex()
        self.language = LanguageCortex()
        self.tracker = ObjectPermanenceTracker()
        self.events = EventDetector()
        self.temporal = TemporalPerceptor()
        self.scene_builder = SceneGraphBuilder()
        self.affordances = AffordanceDetector(reach_radius=reach_radius, safe_clearance=safe_clearance)
        self.attention = AttentionRouter(bandwidth_budget=bandwidth_budget)
        self.fusion = BayesianPerceptionFusion()
        self.anomalies = PerceptualAnomalyDetector()
        self._prev_rgb = None
        self._step_count = 0

    def export_state(self):
        return {
            "step_count": self._step_count,
            "bandwidth_budget": self.attention.bandwidth_budget,
            "reach_radius": self.affordances.reach_radius,
            "safe_clearance": self.affordances.safe_clearance,
            "prev_log_spec": list(self.audio._prev_log_spec) if self.audio._prev_log_spec is not None else None,
            "tracker": self.tracker.export_state(),
            "events": self.events.export_state(),
            "temporal": self.temporal.export_state(),
            "anomalies": self.anomalies.export_state(),
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            return
        self._step_count = int(data.get("step_count", 0))
        pls = data.get("prev_log_spec")
        self.audio._prev_log_spec = [float(v) for v in pls] if isinstance(pls, list) else None
        self.tracker.load_state(data.get("tracker"))
        self.events.load_state(data.get("events"))
        self.temporal.load_state(data.get("temporal"))
        self.anomalies.load_state(data.get("anomalies"))

    @classmethod
    def from_state(cls, data, bandwidth_budget=8, reach_radius=1.2, safe_clearance=0.20):
        cx = cls(bandwidth_budget=bandwidth_budget, reach_radius=reach_radius, safe_clearance=safe_clearance)
        if isinstance(data, dict):
            cx.load_state(data)
        return cx

    def process_sensor_ring(self, ring, dt_s=0.1, text=None, goal_keywords=(), effector_pos=(0.5, 0.5)):
        """Drain latest multimodal `SensorFrame` packets from an embodiment `MediaStreamRing` and run `process_step`."""
        frames = ring.drain() if hasattr(ring, "drain") else list(ring or [])
        rgb_frame = None
        audio_pcm = None
        lidar_ranges = None
        touch_frames = None
        ts = 0
        for fr in frames:
            mod = str(getattr(fr, "modality", "")).lower()
            t_ns = int(getattr(fr, "timestamp_ns", 0))
            if t_ns >= ts:
                ts = t_ns
            data = getattr(fr, "data", None)
            meta = dict(getattr(fr, "metadata", None) or {})
            if mod in ("camera", "vision", "rgb") and isinstance(data, dict) and "rgb" in data:
                rgb_frame = (int(data["width"]), int(data["height"]), data["rgb"])
            elif mod in ("camera", "vision", "rgb") and data is not None and "width" in meta and "height" in meta:
                rgb_frame = (int(meta["width"]), int(meta["height"]), data)
            elif mod in ("audio", "hearing", "mic", "microphone") and data is not None:
                audio_pcm = data
            elif mod in ("lidar", "range") and data is not None:
                lidar_ranges = data
            elif mod in ("touch", "tactile") and data is not None:
                if meta and "in_contact" in meta:
                    if meta.get("in_contact"):
                        touch_frames = [{"ts_ns": t_ns, "contacts": {0: {"id": 1, "x": 100, "y": 100}}}]
                    else:
                        touch_frames = [{"ts_ns": t_ns, "contacts": {}}]
                elif isinstance(data, dict):
                    if data.get("contact") or data.get("in_contact"):
                        touch_frames = [{"ts_ns": t_ns, "contacts": {0: {"id": 1, "x": 100, "y": 100}}}]
                    else:
                        touch_frames = [{"ts_ns": t_ns, "contacts": {}}]
                elif isinstance(data, (bytes, bytearray)) or (isinstance(data, list) and (not data or isinstance(data[0], dict))):
                    touch_frames = data
                elif isinstance(data, list) and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in data):
                    in_c = (max(data) > 0.05) if data else False
                    touch_frames = [{"ts_ns": t_ns, "contacts": {0: {"id": 1, "x": 100, "y": 100}} if in_c else {}}]
        return self.process_step(
            timestamp_ns=ts, dt_s=dt_s, rgb_frame=rgb_frame, audio_pcm=audio_pcm,
            lidar_ranges=lidar_ranges, touch_frames=touch_frames, text=text,
            goal_keywords=goal_keywords, effector_pos=effector_pos,
        )

    def process_step(
        self,
        timestamp_ns=0,
        dt_s=0.1,
        rgb_frame=None,
        audio_pcm=None,
        lidar_ranges=None,
        touch_frames=None,
        text=None,
        named_measurements=None,
        paired_modalities=None,
        goal_keywords=(),
        effector_pos=(0.5, 0.5),
        named_spatial_measurements=None,
    ):
        """Process one multimodal sensory step into unified tracked objects, scene graph, affordances, fusion, events, and anomalies."""
        if int(timestamp_ns) < 0:
            raise ValueError("timestamp_ns must be non-negative")
        if float(dt_s) <= 0.0 or not math.isfinite(float(dt_s)):
            raise ValueError("dt_s must be finite and > 0")

        ts = int(timestamp_ns)
        all_percepts = []
        scalars = {}
        vision_res = None
        audio_res = None
        lang_res = None
        lidar_res = None
        touch_res = None
        vis_dets = []
        lidar_min_dist = 1.0

        # Decode/validate ALL inputs upfront before mutating stateful sub-components (all-or-nothing step)
        if rgb_frame is not None:
            w, h, rgb_bytes = rgb_frame
            vision_res = self.vision.process_rgb(w, h, rgb_bytes, prev_rgb_bytes=self._prev_rgb, timestamp_ns=ts)
            vis_dets = vision_res["objects"]
            all_percepts.extend(vision_res["percepts"])
            scalars["vision_motion"] = vision_res["motion_ratio"]
            scalars["vision_saliency"] = vision_res["mean_saliency"]

        if lidar_ranges is not None:
            lidar_res = analyze_lidar_scan(lidar_ranges, min_safe_dist=self.affordances.safe_clearance)
            lidar_min_dist = float(lidar_res["min_range"])
            scalars["lidar_min_dist"] = lidar_min_dist
            hazard_sal = 0.95 if lidar_res["obstacle_close"] else 0.15
            all_percepts.append(Percept(
                modality="lidar",
                timestamp_ns=ts,
                entity_id="lidar_clearance",
                pos=(0.0, 0.0),
                value=lidar_min_dist,
                precision=80.0,
                saliency=hazard_sal,
                confidence=0.95,
                features=dict(lidar_res),
                provenance="embodiment.sensors",
            ))

        if touch_frames is not None:
            syn_frames = decode_linux_input_events(touch_frames) if isinstance(touch_frames, (bytes, bytearray)) else touch_frames
            touch_res = recognize_touch_gestures(syn_frames)
            if isinstance(touch_res, dict) and touch_res.get("gesture", "none") != "none":
                contacts = float(touch_res.get("max_contacts", 1))
                scalars["touch_count"] = contacts
                all_percepts.append(Percept(
                    modality="touch",
                    timestamp_ns=ts,
                    entity_id="touch_surface",
                    pos=(0.0, 0.0),
                    value=contacts,
                    precision=60.0,
                    saliency=0.80,
                    confidence=0.92,
                    features=dict(touch_res),
                    provenance="embodiment.sensors",
                ))
            else:
                scalars["touch_count"] = 0.0

        lang_frames = []
        if text is not None:
            lang_res = self.language.process_text(text, timestamp_ns=ts)
            lang_frames = lang_res["clauses"]
            all_percepts.extend(lang_res["percepts"])

        fused = None
        if named_measurements:
            fused = self.fusion.fuse(named_measurements)
        fused_spatial = None
        if named_spatial_measurements:
            fused_spatial = self.fusion.fuse_nd(named_spatial_measurements)

        if audio_pcm is not None:
            audio_res = self.audio.process_pcm(audio_pcm, timestamp_ns=ts)
            all_percepts.extend(audio_res["percepts"])
            scalars["audio_rms"] = audio_res["rms"]
            scalars["audio_flux"] = audio_res["spectral_flux"]

        if rgb_frame is not None:
            self._prev_rgb = bytes(rgb_frame[2])

        # Object permanence tracking + events + anomalies + attention
        tracked_objects = self.tracker.step(vis_dets, dt_s=dt_s, timestamp_ns=ts)
        detected_events = self.events.update(scalars, timestamp_ns=ts)
        if audio_res is not None and audio_res["onset"]:
            detected_events.append({
                "channel": "audio_onset",
                "timestamp_ns": ts,
                "kind": "spectral_onset",
                "value": audio_res["spectral_flux"],
                "z_score": audio_res["spectral_flux"] / max(1e-6, self.audio.onset_flux_thresh),
                "cusum": audio_res["spectral_flux"],
            })
        if lidar_res is not None and lidar_res["obstacle_close"]:
            detected_events.append({
                "channel": "lidar_hazard",
                "timestamp_ns": ts,
                "kind": "clearance_breach",
                "value": lidar_min_dist,
                "z_score": 5.0,
                "cusum": 5.0,
            })
        for ev in detected_events:
            self.temporal.record(ev["kind"], ts, channel=ev["channel"])

        anomalies = self.anomalies.update(scalars, paired_modalities=paired_modalities, timestamp_ns=ts)
        scene_graph = self.scene_builder.build(tracked_objects, language_frames=lang_frames)
        for contr in scene_graph.get("cross_modal_contradictions", []):
            anomalies.append({
                "kind": "cross_modal_contradiction",
                "channel": "language",
                "reason": contr["reason"],
                "clause": contr.get("clause", ""),
                "timestamp_ns": ts,
            })
        anom_entities = [a["channel"] for a in anomalies]
        affs = self.affordances.detect(tracked_objects, effector_pos=effector_pos, lidar_min_dist=lidar_min_dist)
        attn = self.attention.select(all_percepts, goal_keywords=goal_keywords, anomalous_entities=anom_entities)

        self._step_count += 1
        return {
            "step": self._step_count,
            "timestamp_ns": ts,
            "tracked_objects": tracked_objects,
            "scene_graph": scene_graph,
            "affordances": affs,
            "attention": attn,
            "fused": fused,
            "fused_spatial": fused_spatial,
            "anomalies": anomalies,
            "events": detected_events,
            "temporal": self.temporal.summary(),
            "modalities": {
                "vision": vision_res,
                "hearing": audio_res,
                "language": lang_res,
                "lidar": lidar_res,
                "touch": touch_res,
            },
        }
