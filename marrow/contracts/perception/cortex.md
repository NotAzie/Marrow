# perception/cortex.py

**Purpose:** Compose unimodal cortices, Kalman object permanence, scene graph & affordance inference, attention routing, precision-weighted fusion, anomaly detection, and temporal event tracking into a unified closed-loop `PerceptualCortex`.

**Signature:**
- `PerceptualCortex(bandwidth_budget=8, reach_radius=1.2, safe_clearance=0.20)`

**Inputs:** Multimodal sensory step packets (`rgb_frame`, `audio_pcm`, `lidar_ranges`, `touch_frames`, `text`, `named_measurements`, `goal_keywords`, `timestamp_ns`, `dt_s`).

**Outputs:** Deterministic `ScenePercept` summary containing attended percepts, persistent tracked objects, scene graph relations, object affordances, fused state estimates with uncertainty, flagged anomalies, detected events, and temporal rhythm/order metrics.

**Failure modes:** Invalid frame/buffer dimensions or non-positive `dt_s` raise `ValueError`.

**Invariant:** Operates deterministically from pure stdlib + `embodiment/sensors.py` + `epistemic/text_grounding.py`, degrading gracefully when any subset of modalities is absent.
