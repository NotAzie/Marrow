"""Dynamic state, Joseph-stabilized Kalman `object permanence`, shift-safe CUSUM `event detection`, and `temporal perception`. Contract: contracts/perception/temporal_tracking.md"""

import math
from collections import deque


def _mat4_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def _mat4_T(A):
    return [[A[j][i] for j in range(4)] for i in range(4)]


def _mat4_add(A, B):
    return [[A[i][j] + B[i][j] for j in range(4)] for i in range(4)]


def _mat4_sym(P):
    return [[0.5 * (P[i][j] + P[j][i]) for j in range(4)] for i in range(4)]


class ObjectPermanenceTracker:
    """2D constant-velocity Joseph-Kalman tracker preserving object identity and bounded decaying belief under occlusion."""

    def __init__(self, process_noise=0.05, meas_noise=0.15, gate_chi2=9.21, existence_decay=0.12, max_missed=10):
        if (
            float(process_noise) <= 0.0
            or float(meas_noise) <= 0.0
            or float(gate_chi2) <= 0.0
            or not (0.0 < float(existence_decay) < 1.0)
            or int(max_missed) < 1
        ):
            raise ValueError("invalid ObjectPermanenceTracker parameters")
        self.process_noise = float(process_noise)
        self.meas_noise = float(meas_noise)
        self.gate_chi2 = float(gate_chi2)
        self.existence_decay = float(existence_decay)
        self.max_missed = int(max_missed)
        self._next_id = 1
        self._tracks = {}

    @staticmethod
    def _json_clean(obj):
        if isinstance(obj, tuple):
            return [ObjectPermanenceTracker._json_clean(v) for v in obj]
        if isinstance(obj, list):
            return [ObjectPermanenceTracker._json_clean(v) for v in obj]
        if isinstance(obj, dict):
            return {str(k): ObjectPermanenceTracker._json_clean(v) for k, v in obj.items()}
        return obj

    def export_state(self):
        return {
            "next_id": self._next_id,
            "tracks": {
                tid: {
                    "track_id": tr["track_id"],
                    "x": list(tr["x"]),
                    "P": [list(r) for r in tr["P"]],
                    "missed": tr["missed"],
                    "occluded": tr["occluded"],
                    "hits": tr["hits"],
                    "existence_prob": tr["existence_prob"],
                    "last_seen_ns": tr["last_seen_ns"],
                    "meta": self._json_clean(tr["meta"]),
                }
                for tid, tr in self._tracks.items()
            },
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            return
        self._next_id = int(data.get("next_id", 1))
        self._tracks = {}
        for tid, tr in (data.get("tracks") or {}).items():
            self._tracks[str(tid)] = {
                "track_id": str(tr["track_id"]),
                "x": [float(v) for v in tr["x"]],
                "P": [[float(v) for v in r] for r in tr["P"]],
                "missed": int(tr["missed"]),
                "occluded": bool(tr["occluded"]),
                "hits": int(tr["hits"]),
                "existence_prob": float(tr["existence_prob"]),
                "last_seen_ns": int(tr["last_seen_ns"]),
                "meta": dict(tr.get("meta") or {}),
            }

    def step(self, detections, dt_s=0.1, timestamp_ns=0):
        """Predict existing tracks, associate `(x, y)` detections via NLL-normalized Mahalanobis gate, and preserve occluded objects."""
        if float(dt_s) <= 0.0 or not math.isfinite(float(dt_s)):
            raise ValueError("dt_s must be finite and > 0")
        if int(timestamp_ns) < 0:
            raise ValueError("timestamp_ns must be non-negative")
        dt = float(dt_s)
        det_list = list(detections or [])
        for d in det_list:
            if not isinstance(d, dict) or "x" not in d or "y" not in d:
                raise ValueError("each detection must be a dict with 'x' and 'y'")
            if not (math.isfinite(float(d["x"])) and math.isfinite(float(d["y"]))):
                raise ValueError("detection coordinates must be finite")

        F = [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        FT = _mat4_T(F)
        q = self.process_noise
        dt2 = dt * dt
        dt3 = dt2 * dt * 0.5
        dt4 = dt2 * dt2 * 0.25
        Q = [
            [q * dt4 + 1e-5, 0.0, q * dt3, 0.0],
            [0.0, q * dt4 + 1e-5, 0.0, q * dt3],
            [q * dt3, 0.0, q * dt2 + 1e-5, 0.0],
            [0.0, q * dt3, 0.0, q * dt2 + 1e-5],
        ]

        # 1. Kalman predict (bounded velocity damping while occluded avoids runaway drift)
        prev_xy = {}
        for tid, tr in self._tracks.items():
            x = list(tr["x"])
            prev_xy[tid] = (x[0], x[1])
            if tr["occluded"]:
                x[2] *= 0.94
                x[3] *= 0.94
            tr["x"] = [sum(F[i][j] * x[j] for j in range(4)) for i in range(4)]
            tr["P"] = _mat4_sym(_mat4_add(_mat4_mul(_mat4_mul(F, tr["P"]), FT), Q))

        # 2. Match via Gaussian NLL (`maha2 + ln|S|`) so inflated occluded tracks cannot steal detections from tight visible tracks
        candidates = []
        r_var = self.meas_noise * self.meas_noise
        for tid, tr in self._tracks.items():
            P = tr["P"]
            S00 = P[0][0] + r_var
            S01 = P[0][1]
            S10 = P[1][0]
            S11 = P[1][1] + r_var
            det_s = S00 * S11 - S01 * S10
            if det_s <= 1e-18:
                continue
            invS00 = S11 / det_s
            invS01 = -S01 / det_s
            invS10 = -S10 / det_s
            invS11 = S00 / det_s
            log_det = math.log(det_s)
            for d_idx, det in enumerate(det_list):
                tr_color = str(tr["meta"].get("color", "") or "").lower()
                det_color = str(det.get("color", "") or "").lower()
                if tr_color and det_color and tr_color != "unknown" and det_color != "unknown" and tr_color != det_color:
                    continue
                dx = float(det["x"]) - tr["x"][0]
                dy = float(det["y"]) - tr["x"][1]
                maha2 = dx * (invS00 * dx + invS01 * dy) + dy * (invS10 * dx + invS11 * dy)
                if maha2 <= self.gate_chi2:
                    nll_cost = maha2 + log_det
                    candidates.append((nll_cost, tid, d_idx))
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))

        matched_tracks = set()
        matched_dets = set()
        for _cost, tid, d_idx in candidates:
            if tid in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(d_idx)
            tr = self._tracks[tid]
            det = det_list[d_idx]

            P = tr["P"]
            S00 = P[0][0] + r_var
            S01 = P[0][1]
            S10 = P[1][0]
            S11 = P[1][1] + r_var
            det_s = S00 * S11 - S01 * S10
            invS = [[S11 / det_s, -S01 / det_s], [-S10 / det_s, S00 / det_s]]
            K = [
                [P[i][0] * invS[0][0] + P[i][1] * invS[1][0], P[i][0] * invS[0][1] + P[i][1] * invS[1][1]]
                for i in range(4)
            ]
            y0 = float(det["x"]) - tr["x"][0]
            y1 = float(det["y"]) - tr["x"][1]
            tr["x"] = [tr["x"][i] + K[i][0] * y0 + K[i][1] * y1 for i in range(4)]

            # Joseph stabilized update: P = (I - KH) P (I - KH)^T + K R K^T
            A = [[(1.0 if i == j else 0.0) - (K[i][j] if j < 2 else 0.0) for j in range(4)] for i in range(4)]
            APAT = _mat4_mul(_mat4_mul(A, P), _mat4_T(A))
            KRKT = [
                [r_var * (K[i][0] * K[j][0] + K[i][1] * K[j][1]) for j in range(4)]
                for i in range(4)
            ]
            tr["P"] = _mat4_sym(_mat4_add(APAT, KRKT))
            tr["missed"] = 0
            tr["occluded"] = False
            tr["hits"] += 1
            tr["existence_prob"] = min(0.995, tr["existence_prob"] + 0.18 * (1.0 - tr["existence_prob"]))
            tr["last_seen_ns"] = int(timestamp_ns)
            for meta_k in ("area", "area_ratio", "hsv", "rgb", "color", "bbox", "frame_size", "saliency", "label"):
                if meta_k in det:
                    tr["meta"][meta_k] = det[meta_k]
            if "bbox" in tr["meta"]:
                bx0, by0, bx1, by1 = tr["meta"]["bbox"]
                if "frame_size" in tr["meta"]:
                    fw, fh = tr["meta"]["frame_size"]
                    tr["meta"]["_bbox_scale"] = [float(max(1, int(fw) - 1)), float(max(1, int(fh) - 1))]
                elif abs(det["x"] - 0.5 * (bx0 + bx1)) <= 1.5 and max(abs(det["x"]), abs(det["y"])) > 1.5:
                    tr["meta"]["_bbox_scale"] = [1.0, 1.0]
                elif 0.02 <= det["x"] <= 0.98 and 0.02 <= det["y"] <= 0.98:
                    tr["meta"]["_bbox_scale"] = [
                        max(1.0, (0.5 * (bx0 + bx1)) / max(1e-6, float(det["x"]))),
                        max(1.0, (0.5 * (by0 + by1)) / max(1e-6, float(det["y"]))),
                    ]

        # 3. Occlusion handling (propagate bbox shift accurately in pixel/normalized scale; fast-expire 1-hit ghosts)
        expired = []
        for tid, tr in self._tracks.items():
            if tid in matched_tracks:
                continue
            tr["missed"] += 1
            tr["occluded"] = True
            tr["existence_prob"] *= (1.0 - self.existence_decay)
            if "bbox" in tr["meta"] and tid in prev_xy:
                ox, oy = prev_xy[tid]
                bx0, by0, bx1, by1 = tr["meta"]["bbox"]
                sx_sc, sy_sc = tr["meta"].get("_bbox_scale", [1.0, 1.0] if max(abs(ox), abs(oy)) > 1.5 else [max(4.0, (bx1 - bx0 + 1) * 4.0), max(4.0, (by1 - by0 + 1) * 4.0)])
                dx_px = int(round((tr["x"][0] - ox) * sx_sc))
                dy_px = int(round((tr["x"][1] - oy) * sy_sc))
                tr["meta"]["bbox"] = (bx0 + dx_px, by0 + dy_px, bx1 + dx_px, by1 + dy_px)
            limit = 2 if tr["hits"] == 1 else self.max_missed
            if tr["missed"] > limit:
                expired.append(tid)
        for tid in expired:
            del self._tracks[tid]

        # 4. Initialize new tracks for unmatched detections
        for d_idx, det in enumerate(det_list):
            if d_idx in matched_dets:
                continue
            tid = f"obj_{self._next_id}"
            self._next_id += 1
            init_var = max(0.05, r_var)
            init_vel_var = max(0.5, 10.0 * max(self.process_noise, init_var))
            init_meta = {k: det[k] for k in ("area", "area_ratio", "hsv", "rgb", "color", "bbox", "frame_size", "saliency", "label") if k in det}
            if "bbox" in init_meta:
                bx0, by0, bx1, by1 = init_meta["bbox"]
                if "frame_size" in init_meta:
                    fw, fh = init_meta["frame_size"]
                    init_meta["_bbox_scale"] = [float(max(1, int(fw) - 1)), float(max(1, int(fh) - 1))]
                elif abs(det["x"] - 0.5 * (bx0 + bx1)) <= 1.5 and max(abs(det["x"]), abs(det["y"])) > 1.5:
                    init_meta["_bbox_scale"] = [1.0, 1.0]
            self._tracks[tid] = {
                "track_id": tid,
                "x": [float(det["x"]), float(det["y"]), 0.0, 0.0],
                "P": [
                    [init_var, 0.0, 0.0, 0.0],
                    [0.0, init_var, 0.0, 0.0],
                    [0.0, 0.0, init_vel_var, 0.0],
                    [0.0, 0.0, 0.0, init_vel_var],
                ],
                "missed": 0,
                "occluded": False,
                "hits": 1,
                "existence_prob": 0.72,
                "last_seen_ns": int(timestamp_ns),
                "meta": init_meta,
            }

        return self.active_objects()

    def active_objects(self):
        """Return currently remembered/tracked objects (both visible and transiently occluded)."""
        out = []
        for tid in sorted(self._tracks.keys()):
            tr = self._tracks[tid]
            pos_var = max(0.0, 0.5 * (tr["P"][0][0] + tr["P"][1][1]))
            out.append({
                "track_id": tid,
                "x": tr["x"][0],
                "y": tr["x"][1],
                "vx": tr["x"][2],
                "vy": tr["x"][3],
                "pos_var": pos_var,
                "pos_std": math.sqrt(max(1e-12, pos_var)),
                "vx_std": math.sqrt(max(1e-12, tr["P"][2][2])),
                "vy_std": math.sqrt(max(1e-12, tr["P"][3][3])),
                "existence_prob": tr["existence_prob"],
                "occluded": tr["occluded"],
                "missed_frames": tr["missed"],
                "hits": tr["hits"],
                "confirmed": tr["hits"] >= 2,
                "last_seen_ns": tr["last_seen_ns"],
                "meta": dict(tr["meta"]),
            })
        return out


class EventDetector:
    """Two-sided CUSUM and z-score change-point detector immune to single-spike variance poisoning."""

    def __init__(self, cusum_thresh=3.0, drift=0.5, z_onset_thresh=2.8):
        if float(cusum_thresh) <= 0.0 or float(drift) < 0.0 or float(z_onset_thresh) <= 0.0:
            raise ValueError("invalid EventDetector parameters")
        self.cusum_thresh = float(cusum_thresh)
        self.drift = float(drift)
        self.z_onset_thresh = float(z_onset_thresh)
        self._channels = {}

    def export_state(self):
        return {
            ch: {**st, "shift_buf": list(st.get("shift_buf", []))}
            for ch, st in self._channels.items()
        }

    def load_state(self, data):
        if isinstance(data, dict):
            self._channels = {
                str(ch): {**st, "shift_buf": list(st.get("shift_buf", []))}
                for ch, st in data.items()
            }

    def update(self, channel_values, timestamp_ns=0):
        """Process `{channel: scalar_value}` map and return newly detected state-change / onset events."""
        if int(timestamp_ns) < 0:
            raise ValueError("timestamp_ns must be non-negative")
        events = []
        for ch, raw_v in sorted((channel_values or {}).items()):
            if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)) or not math.isfinite(float(raw_v)):
                raise ValueError(f"channel {ch} value must be finite scalar")
            x = float(raw_v)
            st = self._channels.setdefault(str(ch), {"n": 0, "mean": 0.0, "m2": 0.0, "pos": 0.0, "neg": 0.0, "shift_buf": []})
            triggered = False
            if st["n"] >= 3:
                std = math.sqrt(max(1e-6, st["m2"] / (st["n"] - 1)))
                z = (x - st["mean"]) / std
                st["pos"] = max(0.0, st["pos"] + z - self.drift)
                st["neg"] = max(0.0, st["neg"] - z - self.drift)
                pos_hit = (z >= self.z_onset_thresh) or (st["pos"] >= self.cusum_thresh)
                neg_hit = (z <= -self.z_onset_thresh) or (st["neg"] >= self.cusum_thresh)
                if pos_hit or neg_hit:
                    triggered = True
                    kind = "spike_up" if (pos_hit and st["pos"] >= st["neg"]) else "drop_down"
                    events.append({
                        "channel": str(ch),
                        "timestamp_ns": int(timestamp_ns),
                        "kind": kind,
                        "value": x,
                        "z_score": z,
                        "cusum": max(st["pos"], st["neg"]),
                    })
                    st["pos"] = 0.0
                    st["neg"] = 0.0

            # Protect baseline Welford variance from single spikes; adopt oscillating or step regimes over 4 consecutive hits
            if triggered:
                buf = st["shift_buf"]
                if not buf or abs(x - (sum(buf) / len(buf))) <= max(1.0, 0.5 * abs(sum(buf) / len(buf)), 4.0 * math.sqrt(max(1e-6, st["m2"] / max(1, st["n"] - 1)))):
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
                    st["n"] = len(buf)
                    st["shift_buf"] = []
            else:
                st["shift_buf"] = []
                st["n"] += 1
                delta = x - st["mean"]
                st["mean"] += delta / st["n"]
                st["m2"] += delta * (x - st["mean"])
        return events


class TemporalPerceptor:
    """Tracks event timelines, durations, inter-event intervals (IOI), periodicity/tempo, cross-modal synchrony, and prediction."""

    def __init__(self, simultaneous_ns=20_000_000, max_events=256):
        if int(simultaneous_ns) < 0 or int(max_events) < 4:
            raise ValueError("invalid TemporalPerceptor parameters")
        self.simultaneous_ns = int(simultaneous_ns)
        self.max_events = int(max_events)
        self._events = deque(maxlen=self.max_events)

    def export_state(self):
        return [dict(e) for e in self._events]

    def load_state(self, data):
        if isinstance(data, list):
            self._events = deque([dict(e) for e in data[-self.max_events :]], maxlen=self.max_events)

    def record(self, event_type, timestamp_ns, channel="global", duration_ns=None):
        """Record a discrete perceptual event timestamp and optional duration."""
        if not isinstance(event_type, str) or not event_type.strip():
            raise ValueError("event_type must be non-empty string")
        ts = int(timestamp_ns)
        if ts < 0:
            raise ValueError("timestamp_ns must be non-negative")
        rec = {"event_type": event_type.strip(), "timestamp_ns": ts, "channel": str(channel)}
        if duration_ns is not None:
            dur = int(duration_ns)
            if dur < 0:
                raise ValueError("duration_ns must be non-negative")
            rec["duration_ns"] = dur
        self._events.append(rec)

    def record_interval(self, event_type, start_ns, end_ns, channel="global"):
        """Record an onset-to-offset perceptual event interval."""
        s = int(start_ns)
        e = int(end_ns)
        if s < 0 or e < s:
            raise ValueError("require 0 <= start_ns <= end_ns")
        self.record(event_type, s, channel=channel, duration_ns=e - s)

    def relation(self, t_a_ns, t_b_ns):
        """Classify temporal order of A relative to B: `'before'`, `'after'`, or `'simultaneous'`."""
        dt = int(t_a_ns) - int(t_b_ns)
        if abs(dt) <= self.simultaneous_ns:
            return "simultaneous"
        return "before" if dt < 0 else "after"

    def cross_modal_sync(self, channel_a, channel_b):
        """Compute fraction `[0, 1]` of events in `channel_a` synchronized within `simultaneous_ns` of `channel_b`."""
        ts_a = [e["timestamp_ns"] for e in self._events if e["channel"] == str(channel_a)]
        ts_b = [e["timestamp_ns"] for e in self._events if e["channel"] == str(channel_b)]
        if not ts_a or not ts_b:
            return 0.0
        hits = sum(1 for ta in ts_a if any(abs(ta - tb) <= self.simultaneous_ns for tb in ts_b))
        return hits / float(len(ts_a))

    def predict_next_ns(self, channel=None):
        """Predict next expected event timestamp `(expected_ns, std_ns, confidence)` from observed IOIs."""
        s = self.summary(channel=channel)
        evts = [e for e in self._events if channel is None or e["channel"] == str(channel)]
        evts.sort(key=lambda e: e["timestamp_ns"])
        iois = s["iois_ns"]
        if not evts or not iois:
            return {"expected_ns": None, "std_ns": 0.0, "confidence": 0.0}
        mean_ioi = s["mean_period_ns"]
        var_ioi = sum((d - mean_ioi) ** 2 for d in iois) / max(1, len(iois))
        std_ioi = math.sqrt(var_ioi)
        conf = max(0.0, min(0.99, s["regularity"] * min(1.0, len(iois) / 4.0)))
        return {"expected_ns": float(evts[-1]["timestamp_ns"]) + mean_ioi, "std_ns": std_ioi, "confidence": conf}

    def summary(self, channel=None):
        """Return event count, duration span, durations, inter-event intervals, dominant period, and regularity."""
        evts = [e for e in self._events if channel is None or e["channel"] == str(channel)]
        evts.sort(key=lambda e: e["timestamp_ns"])
        durs = [e["duration_ns"] for e in evts if "duration_ns" in e]
        mean_dur = sum(durs) / len(durs) if durs else 0.0
        if len(evts) < 2:
            return {
                "count": len(evts),
                "span_ns": 0,
                "iois_ns": [],
                "mean_period_ns": 0.0,
                "regularity": 0.0,
                "mean_duration_ns": mean_dur,
                "duration_count": len(durs),
            }
        ts = [e["timestamp_ns"] for e in evts]
        iois = [ts[i] - ts[i - 1] for i in range(1, len(ts)) if ts[i] >= ts[i - 1]]
        mean_ioi = sum(iois) / max(1, len(iois))
        var_ioi = sum((d - mean_ioi) ** 2 for d in iois) / max(1, len(iois))
        cv = math.sqrt(var_ioi) / max(1e-9, mean_ioi) if mean_ioi > 0.0 else 1.0
        regularity = max(0.0, min(1.0, 1.0 - cv))
        return {
            "count": len(evts),
            "span_ns": ts[-1] - ts[0],
            "iois_ns": iois,
            "mean_period_ns": mean_ioi,
            "regularity": regularity,
            "mean_duration_ns": mean_dur,
            "duration_count": len(durs),
        }
