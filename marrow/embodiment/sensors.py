"""Multimodal reality sensors: V4L2 camera & RGB CV analysis, ALSA/PipeWire WAV audio DSP, Linux Type-B Multi-Touch ABI, and stamped SensorFrames. Contract: contracts/embodiment/sensors.md"""

import fcntl
import io
import math
import os
import shutil
import struct
import subprocess
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

_VIDIOC_QUERYCAP = 0x80685600
_INPUT_EVENT_FMT = "<qqHHi"  # Linux x86_64 struct input_event (24 bytes)
_EV_SYN = 0x00
_EV_ABS = 0x03
_SYN_REPORT = 0x00
_ABS_MT_SLOT = 0x2F
_ABS_MT_POSITION_X = 0x35
_ABS_MT_POSITION_Y = 0x36
_ABS_MT_PRESSURE = 0x3A
_ABS_MT_TRACKING_ID = 0x39


@dataclass(frozen=True)
class SensorFrame:
    """Canonical ROS-style stamped sensor packet."""

    timestamp_ns: int
    frame_id: str
    seq: int
    modality: str
    data: object
    quality: float = 1.0
    metadata: dict = field(default_factory=dict)


def probe_hardware_sensors():
    """Inspect real host V4L2 video nodes, ALSA audio capture cards, and Linux input devices read-only."""
    video_devices = []
    for p in sorted(Path("/dev").glob("video*")):
        info = {"device": str(p), "accessible": False}
        try:
            fd = os.open(str(p), os.O_RDONLY | os.O_NONBLOCK)
            try:
                buf = bytearray(104)
                fcntl.ioctl(fd, _VIDIOC_QUERYCAP, buf)
                info["driver"] = buf[0:16].split(b"\0", 1)[0].decode("utf-8", errors="replace")
                info["card"] = buf[16:48].split(b"\0", 1)[0].decode("utf-8", errors="replace")
                info["caps"] = hex(struct.unpack_from("<I", buf, 84)[0])
                info["accessible"] = True
            finally:
                os.close(fd)
        except OSError as exc:
            info["error"] = exc.strerror
        video_devices.append(info)

    audio_cards = []
    if shutil.which("arecord"):
        proc = subprocess.run(["arecord", "-l"], capture_output=True, text=True, timeout=3.0, check=False)
        for line in proc.stdout.splitlines():
            if line.startswith("card "):
                audio_cards.append(line.strip())

    input_links = [str(p.name) for p in sorted(Path("/dev/input/by-id").iterdir())] if Path("/dev/input/by-id").is_dir() else []
    return {"video": video_devices, "audio_capture": audio_cards, "input_by_id": input_links}


def encode_ppm(width, height, rgb_bytes):
    """Encode tight RGB24 bytes into standard P6 PPM bytes."""
    expected = int(width) * int(height) * 3
    if len(rgb_bytes) != expected:
        raise ValueError(f"expected {expected} RGB bytes for {width}x{height}, got {len(rgb_bytes)}")
    return f"P6\n{int(width)} {int(height)}\n255\n".encode("ascii") + bytes(rgb_bytes)


def decode_ppm(ppm_bytes):
    """Decode P6 binary PPM image into `(width, height, rgb_bytes)`."""
    if not ppm_bytes.startswith(b"P6"):
        raise ValueError("not a P6 PPM image")
    idx = 2
    tokens = []
    n = len(ppm_bytes)
    while len(tokens) < 3 and idx < n:
        while idx < n and chr(ppm_bytes[idx]).isspace():
            idx += 1
        if idx < n and ppm_bytes[idx] == ord("#"):
            while idx < n and ppm_bytes[idx] != ord("\n"):
                idx += 1
            continue
        start = idx
        while idx < n and not chr(ppm_bytes[idx]).isspace():
            idx += 1
        tokens.append(ppm_bytes[start:idx].decode("ascii"))
    if len(tokens) != 3:
        raise ValueError("malformed PPM header")
    width, height, maxval = int(tokens[0]), int(tokens[1]), int(tokens[2])
    if maxval != 255:
        raise ValueError(f"unsupported PPM maxval {maxval}")
    if idx < n and chr(ppm_bytes[idx]).isspace():
        idx += 1
    rgb = ppm_bytes[idx:]
    if len(rgb) != width * height * 3:
        raise ValueError("truncated PPM pixel payload")
    return width, height, rgb


def analyze_rgb_frame(width, height, rgb_bytes, prev_rgb_bytes=None, target_rgb=None, color_tol=60):
    """Compute luminance, contrast, Sobel edge energy, motion SAD, and target-color centroid `[0..1]`."""
    n_pix = int(width) * int(height)
    if len(rgb_bytes) != n_pix * 3 or width < 3 or height < 3:
        raise ValueError("invalid RGB buffer dimensions (requires >= 3x3)")
    luma = [0.0] * n_pix
    sum_r = sum_g = sum_b = 0
    match_count = 0
    match_sx = 0.0
    match_sy = 0.0
    for idx in range(n_pix):
        p = idx * 3
        r, g, b = rgb_bytes[p], rgb_bytes[p + 1], rgb_bytes[p + 2]
        sum_r += r
        sum_g += g
        sum_b += b
        luma[idx] = 0.299 * r + 0.587 * g + 0.114 * b
        if target_rgb is not None:
            tr, tg, tb = target_rgb
            if abs(r - tr) + abs(g - tg) + abs(b - tb) <= color_tol:
                match_count += 1
                match_sx += idx % width
                match_sy += idx // width

    mean_l = sum(luma) / n_pix
    var_l = sum((v - mean_l) ** 2 for v in luma) / n_pix
    edge_sum = 0.0
    edge_n = 0
    for y in range(1, height - 1):
        row = y * width
        for x in range(1, width - 1):
            gx = (
                -luma[(y - 1) * width + x - 1] + luma[(y - 1) * width + x + 1]
                - 2 * luma[row + x - 1] + 2 * luma[row + x + 1]
                - luma[(y + 1) * width + x - 1] + luma[(y + 1) * width + x + 1]
            )
            gy = (
                -luma[(y - 1) * width + x - 1] - 2 * luma[(y - 1) * width + x] - luma[(y - 1) * width + x + 1]
                + luma[(y + 1) * width + x - 1] + 2 * luma[(y + 1) * width + x] + luma[(y + 1) * width + x + 1]
            )
            edge_sum += math.hypot(gx, gy)
            edge_n += 1

    motion_sad = None
    if prev_rgb_bytes is not None and len(prev_rgb_bytes) == len(rgb_bytes):
        motion_sad = sum(abs(a - b) for a, b in zip(rgb_bytes, prev_rgb_bytes)) / (n_pix * 3.0)

    centroid = None
    if target_rgb is not None and match_count > 0:
        centroid = {
            "cx_norm": round((match_sx / match_count) / max(1, width - 1), 6),
            "cy_norm": round((match_sy / match_count) / max(1, height - 1), 6),
            "area_ratio": round(match_count / n_pix, 6),
        }
    return {
        "width": width,
        "height": height,
        "mean_luma": round(mean_l, 4),
        "contrast_std": round(math.sqrt(var_l), 4),
        "sobel_edge_mean": round(edge_sum / max(1, edge_n), 4),
        "mean_rgb": [round(sum_r / n_pix, 2), round(sum_g / n_pix, 2), round(sum_b / n_pix, 2)],
        "motion_sad": round(motion_sad, 4) if motion_sad is not None else None,
        "target_centroid": centroid,
    }


def synthesize_tone(freq_hz, duration_s, sample_rate=16000, amplitude=0.5):
    """Synthesize normalized signed PCM16 mono samples `[-32767..32767]` cleanly."""
    n_samples = max(1, int(round(float(duration_s) * int(sample_rate))))
    scale = max(0.0, min(1.0, float(amplitude))) * 32767.0
    return [
        int(round(scale * math.sin(2.0 * math.pi * float(freq_hz) * i / float(sample_rate))))
        for i in range(n_samples)
    ]


def encode_wav_pcm16(samples, sample_rate=16000):
    """Encode mono integer PCM16 samples into canonical RIFF/WAVE bytes."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(struct.pack(f"<{len(samples)}h", *[max(-32768, min(32767, int(s))) for s in samples]))
    return buf.getvalue()


def decode_wav_pcm16(wav_bytes):
    """Decode mono/stereo PCM16 RIFF/WAVE bytes into `(sample_rate, samples_int)`."""
    buf = io.BytesIO(wav_bytes)
    with wave.open(buf, "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"unsupported WAV sample width {sw}")
    vals = struct.unpack(f"<{len(raw) // 2}h", raw)
    if nch > 1:
        vals = tuple(vals[i] for i in range(0, len(vals), nch))
    return sr, list(vals)


def analyze_audio_pcm(samples, sample_rate=16000, vad_dbfs_thresh=-35.0):
    """Analyze PCM16 samples: RMS/peak dBFS, ZCR, Goertzel spectral dominant frequency, and VAD."""
    if not samples:
        raise ValueError("samples must be non-empty")
    n = len(samples)
    norm = [s / 32768.0 for s in samples]
    rms = math.sqrt(sum(x * x for x in norm) / n)
    peak = max(abs(x) for x in norm)
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-9))
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-9))
    zcr = sum(1 for i in range(1, n) if (norm[i - 1] < 0) != (norm[i] < 0)) / max(1, n - 1)

    # Two-stage Goertzel DFT scan (40 Hz coarse -> +/-20 Hz fine around top peaks) across 80..4000 Hz.
    win_n = min(n, 1024)
    seg = norm[:win_n]
    upper_hz = min(4001, sample_rate // 2)

    def _goertzel_at(freq):
        w = (2.0 * math.pi * freq) / float(sample_rate)
        coeff = 2.0 * math.cos(w)
        q1 = q2 = 0.0
        for x in seg:
            q0 = coeff * q1 - q2 + x
            q2, q1 = q1, q0
        return q1 * q1 + q2 * q2 - q1 * q2 * coeff

    coarse = [(_goertzel_at(f), f) for f in range(80, upper_hz, 40)]
    best_mag = -1.0
    best_freq = 0.0
    checked = set()
    if coarse:
        coarse.sort(reverse=True)
        for mag_c, f_c in coarse:
            checked.add(f_c)
            if mag_c > best_mag:
                best_mag, best_freq = mag_c, float(f_c)
        for _, f_c in coarse[:3]:
            for f_fine in (f_c - 20, f_c + 20):
                if 80 <= f_fine < upper_hz and f_fine not in checked:
                    checked.add(f_fine)
                    m_f = _goertzel_at(f_fine)
                    if m_f > best_mag:
                        best_mag, best_freq = m_f, float(f_fine)

    return {
        "sample_rate": int(sample_rate),
        "n_samples": n,
        "duration_s": round(n / float(sample_rate), 6),
        "rms_dbfs": round(rms_dbfs, 3),
        "peak_dbfs": round(peak_dbfs, 3),
        "zero_crossing_rate": round(zcr, 5),
        "dominant_hz": round(best_freq, 1),
        "voice_active": rms_dbfs >= float(vad_dbfs_thresh),
    }


def encode_linux_input_mt_events(frames):
    """Encode Type-B multi-touch frames `[{"ts_ns", "contacts": [{"slot", "id", "x", "y", "pressure"}]}]` to Linux `input_event` bytes."""
    buf = bytearray()
    for frame in frames:
        ts_ns = int(frame.get("ts_ns", 0))
        sec, usec = ts_ns // 1_000_000_000, (ts_ns % 1_000_000_000) // 1000
        for c in frame.get("contacts", []):
            slot = int(c.get("slot", 0))
            tid = int(c.get("id", -1))
            buf.extend(struct.pack(_INPUT_EVENT_FMT, sec, usec, _EV_ABS, _ABS_MT_SLOT, slot))
            buf.extend(struct.pack(_INPUT_EVENT_FMT, sec, usec, _EV_ABS, _ABS_MT_TRACKING_ID, tid))
            if tid >= 0:
                buf.extend(struct.pack(_INPUT_EVENT_FMT, sec, usec, _EV_ABS, _ABS_MT_POSITION_X, int(c["x"])))
                buf.extend(struct.pack(_INPUT_EVENT_FMT, sec, usec, _EV_ABS, _ABS_MT_POSITION_Y, int(c["y"])))
                buf.extend(struct.pack(_INPUT_EVENT_FMT, sec, usec, _EV_ABS, _ABS_MT_PRESSURE, int(c.get("pressure", 128))))
        buf.extend(struct.pack(_INPUT_EVENT_FMT, sec, usec, _EV_SYN, _SYN_REPORT, 0))
    return bytes(buf)


def decode_linux_input_events(raw_bytes):
    """Decode 24-byte Linux `struct input_event` Multi-Touch Type-B packets into synchronized frames."""
    ev_size = struct.calcsize(_INPUT_EVENT_FMT)
    if len(raw_bytes) % ev_size != 0:
        raise ValueError(f"raw_bytes length must be a multiple of {ev_size}")
    slots = {}
    cur_slot = 0
    syn_frames = []
    for off in range(0, len(raw_bytes), ev_size):
        sec, usec, ev_type, code, val = struct.unpack_from(_INPUT_EVENT_FMT, raw_bytes, off)
        ts_ns = sec * 1_000_000_000 + usec * 1000
        if ev_type == _EV_ABS:
            if code == _ABS_MT_SLOT:
                cur_slot = val
                slots.setdefault(cur_slot, {"slot": cur_slot, "id": -1, "x": 0, "y": 0, "pressure": 0})
            else:
                st = slots.setdefault(cur_slot, {"slot": cur_slot, "id": -1, "x": 0, "y": 0, "pressure": 0})
                if code == _ABS_MT_TRACKING_ID:
                    st["id"] = val
                elif code == _ABS_MT_POSITION_X:
                    st["x"] = val
                elif code == _ABS_MT_POSITION_Y:
                    st["y"] = val
                elif code == _ABS_MT_PRESSURE:
                    st["pressure"] = val
        elif ev_type == _EV_SYN and code == _SYN_REPORT:
            active = {s: dict(v) for s, v in sorted(slots.items()) if v["id"] >= 0}
            syn_frames.append({"ts_ns": ts_ns, "contacts": active})
    return syn_frames


def recognize_touch_gestures(syn_frames, swipe_min_px=30):
    """Classify tap, swipe, and multi-touch pinch scale gestures from decoded SYN frames."""
    if not syn_frames:
        return {"gesture": "none", "max_contacts": 0}
    max_contacts = max(len(f["contacts"]) for f in syn_frames)
    trajectories = {}
    for f in syn_frames:
        for slot, c in f["contacts"].items():
            trajectories.setdefault(c["id"], []).append((c["x"], c["y"]))

    if max_contacts >= 2 and len(trajectories) >= 2:
        pts_start = [pts[0] for pts in trajectories.values()][:2]
        pts_end = [pts[-1] for pts in trajectories.values()][:2]
        d0 = max(1e-6, math.hypot(pts_start[1][0] - pts_start[0][0], pts_start[1][1] - pts_start[0][1]))
        d1 = math.hypot(pts_end[1][0] - pts_end[0][0], pts_end[1][1] - pts_end[0][1])
        return {"gesture": "pinch", "max_contacts": max_contacts, "scale": round(d1 / d0, 4)}

    if trajectories:
        first_id = next(iter(trajectories))
        pts = trajectories[first_id]
        dx = pts[-1][0] - pts[0][0]
        dy = pts[-1][1] - pts[0][1]
        dist = math.hypot(dx, dy)
        if dist >= swipe_min_px:
            direction = ("right" if dx > 0 else "left") if abs(dx) >= abs(dy) else ("down" if dy > 0 else "up")
            return {"gesture": "swipe", "direction": direction, "distance_px": round(dist, 2), "max_contacts": max_contacts}
        return {"gesture": "tap", "x": pts[0][0], "y": pts[0][1], "max_contacts": max_contacts}
    return {"gesture": "none", "max_contacts": max_contacts}


def analyze_lidar_scan(ranges, min_safe_dist=0.15):
    """Compute closest obstacle, widest collision-free beam angle, and safety flag from planar LiDAR ranges."""
    if not ranges:
        raise ValueError("ranges must be non-empty")
    vals = [float(r) for r in ranges]
    n = len(vals)
    min_idx = min(range(n), key=lambda i: vals[i])
    max_idx = max(range(n), key=lambda i: vals[i])
    return {
        "beams": n,
        "min_range": round(vals[min_idx], 4),
        "min_angle_rad": round(2.0 * math.pi * min_idx / n, 4),
        "max_clearance": round(vals[max_idx], 4),
        "safest_angle_rad": round(2.0 * math.pi * max_idx / n, 4),
        "obstacle_close": vals[min_idx] < float(min_safe_dist),
    }


class CameraSensor:
    """Camera modality wrapping V4L2/FFmpeg live capture or injected RGB frames."""

    def __init__(self, device="/dev/video0", frame_id="cam0"):
        self.device = str(device)
        self.frame_id = str(frame_id)
        self._seq = 0
        self._prev_rgb = None

    def capture_live_ppm(self, timeout=4.0):
        """Capture one real PPM frame from `/dev/video*` using `ffmpeg` (requires accessible camera device)."""
        if not shutil.which("ffmpeg") or not Path(self.device).exists():
            raise RuntimeError(f"live capture requires ffmpeg and existing {self.device}")
        proc = subprocess.run(
            ["ffmpeg", "-y", "-f", "video4linux2", "-i", self.device, "-frames:v", "1", "-f", "image2pipe", "-vcodec", "ppm", "-"],
            capture_output=True,
            timeout=float(timeout),
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.startswith(b"P6"):
            raise RuntimeError(f"ffmpeg V4L2 capture failed: {proc.stderr.decode('utf-8', errors='replace')[:200]}")
        w, h, rgb = decode_ppm(proc.stdout)
        return self.ingest_rgb(w, h, rgb)

    def ingest_rgb(self, width, height, rgb_bytes, target_rgb=None):
        """Produce a stamped `SensorFrame` with CV diagnostics and frame-to-frame optical-flow SAD."""
        self._seq += 1
        metrics = analyze_rgb_frame(width, height, rgb_bytes, prev_rgb_bytes=self._prev_rgb, target_rgb=target_rgb)
        self._prev_rgb = bytes(rgb_bytes)
        return SensorFrame(
            timestamp_ns=time.monotonic_ns(),
            frame_id=self.frame_id,
            seq=self._seq,
            modality="camera",
            data={"width": width, "height": height, "rgb": bytes(rgb_bytes)},
            quality=1.0,
            metadata=metrics,
        )


class AudioSensor:
    """Microphone modality wrapping ALSA/PipeWire capture or WAV/PCM DSP analysis."""

    def __init__(self, device="pulse", sample_rate=16000, frame_id="mic0"):
        self.device = str(device)
        self.sample_rate = int(sample_rate)
        self.frame_id = str(frame_id)
        self._seq = 0

    def capture_live_wav(self, duration_s=0.5):
        """Capture bounded mono PCM16 WAV clip via `arecord` and return analyzed `SensorFrame`."""
        if not shutil.which("arecord"):
            raise RuntimeError("arecord unavailable")
        sec = max(1, int(math.ceil(float(duration_s))))
        proc = subprocess.run(
            ["arecord", "-D", self.device, "-f", "S16_LE", "-r", str(self.sample_rate), "-c", "1", "-d", str(sec), "-t", "wav", "-"],
            capture_output=True,
            timeout=float(sec) + 3.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.startswith(b"RIFF"):
            raise RuntimeError(f"arecord capture failed: {proc.stderr.decode('utf-8', errors='replace')[:200]}")
        sr, samples = decode_wav_pcm16(proc.stdout)
        return self.ingest_pcm(samples, sample_rate=sr)

    def ingest_pcm(self, samples, sample_rate=None):
        """Analyze PCM16 samples and emit stamped `SensorFrame`."""
        self._seq += 1
        sr = int(sample_rate or self.sample_rate)
        dsp = analyze_audio_pcm(samples, sample_rate=sr)
        return SensorFrame(
            timestamp_ns=time.monotonic_ns(),
            frame_id=self.frame_id,
            seq=self._seq,
            modality="microphone",
            data=list(samples),
            quality=1.0,
            metadata=dsp,
        )


class TouchSensor:
    """Touchscreen & tactile pressure-array modality decoding Linux multi-touch events."""

    def __init__(self, frame_id="touch0"):
        self.frame_id = str(frame_id)
        self._seq = 0

    def ingest_mt_bytes(self, raw_bytes):
        """Decode Linux `input_event` bytes, classify gesture, and return stamped `SensorFrame`."""
        self._seq += 1
        frames = decode_linux_input_events(raw_bytes)
        gesture = recognize_touch_gestures(frames)
        return SensorFrame(
            timestamp_ns=time.monotonic_ns(),
            frame_id=self.frame_id,
            seq=self._seq,
            modality="touch",
            data=frames,
            quality=1.0,
            metadata=gesture,
        )

    def read_tactile_array(self, pressures, slip_delta=0.0):
        """Read normalized `[0..1]` contact force array and slip detector."""
        self._seq += 1
        vals = [max(0.0, float(v)) for v in pressures]
        total_force = sum(vals)
        peak_force = max(vals) if vals else 0.0
        return SensorFrame(
            timestamp_ns=time.monotonic_ns(),
            frame_id=self.frame_id,
            seq=self._seq,
            modality="tactile",
            data=vals,
            quality=1.0,
            metadata={"in_contact": peak_force > 0.05, "total_force": round(total_force, 4), "slip": abs(float(slip_delta)) > 0.2},
        )


class MediaStreamRing:
    """Thread-safe bounded real-time streaming sensor ring buffer with backpressure drop counters and subscribers."""

    def __init__(self, max_frames=32):
        if int(max_frames) < 1:
            raise ValueError("max_frames must be >= 1")
        self.max_frames = int(max_frames)
        self._buf = deque(maxlen=self.max_frames)
        self._lock = threading.Lock()
        self._subs = []
        self._pushed = 0
        self._dropped = 0
        self._first_ns = None
        self._last_ns = None

    def subscribe(self, fn):
        if not callable(fn):
            raise ValueError("subscriber must be callable")
        with self._lock:
            self._subs.append(fn)

    def push(self, frame):
        """Append `SensorFrame` to bounded stream ring and notify registered callbacks."""
        now_ns = time.monotonic_ns()
        with self._lock:
            if len(self._buf) >= self.max_frames:
                self._dropped += 1
            self._buf.append(frame)
            self._pushed += 1
            if self._first_ns is None:
                self._first_ns = now_ns
            self._last_ns = now_ns
            callbacks = list(self._subs)
        for cb in callbacks:
            cb(frame)
        return self.stats()

    def latest(self):
        with self._lock:
            return self._buf[-1] if self._buf else None

    def drain(self):
        with self._lock:
            items = list(self._buf)
            self._buf.clear()
            return items

    def stats(self):
        with self._lock:
            dt_s = max(1e-6, ((self._last_ns or 0) - (self._first_ns or 0)) / 1_000_000_000.0)
            rate = (self._pushed - 1) / dt_s if self._pushed > 1 else 0.0
            return {
                "capacity": self.max_frames,
                "buffered": len(self._buf),
                "pushed": self._pushed,
                "dropped": self._dropped,
                "rate_hz": round(rate, 3),
            }
