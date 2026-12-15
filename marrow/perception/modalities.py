"""Unimodal perceptual cortices (`vision`, `hearing`, `language`) and canonical `Percept` schema. Contract: contracts/perception/modalities.md"""

import math
import re
from collections import deque
from dataclasses import dataclass, field

from marrow.embodiment.sensors import (
    analyze_audio_pcm,
    analyze_rgb_frame,
    decode_ppm,
    decode_wav_pcm16,
)
from marrow.epistemic.text_grounding import parse_relational_action

_CLAUSE_SPLIT_RE = re.compile(r"[,.;:\n]+")
_IRREGULAR_NEG_RE = (
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bcan't\b"), "can not"),
    (re.compile(r"\bshan't\b"), "shall not"),
)
_CONTRACTION_RE = re.compile(r"([a-z0-9_])n't\b")
_WORD_RE = re.compile(r"[a-z0-9_]+")
_NEGATION_WORDS = frozenset({"not", "no", "never", "neither", "none", "without"})
_QUANTIFIERS = frozenset({"all", "every", "each", "some", "many", "few", "none", "no", "any"})
_SPATIAL_PREPS = frozenset({"in", "inside", "on", "upon", "near", "beside", "above", "over", "below", "under", "left", "right", "between", "behind", "front"})
_HEDGE_WORDS = {"definitely": 0.96, "certainly": 0.95, "clearly": 0.92, "probably": 0.72, "likely": 0.70, "possibly": 0.45, "maybe": 0.42, "might": 0.45, "uncertain": 0.30}


@dataclass(frozen=True)
class Percept:
    """Canonical precision-weighted multimodal percept."""

    modality: str
    timestamp_ns: int
    entity_id: str
    pos: tuple
    value: float
    precision: float
    saliency: float
    confidence: float
    features: dict = field(default_factory=dict)
    provenance: str = "perception"


def _rgb_to_hsv(r, g, b):
    rf, gf, bf = r / 255.0, g / 255.0, b / 255.0
    mx = max(rf, gf, bf)
    mn = min(rf, gf, bf)
    df = mx - mn
    if df <= 1e-9:
        h = 0.0
    elif mx == rf:
        h = (60.0 * ((gf - bf) / df) + 360.0) % 360.0
    elif mx == gf:
        h = (60.0 * ((bf - rf) / df) + 120.0) % 360.0
    else:
        h = (60.0 * ((rf - gf) / df) + 240.0) % 360.0
    s = 0.0 if mx <= 1e-9 else df / mx
    return h, s, mx


class VisionCortex:
    """Spatial connected-component segmentation, optic-flow displacement, center-surround saliency, and uncertainty."""

    def __init__(self, min_blob_pixels=4, color_distance_thresh=55.0):
        if int(min_blob_pixels) < 1 or float(color_distance_thresh) <= 0.0:
            raise ValueError("invalid VisionCortex parameters")
        self.min_blob_pixels = int(min_blob_pixels)
        self.color_distance_thresh = float(color_distance_thresh)

    @staticmethod
    def _estimate_bg(width, height, rgb_bytes):
        # Quantized 3D RGB mode over full-frame grid + border (medoid pixel avoids chimeric medians on multi-modal borders)
        buckets = {}
        sy = max(1, height // 12)
        sx = max(1, width // 12)
        for y in range(0, height, sy):
            for x in range(0, width, sx):
                i = (y * width + x) * 3
                rgb = (rgb_bytes[i], rgb_bytes[i + 1], rgb_bytes[i + 2])
                key = (rgb[0] >> 4, rgb[1] >> 4, rgb[2] >> 4)
                entry = buckets.get(key)
                if entry is None:
                    buckets[key] = [1, [rgb]]
                else:
                    entry[0] += 1
                    entry[1].append(rgb)
        if not buckets:
            return (0, 0, 0)
        best_key = max(buckets.keys(), key=lambda k: (buckets[k][0], -sum(k)))
        pts = buckets[best_key][1]
        mr = sum(p[0] for p in pts) // len(pts)
        mg = sum(p[1] for p in pts) // len(pts)
        mb = sum(p[2] for p in pts) // len(pts)
        return (mr, mg, mb)

    @staticmethod
    def _optic_flow(width, height, rgb_bytes, prev_rgb_bytes, block=4, search=2):
        if prev_rgb_bytes is None or len(prev_rgb_bytes) != len(rgb_bytes) or width < block + 2 * search or height < block + 2 * search:
            return (0.0, 0.0)
        # Zero-mean luma normalization makes block SAD invariant to uniform illumination/distribution shifts
        n_px = width * height
        cur_luma = [0.299 * rgb_bytes[i * 3] + 0.587 * rgb_bytes[i * 3 + 1] + 0.114 * rgb_bytes[i * 3 + 2] for i in range(n_px)]
        prv_luma = [0.299 * prev_rgb_bytes[i * 3] + 0.587 * prev_rgb_bytes[i * 3 + 1] + 0.114 * prev_rgb_bytes[i * 3 + 2] for i in range(n_px)]
        cur_mean = sum(cur_luma) / n_px
        prv_mean = sum(prv_luma) / n_px
        cur_zm = [v - cur_mean for v in cur_luma]
        prv_zm = [v - prv_mean for v in prv_luma]

        offsets = [(0, 0)] + sorted(
            ((dx, dy) for dy in range(-search, search + 1) for dx in range(-search, search + 1) if not (dx == 0 and dy == 0)),
            key=lambda d: (d[0] * d[0] + d[1] * d[1], abs(d[0]), d[0], d[1]),
        )
        ys = list(range(search, height - block - search + 1, block))
        if (height - block - search) not in ys and (height - block - search) >= search:
            ys.append(height - block - search)
        xs = list(range(search, width - block - search + 1, block))
        if (width - block - search) not in xs and (width - block - search) >= search:
            xs.append(width - block - search)

        total_dx = 0.0
        total_dy = 0.0
        weight_sum = 0.0
        for by in ys:
            for bx in xs:
                best_sad = 1e18
                best_dx, best_dy = 0, 0
                zero_sad = 0.0
                for dx, dy in offsets:
                    sad = 0.0
                    for py in range(block):
                        row_cur = (by + py) * width + bx
                        row_prv = (by + py - dy) * width + (bx - dx)
                        for px in range(block):
                            sad += abs(cur_zm[row_cur + px] - prv_zm[row_prv + px])
                    if dx == 0 and dy == 0:
                        zero_sad = sad
                    if sad + 1e-9 < best_sad:
                        best_sad = sad
                        best_dx, best_dy = dx, dy
                improvement = max(0.0, zero_sad - best_sad)
                if improvement > block * block * 2.0:
                    total_dx += best_dx * improvement
                    total_dy += best_dy * improvement
                    weight_sum += improvement
        if weight_sum <= 0.0:
            return (0.0, 0.0)
        return (total_dx / (weight_sum * max(1, width)), total_dy / (weight_sum * max(1, height)))

    def process_ppm(self, ppm_bytes, prev_rgb_bytes=None, timestamp_ns=0):
        """Decode PPM P6 image bytes and run `process_rgb`."""
        w, h, rgb = decode_ppm(ppm_bytes)
        return self.process_rgb(w, h, rgb, prev_rgb_bytes=prev_rgb_bytes, timestamp_ns=timestamp_ns)

    def process_rgb(self, width, height, rgb_bytes, prev_rgb_bytes=None, timestamp_ns=0):
        """Segment foreground objects, compute center-surround saliency, optic flow, and spatial uncertainty."""
        if width < 3 or height < 3 or not isinstance(rgb_bytes, (bytes, bytearray)) or len(rgb_bytes) != width * height * 3:
            raise ValueError("invalid RGB buffer dimensions (require width >= 3, height >= 3, len == 3*W*H)")
        if prev_rgb_bytes is not None and (not isinstance(prev_rgb_bytes, (bytes, bytearray)) or len(prev_rgb_bytes) != len(rgb_bytes)):
            raise ValueError("prev_rgb_bytes must match rgb_bytes length")
        if int(timestamp_ns) < 0:
            raise ValueError("timestamp_ns must be non-negative")

        base_stats = analyze_rgb_frame(width, height, rgb_bytes, prev_rgb_bytes=prev_rgb_bytes)
        bg = self._estimate_bg(width, height, rgb_bytes)
        thresh_sq = self.color_distance_thresh * self.color_distance_thresh

        n_px = width * height
        fg = [False] * n_px
        saliency_map = [0.0] * n_px
        for idx in range(n_px):
            o = idx * 3
            dr = rgb_bytes[o] - bg[0]
            dg = rgb_bytes[o + 1] - bg[1]
            db = rgb_bytes[o + 2] - bg[2]
            dsq = float(dr * dr + dg * dg + db * db)
            saliency_map[idx] = min(1.0, math.sqrt(dsq) / 255.0)
            if dsq >= thresh_sq:
                fg[idx] = True

        # 4-connected foreground component labeling
        visited = [False] * n_px
        objects = []
        for start in range(n_px):
            if not fg[start] or visited[start]:
                continue
            q = deque([start])
            visited[start] = True
            pixels = []
            while q:
                cur = q.popleft()
                pixels.append(cur)
                cx = cur % width
                cy = cur // width
                if cx > 0 and fg[cur - 1] and not visited[cur - 1]:
                    visited[cur - 1] = True
                    q.append(cur - 1)
                if cx + 1 < width and fg[cur + 1] and not visited[cur + 1]:
                    visited[cur + 1] = True
                    q.append(cur + 1)
                if cy > 0 and fg[cur - width] and not visited[cur - width]:
                    visited[cur - width] = True
                    q.append(cur - width)
                if cy + 1 < height and fg[cur + width] and not visited[cur + width]:
                    visited[cur + width] = True
                    q.append(cur + width)

            if len(pixels) < self.min_blob_pixels:
                continue
            sum_x = sum_y = 0
            sum_r = sum_g = sum_b = 0
            sum_sal = 0.0
            min_x, max_x = width, 0
            min_y, max_y = height, 0
            for p in pixels:
                px = p % width
                py = p // width
                sum_x += px
                sum_y += py
                if px < min_x:
                    min_x = px
                if px > max_x:
                    max_x = px
                if py < min_y:
                    min_y = py
                if py > max_y:
                    max_y = py
                o = p * 3
                sum_r += rgb_bytes[o]
                sum_g += rgb_bytes[o + 1]
                sum_b += rgb_bytes[o + 2]
                sum_sal += saliency_map[p]

            cnt = float(len(pixels))
            mr = int(round(sum_r / cnt))
            mg = int(round(sum_g / cnt))
            mb = int(round(sum_b / cnt))
            hue, sat, val = _rgb_to_hsv(mr, mg, mb)
            nx = (sum_x / cnt) / max(1.0, width - 1)
            ny = (sum_y / cnt) / max(1.0, height - 1)
            sal = min(1.0, (sum_sal / cnt) * (1.0 + 0.35 * sat))
            contrast_snr = max(0.5, (sum_sal / cnt) * 12.0)
            touches_border = (min_x == 0 or max_x == width - 1 or min_y == 0 or max_y == height - 1)
            border_atten = 0.65 if touches_border else 1.0
            prec = min(500.0, max(2.0, contrast_snr * math.sqrt(cnt) * border_atten))
            conf = min(0.99, max(0.25, (1.0 - math.exp(-0.25 * contrast_snr)) * (0.9 if touches_border else 1.0)))
            objects.append({
                "x": nx,
                "y": ny,
                "area": len(pixels),
                "area_ratio": cnt / n_px,
                "bbox": (min_x, min_y, max_x, max_y),
                "rgb": (mr, mg, mb),
                "hsv": (round(hue, 1), round(sat, 3), round(val, 3)),
                "saliency": sal,
                "precision": prec,
                "confidence": conf,
            })

        objects.sort(key=lambda o: (-o["saliency"], -o["area"], o["x"], o["y"]))
        flow = self._optic_flow(width, height, rgb_bytes, prev_rgb_bytes)
        snr = max(0.2, float(base_stats["contrast_std"]) / 4.0)
        global_prec = min(200.0, max(1.0, snr * 10.0))

        percepts = []
        for idx, obj in enumerate(objects):
            percepts.append(Percept(
                modality="vision",
                timestamp_ns=int(timestamp_ns),
                entity_id=f"vis_blob_{idx}",
                pos=(obj["x"], obj["y"]),
                value=float(obj["area_ratio"]),
                precision=obj["precision"],
                saliency=obj["saliency"],
                confidence=obj["confidence"],
                features={"hsv": obj["hsv"], "rgb": obj["rgb"], "bbox": obj["bbox"], "flow": flow},
                provenance="VisionCortex",
            ))

        return {
            "width": width,
            "height": height,
            "background_rgb": bg,
            "objects": objects,
            "optic_flow": flow,
            "mean_saliency": sum(saliency_map) / max(1, n_px),
            "edge_energy": float(base_stats["sobel_edge_mean"]),
            "motion_ratio": float(base_stats["motion_sad"] or 0.0),
            "precision": global_prec,
            "uncertainty": 1.0 / math.sqrt(global_prec),
            "percepts": percepts,
        }


class AuditoryCortex:
    """Hann-windowed Goertzel log-band spectrum, unnormalized log-power flux onset detection, harmonic f0, and SNR."""

    def __init__(self, sample_rate=16000, n_bands=8, onset_flux_thresh=0.18):
        if int(sample_rate) < 2000 or int(n_bands) < 3 or float(onset_flux_thresh) <= 0.0:
            raise ValueError("invalid AuditoryCortex parameters")
        self.sample_rate = int(sample_rate)
        self.n_bands = int(n_bands)
        self.onset_flux_thresh = float(onset_flux_thresh)
        self._prev_log_spec = None

    @staticmethod
    def _goertzel_mag(samples, freq_hz, sample_rate):
        n = len(samples)
        if n == 0:
            return 0.0
        dc = sum(samples) / n
        w = 2.0 * math.pi * freq_hz / sample_rate
        coeff = 2.0 * math.cos(w)
        s1 = s2 = 0.0
        for i, x in enumerate(samples):
            hann = 1.0 if n == 1 else 0.5 * (1.0 - math.cos(2.0 * math.pi * i / (n - 1)))
            s0 = (x - dc) * hann + coeff * s1 - s2
            s2 = s1
            s1 = s0
        power = max(0.0, s1 * s1 + s2 * s2 - coeff * s1 * s2)
        return math.sqrt(power) / max(1.0, n * 0.25)

    def process_wav(self, wav_bytes, timestamp_ns=0):
        """Decode WAV PCM16 bytes and analyze via `process_pcm` while preserving onset state."""
        sr, samples = decode_wav_pcm16(wav_bytes)
        if int(sr) < 2000:
            raise ValueError("WAV sample_rate must be >= 2000 Hz")
        return self.process_pcm(samples, timestamp_ns=timestamp_ns, _sample_rate=sr)

    def process_pcm(self, samples, timestamp_ns=0, _sample_rate=None):
        """Extract log-band energies, spectral centroid, log-power flux onset, harmonic pitch, and SNR precision."""
        if not samples:
            raise ValueError("audio samples must be non-empty")
        if int(timestamp_ns) < 0:
            raise ValueError("timestamp_ns must be non-negative")
        sr = int(_sample_rate) if _sample_rate is not None else self.sample_rate
        raw_vals = []
        has_float = False
        for s in samples:
            if isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(float(s)):
                raise ValueError("audio samples must be finite numbers")
            if isinstance(s, float):
                has_float = True
            raw_vals.append(float(s))

        is_float_norm = has_float and max(abs(x) for x in raw_vals) <= 1.5
        dc_raw = sum(raw_vals) / len(raw_vals)
        raw_ac = [x - dc_raw for x in raw_vals]
        pcm_all = [max(-32768, min(32767, int(round(x * 32767.0)))) for x in raw_ac] if is_float_norm else [max(-32768, min(32767, int(round(x)))) for x in raw_ac]
        norm_all = raw_ac if is_float_norm else [x / 32768.0 for x in raw_ac]

        # Cover entire signal in overlapping <=1024-sample windows (always covering exact tail)
        win_len = min(len(norm_all), 1024)
        hop = max(1, win_len // 2)
        nyquist = sr * 0.45
        f_lo = 90.0
        ratio = (nyquist / f_lo) ** (1.0 / max(1, self.n_bands - 1))
        band_freqs = [f_lo * (ratio ** k) for k in range(self.n_bands)]

        best_mags = [0.0] * self.n_bands
        peak_flux = 0.0
        any_vad = False
        best_base = None
        best_rms = -1.0

        starts = [0] if len(norm_all) <= 1024 else list(range(0, max(1, len(norm_all) - win_len + 1), hop))
        if len(norm_all) > win_len and starts[-1] + win_len < len(norm_all):
            starts.append(len(norm_all) - win_len)
        for st_idx in starts:
            seg = norm_all[st_idx : st_idx + win_len]
            pcm_seg = pcm_all[st_idx : st_idx + win_len]
            rms_seg = math.sqrt(sum(x * x for x in seg) / len(seg))
            base = analyze_audio_pcm(pcm_seg, sample_rate=sr)
            if base["voice_active"]:
                any_vad = True
            if rms_seg >= best_rms:
                best_rms = rms_seg
                best_base = base
            mags = [self._goertzel_mag(seg, f, sr) for f in band_freqs]
            for bi in range(self.n_bands):
                if mags[bi] > best_mags[bi]:
                    best_mags[bi] = mags[bi]
            # Unnormalized log-power spectrum catches narrowband amplitude jumps AND avoids zero-floor division spikes
            log_spec = [math.log1p(250.0 * m) for m in mags]
            if self._prev_log_spec is None:
                prev_ls = [0.0] * self.n_bands
            else:
                prev_ls = self._prev_log_spec
            flux_seg = sum(max(0.0, cur - prv) for cur, prv in zip(log_spec, prev_ls))
            if flux_seg > peak_flux:
                peak_flux = flux_seg
            self._prev_log_spec = log_spec

        rms_val = math.sqrt(sum(x * x for x in norm_all) / len(norm_all))
        tot_mag = sum(best_mags)
        centroid = sum(f * m for f, m in zip(band_freqs, best_mags)) / tot_mag if tot_mag > 1e-15 else 0.0

        # Scale-invariant spectral flatness using relative mean floor
        if tot_mag > 1e-15:
            mean_mag = tot_mag / len(best_mags)
            rel_floor = 1e-6 * mean_mag
            log_mean = sum(math.log(max(rel_floor, m)) for m in best_mags) / len(best_mags)
            flatness = min(1.0, math.exp(log_mean) / mean_mag)
        else:
            flatness = 1.0

        onset = peak_flux >= self.onset_flux_thresh and any_vad
        snr_lin = max(0.1, rms_val / 0.02)
        precision = min(200.0, max(1.0, snr_lin * (1.5 - 0.5 * flatness) * 8.0))
        conf = min(0.99, max(0.20, 1.0 - math.exp(-0.35 * snr_lin)))
        saliency = min(1.0, max(min(1.0, peak_flux), 0.25 if any_vad else 0.05))

        percept = Percept(
            modality="hearing",
            timestamp_ns=int(timestamp_ns),
            entity_id="audio_stream",
            pos=(0.0, 0.0),
            value=rms_val,
            precision=precision,
            saliency=saliency,
            confidence=conf,
            features={
                "dominant_hz": float(best_base["dominant_hz"]),
                "centroid_hz": centroid,
                "spectral_flux": peak_flux,
                "flatness": flatness,
                "onset": onset,
                "vad": any_vad,
                "band_energies": [round(m, 6) for m in best_mags],
            },
            provenance="AuditoryCortex",
        )
        return {
            "rms": rms_val,
            "dbfs": float(best_base["rms_dbfs"]),
            "vad": any_vad,
            "dominant_hz": float(best_base["dominant_hz"]),
            "centroid_hz": centroid,
            "spectral_flux": peak_flux,
            "spectral_flatness": flatness,
            "onset": onset,
            "band_freqs": band_freqs,
            "band_energies": best_mags,
            "precision": precision,
            "uncertainty": 1.0 / math.sqrt(precision),
            "percepts": [percept],
        }


class LanguageCortex:
    """Compositional clause, negation/quantifier scope, spatial preposition, and certainty frame extractor."""

    def process_text(self, text, timestamp_ns=0):
        """Parse natural language text into structured semantic clause frames and `Percept`s."""
        if not isinstance(text, str):
            raise ValueError("text must be a str")
        if int(timestamp_ns) < 0:
            raise ValueError("timestamp_ns must be non-negative")
        normalized = text.strip().lower()
        for pat, repl in _IRREGULAR_NEG_RE:
            normalized = pat.sub(repl, normalized)
        normalized = _CONTRACTION_RE.sub(r"\1 not", normalized)
        if not normalized:
            return {"clauses": [], "entities": [], "precision": 1.0, "confidence": 0.0, "percepts": []}

        frames = []
        all_entities = []
        percepts = []
        for c_idx, raw_clause in enumerate(_CLAUSE_SPLIT_RE.split(normalized)):
            toks = _WORD_RE.findall(raw_clause)
            if not toks:
                continue
            negated = any(t in _NEGATION_WORDS for t in toks)
            quants = [t for t in toks if t in _QUANTIFIERS]
            spatial = [t for t in toks if t in _SPATIAL_PREPS]
            hedges = [_HEDGE_WORDS[t] for t in toks if t in _HEDGE_WORDS]
            # Conservative aggregate certainty across all hedge markers (low certainty dominates)
            certainty = min(hedges) if hedges else 0.85

            non_neg_toks = [t for t in toks if t not in _NEGATION_WORDS]
            if non_neg_toks:
                verb, args = parse_relational_action(" ".join(non_neg_toks))
            else:
                verb, args = "negate", {}

            content = [
                t for t in toks
                if t not in _NEGATION_WORDS and t not in _QUANTIFIERS and t not in _SPATIAL_PREPS
                and t not in _HEDGE_WORDS and t not in {"the", "a", "an", "is", "are", "was", "were", "to", "of"}
            ]
            agent = content[0] if content else ""
            if len(content) >= 2:
                patient = content[-1]
            elif isinstance(args, dict):
                patient = args.get("secondary") or args.get("primary") or ""
            else:
                patient = ""
            for ent in (agent, patient):
                if ent and ent not in all_entities:
                    all_entities.append(ent)

            prec = max(1.0, certainty * 25.0)
            sal = min(1.0, 0.40 + (0.25 if negated else 0.0) + (0.20 if spatial else 0.0))
            frames.append({
                "clause": " ".join(toks),
                "predicate": verb or (toks[0] if toks else ""),
                "agent": agent,
                "patient": patient,
                "negated": negated,
                "quantifiers": quants,
                "spatial_relations": spatial,
                "certainty": certainty,
            })
            percepts.append(Percept(
                modality="language",
                timestamp_ns=int(timestamp_ns),
                entity_id=agent or f"clause_{c_idx}",
                pos=(0.0, 0.0),
                value=1.0 if not negated else -1.0,
                precision=prec,
                saliency=sal,
                confidence=certainty,
                features=frames[-1],
                provenance="LanguageCortex",
            ))

        mean_cert = sum(f["certainty"] for f in frames) / max(1, len(frames))
        return {
            "clauses": frames,
            "entities": all_entities,
            "precision": max(1.0, mean_cert * 25.0),
            "confidence": mean_cert,
            "percepts": percepts,
        }
