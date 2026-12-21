"""Unimodal perceptual cortices (`vision`, `hearing`, `language`) and canonical `Percept` schema. Contract: contracts/perception/modalities.md"""

import math
import re
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache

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
_SPATIAL_PREPS = frozenset({"in", "inside", "on", "upon", "near", "beside", "above", "over", "below", "under", "left", "right", "between", "behind", "front", "far"})
_HEDGE_WORDS = {
    "definitely": 0.96, "certainly": 0.95, "always": 0.95, "clearly": 0.92,
    "probably": 0.72, "likely": 0.70, "possibly": 0.45, "maybe": 0.42, "might": 0.45,
    "unsure": 0.32, "uncertain": 0.30, "doubtful": 0.28, "unlikely": 0.25, "unknown": 0.20,
}
_STOP_DET_AUX = frozenset({"the", "a", "an", "this", "that", "these", "those", "is", "are", "was", "were", "be", "been", "being", "do", "does", "did", "will", "would", "can", "could", "should", "may", "must", "has", "have", "had", "to", "of", "and", "or"})
_COLOR_MODIFIERS = frozenset({"red", "orange", "yellow", "green", "cyan", "blue", "magenta", "purple", "white", "black", "gray", "grey"})


def _classify_color(hue, sat, val):
    """Map HSV coordinates to a canonical coarse perceptual color label."""
    if val < 0.14:
        return "black"
    if sat < 0.16 and val >= 0.82:
        return "white"
    if sat < 0.18:
        return "gray"
    if hue < 20.0 or hue >= 340.0:
        return "red"
    if hue < 45.0:
        return "orange"
    if hue < 70.0:
        return "yellow"
    if hue < 165.0:
        return "green"
    if hue < 200.0:
        return "cyan"
    if hue < 260.0:
        return "blue"
    return "magenta"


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
                    aborted = False
                    for py in range(block):
                        row_cur = (by + py) * width + bx
                        row_prv = (by + py - dy) * width + (bx - dx)
                        for px in range(block):
                            sad += abs(cur_zm[row_cur + px] - prv_zm[row_prv + px])
                        if dx != 0 or dy != 0:
                            if sad >= best_sad + 1e-9:
                                aborted = True
                                break
                    if aborted:
                        continue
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

    @staticmethod
    def _center_surround_distances(width, height, rgb_bytes):
        """O(W*H) integral-image wide-surround local RGB contrast invariant to smooth lighting gradients."""
        w1 = width + 1
        sat_r = [0] * (w1 * (height + 1))
        sat_g = [0] * (w1 * (height + 1))
        sat_b = [0] * (w1 * (height + 1))
        for y in range(height):
            row_r = row_g = row_b = 0
            cur_base = (y + 1) * w1
            prv_base = y * w1
            in_row = y * width * 3
            for x in range(width):
                o = in_row + x * 3
                row_r += rgb_bytes[o]
                row_g += rgb_bytes[o + 1]
                row_b += rgb_bytes[o + 2]
                sat_r[cur_base + x + 1] = sat_r[prv_base + x + 1] + row_r
                sat_g[cur_base + x + 1] = sat_g[prv_base + x + 1] + row_g
                sat_b[cur_base + x + 1] = sat_b[prv_base + x + 1] + row_b
        rad = max(3, min(width, height) // 3)
        cs_dists = [0.0] * (width * height)
        for y in range(height):
            ry = min(rad, y, height - 1 - y)
            y0, y1 = y - ry, y + ry + 1
            for x in range(width):
                rx = min(rad, x, width - 1 - x)
                x0, x1 = x - rx, x + rx + 1
                area = float((x1 - x0) * (y1 - y0))
                br = y1 * w1 + x1
                tl = y0 * w1 + x0
                tr_i = y0 * w1 + x1
                bl = y1 * w1 + x0
                sr = (sat_r[br] - sat_r[tr_i] - sat_r[bl] + sat_r[tl]) / area
                sg = (sat_g[br] - sat_g[tr_i] - sat_g[bl] + sat_g[tl]) / area
                sb = (sat_b[br] - sat_b[tr_i] - sat_b[bl] + sat_b[tl]) / area
                o = (y * width + x) * 3
                cs_dists[y * width + x] = math.hypot(rgb_bytes[o] - sr, rgb_bytes[o + 1] - sg, rgb_bytes[o + 2] - sb)
        return cs_dists

    @staticmethod
    def _estimate_noise_floor(width, height, rgb_bytes):
        if width < 4 or height < 4:
            return 0.0
        diffs = []
        sy = max(1, height // 10)
        sx = max(1, width // 10)
        for y in range(0, height - 1, sy):
            for x in range(0, width - 1, sx):
                o = (y * width + x) * 3
                ox = o + 3
                oy = o + width * 3
                d = (abs(rgb_bytes[o] - rgb_bytes[ox]) + abs(rgb_bytes[o + 1] - rgb_bytes[ox + 1]) + abs(rgb_bytes[o + 2] - rgb_bytes[ox + 2])) / 3.0
                d2 = (abs(rgb_bytes[o] - rgb_bytes[oy]) + abs(rgb_bytes[o + 1] - rgb_bytes[oy + 1]) + abs(rgb_bytes[o + 2] - rgb_bytes[oy + 2])) / 3.0
                diffs.append(min(d, d2))
        if not diffs:
            return 0.0
        diffs.sort()
        return diffs[len(diffs) // 2] / 1.41421356

    def process_rgb(self, width, height, rgb_bytes, prev_rgb_bytes=None, timestamp_ns=0):
        """Segment foreground objects, compute center-surround saliency, optic flow, and noise-calibrated uncertainty."""
        if width < 3 or height < 3 or not isinstance(rgb_bytes, (bytes, bytearray)) or len(rgb_bytes) != width * height * 3:
            raise ValueError("invalid RGB buffer dimensions (require width >= 3, height >= 3, len == 3*W*H)")
        if prev_rgb_bytes is not None and (not isinstance(prev_rgb_bytes, (bytes, bytearray)) or len(prev_rgb_bytes) != len(rgb_bytes)):
            raise ValueError("prev_rgb_bytes must match rgb_bytes length")
        if int(timestamp_ns) < 0:
            raise ValueError("timestamp_ns must be non-negative")

        base_stats = analyze_rgb_frame(width, height, rgb_bytes, prev_rgb_bytes=prev_rgb_bytes)
        bg = self._estimate_bg(width, height, rgb_bytes)
        cs_dists = self._center_surround_distances(width, height, rgb_bytes)
        noise_floor = self._estimate_noise_floor(width, height, rgb_bytes)
        eff_thresh = max(self.color_distance_thresh, noise_floor * 3.0)

        # Histogram-based background vs smooth continuous gradient check (uniform + large solid blob has <=2 dominant coarse bins)
        coarse_bins = {}
        sy, sx = max(1, height // 8), max(1, width // 8)
        n_grid = 0
        for y in range(0, height, sy):
            for x in range(0, width, sx):
                o = (y * width + x) * 3
                bkey = (rgb_bytes[o] >> 5, rgb_bytes[o + 1] >> 5, rgb_bytes[o + 2] >> 5)
                coarse_bins[bkey] = coarse_bins.get(bkey, 0) + 1
                n_grid += 1
        top2 = sum(sorted(coarse_bins.values(), reverse=True)[:2])
        gradient_bg = (len(coarse_bins) >= 5) and (top2 / max(1, n_grid) < 0.65)

        n_px = width * height
        fg = [False] * n_px
        saliency_map = [0.0] * n_px
        for idx in range(n_px):
            o = idx * 3
            dr = rgb_bytes[o] - bg[0]
            dg = rgb_bytes[o + 1] - bg[1]
            db = rgb_bytes[o + 2] - bg[2]
            bg_d = math.sqrt(float(dr * dr + dg * dg + db * db))
            cs_d = cs_dists[idx]
            eff_d = cs_d if gradient_bg else bg_d
            saliency_map[idx] = min(1.0, cs_d / 255.0 if gradient_bg else bg_d / 255.0)
            if eff_d >= eff_thresh:
                fg[idx] = True

        def _same_color(a_idx, b_idx):
            oa = a_idx * 3
            ob = b_idx * 3
            return (
                abs(rgb_bytes[oa] - rgb_bytes[ob])
                + abs(rgb_bytes[oa + 1] - rgb_bytes[ob + 1])
                + abs(rgb_bytes[oa + 2] - rgb_bytes[ob + 2])
            ) <= 96

        # 4-connected color-coherent foreground component labeling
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
                if cx > 0 and fg[cur - 1] and not visited[cur - 1] and _same_color(cur, cur - 1):
                    visited[cur - 1] = True
                    q.append(cur - 1)
                if cx + 1 < width and fg[cur + 1] and not visited[cur + 1] and _same_color(cur, cur + 1):
                    visited[cur + 1] = True
                    q.append(cur + 1)
                if cy > 0 and fg[cur - width] and not visited[cur - width] and _same_color(cur, cur - width):
                    visited[cur - width] = True
                    q.append(cur - width)
                if cy + 1 < height and fg[cur + width] and not visited[cur + width] and _same_color(cur, cur + width):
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
            color_name = _classify_color(hue, sat, val)
            nx = (sum_x / cnt) / max(1.0, width - 1)
            ny = (sum_y / cnt) / max(1.0, height - 1)
            sal = min(1.0, (sum_sal / cnt) * (1.0 + 0.35 * sat))
            contrast_snr = max(0.35, ((sum_sal / cnt) * 255.0) / max(16.0, noise_floor * 2.5))
            touches_border = (min_x == 0 or max_x == width - 1 or min_y == 0 or max_y == height - 1)
            border_atten = 0.65 if touches_border else 1.0
            prec = min(500.0, max(1.5, contrast_snr * math.sqrt(cnt) * border_atten))
            conf = min(0.99, max(0.20, (1.0 - math.exp(-0.25 * contrast_snr)) * (0.9 if touches_border else 1.0)))
            objects.append({
                "x": nx,
                "y": ny,
                "area": len(pixels),
                "area_ratio": cnt / n_px,
                "bbox": (min_x, min_y, max_x, max_y),
                "frame_size": (width, height),
                "rgb": (mr, mg, mb),
                "hsv": (round(hue, 1), round(sat, 3), round(val, 3)),
                "color": color_name,
                "saliency": sal,
                "precision": prec,
                "confidence": conf,
            })

        objects.sort(key=lambda o: (-o["saliency"], -o["area"], o["x"], o["y"]))
        flow = self._optic_flow(width, height, rgb_bytes, prev_rgb_bytes)
        raw_contrast = max(0.2, float(base_stats["contrast_std"]))
        snr = raw_contrast / max(4.0, noise_floor * 1.5)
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
                features={"hsv": obj["hsv"], "rgb": obj["rgb"], "color": obj["color"], "bbox": obj["bbox"], "flow": flow},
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
    @lru_cache(maxsize=32)
    def _hann_window(n):
        if n <= 1:
            return (1.0,) * max(0, n)
        step = 2.0 * math.pi / (n - 1)
        return tuple(0.5 * (1.0 - math.cos(step * i)) for i in range(n))

    @classmethod
    def _goertzel_mag(cls, samples, freq_hz, sample_rate, _windowed=None):
        n = len(samples)
        if n == 0:
            return 0.0
        if _windowed is None:
            dc = sum(samples) / n
            hann = cls._hann_window(n)
            win = [(x - dc) * h for x, h in zip(samples, hann)]
        else:
            win = _windowed
        w = 2.0 * math.pi * freq_hz / sample_rate
        coeff = 2.0 * math.cos(w)
        s1 = s2 = 0.0
        for x in win:
            s0 = x + coeff * s1 - s2
            s2 = s1
            s1 = s0
        power = max(0.0, s1 * s1 + s2 * s2 - coeff * s1 * s2)
        return math.sqrt(power) / max(1.0, n * 0.25)

    @staticmethod
    def _estimate_f0_acf(samples, sample_rate, f_min=70.0, f_max=1600.0):
        """Anti-aliased decimated YIN-style first-peak normalized autocorrelation pitch estimator."""
        # Low-pass anti-aliased decimation to ~16 kHz keeps low-pitch (70..300 Hz) at 44.1/48 kHz within budget
        stride = max(1, int(round(float(sample_rate) / 16000.0)))
        if stride > 1:
            lpf = []
            half = stride // 2
            n_src = len(samples)
            for i in range(0, n_src, stride):
                lo_i = max(0, i - half)
                hi_i = min(n_src, i + half + 1)
                lpf.append(sum(samples[lo_i:hi_i]) / float(hi_i - lo_i))
            work = lpf[:512]
            eff_sr = float(sample_rate) / stride
        else:
            work = list(samples[:512])
            eff_sr = float(sample_rate)

        seg_n = len(work)
        if seg_n < 32:
            return (0.0, 0.0)
        mean_v = sum(work) / seg_n
        sig = [x - mean_v for x in work]
        energy0 = sum(x * x for x in sig)
        if energy0 <= 1e-18:
            return (0.0, 0.0)
        lag_lo = max(2, int(eff_sr / f_max))
        lag_hi = min(seg_n // 2, int(eff_sr / f_min))
        if lag_hi <= lag_lo + 2:
            return (0.0, 0.0)

        def _corr(lag):
            m = seg_n - lag
            num = 0.0
            e1 = 0.0
            e2 = 0.0
            for i in range(m):
                a = sig[i]
                b = sig[i + lag]
                num += a * b
                e1 += a * a
                e2 += b * b
            denom = math.sqrt(e1 * e2)
            return num / denom if denom > 1e-18 else 0.0

        # Scan slightly before lag_lo so high-frequency tones peaking right at lag_lo (e.g. 1600 Hz) show rising slope!
        pre_lo = max(2, int(eff_sr / (f_max * 1.45)))
        corrs = {}
        best_c = -1.0
        best_lag = lag_lo
        for lag in range(pre_lo, lag_hi + 1, 2):
            c = _corr(lag)
            corrs[lag] = c
            if lag >= lag_lo and c > best_c:
                best_c = c
                best_lag = lag
        for lag in range(max(lag_lo, best_lag - 2), min(lag_hi, best_lag + 2) + 1):
            c = corrs.get(lag)
            if c is None:
                c = _corr(lag)
                corrs[lag] = c
            if c > best_c:
                best_c = c
                best_lag = lag

        fund_lag = best_lag
        fund_c = best_c
        if best_c > 0.30:
            thresh = 0.85 * best_c
            scan = list(range(pre_lo, lag_hi + 1, 2))
            # Trough detection: past_lobe only triggers after seeing a falling trough (< 0.35) OR strictly rising into peak
            min_seen = corrs[scan[0]]
            past_lobe = min_seen < 0.35
            for idx_s in range(1, len(scan)):
                prev_l, cur_l = scan[idx_s - 1], scan[idx_s]
                c_cur = corrs[cur_l]
                if c_cur < min_seen:
                    min_seen = c_cur
                if min_seen < 0.35 or c_cur > min_seen + 0.15:
                    past_lobe = True
                if past_lobe and cur_l >= lag_lo - 1 and c_cur >= thresh * 0.90:
                    loc_best_c = -1.0
                    loc_best_l = max(lag_lo, cur_l)
                    for fl in range(max(lag_lo, cur_l - 2), min(lag_hi, cur_l + 3)):
                        fc = corrs.get(fl)
                        if fc is None:
                            fc = _corr(fl)
                            corrs[fl] = fc
                        if fc > loc_best_c:
                            loc_best_c = fc
                            loc_best_l = fl
                    # Climb forward to true local crest so wide low-frequency lobes don't trigger early on shoulder
                    while loc_best_l < lag_hi:
                        nxt = corrs.get(loc_best_l + 1)
                        if nxt is None:
                            nxt = _corr(loc_best_l + 1)
                            corrs[loc_best_l + 1] = nxt
                        if nxt > loc_best_c + 1e-12:
                            loc_best_c = nxt
                            loc_best_l += 1
                        else:
                            break
                    if loc_best_c >= thresh:
                        fund_lag = loc_best_l
                        fund_c = loc_best_c
                        break

        if lag_lo <= fund_lag < lag_hi:
            cm = corrs.get(fund_lag - 1, _corr(fund_lag - 1))
            cp = corrs.get(fund_lag + 1, _corr(fund_lag + 1))
            denom = 2.0 * (cm - 2.0 * fund_c + cp)
            if abs(denom) > 1e-9:
                shift = max(-0.5, min(0.5, (cm - cp) / denom))
            else:
                shift = 0.0
        else:
            shift = 0.0
        exact_lag = max(1.0, float(fund_lag) + shift)
        return (eff_sr / exact_lag, max(0.0, min(1.0, fund_c)))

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
        best_seg = norm_all[:win_len]
        best_pcm_seg = pcm_all[:win_len]
        best_rms = -1.0

        starts = [0] if len(norm_all) <= 1024 else list(range(0, max(1, len(norm_all) - win_len + 1), hop))
        if len(norm_all) > win_len and starts[-1] + win_len < len(norm_all):
            starts.append(len(norm_all) - win_len)
        hann = self._hann_window(win_len)
        for st_idx in starts:
            seg = norm_all[st_idx : st_idx + win_len]
            pcm_seg = pcm_all[st_idx : st_idx + win_len]
            rms_seg = math.sqrt(sum(x * x for x in seg) / len(seg))
            dbfs_seg = 20.0 * math.log10(max(rms_seg, 1e-9))
            if dbfs_seg >= -35.0:
                any_vad = True
            if rms_seg >= best_rms:
                best_rms = rms_seg
                best_seg = seg
                best_pcm_seg = pcm_seg
            seg_dc = sum(seg) / len(seg)
            win_seg = [(x - seg_dc) * h for x, h in zip(seg, hann)] if len(seg) == win_len else None
            mags = [self._goertzel_mag(seg, f, sr, _windowed=win_seg) for f in band_freqs]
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
        f0_acf, harmonicity = self._estimate_f0_acf(best_seg, sr)
        best_dbfs = round(20.0 * math.log10(max(best_rms, 1e-9)), 3)
        if harmonicity >= 0.45 and f0_acf > 0.0 and rms_val > 1e-4:
            dom_hz = f0_acf
        else:
            base = analyze_audio_pcm(best_pcm_seg, sample_rate=sr)
            dom_hz = float(base["dominant_hz"])
            best_dbfs = float(base["rms_dbfs"])
        # Noise-calibrated SNR scales down precision cleanly under high spectral flatness / background noise
        snr_lin = max(0.1, (rms_val / 0.02) * (0.4 + 0.8 * harmonicity))
        precision = min(200.0, max(1.0, snr_lin * (1.5 - 0.65 * flatness) * 8.0))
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
                "dominant_hz": dom_hz,
                "harmonicity": harmonicity,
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
            "dbfs": best_dbfs,
            "vad": any_vad,
            "dominant_hz": dom_hz,
            "harmonicity": harmonicity,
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
            neg_toks = [t for t in toks if t in _NEGATION_WORDS]
            # Odd negation parity handles double negation ("not unlikely") properly
            negated = (len(neg_toks) % 2 == 1)
            quants = [t for t in toks if t in _QUANTIFIERS]
            spatial = [t for t in toks if t in _SPATIAL_PREPS]
            hedges = [_HEDGE_WORDS[t] for t in toks if t in _HEDGE_WORDS]
            # Conservative aggregate certainty across hedge markers; negate uncertain/unlikely -> higher certainty
            if hedges:
                min_h = min(hedges)
                if len(neg_toks) % 2 == 1 and min_h <= 0.35 and len(toks) <= 4:
                    certainty = 1.0 - min_h
                    negated = False
                else:
                    certainty = min_h
            else:
                certainty = 0.85

            non_neg_toks = [t for t in toks if t not in _NEGATION_WORDS]
            verb = ""
            args = {}
            if non_neg_toks:
                parsed_v, parsed_args = parse_relational_action(" ".join(non_neg_toks))
                if parsed_v and parsed_v not in _STOP_DET_AUX and parsed_v not in _COLOR_MODIFIERS:
                    verb, args = parsed_v, parsed_args
                elif spatial:
                    verb = spatial[0]

            # Track noun entities & preceding color attributes (skip stop determiners/auxiliaries/modifiers)
            content = []
            attributes = {}
            pending_mods = []
            for t in toks:
                if t in _COLOR_MODIFIERS:
                    pending_mods.append(t)
                    continue
                if t in _SPATIAL_PREPS or t in ("and", "or", "with"):
                    if pending_mods and content:
                        attributes.setdefault(content[-1], []).extend(pending_mods)
                        pending_mods = []
                    continue
                if t in _NEGATION_WORDS or t in _QUANTIFIERS or t in _HEDGE_WORDS or t in _STOP_DET_AUX:
                    continue
                content.append(t)
                if pending_mods:
                    attributes.setdefault(t, []).extend(pending_mods)
                    pending_mods = []
            if pending_mods and content:
                attributes.setdefault(content[-1], []).extend(pending_mods)
                pending_mods = []

            if not verb:
                verb = content[0] if content else ("negate" if neg_toks else (toks[0] if toks else ""))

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
                "predicate": verb,
                "agent": agent,
                "patient": patient,
                "negated": negated,
                "quantifiers": quants,
                "spatial_relations": spatial,
                "attributes": attributes,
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
