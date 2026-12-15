"""Comprehensive Phase 3 Perception suite: unit, integration, 2PC atomicity, adversarial, stress, distribution shift, reproducibility, and benchmarks."""

import math
import tempfile
import time
import unittest
from pathlib import Path

from marrow.core.rng import Rng
from marrow.embodiment.sensors import CameraSensor, MediaStreamRing, TouchSensor, encode_linux_input_mt_events, encode_ppm, encode_wav_pcm16, synthesize_tone
from marrow.embodiment.world import EmbodimentEnv
from marrow.perception import (
    AffordanceDetector,
    AttentionRouter,
    AuditoryCortex,
    BayesianPerceptionFusion,
    EventDetector,
    LanguageCortex,
    ObjectPermanenceTracker,
    Percept,
    PerceptualAnomalyDetector,
    PerceptualCortex,
    SceneGraphBuilder,
    TemporalPerceptor,
    VisionCortex,
)
from marrow.runtime.kernel import RuntimeKernel


def _make_rgb_with_blobs(w, h, bg=(20, 20, 20), blobs=()):
    buf = bytearray(w * h * 3)
    for idx in range(w * h):
        o = idx * 3
        buf[o], buf[o + 1], buf[o + 2] = bg
    for bx, by, bw, bh, col in blobs:
        for y in range(max(0, by), min(h, by + bh)):
            for x in range(max(0, bx), min(w, bx + bw)):
                o = (y * w + x) * 3
                buf[o], buf[o + 1], buf[o + 2] = col
    return bytes(buf)


class TestPhase3Perception(unittest.TestCase):
    def test_vision_cortex_blobs_hsv_optic_flow_border_and_ppm(self):
        vc = VisionCortex(min_blob_pixels=4, color_distance_thresh=50.0)
        f1 = _make_rgb_with_blobs(24, 24, blobs=[(4, 6, 4, 4, (230, 30, 30)), (15, 14, 4, 4, (30, 220, 40))])
        f2 = _make_rgb_with_blobs(24, 24, blobs=[(6, 6, 4, 4, (230, 30, 30)), (17, 14, 4, 4, (30, 220, 40))])
        ppm = encode_ppm(24, 24, f2)
        res = vc.process_ppm(ppm, prev_rgb_bytes=f1, timestamp_ns=1_000_000)
        self.assertEqual(len(res["objects"]), 2)
        self.assertGreater(res["optic_flow"][0], 0.0)
        self.assertGreater(res["precision"], 1.0)

        # Border-touching object attenuates precision & <3x3 raises ValueError
        f_border = _make_rgb_with_blobs(16, 16, blobs=[(0, 6, 4, 4, (230, 30, 30))])
        f_center = _make_rgb_with_blobs(16, 16, blobs=[(6, 6, 4, 4, (230, 30, 30))])
        rb = vc.process_rgb(16, 16, f_border)
        rc = vc.process_rgb(16, 16, f_center)
        self.assertLess(rb["objects"][0]["precision"], rc["objects"][0]["precision"])
        with self.assertRaises(ValueError):
            vc.process_rgb(2, 2, b"\x00" * 12)
        with self.assertRaises(ValueError):
            vc.process_rgb(4, 4, b"\x00" * 48, prev_rgb_bytes=b"\x00" * 12)

        # Multi-modal border must NOT produce chimeric white (255, 255, 255)
        split = _make_rgb_with_blobs(10, 10, bg=(255, 0, 0), blobs=[(5, 0, 5, 10, (0, 255, 255))])
        bg_est = vc._estimate_bg(10, 10, split)
        self.assertNotEqual(bg_est, (255, 255, 255))

    def test_auditory_cortex_spectrum_amplitude_jump_dc_and_wav_state(self):
        ac = AuditoryCortex(sample_rate=16000, n_bands=8, onset_flux_thresh=0.08)
        # Quiet integer PCM16 [-1, 0, 1, -1] must NOT be misclassified as full-scale float
        r_int_quiet = ac.process_pcm([-1, 0, 1, -1] * 256, timestamp_ns=0)
        self.assertFalse(r_int_quiet["vad"])

        # Pure constant DC must be rejected by DC removal (zero energy and vad=False)
        r_dc = AuditoryCortex().process_pcm([0.5] * 1024, timestamp_ns=0)
        self.assertLess(sum(r_dc["band_energies"]), 1e-6)
        self.assertFalse(r_dc["vad"])

        # Tail samples between 1024..1535 (len=1500) must still trigger VAD
        late_1500 = [0.0] * 1024 + [0.6 * math.sin(2.0 * math.pi * 880.0 * i / 16000.0) for i in range(476)]
        r_late_1500 = AuditoryCortex(onset_flux_thresh=0.05).process_pcm(late_1500, timestamp_ns=5)
        self.assertTrue(r_late_1500["vad"])

        # Late tone after sample 1024 must NOT be truncated away
        late = [0.0] * 1024 + synthesize_tone(880.0, 0.08, sample_rate=16000, amplitude=0.6)
        r_late = AuditoryCortex(onset_flux_thresh=0.05).process_pcm(late, timestamp_ns=10)
        self.assertTrue(r_late["vad"])

        # 18x amplitude jump at same frequency must still trigger onset flux
        ac_jump = AuditoryCortex(sample_rate=16000, n_bands=8, onset_flux_thresh=0.10)
        ac_jump.process_pcm(synthesize_tone(440.0, 0.06, 16000, 0.03), timestamp_ns=0)
        r_hi = ac_jump.process_pcm(synthesize_tone(440.0, 0.06, 16000, 0.85), timestamp_ns=100)
        self.assertGreater(r_hi["spectral_flux"], 0.10)
        self.assertTrue(r_hi["onset"])

        # Quiet pure float tone (1e-8) keeps low spectral flatness (< 0.35), NOT 1.0
        quiet_sine = [1e-8 * math.sin(2.0 * math.pi * 880.0 * i / 16000.0) for i in range(960)]
        r_quiet_tone = AuditoryCortex().process_pcm(quiet_sine, timestamp_ns=0)
        self.assertLess(r_quiet_tone["spectral_flatness"], 0.35)

        # Consecutive WAV at 8000 Hz preserves _prev_log_spec history
        ac_w = AuditoryCortex(sample_rate=16000, n_bands=8, onset_flux_thresh=0.10)
        w1 = encode_wav_pcm16(synthesize_tone(440.0, 0.08, 8000, 0.5), sample_rate=8000)
        w2 = encode_wav_pcm16(synthesize_tone(440.0, 0.08, 8000, 0.5), sample_rate=8000)
        rw1 = ac_w.process_wav(w1, timestamp_ns=0)
        rw2 = ac_w.process_wav(w2, timestamp_ns=50)
        self.assertGreater(rw1["spectral_flux"], 0.10)
        self.assertLess(rw2["spectral_flux"], 0.05)

    def test_language_cortex_edge_clauses_contractions_and_hedges(self):
        lc = LanguageCortex()
        res = lc.process_text("Robot can't inside lab; clearly sensors maybe failed; No; go to", timestamp_ns=10)
        self.assertEqual(len(res["clauses"]), 4)
        self.assertNotIn("ca", res["entities"])
        self.assertTrue(res["clauses"][0]["negated"])
        self.assertAlmostEqual(res["clauses"][1]["certainty"], 0.42, places=2)  # min of clearly (0.92), maybe (0.42)
        self.assertEqual(res["clauses"][2]["predicate"], "negate")
        self.assertEqual(res["clauses"][3]["predicate"], "go")
        with self.assertRaises(ValueError):
            lc.process_text(None)

    def test_object_permanence_joseph_symmetry_and_anti_stealing(self):
        tr = ObjectPermanenceTracker(process_noise=0.05, meas_noise=0.05, existence_decay=0.10, max_missed=6)
        for i in range(4):
            objs = tr.step([{"x": 0.1 + 0.1 * i, "y": 0.5, "area": 16, "bbox": (2 + i, 10, 6 + i, 14)}], dt_s=0.1, timestamp_ns=i * 100)
        tid = objs[0]["track_id"]
        pre_var = objs[0]["pos_var"]
        for k in range(3):
            occ = tr.step([], dt_s=0.1, timestamp_ns=(4 + k) * 100)
            self.assertEqual(occ[0]["track_id"], tid)
            self.assertTrue(occ[0]["occluded"])
        self.assertGreater(occ[0]["pos_var"], pre_var)
        reapp = tr.step([{"x": 0.80, "y": 0.50, "area": 16}], dt_s=0.1, timestamp_ns=700)
        self.assertEqual(reapp[0]["track_id"], tid)

        # Anti-stealing: occluded obj_2 with wide covariance must NOT steal detection right next to tight visible obj_1
        tr2 = ObjectPermanenceTracker(process_noise=0.05, meas_noise=1e-4, max_missed=8)
        for step_i in range(5):
            dets = [{"x": 0.50, "y": 0.50}]
            if step_i == 0:
                dets.append({"x": 0.40, "y": 0.50})
            tr2.step(dets, dt_s=0.1, timestamp_ns=step_i * 100)
        # Verify Joseph P exact symmetry
        for t_rec in tr2._tracks.values():
            P = t_rec["P"]
            for i in range(4):
                for j in range(4):
                    self.assertLess(abs(P[i][j] - P[j][i]), 1e-12)
        after = tr2.step([{"x": 0.501, "y": 0.50}], dt_s=0.1, timestamp_ns=600)
        by_id = {o["track_id"]: o for o in after}
        self.assertFalse(by_id["obj_1"]["occluded"])

        # Out-of-[0,1] pixel/world coordinates track cleanly without [-0.5, 1.5] clamping
        tr_big = ObjectPermanenceTracker(process_noise=0.05, meas_noise=0.05, max_missed=6)
        for step_i in range(4):
            big_objs = tr_big.step([{"x": 10.0, "y": 10.0}], dt_s=0.1, timestamp_ns=step_i * 100)
        self.assertEqual(len(big_objs), 1)
        self.assertEqual(big_objs[0]["track_id"], "obj_1")
        self.assertEqual(big_objs[0]["hits"], 4)
        self.assertAlmostEqual(big_objs[0]["x"], 10.0, delta=0.1)

    def test_adversarial_bayesian_fusion_splits_extremes_and_spoofer(self):
        fus = BayesianPerceptionFusion(chi2_gate=6.635)
        # 1. Single ultra-precise spoofer rejected against 2 honest sensors
        res = fus.fuse([
            {"modality": "vision", "value": 10.0, "variance": 0.04},
            {"modality": "lidar", "value": 10.1, "variance": 0.04},
            {"modality": "spoofed_sonar", "value": 50.0, "variance": 0.001},
        ])
        self.assertEqual(res["outliers"], ["spoofed_sonar"])
        self.assertAlmostEqual(res["value"], 10.05, places=2)

        # 2. n=2 violent disagreement: spoofer cannot pull midpoint to 999.999
        r2 = fus.fuse([
            {"modality": "honest", "value": 10.0, "variance": 1.0},
            {"modality": "spoofer", "value": 1000.0, "variance": 1e-6},
        ])
        self.assertTrue(r2["disagreement"])
        self.assertAlmostEqual(r2["value"], 505.0, places=2)
        self.assertGreater(r2["variance"], 1000.0)

        # 3. n=4 equal-var 50% bimodal split reports disagreement; asymmetric prefers high-precision honest cluster
        r4_eq = fus.fuse([
            {"modality": "a", "value": 10.0, "variance": 0.04},
            {"modality": "b", "value": 10.1, "variance": 0.04},
            {"modality": "c", "value": 50.0, "variance": 0.04},
            {"modality": "d", "value": 50.1, "variance": 0.04},
        ])
        self.assertTrue(r4_eq["disagreement"])
        r4_asym = fus.fuse([
            {"modality": "h1", "value": 10.0, "variance": 0.01},
            {"modality": "h2", "value": 10.1, "variance": 0.01},
            {"modality": "n1", "value": 50.0, "variance": 100.0},
            {"modality": "n2", "value": 50.1, "variance": 100.0},
        ])
        self.assertEqual(set(r4_asym["inliers"]), {"h1", "h2"})
        self.assertAlmostEqual(r4_asym["value"], 10.05, places=2)

        # 4. Extreme 1e160 and 1e-308 values remain finite with zero OverflowError/NaN
        r_ext = fus.fuse([
            {"modality": "x1", "value": 1e160, "variance": 1.0},
            {"modality": "x2", "value": 0.0, "variance": 1e-308},
            {"modality": "x3", "value": 0.1, "variance": 1.0},
        ])
        self.assertTrue(math.isfinite(r_ext["value"]) and math.isfinite(r_ext["variance"]))

        # 5. Duplicate modality name spoofing cannot pull outlier into inliers
        r_dup = fus.fuse([
            {"modality": "vision", "value": 10.0, "variance": 0.04},
            {"modality": "lidar", "value": 10.1, "variance": 0.04},
            {"modality": "vision", "value": 50.0, "variance": 0.001},
        ])
        self.assertEqual(r_dup["outliers"], ["vision"])
        self.assertAlmostEqual(r_dup["value"], 10.05, places=2)

        # 6. High-magnitude/ultra-tight precision product (1e305 / 1e-10) and 1e305 disagreements remain finite
        r_big = fus.fuse([
            {"modality": "hi1", "value": 1e305, "variance": 1e-10},
            {"modality": "hi2", "value": 1e305, "variance": 1e-10},
        ])
        self.assertTrue(math.isfinite(r_big["value"]) and math.isfinite(r_big["variance"]))
        r_dis2 = fus.fuse([
            {"modality": "a", "value": 1e305, "variance": 1.0},
            {"modality": "b", "value": 0.0, "variance": 1.0},
        ])
        self.assertTrue(r_dis2["disagreement"] and math.isfinite(r_dis2["variance"]) and r_dis2["precision"] > 0.0)
        r_dis3 = fus.fuse([
            {"modality": "a", "value": 1e305, "variance": 1.0},
            {"modality": "b", "value": 0.0, "variance": 1.0},
            {"modality": "c", "value": -1e305, "variance": 1.0},
        ])
        self.assertTrue(r_dis3["disagreement"] and math.isfinite(r_dis3["variance"]) and r_dis3["precision"] > 0.0)

    def test_anomaly_and_event_detector_spike_isolation_and_validation(self):
        det = PerceptualAnomalyDetector(z_thresh=3.2, freeze_window=4, cross_modal_z=3.0)
        rng = Rng(77)
        for t in range(10):
            self.assertEqual(det.update({"temp": 20.0 + rng.float(-0.2, 0.2)}, timestamp_ns=t * 10), [])
        self.assertEqual(det.update({"temp": 35.0}, timestamp_ns=100)[0]["kind"], "ood_spike")
        for k in range(4):
            al = det.update({"temp": 20.1}, timestamp_ns=110 + k * 10)
        self.assertTrue(any(a["kind"] == "sensor_frozen" for a in al))

        # Step shift adapts cleanly after 4 consecutive readings instead of spamming forever
        det_shift = PerceptualAnomalyDetector(z_thresh=3.2, freeze_window=5)
        for t in range(8):
            det_shift.update({"s": 1.0 + (t % 2) * 0.02}, timestamp_ns=t)
        for t in range(8, 16):
            sh_al = det_shift.update({"s": 50.0}, timestamp_ns=t)
        self.assertFalse(any(a["kind"] == "ood_spike" for a in sh_al))

        # Constant healthy sensor with 1-step glitch must NOT false-alarm sensor_frozen
        det_c = PerceptualAnomalyDetector(freeze_window=4)
        for t in range(15):
            det_c.update({"c": 0.5}, timestamp_ns=t)
        det_c.update({"c": 0.49}, timestamp_ns=15)
        for k in range(5):
            self.assertFalse(any(a["kind"] == "sensor_frozen" for a in det_c.update({"c": 0.5}, timestamp_ns=16 + k)))

        # Invalid paired_modalities raises ValueError
        with self.assertRaises(ValueError):
            det.update({}, paired_modalities=[("bad", 1.0, -5.0, 1.0, 1.0)])
        with self.assertRaises(ValueError):
            det.update({}, paired_modalities=[("bad", float("nan"), 1.0, 1.0, 1.0)])

        # EventDetector spike does NOT poison baseline variance for subsequent step jump
        ed = EventDetector(cusum_thresh=2.8, drift=0.4, z_onset_thresh=2.5)
        for i in range(10):
            ed.update({"sig": 1.0 + (i % 2) * 0.01}, timestamp_ns=i * 10)
        self.assertTrue(ed.update({"sig": 100.0}, timestamp_ns=100))
        self.assertTrue(ed.update({"sig": 15.0}, timestamp_ns=110))

        # Oscillating regime shift ([100,110]*5 -> [200,210]*5) preserves baseline std and avoids perpetual false alerts
        det_osc = PerceptualAnomalyDetector(z_thresh=3.2, freeze_window=10)
        ed_osc = EventDetector(cusum_thresh=3.5, drift=0.5, z_onset_thresh=3.2)
        for i in range(10):
            v = 100.0 if i % 2 == 0 else 110.0
            det_osc.update({"osc": v}, timestamp_ns=i * 10)
            ed_osc.update({"osc": v}, timestamp_ns=i * 10)
        for i in range(10, 20):
            v = 200.0 if i % 2 == 0 else 210.0
            a_osc = det_osc.update({"osc": v}, timestamp_ns=i * 10)
            e_osc = ed_osc.update({"osc": v}, timestamp_ns=i * 10)
        self.assertFalse(any(a["kind"] == "ood_spike" for a in a_osc))
        self.assertEqual(e_osc, [])

        # EventDetector.export_state deep-copies shift_buf (snapshot isolation)
        ed_snap = EventDetector()
        for i in range(6):
            ed_snap.update({"x": 1.0}, timestamp_ns=i)
        ed_snap.update({"x": 20.0}, timestamp_ns=6)
        exported = ed_snap.export_state()
        ed_snap.update({"x": 20.0}, timestamp_ns=7)
        self.assertEqual(len(exported["x"]["shift_buf"]), 1)

    def test_attention_anomaly_wiring_and_touch_none_suppression(self):
        cx = PerceptualCortex(bandwidth_budget=1)
        rgb = _make_rgb_with_blobs(12, 12, blobs=[(4, 4, 4, 4, (200, 40, 40))])
        # Empty touch_frames must NOT produce phantom touch_surface percept
        empty_res = cx.process_step(timestamp_ns=0, rgb_frame=(12, 12, rgb), lidar_ranges=[1.0] * 8, touch_frames=[])
        self.assertFalse(any(p.modality == "touch" for p in empty_res["attention"]["attended"]))
        for t in range(1, 7):
            cx.process_step(timestamp_ns=t * 10_000_000, lidar_ranges=[1.0 + (t % 2) * 0.001] * 8, text="calm")
        # LiDAR spike boosts lidar percept past calm text even with budget=1
        spike_res = cx.process_step(timestamp_ns=70_000_000, lidar_ranges=[50.0] * 8, text="calm")
        self.assertEqual(spike_res["attention"]["attended"][0].modality, "lidar")

    def test_kernel_2pc_rollback_restart_continuity_and_stress_bench(self):
        touch_bytes = encode_linux_input_mt_events([
            {"ts_ns": 0, "contacts": [{"slot": 0, "id": 1, "x": 100, "y": 100}]},
            {"ts_ns": 20_000_000, "contacts": [{"slot": 0, "id": 1, "x": 160, "y": 100}]},
            {"ts_ns": 40_000_000, "contacts": [{"slot": 0, "id": -1}]},
        ])
        with tempfile.TemporaryDirectory() as td:
            d_root, s_root = Path(td) / "data", Path(td) / "sbx"
            with RuntimeKernel(d_root, s_root, seed=7) as k1:
                st = k1.load_or_init_state()
                k1.store.upsert_belief({
                    "id": "b-s1", "proposition": "Sector alpha is safe",
                    "source_id": "s", "post_alpha": 2.0, "post_beta": 1.0, "status": "verified",
                })
                rgb = _make_rgb_with_blobs(24, 24, blobs=[(8, 8, 4, 4, (240, 40, 40))])
                tone = synthesize_tone(660.0, 0.07, 16000, 0.5)
                # Aborted perceive_multimodal with text + invalid rgb_frame must leave BOTH SQLite beliefs and self.cortex rolled back!
                with self.assertRaises(ValueError):
                    k1.perceive_multimodal(st, timestamp_ns=5_000_000, rgb_frame=(4, 4, b"bad"), text="Sector alpha is unsafe")
                self.assertEqual(k1.store.get_belief("b-s1")["status"], "verified")
                self.assertEqual(k1.cortex._step_count, 0)

                for step_i in range(2):
                    st, sc = k1.perceive_multimodal(
                        st, timestamp_ns=(step_i + 1) * 30_000_000, dt_s=0.1,
                        rgb_frame=(24, 24, rgb), audio_pcm=tone,
                        lidar_ranges=[0.8] * 16, text="Sector alpha is unsafe",
                        named_measurements=[{"modality": "v", "value": 2.0, "variance": 0.1}, {"modality": "l", "value": 2.1, "variance": 0.1}],
                        goal_keywords=["alpha"],
                    )
                self.assertGreaterEqual(len(sc["tracked_objects"]), 1)
                self.assertEqual(k1.store.get_belief("b-s1")["status"], "retracted")
                self.assertEqual(st.self_model["perception_summary"]["step"], 2)

            # Cold kernel restart restores PerceptualCortex step count and Kalman tracks!
            with RuntimeKernel(d_root, s_root, seed=7) as k2:
                st2 = k2.load_or_init_state()
                self.assertEqual(k2.cortex._step_count, 2)
                self.assertGreaterEqual(len(k2.cortex.tracker.active_objects()), 1)
                # 1e305 measurement disagreement remains finite JSON inside State.self_model
                st2, sc_ext = k2.perceive_multimodal(
                    st2, timestamp_ns=90_000_000, dt_s=0.1,
                    named_measurements=[{"modality": "a", "value": 1e305, "variance": 1.0}, {"modality": "b", "value": 0.0, "variance": 1.0}],
                )
                self.assertTrue(math.isfinite(sc_ext["fused"]["variance"]))
                self.assertGreater(sc_ext["fused"]["precision"], 0.0)

        # Stress + Distribution Shift + Reproducibility + Latency Benchmark (120 steps)
        def _run_sequence():
            cx = PerceptualCortex(bandwidth_budget=6)
            t0 = time.perf_counter()
            out_digests = []
            for step in range(120):
                bg = (15, 15, 15) if step < 60 else (80, 85, 90)
                bx = 2 + (step % 14)
                blobs = [] if (40 <= step <= 42) else [(bx, 10, 4, 4, (245, 20, 20))]
                rgb = _make_rgb_with_blobs(24, 24, bg=bg, blobs=blobs)
                audio = synthesize_tone(440.0 if step < 60 else 880.0, 0.04, 16000, 0.4)
                res = cx.process_step(
                    timestamp_ns=step * 50_000_000,
                    dt_s=0.05,
                    rgb_frame=(24, 24, rgb),
                    audio_pcm=audio,
                    lidar_ranges=[0.5] * 8,
                    touch_frames=touch_bytes if step == 10 else None,
                    text="red block near center" if step % 15 == 0 else None,
                    goal_keywords=["red"],
                )
                out_digests.append((res["step"], len(res["tracked_objects"]), res["scene_graph"]["occluded_count"]))
            return out_digests, time.perf_counter() - t0

        d1, t_el = _run_sequence()
        d2, _ = _run_sequence()
        self.assertEqual(d1, d2)
        self.assertLess(t_el / 120.0, 0.060)

    def test_gradient_illumination_noise_precision_harmonic_pitch_and_copular_language(self):
        # 1. Gradient lighting background + cyan target isolated via center-surround saliency
        w, h = 32, 32
        grad = bytearray(w * h * 3)
        for y in range(h):
            for x in range(w):
                base = int(20 + (200 * x) / (w - 1))
                p = (y * w + x) * 3
                grad[p], grad[p + 1], grad[p + 2] = base, base, base
        for y in range(13, 18):
            for x in range(13, 18):
                p = (y * w + x) * 3
                grad[p], grad[p + 1], grad[p + 2] = 20, 240, 240
        vc = VisionCortex(min_blob_pixels=4, color_distance_thresh=55.0)
        rg = vc.process_rgb(w, h, bytes(grad), timestamp_ns=0)
        self.assertEqual(len(rg["objects"]), 1)
        self.assertEqual(rg["objects"][0]["color"], "cyan")

        # 2. Additive Gaussian/uniform pixel noise reduces VisionCortex precision
        clean = _make_rgb_with_blobs(24, 24, bg=(25, 25, 25), blobs=[(8, 8, 5, 5, (235, 35, 35))])
        rng = Rng(99)
        noisy_buf = bytearray(clean)
        for i in range(len(noisy_buf)):
            noisy_buf[i] = max(0, min(255, noisy_buf[i] + int(rng.float(-30.0, 31.0))))
        r_clean = vc.process_rgb(24, 24, clean)
        r_noisy = vc.process_rgb(24, 24, bytes(noisy_buf))
        self.assertLess(r_noisy["precision"], r_clean["precision"])

        # Uniform background + >25% solid object (18x18 on 32x32) keeps exact area 324 (not misclassified as gradient)
        big_solid = _make_rgb_with_blobs(32, 32, bg=(20, 20, 20), blobs=[(7, 7, 18, 18, (230, 30, 30))])
        r_big = vc.process_rgb(32, 32, big_solid)
        self.assertEqual(len(r_big["objects"]), 1)
        self.assertEqual(r_big["objects"][0]["area"], 324)

        # 3. AuditoryCortex recovers fundamental 440Hz chord, 1600Hz high pitch, AND 150Hz @ 48kHz
        sr = 16000
        complex_sig = [
            0.55 * math.sin(2.0 * math.pi * 440.0 * i / sr)
            + 0.35 * math.sin(2.0 * math.pi * 880.0 * i / sr)
            + 0.15 * math.sin(2.0 * math.pi * 1320.0 * i / sr)
            for i in range(960)
        ]
        ra = AuditoryCortex(sample_rate=sr).process_pcm(complex_sig, timestamp_ns=0)
        self.assertLess(abs(ra["dominant_hz"] - 440.0), 10.0)
        self.assertGreater(ra["harmonicity"], 0.70)

        hi_1600 = [0.6 * math.sin(2.0 * math.pi * 1600.0 * i / 16000.0) for i in range(960)]
        r_hi = AuditoryCortex(sample_rate=16000).process_pcm(hi_1600, timestamp_ns=0)
        self.assertLess(abs(r_hi["dominant_hz"] - 1600.0), 10.0)

        for f_tgt, sr_test, n_samp in ((100.0, 16000, 1024), (150.0, 48000, 1536), (220.0, 16000, 1024), (100.0, 48000, 2048)):
            sig_t = [0.6 * math.sin(2.0 * math.pi * f_tgt * i / sr_test) for i in range(n_samp)]
            r_t = AuditoryCortex(sample_rate=sr_test).process_pcm(sig_t, timestamp_ns=0)
            self.assertLess(abs(r_t["dominant_hz"] - f_tgt), 3.0)

        # 4. LanguageCortex copular spatial relation, conjunction modifier flush, & double/negated certainty
        lc = LanguageCortex()
        rl = lc.process_text("The red cube is clearly near the blue box; not unlikely; the cube is red and near the box")
        self.assertEqual(len(rl["clauses"]), 3)
        c0 = rl["clauses"][0]
        self.assertEqual(c0["predicate"], "near")
        self.assertEqual(c0["agent"], "cube")
        self.assertEqual(c0["patient"], "box")
        self.assertEqual(c0["attributes"], {"cube": ["red"], "box": ["blue"]})
        self.assertAlmostEqual(c0["certainty"], 0.92, places=2)
        c1 = rl["clauses"][1]
        self.assertFalse(c1["negated"])
        self.assertAlmostEqual(c1["certainty"], 0.75, places=2)
        self.assertEqual(rl["clauses"][2]["attributes"], {"cube": ["red"]})

    def test_multivariate_fusion_temporal_intervals_and_pixel_bbox_permanence(self):
        # 1. Multivariate 2D fusion rejects tight 2D outlier & handles bimodal split
        fus = BayesianPerceptionFusion()
        f2d = fus.fuse_nd([
            {"modality": "cam", "value": [10.0, 20.0], "cov": [[0.04, 0.01], [0.01, 0.04]]},
            {"modality": "lidar", "value": [10.1, 20.05], "variance": [0.04, 0.04]},
            {"modality": "spoofer", "value": [50.0, -30.0], "variance": 0.001},
        ])
        self.assertEqual(f2d["outliers"], ["spoofer"])
        self.assertAlmostEqual(f2d["value"][0], 10.05, delta=0.1)
        self.assertAlmostEqual(f2d["value"][1], 20.025, delta=0.1)

        f2d_split = fus.fuse_nd([
            {"modality": "a", "value": [0.0, 0.0], "variance": 0.1},
            {"modality": "b", "value": [100.0, 100.0], "variance": 0.1},
        ])
        self.assertTrue(f2d_split["disagreement"])

        # Adversarial extreme floats + tiny/huge SPD covs + bool/invalid chi2_gate validation in fuse_nd
        f2d_ext = fus.fuse_nd([
            {"modality": "a", "value": [1e305, 0.0], "variance": 1.0},
            {"modality": "b", "value": [0.0, 0.0], "variance": 1.0},
        ])
        self.assertTrue(f2d_ext["disagreement"] and all(math.isfinite(x) for x in f2d_ext["value"]))
        self.assertTrue(all(math.isfinite(f2d_ext["cov"][i][j]) for i in range(2) for j in range(2)))
        f2d_tiny = fus.fuse_nd([
            {"modality": "t1", "value": [1.0, 2.0], "cov": [[1e-20, 0.0], [0.0, 1e-20]]},
            {"modality": "t2", "value": [1.0, 2.0], "cov": [[1e-20, 0.0], [0.0, 1e-20]]},
        ])
        self.assertAlmostEqual(f2d_tiny["value"][0], 1.0, places=6)
        f2d_huge = fus.fuse_nd([
            {"modality": "h1", "value": [1.0, 2.0], "variance": 1e19},
            {"modality": "h2", "value": [1.0, 2.0], "variance": 1e19},
        ])
        self.assertAlmostEqual(f2d_huge["cov"][0][0], 5e18, delta=1e14)
        with self.assertRaises(ValueError):
            fus.fuse_nd([{"modality": "x", "value": [0.0, 0.0], "variance": 1.0}], chi2_gate=-1.0)
        with self.assertRaises(ValueError):
            fus.fuse_nd([{"modality": "x", "value": [0.0, 0.0], "cov": [[True, 0.0], [0.0, 1.0]]}])

        # 2. TemporalPerceptor intervals, next-event prediction, and cross-modal sync
        tp = TemporalPerceptor(simultaneous_ns=20_000_000)
        for k in range(5):
            t_ev = k * 100_000_000
            tp.record_interval("beep", t_ev, t_ev + 30_000_000, channel="audio")
            tp.record("flash", t_ev + 5_000_000, channel="vision")
        summ = tp.summary(channel="audio")
        self.assertEqual(summ["duration_count"], 5)
        self.assertAlmostEqual(summ["mean_duration_ns"], 30_000_000.0, places=1)
        pred = tp.predict_next_ns(channel="audio")
        self.assertAlmostEqual(pred["expected_ns"], 500_000_000.0, places=1)
        self.assertGreater(pred["confidence"], 0.8)
        self.assertAlmostEqual(tp.cross_modal_sync("audio", "vision"), 1.0, places=3)

        # 3. Pixel-coordinate ObjectPermanenceTracker propagates occluded bbox accurately (not 24x inflated)
        tr = ObjectPermanenceTracker(process_noise=2000.0, meas_noise=1.0, max_missed=6)
        for i in range(4):
            cx_px = 100.0 + 10.0 * i
            tr.step([{"x": cx_px, "y": 50.0, "bbox": (int(cx_px - 2), 48, int(cx_px + 2), 52)}], dt_s=0.1, timestamp_ns=i * 100)
        occ = tr.step([], dt_s=0.1, timestamp_ns=400)[0]
        bx0, _, bx1, _ = occ["meta"]["bbox"]
        self.assertLess(abs(0.5 * (bx0 + bx1) - 140.0), 4.0)
        self.assertGreater(occ["vx_std"], 0.0)

    def test_cross_modal_contradiction_ring_embodiment_occlusion_and_soak(self):
        # 1. Cross-modal Vision vs Language spatial contradiction feeds PerceptualCortex anomalies
        cx = PerceptualCortex(bandwidth_budget=6)
        cx.scene_builder = SceneGraphBuilder(near_dist=0.35)
        blobs_far = _make_rgb_with_blobs(32, 24, blobs=[(2, 10, 4, 4, (240, 30, 30)), (26, 10, 4, 4, (30, 60, 240))])
        step_cm = cx.process_step(timestamp_ns=10, rgb_frame=(32, 24, blobs_far), text="red cube is near blue box", goal_keywords=["language"])
        self.assertTrue(any(a["kind"] == "cross_modal_contradiction" for a in step_cm["anomalies"]))

        # 2. EmbodimentEnv + CameraSensor -> MediaStreamRing -> PerceptualCortex Occlusion Ablation
        env = EmbodimentEnv(step_limit=20)
        obs0, _ = env.reset(seed=2)
        ring = MediaStreamRing(max_frames=8)
        cx_full = PerceptualCortex()
        w, h, rgb0 = env._render_rgb()
        cam = CameraSensor(frame_id="emb_cam")
        tch = TouchSensor(frame_id="emb_touch")
        ring.push(cam.ingest_rgb(w, h, rgb0))
        ring.push(tch.read_tactile_array([0.8, 0.9]))
        res0 = cx_full.process_sensor_ring(ring, dt_s=0.1, text="red block")
        self.assertGreaterEqual(len(res0["tracked_objects"]), 2)
        self.assertIsNotNone(res0["modalities"]["touch"])

        # Track red moving object across 4 visible frames then 3 blackout occluded frames vs stateless ablation
        cx_occ = PerceptualCortex()
        rng = Rng(123)

        def _gauss(r, mu, sig):
            u1 = max(1e-9, r.float(1e-9, 1.0))
            u2 = r.float(0.0, 1.0)
            return mu + sig * math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

        covered_2sigma = 0
        trials = 15
        for tr_i in range(trials):
            t_kal = ObjectPermanenceTracker(process_noise=0.05, meas_noise=0.05, max_missed=6)
            for s in range(8):
                true_x = 0.2 + 0.05 * s
                if s < 5:
                    t_kal.step([{"x": _gauss(rng, true_x, 0.03), "y": _gauss(rng, 0.5, 0.03)}], dt_s=0.1, timestamp_ns=s * 10)
                else:
                    est = t_kal.step([], dt_s=0.1, timestamp_ns=s * 10)[0]
            err = math.hypot(est["x"] - true_x, est["y"] - 0.5)
            if err <= 2.5 * est["pos_std"]:
                covered_2sigma += 1
        self.assertGreaterEqual(covered_2sigma, 11)

        # Blackout ablation comparison
        cx_ablate_full = PerceptualCortex()
        for f_i in range(8):
            if f_i < 5:
                fr = _make_rgb_with_blobs(24, 24, blobs=[(4 + f_i * 2, 10, 4, 4, (240, 30, 30))])
                raw_dets = cx_ablate_full.process_step(timestamp_ns=f_i * 10, dt_s=0.1, rgb_frame=(24, 24, fr))
            else:
                # Camera blackout: raw VisionCortex sees 0 blobs, Kalman permanence holds occluded track!
                raw_dets = cx_ablate_full.process_step(timestamp_ns=f_i * 10, dt_s=0.1, rgb_frame=None)
        self.assertEqual(len(raw_dets["tracked_objects"]), 1)
        self.assertTrue(raw_dets["tracked_objects"][0]["occluded"])
        self.assertGreater(raw_dets["tracked_objects"][0]["x"], 0.45)

        # 3. 1,000-step long-duration bounded-memory soak
        cx_soak = PerceptualCortex(bandwidth_budget=4)
        for s in range(1000):
            bx = 2 + (s % 14)
            fr = _make_rgb_with_blobs(20, 20, blobs=[(bx, 8, 4, 4, (235, 40, 40))])
            out = cx_soak.process_step(timestamp_ns=s * 1000, dt_s=0.05, rgb_frame=(20, 20, fr), lidar_ranges=[0.9] * 8)
        self.assertEqual(out["step"], 1000)
        self.assertLessEqual(len(cx_soak.tracker._tracks), 3)
        self.assertLessEqual(len(cx_soak.temporal._events), 256)


if __name__ == "__main__":
    unittest.main()
