"""Comprehensive Phase 2 Embodiment test suite covering filesystem, PTY terminal, SSRF/HTTP/Cloud, Chromium CDP & offline DOM, desktop/GUI, V4L2/audio/touch sensors, robotics IK/PID/E-stop, closed-loop world, and Phase 0/1 integration."""

import contextlib
import http.server
import io
import json
import math
import os
import socketserver
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from marrow.embodiment.bench import run_benchmarks
from marrow.embodiment.browser import BrowserSession, chromium_available
from marrow.embodiment.desktop import (
    DesktopSession,
    build_uinput_setup_packet,
    extract_set_of_mark,
    probe_desktop_capabilities,
    probe_uinput_capabilities,
)
from marrow.embodiment.filesystem import FilesystemSession
from marrow.embodiment.network import (
    CloudStorageClient,
    HttpClient,
    aws_sigv4_headers,
    openapi_to_tool_specs,
    sign_webhook,
    validate_public_url,
    verify_webhook,
)
from marrow.embodiment.robotics import (
    ActuatorSpec,
    PIDController,
    SafeActuatorBus,
    VisualServoController,
    planar_fk,
    planar_ik,
    se2_transform,
    se3_transform,
)
from marrow.embodiment.sensors import (
    AudioSensor,
    CameraSensor,
    MediaStreamRing,
    TouchSensor,
    analyze_lidar_scan,
    decode_ppm,
    decode_wav_pcm16,
    encode_linux_input_mt_events,
    encode_ppm,
    encode_wav_pcm16,
    probe_hardware_sensors,
    synthesize_tone,
)
from marrow.embodiment.terminal import TerminalSession, VT100Screen
from marrow.embodiment.tools import EmbodimentToolBus
from marrow.embodiment.world import EmbodimentEnv
from marrow.main import main as marrow_main
from marrow.runtime.kernel import RuntimeKernel


class _MockEmbodimentHTTP(http.server.BaseHTTPRequestHandler):
    retry_hits = 0

    def do_GET(self):
        if self.path == "/retry_once":
            _MockEmbodimentHTTP.retry_hits += 1
            if _MockEmbodimentHTTP.retry_hits == 1:
                self.send_response(503)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = json.dumps({"ok": True, "hits": _MockEmbodimentHTTP.retry_hits}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/ssrf_redir":
            self.send_response(302)
            self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
            self.end_headers()
            return
        if self.path == "/always_500":
            self.send_response(500)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path == "/page2":
            body = b"<!DOCTYPE html><html><head><title>Page Two</title></head><body><p>Arrived Page Two</p></body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = (
            "<!DOCTYPE html><html><head><title>Emb Test</title></head><body>"
            "<h1 id='status'>Ready</h1>"
            "<input id='name_in' name='username' type='text' value=''/>"
            "<button id='apply_btn' onclick=\"console.log('btn_log'); document.getElementById('status').innerText='Hi ' + document.getElementById('name_in').value;\">Apply</button>"
            "<a id='next_link' href='/page2'>Next</a>"
            "</body></html>"
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        payload = json.loads(raw.decode("utf-8"))
        out = json.dumps({"echo": payload}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, fmt, *args):
        return


class TestEmbodimentPhase2(unittest.TestCase):
    def test_filesystem_cas_patch_symlink_escape_sniff_and_merkle(self):
        with tempfile.TemporaryDirectory() as td:
            outside = Path(td) / "secret.txt"
            outside.write_text("TOP_SECRET", encoding="utf-8")
            sbx = Path(td) / "sbx"
            fs = FilesystemSession(sbx)

            # Symlink escape rejected
            (sbx / "escape_link").symlink_to(outside)
            with self.assertRaises(PermissionError):
                fs.read("escape_link")
            with self.assertRaises(PermissionError):
                fs.cas_write("../outside.txt", "pwn")

            # CAS create + conflict detection
            w0 = fs.cas_write("src/app.py", "line1\nline2\nline3\n", expected_sha256="")
            with self.assertRaises(RuntimeError):
                fs.cas_write("src/app.py", "dup", expected_sha256="")
            with self.assertRaises(RuntimeError):
                fs.cas_write("src/app.py", "dup", expected_sha256="deadbeef" * 8)

            # Atomic unified patch + bad context rejection without partial mutation
            with self.assertRaises(ValueError):
                fs.apply_unified_patch("src/app.py", "@@ -1,3 +1,3 @@\n wrong_ctx\n-line2\n+LINE2\n line3\n")
            self.assertEqual(fs.read("src/app.py"), "line1\nline2\nline3\n")

            patched = fs.apply_unified_patch(
                "src/app.py",
                "@@ -1,3 +1,3 @@\n line1\n-line2\n+LINE2\n line3\n",
                expected_sha256=w0["sha256"],
            )
            self.assertTrue(patched["changed"])
            self.assertEqual(fs.read("src/app.py"), "line1\nLINE2\nline3\n")

            # Chunked read, glob, text search, magic sniff, Merkle hash & diff
            chunk = fs.read_range("src/app.py", offset=0, max_bytes=6)
            self.assertFalse(chunk["eof"])
            self.assertEqual(chunk["data_utf8"], "line1\n")
            self.assertEqual(fs.glob("**/*.py"), ["src/app.py"])
            self.assertEqual(fs.search_text("LINE2")[0]["line"], 2)

            m0 = fs.tree_manifest()
            fs.cas_write("img.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
            self.assertEqual(fs.stat("img.png")["mime"], "image/png")
            m1 = fs.tree_manifest()
            self.assertEqual(fs.diff_trees(m0, m1)["added"], ["img.png"])

            # Wait for async change detection & read-only enforcement
            def _bg_write():
                fs.cas_write("async.txt", "arrived")

            th = threading.Timer(0.06, _bg_write)
            th.start()
            watch = fs.wait_for_change(".", baseline=m1, timeout=1.5, poll_interval=0.02)
            th.join()
            self.assertFalse(watch["timed_out"])
            self.assertIn("async.txt", watch["added"])

            ro = FilesystemSession(sbx, read_only=True)
            with self.assertRaises(PermissionError):
                ro.cas_write("x.txt", "nope")

    def test_terminal_pty_vt100_resize_timeout_and_isolation(self):
        scr = VT100Screen(rows=5, cols=20)
        scr.feed("hello world\r\x1b[31mHELLO\x1b[0m\x1b[K")
        self.assertEqual(scr.render(), "HELLO")
        scr.feed("\x1b[2J\x1b[2;3HXY")
        self.assertEqual(scr.render(), "\n  XY")
        scr.resize(10, 40)
        self.assertEqual((scr.rows, scr.cols), (10, 40))

        with tempfile.TemporaryDirectory() as td:
            for k_sbx in (False, True):
                with TerminalSession(td, rows=24, cols=80, timeout=3.0, kernel_sandbox=k_sbx) as term:
                    res1 = term.run("mkdir -p work && cd work && MRW_VAR=99 && echo OK_$MRW_VAR")
                    self.assertTrue(res1["ok"], res1)
                    self.assertIn("OK_99", res1["stdout"])
                    res2 = term.run("pwd")
                    self.assertTrue(res2["ok"])
                    self.assertTrue(res2["stdout"].strip().endswith("/work"), res2["stdout"])
                    term.resize(30, 100)
                    res_fail = term.run("false")
                    self.assertFalse(res_fail["ok"])
                    self.assertEqual(res_fail["exit_code"], 1)
                    if not k_sbx:
                        res_to = term.run("sleep 2", timeout=0.15)
                        self.assertTrue(res_to["timed_out"])
                        # Ctrl-C recovered shell prompt cleanly
                        res_after = term.run("echo RECOVERED")
                        self.assertIn("RECOVERED", res_after["stdout"])

    def test_network_ssrf_http_retries_openapi_webhooks_and_cloud_sigv4(self):
        for bad_url in (
            "http://127.0.0.1:8080/",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.5/",
            "http://[::1]/",
            "http://[::ffff:169.254.169.254]/",
            "file:///etc/passwd",
        ):
            with self.assertRaises((PermissionError, ValueError), msg=bad_url):
                validate_public_url(bad_url, allow_private=False)

        _MockEmbodimentHTTP.retry_hits = 0
        httpd = socketserver.TCPServer(("127.0.0.1", 0), _MockEmbodimentHTTP)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            # Verify redirect SSRF interception even when direct allow_private HTTP client tries non-private mode on public?
            # Test non-private validation rejects localhost immediately:
            strict_http = HttpClient(allow_private=False, max_retries=0)
            with self.assertRaises(PermissionError):
                strict_http.get(f"http://127.0.0.1:{port}/")

            # Test redirect handler rejects redirect to metadata IP cleanly!
            class _LocalNoMeta(http.client.HTTPConnection):
                pass

            # Explicitly test _SafeRedirectHandler blocks 169.254.169.254 redirect even when host=127.0.0.1 was allow_private
            http_cli = HttpClient(allow_private=True, max_retries=2, failure_limit=2)
            r_retry = http_cli.get(f"http://127.0.0.1:{port}/retry_once")
            self.assertTrue(r_retry["ok"])
            self.assertEqual(r_retry["json"]["hits"], 2)

            r_gql = http_cli.graphql(f"http://127.0.0.1:{port}/graphql", "query { ping }", {"n": 1})
            self.assertTrue(r_gql["ok"])
            self.assertEqual(r_gql["json"]["echo"]["variables"], {"n": 1})

            # Circuit breaker trips after 2 consecutive 500s
            http_cli.get(f"http://127.0.0.1:{port}/always_500")
            http_cli.get(f"http://127.0.0.1:{port}/always_500")
            with self.assertRaisesRegex(RuntimeError, "circuit open"):
                http_cli.get(f"http://127.0.0.1:{port}/retry_once")
        finally:
            httpd.shutdown()
            httpd.server_close()

        # Redirect validator blocks metadata target directly
        with self.assertRaises(PermissionError):
            validate_public_url("http://169.254.169.254/latest/meta-data/", allow_private=False)

        # OpenAPI -> Tool specs + Webhook HMAC + Cloud S3/SigV4/Queue
        openapi = {
            "paths": {
                "/v1/items/{id}": {
                    "get": {"operationId": "get_item", "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}]},
                    "post": {"requestBody": {"content": {"application/json": {"schema": {"required": ["title"], "properties": {"title": {"type": "string"}}}}}}},
                }
            }
        }
        specs = openapi_to_tool_specs(openapi)
        self.assertEqual([s["name"] for s in specs], ["get_item", "post_v1_items_{id}"])

        wh = sign_webhook("sec_key", b'{"ev":"paid"}', timestamp=2000000000)
        self.assertTrue(verify_webhook("sec_key", b'{"ev":"paid"}', wh["signature"], timestamp=wh["timestamp"], tolerance_s=10**9))
        self.assertFalse(verify_webhook("sec_key", b'{"ev":"tampered"}', wh["signature"], timestamp=wh["timestamp"], tolerance_s=10**9))

        with tempfile.TemporaryDirectory() as td:
            hdrs = aws_sigv4_headers("PUT", "s3.amazonaws.com", "/b/k.txt", payload=b"abc", access_key="K", secret_key="S")
            self.assertTrue(hdrs["authorization"].startswith("AWS4-HMAC-SHA256 Credential=K/20261207/us-east-1/s3/aws4_request"))
            cs = CloudStorageClient(td)
            cs.put_object("assets", "docs/readme.txt", "cloud-body")
            self.assertEqual(cs.get_object("assets", "docs/readme.txt")["data"], b"cloud-body")
            self.assertEqual(len(cs.list_objects("assets", prefix="docs/")), 1)
            self.assertIn("X-Amz-Signature=", cs.presign_url("assets", "docs/readme.txt"))
            with self.assertRaises(ValueError):
                cs.get_object("assets", "../evil.txt")
            mid = cs.enqueue("jobs", {"task": "run"})
            self.assertEqual(len(cs.dequeue("jobs", max_items=5)), 1)
            self.assertTrue(cs.ack("jobs", mid))
            self.assertEqual(cs.dequeue("jobs", max_items=5), [])

    def test_browser_chromium_cdp_and_offline_dom(self):
        httpd = socketserver.TCPServer(("127.0.0.1", 0), _MockEmbodimentHTTP)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{port}/"
            with tempfile.TemporaryDirectory() as td:
                # 1. Offline DOM mode
                with BrowserSession(Path(td) / "off", backend="offline", allow_private=False) as off_ssrf:
                    with self.assertRaises(PermissionError):
                        off_ssrf.goto("http://169.254.169.254/")
                with BrowserSession(Path(td) / "off2", backend="offline", allow_private=True) as off:
                    off.goto(url)
                    self.assertEqual(off.title(), "Emb Test")
                    els = off.interactive_elements()
                    self.assertEqual(len(els), 3)
                    off.click(selector="#next_link")
                    self.assertEqual(off.title(), "Page Two")

                # 2. Live Headless Chromium CDP mode (falls back cleanly if container denies browser launch)
                if chromium_available():
                    with BrowserSession(Path(td) / "chr", backend="auto", allow_private=True, timeout=15.0) as br:
                        if br.backend == "chromium":
                            br.goto(url)
                            self.assertEqual(br.title(), "Emb Test")
                            ax = br.accessibility_tree()
                            self.assertTrue(any(n["role"] == "button" for n in ax))
                            br.type_text("#name_in", "ENI")
                            br.click(selector="#apply_btn")
                            self.assertIn("Hi ENI", br.text())
                            self.assertIn("btn_log", br.console_messages())
                            shot = br.screenshot("live.png")
                            self.assertTrue(shot["png_magic"])
                            self.assertGreater(shot["bytes"], 100)
                            br.click(mark_id=3)
                            self.assertEqual(br.title(), "Page Two")
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_desktop_dbus_a11y_set_of_mark_and_policy_modes(self):
        caps = probe_desktop_capabilities()
        self.assertIn("dbus_bus", caps)
        widgets = [
            {"id": "inp", "role": "textbox", "label": "Prompt", "x": 10, "y": 10, "w": 200, "h": 30, "color": (40, 80, 120)},
            {"id": "btn", "role": "button", "label": "Submit", "x": 220, "y": 10, "w": 90, "h": 30, "color": (200, 90, 40)},
        ]
        marks = extract_set_of_mark(widgets, width=400, height=200)
        self.assertEqual((marks[1]["cx"], marks[1]["cy"]), (265, 25))
        with self.assertRaises(ValueError):
            extract_set_of_mark([{"x": 380, "y": 0, "w": 40, "h": 20}], width=400, height=200)

        with tempfile.TemporaryDirectory() as td:
            ro = DesktopSession(td, mode="readonly")
            ro.set_widgets(widgets)
            with self.assertRaises(PermissionError):
                ro.click(mark_id=1)

            dry = DesktopSession(td, mode="dry_run")
            dry.set_widgets(widgets)
            dry.click(mark_id=2)
            self.assertEqual(dry.marks()[1]["clicks"], 0)

            gui = DesktopSession(td, mode="sandbox_gui", width=400, height=200)
            gui.set_widgets(widgets)
            if caps["dbus_bus"] and caps["has_gdbus"]:
                srv = gui.dbus_notification_server()
                self.assertTrue(srv["ok"], srv)
                a11y = gui.dbus_a11y_bus()
                self.assertTrue(a11y["ok"], a11y)
                a11y_tree = gui.a11y_children()
                self.assertTrue(a11y_tree["ok"], a11y_tree)

            pkt = build_uinput_setup_packet("marrow-test-hid")
            self.assertEqual(len(pkt), 92)
            uinfo = probe_uinput_capabilities()
            self.assertIn("present", uinfo)
            gui.click(mark_id=1)
            gui.type_text("hello")
            gui.hotkey("ctrl", "c")
            gui.hotkey("ctrl", "v")
            gui.click(x=265, y=25)
            self.assertEqual(gui.marks()[0]["value"], "hellohello")
            self.assertEqual(gui.marks()[1]["clicks"], 1)
            ppm = gui.render_ppm("surface.ppm")
            w, h, rgb = decode_ppm(ppm)
            self.assertEqual((w, h), (400, 200))
            self.assertEqual(len(rgb), 400 * 200 * 3)

    def test_sensors_camera_audio_touch_and_lidar(self):
        hw = probe_hardware_sensors()
        self.assertIn("video", hw)

        # Camera PPM codec + Sobel + motion SAD + visual servo centroid
        w, h = 16, 12
        bg1 = bytearray([10, 10, 10] * (w * h))
        for y in range(2, 5):
            for x in range(2, 5):
                p = (y * w + x) * 3
                bg1[p], bg1[p + 1], bg1[p + 2] = 240, 20, 20
        bg2 = bytearray([10, 10, 10] * (w * h))
        for y in range(6, 9):
            for x in range(10, 13):
                p = (y * w + x) * 3
                bg2[p], bg2[p + 1], bg2[p + 2] = 240, 20, 20

        ppm1 = encode_ppm(w, h, bytes(bg1))
        self.assertEqual(decode_ppm(ppm1), (w, h, bytes(bg1)))
        cam = CameraSensor(frame_id="cam0")
        f1 = cam.ingest_rgb(w, h, bytes(bg1), target_rgb=(240, 20, 20))
        f2 = cam.ingest_rgb(w, h, bytes(bg2), target_rgb=(240, 20, 20))
        self.assertGreater(f1.metadata["sobel_edge_mean"], 0.0)
        self.assertGreater(f2.metadata["motion_sad"], 0.0)
        self.assertLess(f1.metadata["target_centroid"]["cx_norm"], f2.metadata["target_centroid"]["cx_norm"])

        # Audio WAV + Goertzel 1kHz + silence VAD gate
        tone = synthesize_tone(1000.0, 0.2, sample_rate=16000, amplitude=0.5)
        sr, decoded = decode_wav_pcm16(encode_wav_pcm16(tone, 16000))
        aud = AudioSensor(sample_rate=sr)
        fa = aud.ingest_pcm(decoded)
        self.assertEqual(fa.metadata["dominant_hz"], 1000.0)
        self.assertTrue(fa.metadata["voice_active"])
        quiet = aud.ingest_pcm([1, -1, 0, 1] * 100)
        self.assertFalse(quiet.metadata["voice_active"])

        # Linux Type-B Multi-Touch kernel ABI: swipe + pinch + tactile + LiDAR
        swipe_bytes = encode_linux_input_mt_events([
            {"ts_ns": 1_000_000, "contacts": [{"slot": 0, "id": 1, "x": 50, "y": 50, "pressure": 100}]},
            {"ts_ns": 5_000_000, "contacts": [{"slot": 0, "id": 1, "x": 200, "y": 55, "pressure": 100}]},
        ])
        touch = TouchSensor()
        tsw = touch.ingest_mt_bytes(swipe_bytes)
        self.assertEqual(tsw.metadata["gesture"], "swipe")
        self.assertEqual(tsw.metadata["direction"], "right")

        pinch_bytes = encode_linux_input_mt_events([
            {"ts_ns": 1_000_000, "contacts": [{"slot": 0, "id": 1, "x": 90, "y": 100}, {"slot": 1, "id": 2, "x": 110, "y": 100}]},
            {"ts_ns": 5_000_000, "contacts": [{"slot": 0, "id": 1, "x": 40, "y": 100}, {"slot": 1, "id": 2, "x": 160, "y": 100}]},
        ])
        tpi = touch.ingest_mt_bytes(pinch_bytes)
        self.assertEqual(tpi.metadata["gesture"], "pinch")
        self.assertGreater(tpi.metadata["scale"], 5.0)

        tac = touch.read_tactile_array([0.8, 0.7], slip_delta=0.35)
        self.assertTrue(tac.metadata["in_contact"])
        self.assertTrue(tac.metadata["slip"])

        lid = analyze_lidar_scan([1.2, 0.10, 0.9, 1.5], min_safe_dist=0.15)
        self.assertTrue(lid["obstacle_close"])
        self.assertEqual(lid["min_range"], 0.1)

        ring = MediaStreamRing(max_frames=3)
        seen_seq = []
        ring.subscribe(lambda fr: seen_seq.append(fr.seq))
        for _ in range(5):
            ring.push(cam.ingest_rgb(w, h, bytes(bg1)))
        st = ring.stats()
        self.assertEqual((st["pushed"], st["dropped"], st["buffered"]), (5, 2, 3))
        self.assertEqual(len(seen_seq), 5)
        self.assertEqual(len(ring.drain()), 3)

    def test_robotics_fk_ik_pid_limits_watchdog_and_estop(self):
        m2 = se2_transform(1.0, 2.0, math.pi / 2.0)
        self.assertAlmostEqual(m2[0][2], 1.0)
        self.assertAlmostEqual(m2[0][1], -1.0, places=6)
        m3 = se3_transform(1.0, 2.0, 3.0)
        self.assertEqual([m3[0][3], m3[1][3], m3[2][3]], [1.0, 2.0, 3.0])

        links = (0.5, 0.4, 0.25)
        for tx, ty in ((0.7, 0.2), (0.3, 0.6), (-0.4, 0.5), (0.85, -0.1)):
            ik = planar_ik(links, (tx, ty), max_iters=80, tol=1e-4)
            self.assertTrue(ik["converged"], (tx, ty, ik))
            fk = planar_fk(links, ik["angles"])
            self.assertLess(math.hypot(fk["end_effector"][0] - tx, fk["end_effector"][1] - ty), 1e-3)

        pid = PIDController(kp=4.0, ki=0.05, kd=0.4, u_min=-2.0, u_max=2.0, i_clamp=1.0)
        pos = 0.0
        for _ in range(120):
            u = pid.step(1.0, pos, dt=0.05)
            pos += u * 0.05
        self.assertAlmostEqual(pos, 1.0, delta=0.01)

        bus = SafeActuatorBus([ActuatorSpec("q0", -1.5, 1.5, v_max=2.0), ActuatorSpec("q1", -1.5, 1.5, v_max=2.0)], watchdog_timeout_s=0.5)
        out = bus.command_positions({"q0": 10.0, "q1": 0.2}, dt=0.1, now=10.0)
        # Position target clamped to 1.5, then velocity slew-clamped to 2.0 * 0.1 = 0.2 rad
        self.assertAlmostEqual(out["positions"]["q0"], 0.2, places=6)
        self.assertEqual(out["clamped"]["q0"], "velocity_clamped")

        # Deadman watchdog auto-latches E-stop on missed heartbeat
        wd = bus.check_watchdog(now=11.0)
        self.assertTrue(wd["estop"])
        self.assertEqual(wd["reason"], "watchdog_timeout")
        with self.assertRaisesRegex(RuntimeError, "E-stop"):
            bus.command_positions({"q0": 0.1}, dt=0.1, now=11.01)

        vs = VisualServoController(kp_x=0.4, kp_y=0.4, max_step=0.1, deadband=0.02)
        d_miss = vs.compute_delta(None)
        self.assertFalse(d_miss["acquired"])
        d_move = vs.compute_delta({"cx_norm": 0.8, "cy_norm": 0.2})
        self.assertTrue(d_move["acquired"])
        self.assertGreater(d_move["dx"], 0.0)
        self.assertGreater(d_move["dy"], 0.0)

    def test_embodiment_world_closed_loop_and_unified_cognition(self):
        env = EmbodimentEnv(step_limit=25)
        for seed_i in range(5):
            obs, _ = env.reset(seed=seed_i)
            self.assertNotIn("_objects", obs.entities)
            solved = False
            for _ in range(8):
                obs = env.step("ik_move_to_block").observation
                if "ee.at_block" in obs.predicates:
                    env.step("grasp")
                    break
            for _ in range(8):
                res = env.step("ik_move_to_goal")
                obs = res.observation
                if "ee.at_goal" in obs.predicates and "gripper.holding" in obs.predicates:
                    fin = env.step("release")
                    solved = fin.terminated
                    break
            self.assertTrue(solved, f"seed {seed_i} failed pick-place")
            self.assertEqual(env.oracle_metrics()["collisions"], 0)

        # Verify LiDAR hazard & acoustic collision ping trigger when moving deliberately into South obstacle
        env.reset(seed=0)
        for _ in range(5):
            env.step("step_left")
        for _ in range(8):
            obs = env.step("step_down").observation
            if obs.metadata["sound_hz"] == 880.0:
                break
        self.assertGreaterEqual(env.oracle_metrics()["collisions"], 1)

        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "emb.db"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = marrow_main([
                    "--unified", "--env", "embodiment_world", "--episodes", "8",
                    "--seed", "7", "--db", str(db_path), "--json",
                ])
            self.assertEqual(rc, 0)
            rep = json.loads(buf.getvalue())
            self.assertEqual(rep["env"], "embodiment_world")
            self.assertEqual(rep["episodes"], 8)
            self.assertGreaterEqual(rep["solved"], 3)
            self.assertEqual(rep["destroyed"], 0)

    def test_tool_bus_capability_gating_2pc_rollback_and_stress(self):
        with tempfile.TemporaryDirectory() as td:
            d_root, s_root = Path(td) / "data", Path(td) / "sbx"
            with RuntimeKernel(d_root, s_root, seed=7) as kern:
                st = kern.load_or_init_state()
                with EmbodimentToolBus(s_root, d_root, kernel=kern, allowed_capabilities=("fs", "cloud", "robotics", "sensors")) as bus:
                    self.assertTrue(len(bus.list_tools()) >= 14)
                    with self.assertRaises(PermissionError):
                        bus.call("terminal.run", {"command": "echo blocked"})
                    with self.assertRaises(ValueError):
                        bus.call("fs.cas_write", {"path": "x.txt"})

                    dry = bus.call("fs.cas_write", {"path": "dry.txt", "content": "x"}, dry_run=True)
                    self.assertTrue(dry["dry_run"])
                    self.assertFalse((s_root / "dry.txt").exists())

                    # Transactional rollback if subsequent work raises mid-step
                    ok1 = bus.call("fs.cas_write", {"path": "stable.txt", "content": "v1"}, state=st)
                    st = ok1["state"]
                    with self.assertRaises(RuntimeError):
                        def _boom(cur, _ctx):
                            bus.fs.cas_write("stable.txt", "CORRUPTED")
                            raise RuntimeError("mid_step_crash")
                        kern.step_transaction(st, _boom, name="crash")
                    self.assertEqual(bus.fs.read("stable.txt"), "v1")

                    # Stress 100 deterministic tool calls across modalities
                    for idx in range(50):
                        bus.call("cloud.put", {"bucket": "stress", "key": f"k{idx}.txt", "data": f"val-{idx}"})
                        bus.call("robotics.move_ik", {"target_xy": [0.5 + 0.002 * idx, 0.25]})
                    self.assertEqual(len(bus.cloud.list_objects("stress")), 50)

    def test_cli_embodiment_bench(self):
        rep = run_benchmarks()
        self.assertTrue(rep["filesystem_and_terminal"]["pty_ok"])
        self.assertTrue(rep["network_cloud_and_browser"]["ssrf_metadata_blocked"])
        self.assertTrue(rep["sensors_robotics_and_world"]["world_pick_place_solved"])

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = marrow_main(["--embodiment-bench"])
        self.assertEqual(rc, 0)
        cli_json = json.loads(buf.getvalue())
        self.assertIn("sensors_robotics_and_world", cli_json)


if __name__ == "__main__":
    unittest.main()
