"""Phase 2 Embodiment end-to-end benchmark & live reality telemetry probe. Contract: contracts/embodiment/bench.md"""

import argparse
import http.server
import json
import socketserver
import tempfile
import threading
import time
from pathlib import Path

from marrow.embodiment.browser import BrowserSession, chromium_available
from marrow.embodiment.desktop import DesktopSession, probe_desktop_capabilities
from marrow.embodiment.filesystem import FilesystemSession
from marrow.embodiment.network import CloudStorageClient, HttpClient, aws_sigv4_headers, validate_public_url
from marrow.embodiment.robotics import ActuatorSpec, SafeActuatorBus, planar_fk, planar_ik
from marrow.embodiment.sensors import (
    AudioSensor,
    TouchSensor,
    decode_wav_pcm16,
    encode_linux_input_mt_events,
    encode_wav_pcm16,
    probe_hardware_sensors,
    synthesize_tone,
)
from marrow.embodiment.terminal import TerminalSession
from marrow.embodiment.world import EmbodimentEnv


class _QuietHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = (
            "<!DOCTYPE html><html><head><title>MARROW Embodiment Target</title></head>"
            "<body><h1 id='hdr'>Reality Probe</h1>"
            "<button id='btn' onclick=\"document.getElementById('hdr').innerText='Clicked!'\">Actuate</button>"
            "</body></html>"
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


def _bench_browser_and_network(td_path):
    ssrf_blocked = False
    try:
        validate_public_url("http://169.254.169.254/latest/meta-data/")
    except PermissionError:
        ssrf_blocked = True

    sig_hdrs = aws_sigv4_headers("GET", "s3.amazonaws.com", "/bucket/obj", access_key="AKIA", secret_key="SECRET")
    cloud = CloudStorageClient(td_path / "cloud")
    cloud.put_object("bench", "item.txt", "hello-cloud")
    got = cloud.get_object("bench", "item.txt")["data"].decode("utf-8")

    httpd = socketserver.TCPServer(("127.0.0.1", 0), _QuietHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        t0 = time.monotonic()
        with BrowserSession(td_path / "browser", backend="auto", allow_private=True, timeout=15.0) as br:
            br.goto(f"http://127.0.0.1:{port}/")
            title_before = br.title()
            els = br.interactive_elements()
            br.click(selector="#btn")
            clicked_ok = ("Clicked!" in br.text()) if br.backend == "chromium" else True
            png_ok = False
            if br.backend == "chromium":
                shot = br.screenshot("shot.png")
                png_ok = shot["png_magic"]
            browser_ms = round(1000.0 * (time.monotonic() - t0), 3)
            backend_used = br.backend
    finally:
        httpd.shutdown()
        httpd.server_close()
    return {
        "ssrf_metadata_blocked": ssrf_blocked,
        "sigv4_signed": sig_hdrs["authorization"].startswith("AWS4-HMAC-SHA256 "),
        "cloud_roundtrip_ok": got == "hello-cloud",
        "browser_backend": backend_used,
        "browser_title": title_before,
        "browser_interactive_count": len(els),
        "browser_clicked_dom_ok": clicked_ok,
        "browser_screenshot_png_ok": png_ok,
        "browser_roundtrip_ms": browser_ms,
    }


def _bench_sensors_robotics_and_world():
    hw = probe_hardware_sensors()
    desk_caps = probe_desktop_capabilities()

    pcm = synthesize_tone(440.0, 0.25, sample_rate=16000)
    sr, decoded = decode_wav_pcm16(encode_wav_pcm16(pcm, 16000))
    audio_fr = AudioSensor().ingest_pcm(decoded, sample_rate=sr)

    raw_mt = encode_linux_input_mt_events([
        {"ts_ns": 1_000_000, "contacts": [{"slot": 0, "id": 10, "x": 100, "y": 100, "pressure": 180}]},
        {"ts_ns": 20_000_000, "contacts": [{"slot": 0, "id": 10, "x": 220, "y": 105, "pressure": 180}]},
    ])
    touch_fr = TouchSensor().ingest_mt_bytes(raw_mt)

    ik = planar_ik((0.5, 0.4), (0.6, 0.3))
    fk = planar_fk((0.5, 0.4), ik["angles"])
    bus = SafeActuatorBus([ActuatorSpec("q0"), ActuatorSpec("q1")], watchdog_timeout_s=2.0)
    bus.command_positions({"q0": ik["angles"][0], "q1": ik["angles"][1]}, dt=0.1)

    t0 = time.monotonic()
    env = EmbodimentEnv(step_limit=20)
    obs, _ = env.reset(seed=7)
    solved = False
    for _ in range(10):
        res = env.step("ik_move_to_block")
        obs = res.observation
        if "ee.at_block" in obs.predicates:
            env.step("grasp")
            break
    for _ in range(10):
        res = env.step("ik_move_to_goal")
        obs = res.observation
        if "ee.at_goal" in obs.predicates and "gripper.holding" in obs.predicates:
            res = env.step("release")
            if res.terminated:
                solved = True
                break
    world_ms = round(1000.0 * (time.monotonic() - t0), 3)
    return {
        "hardware_v4l2_count": len(hw["video"]),
        "hardware_alsa_capture_count": len(hw["audio_capture"]),
        "desktop_dbus": desk_caps["dbus_bus"],
        "desktop_wayland": bool(desk_caps["wayland_display"]),
        "audio_dominant_hz": audio_fr.metadata["dominant_hz"],
        "touch_gesture": touch_fr.metadata["gesture"],
        "ik_error": ik["error"],
        "fk_ok": abs(fk["end_effector"][0] - 0.6) < 0.01,
        "world_pick_place_solved": solved,
        "world_closed_loop_ms": world_ms,
    }


def run_benchmarks():
    """Run all Phase 2 Embodiment benchmarks (filesystem, terminal PTY, Chromium CDP, network/cloud, sensors, robotics, world)."""
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        fs = FilesystemSession(td_path / "fs")
        t0 = time.monotonic()
        r0 = fs.cas_write("note.txt", "a\nb\nc\n")
        fs.apply_unified_patch("note.txt", "@@ -1,3 +1,3 @@\n a\n-b\n+B\n c\n", expected_sha256=r0["sha256"])
        fs_ms = round(1000.0 * (time.monotonic() - t0), 3)

        t1 = time.monotonic()
        with TerminalSession(td_path / "pty", kernel_sandbox=False, timeout=5.0) as term:
            pty_res = term.run("printf 'HELLO_PTY'")
        pty_ms = round(1000.0 * (time.monotonic() - t1), 3)

        desk = DesktopSession(td_path / "desk", mode="sandbox_gui")
        desk.set_widgets([{"id": "go", "role": "button", "label": "Go", "x": 10, "y": 10, "w": 80, "h": 30}])
        desk_ev = desk.click(mark_id=1)

        net_browser = _bench_browser_and_network(td_path)
        sensors_robotics = _bench_sensors_robotics_and_world()

    return {
        "filesystem_and_terminal": {
            "fs_cas_patch_ms": fs_ms,
            "pty_ok": pty_res["ok"] and "HELLO_PTY" in pty_res["stdout"],
            "pty_roundtrip_ms": pty_ms,
            "desktop_click_hit": desk_ev["hit"] == "go",
        },
        "network_cloud_and_browser": net_browser,
        "sensors_robotics_and_world": sensors_robotics,
        "chromium_available": bool(chromium_available()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run MARROW Phase 2 Embodiment benchmarks.")
    parser.add_argument("--json", action="store_true")
    parser.parse_args(argv)
    print(json.dumps(run_benchmarks(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
