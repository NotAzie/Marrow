"""Desktop session D-Bus / AT-SPI2 introspection, GUI Set-of-Mark coordinate grounding, and policy-gated input surface. Contract: contracts/embodiment/desktop.md"""

import os
import shutil
import struct
import subprocess
from pathlib import Path

from marrow.storage import atomic_write_bytes, mkdir_durable


def build_uinput_setup_packet(name="marrow-virtual-hid", vendor=0x1D6B, product=0x0104, version=1):
    """Build exact Linux kernel 92-byte `struct uinput_setup` (`<HHHH80sI`) payload for `UI_DEV_SETUP`."""
    raw_name = str(name).encode("utf-8")[:79]
    padded = raw_name + b"\x00" * (80 - len(raw_name))
    # bustype=0x03 (BUS_USB), vendor, product, version, name[80], ff_effects_max
    return struct.pack("<HHHH80sI", 0x03, int(vendor) & 0xFFFF, int(product) & 0xFFFF, int(version) & 0xFFFF, padded, 0)


def probe_uinput_capabilities():
    """Verify kernel `/dev/uinput` openability read-only/non-creating without emitting phantom events."""
    dev = Path("/dev/uinput")
    if not dev.exists():
        return {"present": False, "writable": False}
    writable = os.access(dev, os.R_OK | os.W_OK)
    can_open = False
    err = None
    if writable:
        try:
            fd = os.open(str(dev), os.O_WRONLY | os.O_NONBLOCK)
            os.close(fd)
            can_open = True
        except OSError as exc:
            err = exc.strerror
    return {"present": True, "writable": writable, "can_open": can_open, "error": err}


def probe_desktop_capabilities():
    """Inspect active X11/Wayland/D-Bus/AT-SPI session environment and installed desktop utilities cleanly."""
    uinput = Path("/dev/uinput")
    return {
        "display": os.environ.get("DISPLAY"),
        "wayland_display": os.environ.get("WAYLAND_DISPLAY"),
        "session_type": os.environ.get("XDG_SESSION_TYPE"),
        "desktop": os.environ.get("XDG_CURRENT_DESKTOP") or os.environ.get("XDG_SESSION_DESKTOP"),
        "dbus_bus": bool(os.environ.get("DBUS_SESSION_BUS_ADDRESS")),
        "has_gdbus": bool(shutil.which("gdbus")),
        "has_qdbus6": bool(shutil.which("qdbus6")),
        "has_spectacle": bool(shutil.which("spectacle")),
        "has_notify_send": bool(shutil.which("notify-send")),
        "uinput_rw": uinput.exists() and os.access(uinput, os.R_OK | os.W_OK),
    }


def extract_set_of_mark(widgets, width=800, height=600):
    """Build deterministic indexed Set-of-Mark targets `(mark_id, role, label, bbox, cx, cy)` from GUI widgets."""
    if width < 1 or height < 1:
        raise ValueError("viewport width and height must be >= 1")
    marks = []
    for idx, w in enumerate(widgets, 1):
        x, y, bw, bh = int(w["x"]), int(w["y"]), int(w["w"]), int(w["h"])
        if bw <= 0 or bh <= 0 or x < 0 or y < 0 or x + bw > width or y + bh > height:
            raise ValueError(f"widget bbox {(x, y, bw, bh)} outside {width}x{height} viewport")
        marks.append({
            "mark_id": idx,
            "id": str(w.get("id", f"w{idx}")),
            "role": str(w.get("role", "button")),
            "label": str(w.get("label", "")),
            "bbox": (x, y, bw, bh),
            "cx": x + bw // 2,
            "cy": y + bh // 2,
            "enabled": bool(w.get("enabled", True)),
        })
    return marks


class DesktopSession:
    """Safe desktop D-Bus/AT-SPI observer + virtual/policy-gated GUI interaction surface."""

    _MODES = ("readonly", "dry_run", "sandbox_gui", "live")

    def __init__(self, sandbox_root, mode="sandbox_gui", width=640, height=480):
        if mode not in self._MODES:
            raise ValueError(f"mode must be one of {self._MODES}")
        if width < 16 or height < 16:
            raise ValueError("width and height must be >= 16")
        self.root = Path(sandbox_root).resolve()
        mkdir_durable(self.root)
        self.mode = mode
        self.width = int(width)
        self.height = int(height)
        self._widgets = {}
        self._focused_id = None
        self._cursor = (0, 0)
        self._clipboard = ""
        self._events = []

    def _run_ro_dbus(self, argv):
        if not os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
            return {"ok": False, "error": "no DBUS_SESSION_BUS_ADDRESS"}
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=3.0, check=False)
        return {"ok": proc.returncode == 0, "stdout": proc.stdout.strip(), "stderr": proc.stderr.strip()}

    def dbus_notification_server(self):
        """Query live FreeDesktop notification daemon (`GetServerInformation`) read-only."""
        if not shutil.which("gdbus"):
            return {"ok": False, "error": "gdbus unavailable"}
        return self._run_ro_dbus([
            "gdbus", "call", "--session",
            "--dest", "org.freedesktop.Notifications",
            "--object-path", "/org/freedesktop/Notifications",
            "--method", "org.freedesktop.Notifications.GetServerInformation",
        ])

    def dbus_a11y_bus(self):
        """Query Linux AT-SPI2 accessibility bus socket address cleanly."""
        if not shutil.which("gdbus"):
            return {"ok": False, "error": "gdbus unavailable"}
        return self._run_ro_dbus([
            "gdbus", "call", "--session",
            "--dest", "org.a11y.Bus",
            "--object-path", "/org/a11y/bus",
            "--method", "org.a11y.Bus.GetAddress",
        ])

    def a11y_children(self):
        """Query top-level accessible applications from live AT-SPI2 registry over D-Bus cleanly."""
        bus_res = self.dbus_a11y_bus()
        if not bus_res.get("ok"):
            return {"ok": False, "error": bus_res.get("error", "at-spi unavailable"), "raw": ""}
        addr = bus_res["stdout"].strip().strip("()").strip(",").strip("'")
        if not addr or not shutil.which("gdbus"):
            return {"ok": False, "error": "empty at-spi bus address", "raw": ""}
        proc = subprocess.run(
            [
                "gdbus", "call", "--address", addr,
                "--dest", "org.a11y.atspi.Registry",
                "--object-path", "/org/a11y/atspi/accessible/root",
                "--method", "org.a11y.atspi.Accessible.GetChildren",
            ],
            capture_output=True, text=True, timeout=3.0, check=False,
        )
        return {"ok": proc.returncode == 0, "address": addr, "raw": proc.stdout.strip()}

    def send_notification(self, summary, body=""):
        """Policy-gated desktop notification (executes OS `notify-send` only when `mode == 'live'`)."""
        if self.mode == "readonly":
            raise PermissionError("DesktopSession in readonly mode blocks send_notification")
        entry = {"action": "notify", "summary": str(summary), "body": str(body), "live": self.mode == "live"}
        self._events.append(entry)
        if self.mode == "live" and shutil.which("notify-send"):
            subprocess.run(["notify-send", str(summary), str(body)], check=True, timeout=3.0)
        return entry

    def set_widgets(self, widgets):
        """Populate virtual GUI canvas widgets `(id, role, label, x, y, w, h, value/clicks)`."""
        marks = extract_set_of_mark(widgets, width=self.width, height=self.height)
        self._widgets = {}
        for m, orig in zip(marks, widgets):
            rec = dict(m)
            rec["value"] = str(orig.get("value", ""))
            rec["clicks"] = int(orig.get("clicks", 0))
            rec["color"] = tuple(orig.get("color", (70, 140, 220)))
            self._widgets[rec["id"]] = rec
        return self.marks()

    def marks(self):
        return [
            {k: w[k] for k in ("mark_id", "id", "role", "label", "bbox", "cx", "cy", "enabled", "value", "clicks")}
            for w in self._widgets.values()
        ]

    def hit_test(self, x, y):
        """Return widget overlapping `(x, y)` in z-order (topmost first), or None."""
        ix, iy = int(x), int(y)
        for w in reversed(list(self._widgets.values())):
            wx, wy, bw, bh = w["bbox"]
            if wx <= ix < wx + bw and wy <= iy < wy + bh:
                return w
        return None

    def _require_writable(self):
        if self.mode == "readonly":
            raise PermissionError("DesktopSession is readonly")

    def click(self, x=None, y=None, mark_id=None, widget_id=None, button="left"):
        """Dispatch policy-gated GUI click via coordinates, `mark_id`, or `widget_id`."""
        self._require_writable()
        target = None
        if widget_id is not None:
            target = self._widgets.get(widget_id)
            if target is None:
                raise KeyError(f"unknown widget_id {widget_id!r}")
            x, y = target["cx"], target["cy"]
        elif mark_id is not None:
            target = next((w for w in self._widgets.values() if w["mark_id"] == int(mark_id)), None)
            if target is None:
                raise KeyError(f"unknown mark_id {mark_id}")
            x, y = target["cx"], target["cy"]
        else:
            if x is None or y is None:
                raise ValueError("click requires (x, y), mark_id, or widget_id")
            target = self.hit_test(x, y)

        ix, iy = int(x), int(y)
        self._cursor = (ix, iy)
        ev = {"action": "click", "x": ix, "y": iy, "button": button, "hit": target["id"] if target else None}
        if self.mode != "dry_run" and target is not None and target["enabled"]:
            target["clicks"] += 1
            self._focused_id = target["id"]
        self._events.append(ev)
        return ev

    def type_text(self, text, widget_id=None):
        """Type text into focused or explicitly named GUI input widget."""
        self._require_writable()
        if widget_id is not None:
            if widget_id not in self._widgets:
                raise KeyError(f"unknown widget_id {widget_id!r}")
            self._focused_id = widget_id
        ev = {"action": "type_text", "widget_id": self._focused_id, "text": str(text)}
        if self.mode != "dry_run" and self._focused_id in self._widgets:
            self._widgets[self._focused_id]["value"] += str(text)
        self._events.append(ev)
        return ev

    def hotkey(self, *keys):
        """Dispatch key chord (e.g. `('ctrl', 'c')`, `('ctrl', 'v')`) inside virtual desktop surface."""
        self._require_writable()
        chord = tuple(str(k).lower() for k in keys)
        ev = {"action": "hotkey", "keys": chord, "focused": self._focused_id}
        if self.mode != "dry_run" and self._focused_id in self._widgets:
            w = self._widgets[self._focused_id]
            if chord == ("ctrl", "c"):
                self._clipboard = w["value"]
            elif chord == ("ctrl", "v"):
                w["value"] += self._clipboard
        self._events.append(ev)
        return ev

    def render_ppm(self, rel_path=None):
        """Render current virtual GUI surface + widgets + cursor into PPM (`P6`) bytes (and optional sandbox file)."""
        buf = bytearray([24, 28, 36] * (self.width * self.height))
        for w in self._widgets.values():
            wx, wy, bw, bh = w["bbox"]
            r, g, b = w["color"]
            for yy in range(wy, min(self.height, wy + bh)):
                row_off = yy * self.width * 3
                for xx in range(wx, min(self.width, wx + bw)):
                    p = row_off + xx * 3
                    buf[p], buf[p + 1], buf[p + 2] = r, g, b
        cx, cy = self._cursor
        if 0 <= cx < self.width and 0 <= cy < self.height:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    px, py = cx + dx, cy + dy
                    if 0 <= px < self.width and 0 <= py < self.height:
                        p = (py * self.width + px) * 3
                        buf[p], buf[p + 1], buf[p + 2] = 255, 220, 60
        header = f"P6\n{self.width} {self.height}\n255\n".encode("ascii")
        ppm = header + bytes(buf)
        if rel_path is not None:
            target = (self.root / rel_path).resolve()
            if target != self.root and self.root not in target.parents:
                raise PermissionError("render_ppm path escapes sandbox root")
            atomic_write_bytes(target, ppm)
        return ppm

    def audit_log(self):
        return list(self._events)
