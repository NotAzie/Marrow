"""Real Headless Chromium CDP + Pure-Python Offline DOM/Accessibility Browser Embodiment. Contract: contracts/embodiment/browser.md"""

import base64
import hashlib
import http.client
import json
import os
import re
import select
import shutil
import signal
import socket
import struct
import subprocess
import time
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from marrow.embodiment.network import HttpClient, validate_public_url
from marrow.runtime.isolation import kernel_isolation_capabilities
from marrow.storage import atomic_write_bytes, mkdir_durable


def chromium_available():
    """Return executable path for Chromium/Chrome if available, else None."""
    return shutil.which("chromium") or shutil.which("google-chrome") or shutil.which("chromium-browser")


class _WsClient:
    """Minimal pure-stdlib RFC 6455 loopback WebSocket client for Chrome DevTools Protocol."""

    def __init__(self, ws_url, timeout=10.0):
        parsed = urllib.parse.urlparse(ws_url)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = int(parsed.port or 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        self._seq = 0
        self._sock = socket.create_connection((self.host, self.port), timeout=float(timeout))
        self._sock.settimeout(float(timeout))
        nonce = hashlib.sha256(f"{os.getpid()}:{time.monotonic_ns()}:{path}".encode()).digest()[:16]
        sec_key = base64.b64encode(nonce).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {sec_key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
        self._sock.sendall(req)
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError("WebSocket handshake closed cleanly before headers")
            buf += chunk
        hdr_end = buf.index(b"\r\n\r\n") + 4
        hdr_text = buf[:hdr_end].decode("ascii", errors="replace")
        if "101 " not in hdr_text.splitlines()[0]:
            raise ConnectionError(f"WebSocket handshake failed: {hdr_text.splitlines()[0]}")
        self._leftover = buf[hdr_end:]

    def _recv_exact(self, n):
        chunks = []
        have = 0
        if self._leftover:
            take = min(n, len(self._leftover))
            chunks.append(self._leftover[:take])
            self._leftover = self._leftover[take:]
            have += take
        while have < n:
            part = self._sock.recv(n - have)
            if not part:
                raise ConnectionError("WebSocket EOF while reading frame")
            chunks.append(part)
            have += len(part)
        return b"".join(chunks)

    def send_text(self, text):
        payload = text.encode("utf-8")
        self._seq += 1
        mask = hashlib.sha256(f"{self._seq}:{len(payload)}:{time.monotonic_ns()}".encode()).digest()[:4]
        header = bytearray([0x81])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def _send_pong(self, payload):
        mask = b"\x11\x22\x33\x44"
        length = len(payload)
        header = bytearray([0x8A, 0x80 | min(125, length)]) + bytearray(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload[:125]))
        self._sock.sendall(bytes(header) + masked)

    def recv_text(self):
        chunks = []
        while True:
            b1, b2 = self._recv_exact(2)
            fin = (b1 >> 7) & 1
            opcode = b1 & 0x0F
            masked = (b2 >> 7) & 1
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask_key = self._recv_exact(4) if masked else b""
            data = self._recv_exact(length)
            if masked:
                data = bytes(b ^ mask_key[i % 4] for i, b in enumerate(data))
            if opcode == 0x8:
                raise ConnectionError("WebSocket closed by remote peer")
            if opcode == 0x9:
                self._send_pong(data)
                continue
            if opcode in (0x1, 0x2, 0x0):
                chunks.append(data)
                if fin:
                    return b"".join(chunks).decode("utf-8", errors="replace")

    def close(self):
        try:
            self._sock.close()
        except OSError:
            pass


class _OfflineDOMParser(HTMLParser):
    """Extract clean page title, visible text, links, buttons, and inputs from HTML."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.in_title = False
        self.skip_depth = 0
        self.title_parts = []
        self.text_parts = []
        self.elements = []
        self._cur_interactive = None

    def handle_starttag(self, tag, attrs):
        tag_l = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if tag_l in ("script", "style"):
            self.skip_depth += 1
            return
        if tag_l == "title":
            self.in_title = True
        if tag_l in ("a", "button", "input", "textarea", "select"):
            el = {
                "mark_id": len(self.elements) + 1,
                "tag": tag_l,
                "id": attr_map.get("id", ""),
                "name": attr_map.get("name", ""),
                "type": attr_map.get("type", "text" if tag_l == "input" else ""),
                "href": attr_map.get("href", ""),
                "value": attr_map.get("value", ""),
                "placeholder": attr_map.get("placeholder", ""),
                "text": "",
                "selector": f"#{attr_map['id']}" if attr_map.get("id") else f"{tag_l}[name='{attr_map['name']}']" if attr_map.get("name") else tag_l,
            }
            self.elements.append(el)
            if tag_l in ("a", "button"):
                self._cur_interactive = el

    def handle_endtag(self, tag):
        tag_l = tag.lower()
        if tag_l in ("script", "style") and self.skip_depth > 0:
            self.skip_depth -= 1
            return
        if tag_l == "title":
            self.in_title = False
        if tag_l in ("a", "button"):
            self._cur_interactive = None

    def handle_data(self, data):
        if self.skip_depth > 0:
            return
        clean = " ".join(data.split())
        if not clean:
            return
        if self.in_title:
            self.title_parts.append(clean)
        else:
            self.text_parts.append(clean)
        if self._cur_interactive is not None:
            prev = self._cur_interactive["text"]
            self._cur_interactive["text"] = f"{prev} {clean}".strip()


class BrowserSession:
    """Headless Chromium CDP + Pure-Python DOM browser embodiment with SSRF URL validation."""

    def __init__(self, sandbox_root, backend="auto", allow_private=False, timeout=15.0):
        self.root = Path(sandbox_root).resolve()
        mkdir_durable(self.root)
        self.allow_private = bool(allow_private)
        self.timeout = float(timeout)
        self._closed = False
        self._history = []
        self._current_url = "about:blank"
        self._html = "<html><head><title></title></head><body></body></html>"
        self._parsed = None
        self._offline_values = {}
        self._http = HttpClient(timeout=self.timeout, allow_private=self.allow_private)

        chosen = backend
        if chosen == "auto":
            chosen = "chromium" if chromium_available() else "offline"
        if chosen not in ("chromium", "offline"):
            raise ValueError(f"unsupported browser backend {chosen!r}")
        self.backend = chosen

        self._proc = None
        self._profile_dir = None
        self._ws = None
        self._cdp_id = 0
        self._console = []
        self._network = []
        if self.backend == "chromium":
            try:
                self._start_chromium()
            except RuntimeError:
                if backend == "auto":
                    self._closed = False
                    self.backend = "offline"
                else:
                    raise

    def _start_chromium(self):
        exe = chromium_available()
        if not exe:
            raise RuntimeError("chromium binary not found on PATH")
        self._profile_dir = self.root / f".chromium_profile_{os.getpid()}_{int(time.monotonic_ns())}"
        mkdir_durable(self._profile_dir)
        argv = [
            exe,
            "--headless=new",
            "--remote-debugging-port=0",
            f"--user-data-dir={self._profile_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-gpu",
            "--disable-background-networking",
        ]
        if not kernel_isolation_capabilities().get("user_net_pid_ns"):
            argv.append("--no-sandbox")
        argv.append("about:blank")
        self._proc = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
        port_file = self._profile_dir / "DevToolsActivePort"
        port = None
        deadline = time.monotonic() + min(10.0, self.timeout)
        while time.monotonic() < deadline:
            if port_file.is_file():
                lines = port_file.read_text(encoding="utf-8", errors="replace").splitlines()
                if lines and lines[0].strip().isdigit():
                    port = int(lines[0].strip())
                    break
            if self._proc.poll() is not None:
                break
            time.sleep(0.05)
        if port is None:
            self.close()
            raise RuntimeError("Chromium failed to publish DevToolsActivePort")

        target_ws = None
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2.0) as resp:
                    targets = json.loads(resp.read().decode("utf-8"))
                for t in targets:
                    if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                        target_ws = t["webSocketDebuggerUrl"]
                        break
                if target_ws:
                    break
            except Exception:
                time.sleep(0.05)
        if not target_ws:
            self.close()
            raise RuntimeError("Chromium DevTools page target unavailable")

        self._ws = _WsClient(target_ws, timeout=self.timeout)
        self._cdp("Page.enable")
        self._cdp("Runtime.enable")
        self._cdp("DOM.enable")
        self._cdp("Accessibility.enable")

    def _cdp(self, method, params=None):
        if self._ws is None:
            raise RuntimeError("CDP WebSocket is not connected")
        self._cdp_id += 1
        req_id = self._cdp_id
        self._ws.send_text(json.dumps({"id": req_id, "method": method, "params": params or {}}))
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            msg = json.loads(self._ws.recv_text())
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} error: {msg['error']}")
                return msg.get("result", {})
            ev_method = msg.get("method")
            if ev_method == "Runtime.consoleAPICalled":
                args = [a.get("value", a.get("description", "")) for a in msg.get("params", {}).get("args", [])]
                self._console.append(" ".join(str(x) for x in args))
        raise TimeoutError(f"CDP {method} timed out")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def _confine_out(self, rel_path):
        target = (self.root / rel_path).resolve()
        if target != self.root and self.root not in target.parents:
            raise PermissionError(f"screenshot path {rel_path!r} escapes sandbox root")
        return target

    def goto(self, url):
        """Navigate to `url` after SSRF URL validation (`validate_public_url`)."""
        if self._closed:
            raise RuntimeError("BrowserSession is closed")
        validate_public_url(url, allow_private=self.allow_private)
        self._history.append(self._current_url)
        if self.backend == "chromium":
            self._cdp("Page.navigate", {"url": url})
            deadline = time.monotonic() + self.timeout
            while time.monotonic() < deadline:
                st = self.eval_js("document.readyState")
                if st in ("interactive", "complete"):
                    break
                time.sleep(0.03)
            self._current_url = self.eval_js("window.location.href") or url
            return {"ok": True, "url": self._current_url, "title": self.title(), "backend": "chromium"}

        resp = self._http.get(url)
        self._current_url = resp["url"]
        self._html = resp["text"]
        parser = _OfflineDOMParser()
        parser.feed(self._html)
        self._parsed = parser
        return {"ok": resp["ok"], "url": self._current_url, "title": self.title(), "backend": "offline", "status": resp["status"]}

    def eval_js(self, expression):
        """Evaluate JavaScript inside active Chromium page (or basic `document.*` subset offline)."""
        if self.backend == "chromium":
            res = self._cdp("Runtime.evaluate", {"expression": expression, "returnByValue": True})
            if "exceptionDetails" in res:
                raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
            return res.get("result", {}).get("value")
        if expression == "document.title":
            return self.title()
        if expression == "window.location.href":
            return self._current_url
        raise RuntimeError("arbitrary eval_js requires backend='chromium'")

    def title(self):
        if self.backend == "chromium":
            return str(self.eval_js("document.title") or "")
        if self._parsed is None:
            return ""
        return " ".join(self._parsed.title_parts)

    def current_url(self):
        if self.backend == "chromium":
            return str(self.eval_js("window.location.href") or self._current_url)
        return self._current_url

    def html(self):
        if self.backend == "chromium":
            return str(self.eval_js("document.documentElement.outerHTML") or "")
        return self._html

    def text(self):
        if self.backend == "chromium":
            return str(self.eval_js("document.body ? document.body.innerText : ''") or "")
        if self._parsed is None:
            return ""
        return "\n".join(self._parsed.text_parts)

    def interactive_elements(self):
        """Extract indexed Set-of-Mark interactive DOM/AX nodes with selectors & bounding rects."""
        if self.backend == "chromium":
            js = """(() => {
                const nodes = Array.from(document.querySelectorAll('a,button,input,textarea,select,[role=button]'));
                return nodes.map((el, idx) => {
                    const r = el.getBoundingClientRect();
                    return {
                        mark_id: idx + 1,
                        tag: el.tagName.toLowerCase(),
                        id: el.id || '',
                        name: el.getAttribute('name') || '',
                        type: el.getAttribute('type') || '',
                        text: (el.innerText || el.value || el.getAttribute('aria-label') || '').trim(),
                        href: el.getAttribute('href') || '',
                        bbox: [Math.round(r.left), Math.round(r.top), Math.round(r.width), Math.round(r.height)],
                        cx: Math.round(r.left + r.width / 2),
                        cy: Math.round(r.top + r.height / 2)
                    };
                });
            })()"""
            return self.eval_js(js) or []
        return list(self._parsed.elements) if self._parsed else []

    def accessibility_tree(self, max_nodes=128):
        """Fetch live Chromium CDP AXTree (`Accessibility.getFullAXTree`) or offline structured summary."""
        if self.backend == "chromium":
            res = self._cdp("Accessibility.getFullAXTree", {"depth": 6})
            nodes = []
            for n in res.get("nodes", [])[: int(max_nodes)]:
                role = (n.get("role") or {}).get("value", "")
                name = (n.get("name") or {}).get("value", "")
                if role or name:
                    nodes.append({"node_id": n.get("nodeId"), "role": role, "name": name})
            return nodes
        return [
            {"node_id": f"off-{e['mark_id']}", "role": e["tag"], "name": e["text"] or e["name"] or e["id"]}
            for e in self.interactive_elements()[: int(max_nodes)]
        ]

    def click(self, selector=None, mark_id=None, x=None, y=None):
        """Click an element by CSS `selector`, Set-of-Mark `mark_id`, or viewport `(x, y)` coordinates."""
        if self.backend == "chromium":
            if mark_id is not None:
                els = self.interactive_elements()
                match = next((e for e in els if e["mark_id"] == int(mark_id)), None)
                if match is None:
                    raise KeyError(f"unknown mark_id {mark_id}")
                x, y = match["cx"], match["cy"]
            elif selector is not None:
                pt = self.eval_js(
                    f"(() => {{ const el = document.querySelector({json.dumps(selector)}); "
                    "if (!el) return null; const r = el.getBoundingClientRect(); "
                    "return [r.left + r.width / 2, r.top + r.height / 2]; })()"
                )
                if pt is None:
                    raise KeyError(f"selector not found: {selector!r}")
                x, y = pt[0], pt[1]
            if x is None or y is None:
                raise ValueError("click requires selector, mark_id, or (x, y)")
            fx, fy = float(x), float(y)
            self._cdp("Input.dispatchMouseEvent", {"type": "mousePressed", "x": fx, "y": fy, "button": "left", "clickCount": 1})
            self._cdp("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": fx, "y": fy, "button": "left", "clickCount": 1})
            time.sleep(0.05)
            return {"ok": True, "x": fx, "y": fy, "url": self.current_url()}

        els = self.interactive_elements()
        match = None
        if mark_id is not None:
            match = next((e for e in els if e["mark_id"] == int(mark_id)), None)
        elif selector is not None:
            match = next((e for e in els if e["selector"] == selector or f"#{e['id']}" == selector), None)
        if match is None:
            raise KeyError(f"element not found for selector={selector!r} mark_id={mark_id!r}")
        if match.get("href"):
            target_url = urllib.parse.urljoin(self._current_url, match["href"])
            return self.goto(target_url)
        return {"ok": True, "clicked": match["mark_id"], "url": self._current_url}

    def type_text(self, selector, text, mark_id=None):
        """Focus element and dispatch keystrokes (`Input.dispatchKeyEvent` in Chromium)."""
        if self.backend == "chromium":
            target_sel = selector
            if target_sel is None and mark_id is not None:
                els = self.interactive_elements()
                match = next((e for e in els if e["mark_id"] == int(mark_id)), None)
                if match is None:
                    raise KeyError(f"unknown mark_id {mark_id}")
                target_sel = f"#{match['id']}" if match["id"] else f"{match['tag']}[name='{match['name']}']"
            ok = self.eval_js(
                f"(() => {{ const el = document.querySelector({json.dumps(target_sel)}); "
                "if (!el) return false; el.focus(); el.value = ''; return true; })()"
            )
            if not ok:
                raise KeyError(f"selector not found: {target_sel!r}")
            for ch in str(text):
                self._cdp("Input.dispatchKeyEvent", {"type": "char", "text": ch})
            return {"ok": True, "selector": target_sel, "typed_chars": len(str(text))}
        key = selector or f"mark-{mark_id}"
        self._offline_values[key] = str(text)
        return {"ok": True, "selector": key, "typed_chars": len(str(text))}

    def screenshot(self, rel_path="screenshot.png"):
        """Capture PNG screenshot (Chromium `Page.captureScreenshot`) into confined sandbox path."""
        target = self._confine_out(rel_path)
        if self.backend != "chromium":
            raise RuntimeError("PNG screenshot requires backend='chromium'")
        res = self._cdp("Page.captureScreenshot", {"format": "png"})
        raw = base64.b64decode(res["data"])
        atomic_write_bytes(target, raw)
        return {"path": str(target), "bytes": len(raw), "png_magic": raw.startswith(b"\x89PNG\r\n\x1a\n")}

    def console_messages(self):
        return list(self._console)

    def close(self):
        """Cleanly close WebSocket, kill Chromium process group, and remove temporary profile dir."""
        if self._closed:
            return
        self._closed = True
        if self._ws is not None:
            self._ws.close()
            self._ws = None
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    try:
                        os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                self._proc.communicate(timeout=3.0)
            except Exception:
                pass
            for stream in (self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            self._proc = None
        if self._profile_dir is not None:
            shutil.rmtree(self._profile_dir, ignore_errors=True)
            self._profile_dir = None
