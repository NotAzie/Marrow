"""Interactive PTY + ANSI/VT100 Screen-Buffer Terminal Embodiment. Contract: contracts/embodiment/terminal.md"""

import fcntl
import hashlib
import os
import pty
import re
import resource
import select
import shutil
import signal
import struct
import subprocess
import sys
import termios
import time
from pathlib import Path

from marrow.runtime.isolation import kernel_isolation_capabilities

_CSI_OR_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[([0-9;?]*)([A-Za-z])|\x1b.")


class VT100Screen:
    """Stateful ANSI/VT100 terminal screen buffer tracking cursor, clears, overwrites, and scrollback."""

    def __init__(self, rows=24, cols=80):
        if rows < 1 or cols < 1:
            raise ValueError("rows and cols must be >= 1")
        self.rows = int(rows)
        self.cols = int(cols)
        self._grid = [[" "] * self.cols for _ in range(self.rows)]
        self.row = 0
        self.col = 0
        self.scrollback = []

    def resize(self, rows, cols):
        """Resize screen grid preserving top-left contents cleanly."""
        if rows < 1 or cols < 1:
            raise ValueError("rows and cols must be >= 1")
        new_grid = [[" "] * int(cols) for _ in range(int(rows))]
        for r in range(min(self.rows, int(rows))):
            for c in range(min(self.cols, int(cols))):
                new_grid[r][c] = self._grid[r][c]
        self.rows = int(rows)
        self.cols = int(cols)
        self._grid = new_grid
        self.row = min(self.row, self.rows - 1)
        self.col = min(self.col, self.cols - 1)

    def _scroll_up(self):
        self.scrollback.append("".join(self._grid[0]).rstrip())
        self._grid.pop(0)
        self._grid.append([" "] * self.cols)

    def _put_char(self, ch):
        if self.col >= self.cols:
            self.col = 0
            if self.row + 1 < self.rows:
                self.row += 1
            else:
                self._scroll_up()
        self._grid[self.row][self.col] = ch
        self.col += 1

    def feed(self, text):
        """Feed raw terminal output stream including ANSI CSI/OSC escape codes."""
        if isinstance(text, bytes):
            text = text.decode("utf-8", errors="replace")
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch == "\x1b":
                m = _CSI_OR_OSC_RE.match(text, i)
                if m:
                    params_str, cmd = m.group(1), m.group(2)
                    if cmd:
                        nums = [int(x) for x in params_str.lstrip("?").split(";") if x.isdigit()]
                        p1 = nums[0] if nums else 1
                        if cmd == "A":
                            self.row = max(0, self.row - p1)
                        elif cmd == "B":
                            self.row = min(self.rows - 1, self.row + p1)
                        elif cmd == "C":
                            self.col = min(self.cols - 1, self.col + p1)
                        elif cmd == "D":
                            self.col = max(0, self.col - p1)
                        elif cmd in ("H", "f"):
                            r = (nums[0] - 1) if len(nums) >= 1 else 0
                            c = (nums[1] - 1) if len(nums) >= 2 else 0
                            self.row = max(0, min(self.rows - 1, r))
                            self.col = max(0, min(self.cols - 1, c))
                        elif cmd == "J":
                            mode = nums[0] if nums else 0
                            if mode == 2:
                                self._grid = [[" "] * self.cols for _ in range(self.rows)]
                                self.row, self.col = 0, 0
                            elif mode == 0:
                                for c in range(self.col, self.cols):
                                    self._grid[self.row][c] = " "
                                for r in range(self.row + 1, self.rows):
                                    self._grid[r] = [" "] * self.cols
                        elif cmd == "K":
                            mode = nums[0] if nums else 0
                            if mode == 2:
                                self._grid[self.row] = [" "] * self.cols
                            elif mode == 1:
                                for c in range(0, self.col + 1):
                                    self._grid[self.row][c] = " "
                            else:
                                for c in range(self.col, self.cols):
                                    self._grid[self.row][c] = " "
                    i = m.end()
                    continue
            if ch == "\r":
                self.col = 0
            elif ch == "\n":
                self.col = 0
                if self.row + 1 < self.rows:
                    self.row += 1
                else:
                    self._scroll_up()
            elif ch == "\b":
                self.col = max(0, self.col - 1)
            elif ch == "\t":
                next_tab = min(self.cols - 1, ((self.col // 8) + 1) * 8)
                self.col = next_tab
            elif ord(ch) >= 32:
                self._put_char(ch)
            i += 1

    def render(self):
        """Return trimmed visible lines covering the non-empty viewport rows."""
        lines = ["".join(r).rstrip() for r in self._grid]
        while lines and not lines[-1]:
            lines.pop()
        return "\n".join(lines)


class TerminalSession:
    """Confined, sandboxed interactive POSIX PTY session backed by `VT100Screen`."""

    def __init__(self, sandbox_root, shell="/bin/sh", rows=24, cols=80, timeout=10.0, kernel_sandbox=True):
        self.root = Path(sandbox_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.shell = str(shell)
        self.timeout = float(timeout)
        self.screen = VT100Screen(rows=rows, cols=cols)
        self._cmd_seq = 0
        self._closed = False

        master_fd, slave_fd = pty.openpty()
        try:
            attrs = termios.tcgetattr(slave_fd)
            attrs[3] = attrs[3] & ~termios.ECHO
            termios.tcsetattr(slave_fd, termios.TCSANOW, attrs)
            fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, struct.pack("HHHH", int(rows), int(cols), 0, 0))
            clean_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(self.root),
                "TMPDIR": str(self.root),
                "TERM": "xterm-256color",
                "PS1": "",
                "PS2": "",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            caps = kernel_isolation_capabilities()
            if kernel_sandbox and caps.get("user_net_pid_ns") and shutil.which("unshare"):
                argv = ["unshare", "--user", "--net", "--pid", "--fork", self.shell, "-i"]
            else:
                argv = [self.shell, "-i"]

            def _preexec():
                os.setsid()
                fcntl.ioctl(0, termios.TIOCSCTTY, 0)
                resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))

            self._proc = subprocess.Popen(
                argv,
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                cwd=str(self.root),
                env=clean_env,
                close_fds=True,
                preexec_fn=_preexec,
            )
            self._master_fd = master_fd
        except BaseException:
            os.close(master_fd)
            raise
        finally:
            os.close(slave_fd)
        self._drain_initial()

    def _drain_initial(self):
        time.sleep(0.05)
        self.read_available(timeout=0.05)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def resize(self, rows, cols):
        """Update PTY kernel window size (`TIOCSWINSZ`) and `VT100Screen`."""
        self.screen.resize(rows, cols)
        if not self._closed:
            fcntl.ioctl(self._master_fd, termios.TIOCSWINSZ, struct.pack("HHHH", int(rows), int(cols), 0, 0))

    def write_raw(self, data):
        """Send raw bytes or UTF-8 string directly into PTY master."""
        if self._closed:
            raise RuntimeError("TerminalSession is closed")
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        os.write(self._master_fd, raw)

    def read_available(self, timeout=0.05):
        """Drain immediately available PTY output and update `VT100Screen`."""
        if self._closed:
            return ""
        chunks = []
        deadline = time.monotonic() + float(timeout)
        while True:
            rem = max(0.0, deadline - time.monotonic())
            rlist, _, _ = select.select([self._master_fd], [], [], rem)
            if not rlist:
                break
            try:
                buf = os.read(self._master_fd, 65536)
            except OSError:
                break
            if not buf:
                break
            chunks.append(buf.decode("utf-8", errors="replace"))
            deadline = min(deadline, time.monotonic() + 0.01)
        out = "".join(chunks)
        if out:
            self.screen.feed(out)
        return out

    def run(self, command, timeout=None):
        """Execute a command inside the interactive PTY session synchronized via deterministic sentinel."""
        if not isinstance(command, str) or not command.strip():
            raise ValueError("command must be a non-empty string")
        if self._closed or self._proc.poll() is not None:
            raise RuntimeError("TerminalSession process is not running")

        self._cmd_seq += 1
        token = hashlib.sha256(f"{os.getpid()}:{self._cmd_seq}:{time.monotonic_ns()}".encode()).hexdigest()[:12]
        marker = f"__MRW_DONE_{token}__:"
        eff_timeout = self.timeout if timeout is None else float(timeout)
        t0 = time.monotonic()
        wrapped = f"{command}\nprintf '\\n{marker}%d\\n' $?\n"
        self.write_raw(wrapped)

        buf = []
        timed_out = False
        exit_code = None
        deadline = t0 + eff_timeout
        marker_re = re.compile(re.escape(marker) + r"(-?\d+)\r?\n?")
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                timed_out = True
                break
            rlist, _, _ = select.select([self._master_fd], [], [], min(0.05, rem))
            if rlist:
                try:
                    raw = os.read(self._master_fd, 65536)
                except OSError:
                    break
                if not raw:
                    break
                txt = raw.decode("utf-8", errors="replace")
                self.screen.feed(txt)
                buf.append(txt)
                joined = "".join(buf)
                m = marker_re.search(joined)
                if m:
                    exit_code = int(m.group(1))
                    before = joined[:m.start()]
                    out_text = before.rstrip("\r\n")
                    break
            elif self._proc.poll() is not None:
                break

        if timed_out:
            self.write_raw("\x03")
            time.sleep(0.05)
            self.read_available(timeout=0.05)
            return {
                "ok": False,
                "exit_code": None,
                "timed_out": True,
                "stdout": "".join(buf),
                "screen": self.screen.render(),
                "elapsed_s": round(time.monotonic() - t0, 6),
            }
        return {
            "ok": exit_code == 0,
            "exit_code": exit_code,
            "timed_out": False,
            "stdout": _CSI_OR_OSC_RE.sub("", out_text).replace("\r\n", "\n").replace("\r", "").strip()
            if exit_code is not None
            else "".join(buf),
            "screen": self.screen.render(),
            "elapsed_s": round(time.monotonic() - t0, 6),
        }

    def close(self):
        """Terminate PTY process group cleanly and close master fd without leaking descriptors."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.poll() is None:
                try:
                    os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self._proc.wait(timeout=3.0)
            else:
                self._proc.wait(timeout=1.0)
        finally:
            try:
                os.close(self._master_fd)
            except OSError:
                pass
